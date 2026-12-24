/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room compute-lowered Vulkan 1.0 geometry shader pipeline for PowerVR
 * Volcanic. Fuses VS + GS into a single CDM compute prepass that reads vertex
 * and index buffers, evaluates VS per input vertex, lowers GS EmitVertex /
 * EndPrimitive strips into independent points/lines/triangles in a flat output
 * vertex buffer in invocation order, and feeds a passthrough VS + FS
 * graphics pipeline with full support for gl_Position, gl_PointSize, gl_Layer,
 * gl_ViewportIndex, gl_ClipDistance, gl_PrimitiveID, and arbitrary varyings.
 */

#include "pvr_device.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/shader_enums.h"
#include "pco/pco.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "vk_format.h"
#include "vk_log.h"

#include <stddef.h>
#include <string.h>

uint32_t
pvr_gs_input_prim_verts(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return 1U;
   case MESA_PRIM_LINES:
      return 2U;
   case MESA_PRIM_TRIANGLES:
      return 3U;
   case MESA_PRIM_LINES_ADJACENCY:
      return 4U;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return 6U;
   default:
      return 0U;
   }
}

bool
pvr_gs_output_prim_info(enum mesa_prim prim,
                        VkPrimitiveTopology *topo_out,
                        uint32_t *verts_per_prim_out)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      *topo_out = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      *verts_per_prim_out = 1U;
      return true;
   case MESA_PRIM_LINE_STRIP:
      *topo_out = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      *verts_per_prim_out = 2U;
      return true;
   case MESA_PRIM_TRIANGLE_STRIP:
      *topo_out = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      *verts_per_prim_out = 3U;
      return true;
   default:
      return false;
   }
}

const struct pvr_gs_slot_info *
pvr_gs_find_slot(const struct pvr_gs_slot_table *tbl, gl_varying_slot loc)
{
   for (uint32_t i = 0U; i < tbl->count; i++) {
      if (tbl->slots[i].location == loc)
         return &tbl->slots[i];
   }
   return NULL;
}

void
pvr_gs_add_slot(struct pvr_gs_slot_table *tbl,
                gl_varying_slot loc,
                uint8_t comps,
                enum glsl_base_type base_type,
                enum glsl_interp_mode interp)
{
   for (uint32_t i = 0U; i < tbl->count; i++) {
      if (tbl->slots[i].location == loc) {
         if (comps > tbl->slots[i].comps)
            tbl->slots[i].comps = comps;
         return;
      }
   }
   if (tbl->count >= PVR_GS_MAX_SLOTS)
      return;
   tbl->slots[tbl->count++] = (struct pvr_gs_slot_info){
      .location = loc,
      .comps = CLAMP(comps, 1U, 4U),
      .offset_dw = 0U,
      .base_type = base_type,
      .interp = interp,
   };
}

void
pvr_gs_finalize_slot_table(struct pvr_gs_slot_table *tbl)
{
   for (uint32_t i = 0U; i < tbl->count; i++) {
      for (uint32_t j = i + 1U; j < tbl->count; j++) {
         if (tbl->slots[j].location < tbl->slots[i].location) {
            struct pvr_gs_slot_info tmp = tbl->slots[i];
            tbl->slots[i] = tbl->slots[j];
            tbl->slots[j] = tmp;
         }
      }
   }

   uint32_t off = 0U;
   for (uint32_t i = 0U; i < tbl->count; i++) {
      tbl->slots[i].offset_dw = (uint16_t)off;
      off += tbl->slots[i].comps;
   }
   tbl->total_dwords = MAX2(off, 4U);
}

void
pvr_gs_collect_intrinsics(nir_function_impl *impl, struct util_dynarray *out)
{
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            util_dynarray_append(out, intr);
         }
      }
   }
}

static void
pvr_gs_add_type_slots(struct pvr_gs_slot_table *tbl,
                      const struct glsl_type *type,
                      gl_varying_slot base_loc,
                      uint8_t location_frac,
                      enum glsl_interp_mode interp,
                      bool align_vec4)
{
   if (base_loc == VARYING_SLOT_PRIMITIVE_ID ||
       base_loc == VARYING_SLOT_TESS_LEVEL_OUTER ||
       base_loc == VARYING_SLOT_TESS_LEVEL_INNER)
      return;

   if (glsl_type_is_struct_or_ifc(type)) {
      gl_varying_slot cur_loc = base_loc;
      const unsigned nfields = glsl_get_length(type);
      for (unsigned f = 0U; f < nfields; f++) {
         const struct glsl_struct_field *field = glsl_get_struct_field_data(type, f);
         const gl_varying_slot f_loc =
            field->location >= 0 ? (gl_varying_slot)field->location : cur_loc;
         const uint8_t f_frac =
            field->component >= 0 ? (uint8_t)field->component : 0U;
         pvr_gs_add_type_slots(tbl, field->type, f_loc, f_frac, interp, true);
         cur_loc = f_loc + glsl_count_attribute_slots(field->type, false);
      }
      return;
   }

   if (glsl_type_is_array(type) &&
       glsl_type_is_struct_or_ifc(glsl_without_array(type))) {
      const struct glsl_type *elem = glsl_get_array_element(type);
      const unsigned elem_slots = MAX2(glsl_count_attribute_slots(elem, false), 1U);
      const unsigned arr_len = glsl_get_length(type);
      for (unsigned a = 0U; a < arr_len; a++) {
         pvr_gs_add_type_slots(tbl, elem, base_loc + a * elem_slots,
                               location_frac, interp, true);
      }
      return;
   }

   const struct glsl_type *leaf = glsl_without_array(type);
   enum glsl_base_type btype = glsl_get_base_type(leaf);
   if (btype == GLSL_TYPE_INT64)
      btype = GLSL_TYPE_INT;
   else if (btype == GLSL_TYPE_UINT64)
      btype = GLSL_TYPE_UINT;
   else if (btype != GLSL_TYPE_INT && btype != GLSL_TYPE_UINT)
      btype = GLSL_TYPE_FLOAT;

   unsigned num_slots = glsl_count_attribute_slots(type, false);
   if (num_slots <= 1U) {
      unsigned elem_comps = MAX2(glsl_get_components(leaf), 1U);
      if (glsl_type_is_64bit(leaf))
         elem_comps *= 2U;
      if (align_vec4 && base_loc >= VARYING_SLOT_VAR0)
         elem_comps = 4U;
      const uint8_t comps = (uint8_t)CLAMP(location_frac + elem_comps, 1U, 4U);
      pvr_gs_add_slot(tbl, base_loc, comps, btype, interp);
   } else {
      for (unsigned s = 0U; s < num_slots; s++) {
         pvr_gs_add_slot(tbl, base_loc + s, 4U, btype, interp);
      }
   }
}

void
pvr_gs_add_var_slots(struct pvr_gs_slot_table *tbl,
                     const nir_variable *var,
                     bool arrayed_io)
{
   const struct glsl_type *elem_type = var->type;
   if (arrayed_io && glsl_type_is_array(elem_type))
      elem_type = glsl_get_array_element(elem_type);
   pvr_gs_add_type_slots(tbl, elem_type, var->data.location,
                         var->data.location_frac, var->data.interpolation,
                         false);
}

void
pvr_gs_collect_slots_from_shader_inputs(const nir_shader *nir,
                                        struct pvr_gs_slot_table *tbl,
                                        bool include_pos_fallback,
                                        bool skip_patch)
{
   memset(tbl, 0, sizeof(*tbl));
   nir_foreach_shader_in_variable (var, nir) {
      if (skip_patch && var->data.patch)
         continue;
      if (var->data.location == VARYING_SLOT_PRIMITIVE_ID ||
          var->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
          var->data.location == VARYING_SLOT_TESS_LEVEL_INNER)
         continue;
      pvr_gs_add_var_slots(tbl, var, nir_is_arrayed_io(var, nir->info.stage));
   }
   if (include_pos_fallback && (nir->info.inputs_read & VARYING_BIT_POS))
      pvr_gs_add_slot(tbl, VARYING_SLOT_POS, 4U, GLSL_TYPE_FLOAT, INTERP_MODE_NONE);
   pvr_gs_finalize_slot_table(tbl);
}

void
pvr_gs_collect_slots_from_shader_outputs(const nir_shader *nir,
                                         struct pvr_gs_slot_table *tbl,
                                         bool skip_patch)
{
   memset(tbl, 0, sizeof(*tbl));
   nir_foreach_shader_out_variable (var, nir) {
      if (skip_patch && var->data.patch)
         continue;
      if (var->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
          var->data.location == VARYING_SLOT_TESS_LEVEL_INNER)
         continue;
      pvr_gs_add_var_slots(tbl, var, nir_is_arrayed_io(var, nir->info.stage));
   }
   if (nir->info.outputs_written & VARYING_BIT_POS)
      pvr_gs_add_slot(tbl, VARYING_SLOT_POS, 4U, GLSL_TYPE_FLOAT, INTERP_MODE_NONE);
   pvr_gs_finalize_slot_table(tbl);
}

static void
pvr_gs_collect_vs_to_gs_slots(const nir_shader *gs_nir,
                              struct pvr_gs_slot_table *tbl)
{
   pvr_gs_collect_slots_from_shader_inputs(gs_nir, tbl, true, false);
}

unsigned
pvr_gs_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return (unsigned)glsl_count_attribute_slots(type, false);
}

static void
pvr_gs_collect_gs_out_slots(const nir_shader *gs_nir,
                            nir_shader *fs_nir,
                            struct pvr_gs_slot_table *tbl)
{
   memset(tbl, 0, sizeof(*tbl));
   /* Place gl_Position first at dword offset 0..3. */
   pvr_gs_add_slot(tbl, VARYING_SLOT_POS, 4U, GLSL_TYPE_FLOAT, INTERP_MODE_NONE);

   nir_foreach_shader_out_variable (var, gs_nir) {
      if (var->data.stream != 0U)
         continue;
      const gl_varying_slot loc = var->data.location;
      const struct glsl_type *leaf = glsl_without_array(var->type);
      if (loc == VARYING_SLOT_POS || glsl_type_is_struct_or_ifc(leaf))
         continue;
      enum glsl_base_type btype = glsl_get_base_type(leaf);
      if (btype != GLSL_TYPE_INT && btype != GLSL_TYPE_UINT)
         btype = GLSL_TYPE_FLOAT;
      const unsigned num_slots = glsl_count_attribute_slots(var->type, false);
      if (var->data.compact && glsl_type_is_array(var->type)) {
         /* Compact arrays (e.g. merged gl_ClipDistance/gl_CullDistance) pack
          * scalar elements consecutively from (location, location_frac),
          * matching nir_lower_io().
          */
         const unsigned start = var->data.location_frac;
         const unsigned count = glsl_get_length(var->type);
         for (unsigned off = 0U; off < count; ) {
            const unsigned abs_c = start + off;
            const gl_varying_slot sloc = loc + abs_c / 4U;
            const unsigned comp_start = abs_c % 4U;
            const unsigned chunk = MIN2(count - off, 4U - comp_start);
            const uint8_t comps = (uint8_t)CLAMP(comp_start + chunk, 1U, 4U);
            pvr_gs_add_slot(tbl, sloc, comps, btype, INTERP_MODE_SMOOTH);
            off += chunk;
         }
         continue;
      }
      const uint8_t comps = num_slots > 1U
         ? 4U
         : (uint8_t)CLAMP(
              var->data.location_frac + MAX2(glsl_get_components(leaf), 1U),
              1U, 4U);
      for (unsigned s = 0U; s < MAX2(num_slots, 1U); s++) {
         const gl_varying_slot sloc = loc + s;
         enum glsl_interp_mode interp = var->data.interpolation;
         if (fs_nir) {
            nir_variable *fin =
               nir_find_variable_with_location(fs_nir, nir_var_shader_in, sloc);
            if (fin && fin->data.interpolation != INTERP_MODE_NONE)
               interp = fin->data.interpolation;
         }
         if (sloc == VARYING_SLOT_PRIMITIVE_ID ||
             btype == GLSL_TYPE_INT || btype == GLSL_TYPE_UINT)
            interp = INTERP_MODE_FLAT;
         else if (interp == INTERP_MODE_NONE)
            interp = INTERP_MODE_SMOOTH;
         pvr_gs_add_slot(tbl, sloc, comps, btype, interp);
      }
   }
   if (gs_nir->xfb_info) {
      const nir_xfb_info *xfb = gs_nir->xfb_info;
      for (uint32_t i = 0U; i < xfb->output_count; i++) {
         const nir_xfb_output_info *out = &xfb->outputs[i];
         if (!out->component_mask || xfb->buffer_to_stream[out->buffer] != 0U)
            continue;
         if (!pvr_gs_find_slot(tbl, out->location)) {
            const uint8_t comps = (uint8_t)CLAMP(util_last_bit(out->component_mask), 1U, 4U);
            pvr_gs_add_slot(tbl, out->location, comps, GLSL_TYPE_FLOAT, INTERP_MODE_NONE);
         }
      }
   }
   pvr_gs_finalize_slot_table(tbl);
}

static void
pvr_gs_setup_stream_xfb(const nir_shader *gs_nir,
                        struct pvr_volcanic_pipeline *pipeline,
                        const struct pvr_gs_slot_table *gs_out,
                        struct pvr_gs_slot_table *stream_tables)
{
   const nir_xfb_info *xfb = gs_nir->xfb_info;
   if (!xfb)
      return;

   u_foreach_bit (b, xfb->buffers_written) {
      if (b >= PVR_XFB_MAX_BUFFERS)
         continue;
      const uint8_t s = xfb->buffer_to_stream[b];
      if (s < PVR_VOLCANIC_XFB_MAX_STREAMS) {
         pipeline->graphics.gs_xfb_streams_written |= BITFIELD_BIT(s);
         pipeline->graphics.gs_xfb_buffers[s] |= BITFIELD_BIT(b);
         pipeline->graphics.gs_xfb_strides[b] = xfb->buffers[b].stride;
      }
   }

   for (uint32_t s = 1U; s < PVR_VOLCANIC_XFB_MAX_STREAMS; s++) {
      if (!(xfb->streams_written & BITFIELD_BIT(s)))
         continue;
      for (uint32_t i = 0U; i < xfb->output_count; i++) {
         const nir_xfb_output_info *out = &xfb->outputs[i];
         if (!out->component_mask || out->buffer >= PVR_XFB_MAX_BUFFERS ||
             xfb->buffer_to_stream[out->buffer] != s)
            continue;
         const uint8_t comps = (uint8_t)CLAMP(util_last_bit(out->component_mask), 1U, 4U);
         pvr_gs_add_slot(&stream_tables[s], out->location, comps,
                         GLSL_TYPE_FLOAT, INTERP_MODE_NONE);
      }
      if (stream_tables[s].count == 0U)
         continue;
      pvr_gs_finalize_slot_table(&stream_tables[s]);
   }

   /* Stream zero shares the replay layout, including non-XFB varyings. */
   u_foreach_bit (s, pipeline->graphics.gs_xfb_streams_written) {
      const struct pvr_gs_slot_table *table = s ? &stream_tables[s] : gs_out;
      pipeline->graphics.gs_xfb_stream_dwords[s] = table->total_dwords;
      for (uint32_t i = 0U; i < xfb->output_count; i++) {
         const nir_xfb_output_info *out = &xfb->outputs[i];
         if (!out->component_mask || out->buffer >= PVR_XFB_MAX_BUFFERS ||
             xfb->buffer_to_stream[out->buffer] != s)
            continue;
         const struct pvr_gs_slot_info *slot =
            pvr_gs_find_slot(table, out->location);
         if (!slot || out->component_offset + util_bitcount(out->component_mask) > slot->comps ||
             pipeline->graphics.gs_xfb_output_count >= PVR_XFB_MAX_TOTAL_VARYINGS)
            continue;
         pipeline->graphics.gs_xfb_outputs[pipeline->graphics.gs_xfb_output_count++] =
            (struct pvr_volcanic_gs_xfb_output){
               .stream = (uint8_t)s,
               .buffer = (uint8_t)out->buffer,
               .src_dword = (uint16_t)(slot->offset_dw + out->component_offset),
               .dst_byte_offset = (uint16_t)out->offset,
               .num_components = (uint8_t)util_bitcount(out->component_mask),
            };
      }
   }
}

void
pvr_gs_copy_stream0_xfb_info(nir_shader *dst, const nir_shader *src)
{
   const nir_xfb_info *s = src->xfb_info;
   if (!s || !s->output_count)
      return;

   uint32_t count0 = 0U;
   for (uint32_t i = 0U; i < s->output_count; i++) {
      if (s->outputs[i].component_mask &&
          s->buffer_to_stream[s->outputs[i].buffer] == 0U)
         count0++;
   }
   if (count0 == 0U)
      return;

   nir_xfb_info *d = rzalloc_size(dst, nir_xfb_info_size(count0));
   d->streams_written = s->streams_written & BITFIELD_BIT(0);
   u_foreach_bit (b, s->buffers_written) {
      if (s->buffer_to_stream[b] == 0U) {
         d->buffers_written |= BITFIELD_BIT(b);
         d->buffer_to_stream[b] = 0U;
         d->buffers[b] = s->buffers[b];
      }
   }
   uint32_t out_idx = 0U;
   for (uint32_t i = 0U; i < s->output_count; i++) {
      if (s->outputs[i].component_mask &&
          s->buffer_to_stream[s->outputs[i].buffer] == 0U)
         d->outputs[out_idx++] = s->outputs[i];
   }
   d->output_count = out_idx;
   dst->xfb_info = d;
}

nir_def *
pvr_gs_addr_add(nir_builder *b, nir_def *base_va, nir_def *byte_off)
{
   return nir_build_addr_iadd(b, base_va, nir_address_format_2x32bit_global,
                              nir_var_mem_global, byte_off);
}

nir_def *
pvr_gs_addr_add_imm(nir_builder *b, nir_def *base_va, uint32_t byte_off)
{
   return byte_off ? pvr_gs_addr_add(b, base_va, nir_imm_int(b, byte_off))
                   : base_va;
}

nir_def *
pvr_gs_load_u32(nir_builder *b, nir_def *base_va, uint32_t byte_off)
{
   return nir_load_global_2x32(b, 1, 32, pvr_gs_addr_add_imm(b, base_va, byte_off),
                               .align_mul = 4);
}

nir_def *
pvr_gs_load_u64(nir_builder *b, nir_def *base_va, uint32_t byte_off)
{
   return nir_load_global_2x32(b, 2, 32, pvr_gs_addr_add_imm(b, base_va, byte_off),
                               .align_mul = 4);
}

nir_def *
pvr_gs_load_va_preamble(nir_builder *b, uint32_t sh_start)
{
   return nir_load_preamble(b, 2, 32, .base = sh_start);
}

bool
pvr_gs_rewrite_vs_intrinsics(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_gs_vs_rewrite_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id:
      nir_def_replace(&intr->def, ctx->v_idx);
      return true;
   case nir_intrinsic_load_vertex_id_zero_base:
      nir_def_replace(&intr->def, nir_isub(b, ctx->v_idx, ctx->base_v));
      return true;
   case nir_intrinsic_load_base_vertex:
      nir_def_replace(&intr->def, ctx->base_v);
      return true;
   case nir_intrinsic_load_instance_id:
      nir_def_replace(&intr->def, nir_iadd(b, ctx->first_inst, ctx->inst_idx));
      return true;
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, ctx->first_inst);
      return true;
   case nir_intrinsic_load_draw_id:
      nir_def_replace(&intr->def, ctx->draw_id);
      return true;

   case nir_intrinsic_load_input: {
      const unsigned loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      if (loc < VERT_ATTRIB_GENERIC0 ||
          loc >= VERT_ATTRIB_GENERIC0 + PVR_VOLCANIC_MAX_VERTEX_ATTRIBS) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      const uint32_t vk_loc = loc - VERT_ATTRIB_GENERIC0;
      const struct pvr_volcanic_pipeline *pipe = ctx->pipeline;
      int attr_idx = -1;
      for (uint32_t a = 0U; a < pipe->graphics.vertex_attrib_count; a++) {
         if (pipe->graphics.vertex_attribs[a].location == vk_loc) {
            attr_idx = (int)a;
            break;
         }
      }
      if (attr_idx < 0) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }

      const uint32_t binding = pipe->graphics.vertex_attribs[attr_idx].binding;
      const uint32_t attr_off = pipe->graphics.vertex_attribs[attr_idx].offset;
      VkVertexInputRate rate = VK_VERTEX_INPUT_RATE_VERTEX;
      uint32_t divisor = 1U;
      for (uint32_t bi = 0U; bi < pipe->graphics.vertex_binding_count; bi++) {
         if (pipe->graphics.vertex_bindings[bi].binding == binding) {
            rate = pipe->graphics.vertex_bindings[bi].input_rate;
            divisor = pipe->graphics.vertex_bindings[bi].divisor;
            break;
         }
      }
      if (binding >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }

      const uint32_t base_vbos_off = ctx->vbos_param_off
         ? ctx->vbos_param_off
         : (uint32_t)offsetof(struct pvr_volcanic_gs_params, vbos);
      const uint32_t vbo_off =
         base_vbos_off +
         binding * (uint32_t)sizeof(struct pvr_volcanic_gs_vbo_desc);
      nir_def *vbo_addr = pvr_gs_load_u64(b, ctx->params_va, vbo_off);
      nir_def *vbo_stride = pvr_gs_load_u32(b, ctx->params_va, vbo_off + 8U);
      nir_def *vbo_size = pvr_gs_load_u32(b, ctx->params_va, vbo_off + 12U);

      nir_def *elem_idx;
      if (rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
         if (divisor == 0U)
            elem_idx = ctx->first_inst;
         else if (divisor == 1U)
            elem_idx = nir_iadd(b, ctx->first_inst, ctx->inst_idx);
         else
            elem_idx = nir_iadd(b, ctx->first_inst, nir_udiv_imm(b, ctx->inst_idx, divisor));
      } else {
         elem_idx = ctx->v_idx;
      }

      nir_def *base_byte = nir_iadd_imm(b, nir_imul(b, elem_idx, vbo_stride), attr_off);
      nir_def *has_vbo =
         nir_ine_imm(b, nir_ior(b, nir_channel(b, vbo_addr, 0), nir_channel(b, vbo_addr, 1)), 0U);

      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         nir_def *c_off = nir_iadd_imm(b, base_byte, (comp + c) * 4U);
         nir_def *in_bounds =
            nir_iand(b, has_vbo, nir_ult(b, c_off, vbo_size));
         nir_variable *tmp = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
         nir_store_var(b, tmp, nir_imm_int(b, 0), 1);
         nir_push_if(b, in_bounds);
         nir_def *addr = pvr_gs_addr_add(b, vbo_addr, c_off);
         nir_def *val = nir_load_global_2x32(b, 1, 32, addr, .align_mul = 4);
         nir_store_var(b, tmp, val, 1);
         nir_pop_if(b, NULL);
         chans[c] = nir_load_var(b, tmp);
      }
      nir_def *res = nir_vec(b, chans, ncomps);
      nir_def_replace(&intr->def, res);
      return true;
   }

   case nir_intrinsic_store_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->vs_to_gs, loc);
      if (slot) {
         const unsigned comp = nir_intrinsic_component(intr);
         const unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *src = intr->src[0].ssa;
         nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
         nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U),
                                         slot->offset_dw + comp);
         nir_def *vtx_base = nir_imul_imm(b, ctx->k_idx, ctx->vs_to_gs->total_dwords);
         u_foreach_bit (c, wmask) {
            if (nir_src_is_const(*nir_get_io_offset_src(intr)) &&
                nir_src_as_uint(*nir_get_io_offset_src(intr)) == 0U &&
                comp + c >= slot->comps)
               continue;
            nir_def *idx = nir_iadd_imm(b, nir_iadd(b, vtx_base, slot_dw), c);
            nir_def *val = nir_channel(b, src, c);
            if (val->bit_size != 32)
               val = nir_u2u32(b, val);
            if (ctx->vs_out_global_va) {
               nir_def *addr = pvr_gs_addr_add(b, ctx->vs_out_global_va,
                                               nir_ishl_imm(b, idx, 2U));
               nir_store_global_2x32(b, val, addr, .write_mask = 1,
                                     .access = ACCESS_COHERENT, .align_mul = 4);
            } else {
               nir_deref_instr *base_deref = nir_build_deref_var(b, ctx->vs_out_var);
               if (ctx->vs_out_patch)
                  base_deref = nir_build_deref_array(b, base_deref, ctx->vs_out_patch);
               nir_deref_instr *elem = nir_build_deref_array(b, base_deref, idx);
               nir_store_deref(b, elem, val, 1);
            }
         }
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

static void
pvr_gs_emit_store_vertex(nir_builder *b,
                         nir_variable *src_arr,
                         nir_def *out_vbo_va,
                         nir_def *vtx_index,
                         uint32_t out_dwords)
{
   nir_def *vtx_byte_off = nir_imul_imm(b, vtx_index, out_dwords * 4U);
   nir_def *vtx_addr = pvr_gs_addr_add(b, out_vbo_va, vtx_byte_off);
   nir_deref_instr *arr_deref = nir_build_deref_var(b, src_arr);
   for (uint32_t d = 0U; d < out_dwords; d++) {
      nir_deref_instr *elem = nir_build_deref_array_imm(b, arr_deref, d);
      nir_def *val = nir_load_deref(b, elem);
      nir_store_global_2x32(b, val, pvr_gs_addr_add_imm(b, vtx_addr, d * 4U),
                            .write_mask = 1, .access = ACCESS_COHERENT,
                            .align_mul = 4);
   }
}

static void
pvr_gs_copy_vertex_var(nir_builder *b,
                       nir_variable *dst_arr,
                       nir_variable *src_arr,
                       uint32_t out_dwords)
{
   nir_deref_instr *dst_deref = nir_build_deref_var(b, dst_arr);
   nir_deref_instr *src_deref = nir_build_deref_var(b, src_arr);
   for (uint32_t d = 0U; d < out_dwords; d++) {
      nir_def *val = nir_load_deref(b, nir_build_deref_array_imm(b, src_deref, d));
      nir_store_deref(b, nir_build_deref_array_imm(b, dst_deref, d), val, 1);
   }
}

static void
pvr_gs_emit_stream_prim(nir_builder *b,
                        struct pvr_gs_body_rewrite_ctx *ctx,
                        uint32_t s)
{
   const uint32_t out_dw = ctx->stream_out[s]->total_dwords;
   nir_variable *cur_var = ctx->stream_cur_var[s];
   nir_variable *prev0_var = ctx->stream_prev0_var[s];
   nir_variable *prev1_var = ctx->stream_prev1_var[s];
   nir_variable *strip_len_var = ctx->stream_strip_len_var[s];
   nir_def *vbo_va = ctx->stream_vbo_va[s];
   nir_variable *count = ctx->stream_count[s];
   nir_def *end = nir_load_var(b, count);
   nir_def *base = nir_iadd(b, ctx->slot_base, end);

   if (ctx->output_prim == MESA_PRIM_POINTS) {
      nir_store_var(b, count, nir_iadd_imm(b, end, 1U), 1);
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va, base, out_dw);
   } else if (ctx->output_prim == MESA_PRIM_LINE_STRIP) {
      nir_def *slen = nir_load_var(b, strip_len_var);
      nir_push_if(b, nir_uge_imm(b, slen, 1U));
      nir_store_var(b, count, nir_iadd_imm(b, end, 2U), 1);
      pvr_gs_emit_store_vertex(b, prev0_var, vbo_va, base, out_dw);
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va,
                               nir_iadd_imm(b, base, 1U), out_dw);
      nir_pop_if(b, NULL);
      pvr_gs_copy_vertex_var(b, prev0_var, cur_var, out_dw);
      nir_store_var(b, strip_len_var, nir_iadd_imm(b, slen, 1U), 1);
   } else if (ctx->output_prim == MESA_PRIM_TRIANGLE_STRIP) {
      nir_def *slen = nir_load_var(b, strip_len_var);
      nir_push_if(b, nir_uge_imm(b, slen, 2U));
      nir_store_var(b, count, nir_iadd_imm(b, end, 3U), 1);
      /* Keep the first (provoking) vertex while alternating winding. */
      nir_def *odd = nir_iand_imm(b, slen, 1U);
      pvr_gs_emit_store_vertex(b, prev0_var, vbo_va, base, out_dw);
      pvr_gs_emit_store_vertex(b, prev1_var, vbo_va,
                               nir_iadd(b, nir_iadd_imm(b, base, 1), odd), out_dw);
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va,
                               nir_isub(b, nir_iadd_imm(b, base, 2), odd), out_dw);
      nir_pop_if(b, NULL);
      pvr_gs_copy_vertex_var(b, prev0_var, prev1_var, out_dw);
      pvr_gs_copy_vertex_var(b, prev1_var, cur_var, out_dw);
      nir_store_var(b, strip_len_var, nir_iadd_imm(b, slen, 1U), 1);
   }
}

static bool
pvr_gs_rewrite_gs_intrinsics(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_gs_body_rewrite_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&intr->def, ctx->prim_id);
      return true;
   case nir_intrinsic_load_invocation_id:
      nir_def_replace(&intr->def, ctx->invocation_id);
      return true;

   case nir_intrinsic_load_per_vertex_input: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->vs_to_gs, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      nir_def *vtx_idx = intr->src[0].ssa;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
      nir_def *vtx_base = nir_imul_imm(b, vtx_idx, ctx->vs_to_gs->total_dwords);
      nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp);
      nir_deref_instr *base_deref = nir_build_deref_var(b, ctx->vs_out_var);
      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         if (nir_src_is_const(*nir_get_io_offset_src(intr)) &&
             nir_src_as_uint(*nir_get_io_offset_src(intr)) == 0U &&
             comp + c >= slot->comps) {
            chans[c] = nir_imm_int(b, 0);
         } else {
            nir_def *idx = nir_iadd_imm(b, nir_iadd(b, vtx_base, slot_dw), c);
            nir_def *val = nir_load_deref(b, nir_build_deref_array(b, base_deref, idx));
            if (intr->def.bit_size == 16U)
               val = nir_u2u16(b, val);
            chans[c] = val;
         }
      }
      nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
      return true;
   }

   case nir_intrinsic_store_output: {
      const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
      const gl_varying_slot loc = sem.location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned wmask = nir_intrinsic_write_mask(intr);
      nir_def *src = intr->src[0].ssa;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
      u_foreach_bit (c, wmask) {
         const uint8_t s = (sem.gs_streams >> (c * 2U)) & 0x3U;
         const struct pvr_gs_slot_table *tbl = ctx->stream_out[s];
         nir_variable *cur_var = ctx->stream_cur_var[s];
         if (!tbl || !cur_var)
            continue;
         const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(tbl, loc);
         if (!slot)
            continue;
         if (nir_src_is_const(*nir_get_io_offset_src(intr)) &&
             nir_src_as_uint(*nir_get_io_offset_src(intr)) == 0U &&
             comp + c >= slot->comps)
            continue;
         nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp);
         nir_deref_instr *base_deref = nir_build_deref_var(b, cur_var);
         nir_deref_instr *elem =
            nir_build_deref_array(b, base_deref, nir_iadd_imm(b, slot_dw, c));
         nir_def *val = nir_channel(b, src, c);
         if (val->bit_size != 32)
            val = nir_u2u32(b, val);
         nir_store_deref(b, elem, val, 1);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_end_primitive:
   case nir_intrinsic_end_primitive_with_counter: {
      const uint32_t s = nir_intrinsic_stream_id(intr);
      nir_variable *slen = s < PVR_VOLCANIC_XFB_MAX_STREAMS
                              ? ctx->stream_strip_len_var[s] : NULL;
      if (slen)
         nir_store_var(b, slen, nir_imm_int(b, 0), 1);
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_emit_vertex_with_counter: {
      const uint32_t s = nir_intrinsic_stream_id(intr);
      if (s >= PVR_VOLCANIC_XFB_MAX_STREAMS || !ctx->stream_out[s]) {
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *emitted = nir_load_var(b, ctx->emitted_verts_var);
      nir_push_if(b, nir_ult_imm(b, emitted, ctx->max_vertices));
      nir_store_var(b, ctx->emitted_verts_var, nir_iadd_imm(b, emitted, 1), 1);

      if (s > 0U) {
         nir_def *vbo_va = ctx->stream_vbo_va[s];
         nir_def *has_vbo = nir_ine_imm(
            b, nir_ior(b, nir_channel(b, vbo_va, 0), nir_channel(b, vbo_va, 1)), 0U);
         nir_push_if(b, has_vbo);
         pvr_gs_emit_stream_prim(b, ctx, s);
         nir_pop_if(b, NULL);
      } else {
         pvr_gs_emit_stream_prim(b, ctx, 0U);
      }

      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }

   default:
      return false;
   }
}

/* Both GS entry points pass the chunk-relative logical invocation ID.
 * EndPrimitive resets strip history, not the expanded vertex count.
 */
bool
pvr_gs_lower_body(nir_function_impl *impl, nir_variable *inputs,
                  const struct pvr_gs_slot_table *vs_to_gs,
                  const struct pvr_gs_slot_table *gs_out,
                  struct pvr_volcanic_pipeline *pipeline)
{
   nir_shader *shader = impl->function->shader;
   struct pvr_gs_slot_table streams[PVR_VOLCANIC_XFB_MAX_STREAMS] = { 0 };
   pvr_gs_setup_stream_xfb(shader, pipeline, gs_out, streams);
   nir_parameter args[] = {
      { .num_components = 1, .bit_size = 32 }, /* primitive ID */
      { .num_components = 1, .bit_size = 32 }, /* invocation ID */
      { .num_components = 1, .bit_size = 32 }, /* output slot */
      { .num_components = 2, .bit_size = 32 }, /* params VA */
   };
   impl->function->is_entrypoint = false;
   impl->function->num_params = ARRAY_SIZE(args);
   impl->function->params = ralloc_array(shader, nir_parameter, ARRAY_SIZE(args));
   memcpy(impl->function->params, args, sizeof(args));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *slot = nir_load_param(&b, 2);
   nir_def *params = nir_load_param(&b, 3);
   struct pvr_gs_body_rewrite_ctx ctx = {
      .vs_to_gs = vs_to_gs,
      .vs_out_var = inputs,
      .emitted_verts_var = nir_local_variable_create(impl, glsl_uint_type(), "gs_emit"),
      .prim_id = nir_load_param(&b, 0),
      .invocation_id = nir_load_param(&b, 1),
      .output_prim = shader->info.gs.output_primitive,
      .max_vertices = shader->info.gs.vertices_out,
   };
   const uint32_t width = pipeline->graphics.gs_out_verts_per_prim;
   const uint32_t capacity = ctx.max_vertices >= width
                                ? (ctx.max_vertices - width + 1) * width : 0;
   pipeline->graphics.gs_slot_capacity = capacity;
   ctx.slot_base = nir_imul_imm(&b, slot, capacity);
   nir_store_var(&b, ctx.emitted_verts_var, nir_imm_int(&b, 0), 1);
   for (unsigned s = 0; s < PVR_VOLCANIC_XFB_MAX_STREAMS; s++) {
      if (s && !streams[s].count)
         continue;
      ctx.stream_out[s] = s ? &streams[s] : gs_out;
      const uint32_t size = ctx.stream_out[s]->total_dwords;
      const struct glsl_type *type = glsl_array_type(glsl_uint_type(), size, 4);
      ctx.stream_cur_var[s] = nir_local_variable_create(impl, type, "gs_cur");
      ctx.stream_prev0_var[s] = nir_local_variable_create(impl, type, "gs_prev0");
      ctx.stream_prev1_var[s] = nir_local_variable_create(impl, type, "gs_prev1");
      ctx.stream_strip_len_var[s] = nir_local_variable_create(impl, glsl_uint_type(), "gs_slen");
      ctx.stream_count[s] = nir_local_variable_create(impl, glsl_uint_type(), "gs_count");
      nir_store_var(&b, ctx.stream_strip_len_var[s], nir_imm_int(&b, 0), 1);
      nir_store_var(&b, ctx.stream_count[s], nir_imm_int(&b, 0), 1);
      nir_deref_instr *cur = nir_build_deref_var(&b, ctx.stream_cur_var[s]);
      for (uint32_t d = 0; d < size; d++)
         nir_store_deref(&b, nir_build_deref_array_imm(&b, cur, d), nir_imm_int(&b, 0), 1);
      ctx.stream_vbo_va[s] = pvr_gs_load_u64(
         &b, params, offsetof(struct pvr_volcanic_gs_params, stream_va) + s * 8);
   }

   bool reads_primitive_id = false;
   struct util_dynarray intrs = UTIL_DYNARRAY_INIT;
   pvr_gs_collect_intrinsics(impl, &intrs);
   util_dynarray_foreach (&intrs, nir_intrinsic_instr *, intr) {
      reads_primitive_id |= (*intr)->intrinsic == nir_intrinsic_load_primitive_id;
      pvr_gs_rewrite_gs_intrinsics(&b, *intr, &ctx);
   }
   util_dynarray_fini(&intrs);

   b.cursor = nir_after_impl(impl);
   nir_def *counts = pvr_gs_load_u64(&b, params,
                                      offsetof(struct pvr_volcanic_gs_params, counts_va));
   nir_def *addr = pvr_gs_addr_add(
      &b, counts, nir_imul_imm(&b, slot, sizeof(struct pvr_volcanic_gs_counts)));
   for (unsigned s = 0; s < PVR_VOLCANIC_XFB_MAX_STREAMS; s++) {
      if (ctx.stream_count[s]) {
         nir_store_global_2x32(&b, nir_load_var(&b, ctx.stream_count[s]),
                               pvr_gs_addr_add_imm(&b, addr, s * 4),
                               .write_mask = 1, .access = ACCESS_COHERENT, .align_mul = 4);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   return reads_primitive_id;
}

static void
pvr_gs_compute_prim_vertex_indices(nir_builder *b,
                                   nir_def *prim_id,
                                   nir_def *in_topo,
                                   uint32_t k_verts,
                                   nir_def *raw_idx_out[6])
{
   for (uint32_t k = 0U; k < 6U; k++)
      raw_idx_out[k] = nir_imm_int(b, 0);

   if (k_verts == 1U) {
      raw_idx_out[0] = prim_id;
   } else if (k_verts == 2U) {
      nir_def *is_strip = nir_ieq_imm(b, in_topo, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP);
      nir_def *list_base = nir_imul_imm(b, prim_id, 2U);
      raw_idx_out[0] = nir_bcsel(b, is_strip, prim_id, list_base);
      raw_idx_out[1] = nir_iadd_imm(b, raw_idx_out[0], 1U);
   } else if (k_verts == 3U) {
      nir_def *is_strip = nir_ieq_imm(b, in_topo, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
      nir_def *is_fan = nir_ieq_imm(b, in_topo, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);
      nir_def *is_odd = nir_ine_imm(b, nir_iand_imm(b, prim_id, 1U), 0U);
      nir_def *list_base = nir_imul_imm(b, prim_id, 3U);

      nir_def *strip0 = nir_bcsel(b, is_odd, nir_iadd_imm(b, prim_id, 1U), prim_id);
      nir_def *strip1 = nir_bcsel(b, is_odd, prim_id, nir_iadd_imm(b, prim_id, 1U));
      nir_def *strip2 = nir_iadd_imm(b, prim_id, 2U);

      raw_idx_out[0] = nir_bcsel(b, is_strip, strip0,
                          nir_bcsel(b, is_fan, nir_imm_int(b, 0), list_base));
      raw_idx_out[1] = nir_bcsel(b, is_strip, strip1,
                          nir_bcsel(b, is_fan, nir_iadd_imm(b, prim_id, 1U),
                                    nir_iadd_imm(b, list_base, 1U)));
      raw_idx_out[2] = nir_bcsel(b, is_strip, strip2,
                          nir_bcsel(b, is_fan, nir_iadd_imm(b, prim_id, 2U),
                                    nir_iadd_imm(b, list_base, 2U)));
   } else if (k_verts == 4U) {
      nir_def *is_strip =
         nir_ieq_imm(b, in_topo, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY);
      nir_def *base = nir_bcsel(b, is_strip, prim_id, nir_imul_imm(b, prim_id, 4U));
      for (uint32_t k = 0U; k < 4U; k++)
         raw_idx_out[k] = nir_iadd_imm(b, base, k);
   } else if (k_verts == 6U) {
      nir_def *is_strip =
         nir_ieq_imm(b, in_topo, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY);
      nir_def *list_base = nir_imul_imm(b, prim_id, 6U);
      nir_def *strip_base = nir_imul_imm(b, prim_id, 2U);
      for (uint32_t k = 0U; k < 6U; k++) {
         raw_idx_out[k] =
            nir_bcsel(b, is_strip, nir_iadd_imm(b, strip_base, k),
                      nir_iadd_imm(b, list_base, k));
      }
   }
}

nir_def *
pvr_gs_fetch_vertex_index(nir_builder *b,
                          nir_def *raw_idx,
                          nir_def *first_v,
                          nir_def *vertex_offset,
                          nir_def *index_buf_va,
                          nir_def *index_type,
                          nir_def *prim_restart,
                          nir_def *index_count,
                          nir_variable *valid_var)
{
   nir_variable *res_var = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_store_var(b, res_var, nir_iadd(b, first_v, raw_idx), 1);

   nir_push_if(b, nir_ine_imm(b, index_type, 0U));
   nir_def *ib_idx = nir_iadd(b, first_v, raw_idx);
   nir_push_if(b, nir_uge(b, ib_idx, index_count));
   nir_store_var(b, valid_var, nir_imm_false(b), 1);
   nir_push_else(b, NULL);

   nir_variable *loaded = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_variable *restart_val = nir_local_variable_create(b->impl, glsl_uint_type(), NULL);
   nir_store_var(b, loaded, nir_imm_int(b, 0), 1);
   nir_store_var(b, restart_val, nir_imm_int(b, 0xffffffffU), 1);

   /* index_type: 1=UINT16, 2=UINT32, 3=UINT8 */
   nir_push_if(b, nir_ieq_imm(b, index_type, 1U));
   {
      nir_def *byte_off = nir_ishl_imm(b, ib_idx, 1U);
      nir_def *dw_off = nir_iand_imm(b, byte_off, ~3U);
      nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, byte_off, 2U), 3U);
      nir_def *dw = nir_load_global_2x32(b, 1, 32,
                                         pvr_gs_addr_add(b, index_buf_va, dw_off),
                                         .align_mul = 4);
      nir_store_var(b, loaded, nir_iand_imm(b, nir_ushr(b, dw, shift), 0xffffU), 1);
      nir_store_var(b, restart_val, nir_imm_int(b, 0xffffU), 1);
   }
   nir_push_else(b, NULL);
   nir_push_if(b, nir_ieq_imm(b, index_type, 2U));
   {
      nir_def *byte_off = nir_ishl_imm(b, ib_idx, 2U);
      nir_def *dw = nir_load_global_2x32(b, 1, 32,
                                         pvr_gs_addr_add(b, index_buf_va, byte_off),
                                         .align_mul = 4);
      nir_store_var(b, loaded, dw, 1);
      nir_store_var(b, restart_val, nir_imm_int(b, 0xffffffffU), 1);
   }
   nir_push_else(b, NULL);
   {
      nir_def *dw_off = nir_iand_imm(b, ib_idx, ~3U);
      nir_def *shift = nir_ishl_imm(b, nir_iand_imm(b, ib_idx, 3U), 3U);
      nir_def *dw = nir_load_global_2x32(b, 1, 32,
                                         pvr_gs_addr_add(b, index_buf_va, dw_off),
                                         .align_mul = 4);
      nir_store_var(b, loaded, nir_iand_imm(b, nir_ushr(b, dw, shift), 0xffU), 1);
      nir_store_var(b, restart_val, nir_imm_int(b, 0xffU), 1);
   }
   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   nir_def *idx_val = nir_load_var(b, loaded);
   nir_def *is_restart =
      nir_iand(b, nir_ine_imm(b, prim_restart, 0U),
               nir_ieq(b, idx_val, nir_load_var(b, restart_val)));
   nir_push_if(b, is_restart);
   nir_store_var(b, valid_var, nir_imm_false(b), 1);
   nir_push_else(b, NULL);
   nir_store_var(b, res_var, nir_iadd(b, idx_val, vertex_offset), 1);
   nir_pop_if(b, NULL);

   nir_pop_if(b, NULL);
   nir_pop_if(b, NULL);

   return nir_load_var(b, res_var);
}

nir_shader *
pvr_gs_build_post_gs_vs(pco_ctx *ctx,
                        struct pvr_volcanic_pipeline *pipeline,
                        const struct pvr_gs_slot_table *gs_out,
                        const nir_shader *gs_nir,
                        void *mem_ctx,
                        uint32_t out_va_sh_start)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_post_gs_vs");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.clip_distance_array_size = gs_nir->info.clip_distance_array_size;
   b.shader->info.cull_distance_array_size = gs_nir->info.cull_distance_array_size;

   nir_def *out_vbo_va = pvr_gs_load_va_preamble(&b, out_va_sh_start);
   nir_def *vtx_id = nir_load_vertex_id(&b);
   nir_def *vtx_byte_off = nir_imul_imm(&b, vtx_id, gs_out->total_dwords * 4U);
   nir_def *vtx_addr = pvr_gs_addr_add(&b, out_vbo_va, vtx_byte_off);

   for (uint32_t i = 0U; i < gs_out->count; i++) {
      const struct pvr_gs_slot_info *slot = &gs_out->slots[i];
      if (gs_nir->info.stage == MESA_SHADER_GEOMETRY &&
          slot->location == VARYING_SLOT_VIEWPORT)
         pipeline->graphics.gs_viewport_dw_plus_one = slot->offset_dw + 1;

      nir_variable *ovar = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_vector_type(slot->base_type, slot->comps), NULL);
      ovar->data.location = slot->location;
      ovar->data.interpolation = slot->interp;

      nir_def *vec = nir_load_global_2x32(
         &b, slot->comps, 32,
         pvr_gs_addr_add_imm(&b, vtx_addr, slot->offset_dw * 4U),
         .access = ACCESS_COHERENT, .align_mul = 4);
      nir_store_var(&b, ovar, vec, BITFIELD_MASK(slot->comps));
      b.shader->info.outputs_written |= BITFIELD64_BIT(slot->location);
   }

   return b.shader;
}

VkResult
pvr_volcanic_build_gs_shaders(struct pvr_device *device,
                              struct pvr_volcanic_pipeline *pipeline,
                              const VkGraphicsPipelineCreateInfo *info,
                              nir_shader *vs_nir,
                              nir_shader *gs_nir,
                              nir_shader *fs_nir,
                              bool vs_robust,
                              bool gs_robust,
                              const VkAllocationCallbacks *allocator,
                              void *mem_ctx,
                              nir_shader **post_gs_vs_out,
                              pco_data *post_gs_vs_data_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t k_verts = pvr_gs_input_prim_verts(gs_nir->info.gs.input_primitive);
   VkPrimitiveTopology out_topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   if (k_verts == 0U ||
       !pvr_gs_output_prim_info(gs_nir->info.gs.output_primitive,
                                &out_topo, &pipeline->graphics.gs_out_verts_per_prim)) {
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "pvr/volcanic: unsupported GS primitive layout (in=%u out=%u)",
                       gs_nir->info.gs.input_primitive,
                       gs_nir->info.gs.output_primitive);
   }

   const uint32_t invocations = CLAMP(gs_nir->info.gs.invocations, 1U, 32U);

   /* Preprocess GS IO so per-vertex inputs & outputs are canonical intrinsics. */
   NIR_PASS(_, gs_nir, nir_lower_returns);
   NIR_PASS(_, gs_nir, nir_lower_system_values);
   /* An output can be read to construct another captured varying. */
   NIR_PASS(_, gs_nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(gs_nir), nir_var_shader_out);
   NIR_PASS(_, gs_nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, gs_nir, nir_split_var_copies);
   NIR_PASS(_, gs_nir, nir_lower_var_copies);
   NIR_PASS(_, gs_nir, nir_split_per_member_structs);
   NIR_PASS(_, gs_nir, nir_lower_clip_cull_distance_to_vec4s);
   NIR_PASS(_, gs_nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            pvr_gs_type_size_vec4,
            nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, gs_nir, nir_opt_dce);
   nir_shader_gather_info(gs_nir, nir_shader_get_entrypoint(gs_nir));
   if (!gs_nir->xfb_info)
      nir_gather_xfb_info_from_intrinsics(gs_nir);

   struct pvr_gs_slot_table vs_to_gs;
   struct pvr_gs_slot_table gs_out;
   pvr_gs_collect_vs_to_gs_slots(gs_nir, &vs_to_gs);
   pvr_gs_collect_gs_out_slots(gs_nir, fs_nir, &gs_out);
   NIR_PASS(_, gs_nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);

   /* Preprocess VS and unpack all Vulkan vertex attribute formats via PCO PVI. */
   pco_data vs_pvi_data = {
      .common = {
         .robust_buffer_access = vs_robust,
      },
   };
   for (uint32_t a = 0U; a < pipeline->graphics.vertex_attrib_count; a++) {
      const uint32_t loc = pipeline->graphics.vertex_attribs[a].location;
      if (loc >= PVR_VOLCANIC_MAX_VERTEX_ATTRIBS)
         continue;
      const enum pipe_format pfmt =
         vk_format_to_pipe_format(pipeline->graphics.vertex_attribs[a].format);
      if (pfmt != PIPE_FORMAT_NONE)
         vs_pvi_data.vs.attrib_formats[VERT_ATTRIB_GENERIC0 + loc] = pfmt;
   }
   NIR_PASS(_, vs_nir, nir_lower_returns);
   NIR_PASS(_, vs_nir, nir_lower_system_values);
   NIR_PASS(_, vs_nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, vs_nir, nir_split_var_copies);
   NIR_PASS(_, vs_nir, nir_lower_var_copies);
   NIR_PASS(_, vs_nir, nir_split_per_member_structs);
   NIR_PASS(_, vs_nir, nir_lower_clip_cull_distance_to_vec4s);
   NIR_PASS(_, vs_nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            pvr_gs_type_size_vec4,
            nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, vs_nir, nir_opt_dce);
   pco_lower_vertex_inputs(vs_nir, &vs_pvi_data);
   NIR_PASS(_, vs_nir, nir_opt_dce);
   NIR_PASS(_, vs_nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);

   /* Build unified fused VS+GS compute shader (64 threads/workgroup). */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_gs_cs");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.workgroup_size_variable = false;
   b.shader->info.api_subgroup_size = gs_nir->info.api_subgroup_size;

   /* Declare shared array holding VS outputs for all K vertices of this prim. */
   const uint32_t vs_arr_len = MAX2(k_verts * vs_to_gs.total_dwords, 4U);
   nir_variable *cs_vs_out_var = nir_variable_create(
      b.shader, nir_var_shader_temp,
      glsl_array_type(glsl_uint_type(), vs_arr_len, 4U), "gs_vs_out");
   nir_variable *vs_placeholder = nir_variable_create(
      vs_nir, nir_var_shader_temp,
      glsl_array_type(glsl_uint_type(), vs_arr_len, 4U), "vs_out_ph");
   nir_variable *gs_placeholder = nir_variable_create(
      gs_nir, nir_var_shader_temp,
      glsl_array_type(glsl_uint_type(), vs_arr_len, 4U), "gs_in_ph");

   /* Give vs_nir function parameters so nir_inline_function_impl binds them. */
   nir_function_impl *vs_impl = nir_shader_get_entrypoint(vs_nir);
   nir_function *vs_fn = vs_impl->function;
   vs_fn->is_entrypoint = false;
   nir_parameter vs_param_specs[7] = {
      { .num_components = 2, .bit_size = 32 }, /* 0: params_va (2x32) */
      { .num_components = 1, .bit_size = 32 }, /* 1: v_idx */
      { .num_components = 1, .bit_size = 32 }, /* 2: base_v */
      { .num_components = 1, .bit_size = 32 }, /* 3: inst_idx */
      { .num_components = 1, .bit_size = 32 }, /* 4: first_inst */
      { .num_components = 1, .bit_size = 32 }, /* 5: draw_id */
      { .num_components = 1, .bit_size = 32 }, /* 6: k_idx */
   };
   vs_fn->num_params = ARRAY_SIZE(vs_param_specs);
   vs_fn->params = ralloc_array(vs_nir, nir_parameter, vs_fn->num_params);
   memcpy(vs_fn->params, vs_param_specs, sizeof(vs_param_specs));

   {
      nir_builder vb = nir_builder_at(nir_before_impl(vs_impl));
      struct pvr_gs_vs_rewrite_ctx rctx = {
         .pipeline = pipeline,
         .vs_to_gs = &vs_to_gs,
         .vs_out_var = vs_placeholder,
         .params_va = nir_load_param(&vb, 0),
         .v_idx = nir_load_param(&vb, 1),
         .base_v = nir_load_param(&vb, 2),
         .inst_idx = nir_load_param(&vb, 3),
         .first_inst = nir_load_param(&vb, 4),
         .draw_id = nir_load_param(&vb, 5),
         .k_idx = nir_load_param(&vb, 6),
      };
      struct util_dynarray vs_intrs = UTIL_DYNARRAY_INIT;
      pvr_gs_collect_intrinsics(vs_impl, &vs_intrs);
      util_dynarray_foreach (&vs_intrs, nir_intrinsic_instr *, intr_ptr) {
         pvr_gs_rewrite_vs_intrinsics(&vb, *intr_ptr, &rctx);
      }
      util_dynarray_fini(&vs_intrs);
      nir_progress(true, vs_impl, nir_metadata_none);
   }

   /* Lower the GS once before inlining it into the dispatch. */
   nir_function_impl *gs_impl = nir_shader_get_entrypoint(gs_nir);
   pvr_gs_lower_body(gs_impl, gs_placeholder, &vs_to_gs, &gs_out, pipeline);

   /* Emit gs_cs entrypoint body. */
   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *index_buf_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, index_buf_va));
   nir_def *first_prim =
      pvr_gs_load_u32(&b, params_va, offsetof(struct pvr_volcanic_gs_params, first_prim));
   nir_def *instance_offset =
      pvr_gs_load_u32(&b, params_va, offsetof(struct pvr_volcanic_gs_params, instance_offset));
   nir_def *prim_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, prim_count));
   nir_def *total_work =
      pvr_gs_load_u32(&b, params_va, offsetof(struct pvr_volcanic_gs_params, slot_count));
   nir_def *first_v =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, first_vertex_or_index));
   nir_def *vertex_offset =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, vertex_offset));
   nir_def *first_inst =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, first_instance));
   nir_def *in_topo =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, input_topology));
   nir_def *index_type =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, index_type));
   nir_def *prim_restart =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, prim_restart));
   nir_def *index_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, index_count));
   nir_def *draw_id =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, draw_id));

   nir_push_if(&b, nir_ult(&b, gid, total_work));
   {
      nir_def *inv_id = invocations > 1U ? nir_umod_imm(&b, gid, invocations) : nir_imm_int(&b, 0);
      nir_def *pi = invocations > 1U ? nir_udiv_imm(&b, gid, invocations) : gid;
      pi = nir_iadd(&b, first_prim, pi);
      nir_def *prim_id = nir_umod(&b, pi, prim_count);
      nir_def *inst_idx = nir_iadd(&b, instance_offset, nir_udiv(&b, pi, prim_count));
      nir_def *base_v = nir_bcsel(&b, nir_ine_imm(&b, index_type, 0U), vertex_offset, first_v);

      nir_def *raw_idx[6];
      pvr_gs_compute_prim_vertex_indices(&b, prim_id, in_topo, k_verts, raw_idx);

      nir_variable *valid_var = nir_local_variable_create(b.impl, glsl_bool_type(), "gs_valid");
      nir_store_var(&b, valid_var, nir_imm_true(&b), 1);

      nir_def *v_idx[6] = { NULL };
      for (uint32_t k = 0U; k < k_verts; k++) {
         v_idx[k] = pvr_gs_fetch_vertex_index(&b, raw_idx[k], first_v, vertex_offset,
                                              index_buf_va, index_type, prim_restart,
                                              index_count, valid_var);
      }

      nir_push_if(&b, nir_load_var(&b, valid_var));
      {
         struct hash_table *vs_remap = _mesa_pointer_hash_table_create(mem_ctx);
         struct hash_table *gs_remap = _mesa_pointer_hash_table_create(mem_ctx);
         _mesa_hash_table_insert(vs_remap, vs_placeholder, cs_vs_out_var);
         _mesa_hash_table_insert(gs_remap, gs_placeholder, cs_vs_out_var);

         for (uint32_t k = 0U; k < k_verts; k++) {
            nir_def *vs_args[7] = {
               params_va, v_idx[k], base_v, inst_idx, first_inst, draw_id,
               nir_imm_int(&b, k),
            };
            nir_inline_function_impl(&b, vs_impl, vs_args, vs_remap);
         }

         nir_def *gs_args[] = { prim_id, inv_id, gid, params_va };
         nir_inline_function_impl(&b, gs_impl, gs_args, gs_remap);
      }
      nir_push_else(&b, NULL);
      {
         /* Zero stream-0 count for invalid/primitive-restart slots so GPU-side
          * compaction and CB resubmission never rely on a CPU memset.
          */
         nir_def *counts =
            pvr_gs_load_u64(&b, params_va,
                            (uint32_t)offsetof(struct pvr_volcanic_gs_params, counts_va));
         nir_def *c_addr =
            pvr_gs_addr_add(&b, counts,
                            nir_imul_imm(&b, gid, sizeof(struct pvr_volcanic_gs_counts)));
         nir_store_global_2x32(&b, nir_imm_int(&b, 0U), c_addr,
                               .write_mask = 0x1, .access = ACCESS_COHERENT, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   b.shader->num_uniforms = MAX2(vs_nir->num_uniforms, gs_nir->num_uniforms);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   /* Compile unified compute shader into an internal Volcanic compute pipeline. */
   pco_data cs_data = {
      .common = {
         .robust_buffer_access = vs_robust || gs_robust,
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   VkResult res = pvr_volcanic_compile_compute_nir_ex(
      device, pipeline->layout,
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_GEOMETRY_BIT,
      b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, allocator, mem_ctx,
      &pipeline->graphics.gs_cs_pipeline);
   if (res != VK_SUCCESS)
      return res;

   /* Build passthrough post-GS vertex shader feeding the hardware rasterizer. */
   nir_shader *post_vs =
      pvr_gs_build_post_gs_vs(ctx, pipeline, &gs_out, gs_nir, mem_ctx, 0);

   pipeline->graphics.has_gs = true;
   pipeline->graphics.gs_input_topology = pipeline->graphics.topology;
   pipeline->graphics.gs_output_topology = out_topo;
   pipeline->graphics.topology = out_topo;
   pipeline->graphics.gs_invocations = invocations;
   pipeline->graphics.gs_out_dwords = gs_out.total_dwords;
   pipeline->graphics.vs_gs_out_va_start = 0;
   pipeline->graphics.vs_gs_out_va_count = 2U;

   memset(post_gs_vs_data_out, 0, sizeof(*post_gs_vs_data_out));
   post_gs_vs_data_out->common.robust_buffer_access = gs_robust;
   post_gs_vs_data_out->common.preamble = (pco_range){
      .start = 0U,
      .count = 2U,
   };
   post_gs_vs_data_out->common.shareds = 2U;
   *post_gs_vs_out = post_vs;
   return VK_SUCCESS;
}

static_assert(sizeof(struct pvr_volcanic_gs_compact_params) == 64U,
              "pvr_volcanic_gs_compact_params must be cache-line aligned");
static_assert(offsetof(struct pvr_volcanic_dce_indexed_draw_data, index_buffer_va) == 0U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, index_buffer_size) == 8U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, index_type) == 12U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, index_count) == 16U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, instance_count) == 20U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, first_index) == 24U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, vertex_offset) == 28U &&
                 offsetof(struct pvr_volcanic_dce_indexed_draw_data, first_instance) == 32U &&
                 sizeof(struct pvr_volcanic_dce_indexed_draw_data) == 40U,
              "pvr_volcanic_dce_indexed_draw_data layout mismatch");

static nir_def *
pvr_gs_sh_load_dw(nir_builder *b, nir_variable *sh_var, nir_def *dw_idx)
{
   nir_deref_instr *base = nir_build_deref_var(b, sh_var);
   return nir_load_deref(b, nir_build_deref_array(b, base, dw_idx));
}

static void
pvr_gs_sh_store_dw(nir_builder *b,
                   nir_variable *sh_var,
                   nir_def *dw_idx,
                   nir_def *val)
{
   nir_deref_instr *base = nir_build_deref_var(b, sh_var);
   nir_store_deref(b, nir_build_deref_array(b, base, dw_idx), val, 1);
}

static void
pvr_gs_lower_temp_vars(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_temp, 256);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp, NULL);
}

static nir_def *
pvr_gs_load_clamped_count(nir_builder *b,
                          nir_def *counts_va,
                          nir_def *slot,
                          nir_def *capacity,
                          nir_def *width)
{
   nir_def *c_addr =
      pvr_gs_addr_add(b, counts_va,
                      nir_imul_imm(b, slot, sizeof(struct pvr_volcanic_gs_counts)));
   nir_def *raw = nir_load_global_2x32(b, 1, 32, c_addr,
                                       .access = ACCESS_COHERENT, .align_mul = 4);
   nir_def *clamped = nir_umin(b, raw, capacity);
   nir_def *valid_w = nir_ugt_imm(b, width, 0U);
   nir_def *safe_w = nir_bcsel(b, valid_w, width, nir_imm_int(b, 1U));
   nir_def *aligned = nir_isub(b, clamped, nir_umod(b, clamped, safe_w));
   return nir_bcsel(b, valid_w, aligned, nir_imm_int(b, 0U));
}

static void
pvr_gs_emit_write_draw_cmd(nir_builder *b,
                           nir_def *draw_cmd_va,
                           nir_def *ibo_va,
                           nir_def *ibo_size_bytes,
                           nir_def *idx_cnt)
{
   nir_def *zero = nir_imm_int(b, 0U);
   /* Write full struct pvr_volcanic_dce_indexed_draw_data (36 live bytes +
    * 4-byte zero tail padding) so unmapped GPU-only memory is fully initialized.
    */
   nir_def *dw0 = nir_vec4(b,
                           nir_channel(b, ibo_va, 0),
                           nir_channel(b, ibo_va, 1),
                           ibo_size_bytes,
                           nir_imm_int(b, VOLCANIC_DCE_INDEX_TYPE_UINT32));
   nir_store_global_2x32(b, dw0, draw_cmd_va,
                         .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);

   nir_def *dw1 = nir_vec4(b, idx_cnt, nir_imm_int(b, 1U), zero, zero);
   nir_store_global_2x32(b, dw1, pvr_gs_addr_add_imm(b, draw_cmd_va, 16U),
                         .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);

   nir_def *dw2 = nir_vec2(b, zero, zero);
   nir_store_global_2x32(b, dw2, pvr_gs_addr_add_imm(b, draw_cmd_va, 32U),
                         .write_mask = 0x3, .access = ACCESS_COHERENT, .align_mul = 8);
}

static void
pvr_gs_emit_fill_ibo_loop(nir_builder *b,
                          nir_def *ibo_va,
                          nir_def *dst,
                          nir_def *src_base,
                          nir_def *n)
{
   nir_variable *j_var = nir_local_variable_create(b->impl, glsl_uint_type(), "j");
   nir_store_var(b, j_var, nir_imm_int(b, 0U), 1);
   nir_push_loop(b);
   {
      nir_def *j = nir_load_var(b, j_var);
      nir_push_if(b, nir_uge(b, j, n));
      nir_jump(b, nir_jump_break);
      nir_pop_if(b, NULL);

      nir_def *dst_idx = nir_iadd(b, dst, j);
      nir_def *src_idx = nir_iadd(b, src_base, j);
      nir_def *ibo_addr =
         pvr_gs_addr_add(b, ibo_va, nir_ishl_imm(b, dst_idx, 2U));
      nir_store_global_2x32(b, src_idx, ibo_addr,
                            .write_mask = 0x1, .access = ACCESS_COHERENT, .align_mul = 4);
      nir_store_var(b, j_var, nir_iadd_imm(b, j, 1U), 1);
   }
   nir_pop_loop(b, NULL);
}

static VkResult
pvr_gs_build_prefix_pipeline(struct pvr_device *device,
                             void *mem_ctx,
                             struct pvr_volcanic_pipeline **pipeline_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t wg = PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   const uint32_t v_sh_base = 0U;
   const uint32_t w_sh_base = wg;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_gs_prefix");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   const struct glsl_type *sh_arr_t =
      glsl_array_type(glsl_uint_type(), wg * 2U, 4U);
   nir_variable *sh_var =
      nir_variable_create(b.shader, nir_var_mem_shared, sh_arr_t, "gs_pfx_sh");

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *lid = nir_load_local_invocation_index(&b);

   nir_def *counts_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, counts_va));
   nir_def *offsets_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, offsets_va));
   nir_def *ibo_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_va));
   nir_def *draw_cmd_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, draw_cmd_va));
   nir_def *slot_count =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, slot_count));
   nir_def *capacity =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, capacity));
   nir_def *width =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, width));
   nir_def *ibo_cap_verts =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_cap_verts));
   nir_def *ibo_size_bytes =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_size_bytes));

   nir_def *zero = nir_imm_int(&b, 0U);
   nir_def *umax = nir_imm_int(&b, UINT32_MAX);

   nir_variable *base_var = nir_local_variable_create(b.impl, glsl_uint_type(), "base");
   nir_variable *cur_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cur");
   nir_variable *wrap_var = nir_local_variable_create(b.impl, glsl_uint_type(), "wrap");
   nir_store_var(&b, base_var, zero, 1);
   nir_store_var(&b, cur_var, zero, 1);
   nir_store_var(&b, wrap_var, zero, 1);

   nir_push_loop(&b);
   {
      nir_def *base = nir_load_var(&b, base_var);
      nir_push_if(&b, nir_uge(&b, base, slot_count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *slot = nir_iadd(&b, base, lid);
      nir_def *in_range = nir_ult(&b, slot, slot_count);

      nir_variable *cnt_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cnt");
      nir_store_var(&b, cnt_var, zero, 1);
      nir_push_if(&b, in_range);
      {
         nir_store_var(&b, cnt_var,
                       pvr_gs_load_clamped_count(&b, counts_va, slot, capacity, width),
                       1);
      }
      nir_pop_if(&b, NULL);

      nir_def *pv = nir_load_var(&b, cnt_var);
      pvr_gs_sh_store_dw(&b, sh_var, nir_iadd_imm(&b, lid, v_sh_base), pv);
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      for (uint32_t step = 1U; step < wg; step <<= 1U) {
         nir_def *cv = pvr_gs_sh_load_dw(&b, sh_var, nir_iadd_imm(&b, lid, v_sh_base));
         nir_variable *av_var = nir_local_variable_create(b.impl, glsl_uint_type(), "av");
         nir_store_var(&b, av_var, zero, 1);
         nir_push_if(&b, nir_uge_imm(&b, lid, step));
         {
            nir_def *src = nir_iadd_imm(&b, lid, 0U - step);
            nir_store_var(&b, av_var,
                          pvr_gs_sh_load_dw(&b, sh_var, nir_iadd_imm(&b, src, v_sh_base)),
                          1);
         }
         nir_pop_if(&b, NULL);
         nir_barrier(&b,
                     .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);

         nir_def *av = nir_load_var(&b, av_var);
         nir_def *sv = nir_iadd(&b, cv, av);
         nir_def *wv = nir_ult(&b, sv, cv);
         nir_store_var(&b, wrap_var,
                       nir_ior(&b, nir_load_var(&b, wrap_var), nir_b2i32(&b, wv)),
                       1);
         pvr_gs_sh_store_dw(&b, sh_var, nir_iadd_imm(&b, lid, v_sh_base),
                            nir_bcsel(&b, wv, umax, sv));
         nir_barrier(&b,
                     .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }

      nir_def *cur = nir_load_var(&b, cur_var);
      nir_def *has_pts = nir_ugt_imm(&b, pv, 0U);
      nir_variable *ex_var = nir_local_variable_create(b.impl, glsl_uint_type(), "ex");
      nir_store_var(&b, ex_var, zero, 1);
      nir_push_if(&b, nir_ugt_imm(&b, lid, 0U));
      {
         nir_def *prev = nir_iadd_imm(&b, lid, 0U - 1U);
         nir_store_var(&b, ex_var,
                       pvr_gs_sh_load_dw(&b, sh_var, nir_iadd_imm(&b, prev, v_sh_base)),
                       1);
      }
      nir_pop_if(&b, NULL);

      nir_push_if(&b, in_range);
      {
         nir_def *ex = nir_load_var(&b, ex_var);
         nir_def *off_sum = nir_iadd(&b, cur, ex);
         nir_def *w_off = nir_iand(&b, has_pts, nir_ult(&b, off_sum, cur));
         nir_store_var(&b, wrap_var,
                       nir_ior(&b, nir_load_var(&b, wrap_var), nir_b2i32(&b, w_off)),
                       1);
         nir_def *off_out = nir_bcsel(&b, has_pts, off_sum, zero);
         nir_def *off_addr = pvr_gs_addr_add(&b, offsets_va, nir_ishl_imm(&b, slot, 2U));
         nir_store_global_2x32(&b, off_out, off_addr,
                               .write_mask = 0x1, .access = ACCESS_COHERENT, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);

      nir_def *c_tot =
         pvr_gs_sh_load_dw(&b, sh_var, nir_imm_int(&b, v_sh_base + wg - 1U));
      nir_def *nc = nir_iadd(&b, cur, c_tot);
      nir_def *wnc = nir_ult(&b, nc, cur);
      nir_store_var(&b, wrap_var,
                    nir_ior(&b, nir_load_var(&b, wrap_var), nir_b2i32(&b, wnc)),
                    1);
      nir_store_var(&b, cur_var, nir_bcsel(&b, wnc, umax, nc), 1);
      nir_store_var(&b, base_var, nir_iadd_imm(&b, base, wg), 1);

      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_pop_loop(&b, NULL);

   pvr_gs_sh_store_dw(&b, sh_var, nir_iadd_imm(&b, lid, w_sh_base),
                      nir_load_var(&b, wrap_var));
   nir_barrier(&b,
               .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);

   nir_push_if(&b, nir_ieq_imm(&b, lid, 0U));
   {
      nir_def *any_wrap = zero;
      for (uint32_t k = 0U; k < wg; k++) {
         any_wrap = nir_ior(&b, any_wrap,
                            pvr_gs_sh_load_dw(&b, sh_var, nir_imm_int(&b, w_sh_base + k)));
      }
      nir_def *tot_v = nir_load_var(&b, cur_var);
      nir_def *is_ovf = nir_ior(&b,
                                nir_ine_imm(&b, any_wrap, 0U),
                                nir_ult(&b, ibo_cap_verts, tot_v));
      nir_def *idx_cnt = nir_bcsel(&b, is_ovf, zero, tot_v);

      pvr_gs_emit_write_draw_cmd(&b, draw_cmd_va, ibo_va, ibo_size_bytes, idx_cnt);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_gs_lower_temp_vars(b.shader);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, NULL, 0U, b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, NULL, mem_ctx,
      pipeline_out);
}

static VkResult
pvr_gs_build_idx_fill_pipeline(struct pvr_device *device,
                               void *mem_ctx,
                               struct pvr_volcanic_pipeline **pipeline_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_gs_idx_fill");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *slot = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *counts_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, counts_va));
   nir_def *offsets_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, offsets_va));
   nir_def *ibo_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_va));
   nir_def *slot_count =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, slot_count));
   nir_def *capacity =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, capacity));
   nir_def *width =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, width));
   nir_def *ibo_cap_verts =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_cap_verts));

   nir_push_if(&b, nir_ult(&b, slot, slot_count));
   {
      nir_def *n = pvr_gs_load_clamped_count(&b, counts_va, slot, capacity, width);
      nir_push_if(&b, nir_ugt_imm(&b, n, 0U));
      {
         nir_def *off_addr = pvr_gs_addr_add(&b, offsets_va, nir_ishl_imm(&b, slot, 2U));
         nir_def *dst = nir_load_global_2x32(&b, 1, 32, off_addr,
                                             .access = ACCESS_COHERENT, .align_mul = 4);
         nir_def *end = nir_iadd(&b, dst, n);
         nir_def *in_bounds = nir_iand(&b, nir_uge(&b, end, dst),
                                       nir_uge(&b, ibo_cap_verts, end));
         nir_push_if(&b, in_bounds);
         {
            pvr_gs_emit_fill_ibo_loop(&b, ibo_va, dst, nir_imul(&b, slot, capacity), n);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_gs_lower_temp_vars(b.shader);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, NULL, 0U, b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, NULL, mem_ctx,
      pipeline_out);
}

static VkResult
pvr_gs_build_compact_fused_pipeline(struct pvr_device *device,
                                    void *mem_ctx,
                                    struct pvr_volcanic_pipeline **pipeline_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t wg = PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   const uint32_t w_sh_base = wg * 2U;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_gs_compact_fused");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   /* Ping-pong prefix-sum buffers [0..wg-1] and [wg..2*wg-1], plus per-lane
    * wrap flags / broadcast overflow bit at [2*wg..3*wg-1].
    */
   const struct glsl_type *sh_arr_t =
      glsl_array_type(glsl_uint_type(), wg * 3U, 4U);
   nir_variable *sh_var =
      nir_variable_create(b.shader, nir_var_mem_shared, sh_arr_t, "gs_fused_sh");

   nir_def *base_params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *wg_id = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *params_va = pvr_gs_addr_add(&b, base_params_va, nir_ishl_imm(&b, wg_id, 6U));
   nir_def *lid = nir_load_local_invocation_index(&b);

   nir_def *counts_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, counts_va));
   nir_def *ibo_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_va));
   nir_def *draw_cmd_va =
      pvr_gs_load_u64(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, draw_cmd_va));
   nir_def *slot_count =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, slot_count));
   nir_def *capacity =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, capacity));
   nir_def *width =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, width));
   nir_def *ibo_cap_verts =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_cap_verts));
   nir_def *ibo_size_bytes =
      pvr_gs_load_u32(&b, params_va,
                      (uint32_t)offsetof(struct pvr_volcanic_gs_compact_params, ibo_size_bytes));

   nir_def *zero = nir_imm_int(&b, 0U);
   nir_def *umax = nir_imm_int(&b, UINT32_MAX);

   /* Uniform fast path for single-slot draws: zero shared memory, zero barriers. */
   nir_push_if(&b, nir_ieq_imm(&b, slot_count, 1U));
   {
      nir_push_if(&b, nir_ieq_imm(&b, lid, 0U));
      {
         nir_def *n = pvr_gs_load_clamped_count(&b, counts_va, zero, capacity, width);
         nir_def *is_ovf = nir_ult(&b, ibo_cap_verts, n);
         nir_def *idx_cnt = nir_bcsel(&b, is_ovf, zero, n);
         pvr_gs_emit_write_draw_cmd(&b, draw_cmd_va, ibo_va, ibo_size_bytes, idx_cnt);
         nir_push_if(&b, nir_iand(&b, nir_inot(&b, is_ovf), nir_ugt_imm(&b, n, 0U)));
         {
            pvr_gs_emit_fill_ibo_loop(&b, ibo_va, zero, zero, n);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *in_range = nir_ult(&b, lid, slot_count);
      nir_variable *cnt_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cnt");
      nir_variable *wrap_var = nir_local_variable_create(b.impl, glsl_uint_type(), "wrap");
      nir_store_var(&b, cnt_var, zero, 1);
      nir_store_var(&b, wrap_var, zero, 1);

      nir_push_if(&b, in_range);
      {
         nir_store_var(&b, cnt_var,
                       pvr_gs_load_clamped_count(&b, counts_va, lid, capacity, width),
                       1);
      }
      nir_pop_if(&b, NULL);

      nir_def *pv = nir_load_var(&b, cnt_var);
      pvr_gs_sh_store_dw(&b, sh_var, lid, pv);
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      uint32_t src_base = 0U;
      for (uint32_t step = 1U; step < wg; step <<= 1U) {
         const uint32_t dst_base = wg - src_base;
         nir_def *cv = pvr_gs_sh_load_dw(&b, sh_var, nir_iadd_imm(&b, lid, src_base));
         nir_variable *av_var = nir_local_variable_create(b.impl, glsl_uint_type(), "av");
         nir_store_var(&b, av_var, zero, 1);
         nir_push_if(&b, nir_uge_imm(&b, lid, step));
         {
            nir_def *src = nir_iadd_imm(&b, lid, src_base - step);
            nir_store_var(&b, av_var, pvr_gs_sh_load_dw(&b, sh_var, src), 1);
         }
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, av_var);
         nir_def *sv = nir_iadd(&b, cv, av);
         nir_def *wv = nir_ult(&b, sv, cv);
         nir_store_var(&b, wrap_var,
                       nir_ior(&b, nir_load_var(&b, wrap_var), nir_b2i32(&b, wv)),
                       1);
         pvr_gs_sh_store_dw(&b, sh_var, nir_iadd_imm(&b, lid, dst_base),
                            nir_bcsel(&b, wv, umax, sv));
         nir_barrier(&b,
                     .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         src_base = dst_base;
      }

      pvr_gs_sh_store_dw(&b, sh_var, nir_iadd_imm(&b, lid, w_sh_base),
                         nir_load_var(&b, wrap_var));
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_push_if(&b, nir_ieq_imm(&b, lid, 0U));
      {
         nir_def *any_wrap = zero;
         for (uint32_t k = 0U; k < wg; k++) {
            any_wrap = nir_ior(&b, any_wrap,
                               pvr_gs_sh_load_dw(&b, sh_var, nir_imm_int(&b, w_sh_base + k)));
         }
         nir_def *tot_v =
            pvr_gs_sh_load_dw(&b, sh_var, nir_imm_int(&b, src_base + wg - 1U));
         nir_def *is_ovf = nir_ior(&b,
                                   nir_ine_imm(&b, any_wrap, 0U),
                                   nir_ult(&b, ibo_cap_verts, tot_v));
         nir_def *idx_cnt = nir_bcsel(&b, is_ovf, zero, tot_v);
         pvr_gs_sh_store_dw(&b, sh_var, nir_imm_int(&b, w_sh_base),
                            nir_b2i32(&b, is_ovf));
         pvr_gs_emit_write_draw_cmd(&b, draw_cmd_va, ibo_va, ibo_size_bytes, idx_cnt);
      }
      nir_pop_if(&b, NULL);
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      nir_def *ovf = pvr_gs_sh_load_dw(&b, sh_var, nir_imm_int(&b, w_sh_base));
      nir_def *active = nir_iand(&b,
                                 nir_iand(&b, in_range, nir_ugt_imm(&b, pv, 0U)),
                                 nir_ieq_imm(&b, ovf, 0U));
      nir_push_if(&b, active);
      {
         nir_variable *dst_var = nir_local_variable_create(b.impl, glsl_uint_type(), "dst");
         nir_store_var(&b, dst_var, zero, 1);
         nir_push_if(&b, nir_ugt_imm(&b, lid, 0U));
         {
            nir_def *prev = nir_iadd_imm(&b, lid, src_base - 1U);
            nir_store_var(&b, dst_var, pvr_gs_sh_load_dw(&b, sh_var, prev), 1);
         }
         nir_pop_if(&b, NULL);
         nir_def *dst = nir_load_var(&b, dst_var);
         nir_def *end = nir_iadd(&b, dst, pv);
         nir_def *in_bounds = nir_iand(&b, nir_uge(&b, end, dst),
                                       nir_uge(&b, ibo_cap_verts, end));
         nir_push_if(&b, in_bounds);
         {
            pvr_gs_emit_fill_ibo_loop(&b, ibo_va, dst, nir_imul(&b, lid, capacity), pv);
         }
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_gs_lower_temp_vars(b.shader);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, NULL, 0U, b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, NULL, mem_ctx,
      pipeline_out);
}

VkResult
pvr_volcanic_get_gs_compact_fused_pipeline(struct pvr_device *device,
                                           struct pvr_volcanic_pipeline **pipeline_out)
{
   *pipeline_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   VkResult res = VK_SUCCESS;
   if (!device->volcanic.gs_compact_fused_pipeline) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         struct pvr_volcanic_pipeline *fused = NULL;
         res = pvr_gs_build_compact_fused_pipeline(device, local_ctx, &fused);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.gs_compact_fused_pipeline = fused;
      }
   }
   struct pvr_volcanic_pipeline *fused = device->volcanic.gs_compact_fused_pipeline;
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);

   if (res == VK_SUCCESS)
      *pipeline_out = fused;
   return res;
}

VkResult
pvr_volcanic_get_gs_compact_pipelines(struct pvr_device *device,
                                      struct pvr_volcanic_pipeline **prefix_out,
                                      struct pvr_volcanic_pipeline **idx_fill_out)
{
   *prefix_out = NULL;
   *idx_fill_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   VkResult res = VK_SUCCESS;
   if (!device->volcanic.gs_prefix_pipeline) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         struct pvr_volcanic_pipeline *pfx = NULL;
         res = pvr_gs_build_prefix_pipeline(device, local_ctx, &pfx);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.gs_prefix_pipeline = pfx;
      }
   }
   if (res == VK_SUCCESS && !device->volcanic.gs_idx_fill_pipeline) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         struct pvr_volcanic_pipeline *fill = NULL;
         res = pvr_gs_build_idx_fill_pipeline(device, local_ctx, &fill);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.gs_idx_fill_pipeline = fill;
      }
   }
   struct pvr_volcanic_pipeline *pfx = device->volcanic.gs_prefix_pipeline;
   struct pvr_volcanic_pipeline *fill = device->volcanic.gs_idx_fill_pipeline;
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);

   if (res == VK_SUCCESS) {
      *prefix_out = pfx;
      *idx_fill_out = fill;
   }
   return res;
}
