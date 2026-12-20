/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room compute-lowered Vulkan 1.0 geometry shader pipeline for PowerVR
 * Volcanic. Fuses VS + GS into a single CDM compute prepass that reads vertex
 * and index buffers, evaluates VS per input vertex, lowers GS EmitVertex /
 * EndPrimitive strips into independent points/lines/triangles in a flat output
 * vertex buffer with an atomic draw count, and feeds a passthrough VS + FS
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
      if (loc == VARYING_SLOT_POS || glsl_type_is_struct_or_ifc(var->type))
         continue;
      const uint8_t comps = (uint8_t)CLAMP(
         var->data.location_frac + glsl_get_components(var->type), 1U, 4U);
      enum glsl_base_type btype = glsl_get_base_type(var->type);
      if (btype != GLSL_TYPE_INT && btype != GLSL_TYPE_UINT)
         btype = GLSL_TYPE_FLOAT;
      enum glsl_interp_mode interp = var->data.interpolation;
      if (fs_nir) {
         nir_variable *fin =
            nir_find_variable_with_location(fs_nir, nir_var_shader_in, loc);
         if (fin && fin->data.interpolation != INTERP_MODE_NONE)
            interp = fin->data.interpolation;
      }
      if (loc == VARYING_SLOT_PRIMITIVE_ID ||
          btype == GLSL_TYPE_INT || btype == GLSL_TYPE_UINT)
         interp = INTERP_MODE_FLAT;
      else if (interp == INTERP_MODE_NONE)
         interp = INTERP_MODE_SMOOTH;
      pvr_gs_add_slot(tbl, loc, comps, btype, interp);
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

bool
pvr_gs_setup_stream_xfb(const nir_shader *gs_nir,
                        struct pvr_volcanic_pipeline *pipeline,
                        struct pvr_gs_slot_table stream_tables[PVR_VOLCANIC_XFB_MAX_STREAMS])
{
   for (uint32_t s = 1U; s < PVR_VOLCANIC_XFB_MAX_STREAMS; s++)
      memset(&stream_tables[s], 0, sizeof(stream_tables[s]));

   const nir_xfb_info *xfb = gs_nir->xfb_info;
   if (!xfb)
      return false;

   bool has_stream0_xfb = false;
   u_foreach_bit (b, xfb->buffers_written) {
      if (b >= PVR_XFB_MAX_BUFFERS)
         continue;
      const uint8_t s = xfb->buffer_to_stream[b];
      if (s == 0U) {
         has_stream0_xfb = true;
      } else if (s < PVR_VOLCANIC_XFB_MAX_STREAMS) {
         pipeline->graphics.gs_xfb_streams_written |= BITFIELD_BIT(s);
         pipeline->graphics.gs_xfb_buffers_written |= BITFIELD_BIT(b);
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
      pipeline->graphics.gs_xfb_stream_dwords[s] = stream_tables[s].total_dwords;
      for (uint32_t i = 0U; i < xfb->output_count; i++) {
         const nir_xfb_output_info *out = &xfb->outputs[i];
         if (!out->component_mask || out->buffer >= PVR_XFB_MAX_BUFFERS ||
             xfb->buffer_to_stream[out->buffer] != s)
            continue;
         const struct pvr_gs_slot_info *slot =
            pvr_gs_find_slot(&stream_tables[s], out->location);
         if (!slot || pipeline->graphics.gs_xfb_output_count >= PVR_XFB_MAX_TOTAL_VARYINGS)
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

   return has_stream0_xfb && xfb->output_count > 0U;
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

void
pvr_gs_init_stream_vars(nir_builder *b,
                        nir_function_impl *impl,
                        const struct pvr_gs_slot_table *gs_out,
                        struct pvr_gs_slot_table stream_tables[PVR_VOLCANIC_XFB_MAX_STREAMS],
                        nir_def *params_va,
                        uint32_t params_vbo_va_off,
                        uint32_t params_max_verts_off,
                        nir_def *draw_cmd_va,
                        uint32_t draw_cmd_stream_count_off,
                        struct pvr_gs_body_rewrite_ctx *gctx)
{
   gctx->stream_out[0] = gs_out;
   gctx->stream_cur_var[0] = gctx->cur_out_var;
   gctx->stream_prev0_var[0] = gctx->prev0_var;
   gctx->stream_prev1_var[0] = gctx->prev1_var;
   gctx->stream_strip_len_var[0] = gctx->strip_len_var;
   gctx->stream_vbo_va[0] = gctx->out_vbo_va;
   gctx->stream_count_va[0] = gctx->draw_cmd_va;
   gctx->stream_max_verts[0] = gctx->max_out_verts;

   for (uint32_t s = 1U; s < PVR_VOLCANIC_XFB_MAX_STREAMS; s++) {
      if (stream_tables[s].count == 0U)
         continue;
      const struct glsl_type *vtx_arr_t =
         glsl_array_type(glsl_uint_type(), stream_tables[s].total_dwords, 4U);
      nir_variable *cur = nir_local_variable_create(impl, vtx_arr_t, "gs_s_cur");
      nir_variable *p0 = nir_local_variable_create(impl, vtx_arr_t, "gs_s_prev0");
      nir_variable *p1 = nir_local_variable_create(impl, vtx_arr_t, "gs_s_prev1");
      nir_variable *slen = nir_local_variable_create(impl, glsl_uint_type(), "gs_s_slen");
      nir_store_var(b, slen, nir_imm_int(b, 0U), 1);
      nir_deref_instr *cur_d = nir_build_deref_var(b, cur);
      for (uint32_t d = 0U; d < stream_tables[s].total_dwords; d++)
         nir_store_deref(b, nir_build_deref_array_imm(b, cur_d, d), nir_imm_int(b, 0U), 1);
      gctx->stream_out[s] = &stream_tables[s];
      gctx->stream_cur_var[s] = cur;
      gctx->stream_prev0_var[s] = p0;
      gctx->stream_prev1_var[s] = p1;
      gctx->stream_strip_len_var[s] = slen;
      gctx->stream_vbo_va[s] =
         pvr_gs_load_u64(b, params_va, params_vbo_va_off + (s - 1U) * 8U);
      gctx->stream_max_verts[s] =
         pvr_gs_load_u32(b, params_va, params_max_verts_off + (s - 1U) * 4U);
      gctx->stream_count_va[s] =
         pvr_gs_addr_add_imm(b, draw_cmd_va, draw_cmd_stream_count_off + (s - 1U) * 4U);
   }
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
      nir_def_replace(&intr->def, ctx->inst_idx);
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
   nir_def *count_va = ctx->stream_count_va[s];
   nir_def *max_verts = ctx->stream_max_verts[s];
   nir_def *overflow_va = (s == 0U) ? ctx->overflow_va : NULL;

   if (ctx->output_prim == MESA_PRIM_POINTS) {
      nir_def *base = nir_global_atomic_2x32(b, 32, count_va, nir_imm_int(b, 1),
                                             .atomic_op = nir_atomic_op_iadd);
      nir_push_if(b, nir_ult(b, base, max_verts));
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va, base, out_dw);
      if (overflow_va) {
         nir_push_else(b, NULL);
         nir_store_global_2x32(b, nir_imm_int(b, 1), overflow_va,
                               .write_mask = 1, .access = ACCESS_COHERENT,
                               .align_mul = 4);
      }
      nir_pop_if(b, NULL);
   } else if (ctx->output_prim == MESA_PRIM_LINE_STRIP) {
      nir_def *slen = nir_load_var(b, strip_len_var);
      nir_push_if(b, nir_uge_imm(b, slen, 1U));
      nir_def *base = nir_global_atomic_2x32(b, 32, count_va, nir_imm_int(b, 2),
                                             .atomic_op = nir_atomic_op_iadd);
      nir_push_if(b, nir_uge(b, max_verts, nir_iadd_imm(b, base, 2U)));
      pvr_gs_emit_store_vertex(b, prev0_var, vbo_va, base, out_dw);
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va,
                               nir_iadd_imm(b, base, 1U), out_dw);
      if (overflow_va) {
         nir_push_else(b, NULL);
         nir_store_global_2x32(b, nir_imm_int(b, 1), overflow_va,
                               .write_mask = 1, .access = ACCESS_COHERENT,
                               .align_mul = 4);
      }
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      pvr_gs_copy_vertex_var(b, prev0_var, cur_var, out_dw);
      nir_store_var(b, strip_len_var, nir_iadd_imm(b, slen, 1U), 1);
   } else if (ctx->output_prim == MESA_PRIM_TRIANGLE_STRIP) {
      nir_def *slen = nir_load_var(b, strip_len_var);
      nir_push_if(b, nir_uge_imm(b, slen, 2U));
      nir_def *base = nir_global_atomic_2x32(b, 32, count_va, nir_imm_int(b, 3),
                                             .atomic_op = nir_atomic_op_iadd);
      nir_push_if(b, nir_uge(b, max_verts, nir_iadd_imm(b, base, 3U)));
      /* Vulkan triangle-strip winding: even triangles (v0,v1,v2), odd (v1,v0,v2). */
      nir_def *is_odd = nir_ine_imm(b, nir_iand_imm(b, slen, 1U), 0U);
      nir_push_if(b, is_odd);
      pvr_gs_emit_store_vertex(b, prev1_var, vbo_va, base, out_dw);
      pvr_gs_emit_store_vertex(b, prev0_var, vbo_va,
                               nir_iadd_imm(b, base, 1U), out_dw);
      nir_push_else(b, NULL);
      pvr_gs_emit_store_vertex(b, prev0_var, vbo_va, base, out_dw);
      pvr_gs_emit_store_vertex(b, prev1_var, vbo_va,
                               nir_iadd_imm(b, base, 1U), out_dw);
      nir_pop_if(b, NULL);
      pvr_gs_emit_store_vertex(b, cur_var, vbo_va,
                               nir_iadd_imm(b, base, 2U), out_dw);
      if (overflow_va) {
         nir_push_else(b, NULL);
         nir_store_global_2x32(b, nir_imm_int(b, 1), overflow_va,
                               .write_mask = 1, .access = ACCESS_COHERENT,
                               .align_mul = 4);
      }
      nir_pop_if(b, NULL);
      nir_pop_if(b, NULL);
      pvr_gs_copy_vertex_var(b, prev0_var, prev1_var, out_dw);
      pvr_gs_copy_vertex_var(b, prev1_var, cur_var, out_dw);
      nir_store_var(b, strip_len_var, nir_iadd_imm(b, slen, 1U), 1);
   }
}

bool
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
         const struct pvr_gs_slot_table *tbl =
            s < PVR_VOLCANIC_XFB_MAX_STREAMS
               ? (ctx->stream_out[s] ? ctx->stream_out[s] : (s == 0U ? ctx->gs_out : NULL))
               : NULL;
         nir_variable *cur_var =
            s < PVR_VOLCANIC_XFB_MAX_STREAMS
               ? (ctx->stream_cur_var[s] ? ctx->stream_cur_var[s] : (s == 0U ? ctx->cur_out_var : NULL))
               : NULL;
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
      nir_variable *slen =
         s < PVR_VOLCANIC_XFB_MAX_STREAMS
            ? (ctx->stream_strip_len_var[s] ? ctx->stream_strip_len_var[s]
                                            : (s == 0U ? ctx->strip_len_var : NULL))
            : NULL;
      if (slen)
         nir_store_var(b, slen, nir_imm_int(b, 0), 1);
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_emit_vertex_with_counter: {
      const uint32_t s = nir_intrinsic_stream_id(intr);
      const bool valid_stream =
         s < PVR_VOLCANIC_XFB_MAX_STREAMS &&
         (ctx->stream_out[s] || (s == 0U && ctx->gs_out)) &&
         (ctx->stream_vbo_va[s] || (s == 0U && ctx->out_vbo_va)) &&
         (ctx->stream_count_va[s] || (s == 0U && ctx->draw_cmd_va));
      if (!valid_stream) {
         nir_instr_remove(&intr->instr);
         return true;
      }
      if (!ctx->stream_out[0]) {
         ctx->stream_out[0] = ctx->gs_out;
         ctx->stream_cur_var[0] = ctx->cur_out_var;
         ctx->stream_prev0_var[0] = ctx->prev0_var;
         ctx->stream_prev1_var[0] = ctx->prev1_var;
         ctx->stream_strip_len_var[0] = ctx->strip_len_var;
         ctx->stream_vbo_va[0] = ctx->out_vbo_va;
         ctx->stream_count_va[0] = ctx->draw_cmd_va;
         ctx->stream_max_verts[0] = ctx->max_out_verts;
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
   uint32_t out_verts_per_prim = 3U;
   if (k_verts == 0U ||
       !pvr_gs_output_prim_info(gs_nir->info.gs.output_primitive,
                                &out_topo, &out_verts_per_prim)) {
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "pvr/volcanic: unsupported GS primitive layout (in=%u out=%u)",
                       gs_nir->info.gs.input_primitive,
                       gs_nir->info.gs.output_primitive);
   }

   const uint32_t invocations = CLAMP(gs_nir->info.gs.invocations, 1U, 32U);
   const uint32_t max_vertices = CLAMP(gs_nir->info.gs.vertices_out, 0U, 256U);
   const uint32_t max_prims_per_inv =
      max_vertices >= out_verts_per_prim ? (max_vertices - out_verts_per_prim + 1U) : 0U;

   /* Preprocess GS IO so per-vertex inputs & outputs are canonical intrinsics. */
   NIR_PASS(_, gs_nir, nir_lower_returns);
   NIR_PASS(_, gs_nir, nir_lower_system_values);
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
   struct pvr_gs_slot_table stream_tables[PVR_VOLCANIC_XFB_MAX_STREAMS];
   pvr_gs_collect_vs_to_gs_slots(gs_nir, &vs_to_gs);
   pvr_gs_collect_gs_out_slots(gs_nir, fs_nir, &gs_out);
   const bool has_stream0_xfb =
      pvr_gs_setup_stream_xfb(gs_nir, pipeline, stream_tables);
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
   b.shader->info.workgroup_size[0] = PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.workgroup_size_variable = false;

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

   /* Give gs_nir function parameters + local vertex/strip state before inlining. */
   nir_function_impl *gs_impl = nir_shader_get_entrypoint(gs_nir);
   nir_function *gs_fn = gs_impl->function;
   gs_fn->is_entrypoint = false;
   nir_parameter gs_param_specs[6] = {
      { .num_components = 1, .bit_size = 32 }, /* 0: prim_id */
      { .num_components = 1, .bit_size = 32 }, /* 1: invocation_id */
      { .num_components = 2, .bit_size = 32 }, /* 2: out_vbo_va (2x32) */
      { .num_components = 2, .bit_size = 32 }, /* 3: draw_cmd_va (2x32) */
      { .num_components = 1, .bit_size = 32 }, /* 4: max_out_verts */
      { .num_components = 2, .bit_size = 32 }, /* 5: params_va (2x32) */
   };
   gs_fn->num_params = ARRAY_SIZE(gs_param_specs);
   gs_fn->params = ralloc_array(gs_nir, nir_parameter, gs_fn->num_params);
   memcpy(gs_fn->params, gs_param_specs, sizeof(gs_param_specs));

   {
      nir_builder gb = nir_builder_at(nir_before_impl(gs_impl));
      const struct glsl_type *vtx_arr_t =
         glsl_array_type(glsl_uint_type(), gs_out.total_dwords, 4U);
      nir_variable *cur_out = nir_local_variable_create(gs_impl, vtx_arr_t, "gs_cur_out");
      nir_variable *prev0 = nir_local_variable_create(gs_impl, vtx_arr_t, "gs_prev0");
      nir_variable *prev1 = nir_local_variable_create(gs_impl, vtx_arr_t, "gs_prev1");
      nir_variable *strip_len = nir_local_variable_create(gs_impl, glsl_uint_type(), "gs_slen");
      nir_variable *emitted = nir_local_variable_create(gs_impl, glsl_uint_type(), "gs_emit");

      nir_store_var(&gb, strip_len, nir_imm_int(&gb, 0), 1);
      nir_store_var(&gb, emitted, nir_imm_int(&gb, 0), 1);
      nir_deref_instr *cur_d = nir_build_deref_var(&gb, cur_out);
      for (uint32_t d = 0U; d < gs_out.total_dwords; d++)
         nir_store_deref(&gb, nir_build_deref_array_imm(&gb, cur_d, d), nir_imm_int(&gb, 0), 1);

      nir_def *gs_draw_cmd_va = nir_load_param(&gb, 3);
      nir_def *gs_params_va = nir_load_param(&gb, 5);
      struct pvr_gs_body_rewrite_ctx gctx = {
         .vs_to_gs = &vs_to_gs,
         .gs_out = &gs_out,
         .vs_out_var = gs_placeholder,
         .cur_out_var = cur_out,
         .prev0_var = prev0,
         .prev1_var = prev1,
         .strip_len_var = strip_len,
         .emitted_verts_var = emitted,
         .prim_id = nir_load_param(&gb, 0),
         .invocation_id = nir_load_param(&gb, 1),
         .out_vbo_va = nir_load_param(&gb, 2),
         .draw_cmd_va = gs_draw_cmd_va,
         .max_out_verts = nir_load_param(&gb, 4),
         .output_prim = gs_nir->info.gs.output_primitive,
         .max_vertices = max_vertices,
      };
      pvr_gs_init_stream_vars(
         &gb, gs_impl, &gs_out, stream_tables, gs_params_va,
         (uint32_t)offsetof(struct pvr_volcanic_gs_params, stream_vbo_va),
         (uint32_t)offsetof(struct pvr_volcanic_gs_params, stream_max_verts),
         gs_draw_cmd_va, 16U, &gctx);
      struct util_dynarray gs_intrs = UTIL_DYNARRAY_INIT;
      pvr_gs_collect_intrinsics(gs_impl, &gs_intrs);
      util_dynarray_foreach (&gs_intrs, nir_intrinsic_instr *, intr_ptr) {
         pvr_gs_rewrite_gs_intrinsics(&gb, *intr_ptr, &gctx);
      }
      util_dynarray_fini(&gs_intrs);
      nir_progress(true, gs_impl, nir_metadata_none);
   }

   /* Emit gs_cs entrypoint body. */
   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_def *out_vbo_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, out_vbo_va));
   nir_def *draw_cmd_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, draw_cmd_va));
   nir_def *index_buf_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, index_buf_va));
   nir_def *max_out_verts =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, max_out_verts));
   nir_def *prim_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, prim_count));
   nir_def *inst_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_gs_params, instance_count));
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

   nir_def *total_prims = nir_imul(&b, prim_count, inst_count);
   nir_def *total_work = nir_imul_imm(&b, total_prims, invocations);

   nir_push_if(&b, nir_ult(&b, gid, total_work));
   {
      nir_def *inv_id = invocations > 1U ? nir_umod_imm(&b, gid, invocations) : nir_imm_int(&b, 0);
      nir_def *pi = invocations > 1U ? nir_udiv_imm(&b, gid, invocations) : gid;
      nir_def *prim_id = nir_umod(&b, pi, prim_count);
      nir_def *inst_idx = nir_udiv(&b, pi, prim_count);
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

         nir_def *gs_args[6] = {
            prim_id, inv_id, out_vbo_va, draw_cmd_va, max_out_verts, params_va,
         };
         nir_inline_function_impl(&b, gs_impl, gs_args, gs_remap);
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
   const uint32_t vs_out_va_sh_start =
      has_stream0_xfb ? PVR_VOLCANIC_XFB_SH_COUNT : 0U;
   nir_shader *post_vs =
      pvr_gs_build_post_gs_vs(ctx, pipeline, &gs_out, gs_nir, mem_ctx,
                              vs_out_va_sh_start);
   if (has_stream0_xfb)
      pvr_gs_copy_stream0_xfb_info(post_vs, gs_nir);

   pipeline->graphics.has_gs = true;
   pipeline->graphics.gs_input_topology = pipeline->graphics.topology;
   pipeline->graphics.gs_output_topology = out_topo;
   pipeline->graphics.topology = out_topo;
   pipeline->graphics.gs_invocations = invocations;
   pipeline->graphics.gs_out_dwords = gs_out.total_dwords;
   pipeline->graphics.gs_out_verts_per_prim = out_verts_per_prim;
   pipeline->graphics.gs_max_prims_per_inv = max_prims_per_inv;
   pipeline->graphics.vs_gs_out_va_start = vs_out_va_sh_start;
   pipeline->graphics.vs_gs_out_va_count = 2U;

   memset(post_gs_vs_data_out, 0, sizeof(*post_gs_vs_data_out));
   post_gs_vs_data_out->common.robust_buffer_access = gs_robust;
   post_gs_vs_data_out->common.preamble = (pco_range){
      .start = 0U,
      .count = vs_out_va_sh_start + 2U,
   };
   post_gs_vs_data_out->common.shareds = vs_out_va_sh_start + 2U;
   *post_gs_vs_out = post_vs;
   return VK_SUCCESS;
}
