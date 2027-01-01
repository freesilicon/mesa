/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_preamble.c
 *
 * \brief PCO NIR preamble lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "usclib/pco_usclib.h"
#include "util/macros.h"

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

/* TODO: tweak this value. */
#define MAX_PREAMBLE_REGS 128u

/* Mirror Volcanic graphics shared-register ceilings to avoid crossing draw
 * shared tiers or demoting descriptors to memory for preamble values.
 */
#define PCO_VOLCANIC_FAST_DRAW_SHAREDS 416u
#define PCO_VOLCANIC_MAX_DRAW_SHAREDS  448u

/* Per-dword cost charged for materialising a preamble result into a shared
 * register and launching/wiring the preamble consumer. 1.5f keeps trivial
 * load_const, get_ubo_size+iand, and bare ALU copies out of the preamble
 * while still hoisting real uniform load_ubo + SFU/ALU chains.
 */
#define PREAMBLE_REWRITE_COST_PER_DW 1.5f

static void def_size(nir_def *def,
                     unsigned *size,
                     unsigned *align,
                     nir_preamble_class *class)
{
   /* Minimum 32-bit/DWORD granularity. */
   unsigned bit_size = def->bit_size < 32u ? 32u : def->bit_size;

   /* Bit -> DWORD granularity. */
   *size = DIV_ROUND_UP(bit_size, 32u) * def->num_components;
   *align = 1u;

   /* Use general for everything; all the image/sampler/etc. state would already
    * be present in the same regbank as preamble regs, so we don't have to
    * worry about them.
    */
   *class = nir_preamble_class_general;
}

static float instr_cost(nir_instr *instr, UNUSED const void *data)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return 0.0f;

   case nir_instr_type_intrinsic:
      switch (nir_instr_as_intrinsic(instr)->intrinsic) {
      /* Already reside in shared registers or immediates. */
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_preamble:
      case nir_intrinsic_load_workgroup_size:
      case nir_intrinsic_get_ubo_size:
      case nir_intrinsic_get_ssbo_size:
      case nir_intrinsic_vulkan_resource_index:
      case nir_intrinsic_vulkan_resource_reindex:
      case nir_intrinsic_load_vulkan_descriptor:
         return 0.0f;

      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ubo_vec4:
         return 1.5f;

      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_bounded:
      case nir_intrinsic_image_load:
      case nir_intrinsic_bindless_image_load:
         return 6.0f;

      default:
         return 1.0f;
      }

   case nir_instr_type_tex:
      return 8.0f;

   case nir_instr_type_alu:
      switch (nir_instr_as_alu(instr)->op) {
      /* Free copies, modifiers, and vector packing on Volcanic. */
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fabs:
      case nir_op_fsat:
      case nir_op_vec2:
      case nir_op_vec3:
      case nir_op_vec4:
      case nir_op_vec5:
      case nir_op_vec8:
      case nir_op_vec16:
         return 0.0f;

      /* Multi-cycle SFU / transcendental ops. */
      case nir_op_frcp:
      case nir_op_frsq:
      case nir_op_fsqrt:
      case nir_op_flog2:
      case nir_op_fexp2:
      case nir_op_fsin:
      case nir_op_fcos:
         return 4.0f;

      case nir_op_fdiv:
      case nir_op_fmod:
      case nir_op_frem:
      case nir_op_fpow:
         return 6.0f;

      case nir_op_idiv:
      case nir_op_udiv:
      case nir_op_imod:
      case nir_op_umod:
      case nir_op_irem:
         return 8.0f;

      /* Integer multiplies and type conversions. */
      case nir_op_imul:
      case nir_op_imad:
      case nir_op_imul_high:
      case nir_op_umul_high:
      case nir_op_imul_32x16:
      case nir_op_umul_32x16:
      case nir_op_imul_2x32_64:
      case nir_op_umul_2x32_64:
      case nir_op_f2i32:
      case nir_op_f2u32:
      case nir_op_i2f32:
      case nir_op_u2f32:
      case nir_op_i2f16:
      case nir_op_u2f16:
      case nir_op_f2f16:
      case nir_op_f2f32:
      case nir_op_f2fmp:
         return 2.5f;

      default:
         return 1.0f;
      }

   default:
      break;
   }

   return 1.0f;
}

static float rewrite_cost(nir_def *def, UNUSED const void *data)
{
   unsigned bit_size = def->bit_size < 32u ? 32u : def->bit_size;
   unsigned dwords = DIV_ROUND_UP(bit_size, 32u) * def->num_components;
   return PREAMBLE_REWRITE_COST_PER_DW * (float)dwords;
}

static bool avoid_intr(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
   switch (intr->intrinsic) {
   /* These just copy from coeff/vtxin regs or may be unallocated at preamble
    * lowering time; don't hoist them into preamble shared registers.
    */
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_local_invocation_index:
   /* Push constants and existing preamble values already reside in shared
    * registers; avoid copying bare loads into a second shared slot (derived
    * ALU chains can still hoist when profitable).
    */
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_preamble:
   /* Keep descriptor indexing intact for pco_trans_nir. */
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return true;

   default:
      break;
   }

   return false;
}

static bool avoid_instr(const nir_instr *instr, const void *data)
{
   switch (instr->type) {
   case nir_instr_type_intrinsic:
      return avoid_intr(nir_instr_as_intrinsic(instr), data);

   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   default:
      break;
   }

   return false;
}

/* Estimate descriptor, UBO-span, and push-constant SH usage from NIR.
 * pco_nir_opt_preamble() runs before graphics descriptor layout and UBO-SH
 * promotion, when data->common.shareds still reflects only fixed prefixes.
 */
struct preamble_ubo_off_key {
   uint64_t buf;
   uint32_t off_dw;
   uint32_t is_const;
};

static uint32_t hash_ubo_off_key(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct preamble_ubo_off_key));
}

static bool eq_ubo_off_key(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct preamble_ubo_off_key)) == 0;
}

static unsigned estimate_volcanic_gfx_sh_usage(nir_shader *shader)
{
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table_u64 *seen_tex = _mesa_hash_table_u64_create(mem_ctx);
   struct hash_table_u64 *seen_smp = _mesa_hash_table_u64_create(mem_ctx);
   struct hash_table *seen_buf =
      _mesa_hash_table_create(mem_ctx, hash_ubo_off_key, eq_ubo_off_key);
   struct hash_table *seen_off =
      _mesa_hash_table_create(mem_ctx, hash_ubo_off_key, eq_ubo_off_key);
   unsigned n_tex = 0u, n_smp = 0u, n_ubo = 0u, n_ubo_off = 0u;
   unsigned max_pc = 0u;

   nir_function_impl *entry = nir_shader_get_entrypoint(shader);
   nir_foreach_block (block, entry) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_tex_state_pco: {
            uint64_t key = ((uint64_t)nir_intrinsic_desc_set(intr) << 32) |
                           (uint64_t)nir_intrinsic_binding(intr);
            if (!_mesa_hash_table_u64_search(seen_tex, key)) {
               _mesa_hash_table_u64_insert(seen_tex, key, instr);
               n_tex++;
            }
            break;
         }
         case nir_intrinsic_load_smp_state_pco: {
            uint64_t key = ((uint64_t)nir_intrinsic_desc_set(intr) << 32) |
                           (uint64_t)nir_intrinsic_binding(intr);
            if (!_mesa_hash_table_u64_search(seen_smp, key)) {
               _mesa_hash_table_u64_insert(seen_smp, key, instr);
               n_smp++;
            }
            break;
         }
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_load_ubo_vec4: {
            struct preamble_ubo_off_key bkey = {
               .buf = nir_src_is_const(intr->src[0])
                         ? nir_src_as_uint(intr->src[0])
                         : 0ULL,
               .off_dw = 0U,
               .is_const = nir_src_is_const(intr->src[0]) ? 1U : 0U,
            };
            if (!_mesa_hash_table_search(seen_buf, &bkey)) {
               struct preamble_ubo_off_key *k =
                  ralloc(mem_ctx, struct preamble_ubo_off_key);
               *k = bkey;
               _mesa_hash_table_insert(seen_buf, k, instr);
               n_ubo++;
            }
            if (nir_src_is_const(intr->src[1])) {
               struct preamble_ubo_off_key okey = {
                  .buf = bkey.buf,
                  .off_dw = nir_src_as_uint(intr->src[1]) >> 2,
                  .is_const = bkey.is_const,
               };
               if (!_mesa_hash_table_search(seen_off, &okey)) {
                  struct preamble_ubo_off_key *k =
                     ralloc(mem_ctx, struct preamble_ubo_off_key);
                  *k = okey;
                  _mesa_hash_table_insert(seen_off, k, instr);
                  n_ubo_off++;
               }
            }
            break;
         }
         case nir_intrinsic_load_push_constant: {
            unsigned end = nir_intrinsic_base(intr) + nir_intrinsic_range(intr);
            max_pc = MAX2(max_pc, end);
            break;
         }
         default:
            break;
         }
      }
   }

   ralloc_free(mem_ctx);
   return n_tex * 16u + n_smp * 4u + n_ubo * 4u + DIV_ROUND_UP(max_pc, 4u) +
          n_ubo_off * 2u;
}

/* Hoist pure uniform descriptor-decode ALU chains rooted at constant-element
 * load_tex_state_pco / load_tex_meta_pco (such as robustImageAccess2 txf
 * dimension and swizzle-OOB decodes) into the shader preamble.
 *
 * nir_opt_preamble() cannot move load_tex_*_pco because core NIR does not
 * list those backend intrinsics in can_move_intrinsic(). Reading an in-SH
 * descriptor word at a constant element index is always uniform and safe to
 * speculate even out of divergent control flow.
 */
static bool is_hoistable_tex_leaf(const nir_instr *instr, const pco_data *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic == nir_intrinsic_load_preamble)
      return true;
   if (intr->intrinsic != nir_intrinsic_load_tex_state_pco &&
       intr->intrinsic != nir_intrinsic_load_tex_meta_pco)
      return false;
   if (!nir_src_is_const(intr->src[0]))
      return false;
   unsigned set = nir_intrinsic_desc_set(intr);
   if (set >= ARRAY_SIZE(data->common.desc_sets))
      return false;
   const pco_descriptor_set_data *sdata = &data->common.desc_sets[set];
   if (sdata->in_memory || sdata->dynamic_access)
      return false;
   return true;
}

static bool is_hoistable_tex_alu(const nir_alu_instr *alu)
{
   if (alu->def.num_components > 4u ||
       (alu->def.bit_size != 32u && alu->def.bit_size != 1u))
      return false;
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_inot:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_iadd:
   case nir_op_isub:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_bcsel:
   case nir_op_b2f32:
   case nir_op_b2i32:
   case nir_op_b2b32:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      return true;
   default:
      return false;
   }
}

static bool tex_alu_is_trivial(const nir_alu_instr *alu)
{
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      return true;
   default:
      return false;
   }
}

static unsigned count_tex_dag_ops(const nir_def *def,
                                  const struct set *tex_defs,
                                  const struct hash_table *already,
                                  struct hash_table_u64 *slot_to_pval,
                                  struct set *visited,
                                  bool *has_tex_leaf)
{
   if (_mesa_set_search(visited, def))
      return 0u;
   _mesa_set_add(visited, def);
   if (_mesa_hash_table_search(already, def))
      return 0u;
   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_load_const)
      return 0u;
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_tex_state_pco ||
          intr->intrinsic == nir_intrinsic_load_tex_meta_pco ||
          (intr->intrinsic == nir_intrinsic_load_preamble &&
           nir_intrinsic_preamble_class(intr) == nir_preamble_class_general &&
           _mesa_hash_table_u64_search(slot_to_pval, nir_intrinsic_base(intr))))
         *has_tex_leaf = true;
      return 0u;
   }
   if (!_mesa_set_search(tex_defs, def))
      return 0u;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   unsigned cost = tex_alu_is_trivial(alu) ? 0u : 1u;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      cost += count_tex_dag_ops(alu->src[i].src.ssa, tex_defs, already,
                                slot_to_pval, visited, has_tex_leaf);
   }
   return cost;
}

struct preamble_tex_leaf_key {
   uint32_t intrinsic;
   uint32_t num_components;
   uint32_t bit_size;
   uint32_t desc_set;
   uint32_t binding;
   uint32_t component;
   uint32_t elem_val;
};

static uint32_t preamble_tex_leaf_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct preamble_tex_leaf_key));
}

static bool preamble_tex_leaf_eq(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct preamble_tex_leaf_key)) == 0;
}

static nir_def *clone_tex_dag_to_preamble(nir_builder *pb,
                                          nir_def *def,
                                          struct hash_table *remap,
                                          struct hash_table_u64 *slot_to_pval,
                                          struct hash_table_u64 *const_to_def,
                                          struct hash_table *tex_to_def,
                                          void *mem_ctx)
{
   struct hash_entry *e = _mesa_hash_table_search(remap, def);
   if (e)
      return e->data;

   nir_instr *instr = nir_def_instr(def);
   /* Reuse matching load_const / load_tex_*_pco leaves already emitted into the
    * preamble across separate hoisted roots via O(1) hash lookup.
    */
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      if (lc->def.num_components == 1u && lc->def.bit_size == 32u) {
         uint64_t v = (uint64_t)lc->value[0].u32;
         nir_def *existing = _mesa_hash_table_u64_search(const_to_def, v);
         if (existing) {
            _mesa_hash_table_insert(remap, def, existing);
            return existing;
         }
         nir_instr *c = nir_instr_clone(pb->shader, instr);
         nir_builder_instr_insert(pb, c);
         nir_def *cd = nir_instr_def(c);
         _mesa_hash_table_u64_insert(const_to_def, v, cd);
         _mesa_hash_table_insert(remap, def, cd);
         return cd;
      }
      nir_instr *c = nir_instr_clone(pb->shader, instr);
      nir_builder_instr_insert(pb, c);
      nir_def *cd = nir_instr_def(c);
      _mesa_hash_table_insert(remap, def, cd);
      return cd;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_load_preamble) {
         if (nir_intrinsic_preamble_class(intr) == nir_preamble_class_general) {
            nir_def *pv = _mesa_hash_table_u64_search(slot_to_pval,
                                                      nir_intrinsic_base(intr));
            if (pv) {
               _mesa_hash_table_insert(remap, def, pv);
               return pv;
            }
         }
         nir_def *ld = nir_load_preamble(pb, intr->def.num_components,
                                         intr->def.bit_size,
                                         .base = nir_intrinsic_base(intr),
                                         .preamble_class = nir_intrinsic_preamble_class(intr));
         _mesa_hash_table_insert(remap, def, ld);
         return ld;
      }
      struct preamble_tex_leaf_key key = { 0 };
      const bool can_dedup = nir_src_is_const(intr->src[0]);
      if (can_dedup) {
         key = (struct preamble_tex_leaf_key){
            .intrinsic = (uint32_t)intr->intrinsic,
            .num_components = intr->def.num_components,
            .bit_size = intr->def.bit_size,
            .desc_set = nir_intrinsic_desc_set(intr),
            .binding = nir_intrinsic_binding(intr),
            .component = nir_intrinsic_component(intr),
            .elem_val = nir_src_as_uint(intr->src[0]),
         };
         struct hash_entry *te = _mesa_hash_table_search(tex_to_def, &key);
         if (te) {
            _mesa_hash_table_insert(remap, def, te->data);
            return te->data;
         }
      }
      nir_def *elem = clone_tex_dag_to_preamble(pb, intr->src[0].ssa, remap,
                                                slot_to_pval, const_to_def,
                                                tex_to_def, mem_ctx);
      nir_intrinsic_instr *copy = nir_intrinsic_instr_create(pb->shader, intr->intrinsic);
      copy->num_components = intr->def.num_components;
      copy->src[0] = nir_src_for_ssa(elem);
      nir_intrinsic_set_desc_set(copy, nir_intrinsic_desc_set(intr));
      nir_intrinsic_set_binding(copy, nir_intrinsic_binding(intr));
      nir_intrinsic_set_component(copy, nir_intrinsic_component(intr));
      nir_def_init(&copy->instr, &copy->def, intr->def.num_components, intr->def.bit_size);
      nir_builder_instr_insert(pb, &copy->instr);
      if (can_dedup) {
         struct preamble_tex_leaf_key *kcopy = ralloc(mem_ctx, struct preamble_tex_leaf_key);
         *kcopy = key;
         _mesa_hash_table_insert(tex_to_def, kcopy, &copy->def);
      }
      _mesa_hash_table_insert(remap, def, &copy->def);
      return &copy->def;
   }

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   nir_alu_instr *copy = nir_alu_instr_create(pb->shader, alu->op);
   unsigned nsrc = nir_op_infos[alu->op].num_inputs;
   for (unsigned i = 0; i < nsrc; i++) {
      nir_def *s = clone_tex_dag_to_preamble(pb, alu->src[i].src.ssa, remap,
                                             slot_to_pval, const_to_def,
                                             tex_to_def, mem_ctx);
      copy->src[i].src = nir_src_for_ssa(s);
      memcpy(copy->src[i].swizzle, alu->src[i].swizzle, sizeof(copy->src[i].swizzle));
   }
   nir_def_init(&copy->instr, &copy->def, alu->def.num_components, alu->def.bit_size);
   nir_builder_instr_insert(pb, &copy->instr);
   _mesa_hash_table_insert(remap, def, &copy->def);
   return &copy->def;
}

static bool hoist_volcanic_uniform_tex_decode(nir_shader *shader,
                                              pco_data *data,
                                              unsigned preamble_start,
                                              unsigned *next_slot,
                                              unsigned budget)
{
   if (shader->info.internal || *next_slot >= budget)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   struct set *pure_defs = _mesa_pointer_set_create(mem_ctx);
   struct set *has_tex = _mesa_pointer_set_create(mem_ctx);
   struct hash_table *hoisted = _mesa_pointer_hash_table_create(mem_ctx);
   struct util_dynarray roots = UTIL_DYNARRAY_INIT;

   nir_function_impl *entry = nir_shader_get_entrypoint(shader);
   nir_foreach_block (block, entry) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            _mesa_set_add(pure_defs, nir_instr_def(instr));
            continue;
         }
         if (is_hoistable_tex_leaf(instr, data)) {
            nir_def *d = nir_instr_def(instr);
            _mesa_set_add(pure_defs, d);
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_tex_state_pco ||
                intr->intrinsic == nir_intrinsic_load_tex_meta_pco)
               _mesa_set_add(has_tex, d);
            continue;
         }
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (!is_hoistable_tex_alu(alu))
            continue;
         bool ok = true, dep_tex = false;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            nir_def *s = alu->src[i].src.ssa;
            if (!_mesa_set_search(pure_defs, s)) {
               ok = false;
               break;
            }
            if (_mesa_set_search(has_tex, s))
               dep_tex = true;
         }
         if (ok) {
            _mesa_set_add(pure_defs, &alu->def);
            if (dep_tex)
               _mesa_set_add(has_tex, &alu->def);
         }
      }
   }

   /* Collect boundary roots: 32-bit scalar pure tex-decode ALU defs that feed
    * at least one non-pure/non-hoistable consumer (or if condition).
    */
   nir_foreach_block (block, entry) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_def *d = &alu->def;
         if (d->bit_size != 32u || d->num_components != 1u ||
             !_mesa_set_search(has_tex, d))
            continue;
         bool is_root = false;
         nir_foreach_use_including_if (use, d) {
            if (nir_src_is_if(use)) {
               is_root = true;
               break;
            }
            nir_instr *user = nir_src_use_instr(use);
            nir_def *ud = nir_instr_def(user);
            if (!ud || !_mesa_set_search(has_tex, ud)) {
               is_root = true;
               break;
            }
         }
         if (is_root)
            util_dynarray_append(&roots, d);
      }
   }

   bool progress = false;
   nir_function_impl *pimpl = NULL;
   nir_builder pb;
   struct hash_table *remap = _mesa_pointer_hash_table_create(mem_ctx);
   struct hash_table_u64 *slot_to_pval = _mesa_hash_table_u64_create(mem_ctx);
   struct hash_table_u64 *const_to_def = _mesa_hash_table_u64_create(mem_ctx);
   struct hash_table *tex_to_def =
      _mesa_hash_table_create(mem_ctx, preamble_tex_leaf_hash,
                              preamble_tex_leaf_eq);

   /* Respect existing preamble if present; bail out if later shareds already
    * extend beyond it.
    */
   if (*next_slot > 0u) {
      if (preamble_start + *next_slot < data->common.shareds)
         goto out;
      nir_foreach_function_impl (impl, shader) {
         if (impl->function->is_preamble) {
            pimpl = impl;
            break;
         }
      }
      if (!pimpl)
         goto out;
      pb = nir_builder_at(nir_after_block(nir_impl_last_block(pimpl)));
      nir_foreach_instr (pi, nir_impl_last_block(pimpl)) {
         if (pi->type == nir_instr_type_load_const) {
            nir_load_const_instr *plc = nir_instr_as_load_const(pi);
            if (plc->def.num_components == 1u && plc->def.bit_size == 32u) {
               uint64_t v = (uint64_t)plc->value[0].u32;
               if (!_mesa_hash_table_u64_search(const_to_def, v))
                  _mesa_hash_table_u64_insert(const_to_def, v, &plc->def);
            }
         } else if (pi->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *pintr = nir_instr_as_intrinsic(pi);
            if ((pintr->intrinsic == nir_intrinsic_load_tex_state_pco ||
                 pintr->intrinsic == nir_intrinsic_load_tex_meta_pco) &&
                nir_src_is_const(pintr->src[0])) {
               struct preamble_tex_leaf_key *k =
                  ralloc(mem_ctx, struct preamble_tex_leaf_key);
               *k = (struct preamble_tex_leaf_key){
                  .intrinsic = (uint32_t)pintr->intrinsic,
                  .num_components = pintr->def.num_components,
                  .bit_size = pintr->def.bit_size,
                  .desc_set = nir_intrinsic_desc_set(pintr),
                  .binding = nir_intrinsic_binding(pintr),
                  .component = nir_intrinsic_component(pintr),
                  .elem_val = nir_src_as_uint(pintr->src[0]),
               };
               if (!_mesa_hash_table_search(tex_to_def, k))
                  _mesa_hash_table_insert(tex_to_def, k, &pintr->def);
            }
         }
      }
   }

   struct set *visited = _mesa_pointer_set_create(mem_ctx);
   const unsigned min_ops = 4u;
   /* Require enough total saved ops before creating a brand-new preamble so
    * tiny single-texture shaders do not pay preamble header overhead.
    */
   unsigned cand_count = 0u, cand_ops = 0u;
   util_dynarray_foreach (&roots, nir_def *, rp) {
      if (cand_count >= budget - *next_slot)
         break;
      nir_def *r = *rp;
      _mesa_set_clear(visited, NULL);
      bool saw_tex = false;
      unsigned ops = count_tex_dag_ops(r, has_tex, hoisted, slot_to_pval,
                                       visited, &saw_tex);
      if (!saw_tex || ops < min_ops)
         continue;
      cand_count++;
      cand_ops += ops;
   }
   if (!cand_count || (!pimpl && cand_ops < 12u))
      goto out;

   util_dynarray_foreach (&roots, nir_def *, rp) {
      if (*next_slot >= budget)
         break;
      nir_def *r = *rp;
      if (_mesa_hash_table_search(hoisted, r))
         continue;
      _mesa_set_clear(visited, NULL);
      bool saw_tex = false;
      unsigned ops = count_tex_dag_ops(r, has_tex, hoisted, slot_to_pval,
                                       visited, &saw_tex);
      if (!saw_tex || ops < min_ops)
         continue;
      if (!pimpl) {
         nir_function *pfunc = nir_function_create(shader, "preamble");
         pfunc->is_preamble = true;
         pimpl = nir_function_impl_create(pfunc);
         pb = nir_builder_at(nir_after_block(nir_start_block(pimpl)));
      }
      unsigned slot = (*next_slot)++;
      nir_def *pval = clone_tex_dag_to_preamble(&pb, r, remap, slot_to_pval,
                                                const_to_def, tex_to_def,
                                                mem_ctx);
      nir_store_preamble(&pb, pval,
                         .base = slot,
                         .preamble_class = nir_preamble_class_general);
      _mesa_hash_table_u64_insert(slot_to_pval, slot, pval);
      _mesa_hash_table_insert(hoisted, r, r);

      nir_builder eb = nir_builder_at(nir_before_instr(nir_def_instr(r)));
      nir_def *ld = nir_load_preamble(&eb, 1u, 32u,
                                      .base = slot,
                                      .preamble_class = nir_preamble_class_general);
      nir_def_replace(r, ld);
      progress = true;
   }

   if (progress) {
      nir_progress(true, entry, nir_metadata_none);
      nir_progress(true, pimpl, nir_metadata_none);
      NIR_PASS(_, shader, nir_opt_dce);
   }

out:
   util_dynarray_fini(&roots);
   ralloc_free(mem_ctx);
   return progress;
}

bool pco_nir_opt_preamble(nir_shader *shader, pco_data *data, bool is_volcanic)
{
   /* Do not run preamble extraction if the entrypoint itself writes preamble
    * shared registers (e.g. internal/test shaders using store_preamble).
    * Also detect load_workgroup_id directly so stale system_values_read can
    * never let compute preambles clobber sh4..sh7 WGID spill layout.
    */
   bool uses_wgid = false;
   nir_function_impl *entry = nir_shader_get_entrypoint(shader);
   nir_foreach_block (block, entry) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_store_preamble ||
             op == nir_intrinsic_store_preamble_dynamic)
            return false;
         if (op == nir_intrinsic_load_workgroup_id)
            uses_wgid = true;
      }
   }

   unsigned preamble_start = data->common.preamble.start;
   unsigned init_count = data->common.preamble.count;
   unsigned budget = MAX_PREAMBLE_REGS;

   if (is_volcanic) {
      /* Preserve trailing SH headroom for the Volcanic constant pool and avoid
       * crossing graphics shared-register tiers (416 fast draw / 448 in-SH
       * descriptors) solely for preamble values.
       */
      const bool is_compute = shader->info.stage == MESA_SHADER_COMPUTE;
      const unsigned max_stage_sh = 512U - PCO_VOLCANIC_CONST_POOL_HEADROOM;
      const unsigned est_gfx_sh =
         is_compute ? 0U : estimate_volcanic_gfx_sh_usage(shader);
      const unsigned base_sh = MAX2(data->common.shareds, est_gfx_sh);
      const unsigned fast_sh_limit =
         PCO_VOLCANIC_FAST_DRAW_SHAREDS - PCO_VOLCANIC_CONST_POOL_HEADROOM;
      unsigned sh_limit;
      if (is_compute) {
         sh_limit = max_stage_sh;
      } else if (base_sh <= fast_sh_limit) {
         sh_limit = fast_sh_limit;
      } else {
         /* Above fast_sh_limit, avoid risking 416/448 tier crossings or high
          * register-pressure regressions once const_pool reserves SH.
          */
         return false;
      }

      if (init_count > 0U) {
         /* Existing nir_load_preamble ops already use [preamble_start,
          * preamble_start + init_count). Bail out if later allocations
          * already extend past that range to avoid aliasing.
          */
         if (preamble_start + init_count < data->common.shareds)
            return false;
         unsigned used_end = preamble_start + init_count;
         unsigned reserved_end = MAX2(used_end, est_gfx_sh + init_count);
         unsigned avail =
            (sh_limit > reserved_end) ? (sh_limit - reserved_end) : 0U;
         if (!avail)
            return false;
         budget = init_count + MIN2(MAX_PREAMBLE_REGS, avail);
      } else {
         preamble_start = data->common.shareds;
         /* Preserve sh4..sh7 WGID spill BO layout when WorkGroupID is used. */
         if (is_compute &&
             (data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U ||
              uses_wgid ||
              BITSET_TEST(shader->info.system_values_read,
                          SYSTEM_VALUE_WORKGROUP_ID)) &&
             preamble_start < 8U) {
            preamble_start = 8U;
         }
         unsigned reserved_end = MAX2(preamble_start, est_gfx_sh);
         unsigned avail =
            (sh_limit > reserved_end) ? (sh_limit - reserved_end) : 0U;
         if (!avail)
            return false;
         budget = MIN2(MAX_PREAMBLE_REGS, avail);
      }
   } else if (init_count == 0U && data->common.shareds > 0U) {
      preamble_start = data->common.shareds;
   }

   nir_opt_preamble_options options = {
      /* On PowerVR, draw/instance/vertex base sysvals live in vtxin regs
       * which are unavailable in the preamble shader.
       */
      .drawid_uniform = false,
      .subgroup_size_uniform = true,
      .load_workgroup_size_allowed = true,
      .def_size = def_size,
      .preamble_storage_size = {
         [nir_preamble_class_general] = budget,
         [nir_preamble_class_image] = 0u,
         [nir_preamble_class_sampler] = 0u,
      },
      .instr_cost_cb = instr_cost,
      .rewrite_cost_cb = rewrite_cost,
      .avoid_instr_cb = avoid_instr,
      .cb_data = data,
   };

   unsigned size[nir_preamble_num_classes] = { init_count };
   bool progress = false;

   NIR_PASS(progress, shader, nir_opt_preamble, &options, size);
   if (is_volcanic) {
      progress |= hoist_volcanic_uniform_tex_decode(
         shader, data, preamble_start,
         &size[nir_preamble_class_general], budget);
   }
   if (!progress)
      return false;

   assert(size[nir_preamble_class_general] > 0u);
   assert(!size[nir_preamble_class_image] && !size[nir_preamble_class_sampler]);

   data->common.uses.preamble = true;
   data->common.preamble = (pco_range){
      .start = preamble_start,
      .count = size[nir_preamble_class_general],
   };
   data->common.shareds = MAX2(data->common.shareds,
                               preamble_start + size[nir_preamble_class_general]);

   return true;
}

static bool lower_vec_load_preamble(nir_builder *b, nir_intrinsic_instr *intr)
{
   unsigned num_components = nir_intrinsic_dest_components(intr);
   if (num_components == 1u)
      return false;

   unsigned base = nir_intrinsic_base(intr);
   nir_preamble_class preamble_class = nir_intrinsic_preamble_class(intr);

   nir_def *loads[NIR_MAX_VEC_COMPONENTS];

   for (unsigned c = 0u; c < num_components; ++c) {
      loads[c] = nir_load_preamble(b,
                                   1u,
                                   intr->def.bit_size,
                                   .base = base + c,
                                   .preamble_class = preamble_class);
   }

   nir_def_replace(&intr->def, nir_vec(b, loads, num_components));

   return true;
}

static bool lower_vec_store_preamble(nir_builder *b, nir_intrinsic_instr *intr)
{
   unsigned num_components = nir_intrinsic_src_components(intr, 0);
   if (num_components == 1u)
      return false;

   unsigned base = nir_intrinsic_base(intr);
   nir_preamble_class preamble_class = nir_intrinsic_preamble_class(intr);

   for (unsigned c = 0u; c < num_components; ++c) {
      nir_def *chan = nir_channel(b, intr->src[0].ssa, c);
      nir_store_preamble(b,
                         chan,
                         .base = base + c,
                         .preamble_class = preamble_class);
   }

   nir_instr_remove(&intr->instr);

   return true;
}

static bool lower_vec_preamble(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               UNUSED void *cb_data)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_preamble:
      return lower_vec_load_preamble(b, intr);

   case nir_intrinsic_store_preamble:
      return lower_vec_store_preamble(b, intr);

   default:
      break;
   }

   return false;
}

bool pco_nir_lower_preamble_to_scalar(nir_shader *shader)
{
   /* Internal shaders can use the preamble for texture/sampler state words,
    * which shouldn't be scalarised.
    */
   if (shader->info.internal)
      return false;

   return nir_shader_intrinsics_pass(shader,
                                     lower_vec_preamble,
                                     nir_metadata_control_flow,
                                     NULL);
}
