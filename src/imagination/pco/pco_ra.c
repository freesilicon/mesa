/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define PCO_SPILL_MAX_SRC_REGS 4U
#define PCO_SPILL_RESERVED_TEMPS (6U + PCO_SPILL_MAX_SRC_REGS)

/** Live range of an SSA variable. */
struct live_range {
   unsigned channels;
   unsigned start;
   unsigned end;
};

struct live_range_entry {
   unsigned var;
   unsigned start;
   unsigned end;
};

static inline unsigned live_range_sweep_end(unsigned start, unsigned end)
{
   return end <= start ? start + 1U : end;
}

static int cmp_live_range_entry(const void *lhs, const void *rhs)
{
   const struct live_range_entry *a = lhs;
   const struct live_range_entry *b = rhs;

   if (a->start != b->start)
      return (a->start < b->start) ? -1 : 1;
   if (a->end != b->end)
      return (a->end < b->end) ? -1 : 1;
   if (a->var != b->var)
      return (a->var < b->var) ? -1 : 1;
   return 0;
}

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;
   bool no_overrides;

   /** Whether vecs may share registers with others and with vregs. */
   enum {
      PCO_RA_SHARING_OFF,
      PCO_RA_SHARING_MEASURE, /**< Get the number of live temps without it. */
      PCO_RA_SHARING_TRIM, /**< Drop what needs more temps than that. */
      PCO_RA_SHARING_ON,
   } sharing;
   unsigned max_live;
   BITSET_WORD *unshared; /**< Vecs which mustn't share their registers. */
   bool spill_base_emitted;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;
   unsigned retry_temps; /**< Limit to try next instead of spilling, or 0. */

   unsigned temp_alloc_offset;
   unsigned spilled_temps;

   struct util_dynarray unspillable_ssas;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_off;
   pco_ref spill_src_data[PCO_SPILL_MAX_SRC_REGS];
   pco_ref spill_addr;
   pco_ref spill_addr_data;
} pco_ra_ctx;

static void pco_ra_reindex(pco_func *func, pco_ra_ctx *ctx)
{
   if (!ctx || !util_dynarray_num_elements(&ctx->unspillable_ssas, unsigned) ||
       !func->next_ssa) {
      pco_index(func->parent_shader, false);
      return;
   }

   const unsigned old_num_ssas = func->next_ssa;
   void *tmp_ctx = ralloc_context(NULL);
   BITSET_WORD *unspillable =
      rzalloc_array_size(tmp_ctx, sizeof(*unspillable),
                         BITSET_WORDS(old_num_ssas));
   util_dynarray_foreach (&ctx->unspillable_ssas, unsigned, id) {
      if (*id < old_num_ssas)
         BITSET_SET(unspillable, *id);
   }

   struct unspillable_def {
      pco_instr *instr;
      unsigned dest_idx;
   };
   struct util_dynarray defs;
   util_dynarray_init(&defs, tmp_ctx);

   pco_foreach_instr_in_func (instr, func) {
      for (unsigned d = 0; d < instr->num_dests; ++d) {
         if (pco_ref_is_ssa(instr->dest[d]) &&
             instr->dest[d].val < old_num_ssas &&
             BITSET_TEST(unspillable, instr->dest[d].val)) {
            struct unspillable_def def = { .instr = instr, .dest_idx = d };
            util_dynarray_append(&defs, def);
         }
      }
   }

   pco_index(func->parent_shader, false);

   util_dynarray_clear(&ctx->unspillable_ssas);
   util_dynarray_foreach (&defs, struct unspillable_def, def) {
      pco_ref dest = def->instr->dest[def->dest_idx];
      if (pco_ref_is_ssa(dest))
         util_dynarray_append_typed(&ctx->unspillable_ssas, unsigned, dest.val);
   }

   ralloc_free(tmp_ctx);
}

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

/* COMP normally aliases the vector producer. A single component used on
 * the other side of a loop then pins every channel across the back edge.
 * Give those components their own scalar live ranges before coalescing.
 */
static bool split_loop_components(pco_func *func)
{
   unsigned *last = calloc(func->next_ssa, sizeof(*last));
   if (!last)
      return false;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (src, instr)
         last[src->val] = instr->index;
   }

   bool progress = false;
   pco_foreach_instr_in_func_safe (instr, func) {
      if (instr->op != PCO_OP_COMP || !pco_ref_is_ssa(instr->dest[0]) ||
          pco_ref_get_chans(instr->dest[0]) != 1 ||
          !pco_instr_has_default_exec(instr))
         continue;

      pco_ref dest = instr->dest[0];
      pco_foreach_loop_in_func (loop, func) {
         pco_block *prologue =
            pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
         unsigned start = pco_first_instr(prologue)->index;
         if (instr->index >= start || last[dest.val] < start)
            continue;

         pco_builder b = pco_builder_create(func, pco_cursor_after_instr(instr));
         instr->dest[0] = pco_ref_new_ssa_clone(func, dest);
         pco_mbyp(&b, dest, instr->dest[0]);
         progress = true;
         break;
      }
   }
   free(last);
   return progress;
}

static bool preproc_vecs(pco_func *func)
{
   const bool pressure = func->parent_shader->data.volcanic.loop_pressure;
   bool progress = pressure && split_loop_components(func);
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   bool needs_reindex = false;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
            needs_reindex = true;
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   /* Inserted copies have creation-order indices, not program order. Only
    * the vector rewrites require renumbering the SSA values as well.
    */
   if (progress)
      pco_index(func->parent_shader, !needs_reindex);

   return progress;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;
      pco_diag_inc_iter();

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

static void setup_spill_base(pco_func *func,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_shader *shader = func->parent_shader;
   pco_block *first_block = pco_func_first_block(func);
   pco_builder b =
      pco_builder_create(func, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count >= 3U);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

static void ensure_spill_base_emitted(pco_func *func, pco_ra_ctx *ctx)
{
   if (ctx->spill_base_emitted)
      return;

   setup_spill_base(func, ctx->spill_inst_addr_comps);
   ctx->spill_base_emitted = true;
}

static bool spill_is_volcanic(const pco_func *func)
{
   const struct pvr_device_info *dev_info = func->parent_shader->ctx->dev_info;
   return dev_info && dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
}

/* On Volcanic, a slot of all instances in a task is stored contiguously:
 *    task * 128 * spill size + slot * 128 * 4 + instance * 4
 * The instances of a task spill and reload together, so this touches a few cache
 * lines instead of one per instance. The spill base has the first and last term,
 * see the folded spill base in pco_binary_volcanic.c.
 */
static void emit_spill_addr_setup(pco_builder *b,
                                  const pco_ra_ctx *ctx,
                                  unsigned slot)
{
   const unsigned slot_dwords =
      spill_is_volcanic(b->func) ? VOLCANIC_MAX_INSTANCES_PER_TASK : 1U;
   pco_ref imm_off = pco_ref_imm32(slot * slot_dwords);
   pco_movi32(b, ctx->spill_off, imm_off);
   pco_imadd64(b,
               ctx->spill_addr_comps[0],
               ctx->spill_addr_comps[1],
               ctx->spill_off,
               pco_4,
               ctx->spill_inst_addr_comps[0],
               ctx->spill_inst_addr_comps[1],
               pco_ref_null());
}

/* A cache line only has slots of one task, and a task stays on one MCU. Each
 * instance only reads slots which it has stored before, and a write-through
 * store also updates the MCU's copy of the line. So the reloads can use the
 * cache. Don't make the stores write-back as well: a dirty line could reach
 * memory after a shader with another spill size, whose tasks use other
 * addresses, has written there.
 */
static void emit_spill_store(pco_builder *b,
                             const pco_ra_ctx *ctx,
                             unsigned slot)
{
   emit_spill_addr_setup(b, ctx, slot);
   pco_st32(b,
            ctx->spill_data,
            pco_ref_drc(PCO_DRC_0),
            pco_ref_imm8(1),
            ctx->spill_addr_data,
            pco_ref_null(),
            .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);
   pco_wdf(b, pco_ref_drc(PCO_DRC_0));
}

static void emit_spill_load(pco_builder *b,
                            pco_ra_ctx *ctx,
                            pco_ref dst,
                            unsigned dwords,
                            unsigned slot)
{
   const bool volcanic = spill_is_volcanic(b->func);

   /* Consecutive slots of one instance aren't contiguous. */
   if (volcanic && dwords > 1U) {
      pco_ref comps[16];
      assert(dwords <= ARRAY_SIZE(comps));
      for (unsigned c = 0U; c < dwords; ++c) {
         comps[c] = pco_ref_new_ssa32(b->func);
         util_dynarray_append_typed(&ctx->unspillable_ssas, unsigned, comps[c].val);
         emit_spill_load(b, ctx, comps[c], 1U, slot + c);
      }
      pco_vec(b, dst, dwords, comps);
      return;
   }

   emit_spill_addr_setup(b, ctx, slot);
   pco_ld(b,
          dst,
          pco_ref_drc(PCO_DRC_0),
          pco_ref_imm8(dwords),
          ctx->spill_addr,
          .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
   pco_wdf(b, pco_ref_drc(PCO_DRC_0));
}

static pco_cursor spill_after_instr_cursor(pco_instr *instr)
{
   pco_instr *next_instr = pco_next_instr(instr);
   if (next_instr && next_instr->op == PCO_OP_WDF)
      return pco_cursor_after_instr(next_instr);
   return pco_cursor_after_instr(instr);
}

static void spill_reload_src_slot(pco_builder *b,
                                  pco_ra_ctx *ctx,
                                  pco_ref *psrc,
                                  unsigned var_idx,
                                  unsigned slot,
                                  uint32_t *used_src_mask,
                                  unsigned loaded_var[PCO_SPILL_MAX_SRC_REGS],
                                  unsigned loaded_reg[PCO_SPILL_MAX_SRC_REGS],
                                  unsigned *loaded_count)
{
   unsigned reg_idx = ~0U;
   for (unsigned j = 0; j < *loaded_count; ++j) {
      if (loaded_var[j] == var_idx) {
         reg_idx = loaded_reg[j];
         break;
      }
   }

   if (reg_idx == ~0U) {
      unsigned slot_idx = 0U;
      while (slot_idx < PCO_SPILL_MAX_SRC_REGS &&
             (*used_src_mask & BITFIELD_BIT(slot_idx))) {
         ++slot_idx;
      }
      assert(slot_idx < PCO_SPILL_MAX_SRC_REGS);
      *used_src_mask |= BITFIELD_BIT(slot_idx);

      pco_ref dst_reg = ctx->spill_src_data[slot_idx];
      reg_idx = pco_ref_get_temp(dst_reg);
      assert(*loaded_count < PCO_SPILL_MAX_SRC_REGS);
      loaded_var[*loaded_count] = var_idx;
      loaded_reg[*loaded_count] = reg_idx;
      ++(*loaded_count);

      emit_spill_load(b, ctx, dst_reg, 1U, slot);
   }

   psrc->type = PCO_REF_TYPE_REG;
   psrc->reg_class = PCO_REG_CLASS_TEMP;
   psrc->val = reg_idx;
}

static void spill_batch(const unsigned *spill_indices,
                        unsigned spill_count,
                        pco_func *func,
                        pco_ra_ctx *ctx)
{
   assert(spill_count > 0U);
   ensure_spill_base_emitted(func, ctx);

   const unsigned num_ssas = func->next_ssa;
   const unsigned num_vregs = func->next_vreg;
   const unsigned num_spill_vars = num_ssas + num_vregs;
   int32_t *var_to_slot = malloc(num_spill_vars * sizeof(*var_to_slot));
   assert(var_to_slot != NULL);
   for (unsigned i = 0; i < num_spill_vars; ++i)
      var_to_slot[i] = -1;

   for (unsigned k = 0; k < spill_count; ++k) {
      unsigned var = spill_indices[k];
      assert(var < num_spill_vars);
      assert(var_to_slot[var] < 0);
      var_to_slot[var] = (int32_t)(ctx->spilled_temps++);
   }

   const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);
   const unsigned first_src_reg = pco_ref_get_temp(ctx->spill_src_data[0]);

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      bool spilled_dest = false;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val >= num_ssas)
            continue;

         int32_t slot = var_to_slot[pdest->val];
         if (slot < 0)
            continue;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = dest_reg_idx;

         b.cursor = spill_after_instr_cursor(instr);
         emit_spill_store(&b, ctx, (unsigned)slot);
         spilled_dest = true;
         break;
      }

      if (!spilled_dest) {
         pco_foreach_instr_dest_vreg (pdest, instr) {
            if (pdest->val >= num_vregs)
               continue;

            int32_t slot = var_to_slot[num_ssas + pdest->val];
            if (slot < 0)
               continue;

            pdest->type = PCO_REF_TYPE_REG;
            pdest->reg_class = PCO_REG_CLASS_TEMP;
            pdest->val = dest_reg_idx;

            b.cursor = spill_after_instr_cursor(instr);
            emit_spill_store(&b, ctx, (unsigned)slot);
            break;
         }
      }

      uint32_t used_src_mask = 0U;
      pco_foreach_instr_src (psrc, instr) {
         if (!pco_ref_is_reg(*psrc) ||
             pco_ref_get_reg_class(*psrc) != PCO_REG_CLASS_TEMP)
            continue;

         unsigned reg = pco_ref_get_temp(*psrc);
         if (reg >= first_src_reg &&
             reg < first_src_reg + PCO_SPILL_MAX_SRC_REGS) {
            used_src_mask |= BITFIELD_BIT(reg - first_src_reg);
         }
      }

      b.cursor = pco_cursor_before_instr(instr);
      unsigned loaded_var[PCO_SPILL_MAX_SRC_REGS];
      unsigned loaded_reg[PCO_SPILL_MAX_SRC_REGS];
      unsigned loaded_count = 0U;

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val >= num_ssas)
            continue;

         int32_t slot = var_to_slot[psrc->val];
         if (slot < 0)
            continue;

         spill_reload_src_slot(&b, ctx, psrc, psrc->val, (unsigned)slot,
                               &used_src_mask, loaded_var, loaded_reg,
                               &loaded_count);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         if (psrc->val >= num_vregs)
            continue;

         unsigned var_idx = num_ssas + psrc->val;
         int32_t slot = var_to_slot[var_idx];
         if (slot < 0)
            continue;

         spill_reload_src_slot(&b, ctx, psrc, var_idx, (unsigned)slot,
                               &used_src_mask, loaded_var, loaded_reg,
                               &loaded_count);
      }
   }

   free(var_to_slot);
   pco_ra_reindex(func, ctx);
}

static void spill_multi_chan(unsigned ssa,
                             unsigned chans,
                             pco_func *func,
                             pco_ra_ctx *ctx)
{
   assert(chans > 1U);
   ensure_spill_base_emitted(func, ctx);

   const unsigned base_slot = ctx->spilled_temps;
   ctx->spilled_temps += chans;

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));

      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != ssa)
            continue;

         pco_ref def_tmp = pco_ref_new_ssa(func, pco_ref_get_bits(*pdest), chans);
         util_dynarray_append_typed(&ctx->unspillable_ssas, unsigned, def_tmp.val);
         *pdest = def_tmp;

         b.cursor = spill_after_instr_cursor(instr);
         for (unsigned c = 0U; c < chans; ++c) {
            pco_comp(&b, ctx->spill_data, def_tmp, pco_ref_imm8(c));
            emit_spill_store(&b, ctx, base_slot + c);
         }
         break;
      }

      if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) &&
          instr->src[0].val == ssa) {
         unsigned chan = pco_ref_get_imm(instr->src[1]);
         assert(chan < chans);

         b.cursor = pco_cursor_before_instr(instr);
         emit_spill_load(&b, ctx, instr->dest[0],
                         pco_ref_get_chans(instr->dest[0]), base_slot + chan);
         pco_instr_delete(instr);
         continue;
      }

      pco_ref use_tmp = pco_ref_null();
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != ssa)
            continue;

         if (pco_ref_is_null(use_tmp)) {
            use_tmp = pco_ref_new_ssa(func, pco_ref_get_bits(*psrc), chans);
            util_dynarray_append_typed(&ctx->unspillable_ssas, unsigned, use_tmp.val);
            b.cursor = pco_cursor_before_instr(instr);
            emit_spill_load(&b, ctx, use_tmp, chans, base_slot);
         }

         pco_ref repl = use_tmp;
         pco_ref_xfer_mods(&repl, psrc, false);
         *psrc = repl;
      }
   }

   pco_ra_reindex(func, ctx);
}

static void spill_scalar_with_tmp_reload(unsigned var,
                                         pco_func *func,
                                         pco_ra_ctx *ctx)
{
   ensure_spill_base_emitted(func, ctx);

   const unsigned num_ssas = func->next_ssa;
   const bool is_vreg = var >= num_ssas;
   const unsigned target_val = is_vreg ? (var - num_ssas) : var;
   const unsigned slot = ctx->spilled_temps++;
   const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));

      pco_foreach_instr_dest (pdest, instr) {
         bool match = is_vreg ? pco_ref_is_vreg(*pdest) : pco_ref_is_ssa(*pdest);
         if (!match || pdest->val != target_val)
            continue;
         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = dest_reg_idx;
         b.cursor = spill_after_instr_cursor(instr);
         emit_spill_store(&b, ctx, slot);
         break;
      }

      pco_ref reload_tmp = pco_ref_null();
      pco_foreach_instr_src (psrc, instr) {
         bool match = is_vreg ? pco_ref_is_vreg(*psrc) : pco_ref_is_ssa(*psrc);
         if (!match || psrc->val != target_val)
            continue;
         if (pco_ref_is_null(reload_tmp)) {
            reload_tmp = pco_ref_new_ssa(func, pco_ref_get_bits(*psrc), 1U);
            util_dynarray_append_typed(&ctx->unspillable_ssas, unsigned, reload_tmp.val);
            b.cursor = pco_cursor_before_instr(instr);
            emit_spill_load(&b, ctx, reload_tmp, 1U, slot);
         }
         pco_ref repl = reload_tmp;
         pco_ref_xfer_mods(&repl, psrc, false);
         *psrc = repl;
      }
   }

   pco_ra_reindex(func, ctx);
}

static bool split_rpt_vec_mbyps(pco_func *func, pco_ra_ctx *ctx)
{
   bool progress = false;
   unsigned num_ssas = func->next_ssa;
   if (!num_ssas)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   pco_instr **ssa_defs = rzalloc_array_size(mem_ctx, sizeof(*ssa_defs), num_ssas);
   unsigned *ssa_uses = rzalloc_array_size(mem_ctx, sizeof(*ssa_uses), num_ssas);
   BITSET_WORD *unpacked_vecs =
      rzalloc_array_size(mem_ctx, sizeof(*unpacked_vecs), BITSET_WORDS(num_ssas));

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val < num_ssas)
            ssa_defs[pdest->val] = instr;
      }
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val < num_ssas)
            ++ssa_uses[psrc->val];
      }
   }

   pco_foreach_instr_in_func_safe (instr, func) {
      if (instr->op != PCO_OP_MBYP || !pco_instr_has_rpt(instr))
         continue;

      unsigned rpt = pco_instr_get_rpt(instr);
      pco_ref comps[16];
      if (rpt <= 1 || rpt > ARRAY_SIZE(comps))
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      if (!pco_ref_is_ssa(dest) || !pco_ref_is_ssa(src) ||
          pco_ref_get_chans(dest) != rpt || pco_ref_get_chans(src) != rpt ||
          !pco_refs_are_equal(src, pco_ref_reset_mods(src), true))
         continue;

      enum pco_exec_cnd exec_cnd = pco_instr_has_exec_cnd(instr)
                                      ? pco_instr_get_exec_cnd(instr)
                                      : PCO_EXEC_CND_E1_ZX;

      pco_instr *src_def = src.val < num_ssas ? ssa_defs[src.val] : NULL;
      bool can_unpack_vec =
         src_def && src_def->op == PCO_OP_VEC && src_def->num_srcs == rpt &&
         (!pco_instr_has_exec_cnd(src_def) ||
          pco_instr_get_exec_cnd(src_def) == PCO_EXEC_CND_E1_ZX ||
          pco_instr_get_exec_cnd(src_def) == exec_cnd);
      if (can_unpack_vec) {
         for (unsigned u = 0; u < rpt; ++u) {
            if (!pco_ref_is_ssa(src_def->src[u]) ||
                pco_ref_get_chans(src_def->src[u]) != 1) {
               can_unpack_vec = false;
               break;
            }
         }
      }

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      unsigned bits = pco_ref_get_bits(dest);
      for (unsigned u = 0; u < rpt; ++u) {
         pco_ref elem = can_unpack_vec ? src_def->src[u]
                                       : pco_ref_new_ssa(func, bits, 1);
         if (!can_unpack_vec)
            pco_comp(&b, elem, src, pco_ref_val16(u));

         pco_ref dst_elem = pco_ref_new_ssa(func, bits, 1);
         pco_mbyp(&b, dst_elem, elem, .exec_cnd = exec_cnd);
         comps[u] = dst_elem;
      }

      pco_vec(&b, dest, rpt, comps, .exec_cnd = exec_cnd);

      if (can_unpack_vec)
         BITSET_SET(unpacked_vecs, src.val);
      if (src.val < num_ssas)
         --ssa_uses[src.val];

      pco_instr_delete(instr);
      progress = true;
   }

   if (progress) {
      pco_foreach_instr_in_func_safe_rev (instr, func) {
         if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]))
            continue;
         unsigned val = instr->dest[0].val;
         if (val < num_ssas && BITSET_TEST(unpacked_vecs, val) &&
             !ssa_uses[val]) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val < num_ssas && ssa_uses[psrc->val])
                  --ssa_uses[psrc->val];
            }
            pco_instr_delete(instr);
         }
      }

      pco_ra_reindex(func, ctx);
   }

   ralloc_free(mem_ctx);
   return progress;
}

struct wide_vec_load_info {
   pco_instr *instr;
   struct util_dynarray comps;
   bool can_split;
};

static pco_ref ra_offset_byte_ref(pco_builder *b,
                                  pco_func *func,
                                  pco_ref base_ref,
                                  unsigned byte_off,
                                  enum pco_exec_cnd exec_cnd)
{
   if (!byte_off)
      return base_ref;

   if (pco_ref_is_imm(base_ref)) {
      pco_ref sum = pco_ref_new_ssa32(func);
      pco_movi32(b, sum, pco_ref_imm32(pco_ref_get_imm(base_ref) + byte_off),
                 .exec_cnd = exec_cnd);
      return sum;
   }

   pco_ref imm = pco_ref_new_ssa32(func);
   pco_movi32(b, imm, pco_ref_imm32(byte_off), .exec_cnd = exec_cnd);

   if (pco_refs_are_equal(base_ref, pco_zero, true))
      return imm;

   pco_ref base_ssa = base_ref;
   if (!pco_ref_is_ssa(base_ssa)) {
      base_ssa = pco_ref_new_ssa32(func);
      if (pco_ref_is_reg(base_ref) &&
          pco_ref_get_reg_class(base_ref) == PCO_REG_CLASS_SPEC) {
         pco_movs1(b, base_ssa, base_ref, .exec_cnd = exec_cnd);
      } else {
         pco_mbyp(b, base_ssa, base_ref, .exec_cnd = exec_cnd);
      }
   }

   pco_ref sum = pco_ref_new_ssa32(func);
   pco_iadd32(b, sum, base_ssa, imm, pco_ref_null(), .exec_cnd = exec_cnd);
   return sum;
}

static pco_ref ra_offset_addr64_ref(pco_builder *b,
                                    pco_func *func,
                                    pco_ref addr,
                                    unsigned byte_off,
                                    enum pco_exec_cnd exec_cnd)
{
   if (!byte_off)
      return addr;

   pco_ref lo = pco_ref_new_ssa32(func);
   pco_ref hi = pco_ref_new_ssa32(func);
   if (pco_ref_is_ssa(addr)) {
      pco_comp(b, lo, addr, pco_ref_val16(0));
      pco_comp(b, hi, addr, pco_ref_val16(1));
   } else {
      pco_mbyp(b, lo, pco_ref_offset(pco_ref_chans(addr, 1U), 0U),
               .exec_cnd = exec_cnd);
      pco_mbyp(b, hi, pco_ref_offset(pco_ref_chans(addr, 1U), 1U),
               .exec_cnd = exec_cnd);
   }

   pco_ref imm = pco_ref_new_ssa32(func);
   pco_movi32(b, imm, pco_ref_imm32(byte_off), .exec_cnd = exec_cnd);

   pco_ref new_lo = pco_ref_new_ssa32(func);
   pco_ref new_hi = pco_ref_new_ssa32(func);
   pco_add64_32(b, new_lo, new_hi, lo, hi, imm, pco_ref_null(),
                .exec_cnd = exec_cnd);

   pco_ref new_addr = pco_ref_new_ssa(func, 32, 2);
   pco_ref comps[2] = { new_lo, new_hi };
   pco_vec(b, new_addr, 2, comps, .exec_cnd = exec_cnd);
   return new_addr;
}

static pco_ref emit_split_ld_chunk(pco_builder *b,
                                   pco_func *func,
                                   pco_instr *ld,
                                   unsigned off_dwords,
                                   unsigned chunk_dwords,
                                   bool is_last,
                                   enum pco_exec_cnd exec_cnd)
{
   unsigned byte_off = off_dwords * 4U;
   pco_ref dest = pco_ref_new_ssa(func, 32, chunk_dwords);
   bool olchk = pco_instr_has_olchk(ld) && pco_instr_get_olchk(ld);
   bool atom = pco_instr_has_atom(ld) && pco_instr_get_atom(ld);
   bool end = is_last && pco_instr_has_end(ld) && pco_instr_get_end(ld);
   enum pco_mcu_cache_mode_ld cache_mode =
      pco_instr_get_mcu_cache_mode_ld(ld);

   switch (ld->op) {
   case PCO_OP_LD_BUFFER: {
      pco_ref off =
         ra_offset_byte_ref(b, func, ld->src[3], byte_off, exec_cnd);
      pco_ld_buffer(b, dest, ld->src[0], pco_ref_imm8(chunk_dwords),
                    ld->src[2], off,
                    .olchk = olchk, .exec_cnd = exec_cnd, .end = end,
                    .atom = atom, .mcu_cache_mode_ld = cache_mode);
      break;
   }

   case PCO_OP_LD: {
      pco_ref addr =
         ra_offset_addr64_ref(b, func, ld->src[2], byte_off, exec_cnd);
      pco_ld(b, dest, ld->src[0], pco_ref_imm8(chunk_dwords), addr,
             .olchk = olchk, .exec_cnd = exec_cnd, .end = end,
             .atom = atom, .mcu_cache_mode_ld = cache_mode);
      break;
   }

   case PCO_OP_LD_BOUNDED: {
      pco_ref addr = ld->src[2];
      pco_ref off = ld->src[3];
      if (pco_ref_is_reg(addr) &&
          pco_ref_get_reg_class(addr) == PCO_REG_CLASS_SHARED) {
         off = ra_offset_byte_ref(b, func, off, byte_off, exec_cnd);
      } else {
         addr = ra_offset_addr64_ref(b, func, addr, byte_off, exec_cnd);
      }
      pco_ref access_off =
         ra_offset_byte_ref(b, func, ld->src[4], byte_off, exec_cnd);
      pco_ld_bounded(b, dest, ld->src[0], pco_ref_imm8(chunk_dwords),
                     addr, off, access_off, ld->src[5],
                     .olchk = olchk, .exec_cnd = exec_cnd, .end = end,
                     .atom = atom, .mcu_cache_mode_ld = cache_mode);
      break;
   }

   case PCO_OP_LD_BLOCK: {
      pco_ref addr = ld->src[2];
      if (!pco_ref_is_reg(addr) || pco_ref_get_reg_class(addr) != PCO_REG_CLASS_SHARED)
         addr = ra_offset_addr64_ref(b, func, addr, byte_off, exec_cnd);
      pco_ref off = ra_offset_byte_ref(b, func, ld->src[3], byte_off, exec_cnd);
      pco_ld_block(b, dest, ld->src[0], pco_ref_imm8(chunk_dwords),
                   addr, off, ld->src[4], ld->src[5],
                   .olchk = olchk, .exec_cnd = exec_cnd, .end = end,
                   .atom = atom, .mcu_cache_mode_ld = cache_mode);
      break;
   }

   default:
      UNREACHABLE("");
   }

   if (!is_last)
      pco_wdf(b, ld->src[0]);

   return dest;
}

/**
 * \brief Splits multi-channel Volcanic ST32/ST32_BUFFER ops into 1-dword stores
 *        with 2-channel addresses when allocable temps are tight, eliminating
 *        wide addr_data/data_comp vectors that cannot coexist during spilling.
 */
static pco_ref ra_snapshot_temp_scalar(pco_builder *b,
                                         pco_func *func,
                                         pco_ref ref,
                                         enum pco_exec_cnd exec_cnd)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return ref;

   pco_ref tmp = pco_ref_new_ssa32(func);
   pco_mbyp(b, tmp, pco_ref_chans(ref, 1U), .exec_cnd = exec_cnd);
   return tmp;
}

static pco_ref ra_snapshot_temp_addr64(pco_builder *b,
                                         pco_func *func,
                                         pco_ref ref,
                                         enum pco_exec_cnd exec_cnd)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return ref;

   pco_ref lo = pco_ref_new_ssa32(func);
   pco_ref hi = pco_ref_new_ssa32(func);
   pco_mbyp(b, lo, pco_ref_offset(pco_ref_chans(ref, 1U), 0U),
            .exec_cnd = exec_cnd);
   pco_mbyp(b, hi, pco_ref_offset(pco_ref_chans(ref, 1U), 1U),
            .exec_cnd = exec_cnd);
   pco_ref addr2 = pco_ref_new_ssa(func, 32, 2);
   pco_ref comps[2] = { lo, hi };
   pco_vec(b, addr2, 2, comps, .exec_cnd = exec_cnd);
   return addr2;
}

static bool split_volcanic_tight_stores(pco_func *func, pco_ra_ctx *ctx)
{
   const pco_shader *shader = func->parent_shader;
   if (ctx->allocable_temps > 8U || !shader->ctx->dev_info ||
       shader->ctx->dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC)
      return false;

   void *mem_ctx = ralloc_context(NULL);
   unsigned num_ssas = func->next_ssa;
   pco_instr **ssa_defs = rzalloc_array_size(mem_ctx, sizeof(*ssa_defs), MAX2(num_ssas, 1U));
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val < num_ssas)
            ssa_defs[pdest->val] = instr;
      }
   }

   bool progress = false;
   pco_foreach_instr_in_func_safe (instr, func) {
      if (instr->op != PCO_OP_ST32 && instr->op != PCO_OP_ST32_BUFFER)
         continue;

      if (instr->op == PCO_OP_ST32 && !pco_ref_is_null(instr->src[4]))
         continue;

      if (!pco_ref_is_imm(instr->src[2]) || pco_ref_is_null(instr->src[0]) ||
          pco_ref_get_bits(instr->src[0]) != 32U)
         continue;

      unsigned dwords = pco_ref_get_imm(instr->src[2]);
      if (!dwords || dwords > 16U)
         continue;

      bool wide_addr = instr->op == PCO_OP_ST32 &&
                       pco_ref_is_ssa(instr->src[3]) &&
                       pco_ref_get_chans(instr->src[3]) > 2U;
      if (dwords == 1U && !wide_addr)
         continue;

      enum pco_exec_cnd exec_cnd = pco_instr_has_exec_cnd(instr)
                                      ? pco_instr_get_exec_cnd(instr)
                                      : PCO_EXEC_CND_E1_ZX;
      enum pco_mcu_cache_mode_st cache_mode = pco_instr_get_mcu_cache_mode_st(instr);
      bool workgroup_local = pco_instr_has_workgroup_local(instr) &&
                             pco_instr_get_workgroup_local(instr);
      bool idf = pco_instr_has_idf(instr) && pco_instr_get_idf(instr);
      bool end = pco_instr_has_end(instr) && pco_instr_get_end(instr);

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_ref raw_data = instr->src[0];
      pco_ref base_addr = instr->op == PCO_OP_ST32 ? instr->src[3] : pco_ref_null();
      pco_ref buf_off = instr->op == PCO_OP_ST32_BUFFER
                           ? ra_snapshot_temp_scalar(&b, func, instr->src[4], exec_cnd)
                           : pco_ref_null();

      if (instr->op == PCO_OP_ST32) {
         base_addr = ra_snapshot_temp_addr64(&b, func, base_addr, exec_cnd);
         pco_instr *data_def =
            (pco_ref_is_ssa(raw_data) && raw_data.val < num_ssas)
               ? ssa_defs[raw_data.val]
               : NULL;
         pco_instr *addr_def =
            (pco_ref_is_ssa(base_addr) && base_addr.val < num_ssas)
               ? ssa_defs[base_addr.val]
               : NULL;

         if (data_def && addr_def && data_def->op == PCO_OP_COMP &&
             pco_ref_is_ssa(data_def->src[0]) &&
             data_def->src[0].val == base_addr.val &&
             pco_ref_is_imm(data_def->src[1]) &&
             pco_ref_get_imm(data_def->src[1]) == 2U &&
             addr_def->op == PCO_OP_VEC && addr_def->num_srcs == 3U &&
             pco_ref_get_chans(addr_def->src[0]) == 1U &&
             pco_ref_get_chans(addr_def->src[1]) == 1U &&
             pco_ref_get_chans(addr_def->src[2]) == dwords) {
            pco_ref addr2 = pco_ref_new_ssa(func, 32, 2);
            pco_ref addr_comps[2] = { addr_def->src[0], addr_def->src[1] };
            pco_vec(&b, addr2, 2, addr_comps, .exec_cnd = exec_cnd);
            base_addr = addr2;
            raw_data = addr_def->src[2];

            /* The vec may have been given e.g. a constant or shared register,
             * which stores can't use as their data.
             */
            if (dwords == 1U && !pco_ref_is_ssa(raw_data)) {
               pco_ref data = pco_ref_new_ssa32(func);
               pco_mbyp(&b, data, raw_data, .exec_cnd = exec_cnd);
               raw_data = data;
            }
         } else if (pco_ref_get_chans(base_addr) > 2U) {
            pco_ref lo = pco_ref_new_ssa32(func);
            pco_ref hi = pco_ref_new_ssa32(func);
            pco_comp(&b, lo, base_addr, pco_ref_val16(0));
            pco_comp(&b, hi, base_addr, pco_ref_val16(1));
            pco_ref addr2 = pco_ref_new_ssa(func, 32, 2);
            pco_ref addr_comps[2] = { lo, hi };
            pco_vec(&b, addr2, 2, addr_comps, .exec_cnd = exec_cnd);
            base_addr = addr2;
         }
      }

      pco_instr *data_vec =
         (dwords > 1U && pco_ref_is_ssa(raw_data) && raw_data.val < num_ssas)
            ? ssa_defs[raw_data.val]
            : NULL;
      bool can_unpack_data =
         data_vec && data_vec->op == PCO_OP_VEC && data_vec->num_srcs == dwords &&
         (!pco_instr_has_exec_cnd(data_vec) ||
          pco_instr_get_exec_cnd(data_vec) == PCO_EXEC_CND_E1_ZX ||
          pco_instr_get_exec_cnd(data_vec) == exec_cnd);
      if (can_unpack_data) {
         for (unsigned c = 0U; c < dwords; ++c) {
            if (!pco_ref_is_ssa(data_vec->src[c]) ||
                pco_ref_get_chans(data_vec->src[c]) != 1U) {
               can_unpack_data = false;
               break;
            }
         }
      }

      for (unsigned c = 0U; c < dwords; ++c) {
         bool is_last = (c + 1U == dwords);
         pco_ref data_c = raw_data;
         if (can_unpack_data) {
            data_c = data_vec->src[c];
         } else if (dwords > 1U) {
            data_c = pco_ref_new_ssa32(func);
            pco_comp(&b, data_c, raw_data, pco_ref_val16(c));
         }

         if (instr->op == PCO_OP_ST32) {
            pco_ref off_addr =
               ra_offset_addr64_ref(&b, func, base_addr, c * 4U, exec_cnd);
            pco_st32(&b, data_c, instr->src[1], pco_ref_imm8(1), off_addr,
                     instr->src[4], .exec_cnd = exec_cnd,
                     .idf = is_last && idf, .workgroup_local = workgroup_local,
                     .mcu_cache_mode_st = cache_mode, .end = is_last && end);
         } else {
            pco_ref off =
               ra_offset_byte_ref(&b, func, buf_off, c * 4U, exec_cnd);
            pco_st32_buffer(&b, data_c, instr->src[1], pco_ref_imm8(1),
                            instr->src[3], off, .exec_cnd = exec_cnd,
                            .workgroup_local = workgroup_local,
                            .mcu_cache_mode_st = cache_mode,
                            .end = is_last && end);
         }

         if (!is_last)
            pco_wdf(&b, instr->src[1]);
      }

      pco_instr_delete(instr);
      progress = true;
   }

   if (progress) {
      /* Prune dead VEC/COMP chains left behind (e.g. wide addr_data/data_comp). */
      bool dce_progress = true;
      while (dce_progress) {
         pco_diag_inc_iter();
         dce_progress = false;
         unsigned cur_ssas = func->next_ssa;
         unsigned *uses = rzalloc_array_size(mem_ctx, sizeof(*uses), MAX2(cur_ssas, 1U));
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               if (psrc->val < cur_ssas)
                  ++uses[psrc->val];
            }
         }
         pco_foreach_instr_in_func_safe_rev (instr, func) {
            if ((instr->op != PCO_OP_VEC && instr->op != PCO_OP_COMP) ||
                !pco_ref_is_ssa(instr->dest[0]))
               continue;
            unsigned val = instr->dest[0].val;
            if (val < cur_ssas && !uses[val]) {
               pco_instr_delete(instr);
               dce_progress = true;
            }
         }
      }

      pco_ra_reindex(func, ctx);
   }

   ralloc_free(mem_ctx);
   return progress;
}

/**
 * \brief Splits wide DMA loads consumed solely by component extracts into
 *        spillable chunks on RA retry.
 */
static bool split_wide_vec_loads(pco_func *func, pco_ra_ctx *ctx)
{
   unsigned max_chunk =
      (ctx->allocable_temps <= 8U) ? 1U : PCO_SPILL_MAX_SRC_REGS;
   void *mem_ctx = ralloc_context(NULL);
   struct hash_table_u64 *wide_loads = _mesa_hash_table_u64_create(mem_ctx);
   struct util_dynarray load_list;
   util_dynarray_init(&load_list, mem_ctx);

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_LD_BUFFER && instr->op != PCO_OP_LD &&
          instr->op != PCO_OP_LD_BOUNDED && instr->op != PCO_OP_LD_BLOCK)
         continue;

      if (!pco_ref_is_ssa(instr->dest[0]) ||
          pco_ref_get_bits(instr->dest[0]) != 32U ||
          !pco_ref_is_imm(instr->src[1]))
         continue;

      unsigned chans = pco_ref_get_chans(instr->dest[0]);
      unsigned dwords = pco_ref_get_imm(instr->src[1]);
      if (chans <= max_chunk || dwords != chans)
         continue;

      struct wide_vec_load_info *info = rzalloc(mem_ctx, struct wide_vec_load_info);
      info->instr = instr;
      info->can_split = true;
      util_dynarray_init(&info->comps, mem_ctx);

      _mesa_hash_table_u64_insert(wide_loads, instr->dest[0].val, info);
      util_dynarray_append(&load_list, info);
   }

   if (!util_dynarray_num_elements(&load_list, struct wide_vec_load_info *)) {
      ralloc_free(mem_ctx);
      return false;
   }

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src (psrc, instr) {
         if (!pco_ref_is_ssa(*psrc))
            continue;

         struct wide_vec_load_info *info =
            _mesa_hash_table_u64_search(wide_loads, psrc->val);
         if (!info)
            continue;

         if (instr->op == PCO_OP_COMP && psrc == &instr->src[0] &&
             pco_ref_is_imm(instr->src[1]) &&
             pco_ref_get_chans(instr->dest[0]) == 1U &&
             pco_ref_get_imm(instr->src[1]) <
                pco_ref_get_chans(info->instr->dest[0])) {
            util_dynarray_append(&info->comps, instr);
         } else {
            info->can_split = false;
         }
      }
   }

   bool progress = false;
   util_dynarray_foreach (&load_list, struct wide_vec_load_info *, pinfo) {
      struct wide_vec_load_info *info = *pinfo;
      if (!info->can_split)
         continue;

      pco_instr *ld = info->instr;
      unsigned total_chans = pco_ref_get_chans(ld->dest[0]);
      unsigned num_chunks = DIV_ROUND_UP(total_chans, max_chunk);
      pco_ref *chunk_dests = rzalloc_array(mem_ctx, pco_ref, num_chunks);

      enum pco_exec_cnd exec_cnd = pco_instr_has_exec_cnd(ld)
                                      ? pco_instr_get_exec_cnd(ld)
                                      : PCO_EXEC_CND_E1_ZX;
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(ld));

      /* Snapshot any spilled TEMP-reg operands (ctx->spill_src_data) once
       * before emitting multiple split chunks that may later reload/clobber
       * spill_src_data between chunks.
       */
      if (ld->op == PCO_OP_LD_BUFFER) {
         ld->src[3] = ra_snapshot_temp_scalar(&b, func, ld->src[3], exec_cnd);
      } else {
         ld->src[2] = ra_snapshot_temp_addr64(&b, func, ld->src[2], exec_cnd);
         if (ld->op == PCO_OP_LD_BOUNDED || ld->op == PCO_OP_LD_BLOCK) {
            ld->src[3] = ra_snapshot_temp_scalar(&b, func, ld->src[3], exec_cnd);
            ld->src[4] = ra_snapshot_temp_scalar(&b, func, ld->src[4], exec_cnd);
         }
      }

      for (unsigned c = 0; c < num_chunks; ++c) {
         unsigned off = c * max_chunk;
         unsigned chunk = MIN2(max_chunk, total_chans - off);
         chunk_dests[c] = emit_split_ld_chunk(&b, func, ld, off, chunk,
                                              c + 1U == num_chunks, exec_cnd);
      }

      util_dynarray_foreach (&info->comps, pco_instr *, pcomp) {
         pco_instr *comp = *pcomp;
         unsigned orig_chan = pco_ref_get_imm(comp->src[1]);
         unsigned chunk_idx = orig_chan / max_chunk;
         unsigned new_chan = orig_chan % max_chunk;

         if (pco_ref_get_chans(chunk_dests[chunk_idx]) == 1U) {
            assert(new_chan == 0U);
            enum pco_exec_cnd comp_exec = pco_instr_has_exec_cnd(comp)
                                             ? pco_instr_get_exec_cnd(comp)
                                             : PCO_EXEC_CND_E1_ZX;
            pco_builder bc = pco_builder_create(func, pco_cursor_before_instr(comp));
            pco_mbyp(&bc, comp->dest[0], chunk_dests[chunk_idx],
                     .exec_cnd = comp_exec);
            pco_instr_delete(comp);
         } else {
            comp->src[0] = chunk_dests[chunk_idx];
            comp->src[1] = pco_ref_val16(new_chan);
         }
      }

      pco_instr_delete(ld);
      progress = true;
   }

   if (progress)
      pco_ra_reindex(func, ctx);

   ralloc_free(mem_ctx);
   return progress;
}

static bool split_wide_vec_ops(pco_func *func, pco_ra_ctx *ctx)
{
   bool progress = split_volcanic_tight_stores(func, ctx);
   progress |= split_wide_vec_loads(func, ctx);
   return progress;
}

struct dma_addr_preferences {
   BITSET_WORD *nodes;
   unsigned temp_count;
   unsigned reg_count;
   unsigned temp_offset;
};

static unsigned select_dma_addr_reg(unsigned node, BITSET_WORD *available,
                                    void *data, UNUSED bool optimistic)
{
   const struct dma_addr_preferences *prefs = data;
   const unsigned first = __bitset_ffs(available, BITSET_WORDS(prefs->reg_count)) - 1U;
   if (BITSET_TEST(prefs->nodes, node)) {
      const unsigned aligned = ALIGN_POT(first + prefs->temp_offset, 4U) - prefs->temp_offset;
      if (aligned < prefs->temp_count && BITSET_TEST(available, aligned))
         return aligned;
   }
   return first;
}

/* Take the start of the shortest run of positions available to this node, so
 * that longer runs stay intact for vectors.
 */
static unsigned select_packed_reg(UNUSED unsigned node, BITSET_WORD *available,
                                  void *data, UNUSED bool optimistic)
{
   const unsigned reg_count = *(const unsigned *)data;
   unsigned best = ~0U, best_len = ~0U;

   for (unsigned r = 0; r < reg_count; ++r) {
      if (!BITSET_TEST(available, r))
         continue;

      const unsigned start = r;
      while (r < reg_count && BITSET_TEST(available, r))
         ++r;
      if (r - start < best_len) {
         best = start;
         best_len = r - start;
      }
   }

   return best;
}

static unsigned count_used_regs(struct ra_graph *graph,
                                const struct live_range *ranges, unsigned count)
{
   unsigned used = 0;
   for (unsigned v = 0; v < count; ++v) {
      if (ranges[v].start != ~0U)
         used = MAX2(used, ra_get_node_reg(graph, v) + ranges[v].channels);
   }
   return used;
}

struct vreg_dead_gap {
   unsigned start;
   unsigned end;
};

struct vreg_dead_gaps {
   struct util_dynarray gaps;
};

static bool volcanic_op_keeps_d0_open(enum pco_op op)
{
   switch (op) {
   case PCO_OP_KEEP_DMA_OFFSET:
   case PCO_OP_WDF:
   case PCO_OP_COMP:
   case PCO_OP_VEC:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FFLR:
   case PCO_OP_FCEIL:
   case PCO_OP_FSIGN:
   case PCO_OP_ISIGN:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_ADD64_32:
   case PCO_OP_IMADD64:
   case PCO_OP_SCMP:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_FADD_HALF:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_CBS:
   case PCO_OP_FTB:
   case PCO_OP_REV:
   case PCO_OP_COPYSIGN:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_BFI:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF:
   case PCO_OP_QUAD_SWAP_X:
   case PCO_OP_QUAD_SWAP_Y:
   case PCO_OP_FITR:
   case PCO_OP_FITRP:
   case PCO_OP_SMP:
      return true;
   default:
      return false;
   }
}

static unsigned ra_resolve_var(struct hash_table_u64 *overrides,
                               const unsigned *comp_origin,
                               unsigned num_ssas,
                               pco_ref ref)
{
   unsigned var;
   if (pco_ref_is_ssa(ref)) {
      var = ref.val;
      if (comp_origin && comp_origin[var] != ~0U)
         var = comp_origin[var];
   } else if (pco_ref_is_vreg(ref)) {
      var = num_ssas + ref.val;
   } else {
      return ~0U;
   }
   const struct vec_override *override =
      _mesa_hash_table_u64_search(overrides, var);
   return override ? override->ref.val : var;
}

struct bank_avoid_edge {
   unsigned nb;
   uint8_t delta; /* (r_node & 3) == ((r_nb + delta) & 3) is a mod-4 conflict; & 1 is mod-2. */
   uint32_t weight;
};

struct bank_conflict_cost {
   uint64_t mod2;
   uint64_t mod4;
};

static inline bool bank_cost_less(struct bank_conflict_cost a,
                                  struct bank_conflict_cost b)
{
   return a.mod2 < b.mod2 || (a.mod2 == b.mod2 && a.mod4 < b.mod4);
}

static inline unsigned volcanic_alu_read_bank_weight(enum pco_op op)
{
   switch (op) {
   /* FOP family: simultaneous TEMP source reads collide on mod-2 (CXTP)
    * and mod-4 (DXT) read banks. Never add dst<->src edges (free on HW).
    */
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_PSEL:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_SCMP:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_FSIGN:
      return 2U;
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
      return 1U;
   default:
      return 0U;
   }
}

static inline void add_bank_avoid_edge_dir(struct util_dynarray *edges,
                                           unsigned a,
                                           unsigned b,
                                           uint8_t delta,
                                           uint32_t weight)
{
   util_dynarray_foreach (&edges[a], struct bank_avoid_edge, existing) {
      if (existing->nb == b && existing->delta == delta) {
         const uint64_t sum = (uint64_t)existing->weight + weight;
         existing->weight = (uint32_t)MIN2(sum, (uint64_t)(1U << 24));
         return;
      }
   }
   struct bank_avoid_edge e = { .nb = b, .delta = delta, .weight = weight };
   util_dynarray_append(&edges[a], e);
}

static inline void add_bank_avoid_edge(struct util_dynarray *edges,
                                       bool *has_edges,
                                       unsigned a,
                                       unsigned off_a,
                                       unsigned b,
                                       unsigned off_b,
                                       uint32_t weight)
{
   if (a == b || a == ~0U || b == ~0U || weight == 0U)
      return;
   const uint8_t delta_ab = (uint8_t)((off_b - off_a) & 3U);
   const uint8_t delta_ba = (uint8_t)((off_a - off_b) & 3U);
   add_bank_avoid_edge_dir(edges, a, b, delta_ab, weight);
   add_bank_avoid_edge_dir(edges, b, a, delta_ba, weight);
   *has_edges = true;
}

static bool ra_resolve_var_off(struct hash_table_u64 *overrides,
                               const unsigned *comp_origin,
                               const unsigned *comp_off,
                               unsigned num_ssas,
                               pco_ref ref,
                               unsigned *var_out,
                               unsigned *off_out)
{
   unsigned var;
   unsigned off = 0U;
   if (pco_ref_is_ssa(ref)) {
      var = ref.val;
      if (comp_origin && comp_origin[var] != ~0U) {
         off += comp_off ? comp_off[var] : 0U;
         var = comp_origin[var];
      }
   } else if (pco_ref_is_vreg(ref)) {
      var = num_ssas + ref.val;
   } else {
      return false;
   }
   const struct vec_override *override =
      _mesa_hash_table_u64_search(overrides, var);
   if (override) {
      var = override->ref.val;
      off += override->offset;
   }
   *var_out = var;
   *off_out = off;
   return true;
}

static void build_volcanic_read_bank_edges(pco_func *func,
                                           struct hash_table_u64 *overrides,
                                           const unsigned *comp_origin,
                                           const unsigned *comp_off,
                                           unsigned num_ssas,
                                           unsigned num_vregs,
                                           struct util_dynarray *edges,
                                           bool *has_edges,
                                           void *mem_ctx)
{
   const unsigned num_instrs = func->next_instr;
   if (num_instrs == 0U)
      return;

   uint8_t *depth = rzalloc_array_size(mem_ctx, sizeof(*depth), num_instrs);
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));
      const unsigned ls = pco_first_instr(prologue_block)->index;
      const unsigned le = pco_last_instr(epilogue_block)->index;
      if (ls <= le && le < num_instrs) {
         for (unsigned i = ls; i <= le; ++i) {
            if (depth[i] < 3U)
               depth[i]++;
         }
      }
   }

   const unsigned var_lim = num_ssas + num_vregs;
   pco_foreach_instr_in_func (instr, func) {
      const unsigned base_w = volcanic_alu_read_bank_weight(instr->op);
      if (base_w == 0U)
         continue;
      const unsigned d = instr->index < num_instrs ? depth[instr->index] : 0U;
      const uint32_t w = base_w << (3U * d); /* 1x, 8x, 64x, 512x per loop depth */
      const unsigned rpt = pco_instr_has_rpt(instr) ? MAX2(pco_instr_get_rpt(instr), 1U) : 1U;

      struct bank_src_ref {
         unsigned var;
         unsigned off;
         unsigned chans;
      } srcs[8];
      unsigned n_srcs = 0U;

      /* Only simultaneous TEMP source reads (src_i vs src_j, i < j). */
      pco_foreach_instr_src (psrc, instr) {
         unsigned v, off;
         if (n_srcs < ARRAY_SIZE(srcs) &&
             ra_resolve_var_off(overrides, comp_origin, comp_off, num_ssas,
                                *psrc, &v, &off) &&
             v < var_lim) {
            srcs[n_srcs++] = (struct bank_src_ref){
               .var = v,
               .off = off,
               .chans = MAX2(pco_ref_get_chans(*psrc), 1U),
            };
         }
      }

      if (n_srcs < 2U)
         continue;

      for (unsigned c = 0U; c < rpt; ++c) {
         for (unsigned i = 0U; i < n_srcs; ++i) {
            const unsigned off_i = srcs[i].off + (srcs[i].chans > c ? c : 0U);
            for (unsigned j = i + 1U; j < n_srcs; ++j) {
               const unsigned off_j = srcs[j].off + (srcs[j].chans > c ? c : 0U);
               add_bank_avoid_edge(edges, has_edges, srcs[i].var, off_i,
                                   srcs[j].var, off_j, w);
            }
         }
      }
   }

   ralloc_free(depth);
}

static inline void compute_node_bank_cost(const struct util_dynarray *bank_edges,
                                          const unsigned *assigned_reg,
                                          unsigned allocable_temps,
                                          unsigned node,
                                          struct bank_conflict_cost cost_out[4],
                                          bool *has_cost_out)
{
   for (unsigned b = 0U; b < 4U; ++b) {
      cost_out[b].mod2 = 0U;
      cost_out[b].mod4 = 0U;
   }
   *has_cost_out = false;
   if (!bank_edges)
      return;
   util_dynarray_foreach (&bank_edges[node], struct bank_avoid_edge, e) {
      const unsigned r_nb = assigned_reg[e->nb];
      if (r_nb == ~0U || r_nb >= allocable_temps)
         continue;
      const unsigned cb = (r_nb + e->delta) & 3U;
      cost_out[cb].mod4 += e->weight;
      cost_out[cb].mod2 += e->weight;
      cost_out[cb ^ 2U].mod2 += e->weight;
      *has_cost_out = true;
   }
}

static struct bank_conflict_cost
eval_bank_conflict_cost(struct ra_graph *ra_graph,
                        const unsigned *override_regs,
                        const struct util_dynarray *bank_edges,
                        const struct live_range *live_ranges,
                        unsigned num_vars,
                        unsigned allocable_temps)
{
   struct bank_conflict_cost total = { 0U, 0U };
   if (!bank_edges)
      return total;
   for (unsigned v = 0U; v < num_vars; ++v) {
      if (live_ranges[v].start == ~0U)
         continue;
      const unsigned r_v =
         override_regs ? override_regs[v] : ra_get_node_reg(ra_graph, v);
      if (r_v >= allocable_temps)
         continue;
      util_dynarray_foreach (&bank_edges[v], struct bank_avoid_edge, e) {
         if (e->nb <= v || live_ranges[e->nb].start == ~0U)
            continue;
         const unsigned r_nb =
            override_regs ? override_regs[e->nb] : ra_get_node_reg(ra_graph, e->nb);
         if (r_nb >= allocable_temps)
            continue;
         const unsigned cb = (r_nb + e->delta) & 3U;
         if ((r_v & 1U) == (cb & 1U))
            total.mod2 += e->weight;
         if ((r_v & 3U) == cb)
            total.mod4 += e->weight;
      }
   }
   return total;
}

static unsigned eval_war_conflict_count(struct ra_graph *ra_graph,
                                        const struct util_dynarray *war_edges,
                                        const struct live_range *live_ranges,
                                        unsigned num_vars,
                                        unsigned allocable_temps)
{
   unsigned conflicts = 0U;
   if (!war_edges)
      return 0U;
   for (unsigned v = 0U; v < num_vars; ++v) {
      if (live_ranges[v].start == ~0U)
         continue;
      const unsigned r_v = ra_get_node_reg(ra_graph, v);
      if (r_v >= allocable_temps)
         continue;
      const unsigned c_v = MAX2(live_ranges[v].channels, 1U);
      util_dynarray_foreach (&war_edges[v], unsigned, nb) {
         if (*nb <= v || live_ranges[*nb].start == ~0U)
            continue;
         const unsigned r_nb = ra_get_node_reg(ra_graph, *nb);
         if (r_nb >= allocable_temps)
            continue;
         const unsigned c_nb = MAX2(live_ranges[*nb].channels, 1U);
         if (r_v < r_nb + c_nb && r_nb < r_v + c_v)
            conflicts++;
      }
   }
   return conflicts;
}

static bool bank_preserves_scratch_headroom(pco_func *func,
                                            struct ra_graph *ra_graph,
                                            const struct live_range *live_ranges,
                                            const unsigned *base_regs,
                                            unsigned num_vars,
                                            unsigned temp_alloc_offset,
                                            unsigned base_total,
                                            void *mem_ctx)
{
   const unsigned length = func->next_instr;
   if (length == 0U || base_total == 0U || base_total > 128U)
      return true;

   uint64_t (*base_m)[2] = rzalloc_array_size(mem_ctx, sizeof(*base_m), length);
   uint64_t (*cand_m)[2] = rzalloc_array_size(mem_ctx, sizeof(*cand_m), length);
   uint64_t res_m0 = 0ULL, res_m1 = 0ULL;
   for (unsigned r = 0U; r < temp_alloc_offset && r < 128U; ++r) {
      if (r < 64U)
         res_m0 |= 1ULL << r;
      else
         res_m1 |= 1ULL << (r - 64U);
   }
   for (unsigned i = 0U; i < length; ++i) {
      base_m[i][0] = cand_m[i][0] = res_m0;
      base_m[i][1] = cand_m[i][1] = res_m1;
   }

   for (unsigned v = 0U; v < num_vars; ++v) {
      const struct live_range *r = &live_ranges[v];
      if (r->start == ~0U || r->end >= length)
         continue;
      const unsigned chans = MAX2(r->channels, 1U);
      const unsigned b_reg = base_regs[v] + temp_alloc_offset;
      const unsigned c_reg = ra_get_node_reg(ra_graph, v) + temp_alloc_offset;
      uint64_t bm0 = 0ULL, bm1 = 0ULL, cm0 = 0ULL, cm1 = 0ULL;
      for (unsigned c = 0U; c < chans; ++c) {
         if (b_reg + c < 64U)
            bm0 |= 1ULL << (b_reg + c);
         else if (b_reg + c < 128U)
            bm1 |= 1ULL << (b_reg + c - 64U);
         if (c_reg + c < 64U)
            cm0 |= 1ULL << (c_reg + c);
         else if (c_reg + c < 128U)
            cm1 |= 1ULL << (c_reg + c - 64U);
      }
      for (unsigned i = r->start; i <= r->end; ++i) {
         base_m[i][0] |= bm0;
         base_m[i][1] |= bm1;
         cand_m[i][0] |= cm0;
         cand_m[i][1] |= cm1;
      }
   }

   const uint64_t valid0 =
      base_total >= 64U ? ~0ULL : ((1ULL << base_total) - 1ULL);
   const uint64_t valid1 =
      base_total <= 64U ? 0ULL :
      (base_total >= 128U ? ~0ULL : ((1ULL << (base_total - 64U)) - 1ULL));

   bool ok = true;
   for (unsigned i = 0U; i < length; ++i) {
      const uint64_t bfree0 = (~base_m[i][0]) & valid0;
      const uint64_t bfree1 = (~base_m[i][1]) & valid1;
      const uint64_t cfree0 = (~cand_m[i][0]) & valid0;
      const uint64_t cfree1 = (~cand_m[i][1]) & valid1;
      const unsigned b_cnt =
         __builtin_popcountll(bfree0) + __builtin_popcountll(bfree1);
      const unsigned c_cnt =
         __builtin_popcountll(cfree0) + __builtin_popcountll(cfree1);
      if (b_cnt > 0U && c_cnt == 0U) {
         ok = false;
         break;
      }
      /* Check quad-aligned (q, q+1) hole used by vemit_get_even_temp_pair(). */
      bool b_pair = false, c_pair = false;
      for (unsigned q = 0U; q + 1U < base_total; q += 4U) {
         const uint64_t bm = q < 64U ? base_m[i][0] : base_m[i][1];
         const uint64_t cm = q < 64U ? cand_m[i][0] : cand_m[i][1];
         const unsigned sh = q & 63U;
         if (((bm >> sh) & 3ULL) == 0ULL)
            b_pair = true;
         if (((cm >> sh) & 3ULL) == 0ULL)
            c_pair = true;
      }
      if (b_pair && !c_pair) {
         ok = false;
         break;
      }
   }

   ralloc_free(cand_m);
   ralloc_free(base_m);
   return ok;
}

struct war_avoid_prefs {
   unsigned reg_count;
   unsigned occ_ceil;
   unsigned temp_offset;
   unsigned allocable_temps;
   unsigned avoided;
   bool saw_first_war_bad;
   bool use_packed;
   bool high_to_low;
   bool scalars_only;
   bool vecs_only;
   unsigned *assigned_reg;
   const struct live_range *live_ranges;
   struct util_dynarray *neighbors;
   struct util_dynarray *bank_edges;
   const BITSET_WORD *dma_nodes;
   bool *has_edges;
};

static inline void add_war_avoid_edge(struct util_dynarray *neighbors,
                                      bool *has_edges,
                                      unsigned a,
                                      unsigned b)
{
   if (a == b || a == ~0U || b == ~0U)
      return;
   util_dynarray_foreach (&neighbors[a], unsigned, existing) {
      if (*existing == b)
         return;
   }
   util_dynarray_append_typed(&neighbors[a], unsigned, b);
   util_dynarray_append_typed(&neighbors[b], unsigned, a);
   *has_edges = true;
}

static unsigned select_smp_war_avoid_reg(unsigned node, BITSET_WORD *available,
                                         void *data, UNUSED bool optimistic)
{
   struct war_avoid_prefs *prefs = data;
   const unsigned first =
      prefs->use_packed
         ? select_packed_reg(node, available, &prefs->reg_count, optimistic)
         : (__bitset_ffs(available, BITSET_WORDS(prefs->reg_count)) - 1U);
   const unsigned node_chans = MAX2(prefs->live_ranges[node].channels, 1U);
   unsigned pick = first;

   /* Preserve quad alignment for Volcanic global_shmem DMA address bases. */
   if (prefs->dma_nodes && BITSET_TEST(prefs->dma_nodes, node)) {
      const unsigned first_lo =
         __bitset_ffs(available, BITSET_WORDS(prefs->reg_count)) - 1U;
      const unsigned aligned =
         ALIGN_POT(first_lo + prefs->temp_offset, 4U) - prefs->temp_offset;
      if (aligned < prefs->reg_count && BITSET_TEST(available, aligned))
         pick = aligned;
      else
         pick = first_lo;
      prefs->assigned_reg[node] = pick;
      return pick;
   }

   struct bank_conflict_cost bank_cost[4];
   bool has_bank_cost = false;
   if (prefs->bank_edges && prefs->occ_ceil >= node_chans)
      compute_node_bank_cost(prefs->bank_edges, prefs->assigned_reg,
                             prefs->allocable_temps, node,
                             bank_cost, &has_bank_cost);

   const bool check_war =
      prefs->neighbors &&
      util_dynarray_num_elements(&prefs->neighbors[node], unsigned) > 0U &&
      prefs->occ_ceil >= node_chans &&
      (!prefs->scalars_only || node_chans == 1U) &&
      (!prefs->vecs_only || node_chans > 1U);

   BITSET_DECLARE(avoid, 256);
   BITSET_ZERO(avoid);
   bool any_avoid = false;
   if (check_war) {
      util_dynarray_foreach (&prefs->neighbors[node], unsigned, nb) {
         const unsigned r_nb = prefs->assigned_reg[*nb];
         if (r_nb == ~0U)
            continue;
         const unsigned c_nb = MAX2(prefs->live_ranges[*nb].channels, 1U);
         for (unsigned c = 0U; c < c_nb; ++c) {
            if (r_nb + c < 256U) {
               BITSET_SET(avoid, r_nb + c);
               any_avoid = true;
            }
         }
      }
   }

   bool first_war_bad = false;
   if (any_avoid) {
      for (unsigned c = 0U; c < node_chans; ++c) {
         if (first + c < 256U && BITSET_TEST(avoid, first + c)) {
            first_war_bad = true;
            prefs->saw_first_war_bad = true;
            break;
         }
      }
   }

   const bool first_bank_bad =
      has_bank_cost && first < prefs->occ_ceil &&
      (bank_cost[first & 3U].mod2 > 0U || bank_cost[first & 3U].mod4 > 0U);

   if ((first_war_bad || first_bank_bad) && prefs->occ_ceil >= node_chans) {
      /* Pick the lowest-cost (WAR-free, then lexicographic (mod2, mod4)
       * read-bank conflict cost) register inside the occupancy bucket that
       * sits in the shortest contiguous available run, preserving longer
       * aligned holes for vector allocations.
       */
      const unsigned lim =
         MIN2(prefs->occ_ceil, prefs->reg_count) - node_chans;
      unsigned best = ~0U;
      struct bank_conflict_cost best_cost = { UINT64_MAX, UINT64_MAX };
      unsigned best_run = ~0U;
      for (unsigned r = 0U; r <= lim; ++r) {
         const unsigned w_idx = r / BITSET_WORDBITS;
         const unsigned b_idx = r % BITSET_WORDBITS;
         const BITSET_WORD rem = available[w_idx] >> b_idx;
         if (!rem) {
            r = (w_idx + 1U) * BITSET_WORDBITS - 1U;
            continue;
         }
         r += (unsigned)__builtin_ctz(rem);
         if (r > lim)
            break;
         const unsigned run_start = r;
         unsigned run_end = r;
         while (run_end < prefs->reg_count &&
                BITSET_TEST(available, run_end))
            ++run_end;
         const unsigned run_len = run_end - run_start;
         const unsigned cand_end = MIN2(run_end - 1U, lim);
         bool run_has_bank[4] = { false, false, false, false };
         unsigned run_bank_cand[4] = { ~0U, ~0U, ~0U, ~0U };
         for (unsigned step = 0U; step <= cand_end - run_start; ++step) {
            const unsigned cand =
               prefs->high_to_low ? (cand_end - step) : (run_start + step);
            if (!BITSET_TEST(available, cand))
               continue;
            const unsigned b = cand & 3U;
            if (has_bank_cost && run_has_bank[b])
               continue;
            bool ok = true;
            if (any_avoid) {
               for (unsigned c = 0U; c < node_chans; ++c) {
                  if (cand + c < 256U && BITSET_TEST(avoid, cand + c)) {
                     ok = false;
                     break;
                  }
               }
            }
            if (!ok)
               continue;
            if (!has_bank_cost) {
               if (run_len < best_run ||
                   (prefs->high_to_low && run_len == best_run && cand > best)) {
                  best = cand;
                  best_cost.mod2 = 0U;
                  best_cost.mod4 = 0U;
                  best_run = run_len;
               }
               break;
            }
            run_has_bank[b] = true;
            run_bank_cand[b] = cand;
         }
         if (has_bank_cost) {
            for (unsigned b = 0U; b < 4U; ++b) {
               if (!run_has_bank[b])
                  continue;
               const unsigned cand = run_bank_cand[b];
               const struct bank_conflict_cost cost = bank_cost[b];
               const bool cost_eq =
                  cost.mod2 == best_cost.mod2 && cost.mod4 == best_cost.mod4;
               if (bank_cost_less(cost, best_cost) ||
                   (cost_eq &&
                    (run_len < best_run ||
                     (prefs->high_to_low && run_len == best_run && cand > best)))) {
                  best = cand;
                  best_cost = cost;
                  best_run = run_len;
               }
            }
         }
         r = run_end;
      }
      if (best != ~0U) {
         if (first_war_bad) {
            pick = best;
            prefs->avoided++;
         } else if (bank_cost_less(best_cost, bank_cost[first & 3U])) {
            pick = best;
         }
      }
   }

   prefs->assigned_reg[node] = pick;
   return pick;
}

/* Build symmetric soft-avoidance edges between Volcanic SMP register inputs
 * (indirect img base src[1] and coord src[2]) and any variable written
 * strictly between the SMP and its D0 batch drain point. Indirect sampler
 * bases (src[3]) are always staged to SLOT before vemit_smp(), and scalar
 * lod (src[4]) is SH/SLOT-only.
 */
static void build_volcanic_smp_war_edges(pco_func *func,
                                         struct hash_table_u64 *overrides,
                                         const unsigned *comp_origin,
                                         unsigned num_ssas,
                                         unsigned num_vregs,
                                         unsigned max_pending,
                                         struct util_dynarray *neighbors,
                                         bool *has_edges,
                                         unsigned *peak_smp_pending_out)
{
   unsigned peak_smp_pending = 0U;
   struct pending_smp {
      unsigned dst;
      unsigned srcs[2];
      unsigned num_srcs;
   };

   pco_foreach_block_in_func (block, func) {
      struct pending_smp pending[6];
      const unsigned pending_cap = MIN2(MAX2(max_pending, 1U), ARRAY_SIZE(pending));
      unsigned pending_count = 0U;

      pco_foreach_instr_in_block (instr, block) {
         if (instr->op == PCO_OP_COMP || instr->op == PCO_OP_KEEP_DMA_OFFSET ||
             instr->op == PCO_OP_WDF)
            continue;

         bool drains = false;
         if (pending_count > 0U) {
            if (instr->op == PCO_OP_SMP && pending_count > peak_smp_pending)
               peak_smp_pending = pending_count;
            if (!volcanic_op_keeps_d0_open(instr->op) ||
                (instr->op == PCO_OP_SMP && pending_count >= pending_cap)) {
               drains = true;
            } else {
               pco_foreach_instr_src (psrc, instr) {
                  unsigned src_var =
                     ra_resolve_var(overrides, comp_origin, num_ssas, *psrc);
                  if (src_var == ~0U)
                     continue;
                  for (unsigned k = 0U; k < pending_count; ++k) {
                     if (pending[k].dst != ~0U && src_var == pending[k].dst) {
                        drains = true;
                        break;
                     }
                  }
                  if (drains)
                     break;
               }
            }
         }

         if (drains) {
            pending_count = 0U;
         } else if (pending_count > 0U) {
            /* instr executes while pending SMPs are still in flight on D0. */
            pco_foreach_instr_dest (pdest, instr) {
               unsigned dst_var =
                  ra_resolve_var(overrides, comp_origin, num_ssas, *pdest);
               if (dst_var == ~0U || dst_var >= num_ssas + num_vregs)
                  continue;
               for (unsigned k = 0U; k < pending_count; ++k) {
                  for (unsigned s = 0U; s < pending[k].num_srcs; ++s) {
                     add_war_avoid_edge(neighbors, has_edges,
                                        pending[k].srcs[s], dst_var);
                  }
               }
            }
         }

         if (instr->op == PCO_OP_SMP && pending_count < pending_cap) {
            struct pending_smp entry = {
               .dst = instr->num_dests > 0
                         ? ra_resolve_var(overrides, comp_origin, num_ssas,
                                          instr->dest[0])
                         : ~0U,
               .num_srcs = 0U,
            };
            static const unsigned smp_src_idxs[] = { 1U, 2U };
            for (unsigned i = 0U; i < ARRAY_SIZE(smp_src_idxs); ++i) {
               unsigned si = smp_src_idxs[i];
               if (si >= instr->num_srcs)
                  continue;
               unsigned sv =
                  ra_resolve_var(overrides, comp_origin, num_ssas, instr->src[si]);
               if (sv != ~0U && sv < num_ssas + num_vregs)
                  entry.srcs[entry.num_srcs++] = sv;
            }
            if (entry.num_srcs > 0U)
               pending[pending_count++] = entry;
         }
      }
   }
   if (peak_smp_pending_out)
      *peak_smp_pending_out = peak_smp_pending;
}

static void classify_war_neighbors(const struct util_dynarray *war_neighbors,
                                   const struct live_range *live_ranges,
                                   unsigned num_vars,
                                   bool *has_vec_out,
                                   bool *has_scalar_out)
{
   bool has_vec = false, has_scalar = false;
   for (unsigned v = 0U; v < num_vars && (!has_vec || !has_scalar); ++v) {
      if (live_ranges[v].start == ~0U ||
          util_dynarray_num_elements(&war_neighbors[v], unsigned) == 0U)
         continue;
      if (MAX2(live_ranges[v].channels, 1U) > 1U)
         has_vec = true;
      else
         has_scalar = true;
   }
   *has_vec_out = has_vec;
   *has_scalar_out = has_scalar;
}

static unsigned get_var_reg(struct ra_graph *graph,
                            struct hash_table_u64 *overrides,
                            unsigned var);

struct war_reg_iv {
   unsigned start;
   unsigned end;
   unsigned owner; /* var index, or ~0U for pinned/unmovable */
};

struct war_move_rec {
   unsigned var;
   unsigned old_reg;
   unsigned new_reg;
   unsigned chans;
};

static inline void
move_war_reg_iv(struct util_dynarray *reg_ivs,
                unsigned from_reg,
                unsigned to_reg,
                unsigned var)
{
   struct war_reg_iv *ivs = reg_ivs[from_reg].data;
   const unsigned n =
      util_dynarray_num_elements(&reg_ivs[from_reg], struct war_reg_iv);
   for (unsigned j = 0U; j < n; ++j) {
      if (ivs[j].owner == var) {
         const struct war_reg_iv moved = ivs[j];
         ivs[j] = ivs[n - 1U];
         reg_ivs[from_reg].size -= sizeof(struct war_reg_iv);
         util_dynarray_append(&reg_ivs[to_reg], moved);
         return;
      }
   }
}

/* Move contiguous channel intervals in non-aliasing order when old and new
 * vector ranges overlap.
 */
static inline void
move_war_reg_ivs(struct util_dynarray *reg_ivs,
                 unsigned from_base,
                 unsigned to_base,
                 unsigned chans,
                 unsigned var)
{
   if (from_base == to_base)
      return;
   if (to_base > from_base) {
      for (unsigned c = chans; c > 0U; --c)
         move_war_reg_iv(reg_ivs, from_base + c - 1U, to_base + c - 1U, var);
   } else {
      for (unsigned c = 0U; c < chans; ++c)
         move_war_reg_iv(reg_ivs, from_base + c, to_base + c, var);
   }
}

static inline void
rollback_war_moves(struct ra_graph *ra_graph,
                   struct util_dynarray *reg_ivs,
                   struct util_dynarray *batch_moves,
                   unsigned commit_count)
{
   const unsigned total_m =
      util_dynarray_num_elements(batch_moves, struct war_move_rec);
   const struct war_move_rec *ms = batch_moves->data;
   for (unsigned i = total_m; i > commit_count; --i) {
      const struct war_move_rec *m = &ms[i - 1U];
      ra_set_node_reg(ra_graph, m->var, m->old_reg);
      move_war_reg_ivs(reg_ivs, m->new_reg, m->old_reg, m->chans, m->var);
   }
}

static inline unsigned
ra_ref_phys_reg(struct ra_graph *ra_graph,
                struct hash_table_u64 *overrides,
                unsigned num_ssas,
                pco_ref ref)
{
   if (pco_ref_is_ssa(ref)) {
      const struct vec_override *ov =
         _mesa_hash_table_u64_search(overrides, ref.val);
      return ov ? (ra_get_node_reg(ra_graph, ov->ref.val) + ov->offset)
                : ra_get_node_reg(ra_graph, ref.val);
   }
   if (pco_ref_is_vreg(ref))
      return get_var_reg(ra_graph, overrides, num_ssas + ref.val);
   if (pco_ref_is_temp(ref))
      return ref.val;
   return ~0U;
}

/* Reassign eligible single-block scalar SSAs or contiguous multi-channel SSA
 * vector roots (2..8 regs) that trigger a pure-WAR uvsw_d0_reads drain on an
 * in-flight Volcanic SMP batch into dead physical registers inside
 * [0, occ_ceil). This handles both dead lanes of wide coalesced coord vectors
 * and distinct coord vectors that RA colored onto an earlier pending SMP's
 * registers, without raising register count or adding copy instructions.
 * Moves are buffered per batch and committed only when they allow a subsequent
 * SMP to stay in the same D0 batch.
 */
static void
recolor_volcanic_read_banks(pco_func *func,
                            struct ra_graph *ra_graph,
                            struct ra_class **node_classes,
                            struct ra_class *scalar_class,
                            const struct util_dynarray *bank_edges,
                            const struct util_dynarray *bank_interf,
                            const struct util_dynarray *war_neighbors,
                            bool has_war_edges,
                            const struct live_range *live_ranges,
                            unsigned num_ssas,
                            unsigned num_vregs,
                            unsigned num_vars,
                            unsigned occ_limit,
                            unsigned allocable_temps,
                            const BITSET_WORD *dma_nodes,
                            void *mem_ctx)
{
   const unsigned max_regs = MIN2(occ_limit, MIN2(allocable_temps, 256U));
   if (max_regs <= 1U || !bank_edges || !bank_interf || !node_classes || !scalar_class)
      return;

   BITSET_DECLARE(pinned, 256);
   BITSET_ZERO(pinned);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_temp(*pdest)) {
            const unsigned ch = MAX2(pco_ref_get_chans(*pdest), 1U);
            for (unsigned c = 0U; c < ch; ++c) {
               if (pdest->val + c < max_regs)
                  BITSET_SET(pinned, pdest->val + c);
            }
         }
         if (pco_ref_is_idx_reg(*pdest))
            return;
      }
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_temp(*psrc)) {
            const unsigned ch = MAX2(pco_ref_get_chans(*psrc), 1U);
            for (unsigned c = 0U; c < ch; ++c) {
               if (psrc->val + c < max_regs)
                  BITSET_SET(pinned, psrc->val + c);
            }
         }
         if (pco_ref_is_idx_reg(*psrc))
            return;
      }
   }

   unsigned *cur_reg = ralloc_array_size(mem_ctx, sizeof(unsigned), num_vars);
   unsigned *chan_cnt = ralloc_array_size(mem_ctx, sizeof(unsigned), num_vars);
   for (unsigned v = 0U; v < num_vars; ++v) {
      chan_cnt[v] = MAX2(live_ranges[v].channels, 1U);
      cur_reg[v] = live_ranges[v].start != ~0U ? ra_get_node_reg(ra_graph, v) : ~0U;
   }

   const unsigned scalar_lim = num_ssas + num_vregs;
   for (unsigned pass = 0U; pass < 4U; ++pass) {
      bool pass_changed = false;
      for (unsigned v = 0U; v < scalar_lim; ++v) {
         if (live_ranges[v].start == ~0U || chan_cnt[v] != 1U ||
             node_classes[v] != scalar_class || bank_edges[v].size == 0U ||
             (dma_nodes && BITSET_TEST(dma_nodes, v)))
            continue;
         const unsigned old_r = cur_reg[v];
         if (old_r == ~0U || old_r >= max_regs || BITSET_TEST(pinned, old_r))
            continue;

         struct bank_conflict_cost bc[4];
         bool has_bc = false;
         compute_node_bank_cost(bank_edges, cur_reg, max_regs, v, bc, &has_bc);
         if (!has_bc)
            continue;
         const struct bank_conflict_cost old_cost = bc[old_r & 3U];
         if (old_cost.mod2 == 0U && old_cost.mod4 == 0U)
            continue;

         BITSET_DECLARE(forb, 256);
         BITSET_ZERO(forb);
         util_dynarray_foreach (&bank_interf[v], unsigned, nb_p) {
            const unsigned nb = *nb_p;
            const unsigned nr = cur_reg[nb];
            if (nr == ~0U)
               continue;
            const unsigned nch = chan_cnt[nb];
            for (unsigned c = 0U; c < nch; ++c) {
               if (nr + c < max_regs)
                  BITSET_SET(forb, nr + c);
            }
         }
         if (has_war_edges && war_neighbors) {
            util_dynarray_foreach (&war_neighbors[v], unsigned, wb_p) {
               const unsigned wb = *wb_p;
               const unsigned wr = cur_reg[wb];
               if (wr == ~0U)
                  continue;
               const unsigned wch = chan_cnt[wb];
               for (unsigned c = 0U; c < wch; ++c) {
                  if (wr + c < max_regs)
                     BITSET_SET(forb, wr + c);
               }
            }
         }

         /* Never widen encoding from <64 to >=64 or grow past current used count. */
         const unsigned r_lim = old_r < 64U ? MIN2(max_regs, 64U) : max_regs;
         unsigned best_r = old_r;
         struct bank_conflict_cost best_cost = old_cost;
         for (unsigned r = 0U; r < r_lim; ++r) {
            if (r == old_r || BITSET_TEST(forb, r) || BITSET_TEST(pinned, r))
               continue;
            const struct bank_conflict_cost rc = bc[r & 3U];
            if (bank_cost_less(rc, best_cost)) {
               best_cost = rc;
               best_r = r;
               if (best_cost.mod2 == 0U && best_cost.mod4 == 0U)
                  break;
            }
         }
         if (best_r != old_r) {
            cur_reg[v] = best_r;
            ra_set_node_reg(ra_graph, v, best_r);
            pass_changed = true;
         }
      }
      if (!pass_changed)
         break;
   }

   /* Second stage: try 1-to-1 color swaps between a conflicting scalar node v
    * and another scalar node u occupying a better bank (with compatible
    * interference and WAR sets). Keeps exact temp count and occupancy.
    */
   for (unsigned pass = 0U; pass < 2U; ++pass) {
      bool pass_changed = false;
      for (unsigned v = 0U; v < scalar_lim; ++v) {
         if (live_ranges[v].start == ~0U || chan_cnt[v] != 1U ||
             node_classes[v] != scalar_class || bank_edges[v].size == 0U ||
             (dma_nodes && BITSET_TEST(dma_nodes, v)))
            continue;
         const unsigned rv = cur_reg[v];
         if (rv == ~0U || rv >= max_regs || BITSET_TEST(pinned, rv))
            continue;

         struct bank_conflict_cost bcv[4];
         bool has_bcv = false;
         compute_node_bank_cost(bank_edges, cur_reg, max_regs, v, bcv, &has_bcv);
         if (!has_bcv)
            continue;
         const struct bank_conflict_cost v_old = bcv[rv & 3U];
         if (v_old.mod2 == 0U && v_old.mod4 == 0U)
            continue;

         /* Collect single scalar interfering neighbors of v that sit on a
          * strictly better bank for v (only one occupant per target color).
          */
         unsigned occ_node[256];
         uint8_t occ_cnt[256];
         memset(occ_cnt, 0, sizeof(occ_cnt));
         BITSET_DECLARE(v_forb_war, 256);
         BITSET_ZERO(v_forb_war);
         util_dynarray_foreach (&bank_interf[v], unsigned, nb_p) {
            const unsigned nb = *nb_p;
            const unsigned nr = cur_reg[nb];
            if (nr == ~0U)
               continue;
            const unsigned nch = chan_cnt[nb];
            for (unsigned c = 0U; c < nch; ++c) {
               const unsigned reg = nr + c;
               if (reg < max_regs) {
                  occ_node[reg] = nb;
                  if (occ_cnt[reg] < 2U)
                     occ_cnt[reg]++;
               }
            }
         }
         if (has_war_edges && war_neighbors) {
            util_dynarray_foreach (&war_neighbors[v], unsigned, wb_p) {
               const unsigned wb = *wb_p;
               const unsigned wr = cur_reg[wb];
               if (wr == ~0U)
                  continue;
               const unsigned wch = chan_cnt[wb];
               for (unsigned c = 0U; c < wch; ++c) {
                  if (wr + c < max_regs)
                     BITSET_SET(v_forb_war, wr + c);
               }
            }
         }

         const unsigned r_lim = rv < 64U ? MIN2(max_regs, 64U) : max_regs;
         unsigned best_u = ~0U;
         struct bank_conflict_cost best_delta_after = { UINT64_MAX, UINT64_MAX };
         struct bank_conflict_cost cur_pair_base = { 0U, 0U };

         for (unsigned r = 0U; r < r_lim; ++r) {
            if (r == rv || occ_cnt[r] != 1U || BITSET_TEST(pinned, r) ||
                BITSET_TEST(v_forb_war, r))
               continue;
            if (!bank_cost_less(bcv[r & 3U], v_old))
               continue;
            const unsigned u = occ_node[r];
            if (u >= scalar_lim || chan_cnt[u] != 1U ||
                node_classes[u] != scalar_class ||
                (dma_nodes && BITSET_TEST(dma_nodes, u)))
               continue;
            if (cur_reg[u] != r || (r < 64U && rv >= 64U))
               continue;

            /* Check whether v can move to r (only u interferes) AND u can move
             * to rv (no neighbor of u other than v occupies rv or WAR-conflicts).
             */
            bool ok = true;
            util_dynarray_foreach (&bank_interf[u], unsigned, unb_p) {
               const unsigned unb = *unb_p;
               if (unb == v)
                  continue;
               const unsigned unr = cur_reg[unb];
               if (unr == ~0U)
                  continue;
               const unsigned unch = chan_cnt[unb];
               if (rv >= unr && rv < unr + unch) {
                  ok = false;
                  break;
               }
            }
            if (!ok)
               continue;
            if (has_war_edges && war_neighbors) {
               util_dynarray_foreach (&war_neighbors[u], unsigned, uwb_p) {
                  const unsigned uwb = *uwb_p;
                  const unsigned uwr = cur_reg[uwb];
                  if (uwr == ~0U)
                     continue;
                  const unsigned uwch = chan_cnt[uwb];
                  if (rv >= uwr && rv < uwr + uwch) {
                     ok = false;
                     break;
                  }
               }
               if (!ok)
                  continue;
               /* Also check whether u's new reg conflicts with v's WAR? No,
                * v->r already checked via v_forb_war.
                */
            }

            /* Evaluate exact combined pair cost before and after swap (avoiding
             * double-counting any direct bank edge between v and u).
             */
            struct bank_conflict_cost bcu_before[4];
            bool has_bcu = false;
            compute_node_bank_cost(bank_edges, cur_reg, max_regs, u, bcu_before, &has_bcu);
            const struct bank_conflict_cost u_old =
               has_bcu ? bcu_before[r & 3U] : (struct bank_conflict_cost){ 0U, 0U };

            cur_reg[v] = r;
            cur_reg[u] = rv;
            struct bank_conflict_cost bcv_after[4], bcu_after[4];
            bool hv_a = false, hu_a = false;
            compute_node_bank_cost(bank_edges, cur_reg, max_regs, v, bcv_after, &hv_a);
            compute_node_bank_cost(bank_edges, cur_reg, max_regs, u, bcu_after, &hu_a);
            cur_reg[v] = rv;
            cur_reg[u] = r;

            /* Net change = (v_after + u_after) - (v_old + u_old), exact because
             * any mutual edge (v, u) contributes equally to both sides of the
             * sum and swaps symmetrically.
             */
            const struct bank_conflict_cost before = {
               .mod2 = v_old.mod2 + u_old.mod2,
               .mod4 = v_old.mod4 + u_old.mod4,
            };
            const struct bank_conflict_cost after = {
               .mod2 = (hv_a ? bcv_after[r & 3U].mod2 : 0U) +
                       (hu_a ? bcu_after[rv & 3U].mod2 : 0U),
               .mod4 = (hv_a ? bcv_after[r & 3U].mod4 : 0U) +
                       (hu_a ? bcu_after[rv & 3U].mod4 : 0U),
            };
            if (bank_cost_less(after, before)) {
               if (best_u == ~0U ||
                   (int64_t)after.mod2 - (int64_t)before.mod2 <
                      (int64_t)best_delta_after.mod2 - (int64_t)cur_pair_base.mod2 ||
                   ((int64_t)after.mod2 - (int64_t)before.mod2 ==
                       (int64_t)best_delta_after.mod2 - (int64_t)cur_pair_base.mod2 &&
                    (int64_t)after.mod4 - (int64_t)before.mod4 <
                       (int64_t)best_delta_after.mod4 - (int64_t)cur_pair_base.mod4)) {
                  best_u = u;
                  best_delta_after = after;
                  cur_pair_base = before;
               }
            }
         }

         if (best_u != ~0U) {
            const unsigned ru = cur_reg[best_u];
            cur_reg[v] = ru;
            cur_reg[best_u] = rv;
            ra_set_node_reg(ra_graph, v, ru);
            ra_set_node_reg(ra_graph, best_u, rv);
            pass_changed = true;
         }
      }
      if (!pass_changed)
         break;
   }
   ralloc_free(cur_reg);
   ralloc_free(chan_cnt);
}

static inline void record_bank_interf_edge(struct util_dynarray *bank_interf,
                                           unsigned a, unsigned b)
{
   if (!bank_interf || a == b)
      return;
   util_dynarray_append_typed(&bank_interf[a], unsigned, b);
   util_dynarray_append_typed(&bank_interf[b], unsigned, a);
}

static unsigned
repair_smp_war_dead_holes(pco_func *func,
                          struct ra_graph *ra_graph,
                          struct hash_table_u64 *overrides,
                          const struct live_range *live_ranges,
                          const BITSET_WORD *comps,
                          unsigned num_ssas,
                          unsigned num_vregs,
                          unsigned occ_ceil,
                          void *mem_ctx)
{
   const unsigned max_regs = MIN2(occ_ceil, 256U);
   if (max_regs == 0U || func->next_instr == 0U)
      return 0U;

   /* Assign dense sequential positions so intervals stay valid even when
    * instructions were inserted after pco_index_func().
    */
   struct hash_table_u64 *instr_pos = _mesa_hash_table_u64_create(mem_ctx);
   unsigned cur_pos = 0U;
   pco_foreach_block_in_func (block, func) {
      pco_foreach_instr_in_block (instr, block) {
         _mesa_hash_table_u64_insert(instr_pos, (uintptr_t)instr,
                                     (void *)(uintptr_t)(++cur_pos));
      }
   }

   const unsigned ssa_alloc = MAX2(num_ssas, 1U);
   unsigned *ssa_start = ralloc_array_size(mem_ctx, sizeof(unsigned), ssa_alloc);
   unsigned *ssa_end = rzalloc_array_size(mem_ctx, sizeof(unsigned), ssa_alloc);
   pco_block **ssa_block =
      rzalloc_array_size(mem_ctx, sizeof(pco_block *), ssa_alloc);
   bool *ssa_eligible = ralloc_array_size(mem_ctx, sizeof(bool), ssa_alloc);
   unsigned *root_start = ralloc_array_size(mem_ctx, sizeof(unsigned), ssa_alloc);
   unsigned *root_end = rzalloc_array_size(mem_ctx, sizeof(unsigned), ssa_alloc);
   pco_block **root_block =
      rzalloc_array_size(mem_ctx, sizeof(pco_block *), ssa_alloc);
   bool *root_eligible = ralloc_array_size(mem_ctx, sizeof(bool), ssa_alloc);
   memset(ssa_start, 0xff, sizeof(unsigned) * ssa_alloc);
   memset(root_start, 0xff, sizeof(unsigned) * ssa_alloc);
   for (unsigned s = 0U; s < num_ssas; ++s) {
      const unsigned ch = MAX2(live_ranges[s].channels, 1U);
      const bool is_root = (live_ranges[s].start != ~0U &&
                            !_mesa_hash_table_u64_search(overrides, s));
      ssa_eligible[s] = is_root && ch == 1U;
      root_eligible[s] = is_root && ch >= 2U && ch <= 8U;
   }

   struct util_dynarray *reg_ivs =
      rzalloc_array_size(mem_ctx, sizeof(*reg_ivs), max_regs);
   for (unsigned r = 0U; r < max_regs; ++r)
      util_dynarray_init(&reg_ivs[r], mem_ctx);
   BITSET_DECLARE(pinned, 256);
   BITSET_ZERO(pinned);

   unsigned *chan_start_off =
      rzalloc_array_size(mem_ctx, sizeof(unsigned), num_ssas + 1U);
   unsigned total_chans = 0U;
   for (unsigned v = 0U; v < num_ssas; ++v) {
      chan_start_off[v] = total_chans;
      if (live_ranges[v].start != ~0U)
         total_chans += MAX2(live_ranges[v].channels, 1U);
   }
   chan_start_off[num_ssas] = total_chans;
   const unsigned chan_alloc = MAX2(total_chans, 1U);
   unsigned *chan_start = ralloc_array_size(mem_ctx, sizeof(unsigned), chan_alloc);
   memset(chan_start, 0xff, sizeof(unsigned) * chan_alloc);
   unsigned *chan_end = rzalloc_array_size(mem_ctx, sizeof(unsigned), chan_alloc);

   struct util_dynarray ex_zx_positions = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&ex_zx_positions, mem_ctx);
   struct util_dynarray loop_spans = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&loop_spans, mem_ctx);
   struct util_dynarray batch_moves = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&batch_moves, mem_ctx);
   unsigned repaired = 0U;

   pco_foreach_block_in_func (block, func) {
      pco_foreach_instr_in_block (instr, block) {
         const unsigned pos = (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
            instr_pos, (uintptr_t)instr);
         const bool bad_rpt =
            pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1U;
         const bool is_ex_zx =
            pco_instr_has_exec_cnd(instr) &&
            pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_EX_ZX;
         const bool bad_exec =
            pco_instr_has_exec_cnd(instr) &&
            pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX;
         const bool is_phi = !list_is_empty(&instr->phi_srcs);
         const bool multi_dest = instr->num_dests > 1U;
         if (is_ex_zx)
            util_dynarray_append_typed(&ex_zx_positions, unsigned, pos);

         /* Pin any direct hwreg TEMP references; bail on indexed addressing. */
         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_temp(*pdest)) {
               const unsigned chans = MAX2(pco_ref_get_chans(*pdest), 1U);
               for (unsigned c = 0U; c < chans; ++c) {
                  if (pdest->val + c < max_regs)
                     BITSET_SET(pinned, pdest->val + c);
               }
            }
            if (pco_ref_is_idx_reg(*pdest))
               goto out;
         }
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_temp(*psrc)) {
               const unsigned chans = MAX2(pco_ref_get_chans(*psrc), 1U);
               for (unsigned c = 0U; c < chans; ++c) {
                  if (psrc->val + c < max_regs)
                     BITSET_SET(pinned, psrc->val + c);
               }
            }
            if (pco_ref_is_idx_reg(*psrc))
               goto out;
         }

         if (instr->op == PCO_OP_VEC) {
            pco_ref dest = instr->dest[0];
            if (pco_ref_is_ssa(dest)) {
               const struct vec_override *ov =
                  _mesa_hash_table_u64_search(overrides, dest.val);
               const unsigned root = ov ? ov->ref.val : dest.val;
               const unsigned base_off = ov ? ov->offset : 0U;
               if (root < num_ssas && live_ranges[root].start != ~0U) {
                  const unsigned root_chans =
                     MAX2(live_ranges[root].channels, 1U);
                  unsigned off = base_off;
                  pco_foreach_instr_src (psrc, instr) {
                     const unsigned sc = MAX2(pco_ref_get_chans(*psrc), 1U);
                     const bool need_copy =
                        !pco_ref_is_ssa(*psrc) ||
                        !_mesa_hash_table_u64_search(overrides, psrc->val) ||
                        BITSET_TEST(comps, psrc->val);
                     if (need_copy) {
                        for (unsigned c = 0U; c < sc; ++c) {
                           if (off + c < root_chans) {
                              const unsigned slot =
                                 chan_start_off[root] + off + c;
                              chan_start[slot] = MIN2(chan_start[slot], pos);
                              chan_end[slot] = MAX2(chan_end[slot], pos);
                           }
                        }
                     }
                     if (pco_ref_is_ssa(*psrc)) {
                        ssa_eligible[psrc->val] = false;
                        const struct vec_override *sov =
                           _mesa_hash_table_u64_search(overrides, psrc->val);
                        const unsigned sroot = sov ? sov->ref.val : psrc->val;
                        if (sroot < num_ssas && live_ranges[sroot].start != ~0U &&
                            (bad_rpt || bad_exec || is_phi || multi_dest))
                           root_eligible[sroot] = false;
                     }
                     off += sc;
                  }
               }
               ssa_eligible[dest.val] = false;
            }
         } else if (instr->op == PCO_OP_COMP) {
            if (pco_ref_is_ssa(instr->dest[0]))
               ssa_eligible[instr->dest[0].val] = false;
            if (pco_ref_is_ssa(instr->src[0]))
               ssa_eligible[instr->src[0].val] = false;
         }

         pco_foreach_instr_dest_ssa (pdest, instr) {
            const unsigned s = pdest->val;
            const unsigned sc = MAX2(pco_ref_get_chans(*pdest), 1U);
            if (bad_rpt || bad_exec || is_phi || multi_dest ||
                instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP)
               ssa_eligible[s] = false;
            if (ssa_block[s] && ssa_block[s] != block)
               ssa_eligible[s] = false;
            ssa_block[s] = block;
            ssa_start[s] = MIN2(ssa_start[s], pos);
            ssa_end[s] = MAX2(ssa_end[s], pos);

            const struct vec_override *ov =
               _mesa_hash_table_u64_search(overrides, s);
            if (ov && _mesa_hash_table_u64_search(overrides, ov->ref.val))
               goto out;
            const unsigned root = ov ? ov->ref.val : s;
            const unsigned off = ov ? ov->offset : 0U;
            if (root < num_ssas && live_ranges[root].start != ~0U) {
               if (bad_rpt || bad_exec || is_phi || multi_dest)
                  root_eligible[root] = false;
               if (root_block[root] && root_block[root] != block)
                  root_eligible[root] = false;
               root_block[root] = block;
               root_start[root] = MIN2(root_start[root], pos);
               root_end[root] = MAX2(root_end[root], pos);
               const unsigned root_chans = MAX2(live_ranges[root].channels, 1U);
               for (unsigned c = 0U; c < sc; ++c) {
                  if (off + c < root_chans) {
                     const unsigned slot = chan_start_off[root] + off + c;
                     chan_start[slot] = MIN2(chan_start[slot], pos);
                     chan_end[slot] = MAX2(chan_end[slot], pos);
                  }
               }
            }
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            const unsigned s = psrc->val;
            const unsigned sc = MAX2(pco_ref_get_chans(*psrc), 1U);
            if (bad_rpt || bad_exec || is_phi ||
                instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP)
               ssa_eligible[s] = false;
            if (ssa_block[s] && ssa_block[s] != block)
               ssa_eligible[s] = false;
            ssa_block[s] = block;
            ssa_end[s] = MAX2(ssa_end[s], pos);

            const struct vec_override *ov =
               _mesa_hash_table_u64_search(overrides, s);
            const unsigned root = ov ? ov->ref.val : s;
            const unsigned off = ov ? ov->offset : 0U;
            if (root < num_ssas && live_ranges[root].start != ~0U) {
               if (bad_rpt || bad_exec || is_phi)
                  root_eligible[root] = false;
               if (root_block[root] && root_block[root] != block)
                  root_eligible[root] = false;
               root_block[root] = block;
               root_start[root] = MIN2(root_start[root], pos);
               root_end[root] = MAX2(root_end[root], pos);
               const unsigned root_chans = MAX2(live_ranges[root].channels, 1U);
               for (unsigned c = 0U; c < sc; ++c) {
                  if (off + c < root_chans) {
                     const unsigned slot = chan_start_off[root] + off + c;
                     chan_end[slot] = MAX2(chan_end[slot], pos);
                  }
               }
               if (!ov && (sc == root_chans || instr->op == PCO_OP_COMP)) {
                  for (unsigned c = 0U; c < root_chans; ++c) {
                     const unsigned slot = chan_start_off[root] + c;
                     chan_end[slot] = MAX2(chan_end[slot], pos);
                  }
               }
            }
         }
      }
   }

   struct loop_pos_span {
      unsigned start;
      unsigned end;
   };
   pco_foreach_loop_in_func (loop, func) {
      pco_block *pb = pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
      pco_block *eb = pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));
      const unsigned ls = (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
         instr_pos, (uintptr_t)pco_first_instr(pb));
      const unsigned le = (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
         instr_pos, (uintptr_t)pco_last_instr(eb));
      if (ls && le) {
         const struct loop_pos_span sp = { ls, le };
         util_dynarray_append(&loop_spans, sp);
      }
   }

   for (unsigned v = 0U; v < num_ssas; ++v) {
      if (live_ranges[v].start == ~0U)
         continue;
      const unsigned base_reg = ra_get_node_reg(ra_graph, v);
      const unsigned chans = MAX2(live_ranges[v].channels, 1U);
      for (unsigned c = 0U; c < chans; ++c) {
         const unsigned r = base_reg + c;
         if (r >= max_regs)
            continue;
         const unsigned slot = chan_start_off[v] + c;
         const unsigned st = chan_start[slot];
         unsigned en = chan_end[slot];
         if (st == ~0U)
            continue;
         if (en < st) {
            BITSET_SET(pinned, r);
            if (chans >= 2U)
               root_eligible[v] = false;
            continue;
         }
         util_dynarray_foreach (&loop_spans, struct loop_pos_span, lp) {
            if (st < lp->start && en > lp->start && en < lp->end)
               en = lp->end;
         }
         chan_end[slot] = en;
         const struct war_reg_iv iv = {
            .start = st,
            .end = en,
            .owner = ((chans == 1U && ssa_eligible[v]) ||
                      (chans >= 2U && root_eligible[v])) ? v : ~0U,
         };
         util_dynarray_append(&reg_ivs[r], iv);
      }
   }

   if (num_vregs > 0U) {
      unsigned *vreg_s = ralloc_array_size(mem_ctx, sizeof(unsigned), num_vregs);
      unsigned *vreg_e = rzalloc_array_size(mem_ctx, sizeof(unsigned), num_vregs);
      memset(vreg_s, 0xff, sizeof(unsigned) * num_vregs);
      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block (instr, block) {
            const unsigned pos = (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
               instr_pos, (uintptr_t)instr);
            pco_foreach_instr_dest_vreg (pdest, instr) {
               vreg_s[pdest->val] = MIN2(vreg_s[pdest->val], pos);
               vreg_e[pdest->val] = MAX2(vreg_e[pdest->val], pos);
               const struct vec_override *vov =
                  _mesa_hash_table_u64_search(overrides, num_ssas + pdest->val);
               if (vov && vov->ref.val < num_ssas)
                  root_eligible[vov->ref.val] = false;
            }
            pco_foreach_instr_src_vreg (psrc, instr) {
               vreg_s[psrc->val] = MIN2(vreg_s[psrc->val], pos);
               vreg_e[psrc->val] = MAX2(vreg_e[psrc->val], pos);
               const struct vec_override *vov =
                  _mesa_hash_table_u64_search(overrides, num_ssas + psrc->val);
               if (vov && vov->ref.val < num_ssas)
                  root_eligible[vov->ref.val] = false;
            }
         }
      }
      for (unsigned v = 0U; v < num_vregs; ++v) {
         const unsigned var = num_ssas + v;
         if (live_ranges[var].start == ~0U || vreg_s[v] == ~0U)
            continue;
         const unsigned r = get_var_reg(ra_graph, overrides, var);
         if (r >= max_regs)
            continue;
         const unsigned st = vreg_s[v];
         unsigned en = vreg_e[v];
         if (en < st) {
            BITSET_SET(pinned, r);
            continue;
         }
         util_dynarray_foreach (&loop_spans, struct loop_pos_span, lp) {
            if (st < lp->start && en > lp->start && en < lp->end)
               en = lp->end;
         }
         const struct war_reg_iv iv = { .start = st, .end = en, .owner = ~0U };
         util_dynarray_append(&reg_ivs[r], iv);
      }
      ralloc_free(vreg_s);
      ralloc_free(vreg_e);
   }

   for (unsigned s = 0U; s < num_ssas; ++s) {
      if (!ssa_eligible[s])
         continue;
      if (ssa_start[s] == ~0U || ssa_end[s] <= ssa_start[s]) {
         ssa_eligible[s] = false;
         continue;
      }
      util_dynarray_foreach (&ex_zx_positions, unsigned, p) {
         if (*p >= ssa_start[s] && *p <= ssa_end[s]) {
            ssa_eligible[s] = false;
            break;
         }
      }
      util_dynarray_foreach (&loop_spans, struct loop_pos_span, lp) {
         if (ssa_start[s] < lp->start && ssa_end[s] > lp->start &&
             ssa_end[s] < lp->end) {
            ssa_eligible[s] = false;
            break;
         }
      }
   }
   for (unsigned r = 0U; r < num_ssas; ++r) {
      if (!root_eligible[r])
         continue;
      if (root_start[r] == ~0U || root_end[r] <= root_start[r]) {
         root_eligible[r] = false;
         continue;
      }
      util_dynarray_foreach (&ex_zx_positions, unsigned, p) {
         if (*p >= root_start[r] && *p <= root_end[r]) {
            root_eligible[r] = false;
            break;
         }
      }
      util_dynarray_foreach (&loop_spans, struct loop_pos_span, lp) {
         if (root_start[r] < lp->start && root_end[r] > lp->start &&
             root_end[r] < lp->end) {
            root_eligible[r] = false;
            break;
         }
      }
   }

   struct pending_phys_smp {
      BITSET_DECLARE(dst_regs, 256);
      BITSET_DECLARE(src_regs, 256);
      unsigned dst_root;
      unsigned src_root[2];
   };

   struct prev_war_batch {
      unsigned start_pos;
      unsigned end_pos;
   };
   struct util_dynarray prev_batches = UTIL_DYNARRAY_INIT;
   util_dynarray_init(&prev_batches, mem_ctx);

   pco_foreach_block_in_func (block, func) {
      struct pending_phys_smp pending[6];
      unsigned pending_count = 0U;
      unsigned commit_count = 0U;
      unsigned batch_start_pos = ~0U;
      util_dynarray_clear(&batch_moves);
      util_dynarray_clear(&prev_batches);

      pco_foreach_instr_in_block (instr, block) {
         if (instr->op == PCO_OP_COMP || instr->op == PCO_OP_KEEP_DMA_OFFSET ||
             instr->op == PCO_OP_WDF)
            continue;

         bool drains = false;
         if (pending_count > 0U) {
            if (!volcanic_op_keeps_d0_open(instr->op) ||
                (instr->op == PCO_OP_SMP && pending_count >= ARRAY_SIZE(pending))) {
               drains = true;
            } else {
               pco_foreach_instr_src (psrc, instr) {
                  const unsigned sr =
                     ra_ref_phys_reg(ra_graph, overrides, num_ssas, *psrc);
                  if (sr == ~0U)
                     continue;
                  const unsigned sc = MAX2(pco_ref_get_chans(*psrc), 1U);
                  for (unsigned k = 0U; k < pending_count && !drains; ++k) {
                     for (unsigned c = 0U; c < sc; ++c) {
                        if (sr + c < 256U &&
                            BITSET_TEST(pending[k].dst_regs, sr + c)) {
                           drains = true;
                           break;
                        }
                     }
                  }
                  if (drains)
                     break;
               }
            }
         }

         if (!drains && pending_count > 0U) {
            BITSET_DECLARE(avoid, 256);
            BITSET_ZERO(avoid);
            for (unsigned k = 0U; k < pending_count; ++k)
               BITSET_OR(avoid, avoid, pending[k].src_regs);

            struct war_move_rec plan[4];
            unsigned plan_count = 0U;
            bool blocked = false;
            BITSET_DECLARE(claimed, 256);
            BITSET_ZERO(claimed);

            pco_foreach_instr_dest (pdest, instr) {
               const unsigned dr =
                  ra_ref_phys_reg(ra_graph, overrides, num_ssas, *pdest);
               if (dr == ~0U)
                  continue;
               const unsigned dc = MAX2(pco_ref_get_chans(*pdest), 1U);
               bool hits = false;
               for (unsigned c = 0U; c < dc; ++c) {
                  if (dr + c < 256U && BITSET_TEST(avoid, dr + c)) {
                     hits = true;
                     break;
                  }
               }
               if (!hits)
                  continue;

               if (!pco_ref_is_ssa(*pdest) || plan_count >= ARRAY_SIZE(plan)) {
                  blocked = true;
                  break;
               }
               const struct vec_override *dov =
                  _mesa_hash_table_u64_search(overrides, pdest->val);
               const unsigned s = dov ? dov->ref.val : pdest->val;
               const unsigned move_chans =
                  s < num_ssas ? MAX2(live_ranges[s].channels, 1U) : 0U;
               bool already_planned = false;
               for (unsigned pi = 0U; pi < plan_count; ++pi) {
                  if (plan[pi].var == s) {
                     already_planned = true;
                     break;
                  }
               }
               if (already_planned)
                  continue;
               bool is_pending_root = false;
               for (unsigned k = 0U; k < pending_count; ++k) {
                  if (pending[k].dst_root == s ||
                      pending[k].src_root[0] == s ||
                      pending[k].src_root[1] == s) {
                     is_pending_root = true;
                     break;
                  }
               }
               const bool movable =
                  !is_pending_root && s < num_ssas &&
                  ((!dov && dc == 1U && move_chans == 1U && ssa_eligible[s]) ||
                   (move_chans >= 2U && root_eligible[s]));
               if (!movable) {
                  blocked = true;
                  break;
               }
               const unsigned old_base = ra_get_node_reg(ra_graph, s);
               const unsigned r_st = move_chans == 1U ? ssa_start[s] : root_start[s];
               const unsigned r_en = move_chans == 1U ? ssa_end[s] : root_end[s];

               BITSET_DECLARE(avoid_all, 256);
               BITSET_COPY(avoid_all, avoid);
               for (unsigned k = 0U; k < pending_count; ++k)
                  BITSET_OR(avoid_all, avoid_all, pending[k].dst_regs);

               unsigned found = ~0U;
               unsigned found_score = ~0U;
               unsigned found_run = ~0U;
               if (max_regs >= move_chans) {
                  for (unsigned cand = 0U; cand <= max_regs - move_chans; ++cand) {
                     if (cand == old_base)
                        continue;
                     bool bad_slot = false;
                     bool any_future_use = false;
                     bool any_past_use = false;
                     bool grows_peak = false;
                     for (unsigned c = 0U; c < move_chans && !bad_slot; ++c) {
                        const unsigned rc = cand + c;
                        if (BITSET_TEST(avoid_all, rc) ||
                            BITSET_TEST(pinned, rc) ||
                            BITSET_TEST(claimed, rc)) {
                           bad_slot = true;
                           break;
                        }
                        unsigned cst = r_st;
                        unsigned cen = r_en;
                        if (move_chans > 1U) {
                           const unsigned slot = chan_start_off[s] + c;
                           cst = chan_start[slot];
                           cen = chan_end[slot];
                           if (cst == ~0U)
                              continue;
                        }
                        if (util_dynarray_num_elements(&reg_ivs[rc],
                                                       struct war_reg_iv) == 0U)
                           grows_peak = true;
                        util_dynarray_foreach (&reg_ivs[rc], struct war_reg_iv, iv) {
                           if (iv->owner == ~0U || iv->owner != s) {
                              if (iv->start <= cen && cst <= iv->end) {
                                 bad_slot = true;
                                 break;
                              }
                              if (iv->start > cen)
                                 any_future_use = true;
                              if (iv->end < cst)
                                 any_past_use = true;
                           }
                        }
                     }
                     if (!bad_slot) {
                        /* Prefer already-used registers with a future consumer
                         * in the shortest contiguous free run, preserving
                         * longer aligned holes for later vector allocations.
                         */
                        unsigned run_l = cand;
                        unsigned run_r = cand + move_chans;
                        while (run_l > 0U &&
                               !BITSET_TEST(avoid_all, run_l - 1U) &&
                               !BITSET_TEST(pinned, run_l - 1U) &&
                               !BITSET_TEST(claimed, run_l - 1U)) {
                           bool free_l = true;
                           util_dynarray_foreach (&reg_ivs[run_l - 1U],
                                                  struct war_reg_iv, iv) {
                              if ((iv->owner == ~0U || iv->owner != s) &&
                                  iv->start <= r_en && r_st <= iv->end) {
                                 free_l = false;
                                 break;
                              }
                           }
                           if (!free_l)
                              break;
                           --run_l;
                        }
                        while (run_r < max_regs &&
                               !BITSET_TEST(avoid_all, run_r) &&
                               !BITSET_TEST(pinned, run_r) &&
                               !BITSET_TEST(claimed, run_r)) {
                           bool free_r = true;
                           util_dynarray_foreach (&reg_ivs[run_r],
                                                  struct war_reg_iv, iv) {
                              if ((iv->owner == ~0U || iv->owner != s) &&
                                  iv->start <= r_en && r_st <= iv->end) {
                                 free_r = false;
                                 break;
                              }
                           }
                           if (!free_r)
                              break;
                           ++run_r;
                        }
                        const unsigned run_len = run_r - run_l;
                        const unsigned score =
                           grows_peak ? 3U
                                      : (any_future_use ? 0U
                                                        : (any_past_use ? 1U : 2U));
                        if (score < found_score ||
                            (score == found_score && run_len < found_run)) {
                           found = cand;
                           found_score = score;
                           found_run = run_len;
                        }
                     }
                  }
               }
               /* If no contiguous free hole exists for a vector coord root, try
                * evicting up to 2 eligible 1-chan SSAs into distinct free 1-reg
                * holes outside [cand, cand + move_chans) without colliding with
                * any previously committed SMP batch's src_regs.
                */
               struct war_move_rec evicts[2];
               unsigned evict_count = 0U;
               if (found == ~0U && move_chans >= 2U && max_regs >= move_chans &&
                   batch_start_pos != ~0U) {
                  for (unsigned cand = 0U;
                       cand <= max_regs - move_chans && found == ~0U; ++cand) {
                     if (cand == old_base)
                        continue;
                     bool hard_bad = false;
                     unsigned blockers[2];
                     unsigned blocker_regs[2];
                     unsigned nblk = 0U;
                     for (unsigned c = 0U; c < move_chans && !hard_bad; ++c) {
                        const unsigned rc = cand + c;
                        if (BITSET_TEST(avoid_all, rc) ||
                            BITSET_TEST(pinned, rc) ||
                            BITSET_TEST(claimed, rc)) {
                           hard_bad = true;
                           break;
                        }
                        const unsigned slot = chan_start_off[s] + c;
                        const unsigned cst = chan_start[slot];
                        const unsigned cen = chan_end[slot];
                        if (cst == ~0U)
                           continue;
                        util_dynarray_foreach (&reg_ivs[rc], struct war_reg_iv, iv) {
                           if (iv->owner != ~0U && iv->owner == s)
                              continue;
                           if (!(iv->start <= cen && cst <= iv->end))
                              continue;
                           if (iv->owner == ~0U || iv->owner >= num_ssas ||
                               !ssa_eligible[iv->owner]) {
                              hard_bad = true;
                              break;
                           }
                           /* Do not evict a blocker that was written inside an
                            * already-committed earlier SMP batch (could reopen
                            * a WAR drain if its old reg was reused there).
                            */
                           bool in_prev = false;
                           util_dynarray_foreach (&prev_batches,
                                                  struct prev_war_batch, pb) {
                              if (ssa_start[iv->owner] <= pb->end_pos &&
                                  pb->start_pos <= ssa_end[iv->owner]) {
                                 in_prev = true;
                                 break;
                              }
                           }
                           if (in_prev) {
                              hard_bad = true;
                              break;
                           }
                           bool pend_b = false;
                           for (unsigned k = 0U; k < pending_count; ++k) {
                              if (pending[k].dst_root == iv->owner ||
                                  pending[k].src_root[0] == iv->owner ||
                                  pending[k].src_root[1] == iv->owner) {
                                 pend_b = true;
                                 break;
                              }
                           }
                           if (pend_b) {
                              hard_bad = true;
                              break;
                           }
                           bool dup = false;
                           for (unsigned bi = 0U; bi < nblk; ++bi) {
                              if (blockers[bi] == iv->owner) {
                                 dup = true;
                                 break;
                              }
                           }
                           if (!dup) {
                              if (nblk >= ARRAY_SIZE(blockers)) {
                                 hard_bad = true;
                                 break;
                              }
                              blockers[nblk] = iv->owner;
                              blocker_regs[nblk] = rc;
                              nblk++;
                           }
                        }
                     }
                     if (hard_bad || nblk == 0U ||
                         plan_count + nblk + 1U > ARRAY_SIZE(plan))
                        continue;
                     for (unsigned bi = 0U; bi < nblk && !hard_bad; ++bi) {
                        for (unsigned pi = 0U; pi < plan_count; ++pi) {
                           if (plan[pi].var == blockers[bi]) {
                              hard_bad = true;
                              break;
                           }
                        }
                     }
                     if (hard_bad)
                        continue;
                     BITSET_DECLARE(ev_claimed, 256);
                     BITSET_COPY(ev_claimed, claimed);
                     for (unsigned c = 0U; c < move_chans; ++c)
                        BITSET_SET(ev_claimed, cand + c);
                     unsigned ev_dst[2] = { ~0U, ~0U };
                     for (unsigned bi = 0U; bi < nblk; ++bi) {
                        const unsigned bv = blockers[bi];
                        const unsigned bst = ssa_start[bv], ben = ssa_end[bv];
                        for (unsigned h = 0U; h < max_regs; ++h) {
                           if (BITSET_TEST(avoid_all, h) ||
                               BITSET_TEST(pinned, h) ||
                               BITSET_TEST(ev_claimed, h))
                              continue;
                           bool busy = false;
                           util_dynarray_foreach (&reg_ivs[h], struct war_reg_iv, iv) {
                              if ((iv->owner == ~0U || iv->owner != bv) &&
                                  iv->start <= ben && bst <= iv->end) {
                                 busy = true;
                                 break;
                              }
                           }
                           if (!busy) {
                              ev_dst[bi] = h;
                              BITSET_SET(ev_claimed, h);
                              break;
                           }
                        }
                        if (ev_dst[bi] == ~0U) {
                           hard_bad = true;
                           break;
                        }
                     }
                     if (hard_bad)
                        continue;
                     found = cand;
                     for (unsigned bi = 0U; bi < nblk; ++bi) {
                        evicts[evict_count++] = (struct war_move_rec){
                           .var = blockers[bi],
                           .old_reg = blocker_regs[bi],
                           .new_reg = ev_dst[bi],
                           .chans = 1U,
                        };
                     }
                  }
               }
               if (found == ~0U) {
                  blocked = true;
                  break;
               }
               for (unsigned ei = 0U; ei < evict_count; ++ei) {
                  BITSET_SET(claimed, evicts[ei].new_reg);
                  plan[plan_count++] = evicts[ei];
               }
               for (unsigned c = 0U; c < move_chans; ++c)
                  BITSET_SET(claimed, found + c);
               plan[plan_count++] = (struct war_move_rec){
                  .var = s,
                  .old_reg = old_base,
                  .new_reg = found,
                  .chans = move_chans,
               };
            }

            if (blocked) {
               drains = true;
            } else if (plan_count > 0U) {
               for (unsigned i = 0U; i < plan_count; ++i) {
                  ra_set_node_reg(ra_graph, plan[i].var, plan[i].new_reg);
                  move_war_reg_ivs(reg_ivs, plan[i].old_reg, plan[i].new_reg,
                                   plan[i].chans, plan[i].var);
                  util_dynarray_append(&batch_moves, plan[i]);
               }
            }
         }

         if (drains) {
            rollback_war_moves(ra_graph, reg_ivs, &batch_moves, commit_count);
            if (commit_count > 0U && batch_start_pos != ~0U) {
               const struct prev_war_batch pb = {
                  .start_pos = batch_start_pos,
                  .end_pos = (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
                     instr_pos, (uintptr_t)instr),
               };
               util_dynarray_append(&prev_batches, pb);
            }
            repaired += commit_count;
            util_dynarray_clear(&batch_moves);
            commit_count = 0U;
            pending_count = 0U;
            batch_start_pos = ~0U;
         }

         if (instr->op == PCO_OP_SMP && pending_count < ARRAY_SIZE(pending)) {
            if (pending_count == 0U)
               batch_start_pos =
                  (unsigned)(uintptr_t)_mesa_hash_table_u64_search(
                     instr_pos, (uintptr_t)instr);
            struct pending_phys_smp entry;
            BITSET_ZERO(entry.dst_regs);
            BITSET_ZERO(entry.src_regs);
            entry.dst_root = ~0U;
            entry.src_root[0] = entry.src_root[1] = ~0U;
            if (instr->num_dests > 0U) {
               const pco_ref d0 = instr->dest[0];
               if (pco_ref_is_ssa(d0)) {
                  const struct vec_override *dov =
                     _mesa_hash_table_u64_search(overrides, d0.val);
                  entry.dst_root = dov ? dov->ref.val : d0.val;
               }
               const unsigned dr =
                  ra_ref_phys_reg(ra_graph, overrides, num_ssas, d0);
               const unsigned dc = MAX2(pco_ref_get_chans(d0), 1U);
               if (dr != ~0U) {
                  for (unsigned c = 0U; c < dc; ++c) {
                     if (dr + c < 256U)
                        BITSET_SET(entry.dst_regs, dr + c);
                  }
               }
            }
            bool any_src = false;
            static const unsigned smp_src_idxs[] = { 1U, 2U };
            for (unsigned i = 0U; i < ARRAY_SIZE(smp_src_idxs); ++i) {
               const unsigned si = smp_src_idxs[i];
               if (si >= instr->num_srcs)
                  continue;
               const pco_ref src = instr->src[si];
               if (pco_ref_is_ssa(src)) {
                  const struct vec_override *sov =
                     _mesa_hash_table_u64_search(overrides, src.val);
                  entry.src_root[i] = sov ? sov->ref.val : src.val;
               }
               const unsigned sr =
                  ra_ref_phys_reg(ra_graph, overrides, num_ssas, src);
               const unsigned sc = MAX2(pco_ref_get_chans(src), 1U);
               if (sr != ~0U) {
                  for (unsigned c = 0U; c < sc; ++c) {
                     if (sr + c < 256U) {
                        BITSET_SET(entry.src_regs, sr + c);
                        any_src = true;
                     }
                  }
               }
            }
            if (any_src) {
               if (pending_count > 0U)
                  commit_count = util_dynarray_num_elements(
                     &batch_moves, struct war_move_rec);
               pending[pending_count++] = entry;
            }
         }
      }

      rollback_war_moves(ra_graph, reg_ivs, &batch_moves, commit_count);
      repaired += commit_count;
   }

out:
   ralloc_free(instr_pos);
   ralloc_free(ssa_start);
   ralloc_free(ssa_end);
   ralloc_free(ssa_block);
   ralloc_free(ssa_eligible);
   ralloc_free(root_start);
   ralloc_free(root_end);
   ralloc_free(root_block);
   ralloc_free(root_eligible);
   ralloc_free(reg_ivs);
   ralloc_free(chan_start_off);
   ralloc_free(chan_start);
   ralloc_free(chan_end);
   util_dynarray_fini(&ex_zx_positions);
   util_dynarray_fini(&loop_spans);
   util_dynarray_fini(&batch_moves);
   return repaired;
}

static inline bool
vreg_dead_during(const struct vreg_dead_gaps *vreg_gaps, unsigned vreg_idx,
                 unsigned ssa_start, unsigned ssa_end)
{
   if (!vreg_gaps)
      return false;

   util_dynarray_foreach (&vreg_gaps[vreg_idx].gaps, struct vreg_dead_gap, gap) {
      if (ssa_start >= gap->start && ssa_end <= gap->end &&
          ssa_start < gap->end)
         return true;
   }

   return false;
}

/* The Volcanic encoder may need an aligned TEMP pair and scalar staging
 * registers for a single instruction. Both inputs and outputs are occupied
 * during that expansion. Include the endpoints of the allocator's ranges.
 */
static unsigned get_var_reg(struct ra_graph *graph,
                            struct hash_table_u64 *overrides,
                            unsigned var);

static void record_live_temps(pco_func *func, struct ra_graph *graph,
                              struct hash_table_u64 *overrides,
                              const struct live_range *ranges, unsigned count,
                              unsigned temp_alloc_offset)
{
   pco_foreach_instr_in_func(instr, func) {
      pco_foreach_instr_dest(pdest, instr) {
         if (pco_ref_is_idx_reg(*pdest))
            return;
         if (pco_ref_is_temp(*pdest) &&
             pdest->val + MAX2(pco_ref_get_chans(*pdest), 1U) > temp_alloc_offset)
            return;
      }
      pco_foreach_instr_src(psrc, instr) {
         if (pco_ref_is_idx_reg(*psrc))
            return;
         if (pco_ref_is_temp(*psrc) &&
             psrc->val + MAX2(pco_ref_get_chans(*psrc), 1U) > temp_alloc_offset)
            return;
      }
   }

   const unsigned length = func->next_instr;
   unsigned *bounds = rzalloc_array_size(graph, sizeof(*bounds), length);
   uint64_t (*masks)[2] = rzalloc_array_size(graph, sizeof(*masks), length);
   uint64_t res_m0 = 0, res_m1 = 0;
   for (unsigned r = 0; r < temp_alloc_offset; r++) {
      if (r < 64U)
         res_m0 |= 1ULL << r;
      else if (r < 128U)
         res_m1 |= 1ULL << (r - 64U);
   }
   for (unsigned i = 0; i < length; i++) {
      bounds[i] = temp_alloc_offset;
      masks[i][0] = res_m0;
      masks[i][1] = res_m1;
   }
   for (unsigned v = 0; v < count; v++) {
      const struct live_range *r = &ranges[v];
      if (r->start == ~0U)
         continue;
      unsigned reg = get_var_reg(graph, overrides, v) + temp_alloc_offset;
      unsigned bound = reg + r->channels;
      uint64_t m0 = 0, m1 = 0;
      for (unsigned c = 0; c < r->channels; c++) {
         unsigned tr = reg + c;
         if (tr < 64U)
            m0 |= 1ULL << tr;
         else if (tr < 128U)
            m1 |= 1ULL << (tr - 64U);
      }
      assert(r->end < length);
      for (unsigned i = r->start; i <= r->end; i++) {
         bounds[i] = MAX2(bounds[i], bound);
         masks[i][0] |= m0;
         masks[i][1] |= m1;
      }
   }

   pco_foreach_instr_in_func(instr, func) {
      instr->live_temps = bounds[instr->index];
      instr->live_temps_mask[0] = masks[instr->index][0];
      instr->live_temps_mask[1] = masks[instr->index][1];
   }
}

/**
 * \brief Marks non-spillable 1-channel SSA/vreg nodes and sets spill costs.
 */
static void set_scalar_spill_costs(pco_func *func,
                                   const pco_ra_ctx *ctx,
                                   struct ra_graph *ra_graph,
                                   const struct live_range *live_ranges,
                                   const BITSET_WORD *unspillable_set,
                                   struct hash_table_u64 *overrides,
                                   BITSET_WORD *non_spillable,
                                   unsigned *uses,
                                   bool relax_src_constraints)
{
   const unsigned num_ssas = func->next_ssa;
   const unsigned num_vregs = func->next_vreg;
   const unsigned num_spill_vars = num_ssas + num_vregs;
   const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);
   const unsigned first_src_reg = pco_ref_get_temp(ctx->spill_src_data[0]);

   memset(non_spillable, 0, BITSET_WORDS(num_spill_vars) * sizeof(*non_spillable));
   memset(uses, 0, num_spill_vars * sizeof(*uses));

   for (unsigned u = 0; u < num_ssas; ++u) {
      if (live_ranges[u].start == ~0U || live_ranges[u].channels != 1U ||
          BITSET_TEST(unspillable_set, u) ||
          _mesa_hash_table_u64_search(overrides, u)) {
         BITSET_SET(non_spillable, u);
      }
   }
   for (unsigned v = 0; v < num_vregs; ++v) {
      unsigned var_idx = num_ssas + v;
      if (live_ranges[var_idx].start == ~0U ||
          (!pco_ref_is_null(func->emc) && func->emc.val == v)) {
         BITSET_SET(non_spillable, var_idx);
      }
   }

   pco_foreach_instr_in_func (instr, func) {
      bool has_spilled_dest = false;
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_reg(*pdest) &&
             pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_TEMP &&
             pco_ref_get_temp(*pdest) == dest_reg_idx) {
            has_spilled_dest = true;
            break;
         }
      }

      unsigned used_src_slots = 0U;
      if (!relax_src_constraints) {
         uint32_t used_src_mask = 0U;
         pco_foreach_instr_src (psrc, instr) {
            if (pco_ref_is_reg(*psrc) &&
                pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_TEMP) {
               unsigned reg = pco_ref_get_temp(*psrc);
               if (reg >= first_src_reg &&
                   reg < first_src_reg + PCO_SPILL_MAX_SRC_REGS) {
                  used_src_mask |= BITFIELD_BIT(reg - first_src_reg);
               }
            }
         }
         used_src_slots = util_bitcount(used_src_mask);
      }

      bool bad_rpt = pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1;
      bool is_phi = !list_is_empty(&instr->phi_srcs);
      bool bad_exec_cnd = pco_instr_has_exec_cnd(instr) &&
                          pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pco_ref_get_chans(*pdest) > 1 || bad_rpt || has_spilled_dest ||
             is_phi || (relax_src_constraints && bad_exec_cnd)) {
            BITSET_SET(non_spillable, pdest->val);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (pco_ref_get_chans(*psrc) > 1 || instr->op == PCO_OP_COMP || is_phi ||
             (!relax_src_constraints &&
              (bad_rpt || used_src_slots >= PCO_SPILL_MAX_SRC_REGS)) ||
             (relax_src_constraints && bad_exec_cnd)) {
            BITSET_SET(non_spillable, psrc->val);
         } else {
            ++uses[psrc->val];
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         if (bad_rpt || has_spilled_dest || is_phi || bad_exec_cnd)
            BITSET_SET(non_spillable, num_ssas + pdest->val);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned var_idx = num_ssas + psrc->val;
         if (instr->op == PCO_OP_COMP || is_phi || bad_exec_cnd ||
             (!relax_src_constraints &&
              (bad_rpt || used_src_slots >= PCO_SPILL_MAX_SRC_REGS))) {
            BITSET_SET(non_spillable, var_idx);
         } else {
            ++uses[var_idx];
         }
      }
   }

   for (unsigned u = 0; u < num_spill_vars; ++u) {
      float cost = BITSET_TEST(non_spillable, u)
                      ? 0.0f
                      : (uses[u] > 0U ? (float)uses[u] : 0.5f);
      ra_set_node_spill_cost(ra_graph, u, cost);
   }
}

/** Where an SSA variable is defined and used. */
struct ssa_info {
   pco_instr *def;
   pco_instr *last_user;
   unsigned first_use; /**< Of the variable or its components. */
   unsigned uses;
   unsigned comp_uses;
   unsigned vec_uses;
   bool other_block; /**< Used in another block than the one defining it. */
};

static struct ssa_info *gather_ssa_info(pco_func *func, void *mem_ctx)
{
   struct ssa_info *infos =
      rzalloc_array_size(mem_ctx, sizeof(*infos), func->next_ssa);

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         struct ssa_info *info = &infos[psrc->val];
         info->last_user = instr;
         info->uses++;
         info->comp_uses += instr->op == PCO_OP_COMP;
         info->vec_uses += instr->op == PCO_OP_VEC;
         info->other_block |= info->def->parent_block != instr->parent_block;

         if (info->def->op == PCO_OP_COMP)
            info = &infos[info->def->src[0].val];
         if (!info->first_use && instr->op != PCO_OP_COMP)
            info->first_use = instr->index;
      }

      pco_foreach_instr_dest_ssa (pdest, instr)
         infos[pdest->val].def = instr;
   }

   return infos;
}

static void add_override(struct hash_table_u64 *overrides,
                         unsigned var,
                         pco_ref ref,
                         unsigned offset)
{
   struct vec_override *override = rzalloc_size(overrides, sizeof(*override));
   override->ref = ref;
   override->offset = offset;
   _mesa_hash_table_u64_insert(overrides, var, override);
}

static unsigned get_var_reg(struct ra_graph *graph,
                            struct hash_table_u64 *overrides,
                            unsigned var)
{
   const struct vec_override *override =
      _mesa_hash_table_u64_search(overrides, var);
   return override ? ra_get_node_reg(graph, override->ref.val) + override->offset
                   : ra_get_node_reg(graph, var);
}

static bool is_plain_copy(const pco_instr *instr)
{
   return instr->op == PCO_OP_MBYP && pco_instr_has_default_exec(instr) &&
          pco_ref_is_ssa(instr->src[0]) &&
          !pco_ref_has_mods_set(instr->src[0]) &&
          pco_ref_get_chans(instr->src[0]) == pco_ref_get_chans(instr->dest[0]);
}

/** Vecs which are built in the registers of the first one. */
struct vec_web {
   pco_instr *first;
   pco_instr *last_user; /**< Of the latest vec. */
   uint32_t common; /**< Sources that all vecs have in common. */
};

/* Returns the value a vec source has been copied from by preproc_vecs(), if it
 * can be in the registers of the vec from the start.
 */
static unsigned vec_src_origin(const struct ssa_info *infos, pco_ref src)
{
   if (!pco_ref_is_ssa(src) || pco_ref_has_mods_set(src) ||
       infos[src.val].uses != 1U || !is_plain_copy(infos[src.val].def))
      return ~0U;

   const pco_ref origin = infos[src.val].def->src[0];
   const struct ssa_info *info = &infos[origin.val];
   if (info->vec_uses || info->comp_uses || info->def->op == PCO_OP_VEC ||
       info->def->op == PCO_OP_COMP || !pco_instr_has_default_exec(info->def))
      return ~0U;

   return origin.val;
}

static void add_to_web(struct vec_web *web,
                       pco_instr *vec,
                       const struct ssa_info *infos,
                       struct hash_table_u64 *overrides,
                       BITSET_WORD *shared_vecs)
{
   const pco_ref regs = web->first->dest[0];
   unsigned offset = 0;

   if (vec != web->first)
      add_override(overrides, vec->dest[0].val, regs, 0);
   BITSET_SET(shared_vecs, vec->dest[0].val);

   for (unsigned s = 0; s < vec->num_srcs; ++s) {
      const pco_ref src = vec->src[s];
      const struct ssa_info *info = pco_ref_is_ssa(src) ? &infos[src.val] : NULL;

      if (web->common & BITFIELD_BIT(s)) {
         /* If the original is already part of others, keep the copy. */
         const unsigned origin = vec_src_origin(infos, src);
         if (!_mesa_hash_table_u64_search(overrides, origin))
            add_override(overrides, origin, regs, offset);
         add_override(overrides, src.val, regs, offset);
      } else if (info && info->uses == 1U && !info->other_block &&
                 (vec == web->first ||
                  info->def->index > web->last_user->index) &&
                 info->def->op != PCO_OP_VEC && info->def->op != PCO_OP_COMP &&
                 pco_instr_has_default_exec(info->def)) {
         /* Nothing uses the previous vec anymore, so write it in place. */
         add_override(overrides, src.val, regs, offset);
      }
      offset += pco_ref_get_chans(src);
   }
   web->last_user = infos[vec->dest[0].val].last_user;
}

/* The gradients and coordinates of a material are often the same for all of its
 * textures, but each sample needs them in consecutive registers. Keep them in
 * the registers of the first vec, and only write what differs before the next
 * sample. This works if a vec isn't used anymore when the next one is built.
 */
static void share_vecs(pco_func *func,
                       const pco_ra_ctx *ctx,
                       const struct ssa_info *infos,
                       struct hash_table_u64 *overrides,
                       BITSET_WORD *shared_vecs)
{
   struct util_dynarray webs = UTIL_DYNARRAY_INIT;

   pco_foreach_instr_in_func (vec, func) {
      if (vec->op != PCO_OP_VEC || vec->num_srcs > 32U ||
          !pco_instr_has_default_exec(vec))
         continue;

      const struct ssa_info *info = &infos[vec->dest[0].val];
      if (!info->uses || info->other_block || info->vec_uses || info->comp_uses)
         continue;

      struct vec_web *match = NULL;
      util_dynarray_foreach (&webs, struct vec_web, web) {
         const pco_instr *user = web->last_user;
         if (web->first->num_srcs != vec->num_srcs || user->index >= vec->index)
            continue;

         bool same_layout = true;
         uint32_t common = 0;
         for (unsigned s = 0; s < vec->num_srcs; ++s) {
            const unsigned origin = vec_src_origin(infos, vec->src[s]);
            same_layout &= pco_ref_get_chans(web->first->src[s]) ==
                           pco_ref_get_chans(vec->src[s]);
            if (origin != ~0U &&
                origin == vec_src_origin(infos, web->first->src[s]))
               common |= BITFIELD_BIT(s);
         }

         const unsigned count = util_bitcount(common);
         if (!same_layout || count < 2U || (web->common & ~common))
            continue;

         /* The coordinates of a sample can't be written until its result
          * arrives. Rather copy up to three of them than wait if nothing needs
          * the result yet. For adjacent PCO_OP_SMP coordinate vectors (e.g.
          * 7-dword gradients.array sharing 6 of 7 channels), also keep separate
          * coord ranges when the first result is not needed soon (> 16 instrs),
          * while keeping the first vector's producers in place so it does not
          * pay redundant copies.
          */
         const bool unused_wait =
            user->parent_block == vec->parent_block && user->num_dests == 1U &&
            pco_ref_is_ssa(user->dest[0]) &&
            (!infos[user->dest[0].val].first_use ||
             infos[user->dest[0].val].first_use > vec->index);
         const bool smp_grad_unshare =
            unused_wait && user->op == PCO_OP_SMP && count >= 4U &&
            count < vec->num_srcs && user->num_srcs > 2U &&
            pco_ref_is_ssa(user->src[2]) &&
            user->src[2].val == web->first->dest[0].val &&
            user->index > web->first->index &&
            user->index - web->first->index <= 2U &&
            (!infos[user->dest[0].val].first_use ||
             infos[user->dest[0].val].first_use - vec->index > 16U);
         if ((unused_wait && count < MIN2(vec->num_srcs, 4U)) ||
             smp_grad_unshare) {
            if (smp_grad_unshare && !web->common) {
               web->common = common;
               add_to_web(web, web->first, infos, overrides, shared_vecs);
               web->common = ~0U;
            }
            continue;
         }

         match = web;
         if (!web->common) {
            web->common = common;
            add_to_web(web, web->first, infos, overrides, shared_vecs);
         }
         break;
      }

      if (match) {
         add_to_web(match, vec, infos, overrides, shared_vecs);
      } else if (!BITSET_TEST(ctx->unshared, vec->dest[0].val)) {
         struct vec_web web = { .first = vec, .last_user = info->last_user };
         util_dynarray_append(&webs, web);
      }
   }

   util_dynarray_fini(&webs);
}

/* Results of samples (and EXEC_MASK-predicated Volcanic DMA.LD loads) are
 * copied to a vreg for each component if they are the source of a phi. Let the
 * instruction write the vregs instead, if nothing uses their previous values.
 */
static void share_sample_results(pco_func *func,
                                 const pco_ra_ctx *ctx,
                                 const struct ssa_info *infos,
                                 struct hash_table_u64 *overrides,
                                 BITSET_WORD *shared_vecs)
{
   /* The last sample after which a vreg has been used. */
   unsigned *used =
      rzalloc_array_size(overrides, sizeof(*used), func->next_vreg);

   pco_foreach_instr_in_func (smp, func) {
      const bool is_ld =
         smp->op == PCO_OP_LD &&
         func->parent_shader->ctx->dev_info->ident.arch ==
            PVR_DEVICE_ARCH_VOLCANIC &&
         pco_ref_is_imm(smp->src[1]) &&
         pco_ref_get_imm(smp->src[1]) == pco_ref_get_chans(smp->dest[0]);
      if ((smp->op != PCO_OP_SMP && !is_ld) ||
          !pco_ref_is_ssa(smp->dest[0]) ||
          !pco_instr_has_default_exec(smp))
         continue;

      const struct ssa_info *info = &infos[smp->dest[0].val];
      if (info->uses < 2U || info->uses != info->comp_uses ||
          info->other_block || BITSET_TEST(ctx->unshared, smp->dest[0].val))
         continue;

      unsigned vregs[32];
      uint32_t copied = 0;
      bool valid = true;
      const unsigned stamp = smp->index + 1U;
      pco_foreach_instr_src_vreg (psrc, smp)
         used[psrc->val] = stamp;

      for (pco_instr *instr = pco_next_instr(smp);
           valid && util_bitcount(copied) < info->uses && instr &&
           instr->parent_block == smp->parent_block;
           instr = pco_next_instr(instr)) {
         const struct ssa_info *src =
            is_plain_copy(instr) ? &infos[instr->src[0].val] : NULL;
         if (src && src->def->op == PCO_OP_COMP &&
             src->def->src[0].val == smp->dest[0].val &&
             pco_ref_is_vreg(instr->dest[0]) &&
             (!is_ld || (pco_ref_get_chans(instr->dest[0]) == 1U &&
                         instr->dest[0].elem == 0U &&
                         pco_ref_get_bits(instr->dest[0]) == 32U))) {
            const unsigned chan = pco_ref_get_imm(src->def->src[1]);
            valid = chan < pco_ref_get_chans(smp->dest[0]) &&
                    chan < ARRAY_SIZE(vregs) && src->uses == 1U &&
                    used[instr->dest[0].val] != stamp &&
                    !(copied & BITFIELD_BIT(chan));
            if (valid) {
               vregs[chan] = func->next_ssa + instr->dest[0].val;
               copied |= BITFIELD_BIT(chan);
            }
         }

         pco_foreach_instr_src_vreg (psrc, instr)
            used[psrc->val] = stamp;
         pco_foreach_instr_dest_vreg (pdest, instr)
            used[pdest->val] = stamp;
      }
      if (!valid || util_bitcount(copied) != info->uses)
         continue;

      /* The vregs have to be free, or be the result of the same other vec. */
      const struct vec_override *other =
         _mesa_hash_table_u64_search(overrides, vregs[ffs(copied) - 1]);
      const pco_ref regs = other ? other->ref : smp->dest[0];
      valid = infos[regs.val].uses == info->uses &&
              pco_ref_get_chans(regs) >= pco_ref_get_chans(smp->dest[0]);
      u_foreach_bit (chan, copied) {
         const struct vec_override *vreg =
            _mesa_hash_table_u64_search(overrides, vregs[chan]);
         valid &= other ? vreg && vreg->ref.val == regs.val && vreg->offset == chan
                        : !vreg;
      }
      if (valid && other)
         add_override(overrides, smp->dest[0].val, regs, 0);
      if (valid && !other) {
         BITSET_SET(shared_vecs, regs.val);
         u_foreach_bit (chan, copied)
            add_override(overrides, vregs[chan], regs, chan);
      }
   }
}

/* Don't coalesce a scalar source into a wide vector when the source is also
 * used in another block more than 16 instructions past the vector's last use;
 * otherwise the unused vector channels stay live for the whole extended span
 * solely to save one copy.
 */
static bool vec_src_extends_vector_lifetime(const struct ssa_info *infos,
                                            pco_ref dest,
                                            pco_ref src)
{
   if (!infos || pco_ref_get_chans(src) != 1U || pco_ref_get_chans(dest) < 4U)
      return false;

   const struct ssa_info *si = &infos[src.val];
   const struct ssa_info *di = &infos[dest.val];
   if (!si->other_block || !si->last_user || !di->last_user)
      return false;

   return si->last_user->index > di->last_user->index + 16U;
}

/**
 * \brief Drops shared registers that would increase the number of temps.
 *
 * \return True if the live ranges are final.
 */
static bool trim_sharing(const pco_func *func,
                         pco_ra_ctx *ctx,
                         const struct live_range *live_ranges,
                         const BITSET_WORD *shared_vecs,
                         unsigned num_vars,
                         int *delta)
{
   memset(delta, 0, (func->next_instr + 2U) * sizeof(*delta));
   for (unsigned v = 0; v < num_vars; ++v) {
      const struct live_range r = live_ranges[v];
      if (r.start != ~0U) {
         delta[r.start] += r.channels;
         delta[live_range_sweep_end(r.start, r.end)] -= r.channels;
      }
   }

   unsigned max_live = 0, live = 0, peak = 0;
   for (unsigned i = 0; i < func->next_instr; ++i) {
      live += delta[i];
      if (live > max_live) {
         max_live = live;
         peak = i;
      }
   }

   if (ctx->sharing == PCO_RA_SHARING_MEASURE) {
      ctx->max_live = max_live;
      ctx->sharing = PCO_RA_SHARING_TRIM;
      return false;
   }

   int drop = -1;
   for (unsigned v = 0; v < func->next_ssa && max_live > ctx->max_live; ++v) {
      if (BITSET_TEST(shared_vecs, v) && live_ranges[v].start <= peak &&
          live_ranges[v].end > peak &&
          (drop < 0 || live_ranges[v].channels > live_ranges[drop].channels))
         drop = v;
   }
   if (drop >= 0)
      BITSET_SET(ctx->unshared, drop);
   else
      ctx->sharing = PCO_RA_SHARING_ON;

   return drop < 0;
}

struct ra_if_span {
   unsigned ts, te;     /* then_body inclusive instr index range */
   unsigned es, ee;     /* else_body inclusive instr index range */
   unsigned loop_start; /* enclosing loop min instr index (0 if outside loops) */
};

static bool
ra_if_glue_safe(const struct list_head *list,
                unsigned *min_ip, unsigned *max_ip)
{
   bool ok = true;
   list_for_each_entry (pco_cf_node, cn, list, link) {
      if (cn->type != PCO_CF_NODE_TYPE_BLOCK)
         return false;
      pco_block *blk = pco_cf_node_as_block(cn);
      pco_foreach_instr_in_block (instr, blk) {
         if (instr->index < *min_ip)
            *min_ip = instr->index;
         if (instr->index > *max_ip)
            *max_ip = instr->index;
         switch (instr->op) {
         case PCO_OP_CNDST:
         case PCO_OP_CNDEF:
         case PCO_OP_CNDEND:
         case PCO_OP_TSTZ:
         case PCO_OP_BCMP:
            break;
         case PCO_OP_BR:
            if (pco_instr_get_branch_cnd(instr) != PCO_BRANCH_CND_ALLINST)
               ok = false;
            break;
         default:
            ok = false;
            break;
         }
      }
   }
   return ok;
}

static bool
ra_cf_list_bounds(const struct list_head *list,
                  unsigned *min_ip, unsigned *max_ip,
                  bool check_then_safe)
{
   bool ok = true;
   list_for_each_entry (pco_cf_node, cn, list, link) {
      if (cn->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *blk = pco_cf_node_as_block(cn);
         pco_foreach_instr_in_block (instr, blk) {
            if (instr->index < *min_ip)
               *min_ip = instr->index;
            if (instr->index > *max_ip)
               *max_ip = instr->index;
            if (check_then_safe) {
               if (pco_instr_has_exec_cnd(instr) &&
                   pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX)
                  ok = false;
               switch (instr->op) {
               case PCO_OP_BR:
               case PCO_OP_BR_NEXT:
               case PCO_OP_BR_SKIP_NEXT:
               case PCO_OP_BREAK:
               case PCO_OP_CONTINUE:
               case PCO_OP_CNDST:
               case PCO_OP_CNDEF:
               case PCO_OP_CNDSM:
               case PCO_OP_CNDLT:
               case PCO_OP_CNDEND:
               case PCO_OP_VOTE:
                  ok = false;
                  break;
               default:
                  break;
               }
            }
         }
      } else if (cn->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *sub = pco_cf_node_as_if(cn);
         if (check_then_safe) {
            if (sub->pred_exec) {
               ok = false;
               continue;
            }
            if (!ra_if_glue_safe(&sub->prologue, min_ip, max_ip) ||
                !ra_cf_list_bounds(&sub->then_body, min_ip, max_ip, true) ||
                !ra_if_glue_safe(&sub->interlogue, min_ip, max_ip) ||
                !ra_cf_list_bounds(&sub->else_body, min_ip, max_ip, true) ||
                !ra_if_glue_safe(&sub->epilogue, min_ip, max_ip))
               ok = false;
         } else {
            ra_cf_list_bounds(&sub->prologue, min_ip, max_ip, false);
            ra_cf_list_bounds(&sub->then_body, min_ip, max_ip, false);
            ra_cf_list_bounds(&sub->interlogue, min_ip, max_ip, false);
            ra_cf_list_bounds(&sub->else_body, min_ip, max_ip, false);
            ra_cf_list_bounds(&sub->epilogue, min_ip, max_ip, false);
         }
      } else if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
         if (check_then_safe) {
            ok = false;
            continue;
         }
         pco_loop *lp = pco_cf_node_as_loop(cn);
         ra_cf_list_bounds(&lp->body, min_ip, max_ip, false);
      }
   }
   return ok;
}

static void
ra_collect_if_spans(const struct list_head *list,
                    unsigned loop_start,
                    struct util_dynarray *spans)
{
   list_for_each_entry (pco_cf_node, cn, list, link) {
      if (cn->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(cn);
         if (!list_is_empty(&pif->then_body) &&
             !list_is_empty(&pif->else_body)) {
            unsigned ts = ~0U, te = 0U, es = ~0U, ee = 0U;
            bool ts_ok = ra_cf_list_bounds(&pif->then_body, &ts, &te, true);
            ra_cf_list_bounds(&pif->else_body, &es, &ee, false);
            if (ts_ok && ts <= te && es <= ee && te < es) {
               struct ra_if_span sp = {
                  .ts = ts,
                  .te = te,
                  .es = es,
                  .ee = ee,
                  .loop_start = loop_start,
               };
               util_dynarray_append_typed(spans, struct ra_if_span, sp);
            }
         }
         ra_collect_if_spans(&pif->then_body, loop_start, spans);
         ra_collect_if_spans(&pif->else_body, loop_start, spans);
      } else if (cn->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *lp = pco_cf_node_as_loop(cn);
         unsigned ls = ~0U, le = 0U;
         ra_cf_list_bounds(&lp->body, &ls, &le, false);
         if (ls <= le)
            ra_collect_if_spans(&lp->body, ls, spans);
      }
   }
}

/* True if var `a` (SSA or vreg defined before then_body in the same enclosing
 * loop, dead by the end of else_body) has no uses (and, for vregs, no writes)
 * in [cur.start .. else_start - 1], so `cur` (strictly local to then_body)
 * cannot clobber `a` on any lane.
 */
struct ra_var_ip_csr {
   unsigned *head;   /* length num_vars + 1 */
   unsigned *ips;    /* sorted strictly ascending instruction indices per var */
   unsigned min_ts;
   unsigned max_te;
   unsigned max_ee;
};

static inline bool
ra_var_used_in_range(const struct ra_var_ip_csr *csr,
                     unsigned var, unsigned lo, unsigned hi)
{
   unsigned l = csr->head[var];
   unsigned r = csr->head[var + 1U];
   while (l < r) {
      unsigned m = l + ((r - l) >> 1);
      if (csr->ips[m] < lo)
         l = m + 1U;
      else
         r = m;
   }
   return l < csr->head[var + 1U] && csr->ips[l] <= hi;
}

static struct ra_var_ip_csr
ra_build_var_ip_csr(void *mem_ctx,
                    pco_func *func,
                    const struct util_dynarray *spans,
                    const unsigned *override_node,
                    unsigned num_ssas,
                    unsigned num_vregs)
{
   const unsigned limit_v = num_ssas + num_vregs;
   struct ra_var_ip_csr csr = {
      .head = rzalloc_array_size(mem_ctx, sizeof(unsigned), limit_v + 1U),
      .min_ts = ~0U,
   };
   util_dynarray_foreach (spans, struct ra_if_span, sp) {
      csr.min_ts = MIN2(csr.min_ts, sp->ts);
      csr.max_te = MAX2(csr.max_te, sp->te);
      csr.max_ee = MAX2(csr.max_ee, sp->ee);
   }

   unsigned *last_ip = rzalloc_array_size(mem_ctx, sizeof(unsigned), limit_v);
   memset(last_ip, 0xff, sizeof(unsigned) * limit_v);
   pco_foreach_instr_in_func (in, func) {
      const unsigned ip = in->index;
      if (ip < csr.min_ts)
         continue;
      pco_foreach_instr_src_ssa (psrc, in) {
         const unsigned v = override_node[psrc->val];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.head[v + 1U]++;
         }
      }
      pco_foreach_instr_src_vreg (psrc, in) {
         const unsigned v = override_node[psrc->val + num_ssas];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.head[v + 1U]++;
         }
      }
      pco_foreach_instr_dest_vreg (pdest, in) {
         const unsigned v = override_node[pdest->val + num_ssas];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.head[v + 1U]++;
         }
      }
   }

   for (unsigned v = 0U; v < limit_v; ++v)
      csr.head[v + 1U] += csr.head[v];

   const unsigned total = csr.head[limit_v];
   csr.ips = ralloc_array_size(mem_ctx, sizeof(unsigned), MAX2(total, 1U));
   unsigned *cursor = ralloc_array_size(mem_ctx, sizeof(unsigned), limit_v);
   memcpy(cursor, csr.head, sizeof(unsigned) * limit_v);
   memset(last_ip, 0xff, sizeof(unsigned) * limit_v);

   pco_foreach_instr_in_func (in, func) {
      const unsigned ip = in->index;
      if (ip < csr.min_ts)
         continue;
      pco_foreach_instr_src_ssa (psrc, in) {
         const unsigned v = override_node[psrc->val];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.ips[cursor[v]++] = ip;
         }
      }
      pco_foreach_instr_src_vreg (psrc, in) {
         const unsigned v = override_node[psrc->val + num_ssas];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.ips[cursor[v]++] = ip;
         }
      }
      pco_foreach_instr_dest_vreg (pdest, in) {
         const unsigned v = override_node[pdest->val + num_ssas];
         if (v < limit_v && last_ip[v] != ip) {
            last_ip[v] = ip;
            csr.ips[cursor[v]++] = ip;
         }
      }
   }

   ralloc_free(cursor);
   ralloc_free(last_ip);
   return csr;
}

static bool
ra_if_then_disjoint(const struct util_dynarray *spans,
                    const struct live_range *live_ranges,
                    const struct ra_var_ip_csr *csr,
                    unsigned num_ssas,
                    unsigned num_vregs,
                    bool vreg_read_before_def,
                    unsigned num_ips,
                    unsigned a, unsigned cur)
{
   const unsigned limit_v = num_ssas + num_vregs;
   if (a >= limit_v || cur >= limit_v)
      return false;
   if ((a >= num_ssas || cur >= num_ssas) && vreg_read_before_def)
      return false;
   const struct live_range ra = live_ranges[a];
   const struct live_range rc = live_ranges[cur];
   if (ra.start == ~0U || rc.start == ~0U)
      return false;
   if (rc.start < csr->min_ts || rc.end > csr->max_te || ra.end > csr->max_ee)
      return false;
   util_dynarray_foreach (spans, struct ra_if_span, sp) {
      if (rc.start < sp->ts || rc.end > sp->te)
         continue;
      if (ra.start >= sp->ts || ra.start < sp->loop_start || ra.end > sp->ee)
         continue;
      const unsigned end_scan = sp->es > 0U ? sp->es - 1U : sp->te;
      const unsigned hi = MIN2(end_scan, num_ips - 1U);
      if (!ra_var_used_in_range(csr, a, rc.start, hi))
         return true;
   }
   return false;
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT ||
          func->type == PCO_FUNC_TYPE_PREAMBLE);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   if (!ctx->allocable_temps && !ctx->allocable_vtxins) {
      if (ctx->state >= PCO_RA_CTX_STATE_MAXIMUM) {
         func->parent_shader->encode_status = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;
         ctx->state = PCO_RA_CTX_STATE_DONE;
      }
      return false;
   }

   const pco_shader *shader = func->parent_shader;
   const bool volcanic =
      shader->ctx->dev_info &&
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   void *ra_tmp = ralloc_context(NULL);
   const struct ssa_info *infos = NULL;
   if (!ctx->no_overrides && (volcanic || ctx->sharing >= PCO_RA_SHARING_TRIM))
      infos = gather_ssa_info(func, ra_tmp);

   int *trim_delta = NULL;
   if (ctx->sharing != PCO_RA_SHARING_OFF && ctx->sharing != PCO_RA_SHARING_ON)
      trim_delta = ralloc_array_size(ra_tmp, sizeof(*trim_delta),
                                     func->next_instr + 2U);

   void *iter_ctx = NULL;
   BITSET_WORD *comps = NULL;
   struct hash_table_u64 *overrides = NULL;
   unsigned *override_node = NULL;
   BITSET_WORD *shared_vecs = NULL;
   struct live_range *live_ranges = NULL;
   unsigned *comp_origin = NULL;
   unsigned *comp_off = NULL;
   unsigned *comp_def_idx = NULL;
   bool has_unoverridden_comp = false;
   bool vreg_read_before_definition = false;

   for (;;) {
      if (iter_ctx)
         ralloc_free(iter_ctx);
      iter_ctx = ralloc_context(ra_tmp);

      comps = rzalloc_array_size(iter_ctx, sizeof(*comps), BITSET_WORDS(num_ssas));
      overrides = _mesa_hash_table_u64_create(iter_ctx);
      shared_vecs =
         rzalloc_array_size(iter_ctx, sizeof(*shared_vecs), BITSET_WORDS(num_ssas));

      if (!ctx->no_overrides && ctx->sharing >= PCO_RA_SHARING_TRIM) {
         share_vecs(func, ctx, infos, overrides, shared_vecs);
         share_sample_results(func, ctx, infos, overrides, shared_vecs);
      }

      if (!ctx->no_overrides) {
         pco_foreach_instr_in_func_rev (instr, func) {
            if (instr->op != PCO_OP_VEC ||
                BITSET_TEST(shared_vecs, instr->dest[0].val))
               continue;

            /* A padded vector would reserve its non-SSA channels from the
             * first producer onwards. Assemble wide tuples at their use instead.
             */
            if (func->parent_shader->data.volcanic.loop_pressure &&
                pco_ref_get_chans(instr->dest[0]) >= 4) {
               bool padded = false;
               pco_foreach_instr_src (src, instr)
                  padded |= !pco_ref_is_ssa(*src);
               if (padded)
                  continue;
            }

            /* Can't override vec ssa sources if they're referenced more than once. */
            if (vec_has_repeated_ssas(instr))
               continue;

            pco_ref dest = instr->dest[0];
            unsigned offset = 0;

            struct vec_override *src_override =
               _mesa_hash_table_u64_search(overrides, dest.val);

            if (src_override) {
               dest = src_override->ref;
               offset += src_override->offset;
            }

            pco_foreach_instr_src (psrc, instr) {
               if (pco_ref_is_ssa(*psrc)) {
                  if (volcanic && vec_src_extends_vector_lifetime(infos, dest, *psrc)) {
                     offset += pco_ref_get_chans(*psrc);
                     continue;
                  }

                  /* Make sure this hasn't already been overridden somewhere else! */
#if 1
                  if (_mesa_hash_table_u64_search(overrides, psrc->val)) {
                     BITSET_SET(comps, psrc->val);
                     continue;
                  }
#else
                  assert(!_mesa_hash_table_u64_search(overrides, psrc->val));
#endif

                  struct vec_override *src_override =
                     rzalloc_size(overrides, sizeof(*src_override));
                  src_override->ref = dest;
                  src_override->offset = offset;

                  _mesa_hash_table_u64_insert(overrides, psrc->val, src_override);
               }

               offset += pco_ref_get_chans(*psrc);
            }
         }

         /* Overrides for vector component uses. */
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op != PCO_OP_COMP)
               continue;

            pco_ref dest = instr->dest[0];
            pco_ref src = instr->src[0];
            unsigned offset = pco_ref_get_imm(instr->src[1]);

            if (!pco_ref_is_ssa(dest))
               continue;

            BITSET_SET(comps, dest.val);

            assert(pco_ref_is_ssa(src));
            assert(pco_ref_is_ssa(dest));

            struct vec_override *vec_override =
               _mesa_hash_table_u64_search(overrides, src.val);

            if (vec_override) {
               src = vec_override->ref;
               offset += vec_override->offset;
            }

            struct vec_override *src_override =
               rzalloc_size(overrides, sizeof(*src_override));
            src_override->ref = src;
            src_override->offset = offset;
            _mesa_hash_table_u64_insert(overrides, dest.val, src_override);
         }
      }

      /* Build flat override lookup for live ranges, interference, and edge passes. */
      override_node = ralloc_array_size(iter_ctx, sizeof(unsigned), num_vars);
      for (unsigned v = 0U; v < num_vars; ++v)
         override_node[v] = v;
      hash_table_u64_foreach (overrides, entry) {
         if (entry.key < num_vars) {
            const struct vec_override *ov = entry.data;
            override_node[entry.key] = ov->ref.val;
         }
      }

      vreg_read_before_definition = false;

      /* Allocate and calculate live ranges. */
      live_ranges = rzalloc_array_size(iter_ctx, sizeof(*live_ranges), num_vars);
      for (unsigned u = 0; u < num_vars; ++u)
         live_ranges[u].start = ~0U;

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            const unsigned node = override_node[pdest->val];
            if (node == pdest->val)
               live_ranges[node].channels = pco_ref_get_chans(*pdest);
            live_ranges[node].start = MIN2(live_ranges[node].start, instr->index);
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            const unsigned node = override_node[psrc->val];
            live_ranges[node].end = MAX2(live_ranges[node].end, instr->index);
         }

         pco_foreach_instr_dest_vreg (pdest, instr) {
            const unsigned var = pdest->val + num_ssas;
            const unsigned node = override_node[var];
            if (node == var)
               live_ranges[node].channels = pco_ref_get_chans(*pdest);
            live_ranges[node].start = MIN2(live_ranges[node].start, instr->index);
         }

         pco_foreach_instr_src_vreg (psrc, instr) {
            const unsigned var = psrc->val + num_ssas;
            const unsigned node = override_node[var];
            vreg_read_before_definition |= live_ranges[node].start == ~0U;
            live_ranges[node].end = MAX2(live_ranges[node].end, instr->index);
         }

         if (ctx->allocable_vtxins > 0) {
            pco_foreach_instr_src_vtxin_reg (psrc, instr) {
               unsigned base_v = psrc->val + num_ssas + num_vregs;
               unsigned chans = pco_ref_get_chans(*psrc);
               for (unsigned chan = 0; chan < chans; chan++) {
                  live_ranges[base_v + chan].end =
                     MAX2(live_ranges[base_v + chan].end, instr->index);
                  live_ranges[base_v + chan].start = 0;
               }
            }
         }
      }

      /* Extend lifetimes of non-overriden vecs that have comp instructions. */
      comp_origin = ralloc_array_size(iter_ctx, sizeof(*comp_origin), num_ssas);
      memset(comp_origin, 0xff, num_ssas * sizeof(*comp_origin));
      comp_off = rzalloc_array_size(iter_ctx, sizeof(*comp_off), num_ssas);
      comp_def_idx = rzalloc_array_size(iter_ctx, sizeof(*comp_def_idx), num_ssas);
      has_unoverridden_comp = false;

      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_COMP)
            continue;

         pco_ref dest = instr->dest[0];
         pco_ref src_vec = instr->src[0];
         if (!pco_ref_is_ssa(dest))
            continue;

         if (override_node[src_vec.val] != src_vec.val) {
            assert(live_ranges[src_vec.val].start == ~0U &&
                   live_ranges[src_vec.val].end == 0);
            continue;
         }

         assert(pco_ref_is_ssa(src_vec));
         comp_origin[dest.val] = src_vec.val;
         comp_off[dest.val] = pco_ref_get_imm(instr->src[1]);
         comp_def_idx[dest.val] = instr->index;
         has_unoverridden_comp = true;
      }

      if (has_unoverridden_comp) {
         pco_foreach_instr_in_func (instr, func) {
            pco_foreach_instr_src_ssa (psrc, instr) {
               unsigned origin = comp_origin[psrc->val];
               if (origin == ~0U || instr->index <= comp_def_idx[psrc->val])
                  continue;

               pco_foreach_instr_dest_ssa (pdest, instr) {
                  const unsigned node = override_node[pdest->val];
                  if (node != pdest->val) {
                     live_ranges[origin].end =
                        MAX2(live_ranges[origin].end, live_ranges[node].end);
                     break;
                  }
                  live_ranges[origin].end =
                     MAX2(live_ranges[origin].end, instr->index);
               }
            }
         }
      }

      /* Extend lifetimes of vars in loops. */
      pco_foreach_loop_in_func (loop, func) {
         pco_block *prologue_block =
            pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
         pco_block *epilogue_block =
            pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));
         unsigned loop_start_index = pco_first_instr(prologue_block)->index;
         unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

         for (unsigned var = 0; var < num_vars; ++var) {
            if (live_ranges[var].start < loop_start_index &&
                live_ranges[var].end > loop_start_index &&
                live_ranges[var].end < loop_end_index) {
               live_ranges[var].end = loop_end_index;
            }
         }
      }

      for (unsigned var = 0; var < num_vars; ++var)
         if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
            live_ranges[var].end = live_ranges[var].start;

      if (ctx->sharing == PCO_RA_SHARING_OFF || ctx->sharing == PCO_RA_SHARING_ON)
         break;

      if (trim_sharing(func, ctx, live_ranges, shared_vecs, num_vars, trim_delta))
         break;
      pco_diag_inc_iter();
   }

   /* Now that ctx->sharing and live_ranges are finalized, build the RA reg set,
    * classes, graph, and soft WAR/bank edges exactly once per pco_ra_func call.
    */
   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);
   ralloc_steal(ra_regs, ra_tmp);

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;
         if (override_node[pdest->val] != pdest->val)
            continue;
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   bool has_empty_class = false;
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;
      bool added = false;

      if (stride > 0U && ctx->allocable_temps >= stride) {
         for (unsigned t = 0; t <= ctx->allocable_temps - stride; ++t) {
            ra_class_add_reg(ra_class, t);
            added = true;
         }
      }

      if (stride > 0U && ctx->allocable_vtxins >= stride) {
         for (unsigned t = ctx->allocable_temps;
              t <= ctx->allocable_temps + ctx->allocable_vtxins - stride;
              ++t) {
            ra_class_add_reg(ra_class, t);
            added = true;
         }
      }

      if (!added)
         has_empty_class = true;
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   struct ra_class **node_classes = NULL;
   if (volcanic)
      node_classes = rzalloc_array_size(ra_regs, sizeof(*node_classes), num_vars);
   ralloc_steal(ra_regs, ra_graph);

   struct dma_addr_preferences prefs = {
      .temp_count = ctx->allocable_temps,
      .reg_count = ctx->allocable_temps + ctx->allocable_vtxins,
      .temp_offset = ctx->temp_alloc_offset,
   };
   if (volcanic && shader->stage == MESA_SHADER_COMPUTE &&
       shader->data.cs.global_shmem) {
      prefs.nodes = rzalloc_array_size(ra_regs, sizeof(*prefs.nodes), BITSET_WORDS(num_vars));
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_LD && instr->op != PCO_OP_ST32)
            continue;
         pco_ref addr = instr->src[instr->op == PCO_OP_LD ? 2 : 3];
         if (!pco_ref_is_ssa(addr))
            continue;
         const struct vec_override *override = _mesa_hash_table_u64_search(overrides, addr.val);
         if (!override || !(override->offset & 3U))
            BITSET_SET(prefs.nodes, override ? override->ref.val : addr.val);
      }
      ra_set_select_reg_callback(ra_graph, select_dma_addr_reg, &prefs);
   }

   /* Assign RA classes and pinned vtxin registers. */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (override_node[pdest->val] != pdest->val)
            continue;
         unsigned chans = pco_ref_get_chans(*pdest);
         struct ra_class *ra_class = _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);
         ra_set_node_class(ra_graph, pdest->val, ra_class);
         if (node_classes)
            node_classes[pdest->val] = ra_class;
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         const unsigned var = pdest->val + num_ssas;
         const unsigned node = override_node[var];
         unsigned chans = live_ranges[node].channels;
         struct ra_class *ra_class = _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);
         ra_set_node_class(ra_graph, node, ra_class);
         if (node_classes)
            node_classes[node] = ra_class;
      }

      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            unsigned base_v = psrc->val + num_ssas + num_vregs;
            unsigned chans = pco_ref_get_chans(*psrc);
            for (unsigned chan = 0; chan < chans; chan++) {
               ra_set_node_reg(ra_graph,
                               base_v + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* Build soft WAR-avoidance edges for Volcanic SMP register inputs across
    * each D0 batch so reg selection avoids pure-WAR uvsw_d0_reads drains
    * without growing register pressure past the shader's occupancy bucket.
    */
   struct util_dynarray *war_neighbors = NULL;
   unsigned *saved_comp_origin = NULL;
   bool has_war_edges = false;
   unsigned war_peak_pending_6 = 0U;
   if (volcanic && !shader->data.volcanic.disable_smp_war_pin &&
       (shader->stage == MESA_SHADER_FRAGMENT ||
        shader->stage == MESA_SHADER_VERTEX)) {
      war_neighbors =
         rzalloc_array_size(ra_regs, sizeof(*war_neighbors), num_vars);
      for (unsigned v = 0U; v < num_vars; ++v)
         util_dynarray_init(&war_neighbors[v], ra_regs);
      build_volcanic_smp_war_edges(func, overrides, comp_origin, num_ssas,
                                   num_vregs, 6U, war_neighbors, &has_war_edges,
                                   &war_peak_pending_6);
      if (has_war_edges) {
         saved_comp_origin =
            ralloc_array_size(ra_regs, sizeof(unsigned), num_ssas);
         memcpy(saved_comp_origin, comp_origin, sizeof(unsigned) * num_ssas);
      }
   }

   /* Preserve comp_origin/comp_off so read-bank edges can be built. */
   unsigned *bank_comp_origin = NULL;
   unsigned *bank_comp_off = NULL;
   if (volcanic && has_unoverridden_comp) {
      bank_comp_origin =
         ralloc_array_size(ra_regs, sizeof(unsigned), num_ssas);
      bank_comp_off =
         ralloc_array_size(ra_regs, sizeof(unsigned), num_ssas);
      memcpy(bank_comp_origin, comp_origin, sizeof(unsigned) * num_ssas);
      memcpy(bank_comp_off, comp_off, sizeof(unsigned) * num_ssas);
   }

   ralloc_free(comp_def_idx);
   ralloc_free(comp_off);
   ralloc_free(comp_origin);

   /* Build soft simultaneous TEMP source-read bank-conflict edges across
    * Volcanic FOP instructions, weighted by loop nesting depth. Never add
    * dst<->src edges (free on silicon).
    */
   struct util_dynarray *bank_edges = NULL;
   bool has_bank_edges = false;
   if (volcanic &&
       (ctx->sharing == PCO_RA_SHARING_OFF ||
        ctx->sharing == PCO_RA_SHARING_ON)) {
      bank_edges = rzalloc_array_size(ra_regs, sizeof(*bank_edges), num_vars);
      for (unsigned v = 0U; v < num_vars; ++v)
         util_dynarray_init(&bank_edges[v], ra_regs);
      build_volcanic_read_bank_edges(func, overrides, bank_comp_origin,
                                     bank_comp_off, num_ssas, num_vregs,
                                     bank_edges, &has_bank_edges, ra_regs);
   }

   struct util_dynarray *bank_interf = NULL;
   if (has_bank_edges && !prefs.nodes) {
      bank_interf = rzalloc_array_size(ra_regs, sizeof(*bank_interf), num_vars);
      for (unsigned v = 0U; v < num_vars; ++v)
         util_dynarray_init(&bank_interf[v], ra_regs);
   }

   /* Collect intra-block dead gaps [last_read, next_uncond_write] for vregs.
    * Inside a straight-line basic block, once a vreg is read and later
    * unconditionally overwritten without any intervening read, SSA values
    * whose entire (loop-extended) live range lies inside [read, write] do not
    * interfere with that vreg and can reuse its physical register.
    */
   struct vreg_dead_gaps *vreg_gaps = NULL;
   if (num_vregs > 0) {
      vreg_gaps = rzalloc_array_size(ra_regs, sizeof(*vreg_gaps), num_vregs);
      for (unsigned v = 0; v < num_vregs; ++v)
         util_dynarray_init(&vreg_gaps[v].gaps, ra_regs);

      unsigned *vreg_dead_start =
         ralloc_array_size(ra_regs, sizeof(*vreg_dead_start), num_vregs);

      pco_foreach_block_in_func (block, func) {
         memset(vreg_dead_start, 0xff, num_vregs * sizeof(*vreg_dead_start));

         pco_foreach_instr_in_block (instr, block) {
            /* Instructions executing on inactive lanes (EX_ZX) could clobber
             * an inactive lane's vreg if a gap crossed them.
             */
            if (pco_instr_has_exec_cnd(instr) &&
                pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_EX_ZX) {
               memset(vreg_dead_start, 0xff,
                      num_vregs * sizeof(*vreg_dead_start));
               continue;
            }

            bool bad_rpt =
               pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1;
            bool single_scalar_dest =
               instr->num_dests == 1 &&
               pco_ref_get_chans(instr->dest[0]) == 1 &&
               instr->op != PCO_OP_VEC && instr->op != PCO_OP_LD &&
               instr->op != PCO_OP_ST32;
            bool allow_same_instr_dest = !bad_rpt && single_scalar_dest;

            pco_foreach_instr_src_vreg (psrc, instr) {
               vreg_dead_start[psrc->val] =
                  allow_same_instr_dest ? instr->index : instr->index + 1U;
            }

            bool can_close =
               !bad_rpt && single_scalar_dest &&
               (!pco_instr_has_exec_cnd(instr) ||
                pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX);

            pco_foreach_instr_dest_vreg (pdest, instr) {
               unsigned v = pdest->val;
               bool reads_v = false;
               pco_foreach_instr_src_vreg (psrc, instr) {
                  if (psrc->val == v) {
                     reads_v = true;
                     break;
                  }
               }

               if (can_close && !reads_v && vreg_dead_start[v] != ~0U &&
                   vreg_dead_start[v] < instr->index) {
                  struct vreg_dead_gap gap = {
                     .start = vreg_dead_start[v],
                     .end = instr->index,
                  };
                  util_dynarray_append(&vreg_gaps[v].gaps, gap);
               }

               vreg_dead_start[v] = ~0U;
            }
         }
      }

      ralloc_free(vreg_dead_start);
   }

   /* Build interference graph from overlapping live ranges via sweep line. */
   unsigned order_count = 0;
   struct live_range_entry *order =
      rzalloc_array_size(ra_regs, sizeof(*order), num_vars);
   unsigned *active = rzalloc_array_size(ra_regs, sizeof(*active), num_vars);

   for (unsigned var = 0; var < num_vars; ++var) {
      if (live_ranges[var].start == ~0U)
         continue;
      order[order_count++] = (struct live_range_entry){
         .var = var,
         .start = live_ranges[var].start,
         .end = live_range_sweep_end(live_ranges[var].start,
                                     live_ranges[var].end),
      };
   }

   struct ra_if_edge {
      unsigned a, b;
   };
   struct util_dynarray if_spans = UTIL_DYNARRAY_INIT;
   struct util_dynarray keep_edges = UTIL_DYNARRAY_INIT;
   bool any_if_skip = false;
   bool has_if_csr = false;
   struct ra_var_ip_csr if_csr = { 0 };
   unsigned num_ips = func->next_instr;
   if (volcanic && num_ips > 0U) {
      ra_collect_if_spans(&func->body, 0U, &if_spans);
      if (util_dynarray_num_elements(&if_spans, struct ra_if_span) > 0U) {
         if_csr = ra_build_var_ip_csr(ra_regs, func, &if_spans,
                                      override_node, num_ssas, num_vregs);
         has_if_csr = true;
         (void)util_dynarray_ensure_cap(&keep_edges,
                                        MAX2(order_count, 64U) * 8U *
                                           sizeof(struct ra_if_edge));
      }
   }

   if (order_count > 1U)
      qsort(order, order_count, sizeof(*order), cmp_live_range_entry);

   unsigned active_count = 0;
   for (unsigned i = 0; i < order_count; ++i) {
      unsigned cur = order[i].var;
      unsigned cur_start = order[i].start;
      unsigned cur_end = order[i].end;

      for (unsigned j = 0; j < active_count;) {
         unsigned a = active[j];
         unsigned a_end =
            live_range_sweep_end(live_ranges[a].start, live_ranges[a].end);
         if (a_end <= cur_start) {
            active[j] = active[--active_count];
            continue;
         }
         if (live_ranges[a].start < cur_end) {
            bool skip = false;
            if (vreg_gaps) {
               if (a >= num_ssas && a < num_ssas + num_vregs &&
                   cur < num_ssas) {
                  skip = vreg_dead_during(vreg_gaps, a - num_ssas, cur_start,
                                          cur_end);
               } else if (cur >= num_ssas && cur < num_ssas + num_vregs &&
                          a < num_ssas) {
                  skip = vreg_dead_during(vreg_gaps, cur - num_ssas,
                                          live_ranges[a].start, a_end);
               }
            }
            if (!skip) {
               ra_add_node_interference(ra_graph, a, cur);
               record_bank_interf_edge(bank_interf, a, cur);
               if (has_if_csr) {
                  if (ra_if_then_disjoint(&if_spans, live_ranges, &if_csr,
                                          num_ssas, num_vregs,
                                          vreg_read_before_definition,
                                          num_ips, a, cur)) {
                     any_if_skip = true;
                  } else {
                     struct ra_if_edge e = { .a = a, .b = cur };
                     util_dynarray_append_typed(&keep_edges, struct ra_if_edge, e);
                  }
               }
            }
         }
         ++j;
      }

      if (cur_start < cur_end)
         active[active_count++] = cur;
   }

   ralloc_free(active);
   ralloc_free(order);

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
         record_bank_interf_edge(bank_interf, vec->dest[0].val, psrc->val);
         if (has_if_csr) {
            struct ra_if_edge e = { .a = vec->dest[0].val, .b = psrc->val };
            util_dynarray_append_typed(&keep_edges, struct ra_if_edge, e);
         }
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. Refs that
    * are part of a vector get their registers from the vector's node.
    */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned dest_node = override_node
                                 ? override_node[pdest->val]
                                 : ({
                                      struct vec_override *dest_override =
                                         _mesa_hash_table_u64_search(overrides, pdest->val);
                                      dest_override ? dest_override->ref.val : pdest->val;
                                   });

         pco_foreach_instr_src_ssa (psrc, instr) {
            unsigned src_node = override_node
                                   ? override_node[psrc->val]
                                   : ({
                                        struct vec_override *src_override =
                                           _mesa_hash_table_u64_search(overrides, psrc->val);
                                        src_override ? src_override->ref.val : psrc->val;
                                     });

            /* Both can be parts of the same vector, at different offsets. */
            if (dest_node != src_node) {
               ra_add_node_interference(ra_graph, dest_node, src_node);
               record_bank_interf_edge(bank_interf, dest_node, src_node);
               if (has_if_csr) {
                  struct ra_if_edge e = { .a = dest_node, .b = src_node };
                  util_dynarray_append_typed(&keep_edges, struct ra_if_edge, e);
               }
            }
         }
      }
   }

   /* Ensure multi-dest instructions never alias distinct destinations. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->num_dests < 2U)
         continue;

      unsigned nodes[8];
      unsigned count = 0U;
      for (unsigned d = 0U; d < instr->num_dests && count < ARRAY_SIZE(nodes); ++d) {
         pco_ref dst = instr->dest[d];
         if (pco_ref_is_ssa(dst) || pco_ref_is_vreg(dst)) {
            const unsigned var =
               dst.val + (pco_ref_is_vreg(dst) ? num_ssas : 0U);
            nodes[count++] = override_node
                                ? override_node[var]
                                : ({
                                     struct vec_override *override =
                                        _mesa_hash_table_u64_search(overrides, var);
                                     override ? override->ref.val : var;
                                  });
         }
      }

      for (unsigned a = 0U; a < count; ++a) {
         for (unsigned b = a + 1U; b < count; ++b) {
            if (nodes[a] != nodes[b]) {
               ra_add_node_interference(ra_graph, nodes[a], nodes[b]);
               record_bank_interf_edge(bank_interf, nodes[a], nodes[b]);
               if (has_if_csr) {
                  struct ra_if_edge e = { .a = nodes[a], .b = nodes[b] };
                  util_dynarray_append_typed(&keep_edges, struct ra_if_edge, e);
               }
            }
         }
      }
   }

   bool allocated = ra_allocate(ra_graph);
   if (volcanic) {
      /* Taking the lowest free registers can split the gaps that vectors need.
       * Only keep the packed assignment if it uses fewer registers.
       */
      bool used_packed = false;
      if (allocated && !prefs.nodes) {
         const unsigned used = count_used_regs(ra_graph, live_ranges, num_vars);
         const bool need_later_ra =
            (has_war_edges || has_bank_edges) &&
            (ctx->sharing == PCO_RA_SHARING_OFF ||
             ctx->sharing == PCO_RA_SHARING_ON);
         unsigned *orig_regs = NULL;
         if (!need_later_ra) {
            orig_regs = ralloc_array_size(ra_regs, sizeof(unsigned), num_vars);
            for (unsigned v = 0U; v < num_vars; ++v) {
               orig_regs[v] = live_ranges[v].start != ~0U
                                 ? ra_get_node_reg(ra_graph, v)
                                 : ~0U;
            }
         }
         used_packed = true;
         ra_set_select_reg_callback(ra_graph, select_packed_reg, &prefs.reg_count);
         if (!ra_allocate(ra_graph) ||
             count_used_regs(ra_graph, live_ranges, num_vars) >= used) {
            used_packed = false;
            ra_set_select_reg_callback(ra_graph, NULL, NULL);
            if (!need_later_ra) {
               for (unsigned v = 0U; v < num_vars; ++v) {
                  if (live_ranges[v].start != ~0U)
                     ra_set_node_reg(ra_graph, v, orig_regs[v]);
               }
            } else {
               allocated = ra_allocate(ra_graph);
            }
         }
         ralloc_free(orig_regs);
      }

      unsigned if_used_cap = ~0U;
      if (allocated && any_if_skip && node_classes) {
         struct ra_graph *if_graph =
            ra_alloc_interference_graph(ra_regs, num_vars);
         for (unsigned v = 0U; v < num_vars; ++v) {
            if (node_classes[v])
               ra_set_node_class(if_graph, v, node_classes[v]);
         }
         if (ctx->allocable_vtxins > 0U) {
            pco_foreach_instr_in_func (ii_, func) {
               pco_foreach_instr_src_vtxin_reg (psrc, ii_) {
                  unsigned base_v = psrc->val + num_ssas + num_vregs;
                  unsigned chans = pco_ref_get_chans(*psrc);
                  for (unsigned c = 0U; c < chans; ++c)
                     ra_set_node_reg(if_graph, base_v + c,
                                     psrc->val + c + ctx->allocable_temps);
               }
            }
         }
         util_dynarray_foreach (&keep_edges, struct ra_if_edge, e)
            ra_add_node_interference(if_graph, e->a, e->b);
         if (prefs.nodes)
            ra_set_select_reg_callback(if_graph, select_dma_addr_reg, &prefs);
         bool if_ok = ra_allocate(if_graph);
         bool if_packed = false;
         unsigned if_used =
            if_ok ? count_used_regs(if_graph, live_ranges, num_vars) : ~0U;
         if (if_ok && !prefs.nodes) {
            ra_set_select_reg_callback(if_graph, select_packed_reg,
                                       &prefs.reg_count);
            if (ra_allocate(if_graph) &&
                count_used_regs(if_graph, live_ranges, num_vars) < if_used) {
               if_used = count_used_regs(if_graph, live_ranges, num_vars);
               if_packed = true;
            } else {
               ra_set_select_reg_callback(if_graph, NULL, NULL);
               if_ok = ra_allocate(if_graph);
            }
         }
         const unsigned base_used_if =
            allocated ? count_used_regs(ra_graph, live_ranges, num_vars) : ~0U;
         if (allocated && if_ok && if_used < base_used_if) {
            ralloc_free(ra_graph);
            ra_graph = if_graph;
            allocated = true;
            used_packed = if_packed;
            const unsigned if_total = if_used + ctx->temp_alloc_offset;
            const unsigned if_vtxins = func->parent_shader->data.common.vtxins;
            const unsigned if_tv_ceil =
               ALIGN_POT(MAX2(if_total + if_vtxins, 1U), 8U);
            const unsigned if_tv_max =
               if_tv_ceil > if_vtxins ? (if_tv_ceil - if_vtxins) : if_total;
            const unsigned if_occ_ceil =
               MIN2(ALIGN_POT(MAX2(if_total, 1U), 8U), if_tv_max);
            unsigned cap = if_occ_ceil > ctx->temp_alloc_offset
                              ? (if_occ_ceil - ctx->temp_alloc_offset)
                              : 0U;
            /* Keep 1 temp of encoder-scratch headroom below 8-reg bucket edges
             * so WAR avoidance cannot spill an occupancy-cliff win back up.
             */
            if (if_total <= 128U && if_used < cap && (if_occ_ceil & 7U) == 0U)
               cap -= 1U;
            if_used_cap = cap;
         } else {
            ralloc_free(if_graph);
         }
      }
      util_dynarray_fini(&keep_edges);
      util_dynarray_fini(&if_spans);

      if (allocated && (has_war_edges || has_bank_edges) &&
          (ctx->sharing == PCO_RA_SHARING_OFF ||
           ctx->sharing == PCO_RA_SHARING_ON)) {
         const unsigned base_used =
            count_used_regs(ra_graph, live_ranges, num_vars);
         const unsigned base_total = base_used + ctx->temp_alloc_offset;
         const unsigned vtxins = func->parent_shader->data.common.vtxins;
         const unsigned tv_ceil = ALIGN_POT(MAX2(base_total + vtxins, 1U), 8U);
         const unsigned tv_max_temps =
            tv_ceil > vtxins ? (tv_ceil - vtxins) : base_total;
         const unsigned base_occ_ceil =
            MIN2(ALIGN_POT(MAX2(base_total, 1U), 8U), tv_max_temps);
         const unsigned avail_ceil =
            base_occ_ceil > ctx->temp_alloc_offset
               ? (base_occ_ceil - ctx->temp_alloc_offset)
               : 0U;
         /* Keep read-bank coloring strictly within baseline used TEMP count
          * so neither occupancy buckets nor Volcanic encoder scratch shift.
          */
         const unsigned bank_occ_ceil = MIN2(prefs.reg_count, base_used);
         struct war_avoid_prefs war_prefs = {
            .reg_count = prefs.reg_count,
            .occ_ceil = MIN2(MIN2(avail_ceil, prefs.reg_count), if_used_cap),
            .temp_offset = ctx->temp_alloc_offset,
            .allocable_temps = ctx->allocable_temps,
            .avoided = 0U,
            .use_packed = used_packed,
            .high_to_low = false,
            .scalars_only = false,
            .vecs_only = false,
            .assigned_reg =
               ralloc_array_size(ra_regs, sizeof(unsigned), num_vars),
            .live_ranges = live_ranges,
            .neighbors = has_war_edges ? war_neighbors : NULL,
            .bank_edges = NULL,
            .dma_nodes = prefs.nodes,
            .has_edges = &has_war_edges,
         };
         bool war_ok = false;
         unsigned *saved_base_regs = NULL;
         unsigned war_cur_pending = 6U;
         if (has_war_edges && !prefs.nodes) {
            saved_base_regs =
               ralloc_array_size(ra_regs, sizeof(unsigned), num_vars);
            for (unsigned v = 0U; v < num_vars; ++v) {
               saved_base_regs[v] =
                  live_ranges[v].start != ~0U
                     ? ra_get_node_reg(ra_graph, v)
                     : ~0U;
            }
            static const struct {
               bool force_packed;
               bool high_to_low;
               bool scalars_only;
               bool vecs_only;
               unsigned max_pending;
            } war_attempts[] = {
               { false, false, false, false, 6U },
               { true,  true,  false, false, 6U },
               { true,  false, false, true,  6U },
               { true,  true,  false, true,  6U },
               { false, false, false, false, 3U },
               { true,  true,  false, false, 3U },
               { false, false, false, false, 2U },
               { true,  true,  false, false, 2U },
               { false, false, true,  false, 6U },
            };
            unsigned cur_pending = 6U;
            unsigned eff_pend_map[7] = { 0U, 1U, 2U, 3U, 4U, 5U, 6U };
            if (war_peak_pending_6 < 3U)
               eff_pend_map[3] = 6U;
            if (war_peak_pending_6 < 2U)
               eff_pend_map[2] = 6U;
            bool has_war_vec = false, has_war_scalar = false;
            classify_war_neighbors(war_neighbors, live_ranges, num_vars,
                                   &has_war_vec, &has_war_scalar);
            bool wb_ok = false;
            unsigned wb_war_conflicts = ~0U;
            unsigned *wb_regs = NULL;
            struct war_tried {
               unsigned eff_pend;
               bool packed, h2l, sc, vc;
               bool zero_avoid;
            };
            for (unsigned phase = has_bank_edges ? 0U : 1U;
                 phase < 2U && !war_ok; ++phase) {
               const bool use_bank = (phase == 0U);
               bool phase_ok = false;
               struct war_tried tried[ARRAY_SIZE(war_attempts)];
               unsigned num_tried = 0U;
               bool no_war_hit_packed[2] = { false, false };
               for (unsigned attempt = 0U;
                    attempt < ARRAY_SIZE(war_attempts) && !phase_ok; ++attempt) {
                  const unsigned want_pending = war_attempts[attempt].max_pending;
                  const unsigned want_eff_pend = eff_pend_map[want_pending];
                  const bool eff_packed =
                     war_attempts[attempt].force_packed ? true : used_packed;
                  const bool eff_h2l = war_attempts[attempt].high_to_low;
                  if (!use_bank && no_war_hit_packed[eff_packed])
                     continue;
                  if (want_eff_pend != cur_pending) {
                     for (unsigned v = 0U; v < num_vars; ++v)
                        util_dynarray_clear(&war_neighbors[v]);
                     bool sub_has_edges = false;
                     unsigned sub_peak = 0U;
                     build_volcanic_smp_war_edges(func, overrides, saved_comp_origin,
                                                  num_ssas, num_vregs, want_eff_pend,
                                                  war_neighbors, &sub_has_edges,
                                                  &sub_peak);
                     cur_pending = want_eff_pend;
                     if (want_eff_pend == 3U && sub_peak < 2U)
                        eff_pend_map[2] = 3U;
                     if (!sub_has_edges)
                        continue;
                     classify_war_neighbors(war_neighbors, live_ranges, num_vars,
                                            &has_war_vec, &has_war_scalar);
                  }
                  const unsigned cur_eff_pend = eff_pend_map[want_pending];
                  const bool eff_sc =
                     has_war_vec ? war_attempts[attempt].scalars_only : false;
                  const bool eff_vc =
                     has_war_scalar ? war_attempts[attempt].vecs_only : false;
                  bool dup = false;
                  for (unsigned t = 0U; t < num_tried; ++t) {
                     if (tried[t].eff_pend == cur_eff_pend &&
                         tried[t].packed == eff_packed &&
                         tried[t].sc == eff_sc &&
                         tried[t].vc == eff_vc &&
                         (tried[t].h2l == eff_h2l ||
                          (!use_bank && tried[t].zero_avoid && !tried[t].h2l))) {
                        dup = true;
                        break;
                     }
                  }
                  if (dup)
                     continue;
                  war_prefs.avoided = 0U;
                  war_prefs.saw_first_war_bad = false;
                  war_prefs.use_packed = eff_packed;
                  war_prefs.high_to_low = eff_h2l;
                  war_prefs.scalars_only = eff_sc;
                  war_prefs.vecs_only = eff_vc;
                  war_prefs.bank_edges = use_bank ? bank_edges : NULL;
                  memset(war_prefs.assigned_reg, 0xff, sizeof(unsigned) * num_vars);
                  ra_set_select_reg_callback(ra_graph, select_smp_war_avoid_reg,
                                             &war_prefs);
                  if (!ra_allocate(ra_graph))
                     continue;
                  if (!use_bank && !war_prefs.saw_first_war_bad &&
                      cur_eff_pend == 6U && !eff_sc && !eff_vc)
                     no_war_hit_packed[eff_packed] = true;
                  tried[num_tried++] = (struct war_tried){
                     .eff_pend = cur_eff_pend,
                     .packed = eff_packed,
                     .h2l = eff_h2l,
                     .sc = eff_sc,
                     .vc = eff_vc,
                     .zero_avoid = (war_prefs.avoided == 0U),
                  };
                  const unsigned war_used =
                     count_used_regs(ra_graph, live_ranges, num_vars);
                  const unsigned war_total = war_used + ctx->temp_alloc_offset;
                  if (war_prefs.avoided == 0U ||
                      war_used > war_prefs.occ_ceil ||
                      pco_volcanic_compute_occ_bucket(war_total) <
                         pco_volcanic_compute_occ_bucket(base_total) ||
                      pco_volcanic_compute_occ_bucket(war_total + vtxins) <
                         pco_volcanic_compute_occ_bucket(base_total + vtxins))
                     continue;
                  phase_ok = true;
               }
               if (use_bank) {
                  if (!phase_ok)
                     continue;
                  wb_ok = true;
                  if (cur_pending != 6U) {
                     for (unsigned v = 0U; v < num_vars; ++v)
                        util_dynarray_clear(&war_neighbors[v]);
                     bool sub_has_edges = false;
                     build_volcanic_smp_war_edges(func, overrides, saved_comp_origin,
                                                  num_ssas, num_vregs, 6U,
                                                  war_neighbors, &sub_has_edges,
                                                  NULL);
                     cur_pending = 6U;
                  }
                  war_cur_pending = cur_pending;
                  wb_war_conflicts =
                     eval_war_conflict_count(ra_graph, war_neighbors,
                                             live_ranges, num_vars,
                                             ctx->allocable_temps);
                  if (wb_war_conflicts == 0U) {
                     war_ok = true;
                     func->parent_shader->data.volcanic.smp_war_pin_applied = true;
                  } else {
                     wb_regs =
                        ralloc_array_size(ra_regs, sizeof(unsigned), num_vars);
                     for (unsigned v = 0U; v < num_vars; ++v) {
                        wb_regs[v] =
                           live_ranges[v].start != ~0U
                              ? ra_get_node_reg(ra_graph, v)
                              : ~0U;
                     }
                  }
               } else if (phase_ok) {
                  war_ok = true;
                  func->parent_shader->data.volcanic.smp_war_pin_applied = true;
               }
            }
            if (wb_regs) {
               if (cur_pending != 6U) {
                  for (unsigned v = 0U; v < num_vars; ++v)
                     util_dynarray_clear(&war_neighbors[v]);
                  bool sub_has_edges = false;
                  build_volcanic_smp_war_edges(func, overrides, saved_comp_origin,
                                               num_ssas, num_vregs, 6U,
                                               war_neighbors, &sub_has_edges,
                                               NULL);
                  cur_pending = 6U;
               }
               const unsigned pure_war_conflicts =
                  war_ok ? eval_war_conflict_count(ra_graph, war_neighbors,
                                                   live_ranges, num_vars,
                                                   ctx->allocable_temps)
                         : ~0U;
               if (!war_ok || wb_war_conflicts <= pure_war_conflicts) {
                  for (unsigned v = 0U; v < num_vars; ++v) {
                     if (live_ranges[v].start != ~0U)
                        ra_set_node_reg(ra_graph, v, wb_regs[v]);
                  }
                  war_ok = true;
                  func->parent_shader->data.volcanic.smp_war_pin_applied = true;
               }
               ralloc_free(wb_regs);
            }
            assert(!wb_ok || war_ok);
            if (!war_ok) {
               if (!has_bank_edges) {
                  for (unsigned v = 0U; v < num_vars; ++v) {
                     if (live_ranges[v].start != ~0U)
                        ra_set_node_reg(ra_graph, v, saved_base_regs[v]);
                  }
               }
               /* When has_bank_edges, saved_base_regs is passed directly to
                * eval_bank_conflict_cost() and restored below if !bank_ok,
                * avoiding a redundant ra_allocate() round-trip.
                */
            }
            war_cur_pending = cur_pending;
         }

         if (allocated && !war_ok && has_bank_edges) {
            const struct bank_conflict_cost base_bank_cost =
               eval_bank_conflict_cost(ra_graph, saved_base_regs, bank_edges,
                                       live_ranges, num_vars,
                                       ctx->allocable_temps);
            if (base_bank_cost.mod2 > 0U || base_bank_cost.mod4 > 0U) {
               unsigned *base_regs = saved_base_regs;
               if (!base_regs) {
                  base_regs =
                     ralloc_array_size(ra_regs, sizeof(unsigned), num_vars);
                  for (unsigned v = 0U; v < num_vars; ++v) {
                     base_regs[v] =
                        live_ranges[v].start != ~0U ? ra_get_node_reg(ra_graph, v) : ~0U;
                  }
               }

               const unsigned occ_tv_vtxins =
                  func->parent_shader->stage == MESA_SHADER_COMPUTE
                     ? MAX2(vtxins, 1U)
                     : vtxins;
               const bool near_occ_edge =
                  base_total <= 128U &&
                  ((base_total + occ_tv_vtxins) & 7U) == 0U;

               bool bank_ok = false;
               const unsigned saved_occ_ceil = war_prefs.occ_ceil;
               war_prefs.occ_ceil = bank_occ_ceil;
               war_prefs.neighbors = NULL;
               war_prefs.bank_edges = bank_edges;
               war_prefs.high_to_low = false;
               war_prefs.scalars_only = false;
               war_prefs.vecs_only = false;
               for (unsigned pass = 0U; pass < (prefs.nodes ? 1U : 2U) && !bank_ok; ++pass) {
                  war_prefs.avoided = 0U;
                  war_prefs.use_packed = (pass == 0U) ? used_packed : !used_packed;
                  memset(war_prefs.assigned_reg, 0xff, sizeof(unsigned) * num_vars);
                  ra_set_select_reg_callback(ra_graph, select_smp_war_avoid_reg,
                                             &war_prefs);
                  if (ra_allocate(ra_graph)) {
                     const unsigned bank_used =
                        count_used_regs(ra_graph, live_ranges, num_vars);
                     const unsigned bank_total = bank_used + ctx->temp_alloc_offset;
                     const struct bank_conflict_cost bank_cost =
                        eval_bank_conflict_cost(ra_graph, NULL, bank_edges,
                                                live_ranges, num_vars,
                                                ctx->allocable_temps);
                     if (bank_used <= bank_occ_ceil &&
                         pco_volcanic_compute_occ_bucket(bank_total) >=
                            pco_volcanic_compute_occ_bucket(base_total) &&
                         pco_volcanic_compute_occ_bucket(bank_total + vtxins) >=
                            pco_volcanic_compute_occ_bucket(base_total + vtxins) &&
                         bank_cost_less(bank_cost, base_bank_cost) &&
                         (!near_occ_edge ||
                          bank_preserves_scratch_headroom(func, ra_graph,
                                                          live_ranges, base_regs,
                                                          num_vars,
                                                          ctx->temp_alloc_offset,
                                                          base_total, ra_regs))) {
                        bank_ok = true;
                     }
                  }
               }
               war_prefs.occ_ceil = saved_occ_ceil;

               if (!bank_ok) {
                  for (unsigned v = 0U; v < num_vars; ++v) {
                     if (live_ranges[v].start != ~0U)
                        ra_set_node_reg(ra_graph, v, base_regs[v]);
                  }
               }
               if (base_regs != saved_base_regs)
                  ralloc_free(base_regs);
            } else if (saved_base_regs) {
               for (unsigned v = 0U; v < num_vars; ++v) {
                  if (live_ranges[v].start != ~0U)
                     ra_set_node_reg(ra_graph, v, saved_base_regs[v]);
               }
            }
         }
         ralloc_free(saved_base_regs);

         unsigned repaired = 0U;
         if (allocated && has_war_edges && !prefs.nodes &&
             !ctx->allocable_vtxins && ctx->temp_alloc_offset == 0U &&
             war_prefs.occ_ceil <= ctx->allocable_temps) {
            repaired =
               repair_smp_war_dead_holes(func, ra_graph, overrides, live_ranges,
                                         comps, num_ssas, num_vregs,
                                         war_prefs.occ_ceil, ra_regs);
            if (repaired > 0U)
               func->parent_shader->data.volcanic.smp_war_pin_applied = true;
         }
         if (allocated && has_bank_edges && bank_interf && !prefs.nodes &&
             repaired == 0U) {
            if (has_war_edges && war_neighbors && war_cur_pending != 6U) {
               for (unsigned v = 0U; v < num_vars; ++v)
                  util_dynarray_clear(&war_neighbors[v]);
               bool sub_has_edges = false;
               build_volcanic_smp_war_edges(func, overrides, saved_comp_origin,
                                            num_ssas, num_vregs, 6U,
                                            war_neighbors, &sub_has_edges,
                                            NULL);
            }
            const unsigned cur_used =
               count_used_regs(ra_graph, live_ranges, num_vars);
            struct ra_class *scalar_class =
               _mesa_hash_table_u64_search(ra_classes, 1);
            recolor_volcanic_read_banks(func, ra_graph, node_classes,
                                        scalar_class, bank_edges, bank_interf,
                                        war_neighbors, has_war_edges,
                                        live_ranges, num_ssas, num_vregs,
                                        num_vars, cur_used,
                                        ctx->allocable_temps, prefs.nodes,
                                        ra_regs);
         }
         ralloc_free(war_prefs.assigned_reg);
      }
   }
   if (!allocated && ctx->state != PCO_RA_CTX_STATE_OPTIMAL &&
       !ctx->no_overrides && ctx->sharing) {
      ctx->sharing = PCO_RA_SHARING_OFF;
      ralloc_free(ra_regs);
      return false;
   }

   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated && !force_spill) {
      ralloc_free(ra_regs);
      return false;
   }
   if (!allocated || force_spill) {
      if (!force_spill && has_empty_class && ctx->state >= PCO_RA_CTX_STATE_MAXIMUM) {
         if (split_wide_vec_ops(func, ctx)) {
            ralloc_free(ra_regs);
            return false;
         }
         if (ctx->state == PCO_RA_CTX_STATE_SPILLING) {
            mesa_loge("pco_ra: vector register class exceeds allocable temps (%u); "
                      "failing shader compilation cleanly",
                      ctx->allocable_temps);
            func->parent_shader->encode_status = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;
            ctx->state = PCO_RA_CTX_STATE_DONE;
            ralloc_free(ra_regs);
            return false;
         }
      }

      if (!force_spill && !ctx->no_overrides) {
         ctx->no_overrides = true;
         ralloc_free(ra_regs);
         return false;
      }

      /* Try once with the higher limit. If that isn't enough either, go back so
       * that the shader spills the same way as without it.
       */
      if (!force_spill && ctx->state == PCO_RA_CTX_STATE_MAXIMUM && ctx->retry_temps) {
         const unsigned temps = ctx->retry_temps;
         const bool higher = temps > ctx->allocable_temps;
         ctx->retry_temps = higher ? ctx->allocable_temps : 0U;
         ctx->allocable_temps = temps;
         ctx->no_overrides = !higher;
         ralloc_free(ra_regs);
         return false;
      }

      if (ctx->state < PCO_RA_CTX_STATE_SPILLING) {
         if (ctx->allocable_temps <= PCO_SPILL_RESERVED_TEMPS ||
             func->parent_shader->data.common.spill_info.count < 3U) {
            mesa_loge("pco_ra: insufficient allocable temps (%u) or spill_info (%u) to spill",
                      ctx->allocable_temps,
                      func->parent_shader->data.common.spill_info.count);
            func->parent_shader->encode_status = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;
            ctx->state = PCO_RA_CTX_STATE_DONE;
            ralloc_free(ra_regs);
            return false;
         }

         const unsigned spill_base = ctx->temp_alloc_offset;

         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(spill_base + 0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(spill_base + 1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(spill_base + 2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(spill_base + 3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(spill_base + 4, PCO_REG_CLASS_TEMP);
         ctx->spill_off = pco_ref_hwreg(spill_base + 5, PCO_REG_CLASS_TEMP);
         for (unsigned s = 0; s < PCO_SPILL_MAX_SRC_REGS; ++s) {
            ctx->spill_src_data[s] = pco_ref_hwreg(spill_base + 6U + s, PCO_REG_CLASS_TEMP);
         }

         ctx->spill_addr = pco_ref_hwreg_vec(spill_base + 2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(spill_base + 2, PCO_REG_CLASS_TEMP, 3);

         ctx->allocable_temps -= PCO_SPILL_RESERVED_TEMPS;
         ctx->temp_alloc_offset += PCO_SPILL_RESERVED_TEMPS;

         ctx->state = PCO_RA_CTX_STATE_SPILLING;

         if (ctx->allocable_temps <= 8U && split_wide_vec_ops(func, ctx)) {
            ralloc_free(ra_regs);
            return false;
         }
      }

      const unsigned num_spill_vars = num_ssas + num_vregs;
      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_spill_vars);
      BITSET_WORD *non_spillable =
         rzalloc_array_size(ra_regs,
                            sizeof(*non_spillable),
                            BITSET_WORDS(num_spill_vars));
      BITSET_WORD *unspillable_set =
         rzalloc_array_size(ra_regs,
                            sizeof(*unspillable_set),
                            BITSET_WORDS(MAX2(num_ssas, 1U)));
      util_dynarray_foreach (&ctx->unspillable_ssas, unsigned, id) {
         if (*id < num_ssas)
            BITSET_SET(unspillable_set, *id);
      }

      const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);
      const unsigned first_src_reg = pco_ref_get_temp(ctx->spill_src_data[0]);
      set_scalar_spill_costs(func, ctx, ra_graph, live_ranges, unspillable_set,
                             overrides, non_spillable, uses, false);

      int first_signed = ra_get_best_spill_node(ra_graph);
      if (first_signed >= 0) {
         unsigned first = (unsigned)first_signed;

         if (force_spill) {
            spill_batch(&first, 1U, func, ctx);
         } else {
            unsigned batch_limit =
               MIN2(32U, MAX2(8U, (ctx->spilled_temps / 2U) + 8U));
            unsigned pool_cap = MIN2(32U, batch_limit);
            unsigned pool[32];
            unsigned pool_count = 0U;

            pool[pool_count++] = first;
            ra_set_node_spill_cost(ra_graph, first, 0.0f);

            const unsigned first_start = live_ranges[first].start;
            const unsigned first_end =
               live_range_sweep_end(first_start, live_ranges[first].end);
            for (unsigned u = 0; u < num_spill_vars; ++u) {
               unsigned u_end =
                  live_range_sweep_end(live_ranges[u].start, live_ranges[u].end);
               if (!(live_ranges[u].start < first_end &&
                     first_start < u_end)) {
                  ra_set_node_spill_cost(ra_graph, u, 0.0f);
               }
            }

            while (pool_count < pool_cap) {
               int next_signed = ra_get_best_spill_node(ra_graph);
               if (next_signed < 0)
                  break;
               unsigned next = (unsigned)next_signed;
               ra_set_node_spill_cost(ra_graph, next, 0.0f);
               pool[pool_count++] = next;
            }

            int8_t *var_pool = malloc(num_spill_vars * sizeof(*var_pool));
            assert(var_pool != NULL);
            memset(var_pool, -1, num_spill_vars * sizeof(*var_pool));
            for (unsigned k = 0; k < pool_count; ++k)
               var_pool[pool[k]] = (int8_t)k;

            struct spill_instr_touch {
               uint32_t dest_pool_mask;
               uint32_t src_pool_mask;
               uint8_t dest_count;
               uint8_t src_count;
            };
            struct util_dynarray touches = UTIL_DYNARRAY_INIT;

            pco_foreach_instr_in_func (instr, func) {
               uint32_t dest_pool_mask = 0U;
               uint8_t base_dest = 0U;
               pco_foreach_instr_dest (pdest, instr) {
                  if (pco_ref_is_reg(*pdest) &&
                      pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_TEMP &&
                      pco_ref_get_temp(*pdest) == dest_reg_idx) {
                     base_dest = 1U;
                  } else if (pco_ref_is_ssa(*pdest) && pdest->val < num_ssas &&
                             var_pool[pdest->val] >= 0) {
                     dest_pool_mask |= BITFIELD_BIT((unsigned)var_pool[pdest->val]);
                  } else if (pco_ref_is_vreg(*pdest) && pdest->val < num_vregs &&
                             var_pool[num_ssas + pdest->val] >= 0) {
                     dest_pool_mask |=
                        BITFIELD_BIT((unsigned)var_pool[num_ssas + pdest->val]);
                  }
               }

               uint32_t src_pool_mask = 0U;
               uint32_t used_src_mask = 0U;
               pco_foreach_instr_src (psrc, instr) {
                  if (pco_ref_is_reg(*psrc) &&
                      pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_TEMP) {
                     unsigned reg = pco_ref_get_temp(*psrc);
                     if (reg >= first_src_reg &&
                         reg < first_src_reg + PCO_SPILL_MAX_SRC_REGS) {
                        used_src_mask |= BITFIELD_BIT(reg - first_src_reg);
                     }
                  } else if (pco_ref_is_ssa(*psrc) && psrc->val < num_ssas &&
                             var_pool[psrc->val] >= 0) {
                     src_pool_mask |= BITFIELD_BIT((unsigned)var_pool[psrc->val]);
                  } else if (pco_ref_is_vreg(*psrc) && psrc->val < num_vregs &&
                             var_pool[num_ssas + psrc->val] >= 0) {
                     src_pool_mask |=
                        BITFIELD_BIT((unsigned)var_pool[num_ssas + psrc->val]);
                  }
               }

               if (dest_pool_mask || src_pool_mask) {
                  struct spill_instr_touch t = {
                     .dest_pool_mask = dest_pool_mask,
                     .src_pool_mask = src_pool_mask,
                     .dest_count = base_dest,
                     .src_count = (uint8_t)util_bitcount(used_src_mask),
                  };
                  util_dynarray_append(&touches, t);
               }
            }

            unsigned admitted[32];
            unsigned admitted_count = 0U;
            for (unsigned k = 0; k < pool_count && admitted_count < batch_limit; ++k) {
               uint32_t bit = BITFIELD_BIT(k);
               bool conflict = false;
               util_dynarray_foreach (&touches, struct spill_instr_touch, t) {
                  if ((t->dest_pool_mask & bit) && t->dest_count >= 1U) {
                     conflict = true;
                     break;
                  }
                  if ((t->src_pool_mask & bit) &&
                      t->src_count >= PCO_SPILL_MAX_SRC_REGS) {
                     conflict = true;
                     break;
                  }
               }
               if (conflict)
                  continue;

               util_dynarray_foreach (&touches, struct spill_instr_touch, t) {
                  if (t->dest_pool_mask & bit)
                     t->dest_count++;
                  if (t->src_pool_mask & bit)
                     t->src_count++;
               }
               admitted[admitted_count++] = pool[k];
            }
            assert(admitted_count >= 1U);

            util_dynarray_fini(&touches);
            free(var_pool);

            spill_batch(admitted, admitted_count, func, ctx);
         }

         ralloc_free(ra_regs);
         return false;
      }

      if (split_wide_vec_ops(func, ctx)) {
         ralloc_free(ra_regs);
         return false;
      }

      /* Phase 2: Fall back to spilling multi-channel SSAs (vec2/3/4/8, etc.)
       * when scalar and vreg spill candidates are exhausted.
       */
      BITSET_WORD *mc_non_spillable =
         rzalloc_array_size(ra_regs,
                            sizeof(*mc_non_spillable),
                            BITSET_WORDS(MAX2(num_ssas, 1U)));
      unsigned *mc_uses =
         rzalloc_array_size(ra_regs, sizeof(*mc_uses), MAX2(num_ssas, 1U));
      for (unsigned u = 0; u < num_ssas; ++u) {
         if (live_ranges[u].start == ~0U || live_ranges[u].channels <= 1U ||
             live_ranges[u].channels > 16U ||
             live_ranges[u].channels > ctx->allocable_temps ||
             BITSET_TEST(unspillable_set, u) ||
             _mesa_hash_table_u64_search(overrides, u)) {
            BITSET_SET(mc_non_spillable, u);
         }
      }

      pco_foreach_instr_in_func (instr, func) {
         bool has_spilled_dest = false;
         pco_foreach_instr_dest (pdest, instr) {
            if (pco_ref_is_reg(*pdest) &&
                pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_TEMP &&
                pco_ref_get_temp(*pdest) == dest_reg_idx) {
               has_spilled_dest = true;
               break;
            }
         }
         bool is_phi = !list_is_empty(&instr->phi_srcs);
         bool bad_exec_cnd = pco_instr_has_exec_cnd(instr) &&
                             pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX;

         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (is_phi || bad_exec_cnd || has_spilled_dest)
               BITSET_SET(mc_non_spillable, pdest->val);
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (is_phi || bad_exec_cnd ||
                (instr->op == PCO_OP_COMP && pco_ref_has_mods_set(*psrc))) {
               BITSET_SET(mc_non_spillable, psrc->val);
            } else {
               ++mc_uses[psrc->val];
            }
         }
      }

      for (unsigned u = 0; u < num_ssas; ++u) {
         float cost = BITSET_TEST(mc_non_spillable, u)
                         ? 0.0f
                         : (MAX2((float)mc_uses[u], 1.0f) *
                            (float)live_ranges[u].channels);
         ra_set_node_spill_cost(ra_graph, u, cost);
      }
      for (unsigned u = num_ssas; u < num_spill_vars; ++u)
         ra_set_node_spill_cost(ra_graph, u, 0.0f);

      first_signed = ra_get_best_spill_node(ra_graph);
      if (first_signed >= 0) {
         unsigned ssa = (unsigned)first_signed;
         spill_multi_chan(ssa, live_ranges[ssa].channels, func, ctx);
         ralloc_free(ra_regs);
         return false;
      }

      /* Phase 3: Fall back to spilling constrained 1-channel scalars or vregs
       * (e.g. used on instructions with >= PCO_SPILL_MAX_SRC_REGS spilled
       * sources or rpt > 1) via a fresh short-lived reload SSA.
       */
      set_scalar_spill_costs(func, ctx, ra_graph, live_ranges, unspillable_set,
                             overrides, non_spillable, uses, true);

      first_signed = ra_get_best_spill_node(ra_graph);
      if (first_signed >= 0) {
         spill_scalar_with_tmp_reload((unsigned)first_signed, func, ctx);
         ralloc_free(ra_regs);
         return false;
      }

      if (split_rpt_vec_mbyps(func, ctx)) {
         ralloc_free(ra_regs);
         return false;
      }

      mesa_loge("pco_ra: failed to get best spill node; failing shader compilation cleanly");
      func->parent_shader->encode_status = PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA;
      ctx->state = PCO_RA_CTX_STATE_DONE;
      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      if (_mesa_hash_table_u64_num_entries(overrides)) {
         printf("RA overrides:\n");
         hash_table_u64_foreach (overrides, entry) {
            struct vec_override *override = entry.data;
            printf("  %%%" PRIu64 ": ref = ", entry.key);
            pco_print_ref(func->parent_shader, override->ref);
            printf(", offset = %u\n", override->offset);
         }
         printf("\n");
      }
   }

   if (volcanic && !ctx->allocable_vtxins && !vreg_read_before_definition)
      record_live_temps(func, ra_graph, overrides, live_ranges,
                        num_ssas + num_vregs, ctx->temp_alloc_offset);

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->ref.val)
                     : ra_get_node_reg(ra_graph, instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_ssa(*psrc) ||
                !_mesa_hash_table_u64_search(overrides, psrc->val) ||
                BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  struct vec_override *src_override =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     get_var_reg(ra_graph, overrides, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                     dest = pco_ref_offset(dest, u);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset,
                                          PCO_REG_CLASS_TEMP);
                     dest = pco_ref_offset(dest, u);
                     dest = pco_ref_offset(dest, ctx->temp_alloc_offset);
                  }

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                        src = pco_ref_offset(src, u);
                     } else {
                        src = pco_ref_hwreg(temp_src_base, PCO_REG_CLASS_TEMP);
                        src = pco_ref_offset(src, u);
                        src = pco_ref_offset(src, ctx->temp_alloc_offset);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                     src = pco_ref_offset(src, u);
                  }

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               if (temp_dest_base + offset < ctx->allocable_temps) {
                  temps = MAX2(temps,
                               temp_dest_base + offset + chans +
                                  ctx->temp_alloc_offset);
               }
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         if (pco_ref_is_ssa(instr->dest[0]) &&
             _mesa_hash_table_u64_search(overrides, instr->dest[0].val)) {
            pco_instr_delete(instr);
            continue;
         }
      }

      const bool src0_was_virt =
         instr->op == PCO_OP_MBYP &&
         (pco_ref_is_ssa(instr->src[0]) || pco_ref_is_vreg(instr->src[0]));

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->ref.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = get_var_reg(ra_graph, overrides, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = get_var_reg(ra_graph, overrides, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops. */
      if (src0_was_virt &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   if (ctx->spilled_temps > 0U)
      temps = MAX2(temps, ctx->temp_alloc_offset);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

static unsigned pco_max_wg_temps(const pco_ctx *ctx,
                                 unsigned temps,
                                 unsigned wg_size,
                                 unsigned vtxins,
                                 bool has_barrier)
{
   const struct pvr_device_info *dev_info = ctx->dev_info;

   if (!dev_info || dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC)
      return rogue_max_wg_temps(dev_info, temps, wg_size, has_barrier);

   const unsigned max_instances = pco_ctx_subgroup_size(ctx);
   const unsigned usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 16U);
   assert(wg_size <= usc_slots * max_instances);

   if (!wg_size)
      wg_size = volcanic_get_compute_max_work_group_invocations(dev_info);

   if (wg_size > max_instances && has_barrier) {
      /* Volcanic slots are max_instances wide (128 on DXT-48-1536 vs 32 on
       * Rogue), so per-cluster usable Unified Store registers scale down by
       * (max_instances / ROGUE_MAX_INSTANCES_PER_TASK). Every slot in a
       * multi-slot barrier workgroup must fit concurrently in USRM alongside
       * its vertex inputs and Volcanic quad-aligned scratch pair, or N-1 slots
       * stall at CTRL.WGBARRIER waiting on the starved Nth slot.
       */
      unsigned slots_per_wg = DIV_ROUND_UP(wg_size, max_instances);
      unsigned min_attr_lines = rogue_get_min_attr_in_usrm_lines(dev_info);
      unsigned width_scale =
         MAX2(max_instances / ROGUE_MAX_INSTANCES_PER_TASK, 1U);
      unsigned usable_regs =
         (min_attr_lines * ROGUE_USRM_LINE_SIZE *
          ROGUE_USRM_GRANULARITY_IN_REGISTERS) /
         width_scale;
      unsigned vtxins_aligned = ALIGN_POT(MAX2(vtxins, 4U), 8U);
      unsigned slot_budget = usable_regs / slots_per_wg;
      unsigned temp_usrm_budget =
         slot_budget > vtxins_aligned
            ? ((slot_budget - vtxins_aligned) & ~7U)
            : 16U;
      /* Reserve 4 regs below the 8-reg USRM temp ceiling so the backend's
       * quad-aligned scratch pair (base = (temps + 3) & ~3, final = base + 2)
       * stays within temp_usrm_budget after 8-reg USRM alignment.
       */
      unsigned max_temps_for_barrier =
         temp_usrm_budget > 20U ? (temp_usrm_budget - 4U) : 16U;

      temps = MIN2(temps, max_temps_for_barrier);
   }

   return temps;
}

/**
 * \brief Returns the temp limit to try before spilling in a compute shader with
 * barriers, or 0 if there is none above the normal limit.
 *
 * If too few slots fit in a cluster at once, workgroups with several slots stop
 * making progress, and the rest of the dispatch is lost without an error. On
 * DXT-48-1536 this was seen from 128 temps with two slots per workgroup, where
 * 7 slots fit. 8 slots fit up to 114 temps, which the normal limit of 100 can
 * already lead to, as the encoder may add up to 14 temps of scratch.
 *
 * Most shaders can't use the largest part of that scratch. With 104 temps they
 * end up with 110 at most, so just as many slots fit as before.
 */
static unsigned volcanic_barrier_retry_temps(pco_shader *shader,
                                             unsigned max_temps,
                                             unsigned wg_size)
{
   const struct pvr_device_info *dev_info = shader->ctx->dev_info;
   const unsigned retry_temps = 104U;

   /* The limits of CSF4 devices haven't been measured. */
   if (!dev_info || dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC ||
       PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U) < 5U ||
       !shader->data.common.uses.barriers || !wg_size ||
       DIV_ROUND_UP(wg_size, pco_ctx_subgroup_size(shader->ctx)) != 2U ||
       max_temps >= retry_temps)
      return 0U;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         switch (instr->op) {
         /* Users of vemit_get_mul64_temps(). */
         case PCO_OP_FRED:
         case PCO_OP_FSIGN:
         case PCO_OP_ISIGN:
         case PCO_OP_UADD_SAT:
         case PCO_OP_IMADD64:
            return 0U;

         default:
            break;
         }
      }
   }

   return retry_temps;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   if (shader->ctx->dev_info &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      max_temps = MIN2(max_temps, 240U);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   bool alloc_max = PCO_DEBUG(RA_SKIP_OPT);

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
      .unspillable_ssas = UTIL_DYNARRAY_INIT,
   };

   unsigned retry_temps = 0U;
   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = pco_max_wg_temps(shader->ctx,
                                   max_temps,
                                   wg_size,
                                   shader->data.common.vtxins,
                                   shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;

      retry_temps = volcanic_barrier_retry_temps(shader, max_temps, wg_size);
   }

   bool progress = false;

   /* Perform register allocation for the preamble function, if present. */
   pco_func *preamble = pco_preamble(shader);
   if (preamble) {
      /* We don't care about utilization as there's only one instance running,
       * use up to all of the available temps (but only temps).
       */
      pco_ra_ctx preamble_ctx = {
         .state = PCO_RA_CTX_STATE_MAXIMUM,
         .allocable_temps = max_temps,
         .allocable_vtxins = 0u,
         .allocable_interns = 0u,
      };

      progress |= pco_ra_func(preamble, &preamble_ctx);
      assert(preamble_ctx.state == PCO_RA_CTX_STATE_DONE);

      shader->data.common.preamble_temps = preamble->temps;
      assert(!preamble->vtxins);
   }

   const unsigned reserved_temps = shader->data.volcanic.reserved_temps;
   const unsigned avail_max_temps =
      max_temps > reserved_temps ? (max_temps - reserved_temps) : 0U;
   const unsigned avail_opt_temps =
      opt_temps > reserved_temps ? (opt_temps - reserved_temps) : MIN2(avail_max_temps, 16U);

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {
      /* Skip preamble, has its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      ctx.temp_alloc_offset = reserved_temps;
      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.no_overrides = false;
      ctx.spill_base_emitted = false;
      ctx.retry_temps =
         retry_temps > reserved_temps ? (retry_temps - reserved_temps) : 0U;
      util_dynarray_clear(&ctx.unspillable_ssas);
      ctx.allocable_temps = avail_opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = avail_max_temps;
      }
      progress |= preproc_vecs(func);

      ctx.sharing = PCO_RA_SHARING_OFF;
      if (shader->ctx->dev_info &&
          shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
          !shader->data.volcanic.loop_pressure && !PCO_DEBUG(RA_FORCE_SPILL)) {
         ctx.sharing = PCO_RA_SHARING_MEASURE;
         ctx.unshared = rzalloc_array_size(func, sizeof(*ctx.unshared),
                                           BITSET_WORDS(func->next_ssa));
      }
      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         pco_diag_inc_iter();
         progress |= pco_ra_func(func, &ctx);
         if (ctx.sharing == PCO_RA_SHARING_TRIM)
            continue;

         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            unsigned limit = shader->data.volcanic.temp_limit;
            unsigned avail_limit =
               limit > reserved_temps ? (limit - reserved_temps) : 0U;
            if (ctx.allocable_temps < avail_limit && avail_limit < avail_max_temps) {
               /* Leave room for encoder scratch when the live ranges fit.
                * Retry up to the limit before using the full register file.
                */
               ctx.allocable_temps =
                  MAX2(ctx.allocable_temps + 1,
                       avail_limit > 2U ? avail_limit - 2U : 0U);
               continue;
            }
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails
             */
            ctx.allocable_temps = avail_max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      shader->data.common.temps =
         MAX2(shader->data.common.temps, MAX2(func->temps, reserved_temps));
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   util_dynarray_fini(&ctx.unspillable_ssas);
   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
