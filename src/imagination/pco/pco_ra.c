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

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spilled_temps;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_off;
   pco_ref spill_src_data[PCO_SPILL_MAX_SRC_REGS];
   pco_ref spill_addr;
   pco_ref spill_addr_data;
} pco_ra_ctx;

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

static bool preproc_vecs(pco_func *func)
{
   bool progress = false;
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

   if (needs_reindex)
      pco_index(func->parent_shader, false);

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

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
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

static void spill_batch(const unsigned *spill_indices,
                        unsigned spill_count,
                        pco_func *func,
                        pco_ra_ctx *ctx)
{
   assert(spill_count > 0U);

   const unsigned num_ssas = func->next_ssa;
   int32_t *ssa_to_slot = malloc(num_ssas * sizeof(*ssa_to_slot));
   assert(ssa_to_slot != NULL);
   for (unsigned i = 0; i < num_ssas; ++i)
      ssa_to_slot[i] = -1;

   for (unsigned k = 0; k < spill_count; ++k) {
      unsigned ssa = spill_indices[k];
      assert(ssa < num_ssas);
      assert(ssa_to_slot[ssa] < 0);
      ssa_to_slot[ssa] = (int32_t)(ctx->spilled_temps++);
   }

   const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);
   const unsigned first_src_reg = pco_ref_get_temp(ctx->spill_src_data[0]);

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val >= num_ssas)
            continue;

         int32_t slot = ssa_to_slot[pdest->val];
         if (slot < 0)
            continue;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = dest_reg_idx;

         pco_instr *next_instr = pco_next_instr(instr);
         if (next_instr && next_instr->op == PCO_OP_WDF)
            b.cursor = pco_cursor_after_instr(next_instr);
         else
            b.cursor = pco_cursor_after_instr(instr);

         pco_ref imm_off = pco_ref_imm32((unsigned)slot);
         pco_movi32(&b, ctx->spill_off, imm_off);
         pco_imadd64(&b,
                     ctx->spill_addr_comps[0],
                     ctx->spill_addr_comps[1],
                     ctx->spill_off,
                     pco_4,
                     ctx->spill_inst_addr_comps[0],
                     ctx->spill_inst_addr_comps[1],
                     pco_ref_null());

         pco_st32(&b,
                  ctx->spill_data,
                  pco_ref_drc(PCO_DRC_0),
                  pco_ref_imm8(1),
                  ctx->spill_addr_data,
                  pco_ref_null(),
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);

         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

         break;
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
      unsigned loaded_ssa[PCO_SPILL_MAX_SRC_REGS];
      unsigned loaded_reg[PCO_SPILL_MAX_SRC_REGS];
      unsigned loaded_count = 0U;

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val >= num_ssas)
            continue;

         int32_t slot = ssa_to_slot[psrc->val];
         if (slot < 0)
            continue;

         unsigned reg_idx = ~0U;
         for (unsigned j = 0; j < loaded_count; ++j) {
            if (loaded_ssa[j] == psrc->val) {
               reg_idx = loaded_reg[j];
               break;
            }
         }

         if (reg_idx == ~0U) {
            unsigned slot_idx = 0U;
            while (slot_idx < PCO_SPILL_MAX_SRC_REGS &&
                   (used_src_mask & BITFIELD_BIT(slot_idx))) {
               ++slot_idx;
            }
            assert(slot_idx < PCO_SPILL_MAX_SRC_REGS);
            used_src_mask |= BITFIELD_BIT(slot_idx);

            pco_ref dst_reg = ctx->spill_src_data[slot_idx];
            reg_idx = pco_ref_get_temp(dst_reg);
            assert(loaded_count < PCO_SPILL_MAX_SRC_REGS);
            loaded_ssa[loaded_count] = psrc->val;
            loaded_reg[loaded_count] = reg_idx;
            ++loaded_count;

            pco_ref imm_off = pco_ref_imm32((unsigned)slot);
            pco_movi32(&b, ctx->spill_off, imm_off);
            pco_imadd64(&b,
                        ctx->spill_addr_comps[0],
                        ctx->spill_addr_comps[1],
                        ctx->spill_off,
                        pco_4,
                        ctx->spill_inst_addr_comps[0],
                        ctx->spill_inst_addr_comps[1],
                        pco_ref_null());

            pco_ld(&b,
                   dst_reg,
                   pco_ref_drc(PCO_DRC_0),
                   pco_ref_imm8(1),
                   ctx->spill_addr,
                   .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);

            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = reg_idx;
      }
   }

   free(ssa_to_slot);
   pco_index(func->parent_shader, false);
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

struct vreg_dead_gap {
   unsigned start;
   unsigned end;
};

struct vreg_dead_gaps {
   struct util_dynarray gaps;
};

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
static void record_live_temps(pco_func *func, struct ra_graph *graph,
                              const struct live_range *ranges, unsigned count)
{
   pco_foreach_instr_in_func(instr, func) {
      pco_foreach_instr_dest(pdest, instr) {
         if (pco_ref_is_temp(*pdest) || pco_ref_is_idx_reg(*pdest))
            return;
      }
      pco_foreach_instr_src(psrc, instr) {
         if (pco_ref_is_temp(*psrc) || pco_ref_is_idx_reg(*psrc))
            return;
      }
   }

   const unsigned length = func->next_instr;
   unsigned *bounds = rzalloc_array_size(graph, sizeof(*bounds), length);
   for (unsigned v = 0; v < count; v++) {
      const struct live_range *r = &ranges[v];
      if (r->start == ~0U)
         continue;
      unsigned bound = ra_get_node_reg(graph, v) + r->channels;
      assert(r->end < length);
      for (unsigned i = r->start; i <= r->end; i++)
         bounds[i] = MAX2(bounds[i], bound);
   }

   pco_foreach_instr_in_func(instr, func)
      instr->live_temps = bounds[instr->index];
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

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   BITSET_WORD *comps =
      rzalloc_array_size(ra_regs, sizeof(*comps), BITSET_WORDS(num_ssas));

   /* Overrides for vector coalescing. */
   struct hash_table_u64 *overrides = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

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
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         if (pco_ref_is_ssa(*psrc)) {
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

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (_mesa_hash_table_u64_search(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      for (unsigned t = 0; t < ctx->allocable_temps - (stride - 1); ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t < ctx->allocable_temps + ctx->allocable_vtxins - (stride - 1);
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   struct dma_addr_preferences prefs = {
      .temp_count = ctx->allocable_temps,
      .reg_count = ctx->allocable_temps + ctx->allocable_vtxins,
      .temp_offset = ctx->temp_alloc_offset,
   };
   const pco_shader *shader = func->parent_shader;
   if (shader->ctx->dev_info &&
       shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       shader->stage == MESA_SHADER_COMPUTE && shader->data.cs.global_shmem) {
      /* A TEMP DMA base is quad-aligned. Prefer the nearest available quad
       * before falling back to the encoder's address-pair copies.
       */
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

   bool vreg_read_before_definition = false;

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, dest.val);

         if (override)
            dest = override->ref;

         live_ranges[dest.val].channels = pco_ref_get_chans(dest);
         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].channels = pco_ref_get_chans(dest);
         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;
         vreg_read_before_definition |= live_ranges[src.val].start == ~0U;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   unsigned *comp_origin =
      ralloc_array_size(ra_regs, sizeof(*comp_origin), num_ssas);
   memset(comp_origin, 0xff, num_ssas * sizeof(*comp_origin));
   unsigned *comp_def_idx =
      rzalloc_array_size(ra_regs, sizeof(*comp_def_idx), num_ssas);
   bool has_unoverridden_comp = false;

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      if (!pco_ref_is_ssa(dest))
         continue;

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      assert(pco_ref_is_ssa(src_vec));
      comp_origin[dest.val] = src_vec.val;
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
               struct vec_override *override =
                  _mesa_hash_table_u64_search(overrides, pdest->val);

               if (override) {
                  live_ranges[origin].end =
                     MAX2(live_ranges[origin].end,
                          live_ranges[override->ref.val].end);
                  break;
               }

               live_ranges[origin].end =
                  MAX2(live_ranges[origin].end, instr->index);
            }
         }
      }
   }

   ralloc_free(comp_def_idx);
   ralloc_free(comp_origin);

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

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
         .end = live_ranges[var].end,
      };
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
         if (live_ranges[a].end <= cur_start) {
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
                                          live_ranges[a].start,
                                          live_ranges[a].end);
               }
            }
            if (!skip)
               ra_add_node_interference(ra_graph, a, cur);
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
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ra_add_node_interference(ra_graph, pdest->val, psrc->val);
         }
      }
   }

   bool allocated = ra_allocate(ra_graph);
   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated && !force_spill) {
      ralloc_free(ra_regs);
      return false;
   }
   if (!allocated || force_spill) {
      if (ctx->state < PCO_RA_CTX_STATE_SPILLING) {
         const unsigned spill_base = ctx->temp_alloc_offset;
         assert(ctx->allocable_temps > PCO_SPILL_RESERVED_TEMPS);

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

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_ssas);
      BITSET_WORD *non_spillable =
         rzalloc_array_size(ra_regs,
                            sizeof(*non_spillable),
                            BITSET_WORDS(num_ssas));
      for (unsigned u = 0; u < num_ssas; ++u) {
         if (live_ranges[u].start == ~0U || live_ranges[u].channels != 1U ||
             _mesa_hash_table_u64_search(overrides, u)) {
            BITSET_SET(non_spillable, u);
         }
      }

      const unsigned dest_reg_idx = pco_ref_get_temp(ctx->spill_data);
      const unsigned first_src_reg = pco_ref_get_temp(ctx->spill_src_data[0]);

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
         unsigned used_src_slots = util_bitcount(used_src_mask);
         bool bad_rpt = pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1;
         bool is_phi = !list_is_empty(&instr->phi_srcs);

         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pco_ref_get_chans(*pdest) > 1 || bad_rpt || has_spilled_dest ||
                is_phi) {
               BITSET_SET(non_spillable, pdest->val);
            }
         }

         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1 || bad_rpt ||
                instr->op == PCO_OP_COMP || is_phi ||
                used_src_slots >= PCO_SPILL_MAX_SRC_REGS) {
               BITSET_SET(non_spillable, psrc->val);
            } else {
               ++uses[psrc->val];
            }
         }
      }

      for (unsigned u = 0; u < num_ssas; ++u) {
         float cost = BITSET_TEST(non_spillable, u) ? 0.0f : (float)uses[u];
         ra_set_node_spill_cost(ra_graph, u, cost);
      }

      int first_signed = ra_get_best_spill_node(ra_graph);
      if (first_signed < 0) {
         fprintf(stderr, "FATAL: Failed to get best spill node.\n");
         abort();
      }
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
         const unsigned first_end = live_ranges[first].end;
         for (unsigned u = 0; u < num_ssas; ++u) {
            if (!(live_ranges[u].start < first_end &&
                  first_start < live_ranges[u].end)) {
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

         int8_t *ssa_pool = malloc(num_ssas * sizeof(*ssa_pool));
         assert(ssa_pool != NULL);
         memset(ssa_pool, -1, num_ssas * sizeof(*ssa_pool));
         for (unsigned k = 0; k < pool_count; ++k)
            ssa_pool[pool[k]] = (int8_t)k;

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
                          ssa_pool[pdest->val] >= 0) {
                  dest_pool_mask |= BITFIELD_BIT((unsigned)ssa_pool[pdest->val]);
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
                          ssa_pool[psrc->val] >= 0) {
                  src_pool_mask |= BITFIELD_BIT((unsigned)ssa_pool[psrc->val]);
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
         free(ssa_pool);

         spill_batch(admitted, admitted_count, func, ctx);
      }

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

   const bool volcanic =
      func->parent_shader->ctx->dev_info &&
      func->parent_shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   if ((prefs.nodes || volcanic) && !ctx->temp_alloc_offset &&
       !ctx->allocable_vtxins && !vreg_read_before_definition)
      record_live_temps(func, ra_graph, live_ranges, num_ssas + num_vregs);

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
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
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
         if (pco_ref_is_ssa(instr->dest[0])) {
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
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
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
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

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
   };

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
   assert(max_temps > reserved_temps + PCO_SPILL_RESERVED_TEMPS);
   const unsigned avail_max_temps = max_temps - reserved_temps;
   const unsigned avail_opt_temps =
      opt_temps > reserved_temps ? (opt_temps - reserved_temps) : MIN2(avail_max_temps, 16U);

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {
      /* Skip preamble, has its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      ctx.temp_alloc_offset = reserved_temps;
      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = avail_opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = avail_max_temps;
      }
      progress |= preproc_vecs(func);
      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         progress |= pco_ra_func(func, &ctx);
         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            unsigned limit = shader->data.volcanic.temp_limit;
            unsigned avail_limit =
               limit > reserved_temps ? (limit - reserved_temps) : 0U;
            if (ctx.allocable_temps < avail_limit && avail_limit < avail_max_temps) {
               /* Leave room for encoder scratch when the live ranges fit.
                * Retry up to the limit before using the full register file.
                */
               ctx.allocable_temps = MAX2(ctx.allocable_temps + 1, avail_limit - 2);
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

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
