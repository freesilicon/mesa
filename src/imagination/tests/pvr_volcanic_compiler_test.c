/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <execinfo.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "compiler/spirv/nir_spirv.h"
#ifdef HAVE_PVR_VK_TESS_GEN_SPV
#include "pvr_volcanic_tess_gen_spv.h"
#endif
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_uscgen_programs.h"
#include "pco_volcanic_isa.h"
#include "pvr_device_info.h"
#include "pvr_iface.h"
#include "vulkan/volcanic/pvr_volcanic_shader_layout.h"
#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"
#include "util/u_math.h"

#undef NDEBUG
#include <assert.h>

static void test_check(bool cond, const char *expr)
{
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", expr);
      abort();
   }
}

static bool shader_has_intrinsic(const nir_shader *nir, nir_intrinsic_op op)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            if (nir_instr_as_intrinsic(instr)->intrinsic == op)
               return true;
         }
      }
   }

   return false;
}

static bool shader_has_atomic_ior(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if ((intr->intrinsic == nir_intrinsic_deref_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic) &&
                nir_intrinsic_atomic_op(intr) == nir_atomic_op_ior) {
               return true;
            }
         }
      }
   }

   return false;
}

static unsigned shader_find_usclib_barrier_slots(const nir_shader *nir)
{
   if (!shader_has_intrinsic(nir, nir_intrinsic_mutex_pco))
      return 0U;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_ieq && alu->op != nir_op_ine)
               continue;

            for (unsigned s = 0; s < 2; ++s) {
               if (!nir_src_is_const(alu->src[s].src))
                  continue;

               nir_instr *other = nir_def_instr(alu->src[1 - s].src.ssa);
               if (other->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(other)->intrinsic ==
                      nir_intrinsic_load_shared) {
                  uint32_t val = nir_src_as_uint(alu->src[s].src);
                  if (val > 1U)
                     return val;
               }
            }
         }
      }
   }

   return 0U;
}

static void init_compute_pco_data(pco_data *data, const nir_shader *nir)
{
   bool global_shmem = data->cs.global_shmem;
   bool local_shmem = data->cs.local_shmem;
   bool local_ap_atomics = data->cs.local_ap_atomics;
   bool multislot_slot_cs = data->cs.multislot_slot_cs;
   uint32_t global_shmem_size = data->cs.global_shmem_size;
   bool uses_barriers = data->common.uses.barriers;
   memset(data, 0, sizeof(*data));
   data->cs.global_shmem = global_shmem;
   data->cs.local_shmem = local_shmem;
   data->cs.local_ap_atomics = local_ap_atomics;
   data->cs.multislot_slot_cs = multislot_slot_cs;
   data->cs.global_shmem_size = global_shmem_size;
   data->common.uses.barriers = uses_barriers;

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
      data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = (pco_range){
         .start = 0,
         .count = 1,
      };
      data->common.vtxins = 1;
   }

   if (global_shmem) {
      data->cs.shmem = (pco_range){
         .start = 8,
         .count = 2,
      };
      data->common.shareds = 10;
   } else if (nir->info.shared_size > 0) {
      unsigned shared_dwords = DIV_ROUND_UP(nir->info.shared_size, 4U);
      data->cs.shmem = (pco_range){
         .start = 0,
         .count = shared_dwords,
      };
      data->common.coeffs = shared_dwords;
   }

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
      data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] = (pco_range){
         .start = 0,
         .count = 3,
      };
      data->common.coeffs = MAX2(data->common.coeffs, 3U);
      data->common.shareds = MAX2(data->common.shareds, 8);
   }
   if (uses_barriers)
      data->common.coeffs = MAX2(data->common.coeffs, 4U);
   if (multislot_slot_cs)
      data->common.coeffs = MAX2(data->common.coeffs, 5U);

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_NUM_WORKGROUPS)) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4U);
      data->common.sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS] = (pco_range){
         .start = data->common.shareds,
         .count = 3,
      };
      data->common.shareds += 4U;
   }
}

static pco_shader *compile_compute_end_to_end(pco_ctx *ctx,
                                              nir_shader *nir,
                                              pco_data *data,
                                              void *mem_ctx)
{
   pco_preprocess_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_preprocess_nir");

   pco_lower_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_lower_nir");

   pco_postprocess_nir(ctx, nir, data);
   nir_validate_shader(nir, "after pco_postprocess_nir");

   pco_data lowered = *data;
   init_compute_pco_data(data, nir);
   data->volcanic = lowered.volcanic;
   data->cs.workgroup_size[0] = nir->info.workgroup_size[0];
   data->cs.workgroup_size[1] = nir->info.workgroup_size[1];
   data->cs.workgroup_size[2] = nir->info.workgroup_size[2];

   pco_shader *shader = pco_trans_nir(ctx, nir, data, mem_ctx);
   assert(shader != NULL);

   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   return shader;
}

static void test_volcanic_int64_shifts(pco_ctx *ctx)
{
   enum { PUSH, SSBO, UBO };
   static const struct {
      enum { SHR, SHL, ROL, PACK, PACK_SPLIT } op;
      unsigned shift;
      unsigned word_mask;
   } cases[] = {
      { SHR, 32, 2 }, { SHR, 53, 2 }, { SHR, 63, 2 },
      { SHL, 11, 3 }, { SHL, 32, 1 }, { SHL, 53, 1 },
      { ROL, 11, 3 }, { PACK, 0, 3 }, { PACK_SPLIT, 0, 3 },
   };

   for (unsigned src = PUSH; src <= UBO; ++src) {
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(ctx),
                                                        "int64_shift_%u_%u", src, i);
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] =
            b.shader->info.workgroup_size[2] = 1;
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *idx = nir_vulkan_resource_index(&b, 2, 32, zero,
                                                  .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
         nir_def *out = nir_load_vulkan_descriptor(&b, 2, 32, idx,
                                                    .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
         nir_def *x;
         if (src == PUSH) {
            x = nir_load_push_constant(&b, 1, 64, zero, .range = 8);
         } else if (src == SSBO) {
            x = nir_load_ssbo(&b, 1, 64, out, nir_imm_int(&b, 8), .align_mul = 8);
         } else {
            nir_def *uidx = nir_vulkan_resource_index(&b, 2, 32, zero, .binding = 1,
                                                       .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            nir_def *in = nir_load_vulkan_descriptor(&b, 2, 32, uidx,
                                                      .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            x = nir_load_ubo(&b, 1, 64, in, zero, .align_mul = 8, .range = 8);
         }

         const unsigned shift = cases[i].shift;
         nir_def *v = NULL;
         switch (cases[i].op) {
         case SHR:
            v = nir_ushr_imm(&b, x, shift);
            break;
         case SHL:
            v = nir_ishl_imm(&b, x, shift);
            break;
         case ROL:
            v = nir_ior(&b, nir_ishl_imm(&b, x, shift), nir_ushr_imm(&b, x, 64 - shift));
            break;
         case PACK:
            v = nir_pack_64_2x32(&b, nir_vec2(&b, nir_unpack_64_2x32_split_y(&b, x),
                                               nir_unpack_64_2x32_split_x(&b, x)));
            break;
         case PACK_SPLIT: {
            nir_def *pair = nir_unpack_64_2x32(&b, x);
            v = nir_pack_64_2x32_split(&b, nir_channel(&b, pair, 1), nir_channel(&b, pair, 0));
            break;
         }
         }
         nir_store_ssbo(&b, v, out, zero, .write_mask = 1, .align_mul = 8);

         pco_binding_data bindings[2] = { 0 };
         pco_data data = { .common.robust_buffer_access = true };
         data.common.desc_sets[0].bindings = bindings;
         data.common.desc_sets[0].binding_count = ARRAY_SIZE(bindings);
         pco_preprocess_nir(ctx, b.shader, &data);
         pco_lower_nir(ctx, b.shader, &data);
         pco_postprocess_nir(ctx, b.shader, &data);
         nir_validate_shader(b.shader, "after int64 shift lowering");

         unsigned words = 0;
         nir_foreach_block (block, b.impl) {
            nir_foreach_instr (instr, block) {
               nir_def *def = nir_instr_def(instr);
               test_check(!def || def->bit_size <= 32, "no 64-bit values reach PCO");
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               unsigned offset;
               if (intr->intrinsic == nir_intrinsic_load_push_constant) {
                  offset = nir_src_as_uint(intr->src[0]);
               } else if (intr->intrinsic == nir_intrinsic_load_ssbo ||
                          intr->intrinsic == nir_intrinsic_load_ubo) {
                  offset = (nir_src_as_uint(intr->src[1]) - (src == SSBO ? 8 : 0)) / 4;
               } else {
                  continue;
               }
               test_check(offset < 2, "load starts within the 64-bit value");
               words |= BITFIELD_MASK(intr->num_components) << offset;
            }
         }
         test_check(words == cases[i].word_mask, "load the expected 32-bit words");
         test_check(shader_has_intrinsic(b.shader, nir_intrinsic_store_ssbo), "SSBO result");

         data.cs.workgroup_size[0] = data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
         bindings[0].range = (pco_range){ .count = 4, .stride = 4 };
         bindings[1].range = (pco_range){ .start = 4, .count = 4, .stride = 4 };
         data.common.desc_sets[0].range = (pco_range){ .count = 8 };
         data.common.push_consts.range = (pco_range){ .start = 8, .count = 2 };
         data.common.shareds = 10;
         pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
         pco_process_ir(ctx, shader);
         pco_encode_ir(ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "encode int64 shifts and word swaps");
         ralloc_free(b.shader);
      }
   }
}

static void test_indexed_push_constants(pco_ctx *ctx)
{
   const unsigned sizes[] = { 4, 16, 32 };
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      const unsigned count = sizes[i];
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "indexed_push_constants");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = count;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_variable *pc = nir_variable_create(b.shader, nir_var_mem_push_const,
                                             glsl_array_type(glsl_uint_type(), count, 4),
                                             "values");
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_deref_instr *element = nir_build_deref_array(&b, nir_build_deref_var(&b, pc), lane);
      nir_def *addr = nir_vec2(&b, nir_imul_imm(&b, lane, 4), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, nir_load_deref(&b, element), addr,
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      nir_validate_shader(b.shader, "after indexed push constant lowering");
      test_check(data.common.push_consts.used == count,
                 "bounded push loads cover the declared dwords");
      init_compute_pco_data(&data, b.shader);
      data.cs.workgroup_size[0] = count;
      data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
      data.common.push_consts.range = (pco_range){ .start = 4, .count = count };
      data.common.shareds = 4 + count;
      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
      test_check(shader != NULL, "translate indexed push constants");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "encode indexed push constants");
      ralloc_free(b.shader);
   }
}

static void test_indexed_inline_ubo(pco_ctx *ctx, unsigned chans)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "indexed_inline_ubo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 2;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   /* Two std140 elements in one inline block, not a UBO array. */
   nir_def *idx = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                            .binding = 1,
                                            .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *desc = nir_load_vulkan_descriptor(&b, 2, 32, idx,
                                              .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *value = nir_load_ubo(&b, chans, 32, desc, nir_imul_imm(&b, lane, 16),
                                 .align_mul = 16, .range = 32);
   nir_def *addr = nir_vec2(&b, nir_imul_imm(&b, lane, 4 * chans), nir_imm_int(&b, 1));
   nir_store_global_2x32(&b, value, addr,
                         .write_mask = BITFIELD_MASK(chans), .align_mul = 4);

   pco_binding_data bindings[2] = {
      [1] = { .is_inline_ubo = true, .inline_ubo_size = 32, .offset = 16, .stride = 1 },
   };
   pco_data data = { 0 };
   pco_descriptor_set_data *set = &data.common.desc_sets[0];
   set->bindings = bindings;
   set->binding_count = ARRAY_SIZE(bindings);
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   nir_validate_shader(b.shader, "after indexed inline UBO lowering");

   data.cs.workgroup_size[0] = 2;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count = 1;
   data.common.vtxins = 1;
   test_check(data.common.uses.indexed_inline_ubo && !set->in_memory,
              "indexed inline UBO stays in shared registers");
   bindings[1].range = (pco_range){ .start = 4, .count = 8 };
   data.common.shareds = 12;
   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
   test_check(shader != NULL, "translate indexed inline UBO");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "encode indexed inline UBO");
   ralloc_free(b.shader);
}

static void test_fsqrt(pco_ctx *volcanic_ctx, pco_ctx *rogue_ctx)
{
   enum { ROGUE, EXACT, ABS_SRC, NEG_SRC, NEG_RESULT, SAT_RESULT };
   for (unsigned mode = ROGUE; mode <= SAT_RESULT; mode++) {
      pco_ctx *ctx = mode == ROGUE ? rogue_ctx : volcanic_ctx;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "fsqrt");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 1;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *addr = nir_imm_ivec2(&b, 0x10000, 0);
      nir_def *x = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      if (mode == ABS_SRC)
         x = nir_fabs(&b, x);
      if (mode == NEG_SRC)
         x = nir_fneg(&b, x);
      if (mode == EXACT)
         b.fp_math_ctrl = nir_fp_exact;
      nir_def *y = nir_fsqrt(&b, x);
      if (mode == NEG_RESULT)
         y = nir_fneg(&b, y);
      if (mode == SAT_RESULT)
         y = nir_fsat(&b, y);
      nir_intrinsic_instr *store =
         nir_store_global_2x32(&b, y, addr, .write_mask = 1, .align_mul = 4);

      if (mode == ROGUE) {
         nir_opt_algebraic(b.shader);
         nir_alu_instr *rcp = nir_def_as_alu(store->src[0].ssa);
         assert(rcp->op == nir_op_frcp);
         assert(nir_def_as_alu(rcp->src[0].src.ssa)->op == nir_op_frsq);
         ralloc_free(b.shader);
         continue;
      }

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *w = pco_shader_binary_data(shader);
      unsigned dw = pco_shader_binary_size(shader) / sizeof(*w);
      unsigned roots = 0;
      bool neg = false, sat = false;
      for (unsigned off = 0; off < dw;) {
         unsigned len = pco_volcanic_packet_len(w + off, dw - off);
         assert(len && len <= dw - off);
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off]);
         if (fam == PCO_VOLCANIC_FAM_AF32) {
            struct pco_volcanic_af32 a;
            assert(pco_volcanic_decode_af32(w + off, len, &a, NULL));
            assert(a.op == PCO_VOLCANIC_AF32_FSQRT);
            assert(w[off] & BITFIELD_BIT(25)); /* AF32 op 2: raw selector 4. */
            assert(!a.src_f16 && a.dst_fmt == PCO_VOLCANIC_AF32_DST_F32);
            assert(a.sf == PCO_VOLCANIC_SF_1 && a.fence_set == 1);
            assert(a.src_abs == (mode == ABS_SRC));
            assert(a.src_neg == (mode == NEG_SRC));
            roots++;
         } else if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop f;
            assert(pco_volcanic_decode_fop(w + off, len, &f, NULL));
            sat |= f.sat;
         } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            struct pco_volcanic_bit bit;
            assert(pco_volcanic_decode_bit(w + off, len, &bit, NULL));
            /* Standalone fneg XORs the sign bit (SC14). */
            neg |= bit.lut == 0x6666 && bit.src1.bank == PCO_VOLCANIC_BANK_SC &&
                   bit.src1.index == 14;
         }
         off += len;
      }
      assert(roots == 1);
      assert(neg == (mode == NEG_RESULT));
      assert(sat == (mode == SAT_RESULT));
      ralloc_free(b.shader);
   }
}

static void test_target_metadata(const struct pvr_device_info *rogue_info,
                                 const struct pvr_device_info *volcanic_info,
                                 const struct pvr_device_runtime_info *rt_info)
{
   struct pco_target_info rogue_target = { 0 };
   struct pco_target_info volcanic_target = { 0 };

   pco_get_target_info(rogue_info, &rogue_target);
   pco_get_target_info(volcanic_info, &volcanic_target);

   /* Rogue BXS-4-64 baseline. */
   assert(rogue_target.arch == PVR_DEVICE_ARCH_ROGUE);
   assert(rogue_target.subgroup_size == 32U);
   assert(rogue_target.ballot_bit_size == 32U);
   assert(rogue_target.ballot_components == 1U);
   assert(rogue_target.max_instances_per_task == 32U);
   assert(rogue_target.max_compute_workgroup_invocations == 512U);
   assert(rogue_target.max_compute_workgroup_subgroups == 16U);
   assert(rogue_target.tile_size_x == 16U && rogue_target.tile_size_y == 16U);
   assert(rogue_target.mmu_version == 3U);
   assert(!rogue_target.uses_volcanic_usc_isa);
   assert(rogue_target.binary_encoding_supported);
   assert(pco_arch_supports_binary_encoding(rogue_info));

   /* Volcanic DXT-48-1536 delta. */
   assert(volcanic_target.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(volcanic_target.subgroup_size == 128U);
   assert(volcanic_target.ballot_bit_size == 128U);
   assert(volcanic_target.ballot_components == 4U);
   assert(volcanic_target.max_instances_per_task == 128U);
   assert(volcanic_target.max_compute_workgroup_invocations == 1024U);
   assert(volcanic_target.max_compute_workgroup_subgroups == 8U);
   assert(volcanic_target.usc_slots == 64U);
   assert(volcanic_target.unified_store_depth == 256U);
   assert(volcanic_target.num_spus == 2U);
   assert(volcanic_target.num_clusters == 6U);
   assert(volcanic_target.tile_size_x == 32U && volcanic_target.tile_size_y == 32U);
   assert(volcanic_target.mmu_version == 4U);
   assert(volcanic_target.fbcdc_algorithm == 5U);
   assert(volcanic_target.fbcdc_architecture == 6U);
   assert(volcanic_target.uses_volcanic_usc_isa);
   assert(volcanic_target.binary_encoding_supported);
   assert(pco_arch_supports_binary_encoding(volcanic_info));
   assert(volcanic_target.supports_bda_40bit_global);
   assert(volcanic_target.has_brn65104);
   assert(volcanic_target.has_brn69700);
   assert(volcanic_target.has_brn74812);
   assert(volcanic_target.has_brn77899);

   /* Multi-BVNC Volcanic check (synthetic CXTP-48-1536 profile with no DXT BRNs). */
   struct pvr_device_info cxtp_info = *volcanic_info;
   cxtp_info.ident.public_name = "CXTP-48-1536";
   cxtp_info.ident.b = 72U;
   cxtp_info.ident.v = 0U;
   cxtp_info.quirks = (struct pvr_device_quirks){ 0 };

   struct pco_target_info cxtp_target = { 0 };
   pco_get_target_info(&cxtp_info, &cxtp_target);
   assert(cxtp_target.arch == PVR_DEVICE_ARCH_VOLCANIC);
   assert(cxtp_target.subgroup_size == 128U);
   assert(cxtp_target.ballot_bit_size == 128U);
   assert(cxtp_target.ballot_components == 4U);
   assert(cxtp_target.max_compute_workgroup_invocations == 1024U);
   assert(cxtp_target.max_compute_workgroup_subgroups == 8U);
   assert(cxtp_target.uses_volcanic_usc_isa);
   assert(cxtp_target.binary_encoding_supported);
   assert(cxtp_target.supports_bda_40bit_global);
   assert(!cxtp_target.has_brn65104 && !cxtp_target.has_brn69700 &&
          !cxtp_target.has_brn74812 && !cxtp_target.has_brn77899);

   /* Context accessors. */
   pco_ctx *rogue_ctx = pco_ctx_create(rogue_info, rt_info, NULL);
   pco_ctx *volcanic_ctx = pco_ctx_create(volcanic_info, rt_info, NULL);
   pco_ctx *cxtp_ctx = pco_ctx_create(&cxtp_info, rt_info, NULL);
   assert(rogue_ctx && volcanic_ctx && cxtp_ctx);
   assert(pco_ctx_subgroup_size(rogue_ctx) == 32U);
   assert(pco_ctx_subgroup_size(volcanic_ctx) == 128U);
   assert(pco_ctx_subgroup_size(cxtp_ctx) == 128U);
   assert(pco_ctx_nir_options(volcanic_ctx)->max_samples == 4U);
   assert(pco_ctx_spirv_options(volcanic_ctx)->phys_ssbo_addr_format ==
          nir_address_format_2x32bit_global);
   ralloc_free(cxtp_ctx);
   /* Unbound or missing-var VS vertex attributes must not dereference NULL
    * in pco_nir_pvi / lower_pvi:
    *   - PIPE_FORMAT_NONE drops unused shader-in var and lowers load_input to (0,0,0,1).
    *   - Bound format with already-removed shader-in var creates canonical slot var and encodes.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "pvi_unbound_and_missing_var");
      b.shader->info.internal = false;

      nir_variable *in_pos =
         nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in_pos");
      in_pos->data.location = VERT_ATTRIB_GENERIC0;
      nir_variable *in_unbound =
         nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in_unbound");
      in_unbound->data.location = VERT_ATTRIB_GENERIC1;
      nir_variable *out_pos =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;

      nir_def *pos = nir_load_var(&b, in_pos);
      nir_def *unbound = nir_load_var(&b, in_unbound);
      nir_store_var(&b, out_pos, nir_fadd(&b, pos, unbound), 0xf);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      /* Intentionally leave VERT_ATTRIB_GENERIC1 as PIPE_FORMAT_NONE. */
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(nir_find_variable_with_location(b.shader, nir_var_shader_in,
                                                 VERT_ATTRIB_GENERIC1) == NULL,
                 "pco_nir_pvi drops unbound shader_in var");
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.vs.attribs[VERT_ATTRIB_GENERIC0] = (pco_range){ .start = 0U, .count = 4U };
      data.common.vtxins = 4U;
      data.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
      data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){ .start = 4U, .count = 1U };
      data.vs.vtxouts = 5U;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "pvi_unbound trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "pvi_unbound encode OK");

      /* Case B: bound format when nir_var_shader_in var was already removed. */
      nir_builder b2 = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "pvi_missing_var");
      b2.shader->info.internal = false;
      nir_variable *out_pos2 =
         nir_variable_create(b2.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos2->data.location = VARYING_SLOT_POS;
      nir_def *loaded = nir_load_input(&b2, 4, 32, nir_imm_int(&b2, 0),
                                       .dest_type = nir_type_float32,
                                       .io_semantics = {
                                          .location = VERT_ATTRIB_GENERIC2,
                                          .num_slots = 1,
                                       });
      nir_store_output(&b2, loaded, nir_imm_int(&b2, 0),
                       .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {
                          .location = VARYING_SLOT_POS,
                          .num_slots = 1,
                       });

      pco_data data2 = { 0 };
      data2.vs.attrib_formats[VERT_ATTRIB_GENERIC2] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      test_check(pco_lower_vertex_inputs(b2.shader, &data2),
                 "pco_lower_vertex_inputs lowers load_input without var");
      test_check(nir_find_variable_with_location(b2.shader, nir_var_shader_in,
                                                 VERT_ATTRIB_GENERIC2) != NULL,
                 "pco_nir_pvi recreates canonical slot var");

      ralloc_free(b2.shader);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   ralloc_free(volcanic_ctx);
   ralloc_free(rogue_ctx);
}

static void validate_volcanic_binary_stream(const uint32_t *words,
                                            unsigned num_dwords,
                                            unsigned *inst_count_out,
                                            bool *saw_dma_ld_out,
                                            bool *saw_dma_st_out,
                                            bool *saw_dma_atom_out,
                                            bool *saw_sr14_out);

static void test_volcanic_128wide_ballot(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_ballot");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 512;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *sg_size = nir_load_subgroup_size(&b);
   nir_def *num_sg = nir_load_num_subgroups(&b);
   nir_def *sg_id = nir_load_subgroup_id(&b);
   nir_def *elected = nir_elect(&b, 1);

   nir_def *pred = nir_ieq_imm(&b, nir_iand_imm(&b, lane, 1), 0);
   nir_def *ballot = nir_ballot(&b, 4, 32, pred);

   nir_def *cnt_red = nir_ballot_bit_count_reduce(&b, ballot);
   nir_def *cnt_inc = nir_ballot_bit_count_inclusive(&b, ballot);
   nir_def *cnt_exc = nir_ballot_bit_count_exclusive(&b, ballot);
   nir_def *lsb = nir_ballot_find_lsb(&b, ballot);
   nir_def *msb = nir_ballot_find_msb(&b, ballot);
   nir_def *bit_extract = nir_ballot_bitfield_extract(&b, ballot, lane);
   nir_def *inv_ballot = nir_inverse_ballot(&b, ballot);

   nir_def *eq_mask = nir_load_subgroup_eq_mask(&b, 4, 32);
   nir_def *ge_mask = nir_load_subgroup_ge_mask(&b, 4, 32);
   nir_def *gt_mask = nir_load_subgroup_gt_mask(&b, 4, 32);
   nir_def *le_mask = nir_load_subgroup_le_mask(&b, 4, 32);
   nir_def *lt_mask = nir_load_subgroup_lt_mask(&b, 4, 32);

   nir_def *masks_xor =
      nir_ixor(&b,
               nir_ixor(&b, nir_ixor(&b, eq_mask, ge_mask), gt_mask),
               nir_ixor(&b, le_mask, lt_mask));
   nir_def *mask_fold =
      nir_ixor(&b,
               nir_ixor(&b, nir_channel(&b, masks_xor, 0), nir_channel(&b, masks_xor, 1)),
               nir_ixor(&b, nir_channel(&b, masks_xor, 2), nir_channel(&b, masks_xor, 3)));

   nir_def *acc = nir_iadd(&b, sg_size, num_sg);
   acc = nir_iadd(&b, acc, sg_id);
   acc = nir_iadd(&b, acc, nir_b2i32(&b, elected));
   acc = nir_iadd(&b, acc, cnt_red);
   acc = nir_iadd(&b, acc, cnt_inc);
   acc = nir_iadd(&b, acc, cnt_exc);
   acc = nir_iadd(&b, acc, lsb);
   acc = nir_iadd(&b, acc, msb);
   acc = nir_iadd(&b, acc, nir_b2i32(&b, bit_extract));
   acc = nir_iadd(&b, acc, nir_b2i32(&b, inv_ballot));
   acc = nir_ixor(&b, acc, mask_fold);

   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x1000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, acc, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "volcanic_128wide_ballot preprocess");

   /* Every high-level ballot/mask/subgroup-query intrinsic must be lowered. */
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_relaxed));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_reduce));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_inclusive));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bit_count_exclusive));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_find_lsb));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_find_msb));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_ballot_bitfield_extract));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_inverse_ballot));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_size));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_num_subgroups));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_id));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_invocation));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_eq_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_ge_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_gt_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_le_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_load_subgroup_lt_mask));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_elect));
   assert(!shader_has_atomic_ior(b.shader));

   /* Lower through full PCO IR + RA + Volcanic encode. */
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "volcanic_128wide_ballot lower");

   /* 512 invocations (512 * 4B = 2048B) + 4 subgroup uvec4s (64B) = 2112B. */
   test_check(b.shader->info.shared_size == 2112U, "ballot shared_size == 2112");

   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   init_compute_pco_data(&data, b.shader);
   data.cs.workgroup_size[0] = 512;
   data.cs.workgroup_size[1] = 1;
   data.cs.workgroup_size[2] = 1;

   pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
   test_check(shader != NULL, "volcanic_128wide_ballot trans_nir");
   pco_process_ir(volcanic_ctx, shader);
   pco_encode_ir(volcanic_ctx, shader);

   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "volcanic_128wide_ballot encode OK");
   test_check(pco_shader_binary_size(shader) > 0U,
              "volcanic_128wide_ballot binary_size > 0");
   bool saw_ld = false, saw_st = false, saw_atom = false;
   validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                   pco_shader_binary_size(shader) / sizeof(uint32_t),
                                   NULL, &saw_ld, &saw_st, &saw_atom, NULL);
   test_check(saw_ld && saw_st && !saw_atom,
              "volcanic_128wide_ballot uses MCU-L1 LD/ST without DMA_ATOM");

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_signed_dot8(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_signed_dot8");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   /* Each lane reads two packed words and an accumulator, then writes the
    * result to the fourth word of its own record.
    */
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *base = nir_iadd_imm(&b, nir_ishl_imm(&b, lane, 4), 4096);
   nir_def *addr = nir_vec2(&b, base, nir_imm_int(&b, 0));
   nir_def *args = nir_load_global_2x32(&b, 3, 32, addr, .align_mul = 16);
   nir_def *dot = nir_sdot_4x8_iadd(&b, nir_channel(&b, args, 0),
                                    nir_channel(&b, args, 1), nir_channel(&b, args, 2));
   addr = nir_vec2(&b, nir_iadd_imm(&b, base, 12), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, dot, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned dw = pco_shader_binary_size(shader) / sizeof(*words);
   validate_volcanic_binary_stream(words, dw, NULL, NULL, NULL, NULL, NULL);
   unsigned dots = 0;
   for (unsigned off = 0; off < dw;) {
      unsigned len = pco_volcanic_packet_len(words + off, dw - off);
      if (pco_volcanic_classify_w0(words[off]) == PCO_VOLCANIC_FAM_DOT8) {
         unsigned sf_bits = (words[off] >> 7) & 3U;
         assert(len == 3 && (sf_bits == 0 || sf_bits == 3));
         assert((words[off] & BITFIELD_BIT(6)) != 0); /* No secondary write. */
         assert((words[off] & BITFIELD_BIT(25)) != 0); /* Sets W0 or W1. */
         dots++;
      }
      off += len;
   }
   assert(dots == 3);
   ralloc_free(b.shader);
}

static void test_volcanic_128wide_shuffle_rotate(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_shuffle");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *val32 = nir_iadd_imm(&b, lane, 7);
   nir_def *val1 = nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0);

   /* 32-bit shuffle, relative shuffle, rotate, clustered rotate, read_invocation. */
   nir_def *shuf = nir_shuffle(&b, val32, nir_iand_imm(&b, nir_isub_imm(&b, 127, lane), 127));
   nir_def *shuf_xor = nir_shuffle_xor(&b, shuf, nir_imm_int(&b, 64));
   nir_def *shuf_up = nir_shuffle_up(&b, shuf_xor, nir_imm_int(&b, 1));
   nir_def *shuf_dn = nir_shuffle_down(&b, shuf_up, nir_imm_int(&b, 1));
   nir_def *rot = nir_rotate(&b, shuf_dn, nir_imm_int(&b, 3), .cluster_size = 0);
   nir_def *rot_cl = nir_rotate(&b, rot, nir_imm_int(&b, 5), .cluster_size = 64);
   nir_def *read_inv = nir_read_invocation(&b, rot_cl, nir_imm_int(&b, 99));
   nir_def *read_first = nir_read_first_invocation(&b, read_inv);

   /* 1-bit boolean shuffle/rotate/read_invocation (must not trip nir_lower_subgroups
    * assert(ballot_components == 1) on 128-wide Volcanic!).
    */
   nir_def *b_shuf = nir_shuffle(&b, val1, nir_imm_int(&b, 65));
   nir_def *b_xor = nir_shuffle_xor(&b, b_shuf, nir_imm_int(&b, 32));
   nir_def *b_rot = nir_rotate(&b, b_xor, nir_imm_int(&b, 7), .cluster_size = 32);
   nir_def *b_read = nir_read_invocation(&b, b_rot, nir_imm_int(&b, 127));
   nir_def *b_first = nir_read_first_invocation(&b, b_read);

   nir_def *out = nir_iadd(&b, read_first, nir_b2i32(&b, b_first));
   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x2000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, out, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);

   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_xor));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_up));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_shuffle_down));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_rotate));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_read_invocation));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_read_first_invocation));
   /* With Volcanic global_shmem + SLOT-backed SETL/SAVL, 128-wide shuffle/rotate
    * now encodes end-to-end into valid Volcanic USC binary.
    */
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   assert(pco_shader_binary_size(shader) > 0U);
   validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                   pco_shader_binary_size(shader) / sizeof(uint32_t),
                                   NULL, NULL, NULL, NULL, NULL);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_128wide_vote_and_reductions(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_128wide_reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 512;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *fval = nir_u2f32(&b, lane);
   nir_def *bval = nir_ult_imm(&b, lane, 96);

   /* Vote operations (including vote_ieq, vote_feq, quad_vote). */
   nir_def *v_any = nir_vote_any(&b, 1, bval);
   nir_def *v_all = nir_vote_all(&b, 1, bval);
   nir_def *v_ieq = nir_vote_ieq(&b, 1, lane);
   nir_def *v_feq = nir_vote_feq(&b, 1, fval);
   nir_def *q_any = nir_quad_vote_any(&b, 1, bval);
   nir_def *q_all = nir_quad_vote_all(&b, 1, bval);

   /* 32-bit reductions: full 128, clustered 64, clustered 16, inclusive/exclusive scan. */
   nir_def *r_sum128 =
      nir_reduce(&b, lane, .reduction_op = nir_op_iadd, .cluster_size = 128);
   nir_def *r_fadd64 =
      nir_reduce(&b, fval, .reduction_op = nir_op_fadd, .cluster_size = 64);
   nir_def *r_umax16 =
      nir_reduce(&b, lane, .reduction_op = nir_op_umax, .cluster_size = 16);
   nir_def *s_inc = nir_inclusive_scan(&b, lane, .reduction_op = nir_op_iadd);
   nir_def *s_exc = nir_exclusive_scan(&b, lane, .reduction_op = nir_op_imul);

   /* 1-bit boolean reductions/scans (handled directly in pco_nir_lower_subgroups on 128-wide). */
   nir_def *br_and128 =
      nir_reduce(&b, bval, .reduction_op = nir_op_iand, .cluster_size = 128);
   nir_def *br_or64 =
      nir_reduce(&b, bval, .reduction_op = nir_op_ior, .cluster_size = 64);
   nir_def *br_xor32 =
      nir_reduce(&b, bval, .reduction_op = nir_op_ixor, .cluster_size = 32);
   nir_def *bs_inc = nir_inclusive_scan(&b, bval, .reduction_op = nir_op_ior);
   nir_def *bs_exc = nir_exclusive_scan(&b, bval, .reduction_op = nir_op_iand);

   nir_def *votes =
      nir_ior(&b,
              nir_ior(&b, nir_iand(&b, v_any, v_all), nir_iand(&b, v_ieq, v_feq)),
              nir_ior(&b, q_any, q_all));
   nir_def *bool_reds =
      nir_ixor(&b,
               nir_ior(&b, br_and128, br_or64),
               nir_ixor(&b, br_xor32, nir_iand(&b, bs_inc, bs_exc)));

   nir_def *out = nir_iadd(&b, r_sum128, nir_f2u32(&b, r_fadd64));
   out = nir_iadd(&b, out, r_umax16);
   out = nir_iadd(&b, out, s_inc);
   out = nir_iadd(&b, out, s_exc);
   out = nir_iadd(&b, out, nir_b2i32(&b, votes));
   out = nir_iadd(&b, out, nir_b2i32(&b, bool_reds));

   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x3000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, out, addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);

   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_reduce));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_inclusive_scan));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_exclusive_scan));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_vote_ieq));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_vote_feq));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_quad_vote_any));
   assert(!shader_has_intrinsic(b.shader, nir_intrinsic_quad_vote_all));
   /* With Volcanic global_shmem + SLOT-backed SETL/SAVL + BIT_LUT16,
    * 128-wide votes and reductions now encode end-to-end into valid Volcanic binary.
    */
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   assert(pco_shader_binary_size(shader) > 0U);
   validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                   pco_shader_binary_size(shader) / sizeof(uint32_t),
                                   NULL, NULL, NULL, NULL, NULL);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_barriers(pco_ctx *volcanic_ctx, pco_ctx *rogue_ctx)
{
   /* Case 1: Volcanic 128-wide, wg_size=128 -> single slot, only the memory barrier survives. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx),
                                             true);
      assert(!progress);
      assert(!data.common.uses.usclib);
      assert(!data.common.uses.barriers);
      assert(b.shader->info.shared_size == 0U);
      assert(shader_find_usclib_barrier_slots(b.shader) == 0U);
      assert(shader_has_intrinsic(b.shader, nir_intrinsic_barrier));
      ralloc_free(b.shader);
   }

   /* Case 2: Volcanic 128-wide, wg_size=512 -> native CTRL.WGBARRIER (no usclib). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_512");
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx),
                                             true);
      assert(progress);
      assert(data.common.uses.barriers);
      assert(!data.common.uses.usclib);
      assert(b.shader->info.shared_size == 0U);
      assert(shader_has_intrinsic(b.shader, nir_intrinsic_mutex_pco));
      ralloc_free(b.shader);
   }

   /* Case 3: Volcanic 128-wide, wg_size=256 -> native CTRL.WGBARRIER (no usclib). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "barrier_volcanic_256");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(volcanic_ctx),
                                             true);
      assert(progress);
      assert(data.common.uses.barriers);
      assert(!data.common.uses.usclib);
      assert(b.shader->info.shared_size == 0U);
      assert(shader_has_intrinsic(b.shader, nir_intrinsic_mutex_pco));
      ralloc_free(b.shader);
   }

   /* Case 4: Rogue 32-wide, wg_size=128 -> 4 hardware slots. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(rogue_ctx),
                                                     "barrier_rogue_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      pco_data data = { 0 };
      bool progress = pco_nir_lower_barriers(b.shader, &data,
                                             pco_ctx_subgroup_size(rogue_ctx),
                                             false);
      assert(progress);
      assert(data.common.uses.usclib);
      assert(shader_find_usclib_barrier_slots(b.shader) == 4U);
      ralloc_free(b.shader);
   }
}

/* Vulkan memory model availability/visibility must reach the accesses as
 * ACCESS_COHERENT before the barriers are lowered. Volcanic then keeps the
 * barriers, as the accesses they order are coherent.
 */
static void test_memory_model_access(pco_ctx *ctx, unsigned wg_size, bool vis_avail)
{
   const nir_variable_mode modes = nir_var_mem_global | nir_var_mem_ssbo;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "memory_model_%u_%u",
      wg_size, vis_avail);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_deref_instr *deref[2];
   for (unsigned i = 0; i < ARRAY_SIZE(deref); ++i) {
      deref[i] = nir_build_deref_cast(
         &b, nir_imm_ivec2(&b, 0x1000 * (i + 1), 1), nir_var_mem_global,
         glsl_uint_type(), 4);
      deref[i]->cast.align_mul = 4;
   }
   nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQUIRE |
                                   (vis_avail ? NIR_MEMORY_MAKE_VISIBLE : 0),
               .memory_modes = modes);
   nir_store_deref(&b, deref[1], nir_load_deref(&b, deref[0]), 1);
   nir_barrier(&b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_RELEASE |
                                   (vis_avail ? NIR_MEMORY_MAKE_AVAILABLE : 0),
               .memory_modes = modes);

   pco_data data = { 0 };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   nir_validate_shader(b.shader, "after pco_lower_nir");

   const bool volcanic = ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   unsigned loads = 0, stores = 0, barriers = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier)
            barriers++;
         if (intr->intrinsic == nir_intrinsic_load_global_2x32)
            loads++;
         else if (intr->intrinsic == nir_intrinsic_store_global_2x32)
            stores++;
         else
            continue;
         test_check(!!(nir_intrinsic_access(intr) & ACCESS_COHERENT) == vis_avail,
                    "memory model access coherent iff visible/available");
      }
   }
   test_check(loads == 1 && stores == 1, "memory model load and store kept");
   test_check(barriers == (volcanic && vis_avail ? 2 : 0),
              "memory model barriers lowered unless they order coherent accesses");
   ralloc_free(b.shader);
}

static void test_volcanic_shared_io_to_global(pco_ctx *volcanic_ctx,
                                              pco_ctx *rogue_ctx)
{
   /* Volcanic wg_size=128 fits in a single slot -> uses load_slot_num_pco. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "shmem_volcanic_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      test_check(pco_nir_lower_shared_io_to_global(b.shader,
                                                   NULL,
                                                   64U,
                                                   pco_ctx_subgroup_size(volcanic_ctx),
                                                   false),
                 "shmem_volcanic_128 lowers to global");
      test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                 "shmem_volcanic_128 uses load_slot_num_pco");
      ralloc_free(b.shader);
   }

   /* Rogue wg_size=128 spans 4 slots -> per-cluster only (no load_slot_num_pco). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(rogue_ctx),
                                                     "shmem_rogue_128");
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      test_check(pco_nir_lower_shared_io_to_global(b.shader,
                                                   NULL,
                                                   14U,
                                                   pco_ctx_subgroup_size(rogue_ctx),
                                                   false),
                 "shmem_rogue_128 lowers to global");
      test_check(!shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                 "shmem_rogue_128 avoids load_slot_num_pco");
      ralloc_free(b.shader);
   }

   /* Volcanic wg_size=256 spans 2 slots -> per-cluster only when multislot_wg_id is false. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "shmem_volcanic_256");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 64;
      nir_store_shared(&b, nir_imm_int(&b, 42), nir_imm_int(&b, 0),
                       .write_mask = 1, .align_mul = 4);

      test_check(pco_nir_lower_shared_io_to_global(b.shader,
                                                   NULL,
                                                   64U,
                                                   pco_ctx_subgroup_size(volcanic_ctx),
                                                   false),
                 "shmem_volcanic_256 lowers to global");
      test_check(!shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                 "shmem_volcanic_256 avoids load_slot_num_pco");
      ralloc_free(b.shader);
   }
}

static nir_def *volcanic_test_half(nir_builder *b, nir_def *value, unsigned term)
{
   nir_def *word = nir_channel(b, value, (term / 2) % 2);
   if (!(term & 1))
      word = nir_ushr_imm(b, word, 16);
   return nir_f2f32(b, nir_u2u16(b, word));
}

static void test_volcanic_shared_lane_loop(pco_ctx *ctx)
{
   static const struct {
      unsigned limit, step;
      bool batch;
   } cases[] = {
      { 1024, 64, true },
      { 768, 64, true },
      { 1023, 64, false }, /* Last lane has one fewer iteration. */
      { 960, 64, false },  /* No partial batch. */
      { 1024, 32, false }, /* Initial index can exceed the stride. */
      { 512, 64, false },  /* Leave short loops alone. */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "shared_lane_loop");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      nir_variable *tile = nir_variable_create(b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 1024, 0), "tile");
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_store_var(&b, iv, nir_load_local_invocation_index(&b), 1);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *k = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge_imm(&b, k, cases[i].limit));
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, tile), k),
                      nir_imul_imm(&b, k, 31), 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, k, cases[i].step), 1);
      nir_pop_loop(&b, loop);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      nir_validate_shader(b.shader, "after shared lane loop batching");
      unsigned stores = 0, batches = 0;
      nir_foreach_block (block, b.impl) {
         loop = nir_block_get_following_loop(block);
         if (loop && loop->control == nir_loop_control_dont_unroll)
            batches++;
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_store_deref)
               stores++;
         }
      }
      assert(batches == cases[i].batch);
      assert(!cases[i].batch || stores == 4);
      ralloc_free(b.shader);
   }
}

static void test_volcanic_halfword_ssbo_burst(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                   pco_ctx_nir_options(ctx),
                                                   "volcanic_halfword_ssbo_burst");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 3, 32, nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                           .desc_set = 0, .binding = 0,
                                           .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
      .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_deref_instr *array = nir_build_deref_cast(&b, desc, nir_var_mem_ssbo,
                                                glsl_float16_t_type(), 2);
   nir_def *index = nir_load_local_invocation_index(&b);
   nir_def *sum = nir_imm_float(&b, 0);
   for (unsigned i = 0; i < 4; i++) {
      nir_def *half = nir_load_deref(&b,
         nir_build_deref_ptr_as_array(&b, array, nir_iadd_imm(&b, index, i)));
      sum = nir_fadd(&b, sum, nir_f2f32(&b, half));
   }
   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, index, 2), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, sum, out, .write_mask = 1, .align_mul = 4);

   pco_binding_data binding = { .range = { .count = 4, .stride = 4 } };
   pco_data data = { 0 };
   data.common.desc_sets[0].binding_count = 1;
   data.common.desc_sets[0].bindings = &binding;
   data.common.desc_sets[0].range.count = 4;
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   nir_validate_shader(b.shader, "after lowering halfword loads");

   unsigned loads = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_ssbo)
            continue;
         assert(load->def.bit_size == 32 && load->def.num_components == 2);
         assert(nir_intrinsic_align(load) == 2);
         loads++;
      }
   }
   assert(loads == 1);
   ralloc_free(b.shader);
}

static pco_builder volcanic_test_entrypoint(pco_shader *shader)
{
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   return pco_builder_create(func, pco_cursor_after_block(block));
}

static pco_builder volcanic_schedule_test_builder(pco_ctx *ctx, const char *name)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx), "%s", name);
   nir.shader->info.shared_size = 64;
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   shader->data.cs.global_shmem = true;
   shader->data.cs.shmem = (pco_range){ .start = 8, .count = 2 };
   shader->data.cs.workgroup_size[0] = 128;
   shader->data.cs.workgroup_size[1] = shader->data.cs.workgroup_size[2] = 1;
   shader->data.volcanic.dma_batch_width = 3;
   return volcanic_test_entrypoint(shader);
}

static void test_volcanic_dma_offset_lifetime(pco_ctx *ctx, const unsigned *widths, unsigned count)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "volcanic_dma_offset_lifetime");
   pco_shader *shader = b.func->parent_shader;
   if (count == 4) {
      shader->data.volcanic.batch_short_reads = true;
      shader->data.volcanic.dma_batch_width = 4;
   }
   shader->data.volcanic.matvec_dual_batch = count == 6;
   pco_ref base = pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2);
   pco_ref output = pco_ref_hwreg_vec(16, PCO_REG_CLASS_SHARED, 2);
   pco_ref lane = pco_ref_hwreg(0, PCO_REG_CLASS_VTXIN);
   pco_ref drc = pco_ref_drc(PCO_DRC_0);
   pco_ref offsets[6], dests[6];
   assert(count && count <= ARRAY_SIZE(offsets));
   for (unsigned i = 0; i < count; i++) {
      offsets[i] = pco_ref_new_ssa32(b.func);
      dests[i] = pco_ref_chans(pco_ref_new_ssa32(b.func), widths[i]);
      pco_iadd32(&b, offsets[i], lane, pco_ref_imm32(i * 16), pco_ref_null());
   }
   for (unsigned i = 0; i < count; i++)
      pco_ld_buffer(&b, dests[i], drc, pco_ref_imm8(widths[i]), base, offsets[i]);
   for (unsigned i = 0; i < count; i++)
      pco_st32_buffer(&b, dests[i], drc, pco_ref_imm8(widths[i]), output, offsets[count - 1]);

   assert(pco_schedule(shader));
   pco_pre_ra_legalize(shader);
   pco_ra(shader);
   pco_post_ra_legalize(shader);
   pco_end(shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   assert(shader->data.volcanic.dma_loads == count);
   assert(shader->data.volcanic.dma_load_waits == 1);
   if (count == 6)
      assert(shader->data.common.temps <= 44 && !shader->data.common.spilled_temps);
   ralloc_free(shader->nir);
}

static void test_floor_sources(pco_ctx *ctx)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "floor_sources");
   pco_shader *shader = b.func->parent_shader;
   shader->data.common.temps = 4;
   pco_ref src[3];
   for (unsigned i = 0; i < ARRAY_SIZE(src); ++i)
      src[i] = pco_ref_flr(pco_ref_hwreg(i, PCO_REG_CLASS_TEMP));
   pco_ref dst = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   pco_fmul(&b, dst, src[0], src[1]);
   pco_fadd(&b, dst, src[0], src[1]);
   pco_fmad(&b, dst, src[0], src[1], src[2]);
   pco_end(shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

   struct pco_volcanic_reg staged[3];
   unsigned mask = 0, ops = 0;
   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   for (unsigned pos = 0, len; pos < count; pos += len) {
      len = pco_volcanic_packet_len(words + pos, count - pos);
      assert(len && pos + len <= count);
      struct pco_volcanic_fop f;
      if (!pco_volcanic_decode_fop(words + pos, len, &f, NULL))
         continue;
      if (f.op == PCO_VOLCANIC_FOP_FMOV && f.src2_flr) {
         assert(f.src2.bank == PCO_VOLCANIC_BANK_TEMP && f.src2.index < 3);
         staged[f.src2.index] = f.dst0;
         mask |= BITFIELD_BIT(f.src2.index);
      } else {
         assert(!f.src0_flr && !f.src2_flr);
         assert(mask == (f.op == PCO_VOLCANIC_FOP_FMAD ? 7u : 3u));
         struct pco_volcanic_reg operands[] = {
            f.src0, f.op == PCO_VOLCANIC_FOP_FADD ? f.src2 : f.src1, f.src2,
         };
         u_foreach_bit (i, mask) {
            assert(operands[i].bank == staged[i].bank && operands[i].index == staged[i].index);
            for (unsigned j = 0; j < i; ++j)
               assert(staged[j].bank != staged[i].bank || staged[j].index != staged[i].index);
         }
         mask = 0;
         ops++;
      }
   }
   assert(!mask && ops == 3);
   ralloc_free(shader->nir);
}

static void test_vertex_dma_address(pco_ctx *ctx)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
      pco_ctx_nir_options(ctx), "vertex_dma_address");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   pco_builder b = volcanic_test_entrypoint(shader);
   shader->data.common.temps = 8;
   pco_ref lo = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref hi = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   pco_ref payload = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
   pco_ref offset = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   pco_ref carry = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);
   pco_uadd_carry(&b, lo, carry, pco_ref_hwreg(0, PCO_REG_CLASS_SHARED), offset);
   pco_iadd32(&b, hi, pco_ref_hwreg(1, PCO_REG_CLASS_SHARED), carry, pco_ref_null());
   pco_ref address = pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 2);
   pco_ref drc = pco_ref_drc(PCO_DRC_0);
   pco_st32(&b, payload, drc, pco_ref_imm8(1), address, pco_ref_null(),
            .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);
   pco_ld(&b, payload, drc, pco_ref_imm8(1), address,
          .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_BYPASS);
   pco_end(shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   bool low_add = false, compare = false, carry_one = false, high_add = false;
   bool store = false, idf = false, drain = false, load = false;
   for (unsigned pos = 0, len; pos < count; pos += len) {
      len = pco_volcanic_packet_len(words + pos, count - pos);
      assert(len && pos + len <= count);
      struct pco_volcanic_int alu;
      struct pco_volcanic_dma dma;
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_int(words + pos, len, &alu, NULL)) {
         if (alu.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
             alu.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
            low_add |= alu.dst0.index == 0 && alu.src0.index == 3 &&
                       alu.src0.bank == PCO_VOLCANIC_BANK_TEMP;
            carry_one |= compare && alu.dst0.index == 4 && alu.cc == PCO_VOLCANIC_CC_P0 &&
                         alu.src1.bank == PCO_VOLCANIC_BANK_SC && alu.src1.index == 33;
            high_add |= carry_one && alu.dst0.index == 1 &&
                        alu.src0.bank == PCO_VOLCANIC_BANK_TEMP && alu.src0.index == 4;
         }
         compare |= low_add && alu.op == PCO_VOLCANIC_INT_TEST_LT && alu.pred_out_en &&
                    alu.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 &&
                    alu.src0.bank == PCO_VOLCANIC_BANK_TEMP && alu.src0.index == 0 &&
                    alu.src1.bank == PCO_VOLCANIC_BANK_SH && alu.src1.index == 0;
      } else if (pco_volcanic_decode_dma(words + pos, len, &dma, NULL)) {
         assert(dma.addr_base.bank == PCO_VOLCANIC_BANK_TEMP && dma.addr_base.index == 0);
         assert(dma.cache_bypass && dma.cache_coherent);
         if (dma.op == PCO_VOLCANIC_DMA_ST)
            store = high_add && (dma.sf == 4 || dma.sf == 5) &&
                    dma.data.bank == PCO_VOLCANIC_BANK_TEMP && dma.data.index == 2;
         else if (dma.op == PCO_VOLCANIC_DMA_IDF)
            idf = store && dma.sf == 1 && dma.fence_set == 1;
         else if (dma.op == PCO_VOLCANIC_DMA_LD)
            load = drain;
      } else if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL)) {
         drain |= idf && ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_wait & 1);
      }
   }
   assert(low_add && compare && carry_one && high_add && store && idf && drain && load);
   ralloc_free(nir.shader);
}

static void test_imadd64_dma_address(pco_ctx *ctx, bool flat_id, uint32_t scratch_stride)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "imadd64_dma_address");
   pco_shader *shader = b.func->parent_shader;
   shader->data.common.temps = 8;
   const pco_ref lo = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   const pco_ref hi = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   /* Unconstrained SH operands may both hold 0x10000 (product 1 << 32).
    * Scratch shaders receive the block size in SH[base + 2].
    */
   pco_ref a = flat_id
      ? pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC)
      : pco_ref_hwreg(6, PCO_REG_CLASS_SHARED);
   pco_ref factor = flat_id ? pco_4 : pco_ref_hwreg(7, PCO_REG_CLASS_SHARED);
   if (scratch_stride) {
      shader->data.common.scratch = scratch_stride;
      shader->data.common.scratch_info = (pco_range){ .start = 12, .count = 3 };
      factor = pco_ref_hwreg(14, PCO_REG_CLASS_SHARED);
   }
   const bool bounded = flat_id && scratch_stride <= UINT16_MAX;
   pco_imadd64(&b, lo, hi, factor, a, pco_ref_hwreg(12, PCO_REG_CLASS_SHARED),
               pco_ref_hwreg(13, PCO_REG_CLASS_SHARED), pco_ref_null());
   pco_ld(&b, pco_ref_hwreg(4, PCO_REG_CLASS_TEMP), pco_ref_drc(PCO_DRC_0),
          pco_ref_imm8(1), pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 2));
   pco_end(shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned loads = 0;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && i + len <= count);
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) && dma.op == PCO_VOLCANIC_DMA_LD) {
         loads++;
         if (bounded) {
            assert(dma.addr_base.bank == PCO_VOLCANIC_BANK_SH && dma.addr_base.index == 12);
            assert(dma.addr_off.bank == PCO_VOLCANIC_BANK_TEMP);
         } else {
            assert(dma.addr_base.bank == PCO_VOLCANIC_BANK_TEMP);
            assert(dma.addr_off.bank == PCO_VOLCANIC_BANK_NONE);
         }
      }
   }
   assert(loads == 1);
   ralloc_free(shader->nir);
}

static void test_volcanic_pre_dma_wait(pco_ctx *ctx, bool legacy)
{
   assert(setenv("PVR_VOLCANIC_WF_MODE", "tail", 1) == 0);
   assert(setenv("PVR_VOLCANIC_DOT_TREE", legacy ? "0" : "2", 1) == 0);
   pco_builder b = volcanic_schedule_test_builder(ctx, "volcanic_pre_dma_wait");
   pco_shader *shader = b.func->parent_shader;
   pco_ref offset = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref base = pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2);
   pco_ref dst = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
   for (unsigned i = 0; i < 3; i++)
      pco_iadd32(&b, offset, offset, pco_ref_imm32(1), pco_ref_null());
   pco_ld_buffer(&b, dst, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(2), base, offset);
   pco_end(shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned nops = 0, loads = 0;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && i + len <= count);
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
          ctrl.op == PCO_VOLCANIC_CTRL_NOP && ctrl.fence_wait == 1)
         nops++;
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
          dma.op == PCO_VOLCANIC_DMA_LD) {
         assert(dma.sf == 1 && dma.fence_set == 1);
         assert(dma.fence_wait == (legacy ? 0 : 2));
         loads++;
      }
   }
   assert(loads == 1 && nops == (legacy ? 1 : 0));
   ralloc_free(shader->nir);
   assert(unsetenv("PVR_VOLCANIC_DOT_TREE") == 0);
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
}

/* A channel group needs one wait on the comparison and one tail signal.
 * Neither a predicate clobber nor a source modifier may be ignored.
 */
static void test_volcanic_select_group(pco_ctx *ctx, bool interrupted, bool modifier)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "select_group");
   pco_shader *shader = b.func->parent_shader;
   pco_ref cond = pco_ref_new_ssa32(b.func);
   pco_ref a = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref z = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   pco_instr *cmp = pco_bcmp(&b, cond, a, z,
                             .tst_type_main = PCO_TST_TYPE_MAIN_F32,
                             .tst_op_main = PCO_TST_OP_MAIN_LESS);
   for (unsigned i = 0; i < 3; i++) {
      if (interrupted && i == 1)
         pco_bcmp(&b, pco_p0, z, a, .tst_type_main = PCO_TST_TYPE_MAIN_F32,
                  .tst_op_main = PCO_TST_OP_MAIN_LESS);
      pco_ref dst = pco_ref_hwreg(2 + i, PCO_REG_CLASS_TEMP);
      pco_bcsel(&b, dst, cond, modifier && i == 2 ? pco_ref_neg(a) : a, z);
   }

   bool fold = !interrupted && !modifier;
   assert(pco_schedule(shader) == fold);
   assert(pco_ref_is_pred(cmp->dest[0]) == fold);
   if (fold) {
      shader->data.common.temps = 5;
      pco_end(shader);
      pco_encode_ir(ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      unsigned selects = 0;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         assert(len && len <= count - i);
         struct pco_volcanic_fop f;
         if (!pco_volcanic_decode_fop(words + i, len, &f, NULL) ||
             f.op != PCO_VOLCANIC_FOP_FMOVC_PRED)
            continue;
         assert(f.src0.index == 1 && f.src2.index == 0);
         assert((f.fence_wait != 0) == (selects == 0));
         assert((f.sf != PCO_VOLCANIC_SF_NONE) == (selects == 2));
         selects++;
      }
      assert(selects == 3);
   }
   ralloc_free(shader->nir);
}

/* Loads a constant twice, with gap instructions in between. */
static void test_volcanic_reuse_consts(pco_ctx *ctx, unsigned gap,
                                       uint32_t second, bool reused)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "volcanic_reuse_consts");
   pco_shader *shader = b.func->parent_shader;
   pco_ref in = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref c0 = pco_ref_new_ssa32(b.func);
   pco_ref c1 = pco_ref_new_ssa32(b.func);

   pco_movi32(&b, c0, pco_ref_imm32(0x3f000000));
   for (unsigned i = 0; i < gap; i++)
      pco_fmul(&b, pco_ref_hwreg(1 + i, PCO_REG_CLASS_TEMP), in, c0);
   pco_movi32(&b, c1, pco_ref_imm32(second));
   pco_instr *use = pco_fmul(&b, pco_ref_hwreg(1 + gap, PCO_REG_CLASS_TEMP), in, c1);

   assert(pco_volcanic_opt_reuse_consts(shader) == reused);
   assert(use->src[1].val == (reused ? c0.val : c1.val));
   unsigned loads = 0;
   pco_foreach_instr_in_func (instr, b.func)
      loads += instr->op == PCO_OP_MOVI32;
   assert(loads == (reused ? 1 : 2));
   ralloc_free(shader->nir);
}

static void test_volcanic_fmad_rows(pco_ctx *ctx, bool dependent)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "volcanic_fmad_rows");
   pco_instr *rows[2][4];
   pco_ref common = pco_ref_hwreg(12, PCO_REG_CLASS_SHARED);
   for (unsigned row = 0; row < 2; row++) {
      pco_ref acc = pco_ref_hwreg(14 + row, PCO_REG_CLASS_SHARED);
      for (unsigned term = 0; term < 4; term++) {
         pco_ref dest = pco_ref_new_ssa32(b.func);
         pco_ref weight = pco_ref_hwreg(16 + row * 4 + term, PCO_REG_CLASS_SHARED);
         if (dependent && row == 1 && term == 0)
            weight = pco_ref_neg(rows[0][3]->dest[0]);
         rows[row][term] = pco_fmad(&b, dest, weight, common, acc, .f16_srcs = 1);
         acc = dest;
      }
   }
   pco_shader *shader = b.func->parent_shader;
   assert(pco_schedule(shader) == !dependent);
   for (unsigned term = 0; term < 4; term++) {
      if (dependent)
         assert(pco_next_instr(rows[0][term]) == (term < 3 ? rows[0][term + 1] : rows[1][0]));
      else
         assert(pco_next_instr(rows[0][term]) == rows[1][term]);
      if (!dependent && term < 3)
         assert(pco_next_instr(rows[1][term]) == rows[0][term + 1]);
   }
   ralloc_free(shader->nir);
}

static void test_volcanic_address_iv_schedule(void)
{
   assert(unsetenv("PVR_VOLCANIC_ADDRESS_IVS") == 0);
   assert(!pco_volcanic_address_ivs_enabled());
   assert(setenv("PVR_VOLCANIC_ADDRESS_IVS", "1", 1) == 0);
   assert(pco_volcanic_address_ivs_enabled());
   assert(unsetenv("PVR_VOLCANIC_ADDRESS_IVS") == 0);

   pco_data prior = { .volcanic.dma_load_waits = 12 };
   pco_data trial = prior;
   assert(pco_volcanic_address_ivs_preserve_schedule(&trial, 11, &prior, 11));
   assert(!pco_volcanic_address_ivs_preserve_schedule(&trial, 10, &prior, 11));
   trial.volcanic.dma_load_waits++;
   assert(!pco_volcanic_address_ivs_preserve_schedule(&trial, 12, &prior, 11));
   trial.volcanic.dma_load_waits = 11;
   trial.common.spilled_temps++;
   assert(!pco_volcanic_address_ivs_preserve_schedule(&trial, 12, &prior, 11));
}

static void test_volcanic_dot_tree(pco_ctx *ctx, unsigned width, bool exact)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_dot_tree");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 256;
   nir_def *desc = nir_imm_ivec2(&b, 0, 0);
   nir_def *offset = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 5);
   nir_def *a = nir_load_ssbo(&b, 8, 32, desc, offset, .align_mul = 32);
   nir_def *weights = nir_load_ssbo(&b, 2, 32, desc, offset, .align_mul = 32);
   nir_def *dot = NULL;
   for (unsigned i = 0; i < 8; i++) {
      nir_def *word = nir_channel(&b, weights, i / 4);
      nir_def *q = nir_i2f32(&b, nir_ishr_imm(&b, nir_ishl_imm(&b, word, 8 * (i % 4)), 24));
      b.fp_math_ctrl = exact && i == 2 ? nir_fp_exact : nir_fp_fast_math;
      nir_def *x = nir_channel(&b, a, i);
      dot = i ? nir_ffma(&b, x, q, dot) : nir_fmul(&b, x, q);
   }
   nir_def *result = nir_ffma(&b, dot, nir_channel(&b, a, 0), nir_channel(&b, a, 1));
   nir_store_shared(&b, result, offset, .write_mask = 1, .align_mul = 32);

   assert(pco_nir_volcanic_dot_tree(b.shader, width) == !exact);
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after scheduling dot tree");
   unsigned muls = 0, adds = 0, fmas = 0;
   nir_foreach_block (block, b.impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_op op = nir_instr_as_alu(instr)->op;
         muls += op == nir_op_fmul;
         adds += op == nir_op_fadd;
         fmas += op == nir_op_ffma;
      }
   }
   assert(muls == (exact ? 1 : width));
   assert(adds == (exact ? 0 : width - 1));
   assert(fmas == (exact ? 8 : 9 - width));

   /* The NIR pattern matches SSBO reads. Use flat addresses for the
    * encoding test, which has no Vulkan descriptor set.
    */
   b.cursor = nir_before_instr(nir_def_instr(a));
   nir_def *base = nir_load_shared_base_ptr(&b, 2, 32);
   nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0), nir_channel(&b, base, 1), offset);
   nir_def *data_load = nir_load_global_2x32(&b, 8, 32, addr, .align_mul = 32);
   nir_def *weight_load = nir_load_global_2x32(&b, 2, 32, addr, .align_mul = 32);
   nir_def_replace(a, data_load);
   nir_def_replace(weights, weight_load);

   assert(setenv("PVR_VOLCANIC_S8888_UNPCK", "0", 1) == 0);
   pco_data data = { .cs.global_shmem = true };
   data.volcanic.temp_limit = 30;
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const pco_common_data *compiled = &pco_shader_data(shader)->common;
   assert(compiled->temps <= 30 && !compiled->spilled_temps);
   assert(unsetenv("PVR_VOLCANIC_S8888_UNPCK") == 0);
   ralloc_free(b.shader);
}

static void test_volcanic_dual_batch(pco_ctx *ctx)
{
   assert(unsetenv("PVR_VOLCANIC_MATVEC_DUAL_BATCH") == 0);
   assert(!pco_volcanic_dual_batch_enabled());
   assert(setenv("PVR_VOLCANIC_MATVEC_DUAL_BATCH", "1", 1) == 0);
   assert(pco_volcanic_dual_batch_enabled());
   assert(unsetenv("PVR_VOLCANIC_MATVEC_DUAL_BATCH") == 0);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_dual_batch");
   const unsigned widths[] = { 1, 2, 8 };
   nir_def *desc = nir_imm_ivec2(&b, 0, 0);
   nir_def *base = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 8);
   nir_def *sum = nir_imm_int(&b, 0);
   nir_instr *loads[12];
   for (unsigned i = 0; i < ARRAY_SIZE(loads); i++) {
      nir_def *load = nir_load_ssbo(&b, widths[i % 3], 32, desc,
                                   nir_iadd_imm(&b, base, 32 * i), .align_mul = 4,
                                   .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE);
      loads[i] = nir_def_instr(load);
      sum = nir_iadd(&b, sum, nir_channel(&b, load, 0));
   }
   nir_store_global_2x32(&b, sum, nir_vec2(&b, base, nir_imm_int(&b, 0)),
                         .write_mask = 1, .align_mul = 4);
   assert(pco_nir_volcanic_batch_matvec(b.shader));
   nir_validate_shader(b.shader, "after grouping matvec loads");
   for (unsigned i = 1; i < ARRAY_SIZE(loads); i++) {
      if (i % 6)
         assert(nir_instr_next(loads[i - 1]) == loads[i]);
   }
   ralloc_free(b.shader);
}

static void test_volcanic_packed_stream(pco_ctx *ctx, bool paired)
{
   assert(setenv("PVR_VOLCANIC_WF_MODE", "tail", 1) == 0);
   assert(unsetenv("PVR_VOLCANIC_F16X2_PAIRED") == 0);
   assert(unsetenv("PVR_VOLCANIC_F16X2_MMA") == 0);
   assert(pco_volcanic_paired_mma_enabled());
   if (paired) {
      assert(setenv("PVR_VOLCANIC_F16X2_PAIRED", "1", 1) == 0);
   } else {
      assert(setenv("PVR_VOLCANIC_F16X2_PAIRED", "0", 1) == 0);
      assert(setenv("PVR_VOLCANIC_F16X2_MMA", "1", 1) == 0);
   }
   assert(pco_volcanic_paired_mma_enabled() == paired);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                   pco_ctx_nir_options(ctx),
                                                   "volcanic_packed_stream");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4096;
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *base = nir_ishl_imm(&b, nir_iand_imm(&b, lane, 7), 8);
   nir_def *shared = nir_load_shared_base_ptr(&b, 2, 32);
   nir_def *seed = nir_load_global_2x32(&b, 1, 32,
      nir_vec2(&b, nir_ishl_imm(&b, lane, 2), nir_imm_int(&b, 0)), .align_mul = 4);
   for (unsigned tile = 0; tile < 2; tile++) {
      nir_if *active = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, lane, 1), tile));
      nir_def *acc[4][2];
      for (unsigned row = 0; row < 4; row++)
         for (unsigned col = 0; col < 2; col++)
            acc[row][col] = seed;

      nir_def *words[6][4];
      for (unsigned term = 0; term < 16; term++) {
         if (!(term % 4)) {
            for (unsigned i = 0; i < 6; i++) {
               unsigned displacement = (tile * 6 + i) * 32 + term * 2;
               nir_def *offset = nir_iadd_imm(&b, base, displacement);
               nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, shared, 0),
                                               nir_channel(&b, shared, 1), offset);
               words[i][term / 4] = nir_load_global_2x32(&b, 2, 32, addr, .align_mul = 8);
            }
         }
         for (unsigned row = 0; row < 4; row++) {
            nir_def *a = volcanic_test_half(&b, words[row][term / 4], term);
            for (unsigned col = 0; col < 2; col++) {
               nir_def *c = volcanic_test_half(&b, words[4 + col][term / 4], term);
               acc[row][col] = nir_ffma(&b, a, c, acc[row][col]);
            }
         }
      }
      nir_def *values[8];
      for (unsigned row = 0; row < 4; row++)
         for (unsigned col = 0; col < 2; col++)
            values[row * 2 + col] = acc[row][col];
      nir_def *addr = nir_iadd_imm(&b, nir_ishl_imm(&b, lane, 6), tile * 32);
      nir_store_global_2x32(&b, nir_vec(&b, values, 8), nir_vec2(&b, addr, nir_imm_int(&b, 0)),
                            .write_mask = 0xff, .align_mul = 32);
      nir_pop_if(&b, active);
   }

   pco_data data = { .cs.global_shmem = true };
   data.volcanic.stream_shared_loads = true;
   data.volcanic.stream_packed_mma = true;
   data.volcanic.stream_row_pairs = paired;
   data.volcanic.shared_load_pairs = 6;
   data.volcanic.shared_load_words = 8;
   data.volcanic.dma_batch_width = 1;
   data.volcanic.temp_limit = 58;
   data.volcanic.remat_pooled_constants = true;
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const pco_data *compiled = pco_shader_data(shader);
   assert(compiled->volcanic.uses_packed_mma && compiled->volcanic.shared_loads_coalesced);
   assert(compiled->volcanic.stream_shared_loads);
   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned wide = 0, packed = 0, unfenced = 0;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && i + len <= count);
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
          dma.op == PCO_VOLCANIC_DMA_LD && dma.burst_bytes.index == 32)
         wide++;
      struct pco_volcanic_fop fop;
      if (pco_volcanic_decode_fop(words + i, len, &fop, NULL) &&
          fop.op == PCO_VOLCANIC_FOP_FMAD && fop.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2) {
         packed++;
         unfenced += fop.sf == PCO_VOLCANIC_SF_NONE;
      }
   }
   assert(compiled->common.temps <= data.volcanic.temp_limit && !compiled->common.spilled_temps);
   assert(wide == 12 && packed == 128 && unfenced >= 64);
   ralloc_free(b.shader);
   assert(unsetenv("PVR_VOLCANIC_F16X2_PAIRED") == 0);
   assert(unsetenv("PVR_VOLCANIC_F16X2_MMA") == 0);
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
}

static void test_volcanic_address_iv(pco_ctx *ctx, unsigned shift, unsigned scale)
{
   const uint32_t first = 0x003ffffe;
   const unsigned iterations = 4;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                   pco_ctx_nir_options(ctx),
                                                   "volcanic_address_iv");
   nir_def *start = nir_imm_int(&b, first);
   nir_def *limit = nir_imm_int(&b, first + iterations);
   nir_def *desc = nir_imm_ivec2(&b, 0, 0);
   nir_def *row = nir_iadd_imm(&b, nir_imm_int(&b, 2), 1);
   nir_def *columns = nir_imm_int(&b, 5);
   nir_def *lane = nir_imm_int(&b, 7);
   nir_loop *loop = nir_push_loop(&b);
   loop->control = nir_loop_control_unroll;
   nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_block *header = nir_loop_first_block(loop);
   nir_phi_instr *iv = nir_phi_instr_create(b.shader);
   nir_def_init(&iv->instr, &iv->def, 1, 32);
   nir_phi_instr_add_src(iv, preheader, start);
   nir_break_if(&b, nir_uge(&b, &iv->def, limit));
   nir_def *local = nir_ishl_imm(&b, lane, 3);
   nir_def *row_offset = nir_imul(&b, row, columns);
   nir_def *addr = nir_iadd(&b, nir_ishl_imm(&b, &iv->def, shift), local);
   addr = nir_iadd(&b, addr, row_offset);
   addr = nir_ushr_imm(&b, addr, 5);
   nir_instr *original_shift = nir_def_instr(addr);
   addr = nir_imul_imm(&b, addr, scale);
   nir_store_ssbo(&b, lane, desc, addr, .write_mask = 1, .align_mul = 1);
   nir_def *next = nir_iadd_imm(&b, &iv->def, 1);
   nir_phi_instr_add_src(iv, nir_cursor_current_block(b.cursor), next);
   nir_pop_loop(&b, loop);
   nir_instr_insert(nir_before_block(header), &iv->instr);
   nir_validate_shader(b.shader, "before Volcanic address reduction");

   assert(pco_nir_opt_volcanic_address_ivs(b.shader));
   nir_opt_dce(b.shader);
   nir_validate_shader(b.shader, "after Volcanic address reduction");
   unsigned phis = 0;
   nir_foreach_phi (phi, header)
      phis++;
   assert(phis == 2);
   /* An unaligned recurrence still needs the original shift in the loop. */
   bool has_original_shift = false;
   unsigned invariant_products = 0;
   nir_foreach_block_in_cf_node (block, &loop->cf_node) {
      nir_foreach_instr (instr, block)
         has_original_shift |= instr == original_shift;
   }
   nir_foreach_instr (instr, preheader)
      invariant_products += instr->type == nir_instr_type_alu &&
                            nir_instr_as_alu(instr)->op == nir_op_imul;
   assert(has_original_shift == (shift < 5));
   assert(invariant_products >= 1);

   assert(nir_opt_loop_unroll(b.shader));
   while (nir_opt_constant_folding(b.shader) || nir_opt_copy_prop(b.shader))
      continue;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   unsigned stores = 0;
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *store = nir_instr_as_intrinsic(instr);
         if (store->intrinsic != nir_intrinsic_store_ssbo)
            continue;
         assert(nir_src_is_const(store->src[2]));
         uint32_t raw = ((first + stores) << shift) + (7u << 3) + 3u * 5u;
         assert(nir_src_as_uint(store->src[2]) == (raw >> 5) * scale);
         stores++;
      }
   }
   assert(stores == iterations);
   ralloc_free(b.shader);
}

static void test_volcanic_wgid_conversion(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_wgid_conversion");
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 2);
   nir_def *addr = nir_vec2(&b, offset, nir_imm_int(&b, 1));
   nir_store_global_2x32(&b, nir_u2f32(&b, x), addr,
                         .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned raw = UINT_MAX;
   bool converted = false;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && i + len <= count);
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
          dma.op == PCO_VOLCANIC_DMA_LD &&
          dma.addr_base.bank == PCO_VOLCANIC_BANK_SH && dma.addr_base.index == 4)
         raw = dma.dst.index;

      struct pco_volcanic_mov mov;
      if (pco_volcanic_decode_mov(words + i, len, &mov, NULL) &&
          mov.mov_mode == PCO_VOLCANIC_MOV_NORMAL &&
          mov.src.bank == PCO_VOLCANIC_BANK_TEMP && mov.src.index == raw &&
          mov.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
          (mov.idx_addr.index == 84 || mov.idx_addr.index == 85))
         converted = true;
   }
   assert(converted);
   ralloc_free(b.shader);
}

static void test_volcanic_wgid_and_shared_burst(pco_ctx *ctx, bool coherent)
{
   assert(unsetenv("PVR_VOLCANIC_SPILL_UNCACHED") == 0);
   if (coherent)
      assert(setenv("PVR_VOLCANIC_SPILL_COHERENT", "1", 1) == 0);
   else
      assert(unsetenv("PVR_VOLCANIC_SPILL_COHERENT") == 0);

   for (unsigned comps = 1; comps <= 3; comps += 2) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_wgid_and_shared_burst");
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512 * 32;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, tid, 5);
      nir_def *gid = nir_load_workgroup_id(&b);
      nir_def *value = nir_channel(&b, gid, 0);
      if (comps == 3) {
         value = nir_iadd(&b, value, nir_channel(&b, gid, 1));
         value = nir_iadd(&b, value, nir_channel(&b, gid, 2));
      }
      nir_store_shared(&b, value, off, .write_mask = 1, .align_mul = 32);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, off, nir_imm_int(&b, 32));
      nir_def *loaded = nir_load_shared(&b, 8, 32, peer, .align_mul = 32,
                                        .access = ACCESS_COHERENT);
      nir_def *out = nir_vec2(&b, nir_iadd_imm(&b, off, 0x30000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, loaded, out, .write_mask = 0xff, .align_mul = 32);

      pco_data data = { .cs.global_shmem = true };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(pco_shader_data(shader)->volcanic.wgid_comps == comps);
      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      unsigned wgid_loads = 0, shared_reads = 0;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         assert(len && i + len <= count);
         struct pco_volcanic_dma dma;
         if (!pco_volcanic_decode_dma(words + i, len, &dma, NULL) ||
             dma.op != PCO_VOLCANIC_DMA_LD)
            continue;
         if (dma.addr_base.bank == PCO_VOLCANIC_BANK_SH && dma.addr_base.index == 4) {
            assert(dma.burst_bytes.index == comps * 4);
            assert(!dma.cache_bypass && dma.cache_coherent == coherent);
            wgid_loads++;
         } else {
            assert(dma.burst_bytes.index == 32);
            shared_reads++;
         }
      }
      assert(wgid_loads == 1 && shared_reads == 1);
      ralloc_free(b.shader);
   }
   assert(unsetenv("PVR_VOLCANIC_SPILL_COHERENT") == 0);
}

static void compile_and_check_minimal_shaders(pco_ctx *ctx, bool expect_encoded)
{
   void *mem_ctx = ralloc_context(NULL);
   const bool is_volcanic = ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;

   /* 1. Minimal compute shader. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_cs");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = pco_ctx_subgroup_size(ctx);
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_iadd_imm(&b, idx, 1);
      nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x4000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, val, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, mem_ctx);
      struct pvr_stats stats = pco_get_pvr_stats(shader);

      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
         assert(pco_shader_binary_data(shader) != NULL);
         assert(stats.rogue.code_size == pco_shader_binary_size(shader));
         if (is_volcanic) {
            bool saw_st = false;
            assert((pco_shader_binary_size(shader) % sizeof(uint32_t)) == 0U);
            validate_volcanic_binary_stream(
               pco_shader_binary_data(shader),
               pco_shader_binary_size(shader) / sizeof(uint32_t),
               NULL, NULL, &saw_st, NULL, NULL);
            assert(saw_st);
         }
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(stats.rogue.code_size == 0U);
         assert(stats.rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   /* 2. Minimal triangle vertex shader (gl_Position = vec4(0, 0, 0, 1)). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_triangle_vs");
      b.shader->info.internal = false;
      nir_variable *pos_out = nir_variable_create(b.shader,
                                                  nir_var_shader_out,
                                                  glsl_vec4_type(),
                                                  "gl_Position");
      pos_out->data.location = VARYING_SLOT_POS;
      nir_store_var(&b,
                    pos_out,
                    nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f),
                    0xf);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      data.vs.varyings[VARYING_SLOT_POS] = (pco_range){
         .start = 0,
         .count = 4,
      };
      data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){
         .start = 4,
         .count = 1,
      };
      data.vs.vtxouts = 5;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
         if (is_volcanic) {
            const uint32_t *w =
               (const uint32_t *)pco_shader_binary_data(shader);
            const unsigned ndw =
               pco_shader_binary_size(shader) / sizeof(uint32_t);
            assert((pco_shader_binary_size(shader) % sizeof(uint32_t)) == 0U);
            validate_volcanic_binary_stream(w, ndw, NULL, NULL, NULL, NULL, NULL);

            bool saw_uvsw_write = false;
            bool saw_uvsw_endtask = false;
            bool last_is_end = false;
            unsigned off = 0U;
            while (off < ndw) {
               enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off]);
               unsigned len = pco_volcanic_packet_len(w + off, ndw - off);
               last_is_end = false;
               if (fam == PCO_VOLCANIC_FAM_EMI) {
                  struct pco_volcanic_emi e;
                  assert(pco_volcanic_decode_emi(w + off, ndw - off, &e, NULL));
                  if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE) {
                     assert(e.cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                            e.sf == PCO_VOLCANIC_SF_1 &&
                            e.fence_set == 0U);
                     saw_uvsw_write = true;
                  }
                  if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK) {
                     assert(len == 1U &&
                            e.cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                            e.sf == PCO_VOLCANIC_SF_1 &&
                            e.fence_set == 1U &&
                            e.fence_wait == 1U);
                     saw_uvsw_endtask = true;
                  }
               } else if (fam == PCO_VOLCANIC_FAM_MOV) {
                  struct pco_volcanic_mov m;
                  assert(pco_volcanic_decode_mov(w + off, ndw - off, &m, NULL));
                  assert(m.mov_mode == PCO_VOLCANIC_MOV_NORMAL);
                  assert(m.tst_op == 0U);
               } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
                  struct pco_volcanic_ctrl c;
                  assert(pco_volcanic_decode_ctrl(w + off, ndw - off, &c, NULL));
                  if (c.op == PCO_VOLCANIC_CTRL_END) {
                     assert(c.fence_wait == 0U && w[off] == 0x8000031cU);
                     last_is_end = true;
                  }
               }
               off += len;
            }
            assert(saw_uvsw_write && saw_uvsw_endtask && last_is_end);

            /* Negative & positive law checks for op=20 & odd-pout 64-bit PSB_WR. */
            uint32_t bad_w[4];
            struct pco_volcanic_emi bad_emi = {
               .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
               .cc = PCO_VOLCANIC_CC_P0,
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
               .dst = pco_vreg_none(),
            };
            assert(pco_volcanic_encode_emi(&bad_emi, bad_w) == 0U);
            bad_emi.cc = PCO_VOLCANIC_CC_ALWAYS;
            assert(pco_volcanic_encode_emi(&bad_emi, bad_w) == 0U);

            struct pco_volcanic_emi good_endtask = {
               .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = PCO_VOLCANIC_SF_1,
               .fence_set = 1U,
               .fence_wait = 1U,
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0),
               .dst = pco_vreg_none(),
            };
            assert(pco_volcanic_encode_emi(&good_endtask, bad_w) == 1U &&
                   bad_w[0] == 0x8a25463aU);
            good_endtask.src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3);
            assert(pco_volcanic_encode_emi(&good_endtask, bad_w) == 1U &&
                   bad_w[0] == 0x8a2545baU);

            struct pco_volcanic_psb_wr bad_psb = {
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .wr_mode = 1U,
               .is_64bit = true,
               .fmt_src0 = 2U,
               .fmt_src1 = 2U,
               .write_mask = 3U,
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
               .src1 = pco_vreg_none(),
               .pout = 1U, /* odd pout illegal for 64-bit */
            };
            assert(pco_volcanic_encode_psb_wr(&bad_psb, bad_w) == 0U);

            /* Verify exact Volcanic EOT hex: CTRL.WOP + ISA_PSB_WR wr_mode=3 (sh0, sf=D0) + CTRL.END fw=1. */
            uint32_t eot_w[4] = { 0 };
            assert(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                      .op = PCO_VOLCANIC_CTRL_WOP,
                   }, eot_w) == 1U && eot_w[0] == 0x8000021cU);
            assert(pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
                      .cc = PCO_VOLCANIC_CC_ALWAYS,
                      .sf = PCO_VOLCANIC_SF_1,
                      .fence_set = 1U,
                      .wr_mode = 3U,
                      .end_flag = true,
                      .fmt_src0 = 2U,
                      .fmt_src1 = 2U,
                      .write_mask = 1U,
                      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
                      .src1 = pco_vreg_none(),
                      .pout = 0U,
                   }, eot_w) == 3U &&
                   eot_w[0] == 0x000270aaU &&
                   eot_w[1] == 0x09000030U &&
                   eot_w[2] == 0x80001000U);
            assert(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                      .op = PCO_VOLCANIC_CTRL_END,
                      .fence_wait = 1U,
                   }, eot_w) == 1U && eot_w[0] == 0x8000071cU);
            /* Verify 2-dw CTRL.LIMM with bcc=1 (W1[10]=1) and EOI (W1[31]=1) across bit-31 immediates. */
            const uint32_t limm_imms[3] = { 0xffff4000U, 0x80000000U, 0xffffffffU };
            for (unsigned li = 0; li < ARRAY_SIZE(limm_imms); ++li) {
               assert(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                         .op = PCO_VOLCANIC_CTRL_LIMM,
                         .bcc = 1U,
                         .dst = 0U,
                         .imm = limm_imms[li],
                         .min_words = 2U,
                      }, eot_w) == 2U);
               assert((eot_w[1] & 0x80000000U) != 0U);
               assert((eot_w[1] & 0x00000400U) != 0U);
               if (li == 0U)
                  assert(eot_w[0] == 0x6ff8019cU && eot_w[1] == 0x800a0417U);
            }
            /* Verify exact CTRL.OLCHK + fenced POUTWRITE (sf=D0, fset=1, fw=1, end=1). */
            assert(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                      .op = PCO_VOLCANIC_CTRL_OLCHK,
                      .imm = 1U,
                   }, eot_w) == 1U && eot_w[0] == 0x800101dcU);
            assert(pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
                      .cc = PCO_VOLCANIC_CC_ALWAYS,
                      .sf = PCO_VOLCANIC_SF_1,
                      .fence_set = 1U,
                      .fence_wait = 1U,
                      .wr_mode = 1U,
                      .end_flag = true,
                      .fmt_src0 = 2U,
                      .fmt_src1 = 1U,
                      .write_mask = 2U,
                      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
                      .src1 = pco_vreg_none(),
                      .pout = 0U,
                   }, eot_w) == 1U && eot_w[0] == 0x800076aaU);
            /* EMITPIX.FREEP: W1[29] emit_tile_done, no end/fmt/wmask compensation. */
            assert(pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
                      .cc = PCO_VOLCANIC_CC_ALWAYS,
                      .sf = PCO_VOLCANIC_SF_1,
                      .fence_set = 1U,
                      .wr_mode = 3U,
                      .end_flag = false,
                      .emit_tile_done = true,
                      .fmt_src0 = 0U,
                      .fmt_src1 = 0U,
                      .write_mask = 0U,
                      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
                      .src1 = pco_vreg_none(),
                      .pout = 0U,
                   }, eot_w) == 3U &&
                   eot_w[0] == 0x000050aaU &&
                   eot_w[1] == 0x21000030U &&
                   eot_w[2] == 0x8000000eU);
            {
               struct pco_volcanic_psb_wr freep;
               unsigned freep_len = 0U;
               assert(pco_volcanic_decode_psb_wr(eot_w, 3U, &freep, &freep_len) &&
                      freep_len == 3U && freep.emit_tile_done && !freep.end_flag &&
                      freep.wr_mode == 3U && freep.fmt_src0 == 0U &&
                      freep.fmt_src1 == 0U && freep.write_mask == 0U);
            }
            assert(pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
                      .cc = PCO_VOLCANIC_CC_ALWAYS,
                      .sf = PCO_VOLCANIC_SF_1,
                      .fence_set = 1U,
                      .fence_wait = 1U,
                      .wr_mode = 1U,
                      .end_flag = true,
                      .fmt_src0 = 2U,
                      .fmt_src1 = 1U,
                      .write_mask = 2U,
                      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
                      .src1 = pco_vreg_none(),
                      .pout = 0U,
                   }, eot_w) == 1U && eot_w[0] == 0x820076aaU);
         }
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   /* 3. Minimal triangle fragment shader (outColor = vec4(1, 0, 0, 1)). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "minimal_triangle_fs");
      b.shader->info.internal = false;
      nir_variable *color_out = nir_variable_create(b.shader,
                                                    nir_var_shader_out,
                                                    glsl_vec4_type(),
                                                    "outColor");
      color_out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b,
                    color_out,
                    nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                    0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){
         .start = 0,
         .count = 1,
      };
      data.fs.meta = (pco_range){
         .start = 0,
         .count = 1,
      };
      data.common.shareds = 1;
      data.fs.rasterization_samples = 1;
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xf;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      /* 1x opaque non-discard Vulkan FS compiles via the Volcanic
       * no-ISP-feedback path (direct POUTWRITE + CTRL.END).
       */
      if (expect_encoded) {
         assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
         assert(pco_shader_binary_size(shader) > 0U);
         if (is_volcanic) {
            const uint32_t *w =
               (const uint32_t *)pco_shader_binary_data(shader);
            const unsigned ndw =
               pco_shader_binary_size(shader) / sizeof(uint32_t);
            assert(pco_volcanic_validate_binary(w, ndw, NULL));
            bool saw_olchk = false;
            bool saw_psb_wr = false;
            bool saw_psb_wr_end = false;
            bool last_is_end = false;
            unsigned off = 0U;
            while (off < ndw) {
               enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off]);
               assert(fam != PCO_VOLCANIC_FAM_INVALID);
               unsigned len = pco_volcanic_packet_len(w + off, ndw - off);
               assert(len >= 1U && off + len <= ndw);
               last_is_end = false;
               if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
                  struct pco_volcanic_psb_wr p;
                  assert(pco_volcanic_decode_psb_wr(w + off, ndw - off, &p, NULL));
                  assert(len == 1U);
                  assert(saw_olchk);
                  assert(p.wr_mode == 1U);
                  assert(p.cc == PCO_VOLCANIC_CC_ALWAYS);
                  assert(p.sf == PCO_VOLCANIC_SF_1 && p.fence_set == 1U);
                  assert(p.fence_wait == 1U); /* wait on D0 from MOV PCK.U8888 */
                  assert(!p.is_64bit || (p.pout & 1U) == 0U);
                  saw_psb_wr = true;
                  if (p.end_flag) {
                     saw_psb_wr_end = true;
                     assert(p.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                            p.pout == 0U &&
                            (w[off] & 0x8000ffffU) == 0x800076aaU);
                  }
               } else if (fam == PCO_VOLCANIC_FAM_MOV) {
                  struct pco_volcanic_mov m;
                  assert(pco_volcanic_decode_mov(w + off, ndw - off, &m, NULL));
                  assert(m.mov_mode == PCO_VOLCANIC_MOV_NORMAL);
                  assert(m.tst_op == 0U);
                  /* Volcanic ISA_MOV pack encoding: +0x38 (conv_fmt) = IMM(0),
                   * +0x40 (idx_addr) = #59 (U8888.SCALE), +0x50 (idx_mod) = #4 channels.
                   */
                  assert(m.conv_fmt.bank == PCO_VOLCANIC_BANK_IMM &&
                         m.conv_fmt.index == 0U);
                  assert(m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
                         m.idx_addr.index == 59U);
                  assert(m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM &&
                         m.idx_mod.index == 4U);
               } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
                  struct pco_volcanic_ctrl c;
                  assert(pco_volcanic_decode_ctrl(w + off, ndw - off, &c, NULL));
                  if (c.op == PCO_VOLCANIC_CTRL_OLCHK) {
                     assert(len == 1U && c.imm == 1U && c.fence_wait == 0U &&
                            w[off] == 0x800101dcU);
                     saw_olchk = true;
                  }
                  if (c.op == PCO_VOLCANIC_CTRL_END)
                     last_is_end = true;
               }
               off += len;
            }
            assert(saw_olchk && saw_psb_wr && saw_psb_wr_end && last_is_end);
         }
      } else {
         assert(pco_shader_encode_status(shader) ==
                PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA);
         assert(pco_shader_binary_size(shader) == 0U);
         assert(pco_get_pvr_stats(shader).rogue.inst_group_count > 0U);
      }

      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

/* Validate a Volcanic USC binary stream: 4B-aligned, bit-31 EOI framing on
 * every packet, zero INVALID prefixes, every CTRL.BR target lands strictly on
 * a packet boundary, and final packet is CTRL.END.
 */
static void validate_volcanic_binary_stream(const uint32_t *words,
                                            unsigned num_dwords,
                                            unsigned *inst_count_out,
                                            bool *saw_dma_ld_out,
                                            bool *saw_dma_st_out,
                                            bool *saw_dma_atom_out,
                                            bool *saw_sr14_out)
{
   assert(words != NULL);
   assert(num_dwords > 0U);

   bool *is_boundary = calloc(num_dwords, sizeof(bool));
   assert(is_boundary != NULL);

   unsigned off = 0;
   unsigned insts = 0;
   bool last_is_end = false;

   while (off < num_dwords) {
      is_boundary[off] = true;
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
      assert(fam != PCO_VOLCANIC_FAM_INVALID);

      unsigned len = pco_volcanic_packet_len(words + off, num_dwords - off);
      assert(len >= 1U && len <= pco_volcanic_family_max_words(fam));
      assert(off + len <= num_dwords);

      last_is_end = false;
      if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl c;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_ctrl(words + off, num_dwords - off, &c, &dlen));
         assert(dlen == len);
         /* DXT-48-1536 physically implements only 4 SLOT registers (sl0..sl3),
          * and multi-word CTRL.LIMM must set bcc=1 (W1[10]=1; bcc=0 is a no-op).
          */
         if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
            assert(c.dst < 4U);
            if (len >= 2U)
               assert(c.bcc != 0U);
         }
         if (c.op == PCO_VOLCANIC_CTRL_END)
            last_is_end = true;
      } else if (fam == PCO_VOLCANIC_FAM_DMA) {
         struct pco_volcanic_dma d;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_dma(words + off, num_dwords - off, &d, &dlen));
         assert(dlen == len);
         if (d.data.bank == PCO_VOLCANIC_BANK_SLOT) assert(d.data.index < 4U);
         if (d.index.bank == PCO_VOLCANIC_BANK_SLOT) assert(d.index.index < 4U);
         if (d.addr_base.bank == PCO_VOLCANIC_BANK_SLOT) assert(d.addr_base.index < 4U);
         if (d.addr_off.bank == PCO_VOLCANIC_BANK_SLOT) assert(d.addr_off.index < 4U);
         if (d.dst.bank == PCO_VOLCANIC_BANK_SLOT) assert(d.dst.index < 4U);
         if (saw_dma_ld_out && d.op == PCO_VOLCANIC_DMA_LD)
            *saw_dma_ld_out = true;
         if (saw_dma_st_out && d.op == PCO_VOLCANIC_DMA_ST)
            *saw_dma_st_out = true;
         if (d.op == PCO_VOLCANIC_DMA_ATOM32 || d.op == PCO_VOLCANIC_DMA_ATOM64) {
            if (saw_dma_atom_out)
               *saw_dma_atom_out = true;
            assert(d.cache_bypass == (d.op == PCO_VOLCANIC_DMA_ATOM32));
            assert(d.cache_coherent);
            assert(d.stride_src.bank == PCO_VOLCANIC_BANK_NONE);
         }
         if (d.op == PCO_VOLCANIC_DMA_IDF) {
            assert(d.cc == PCO_VOLCANIC_CC_ALWAYS ||
                   d.cc == PCO_VOLCANIC_CC_EXEC_MASK ||
                   d.cc == PCO_VOLCANIC_CC_P0);
            assert(d.sf == 1U || d.sf == 2U);
            assert(d.fence_set == (1U << (d.sf - 1U)));
            assert(d.cache_bypass && d.cache_coherent);
            assert(d.elem_count.bank == PCO_VOLCANIC_BANK_IMM &&
                   d.elem_count.index == 1U);
            assert(d.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
                   d.burst_bytes.index == 1U);
         }
      } else if (fam == PCO_VOLCANIC_FAM_INT) {
         struct pco_volcanic_int i;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_int(words + off, num_dwords - off, &i, &dlen));
         assert(dlen == len);
         if (i.dst0.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.dst0.index < 4U);
         if (i.dst1.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.dst1.index < 4U);
         if (i.src0.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.src0.index < 4U);
         if (i.src1.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.src1.index < 4U);
         if (i.src2.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.src2.index < 4U);
         if (i.src3.bank == PCO_VOLCANIC_BANK_SLOT) assert(i.src3.index < 4U);
         if (saw_sr14_out &&
             ((i.src0.bank == PCO_VOLCANIC_BANK_SR && i.src0.index == PCO_VOLCANIC_SR_INST_NUM) ||
              (i.src1.bank == PCO_VOLCANIC_BANK_SR && i.src1.index == PCO_VOLCANIC_SR_INST_NUM) ||
              (i.src2.bank == PCO_VOLCANIC_BANK_SR && i.src2.index == PCO_VOLCANIC_SR_INST_NUM)))
            *saw_sr14_out = true;
      } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
         struct pco_volcanic_bit b;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_bit(words + off, num_dwords - off, &b, &dlen));
         assert(dlen == len);
         if (b.dst0.bank == PCO_VOLCANIC_BANK_SLOT) assert(b.dst0.index < 4U);
         if (b.dst1.bank == PCO_VOLCANIC_BANK_SLOT) assert(b.dst1.index < 4U);
         if (b.src0.bank == PCO_VOLCANIC_BANK_SLOT) assert(b.src0.index < 4U);
         if (b.src1.bank == PCO_VOLCANIC_BANK_SLOT) assert(b.src1.index < 4U);
         if (b.src2.bank == PCO_VOLCANIC_BANK_SLOT) assert(b.src2.index < 4U);
         assert(b.sh_c <= 3U || b.sh_c == 6U);
         if (b.sh_c != 0U)
            assert(b.src0.bank != PCO_VOLCANIC_BANK_INTERNAL);
         if (saw_sr14_out &&
             ((b.src0.bank == PCO_VOLCANIC_BANK_SR && b.src0.index == PCO_VOLCANIC_SR_INST_NUM) ||
              (b.src1.bank == PCO_VOLCANIC_BANK_SR && b.src1.index == PCO_VOLCANIC_SR_INST_NUM) ||
              (b.src2.bank == PCO_VOLCANIC_BANK_SR && b.src2.index == PCO_VOLCANIC_SR_INST_NUM)))
            *saw_sr14_out = true;
      } else if (fam == PCO_VOLCANIC_FAM_FOP) {
         struct pco_volcanic_fop f;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_fop(words + off, num_dwords - off, &f, &dlen));
         assert(dlen == len);
         if (f.dst0.bank == PCO_VOLCANIC_BANK_SLOT) assert(f.dst0.index < 4U);
         if (f.dst1.bank == PCO_VOLCANIC_BANK_SLOT) assert(f.dst1.index < 4U);
         if (f.src0.bank == PCO_VOLCANIC_BANK_SLOT) assert(f.src0.index < 4U);
         if (f.src1.bank == PCO_VOLCANIC_BANK_SLOT) assert(f.src1.index < 4U);
         if (f.src2.bank == PCO_VOLCANIC_BANK_SLOT) assert(f.src2.index < 4U);
      } else if (fam == PCO_VOLCANIC_FAM_MOV) {
         struct pco_volcanic_mov m;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_mov(words + off, num_dwords - off, &m, &dlen));
         assert(dlen == len);
         if (m.dst.bank == PCO_VOLCANIC_BANK_SLOT) assert(m.dst.index < 4U);
         if (m.src.bank == PCO_VOLCANIC_BANK_SLOT) assert(m.src.index < 4U);
      } else if (fam == PCO_VOLCANIC_FAM_AF32) {
         struct pco_volcanic_af32 a;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_af32(words + off, num_dwords - off, &a, &dlen));
         assert(dlen == len);
         assert(a.sf == PCO_VOLCANIC_SF_1);
         assert(a.fence_set == 1U);
         assert(a.dst_fmt == PCO_VOLCANIC_AF32_DST_F32);
         if (a.dst.bank == PCO_VOLCANIC_BANK_SLOT) assert(a.dst.index < 4U);
         if (a.src.bank == PCO_VOLCANIC_BANK_SLOT) assert(a.src.index < 4U);
      } else if (fam == PCO_VOLCANIC_FAM_COND) {
         struct pco_volcanic_cond cd;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_cond(words + off, num_dwords - off, &cd, &dlen));
         assert(dlen == len);
         /* W0[16] (INIT_EMC) may only be set on standalone entry INITEMC (p0=0,
          * op=CNDST, cc2=0), never on nested/loop CNDST/CNDEF/CNDSM/CNDLT/CNDEND.
          */
         if (cd.neg0) {
            assert(cd.op == PCO_VOLCANIC_COND_CNDST && cd.p0 == 0U && cd.cc2 == 0U);
         }
      }

      off += len;
      insts++;
   }

   assert(off == num_dwords);
   assert(last_is_end);

   /* Second pass: check every CTRL.BR target lands strictly on an instruction
    * start, and forbid CNDLT / CTRL.BRLT (counted SLOT-register loop branch)
    * in general EMC control flow.
    */
   off = 0;
   while (off < num_dwords) {
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
      unsigned len = pco_volcanic_packet_len(words + off, num_dwords - off);
      if (fam == PCO_VOLCANIC_FAM_COND) {
         struct pco_volcanic_cond cd;
         assert(pco_volcanic_decode_cond(words + off, num_dwords - off, &cd, NULL));
         assert(cd.op != PCO_VOLCANIC_COND_CNDLT);
      } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl c;
         assert(pco_volcanic_decode_ctrl(words + off, num_dwords - off, &c, NULL));
         assert(c.op != PCO_VOLCANIC_CTRL_BRLT);
         if (c.op == PCO_VOLCANIC_CTRL_BR) {
            int32_t rel = (int32_t)(c.imm << 2) >> 2; /* sign-extend 30-bit */
            int32_t target = (int32_t)off + rel;
            assert(target >= 0 && (unsigned)target < num_dwords);
            assert(is_boundary[target]);
         }
      }
      off += len;
   }

   if (inst_count_out)
      *inst_count_out = insts;

   free(is_boundary);
}

static void test_volcanic_isa_roundtrip_vectors(void)
{
   /* 1. SC table verification. */
   assert(pco_volcanic_sc_table[0] == 0x00000000U);
   assert(pco_volcanic_sc_table[1] == 0x3f800000U); /* 1.0f */
   assert(pco_volcanic_sc_table[33] == 0x00000001U);
   assert(pco_volcanic_sc_table[36] == 0xffffffffU);
   assert(pco_volcanic_sc_table[45] == 0x00000002U);
   assert(pco_volcanic_sc_table[58] == 0xbf800000U); /* -1.0f */
   assert(pco_volcanic_sc_table[116] == 0x40490fdbU); /* pi */
   assert(pco_volcanic_sc_lookup(0x00000001U) == 33);
   assert(pco_volcanic_sc_lookup(0x3f800000U) == 1);
   assert(pco_volcanic_sc_lookup(0xdeadbeefU) == -1);

   /* 2. Shipping DXT-48-1536 CTRL vectors (bit-exact decode -> re-encode). */
   {
      const uint32_t br_vec[2] = { 0x1002181cU, 0x80000200U };
      struct pco_volcanic_ctrl c;
      unsigned len = 0;
      assert(pco_volcanic_decode_ctrl(br_vec, 2, &c, &len));
      assert(len == 2U);
      assert(c.op == PCO_VOLCANIC_CTRL_BR);
      assert(c.fence_wait == 2U && c.fence_set == 0U);
      assert(c.bcc == 2U && !c.link);
      assert(c.imm == 336U);
      uint32_t re[4] = { 0 };
      assert(pco_volcanic_encode_ctrl(&c, re) == 2U);
      assert(re[0] == br_vec[0] && re[1] == br_vec[1]);

      const uint32_t nop_vec[1] = { 0x80000a9cU };
      assert(pco_volcanic_decode_ctrl(nop_vec, 1, &c, &len));
      assert(len == 1U && c.op == PCO_VOLCANIC_CTRL_NOP && c.fence_wait == 2U);
      assert(pco_volcanic_encode_ctrl(&c, re) == 1U && re[0] == nop_vec[0]);

      const uint32_t end_w1[1] = { 0x8000071cU };
      assert(pco_volcanic_decode_ctrl(end_w1, 1, &c, &len));
      assert(len == 1U && c.op == PCO_VOLCANIC_CTRL_END && c.fence_wait == 1U);
      assert(pco_volcanic_encode_ctrl(&c, re) == 1U && re[0] == end_w1[0]);

      const uint32_t end_w0[1] = { 0x8000031cU };
      assert(pco_volcanic_decode_ctrl(end_w0, 1, &c, &len));
      assert(len == 1U && c.op == PCO_VOLCANIC_CTRL_END && c.fence_wait == 0U);
      assert(pco_volcanic_encode_ctrl(&c, re) == 1U && re[0] == end_w0[0]);

      /* Multi-word CTRL.NOP alignment padding (1w..4w). */
      struct pco_volcanic_ctrl nop2 = { .op = PCO_VOLCANIC_CTRL_NOP, .min_words = 2 };
      assert(pco_volcanic_encode_ctrl(&nop2, re) == 2U);
      assert(re[0] == 0x0000029cU && re[1] == 0x80000000U);

      /* CTRL.LIMM 32-bit immediate + CTRL.MUTEX + CTRL.WGBARRIER round-trip. */
      struct pco_volcanic_ctrl limm = {
         .op = PCO_VOLCANIC_CTRL_LIMM, .bcc = 4, .dst = 12, .imm = 0xdeadbeefU,
      };
      unsigned l = pco_volcanic_encode_ctrl(&limm, re);
      assert(l == 3U); /* dst=12 needs W2[1:0] */
      assert(pco_volcanic_decode_ctrl(re, l, &c, &len) && len == 3U);
      assert(c.op == PCO_VOLCANIC_CTRL_LIMM && c.dst == 12 && c.imm == 0xdeadbeefU);

      struct pco_volcanic_ctrl wgb = { .op = PCO_VOLCANIC_CTRL_WGBARRIER };
      l = pco_volcanic_encode_ctrl(&wgb, re);
      assert(l == 1U && pco_volcanic_decode_ctrl(re, l, &c, &len) &&
             c.op == PCO_VOLCANIC_CTRL_WGBARRIER);

      /* ISA_AP (0x28) CSF4 LMATOM_BARRIER golden vectors & round-trip. */
      struct pco_volcanic_ap ap_in = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf_type = 2U,
         .sf_sub = 0U,
         .fence_set = 0U,
         .fence_wait = 1U,
         .lm_off = 3U,
         .op = 3U,
         .barrier_mode = 2U,
         .reinit = true,
      };
      struct pco_volcanic_ap ap_dec;
      assert(pco_volcanic_encode_ap(&ap_in, re) == 2U);
      assert(re[0] == 0x08245ee8U && re[1] == 0x8000009cU);
      assert(pco_volcanic_decode_ap(re, 2U, &ap_dec, &len) && len == 2U);
      assert(ap_dec.cc == ap_in.cc && ap_dec.sf_type == 2U &&
             ap_dec.fence_wait == 1U && ap_dec.lm_off == 3U &&
             ap_dec.op == 3U && ap_dec.barrier_mode == 2U && ap_dec.reinit);

      ap_in.fence_wait = 0U;
      assert(pco_volcanic_encode_ap(&ap_in, re) == 2U);
      assert(re[0] == 0x08245ce8U && re[1] == 0x8000009cU);

      ap_in.lm_off = 0U;
      assert(pco_volcanic_encode_ap(&ap_in, re) == 1U);
      assert(re[0] == 0x88245ce8U);
      assert(pco_volcanic_decode_ap(re, 1U, &ap_dec, &len) && len == 1U);
      assert(ap_dec.cc == PCO_VOLCANIC_CC_EXEC_MASK && ap_dec.lm_off == 0U &&
             ap_dec.op == 3U && ap_dec.barrier_mode == 2U && ap_dec.reinit);

      ap_in = (struct pco_volcanic_ap){
         .cc = PCO_VOLCANIC_CC_P0,
         .sf_type = 0U,
         .sf_sub = 1U,
         .fence_set = 5U,
         .fence_wait = 2U,
         .lm_off = 325U,
         .op = 3U,
         .barrier_mode = 2U,
         .reinit = false,
      };
      l = pco_volcanic_encode_ap(&ap_in, re);
      assert(l == 2U && pco_volcanic_decode_ap(re, l, &ap_dec, &len) && len == 2U);
      assert(ap_dec.cc == PCO_VOLCANIC_CC_P0 && ap_dec.sf_type == 0U &&
             ap_dec.sf_sub == 1U && ap_dec.fence_set == 5U &&
             ap_dec.fence_wait == 2U && ap_dec.lm_off == 325U &&
             ap_dec.op == 3U && ap_dec.barrier_mode == 2U && !ap_dec.reinit);

      /* ISA_AP (0x28/0x68) 4-bit op & operand golden vectors (CXTP-only). */
      const struct {
         struct pco_volcanic_ap in;
         unsigned len;
         uint32_t w[2];
      } ap_vecs[] = {
         /* r7 = add(cs0, r5) -> 01800468 80080a80 */
         {
            .in = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 2U,
               .lm_off = 0U,
               .op = PCO_VOLCANIC_AP_ADD,
               .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 7U),
               .lm_index = pco_vreg_none(),
               .param = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5U),
            },
            .len = 2U,
            .w = { 0x01800468U, 0x80080a80U },
         },
         /* r7 = cmpxchg(cs0, r5) -> 21804468 80080a80 */
         {
            .in = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 2U,
               .lm_off = 0U,
               .op = PCO_VOLCANIC_AP_CMPXCHG,
               .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 7U),
               .lm_index = pco_vreg_none(),
               .param = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5U),
            },
            .len = 2U,
            .w = { 0x21804468U, 0x80080a80U },
         },
         /* r7 = inc(cs0) -> 09205468 80080880 */
         {
            .in = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 2U,
               .lm_off = 0U,
               .op = PCO_VOLCANIC_AP_INC,
               .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 7U),
               .lm_index = pco_vreg_none(),
               .param = pco_vreg_none(),
            },
            .len = 2U,
            .w = { 0x09205468U, 0x80080880U },
         },
         /* Workgroup barrier on cs0 -> 88245ce8 */
         {
            .in = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 2U,
               .lm_off = 0U,
               .op = PCO_VOLCANIC_AP_INC,
               .barrier_mode = 2U,
               .reinit = true,
               .dst = pco_vreg_none(),
               .lm_index = pco_vreg_none(),
               .param = pco_vreg_none(),
            },
            .len = 1U,
            .w = { 0x88245ce8U, 0U },
         },
         /* add(cs1, vi1), dst=NONE, sf=D1, fset=2, fwait=1 -> 00ac2668 8000008c */
         {
            .in = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 1U,
               .sf_sub = 1U,
               .fence_set = 2U,
               .fence_wait = 1U,
               .lm_off = 1U,
               .op = PCO_VOLCANIC_AP_ADD,
               .dst = pco_vreg_none(),
               .lm_index = pco_vreg_none(),
               .param = pco_vreg(PCO_VOLCANIC_BANK_VI, 1U),
            },
            .len = 2U,
            .w = { 0x00ac2668U, 0x8000008cU },
         },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(ap_vecs); ++i) {
         assert(pco_volcanic_encode_ap(&ap_vecs[i].in, re) == ap_vecs[i].len);
         for (unsigned w = 0; w < ap_vecs[i].len; ++w)
            assert(re[w] == ap_vecs[i].w[w]);
         assert(pco_volcanic_decode_ap(re, ap_vecs[i].len, &ap_dec, &len) &&
                len == ap_vecs[i].len);
         assert(ap_dec.cc == ap_vecs[i].in.cc &&
                ap_dec.sf_type == ap_vecs[i].in.sf_type &&
                ap_dec.sf_sub == ap_vecs[i].in.sf_sub &&
                ap_dec.fence_set == ap_vecs[i].in.fence_set &&
                ap_dec.fence_wait == ap_vecs[i].in.fence_wait &&
                ap_dec.lm_off == ap_vecs[i].in.lm_off &&
                ap_dec.op == ap_vecs[i].in.op &&
                ap_dec.barrier_mode == ap_vecs[i].in.barrier_mode &&
                ap_dec.reinit == ap_vecs[i].in.reinit &&
                ap_dec.dst.bank == ap_vecs[i].in.dst.bank &&
                ap_dec.dst.index == ap_vecs[i].in.dst.index &&
                ap_dec.lm_index.bank == ap_vecs[i].in.lm_index.bank &&
                ap_dec.lm_index.index == ap_vecs[i].in.lm_index.index &&
                ap_dec.param.bank == ap_vecs[i].in.param.bank &&
                ap_dec.param.index == ap_vecs[i].in.param.index);
      }

      /* Full 4-bit op round-trip (0..14 legal, 15 rejected). */
      for (uint8_t op = 0; op <= 14U; ++op) {
         ap_in = (struct pco_volcanic_ap){
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf_type = 1U,
            .sf_sub = 0U,
            .fence_set = 1U,
            .lm_off = 4U + op,
            .op = op,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3U),
            .lm_index = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
            .param = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5U),
         };
         l = pco_volcanic_encode_ap(&ap_in, re);
         assert(l == 2U && pco_volcanic_decode_ap(re, l, &ap_dec, &len) && len == 2U);
         assert(ap_dec.op == op && ap_dec.lm_off == 4U + op &&
                ap_dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && ap_dec.dst.index == 3U &&
                ap_dec.lm_index.bank == PCO_VOLCANIC_BANK_TEMP && ap_dec.lm_index.index == 4U &&
                ap_dec.param.bank == PCO_VOLCANIC_BANK_TEMP && ap_dec.param.index == 5U);
      }
      ap_in.op = 15U;
      assert(pco_volcanic_encode_ap(&ap_in, re) == 0U);
   }

   /* 3. Shipping DXT-48-1536 FOP vectors. */
   {
      const struct {
         enum pco_volcanic_fop_op op;
         unsigned len;
         uint32_t w[3];
      } fop_vecs[] = {
         { PCO_VOLCANIC_FOP_FMAD,  3, { 0x0600d641U, 0x0000080cU, 0x80000408U } },
         { PCO_VOLCANIC_FOP_FMUL,  3, { 0x0440069dU, 0x0000084bU, 0x80001600U } },
         { PCO_VOLCANIC_FOP_FADD,  2, { 0x0414a76bU, 0x80408808U, 0U } },
         { PCO_VOLCANIC_FOP_FMOV,  2, { 0x04838e0fU, 0x80400a08U, 0U } },
         { PCO_VOLCANIC_FOP_FCOMP, 2, { 0x140217efU, 0x80402808U, 0U } },
         { PCO_VOLCANIC_FOP_FMOVC, 2, { 0x0413a653U, 0x80601808U, 0U } },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(fop_vecs); ++i) {
         struct pco_volcanic_fop f;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_fop(fop_vecs[i].w, fop_vecs[i].len, &f, &dlen));
         assert(dlen == fop_vecs[i].len);
         assert(f.op == fop_vecs[i].op);
         assert(f.cc == PCO_VOLCANIC_CC_EXEC_MASK);
         uint32_t re[4] = { 0 };
         unsigned elen = pco_volcanic_encode_fop(&f, re);
         assert(elen == fop_vecs[i].len);
         for (unsigned k = 0; k < elen; ++k)
            assert(re[k] == fop_vecs[i].w[k]);
      }
   }

   /* 4. Shipping DXT-48-1536 INT vectors (decode + clean encode round-trip). */
   {
      const struct {
         enum pco_volcanic_int_op op;
         uint32_t w[2];
      } int_vecs[] = {
         { PCO_VOLCANIC_INT_IADD,                { 0x091023f0U, 0x81854008U } },
         { PCO_VOLCANIC_INT_EQ_OR_MAX,           { 0x50b06eb0U, 0x95902888U } },
         { PCO_VOLCANIC_INT_IMAD64_OR_GT_OR_MIN, { 0x1a316390U, 0x95900808U } },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(int_vecs); ++i) {
         struct pco_volcanic_int in, dec;
         unsigned dlen = 0;
         assert(pco_volcanic_decode_int(int_vecs[i].w, 2, &in, &dlen));
         assert(dlen == 2U && in.op == int_vecs[i].op);
         uint32_t re[4] = { 0 };
         unsigned elen = pco_volcanic_encode_int(&in, re);
         assert(elen >= 1U && elen <= 4U);
         assert(pco_volcanic_decode_int(re, elen, &dec, &dlen) && dlen == elen);
         assert(dec.op == in.op && dec.alu_mode == in.alu_mode &&
                dec.res_fmt == in.res_fmt && dec.dst_fmt == in.dst_fmt &&
                dec.dest_mask == in.dest_mask && dec.pred_out_en == in.pred_out_en &&
                dec.dst0.bank == in.dst0.bank && dec.dst0.index == in.dst0.index &&
                dec.src0.bank == in.src0.bank && dec.src0.index == in.src0.index &&
                dec.src1.bank == in.src1.bank && dec.src1.index == in.src1.index);
      }

      /* Bit-exact Volcanic INT ALU (IMUL32/IADD32/IMAD32) + ICMP regression vectors
       * (hardware MAD datapath: 0=ADD src0+src1, 1=MUL src0*src2, 2=MAD src0*src2+src1).
       */
      struct pco_volcanic_int imul32 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      uint32_t re[4] = { 0 };
      assert(pco_volcanic_encode_int(&imul32, re) == 3U);
      assert(re[0] == 0x015b20a0U && re[1] == 0x03900411U && re[2] == 0x800c0eb8U);

      struct pco_volcanic_int iadd32 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&iadd32, re) == 3U);
      assert(re[0] == 0x0113c0a0U && re[1] == 0x01d00210U && re[2] == 0x800c0a98U);

      struct pco_volcanic_int imad32 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MAD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      struct pco_volcanic_int imad_dec;
      unsigned imad_len = pco_volcanic_encode_int(&imad32, re);
      assert(imad_len == 3U);
      assert(pco_volcanic_decode_int(re, imad_len, &imad_dec, NULL));
      assert(imad_dec.res_fmt == PCO_VOLCANIC_INT_ALU_MAD &&
             imad_dec.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 &&
             imad_dec.dest_mask && !imad_dec.pred_out_en &&
             imad_dec.src1.bank == PCO_VOLCANIC_BANK_SH && imad_dec.src1.index == 0U &&
             imad_dec.src2.bank == PCO_VOLCANIC_BANK_SC && imad_dec.src2.index == 61U);

      /* Bit-exact shipping FOP.FMOV SH->TEMP (src2=sh2, src0=sc0, src1=sc0). */
      struct pco_volcanic_fop fmov_sh = {
         .op = PCO_VOLCANIC_FOP_FMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_0,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 9),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SH, 2),
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      assert(pco_volcanic_encode_fop(&fmov_sh, re) == 2U);
      assert(re[0] == 0x04a28e1bU && re[1] == 0x80400802U);

      /* Bit-exact native ISA_INT U64 IADD vectors: shipping (s0=SH, s1=i0, s2=TEMP)
       * across all primary (+sh0) and secondary (+sh3) SSBO address patterns.
       */
      const struct {
         uint16_t d0_idx;
         uint16_t sh_idx;
         uint16_t hi_idx;
         uint32_t w[3];
      } u64_vecs[] = {
         { 6, 0, 4, { 0x40104020U, 0x02301200U, 0x840c0b98U } },
         { 6, 0, 1, { 0x40104020U, 0x00301600U, 0x840c0b98U } },
         { 0, 3, 4, { 0x40114060U, 0x02101000U, 0x840c0b98U } },
         { 6, 3, 2, { 0x40114060U, 0x20301200U, 0x840c0b98U } },
         { 2, 3, 1, { 0x40114060U, 0x00101600U, 0x840c0b98U } },
      };
      for (unsigned k = 0; k < ARRAY_SIZE(u64_vecs); ++k) {
         struct pco_volcanic_int u64_v = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .dest_mask = true,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, u64_vecs[k].d0_idx),
            .dst1 = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, u64_vecs[k].sh_idx),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, u64_vecs[k].hi_idx),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         assert(pco_volcanic_encode_int(&u64_v, re) == 3U);
         assert(re[0] == u64_vecs[k].w[0] && re[1] == u64_vecs[k].w[1] &&
                re[2] == u64_vecs[k].w[2]);
      }

      /* Shipping 1-dword FOP.FMOV i0 = r0..r7 staging vectors (sf=NONE). */
      const uint32_t fmov_i0_vecs[8] = {
         0x84068f2bU, 0x8406cf2bU, 0x84268f2bU, 0x8426cf2bU,
         0x86068f2bU, 0x8606cf2bU, 0x86268f2bU, 0x8626cf2bU,
      };
      for (unsigned r = 0; r < 8U; ++r) {
         struct pco_volcanic_fop f = {
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)r),
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         };
         struct pco_volcanic_fop fdec;
         assert(pco_volcanic_encode_fop(&f, re) == 1U && re[0] == fmov_i0_vecs[r]);
         assert(pco_volcanic_decode_fop(re, 1U, &fdec, NULL));
         assert(fdec.op == PCO_VOLCANIC_FOP_FMOV &&
                fdec.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL && fdec.dst0.index == 0U &&
                fdec.src2.bank == PCO_VOLCANIC_BANK_TEMP && fdec.src2.index == r);
      }

      /* Shipping 1-dword FOP.FMOV TEMP->TEMP copy vectors (sf=NONE). */
      const struct {
         uint16_t dst_r;
         uint16_t src_r;
         uint32_t w0;
      } fmov_tt_vecs[] = {
         { 0, 6, 0x86228e0bU },
         { 1, 7, 0x8622ce1bU },
         { 3, 6, 0x86238e1bU },
         { 4, 7, 0x8722ce0bU },
         { 5, 0, 0x85028e1bU },
      };
      for (unsigned k = 0; k < ARRAY_SIZE(fmov_tt_vecs); ++k) {
         struct pco_volcanic_fop f = {
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, fmov_tt_vecs[k].dst_r),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, fmov_tt_vecs[k].src_r),
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         };
         struct pco_volcanic_fop fdec;
         assert(pco_volcanic_encode_fop(&f, re) == 1U && re[0] == fmov_tt_vecs[k].w0);
         assert(pco_volcanic_decode_fop(re, 1U, &fdec, NULL));
         assert(fdec.op == PCO_VOLCANIC_FOP_FMOV &&
                fdec.dst0.bank == PCO_VOLCANIC_BANK_TEMP && fdec.dst0.index == fmov_tt_vecs[k].dst_r &&
                fdec.src2.bank == PCO_VOLCANIC_BANK_TEMP && fdec.src2.index == fmov_tt_vecs[k].src_r);
      }
   }

   /* 5. Shipping DXT-48-1536 MOV vectors (SRC=+0x18, DST=+0x20, BST_LEN=+0x30,
    *    CONV_FMT=+0x40, IDX_ADDR=+0x48, IDX_MOD=+0x50, 3-bit SF).
    */
   {
      const uint32_t mov2[2] = { 0x408381caU, 0x80531200U };
      struct pco_volcanic_mov m, dec;
      unsigned dlen = 0;
      assert(pco_volcanic_decode_mov(mov2, 2, &m, &dlen) && dlen == 2U);
      assert(m.src.bank == PCO_VOLCANIC_BANK_TEMP && m.src.index == 0U);
      assert(m.dst.bank == PCO_VOLCANIC_BANK_TEMP && m.dst.index == 4U);
      assert(m.sf == 2U && m.fence_set == 2U && m.fence_wait == 0U);
      assert(m.bst_len.bank == PCO_VOLCANIC_BANK_NONE);
      assert(m.conv_fmt.bank == PCO_VOLCANIC_BANK_IMM && m.conv_fmt.index == 0U);
      assert(m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && m.idx_addr.index == 85U);
      assert(m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && m.idx_mod.index == 4U);
      uint32_t re[4] = { 0 };
      unsigned elen = pco_volcanic_encode_mov(&m, re);
      assert(elen == 2U && re[0] == mov2[0] && re[1] == mov2[1]);
      assert(pco_volcanic_decode_mov(re, elen, &dec, &dlen) && dlen == elen);
      assert(dec.src.bank == PCO_VOLCANIC_BANK_TEMP && dec.src.index == 0U);
      assert(dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec.dst.index == 4U);
      assert(dec.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_addr.index == 85U);
      assert(dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 4U);

      /* Non-zero pack conversion (IMM 50 = U32 pack) round-trip. */
      struct pco_volcanic_mov mpck = m;
      mpck.conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 50U);
      mpck.idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U);
      mpck.idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U);
      elen = pco_volcanic_encode_mov(&mpck, re);
      assert(elen >= 2U && elen <= 4U);
      assert(pco_volcanic_decode_mov(re, elen, &dec, &dlen) && dlen == elen);
      assert(dec.conv_fmt.bank == PCO_VOLCANIC_BANK_IMM && dec.conv_fmt.index == 50U);
      assert(dec.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_addr.index == 0U);
      assert(dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 1U);

      /* Wait-Fence W0 ISA_MOV r0 = cs0 (sf=4, fs=0, fw=0): exact 1-dw 0xc00b804a. */
      struct pco_volcanic_mov m_cs = {
         .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 0U,
         .elem_size = 0,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_CS, 0),
         .bst_len = pco_vreg_none(),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      };
      assert(pco_volcanic_encode_mov(&m_cs, re) == 1U && re[0] == 0xc00b804aU);
      assert(pco_volcanic_decode_mov(re, 1U, &dec, &dlen) && dlen == 1U);
      assert(dec.sf == 4U && dec.fence_set == 0U && dec.fence_wait == 0U &&
             dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_CS && dec.src.index == 0U);

      /* Wait-Fence W0 ISA_MOV r0 = cf0 (sf=4, fs=0, fw=0): exact 1-dw 0xc00ba0ca. */
      struct pco_volcanic_mov m_cf_w0 = m_cs;
      m_cf_w0.src = pco_vreg(PCO_VOLCANIC_BANK_CF, 0);
      assert(pco_volcanic_encode_mov(&m_cf_w0, re) == 1U && re[0] == 0xc00ba0caU);
      assert(pco_volcanic_decode_mov(re, 1U, &dec, &dlen) && dlen == 1U);
      assert(dec.sf == 4U && dec.fence_set == 0U && dec.fence_wait == 0U &&
             dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_CF && dec.src.index == 0U);

      /* Production 3-dw Compute Common Store (Bank 9 CS) Coeff-Update USC stub:
       *   dw[0..1] = 0x000b80ca 0x82080800 (ISA_MOV cs0..cs2 <- vi0..vi2, idx_mod=3, sf=W0)
       *   dw[2]    = 0x8000071c            (CTRL.END fw=1)
       */
      struct pco_volcanic_mov m_coeff_cs = {
         .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_CS, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
         .bst_len = pco_vreg_none(),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3),
      };
      assert(pco_volcanic_encode_mov(&m_coeff_cs, re) == 2U &&
             re[0] == 0x000b80caU && re[1] == 0x82080800U);
      assert(pco_volcanic_decode_mov(re, 2U, &dec, &dlen) && dlen == 2U);
      assert(dec.dst.bank == PCO_VOLCANIC_BANK_CS && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_VI && dec.src.index == 0U &&
             dec.bst_len.bank == PCO_VOLCANIC_BANK_NONE &&
             dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 3U &&
             !dec.cs_mem_en && dec.sf == 4U && dec.fence_set == 0U && dec.fence_wait == 0U);

      /* Opt-in cs_3x1 single-dword Bank 9 CS Coeff-Update MOV vectors. */
      const uint32_t cs_3x1_w0[3] = { 0x000b80caU, 0x000f82caU, 0x004b84caU };
      for (unsigned c = 0U; c < 3U; c++) {
         struct pco_volcanic_mov m1 = m_coeff_cs;
         m1.dst = pco_vreg(PCO_VOLCANIC_BANK_CS, (uint16_t)c);
         m1.src = pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)c);
         m1.idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1);
         assert(pco_volcanic_encode_mov(&m1, re) == 2U &&
                re[0] == cs_3x1_w0[c] && re[1] == 0x80080800U);
      }

      /* Default Indexed Common Store STMOV [cs+0] <- vi0..vi2 (mov_mode=2, W2[7]=1,
       * cc=EXEC_MASK, sf=W0) plus opt-in stmov_always (cc=ALWAYS) and stmov_d0 (D0, END fw=0).
       */
      struct pco_volcanic_mov m_stmov = {
         .mov_mode = PCO_VOLCANIC_MOV_STMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .cs_mem_en = true,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
         .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3),
      };
      assert(pco_volcanic_encode_mov(&m_stmov, re) == 3U &&
             re[0] == 0x4008008aU && re[1] == 0x02080c00U && re[2] == 0x804000b0U);
      assert(pco_volcanic_decode_mov(re, 3U, &dec, &dlen) && dlen == 3U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_STMOV && dec.cs_mem_en &&
             dec.src.bank == PCO_VOLCANIC_BANK_VI && dec.src.index == 0U &&
             dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 3U);

      struct pco_volcanic_mov m_stmov_always = m_stmov;
      m_stmov_always.cc = PCO_VOLCANIC_CC_ALWAYS;
      assert(pco_volcanic_encode_mov(&m_stmov_always, re) == 3U &&
             re[0] == 0x4008008aU && re[1] == 0x02080c00U && re[2] == 0x804000a0U);

      struct pco_volcanic_mov m_stmov_d0 = m_stmov;
      m_stmov_d0.sf = 1U;
      m_stmov_d0.fence_set = 1U;
      assert(pco_volcanic_encode_mov(&m_stmov_d0, re) == 3U &&
             re[0] == 0x4000088aU && re[1] == 0x02080c08U && re[2] == 0x804000b0U);
      struct pco_volcanic_ctrl end_d0 = {
         .op = PCO_VOLCANIC_CTRL_END,
         .fence_wait = 0U,
      };
      assert(pco_volcanic_encode_ctrl(&end_d0, re) == 1U && re[0] == 0x8000031cU);

      /* Opt-in 7-dw stmov_const1 canary (Two-Fence ping-pong fenced:
       * LIMM sl0,#1 -> IADD r0,sl0,sc0 sf=W0 -> STMOV [cs+0]<-r0 fw=1,sf=W1 -> END fw=2).
       */
      struct pco_volcanic_ctrl limm_1 = {
         .op = PCO_VOLCANIC_CTRL_LIMM,
         .bcc = 0U,
         .dst = 0U,
         .imm = 1U,
      };
      assert(pco_volcanic_encode_ctrl(&limm_1, re) == 1U && re[0] == 0x8001019cU);
      struct pco_volcanic_int iadd_c1 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_0,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&iadd_c1, re) == 2U &&
             re[0] == 0x11104020U && re[1] == 0x81902000U);
      struct pco_volcanic_mov m_stmov_c1 = m_stmov;
      m_stmov_c1.sf = 5U;
      m_stmov_c1.fence_wait = 1U;
      m_stmov_c1.src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
      m_stmov_c1.idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1);
      assert(pco_volcanic_encode_mov(&m_stmov_c1, re) == 3U &&
             re[0] == 0x4018088aU && re[1] == 0x00000c00U && re[2] == 0x804000b0U);
      struct pco_volcanic_ctrl end_w1 = {
         .op = PCO_VOLCANIC_CTRL_END,
         .fence_wait = 2U,
      };
      assert(pco_volcanic_encode_ctrl(&end_w1, re) == 1U && re[0] == 0x80000b1cU);

      /* Default Retest #46 verbatim shipping sr9/sr56 + DMA.ST/DMA.LD 4 MiB spill
       * buffer WorkGroupID sequences (Option B compact 8-SH: sh4:sh5=spill_va,
       * stride in sh6, ZERO ISA_MOV):
       *  - coeff_usc (12 dw): sl0=128*sr9+sr56 -> r1=sh6*sl0 -> DMA.ST 12B -> END fw=1
       *  - main_usc  (11 dw): i0=128*sr9+sr56  -> r0=sh6*i0  -> DMA.LD 4B (D0, fw=2)
       */
      struct pco_volcanic_int spill_mul_c = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_ALT,
         .fence_wait = 1U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 6),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&spill_mul_c, re) == 3U &&
             re[0] == 0x201f2c20U && re[1] == 0x01982005U && re[2] == 0x840c0a99U);

      struct pco_volcanic_int spill_mul_m = spill_mul_c;
      spill_mul_m.dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
      spill_mul_m.src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0);
      assert(pco_volcanic_encode_int(&spill_mul_m, re) == 3U &&
             re[0] == 0x20572c20U && re[1] == 0x01982005U && re[2] == 0x840c0a99U);

      struct pco_volcanic_dma spill_st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 2U,
         .data = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 12),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      assert(pco_volcanic_encode_dma(&spill_st, re) == 4U &&
             re[0] == 0x0004844eU && re[1] == 0x0010121cU &&
             re[2] == 0x018003f0U && re[3] == 0x83000004U);

      /* Retest #47 WGID_1COMP=1 4B DMA.ST [sh4:sh5 + r1] <- vi0 (W2=0x008003f0). */
      struct pco_volcanic_dma spill_st_1comp = spill_st;
      spill_st_1comp.burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4);
      assert(pco_volcanic_encode_dma(&spill_st_1comp, re) == 4U &&
             re[0] == 0x0004844eU && re[1] == 0x0010121cU &&
             re[2] == 0x008003f0U && re[3] == 0x83000004U);

      /* Retest #47 dma_spill_const1 16-dw canary: DMA.ST [sh4:sh5 + r1] <- r0 (4B). */
      struct pco_volcanic_dma spill_st_const1 = spill_st_1comp;
      spill_st_const1.data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
      assert(pco_volcanic_encode_dma(&spill_st_const1, re) == 4U &&
             re[0] == 0x0004844eU && re[1] == 0x00101218U &&
             re[2] == 0x008003f0U && re[3] == 0x83000004U);
      spill_st_const1.cache_bypass = true;
      spill_st_const1.cache_coherent = true;
      assert(pco_volcanic_encode_dma(&spill_st_const1, re) == 4U &&
             re[0] == 0x0004844eU && re[1] == 0x00101218U &&
             re[2] == 0x008003f0U && re[3] == 0x8f000004U);

      struct pco_volcanic_dma spill_ld = {
         .op = PCO_VOLCANIC_DMA_LD,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 1U,
         .fence_set = 1U,
         .fence_wait = 2U,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      assert(pco_volcanic_encode_dma(&spill_ld, re) == 4U &&
             re[0] == 0x0005894eU && re[1] == 0x0000121eU &&
             re[2] == 0x00800380U && re[3] == 0x83000004U);

      /* Legacy Retest #45 FLAT_ADDR_SPACE_LOCAL (0x00010000) W2[7]=1 STMOV/LDMOV
       * vectors (Error 395 USC_DESCHED_FENCE_SELF_WAIT fixed): 1-dw LIMM
       * sl0,#0x00010000 (0xc000019c), CTRL.NOP fw=1 (0x8000069c), STMOV W0 fw=0
       * (480b808a), and LDMOV D0 fw=0 (4003988a for r8, 4803988a for r1).
       */
      struct pco_volcanic_ctrl limm_flat = {
         .op = PCO_VOLCANIC_CTRL_LIMM,
         .bcc = 0U,
         .dst = 0U,
         .imm = 0x00010000U,
      };
      assert(pco_volcanic_encode_ctrl(&limm_flat, re) == 1U && re[0] == 0xc000019cU);
      struct pco_volcanic_ctrl nop_w0 = {
         .op = PCO_VOLCANIC_CTRL_NOP,
         .fence_wait = 1U,
      };
      assert(pco_volcanic_encode_ctrl(&nop_w0, re) == 1U && re[0] == 0x8000069cU);
      struct pco_volcanic_int iadd_r1_w0 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_0,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&iadd_r1_w0, re) == 2U &&
             re[0] == 0x11184020U && re[1] == 0x81902000U);

      struct pco_volcanic_mov m_stmov_flat_vi = {
         .mov_mode = PCO_VOLCANIC_MOV_STMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 1U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .cs_mem_en = true,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
         .bst_len = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3),
      };
      assert(pco_volcanic_encode_mov(&m_stmov_flat_vi, re) == 3U &&
             re[0] == 0x480b808aU && re[1] == 0x02080c08U && re[2] == 0x804000b0U);
      assert(pco_volcanic_decode_mov(re, 3U, &dec, &dlen) && dlen == 3U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_STMOV && dec.cs_mem_en &&
             dec.sf == 4U && dec.fence_set == 1U && dec.fence_wait == 0U &&
             dec.bst_len.bank == PCO_VOLCANIC_BANK_TEMP && dec.bst_len.index == 1U);

      struct pco_volcanic_mov m_stmov_flat_c1 = m_stmov_flat_vi;
      m_stmov_flat_c1.src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
      m_stmov_flat_c1.idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1);
      assert(pco_volcanic_encode_mov(&m_stmov_flat_c1, re) == 3U &&
             re[0] == 0x480b808aU && re[1] == 0x00000c08U && re[2] == 0x804000b0U);

      struct pco_volcanic_mov m_ldmov_flat_d0 = {
         .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 1U,
         .fence_set = 1U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .cs_mem_en = true,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .bst_len = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 8),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      };
      assert(pco_volcanic_encode_mov(&m_ldmov_flat_d0, re) == 3U &&
             re[0] == 0x4003988aU && re[1] == 0x00000809U && re[2] == 0x804000b0U);
      m_ldmov_flat_d0.bst_len = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1);
      assert(pco_volcanic_encode_mov(&m_ldmov_flat_d0, re) == 3U &&
             re[0] == 0x4803988aU && re[1] == 0x00000808U && re[2] == 0x804000b0U);
      assert(pco_volcanic_decode_mov(re, 3U, &dec, &dlen) && dlen == 3U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_LDMOV && dec.cs_mem_en &&
             dec.sf == 1U && dec.fence_set == 1U && dec.fence_wait == 0U &&
             dec.bst_len.bank == PCO_VOLCANIC_BANK_TEMP && dec.bst_len.index == 1U &&
             dec.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_addr.index == 0U &&
             dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 1U);

      /* Legacy W2[7]=0 Indexed Common Store IIDXREAD D0 rN <- cs[c+#0]
       * (.x/.y/.z, sf=1, fs=1, W2[7]=0 -> canonical 2-dw elided), opt-in
       * IIDXREAD W0 (1-dw 0xc008100a), and W2[7]=0 IIDXWRITE stubs
       * (iidxwrite_vi bst=3 & fenced iidxwrite_const1 Two-Fence ping-pong).
       */
      const struct {
         uint16_t dst_r;
         uint16_t cs_idx;
         uint32_t w0, w1;
      } iidxread_d0_vecs[3] = {
         { 0U, 0U, 0x4000180aU, 0x80000808U },
         { 1U, 1U, 0x40041a0aU, 0x80000808U },
         { 2U, 2U, 0x40401c0aU, 0x80000808U },
      };
      for (unsigned c = 0U; c < ARRAY_SIZE(iidxread_d0_vecs); c++) {
         struct pco_volcanic_mov m_ir = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 1U,
            .fence_set = 1U,
            .fence_wait = 0U,
            .elem_size = 0U,
            .cs_mem_en = false,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, iidxread_d0_vecs[c].dst_r),
            .src = pco_vreg(PCO_VOLCANIC_BANK_CS, iidxread_d0_vecs[c].cs_idx),
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         assert(pco_volcanic_encode_mov(&m_ir, re) == 2U &&
                re[0] == iidxread_d0_vecs[c].w0 && re[1] == iidxread_d0_vecs[c].w1);
         assert(pco_volcanic_decode_mov(re, 2U, &dec, &dlen) && dlen == 2U);
         assert(dec.mov_mode == PCO_VOLCANIC_MOV_LDMOV && !dec.cs_mem_en &&
                dec.sf == 1U && dec.fence_set == 1U && dec.fence_wait == 0U &&
                dec.dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                dec.dst.index == iidxread_d0_vecs[c].dst_r &&
                dec.src.bank == PCO_VOLCANIC_BANK_CS &&
                dec.src.index == iidxread_d0_vecs[c].cs_idx &&
                dec.bst_len.bank == PCO_VOLCANIC_BANK_IMM &&
                dec.bst_len.index == 0U);
      }
      struct pco_volcanic_mov m_ir_w0 = {
         .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 0U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .cs_mem_en = false,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_CS, 0),
         .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      };
      assert(pco_volcanic_encode_mov(&m_ir_w0, re) == 1U && re[0] == 0xc008100aU);
      assert(pco_volcanic_decode_mov(re, 1U, &dec, &dlen) && dlen == 1U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_LDMOV && !dec.cs_mem_en &&
             dec.sf == 4U && dec.fence_set == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_CS && dec.src.index == 0U);

      struct pco_volcanic_mov m_iw_vi = {
         .mov_mode = PCO_VOLCANIC_MOV_STMOV,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 4U,
         .fence_set = 1U,
         .fence_wait = 0U,
         .elem_size = 0U,
         .cs_mem_en = false,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_CS, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
         .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3),
      };
      assert(pco_volcanic_encode_mov(&m_iw_vi, re) == 2U &&
             re[0] == 0x0008008aU && re[1] == 0x82080c08U);
      assert(pco_volcanic_decode_mov(re, 2U, &dec, &dlen) && dlen == 2U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_STMOV && !dec.cs_mem_en &&
             dec.sf == 4U && dec.fence_set == 1U && dec.fence_wait == 0U &&
             dec.dst.bank == PCO_VOLCANIC_BANK_CS && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_VI && dec.src.index == 0U &&
             dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 3U);

      struct pco_volcanic_mov m_iw_c1 = m_iw_vi;
      m_iw_c1.sf = 5U;
      m_iw_c1.fence_wait = 1U;
      m_iw_c1.src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
      m_iw_c1.idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1);
      assert(pco_volcanic_encode_mov(&m_iw_c1, re) == 2U &&
             re[0] == 0x0018088aU && re[1] == 0x80000c08U);
      assert(pco_volcanic_decode_mov(re, 2U, &dec, &dlen) && dlen == 2U);
      assert(dec.mov_mode == PCO_VOLCANIC_MOV_STMOV && !dec.cs_mem_en &&
             dec.sf == 5U && dec.fence_set == 1U && dec.fence_wait == 1U &&
             dec.dst.bank == PCO_VOLCANIC_BANK_CS && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_TEMP && dec.src.index == 0U &&
             dec.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && dec.idx_mod.index == 1U);

      /* Legacy W2[7]=1 flat-local LDMOV D0 rN <- [r0+4*c] (.x/.y/.z, sf=1, fs=1, W2[7]=1). */
      const struct {
         uint16_t dst_r;
         uint16_t byte_off;
         uint32_t w0, w1, w2;
      } ldmov_d0_vecs[5] = {
         { 0U, 0U, 0x4000188aU, 0x00000808U, 0x804000b0U },
         { 0U, 4U, 0x5000188aU, 0x00000808U, 0x804000b0U },
         { 0U, 8U, 0x4000188aU, 0x00000809U, 0x804000b0U },
         { 1U, 4U, 0x50001a8aU, 0x00000808U, 0x804000b0U },
         { 2U, 8U, 0x40001c8aU, 0x00000809U, 0x804000b0U },
      };
      for (unsigned c = 0U; c < ARRAY_SIZE(ldmov_d0_vecs); c++) {
         struct pco_volcanic_mov m_ld = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 1U,
            .fence_set = 1U,
            .fence_wait = 0U,
            .elem_size = 0U,
            .cs_mem_en = true,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, ldmov_d0_vecs[c].dst_r),
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, ldmov_d0_vecs[c].byte_off),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         assert(pco_volcanic_encode_mov(&m_ld, re) == 3U &&
                re[0] == ldmov_d0_vecs[c].w0 && re[1] == ldmov_d0_vecs[c].w1 &&
                re[2] == ldmov_d0_vecs[c].w2);
         assert(pco_volcanic_decode_mov(re, 3U, &dec, &dlen) && dlen == 3U);
         assert(dec.mov_mode == PCO_VOLCANIC_MOV_LDMOV && dec.cs_mem_en &&
                dec.sf == 1U && dec.fence_set == 1U && dec.fence_wait == 0U &&
                dec.dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                dec.dst.index == ldmov_d0_vecs[c].dst_r &&
                dec.bst_len.bank == PCO_VOLCANIC_BANK_IMM &&
                dec.bst_len.index == ldmov_d0_vecs[c].byte_off);
      }

      /* Bank 9 CS direct Main Compute read r0 <- cs{0,1,2}. */
      const uint32_t cs_read_w0[3] = { 0xc00b804aU, 0xc00f804aU, 0xc04b804aU };
      for (unsigned c = 0U; c < 3U; c++) {
         struct pco_volcanic_mov m_rd = m_cs;
         m_rd.src = pco_vreg(PCO_VOLCANIC_BANK_CS, (uint16_t)c);
         assert(pco_volcanic_encode_mov(&m_rd, re) == 1U && re[0] == cs_read_w0[c]);
      }

      struct pco_volcanic_ctrl end_coeff = {
         .op = PCO_VOLCANIC_CTRL_END,
         .fence_wait = 1U,
      };
      assert(pco_volcanic_encode_ctrl(&end_coeff, re) == 1U && re[0] == 0x8000071cU);

      /* Desched-Fence D0 ISA_MOV r0 = cf0 (sf=1, fs=1, fw=0): exact 2-dw 0x4003a8ca 0x80000808. */
      struct pco_volcanic_mov m_cf_d0 = m_cf_w0;
      m_cf_d0.sf = 1U;
      m_cf_d0.fence_set = 1U;
      assert(pco_volcanic_encode_mov(&m_cf_d0, re) == 2U &&
             re[0] == 0x4003a8caU && re[1] == 0x80000808U);
      assert(pco_volcanic_decode_mov(re, 2U, &dec, &dlen) && dlen == 2U);
      assert(dec.sf == 1U && dec.fence_set == 1U && dec.fence_wait == 0U &&
             dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec.dst.index == 0U &&
             dec.src.bank == PCO_VOLCANIC_BANK_CF && dec.src.index == 0U);

      /* Pre-verified reg_dump / reg_dump_cs W0 MOV vectors (r1 = cf0..2 / cs0..2). */
      const struct {
         enum pco_volcanic_bank bank;
         uint16_t idx;
         uint32_t expected_w0;
      } mov_probe_vecs[] = {
         { PCO_VOLCANIC_BANK_CF, 0U, 0xc00ba2caU },
         { PCO_VOLCANIC_BANK_CF, 1U, 0xc00fa2caU },
         { PCO_VOLCANIC_BANK_CF, 2U, 0xc04ba2caU },
         { PCO_VOLCANIC_BANK_CS, 0U, 0xc00b824aU },
         { PCO_VOLCANIC_BANK_CS, 1U, 0xc00f824aU },
         { PCO_VOLCANIC_BANK_CS, 2U, 0xc04b824aU },
      };
      for (unsigned k = 0U; k < ARRAY_SIZE(mov_probe_vecs); ++k) {
         struct pco_volcanic_mov mp = m_cs;
         mp.dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1);
         mp.src = pco_vreg(mov_probe_vecs[k].bank, mov_probe_vecs[k].idx);
         assert(pco_volcanic_encode_mov(&mp, re) == 1U &&
                re[0] == mov_probe_vecs[k].expected_w0);
      }

      /* Consumer of Wait-Fence W0 MOV r0=cs0: INT.IMUL r0 = r0 * sl12 with fw=1
       * -> exact 3-dw 30102020 03980005 840c0e98.
       */
      struct pco_volcanic_int imul_fw1 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_NONE,
         .fence_wait = 1U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 12),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&imul_fw1, re) == 3U);
      assert(re[0] == 0x30102020U && re[1] == 0x03980005U && re[2] == 0x840c0e98U);

      /* FOP.FADD r2 = r1 + 1.0f with fw=0, sf=W0 (consumer of Desched-Fence DMA.LD):
       * Volcanic FOP.FADD takes (src0, src2) with src1=sc0 -> 1-dw 0x8481e64f.
       */
      struct pco_volcanic_fop fadd_fw0 = {
         .op = PCO_VOLCANIC_FOP_FADD,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_0,
         .fence_wait = 0U,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      struct pco_volcanic_fop fadd_dec;
      assert(pco_volcanic_encode_fop(&fadd_fw0, re) == 1U && re[0] == 0x8481e64fU);
      const uint32_t fadd_2dw[2] = { 0x0481e64fU, 0x80400808U };
      assert(pco_volcanic_decode_fop(fadd_2dw, 2U, &fadd_dec, &dlen) && dlen == 2U);
      assert(fadd_dec.op == PCO_VOLCANIC_FOP_FADD && fadd_dec.fence_wait == 0U &&
             fadd_dec.sf == PCO_VOLCANIC_SF_0 &&
             fadd_dec.dst0.bank == PCO_VOLCANIC_BANK_TEMP && fadd_dec.dst0.index == 2U &&
             fadd_dec.src0.bank == PCO_VOLCANIC_BANK_TEMP && fadd_dec.src0.index == 1U &&
             fadd_dec.src1.bank == PCO_VOLCANIC_BANK_SC && fadd_dec.src1.index == 0U &&
             fadd_dec.src2.bank == PCO_VOLCANIC_BANK_SC && fadd_dec.src2.index == 1U);
   }

   /* 6. Shipping DXT-48-1536 DMA LD & ST vectors + all 11 ATOM32 ops + SH alignment. */
   {
      const uint32_t dma_ld[4] = { 0x0005834eU, 0x5808021eU, 0x01000380U, 0x83000004U };
      const uint32_t dma_st[4] = { 0x040445ceU, 0x18080218U, 0x010003f0U, 0x83000004U };
      struct pco_volcanic_dma d;
      unsigned dlen = 0;
      uint32_t re[4] = { 0 };

      assert(pco_volcanic_decode_dma(dma_ld, 4, &d, &dlen) && dlen == 4U);
      assert(d.op == PCO_VOLCANIC_DMA_LD);
      assert(d.addr_base.bank == PCO_VOLCANIC_BANK_TEMP && d.addr_base.index == 0U);
      assert(d.dst.bank == PCO_VOLCANIC_BANK_TEMP && d.dst.index == 2U);
      assert(d.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM && d.burst_bytes.index == 8U);
      assert(d.stride_src.bank == PCO_VOLCANIC_BANK_IMM && d.stride_src.index == 1U);
      assert(pco_volcanic_encode_dma(&d, re) == 4U);
      assert(memcmp(re, dma_ld, sizeof(dma_ld)) == 0);

      assert(pco_volcanic_decode_dma(dma_st, 4, &d, &dlen) && dlen == 4U);
      assert(d.op == PCO_VOLCANIC_DMA_ST);
      assert(d.addr_base.bank == PCO_VOLCANIC_BANK_TEMP && d.addr_base.index == 0U);
      assert(d.data.bank == PCO_VOLCANIC_BANK_TEMP && d.data.index == 2U);
      assert(d.dst.bank == PCO_VOLCANIC_BANK_NONE);
      assert(pco_volcanic_encode_dma(&d, re) == 4U);
      assert(memcmp(re, dma_st, sizeof(dma_st)) == 0);

      /* Odd SH alignment for 64-bit BDA base pair must be rejected. */
      struct pco_volcanic_dma odd_sh = d;
      odd_sh.addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 1);
      assert(pco_volcanic_encode_dma(&odd_sh, re) == 0U);
      odd_sh.addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 2);
      assert(pco_volcanic_encode_dma(&odd_sh, re) > 0U);

      /* Native SH-base + TEMP-offset uncached coherent DMA.ST (Wait-Fence sf=4, fs=0)
       * and DMA.LD (Desched-Fence sf=1, fs=1, fw=0) vectors.
       */
      const struct {
         enum pco_volcanic_dma_op op;
         uint16_t off_r;
         uint16_t reg_r;
         uint32_t w[4];
      } sh_dma_vecs[] = {
         { PCO_VOLCANIC_DMA_ST, 0, 2, { 0x0404044eU, 0x00000218U, 0x008003f0U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_ST, 3, 2, { 0x0404044eU, 0x00300218U, 0x008003f0U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_ST, 0, 4, { 0x0804044eU, 0x00000218U, 0x008003f0U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_ST, 3, 4, { 0x0804044eU, 0x00300218U, 0x008003f0U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_LD, 0, 1, { 0x0005094eU, 0x2000021eU, 0x00800380U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_LD, 1, 1, { 0x0005094eU, 0x2010021eU, 0x00800380U, 0x8f000004U } },
         { PCO_VOLCANIC_DMA_LD, 3, 1, { 0x0005094eU, 0x2030021eU, 0x00800380U, 0x8f000004U } },
      };
      for (unsigned k = 0; k < ARRAY_SIZE(sh_dma_vecs); ++k) {
         bool is_ld = (sh_dma_vecs[k].op == PCO_VOLCANIC_DMA_LD);
         struct pco_volcanic_dma sd = {
            .op = sh_dma_vecs[k].op,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = is_ld ? 1U : 4U,
            .fence_set = is_ld ? 1U : 0U,
            .fence_wait = 0U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = is_ld ? pco_vreg_none()
                          : pco_vreg(PCO_VOLCANIC_BANK_TEMP, sh_dma_vecs[k].reg_r),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, sh_dma_vecs[k].off_r),
            .dst = is_ld ? pco_vreg(PCO_VOLCANIC_BANK_TEMP, sh_dma_vecs[k].reg_r)
                         : pco_vreg_none(),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         assert(pco_volcanic_encode_dma(&sd, re) == 4U);
         assert(memcmp(re, sh_dma_vecs[k].w, sizeof(sh_dma_vecs[k].w)) == 0);
      }

      /* All 11 ATOM32 operations round-trip. */
      for (unsigned aop = PCO_VOLCANIC_ATOM_ADD; aop <= PCO_VOLCANIC_ATOM_XOR; ++aop) {
         struct pco_volcanic_dma at = {
            .op = PCO_VOLCANIC_DMA_ATOM32,
            .atomop = (enum pco_volcanic_dma_atomop)aop,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 4,
            .fence_set = 0,
            .cache_coherent = true,
            .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4),
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, aop == PCO_VOLCANIC_ATOM_CMPXCHG ? 8 : 4),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         unsigned elen = pco_volcanic_encode_dma(&at, re);
         assert(elen >= 1U && elen <= 4U);
         assert(pco_volcanic_decode_dma(re, elen, &d, &dlen) && dlen == elen);
         assert(d.op == PCO_VOLCANIC_DMA_ATOM32 && d.atomop == aop && d.cache_coherent);
      }
   }

   /* 7. BIT (0x38 shipping 16-bit LUT round-trip & decode), AF32 + BRN73233, COND, EMI, ITR, PSB. */
   {
      uint32_t re[4] = { 0 };
      unsigned dlen = 0;

      struct pco_volcanic_bit b_in = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .tst_op0 = 2,
         .src_sel = 3,
         .lut = 0xccccU,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      unsigned elen = pco_volcanic_encode_bit(&b_in, re);
      struct pco_volcanic_bit b_out;
      assert(elen > 0 && pco_volcanic_decode_bit(re, elen, &b_out, &dlen) && dlen == elen);
      assert(b_out.lut == 0xccccU && b_out.dst0.index == 3);
      assert(b_out.mask_en && b_out.tst_op0 == 2U && b_out.src_sel == 3U);

      /* Shipping unconditional CTRL.LIMM (bcc=1, W1[10]=1, sl0=128 -> 2-dw
       * 0000019c 80000480; min_words=3 -> 0000019c 00000480 80000000).
       */
      struct pco_volcanic_ctrl limm_sl0 = {
         .op = PCO_VOLCANIC_CTRL_LIMM,
         .bcc = 1,
         .dst = 0,
         .imm = 128U,
      };
      assert(pco_volcanic_encode_ctrl(&limm_sl0, re) == 2U);
      assert(re[0] == 0x0000019cU && re[1] == 0x80000480U);
      limm_sl0.min_words = 3U;
      assert(pco_volcanic_encode_ctrl(&limm_sl0, re) == 3U);
      assert(re[0] == 0x0000019cU && re[1] == 0x00000480U && re[2] == 0x80000000U);
      assert(pco_volcanic_sc_table[46] == 0x00000008U);

      struct pco_volcanic_ctrl limm_in = {
         .op = PCO_VOLCANIC_CTRL_LIMM,
         .bcc = 1,
         .dst = 12,
         .imm = 128U,
      };
      assert(pco_volcanic_encode_ctrl(&limm_in, re) == 3U);
      assert(re[0] == 0x0000019cU && re[1] == 0x00000480U && re[2] == 0x80000003U);

      /* Compact 2-dw INT.IMUL r0 = r0 * sl0 (fw=0, sf=W0): 10102020 81982005. */
      struct pco_volcanic_int imul_sl0 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_0,
         .fence_wait = 0U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .pred_out_en = false,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      assert(pco_volcanic_encode_int(&imul_sl0, re) == 2U);
      assert(re[0] == 0x10102020U && re[1] == 0x81982005U);

      /* Retest #50: SC sub-byte U8 lookup (128 -> SC[1].b2) and exact shipping
       * 4-dw INT.IMUL r0 = r0 * SC[1].b2 (10102020 01902400 040c0a98 80008000).
       */
      uint16_t u8_sc = 0U;
      uint8_t u8_el = 0U;
      assert(pco_volcanic_sc_lookup_u8(128U, &u8_sc, &u8_el));
      assert(u8_sc == 1U && u8_el == 2U);
      assert(!pco_volcanic_sc_lookup_u8(256U, &u8_sc, &u8_el));
      struct pco_volcanic_int imul_sc1b2 = imul_sl0;
      imul_sc1b2.src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc);
      imul_sc1b2.src2_fmt = PCO_VOLCANIC_INT_FMT_U8;
      imul_sc1b2.src2_elem = u8_el;
      assert(pco_volcanic_encode_int(&imul_sc1b2, re) == 4U);
      assert(re[0] == 0x10102020U && re[1] == 0x01902400U &&
             re[2] == 0x040c0a98U && re[3] == 0x80008000U);

      const uint32_t bit38_vec[2] = { 0x00069278U, 0xa5b608a0U };
      assert(pco_volcanic_decode_bit(bit38_vec, 2, &b_out, &dlen) && dlen == 2U);

      /* BRN73233: AF32 FSIN/FCOS must reject abs/neg modifiers. */
      struct pco_volcanic_af32 af = {
         .op = PCO_VOLCANIC_AF32_FSIN,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 1U,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst_fmt = PCO_VOLCANIC_AF32_DST_F32,
         .src_neg = true,
      };
      assert(pco_volcanic_encode_af32(&af, re) == 0U);
      af.src_neg = false;
      /* ISA_AF32 is strictly Desched-Fenced (D0 = SF_1 only); forbid SF_NONE/SF_0/SF_ALT. */
      af.sf = PCO_VOLCANIC_SF_NONE;
      assert(pco_volcanic_encode_af32(&af, re) == 0U);
      af.sf = PCO_VOLCANIC_SF_0;
      assert(pco_volcanic_encode_af32(&af, re) == 0U);
      af.sf = PCO_VOLCANIC_SF_ALT;
      assert(pco_volcanic_encode_af32(&af, re) == 0U);
      af.sf = PCO_VOLCANIC_SF_1;
      elen = pco_volcanic_encode_af32(&af, re);
      struct pco_volcanic_af32 af_out;
      assert(elen > 0 && pco_volcanic_decode_af32(re, elen, &af_out, &dlen) &&
             af_out.op == PCO_VOLCANIC_AF32_FSIN && af_out.sf == PCO_VOLCANIC_SF_1 &&
             af_out.fence_set == 1U && af_out.dst_fmt == PCO_VOLCANIC_AF32_DST_F32);
      /* AF32 F32 dst_fmt is 0 ({W0[18]=0, W1[12]=0}); fence_set=1 sets W0[21]. */
      assert((re[0] & (1U << 21)) != 0U);
      assert((re[0] & (1U << 18)) == 0U && (elen < 2U || (re[1] & (1U << 12)) == 0U));

      /* COND round-trip (matches Volcanic DXT-48-1536 CNDST 0x8001505e & CNDEND 0x8000109e). */
      struct pco_volcanic_cond cnd_in = {
         .op = PCO_VOLCANIC_COND_CNDST,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .cc2 = 3,
         .sf = 4,
         .p0 = 1,
         .neg0 = true,
         .adj = 0,
      };
      elen = pco_volcanic_encode_cond(&cnd_in, re);
      struct pco_volcanic_cond cnd_out;
      assert(elen == 1U && re[0] == 0x8001505eU);
      assert(pco_volcanic_decode_cond(re, elen, &cnd_out, &dlen));
      assert(cnd_out.op == PCO_VOLCANIC_COND_CNDST && cnd_out.cc2 == 3U &&
             cnd_out.neg0 && cnd_out.p0 == 1U && cnd_out.adj == 0U);

      struct pco_volcanic_cond cnd_end = {
         .op = PCO_VOLCANIC_COND_CNDEND,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .cc2 = 0,
         .sf = 4,
         .p0 = 1,
         .adj = 0,
      };
      assert(pco_volcanic_encode_cond(&cnd_end, re) == 1U && re[0] == 0x8000109eU);

      /* Shipping ITR (0xa000804c -> cnt=2), PSB_WR (0x80006e6a), PSB_RD (0x802000ac). */
      const uint32_t itr_vec[1] = { 0xa000804cU };
      struct pco_volcanic_itr itr;
      assert(pco_volcanic_decode_itr(itr_vec, 1, &itr, &dlen) && dlen == 1U && itr.count == 2U);
      assert(pco_volcanic_encode_itr(&itr, re) == 1U && re[0] == itr_vec[0]);

      /* G4-B.1 non-perspective FITR 1-dw elision (shipping parity):
       * W2[3:2]=0 requires w_coeff=CF0 (not NONE); NONE stays 3-dw. */
      const uint32_t fitr_vec[1] = { 0xa000880cU };
      struct pco_volcanic_itr fitr;
      assert(pco_volcanic_decode_itr(fitr_vec, 1, &fitr, &dlen) && dlen == 1U && fitr.count == 4U);
      assert(fitr.w_coeff.bank == PCO_VOLCANIC_BANK_CF && fitr.w_coeff.index == 0U);
      assert(pco_volcanic_encode_itr(&fitr, re) == 1U && re[0] == fitr_vec[0]);
      fitr.w_coeff = pco_vreg_none();
      assert(pco_volcanic_encode_itr(&fitr, re) == 3U);

      /* G4-B.2 SMP 3-dw fixture (Packet 51: dmn W1[23:22], lodm {W0[23],W1[25]},
       * chan {W0[29],W0[13]}=3 RGBA, sb_mode W2[20:18]=3 NONE, fcnorm W1[30]):
       * EXEC, SF1, wait=1, set=0, img=sh0, smp=sh8, coord=r4, dst=r8, dmn=2D. */
      const struct pco_volcanic_smp smp_in = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_wait = 1U,
         .fence_set = 0U,
         .dmn = 1U,
         .lodm = 3U,
         .chan = 3U,
         .sb_mode = 3U,
         .fcnorm = true,
         .img_base = { PCO_VOLCANIC_BANK_SH, 0U },
         .smp_base = { PCO_VOLCANIC_BANK_SH, 8U },
         .coord = { PCO_VOLCANIC_BANK_TEMP, 4U },
         .dst = { PCO_VOLCANIC_BANK_TEMP, 8U },
         .lod = { PCO_VOLCANIC_BANK_NONE, 0U },
         .lod_mode = 3U,
      };
      uint32_t smp_out[4] = { 0 };
      assert(pco_volcanic_encode_smp(&smp_in, smp_out) == 3U);
      assert(smp_out[0] == 0x3384343eU && smp_out[1] == 0x42400010U &&
             smp_out[2] == 0x800c0100U);
      assert(((smp_out[1] >> 30) & 1U) == 1U); /* W1[30]=1 fcnorm */
      assert(((smp_out[1] >> 22) & 3U) == 1U); /* W1[23:22]=1 2D */
      assert(((smp_out[0] >> 23) & 1U) == 1U && ((smp_out[1] >> 25) & 1U) == 1U); /* lodm=3 NORMAL */
      assert(((smp_out[0] >> 13) & 1U) == 1U && ((smp_out[0] >> 29) & 1U) == 1U); /* chan=3 RGBA */
      assert(((smp_out[2] >> 18) & 7U) == 3U); /* W2[20:18]=3 NONE */
      struct pco_volcanic_smp smp_dec;
      assert(pco_volcanic_decode_smp(smp_out, 3U, &smp_dec, &dlen) && dlen == 3U);
      assert(smp_dec.cc == PCO_VOLCANIC_CC_EXEC_MASK && smp_dec.sf == PCO_VOLCANIC_SF_1);
      assert(smp_dec.fence_wait == 1U && smp_dec.fence_set == 0U);
      assert(smp_dec.dmn == 1U && smp_dec.lodm == 3U && smp_dec.chan == 3U &&
             smp_dec.sb_mode == 3U && smp_dec.fcnorm);
      assert(smp_dec.img_base.bank == PCO_VOLCANIC_BANK_SH && smp_dec.img_base.index == 0U);
      assert(smp_dec.smp_base.bank == PCO_VOLCANIC_BANK_SH && smp_dec.smp_base.index == 8U);
      assert(smp_dec.coord.bank == PCO_VOLCANIC_BANK_TEMP && smp_dec.coord.index == 4U);
      assert(smp_dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && smp_dec.dst.index == 8U);
      assert(smp_dec.lod.bank == PCO_VOLCANIC_BANK_NONE && smp_dec.lod_mode == 3U);
      uint32_t smp_rt[4] = { 0 };
      assert(pco_volcanic_encode_smp(&smp_dec, smp_rt) == 3U);
      assert(smp_rt[0] == smp_out[0] && smp_rt[1] == smp_out[1] &&
             smp_rt[2] == smp_out[2]);

      /* Packet 54: explicit-LOD REPLACE with scalar SH lod (sh4), raw 1-dw,
       * img_off[0]=1 (+0x20), plus nncoords+pplod and int_coords+lod_imm_zero.
       */
      {
         struct pco_volcanic_smp smp_ref = {
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_wait = 1U,
            .fence_set = 0U,
            .dmn = 1U,
            .lodm = 1U,
            .chan = 0U,
            .sb_mode = 3U,
            .fcnorm = false,
            .img_base = { PCO_VOLCANIC_BANK_SH, 0U },
            .smp_base = { PCO_VOLCANIC_BANK_SH, 0U },
            .coord = { PCO_VOLCANIC_BANK_TEMP, 0U },
            .dst = { PCO_VOLCANIC_BANK_TEMP, 0U },
            .lod = { PCO_VOLCANIC_BANK_SH, 4U },
            .img_off = { 1U, 0U, 0U, 0U },
         };
         uint32_t ref_out[4] = { 0 };
         assert(pco_volcanic_encode_smp(&smp_ref, ref_out) == 3U);
         assert(ref_out[0] == 0x1000103eU && ref_out[1] == 0x02400800U &&
                ref_out[2] == 0x800c0110U);
         struct pco_volcanic_smp ref_dec;
         assert(pco_volcanic_decode_smp(ref_out, 3U, &ref_dec, &dlen) &&
                dlen == 3U);
         assert(ref_dec.lodm == 1U && ref_dec.chan == 0U && !ref_dec.fcnorm &&
                ref_dec.lod.bank == PCO_VOLCANIC_BANK_SH &&
                ref_dec.lod.index == 4U && ref_dec.img_off[0] == 1U);

         struct pco_volcanic_smp smp_txf = smp_in;
         smp_txf.lodm = 1U;
         smp_txf.nncoords = true;
         smp_txf.pplod = true;
         smp_txf.lod = pco_vreg_none();
         uint32_t txf_out[4] = { 0 };
         assert(pco_volcanic_encode_smp(&smp_txf, txf_out) == 3U);
         assert(((txf_out[0] >> 23) & 1U) == 0U && ((txf_out[1] >> 25) & 1U) == 1U);
         assert(((txf_out[0] >> 24) & 3U) == 3U);
         assert(((txf_out[2] >> 25) & 1U) == 1U &&
                ((txf_out[2] >> 12) & 1U) == 1U &&
                ((txf_out[2] >> 14) & 1U) == 0U);
         struct pco_volcanic_smp txf_dec;
         assert(pco_volcanic_decode_smp(txf_out, 3U, &txf_dec, &dlen) &&
                dlen == 3U && txf_dec.lodm == 1U && txf_dec.nncoords &&
                txf_dec.pplod && !txf_dec.proj && !txf_dec.int_coords &&
                txf_dec.lod.bank == PCO_VOLCANIC_BANK_NONE);

         struct pco_volcanic_smp smp_proj = smp_in;
         smp_proj.lodm = 3U;
         smp_proj.proj = true;
         smp_proj.int_coords = true;
         smp_proj.lod = pco_vreg_none();
         uint32_t proj_out[4] = { 0 };
         assert(pco_volcanic_encode_smp(&smp_proj, proj_out) == 3U);
         assert(((proj_out[1] >> 27) & 1U) == 1U &&
                ((proj_out[2] >> 14) & 1U) == 1U &&
                ((proj_out[2] >> 12) & 1U) == 0U);
         struct pco_volcanic_smp proj_dec;
         assert(pco_volcanic_decode_smp(proj_out, 3U, &proj_dec, &dlen) &&
                dlen == 3U && proj_dec.int_coords && proj_dec.proj &&
                !proj_dec.pplod);

         /* Hardware-invalid TEMP lod must fail closed in encoder. */
         struct pco_volcanic_smp smp_bad = smp_ref;
         smp_bad.lod = (struct pco_volcanic_reg){ PCO_VOLCANIC_BANK_TEMP, 2U };
         assert(pco_volcanic_encode_smp(&smp_bad, ref_out) == 0U);
      }

      /* Packet 50: vemit_smp must not self-wait on D0 (W1[5]=dfw bit0).
       * sf=D0 (W0[28]=1) with fence_set=0 emits dfw=0; the D0 drain is
       * the 2-dw CTRL.NOP 0000029c 80040000 (fence_set=1), after which
       * active_wf is 0 so the consumer FMUL emits with fw=0 (W1[23:24]=0).
       */
      {
         struct pco_volcanic_smp smp_d0 = smp_in;
         smp_d0.fence_wait = 0U;
         smp_d0.fence_set = 0U;
         uint32_t d0_out[4] = { 0 };
         assert(pco_volcanic_encode_smp(&smp_d0, d0_out) == 3U);
         assert(((d0_out[0] >> 28) & 1U) == 1U); /* sf=D0 */
         assert(((d0_out[1] >> 5) & 1U) == 0U);  /* dfw=0, no self-wait */
         struct pco_volcanic_smp d0_dec;
         assert(pco_volcanic_decode_smp(d0_out, 3U, &d0_dec, &dlen) &&
                d0_dec.fence_set == 0U);
         /* Discriminator: fence_set=1 would set W1[5] (the deadlock). */
         smp_d0.fence_set = 1U;
         assert(pco_volcanic_encode_smp(&smp_d0, d0_out) == 3U);
         assert(((d0_out[1] >> 5) & 1U) == 1U);

         uint32_t ctrl_out[4] = { 0 };
         assert(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                        .op = PCO_VOLCANIC_CTRL_NOP,
                        .fence_set = 1U,
                     }, ctrl_out) == 2U);
         assert(ctrl_out[0] == 0x0000029cU && ctrl_out[1] == 0x80040000U);

         /* Consumer FMUL fw=0: FOP fence_wait lives in W1[23:24]. */
         struct pco_volcanic_fop fmul = { 0 };
         const uint32_t fmul_vec[2] = { 0x0490868dU, 0x80440a08U };
         unsigned fmul_len = 0U;
         assert(pco_volcanic_decode_fop(fmul_vec, 2U, &fmul, &fmul_len) &&
                fmul_len == 2U && fmul.op == PCO_VOLCANIC_FOP_FMUL);
         assert(fmul.fence_wait == 0U);
         uint32_t fmul_out[4] = { 0 };
         assert(pco_volcanic_encode_fop(&fmul, fmul_out) > 0U);
         assert(((fmul_out[1] >> 23) & 3U) == 0U);
         fmul.fence_wait = 1U;
         assert(pco_volcanic_encode_fop(&fmul, fmul_out) > 0U);
         assert(((fmul_out[1] >> 23) & 1U) == 1U);
      }

      const uint32_t psbwr_vec[1] = { 0x80006e6aU };
      struct pco_volcanic_psb_wr pwr, pwr_dec;
      assert(pco_volcanic_decode_psb_wr(psbwr_vec, 1, &pwr, &dlen) && dlen == 1U);
      elen = pco_volcanic_encode_psb_wr(&pwr, re);
      assert(elen >= 1U && elen <= 3U);
      assert(pco_volcanic_decode_psb_wr(re, elen, &pwr_dec, &dlen) && dlen == elen);
      assert(pwr_dec.pout == pwr.pout && pwr_dec.wr_mode == pwr.wr_mode &&
             pwr_dec.end_flag == pwr.end_flag &&
             pwr_dec.emit_tile_done == pwr.emit_tile_done);

      const uint32_t psbrd_vec[1] = { 0x802000acU };
      struct pco_volcanic_psb_rd prd;
      assert(pco_volcanic_decode_psb_rd(psbrd_vec, 1, &prd, &dlen) && dlen == 1U);
      assert(pco_volcanic_encode_psb_rd(&prd, re) == 1U && re[0] == psbrd_vec[0]);

      /* Shipping BIT_LUT16 (0x38): 0x00069278 0xa5b608a0 (lut=0x8888, mask_en=1, src_sel=3). */
      const uint32_t bit38_rt_vec[2] = { 0x00069278U, 0xa5b608a0U };
      struct pco_volcanic_bit b38;
      assert(pco_volcanic_decode_bit(bit38_rt_vec, 2, &b38, &dlen) && dlen == 2U);
      assert(b38.lut == 0x8888U && b38.mask_en && b38.src_sel == 3U &&
             b38.dst0.bank == PCO_VOLCANIC_BANK_TEMP && b38.dst0.index == 0U &&
             b38.dst1.bank == PCO_VOLCANIC_BANK_NONE);
      assert(pco_volcanic_encode_bit(&b38, re) == 2U &&
             re[0] == bit38_rt_vec[0] && re[1] == bit38_rt_vec[1]);

      /* Shipping predicated ISA_INT IADD.p0 (cc=P0 -> W2=0x840c0a9a): r4 = r4 + sc33(1). */
      struct pco_volcanic_int iadd_p0 = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .pred_out_en = false,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      struct pco_volcanic_int iadd_p0_dec;
      assert(pco_volcanic_encode_int(&iadd_p0, re) == 3U && re[2] == 0x840c0a9aU);
      assert(pco_volcanic_decode_int(re, 3U, &iadd_p0_dec, &dlen) && dlen == 3U);
      assert(iadd_p0_dec.cc == PCO_VOLCANIC_CC_P0 && iadd_p0_dec.dest_mask &&
             iadd_p0_dec.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
             iadd_p0_dec.dst0.bank == PCO_VOLCANIC_BANK_TEMP && iadd_p0_dec.dst0.index == 4U &&
             iadd_p0_dec.src1.bank == PCO_VOLCANIC_BANK_SC && iadd_p0_dec.src1.index == 33U);
   }
}

static void test_volcanic_half_to_float(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "native_f16_f32_casts");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = 128;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, tid, 2);
   nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, off, 0x10000), nir_imm_int(&b, 0));
   nir_def *raw = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
   nir_def *lo = nir_f2f32(&b, nir_u2u16(&b, raw));
   nir_def *hi = nir_f2f32(&b, nir_u2u16(&b, nir_ushr_imm(&b, raw, 16)));
   nir_def *added = nir_fadd(&b, lo, hi);
   nir_def *f16 = nir_f2f16(&b, nir_ffma(&b, lo, hi, added));
   nir_store_global_2x32(&b, nir_u2u32(&b, f16), addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, mem_ctx);
   assert(shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

   const uint32_t *words = (const uint32_t *)pco_shader_binary_data(shader);
   unsigned num_words = pco_shader_binary_size(shader) / sizeof(uint32_t);
   unsigned pos = 0;
   bool saw_f16_to_f32 = false;
   bool saw_high_to_f32 = false;
   bool saw_f32_to_f16 = false;
   bool saw_mixed_fmad = false;
   while (pos < num_words) {
      unsigned len = pco_volcanic_packet_len(words + pos, num_words - pos);
      assert(len > 0 && pos + len <= num_words);
      struct pco_volcanic_fop f;
      unsigned f_len = 0;
      if (pco_volcanic_decode_fop(words + pos, len, &f, &f_len)) {
         if (f.op == PCO_VOLCANIC_FOP_FMOV) {
            saw_f16_to_f32 |= f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F16_LO &&
                              f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32;
            saw_high_to_f32 |= f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F16_HI &&
                               f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32;
            saw_f32_to_f16 |= f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
                              f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F16_LO;
         } else if (f.op == PCO_VOLCANIC_FOP_FMAD) {
            saw_mixed_fmad |=
               ((f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16_LO &&
                 f.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16_HI) ||
                (f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16_HI &&
                 f.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16_LO)) &&
               f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
               f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32;
         }
      }
      pos += len;
   }
   assert(saw_f16_to_f32);
   assert(saw_high_to_f32);
   assert(saw_f32_to_f16);
   assert(saw_mixed_fmad);
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_flat_local(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_flat_local");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 2048;

   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *off = nir_ishl_imm(&b, tid, 4);
   nir_def *input = nir_vec2(&b, nir_iadd_imm(&b, off, 0x20000), nir_imm_int(&b, 0));
   nir_def *words_in = nir_load_global_2x32(&b, 4, 32, input, .align_mul = 16);
   nir_def *value = nir_bitcast_vector(&b, words_in, 16);
   nir_store_shared(&b, value, off, .write_mask = 0xff, .align_mul = 16);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *peer = nir_ixor(&b, off, nir_imm_int(&b, 16));
   nir_def *loaded = nir_load_shared(&b, 8, 16, peer, .align_mul = 16);
   nir_def *output = nir_vec2(&b, nir_iadd_imm(&b, off, 0x30000), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, nir_bitcast_vector(&b, loaded, 32), output,
                         .write_mask = 0xf, .align_mul = 16);

   pco_data data = { 0 };
   const char *option = "PVR_VOLCANIC_CS_SHMEM_MAX_BYTES";
   const char *previous = getenv(option);
   char *saved = previous ? strdup(previous) : NULL;
   assert(!previous || saved);
   assert(setenv(option, "2048", 1) == 0);
   pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
   assert((saved ? setenv(option, saved, 1) : unsetenv(option)) == 0);
   free(saved);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   assert(!data.cs.global_shmem);
   assert(data.common.uses.barriers);

   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned size = pco_shader_binary_size(shader) / sizeof(*words);
   bool saw_store = false, saw_barrier = false, saw_load = false;
   bool drained_store = false;
   for (unsigned off = 0; off < size; ) {
      unsigned len = pco_volcanic_packet_len(words + off, size - off);
      assert(len && len <= size - off);
      switch (pco_volcanic_classify_w0(words[off])) {
      case PCO_VOLCANIC_FAM_MOV: {
         struct pco_volcanic_mov mov;
         assert(pco_volcanic_decode_mov(words + off, len, &mov, NULL));
         if (!mov.cs_mem_en)
            break;
         assert(mov.bst_len.bank == PCO_VOLCANIC_BANK_TEMP);
         assert(mov.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && mov.idx_addr.index == 0);
         assert(mov.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && mov.idx_mod.index == 4);
         assert(mov.fence_set == 1 && mov.fence_wait == 0);
         if (mov.mov_mode == PCO_VOLCANIC_MOV_STMOV) {
            assert(!saw_barrier && mov.sf == 4 && mov.dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                   mov.dst.index == 0);
            saw_store = true;
            drained_store = false;
         } else {
            assert(saw_barrier && mov.mov_mode == PCO_VOLCANIC_MOV_LDMOV && mov.sf == 1 &&
                   mov.src.bank == PCO_VOLCANIC_BANK_TEMP && mov.src.index == 0);
            saw_load = true;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_CTRL: {
         struct pco_volcanic_ctrl ctrl;
         assert(pco_volcanic_decode_ctrl(words + off, len, &ctrl, NULL));
         if (saw_store && ctrl.op == PCO_VOLCANIC_CTRL_NOP && ctrl.fence_wait == 1)
            drained_store = true;
         if (ctrl.op == PCO_VOLCANIC_CTRL_WGBARRIER) {
            assert(saw_store && (drained_store || ctrl.fence_wait == 1));
            saw_barrier = true;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_DMA: {
         struct pco_volcanic_dma dma;
         assert(pco_volcanic_decode_dma(words + off, len, &dma, NULL));
         assert(dma.op == PCO_VOLCANIC_DMA_LD || dma.op == PCO_VOLCANIC_DMA_ST);
         break;
      }
      default:
         break;
      }
      off += len;
   }
   assert(saw_store && saw_barrier && saw_load);
   ralloc_free(b.shader);
}

struct volcanic_cs_shmem_scan {
   unsigned cs_stmov;
   unsigned cs_ldmov;
   unsigned wgbarrier;
   unsigned ap_barrier;
   unsigned ap_atom;
   unsigned dma_idf;
   unsigned dma_atom;
   unsigned dma_cmpxchg;
   unsigned ctrl_mutex;
};

static struct volcanic_cs_shmem_scan
scan_volcanic_cs_shmem_binary(const uint32_t *words, unsigned dword_count)
{
   struct volcanic_cs_shmem_scan scan = { 0 };
   for (unsigned off = 0; off < dword_count; ) {
      unsigned len = pco_volcanic_packet_len(words + off, dword_count - off);
      assert(len && len <= dword_count - off);
      switch (pco_volcanic_classify_w0(words[off])) {
      case PCO_VOLCANIC_FAM_MOV: {
         struct pco_volcanic_mov mov;
         assert(pco_volcanic_decode_mov(words + off, len, &mov, NULL));
         if (mov.cs_mem_en) {
            if (mov.mov_mode == PCO_VOLCANIC_MOV_STMOV)
               scan.cs_stmov++;
            else if (mov.mov_mode == PCO_VOLCANIC_MOV_LDMOV)
               scan.cs_ldmov++;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_CTRL: {
         struct pco_volcanic_ctrl ctrl;
         assert(pco_volcanic_decode_ctrl(words + off, len, &ctrl, NULL));
         if (ctrl.op == PCO_VOLCANIC_CTRL_WGBARRIER)
            scan.wgbarrier++;
         else if (ctrl.op == PCO_VOLCANIC_CTRL_MUTEX)
            scan.ctrl_mutex++;
         break;
      }
      case PCO_VOLCANIC_FAM_AP: {
         struct pco_volcanic_ap ap;
         assert(pco_volcanic_decode_ap(words + off, len, &ap, NULL));
         if (ap.op == 3 && ap.barrier_mode == 2 && ap.reinit &&
             ap.lm_off == PCO_VOLCANIC_CSF4_BARRIER_CS_REG)
            scan.ap_barrier++;
         else if (ap.barrier_mode == 0)
            scan.ap_atom++;
         break;
      }
      case PCO_VOLCANIC_FAM_DMA: {
         struct pco_volcanic_dma dma;
         assert(pco_volcanic_decode_dma(words + off, len, &dma, NULL));
         if (dma.op == PCO_VOLCANIC_DMA_IDF)
            scan.dma_idf++;
         if (dma.op == PCO_VOLCANIC_DMA_ATOM32 || dma.op == PCO_VOLCANIC_DMA_ATOM64)
            scan.dma_atom++;
         if (dma.op == PCO_VOLCANIC_DMA_ATOM32 && dma.atomop == PCO_VOLCANIC_ATOM_CMPXCHG)
            scan.dma_cmpxchg++;
         break;
      }
      default:
         break;
      }
      off += len;
   }
   return scan;
}

static void test_volcanic_descriptor_atomics(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "volcanic_descriptor_atomics");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   const glsl_type *type = glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
   nir_variable *img = nir_variable_create(b.shader, nir_var_image, type, "img");
   img->data.image.format = PIPE_FORMAT_R32_UINT;
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = nir_vec4(&b, nir_iand_imm(&b, lid, 15), nir_ushr_imm(&b, lid, 4),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *old = nir_image_deref_atomic(
      &b, 32, &nir_build_deref_var(&b, img)->def, coord, nir_imm_int(&b, 0),
      nir_imm_int(&b, 1), .image_dim = GLSL_SAMPLER_DIM_2D,
      .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_iadd);
   nir_def *index = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .binding = 1,
      .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 2, 32, index, .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   /* Every workgroup updates the same counter, without a coherent qualifier
    * or a consumer of the old value. Keep it separate from the CAS array.
    */
   nir_ssbo_atomic(&b, 32, desc, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                   .atomic_op = nir_atomic_op_iadd);
   nir_def *offset = nir_ishl_imm(&b, nir_iadd_imm(&b, lid, 1), 2);
   nir_ssbo_atomic_swap(&b, 32, desc, offset, old, lid,
                        .atomic_op = nir_atomic_op_cmpxchg, .access = ACCESS_COHERENT);

   pco_binding_data bindings[] = {
      { .used = true, .stride = 32, .tex_slot_offset = ~0U },
      { .used = true, .stride = 16 },
   };
   pco_data data = { 0 };
   data.common.desc_sets[0].used = true;
   data.common.desc_sets[0].binding_count = ARRAY_SIZE(bindings);
   data.common.desc_sets[0].bindings = bindings;
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count = 1;
   data.common.vtxins = 1;
   data.common.shareds = data.common.desc_sets[0].range.count = 12;
   bindings[0].range = (pco_range){ .count = 8, .stride = 8 };
   bindings[1].range = (pco_range){ .start = 8, .count = 4, .stride = 4 };
   pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_COMPUTE);

   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(shader);
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   const uint32_t *words = pco_shader_binary_data(shader);
   struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
      words, pco_shader_binary_size(shader) / sizeof(*words));
   assert(scan.dma_atom == 3 && scan.dma_cmpxchg == 1 && !scan.ctrl_mutex);

   /* The image add and both SSBO operations need coherent bypass on CSF5. */
   unsigned size = pco_shader_binary_size(shader) / sizeof(*words);
   for (unsigned off = 0, len; off < size; off += len) {
      len = pco_volcanic_packet_len(words + off, size - off);
      assert(len && len <= size - off);
      if (pco_volcanic_classify_w0(words[off]) != PCO_VOLCANIC_FAM_DMA)
         continue;
      struct pco_volcanic_dma dma;
      assert(pco_volcanic_decode_dma(words + off, len, &dma, NULL));
      if (dma.op == PCO_VOLCANIC_DMA_ATOM32)
         assert(dma.cache_bypass && dma.cache_coherent);
   }
   ralloc_free(b.shader);
}

static void test_volcanic_two_slot_reductions(pco_ctx *ctx)
{
   /* The tile, two scalars and one scratch dword per lane exactly fill
    * the CSF4 budget. One extra dword still fits with global scalars.
    */
   enum { EXCHANGE, BUFFER_ATOMIC, PAIR, SAME_ADDRESS, MIXED, LIVE_RETURN, OVER_BUDGET };
   for (unsigned mode = EXCHANGE; mode <= OVER_BUDGET; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "two_slot_reduction");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      const unsigned words = mode == OVER_BUDGET ? 767 : 766;
      nir_variable *tile = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), words, 0), "tile");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_store_array_var(&b, tile, id, id, 1);
      nir_def *old = NULL;
      nir_deref_instr *lo = NULL, *hi = NULL;
      if (mode >= PAIR) {
         nir_variable *bins = nir_variable_create(
            b.shader, nir_var_mem_shared,
            glsl_array_type(glsl_uint_type(), 2, 0), "bins");
         nir_push_if(&b, nir_ult_imm(&b, id, 2));
         nir_store_array_var(&b, bins, id, nir_imm_int(&b, 7), 1);
         nir_pop_if(&b, NULL);
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
         nir_deref_instr *base = nir_build_deref_var(&b, bins);
         lo = nir_build_deref_array_imm(&b, base, 0);
         hi = nir_build_deref_array_imm(&b, base, mode == SAME_ADDRESS ? 0 : 1);
         old = nir_deref_atomic(&b, 32, &lo->def, id, .atomic_op = nir_atomic_op_umin);
         nir_deref_atomic(&b, 32, &hi->def, id, .atomic_op = nir_atomic_op_umax);
      }
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, id, nir_imm_int(&b, 128));
      nir_def *result = nir_load_array_var(&b, tile, peer);
      if (mode == BUFFER_ATOMIC) {
         nir_def *target = nir_vec2(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 2));
         nir_global_atomic_2x32(&b, 32, target, result, .atomic_op = nir_atomic_op_umin);
      }
      if (mode >= PAIR) {
         result = nir_iadd(&b, result, nir_load_deref(&b, lo));
         result = nir_iadd(&b, result, nir_load_deref(&b, hi));
      }
      if (mode == LIVE_RETURN)
         result = nir_iadd(&b, result, old);
      if (mode == MIXED) {
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
         nir_def *ticket = nir_deref_atomic(&b, 32, &lo->def, nir_imm_int(&b, 1),
                                             .atomic_op = nir_atomic_op_iadd);
         result = nir_iadd(&b, result, ticket);
      }
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, result, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
         pco_shader_binary_data(shader), pco_shader_binary_size(shader) / 4);
      if (mode == BUFFER_ATOMIC) {
         assert(data.cs.global_shmem && !data.cs.local_shmem && scan.dma_atom == 1);
         ralloc_free(b.shader);
         continue;
      }
      assert(data.cs.local_shmem && scan.cs_ldmov && scan.cs_stmov);
      if (mode == EXCHANGE) {
         assert(!data.cs.global_shmem && !data.cs.multislot_slot_cs);
         assert(!scan.dma_atom && !scan.dma_idf && !scan.ap_atom);
         assert(scan.ap_barrier == 1);
         assert(b.shader->info.shared_size == words * 4);
      } else {
         assert(data.cs.local_ap_atomics && !data.cs.global_shmem &&
                !data.cs.multislot_slot_cs);
         assert(scan.ap_atom == (mode == MIXED ? 3 : 2) && !scan.dma_atom &&
                !scan.dma_idf);
      }
      ralloc_free(b.shader);
   }
}

static void test_volcanic_two_slot_tickets(pco_ctx *ctx)
{
   enum { PREFIX, ONE, MIXED, OBSERVED, HOLES, EXACT_FIT, OVER, VOLATILE_ADD, STEP_TWO };
   for (unsigned mode = PREFIX; mode <= STEP_TWO; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "two_slot_tickets");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      unsigned words = mode == EXACT_FIT ? 960 : mode == OVER ? 961 : 256;
      nir_variable *tile = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), words, 0), "tile");
      nir_variable *counter = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "counter");
      nir_variable *lo = mode == MIXED ? nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "lo") : NULL;
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_store_array_var(&b, tile, id, nir_imm_int(&b, 0), 1);
      nir_push_if(&b, nir_ieq_imm(&b, id, 0));
      nir_store_var(&b, counter, nir_imm_int(&b, -32), 1);
      if (lo)
         nir_store_var(&b, lo, nir_imm_int(&b, -1), 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      if (lo) {
         nir_deref_atomic(&b, 32, &nir_build_deref_var(&b, lo)->def, id,
                          .atomic_op = nir_atomic_op_umin);
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
      }
      nir_def *observed = NULL;
      if (mode == OBSERVED) {
         observed = nir_load_var(&b, counter);
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
      }
      bool holes = mode == HOLES || mode == EXACT_FIT || mode == OVER;
      nir_def *active = holes ? nir_ine_imm(&b, nir_iand_imm(&b, id, 3), 1)
                              : nir_ult_imm(&b, id, mode == ONE ? 1 : 129);
      nir_push_if(&b, active);
      nir_def *ticket = nir_deref_atomic(
         &b, 32, &nir_build_deref_var(&b, counter)->def,
         nir_imm_int(&b, mode == STEP_TWO ? 2 : 1), .atomic_op = nir_atomic_op_iadd,
         .access = mode == VOLATILE_ADD ? ACCESS_VOLATILE : 0);
      nir_store_array_var(&b, tile, id, ticket, 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, id, nir_imm_int(&b, 128));
      nir_def *result = nir_iadd(&b, nir_load_array_var(&b, tile, peer),
                                 nir_load_var(&b, counter));
      if (lo)
         result = nir_iadd(&b, result, nir_load_var(&b, lo));
      if (observed)
         result = nir_iadd(&b, result, observed);
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, result, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(!pco_shader_data(shader)->common.spilled_temps);
      struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
         pco_shader_binary_data(shader), pco_shader_binary_size(shader) / 4);
      assert(data.cs.local_shmem && scan.cs_ldmov && scan.cs_stmov);
      assert(!data.cs.global_shmem && !data.cs.multislot_slot_cs &&
             !scan.dma_atom && !scan.dma_idf);
      if (mode == PREFIX || mode == ONE || mode == MIXED) {
         assert(scan.ap_barrier >= (lo ? 2 : 2));
      } else {
         assert(data.cs.local_ap_atomics && scan.ap_atom == (lo ? 2 : 1));
      }
      ralloc_free(b.shader);
   }
}

static void test_volcanic_cs_common_store_shmem(pco_ctx *ctx)
{
   const char *option = "PVR_VOLCANIC_CS_SHMEM_MAX_BYTES";
   const char *previous = getenv(option);
   char *saved = previous ? strdup(previous) : NULL;
   assert(!previous || saved);
   assert(unsetenv(option) == 0);

   /* At eight slots, neither widening uniforms to 16 dwords nor batching
    * five vec4 reads leaves room for the live shared-memory address.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "cs_barrier_ubo");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 32;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4096;
      nir_def *desc = nir_imm_ivec2(&b, pco_pack_desc(0, 0), 0);
      nir_def *sum = nir_imm_ivec4(&b, 0, 0, 0, 0);
      for (unsigned i = 0; i < 8; ++i) {
         nir_def *v = nir_load_ubo(&b, 4, 32, desc, nir_imm_int(&b, 16 * i),
                                   .align_mul = 16, .range_base = 16 * i, .range = 16);
         sum = nir_iadd(&b, sum, v);
      }
      nir_def *off = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 2);
      nir_def *total = nir_channel(&b, sum, 0);
      for (unsigned i = 1; i < 4; ++i)
         total = nir_iadd(&b, total, nir_channel(&b, sum, i));
      nir_store_shared(&b, total, off, .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL, nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, off, nir_imm_int(&b, 4));
      nir_def *v = nir_load_shared(&b, 1, 32, peer, .align_mul = 4);
      nir_store_global_2x32(&b, v, nir_vec2(&b, off, nir_imm_int(&b, 1)),
                            .write_mask = 1, .align_mul = 4);

      pco_binding_data binding = { .used = true, .stride = 16, .buffer_offset_is_zero = true };
      pco_data data = { 0 };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &binding;
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      assert(data.cs.global_shmem && !data.cs.local_shmem && data.common.uses.barriers);
      init_compute_pco_data(&data, b.shader);
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &binding;
      binding.range = (pco_range){ .start = 12, .count = 4, .stride = 4 };
      data.common.shareds = 16;
      data.cs.workgroup_size[0] = data.cs.workgroup_size[1] = 32;
      data.cs.workgroup_size[2] = 1;
      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
      assert(shader);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(!pco_shader_data(shader)->common.spilled_temps);
      ralloc_free(b.shader);
   }

   /* CSF5 must use global backing even below the allocation limit. Keep
    * testing the 16-byte prefix and local encoding under explicit opt-in.
    */
   const struct {
      unsigned bytes, lanes;
      bool opt_in;
   } cases[] = {
      { 512, 64, false }, { 2048, 128, false }, { 4080, 128, false },
      { 2048, 128, true }, { 4080, 128, true },
      { 4084, 128, true }, { 4096, 128, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      assert((cases[i].opt_in ? setenv(option, "4096", 1) : unsetenv(option)) == 0);
      const bool local = cases[i].opt_in && cases[i].bytes <= 4080;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_cs_shmem_4k_wgid");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = cases[i].lanes;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = cases[i].bytes;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *wgid = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *off = nir_ishl_imm(&b, lid, 2);
      nir_store_shared(&b, nir_iadd(&b, nir_imul_imm(&b, wgid, 1000U), lid),
                       off, .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *loaded = nir_load_shared(&b, 1, 32, nir_ixor(&b, off, nir_imm_int(&b, 4U)),
                                        .align_mul = 4);
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, off, 0x30000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, loaded, out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem == local && data.cs.global_shmem == !local);
      /* Single-slot global scratch uses IDF instead of a workgroup barrier. */
      assert(data.common.uses.barriers == local);

      const uint32_t *words = pco_shader_binary_data(shader);
      struct volcanic_cs_shmem_scan scan =
         scan_volcanic_cs_shmem_binary(words, pco_shader_binary_size(shader) / sizeof(*words));
      assert((scan.cs_stmov > 0) == local && (scan.cs_ldmov > 0) == local);
      assert((scan.wgbarrier > 0) == local);
      assert(scan.dma_atom == 0U && scan.ctrl_mutex == 0U);
      ralloc_free(b.shader);
   }

   /* Exercise the remaining local encoding tests with the diagnostic budget. */
   assert(setenv(option, "4096", 1) == 0);

   /* 2. Shared size > 4096 B automatically falls back to global_shmem. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_cs_shmem_over_limit");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 4112;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, lid, 2);
      nir_store_shared(&b, lid, off, .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *loaded = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, off, 4096U), .align_mul = 4);
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, off, 0x30000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, loaded, out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(!data.cs.local_shmem && data.cs.global_shmem);

      const uint32_t *words = pco_shader_binary_data(shader);
      struct volcanic_cs_shmem_scan scan =
         scan_volcanic_cs_shmem_binary(words, pco_shader_binary_size(shader) / sizeof(*words));
      assert(scan.cs_stmov == 0U && scan.cs_ldmov == 0U && scan.ctrl_mutex == 0U);
      ralloc_free(b.shader);
   }

   /* 3. Single-slot (wg=128) shared atomics lower to CS without CTRL.MUTEX or DMA.ATOM. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_cs_single_slot_atomics");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 1024;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *idx = nir_iand_imm(&b, lid, 3U);
      nir_def *old_add = nir_shared_atomic(&b, 32, nir_ishl_imm(&b, idx, 2),
                                           nir_imm_int(&b, 1U),
                                           .atomic_op = nir_atomic_op_iadd);
      nir_def *old_xchg = nir_shared_atomic(&b, 32, nir_imm_int(&b, 16U),
                                            lid, .atomic_op = nir_atomic_op_xchg);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *final_v = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 16U), .align_mul = 4);
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x30000),
                                   nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, nir_iadd(&b, nir_iadd(&b, old_add, old_xchg), final_v),
                            out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem && !data.cs.global_shmem);

      const uint32_t *words = pco_shader_binary_data(shader);
      struct volcanic_cs_shmem_scan scan =
         scan_volcanic_cs_shmem_binary(words, pco_shader_binary_size(shader) / sizeof(*words));
      assert(scan.cs_stmov > 0U && scan.cs_ldmov > 0U);
      assert(scan.dma_atom == 0U && scan.ctrl_mutex == 0U);
      ralloc_free(b.shader);
   }

   /* 4. Multi-slot tile plus counters: default to a single backing store;
    * only the diagnostic path may partition out the 16-byte atomic array.
    */
   for (unsigned hybrid = 0; hybrid <= 1; ++hybrid) {
      assert((hybrid ? setenv(option, "4096", 1) : unsetenv(option)) == 0);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_cs_multislot_hybrid_atomics");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;

      nir_variable *arr = nir_variable_create(b.shader, nir_var_mem_shared,
                                              glsl_array_type(glsl_uint_type(), 512, 0),
                                              "tile");
      nir_variable *atoms = nir_variable_create(b.shader, nir_var_mem_shared,
                                                glsl_array_type(glsl_uint_type(), 4, 0),
                                                "counts");
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_deref_instr *d_arr_w = nir_build_deref_array(&b, nir_build_deref_var(&b, arr), lid);
      nir_store_deref(&b, d_arr_w, lid, 1);
      nir_deref_instr *d_atom = nir_build_deref_array(&b, nir_build_deref_var(&b, atoms),
                                                      nir_iand_imm(&b, lid, 3U));
      nir_def *prev = nir_deref_atomic(&b, 32, &d_atom->def, nir_imm_int(&b, 1U),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_deref_instr *d_arr_r = nir_build_deref_array(&b, nir_build_deref_var(&b, arr),
                                                       nir_ixor(&b, lid, nir_imm_int(&b, 1U)));
      nir_def *tval = nir_load_deref(&b, d_arr_r);
      nir_def *aval = nir_load_deref(&b, d_atom);
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x30000),
                                   nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, nir_iadd(&b, nir_iadd(&b, tval, prev), aval),
                            out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem == hybrid && data.cs.global_shmem);
      assert(data.cs.global_shmem_size == (hybrid ? 16U : 0U));

      const uint32_t *words = pco_shader_binary_data(shader);
      struct volcanic_cs_shmem_scan scan =
         scan_volcanic_cs_shmem_binary(words, pco_shader_binary_size(shader) / sizeof(*words));
      assert((scan.cs_stmov > 0U) == hybrid && (scan.cs_ldmov > 0U) == hybrid);
      assert(scan.wgbarrier == 1U);
      assert(scan.dma_atom > 0U && scan.ctrl_mutex == 0U);
      ralloc_free(b.shader);
   }

   /* Only isolated, unobserved reductions can share a striped input.
    * Exercise the exact CSF5 limit with the extra 256 dwords included.
    */
   enum { REDUCE, LIVE, INDIRECT, VOLATILE_OP, NO_END, OTHER_INPUT, OVER_BUDGET };
   for (unsigned mode = REDUCE; mode <= OVER_BUDGET; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "shared_reduction");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      const unsigned bytes = mode == OVER_BUDGET ? 3060 : 3056;
      nir_variable *tile = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), bytes / 4, 0), "tile");
      nir_variable *bins = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 4, 0), "bins");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *index = mode == INDIRECT ? nir_iand_imm(&b, id, 3)
                                        : nir_imm_int(&b, 0);
      nir_def *other = mode == OTHER_INPUT ? nir_iadd_imm(&b, id, 7) : id;
      nir_store_array_var(&b, tile, id, id, 1);
      nir_push_if(&b, nir_ult_imm(&b, id, 4));
      nir_store_array_var(&b, bins, id, nir_imm_int(&b, 0), 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_deref_instr *base = nir_build_deref_var(&b, bins);
      nir_deref_instr *a = nir_build_deref_array(&b, base, index);
      nir_def *old = nir_deref_atomic(
         &b, 32, &a->def, id, .atomic_op = nir_atomic_op_umax,
         .access = mode == VOLATILE_OP ? ACCESS_VOLATILE : 0);
      nir_deref_instr *c = nir_build_deref_array_imm(&b, base, 1);
      nir_deref_atomic(&b, 32, &c->def, other, .atomic_op = nir_atomic_op_iadd);
      if (mode != NO_END)
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, id, nir_imm_int(&b, 1));
      nir_def *result = nir_load_array_var(&b, tile, peer);
      if (mode != NO_END)
         result = nir_iadd(&b, result, nir_load_deref(&b, a));
      if (mode == LIVE)
         result = nir_iadd(&b, result, old);
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, result, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem && data.cs.global_shmem_size == 16);
      assert(b.shader->info.shared_size == bytes + (mode == REDUCE ? 1024 : 0));
      struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
         pco_shader_binary_data(shader), pco_shader_binary_size(shader) / 4);
      assert(scan.dma_atom == 2 && scan.ctrl_mutex == 0);
      assert(scan.wgbarrier == (mode == NO_END ? 1 : 2));
      assert(scan.cs_ldmov == (mode == REDUCE ? 4 : 1));
      ralloc_free(b.shader);
   }

   /* A hybrid tile must respect the same prefix budget as a plain tile. */
   for (unsigned bytes = 4096; bytes <= 5120; bytes += 1024) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_cs_multislot_over_limit_atomics");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = bytes + 16;

      nir_variable *arr = nir_variable_create(b.shader, nir_var_mem_shared,
                                              glsl_array_type(glsl_uint_type(), bytes / 4, 0),
                                              "big_tile");
      nir_variable *atoms = nir_variable_create(b.shader, nir_var_mem_shared,
                                                glsl_array_type(glsl_uint_type(), 4, 0),
                                                "counts");
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_deref_instr *d_arr_w = nir_build_deref_array(&b, nir_build_deref_var(&b, arr), lid);
      nir_store_deref(&b, d_arr_w, lid, 1);
      nir_deref_instr *d_atom = nir_build_deref_array(&b, nir_build_deref_var(&b, atoms),
                                                      nir_iand_imm(&b, lid, 3U));
      nir_def *prev = nir_deref_atomic(&b, 32, &d_atom->def, nir_imm_int(&b, 1U),
                                       .atomic_op = nir_atomic_op_iadd);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_deref_instr *d_arr_r = nir_build_deref_array(&b, nir_build_deref_var(&b, arr),
                                                       nir_iadd_imm(&b, lid, bytes / 4 - 256));
      nir_def *tval = nir_load_deref(&b, d_arr_r);
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x30000),
                                   nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, nir_iadd(&b, tval, prev), out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(!data.cs.local_shmem && data.cs.global_shmem);
      assert(data.cs.global_shmem_size == 0U);

      const uint32_t *words = pco_shader_binary_data(shader);
      struct volcanic_cs_shmem_scan scan =
         scan_volcanic_cs_shmem_binary(words, pco_shader_binary_size(shader) / sizeof(*words));
      assert(scan.cs_stmov == 0U && scan.cs_ldmov == 0U);
      assert(scan.dma_atom > 0U && scan.ctrl_mutex == 0U);
      ralloc_free(b.shader);
   }

   assert((saved ? setenv(option, saved, 1) : unsetenv(option)) == 0);
   free(saved);
}

static void test_volcanic_compute_binary_e2e(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. Real Volcanic compute shader: BDA global LD -> iadd/fadd/fma/bitwise + sr14 -> ST. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_compute_bda_alu");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *byte_off = nir_ishl_imm(&b, tid, 2);

      nir_def *in_addr = nir_vec2(&b, nir_iadd_imm(&b, byte_off, 0x10000), nir_imm_int(&b, 0));
      nir_def *loaded = nir_load_global_2x32(&b, 1, 32, in_addr, .align_mul = 4);

      nir_def *f_in = nir_u2f32(&b, loaded);
      nir_def *f_res = nir_ffma(&b, f_in, nir_imm_float(&b, 2.0f), nir_imm_float(&b, 1.0f));
      nir_def *i_res = nir_iadd(&b, nir_f2u32(&b, f_res), nir_ixor(&b, lane, nir_imm_int(&b, 0x5a)));

      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, byte_off, 0x20000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, i_res, out_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      unsigned sz = pco_shader_binary_size(shader);
      assert(sz > 0U && (sz % sizeof(uint32_t)) == 0U);

      unsigned insts = 0;
      bool saw_ld = false, saw_st = false, saw_sr14 = false;
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      sz / sizeof(uint32_t),
                                      &insts, &saw_ld, &saw_st, NULL, &saw_sr14);
      assert(insts >= 6U);
      assert(saw_ld && saw_st && saw_sr14);
      ralloc_free(b.shader);
   }

   /* 2. Real Volcanic compute shader with global ATOM32 ADD and if/else branch. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_compute_atom_cf");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *cond = nir_ult_imm(&b, tid, 64);
      nir_push_if(&b, cond);
      {
         nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x30000), nir_imm_int(&b, 0));
         nir_def *old = nir_global_atomic_2x32(&b, 32, addr, nir_imm_int(&b, 1),
                                               .atomic_op = nir_atomic_op_iadd);
         nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x40000),
                                      nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, old, out_addr, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, NULL);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      unsigned sz = pco_shader_binary_size(shader);
      assert(sz > 0U && (sz % sizeof(uint32_t)) == 0U);

      bool saw_st = false, saw_atom = false;
      const uint32_t *cf_words = pco_shader_binary_data(shader);
      const unsigned cf_dw = sz / sizeof(uint32_t);
      validate_volcanic_binary_stream(cf_words, cf_dw,
                                      NULL, NULL, &saw_st, &saw_atom, NULL);
      assert(saw_atom && saw_st);

      /* Regression: verify single entry INITEMC (0x8001001e: p0=0, cc2=0, W0[16]=1),
       * CNDST (p0=1, adj=0, cc2=3 P0_FALSE, W0[16]=0), CNDEND (0x8000109e, fw=0),
       * balanced CNDST/CNDEND counts, CTRL.BR ALLINST (bcc=2), and CTRL.END fw=1
       * (0x8000071c) after DMA.ST.
       */
      unsigned initemc_cnt = 0, cndst_cnt = 0, cndend_cnt = 0;
      bool saw_br_all = false, saw_end_fw1 = false;
      for (unsigned off = 0; off < cf_dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(cf_words[off]);
         unsigned len = pco_volcanic_packet_len(cf_words + off, cf_dw - off);
         if (fam == PCO_VOLCANIC_FAM_COND) {
            struct pco_volcanic_cond cd;
            assert(pco_volcanic_decode_cond(cf_words + off, cf_dw - off, &cd, NULL));
            assert(cd.adj == 0U);
            if (cd.op == PCO_VOLCANIC_COND_CNDST && cd.neg0) {
               assert(cd.p0 == 0U && cd.cc2 == 0U && cf_words[off] == 0x8001001eU);
               assert(cd.sf == 4U || cd.sf == 5U);
               initemc_cnt++;
            } else if (cd.op == PCO_VOLCANIC_COND_CNDST) {
               assert(cd.p0 == 1U && cd.cc2 == 3U && !cd.neg0 &&
                      cf_words[off] != 0x8000101eU);
               assert(cd.sf == 4U || cd.sf == 5U);
               assert(!((cd.fence_wait == 1U && cd.sf == 4U) ||
                        (cd.fence_wait == 2U && cd.sf == 5U)));
               cndst_cnt++;
            } else if (cd.op == PCO_VOLCANIC_COND_CNDEND) {
               assert(cd.p0 == 1U && cd.cc2 == 0U && !cd.neg0 &&
                      cd.fence_wait == 0U && cf_words[off] == 0x8000109eU);
               assert(cd.sf == 4U || cd.sf == 5U);
               cndend_cnt++;
            }
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl ct;
            assert(pco_volcanic_decode_ctrl(cf_words + off, cf_dw - off, &ct, NULL));
            if (ct.op == PCO_VOLCANIC_CTRL_BR && ct.bcc == 2U)
               saw_br_all = true;
            if (ct.op == PCO_VOLCANIC_CTRL_END &&
                (ct.fence_wait == 1U || ct.fence_wait == 2U) &&
                (cf_words[off] == 0x8000071cU || cf_words[off] == 0x80000b1cU))
               saw_end_fw1 = true;
         }
         off += len;
      }
      assert(initemc_cnt == 1U && cndst_cnt > 0U && cndst_cnt == cndend_cnt &&
             saw_br_all && saw_end_fw1);
      ralloc_free(b.shader);
   }

   /* 2b. Real Vulkan SSBO descriptor compute shader (mirrors vk_volcanic_compute_smoke):
    *     gl_GlobalInvocationID.x (WorkGroupID in cf0..2 + LocalInvocationIndex in vi0)
    *     + set=0,binding=0 SSBO in sh0..3 -> load_ssbo -> iadd -> store_ssbo.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_compute_ssbo_smoke");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 2, 32, nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                              .desc_set = 0, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *val = nir_load_ssbo(&b, 1, 32, desc, off, .align_mul = 4);
      nir_def *out = nir_iadd_imm(&b, val, 42);
      nir_store_ssbo(&b, out, desc, off, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_binding_data bind0 = { 0 };
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      /* Populate ABI identically to pvr_volcanic_setup_compute_data(). */
      if (BITSET_TEST(b.shader->info.system_values_read,
                      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
         data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
            (pco_range){ .start = 0, .count = 1 };
         data.common.vtxins = 1;
      }
      if (BITSET_TEST(b.shader->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
         data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] =
            (pco_range){ .start = 0, .count = 3 };
         data.common.coeffs = 3;
      }
      data.common.desc_sets[0].range = (pco_range){ .start = 0, .count = 4 };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0, .count = 4, .stride = 4 };
      data.common.shareds = 4;
      data.cs.workgroup_size[0] = 64;
      data.cs.workgroup_size[1] = 1;
      data.cs.workgroup_size[2] = 1;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);

      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      unsigned sz = pco_shader_binary_size(shader);
      assert(sz > 0U && (sz % sizeof(uint32_t)) == 0U);
      const uint32_t *ssbo_words = pco_shader_binary_data(shader);
      const unsigned ssbo_dw = sz / sizeof(uint32_t);
      bool saw_ld = false, saw_st = false;
      validate_volcanic_binary_stream(ssbo_words, ssbo_dw,
                                      NULL, &saw_ld, &saw_st, NULL, NULL);
      assert(saw_ld && saw_st);

      /* Regression: SSBO compute shader must:
       *  - fold sh0:sh1 + off32 (+ sh3) chains directly into hardware
       *    DMA(addr_base = sh0, addr_off = TEMP, fw = 0) with ZERO U64 IADD
       *    and ZERO INTERNAL (i0..i1) register usage,
       *  - enforce Volcanic Two-Fence Wait-Fence scoreboard (alternating W0/W1
       *    on every TEMP/SLOT/p0 producer; consumer waits via fw=1/2, never
       *    waiting & setting the same fence; DMA.LD uses Desched-Fence sf=1,fs=1
       *    with post-LD FOP fw=0; DMA.ST uses Wait-Fence sf=4/5 + CTRL.END fw=1/2),
       *  - default workgroup_id read via verbatim shipping sr9/sr56 + DMA.LD
       *    from the spill BO (sh4:sh5, stride in sh6, ZERO ISA_MOV,
       *    DMA.LD fw=2 sf=1 D0 fset=1 -> consumer INT.IMUL fw=0),
       *  - never put SH in src0 of non-spill 32-bit ISA_INT,
       *  - never emit unshipped BIT_LUT16 TEMP->i0 or IADD rN=rM+sc0 copies,
       *  - never read INTERNAL (i0..i1) in ICMP (pred_out_en=1),
       *  - never put SC in src0 of TEMP-writing IADD,
       *  - emit zero unbalanced 0x8000101e CNDST,
       *  - terminate with CTRL.END fw!=0 after DMA.ST,
       *  - emit zero unshipped BIT06 (0x06).
       */
      bool saw_folded_dma_ld = false, saw_folded_dma_st = false, saw_end_fw = false;
      bool saw_wg_spill_imad = false, saw_wg_spill_mul = false, saw_wg_spill_ld = false;
      bool saw_after_ld_fw0 = false, saw_after_spill_fw0 = false, saw_any_mov_def = false;
      bool prev_was_dma_ld = false, prev_was_spill_ld = false, prev_was_nop_drain = false;
      for (unsigned off = 0; off < ssbo_dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(ssbo_words[off]);
         unsigned len = pco_volcanic_packet_len(ssbo_words + off, ssbo_dw - off);
         if (fam == PCO_VOLCANIC_FAM_COND) {
            assert(ssbo_words[off] != 0x8000101eU);
            struct pco_volcanic_cond cd;
            assert(pco_volcanic_decode_cond(ssbo_words + off, ssbo_dw - off, &cd, NULL));
            if (cd.op == PCO_VOLCANIC_COND_CNDST && cd.neg0) {
               assert(ssbo_words[off] == 0x8001001eU && off == 0U);
            } else if (cd.op == PCO_VOLCANIC_COND_CNDST) {
               assert(cd.fence_wait == 1U || cd.fence_wait == 2U);
               assert(cd.sf == 4U || cd.sf == 5U);
               assert(!((cd.fence_wait == 1U && cd.sf == 4U) ||
                        (cd.fence_wait == 2U && cd.sf == 5U)));
            }
            prev_was_dma_ld = false;
            prev_was_spill_ld = false;
            prev_was_nop_drain = false;
         } else if (fam == PCO_VOLCANIC_FAM_MOV) {
            saw_any_mov_def = true;
            prev_was_dma_ld = false;
            prev_was_spill_ld = false;
            prev_was_nop_drain = false;
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl ct;
            assert(pco_volcanic_decode_ctrl(ssbo_words + off, ssbo_dw - off, &ct, NULL));
            if (ct.op == PCO_VOLCANIC_CTRL_END &&
                (ct.fence_wait == 1U || ct.fence_wait == 2U))
               saw_end_fw = true;
            assert(ct.op != PCO_VOLCANIC_CTRL_LIMM);
            prev_was_nop_drain = (ct.op == PCO_VOLCANIC_CTRL_NOP &&
                                  (ct.fence_wait == 1U || ct.fence_wait == 2U));
            prev_was_dma_ld = false;
         } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            struct pco_volcanic_bit b38;
            assert(pco_volcanic_decode_bit(ssbo_words + off, ssbo_dw - off, &b38, NULL));
            assert(b38.dst0.bank != PCO_VOLCANIC_BANK_INTERNAL);
            assert(b38.sf == PCO_VOLCANIC_SF_0 || b38.sf == PCO_VOLCANIC_SF_ALT);
            /* Never emit Pre-LUT SHFL (src_sel=0) or REV (src_sel=1) for shifts. */
            assert(b38.src_sel == 2U || b38.src_sel == 3U);
            if (b38.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
               assert(b38.src0.bank != PCO_VOLCANIC_BANK_SH &&
                      b38.src1.bank != PCO_VOLCANIC_BANK_SH);
            }
            if (prev_was_dma_ld) {
               assert(b38.fence_wait == 0U);
               saw_after_ld_fw0 = true;
            }
            prev_was_dma_ld = false;
            prev_was_nop_drain = false;
         } else if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop f;
            assert(pco_volcanic_decode_fop(ssbo_words + off, ssbo_dw - off, &f, NULL));
            assert(f.sf == PCO_VOLCANIC_SF_0 || f.sf == PCO_VOLCANIC_SF_ALT);
            assert(!((f.fence_wait == 1U && f.sf == PCO_VOLCANIC_SF_0) ||
                     (f.fence_wait == 2U && f.sf == PCO_VOLCANIC_SF_ALT)));
            if (prev_was_dma_ld) {
               assert(f.fence_wait == 0U);
               saw_after_ld_fw0 = true;
            }
            assert(f.dst0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                   f.src0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                   f.src1.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                   f.src2.bank != PCO_VOLCANIC_BANK_INTERNAL);
            /* Never flush integer TEMP/SH registers through FOP.FMOV (FTZ < 0x00800000). */
            if (f.op == PCO_VOLCANIC_FOP_FMOV)
               assert(f.src2.bank == PCO_VOLCANIC_BANK_SC && f.src2.index == 0U);
            prev_was_dma_ld = false;
            prev_was_nop_drain = false;
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int i;
            assert(pco_volcanic_decode_int(ssbo_words + off, ssbo_dw - off, &i, NULL));
            const bool is_sh_to_int =
               (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                i.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL &&
                i.src0.bank == PCO_VOLCANIC_BANK_SC && i.src0.index == 0U &&
                i.src1.bank == PCO_VOLCANIC_BANK_SH);
            assert(i.sf == PCO_VOLCANIC_SF_0 || i.sf == PCO_VOLCANIC_SF_ALT);
            assert(!((i.fence_wait == 1U && i.sf == PCO_VOLCANIC_SF_0) ||
                     (i.fence_wait == 2U && i.sf == PCO_VOLCANIC_SF_ALT)));
            if (len == 4U && ssbo_words[off] == 0x500042f0U &&
                ssbo_words[off + 1] == 0x01d0ad0dU &&
                ssbo_words[off + 2] == 0x040c0c98U &&
                ssbo_words[off + 3] == 0x80000080U) {
               saw_wg_spill_imad = true;
            } else if (len == 3U && ssbo_words[off] == 0x20572c20U &&
                       ssbo_words[off + 1] == 0x01982005U &&
                       ssbo_words[off + 2] == 0x840c0a99U) {
               saw_wg_spill_mul = true;
            } else {
               if (prev_was_dma_ld) {
                  assert(i.fence_wait == 0U);
                  saw_after_ld_fw0 = true;
               }
               if (prev_was_spill_ld) {
                  assert(i.fence_wait == 0U);
                  saw_after_spill_fw0 = true;
                  prev_was_spill_ld = false;
               }
               if (i.pred_out_en) {
                  assert(i.src0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                         i.src1.bank != PCO_VOLCANIC_BANK_INTERNAL);
               }
               if (!is_sh_to_int) {
                  assert(i.dst_fmt != PCO_VOLCANIC_INT_FMT_U64);
                  assert(i.dst0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                         i.src0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                         i.src2.bank != PCO_VOLCANIC_BANK_INTERNAL);
                  assert(i.src0.bank != PCO_VOLCANIC_BANK_SH);
                  if (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                      i.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
                     assert(i.src1.bank != PCO_VOLCANIC_BANK_SH);
                  }
                  /* Zero dual-active-SC ISA_INT instructions (shipping: 0/577). */
                  if (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD || i.pred_out_en) {
                     assert(!(i.src0.bank == PCO_VOLCANIC_BANK_SC &&
                              i.src1.bank == PCO_VOLCANIC_BANK_SC));
                  } else if (i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL) {
                     assert(!(i.src0.bank == PCO_VOLCANIC_BANK_SC &&
                              i.src2.bank == PCO_VOLCANIC_BANK_SC));
                  }
                  if (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                      i.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
                     /* Shipping allows dst0=TEMP, src0=SC(U8), src1=TEMP (338x),
                      * never src0=SC with src1=SH or src1=SC.
                      */
                     if (i.src0.bank == PCO_VOLCANIC_BANK_SC) {
                        assert(i.src0_fmt == PCO_VOLCANIC_INT_FMT_U8 &&
                               i.src1.bank == PCO_VOLCANIC_BANK_TEMP);
                     }
                     /* Must not emit redundant TEMP->TEMP IADD rN = rM + sc0 copies. */
                     assert(!(i.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                              i.src1.bank == PCO_VOLCANIC_BANK_SC && i.src1.index == 0U));
                  }
               }
            }
            prev_was_dma_ld = false;
            prev_was_nop_drain = false;
         } else if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma d;
            assert(pco_volcanic_decode_dma(ssbo_words + off, ssbo_dw - off, &d, NULL));
            assert(d.addr_off.bank == PCO_VOLCANIC_BANK_TEMP);
            assert(d.fence_wait == 1U || d.fence_wait == 2U ||
                   (d.op == PCO_VOLCANIC_DMA_LD && prev_was_nop_drain &&
                    d.fence_wait == 0U));
            if (d.op == PCO_VOLCANIC_DMA_LD &&
                d.addr_base.bank == PCO_VOLCANIC_BANK_SH && d.addr_base.index == 4U) {
               assert(len == 4U &&
                      (ssbo_words[off] == 0x0005894eU || ssbo_words[off] == 0x0005094eU) &&
                      ssbo_words[off + 1] == 0x0000121eU &&
                      ssbo_words[off + 2] == 0x00800380U &&
                      ssbo_words[off + 3] == 0x83000004U);
               assert(d.sf == 1U && d.fence_set == 1U &&
                      (d.fence_wait == 0U || d.fence_wait == 2U));
               saw_wg_spill_ld = true;
               prev_was_spill_ld = true;
               prev_was_dma_ld = false;
            } else {
               assert(d.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
                      d.addr_base.index == 0U);
               if (d.op == PCO_VOLCANIC_DMA_LD) {
                  assert(d.sf == 1U && d.fence_set == 1U);
                  assert(d.fence_wait != 1U);
                  saw_folded_dma_ld = true;
                  prev_was_dma_ld = true;
               } else if (d.op == PCO_VOLCANIC_DMA_ST) {
                  assert((d.sf == 4U || d.sf == 5U) && d.fence_set == 0U);
                  assert(!((d.fence_wait == 1U && d.sf == 4U) ||
                           (d.fence_wait == 2U && d.sf == 5U)));
                  saw_folded_dma_st = true;
                  prev_was_dma_ld = false;
               }
            }
            prev_was_nop_drain = false;
         }
         off += len;
      }
      assert(!saw_any_mov_def && saw_wg_spill_imad && saw_wg_spill_mul &&
             saw_wg_spill_ld && saw_after_spill_fw0 && saw_after_ld_fw0 &&
             saw_folded_dma_ld && saw_folded_dma_st && saw_end_fw);

      /* Verify PVR_VOLCANIC_WGID_BANK A/B modes ("ldmov_flat", "iidxread",
       * "iidxread_w0", "ldmov", "ldmov_w0", "cs", "cf", "vi", "cf_d0", "zero")
       * re-encoding the same IR.
       */
      const char *modes[10] = {
         "ldmov_flat", "iidxread", "iidxread_w0", "ldmov", "ldmov_w0",
         "cs", "cf", "vi", "cf_d0", "zero"
      };
      for (unsigned mi = 0; mi < 10U; ++mi) {
         assert(setenv("PVR_VOLCANIC_WGID_BANK", modes[mi], 1) == 0);
         pco_shader *mshader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
         assert(mshader != NULL);
         pco_process_ir(volcanic_ctx, mshader);
         pco_encode_ir(volcanic_ctx, mshader);
         assert(pco_shader_encode_status(mshader) == PCO_ENCODE_STATUS_OK);
         const uint32_t *mw = pco_shader_binary_data(mshader);
         const unsigned mdw = pco_shader_binary_size(mshader) / sizeof(uint32_t);
         validate_volcanic_binary_stream(mw, mdw, NULL, NULL, NULL, NULL, NULL);
         bool saw_wg = false, saw_any_mov = false;
         for (unsigned off = 0; off < mdw; ) {
            enum pco_volcanic_family fam = pco_volcanic_classify_w0(mw[off]);
            unsigned len = pco_volcanic_packet_len(mw + off, mdw - off);
            if (fam == PCO_VOLCANIC_FAM_MOV) {
               saw_any_mov = true;
               struct pco_volcanic_mov mv;
               assert(pco_volcanic_decode_mov(mw + off, mdw - off, &mv, NULL));
               if (mv.dst.bank == PCO_VOLCANIC_BANK_TEMP && mv.dst.index == 0U) {
                  if (mi == 0U && mv.mov_mode == PCO_VOLCANIC_MOV_LDMOV && mv.cs_mem_en &&
                      mv.bst_len.bank == PCO_VOLCANIC_BANK_TEMP) {
                     assert(len == 3U && mv.sf == 1U && mv.fence_set == 1U && mv.fence_wait == 0U);
                     saw_wg = true;
                  } else if (mi == 1U && mv.mov_mode == PCO_VOLCANIC_MOV_LDMOV && !mv.cs_mem_en &&
                             mv.src.bank == PCO_VOLCANIC_BANK_CS && mv.src.index == 0U) {
                     assert(len == 2U && mw[off] == 0x4000180aU &&
                            mw[off + 1] == 0x80000808U);
                     assert(mv.sf == 1U && mv.fence_set == 1U);
                     saw_wg = true;
                  } else if (mi == 2U && mv.mov_mode == PCO_VOLCANIC_MOV_LDMOV && !mv.cs_mem_en &&
                             mv.src.bank == PCO_VOLCANIC_BANK_CS && mv.src.index == 0U) {
                     assert(len == 1U && mw[off] == 0xc008100aU);
                     assert(mv.sf == 4U && mv.fence_set == 0U);
                     saw_wg = true;
                  } else if (mi == 3U && mv.mov_mode == PCO_VOLCANIC_MOV_LDMOV && mv.cs_mem_en) {
                     assert(len == 3U && mw[off] == 0x4000188aU &&
                            mw[off + 1] == 0x00000808U && mw[off + 2] == 0x804000b0U);
                     assert(mv.sf == 1U && mv.fence_set == 1U);
                     saw_wg = true;
                  } else if (mi == 4U && mv.mov_mode == PCO_VOLCANIC_MOV_LDMOV && mv.cs_mem_en) {
                     assert(len == 3U && mw[off] == 0x4008108aU &&
                            mw[off + 1] == 0x00000800U && mw[off + 2] == 0x804000b0U);
                     assert(mv.sf == 4U && mv.fence_set == 0U);
                     saw_wg = true;
                  } else if (mi == 5U && mv.src.bank == PCO_VOLCANIC_BANK_CS && mv.src.index == 0U) {
                     assert(len == 1U && mw[off] == 0xc00b804aU);
                     assert(mv.sf == 4U && mv.fence_set == 0U);
                     saw_wg = true;
                  } else if (mi == 6U && mv.src.bank == PCO_VOLCANIC_BANK_CF && mv.src.index == 0U) {
                     assert(len == 1U && mw[off] == 0xc00ba0caU);
                     assert(mv.sf == 4U && mv.fence_set == 0U);
                     saw_wg = true;
                  } else if (mi == 8U && mv.src.bank == PCO_VOLCANIC_BANK_CF && mv.src.index == 0U) {
                     assert(len == 2U && mw[off] == 0x4003a8caU && mw[off + 1] == 0x80000808U);
                     assert(mv.sf == 1U && mv.fence_set == 1U);
                     saw_wg = true;
                  }
               }
            } else if (fam == PCO_VOLCANIC_FAM_INT && mi == 7U) {
               struct pco_volcanic_int iv;
               assert(pco_volcanic_decode_int(mw + off, mdw - off, &iv, NULL));
               if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                   iv.dst0.bank == PCO_VOLCANIC_BANK_TEMP && iv.dst0.index == 0U &&
                   iv.src0.bank == PCO_VOLCANIC_BANK_VI && iv.src0.index == 1U &&
                   iv.src1.bank == PCO_VOLCANIC_BANK_SC && iv.src1.index == 0U) {
                  saw_wg = true;
               }
            } else if (fam == PCO_VOLCANIC_FAM_FOP && mi == 9U) {
               struct pco_volcanic_fop fv;
               assert(pco_volcanic_decode_fop(mw + off, mdw - off, &fv, NULL));
               if (fv.op == PCO_VOLCANIC_FOP_FMOV &&
                   fv.dst0.bank == PCO_VOLCANIC_BANK_TEMP && fv.dst0.index == 0U &&
                   fv.src2.bank == PCO_VOLCANIC_BANK_SC && fv.src2.index == 0U &&
                   fv.sf == PCO_VOLCANIC_SF_0 && fv.fence_wait == 0U) {
                  saw_wg = true;
               }
            }
            off += len;
         }
         assert(saw_wg);
         if (mi == 7U || mi == 9U)
            assert(!saw_any_mov);
      }
      assert(unsetenv("PVR_VOLCANIC_WGID_BANK") == 0);
      ralloc_free(b.shader);
   }

   /* 2b2. Retest #50 ZERO-CTRL.LIMM / ZERO-SLOT / ZERO-ISA_MOV / ZERO-dual-SC
    *      check on exact 128-wide iadd_sg and fma32 SSBO compute kernels.
    */
   for (unsigned kind = 0; kind < 2U; ++kind) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     kind == 0U ? "volcanic_iadd_sg_nolimm"
                                                                : "volcanic_fma32_nolimm");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *off = nir_ishl_imm(&b, gid, 2);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 2, 32, nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                              .desc_set = 0, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *out;
      if (kind == 0U) {
         out = nir_iadd_imm(&b, gid, 1);
      } else {
         nir_def *val = nir_load_ssbo(&b, 1, 32, desc, off, .align_mul = 4);
         out = nir_fadd_imm(&b, nir_fmul_imm(&b, val, 3.0f), 1.0f);
      }
      nir_store_ssbo(&b, out, desc, off, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_binding_data bind0 = { .buffer_offset_is_zero = true };
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0, .count = 1 };
      data.common.vtxins = 1;
      data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] =
         (pco_range){ .start = 0, .count = 3 };
      data.common.coeffs = 3;
      data.common.desc_sets[0].range = (pco_range){ .start = 0, .count = 4 };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0, .count = 4, .stride = 4 };
      data.common.shareds = 8;
      data.cs.workgroup_size[0] = 128;
      data.cs.workgroup_size[1] = 1;
      data.cs.workgroup_size[2] = 1;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(sh != NULL);
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
      const uint32_t *w = pco_shader_binary_data(sh);
      const unsigned dw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      validate_volcanic_binary_stream(w, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_imul_sc1b2 = false;
      for (unsigned off_w = 0; off_w < dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off_w]);
         unsigned len = pco_volcanic_packet_len(w + off_w, dw - off_w);
         assert(fam != PCO_VOLCANIC_FAM_MOV);
         if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl ct;
            assert(pco_volcanic_decode_ctrl(w + off_w, dw - off_w, &ct, NULL));
            assert(ct.op != PCO_VOLCANIC_CTRL_LIMM);
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int iv;
            assert(pco_volcanic_decode_int(w + off_w, dw - off_w, &iv, NULL));
            assert(iv.dst0.bank != PCO_VOLCANIC_BANK_SLOT &&
                   iv.src0.bank != PCO_VOLCANIC_BANK_SLOT &&
                   iv.src1.bank != PCO_VOLCANIC_BANK_SLOT &&
                   iv.src2.bank != PCO_VOLCANIC_BANK_SLOT);
            if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD || iv.pred_out_en) {
               assert(!(iv.src0.bank == PCO_VOLCANIC_BANK_SC &&
                        iv.src1.bank == PCO_VOLCANIC_BANK_SC));
            } else if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_MUL) {
               assert(!(iv.src0.bank == PCO_VOLCANIC_BANK_SC &&
                        iv.src2.bank == PCO_VOLCANIC_BANK_SC));
               /* Fence selection may change when the result feeds DMA. */
               iv.sf = PCO_VOLCANIC_SF_0;
               iv.fence_wait = 0;
               uint32_t normalized[4];
               if (pco_volcanic_encode_int(&iv, normalized) == 4U &&
                   normalized[0] == 0x10102020U &&
                   normalized[1] == 0x01902400U &&
                   normalized[2] == 0x040c0a98U &&
                   normalized[3] == 0x80008000U) {
                  saw_imul_sc1b2 = true;
               }
            }
         } else if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop fv;
            assert(pco_volcanic_decode_fop(w + off_w, dw - off_w, &fv, NULL));
            assert(fv.dst0.bank != PCO_VOLCANIC_BANK_SLOT &&
                   fv.src0.bank != PCO_VOLCANIC_BANK_SLOT &&
                   fv.src1.bank != PCO_VOLCANIC_BANK_SLOT &&
                   fv.src2.bank != PCO_VOLCANIC_BANK_SLOT);
         }
         off_w += len;
      }
      assert(saw_imul_sc1b2);
      ralloc_free(b.shader);
   }

   /* 2c. PCO_OP_SHIFT (SHR -> shipping 2-dw BIT_LUT16 0x38 Post-LUT LSR):
    *     first verify exact shipping bit-vector 0x34600278 0xa5b62840, then
    *     verify compiled vi0 >> 7 uses mask_en=1, mask_mode=4, lut=0xaaaa,
    *     src_sel=3, sft1_mode=0, tst_op0=0, sft2_mode=0, sh_c=2, src0=sc59(7),
    *     src1=vi0.
    */
   {
      struct pco_volcanic_bit lsr_ref = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_NONE,
         .sft1_mode = 0,
         .mask_mode = 4,
         .mask_en = true,
         .tst_op0 = 0,
         .src_sel = 3,
         .sft2_mode = 0,
         .lut = 0x0000aaaaU,
         .sh_c = 2,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 8),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      uint32_t lsr_w[4] = { 0 };
      assert(pco_volcanic_encode_bit(&lsr_ref, lsr_w) == 2U);
      assert(lsr_w[0] == 0x34600278U && lsr_w[1] == 0xa5b62840U);

      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_compute_shr_bit");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *shr = nir_ushr_imm(&b, tid, 7);
      nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x48000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, shr, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, num_dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_valid_lsr = false;
      bool saw_cached_st = false;
      for (unsigned off = 0; off < num_dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         unsigned len = pco_volcanic_packet_len(words + off, num_dw - off);
         if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            struct pco_volcanic_bit bit_dec;
            assert(pco_volcanic_decode_bit(words + off, num_dw - off, &bit_dec, NULL));
            assert(bit_dec.src_sel == 2U || bit_dec.src_sel == 3U);
            if (bit_dec.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
               assert(bit_dec.src0.bank != PCO_VOLCANIC_BANK_SH &&
                      bit_dec.src1.bank != PCO_VOLCANIC_BANK_SH);
            }
            if (bit_dec.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL)
               assert(bit_dec.dst0.index <= 1U);
            if (bit_dec.sh_c == 2U && bit_dec.src_sel == 3U &&
                bit_dec.mask_en && bit_dec.mask_mode == 4U &&
                bit_dec.sft1_mode == 0U && bit_dec.sft2_mode == 0U &&
                bit_dec.tst_op0 == 0U && bit_dec.lut == 0x0000aaaaU) {
               assert(len == 2U);
               assert(bit_dec.src0.bank == PCO_VOLCANIC_BANK_SC && bit_dec.src0.index == 59U);
               saw_valid_lsr = true;
            }
          } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
             struct pco_volcanic_ctrl ctrl_dec;
             assert(pco_volcanic_decode_ctrl(words + off, num_dw - off, &ctrl_dec, NULL));
             if (ctrl_dec.op == PCO_VOLCANIC_CTRL_LIMM)
                assert(ctrl_dec.bcc == 1U);
          } else if (fam == PCO_VOLCANIC_FAM_DMA) {
             struct pco_volcanic_dma dma_dec;
             assert(pco_volcanic_decode_dma(words + off, num_dw - off, &dma_dec, NULL));
             if (dma_dec.addr_base.bank == PCO_VOLCANIC_BANK_TEMP)
                assert((dma_dec.addr_base.index & 3U) == 0U);
             else if (dma_dec.addr_base.bank == PCO_VOLCANIC_BANK_SH)
                assert((dma_dec.addr_base.index & 1U) == 0U);
             assert(dma_dec.fence_wait == 1U || dma_dec.fence_wait == 2U);
             if (dma_dec.op == PCO_VOLCANIC_DMA_ST) {
                assert(!dma_dec.cache_bypass && !dma_dec.cache_coherent);
                assert(dma_dec.sf == 4U || dma_dec.sf == 5U);
                assert(dma_dec.fence_set == 0U);
                saw_cached_st = true;
             }
          } else if (fam == PCO_VOLCANIC_FAM_INT) {
             struct pco_volcanic_int int_dec;
             assert(pco_volcanic_decode_int(words + off, num_dw - off, &int_dec, NULL));
             if (int_dec.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL)
                assert(int_dec.dst0.index <= 1U);
             if (int_dec.src0.bank == PCO_VOLCANIC_BANK_INTERNAL)
                assert(int_dec.src0.index <= 1U);
             if (int_dec.src1.bank == PCO_VOLCANIC_BANK_INTERNAL)
                assert(int_dec.src1.index <= 1U);
             /* Hardware INT dst_fmt bit2 (W2[18]) must be 1 for U32/S32/U64. */
             assert(int_dec.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
                    int_dec.dst_fmt == PCO_VOLCANIC_INT_FMT_S32 ||
                    int_dec.dst_fmt == PCO_VOLCANIC_INT_FMT_U64);
             if (int_dec.dst_fmt != PCO_VOLCANIC_INT_FMT_U64) {
                assert(int_dec.src0.bank != PCO_VOLCANIC_BANK_SH);
                if (int_dec.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                    int_dec.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                    int_dec.src0.bank == PCO_VOLCANIC_BANK_SC) {
                   assert(int_dec.src0_fmt == PCO_VOLCANIC_INT_FMT_U8 &&
                          int_dec.src1.bank == PCO_VOLCANIC_BANK_TEMP);
                }
             } else {
                assert(int_dec.src0.bank == PCO_VOLCANIC_BANK_SH);
                assert(int_dec.src1.bank == PCO_VOLCANIC_BANK_INTERNAL &&
                       int_dec.src1.index == 0U);
                assert(int_dec.src2.bank == PCO_VOLCANIC_BANK_TEMP);
                assert(int_dec.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                       (int_dec.dst0.index & 3U) == 0U);
                assert(int_dec.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST);
             }
             if (int_dec.pred_out_en) {
                assert(!int_dec.dest_mask && int_dec.res_fmt == PCO_VOLCANIC_INT_ALU_MOV_TEST);
                assert(int_dec.op >= 3U && int_dec.op <= 8U);
                assert(int_dec.src0.bank != PCO_VOLCANIC_BANK_INTERNAL &&
                       int_dec.src1.bank != PCO_VOLCANIC_BANK_INTERNAL);
             } else {
                assert(int_dec.dest_mask && int_dec.op == PCO_VOLCANIC_INT_TEST_NONE);
             }
          }
         off += len;
      }
      assert(saw_valid_lsr);
      assert(saw_cached_st);
      ralloc_free(b.shader);
   }

   /* 2d. Exact bit-vector checks for FOP.FMOV (SH -> TEMP) and native U64 IADD. */
   {
      const struct {
         uint16_t dst_r;
         uint16_t src_sh;
         uint32_t w0;
         uint32_t w1;
      } fmov_vecs[] = {
         { 0U, 0U, 0x04028e0bU, 0x80400800U },
         { 1U, 0U, 0x04028e1bU, 0x80400800U },
         { 1U, 1U, 0x0402ce1bU, 0x80400800U },
         { 4U, 1U, 0x0502ce0bU, 0x80400800U },
         { 5U, 1U, 0x0502ce1bU, 0x80400800U },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(fmov_vecs); ++i) {
         struct pco_volcanic_fop f = {
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, fmov_vecs[i].dst_r),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SH, fmov_vecs[i].src_sh),
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         };
         uint32_t out[4] = { 0 };
         assert(pco_volcanic_encode_fop(&f, out) == 2U);
         assert(out[0] == fmov_vecs[i].w0 && out[1] == fmov_vecs[i].w1);
      }

      /* Exact hardware U64 IADD vectors (s0=LO32, s1=OFF32, s2=HI32):
       *  - d0=r6, s0=sh0[U64], s1=r3[U32],  s2=r4[U8]: 0010c000 02301240 840c0b98
       *  - d0=r0, s0=r6[U64],  s1=sh3[U32], s2=r7[U8]: 1003c000 22101440 840c0b98
       */
      const struct {
         struct pco_volcanic_reg d0, s0, s1, s2;
         uint32_t w0, w1, w2;
      } u64_vecs[] = {
         {
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 6),
            pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
            0x0010c000U, 0x02301240U, 0x840c0b98U,
         },
         {
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 6),
            pco_vreg(PCO_VOLCANIC_BANK_SH, 3),
            pco_vreg(PCO_VOLCANIC_BANK_TEMP, 7),
            0x1003c000U, 0x22101440U, 0x840c0b98U,
         },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(u64_vecs); ++i) {
         struct pco_volcanic_int u64 = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .dest_mask = true,
            .pred_out_en = false,
            .dst0 = u64_vecs[i].d0,
            .dst1 = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0),
            .src0 = u64_vecs[i].s0,
            .src1 = u64_vecs[i].s1,
            .src2 = u64_vecs[i].s2,
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         uint32_t u64_out[4] = { 0 };
         struct pco_volcanic_int u64_dec;
         assert(pco_volcanic_encode_int(&u64, u64_out) == 3U);
         assert(u64_out[0] == u64_vecs[i].w0 &&
                u64_out[1] == u64_vecs[i].w1 &&
                u64_out[2] == u64_vecs[i].w2);
         assert(pco_volcanic_decode_int(u64_out, 3U, &u64_dec, NULL));
         assert(u64_dec.dst_fmt == PCO_VOLCANIC_INT_FMT_U64 &&
                u64_dec.dst0.bank == u64_vecs[i].d0.bank &&
                u64_dec.dst0.index == u64_vecs[i].d0.index &&
                u64_dec.src0.bank == u64_vecs[i].s0.bank &&
                u64_dec.src0.index == u64_vecs[i].s0.index &&
                u64_dec.src1.bank == u64_vecs[i].s1.bank &&
                u64_dec.src1.index == u64_vecs[i].s1.index &&
                u64_dec.src2.bank == u64_vecs[i].s2.bank &&
                u64_dec.src2.index == u64_vecs[i].s2.index &&
                u64_dec.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST);
      }

      /* Exact hardware CNDST (P0_FALSE: cc2=3, W0[16]=1, fw=1, sf=5 W1 -> 0x8001535e;
       * P0_TRUE: cc2=1, W0[16]=1, fw=1, sf=5 W1 -> 0x8001135e) & CTRL.BR (fw=2 ->
       * 0003b81c / 0003f81c 80000000) ping-pong vectors (zero wait==set).
       */
      {
         struct pco_volcanic_cond cnd_f = {
            .op = PCO_VOLCANIC_COND_CNDST,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .cc2 = 3U,
            .sf = 5U,
            .fence_wait = 1U,
            .p0 = 1U,
            .neg0 = true,
         };
         struct pco_volcanic_cond cnd_t = cnd_f;
         cnd_t.cc2 = 1U;
         uint32_t cw[4] = { 0 };
         assert(pco_volcanic_encode_cond(&cnd_f, cw) == 1U && cw[0] == 0x8001535eU);
         assert(pco_volcanic_encode_cond(&cnd_t, cw) == 1U && cw[0] == 0x8001135eU);
         struct pco_volcanic_ctrl br_iadd = {
            .op = PCO_VOLCANIC_CTRL_BR,
            .bcc = 2U,
            .fence_wait = 2U,
            .imm = 29U,
            .min_words = 2U,
         };
         struct pco_volcanic_ctrl br_fma = br_iadd;
         br_fma.imm = 31U;
         uint32_t bw[4] = { 0 };
         assert(pco_volcanic_encode_ctrl(&br_iadd, bw) == 2U &&
                bw[0] == 0x0003b81cU && bw[1] == 0x80000000U);
         assert(pco_volcanic_encode_ctrl(&br_fma, bw) == 2U &&
                bw[0] == 0x0003f81cU && bw[1] == 0x80000000U);
      }

      /* Regression: NIR FADD + FMIN + FMAX must emit FOP.FADD and FOP.FCOMP
       * with src1 == sc0 and the second operand in src2.
       */
      {
         nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(volcanic_ctx),
                                                         "volcanic_fop_src2_check");
         fb.shader->info.internal = false;
         fb.shader->info.workgroup_size[0] = 64;
         fb.shader->info.workgroup_size[1] = 1;
         fb.shader->info.workgroup_size[2] = 1;

         nir_def *tid = nir_load_local_invocation_index(&fb);
         nir_def *off = nir_ishl_imm(&fb, tid, 2);
         nir_def *base = nir_vec2(&fb, nir_iadd_imm(&fb, off, 0x48000), nir_imm_int(&fb, 0));
         nir_def *x = nir_load_global_2x32(&fb, 1, 32, base, .align_mul = 4);
         nir_def *added = nir_fadd_imm(&fb, x, 1.0);
         nir_def *clamped = nir_fmax(&fb, nir_fmin(&fb, added, nir_imm_float(&fb, 2.0f)),
                                     nir_imm_float(&fb, 0.0f));
         nir_store_global_2x32(&fb, clamped, base, .write_mask = 1, .align_mul = 4);

         pco_data fdata = { 0 };
         pco_shader *fsh = compile_compute_end_to_end(volcanic_ctx, fb.shader, &fdata, mem_ctx);
         assert(pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK);
         const uint32_t *fw = pco_shader_binary_data(fsh);
         const unsigned fdw = pco_shader_binary_size(fsh) / sizeof(uint32_t);
         validate_volcanic_binary_stream(fw, fdw, NULL, NULL, NULL, NULL, NULL);
         bool saw_fadd = false, saw_fcomp = false;
         for (unsigned off_w = 0; off_w < fdw; ) {
            enum pco_volcanic_family fam = pco_volcanic_classify_w0(fw[off_w]);
            unsigned len = pco_volcanic_packet_len(fw + off_w, fdw - off_w);
            if (fam == PCO_VOLCANIC_FAM_FOP) {
               struct pco_volcanic_fop f;
               assert(pco_volcanic_decode_fop(fw + off_w, fdw - off_w, &f, NULL));
               if (f.op == PCO_VOLCANIC_FOP_FADD) {
                  assert(f.src1.bank == PCO_VOLCANIC_BANK_SC && f.src1.index == 0U);
                  assert(!(f.src2.bank == PCO_VOLCANIC_BANK_SC && f.src2.index == 0U));
                  saw_fadd = true;
               } else if (f.op == PCO_VOLCANIC_FOP_FCOMP) {
                  assert(f.src1.bank == PCO_VOLCANIC_BANK_SC && f.src1.index == 0U);
                  saw_fcomp = true;
               }
            }
            off_w += len;
         }
         assert(saw_fadd && saw_fcomp);
         ralloc_free(fb.shader);
      }
   }

   /* 3. nir_op_bit_count lowers in NIR to verified Volcanic integer ALU ops
    *    via lower_bit_count = true rather than failing closed on PCO_OP_CBS.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_lower_bit_count");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *cnt = nir_bit_count(&b, tid);
      nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0x50000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, cnt, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(pco_shader_binary_size(shader) > 0U);
      ralloc_free(b.shader);
   }

   /* 4. Volcanic LLM compute regressions:
    *    - AF32 FSIN/FCOS with BRN73233 guard (zero folded abs/neg on AF32),
    *    - BIT_LUT16-only (0x38) logical/bitwise ops ([V-PROBE:bit_3in_mux]),
    *    - zero ISA_INT 2-TEMP read-port conflicts when s2 == TEMP,
    *    - ISA_MOV conv_fmt placed in +0x40 (idx_addr) with +0x38 (conv_fmt) == #0,
    *    - IEEE-754 FP16 f2f32/f2f16 lowered in NIR to pure 32-bit Volcanic ops.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_llm_ops_regression");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x60000),
                               nir_imm_int(&b, 0));
      nir_def *raw = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      nir_def *prod = nir_imul(&b, raw, nir_iadd_imm(&b, tid, 3));
      nir_def *masked = nir_ixor(&b, nir_iand_imm(&b, prod, 0x3fff), nir_ior_imm(&b, tid, 1));
      nir_def *flt = nir_u2f32(&b, masked);
      nir_def *s = nir_fsin(&b, nir_fneg(&b, flt));
      nir_def *c = nir_fcos(&b, nir_fabs(&b, flt));
      nir_def *h = nir_f2f16(&b, nir_fadd(&b, s, c));
      nir_def *back = nir_f2f32(&b, h);
      nir_def *out_u = nir_f2u32(&b, back);
      nir_store_global_2x32(&b, out_u, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *w = pco_shader_binary_data(shader);
      const unsigned dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(w, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_fsin = false, saw_fcos = false, saw_bit16 = false, saw_mov_conv = false;
      for (unsigned off = 0; off < dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off]);
         unsigned len = pco_volcanic_packet_len(w + off, dw - off);
         if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl cv;
            assert(pco_volcanic_decode_ctrl(w + off, dw - off, &cv, NULL));
            /* Shipping DXT-48-1536 compute shaders emit 0 CTRL.LIMM (use SH const pool). */
            assert(cv.op != PCO_VOLCANIC_CTRL_LIMM);
         } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            struct pco_volcanic_bit bv;
            assert(pco_volcanic_decode_bit(w + off, dw - off, &bv, NULL));
            assert(bv.sh_c != 3U && bv.sh_c != 4U);
            if (bv.dst0.bank == PCO_VOLCANIC_BANK_TEMP) {
               assert(bv.src0.bank != PCO_VOLCANIC_BANK_SH &&
                      bv.src1.bank != PCO_VOLCANIC_BANK_SH);
            }
            saw_bit16 = true;
         } else if (fam == PCO_VOLCANIC_FAM_AF32) {
            struct pco_volcanic_af32 a;
            assert(pco_volcanic_decode_af32(w + off, dw - off, &a, NULL));
            if (a.op == PCO_VOLCANIC_AF32_FSIN) {
               assert(!a.src_abs && !a.src_neg); /* BRN73233 */
               saw_fsin = true;
            } else if (a.op == PCO_VOLCANIC_AF32_FCOS) {
               assert(!a.src_abs && !a.src_neg); /* BRN73233 */
               saw_fcos = true;
            }
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int iv;
            assert(pco_volcanic_decode_int(w + off, dw - off, &iv, NULL));
            /* Zero 2-TEMP read-port conflicts with s2 == TEMP. */
            if (iv.src2.bank == PCO_VOLCANIC_BANK_TEMP) {
               assert(iv.src0.bank != PCO_VOLCANIC_BANK_TEMP &&
                      iv.src1.bank != PCO_VOLCANIC_BANK_TEMP);
            }
            /* Zero unshipped 32-bit IADD reading SH directly into TEMP. */
            if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                iv.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                iv.dst_fmt != PCO_VOLCANIC_INT_FMT_U64) {
               assert(iv.src0.bank != PCO_VOLCANIC_BANK_SH &&
                      iv.src1.bank != PCO_VOLCANIC_BANK_SH);
            }
            /* Zero unshipped IADD TEMP + SC -> INTERNAL. */
            if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                iv.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL) {
               assert(!(iv.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                        iv.src1.bank == PCO_VOLCANIC_BANK_SC));
            }
         } else if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop fv;
            assert(pco_volcanic_decode_fop(w + off, dw - off, &fv, NULL));
            /* Never flush integers/pointers/offsets through plain FOP.FMOV (FTZ < 0x00800000). */
            if (fv.op == PCO_VOLCANIC_FOP_FMOV &&
                !fv.src2_neg && !fv.src2_abs && !fv.src2_flr) {
               assert(fv.src2.bank == PCO_VOLCANIC_BANK_SC && fv.src2.index == 0U);
            }
         } else if (fam == PCO_VOLCANIC_FAM_MOV) {
            struct pco_volcanic_mov mv;
            assert(pco_volcanic_decode_mov(w + off, dw - off, &mv, NULL));
            /* Hardware CONV_FMT lives in +0x40 (idx_addr); +0x38 (conv_fmt) == #0. */
            assert(mv.conv_fmt.bank == PCO_VOLCANIC_BANK_IMM && mv.conv_fmt.index == 0U);
            if (mv.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && mv.idx_addr.index != 0U)
               saw_mov_conv = true;
         }
         off += len;
      }
      assert(saw_fsin && saw_fcos && saw_bit16 && saw_mov_conv);
      ralloc_free(b.shader);
   }

   /* 5. Spilled single-slot shared stores and loads use the SH base directly.
    *    All address arithmetic must preserve the low bits of integer values.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_add64_32_no_ftz");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, tid, 2);
      nir_store_shared(&b, tid, off, .write_mask = 1, .align_mul = 4);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, off, nir_imm_int(&b, 4));
      nir_def *v = nir_load_shared(&b, 1, 32, peer, .align_mul = 4);
      nir_def *dst = nir_vec2(&b, nir_iadd_imm(&b, off, 0x70000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, v, dst, .write_mask = 1, .align_mul = 4);

      pco_data data = { .cs.global_shmem = true };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *w = pco_shader_binary_data(shader);
      const unsigned dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(w, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_u64_add = false;
      unsigned stores = 0;
      unsigned store_wait = 0;
      bool saw_store_wait = false;
      for (unsigned off_w = 0; off_w < dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off_w]);
         unsigned len = pco_volcanic_packet_len(w + off_w, dw - off_w);
         if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop fv;
            assert(pco_volcanic_decode_fop(w + off_w, dw - off_w, &fv, NULL));
            if (fv.op == PCO_VOLCANIC_FOP_FMOV &&
                !fv.src2_neg && !fv.src2_abs && !fv.src2_flr) {
               assert(fv.src2.bank == PCO_VOLCANIC_BANK_SC && fv.src2.index == 0U);
            }
         } else if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma;
            assert(pco_volcanic_decode_dma(w + off_w, dw - off_w, &dma, NULL));
            if (dma.op == PCO_VOLCANIC_DMA_ST) {
               /* Shared store first, observable global output second. */
               assert(!dma.cache_coherent && !dma.cache_bypass);
               assert(dma.sf == 4 || dma.sf == 5);
               if (stores == 0) {
                  assert(dma.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
                         dma.addr_base.index == data.cs.shmem.start &&
                         dma.addr_off.bank == PCO_VOLCANIC_BANK_TEMP);
               }
               store_wait = 1U << (dma.sf - 4);
               stores++;
            } else if (dma.op == PCO_VOLCANIC_DMA_LD) {
               assert(saw_store_wait);
            }
            assert(dma.op != PCO_VOLCANIC_DMA_IDF);
         } else if (fam == PCO_VOLCANIC_FAM_CTRL && stores == 1) {
            struct pco_volcanic_ctrl ctrl;
            assert(pco_volcanic_decode_ctrl(w + off_w, dw - off_w, &ctrl, NULL));
            if (ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_wait & store_wait))
               saw_store_wait = true;
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int iv;
            assert(pco_volcanic_decode_int(w + off_w, dw - off_w, &iv, NULL));
            if (iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                iv.dst_fmt == PCO_VOLCANIC_INT_FMT_U64)
               saw_u64_add = true;
         }
         off_w += len;
      }
      assert(!saw_u64_add && stores == 2 && saw_store_wait);
      ralloc_free(b.shader);
   }

   /* 6. Volcanic CNDSM loop-break guard: loop break inside an if must emit
    *    ISA_COND.CNDSM with non-zero 11-bit adj (e.g. adj=3 -> 0x8028801e)
    *    and p0=0, never adj=0 (hardware RESET_EP no-op -> infinite loop).
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_cndsm_loop_break_adj");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *bound_addr = nir_vec2(&b, nir_imm_int(&b, 0x80400), nir_imm_int(&b, 0));
      nir_def *bound = nir_load_global_2x32(&b, 1, 32, bound_addr, .align_mul = 4);
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_variable *idx = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, idx, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, idx);
         nir_push_if(&b, nir_uge(&b, i, bound));
         {
            nir_jump(&b, nir_jump_break);
         }
         nir_pop_if(&b, NULL);

         nir_def *a = nir_load_var(&b, acc);
         nir_store_var(&b, acc, nir_iadd(&b, a, nir_iadd(&b, i, tid)), 1);
         nir_store_var(&b, idx, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, NULL);

      nir_def *res = nir_load_var(&b, acc);
      nir_def *dst = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x80000),
                              nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, res, dst, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *w = pco_shader_binary_data(shader);
      const unsigned dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(w, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_cndsm_adj = false;
      for (unsigned off_w = 0; off_w < dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off_w]);
         unsigned len = pco_volcanic_packet_len(w + off_w, dw - off_w);
         if (fam == PCO_VOLCANIC_FAM_COND) {
            struct pco_volcanic_cond cv;
            assert(pco_volcanic_decode_cond(w + off_w, dw - off_w, &cv, NULL));
            if (cv.op == PCO_VOLCANIC_COND_CNDSM) {
               assert(cv.p0 == 0U);
               assert(cv.adj >= 2U && cv.adj <= 2047U);
               saw_cndsm_adj = true;
            }
         }
         off_w += len;
      }
      assert(saw_cndsm_adj);
      ralloc_free(b.shader);
   }

   /* 12. WG=512 multi-slot barrier shader with 32 cross-barrier tid+k*512
    * expressions (mirroring unrolled RMSNorm): Volcanic 128-wide USRM budget
    * must rematerialize cheap const-ALU and keep ALIGN8(temps) + ALIGN8(vtxins)
    * <= 56 (4 slots * 56 == 224 usable 128-wide USRM regs) with zero spilling.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "wg512_barrier_usrm_budget");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 512U * 4U;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *cols[32];
      nir_def *acc = nir_imm_int(&b, 0);
      for (unsigned k = 0; k < 32; k++) {
         cols[k] = nir_iadd_imm(&b, tid, k * 512U);
         acc = nir_iadd(&b, acc, cols[k]);
      }
      nir_store_shared(&b, acc, nir_ishl_imm(&b, tid, 2), .write_mask = 1, .align_mul = 4);
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *peer = nir_load_shared(&b, 1, 32, nir_ishl_imm(&b, nir_ixor(&b, tid, nir_imm_int(&b, 1)), 2), .align_mul = 4);
      nir_def *acc2 = peer;
      for (unsigned k = 0; k < 32; k++)
         acc2 = nir_ixor(&b, acc2, cols[k]);
      nir_def *dst = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x80000),
                              nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, acc2, dst, .write_mask = 1, .align_mul = 4);

      pco_data data = { .cs.global_shmem = true };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

      unsigned temps_aligned = (data.common.temps + 7U) & ~7U;
      unsigned vtxins_aligned = (MAX2(data.common.vtxins, 4U) + 7U) & ~7U;
      assert(temps_aligned + vtxins_aligned <= 56U);

      const uint32_t *w = pco_shader_binary_data(shader);
      const unsigned dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(w, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_idf = false;
      bool saw_membarrier3 = false;
      bool saw_wgbarrier = false;
      for (unsigned off_w = 0; off_w < dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[off_w]);
         unsigned len = pco_volcanic_packet_len(w + off_w, dw - off_w);
         if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dv;
            assert(pco_volcanic_decode_dma(w + off_w, dw - off_w, &dv, NULL));
            if (dv.op == PCO_VOLCANIC_DMA_ST)
               assert(!dv.cache_bypass && !dv.cache_coherent);
            if (dv.op == PCO_VOLCANIC_DMA_IDF)
               saw_idf = true;
            if (dv.op == PCO_VOLCANIC_DMA_MEMBARRIER3 && dv.persist == 2U)
               saw_membarrier3 = true;
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl cv;
            assert(pco_volcanic_decode_ctrl(w + off_w, dw - off_w, &cv, NULL));
            if (cv.op == PCO_VOLCANIC_CTRL_WGBARRIER && w[off_w] == 0x8000075cU)
               saw_wgbarrier = true;
         }
         off_w += len;
      }
      assert(saw_idf && saw_membarrier3 && saw_wgbarrier);
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

/* A peer read must see shared memory. A peer write also invalidates the
 * owner's private copy, even when the shader has a dominating owner write.
 */
static void test_forward_lane_loads(pco_ctx *ctx)
{
   for (unsigned peer_writes = 0; peer_writes <= 1; peer_writes++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "shared_owner");
      b.shader->info.workgroup_size[0] = 128;
      nir_variable *array = nir_variable_create(b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 128, 0), "values");
      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_deref_instr *base = nir_build_deref_var(&b, array);
      nir_deref_instr *own = nir_build_deref_array(&b, base, tid);
      nir_deref_instr *peer = nir_build_deref_array(&b, base, nir_ixor(&b, tid, nir_imm_int(&b, 1)));
      nir_store_deref(&b, own, tid, 1);
      if (peer_writes)
         nir_store_deref(&b, peer, tid, 1);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *self_value = nir_load_deref(&b, own);
      nir_def *peer_value = nir_load_deref(&b, peer);
      nir_def *sum = nir_iadd(&b, self_value, peer_value);
      assert(pco_nir_forward_lane_loads(b.shader) == !peer_writes);
      assert((nir_def_as_alu(sum)->src[0].src.ssa == self_value) == !!peer_writes);
      assert(nir_def_as_alu(sum)->src[1].src.ssa == peer_value);
      nir_validate_shader(b.shader, "forward shared owner reads");
      ralloc_free(b.shader);
   }
}

static void test_shared_reductions(pco_ctx *ctx)
{
   const char *names[] = {
      "shared_tree_tail", "shared_tree_reference",
      "shared_tree_maximum", "shared_tree_max_reference",
   };
   for (unsigned i = 0; i < ARRAY_SIZE(names); i++) {
      const bool observe_peers = i % 2;
      const bool maximum = i >= 2;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "%s", names[i]);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_variable *array = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_float_type(), 128, 0), "values");
      nir_deref_instr *base = nir_build_deref_var(&b, array);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *offset = nir_ishl_imm(&b, lane, 2);
      nir_def *input = nir_vec2(&b, nir_iadd_imm(&b, offset, 0x60000), nir_imm_int(&b, 0));
      nir_deref_instr *own = nir_build_deref_array(&b, base, lane);
      nir_store_deref(&b, own, nir_load_global_2x32(&b, 1, 32, input, .align_mul = 4), 1);

      for (unsigned stride = 64; stride; stride /= 2) {
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_push_if(&b, stride == 1 ? nir_ieq_imm(&b, lane, 0)
                                    : nir_ult_imm(&b, lane, stride));
         nir_def *index = stride == 1 ? nir_imm_int(&b, 1)
                                     : nir_iadd_imm(&b, lane, stride);
         nir_deref_instr *peer = nir_build_deref_array(&b, base, index);
         nir_def *left = nir_load_deref(&b, own);
         nir_def *right = nir_load_deref(&b, peer);
         nir_def *value = maximum ? nir_fmax(&b, left, right) : nir_fadd(&b, left, right);
         nir_store_deref(&b, own, value, 1);
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      if (!observe_peers && !maximum)
         nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
      nir_def *output = nir_vec2(&b, nir_iadd_imm(&b, offset, 0x70000), nir_imm_int(&b, 0));
      nir_deref_instr *result = maximum && !observe_peers
         ? nir_build_deref_array_imm(&b, base, 0) : own;
      nir_store_global_2x32(&b, nir_load_deref(&b, result), output, .write_mask = 1, .align_mul = 4);
      if (!observe_peers && !maximum)
         nir_pop_if(&b, NULL);

      pco_data data = { .cs.global_shmem = true };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(b.shader->info.shared_size ==
             (128U + (observe_peers ? 0 : maximum ? 8 : 16)) * sizeof(uint32_t));
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned size = pco_shader_binary_size(shader) / sizeof(*words);
      if (PCO_DEBUG_PRINT(BINARY)) {
         const pco_common_data *common = &shader->data.common;
         printf("%s const_pool sh%u:", b.shader->info.name, common->const_pool_sh_start);
         for (unsigned i = 0; i < common->const_pool_count; i++)
            printf(" %08x", common->const_pool[i]);
         puts("");
      }
      unsigned bursts = 0, publications = 0;
      for (unsigned off = 0; off < size; off += pco_volcanic_packet_len(words + off, size - off)) {
         if (pco_volcanic_classify_w0(words[off]) != PCO_VOLCANIC_FAM_DMA)
            continue;
         struct pco_volcanic_dma dma;
         assert(pco_volcanic_decode_dma(words + off, size - off, &dma, NULL));
         if (dma.op == PCO_VOLCANIC_DMA_ST &&
             dma.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
             dma.addr_base.index == data.cs.shmem.start)
            publications++;
         if (dma.op == PCO_VOLCANIC_DMA_LD && dma.burst_bytes.index == 32) {
            assert(dma.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
                   dma.addr_base.index == data.cs.shmem.start &&
                   dma.addr_off.bank == PCO_VOLCANIC_BANK_TEMP);
            bursts++;
         }
      }
      assert(bursts == (observe_peers ? 0U : 3U));
      if (!observe_peers)
         assert(publications == (maximum ? 3U : 2U));
      ralloc_free(b.shader);
   }
}

struct volcanic_test_stream {
   const uint32_t *words;
   unsigned count;
};

#define EXPECT_PACKET(stream, type, packet) do { \
   unsigned length; \
   assert(pco_volcanic_decode_##type((stream)->words, (stream)->count, \
                                     &(packet), &length)); \
   (stream)->words += length; \
   (stream)->count -= length; \
} while (0)

static void expect_volcanic_ctrl(struct volcanic_test_stream *stream,
                                 enum pco_volcanic_ctrl_op op, unsigned wait)
{
   struct pco_volcanic_ctrl ctrl;
   EXPECT_PACKET(stream, ctrl, ctrl);
   assert(ctrl.op == op && ctrl.fence_wait == wait);
}

static void expect_volcanic_fop(struct volcanic_test_stream *stream, unsigned dst,
                                enum pco_volcanic_fop_fmt fmt, unsigned wait,
                                enum pco_volcanic_sf sf)
{
   struct pco_volcanic_fop fop;
   EXPECT_PACKET(stream, fop, fop);
   assert(fop.dst0.bank == PCO_VOLCANIC_BANK_TEMP && fop.dst0.index == dst);
   assert(fop.dst0_fmt == fmt && fop.fence_wait == wait && fop.sf == sf);
}

static void test_volcanic_atomic_wait(pco_ctx *ctx)
{
   enum { CHAIN, BLOCK_EXIT, STORE };
   for (unsigned mode = CHAIN; mode <= STORE; mode++) {
      pco_builder b = volcanic_schedule_test_builder(ctx, "atomic_wait");
      pco_shader *shader = b.func->parent_shader;
      shader->data.common.temps = 5;
      pco_ref data = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
      pco_ref result = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);

      /* Only a local ALU chain may exchange W0 and W1 here. */
      if (mode == STORE) {
         pco_st32_buffer(&b, data, drc, pco_ref_imm8(1),
                         pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2),
                         pco_ref_hwreg(0, PCO_REG_CLASS_TEMP));
         pco_wdf(&b, drc);
      } else {
         for (unsigned i = 0; i < 3; i++)
            pco_iadd32(&b, data, data, pco_ref_imm32(1), pco_ref_null());
      }
      if (mode == BLOCK_EXIT) {
         pco_block *block = pco_block_create(b.func);
         block->cf_node.parent = &b.func->cf_node;
         list_addtail(&block->cf_node.link, &b.func->body);
         b = pco_builder_create(b.func, pco_cursor_after_block(block));
      }
      pco_atomic(&b, result, drc, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 3),
                 .atom_op = PCO_ATOM_OP_ADD);
      pco_wdf(&b, drc);
      pco_mbyp(&b, pco_ref_hwreg(4, PCO_REG_CLASS_TEMP), result);
      pco_nop(&b, .end = true);
      pco_encode_ir(ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

      struct volcanic_test_stream stream = {
         .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
      };
      struct pco_volcanic_int alu;
      struct pco_volcanic_dma dma;
      if (mode == STORE) {
         EXPECT_PACKET(&stream, dma, dma);
         assert(dma.op == PCO_VOLCANIC_DMA_ST && dma.sf == 4 && !dma.fence_wait);
      } else {
         unsigned wait = 0, signal = mode == CHAIN ? 2 : 1;
         for (unsigned i = 0; i < 3; i++) {
            EXPECT_PACKET(&stream, int, alu);
            assert(alu.fence_wait == wait && alu.dst0.index == 2);
            assert(alu.sf == (signal == 1 ? PCO_VOLCANIC_SF_0 : PCO_VOLCANIC_SF_ALT));
            wait = signal;
            signal = 3 - signal;
         }
      }
      if (mode != CHAIN)
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      EXPECT_PACKET(&stream, dma, dma);
      assert(dma.op == PCO_VOLCANIC_DMA_ATOM32 && dma.atomop == PCO_VOLCANIC_ATOM_ADD);
      assert(dma.sf == 1 && dma.fence_set == 1 && dma.fence_wait == (mode == CHAIN ? 2 : 0));
      assert(dma.data.index == 2 && dma.dst.index == 3);
      EXPECT_PACKET(&stream, int, alu);
      assert(!alu.fence_wait && alu.dst0.index == 4 && alu.sf == PCO_VOLCANIC_SF_0);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 1);
      assert(!stream.count);
      ralloc_free(shader->nir);
   }
}

static void test_volcanic_graphics_floor(pco_ctx *ctx, mesa_shader_stage stage)
{
   nir_builder nir = nir_builder_init_simple_shader(stage, pco_ctx_nir_options(ctx),
                                                    "graphics_rounding");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 2;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
   pco_ref src = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref dst = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   pco_fflr(&b, dst, src);
   pco_fceil(&b, dst, src);
   pco_nop(&b, .end = true);
   assert(pco_encode_volcanic_shader(ctx, shader));

   struct volcanic_test_stream stream = {
      .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
   };
   struct pco_volcanic_fop floor;
   EXPECT_PACKET(&stream, fop, floor);
   assert(floor.op == PCO_VOLCANIC_FOP_FMOV && floor.src2_flr &&
          floor.src2.bank == PCO_VOLCANIC_BANK_TEMP && floor.src2.index == 0);
   struct pco_volcanic_bit sign;
   EXPECT_PACKET(&stream, bit, sign);
   assert(sign.lut == 0x6666U && sign.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
          sign.src0.index == src.val);
   EXPECT_PACKET(&stream, fop, floor);
   assert(floor.op == PCO_VOLCANIC_FOP_FMOV && floor.src2_flr &&
          floor.src2.bank == sign.dst0.bank && floor.src2.index == sign.dst0.index);
   EXPECT_PACKET(&stream, bit, sign);
   assert(sign.lut == 0x6666U && sign.src0.bank == floor.dst0.bank &&
          sign.src0.index == floor.dst0.index && sign.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
          sign.dst0.index == dst.val);
   ralloc_free(nir.shader);
}

/* The PCO constant indices belong to Rogue. Volcanic has 1.0 in SC1
 * and must materialize both fractional values without a compute SH upload.
 */
static void test_volcanic_graphics_constant_moves(pco_ctx *ctx, mesa_shader_stage stage)
{
   nir_builder nir = nir_builder_init_simple_shader(stage, pco_ctx_nir_options(ctx),
                                                    "volcanic_graphics_constants");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 5;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
   const unsigned regs[] = { 64, 77, 78, 64 };
   for (unsigned i = 0; i < ARRAY_SIZE(regs); ++i)
      pco_mbyp(&b, pco_ref_hwreg(i, PCO_REG_CLASS_TEMP),
               pco_ref_hwreg(regs[i], PCO_REG_CLASS_CONST));
   if (stage == MESA_SHADER_FRAGMENT) {
      pco_ref packed = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);
      pco_pck(&b, packed, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 4),
              .pck_fmt = PCO_PCK_FMT_U8888, .scale = true, .rpt = 4);
      pco_mbyp(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), packed, .end = true);
   } else {
      pco_uvsw_write(&b, pco_ref_hwreg(3, PCO_REG_CLASS_TEMP), pco_ref_imm8(2));
      pco_uvsw_write(&b, pco_ref_hwreg(64, PCO_REG_CLASS_CONST), pco_ref_imm8(0));
      pco_uvsw_write_emit_endtask(&b, pco_ref_hwreg(78, PCO_REG_CLASS_CONST),
                                  pco_ref_imm8(1));
      pco_nop(&b, .end = true);
   }
   assert(pco_encode_volcanic_shader(ctx, shader));
   assert(shader->data.common.const_pool_count == 0);

   struct volcanic_test_stream stream = {
      .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
   };
   struct pco_volcanic_fop fmov;
   struct pco_volcanic_ctrl load;
   struct pco_volcanic_int copy;
   unsigned previous_slot = ~0U, previous_wait = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(regs); ++i) {
      if (regs[i] == 64) {
         EXPECT_PACKET(&stream, fop, fmov);
         assert(fmov.op == PCO_VOLCANIC_FOP_FMOV);
         assert(fmov.dst0.bank == PCO_VOLCANIC_BANK_TEMP && fmov.dst0.index == i);
         assert(fmov.src2.bank == PCO_VOLCANIC_BANK_SC && fmov.src2.index == 1);
         continue;
      }

      EXPECT_PACKET(&stream, ctrl, load);
      assert(load.op == PCO_VOLCANIC_CTRL_LIMM && load.bcc == 1);
      assert(load.imm == (i == 1 ? 0x3e000000U : 0x3d800000U));
      if (load.dst == previous_slot)
         assert(load.fence_wait & previous_wait);

      EXPECT_PACKET(&stream, int, copy);
      assert(copy.res_fmt == PCO_VOLCANIC_INT_ALU_ADD && copy.dst_fmt == PCO_VOLCANIC_INT_FMT_U32);
      assert(copy.dst0.bank == PCO_VOLCANIC_BANK_TEMP && copy.dst0.index == i);
      assert(copy.src0.bank == PCO_VOLCANIC_BANK_SLOT && copy.src0.index == load.dst);
      assert(copy.src1.bank == PCO_VOLCANIC_BANK_SC && copy.src1.index == 0);
      assert(copy.sf == PCO_VOLCANIC_SF_0 || copy.sf == PCO_VOLCANIC_SF_ALT);
      previous_slot = load.dst;
      previous_wait = copy.sf == PCO_VOLCANIC_SF_0 ? 1U : 2U;
   }
   if (stage == MESA_SHADER_FRAGMENT) {
      struct pco_volcanic_mov pack;
      EXPECT_PACKET(&stream, mov, pack);
      assert(pack.src.bank == PCO_VOLCANIC_BANK_TEMP && pack.src.index == 0);
      assert(pack.dst.bank == PCO_VOLCANIC_BANK_TEMP && pack.dst.index == 4);
      assert(pack.idx_addr.index == 59 && pack.idx_mod.index == 4);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_OLCHK, 0);
      struct pco_volcanic_psb_wr output;
      EXPECT_PACKET(&stream, psb_wr, output);
      assert(output.pout == 0 && output.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
             output.src0.index == 4 && output.fence_wait == 1);
   } else {
      struct pco_volcanic_emi output;
      struct pco_volcanic_ctrl drain;
      EXPECT_PACKET(&stream, emi, output);
      assert(output.op == PCO_VOLCANIC_EMI_UVSW_WRITE &&
             output.src1.bank == PCO_VOLCANIC_BANK_TEMP && output.src1.index == 3);
      /* r3 is not overwritten before emit_endtask, so no eager D0 drain is needed. */
      EXPECT_PACKET(&stream, ctrl, load);
      assert(load.op == PCO_VOLCANIC_CTRL_LIMM && load.imm == 0x3f800000U);
      EXPECT_PACKET(&stream, emi, output);
      assert(output.op == PCO_VOLCANIC_EMI_UVSW_WRITE &&
             output.src1.bank == PCO_VOLCANIC_BANK_SLOT && output.src1.index == load.dst);
      /* Next LIMM reuses the same SLOT register: lazy D0 drain MUST precede it. */
      EXPECT_PACKET(&stream, ctrl, drain);
      assert(drain.op == PCO_VOLCANIC_CTRL_NOP && drain.fence_set == 1);
      EXPECT_PACKET(&stream, ctrl, load);
      assert(load.op == PCO_VOLCANIC_CTRL_LIMM && load.imm == 0x3d800000U);
      assert(load.dst == output.src1.index);
      EXPECT_PACKET(&stream, emi, output);
      assert(output.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK &&
             output.src1.bank == PCO_VOLCANIC_BANK_SLOT && output.src1.index == load.dst);
   }
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 0);
   assert(stream.count == 0);
   ralloc_free(nir.shader);
}

static void test_volcanic_wait_scoreboard_edges(pco_ctx *ctx)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                    pco_ctx_nir_options(ctx),
                                                    "volcanic_wait_scoreboard_edges");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 32;
   shader->data.cs.global_shmem = true;
   shader->data.cs.shmem.start = 24;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
   pco_ref r[32];
   for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
      r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);
   pco_ref base = pco_ref_hwreg_vec(8, PCO_REG_CLASS_SHARED, 2);
   pco_ref drc = pco_ref_drc(PCO_DRC_0);
   pco_ref one = pco_ref_imm8(1);
   pco_ref i0 = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
   pco_ref sh20 = pco_ref_hwreg(20, PCO_REG_CLASS_SHARED);
   pco_ref sh21 = pco_ref_hwreg(21, PCO_REG_CLASS_SHARED);
   pco_ref shmem = pco_ref_hwreg_vec(24, PCO_REG_CLASS_SHARED, 2);

   pco_fadd(&b, r[0], r[30], r[31]);
   pco_ld_buffer(&b, r[3], drc, one, base, r[29]);
   pco_mbyp(&b, r[10], r[30]);
   pco_ld_buffer(&b, r[4], drc, one, base, r[29]);
   pco_mbyp(&b, r[11], r[10]);
   pco_nop(&b);
   pco_fadd(&b, r[0], r[30], r[31]);
   pco_ld_buffer(&b, r[3], drc, one, shmem, r[0],
                 .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_BYPASS);

   pco_mbyp(&b, i0, sh20);
   pco_copysign(&b, r[12], i0, r[29]);
   pco_mbyp(&b, i0, sh21);
   pco_nop(&b);

   pco_tstz(&b, pco_ref_null(), pco_p0, r[28], .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   pco_fadd(&b, r[13], r[30], r[31], .exec_cnd = PCO_EXEC_CND_E1_Z1);
   pco_tstz(&b, pco_ref_null(), pco_p0, r[28], .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   pco_nop(&b);
   pco_fadd(&b, r[14], r[30], r[31]);
   pco_cndst(&b, pco_ref_null(), pco_ref_null(), pco_p0, one,
             .exec_cnd = PCO_EXEC_CND_EX_ZX, .cnd = PCO_CND_ALWAYS);
   pco_nop(&b);

   pco_fadd(&b, r[19], r[30], r[31]);
   pco_st32_buffer(&b, r[20], drc, one, base, r[29]);
   pco_ld_buffer(&b, r[21], drc, one, base, r[29]);
   pco_nop(&b);

   pco_fadd(&b, r[19], r[30], r[31]);
   pco_st32_buffer(&b, r[20], drc, one, base, r[29]);
   pco_br_next(&b, .exec_cnd = PCO_EXEC_CND_EX_ZX);
   pco_nop(&b);
   pco_fadd(&b, r[19], r[30], r[31]);
   pco_st32_buffer(&b, r[20], drc, one, base, r[29]);
   pco_mutex(&b, one, .mutex_op = PCO_MUTEX_OP_LOCK);
   pco_fadd(&b, r[19], r[30], r[31]);
   pco_st32_buffer(&b, r[20], drc, one, base, r[29]);
   pco_uvsw_write_emit_endtask(&b, r[31], one);

   pco_ref sl0 = pco_ref_hwreg(0, PCO_REG_CLASS_SLOT);
   pco_ref wg_x = pco_ref_hwreg(0, PCO_REG_CLASS_COEFF);
   pco_mbyp(&b, r[16], sl0);
   pco_mbyp(&b, r[17], wg_x);

   pco_nop(&b, .end = true);

   const char *wgid = getenv("PVR_VOLCANIC_WGID_BANK");
   char *saved_wgid = wgid ? strdup(wgid) : NULL;
   assert(setenv("PVR_VOLCANIC_WGID_BANK", "ldmov_flat", 1) == 0);
   assert(pco_encode_volcanic_shader(ctx, shader));
   if (saved_wgid) {
      assert(setenv("PVR_VOLCANIC_WGID_BANK", saved_wgid, 1) == 0);
      free(saved_wgid);
   } else {
      assert(unsetenv("PVR_VOLCANIC_WGID_BANK") == 0);
   }
   struct volcanic_test_stream stream = {
      .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
   };
   struct pco_volcanic_cond cond;
   struct pco_volcanic_dma dma;
   struct pco_volcanic_int alu;
   struct pco_volcanic_bit bit;
   struct pco_volcanic_ctrl ctrl;
   struct pco_volcanic_emi emi;
   EXPECT_PACKET(&stream, cond, cond);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 && !dma.fence_set && !dma.fence_wait);
   EXPECT_PACKET(&stream, int, alu);
   assert(alu.dst0.index == 10 && alu.sf == PCO_VOLCANIC_SF_ALT && !alu.fence_wait);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 && dma.fence_set == 1 && !dma.fence_wait);
   EXPECT_PACKET(&stream, int, alu);
   assert(alu.dst0.index == 11 && alu.sf == PCO_VOLCANIC_SF_0 && alu.fence_wait == 2);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 2 && dma.fence_set == 2 && dma.fence_wait == 1);

   EXPECT_PACKET(&stream, int, alu);
   assert(alu.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL && alu.sf == PCO_VOLCANIC_SF_0);
   EXPECT_PACKET(&stream, bit, bit);
   assert(bit.dst0.index == 12 && bit.sf == PCO_VOLCANIC_SF_ALT && bit.fence_wait == 1);
   EXPECT_PACKET(&stream, int, alu);
   assert(alu.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL && alu.fence_wait == 2);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);

   EXPECT_PACKET(&stream, int, alu);
   assert(alu.pred_out_en && !alu.fence_wait);
   expect_volcanic_fop(&stream, 13, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_ALT);
   EXPECT_PACKET(&stream, int, alu);
   assert(alu.pred_out_en && alu.fence_wait == 2);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   expect_volcanic_fop(&stream, 14, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
   EXPECT_PACKET(&stream, cond, cond);
   assert(cond.fence_wait == 1 && cond.sf == 5);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);

   expect_volcanic_fop(&stream, 19, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_ST && dma.sf == 5);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 && dma.fence_set == 1);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 0);

   for (unsigned consumer = 0; consumer < 3; consumer++) {
      expect_volcanic_fop(&stream, 19, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      EXPECT_PACKET(&stream, dma, dma);
      assert(dma.op == PCO_VOLCANIC_DMA_ST && dma.sf == 5);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      if (consumer == 0) {
         EXPECT_PACKET(&stream, ctrl, ctrl);
         assert(ctrl.op == PCO_VOLCANIC_CTRL_BR && ctrl.fence_wait == 2 && ctrl.imm == 2);
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 0);
      } else if (consumer == 1) {
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_MUTEX, 2);
      } else {
         EXPECT_PACKET(&stream, emi, emi);
         assert(emi.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK && emi.fence_wait == 2);
      }
   }

   EXPECT_PACKET(&stream, int, alu);
   assert(alu.src0.bank == PCO_VOLCANIC_BANK_SLOT && alu.src0.index == 0);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   EXPECT_PACKET(&stream, ctrl, ctrl);
   assert(ctrl.op == PCO_VOLCANIC_CTRL_LIMM && ctrl.dst == 0);
   EXPECT_PACKET(&stream, int, alu);
   assert(alu.src0.bank == PCO_VOLCANIC_BANK_SLOT && alu.src0.index == 0);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   struct pco_volcanic_mov mov;
   EXPECT_PACKET(&stream, mov, mov);
   assert(mov.mov_mode == PCO_VOLCANIC_MOV_LDMOV && mov.sf == 1);

   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 2);
   assert(!stream.count);
   ralloc_free(nir.shader);
}

static void test_volcanic_wait_scoreboard(pco_ctx *ctx)
{
   const char *modes[] = { "multi1", "multi3", "multi7" };
   const char *previous = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved = previous ? strdup(previous) : NULL;
   for (unsigned m = 0; m < ARRAY_SIZE(modes); m++) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", modes[m], 1) == 0);
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_wait_scoreboard");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 32;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_ref r[32];
      for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
         r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);
      pco_ref base = pco_ref_hwreg_vec(8, PCO_REG_CLASS_SHARED, 2);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);
      pco_ref intern = pco_ref_hwreg(0, PCO_REG_CLASS_INTERN);
      pco_ref pair = pco_ref_hwreg_vec(4, PCO_REG_CLASS_TEMP, 2);

      pco_fadd(&b, r[0], r[30], r[31]);
      pco_fadd(&b, r[1], r[0], r[31]);       /* RAW */
      pco_fadd(&b, r[1], r[30], r[31]);      /* WAW */
      pco_nop(&b);
      pco_fadd(&b, r[0], r[30], r[31]);
      pco_mbyp(&b, r[10], r[31]);
      pco_fadd(&b, r[11], r[0], r[10]);      /* W0 and W1 */
      pco_nop(&b);
      pco_fadd(&b, r[0], r[30], r[31]);
      pco_ld_buffer(&b, r[3], drc, pco_ref_imm8(1), base, r[0]); /* W0 to D0 */
      pco_st32_buffer(&b, pair, drc, pco_ref_imm8(2), base, r[6]);
      pco_fadd(&b, r[5], r[30], r[31]);      /* WAR on second store word */
      pco_nop(&b);
      pco_st32_buffer(&b, pair, drc, pco_ref_imm8(2), base, r[6]);
      pco_fadd(&b, r[6], r[30], r[31]);      /* WAR on store offset */
      pco_nop(&b);
      pco_pack_half(&b, r[12], r[30], r[31]);
      pco_nop(&b);
      pco_mbyp(&b, intern, r[30]);
      pco_fadd(&b, r[15], intern, r[31]);
      pco_nop(&b);
      pco_fadd(&b, r[16], r[30], r[31]);
      pco_fadd(&b, r[17], r[30], r[31]);

      block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_fadd(&b, r[18], r[16], r[17]);
      /* The store needs its own fence even if the ALU batch has room. */
      pco_st32_buffer(&b, pair, drc, pco_ref_imm8(2), base, r[6]);
      pco_nop(&b, .end = true);

      assert(pco_encode_volcanic_shader(ctx, shader));
      struct volcanic_test_stream stream = {
         .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
      };
      expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 1, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_ALT);
      expect_volcanic_fop(&stream, 1, PCO_VOLCANIC_FOP_FMT_F32, 2, PCO_VOLCANIC_SF_0);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      struct pco_volcanic_int alu;
      EXPECT_PACKET(&stream, int, alu);
      assert(alu.dst0.index == 10 && alu.sf == PCO_VOLCANIC_SF_ALT && !alu.fence_wait);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
      expect_volcanic_fop(&stream, 11, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      struct pco_volcanic_dma dma;
      EXPECT_PACKET(&stream, dma, dma);
      assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 && !dma.fence_wait);
      for (unsigned dst = 5; dst <= 6; dst++) {
         EXPECT_PACKET(&stream, dma, dma);
         assert(dma.op == PCO_VOLCANIC_DMA_ST && dma.sf == 4 && !dma.fence_wait);
         expect_volcanic_fop(&stream, dst, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_ALT);
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
      }
      expect_volcanic_fop(&stream, 12, PCO_VOLCANIC_FOP_FMT_F16_LO, 0, PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 12, PCO_VOLCANIC_FOP_FMT_F16_HI, 1, PCO_VOLCANIC_SF_ALT);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
      EXPECT_PACKET(&stream, int, alu);
      assert(alu.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL && alu.sf == PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 15, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_ALT);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
      expect_volcanic_fop(&stream, 16, PCO_VOLCANIC_FOP_FMT_F32, 0,
                           PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 17, PCO_VOLCANIC_FOP_FMT_F32, 0,
                           PCO_VOLCANIC_SF_ALT);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
      expect_volcanic_fop(&stream, 18, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      EXPECT_PACKET(&stream, dma, dma);
      assert(dma.op == PCO_VOLCANIC_DMA_ST && dma.sf == 5 && !dma.fence_wait);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 2);
      assert(stream.count == 0);
      ralloc_free(nir.shader);
      test_volcanic_wait_scoreboard_edges(ctx);
   }
   if (saved) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved, 1) == 0);
      free(saved);
   } else {
      assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
   }
}

static void test_volcanic_gfx_wait_and_f16_tail(pco_ctx *ctx)
{
   const char *mode = getenv("PVR_VOLCANIC_WF_MODE");
   const char *mov_wf_env = getenv("PVR_VOLCANIC_MOV_WF");
   char *saved_mode = mode ? strdup(mode) : NULL;
   char *saved_mov = mov_wf_env ? strdup(mov_wf_env) : NULL;
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);

   /* 1. TEMP int_to_float conversions (S32=66, S8888=70, U32=84) use wait
    * fences on compute only. VS/FS keep the D0 handoff whatever the option says.
    */
   static const mesa_shader_stage mov_stages[] = {
      MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT, MESA_SHADER_COMPUTE,
   };
   static const uint16_t mov_fmts[] = { 66, 84, 70 };
   for (unsigned s = 0; s < ARRAY_SIZE(mov_stages); s++) {
      for (unsigned off = 0; off < 2; off++) {
         const bool compute = mov_stages[s] == MESA_SHADER_COMPUTE;
         const bool mov_wf = compute && !off;
         assert(setenv("PVR_VOLCANIC_MOV_WF", off ? "0" : "1", 1) == 0);
         nir_builder nir = nir_builder_init_simple_shader(mov_stages[s],
                                                          pco_ctx_nir_options(ctx),
                                                          "volcanic_mov_wf");
         pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
         util_dynarray_init(&shader->binary, shader);
         shader->data.common.temps = 24;
         pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
         pco_block *block = pco_block_create(func);
         block->cf_node.parent = &func->cf_node;
         list_addtail(&block->cf_node.link, &func->body);
         pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
         pco_ref r[24];
         for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
            r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);
         pco_ref base = pco_ref_hwreg_vec(0, PCO_REG_CLASS_SHARED, 2);
         pco_ref drc = pco_ref_drc(PCO_DRC_0);

         pco_unpck(&b, r[4], r[0], .pck_fmt = PCO_PCK_FMT_S32);
         pco_unpck(&b, r[5], r[1], .pck_fmt = PCO_PCK_FMT_U32);
         pco_unpck(&b, pco_ref_chans(r[8], 4), r[2],
                   .pck_fmt = PCO_PCK_FMT_S8888, .rpt = 4);
         pco_ld_buffer(&b, r[12], drc, pco_ref_imm8(1), base, r[8]);
         pco_nop(&b, .end = true);

         assert(pco_encode_volcanic_shader(ctx, shader));
         struct volcanic_test_stream stream = {
            .words = shader->binary.data,
            .count = shader->binary.size / sizeof(uint32_t),
         };
         for (unsigned i = 0; i < ARRAY_SIZE(mov_fmts); i++) {
            struct pco_volcanic_mov mov;
            EXPECT_PACKET(&stream, mov, mov);
            assert(mov.idx_addr.index == mov_fmts[i]);
            if (mov_wf) {
               assert(mov.sf == (i == 1 ? 4 : 5) && mov.fence_set == 0 &&
                      mov.fence_wait == (i == 0 ? 0 : i == 1 ? 2 : 1));
            } else {
               assert(mov.sf == 1 && mov.fence_set == 1 && mov.fence_wait == 0);
               /* Graphics drains D0 before reusing it. */
               if (!compute && i < 2)
                  expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
            }
         }
         struct pco_volcanic_dma dma;
         EXPECT_PACKET(&stream, dma, dma);
         assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == (compute ? 1 : 2) &&
                dma.fence_set == (compute ? 1 : 2) &&
                dma.fence_wait == (mov_wf ? 2 : compute ? 0 : 1));
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 0);
         assert(!stream.count);
         ralloc_free(nir.shader);
      }
   }
   assert(unsetenv("PVR_VOLCANIC_MOV_WF") == 0);

   /* 2a. Graphics optimize_waits: FS atomic D0 renames W0->W1 inline. */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_gfx_atom_opt");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 8;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_ref data = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
      pco_ref dst = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);

      pco_iadd32(&b, data, data, pco_ref_imm32(1), pco_ref_null());
      pco_atomic(&b, dst, drc, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 3),
                 .atom_op = PCO_ATOM_OP_ADD);
      pco_nop(&b, .end = true);

      assert(pco_encode_volcanic_shader(ctx, shader));
      assert(shader->data.volcanic.ctrl_nops == 0);
      struct volcanic_test_stream stream = {
         .words = shader->binary.data,
         .count = shader->binary.size / sizeof(uint32_t),
      };
      struct pco_volcanic_int alu;
      EXPECT_PACKET(&stream, int, alu);
      assert(alu.sf == PCO_VOLCANIC_SF_ALT && alu.fence_wait == 0);
      struct pco_volcanic_dma dma;
      EXPECT_PACKET(&stream, dma, dma);
      assert(dma.op == PCO_VOLCANIC_DMA_ATOM32 && dma.sf == 1 &&
             dma.fence_set == 1 && dma.fence_wait == 2);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 0);
      assert(!stream.count);
      ralloc_free(nir.shader);
   }

   /* 2b. Graphics optimize_waits: CNDEND consumes W0 inline when clean,
    * keeps explicit CTRL.NOP after a DMA store or non-int_to_float D0 pack.
    */
   for (unsigned mode_i = 0; mode_i < 3; mode_i++) {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_gfx_cndend_opt");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 12;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_ref emc = pco_ref_hwreg(11, PCO_REG_CLASS_TEMP);
      pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
      pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      pco_ref r2 = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
      pco_ref base = pco_ref_hwreg_vec(0, PCO_REG_CLASS_SHARED, 2);

      if (mode_i == 0) {
         pco_fadd(&b, r2, r0, r1);
      } else if (mode_i == 1) {
         pco_st32_buffer(&b, r0, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(1), base, r1);
      } else {
         pco_pck(&b, r2, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 4),
                 .pck_fmt = PCO_PCK_FMT_U8888);
      }
      pco_cndend(&b, pco_ref_pred(PCO_PRED_PE), emc, emc, pco_ref_imm8(1),
                 .exec_cnd = PCO_EXEC_CND_EX_ZX);
      pco_nop(&b, .end = true);

      assert(pco_encode_volcanic_shader(ctx, shader));
      /* INITEMC at function entry emits 1 CTRL.NOP; clean FADD->CNDEND adds 0,
       * while DMA_ST->CNDEND and D0 PCK->CNDEND each keep their explicit NOP.
       */
      if (mode_i == 0) {
         assert(shader->data.volcanic.ctrl_nops == 1);
         struct volcanic_test_stream stream = {
            .words = shader->binary.data,
            .count = shader->binary.size / sizeof(uint32_t),
         };
         struct pco_volcanic_cond cond;
         EXPECT_PACKET(&stream, cond, cond); /* INITEMC */
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
         expect_volcanic_fop(&stream, 2, PCO_VOLCANIC_FOP_FMT_F32, 0,
                             PCO_VOLCANIC_SF_0);
         EXPECT_PACKET(&stream, cond, cond); /* CNDEND waits inline on W0 */
         assert(cond.op == PCO_VOLCANIC_COND_CNDEND &&
                cond.fence_wait == 1 && cond.sf == 5);
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 2);
         assert(!stream.count);
      } else {
         /* Non-clean predecessor must emit an explicit CTRL.NOP before CNDEND
          * (mode 1: write-through DMA_ST+IDF or wf_stores; mode 2: D0 PCK).
          */
         assert(shader->data.volcanic.ctrl_nops >= 2);
         struct volcanic_test_stream stream = {
            .words = shader->binary.data,
            .count = shader->binary.size / sizeof(uint32_t),
         };
         struct pco_volcanic_cond cond;
         EXPECT_PACKET(&stream, cond, cond); /* INITEMC */
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
         if (mode_i == 1) {
            struct pco_volcanic_dma dma;
            EXPECT_PACKET(&stream, dma, dma); /* DMA_ST */
            assert(dma.op == PCO_VOLCANIC_DMA_ST);
            expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
            EXPECT_PACKET(&stream, dma, dma); /* DMA_IDF */
            assert(dma.op == PCO_VOLCANIC_DMA_IDF);
            expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
         } else {
            struct pco_volcanic_mov mov;
            EXPECT_PACKET(&stream, mov, mov); /* D0 PCK U8888 */
            assert(mov.sf == 1 && mov.fence_set == 1);
            expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
         }
         EXPECT_PACKET(&stream, cond, cond); /* CNDEND */
         assert(cond.op == PCO_VOLCANIC_COND_CNDEND && cond.fence_wait == 0);
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 1);
         assert(!stream.count);
      }
      ralloc_free(nir.shader);
   }

   /* 3. F16 tail_bits coalescing: disjoint F16_LO/F16_HI packs share one
    * wait-fence (fop_waits == 0, sf=NONE on earlier packet).
    */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_f16_tail");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 16;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_ref r[16];
      for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
         r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);

      pco_pack_half(&b, r[0], r[4], r[5]);
      pco_pack_half(&b, r[1], r[6], r[7]);
      pco_nop(&b, .end = true);

      assert(pco_encode_volcanic_shader(ctx, shader));
      /* Disjoint F16_HI(r0) -> F16_LO(r1) coalesce onto one fence (fop_waits=2
       * instead of 3 when F16 tail_bits was disabled).
       */
      assert(shader->data.volcanic.fop_waits == 2);
      struct volcanic_test_stream stream = {
         .words = shader->binary.data,
         .count = shader->binary.size / sizeof(uint32_t),
      };
      expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F16_LO, 0,
                          PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 0, PCO_VOLCANIC_FOP_FMT_F16_HI, 1,
                          PCO_VOLCANIC_SF_NONE);
      expect_volcanic_fop(&stream, 1, PCO_VOLCANIC_FOP_FMT_F16_LO, 0,
                          PCO_VOLCANIC_SF_ALT);
      expect_volcanic_fop(&stream, 1, PCO_VOLCANIC_FOP_FMT_F16_HI, 2,
                          PCO_VOLCANIC_SF_0);
      expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 1);
      assert(!stream.count);
      ralloc_free(nir.shader);
   }

   if (saved_mode) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved_mode, 1) == 0);
      free(saved_mode);
   }
   if (saved_mov) {
      assert(setenv("PVR_VOLCANIC_MOV_WF", saved_mov, 1) == 0);
      free(saved_mov);
   }
}

static void test_volcanic_single_fence_tail(pco_ctx *ctx)
{
   const char *mode = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved = mode ? strdup(mode) : NULL;
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);

   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                    pco_ctx_nir_options(ctx),
                                                    "volcanic_single_fence_tail");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 32;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
   pco_ref r[32];
   for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
      r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);

   for (unsigned i = 0; i < 8; i++)
      pco_fmad(&b, r[i], r[30], r[31], i == 4 ? r[0] : r[i]);
   /* WAR against a read from the coalesced run. */
   pco_fmad(&b, r[30], r[28], r[29], r[30]);
   pco_unpck(&b, r[10], r[30], .pck_fmt = PCO_PCK_FMT_S32);
   pco_unpck(&b, pco_ref_chans(r[12], 4), r[10],
             .pck_fmt = PCO_PCK_FMT_S8888, .rpt = 4);
   /* Writing beside the packed source is independent. Reading the last
    * unpacked component must wait for the vector MOV.
    */
   pco_fmad(&b, r[11], r[28], r[29], r[31]);
   pco_fmad(&b, r[16], r[15], r[29], r[31]);
   pco_ref base = pco_ref_hwreg_vec(8, PCO_REG_CLASS_SHARED, 2);
   pco_ref drc = pco_ref_drc(PCO_DRC_0);
   pco_ld_buffer(&b, r[17], drc, pco_ref_imm8(1), base, r[16]);
   pco_nop(&b);
   pco_fadd(&b, r[18], r[17], r[31]);
   pco_ld_buffer(&b, r[19], drc, pco_ref_imm8(1), base, r[18]);
   pco_nop(&b, .end = true);

   assert(pco_encode_volcanic_shader(ctx, shader));
   struct volcanic_test_stream stream = {
      .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
   };
   for (unsigned i = 0; i < 8; i++)
      expect_volcanic_fop(&stream, i, PCO_VOLCANIC_FOP_FMT_F32, i == 4 ? 1 : 0,
                          i == 3 ? PCO_VOLCANIC_SF_0 :
                          i == 7 ? PCO_VOLCANIC_SF_ALT : PCO_VOLCANIC_SF_NONE);
   expect_volcanic_fop(&stream, 30, PCO_VOLCANIC_FOP_FMT_F32, 2, PCO_VOLCANIC_SF_0);
   struct pco_volcanic_mov mov;
   EXPECT_PACKET(&stream, mov, mov);
   assert(mov.mov_mode == PCO_VOLCANIC_MOV_NORMAL && mov.sf == 5 &&
          mov.fence_wait == 1 && mov.fence_set == 0 && mov.idx_addr.index == 66);
   EXPECT_PACKET(&stream, mov, mov);
   assert(mov.mov_mode == PCO_VOLCANIC_MOV_NORMAL && mov.sf == 4 &&
          mov.fence_wait == 2 && mov.fence_set == 0);
   assert(mov.conv_fmt.bank == PCO_VOLCANIC_BANK_IMM && mov.conv_fmt.index == 0);
   assert(mov.idx_addr.bank == PCO_VOLCANIC_BANK_IMM && mov.idx_addr.index == 70);
   assert(mov.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && mov.idx_mod.index == 4);
   assert(mov.dst.bank == PCO_VOLCANIC_BANK_TEMP && mov.dst.index == 12);
   assert(mov.src.bank == PCO_VOLCANIC_BANK_TEMP && mov.src.index == 10);
   expect_volcanic_fop(&stream, 11, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_NONE);
   expect_volcanic_fop(&stream, 16, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_ALT);
   struct pco_volcanic_dma dma;
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 &&
          dma.fence_wait == 2 && dma.fence_set == 1);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 0);
   expect_volcanic_fop(&stream, 18, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_ALT);
   EXPECT_PACKET(&stream, dma, dma);
   assert(dma.op == PCO_VOLCANIC_DMA_LD && dma.sf == 1 &&
          dma.fence_wait == 2 && dma.fence_set == 1);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 0);
   assert(!stream.count);
   ralloc_free(nir.shader);

   if (saved) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved, 1) == 0);
      free(saved);
   }
}

static void test_volcanic_unpack_access(pco_ctx *ctx)
{
   const char *mode = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved = mode ? strdup(mode) : NULL;
   assert(setenv("PVR_VOLCANIC_WF_MODE", "multi1", 1) == 0);
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                    pco_ctx_nir_options(ctx),
                                                    "volcanic_unpack_access");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 16;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
   pco_ref src = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);
   pco_ref dst = pco_ref_hwreg_vec(8, PCO_REG_CLASS_TEMP, 4);
   pco_ref other = pco_ref_hwreg(13, PCO_REG_CLASS_TEMP);

   pco_unpck(&b, dst, src, .pck_fmt = PCO_PCK_FMT_S8888, .rpt = 4);
   pco_fadd(&b, pco_ref_hwreg(5, PCO_REG_CLASS_TEMP), other, other);
   pco_nop(&b);
   pco_unpck(&b, dst, src, .pck_fmt = PCO_PCK_FMT_S8888, .rpt = 4);
   pco_fadd(&b, other, pco_ref_hwreg(11, PCO_REG_CLASS_TEMP), other);
   pco_nop(&b, .end = true);

   assert(pco_encode_volcanic_shader(ctx, shader));
   struct volcanic_test_stream stream = {
      .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
   };
   struct pco_volcanic_mov mov;
   EXPECT_PACKET(&stream, mov, mov);
   assert(mov.sf == 4 && !mov.fence_wait);
   expect_volcanic_fop(&stream, 5, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_ALT);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 1);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_NOP, 2);
   EXPECT_PACKET(&stream, mov, mov);
   assert(mov.sf == 4 && !mov.fence_wait);
   expect_volcanic_fop(&stream, 13, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_ALT);
   expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_END, 2);
   assert(!stream.count);
   ralloc_free(nir.shader);

   if (saved) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved, 1) == 0);
      free(saved);
   } else {
      assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
   }
}

/* An inline SMP wait orders the sample, not a younger ALU write to an
 * input of the coordinate calculation. Exercise a read in the middle of
 * an FOP run whose signal is moved to the final packet.
 */
static void test_volcanic_smp_coordinate_lifetime(pco_ctx *ctx)
{
   /* The sample waits inline for its coordinates. Whatever follows it must wait
    * for them too: an unrelated write, an overwrite of an input of the
    * coordinate run, and a read of one of its results.
    */
   enum { UNRELATED, OVERWRITE, READ, CASES };
   for (unsigned c = 0; c < CASES; c++) {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "smp_coordinate_lifetime");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 16;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_ref r[16];
      for (unsigned i = 0; i < ARRAY_SIZE(r); i++)
         r[i] = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);

      pco_fmad(&b, r[4], r[0], r[1], r[2]);
      pco_fmad(&b, r[5], r[0], r[3], r[2]);
      pco_fmad(&b, r[6], r[14], r[15], r[7]);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);
      pco_smp(&b, pco_ref_hwreg_vec(8, PCO_REG_CLASS_TEMP, 4), drc,
              pco_ref_hwreg_vec(0, PCO_REG_CLASS_SHARED, 4),
              pco_ref_hwreg_vec(4, PCO_REG_CLASS_TEMP, 3),
              pco_ref_hwreg_vec(8, PCO_REG_CLASS_SHARED, 4),
              pco_ref_null(), pco_ref_imm8(4), .dim = PCO_DIM_2D,
              .fcnorm = true, .lod_mode = PCO_LOD_MODE_REPLACE, .pplod = true);
      pco_wdf(&b, drc);
      if (c == READ)
         pco_mbyp(&b, r[12], r[5]);
      else
         pco_movi32(&b, c == OVERWRITE ? r[3] : r[12], pco_ref_imm32(0x3e123456));
      pco_fadd(&b, r[13], r[8], r[14]);
      pco_nop(&b, .end = true);
      assert(pco_encode_volcanic_shader(ctx, shader));

      struct volcanic_test_stream stream = {
         .words = shader->binary.data, .count = shader->binary.size / sizeof(uint32_t),
      };
      expect_volcanic_fop(&stream, 4, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_0);
      expect_volcanic_fop(&stream, 5, PCO_VOLCANIC_FOP_FMT_F32, 1, PCO_VOLCANIC_SF_NONE);
      expect_volcanic_fop(&stream, 6, PCO_VOLCANIC_FOP_FMT_F32, 0, PCO_VOLCANIC_SF_ALT);
      struct pco_volcanic_smp smp;
      EXPECT_PACKET(&stream, smp, smp);
      assert(smp.fence_wait == 2 && smp.sf == PCO_VOLCANIC_SF_1);
      if (c != READ)
         expect_volcanic_ctrl(&stream, PCO_VOLCANIC_CTRL_LIMM, 0);
      struct pco_volcanic_int copy;
      EXPECT_PACKET(&stream, int, copy);
      assert(copy.fence_wait == 2);
      assert(copy.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
             copy.dst0.index == (c == OVERWRITE ? 3 : 12));
      struct pco_volcanic_ctrl drain;
      EXPECT_PACKET(&stream, ctrl, drain);
      assert(drain.op == PCO_VOLCANIC_CTRL_NOP && drain.fence_set == 1);
      ralloc_free(nir.shader);
   }
}

#undef EXPECT_PACKET

static void test_volcanic_shader_constants(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "sparse_blend_constants");
   b.shader->info.internal = false;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_def *g = nir_load_blend_const_color_g_float(&b);
   nir_def *a = nir_load_blend_const_color_a_float(&b);
   nir_store_var(&b, out, nir_vec4(&b, g, a, g, a), 0xf);

   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].colormask = 0xf;
   data.fs.blend_opts.rt[0].rgb.src_factor = PIPE_BLENDFACTOR_ONE;
   data.fs.blend_opts.rt[0].rgb.dst_factor = PIPE_BLENDFACTOR_ZERO;
   data.fs.blend_opts.rt[0].alpha = data.fs.blend_opts.rt[0].rgb;
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   assert(data.fs.blend_consts_needed == (PIPE_MASK_G | PIPE_MASK_A));

   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .count = 1 };
   data.fs.meta = (pco_range){ .count = 1 };
   data.common.shareds = 3;
   data.common.uses.point_sampler = true;
   data.common.uses.ia_sampler = true;
   pvr_volcanic_alloc_shader_constants(&data, b.shader->info.stage);
   assert(data.fs.blend_consts.start == 3 && data.fs.blend_consts.count == 2);
   assert(data.common.point_sampler.start == 8 && data.common.point_sampler.count == 4);
   assert(data.common.ia_sampler.start == 16 && data.common.ia_sampler.count == 4);
   assert(data.common.shareds == 21);

   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(shader);
   unsigned blend_reads = 0;
   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         for (unsigned i = 0; i < instr->num_srcs; i++) {
            const pco_ref src = instr->src[i];
            if (pco_ref_is_hwreg(src) && pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED &&
                (src.val == 3 || src.val == 4))
               blend_reads |= BITFIELD_BIT(src.val - 3);
         }
      }
   }
   assert(blend_reads == 3);
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

static void test_volcanic_view_index(pco_ctx *ctx)
{
   const mesa_shader_stage stages[] = { MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT };
   for (unsigned i = 0; i < ARRAY_SIZE(stages); i++) {
      const bool vs = stages[i] == MESA_SHADER_VERTEX;
      nir_builder b = nir_builder_init_simple_shader(
         stages[i], pco_ctx_nir_options(ctx), "view_index");
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "out");
      out->data.location = vs ? VARYING_SLOT_POS : FRAG_RESULT_DATA0;
      nir_def *v = nir_u2f32(&b, nir_load_view_index(&b));
      nir_store_var(&b, out, nir_vec4(&b, v, v, v, nir_imm_float(&b, 1)), 0xf);

      pco_data data = { 0 };
      if (!vs) {
         data.fs.z_replicate = ~0u;
         data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.blend_opts.rt[0].colormask = 0xf;
         data.fs.blend_opts.rt[0].rgb.src_factor = PIPE_BLENDFACTOR_ONE;
         data.fs.blend_opts.rt[0].alpha = data.fs.blend_opts.rt[0].rgb;
      }
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      if (vs) {
         data.vs.varyings[VARYING_SLOT_POS].count = 4;
         data.vs.vtxouts = 4;
      } else {
         data.fs.outputs[FRAG_RESULT_DATA0].count = 1;
         data.fs.meta.count = 1;
      }
      data.common.shareds = 7;
      const pco_range range = pvr_volcanic_alloc_view_index(&data, b.shader);
      assert(range.start == 7 && range.count == 1 && data.common.shareds == 8);
      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
      assert(shader);
      bool read = false;
      pco_foreach_func_in_shader (func, shader) {
         pco_foreach_instr_in_func (instr, func) {
            for (unsigned j = 0; j < instr->num_srcs; j++) {
               const pco_ref src = instr->src[j];
               read |= pco_ref_is_hwreg(src) &&
                       pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED &&
                       src.val == range.start;
            }
         }
      }
      assert(read);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      ralloc_free(b.shader);
   }
}

static void test_volcanic_half_blend(pco_ctx *ctx)
{
   /* Exercise both a complete RG pair and a lone B (zero alpha equation).
    * With black behind it, 0.1 * 0.1 distinguishes rounding the operands
    * from just rounding the result. With 0.8125, the products matter too.
    */
   const struct {
      enum pipe_format format;
      enum pipe_blend_func alpha;
      float dst;
      uint16_t expected[2]; /* First half of each packed word. */
   } cases[] = {
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_ADD, 0.0f, { 0x211e, 0x211e } },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_ADD, 0.8125f, { 0x39ed, 0x39ee } },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_SUBTRACT, 0.8125f, { 0x39ed, 0x39ee } },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_REVERSE_SUBTRACT, 0.8125f, { 0x39ed, 0x39ee } },
      /* MIN and MAX ignore the zero factors, so B remains paired. */
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_MIN, 0.8125f, { 0x39ed, 0x39ed } },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_MAX, 0.8125f, { 0x39ed, 0x39ed } },
      { PIPE_FORMAT_R8G8B8A8_SRGB, PIPE_BLEND_ADD, 0.8125f, { 0x39ed, 0x39ee } },
      { PIPE_FORMAT_B8G8R8A8_SRGB, PIPE_BLEND_ADD, 0.8125f, { 0x39ed, 0x39ee } },
      /* A previous draw can leave signed half values on tile. Only an
       * unsigned destination must discard the negative contribution.
       */
      { PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_BLEND_ADD, -0.8125f, { 0xb9c5, 0xb9c5 } },
      { PIPE_FORMAT_R11G11B10_FLOAT, PIPE_BLEND_ADD, -0.8125f, { 0x211f, 0x211f } },
      { PIPE_FORMAT_R11G11B10_FLOAT, PIPE_BLEND_ADD, 0.8125f, { 0x39ee, 0x39ee } },
      /* RGB = DstColor * DstAlpha with alpha writes disabled. Round the
       * two operands separately, e.g. (384/1023) * (1/3) for 0.375.
       */
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 0.125f, { 0, 0 } },
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 0.375f, { 0x3001, 0x3001 } },
      { PIPE_FORMAT_B10G10R10A2_UNORM, PIPE_BLEND_ADD, 0.375f, { 0x3001, 0x3001 } },
      /* Both ties round up to even: 512/1023 and 2/3. */
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 0.5f, { 0x3557, 0x3557 } },
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 0.625f, { 0x36aa, 0x36aa } },
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 0.875f, { 0x3b00, 0x3b00 } },
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, -0.5f, { 0, 0 } },
      { PIPE_FORMAT_R10G10B10A2_UNORM, PIPE_BLEND_ADD, 1.25f, { 0x3c00, 0x3c00 } },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_half_blend");
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out, nir_imm_vec4(&b, 0.1f, 0.1f, 0.1f, 0.1f), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.output_formats[FRAG_RESULT_DATA0] = cases[i].format;
      data.fs.blend_opts.rt[0] = (nir_lower_blend_rt){
         .format = cases[i].format,
         .colormask = 0xf,
         .rgb = { PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                  PIPE_BLENDFACTOR_INV_SRC_ALPHA },
         .alpha = { cases[i].alpha, PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_ZERO },
      };
      if (cases[i].format == PIPE_FORMAT_R10G10B10A2_UNORM ||
          cases[i].format == PIPE_FORMAT_B10G10R10A2_UNORM) {
         data.fs.blend_opts.rt[0].colormask = 0x7;
         data.fs.blend_opts.rt[0].rgb = (nir_lower_blend_channel){
            PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_DST_ALPHA,
         };
      }
      pco_preprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 2 };
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      /* Substitute the tile contents at the unpack, then evaluate the actual
       * lowered arithmetic up to the final half-float pack.
       */
      nir_intrinsic_instr *packs[2];
      unsigned count = 0;
      nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_unpack_pco) {
               b.cursor = nir_before_instr(instr);
               nir_def *dst = nir_imm_vec2(&b, cases[i].dst, cases[i].dst);
               nir_def_rewrite_uses(&intr->def, dst);
            } else if (intr->intrinsic == nir_intrinsic_pack_pco) {
               assert(count < ARRAY_SIZE(packs));
               packs[count++] = intr;
            }
         }
      }
      assert(count == 2);
      while (nir_opt_constant_folding(b.shader) || nir_opt_copy_prop(b.shader))
         ;

      for (unsigned p = 0; p < count; ++p) {
         nir_scalar value = nir_scalar_resolved(packs[p]->src[0].ssa, 0);
         assert(nir_scalar_is_const(value));
         assert(_mesa_float_to_half(nir_scalar_as_float(value)) == cases[i].expected[p]);
      }
      ralloc_free(b.shader);
   }
}

static void test_volcanic_3d_blend_and_bit_fixes(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. Blended fragment shader (SRC_ALPHA / ONE_MINUS_SRC_ALPHA on RGBA8):
    *    must emit PSB_RD + UNPCK U8888 (conv_fmt=95, burst=4, scale=1) +
    *    PCK U8888 (conv_fmt=59, burst=4) + PSB_WR with zero D0/W0 collision.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_blend_u8888_unpck");
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      nir_def *col = nir_vec4(&b,
                              nir_imm_float(&b, 0.25f),
                              nir_imm_float(&b, 0.50f),
                              nir_imm_float(&b, 0.75f),
                              nir_imm_float(&b, 0.50f));
      nir_store_var(&b, out, col, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].colormask = 0xf;
      data.fs.blend_opts.rt[0].rgb.func = PIPE_BLEND_ADD;
      data.fs.blend_opts.rt[0].rgb.src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      data.fs.blend_opts.rt[0].rgb.dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
      data.fs.blend_opts.rt[0].alpha.func = PIPE_BLEND_ADD;
      data.fs.blend_opts.rt[0].alpha.src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      data.fs.blend_opts.rt[0].alpha.dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 1 };
      data.fs.meta = (pco_range){ .start = 0, .count = 1 };
      data.common.shareds = 1U;
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      assert(num_dw > 0U);

      bool saw_psb_rd = false;
      bool saw_unpck_95_b4 = false;
      bool saw_pck_59_b4 = false;
      bool saw_psb_wr = false;
      unsigned pos = 0U;
      while (pos < num_dw) {
         enum pco_volcanic_family fam;
         uint32_t w[4];
         unsigned len = 0U;
         assert(pco_volcanic_unpack_words(words + pos, num_dw - pos, &fam, w, &len));
         if (fam == PCO_VOLCANIC_FAM_PSB_RD) {
            struct pco_volcanic_psb_rd rd;
            assert(pco_volcanic_decode_psb_rd(words + pos, num_dw - pos, &rd, NULL));
            saw_psb_rd = true;
         } else if (fam == PCO_VOLCANIC_FAM_MOV) {
            struct pco_volcanic_mov mv;
            assert(pco_volcanic_decode_mov(words + pos, num_dw - pos, &mv, NULL));
            if (mv.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
                mv.idx_addr.index == 95U &&
                mv.idx_mod.bank == PCO_VOLCANIC_BANK_IMM &&
                mv.idx_mod.index == 4U)
               saw_unpck_95_b4 = true;
            if (mv.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
                mv.idx_addr.index == 59U &&
                mv.idx_mod.bank == PCO_VOLCANIC_BANK_IMM &&
                mv.idx_mod.index == 4U)
               saw_pck_59_b4 = true;
         } else if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
            saw_psb_wr = true;
         }
         pos += len;
      }
      assert(saw_psb_rd);
      assert(saw_unpck_95_b4);
      assert(saw_pck_59_b4);
      assert(saw_psb_wr);
      ralloc_free(b.shader);
   }

   /* 2. Compute shader exercising bitwise SH copy, LOGIOP AND/OR/XOR, and
    *    variable LSR/LSL: must never emit unshipped BIT_LUT16(mask_en=1,
    *    tst_op0=0, lut=0xcccc) or FOP.FMOV from SH, and must set tst_op0=2
    *    on 2-input LUT ops.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_bit_lut16_and_sh_copy");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *lo = nir_load_preamble(&b, 1, 32, .base = 0);
      nir_def *hi = nir_load_preamble(&b, 1, 32, .base = 1);
      nir_def *sh_off = nir_load_preamble(&b, 1, 32, .base = 2);
      nir_def *masked = nir_iand(&b, tid, nir_imm_int(&b, 0x3f));
      nir_def *shifted = nir_ushr(&b, masked, nir_imm_int(&b, 2));
      nir_def *sum = nir_iadd(&b, shifted, sh_off);
      nir_def *addr = nir_vec2(&b, nir_iadd(&b, lo, nir_ishl_imm(&b, tid, 2)), hi);
      nir_store_global_2x32(&b, sum, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      init_compute_pco_data(&data, b.shader);
      data.common.preamble = (pco_range){ .start = 0, .count = 4 };
      data.common.shareds = 4U;
      data.cs.workgroup_size[0] = 128;
      data.cs.workgroup_size[1] = 1;
      data.cs.workgroup_size[2] = 1;
      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(shader != NULL);
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      assert(num_dw > 0U);

      unsigned pos = 0U;
      while (pos < num_dw) {
         enum pco_volcanic_family fam;
         uint32_t w[4];
         unsigned len = 0U;
         assert(pco_volcanic_unpack_words(words + pos, num_dw - pos, &fam, w, &len));
         if (fam == PCO_VOLCANIC_FAM_FOP) {
            struct pco_volcanic_fop fop;
            assert(pco_volcanic_decode_fop(words + pos, num_dw - pos, &fop, NULL));
            /* Never copy SH via FOP.FMOV (flushes exp==0 denormals like 0x80). */
            assert(!(fop.op == PCO_VOLCANIC_FOP_FMOV &&
                     fop.src2.bank == PCO_VOLCANIC_BANK_SH));
         } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            struct pco_volcanic_bit bit;
            assert(pco_volcanic_decode_bit(words + pos, num_dw - pos, &bit, NULL));
            /* Never emit broken tst_op0=0, mask_en=1, lut=0xcccc (copies SC0=0). */
            assert(!(bit.mask_en && bit.tst_op0 == 0U &&
                     (bit.lut & 0xffffU) == 0xccccU));
            /* Never read SH in src0 of BIT_LUT16 writing TEMP. */
            assert(!(bit.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                     bit.src0.bank == PCO_VOLCANIC_BANK_SH));
         }
         pos += len;
      }
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_quad_derivatives(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. ISA round-trip + independent raw opcode bit check for
    *    FDSX_FINE (raw 0x3), FDSY_FINE (raw 0x8), QUAD_SWAP_X (raw 0x9),
    *    QUAD_SWAP_Y (raw 0xa).
    */
   const struct {
      enum pco_volcanic_fop_op op;
      uint32_t raw;
   } ops[] = {
      { PCO_VOLCANIC_FOP_FDSX_FINE, 0x3U },
      { PCO_VOLCANIC_FOP_FDSY_FINE, 0x8U },
      { PCO_VOLCANIC_FOP_QUAD_SWAP_X, 0x9U },
      { PCO_VOLCANIC_FOP_QUAD_SWAP_Y, 0xaU },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      struct pco_volcanic_fop in = {
         .op = ops[i].op,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2U),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5U),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      uint32_t w[4] = { 0 };
      unsigned len = pco_volcanic_encode_fop(&in, w);
      if (len == 0U || len > 4U)
         abort();
      /* Unpack raw 4-bit FOP opcode bits: W0[7], W0[13], W0[17], W1[30]. */
      enum pco_volcanic_family fam;
      uint32_t uw[4] = { 0 };
      unsigned ulen = 0U;
      if (!pco_volcanic_unpack_words(w, len, &fam, uw, &ulen) ||
          fam != PCO_VOLCANIC_FAM_FOP || ulen != len)
         abort();
      const uint32_t raw_op = (((uw[0] >> 7) & 1U) << 0) |
                              (((uw[0] >> 13) & 1U) << 1) |
                              (((uw[0] >> 17) & 1U) << 2) |
                              (((uw[1] >> 30) & 1U) << 3);
      if (raw_op != ops[i].raw)
         abort();
      struct pco_volcanic_fop dec = { 0 };
      unsigned dec_len = 0U;
      if (!pco_volcanic_decode_fop(w, len, &dec, &dec_len))
         abort();
      if (dec_len != len || dec.op != ops[i].op ||
          dec.dst0.bank != PCO_VOLCANIC_BANK_TEMP || dec.dst0.index != 2U ||
          dec.src0.bank != PCO_VOLCANIC_BANK_TEMP || dec.src0.index != 5U)
         abort();
   }

   /* 2. End-to-end fragment shader compiling coarse & fine ddx/ddy (including
    *    source modifiers) into Volcanic FOP.FDSX_FINE / FOP.FDSY_FINE.
    */
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_quad_derivatives");
   b.shader->info.internal = false;
   nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                             glsl_vec2_type(), "uv");
   in_uv->data.location = VARYING_SLOT_VAR0;
   in_uv->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *uv = nir_load_var(&b, in_uv);
   nir_def *u = nir_channel(&b, uv, 0);
   nir_def *v = nir_channel(&b, uv, 1);
   nir_def *dx_c = nir_ddx_coarse(&b, u);
   nir_def *dy_c = nir_ddy_coarse(&b, v);
   nir_def *dx_f = nir_ddx_fine(&b, nir_fneg(&b, nir_fabs(&b, u)));
   nir_def *dy_f = nir_ddy_fine(&b, v);
   nir_store_var(&b, out, nir_vec4(&b, dx_c, dy_c, dx_f, dy_f), 0xf);

   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.rasterization_samples = 1U;
   data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].colormask = 0xf;
   data.fs.blend_opts.rt[0].rgb.func = PIPE_BLEND_ADD;
   data.fs.blend_opts.rt[0].rgb.src_factor = PIPE_BLENDFACTOR_ONE;
   data.fs.blend_opts.rt[0].rgb.dst_factor = PIPE_BLENDFACTOR_ZERO;
   data.fs.blend_opts.rt[0].alpha.func = PIPE_BLEND_ADD;
   data.fs.blend_opts.rt[0].alpha.src_factor = PIPE_BLENDFACTOR_ONE;
   data.fs.blend_opts.rt[0].alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;

   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 1 };
   data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0, .count = 6 };
   data.common.coeffs = 6U;
   data.fs.meta = (pco_range){ .start = 0, .count = 1 };
   data.common.shareds = 1U;
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);

   pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
   if (!shader)
      abort();
   pco_process_ir(volcanic_ctx, shader);
   pco_encode_ir(volcanic_ctx, shader);

   const uint32_t *words = (const uint32_t *)pco_shader_binary_data(shader);
   const unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
   if (num_dw == 0U)
      abort();

   unsigned fdsx_count = 0U;
   unsigned fdsy_count = 0U;
   unsigned pos = 0U;
   while (pos < num_dw) {
      enum pco_volcanic_family fam;
      uint32_t w[4];
      unsigned len = 0U;
      if (!pco_volcanic_unpack_words(words + pos, num_dw - pos, &fam, w, &len) ||
          len == 0U)
         abort();
      if (fam == PCO_VOLCANIC_FAM_FOP) {
         struct pco_volcanic_fop fop;
         if (!pco_volcanic_decode_fop(words + pos, num_dw - pos, &fop, NULL))
            abort();
         if (fop.op == PCO_VOLCANIC_FOP_FDSX_FINE ||
             fop.op == PCO_VOLCANIC_FOP_FDSY_FINE) {
            if (fop.src1.bank != PCO_VOLCANIC_BANK_SC || fop.src1.index != 0U ||
                fop.src2.bank != PCO_VOLCANIC_BANK_SC || fop.src2.index != 0U ||
                fop.src0_neg || fop.src0_abs ||
                fop.src0.bank == PCO_VOLCANIC_BANK_INTERNAL ||
                fop.src0.bank == PCO_VOLCANIC_BANK_SLOT)
               abort();
            if (fop.op == PCO_VOLCANIC_FOP_FDSX_FINE)
               fdsx_count++;
            else
               fdsy_count++;
         }
      }
      pos += len;
   }
   if (fdsx_count < 2U || fdsy_count < 2U)
      abort();

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_sample_positions(pco_ctx *ctx)
{
   /* Standard sample locations in sixteenths, indexed by count + ID. */
   static const unsigned positions[][2] = {
      { 0, 0 }, { 8, 8 }, { 12, 12 }, { 4, 4 },
      { 6, 2 }, { 14, 6 }, { 2, 10 }, { 10, 14 },
      { 9, 5 }, { 7, 11 }, { 13, 9 }, { 5, 3 },
      { 3, 13 }, { 1, 7 }, { 11, 15 }, { 15, 1 },
   };

   for (unsigned count = 1; count <= 8; count *= 2) {
      for (unsigned id = 0; id < count; id++) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "sample_position");
         pco_fs_data fs = { .rasterization_samples = count };
         nir_def *pos = nir_load_sample_pos_from_id(&b, 32, nir_imm_int(&b, id));
         nir_intrinsic_instr *store = nir_store_output(
            &b, pos, nir_imm_int(&b, 0), .write_mask = 3,
            .src_type = nir_type_float32,
            .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
         pco_nir_lower_interpolation(b.shader, &fs);
         while (nir_opt_constant_folding(b.shader) || nir_opt_copy_prop(b.shader))
            ;
         test_check(fs.uses.sample_locations && nir_src_is_const(store->src[0]),
                    "fixed sample positions need no shared table");
         const nir_const_value *xy = nir_src_as_const_value(store->src[0]);
         for (unsigned c = 0; c < 2; c++)
            test_check(xy[c].f32 == positions[count + id][c] / 16.0f,
                       "standard sample coordinate");
         ralloc_free(b.shader);
      }
   }
}

static void test_volcanic_msaa_no_isp_feedback(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. 4x MSAA empty (stencil-only) fragment shader must take no_isp_feedback
    *    and compile cleanly without shift(sr53)/alphaf.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_msaa4_empty_fs");
      b.shader->info.internal = false;

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 4U;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      if (!data.fs.uses.no_isp_feedback)
         abort();

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      if (!shader)
         abort();
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      if (pco_shader_binary_size(shader) == 0U)
         abort();

      ralloc_free(b.shader);
   }

   /* Even an empty fragment shader needs interpolated Z for depth clamp. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_depth_clamp");
      b.shader->info.internal = false;
      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1;
      data.fs.depth_clamp = (pco_range){ .start = 4, .count = 2 };
      data.common.preamble.count = data.common.shareds = 6;
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      test_check(data.fs.uses.z && data.fs.uses.depth_feedback &&
                    !data.fs.uses.no_isp_feedback,
                 "depth clamp keeps fragment Z and ISP feedback");
      ralloc_free(b.shader);
   }

   /* A disabled dynamic alpha test produces no demotions. It must not
    * re-test incoming coverage when lowering its demote mask.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx), "dynamic_alpha");
      b.shader->info.internal = false;
      nir_store_output(&b, nir_imm_vec4(&b, 1, 0, 1, 0.5), nir_imm_int(&b, 0),
                       .src_type = nir_type_float32,
                       .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
      pco_nir_lower_alpha_to_coverage(b.shader);
      test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_sample_id) &&
                    !shader_has_intrinsic(b.shader, nir_intrinsic_load_sample_mask_in),
                 "alpha demotion must only test the generated mask");
      ralloc_free(b.shader);
   }

   /* 2. Conditional discard needs ISP feedback, not a sample-zero test.
    * Exercise both the reusable body and the final linked shader.
    */
   for (unsigned deferred = 0; deferred < 2; deferred++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_msaa4_discard_fs");
      b.shader->info.internal = false;
      nir_discard_if(&b, nir_load_front_face(&b, 1));

      pco_data data = { 0 };
      data.fs.gpl_defer_epilogue = deferred;
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 4U;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(data.fs.uses.discard && !data.fs.uses.sample_shading &&
                    shader_has_intrinsic(b.shader, nir_intrinsic_isp_feedback_pco) &&
                    !shader_has_intrinsic(b.shader, nir_intrinsic_load_sample_id),
                 "pixel-rate discard must preserve nonzero samples");

      ralloc_free(b.shader);
   }

   /* 3. The same holds for depth feedback without an explicit discard. */
   for (unsigned deferred = 0; deferred < 2; deferred++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_msaa4_depth_fs");
      b.shader->info.internal = false;
      nir_variable *out_z = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_float_type(), "depth");
      out_z->data.location = FRAG_RESULT_DEPTH;
      nir_store_var(&b, out_z, nir_imm_float(&b, 0.5f), 0x1);

      pco_data data = { 0 };
      data.fs.gpl_defer_epilogue = deferred;
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 4U;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(data.fs.uses.depth_feedback && !data.fs.uses.sample_shading &&
                    shader_has_intrinsic(b.shader, nir_intrinsic_isp_feedback_pco) &&
                    !shader_has_intrinsic(b.shader, nir_intrinsic_load_sample_id),
                 "pixel-rate depth export must preserve nonzero samples");

      ralloc_free(b.shader);
   }

   /* A mask export without alpha-to-coverage or sample-qualified inputs
    * still needs an independent discard decision for each MSAA sample.
    */
   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_smask_fs");
      b.shader->info.internal = false;
      nir_variable *out_sm = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_uint_type(), "smask");
      out_sm->data.location = FRAG_RESULT_SAMPLE_MASK;
      nir_store_var(&b, out_sm, nir_imm_int(&b, 0x5), 0x1);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = samples;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(!data.fs.uses.no_isp_feedback &&
                    data.fs.uses.sample_shading == (samples > 1),
                 "sample mask must not discard the whole multisample pixel");

      ralloc_free(b.shader);
   }

   /* The generated alpha mask must be tested at sample rate even without
    * sample-qualified inputs or an explicit sample ID in the source.
    */
   enum { CONSTANT, PUSH, VARYING };
   static const struct {
      unsigned samples, source;
      bool deferred;
   } cases[] = {
      { 1, CONSTANT, false }, { 1, PUSH, false }, { 1, VARYING, false },
      { 2, CONSTANT, false }, { 2, PUSH, false }, { 2, VARYING, false },
      { 4, CONSTANT, false }, { 4, PUSH, false }, { 4, VARYING, false },
      { 1, CONSTANT, true }, { 1, PUSH, true },
      { 2, PUSH, true }, { 4, PUSH, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      const unsigned samples = cases[i].samples;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx), "msaa_coverage");
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                              glsl_vec4_type(), "color");
      out->data.location = FRAG_RESULT_DATA0;
      /* Force the GPL body to fold coverage into its own feedback. */
      const bool deferred = cases[i].deferred;
      if (deferred)
         nir_discard_if(&b, nir_load_front_face(&b, 1));
      nir_def *alpha = nir_imm_float(&b, 0.375f);
      if (cases[i].source == PUSH)
         alpha = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
      else if (cases[i].source == VARYING)
         alpha = nir_b2f32(&b, nir_load_front_face(&b, 1));
      nir_store_var(&b, out, nir_vec4(&b, nir_imm_float(&b, 1), nir_imm_float(&b, 0),
                                       nir_imm_float(&b, 0), alpha), 0xf);
      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = samples;
      data.fs.gpl_defer_epilogue = deferred;
      data.fs.uses.alpha_to_coverage = !deferred;
      data.fs.outputs[FRAG_RESULT_DATA0].count = deferred ? 4 : 1;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].colormask = 0xf;
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(data.fs.uses.sample_shading == (!deferred && samples > 1) &&
                    !data.fs.uses.no_isp_feedback,
                 "deferred coverage leaves sample shading to the linker");
      bool pixel = false, sample = false;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            pixel |= op == nir_intrinsic_load_tile_coord_pco;
            sample |= op == nir_intrinsic_load_sample_id;
         }
      }
      test_check(pixel == (deferred || cases[i].source == VARYING),
                 "GPL feedback must use the epilogue's pixel dither rank");
      test_check(samples == 1 || sample, "per-sample alpha coverage");
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_fragment_global_writes(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_ctx_nir_options(ctx),
                                                  "fragment_global_writes");
   b.shader->info.internal = false;
   nir_def *one = nir_imm_int(&b, 1);
   nir_def *addr = nir_vec2(&b, nir_imm_int(&b, 0), one);
   nir_def *old = nir_global_atomic_2x32(&b, 32, addr, one,
                                          .atomic_op = nir_atomic_op_iadd);
   nir_def *prior = nir_global_atomic_swap_2x32(&b, 32, addr, old, one,
                                                 .atomic_op = nir_atomic_op_cmpxchg);
   nir_store_global_2x32(&b, prior, addr, .write_mask = 1, .align_mul = 4);
   nir_global_atomic_2x32(&b, 32, addr, one, .atomic_op = nir_atomic_op_ior);
   nir_global_atomic_2x32(&b, 32, addr, one, .atomic_op = nir_atomic_op_ixor,
                          .access = ACCESS_INCLUDE_HELPERS);

   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.rasterization_samples = 1;
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   nir_validate_shader(b.shader, "after fragment global write lowering");

   /* No source-level branches: only the explicit opt-out should be
    * unconditional. Exercise both returning and unused atomics.
    */
   unsigned guarded = 0, unconditional = 0;
   nir_foreach_block (block, b.impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_global_atomic_pco &&
             intr->intrinsic != nir_intrinsic_global_atomic_swap_pco &&
             intr->intrinsic != nir_intrinsic_store_global_2x32)
            continue;

         bool conditional = block->cf_node.parent->type == nir_cf_node_if;
         if (nir_intrinsic_access(intr) & ACCESS_INCLUDE_HELPERS) {
            test_check(!conditional, "explicit helper access stays unguarded");
            unconditional++;
         } else {
            test_check(conditional, "fragment global write excludes helpers");
            guarded++;
         }
      }
   }
   test_check(guarded == 4 && unconditional == 1, "all global writes retained");
   ralloc_free(b.shader);
}

static void test_volcanic_color_only_discard(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   /* 1. Assign color, then conditional terminate_if (Skia clip/mask pattern)
    *    on 1x RGBA8_UNORM must compile cleanly via handle_early_frag + fbfetch.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_color_only_discard_fs");
      b.shader->info.internal = false;

      nir_variable *in_v = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_float_type(), "v");
      in_v->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *v = nir_load_var(&b, in_v);
      nir_store_var(&b, out_c,
                    nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                    0xf);
      nir_terminate_if(&b, nir_flt_imm(&b, v, 0.5f));

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.color_only_discard = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      if (!data.fs.uses.no_isp_feedback || !data.fs.uses.color_only_discard ||
          !data.fs.uses.fbfetch)
         abort();

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 3U };
      data.common.coeffs = 3U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      if (!shader)
         abort();
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK ||
          pco_shader_binary_size(shader) == 0U)
         abort();

      ralloc_free(b.shader);
   }

   /* 2. Divergent branch + blend on 1x must compile cleanly via direct demote
    *    tracking without SAVMSK or shift(sr53).
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_color_only_discard_div_fs");
      b.shader->info.internal = false;

      nir_variable *in_v = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_float_type(), "v");
      in_v->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *v = nir_load_var(&b, in_v);
      nir_push_if(&b, nir_fgt_imm(&b, v, 0.5f));
      nir_store_var(&b, out_c,
                    nir_vec4(&b, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.5f)),
                    0xf);
      nir_push_else(&b, NULL);
      nir_store_var(&b, out_c,
                    nir_vec4(&b, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.5f)),
                    0xf);
      nir_demote(&b);
      nir_pop_if(&b, NULL);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.color_only_discard = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_B8G8R8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_B8G8R8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = (nir_lower_blend_channel){
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
         .dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
      };
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      if (!data.fs.uses.no_isp_feedback || !data.fs.uses.color_only_discard ||
          !data.fs.uses.fbfetch)
         abort();

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 3U };
      data.common.coeffs = 3U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      if (!shader)
         abort();
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK ||
          pco_shader_binary_size(shader) == 0U)
         abort();

      ralloc_free(b.shader);
   }

   /* 3. Zero color stores (colormask == 0) with color_only_discard must compile
    *    without fbfetch.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_color_only_discard_zero_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out_c, nir_imm_vec4(&b, 1, 0, 0, 1), 0xf);
      nir_demote(&b);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.color_only_discard = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0x0U;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      if (!data.fs.uses.no_isp_feedback || !data.fs.uses.color_only_discard ||
          data.fs.uses.fbfetch)
         abort();

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      if (!shader)
         abort();
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK ||
          pco_shader_binary_size(shader) == 0U)
         abort();

      ralloc_free(b.shader);
   }

   /* 4. 4x MSAA discard must NOT take color_only_discard even if requested. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_msaa4_color_only_reject_fs");
      b.shader->info.internal = false;
      nir_demote(&b);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 4U;
      data.fs.uses.color_only_discard = true;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      if (data.fs.uses.no_isp_feedback || data.fs.uses.color_only_discard)
         abort();

      ralloc_free(b.shader);
   }

   /* 5. 1x discard + gl_SampleMaskIn must NOT take color_only_discard. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_discard_smask_in_reject_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_def *sm = nir_u2f32(&b, nir_load_sample_mask_in(&b));
      nir_store_var(&b, out_c, nir_vec4(&b, sm, sm, sm, sm), 0xf);
      nir_demote(&b);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.color_only_discard = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      if (data.fs.uses.no_isp_feedback || data.fs.uses.color_only_discard)
         abort();

      ralloc_free(b.shader);
   }

   /* 6. A coverage discard can require sample-rate execution without
    * changing a pixel shader's SampleMask input to per-sample coverage.
    */
   static const struct {
      unsigned samples;
      bool pipeline_rate, shader_rate, alpha_to_coverage, export_mask;
      unsigned expected_sr;
   } masks[] = {
      { 1, false, false, false, false, PCO_VOLCANIC_SR_VALID_MASK },
      { 2, false, false, false, false, PCO_VOLCANIC_SR_INPUT_COV_MASK },
      { 4, false, false, true,  false, PCO_VOLCANIC_SR_INPUT_COV_MASK },
      { 4, false, false, false, true,  PCO_VOLCANIC_SR_INPUT_COV_MASK },
      { 4, true,  false, true,  false, PCO_VOLCANIC_SR_VALID_MASK },
      { 2, false, true,  false, true,  PCO_VOLCANIC_SR_VALID_MASK },
   };
   for (unsigned c = 0; c < ARRAY_SIZE(masks); c++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_sample_mask_in_fs");
      b.shader->info.internal = false;
      b.shader->info.fs.uses_sample_shading = masks[c].shader_rate;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_def *sm = nir_u2f32(&b, nir_load_sample_mask_in(&b));
      nir_store_var(&b, out_c, nir_vec4(&b, sm, sm, sm, sm), 0xf);
      if (masks[c].export_mask) {
         nir_variable *out_sm = nir_variable_create(b.shader, nir_var_shader_out,
                                                    glsl_uint_type(), "mask");
         out_sm->data.location = FRAG_RESULT_SAMPLE_MASK;
         nir_store_var(&b, out_sm, nir_imm_int(&b, 5), 1);
      }

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = masks[c].samples;
      data.fs.uses.sample_shading = masks[c].pipeline_rate;
      data.fs.uses.alpha_to_coverage = masks[c].alpha_to_coverage;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      data.common.shareds = 1U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      if (!shader)
         abort();
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      if (pco_shader_encode_status(shader) != PCO_ENCODE_STATUS_OK ||
          pco_shader_binary_size(shader) == 0U)
         abort();

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      bool saw_expected_mask = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "sample mask valid packet len");
         struct pco_volcanic_mov m;
         if (pco_volcanic_decode_mov(words + i, len, &m, NULL) &&
             m.src.bank == PCO_VOLCANIC_BANK_SR &&
             m.src.index == masks[c].expected_sr) {
            saw_expected_mask = true;
         }
         struct pco_volcanic_int iv;
         if (pco_volcanic_decode_int(words + i, len, &iv, NULL) &&
             iv.src0.bank == PCO_VOLCANIC_BANK_SR &&
             iv.src0.index == masks[c].expected_sr) {
            saw_expected_mask = true;
         }
      }
      test_check(saw_expected_mask, "SampleMask input follows application shading rate");

      ralloc_free(b.shader);
   }

   /* 7. alpha_to_one on no_isp_feedback must still run lower_alpha_to_one
    *    (emitting load_fs_meta_pco) even when fs.meta.count starts at 0.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_alpha_to_one_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out_c,
                    nir_vec4(&b, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.25f)),
                    0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.alpha_to_one = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      if (!data.fs.uses.no_isp_feedback)
         abort();

      bool saw_fs_meta = false;
      nir_foreach_function_impl (impl, b.shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_fs_meta_pco)
                  saw_fs_meta = true;
            }
         }
      }
      if (!saw_fs_meta)
         abort();

      ralloc_free(b.shader);
   }

   /* 8. alpha_to_one must skip integer outputs and run before blend/colormask. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_alpha_to_one_uint_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_uvec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out_c, nir_imm_ivec4(&b, 1, 2, 3, 4), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.alpha_to_one = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UINT;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UINT;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      bool saw_fs_meta = false;
      nir_foreach_function_impl (impl, b.shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_fs_meta_pco)
                  saw_fs_meta = true;
            }
         }
      }
      if (saw_fs_meta)
         abort();

      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_gpl_alpha(pco_ctx *ctx)
{
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   for (unsigned samples = 1; samples <= 4; samples *= 2) {
      for (unsigned flags = 0; flags < 4; flags++) {
         const bool coverage = flags & 1;
         const bool one = flags & 2;
         /* Like the fast linker, keep the shader internal and read the
          * unblended source color from the four reserved ABI temps.
          */
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "gpl_alpha");
         nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec4_type(), "src");
         in->data.location = VARYING_SLOT_VAR0;
         nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec4_type(), "color");
         out->data.location = FRAG_RESULT_DATA0;
         nir_def *color = nir_load_input(
            &b, 4, 32, nir_imm_int(&b, 0), .dest_type = nir_type_float32,
            .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });
         nir_store_output(&b, color, nir_imm_int(&b, 0), .write_mask = 0xf,
                          .src_type = nir_type_float32,
                          .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
         pco_data data = { 0 };
         data.fs.gpl_epilogue = true;
         data.fs.z_replicate = ~0u;
         data.fs.rasterization_samples = samples;
         data.fs.uses.alpha_to_coverage = coverage;
         data.fs.uses.alpha_to_one = one;
         data.volcanic.reserved_temps = 4;
         data.fs.varyings[VARYING_SLOT_VAR0].count = 4;
         data.fs.outputs[FRAG_RESULT_DATA0].count = 1;
         data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.blend_opts.rt[0] = (nir_lower_blend_rt){
            .format = PIPE_FORMAT_R8G8B8A8_UNORM,
            .rgb = replace, .alpha = replace, .colormask = 0xf,
         };
         data.fs.meta.count = data.common.shareds = coverage || one;
         pco_preprocess_nir(ctx, b.shader, &data);
         pco_lower_nir(ctx, b.shader, &data);
         pco_postprocess_nir(ctx, b.shader, &data);
         test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_fs_meta_pco) ==
                       (coverage || one), "GPL alpha controls read fs.meta");
         test_check(data.fs.uses.sample_shading == (coverage && samples > 1),
                    "GPL multisample coverage checks individual samples");
         test_check(data.fs.uses.discard == coverage, "GPL coverage requests punch-through");
         pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
         test_check(shader != NULL, "GPL epilogue translation");
         pco_process_ir(ctx, shader);
         pco_encode_ir(ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "GPL epilogue encoding");
         const uint32_t *words = pco_shader_binary_data(shader);
         const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
         unsigned feedback = 0;
         for (unsigned i = 0, len; i < count; i += len) {
            len = pco_volcanic_packet_len(words + i, count - i);
            test_check(len && i + len <= count, "GPL epilogue packet length");
            struct pco_volcanic_emi emi;
            if (pco_volcanic_decode_emi(words + i, len, &emi, NULL) &&
                emi.op == PCO_VOLCANIC_EMI_ISP_FEEDBACK_ATST) {
               feedback++;
               test_check(emi.sf == PCO_VOLCANIC_SF_1 && emi.fence_set == 1,
                          "alpha test waits on its own fence");
            }
         }
         test_check(feedback == coverage, "GPL coverage emits exactly one alpha test");
         ralloc_free(b.shader);
      }
   }

   /* A reusable body with discard has to combine both tests before
    * handing the raw color to the epilogue, without fixing the link rate.
    */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "gpl_discard");
   b.shader->info.internal = false;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_variable *src = nir_variable_create(b.shader, nir_var_shader_in,
                                           glsl_vec4_type(), "src");
   src->data.location = VARYING_SLOT_VAR0;
   nir_discard_if(&b, nir_load_front_face(&b, 1));
   nir_store_var(&b, out, nir_load_var(&b, src), 0xf);
   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.rasterization_samples = 4;
   data.fs.gpl_defer_epilogue = true;
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   test_check(data.fs.uses.discard && !data.fs.uses.sample_shading &&
                 shader_has_intrinsic(b.shader, nir_intrinsic_load_tile_coord_pco),
              "GPL body tests dynamic coverage at the linked rate");
   ralloc_free(b.shader);
}

static void test_volcanic_int_minmax_and_tiled_bounds(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   assert(mem_ctx);

   /* 1. Integer MIN/MAX must lower via ICMP->p0 + predicated select, never
    * PCO_VOLCANIC_INT_MODE_MINMAX (which returns src0 unconditionally on
    * Volcanic DXT-48-1536 silicon and broke count_experts write_tiles).
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_int_minmax");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *a = nir_iadd_imm(&b, tid, 32);
      nir_def *c = nir_imul_imm(&b, tid, 3);
      nir_def *r_umin = nir_umin(&b, a, c);
      nir_def *r_umax = nir_umax(&b, a, c);
      nir_def *r_imin = nir_imin(&b, a, c);
      nir_def *r_imax = nir_imax(&b, a, c);
      nir_def *res = nir_iadd(&b, nir_iadd(&b, r_umin, r_umax),
                              nir_iadd(&b, r_imin, r_imax));
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, tid, 2), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, res, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, num_dw, NULL, NULL, NULL, NULL, NULL);

      unsigned icmp_count = 0;
      for (unsigned off = 0; off < num_dw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         unsigned len = pco_volcanic_packet_len(words + off, num_dw - off);
         if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int int_dec;
            assert(pco_volcanic_decode_int(words + off, num_dw - off, &int_dec, NULL));
            assert(int_dec.alu_mode != PCO_VOLCANIC_INT_MODE_MINMAX);
            if (int_dec.pred_out_en &&
                (int_dec.op == PCO_VOLCANIC_INT_TEST_LT ||
                 int_dec.op == PCO_VOLCANIC_INT_TEST_GT)) {
               icmp_count++;
            }
         }
         off += len;
      }
      assert(icmp_count >= 4U);
      ralloc_free(b.shader);
   }

   /* 2. Tiled compute shaders with shared_size >= 1536 (such as BK_STEP=1
    * quantized MUL_MAT_ID at 1920 B) must receive predicated SSBO bounds
    * checks even when robustBufferAccess is not enabled on the device, while
    * small-shmem matvec shaders (512 B) only get bounds checks when
    * robust_buffer_access is requested.
    */
   const struct {
      unsigned shared_size;
      bool robust;
      bool expect_bounds;
   } cases[] = {
      { 1920U, false, true },
      { 512U,  false, false },
      { 512U,  true,  true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_tiled_bounds_%u", i);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = cases[i].shared_size;

      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 3, 32, nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                              .desc_set = 0, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_deref_instr *array = nir_build_deref_cast(&b, desc, nir_var_mem_ssbo,
                                                    glsl_uint_type(), 4);
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_def *val = nir_load_deref(&b, nir_build_deref_ptr_as_array(&b, array, idx));
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, idx, 2), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, val, out, .write_mask = 1, .align_mul = 4);

      pco_binding_data binding = { .range = { .count = 4, .stride = 4 } };
      pco_data data = {
         .common = {
            .robust_buffer_access = cases[i].robust,
         },
      };
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &binding;
      data.common.desc_sets[0].range.count = 4;
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);

      bool saw_bounds_cmp = false;
      nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu &&
                (nir_instr_as_alu(instr)->op == nir_op_ult ||
                 nir_instr_as_alu(instr)->op == nir_op_uge)) {
               saw_bounds_cmp = true;
            }
         }
      }
      assert(saw_bounds_cmp == cases[i].expect_bounds);
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static bool volcanic_scan_sr_usage(const uint32_t *words,
                                   unsigned num_dwords,
                                   uint16_t sr_index)
{
   unsigned off = 0;
   while (off < num_dwords) {
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
      unsigned len = pco_volcanic_packet_len(words + off, num_dwords - off);
      test_check(fam != PCO_VOLCANIC_FAM_INVALID,
                 "valid Volcanic packet family");
      test_check(len >= 1U && off + len <= num_dwords,
                 "valid Volcanic packet length");

      if (fam == PCO_VOLCANIC_FAM_INT) {
         struct pco_volcanic_int i;
         test_check(pco_volcanic_decode_int(words + off, num_dwords - off, &i, NULL),
                    "decode Volcanic INT packet");
         if ((i.src0.bank == PCO_VOLCANIC_BANK_SR && i.src0.index == sr_index) ||
             (i.src1.bank == PCO_VOLCANIC_BANK_SR && i.src1.index == sr_index) ||
             (i.src2.bank == PCO_VOLCANIC_BANK_SR && i.src2.index == sr_index) ||
             (i.src3.bank == PCO_VOLCANIC_BANK_SR && i.src3.index == sr_index))
            return true;
      } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
         struct pco_volcanic_bit b;
         test_check(pco_volcanic_decode_bit(words + off, num_dwords - off, &b, NULL),
                    "decode Volcanic BIT packet");
         if ((b.src0.bank == PCO_VOLCANIC_BANK_SR && b.src0.index == sr_index) ||
             (b.src1.bank == PCO_VOLCANIC_BANK_SR && b.src1.index == sr_index) ||
             (b.src2.bank == PCO_VOLCANIC_BANK_SR && b.src2.index == sr_index) ||
             (b.src3.bank == PCO_VOLCANIC_BANK_SR && b.src3.index == sr_index))
            return true;
      } else if (fam == PCO_VOLCANIC_FAM_MOV) {
         struct pco_volcanic_mov m;
         test_check(pco_volcanic_decode_mov(words + off, num_dwords - off, &m, NULL),
                    "decode Volcanic MOV packet");
         if (m.src.bank == PCO_VOLCANIC_BANK_SR && m.src.index == sr_index)
            return true;
      }
      off += len;
   }
   return false;
}

static bool shader_has_alu_imm(const nir_shader *nir, nir_op op, uint64_t imm_val)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;

            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != op)
               continue;

            for (unsigned s = 0; s < nir_op_infos[op].num_inputs; ++s) {
               uint64_t val = 0;
               if (nir_alu_src_comp_get_uint(alu->src[s], 0, &val) &&
                   val == imm_val)
                  return true;
            }
         }
      }
   }
   return false;
}

static bool nir_def_uses_shared_base_ptr(const nir_def *def, unsigned depth)
{
   if (!def || depth == 0U)
      return false;

   const nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_intrinsic) {
      return nir_instr_as_intrinsic(instr)->intrinsic ==
             nir_intrinsic_load_shared_base_ptr;
   }
   if (instr->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
         if (nir_def_uses_shared_base_ptr(alu->src[s].src.ssa, depth - 1U))
            return true;
      }
   } else if (instr->type == nir_instr_type_phi) {
      const nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src (psrc, phi) {
         if (nir_def_uses_shared_base_ptr(psrc->src.ssa, depth - 1U))
            return true;
      }
   }
   return false;
}

static bool nir_src_is_all_zero(nir_src src)
{
   if (!nir_src_is_const(src))
      return false;

   const nir_load_const_instr *lc = nir_instr_as_load_const(nir_def_instr(src.ssa));
   for (unsigned c = 0; c < lc->def.num_components; ++c) {
      if (lc->value[c].u64 != 0ULL)
         return false;
   }
   return true;
}

static unsigned shader_count_intrinsic(const nir_shader *nir,
                                       nir_intrinsic_op op)
{
   unsigned count = 0U;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == op) {
               count++;
            }
         }
      }
   }
   return count;
}

static bool nir_block_has_zero_shmem_store(const nir_block *block)
{
   nir_foreach_instr (instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_store_global_2x32 &&
          nir_src_is_all_zero(intr->src[0]) &&
          nir_def_uses_shared_base_ptr(intr->src[1].ssa, 8U)) {
         return true;
      }
   }
   return false;
}

static bool shader_has_zero_shmem_store_before_barrier(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      bool saw_zero_store = false;
      foreach_list_typed (nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_block) {
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_store_global_2x32 &&
                   nir_src_is_all_zero(intr->src[0]) &&
                   nir_def_uses_shared_base_ptr(intr->src[1].ssa, 8U)) {
                  saw_zero_store = true;
               } else if (intr->intrinsic == nir_intrinsic_barrier &&
                          (nir_intrinsic_memory_modes(intr) & nir_var_mem_global) &&
                          saw_zero_store) {
                  return true;
               }
            }
         } else {
            nir_foreach_block_in_cf_node (block, (nir_cf_node *)node) {
               if (nir_block_has_zero_shmem_store(block)) {
                  saw_zero_store = true;
                  break;
               }
            }
         }
      }
   }
   return false;
}

/* Only one channel of each vec4 reaches the loop. Without the split,
 * coalescing COMP with its load holds all 32 channels until the back edge.
 */
static void test_volcanic_loop_components(pco_ctx *ctx)
{
   pco_builder b = volcanic_schedule_test_builder(ctx, "loop_components");
   pco_shader *shader = b.func->parent_shader;
   shader->data.volcanic.loop_pressure = true;
   pco_ref base = pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2);
   pco_ref drc = pco_ref_drc(PCO_DRC_0);
   pco_ref values[8];
   for (unsigned i = 0; i < ARRAY_SIZE(values); i++) {
      pco_ref vec = pco_ref_chans(pco_ref_new_ssa32(b.func), 4);
      pco_ld_buffer(&b, vec, drc, pco_ref_imm8(4), base, pco_ref_imm32(i * 16));
      pco_wdf(&b, drc);
      values[i] = pco_ref_new_ssa32(b.func);
      pco_comp(&b, values[i], vec, pco_ref_imm8(i % 4));
   }

   pco_loop *loop = pco_loop_create(b.func);
   loop->cf_node.parent = &b.func->cf_node;
   list_addtail(&loop->cf_node.link, &b.func->body);
   struct list_head *lists[] = { &loop->prologue, &loop->body, &loop->epilogue };
   const enum pco_cf_node_flag flags[] = {
      PCO_CF_NODE_FLAG_PROLOGUE, PCO_CF_NODE_FLAG_BODY, PCO_CF_NODE_FLAG_EPILOGUE,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(lists); i++) {
      pco_block *block = pco_block_create(b.func);
      block->cf_node.parent = &loop->cf_node;
      block->cf_node.flag = flags[i];
      list_addtail(&block->cf_node.link, lists[i]);
      b.cursor = pco_cursor_after_block(block);
      if (flags[i] != PCO_CF_NODE_FLAG_BODY) {
         pco_nop(&b);
         continue;
      }
      for (unsigned j = 0; j < ARRAY_SIZE(values); j++)
         pco_st32_buffer(&b, values[j], drc, pco_ref_imm8(1), base,
                         pco_ref_imm32(128 + j * 4));
   }
   pco_block *exit = pco_block_create(b.func);
   exit->cf_node.parent = &b.func->cf_node;
   list_addtail(&exit->cf_node.link, &b.func->body);
   b.cursor = pco_cursor_after_block(exit);
   pco_nop(&b);
   pco_ra(shader);
   assert(shader->data.common.temps >= ARRAY_SIZE(values));
   assert(shader->data.common.temps <= ARRAY_SIZE(values) + 4);
   assert(!shader->data.common.spilled_temps);
   ralloc_free(shader->nir);
}

/* Two sums in opposite orders use the same lane-dependent inputs on
 * either side of a variable-trip loop. The returning atomic must stay in
 * the loop and the tile and rendezvous must survive pressure reduction.
 */
static void test_volcanic_loop_pressure(pco_ctx *ctx)
{
   for (unsigned n = 4; n <= 64; n *= 16) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "loop_pressure");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      nir_variable *tile = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), 256, 0), "tile");
      nir_variable *count = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "count");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_store_array_var(&b, tile, id, id, 1);
      nir_push_if(&b, nir_ieq_imm(&b, id, 0));
      nir_store_var(&b, count, nir_imm_int(&b, 0), 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);

      nir_def *x = nir_u2f32(&b, id);
      nir_def *values[64];
      nir_def *sum = nir_imm_float(&b, 0);
      for (unsigned i = 0; i < n; i++) {
         values[i] = nir_fadd_imm(&b, x, (float)(i + 1));
         sum = nir_fadd(&b, sum, values[i]);
      }
      nir_def *trips = nir_iand_imm(&b, nir_iadd(&b, id, nir_f2u32(&b, sum)), 3);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, i, trips));
      nir_def *old = nir_deref_atomic(&b, 32, &nir_build_deref_var(&b, count)->def,
                                      nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_store_array_var(&b, tile, id, old, 1);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, loop);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *other = nir_ixor(&b, id, nir_imm_int(&b, 128));
      nir_def *peer = nir_load_array_var(&b, tile, other);
      nir_def *result = nir_u2f32(&b, peer);
      for (unsigned j = n; j > 0; j--)
         result = nir_fadd(&b, result, values[j - 1]);
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, result, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem && data.cs.local_ap_atomics && !data.cs.global_shmem);
      assert(!pco_shader_data(shader)->common.spilled_temps);
      struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
         pco_shader_binary_data(shader), pco_shader_binary_size(shader) / 4);
      assert(scan.ap_atom == 1 && !scan.dma_atom && !scan.dma_idf && scan.ap_barrier >= 2);
      assert(scan.cs_ldmov && scan.cs_stmov);
      ralloc_free(b.shader);
   }
}

/* Counted ticket loops can reserve before diverging. Check the actual
 * atomic's placement as well as the encoded fence and scratch contract.
 */
static void test_volcanic_empty_tickets(pco_ctx *ctx)
{
   enum { EMPTY_OK, DIVERGENT, SIGNED_TEST, EXTRA_STORE, EARLY_ADD, ZERO_INIT };
   for (unsigned mode = EMPTY_OK; mode <= ZERO_INIT; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "empty_tickets");
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
      b.shader->info.zero_initialize_shared_memory = mode == ZERO_INIT;
      nir_variable *counter = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "tickets");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_push_if(&b, nir_ieq_imm(&b, id, 0));
      nir_store_var(&b, counter, nir_imm_int(&b, -7), 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_mutex_pco(&b, .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                    .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
      nir_deref_instr *addr = nir_build_deref_var(&b, counter);
      if (mode == EARLY_ADD)
         nir_deref_atomic(&b, 32, &addr->def, id, .atomic_op = nir_atomic_op_iadd);
      nir_def *offset = mode == DIVERGENT ? nir_ishl_imm(&b, id, 2) : nir_imm_int(&b, 0);
      nir_def *limit = nir_load_ubo(&b, 1, 32, nir_imm_ivec2(&b, 0, 0), offset,
                                    .align_mul = 4, .range = 1024);
      nir_loop *loop = nir_push_loop(&b);
      nir_break_if(&b, mode == SIGNED_TEST ? nir_ige(&b, id, limit) : nir_uge(&b, id, limit));
      nir_deref_atomic(&b, 32, &addr->def, nir_imm_int(&b, 1),
                       .atomic_op = nir_atomic_op_iadd);
      nir_jump(&b, nir_jump_break);
      nir_pop_loop(&b, loop);
      nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_mutex_pco(&b, .mutex_id_pco = PCO_MUTEX_ID_BARRIER,
                    .mutex_op_pco = PCO_MUTEX_OP_RELEASE_WAKEUP);
      if (mode == EXTRA_STORE)
         nir_store_var(&b, counter, nir_imm_int(&b, 0), 1);
      nir_def *result = nir_load_var(&b, counter);
      nir_store_global_2x32(&b, result, nir_imm_ivec2(&b, 0x10000, 0),
                            .write_mask = 1, .align_mul = 4);
      struct set *vars = _mesa_pointer_set_create(NULL);
      _mesa_set_add(vars, counter);
      bool guarded = pco_nir_guard_empty_tickets(b.shader, vars);
      _mesa_set_destroy(vars, NULL);
      test_check(guarded == (mode == EMPTY_OK), "only a uniform empty ticket phase is guarded");
      nir_validate_shader(b.shader, "after empty ticket guard");
      unsigned global = 0, local = 0, initial = 0;
      nir_foreach_block (block, b.impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_phi) {
               nir_foreach_phi_src (src, nir_instr_as_phi(instr))
                  initial += nir_src_is_const(src->src) && nir_src_as_int(src->src) == -7;
            }
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *u = nir_instr_as_intrinsic(instr);
            if (u->intrinsic != nir_intrinsic_barrier)
               continue;
            if (nir_intrinsic_memory_modes(u) & nir_var_mem_global) {
               assert(block->cf_node.parent->type == nir_cf_node_if);
               global++;
            } else {
               assert(volcanic_reduction_barrier(instr));
               local++;
            }
         }
      }
      assert(local == 2 && global == (guarded ? 2 : 0) && initial == guarded);
      ralloc_free(b.shader);
   }
}

static void test_volcanic_loop_reservation(pco_ctx *ctx)
{
   enum { PREFIX, FULL, WIDE, STEP, VARYING, SECOND, NO_ROOM };
   for (unsigned mode = PREFIX; mode <= NO_ROOM; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "loop_reservation");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = b.shader->info.workgroup_size[1] = 16;
      b.shader->info.workgroup_size[2] = 1;
      nir_variable *counter = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "counter");
      nir_variable *tile = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), mode == NO_ROOM ? 961 : 960, 0), "tile");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_store_array_var(&b, tile, id, id, 1);
      nir_push_if(&b, nir_ieq_imm(&b, id, 0));
      nir_store_var(&b, counter, nir_imm_int(&b, -7), 1);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      /* Keep independent inputs live over the loop. This is the regime
       * where a per-site vote is too expensive, so exercise preheader
       * reservation even when a light-loop combiner runs first.
       */
      nir_def *x = nir_u2f32(&b, id);
      nir_def *values[40];
      nir_def *sum = nir_imm_float(&b, 0);
      for (unsigned j = 0; j < ARRAY_SIZE(values); j++) {
         values[j] = nir_fadd_imm(&b, x, (float)(j + 1));
         sum = nir_fadd(&b, sum, values[j]);
      }
      nir_def *seed = nir_iadd(&b, id, nir_f2u32(&b, sum));
      nir_def *limit = nir_iand_imm(&b, seed, mode == WIDE ? 127 : 63);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_loop *loop = nir_push_loop(&b);
      nir_def *i = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, i, limit));
      if (mode != FULL)
         nir_push_if(&b, mode == VARYING ? nir_ult_imm(&b, i, 7) : nir_ult_imm(&b, id, 193));
      nir_deref_instr *addr = nir_build_deref_var(&b, counter);
      nir_def *old = nir_deref_atomic(&b, 32, &addr->def,
                                      nir_imm_int(&b, mode == STEP ? 2 : 1),
                                      .atomic_op = nir_atomic_op_iadd);
      nir_store_array_var(&b, tile, id, old, 1);
      if (mode == SECOND)
         nir_deref_atomic(&b, 32, &addr->def, id, .atomic_op = nir_atomic_op_ixor);
      if (mode != FULL)
         nir_pop_if(&b, NULL);
      nir_store_var(&b, iv, nir_iadd_imm(&b, i, 1), 1);
      nir_pop_loop(&b, loop);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *other = nir_ixor(&b, id, nir_imm_int(&b, 128));
      nir_def *peer = nir_load_array_var(&b, tile, other);
      nir_def *result = nir_u2f32(&b, peer);
      for (unsigned j = ARRAY_SIZE(values); j > 0; j--)
         result = nir_fadd(&b, result, values[j - 1]);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, result, out, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      assert(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK);
      assert(data.cs.local_shmem && data.cs.local_ap_atomics && !data.cs.global_shmem);
      assert(!pco_shader_data(shader)->common.spilled_temps);
      struct volcanic_cs_shmem_scan scan = scan_volcanic_cs_shmem_binary(
         pco_shader_binary_data(shader), pco_shader_binary_size(shader) / 4);
      assert(scan.ap_atom == (mode == SECOND ? 2 : 1) && !scan.dma_atom &&
             !scan.dma_idf && scan.ap_barrier >= 2);
      ralloc_free(b.shader);
   }
}

static void test_volcanic_cxtp_ap_lm_atomics(pco_ctx *csf4_ctx, pco_ctx *csf5_ctx)
{
   const struct {
      nir_atomic_op nir_op;
      enum pco_volcanic_ap_op ap_op;
      bool dynamic_idx;
      bool use_ret;
      unsigned wg_size;
   } ops[] = {
      { nir_atomic_op_iadd, PCO_VOLCANIC_AP_ADD,  false, true,  256U },
      { nir_atomic_op_iadd, PCO_VOLCANIC_AP_ADD,  true,  false, 256U },
      { nir_atomic_op_xchg, PCO_VOLCANIC_AP_XCHG, false, true,  128U },
      { nir_atomic_op_umin, PCO_VOLCANIC_AP_UMIN, false, true,  256U },
      { nir_atomic_op_imin, PCO_VOLCANIC_AP_IMIN, true,  true,  256U },
      { nir_atomic_op_umax, PCO_VOLCANIC_AP_UMAX, false, false, 256U },
      { nir_atomic_op_imax, PCO_VOLCANIC_AP_IMAX, false, true,  256U },
      { nir_atomic_op_iand, PCO_VOLCANIC_AP_AND,  false, true,  256U },
      { nir_atomic_op_ior,  PCO_VOLCANIC_AP_OR,   true,  true,  256U },
      { nir_atomic_op_ixor, PCO_VOLCANIC_AP_XOR,  false, true,  256U },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i) {
      for (unsigned is_csf4 = 0; is_csf4 < 2; ++is_csf4) {
         pco_ctx *ctx = is_csf4 ? csf4_ctx : csf5_ctx;
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "ap_lm_atomic");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = ops[i].wg_size;
         b.shader->info.workgroup_size[1] = 1U;
         b.shader->info.workgroup_size[2] = 1U;
         nir_variable *arr = nir_variable_create(
            b.shader, nir_var_mem_shared, glsl_array_type(glsl_uint_type(), 16, 0),
            "acc");
         nir_def *id = nir_load_local_invocation_index(&b);
         nir_def *idx = ops[i].dynamic_idx ? nir_iand_imm(&b, id, 15U) : nir_imm_int(&b, 0);
         nir_deref_instr *elem =
            nir_build_deref_array(&b, nir_build_deref_var(&b, arr), idx);
         nir_def *val = nir_iadd_imm(&b, id, 1U);
         nir_def *old = nir_deref_atomic(&b, 32, &elem->def, val,
                                         .atomic_op = ops[i].nir_op);
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                     nir_var_mem_shared);
         nir_def *res = ops[i].use_ret ? old : nir_load_deref(&b, elem);
         nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
         nir_store_global_2x32(&b, res, out, .write_mask = 1, .align_mul = 4);

         pco_data data = { 0 };
         pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "ap_lm_atomic encode OK");

         const uint32_t *words = pco_shader_binary_data(shader);
         unsigned ndw = pco_shader_binary_size(shader) / 4U;
         unsigned ap_atom = 0U, dma_atom = 0U;
         for (unsigned off = 0; off < ndw; ) {
            enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
            unsigned len = pco_volcanic_packet_len(words + off, ndw - off);
            test_check(len != 0U && len <= ndw - off, "ap_lm_atomic packet len valid");
            if (fam == PCO_VOLCANIC_FAM_AP) {
               struct pco_volcanic_ap ap;
               test_check(pco_volcanic_decode_ap(words + off, len, &ap, NULL),
                          "ap_lm_atomic ISA_AP decode OK");
               if (ap.barrier_mode == 0U && ap.op == ops[i].ap_op) {
                  ap_atom++;
                  test_check((ap.dst.bank != PCO_VOLCANIC_BANK_NONE) == ops[i].use_ret,
                             "ap_lm_atomic dst bank matches use_ret");
                  if (ops[i].dynamic_idx)
                     test_check(ap.lm_index.bank != PCO_VOLCANIC_BANK_NONE,
                                "ap_lm_atomic dynamic lm_index set");
                  else
                     test_check(ap.lm_index.bank == PCO_VOLCANIC_BANK_NONE,
                                "ap_lm_atomic static lm_index is NONE");
               }
            } else if (fam == PCO_VOLCANIC_FAM_DMA) {
               struct pco_volcanic_dma dma;
               test_check(pco_volcanic_decode_dma(words + off, len, &dma, NULL),
                          "ap_lm_atomic DMA decode OK");
               if (dma.op == PCO_VOLCANIC_DMA_ATOM32)
                  dma_atom++;
            }
            off += len;
         }

         if (is_csf4) {
            test_check(data.cs.local_shmem && data.cs.local_ap_atomics &&
                       !data.cs.global_shmem,
                       "CSF4 uses local_shmem + ISA_AP without global_shmem");
            test_check(ap_atom == 1U && dma_atom == 0U,
                       "CSF4 emits 1 ISA_AP atomic and 0 DMA.ATOM32");
         } else {
            test_check(!data.cs.local_ap_atomics && data.cs.global_shmem,
                       "CSF5 keeps global_shmem without ISA_AP atomics");
            test_check(ap_atom == 0U && dma_atom == 1U,
                       "CSF5 emits 0 ISA_AP atomics and 1 DMA.ATOM32");
         }
         ralloc_free(b.shader);
      }
   }

   /* Verify cmpxchg emits ISA_AP op=5 on CSF4 and stays on DMA.ATOM32 on CSF5. */
   for (unsigned is_csf4 = 0; is_csf4 < 2; ++is_csf4) {
      pco_ctx *ctx = is_csf4 ? csf4_ctx : csf5_ctx;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "ap_cmpxchg");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256U;
      b.shader->info.workgroup_size[1] = 1U;
      b.shader->info.workgroup_size[2] = 1U;
      nir_variable *acc = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "acc");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *old = nir_deref_atomic_swap(
         &b, 32, &nir_build_deref_var(&b, acc)->def, nir_imm_int(&b, 0),
         nir_iadd_imm(&b, id, 1U), .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, old, out, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, b.shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "ap_cmpxchg encode OK");
      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned ndw = pco_shader_binary_size(shader) / 4U;
      unsigned ap_cas = 0U, dma_cas = 0U;
      for (unsigned off = 0; off < ndw; ) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         unsigned len = pco_volcanic_packet_len(words + off, ndw - off);
         test_check(len != 0U && len <= ndw - off, "ap_cmpxchg packet len valid");
         if (fam == PCO_VOLCANIC_FAM_AP) {
            struct pco_volcanic_ap ap;
            test_check(pco_volcanic_decode_ap(words + off, len, &ap, NULL),
                       "ap_cmpxchg ISA_AP decode OK");
            if (ap.barrier_mode == 0U && ap.op == PCO_VOLCANIC_AP_CMPXCHG)
               ap_cas++;
         } else if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma;
            test_check(pco_volcanic_decode_dma(words + off, len, &dma, NULL),
                       "ap_cmpxchg DMA decode OK");
            if (dma.op == PCO_VOLCANIC_DMA_ATOM32 &&
                dma.atomop == PCO_VOLCANIC_ATOM_CMPXCHG)
               dma_cas++;
         }
         off += len;
      }
      if (is_csf4) {
         test_check(data.cs.local_shmem && data.cs.local_ap_atomics &&
                    !data.cs.global_shmem && ap_cas == 1U && dma_cas == 0U,
                    "CSF4 emits ISA_AP cmpxchg without global_shmem");
      } else {
         test_check(!data.cs.local_ap_atomics && data.cs.global_shmem &&
                    ap_cas == 0U && dma_cas == 1U,
                    "CSF5 emits DMA.ATOM32 cmpxchg");
      }
      ralloc_free(b.shader);
   }

   /* Verify float shared atomic (no ISA_AP op) falls back cleanly on CSF4. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(csf4_ctx), "ap_fadd_fallback");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256U;
      b.shader->info.workgroup_size[1] = 1U;
      b.shader->info.workgroup_size[2] = 1U;
      nir_variable *acc = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_float_type(), "acc");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *old = nir_deref_atomic(
         &b, 32, &nir_build_deref_var(&b, acc)->def, nir_imm_float(&b, 1.0f),
         .atomic_op = nir_atomic_op_fadd);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, old, out, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(csf4_ctx, b.shader, &data, b.shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "ap_fadd_fallback encode OK");
      test_check(data.cs.global_shmem && !data.cs.local_ap_atomics,
                 "CSF4 fadd falls back to global_shmem");
      ralloc_free(b.shader);
   }
}

static void test_volcanic_cxtp_ap_atomic_wf_tracking(pco_ctx *csf4_ctx)
{
   const char *saved_wf = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved_wf_copy = saved_wf ? strdup(saved_wf) : NULL;
   const char *saved_dt = getenv("PVR_VOLCANIC_DOT_TREE");
   char *saved_dt_copy = saved_dt ? strdup(saved_dt) : NULL;
   const char *saved_max = getenv("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES");
   char *saved_max_copy = saved_max ? strdup(saved_max) : NULL;
   test_check(!saved_wf || saved_wf_copy, "strdup wf");
   test_check(!saved_dt || saved_dt_copy, "strdup dt");
   test_check(!saved_max || saved_max_copy, "strdup max");

   /* Exercise both tail+optimize_waits (CXTP 0x70244810) and standard batching. */
   test_check(setenv("PVR_VOLCANIC_WF_MODE", "tail", 1) == 0, "setenv wf");
   test_check(setenv("PVR_VOLCANIC_DOT_TREE", "2", 1) == 0, "setenv dt");

   enum {
      CASE_CLOBBER_LM_INDEX,
      CASE_CLOBBER_PARAM,
      CASE_CLOBBER_CMPXCHG_PARAM1,
      CASE_BEFORE_DMA_LD,
      CASE_BEFORE_LOCAL_IDF,
      CASE_BEFORE_CNDEND,
      CASE_COUNT,
   };

   for (unsigned tc = 0; tc < CASE_COUNT; ++tc) {
      pco_builder b = volcanic_schedule_test_builder(csf4_ctx, "ap_atomic_wf_s1");
      pco_shader *shader = b.func->parent_shader;
      pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
      pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      pco_ref r2 = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
      pco_ref r9 = pco_ref_hwreg(9, PCO_REG_CLASS_TEMP);
      pco_ref emc = pco_ref_hwreg(11, PCO_REG_CLASS_TEMP);
      pco_ref param = (tc == CASE_CLOBBER_CMPXCHG_PARAM1)
         ? pco_ref_hwreg_vec(1, PCO_REG_CLASS_TEMP, 2)
         : r1;
      enum pco_atom_op aop = (tc == CASE_CLOBBER_CMPXCHG_PARAM1)
         ? PCO_ATOM_OP_CMPXCHG
         : PCO_ATOM_OP_ADD;

      pco_atomic_local(&b, r9, pco_ref_imm16(4U), r0, param,
                       .atom_op = aop, .s = true);

      switch (tc) {
      case CASE_CLOBBER_LM_INDEX:
         pco_iadd32(&b, r0, r0, pco_ref_imm32(1U), pco_ref_null());
         break;
      case CASE_CLOBBER_PARAM:
         pco_iadd32(&b, r1, r1, pco_ref_imm32(1U), pco_ref_null());
         break;
      case CASE_CLOBBER_CMPXCHG_PARAM1:
         pco_iadd32(&b, r2, r2, pco_ref_imm32(1U), pco_ref_null());
         break;
      case CASE_BEFORE_DMA_LD:
         pco_ld_buffer(&b, pco_ref_hwreg_vec(6, PCO_REG_CLASS_TEMP, 2),
                       pco_ref_drc(PCO_DRC_0), pco_ref_imm8(2U),
                       pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2),
                       pco_ref_hwreg(5, PCO_REG_CLASS_TEMP));
         break;
      case CASE_BEFORE_LOCAL_IDF:
         pco_idf(&b, pco_ref_drc(PCO_DRC_0),
                 pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2),
                 .workgroup_local = true);
         break;
      case CASE_BEFORE_CNDEND:
         pco_cndend(&b, pco_ref_pred(PCO_PRED_PE), emc, emc, pco_ref_imm8(1U),
                    .exec_cnd = PCO_EXEC_CND_EX_ZX);
         break;
      }

      pco_end(shader);
      pco_encode_ir(csf4_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "ap_atomic_wf_s1 encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      bool saw_ap = false;
      bool waited_w0 = false;
      bool saw_target = false;

      for (unsigned off = 0, len; off < count; off += len) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         len = pco_volcanic_packet_len(words + off, count - off);
         test_check(len != 0U && off + len <= count, "ap_atomic_wf_s1 len valid");

         if (!saw_ap) {
            if (fam == PCO_VOLCANIC_FAM_AP) {
               struct pco_volcanic_ap ap;
               test_check(pco_volcanic_decode_ap(words + off, len, &ap, NULL),
                          "ap_atomic_wf_s1 ISA_AP decode OK");
               if (ap.barrier_mode == 0U &&
                   ap.dst.bank == PCO_VOLCANIC_BANK_NONE &&
                   ap.sf_type == 1U && ap.fence_set == 1U) {
                  saw_ap = true;
               }
            }
            continue;
         }

         if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl ctrl;
            if (pco_volcanic_decode_ctrl(words + off, len, &ctrl, NULL) &&
                (ctrl.op == PCO_VOLCANIC_CTRL_NOP ||
                 ctrl.op == PCO_VOLCANIC_CTRL_END) &&
                (ctrl.fence_wait & 1U)) {
               waited_w0 = true;
               if (tc == CASE_BEFORE_LOCAL_IDF)
                  saw_target = true;
            }
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            struct pco_volcanic_int iv;
            if (pco_volcanic_decode_int(words + off, len, &iv, NULL)) {
               if (iv.fence_wait & 1U)
                  waited_w0 = true;
               unsigned want_dst = tc == CASE_CLOBBER_LM_INDEX ? 0U :
                                   tc == CASE_CLOBBER_PARAM ? 1U : 2U;
               if (tc <= CASE_CLOBBER_CMPXCHG_PARAM1 &&
                   iv.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                   iv.dst0.index == want_dst) {
                  test_check(waited_w0,
                             "s=1 ISA_AP waits on W0 before clobbering operand");
                  saw_target = true;
                  break;
               }
            }
         } else if (fam == PCO_VOLCANIC_FAM_DMA && tc == CASE_BEFORE_DMA_LD) {
            struct pco_volcanic_dma dma;
            if (pco_volcanic_decode_dma(words + off, len, &dma, NULL) &&
                dma.op == PCO_VOLCANIC_DMA_LD) {
               if (dma.fence_wait & 1U)
                  waited_w0 = true;
               test_check(waited_w0,
                          "s=1 ISA_AP waits on W0 before DMA.LD");
               saw_target = true;
               break;
            }
         } else if (fam == PCO_VOLCANIC_FAM_COND && tc == CASE_BEFORE_CNDEND) {
            struct pco_volcanic_cond cond;
            if (pco_volcanic_decode_cond(words + off, len, &cond, NULL) &&
                cond.op == PCO_VOLCANIC_COND_CNDEND) {
               test_check(waited_w0,
                          "s=1 ISA_AP waits on W0 before CNDEND");
               saw_target = true;
               break;
            }
         }
      }

      test_check(saw_ap, "ap_atomic_wf_s1 saw s=1 ISA_AP packet");
      test_check(waited_w0 && saw_target,
                 "ap_atomic_wf_s1 observed W0 wait before target");
      ralloc_free(shader->nir);
   }

   /* Verify dynamic shared atomics fail closed above the 10-bit CS range minus prefix. */
   const struct {
      unsigned elems;
      const char *max_bytes_env;
   } cap_cases[] = {
      { 1024U, NULL },   /* 4096 B > 4064 B (4096 - 32B CSF4 prefix) */
      { 2048U, "8192" }, /* 8192 B > 4064 B even when env raises CS budget */
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cap_cases); ++i) {
      if (cap_cases[i].max_bytes_env)
         test_check(setenv("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES",
                           cap_cases[i].max_bytes_env, 1) == 0, "setenv max");
      else
         test_check(unsetenv("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES") == 0, "unsetenv max");

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(csf4_ctx), "ap_cap_fail_closed");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64U;
      b.shader->info.workgroup_size[1] = 1U;
      b.shader->info.workgroup_size[2] = 1U;
      nir_variable *arr = nir_variable_create(
         b.shader, nir_var_mem_shared,
         glsl_array_type(glsl_uint_type(), cap_cases[i].elems, 0), "big");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_deref_instr *elem =
         nir_build_deref_array(&b, nir_build_deref_var(&b, arr), id);
      nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1U),
                       .atomic_op = nir_atomic_op_iadd);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *val = nir_load_deref(&b, elem);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_store_global_2x32(&b, val, out, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(csf4_ctx, b.shader, &data, b.shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "ap_cap_fail_closed encode OK");
      test_check(!data.cs.local_ap_atomics,
                 "CSF4 fails closed on dynamic shared atomic exceeding 10-bit CS range");
      ralloc_free(b.shader);
   }

   if (saved_max_copy)
      test_check(setenv("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES", saved_max_copy, 1) == 0, "restore max");
   else
      test_check(unsetenv("PVR_VOLCANIC_CS_SHMEM_MAX_BYTES") == 0, "unset max");
   if (saved_dt_copy)
      test_check(setenv("PVR_VOLCANIC_DOT_TREE", saved_dt_copy, 1) == 0, "restore dt");
   else
      test_check(unsetenv("PVR_VOLCANIC_DOT_TREE") == 0, "unset dt");
   if (saved_wf_copy)
      test_check(setenv("PVR_VOLCANIC_WF_MODE", saved_wf_copy, 1) == 0, "restore wf");
   else
      test_check(unsetenv("PVR_VOLCANIC_WF_MODE") == 0, "unset wf");
   free(saved_max_copy);
   free(saved_dt_copy);
   free(saved_wf_copy);
}

/* Post-LUT LSR reads amt[13:8] as an extraction width, so a dynamic amount
 * must be masked with 0x1f first. Return the number of LSRs with a TEMP
 * amount, checking that a mask feeds each one.
 */
static unsigned check_masked_shift_amounts(pco_shader *shader)
{
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "masked shift encode OK");
   const uint32_t *words = pco_shader_binary_data(shader);
   unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned shifts = 0;
   int masked = -1;

   for (unsigned off = 0, len; off < count; off += len) {
      len = pco_volcanic_packet_len(words + off, count - off);
      test_check(len && len <= count - off, "masked shift packet len valid");
      struct pco_volcanic_bit bit;
      if (pco_volcanic_classify_w0(words[off]) != PCO_VOLCANIC_FAM_BIT_LUT16 ||
          !pco_volcanic_decode_bit(words + off, len, &bit, NULL))
         continue;

      if (bit.sh_c == 2U && bit.src0.bank == PCO_VOLCANIC_BANK_TEMP) {
         test_check(masked == bit.src0.index, "dynamic shift amount masked with 0x1f");
         shifts++;
      }
      if (bit.sh_c == 0U && bit.lut == 0x8888U &&
          bit.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
          bit.src1.bank == PCO_VOLCANIC_BANK_SC && bit.src1.index == 78U)
         masked = bit.dst0.index;
      else if (bit.dst0.bank == PCO_VOLCANIC_BANK_TEMP && bit.dst0.index == masked)
         masked = -1;
   }
   return shifts;
}

/* A result that reuses the register of a tracked constant must drop the
 * constant, or the shift encoder treats the new value as a known amount.
 */
static void test_volcanic_stale_const_shift(pco_ctx *csf4_ctx)
{
   /* y = id >> (atomicCompSwap(acc, 0, 1) & 31): RA gives the result the
    * register that held the constant 1.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(csf4_ctx), "cmpxchg_shift");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64U;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1U;
      nir_variable *acc = nir_variable_create(
         b.shader, nir_var_mem_shared, glsl_uint_type(), "acc");
      nir_def *id = nir_load_local_invocation_index(&b);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, id, 2), nir_imm_int(&b, 1));
      nir_def *old = nir_deref_atomic_swap(
         &b, 32, &nir_build_deref_var(&b, acc)->def, nir_imm_int(&b, 0),
         nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_cmpxchg);
      nir_def *y = nir_ushr(&b, id, nir_iand_imm(&b, old, 31));
      nir_store_global_2x32(&b, y, out, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(csf4_ctx, b.shader, &data, b.shader);
      test_check(data.cs.local_ap_atomics, "cmpxchg_shift uses ISA_AP");
      test_check(check_masked_shift_amounts(shader) == 1U, "cmpxchg_shift has one LSR");
      ralloc_free(b.shader);
   }

   /* Pin the registers for each op, independent of RA. */
   enum { OP_LD_LOCAL, OP_ATOMIC_LOCAL, OP_IBFE_COPY, OP_COUNT };
   for (unsigned op = 0; op < OP_COUNT; ++op) {
      pco_builder b = volcanic_schedule_test_builder(csf4_ctx, "stale_const_shift");
      pco_shader *shader = b.func->parent_shader;
      pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
      pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      pco_ref r5 = pco_ref_hwreg(5, PCO_REG_CLASS_TEMP);
      pco_ref r6 = pco_ref_hwreg(6, PCO_REG_CLASS_TEMP);

      pco_movi32(&b, r5, pco_ref_imm32(6));
      if (op == OP_LD_LOCAL)
         pco_ld_local(&b, r5, r0, pco_ref_imm8(32));
      else if (op == OP_ATOMIC_LOCAL)
         pco_atomic_local(&b, r5, pco_ref_imm16(4), r0, r1, .atom_op = PCO_ATOM_OP_ADD);
      else
         pco_ibfe(&b, r5, r0, pco_ref_imm32(0), pco_ref_imm32(32));
      pco_shift(&b, r6, r1, r5, pco_ref_null(), .shiftop = PCO_SHIFTOP_SHR);

      pco_end(shader);
      pco_encode_ir(csf4_ctx, shader);
      test_check(check_masked_shift_amounts(shader) == 1U, "stale_const_shift has one LSR");
      ralloc_free(shader->nir);
   }
}

/* A sample stays pending on D0 after it is issued. Shared-memory operations
 * must drain it before they overwrite its coordinates or use its result.
 */
static void test_volcanic_smp_local_mem(pco_ctx *csf4_ctx, pco_ctx *csf5_ctx)
{
   enum {
      OP_LD_COORDS,
      OP_LD_OVER_RESULT,
      OP_LD_RESULT_ADDR,
      OP_ST_RESULT,
      OP_ST_RESULT_ADDR,
      OP_ATOMIC_COORDS,
      OP_WGID_COORDS,
      OP_LD_INDEPENDENT,
      OP_ST_INDEPENDENT,
      OP_COUNT,
   };
   const char *saved = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved_copy = saved ? strdup(saved) : NULL;
   test_check(!saved || saved_copy, "strdup wf");

   static const char *const wf_modes[] = { "tail", "multi7", "legacy" };
   for (unsigned i = 0; i < ARRAY_SIZE(wf_modes) * OP_COUNT; ++i) {
      const unsigned op = i % OP_COUNT;
      test_check(setenv("PVR_VOLCANIC_WF_MODE", wf_modes[i / OP_COUNT], 1) == 0, "setenv wf");

      /* ISA_AP is CSF4 only and the WorkGroupID spill load is CSF5 only. */
      pco_ctx *ctx = op == OP_WGID_COORDS ? csf5_ctx : csf4_ctx;
      pco_builder b = volcanic_schedule_test_builder(ctx, "smp_local_mem");
      pco_shader *shader = b.func->parent_shader;
      pco_ref r[16];
      for (unsigned j = 0; j < ARRAY_SIZE(r); ++j)
         r[j] = pco_ref_hwreg(j, PCO_REG_CLASS_TEMP);

      pco_ref drc = pco_ref_drc(PCO_DRC_0);
      pco_smp(&b, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 4), drc,
              pco_ref_hwreg_vec(40, PCO_REG_CLASS_SHARED, 4),
              pco_ref_hwreg_vec(9, PCO_REG_CLASS_TEMP, 3),
              pco_ref_hwreg_vec(44, PCO_REG_CLASS_SHARED, 4),
              pco_ref_null(), pco_ref_imm8(4), .dim = PCO_DIM_2D,
              .nncoords = true, .lod_mode = PCO_LOD_MODE_REPLACE, .pplod = true);
      switch (op) {
      case OP_LD_COORDS:
         pco_ld_local(&b, r[10], r[5], pco_ref_imm8(32));
         break;
      case OP_LD_OVER_RESULT:
         pco_ld_local(&b, r[3], r[5], pco_ref_imm8(32));
         break;
      case OP_LD_RESULT_ADDR:
         pco_ld_local(&b, r[6], r[1], pco_ref_imm8(32));
         break;
      case OP_ST_RESULT:
         pco_st_local(&b, r[2], r[5], pco_ref_imm8(32));
         break;
      case OP_ST_RESULT_ADDR:
         pco_st_local(&b, r[6], r[2], pco_ref_imm8(32));
         break;
      case OP_ATOMIC_COORDS:
         pco_atomic_local(&b, r[11], pco_ref_imm16(4), r[5], r[6],
                          .atom_op = PCO_ATOM_OP_ADD);
         break;
      case OP_WGID_COORDS:
         pco_ld_wgid(&b, pco_ref_hwreg_vec(9, PCO_REG_CLASS_TEMP, 3),
                     pco_ref_hwreg_vec(0, PCO_REG_CLASS_COEFF, 3));
         break;
      case OP_LD_INDEPENDENT:
         pco_ld_local(&b, r[6], r[5], pco_ref_imm8(32));
         break;
      case OP_ST_INDEPENDENT:
         /* Reading the coordinates again is not a hazard. */
         pco_st_local(&b, r[9], r[5], pco_ref_imm8(32));
         break;
      }

      pco_end(shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "smp_local_mem encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      bool sampled = false, drained = false, found = false;
      for (unsigned off = 0, len; off < count && !found; off += len) {
         len = pco_volcanic_packet_len(words + off, count - off);
         test_check(len && len <= count - off, "smp_local_mem packet len valid");
         const enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_mov mov;
         if (fam == PCO_VOLCANIC_FAM_SMP)
            sampled = true;
         else if (!sampled)
            continue;
         else if (fam == PCO_VOLCANIC_FAM_CTRL &&
                  pco_volcanic_decode_ctrl(words + off, len, &ctrl, NULL))
            drained |= ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_set & 1U);
         else if (fam == PCO_VOLCANIC_FAM_MOV &&
                  pco_volcanic_decode_mov(words + off, len, &mov, NULL))
            found = mov.cs_mem_en;
         else
            found = fam == PCO_VOLCANIC_FAM_AP || fam == PCO_VOLCANIC_FAM_INT;
      }
      test_check(found, "smp_local_mem emits the shared-memory operation");
      test_check(drained == (op < OP_LD_INDEPENDENT),
                 "pending sample drained iff its registers are reused");
      ralloc_free(shader->nir);
   }

   if (saved_copy)
      test_check(setenv("PVR_VOLCANIC_WF_MODE", saved_copy, 1) == 0, "restore wf");
   else
      test_check(unsetenv("PVR_VOLCANIC_WF_MODE") == 0, "unset wf");
   free(saved_copy);
}

static nir_deref_instr *build_global_uint_deref(nir_builder *b, nir_def *addr)
{
   nir_deref_instr *deref =
      nir_build_deref_cast(b, addr, nir_var_mem_global, glsl_uint_type(), 4);
   deref->cast.align_mul = 4;
   return deref;
}

/* Compile a shader and return its memory operations as a string: S/L/A = DMA
 * store/load/atomic, T/t = texture fetch through/past the texture cache,
 * 3 = store drain, 2 = texel invalidate, B = workgroup rendezvous. Frees the
 * shader.
 */
static void encode_barrier_sequence(pco_ctx *ctx, nir_shader *nir, char *seq,
                                    unsigned seq_size)
{
   pco_binding_data binding = { .used = true, .stride = 32, .tex_slot_offset = ~0U };
   pco_data data = { 0 };
   data.common.desc_sets[0].used = true;
   data.common.desc_sets[0].binding_count = 1;
   data.common.desc_sets[0].bindings = &binding;
   pco_preprocess_nir(ctx, nir, &data);
   pco_lower_nir(ctx, nir, &data);
   pco_postprocess_nir(ctx, nir, &data);
   nir_validate_shader(nir, "after pco_postprocess_nir");
   data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count = 1;
   data.common.vtxins = 1;
   data.common.coeffs = 5;
   data.cs.workgroup_size[0] = 256;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   data.common.shareds = data.common.desc_sets[0].range.count = 8;
   binding.range = (pco_range){ .count = 8, .stride = 8 };
   data.common.point_sampler = (pco_range){ .start = data.common.shareds, .count = 4 };
   data.common.shareds += 5;
   pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_COMPUTE);

   pco_shader *shader = pco_trans_nir(ctx, nir, &data, nir);
   test_check(shader != NULL, "device barrier trans_nir");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "device barrier encode OK");

   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned size = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned n = 0;
   for (unsigned off = 0, len; off < size; off += len) {
      len = pco_volcanic_packet_len(words + off, size - off);
      test_check(len && len <= size - off, "device barrier packet len valid");
      char op = 0;
      struct pco_volcanic_dma dma;
      struct pco_volcanic_smp smp;
      struct pco_volcanic_ap ap;
      struct pco_volcanic_ctrl ctrl;
      switch (pco_volcanic_classify_w0(words[off])) {
      case PCO_VOLCANIC_FAM_DMA:
         test_check(pco_volcanic_decode_dma(words + off, len, &dma, NULL),
                    "device barrier DMA decodes");
         op = dma.op == PCO_VOLCANIC_DMA_ST             ? 'S' :
              dma.op == PCO_VOLCANIC_DMA_LD             ? 'L' :
              dma.op == PCO_VOLCANIC_DMA_ATOM32         ? 'A' :
              dma.op == PCO_VOLCANIC_DMA_MEMBARRIER3    ? '3' :
              dma.op == PCO_VOLCANIC_DMA_MEMBARRIER2    ? '2' : '?';
         if (op == '2' || op == '3')
            test_check(dma.cc == PCO_VOLCANIC_CC_ALWAYS && dma.sf == 1U &&
                       dma.fence_set == 1U && dma.cache_bypass && dma.persist == 2U,
                       "device barrier waits for its own completion");
         break;
      case PCO_VOLCANIC_FAM_SMP:
         test_check(pco_volcanic_decode_smp(words + off, len, &smp, NULL),
                    "device barrier SMP decodes");
         op = smp.cache_bypass ? 't' : 'T';
         break;
      case PCO_VOLCANIC_FAM_AP:
         if (pco_volcanic_decode_ap(words + off, len, &ap, NULL) && ap.barrier_mode)
            op = 'B';
         break;
      case PCO_VOLCANIC_FAM_CTRL:
         if (pco_volcanic_decode_ctrl(words + off, len, &ctrl, NULL) &&
             ctrl.op == PCO_VOLCANIC_CTRL_WGBARRIER)
            op = 'B';
         break;
      default:
         break;
      }
      if (op) {
         test_check(n + 1 < seq_size, "device barrier sequence fits");
         seq[n++] = op;
      }
   }
   seq[n] = 0;
   ralloc_free(nir);
}

/* Store, barrier, atomic, barrier, load: the message passing pattern between
 * workgroups. With reader set, leave out the store and its barrier, so that the
 * other barrier precedes every data access.
 */
static void get_barrier_sequence(pco_ctx *ctx, bool reader, bool image, bool coherent,
                                 mesa_scope exec_scope, mesa_scope mem_scope,
                                 char *seq, unsigned seq_size)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "device_barrier");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   const enum gl_access_qualifier access = coherent ? ACCESS_COHERENT : 0;
   const nir_variable_mode modes =
      image ? nir_var_image : nir_var_mem_ssbo | nir_var_mem_global;
   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "img");
   img->data.image.format = PIPE_FORMAT_R32_UINT;
   img->data.access = access;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = nir_vec4(&b, lid, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0));
   nir_def *addr[3];
   for (unsigned i = 0; i < ARRAY_SIZE(addr); ++i)
      addr[i] = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x1000 * (i + 1)),
                         nir_imm_int(&b, 1));

   if (reader) {
      /* No store. */
   } else if (image) {
      nir_image_deref_store(&b, &nir_build_deref_var(&b, img)->def, coord,
                            nir_imm_int(&b, 0), nir_vec4(&b, lid, lid, lid, lid),
                            nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                            .format = PIPE_FORMAT_R32_UINT, .src_type = nir_type_uint32);
   } else {
      nir_store_deref_with_access(&b, build_global_uint_deref(&b, addr[0]), lid, 1, access);
   }
   if (!reader)
      nir_barrier(&b, exec_scope, mem_scope, NIR_MEMORY_ACQ_REL, modes);
   nir_def *flag = nir_deref_atomic(&b, 32, &build_global_uint_deref(&b, addr[1])->def, lid,
                                    .atomic_op = nir_atomic_op_iadd);
   nir_barrier(&b, exec_scope, mem_scope, NIR_MEMORY_ACQ_REL, modes);
   nir_def *value;
   if (image) {
      value = nir_channel(
         &b,
         nir_image_deref_load(&b, 4, 32, &nir_build_deref_var(&b, img)->def, coord,
                              nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                              .image_dim = GLSL_SAMPLER_DIM_2D,
                              .format = PIPE_FORMAT_R32_UINT, .dest_type = nir_type_uint32),
         0);
   } else {
      value = nir_load_deref_with_access(&b, build_global_uint_deref(&b, addr[0]), access);
   }
   nir_store_deref(&b, build_global_uint_deref(&b, addr[2]), nir_iadd(&b, value, flag), 1);

   encode_barrier_sequence(ctx, b.shader, seq, seq_size);
}

static void test_volcanic_device_barriers(pco_ctx *ctx)
{
   static const struct {
      bool image, coherent;
      mesa_scope exec_scope, mem_scope;
      const char *seq;
      bool reader;
   } cases[] = {
      { false, true, SCOPE_NONE, SCOPE_DEVICE, "S3A3LS" },
      { false, true, SCOPE_NONE, SCOPE_QUEUE_FAMILY, "S3A3LS" },
      { true, true, SCOPE_NONE, SCOPE_DEVICE, "S32A32tS" },
      /* Texels must be dropped after the other slots arrive. */
      { false, true, SCOPE_WORKGROUP, SCOPE_DEVICE, "S3BA3BLS" },
      { true, true, SCOPE_WORKGROUP, SCOPE_DEVICE, "S3B2A3B2tS" },
      /* Another workgroup may have cached the texels. */
      { true, true, SCOPE_NONE, SCOPE_DEVICE, "A32tS", .reader = true },
      { false, true, SCOPE_NONE, SCOPE_DEVICE, "A3LS", .reader = true },
      { true, false, SCOPE_NONE, SCOPE_DEVICE, "ATS", .reader = true },
      { true, true, SCOPE_NONE, SCOPE_WORKGROUP, "AtS", .reader = true },
      /* Nothing to flush without coherent accesses, or for buffers without a
       * wider scope.
       */
      { false, false, SCOPE_NONE, SCOPE_DEVICE, "SALS" },
      { true, false, SCOPE_NONE, SCOPE_DEVICE, "SATS" },
      { false, true, SCOPE_NONE, SCOPE_WORKGROUP, "SALS" },
      /* Texels are cached even within a workgroup. */
      { true, true, SCOPE_NONE, SCOPE_WORKGROUP, "S3232A3232tS" },
      { true, true, SCOPE_WORKGROUP, SCOPE_WORKGROUP, "SBA3B232tS" },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      char seq[32];
      get_barrier_sequence(ctx, cases[i].reader, cases[i].image, cases[i].coherent,
                           cases[i].exec_scope, cases[i].mem_scope, seq, sizeof(seq));
      if (strcmp(seq, cases[i].seq))
         fprintf(stderr, "device barrier case %u: got %s, expected %s\n", i, seq, cases[i].seq);
      test_check(!strcmp(seq, cases[i].seq), "device barrier sequence");
   }
}

/* Image loads must bypass the texture cache if they are coherent or volatile, no
 * matter whether the variable or, as with the Vulkan memory model, only the load
 * says so. All others must stay cached.
 */
static void test_volcanic_image_load_cache_bypass(pco_ctx *ctx)
{
   static const struct {
      enum gl_access_qualifier var, load;
      const char *seq;
   } cases[] = {
      { 0, 0, "TS" },
      { ACCESS_COHERENT, 0, "tS" },
      { ACCESS_VOLATILE, 0, "tS" },
      { 0, ACCESS_COHERENT, "tS" },
      { 0, ACCESS_VOLATILE, "tS" },
      { ACCESS_RESTRICT | ACCESS_NON_WRITEABLE, ACCESS_NON_TEMPORAL, "TS" },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "image_load_cache_bypass");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      nir_variable *img = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "img");
      img->data.image.format = PIPE_FORMAT_R32_UINT;
      img->data.access = cases[i].var;

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *texel =
         nir_image_deref_load(&b, 4, 32, &nir_build_deref_var(&b, img)->def,
                              nir_vec4(&b, lid, zero, zero, zero), zero, zero,
                              .image_dim = GLSL_SAMPLER_DIM_2D,
                              .format = PIPE_FORMAT_R32_UINT,
                              .access = cases[i].load,
                              .dest_type = nir_type_uint32);
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 1));
      nir_store_deref(&b, build_global_uint_deref(&b, addr), nir_channel(&b, texel, 0), 1);

      char seq[32];
      encode_barrier_sequence(ctx, b.shader, seq, sizeof(seq));
      if (strcmp(seq, cases[i].seq))
         fprintf(stderr, "image load case %u: got %s, expected %s\n", i, seq, cases[i].seq);
      test_check(!strcmp(seq, cases[i].seq), "image load cache bypass");
   }

   /* The bypass must not disturb any other field of the packet. */
   struct pco_volcanic_smp smp = {
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .dmn = 1U,
      .lodm = 1U,
      .chan = 3U,
      .sb_mode = 3U,
      .nncoords = true,
      .img_base = { PCO_VOLCANIC_BANK_SH, 0U },
      .smp_base = { PCO_VOLCANIC_BANK_SH, 8U },
      .coord = { PCO_VOLCANIC_BANK_TEMP, 4U },
      .dst = { PCO_VOLCANIC_BANK_TEMP, 8U },
      .lod = { PCO_VOLCANIC_BANK_SH, 4U },
   };
   uint32_t cached[4] = { 0 }, bypass[4] = { 0 };
   struct pco_volcanic_smp dec;
   test_check(pco_volcanic_encode_smp(&smp, cached) == 3U, "cached SMP encodes");
   smp.cache_bypass = true;
   test_check(pco_volcanic_encode_smp(&smp, bypass) == 3U, "bypass SMP encodes");
   test_check(cached[0] == bypass[0] && (cached[1] | BITFIELD_BIT(24)) == bypass[1] &&
              cached[1] != bypass[1] && cached[2] == bypass[2],
              "bypass SMP only sets W1[24]");
   test_check(pco_volcanic_decode_smp(cached, 3U, &dec, NULL) && !dec.cache_bypass,
              "cached SMP decodes");
   test_check(pco_volcanic_decode_smp(bypass, 3U, &dec, NULL) && dec.cache_bypass,
              "bypass SMP decodes");
}

/* groupMemoryBarrier() must flush coherent image stores for later loads, but only
 * where it is between the two. Each character of a program is one operation:
 * s/n/x = coherent store/other store/coherent atomic on an image, l = coherent
 * load, o/p = coherent store to another image which may not/may alias it, q/r =
 * coherent store/load of another element of an image array, a = buffer atomic, g = groupMemoryBarrier(), b = groupMemoryBarrier() and
 * barrier(), d = memoryBarrierImage(), { | } = if/else, [ ] = loop. Workgroup
 * barriers invalidate twice.
 */
static void test_volcanic_workgroup_image_barriers(pco_ctx *ctx)
{
   static const struct {
      const char *program, *seq;
   } cases[] = {
      { "sbl", "S3B232tS" },
      { "xbl", "AL3B232tS" },
      { "sgagl", "S3232A3232tS" },
      /* The storing and the loading invocations use different barriers. */
      { "a{sga|gl}", "AS3232A3232tS" },
      { "a{gl|sga}", "A3232tS3232AS" },
      /* The first barrier comes before every image access of this invocation. */
      { "aglsga", "A3232tS3232AS" },
      /* A barrier next to the accesses, but not between them. */
      { "lbs", "tBSS" },
      { "lgs", "tSS" },
      /* Only the last rendezvous before the load has to flush. */
      { "sbabl", "SBA3B232tS" },
      { "sbadabl", "SBA32A3B232tS" },
      /* ... unless a path to the load skips that rendezvous. */
      { "sba{b|a}l", "S3B232A3B232AtS" },
      /* Both sides can be reached through the back edge of a loop. */
      { "[sblb]", "S3B232tBAS" },
      { "[lbsb]", "tBS3B232AS" },
      { "[{s|a}b{a|l}]", "SA3B232AtAS" },
      { "s[bl]", "S3B232tAS" },
      /* Single-pass downsampler: every mip is followed by a barrier, but the
       * coherent one is stored after the last of them and loaded once.
       */
      { "nbnbnbsdadlnbnbnbn", "SBSBSBS32A32tSBSBSBSS" },
      { "obobobsdadlobobobo", "SBSBSBS32A32tSBSBSBSS" },
      { "qbqbqbqdadrqbqbqbq", "SBSBSBS32A32tSBSBSBSS" },
      /* Images that may be the same one. */
      { "pbl", "S3B232tS" },
      { "obl", "SBtS" },
      /* Without the coherent load or store there is nothing to order. */
      { "sbsb", "SBSBS" },
      { "nbl", "SBtS" },
      { "lbl", "tBtS" },
   };

   bool ok = true;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "workgroup_image_barrier");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

      enum { COHERENT, PLAIN, RESTRICTED, ALIASED, ARRAY, IMG_COUNT };
      nir_variable *imgs[IMG_COUNT];
      for (unsigned j = 0; j < IMG_COUNT; ++j) {
         const glsl_type *type =
            glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT);
         imgs[j] = nir_variable_create(b.shader, nir_var_image,
                                       j == ARRAY ? glsl_array_type(type, 2, 0) : type, "img");
         imgs[j]->data.image.format = PIPE_FORMAT_R32_UINT;
         imgs[j]->data.access = (j == PLAIN ? 0 : ACCESS_COHERENT) |
                                (j == RESTRICTED ? ACCESS_RESTRICT : 0);
      }

      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *coord = nir_vec4(&b, lid, zero, zero, zero);
      nir_def *flag_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x1000),
                                    nir_imm_int(&b, 1));
      nir_def *out_addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), 0x2000),
                                   nir_imm_int(&b, 1));
      nir_variable *sum = nir_local_variable_create(b.impl, glsl_uint_type(), "sum");
      nir_store_var(&b, sum, zero, 1);

      for (const char *op = cases[i].program; *op; ++op) {
         /* Create derefs where they are used, as in SPIR-V. */
         nir_deref_instr *deref = NULL;
         switch (*op) {
         case 's': case 'x': case 'l': deref = nir_build_deref_var(&b, imgs[COHERENT]); break;
         case 'n': deref = nir_build_deref_var(&b, imgs[PLAIN]); break;
         case 'o': deref = nir_build_deref_var(&b, imgs[RESTRICTED]); break;
         case 'p': deref = nir_build_deref_var(&b, imgs[ALIASED]); break;
         case 'q': case 'r':
            deref = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, imgs[ARRAY]), *op == 'r');
            break;
         }
         nir_def *img = deref ? &deref->def : NULL;
         nir_def *value = NULL;
         switch (*op) {
         case 's':
         case 'n':
         case 'o':
         case 'p':
         case 'q':
            nir_image_deref_store(&b, img, coord, zero, nir_vec4(&b, lid, lid, lid, lid),
                                  zero, .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .format = PIPE_FORMAT_R32_UINT,
                                  .src_type = nir_type_uint32);
            break;
         case 'x':
            nir_image_deref_atomic(&b, 32, img, coord, zero, lid,
                                   .image_dim = GLSL_SAMPLER_DIM_2D,
                                   .format = PIPE_FORMAT_R32_UINT,
                                   .atomic_op = nir_atomic_op_iadd);
            break;
         case 'l':
         case 'r':
            value = nir_channel(
               &b,
               nir_image_deref_load(&b, 4, 32, img, coord, zero, zero,
                                    .image_dim = GLSL_SAMPLER_DIM_2D,
                                    .format = PIPE_FORMAT_R32_UINT,
                                    .dest_type = nir_type_uint32),
               0);
            break;
         case 'g':
            nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                        nir_var_image | nir_var_mem_ssbo | nir_var_mem_global);
            break;
         case 'b':
            /* Two barriers, as in GLSL. */
            nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                        nir_var_image | nir_var_mem_ssbo | nir_var_mem_global);
            nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                        nir_var_mem_shared);
            break;
         case 'd':
            nir_barrier(&b, SCOPE_NONE, SCOPE_DEVICE, NIR_MEMORY_ACQ_REL, nir_var_image);
            break;
         case '{':
            nir_push_if(&b, nir_ult_imm(&b, nir_load_var(&b, sum), 100));
            break;
         case '|':
            nir_push_else(&b, NULL);
            break;
         case '}':
            nir_pop_if(&b, NULL);
            break;
         case '[':
            nir_push_loop(&b);
            break;
         case 'a':
         case ']':
            value = nir_deref_atomic(&b, 32, &build_global_uint_deref(&b, flag_addr)->def,
                                     lid, .atomic_op = nir_atomic_op_iadd);
            break;
         }
         if (value)
            nir_store_var(&b, sum, nir_iadd(&b, nir_load_var(&b, sum), value), 1);
         if (*op == ']') {
            nir_break_if(&b, nir_ieq_imm(&b, value, 0));
            nir_pop_loop(&b, NULL);
         }
      }
      nir_store_deref(&b, build_global_uint_deref(&b, out_addr), nir_load_var(&b, sum), 1);

      char seq[32];
      encode_barrier_sequence(ctx, b.shader, seq, sizeof(seq));
      if (strcmp(seq, cases[i].seq)) {
         fprintf(stderr, "workgroup image barrier %s: got %s, expected %s\n",
                 cases[i].program, seq, cases[i].seq);
         ok = false;
      }
   }
   test_check(ok, "workgroup image barrier sequences");
}

static void test_volcanic_csf4_global_shmem_slot_sr(pco_ctx *volcanic_ctx,
                                                    const struct pvr_device_runtime_info *rt_info)
{
   struct pvr_device_info csf4_info = { 0 };
   int init_ret = pvr_device_info_init(&csf4_info, PVR_BVNC_PACK(70, 3, 2448, 1042));
   test_check(init_ret == 0, "pvr_device_info_init(70.3.2448.1042) == 0");
   test_check(PVR_GET_FEATURE_VALUE(&csf4_info, cdm_control_stream_format, 0U) == 4U,
              "CSF4 cdm_control_stream_format == 4");

   pco_ctx *csf4_ctx = pco_ctx_create(&csf4_info, rt_info, NULL);
   test_check(csf4_ctx != NULL, "csf4_ctx != NULL");
   test_volcanic_cxtp_ap_lm_atomics(csf4_ctx, volcanic_ctx);
   test_volcanic_cxtp_ap_atomic_wf_tracking(csf4_ctx);
   test_volcanic_stale_const_shift(csf4_ctx);
   test_volcanic_smp_local_mem(csf4_ctx, volcanic_ctx);
   test_volcanic_device_barriers(csf4_ctx);
   test_volcanic_device_barriers(volcanic_ctx);
   test_volcanic_image_load_cache_bypass(csf4_ctx);
   test_volcanic_image_load_cache_bypass(volcanic_ctx);
   test_volcanic_workgroup_image_barriers(csf4_ctx);
   test_volcanic_workgroup_image_barriers(volcanic_ctx);
   test_volcanic_loop_components(csf4_ctx);
   test_volcanic_empty_tickets(csf4_ctx);
   test_volcanic_loop_reservation(csf4_ctx);
   test_volcanic_loop_pressure(csf4_ctx);
   test_volcanic_two_slot_reductions(csf4_ctx);
   test_volcanic_two_slot_tickets(csf4_ctx);

   void *mem_ctx = ralloc_context(NULL);

   const struct {
      pco_ctx *ctx;
      uint16_t expect_slot_sr;
      uint16_t forbid_slot_sr;
      bool is_csf4;
   } cases[] = {
      {
         .ctx = csf4_ctx,
         .expect_slot_sr = PCO_VOLCANIC_SR_SLOT_NUM,
         .forbid_slot_sr = PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM,
         .is_csf4 = true,
      },
      {
         .ctx = volcanic_ctx,
         .expect_slot_sr = PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM,
         .forbid_slot_sr = PCO_VOLCANIC_SR_SLOT_NUM,
         .is_csf4 = false,
      },
   };

   const struct {
      unsigned wg_size;
      bool with_barrier;
   } single_cases[] = {
      { 16U, false },
      { 16U, true },
      { 128U, true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned w = 0; w < ARRAY_SIZE(single_cases); ++w) {
         /* Single-slot global_shmem kernels (wg=16 with/without barrier and
          * wg=128 with barrier) must select SR[11] on CSF4 and SR[56] on CSF5+.
          */
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(cases[i].ctx),
                                                        "csf_global_shmem_single");
         b.shader->info.workgroup_size[0] = single_cases[w].wg_size;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = 64;

         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *off = nir_ishl_imm(&b, nir_u2u32(&b, nir_umod_imm(&b, lid, 16)), 2);
         nir_store_shared(&b, lid, off, .write_mask = 1, .align_mul = 4);
         if (single_cases[w].with_barrier) {
            nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                        .memory_scope = SCOPE_WORKGROUP,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_shared);
         }
         nir_def *val = nir_load_shared(&b, 1, 32, off, .align_mul = 4);
         nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, val, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
            .common.uses.barriers = false,
         };
         pco_shader *shader = compile_compute_end_to_end(cases[i].ctx, b.shader, &data, mem_ctx);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "single-slot CSF global_shmem encode OK");

         const uint32_t *words = pco_shader_binary_data(shader);
         unsigned ndw = pco_shader_binary_size(shader) / sizeof(uint32_t);
         test_check(volcanic_scan_sr_usage(words, ndw, cases[i].expect_slot_sr),
                    "expected slot SR used");
         test_check(!volcanic_scan_sr_usage(words, ndw, cases[i].forbid_slot_sr),
                    "forbidden slot SR absent");
         ralloc_free(b.shader);
      }

      /* Multi-slot (wg=256) global_shmem on CSF4 broadcasts Wave 0's SR[11]
       * via Common Store cs[4] across prologue/epilogue ISA_AP LMATOM_BARRIERs
       * (targeting cs[3]), while CSF5+ keeps SR[56] and CTRL.WGBARRIER.
       * Distinct per-lane offsets and per-WG output addressing keep every
       * invocation independent across workgroups.
       */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(cases[i].ctx),
                                                        "csf_global_shmem_256");
         b.shader->info.workgroup_size[0] = 256;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = 1024;

         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *off = nir_ishl_imm(&b, lid, 2);
         nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, lid, nir_imm_int(&b, 128)), 2);
         nir_def *wg_x = nir_channel(&b, nir_load_workgroup_id(&b), 0);
         nir_def *sentinel = nir_iadd(&b, nir_imul_imm(&b, wg_x, 256), lid);
         nir_store_shared(&b, sentinel, off, .write_mask = 1, .align_mul = 4);
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_def *val = nir_load_shared(&b, 1, 32, peer, .align_mul = 4);
         nir_def *out_off = nir_ishl_imm(&b, sentinel, 2);
         nir_def *gaddr = nir_vec2(&b, out_off, nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, val, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
            .common.uses.barriers = true,
         };
         pco_preprocess_nir(cases[i].ctx, b.shader, &data);
         pco_lower_nir(cases[i].ctx, b.shader, &data);

         if (cases[i].is_csf4) {
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                       "CSF4 multi-slot keeps load_slot_num_pco for Wave 0");
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_cluster_num_pco),
                       "CSF4 multi-slot uses load_cluster_num_pco");
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_store_coeff_pco),
                       "CSF4 multi-slot broadcasts slot via store_coeff_pco");
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_coeff_pco),
                       "CSF4 multi-slot reads slot via load_coeff_pco");
            test_check(shader_count_intrinsic(b.shader, nir_intrinsic_mutex_pco) >= 3U,
                       "CSF4 multi-slot emits prologue, user, and epilogue barriers");
            test_check(data.cs.multislot_slot_cs && data.common.uses.barriers,
                       "CSF4 multi-slot marks multislot_slot_cs and uses.barriers");
            test_check(BITSET_TEST(b.shader->info.system_values_read,
                                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX),
                       "CSF4 multi-slot records LOCAL_INVOCATION_INDEX");

            pco_postprocess_nir(cases[i].ctx, b.shader, &data);
            pco_data lowered = data;
            init_compute_pco_data(&data, b.shader);
            data.volcanic = lowered.volcanic;
            data.cs.workgroup_size[0] = 256;
            data.cs.workgroup_size[1] = 1;
            data.cs.workgroup_size[2] = 1;
            pco_shader *shader = pco_trans_nir(cases[i].ctx, b.shader, &data, mem_ctx);
            test_check(shader != NULL, "CSF4 multi-slot trans_nir");
            pco_process_ir(cases[i].ctx, shader);
            pco_encode_ir(cases[i].ctx, shader);
            test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                       "CSF4 multi-slot E2E encode OK");
            const uint32_t *words = pco_shader_binary_data(shader);
            unsigned ndw = pco_shader_binary_size(shader) / sizeof(uint32_t);
            test_check(!volcanic_scan_sr_usage(words, ndw, PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM),
                       "CSF4 multi-slot avoids SR[56]");
            test_check(volcanic_scan_sr_usage(words, ndw, PCO_VOLCANIC_SR_SLOT_NUM),
                       "CSF4 multi-slot reads SR[11] in Wave 0 prologue");

            unsigned ap_bar_count = 0U;
            unsigned wgb_count = 0U;
            for (unsigned off_w = 0U; off_w < ndw; ) {
               enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off_w]);
               unsigned len = pco_volcanic_packet_len(words + off_w, ndw - off_w);
               test_check(len != 0U && len <= ndw - off_w,
                          "CSF4 multi-slot packet len valid");
               if (fam == PCO_VOLCANIC_FAM_AP) {
                  struct pco_volcanic_ap ap;
                  test_check(pco_volcanic_decode_ap(words + off_w, len, &ap, NULL),
                             "CSF4 multi-slot ISA_AP decode OK");
                  if (ap.op == 3U && ap.barrier_mode == 2U &&
                      ap.lm_off == PCO_VOLCANIC_CSF4_BARRIER_CS_REG && ap.reinit)
                     ap_bar_count++;
               } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
                  struct pco_volcanic_ctrl cv;
                  test_check(pco_volcanic_decode_ctrl(words + off_w, len, &cv, NULL),
                             "CSF4 multi-slot CTRL decode OK");
                  if (cv.op == PCO_VOLCANIC_CTRL_WGBARRIER)
                     wgb_count++;
               }
               off_w += len;
            }
            test_check(ap_bar_count >= 3U && wgb_count == 0U,
                       "CSF4 multi-slot lowers barriers to ISA_AP cs[3] without WGBARRIER");
         } else {
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                       "CSF5 multi-slot keeps load_slot_num_pco");
         }
         ralloc_free(b.shader);
      }

      /* CSF4 multi-slot (wg=256) with NO WorkGroupID and an early return
       * must reserve coeffs >= 5, lower returns cleanly, and emit prologue +
       * epilogue ISA_AP barriers.
       */
      if (cases[i].is_csf4) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(cases[i].ctx),
                                                        "csf4_multislot_early_ret");
         b.shader->info.workgroup_size[0] = 256;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = 64;

         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
         {
            nir_jump(&b, nir_jump_return);
         }
         nir_pop_if(&b, NULL);
         nir_def *off = nir_ishl_imm(&b, nir_iand_imm(&b, lid, 15), 2);
         nir_store_shared(&b, lid, off, .write_mask = 1, .align_mul = 4);
         nir_def *val = nir_load_shared(&b, 1, 32, off, .align_mul = 4);
         nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, val, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
         };
         pco_preprocess_nir(cases[i].ctx, b.shader, &data);
         pco_lower_nir(cases[i].ctx, b.shader, &data);
         test_check(data.cs.multislot_slot_cs && data.common.uses.barriers,
                    "early-return CSF4 multi-slot marks multislot_slot_cs and barriers");
         test_check(shader_count_intrinsic(b.shader, nir_intrinsic_mutex_pco) >= 2U,
                    "early-return CSF4 multi-slot emits prologue and epilogue barriers");

         pco_postprocess_nir(cases[i].ctx, b.shader, &data);
         pco_data lowered = data;
         init_compute_pco_data(&data, b.shader);
         data.volcanic = lowered.volcanic;
         data.cs.workgroup_size[0] = 256;
         data.cs.workgroup_size[1] = 1;
         data.cs.workgroup_size[2] = 1;
         test_check(data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count == 0U,
                    "early-return CSF4 multi-slot has no WorkGroupID sysval");
         test_check(data.common.coeffs >= 5U,
                    "early-return CSF4 multi-slot reserves coeffs >= 5");

         nir_shader *bank_clone = nir_shader_clone(mem_ctx, b.shader);
         pco_data bank_data = data;

         pco_shader *shader = pco_trans_nir(cases[i].ctx, b.shader, &data, mem_ctx);
         test_check(shader != NULL, "early-return CSF4 multi-slot trans_nir");
         pco_process_ir(cases[i].ctx, shader);
         pco_encode_ir(cases[i].ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "early-return CSF4 multi-slot encode OK");

         const char *prev_bank = getenv("PVR_VOLCANIC_WGID_BANK");
         char *saved_bank = prev_bank ? strdup(prev_bank) : NULL;
         setenv("PVR_VOLCANIC_WGID_BANK", "dma_spill", 1);
         pco_shader *bank_shader =
            pco_trans_nir(cases[i].ctx, bank_clone, &bank_data, mem_ctx);
         test_check(bank_shader != NULL, "cs[4] dma_spill trans_nir");
         pco_process_ir(cases[i].ctx, bank_shader);
         pco_encode_ir(cases[i].ctx, bank_shader);
         if (saved_bank) {
            setenv("PVR_VOLCANIC_WGID_BANK", saved_bank, 1);
            free(saved_bank);
         } else {
            unsetenv("PVR_VOLCANIC_WGID_BANK");
         }
         test_check(pco_shader_encode_status(bank_shader) == PCO_ENCODE_STATUS_OK,
                    "cs[4] slot broadcast encodes cleanly under PVR_VOLCANIC_WGID_BANK=dma_spill");
         ralloc_free(b.shader);
      }
   }

   /* Aligned spill stride (shared_size=6 -> stride=16) and zero-init on CSF4
    * global_shmem shaders (single-slot wg=128 and multi-slot wg=256).
    */
   const unsigned csf4_wg_cases[] = { 128U, 256U };
   for (unsigned w = 0; w < ARRAY_SIZE(csf4_wg_cases); ++w) {
      const unsigned wg_size = csf4_wg_cases[w];

      /* 1. Non-dword-aligned shared_size (6B) with 32-bit atomic must use stride 16. */
      {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(csf4_ctx),
                                                        "csf4_global_shmem_stride6");
         b.shader->info.workgroup_size[0] = wg_size;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = 6U;

         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *prev = nir_shared_atomic(&b, 32, nir_imm_int(&b, 0),
                                           nir_imm_int(&b, 1),
                                           .base = 0,
                                           .atomic_op = nir_atomic_op_iadd);
         nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, prev, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
         };
         pco_preprocess_nir(csf4_ctx, b.shader, &data);
         pco_lower_nir(csf4_ctx, b.shader, &data);
         test_check(shader_has_alu_imm(b.shader, nir_op_imul, 16U) ||
                       shader_has_alu_imm(b.shader, nir_op_imad, 16U) ||
                       shader_has_alu_imm(b.shader, nir_op_ishl, 4U),
                    "global_shmem shared_size=6 uses 16-byte aligned stride");
         test_check(!shader_has_alu_imm(b.shader, nir_op_imul, 6U) &&
                       !shader_has_alu_imm(b.shader, nir_op_imad, 6U),
                    "global_shmem shared_size=6 avoids unaligned stride 6");

         pco_postprocess_nir(csf4_ctx, b.shader, &data);
         pco_data lowered = data;
         init_compute_pco_data(&data, b.shader);
         data.volcanic = lowered.volcanic;
         data.cs.workgroup_size[0] = wg_size;
         data.cs.workgroup_size[1] = 1;
         data.cs.workgroup_size[2] = 1;
         pco_shader *shader = pco_trans_nir(csf4_ctx, b.shader, &data, mem_ctx);
         test_check(shader != NULL, "stride6 trans_nir");
         pco_process_ir(csf4_ctx, shader);
         pco_encode_ir(csf4_ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "stride6 global_shmem encode OK");
         ralloc_free(b.shader);
      }

      /* 2. zero_initialize_shared_memory on global_shmem (6B single-pass and 4096B loop). */
      const unsigned z_sizes[] = { 6U, 4096U };
      for (unsigned z = 0; z < ARRAY_SIZE(z_sizes); ++z) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(csf4_ctx),
                                                        "csf4_global_shmem_zero_init");
         b.shader->info.workgroup_size[0] = wg_size;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         b.shader->info.shared_size = z_sizes[z];
         b.shader->info.zero_initialize_shared_memory = true;

         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *val = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, val, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
         };
         pco_preprocess_nir(csf4_ctx, b.shader, &data);
         pco_lower_nir(csf4_ctx, b.shader, &data);
         test_check(shader_has_zero_shmem_store_before_barrier(b.shader),
                    "global_shmem zero_init emits zero stores before barrier");
         if (wg_size > 128U) {
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_mutex_pco),
                       "multi-slot global_shmem zero_init emits mutex_pco barrier");
            test_check(data.common.uses.barriers,
                       "multi-slot global_shmem zero_init marks uses.barriers");
         }

         pco_postprocess_nir(csf4_ctx, b.shader, &data);
         pco_data lowered = data;
         init_compute_pco_data(&data, b.shader);
         data.volcanic = lowered.volcanic;
         data.cs.workgroup_size[0] = wg_size;
         data.cs.workgroup_size[1] = 1;
         data.cs.workgroup_size[2] = 1;
         pco_shader *shader = pco_trans_nir(csf4_ctx, b.shader, &data, mem_ctx);
         test_check(shader != NULL, "zero_init trans_nir");
         pco_process_ir(csf4_ctx, shader);
         pco_encode_ir(csf4_ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "zero_init global_shmem encode OK");
         ralloc_free(b.shader);
      }
   }

   /* Variable workgroup size with zero_initialize_shared_memory on global_shmem
    * must lower cleanly across both CSF4 and CSF5+ without asserting, and
    * pco_trans_nir must reject unsupported variable-workgroup compute shaders
    * cleanly (returning NULL) instead of aborting across LocalInvocationIndex
    * and LocalInvocationID inputs.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      for (unsigned use_local_id = 0U; use_local_id < 2U; ++use_local_id) {
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                        pco_ctx_nir_options(cases[i].ctx),
                                                        "var_wg_global_shmem_zero_init");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size_variable = true;
         b.shader->info.workgroup_size[0] = 0U;
         b.shader->info.workgroup_size[1] = 0U;
         b.shader->info.workgroup_size[2] = 0U;
         b.shader->info.shared_size = 64U;
         b.shader->info.zero_initialize_shared_memory = true;

         nir_def *lid = use_local_id
                           ? nir_channel(&b, nir_load_local_invocation_id(&b), 0)
                           : nir_load_local_invocation_index(&b);
         nir_def *val = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
         nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));
         nir_store_global_2x32(&b, val, gaddr, .write_mask = 1, .align_mul = 4);

         pco_data data = {
            .cs.global_shmem = true,
         };
         pco_preprocess_nir(cases[i].ctx, b.shader, &data);
         pco_lower_nir(cases[i].ctx, b.shader, &data);
         test_check(shader_has_zero_shmem_store_before_barrier(b.shader),
                    "var-wg global_shmem zero_init emits zero stores before barrier");
         test_check(shader_has_intrinsic(b.shader, nir_intrinsic_mutex_pco),
                    "var-wg global_shmem zero_init emits mutex_pco barrier");
         if (!cases[i].is_csf4) {
            test_check(shader_has_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco),
                       "CSF5+ var-wg global_shmem uses slot SR[56]");
         }

         pco_postprocess_nir(cases[i].ctx, b.shader, &data);
         pco_data lowered = data;
         init_compute_pco_data(&data, b.shader);
         data.volcanic = lowered.volcanic;
         pco_shader *shader = pco_trans_nir(cases[i].ctx, b.shader, &data, mem_ctx);
         test_check(shader == NULL,
                    "var-wg compute shader rejected cleanly by pco_trans_nir");
         ralloc_free(b.shader);
      }
   }

   /* Negative check: zero store and barrier in mutually exclusive if/else
    * branches must NOT satisfy shader_has_zero_shmem_store_before_barrier.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(csf4_ctx),
                                                     "zero_init_split_arms_neg");
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_load_shared_base_ptr(&b, 2, 32);
      nir_def *addr = nir_uadd64_32(&b,
                                    nir_channel(&b, base, 0),
                                    nir_channel(&b, base, 1),
                                    nir_ishl_imm(&b, lid, 2));
      nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
      {
         nir_store_global_2x32(&b, nir_imm_zero(&b, 1, 32), addr,
                               .write_mask = 1, .align_mul = 4);
      }
      nir_push_else(&b, NULL);
      {
         nir_barrier(&b, .execution_scope = SCOPE_NONE,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_global);
      }
      nir_pop_if(&b, NULL);
      test_check(!shader_has_zero_shmem_store_before_barrier(b.shader),
                 "split-branch store/barrier fails zero-init check");
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
   ralloc_free(csf4_ctx);
}

/* All instances of a task have to store the same spill slot next to each other:
 * the slots are 128 instances apart, and the instance number is only added after
 * scaling with the spill size.
 */
static void check_spill_layout(pco_shader *shader, const char *name)
{
   const pco_common_data *common = &shader->data.common;
   const unsigned offset_temp = shader->data.volcanic.reserved_temps + 5U;
   unsigned accesses = 0U, last_slot = 0U;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_MOVI32 || !pco_ref_is_temp(instr->dest[0]) ||
             pco_ref_get_temp(instr->dest[0]) != offset_temp)
            continue;
         const uint32_t slot = pco_ref_get_imm(instr->src[0]);
         test_check(slot % 128U == 0U, name);
         last_slot = MAX2(last_slot, slot / 128U);
         accesses++;
      }
   }
   test_check(accesses > 0U && last_slot + 1U == common->spilled_temps, name);

   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   bool scaled = false, instance_added = false;
   for (unsigned i = 0, len; i < count && !instance_added; i += len) {
      struct pco_volcanic_int alu;
      len = pco_volcanic_packet_len(words + i, count - i);
      test_check(len && i + len <= count, name);
      if (!pco_volcanic_decode_int(words + i, len, &alu, NULL))
         continue;
      const struct pco_volcanic_reg srcs[] = { alu.src0, alu.src1, alu.src2 };
      for (unsigned k = 0U; k < ARRAY_SIZE(srcs); k++) {
         scaled |= srcs[k].bank == PCO_VOLCANIC_BANK_SH &&
                   srcs[k].index == common->spill_info.start + 2U;
         if (srcs[k].bank == PCO_VOLCANIC_BANK_SR &&
             srcs[k].index == PCO_VOLCANIC_SR_INST_NUM) {
            test_check(scaled, name);
            instance_added = true;
         }
      }
   }
   test_check(instance_added, name);
}

/* Spill reloads use the cache, and that needs write-through spill stores. */
static void check_spill_cache_modes(pco_shader *shader, const char *name)
{
   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   const unsigned spill_base = shader->data.common.spill_info.start;
   unsigned loads = 0U, stores = 0U;

   for (unsigned i = 0, len; i < count; i += len) {
      struct pco_volcanic_dma dma;
      len = pco_volcanic_packet_len(words + i, count - i);
      test_check(len && i + len <= count, name);
      if (!pco_volcanic_decode_dma(words + i, len, &dma, NULL) ||
          dma.addr_base.bank != PCO_VOLCANIC_BANK_SH ||
          dma.addr_base.index != spill_base ||
          dma.addr_off.bank != PCO_VOLCANIC_BANK_TEMP)
         continue;

      if (dma.op == PCO_VOLCANIC_DMA_LD) {
         test_check(!dma.cache_bypass && !dma.cache_coherent, name);
         loads++;
      } else if (dma.op == PCO_VOLCANIC_DMA_ST) {
         test_check(dma.cache_bypass && dma.cache_coherent, name);
         stores++;
      }
   }
   test_check(loads > 0U && stores > 0U, name);
}

static void test_volcanic_register_spill(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_register_spill");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_vec2(&b,
                            nir_imm_int(&b, 0x10000),
                            nir_imm_int(&b, 0));
   enum { SPILL_LOADS = 250 };
   nir_def *vals[SPILL_LOADS];
   for (unsigned i = 0; i < SPILL_LOADS; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), i * 1024);
      nir_def *addr = nir_uadd64_32(&b,
                                    nir_channel(&b, base, 0),
                                    nir_channel(&b, base, 1),
                                    off);
      vals[i] = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
   }
   nir_def *sum = vals[SPILL_LOADS - 1];
   for (unsigned i = SPILL_LOADS - 1; i > 0; i--)
      sum = nir_iadd(&b, sum, vals[i - 1]);

   nir_def *out_addr = nir_uadd64_32(&b,
                                     nir_channel(&b, base, 0),
                                     nir_channel(&b, base, 1),
                                     nir_ishl_imm(&b, lid, 2));
   nir_store_global_2x32(&b, sum, out_addr, .write_mask = 1, .align_mul = 4);

   pco_data data = { 0 };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_data lowered = data;
   init_compute_pco_data(&data, b.shader);
   data.volcanic = lowered.volcanic;
   data.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
   data.common.shareds = MAX2(data.common.shareds, 20U);

   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
   test_check(shader != NULL, "register_spill trans_nir");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "register_spill encode OK");
   const pco_common_data *compiled = &pco_shader_data(shader)->common;
   test_check(compiled->spilled_temps > 0U, "register_spill spilled_temps > 0");
   test_check(compiled->temps <= 255U, "register_spill temps <= 255");

   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   bool spill_store = false;
   bool spill_load = false;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      test_check(len && i + len <= count, "register_spill valid packet length");
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
          dma.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
          dma.addr_base.index == 16U &&
          dma.addr_off.bank == PCO_VOLCANIC_BANK_TEMP) {
         if (dma.op == PCO_VOLCANIC_DMA_ST)
            spill_store = true;
         else if (dma.op == PCO_VOLCANIC_DMA_LD)
            spill_load = true;
      }
   }
   test_check(spill_store && spill_load,
              "register_spill uses folded SH+TEMP DMA store/load");
   check_spill_layout(shader, "register_spill slot layout");
   check_spill_cache_modes(shader, "register_spill cache modes");

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

/* Returns the most values which can stay live across a workgroup barrier without
 * spilling, and checks that the final number of temps stays within the limit.
 */
static unsigned max_unspilled_barrier_values(pco_ctx *ctx,
                                             unsigned wg_size,
                                             bool scratch_memory,
                                             unsigned max_temps)
{
   unsigned most = 0U;

   for (unsigned count = 4U; count <= 116U; count++) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_barrier_temps");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = wg_size;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *off = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 2);
      nir_def *lo = nir_imm_int(&b, 0x10000);
      nir_def *hi = nir_imm_int(&b, 0);
      nir_def *vals[116];
      for (unsigned i = 0U; i < count; i++) {
         nir_def *addr = nir_uadd64_32(&b, lo, hi, nir_iadd_imm(&b, off, i * 4096));
         vals[i] = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      }
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
      nir_def *sum = vals[count - 1U];
      for (unsigned i = count - 1U; i > 0U; i--)
         sum = nir_iadd(&b, sum, vals[i - 1U]);
      if (scratch_memory) {
         b.shader->scratch_size = 16;
         nir_store_scratch(&b, sum, nir_imm_int(&b, 0), .align_mul = 4);
         sum = nir_load_scratch(&b, 1, 32, nir_imm_int(&b, 0), .align_mul = 4);
      }
      nir_store_global_2x32(&b, sum, nir_uadd64_32(&b, lo, hi, off),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      data.cs.workgroup_size[0] = wg_size;
      data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
      data.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
      data.common.scratch = b.shader->scratch_size;
      data.common.scratch_info = (pco_range){ .start = 20U, .count = 3U };
      data.common.shareds = MAX2(data.common.shareds, 24U);

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "barrier_temps encode OK");
      const pco_common_data *compiled = &pco_shader_data(shader)->common;
      test_check(compiled->uses.barriers == (wg_size > 128U), "barrier_temps barrier");
      test_check(compiled->temps <= max_temps, "barrier_temps within the limit");
      const bool spilled = compiled->spilled_temps > 0U;
      ralloc_free(b.shader);
      if (spilled)
         break;
      most = count;
   }

   return most;
}

/* Workgroups with two slots may use 4 more temps on CSF5 if that avoids
 * spilling. The number of temps of all slots together must not grow past what
 * was possible before, as this can stop the workgroups from making progress.
 */
static void test_volcanic_barrier_temps(pco_ctx *csf5_ctx, pco_ctx *csf4_ctx)
{
   const unsigned csf5 = max_unspilled_barrier_values(csf5_ctx, 256U, false, 110U);
   const unsigned csf4 = max_unspilled_barrier_values(csf4_ctx, 256U, false, 106U);
   test_check(csf4 > 0U && csf5 == csf4 + 4U,
              "barrier_temps two slots keep 4 more values on CSF5 only");
   test_check(max_unspilled_barrier_values(csf5_ctx, 129U, false, 110U) == csf5,
              "barrier_temps partly filled second slot");

   /* The scratch address may need the encoder's larger block of temps, so the
    * limit stays the same.
    */
   test_check(max_unspilled_barrier_values(csf5_ctx, 256U, true, 114U) ==
                 max_unspilled_barrier_values(csf4_ctx, 256U, true, 114U),
              "barrier_temps scratch memory");

   /* 3, 4 and 8 slots. */
   static const unsigned sizes[] = { 384U, 512U, 1024U };
   for (unsigned i = 0U; i < ARRAY_SIZE(sizes); i++) {
      const unsigned max_temps = 224U / DIV_ROUND_UP(sizes[i], 128U);
      test_check(max_unspilled_barrier_values(csf5_ctx, sizes[i], false, max_temps) ==
                    max_unspilled_barrier_values(csf4_ctx, sizes[i], false, max_temps),
                 "barrier_temps more than two slots");
   }
}

static void test_volcanic_register_spill_multi_src_and_vec(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                     pco_ctx_nir_options(ctx),
                                     "volcanic_register_spill_multi_src");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_vec2(&b,
                            nir_imm_int(&b, 0x10000),
                            nir_imm_int(&b, 0));
   enum { SPILL_PAIRS = 260 };
   nir_def *vals[SPILL_PAIRS];
   for (unsigned i = 0; i < SPILL_PAIRS; i++) {
      nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), i * 1024);
      nir_def *addr = nir_uadd64_32(&b,
                                    nir_channel(&b, base, 0),
                                    nir_channel(&b, base, 1),
                                    off);
      vals[i] = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
   }

   /* Combine opposing pairs with fneg/fabs so spilled operands must keep
    * distinct source reload slots and source modifiers intact, plus pack into
    * a 2-channel global store exercising PCO_OP_VEC under spilling.
    */
   nir_def *acc0 = nir_fneg(&b, vals[0]);
   nir_def *acc1 = nir_fabs(&b, vals[1]);
   for (unsigned i = 2; i < SPILL_PAIRS; i += 2) {
      nir_def *a = nir_fneg(&b, vals[i]);
      nir_def *c = nir_fabs(&b, vals[i + 1]);
      acc0 = nir_fadd(&b, acc0, nir_fmul(&b, a, c));
      acc1 = nir_fadd(&b, acc1, nir_fsub(&b, a, c));
   }

   nir_def *packed = nir_vec2(&b, acc0, acc1);
   nir_def *out_addr = nir_uadd64_32(&b,
                                     nir_channel(&b, base, 0),
                                     nir_channel(&b, base, 1),
                                     nir_ishl_imm(&b, lid, 3));
   nir_store_global_2x32(&b, packed, out_addr, .write_mask = 0x3, .align_mul = 4);

   pco_data data = { 0 };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_data lowered = data;
   init_compute_pco_data(&data, b.shader);
   data.volcanic = lowered.volcanic;
   data.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
   data.common.shareds = MAX2(data.common.shareds, 20U);

   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
   test_check(shader != NULL, "register_spill_multi_src trans_nir");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "register_spill_multi_src encode OK");
   const pco_common_data *compiled = &pco_shader_data(shader)->common;
   test_check(compiled->spilled_temps > 0U,
              "register_spill_multi_src spilled_temps > 0");
   test_check(compiled->temps >= 10U && compiled->temps <= 255U,
              "register_spill_multi_src temps in [10, 255]");

   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   unsigned src_slot_mask = 0U;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      test_check(len && i + len <= count,
                 "register_spill_multi_src valid packet length");
      struct pco_volcanic_dma dma;
      if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
          dma.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
          dma.addr_base.index == 16U &&
          dma.op == PCO_VOLCANIC_DMA_LD &&
          dma.dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          dma.dst.index >= 6U && dma.dst.index < 10U) {
         src_slot_mask |= BITFIELD_BIT(dma.dst.index - 6U);
      }
   }
   test_check(src_slot_mask != 0U,
              "register_spill_multi_src reloads into r6..r9");
   check_spill_layout(shader, "register_spill_multi_src slot layout");
   check_spill_cache_modes(shader, "register_spill_multi_src cache modes");

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_register_spill_vec4_comp_phi_and_graceful_fail(pco_ctx *ctx)
{
   /* 1. Fragment shader with high vec4 + COMP + VEC + rpt>1 pressure (> 240 live channels). */
   {
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      void *mem_ctx = ralloc_context(NULL);
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                      pco_ctx_nir_options(ctx),
                                                      "volcanic_fs_vec4_comp_spill");
      fb.shader->info.internal = false;

      nir_def *base = nir_vec2(&fb, nir_imm_int(&fb, 0x60000), nir_imm_int(&fb, 0));
      nir_def *coord = nir_load_frag_coord(&fb);
      nir_def *px = nir_f2u32(&fb, nir_channel(&fb, coord, 0));

      enum { VEC4_LOADS = 80 };
      nir_def *vecs[VEC4_LOADS];
      for (unsigned i = 0; i < VEC4_LOADS; i++) {
         nir_def *off = nir_iadd_imm(&fb, nir_ishl_imm(&fb, px, 4), i * 1024);
         nir_def *addr = nir_uadd64_32(&fb, nir_channel(&fb, base, 0),
                                       nir_channel(&fb, base, 1), off);
         vecs[i] = nir_load_global_2x32(&fb, 4, 32, addr,
                                        .access = ACCESS_VOLATILE, .align_mul = 16);
      }

      nir_def *acc = nir_imm_vec4(&fb, 0.0f, 0.0f, 0.0f, 0.0f);
      for (unsigned i = 0; i < VEC4_LOADS; i++) {
         nir_def *c0 = nir_channel(&fb, vecs[i], 0);
         nir_def *c1 = nir_channel(&fb, vecs[i], 1);
         nir_def *c2 = nir_channel(&fb, vecs[i], 2);
         nir_def *c3 = nir_channel(&fb, vecs[i], 3);
         nir_def *swiz = nir_vec4(&fb, c3, c2, c1, c0);
         acc = nir_fadd(&fb, acc, swiz);
      }

      nir_def *packed_out = nir_pack_unorm_4x8(&fb, acc);
      nir_def *unpacked_out = nir_unpack_unorm_4x8(&fb, packed_out);
      nir_variable *out_c = nir_variable_create(fb.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fb, out_c, unpacked_out, 0xf);

      pco_data fdata = { 0 };
      fdata.fs.z_replicate = ~0u;
      fdata.fs.rasterization_samples = 1U;
      fdata.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.blend_opts.scalar_blend_const = true;
      fdata.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.blend_opts.rt[0].rgb = replace;
      fdata.fs.blend_opts.rt[0].alpha = replace;
      fdata.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, fb.shader, &fdata);
      nir_foreach_shader_in_variable (in_var, fb.shader) {
         if (in_var->data.location == VARYING_SLOT_POS)
            in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      }
      pco_lower_nir(ctx, fb.shader, &fdata);
      pco_postprocess_nir(ctx, fb.shader, &fdata);
      fdata.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      fdata.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      fdata.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
      fdata.common.shareds = MAX2(fdata.common.shareds, 20U);

      pco_shader *fsh = pco_trans_nir(ctx, fb.shader, &fdata, mem_ctx);
      test_check(fsh != NULL, "fs_vec4_comp_spill trans_nir");
      pco_process_ir(ctx, fsh);
      pco_encode_ir(ctx, fsh);
      test_check(pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK,
                 "fs_vec4_comp_spill encode OK");
      const pco_common_data *compiled = &pco_shader_data(fsh)->common;
      test_check(compiled->spilled_temps > 0U && compiled->temps <= 255U,
                 "fs_vec4_comp_spill spilled_temps > 0 and temps <= 255");
      check_spill_layout(fsh, "fs_vec4_comp_spill slot layout");
      check_spill_cache_modes(fsh, "fs_vec4_comp_spill cache modes");

      const uint32_t *words = pco_shader_binary_data(fsh);
      const unsigned count = pco_shader_binary_size(fsh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      ralloc_free(fb.shader);
      ralloc_free(mem_ctx);
   }

   /* 2. Compute shader with 265 live phi/vreg variables across if/else & loop. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_phi_vreg_spill");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x70000), nir_imm_int(&b, 0));
      nir_def *in_addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                       nir_channel(&b, base, 1),
                                       nir_ishl_imm(&b, lid, 2));
      nir_def *cond_val = nir_load_global_2x32(&b, 1, 32, in_addr, .align_mul = 4);

      enum { N_PHI = 265 };
      nir_variable *vars[N_PHI];
      for (unsigned i = 0; i < N_PHI; i++) {
         vars[i] = nir_local_variable_create(b.impl, glsl_uint_type(), "phi_v");
         nir_store_var(&b, vars[i], nir_iadd_imm(&b, cond_val, i), 1);
      }

      nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, cond_val, 1U), 0U));
      for (unsigned i = 0; i < N_PHI; i++) {
         nir_def *v = nir_load_var(&b, vars[i]);
         nir_store_var(&b, vars[i], nir_iadd_imm(&b, v, (int)(i + 3U)), 1);
      }
      nir_push_else(&b, NULL);
      for (unsigned i = 0; i < N_PHI; i++) {
         nir_def *v = nir_load_var(&b, vars[i]);
         nir_store_var(&b, vars[i], nir_ixor(&b, v, nir_imm_int(&b, 0x55U + i)), 1);
      }
      nir_pop_if(&b, NULL);

      nir_def *sum = nir_imm_int(&b, 0);
      for (unsigned i = 0; i < N_PHI; i++)
         sum = nir_iadd(&b, sum, nir_load_var(&b, vars[i]));
      nir_store_global_2x32(&b, sum, in_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      data.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
      data.common.shareds = MAX2(data.common.shareds, 20U);

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "phi_vreg_spill trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "phi_vreg_spill encode OK");
      const pco_common_data *compiled = &pco_shader_data(sh)->common;
      test_check(compiled->spilled_temps > 0U && compiled->temps <= 255U,
                 "phi_vreg_spill spilled_temps > 0 and temps <= 255");
      check_spill_layout(sh, "phi_vreg_spill slot layout");
      check_spill_cache_modes(sh, "phi_vreg_spill cache modes");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 3. Pure vec4/vec8 multi-channel + >4-src PCO_OP_VEC spilling pressure. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_pure_vec4_vec8_spill");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x80000), nir_imm_int(&b, 0));

      enum { VEC4_COUNT = 72 };
      nir_def *v4[VEC4_COUNT];
      for (unsigned i = 0; i < VEC4_COUNT; i++) {
         nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 4), i * 1024);
         nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                       nir_channel(&b, base, 1), off);
         v4[i] = nir_load_global_2x32(&b, 4, 32, addr, .align_mul = 16);
      }

      /* Store all vec4s back out in reverse order so whole vec4s stay live. */
      for (unsigned i = 0; i < VEC4_COUNT; i++) {
         nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 4), (VEC4_COUNT + i) * 1024);
         nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                       nir_channel(&b, base, 1), off);
         nir_store_global_2x32(&b, v4[VEC4_COUNT - 1 - i], addr, .write_mask = 0xf, .align_mul = 16);
      }

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      data.common.spill_info = (pco_range){ .start = 16U, .count = 3U };
      data.common.shareds = MAX2(data.common.shareds, 20U);

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "pure_vec4_spill trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "pure_vec4_spill encode OK");
      const pco_common_data *compiled = &pco_shader_data(sh)->common;
      test_check(compiled->spilled_temps > 0U && compiled->temps <= 255U,
                 "pure_vec4_spill spilled_temps > 0 and temps <= 255");
      check_spill_layout(sh, "pure_vec4_spill slot layout");
      check_spill_cache_modes(sh, "pure_vec4_spill cache modes");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 4. Unspillable shader (no spill_info) must fail cleanly without abort(). */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_unspillable_graceful");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x90000), nir_imm_int(&b, 0));
      enum { OVERFLOW_LOADS = 260 };
      nir_def *vals[OVERFLOW_LOADS];
      for (unsigned i = 0; i < OVERFLOW_LOADS; i++) {
         nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 2), i * 1024);
         nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                       nir_channel(&b, base, 1), off);
         vals[i] = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      }
      nir_def *sum = vals[0];
      for (unsigned i = 1; i < OVERFLOW_LOADS; i++)
         sum = nir_iadd(&b, sum, vals[i]);
      nir_store_global_2x32(&b, sum,
                            nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                          nir_channel(&b, base, 1), lid),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      /* Deliberately leave data.common.spill_info empty (count == 0). */

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "unspillable_graceful trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA,
                 "unspillable_graceful fails cleanly without abort()");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_volcanic_isp_feedback_and_large_shareds(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   /* 1. ISA_EMI ISP feedback ATST (op=4) and DEPTH (op=6) round-trip. */
   const enum pco_volcanic_emi_op fb_ops[2] = {
      PCO_VOLCANIC_EMI_ISP_FEEDBACK_ATST,
      PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH,
   };
   for (unsigned oi = 0U; oi < 2U; oi++) {
      for (uint8_t flag = 0U; flag < 2U; flag++) {
         struct pco_volcanic_emi in = {
            .op = fb_ops[oi],
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 0U,
            .isp_flag = flag,
            .src0 = pco_vreg_none(),
            .src1 = fb_ops[oi] == PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH
                       ? pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3U)
                       : pco_vreg_none(),
            .dst = pco_vreg_none(),
         };
         uint32_t enc[4] = { 0 };
         unsigned elen = pco_volcanic_encode_emi(&in, enc);
         test_check(elen > 0U && elen <= 4U, "isp_fb encode len");
         struct pco_volcanic_emi dec = { 0 };
         unsigned dlen = 0U;
         test_check(pco_volcanic_decode_emi(enc, elen, &dec, &dlen) &&
                       dlen == elen,
                    "isp_fb decode ok");
         test_check(dec.op == in.op && dec.isp_flag == in.isp_flag,
                    "isp_fb op and flag roundtrip");
         if (fb_ops[oi] == PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH) {
            test_check(dec.src1.bank == PCO_VOLCANIC_BANK_TEMP &&
                          dec.src1.index == 3U,
                       "isp_fb depth src1 roundtrip");
         }
      }
   }

   /* 2. End-to-end FS with gl_FragDepth + discard + load_sample_id (1x MSAA)
    *    encodes CTRL.OLCHK (imm=3) and ISA_EMI ISP feedback cleanly.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_isp_fb_depth_discard_fs");
      b.shader->info.internal = false;
      nir_variable *in_v = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "v");
      in_v->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_variable *out_z = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_float_type(), "depth");
      out_z->data.location = FRAG_RESULT_DEPTH;

      nir_def *v = nir_load_var(&b, in_v);
      nir_def *sid = nir_u2f32(&b, nir_load_sample_id(&b));
      nir_demote_if(&b, nir_flt_imm(&b, nir_channel(&b, v, 3), 0.5f));
      nir_store_var(&b, out_z, nir_fadd(&b, nir_channel(&b, v, 2), sid), 0x1);
      nir_store_var(&b, out_c, v, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      test_check(!data.fs.uses.no_isp_feedback,
                 "depth+discard requires ISP feedback");

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 12U };
      data.common.coeffs = 12U;
      data.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      data.common.shareds = 1U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "depth+discard trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(shader) > 0U,
                 "depth+discard encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      unsigned olchk_count = 0U;
      uint32_t olchk_imm = 0U;
      bool saw_depth_emi = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "depth+discard valid packet len");
         struct pco_volcanic_ctrl ctrl;
         if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
             ctrl.op == PCO_VOLCANIC_CTRL_OLCHK) {
            olchk_count++;
            olchk_imm = ctrl.imm;
         }
         struct pco_volcanic_emi emi;
         if (pco_volcanic_decode_emi(words + i, len, &emi, NULL) &&
             emi.op == PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH) {
            saw_depth_emi = true;
            test_check(emi.sf == PCO_VOLCANIC_SF_1 && emi.fence_set == 1U,
                       "depth feedback waits on its own fence");
         }
      }
      test_check(olchk_count == 1U && olchk_imm == 3U,
                 "depth+discard emits single CTRL.OLCHK imm=3");
      test_check(saw_depth_emi, "depth+discard emits ISA_EMI DEPTHF");
      ralloc_free(b.shader);
   }

   /* 3. High shared register (> 255, e.g. sh340) + constant color store to POUT
    *    must legalize directly without Rogue index-register lowering.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_large_shared_pout_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_def *sh = nir_load_fs_meta_pco(&b);
      nir_def *f = nir_u2f32(&b, sh);
      nir_store_var(&b, out_c,
                    nir_vec4(&b, f, nir_imm_float(&b, 0.5f),
                             nir_imm_float(&b, 0.25f), nir_imm_float(&b, 1.0f)),
                    0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.meta = (pco_range){ .start = 340U, .count = 1U };
      data.common.shareds = 341U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "large_shared_pout trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(shader) > 0U,
                 "large_shared_pout encode OK for sh340");
      ralloc_free(b.shader);
   }

   /* 4. Constant-only FS color write (MOVI32 -> POUT staging) encodes cleanly. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_const_pout_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out_c,
                    nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "const_pout trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(shader) > 0U,
                 "const_pout encode OK");
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

struct volcanic_gfx_stats {
   unsigned instrs;
   unsigned dwords;
   unsigned temps;
   unsigned wf_drain_nops;
   unsigned d0_drain_nops;
   unsigned fw_waits;
   unsigned fop_ops;
   unsigned fop_sat_ops;
   unsigned fop_fadd_sat_ops;
   unsigned int_ops;
   unsigned mov_ops;
   unsigned dma_ld_ops;
   unsigned smp_ops;
   unsigned itr_ops;
   unsigned psb_rd_ops;
   unsigned psb_wr_ops;
   unsigned uvsw_write_ops;
   unsigned uvsw_endtask_ops;
   unsigned isp_fb_ops;
   unsigned olchk_ops;
   uint32_t olchk_imm;
   bool saw_end;
   bool saw_wop;
   bool saw_pck_u8888;
   bool saw_unpck_u8888;
   bool saw_smp_pplod_bias;
};

static void validate_and_measure_volcanic_gfx(pco_shader *shader,
                                              struct volcanic_gfx_stats *st,
                                              const char *label)
{
   memset(st, 0, sizeof(*st));
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK, label);
   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   test_check(count > 0U, label);

   st->dwords = count;
   st->temps = pco_shader_data(shader)->common.temps;

   for (unsigned pos = 0U; pos < count;) {
      enum pco_volcanic_family fam;
      uint32_t uw[4];
      unsigned len = 0U;
      test_check(pco_volcanic_unpack_words(words + pos, count - pos, &fam, uw, &len),
                 label);
      test_check(len > 0U && pos + len <= count, label);
      st->instrs++;

      switch (fam) {
      case PCO_VOLCANIC_FAM_FOP: {
         struct pco_volcanic_fop f;
         test_check(pco_volcanic_decode_fop(words + pos, count - pos, &f, NULL), label);
         st->fop_ops++;
         if (f.fence_wait)
            st->fw_waits++;
         if (f.sat) {
            st->fop_sat_ops++;
            if (f.op == PCO_VOLCANIC_FOP_FADD)
               st->fop_fadd_sat_ops++;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_INT: {
         struct pco_volcanic_int i;
         test_check(pco_volcanic_decode_int(words + pos, count - pos, &i, NULL), label);
         st->int_ops++;
         if (i.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_BIT_LUT16: {
         struct pco_volcanic_bit b;
         test_check(pco_volcanic_decode_bit(words + pos, count - pos, &b, NULL), label);
         if (b.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_MOV: {
         struct pco_volcanic_mov m;
         test_check(pco_volcanic_decode_mov(words + pos, count - pos, &m, NULL), label);
         if (m.sf == 1U || m.sf == 2U)
            test_check(((m.fence_wait >> (m.sf - 1U)) & 1U) == 0U,
                       "MOV desched fence self-wait check");
         st->mov_ops++;
         if (m.fence_wait)
            st->fw_waits++;
         if (m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
             m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM && m.idx_mod.index == 4U) {
            if (m.idx_addr.index == 59U)
               st->saw_pck_u8888 = true;
            if (m.idx_addr.index == 95U)
               st->saw_unpck_u8888 = true;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_ITR: {
         struct pco_volcanic_itr it;
         test_check(pco_volcanic_decode_itr(words + pos, count - pos, &it, NULL), label);
         st->itr_ops++;
         if (it.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_DMA: {
         struct pco_volcanic_dma d;
         test_check(pco_volcanic_decode_dma(words + pos, count - pos, &d, NULL), label);
         if (d.sf == 1U || d.sf == 2U)
            test_check(((d.fence_wait >> (d.sf - 1U)) & 1U) == 0U,
                       "DMA desched fence self-wait check");
         if (d.op == PCO_VOLCANIC_DMA_LD)
            st->dma_ld_ops++;
         if (d.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_SMP: {
         struct pco_volcanic_smp s;
         test_check(pco_volcanic_decode_smp(words + pos, count - pos, &s, NULL), label);
         test_check(s.sf == PCO_VOLCANIC_SF_1 && (s.fence_wait & 1U) == 0U,
                    "SMP desched fence self-wait check");
         st->smp_ops++;
         if (s.fence_wait)
            st->fw_waits++;
         if (s.pplod && s.lodm == 0U)
            st->saw_smp_pplod_bias = true;
         break;
      }
      case PCO_VOLCANIC_FAM_PSB_RD: {
         struct pco_volcanic_psb_rd p;
         test_check(pco_volcanic_decode_psb_rd(words + pos, count - pos, &p, NULL), label);
         if (p.sf == PCO_VOLCANIC_SF_1)
            test_check((p.fence_wait & 1U) == 0U,
                       "PSB_RD desched fence self-wait check");
         st->psb_rd_ops++;
         if (p.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_PSB_WR: {
         struct pco_volcanic_psb_wr p;
         test_check(pco_volcanic_decode_psb_wr(words + pos, count - pos, &p, NULL), label);
         st->psb_wr_ops++;
         if (p.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_EMI: {
         struct pco_volcanic_emi e;
         test_check(pco_volcanic_decode_emi(words + pos, count - pos, &e, NULL), label);
         if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE) {
            test_check(e.sf == PCO_VOLCANIC_SF_1 && (e.fence_wait & 1U) == 0U,
                       "UVSW_WRITE desched fence self-wait check");
            st->uvsw_write_ops++;
         } else if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK) {
            test_check(len == 1U && e.sf == PCO_VOLCANIC_SF_1 &&
                          e.fence_set == 1U && e.fence_wait == 1U,
                       "UVSW_WRITE_EMIT_ENDTASK compact encoding");
            st->uvsw_endtask_ops++;
         } else if ((unsigned)e.op < (unsigned)PCO_VOLCANIC_EMI_ISP_READ_DEPTH) {
            test_check(e.sf == PCO_VOLCANIC_SF_1 && (e.fence_wait & 1U) == 0U,
                       "ISP feedback desched fence self-wait check");
            st->isp_fb_ops++;
         }
         if (e.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_CTRL: {
         struct pco_volcanic_ctrl c;
         test_check(pco_volcanic_decode_ctrl(words + pos, count - pos, &c, NULL), label);
         if (c.fence_wait)
            st->fw_waits++;
         if (c.op == PCO_VOLCANIC_CTRL_NOP) {
            if (c.fence_wait)
               st->wf_drain_nops++;
            if (c.fence_set)
               st->d0_drain_nops++;
         } else if (c.op == PCO_VOLCANIC_CTRL_OLCHK) {
            st->olchk_ops++;
            st->olchk_imm = c.imm;
         } else if (c.op == PCO_VOLCANIC_CTRL_END) {
            st->saw_end = true;
         } else if (c.op == PCO_VOLCANIC_CTRL_WOP) {
            st->saw_wop = true;
         }
         break;
      }
      case PCO_VOLCANIC_FAM_COND: {
         struct pco_volcanic_cond c;
         test_check(pco_volcanic_decode_cond(words + pos, count - pos, &c, NULL), label);
         if (c.fence_wait)
            st->fw_waits++;
         break;
      }
      case PCO_VOLCANIC_FAM_AF32: {
         struct pco_volcanic_af32 a;
         test_check(pco_volcanic_decode_af32(words + pos, count - pos, &a, NULL), label);
         test_check(a.sf == PCO_VOLCANIC_SF_1 && (a.fence_wait & 1U) == 0U,
                    "AF32 desched fence self-wait check");
         if (a.fence_wait)
            st->fw_waits++;
         break;
      }
      default:
         break;
      }
      pos += len;
   }
   test_check(st->saw_end, label);
}

static nir_def *build_volcanic_perf_tex2d(nir_builder *b, unsigned set,
                                          unsigned binding, nir_def *uv,
                                          nir_def *bias)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, bias ? 2 : 1);
   tex->op = bias ? nir_texop_txb : nir_texop_tex;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->texture_index = pco_pack_desc(set, binding);
   tex->sampler_index = pco_pack_desc(set, binding);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   if (bias)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_bias, bias);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static void test_volcanic_graphics_codegen_perf(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };
   const char *saved_mode = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved_copy = saved_mode ? strdup(saved_mode) : NULL;
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);

   /* Exercise both graphics stages through descriptor lowering. The robust
    * fallback must check each channel when only part of a vector fits.
    */
   const pco_gfx_ubo_sh ubo = {
      .count = 1,
      .spans = { { .sh_start = 16, .ubo_dword_offset = 4, .dword_count = 4 } },
   };
   const pco_ubo_sh_span *span = &ubo.spans[0];
   assert(pvr_volcanic_ubo_dma_dwords(span, 0, 32) == 0);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1002, 32) == 0);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1000, 16) == 0);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1000, 19) == 0);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1000, 31) == 3);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1000, 32) == 4);
   assert(pvr_volcanic_ubo_dma_dwords(span, 0x1000, UINT32_MAX) == 4);
   for (unsigned i = 0; i < 6; i++) {
      const bool fs = i & 1;
      const bool robust = i >= 2;
      const bool promote = i < 4;
      nir_builder b = nir_builder_init_simple_shader(
         fs ? MESA_SHADER_FRAGMENT : MESA_SHADER_VERTEX,
         pco_ctx_nir_options(ctx), "volcanic_gfx_ubo_%u", i);
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out");
      out->data.location = fs ? FRAG_RESULT_DATA0 : VARYING_SLOT_POS;
      nir_def *idx = nir_vulkan_resource_index(
         &b, 2, 32, nir_imm_int(&b, 0), .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 3, 32, idx, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      /* A block member and an array index contribute separate offsets. */
      const glsl_struct_field field = {
         .type = glsl_array_type(glsl_vec4_type(), 2, 16), .name = "values", .offset = 0,
      };
      nir_deref_instr *base = nir_build_deref_cast_with_alignment(
         &b, desc, nir_var_mem_ubo, glsl_struct_type(&field, 1, "Block", false), 0, 4, 0);
      nir_deref_instr *elem = nir_build_deref_array_imm(&b, nir_build_deref_struct(&b, base, 0), 1);
      nir_store_var(&b, out, nir_load_deref(&b, elem), 0xf);

      pco_binding_data binding = {
         .range = { .count = 4, .stride = 4 }, .ubo_sh_eligible = true,
      };
      pco_data data = { .common.robust_buffer_access = robust };
      data.common.desc_sets[0] = (pco_descriptor_set_data){
         .binding_count = 1, .bindings = &binding, .used = true,
         .range = { .count = 4 },
      };
      if (fs) {
         data.fs.rasterization_samples = 1;
         data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.blend_opts.rt[0] = (nir_lower_blend_rt){
            .format = PIPE_FORMAT_R8G8B8A8_UNORM, .rgb = replace, .alpha = replace,
            .colormask = 0xf,
         };
      }
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      if (fs) {
         data.fs.outputs[FRAG_RESULT_DATA0].count = 1;
         data.fs.meta = (pco_range){ .start = 4, .count = 1 };
      } else {
         data.vs.varyings[VARYING_SLOT_POS].count = 4;
         data.vs.vtxouts = 4;
      }
      data.common.shareds = 20;
      data.volcanic.gfx_ubo_sh = promote ? &ubo : NULL;
      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(shader);
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "gfx static UBO");
      assert(st.dma_ld_ops == (promote ? 0 : 4));
      ralloc_free(b.shader);
   }

   /* Shader A: Full-screen textured blit FS (tex2D + PCK U8888 + PSB_WR). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_perf_blit_fs");
      b.shader->info.internal = false;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, in_uv);
      nir_def *col = build_volcanic_perf_tex2d(&b, 0, 0, uv, NULL);
      nir_store_var(&b, out_c, col, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = true;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data bind0 = { .is_img_smp = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.common.coeffs = 9U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "perf_blit_fs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_blit_fs");
      test_check(st.itr_ops == 1U && st.smp_ops == 1U && st.saw_pck_u8888 &&
                    st.psb_wr_ops == 1U && st.olchk_ops == 1U && st.fop_ops == 0U,
                 "perf_blit_fs exact op mix (zero coord-padding FMOVs)");
      test_check(st.instrs <= 7U && st.dwords <= 12U && st.temps <= 5U &&
                    st.wf_drain_nops == 0U && st.fw_waits <= 2U,
                 "perf_blit_fs codegen budget");

      /* Verify legacy wait-fence fallback mode still compiles cleanly too. */
      assert(setenv("PVR_VOLCANIC_WF_MODE", "legacy", 1) == 0);
      pco_shader *legacy_shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(legacy_shader != NULL, "perf_blit_fs legacy trans_nir");
      pco_process_ir(ctx, legacy_shader);
      pco_encode_ir(ctx, legacy_shader);
      struct volcanic_gfx_stats legacy_st;
      validate_and_measure_volcanic_gfx(legacy_shader, &legacy_st, "perf_blit_fs_legacy");
      test_check(legacy_st.fop_ops == 0U && legacy_st.temps <= 5U,
                 "perf_blit_fs legacy keeps shrunk coord vec");
      assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
      ralloc_free(b.shader);
   }

   /* Shader B: Alpha-blended textured UI FS (tex2D + PSB_RD + UNPCK + blend + PCK + PSB_WR). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_perf_blend_fs");
      b.shader->info.internal = false;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *in_tint = nir_variable_create(b.shader, nir_var_shader_in,
                                                  glsl_vec4_type(), "tint");
      in_tint->data.location = VARYING_SLOT_VAR1;
      in_tint->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, in_uv);
      nir_def *tint = nir_load_var(&b, in_tint);
      nir_def *tex = build_volcanic_perf_tex2d(&b, 0, 0, uv, NULL);
      nir_store_var(&b, out_c, nir_fmul(&b, tex, tint), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = true;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].colormask = 0xfU;
      data.fs.blend_opts.rt[0].rgb.func = PIPE_BLEND_ADD;
      data.fs.blend_opts.rt[0].rgb.src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      data.fs.blend_opts.rt[0].rgb.dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
      data.fs.blend_opts.rt[0].alpha.func = PIPE_BLEND_ADD;
      data.fs.blend_opts.rt[0].alpha.src_factor = PIPE_BLENDFACTOR_ONE;
      data.fs.blend_opts.rt[0].alpha.dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;

      pco_binding_data bind0 = { .is_img_smp = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.fs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 9U, .count = 12U };
      data.common.coeffs = 21U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "perf_blend_fs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_blend_fs");
      test_check(st.smp_ops == 1U && st.psb_rd_ops == 1U && st.psb_wr_ops == 1U &&
                    st.saw_unpck_u8888 && st.saw_pck_u8888 &&
                    st.fop_sat_ops == 4U && st.fop_fadd_sat_ops == 0U &&
                    st.int_ops == 0U,
                 "perf_blend_fs direct PSB_RD and fused FMUL.sat");
      test_check(st.instrs <= 23U && st.dwords <= 46U && st.temps <= 15U &&
                    st.wf_drain_nops == 0U && st.fw_waits <= 9U,
                 "perf_blend_fs codegen budget");
      ralloc_free(b.shader);
   }

   /* Shader C: 3D UBO + dual-texture + combine + discard FS. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_perf_3d_ubo_fs");
      b.shader->info.internal = false;
      nir_variable *in_uv0 = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec2_type(), "uv0");
      in_uv0->data.location = VARYING_SLOT_VAR0;
      in_uv0->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *in_uv1 = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec2_type(), "uv1");
      in_uv1->data.location = VARYING_SLOT_VAR1;
      in_uv1->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *in_col = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec4_type(), "vcol");
      in_col->data.location = VARYING_SLOT_VAR2;
      in_col->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv0 = nir_load_var(&b, in_uv0);
      nir_def *uv1 = nir_load_var(&b, in_uv1);
      nir_def *vcol = nir_load_var(&b, in_col);
      nir_def *ubo_idx = nir_vec2(&b, nir_imm_int(&b, pco_pack_desc(0, 0)),
                                  nir_imm_int(&b, 0));
      nir_def *ubo_add = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 0),
                                      .align_mul = 16, .range = 64);
      nir_def *ubo_mul = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 16),
                                      .align_mul = 16, .range = 64);
      nir_def *fog_col = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 32),
                                      .align_mul = 16, .range = 64);
      nir_def *params = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 48),
                                     .align_mul = 16, .range = 64);

      nir_def *t0 = build_volcanic_perf_tex2d(&b, 0, 1, uv0, NULL);
      nir_def *t1 = build_volcanic_perf_tex2d(&b, 0, 2, uv1, NULL);

      nir_def *comb = nir_ffma(&b, nir_fmul(&b, nir_fmul(&b, t0, t1), vcol),
                               ubo_mul, ubo_add);
      nir_def *fog_f = nir_replicate(&b, nir_channel(&b, params, 1), 4);
      nir_def *final_col = nir_flrp(&b, comb, fog_col, fog_f);
      nir_demote_if(&b, nir_flt(&b, nir_channel(&b, final_col, 3),
                                nir_channel(&b, params, 0)));
      nir_store_var(&b, out_c, final_col, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data binds[3] = {
         [0] = { .buffer_offset_is_zero = true, .used = true },
         [1] = { .is_img_smp = true, .used = true },
         [2] = { .is_img_smp = true, .used = true },
      };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 3;
      data.common.desc_sets[0].bindings = binds;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.fs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 9U, .count = 6U };
      data.fs.varyings[VARYING_SLOT_VAR2] = (pco_range){ .start = 15U, .count = 12U };
      data.common.coeffs = 27U;
      data.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      data.common.desc_sets[0].range = (pco_range){ .start = 4U, .count = 20U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 4U, .count = 4U, .stride = 4U };
      data.common.desc_sets[0].bindings[1].range =
         (pco_range){ .start = 8U, .count = 8U, .stride = 8U };
      data.common.desc_sets[0].bindings[2].range =
         (pco_range){ .start = 16U, .count = 8U, .stride = 8U };
      data.common.shareds = 24U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "perf_3d_ubo_fs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_3d_ubo_fs");
      test_check(st.smp_ops == 2U && st.dma_ld_ops == 3U && st.isp_fb_ops == 1U &&
                    st.olchk_ops == 1U && st.olchk_imm == 3U &&
                    st.saw_pck_u8888 && st.psb_wr_ops == 1U,
                 "perf_3d_ubo_fs exact op mix");
      test_check(st.instrs <= 65U && st.dwords <= 138U && st.temps <= 16U &&
                    st.wf_drain_nops == 0U && st.fw_waits <= 38U,
                 "perf_3d_ubo_fs codegen budget");
      ralloc_free(b.shader);
   }

   /* Shader D: 3D MVP + lighting Vertex Shader (UBO matrix + DOUTW / UVSW). */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_perf_mvp_vs");
      b.shader->info.internal = false;
      nir_variable *in_pos = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec_type(3), "pos");
      in_pos->data.location = VERT_ATTRIB_GENERIC0;
      nir_variable *in_nrm = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec_type(3), "nrm");
      in_nrm->data.location = VERT_ATTRIB_GENERIC1;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VERT_ATTRIB_GENERIC2;
      nir_variable *in_col = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec4_type(), "col");
      in_col->data.location = VERT_ATTRIB_GENERIC3;

      nir_variable *out_pos = nir_variable_create(b.shader, nir_var_shader_out,
                                                  glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;
      nir_variable *out_uv = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec2_type(), "out_uv");
      out_uv->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_col = nir_variable_create(b.shader, nir_var_shader_out,
                                                  glsl_vec4_type(), "out_col");
      out_col->data.location = VARYING_SLOT_VAR1;

      nir_def *pos = nir_load_var(&b, in_pos);
      nir_def *nrm = nir_load_var(&b, in_nrm);
      nir_def *uv = nir_load_var(&b, in_uv);
      nir_def *col = nir_load_var(&b, in_col);
      nir_def *pos4 = nir_vec4(&b, nir_channel(&b, pos, 0),
                               nir_channel(&b, pos, 1),
                               nir_channel(&b, pos, 2),
                               nir_imm_float(&b, 1.0f));
      nir_def *ubo_idx = nir_vec2(&b, nir_imm_int(&b, pco_pack_desc(0, 0)),
                                  nir_imm_int(&b, 0));
      nir_def *m0 = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 0), .align_mul = 16, .range = 80);
      nir_def *m1 = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 16), .align_mul = 16, .range = 80);
      nir_def *m2 = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 32), .align_mul = 16, .range = 80);
      nir_def *m3 = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 48), .align_mul = 16, .range = 80);
      nir_def *ldir = nir_load_ubo(&b, 4, 32, ubo_idx, nir_imm_int(&b, 64), .align_mul = 16, .range = 80);

      nir_def *clip = nir_vec4(&b, nir_fdot(&b, m0, pos4), nir_fdot(&b, m1, pos4),
                               nir_fdot(&b, m2, pos4), nir_fdot(&b, m3, pos4));
      nir_def *ndotl = nir_fmax(&b, nir_fdot(&b, nrm, nir_trim_vector(&b, ldir, 3)),
                                nir_imm_float(&b, 0.15f));
      nir_def *lit = nir_fmul(&b, col, nir_replicate(&b, ndotl, 4));

      nir_store_var(&b, out_pos, clip, 0xf);
      nir_store_var(&b, out_uv, uv, 0x3);
      nir_store_var(&b, out_col, lit, 0xf);

      pco_data data = { 0 };
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32B32_FLOAT;
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC1] = PIPE_FORMAT_R32G32B32_FLOAT;
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC2] = PIPE_FORMAT_R32G32_FLOAT;
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC3] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      pco_binding_data bind0 = { .buffer_offset_is_zero = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.vs.attribs[VERT_ATTRIB_GENERIC0] = (pco_range){ .start = 0U, .count = 3U };
      data.vs.attribs[VERT_ATTRIB_GENERIC1] = (pco_range){ .start = 3U, .count = 3U };
      data.vs.attribs[VERT_ATTRIB_GENERIC2] = (pco_range){ .start = 6U, .count = 2U };
      data.vs.attribs[VERT_ATTRIB_GENERIC3] = (pco_range){ .start = 8U, .count = 4U };
      data.common.vtxins = 12U;
      data.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
      data.vs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 4U, .count = 2U };
      data.vs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 6U, .count = 4U };
      data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){ .start = 10U, .count = 1U };
      data.vs.vtxouts = 11U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 4U, .stride = 4U };
      data.common.shareds = 4U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "perf_mvp_vs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_mvp_vs");
      test_check(st.dma_ld_ops == 2U && st.uvsw_write_ops == 10U &&
                    st.uvsw_endtask_ops == 1U,
                 "perf_mvp_vs exact op mix");
      /* UVSW_WRITE leaves W1 armed for later exports and drains W1 once before ENDTASK. */
      test_check(st.instrs <= 40U && st.dwords <= 72U && st.temps <= 20U &&
                    st.wf_drain_nops <= 1U && st.d0_drain_nops == 0U &&
                    st.fw_waits <= 24U,
                 "perf_mvp_vs codegen budget");
      ralloc_free(b.shader);
   }

   /* Regression 1: UVSW_WRITE WAR hazard on overwritten TEMP MUST drain D0. */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_uvsw_war_vs");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 4;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));

      pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      pco_ref r2 = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
      pco_ref r3 = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
      pco_uvsw_write(&b, r3, pco_ref_imm8(0));
      pco_fadd(&b, r3, r1, r2); /* WAR overwrite of r3 -> requires CTRL.NOP fs=1! */
      pco_uvsw_write_emit_endtask(&b, r3, pco_ref_imm8(1));
      pco_nop(&b, .end = true);

      test_check(pco_encode_volcanic_shader(ctx, shader), "uvsw_war_vs encode");
      const uint32_t *w = pco_shader_binary_data(shader);
      const unsigned ndw = pco_shader_binary_size(shader) / sizeof(*w);
      bool saw_uvsw0 = false, saw_d0_drain_before_fadd = false, saw_fadd = false;
      for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[pos]);
         len = pco_volcanic_packet_len(w + pos, ndw - pos);
         test_check(len > 0U && pos + len <= ndw, "uvsw_war_vs packet len");
         if (fam == PCO_VOLCANIC_FAM_EMI) {
            struct pco_volcanic_emi e;
            test_check(pco_volcanic_decode_emi(w + pos, ndw - pos, &e, NULL), "uvsw_war emi");
            if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE)
               saw_uvsw0 = true;
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl c;
            test_check(pco_volcanic_decode_ctrl(w + pos, ndw - pos, &c, NULL), "uvsw_war ctrl");
            if (saw_uvsw0 && !saw_fadd && c.op == PCO_VOLCANIC_CTRL_NOP &&
                c.fence_set == 1U)
               saw_d0_drain_before_fadd = true;
         } else if (fam == PCO_VOLCANIC_FAM_FOP) {
            saw_fadd = true;
         }
      }
      test_check(saw_uvsw0 && saw_d0_drain_before_fadd && saw_fadd,
                 "uvsw_war_vs drains D0 before overwriting TEMP source");
      ralloc_free(nir.shader);
   }

   /* Regression 2: 2D tex with lod_bias (3 coord channels: u, v, bias) shrinks
    * collated coord vector from 16 -> 3 with zero padding FMOVs.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_perf_txb_fs");
      b.shader->info.internal = false;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *in_bias = nir_variable_create(b.shader, nir_var_shader_in,
                                                  glsl_float_type(), "bias");
      in_bias->data.location = VARYING_SLOT_VAR1;
      in_bias->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, in_uv);
      nir_def *bias = nir_load_var(&b, in_bias);
      nir_def *col = build_volcanic_perf_tex2d(&b, 0, 0, uv, bias);
      nir_store_var(&b, out_c, col, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = true;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data bind0 = { .is_img_smp = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.fs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 9U, .count = 3U };
      data.common.coeffs = 12U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "perf_txb_fs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_txb_fs");
      test_check(st.smp_ops == 1U && st.saw_smp_pplod_bias &&
                    st.fop_ops == 0U && st.temps <= 8U,
                 "perf_txb_fs shrinks 3-chan collated coord vec with zero padding FMOVs");
      ralloc_free(b.shader);
   }

   /* Regression 3: EMITPIX EOT shader still emits CTRL.WOP + EMI + CTRL.END cleanly. */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_perf_eot_fs");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 2;
      shader->data.common.shareds = 2;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));

      pco_emitpix(&b, pco_ref_hwreg(0, PCO_REG_CLASS_TEMP),
                  pco_ref_hwreg(0, PCO_REG_CLASS_SHARED),
                  .freep = true, .end = true);
      pco_encode_ir(ctx, shader);
      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "perf_eot_fs");
      test_check(st.saw_wop && st.saw_end, "perf_eot_fs emits WOP and END");
      ralloc_free(nir.shader);
   }

   /* Regression 4: fadd.sat with non-zero addend MUST NOT fold into fmul. */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_fsat_nonzero_fs");
      b.shader->info.internal = false;
      nir_variable *in_a = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "a");
      in_a->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_def *a = nir_load_var(&b, in_a);
      /* sat(a.x * a.y + a.z) -> fmad.sat (must NOT drop + a.z). */
      nir_def *r = nir_fsat(&b, nir_fadd(&b, nir_fmul(&b, nir_channel(&b, a, 0),
                                                      nir_channel(&b, a, 1)),
                                         nir_channel(&b, a, 2)));
      nir_store_var(&b, out_c, nir_vec4(&b, r, nir_channel(&b, a, 1),
                                        nir_channel(&b, a, 2), nir_channel(&b, a, 3)), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 12U };
      data.common.coeffs = 15U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "fsat_nonzero_fs trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);

      struct volcanic_gfx_stats st;
      validate_and_measure_volcanic_gfx(shader, &st, "fsat_nonzero_fs");
      /* FMAD.sat fuses a*b+c and sat into 1 FOP instruction with sat=1. */
      test_check(st.fop_ops == 1U && st.fop_sat_ops == 1U && st.fop_fadd_sat_ops == 0U,
                 "fsat_nonzero_fs fuses sat onto FMAD without losing addend");
      ralloc_free(b.shader);
   }

   if (saved_copy) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved_copy, 1) == 0);
      free(saved_copy);
   } else {
      assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
   }
   ralloc_free(mem_ctx);
}

static void
test_volcanic_dxvk_zink_shaders(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   assert(mem_ctx != NULL);

   /* 1. Dual-source blend + logicOp fragment shader tests. */
   {
      for (unsigned mode = 0U; mode < 2U; mode++) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx),
            mode == 0U ? "dxvk_dual_src_fs" : "dxvk_logicop_fs");
         b.shader->info.internal = false;
         nir_variable *out0 = nir_variable_create(b.shader, nir_var_shader_out,
                                                  glsl_vec4_type(), "out0");
         out0->data.location = FRAG_RESULT_DATA0;
         out0->data.index = 0U;
         nir_store_var(&b, out0, nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f), 0xf);
         if (mode == 0U) {
            nir_variable *out1 = nir_variable_create(b.shader, nir_var_shader_out,
                                                     glsl_vec4_type(), "out1");
            out1->data.location = FRAG_RESULT_DATA0;
            out1->data.index = 1U;
            nir_store_var(&b, out1, nir_imm_vec4(&b, 0.5f, 0.5f, 0.5f, 0.5f), 0xf);
         }

         pco_data data = { 0 };
         data.fs.z_replicate = ~0u;
         data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 1 };
         data.fs.meta = (pco_range){ .start = 0, .count = 1 };
         data.common.shareds = 1U;
         data.fs.rasterization_samples = 1U;
         data.fs.blend_opts.scalar_blend_const = true;
         data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
         if (mode == 0U) {
            const nir_lower_blend_channel dual = {
               .func = PIPE_BLEND_ADD,
               .src_factor = PIPE_BLENDFACTOR_ONE,
               .dst_factor = PIPE_BLENDFACTOR_SRC1_COLOR,
            };
            data.fs.blend_opts.rt[0].rgb = dual;
            data.fs.blend_opts.rt[0].alpha = dual;
         } else {
            data.fs.blend_opts.logicop_enable = true;
            data.fs.blend_opts.logicop_func = PIPE_LOGICOP_XOR;
         }
         data.fs.blend_opts.rt[0].colormask = 0xfU;

         pco_preprocess_nir(ctx, b.shader, &data);
         pco_lower_nir(ctx, b.shader, &data);
         pco_postprocess_nir(ctx, b.shader, &data);
         pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "dualSrcBlend/logicOp trans_nir");
         pco_process_ir(ctx, sh);
         pco_encode_ir(ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                       pco_shader_binary_size(sh) > 0U,
                    "dualSrcBlend/logicOp Volcanic binary encode");
         ralloc_free(b.shader);
      }
   }

   /* 2. Vertex shader with viewport_index, layer, clip+cull, int64 ALU,
    *    and Zink 10_10_10_2 + 11_11_10 vertex attribute formats.
    */
   {
      static const enum pipe_format vtx_fmts[] = {
         PIPE_FORMAT_B10G10R10A2_UNORM,
         PIPE_FORMAT_B10G10R10A2_SNORM,
         PIPE_FORMAT_R10G10B10A2_USCALED,
         PIPE_FORMAT_R10G10B10A2_SSCALED,
         PIPE_FORMAT_B10G10R10A2_USCALED,
         PIPE_FORMAT_B10G10R10A2_SSCALED,
         PIPE_FORMAT_R11G11B10_FLOAT,
      };
      for (unsigned f = 0U; f < ARRAY_SIZE(vtx_fmts); f++) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(ctx), "dxvk_vtx_unlock");
         b.shader->info.internal = false;
         nir_variable *in0 = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec4_type(), "in0");
         in0->data.location = VERT_ATTRIB_GENERIC0;
         nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec4_type(), "pos");
         pos->data.location = VARYING_SLOT_POS;
         nir_variable *vpt = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_int_type(), "vpt");
         vpt->data.location = VARYING_SLOT_VIEWPORT;
         nir_variable *lyr = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_int_type(), "lyr");
         lyr->data.location = VARYING_SLOT_LAYER;
         nir_variable *clip0 = nir_variable_create(
            b.shader, nir_var_shader_out, glsl_array_type(glsl_float_type(), 2, 0), "clip");
         clip0->data.location = VARYING_SLOT_CLIP_DIST0;
         clip0->data.compact = true;
         b.shader->info.clip_distance_array_size = 1;
         b.shader->info.cull_distance_array_size = 1;

         nir_def *attr = nir_load_var(&b, in0);
         nir_def *vi = nir_u2u64(&b, nir_load_vertex_id(&b));
         nir_def *u64_sum = nir_iadd(&b, nir_imul_imm(&b, vi, 3U), nir_imm_int64(&b, 1));
         nir_def *idx32 = nir_u2u32(&b, nir_iand_imm(&b, u64_sum, 3));
         nir_store_var(&b, pos, attr, 0xf);
         nir_store_var(&b, vpt, idx32, 0x1);
         nir_store_var(&b, lyr, idx32, 0x1);
         nir_deref_instr *c0 = nir_build_deref_array_imm(
            &b, nir_build_deref_var(&b, clip0), 0);
         nir_deref_instr *c1 = nir_build_deref_array_imm(
            &b, nir_build_deref_var(&b, clip0), 1);
         nir_store_deref(&b, c0, nir_imm_float(&b, 1.0f), 0x1);
         nir_store_deref(&b, c1, nir_imm_float(&b, 1.0f), 0x1);

         pco_data data = { 0 };
         data.vs.attrib_formats[VERT_ATTRIB_GENERIC0] = vtx_fmts[f];
         pco_preprocess_nir(ctx, b.shader, &data);
         pco_lower_nir(ctx, b.shader, &data);
         pco_postprocess_nir(ctx, b.shader, &data);

         data.vs.attribs[VERT_ATTRIB_GENERIC0] = (pco_range){ .start = 0U, .count = 4U };
         data.common.sys_vals[SYSTEM_VALUE_VERTEX_ID] = (pco_range){ .start = 4U, .count = 1U };
         data.common.sys_vals[SYSTEM_VALUE_VERTEX_ID_ZERO_BASE] = (pco_range){ .start = 4U, .count = 1U };
         data.common.vtxins = 5U;
         data.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
         data.vs.varyings[VARYING_SLOT_VIEWPORT] = (pco_range){ .start = 4U, .count = 1U };
         data.vs.varyings[VARYING_SLOT_LAYER] = (pco_range){ .start = 5U, .count = 1U };
         data.vs.varyings[VARYING_SLOT_CLIP_DIST0] = (pco_range){ .start = 6U, .count = 2U };
         data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){ .start = 8U, .count = 1U };
         data.vs.vtxouts = 9U;

         pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "vertex unlock trans_nir");
         pco_process_ir(ctx, sh);
         pco_encode_ir(ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                       pco_shader_binary_size(sh) > 0U,
                    "vertex unlock Volcanic binary encode");
         ralloc_free(b.shader);
      }
   }

   /* 3. 1024-thread compute workgroup with barrier(). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "cs_1024_barrier");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 1024;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 16;
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP,
                  NIR_MEMORY_ACQ_REL, nir_var_mem_shared);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_store_shared(&b, lid, nir_imm_int(&b, 0), .write_mask = 0x1);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0U, .count = 1U };
      data.common.vtxins = 1U;
      data.cs.shmem = (pco_range){ .start = 0U, .count = 2U };
      data.common.shareds = 2U;
      data.cs.workgroup_size[0] = 1024U;
      data.cs.workgroup_size[1] = 1U;
      data.cs.workgroup_size[2] = 1U;
      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "1024-thread compute trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(sh) > 0U,
                 "1024-thread compute Volcanic binary encode");
      ralloc_free(b.shader);
   }

   /* 4. packHalf2x16 lowering (lower_pack_split = true). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "cs_pack_half_2x16");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *id = nir_u2f32(&b, nir_load_local_invocation_index(&b));
      nir_def *vec = nir_vec2(&b, id, nir_fmul_imm(&b, id, 0.5));
      nir_def *packed = nir_pack_half_2x16(&b, vec);
      nir_def *res = nir_load_vulkan_descriptor(
         &b, 2, 32, nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                              .desc_set = 0, .binding = 0,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_store_ssbo(&b, packed, res, nir_imm_int(&b, 0),
                     .write_mask = 0x1, .align_mul = 4);

      pco_data data = { 0 };
      pco_binding_data bind0 = { 0 };
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0U, .count = 1U };
      data.common.vtxins = 1U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0, .count = 4 };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0, .count = 4, .stride = 4 };
      data.common.shareds = 4;
      data.cs.workgroup_size[0] = 64;
      data.cs.workgroup_size[1] = 1;
      data.cs.workgroup_size[2] = 1;
      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "packHalf2x16 trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(sh) > 0U,
                 "packHalf2x16 Volcanic binary encode");
      ralloc_free(b.shader);
   }

   /* 5. gl_FrontFacing FS lowering (SYSTEM_VALUE_FRONT_FACE / PCO_SR_FACE_ORIENT). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "fs_front_facing");
      b.shader->info.internal = false;
      nir_variable *out0 = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "out0");
      out0->data.location = FRAG_RESULT_DATA0;
      nir_def *ff = nir_load_front_face(&b, 1);
      nir_def *col = nir_bcsel(&b, ff,
                               nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f),
                               nir_imm_vec4(&b, 0.0f, 0.0f, 1.0f, 1.0f));
      nir_store_var(&b, out0, col, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      data.common.shareds = 1U;
      data.fs.rasterization_samples = 1U;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = (nir_lower_blend_channel){
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      data.fs.blend_opts.rt[0].alpha = data.fs.blend_opts.rt[0].rgb;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      test_check(BITSET_TEST(b.shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE),
                 "gl_FrontFacing sets SYSTEM_VALUE_FRONT_FACE after pco_postprocess_nir");
      data.common.sys_vals[SYSTEM_VALUE_FRONT_FACE] =
         (pco_range){ .start = data.common.shareds, .count = 1U };
      data.common.shareds += 1U;

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "gl_FrontFacing trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(sh) > 0U,
                 "gl_FrontFacing Volcanic binary encode");
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_tail_fence_block_boundary(pco_ctx *ctx)
{
   const char *mode = getenv("PVR_VOLCANIC_WF_MODE");
   char *saved = mode ? strdup(mode) : NULL;
   assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);

   /* 1. Two basic blocks where block 0 leaves an unresolved tail fence.
    * Transitioning to block 1 must drain vc.active_wf via CTRL.NOP so the
    * trailing fence never leaks across a basic-block boundary or branch target.
    */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                       pco_ctx_nir_options(ctx),
                                                       "volcanic_tail_bb_drain");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 32;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);

      pco_block *b0 = pco_block_create(func);
      b0->cf_node.parent = &func->cf_node;
      list_addtail(&b0->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(b0));
      pco_ref r5 = pco_ref_hwreg(5, PCO_REG_CLASS_TEMP);
      pco_ref r6 = pco_ref_hwreg(6, PCO_REG_CLASS_TEMP);
      pco_fadd(&b, r5, r5, r6);
      pco_fadd(&b, r5, r5, r6);

      pco_block *b1 = pco_block_create(func);
      b1->cf_node.parent = &func->cf_node;
      list_addtail(&b1->cf_node.link, &func->body);
      b = pco_builder_create(func, pco_cursor_after_block(b1));
      pco_fadd(&b, r5, r5, r6);
      pco_nop(&b, .end = true);

      assert(pco_encode_volcanic_shader(ctx, shader));
      const uint32_t *words = shader->binary.data;
      const unsigned ndw = shader->binary.size / sizeof(uint32_t);
      unsigned nop_waits = 0U;
      for (unsigned off = 0U; off < ndw;) {
         unsigned len = pco_volcanic_packet_len(words + off, ndw - off);
         assert(len >= 1U && off + len <= ndw);
         if (pco_volcanic_classify_w0(words[off]) == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl c = { 0 };
            assert(pco_volcanic_decode_ctrl(words + off, ndw - off, &c, NULL));
            if (c.op == PCO_VOLCANIC_CTRL_NOP && c.fence_wait != 0U)
               nop_waits++;
         }
         off += len;
      }
      assert(nop_waits >= 1U);
      ralloc_free(nir.shader);
   }

   /* 2. Multi-diamond CF shader (if/else blocks creating CNDST/BR/CNDEND
    * block boundaries across basic-block transitions). Verify Volcanic binary
    * encoding succeeds with valid CF packets and drained block fences.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "cs_multi_cf_tail_drain");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      nir_def *idx = nir_load_local_invocation_index(&b);
      nir_variable *acc = nir_local_variable_create(b.shader->info.stage == MESA_SHADER_COMPUTE ? nir_shader_get_entrypoint(b.shader) : NULL,
                                                    glsl_uint_type(), "acc");
      nir_store_var(&b, acc, idx, 1);
      for (unsigned d = 0U; d < 2U; d++) {
         nir_def *cond = nir_ult_imm(&b, idx, 32U - d * 8U);
         nir_def *addr = nir_vec2(&b,
                                  nir_iadd_imm(&b, nir_ishl_imm(&b, idx, 2), d * 256U),
                                  nir_imm_int(&b, 0));
         nir_push_if(&b, cond);
         nir_def *v_then = nir_iadd_imm(&b, nir_load_var(&b, acc), 1 + d);
         nir_store_global_2x32(&b, v_then, addr, .write_mask = 1, .align_mul = 4);
         nir_store_var(&b, acc, v_then, 1);
         nir_push_else(&b, NULL);
         nir_def *v_else =
            nir_ixor(&b, nir_load_var(&b, acc), nir_imm_int(&b, 0xffU));
         nir_store_global_2x32(&b, v_else, addr, .write_mask = 1, .align_mul = 4);
         nir_store_var(&b, acc, v_else, 1);
         nir_pop_if(&b, NULL);
      }
      nir_def *res = nir_load_var(&b, acc);
      nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, idx, 2), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, res, out, .write_mask = 1, .align_mul = 4);

      pco_data data = {
         .common = {
            .robust_buffer_access = true,
         },
      };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      if (BITSET_TEST(b.shader->info.system_values_read,
                      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
         data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
            (pco_range){ .start = 0, .count = 1 };
         data.common.vtxins = 1;
      }

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      assert(sh != NULL);
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      unsigned cf_cnt = 0U;
      for (unsigned off = 0U; off < ndw;) {
         unsigned len = pco_volcanic_packet_len(words + off, ndw - off);
         assert(len >= 1U && off + len <= ndw);
         if (pco_volcanic_classify_w0(words[off]) == PCO_VOLCANIC_FAM_COND)
            cf_cnt++;
         off += len;
      }
      assert(cf_cnt >= 2U);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   if (saved) {
      assert(setenv("PVR_VOLCANIC_WF_MODE", saved, 1) == 0);
      free(saved);
   } else {
      assert(unsetenv("PVR_VOLCANIC_WF_MODE") == 0);
   }
}

/* Consume each tap immediately, before computing the next coordinate.
 * In the dependent case, feed the comparison back into that coordinate.
 */
static nir_def *build_volcanic_taps(nir_builder *b, nir_def *uv, bool dependent)
{
   nir_def *sum = nir_imm_float(b, 0.0f);
   for (unsigned i = 0; i < 5; i++) {
      nir_def *coord = nir_fadd_imm(b, uv, (i + 1) / 256.0f);
      if (dependent && i)
         coord = nir_fadd(b, coord, nir_replicate(b, sum, 2));

      nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = tex->sampler_index = pco_pack_desc(0, 0);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(b, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(b, &tex->instr);

      nir_def *red = nir_channel(b, &tex->def, 0);
      sum = nir_fadd(b, sum, nir_b2f32(b, nir_flt_imm(b, red, 0.5f)));
   }
   return nir_replicate(b, nir_fmul_imm(b, sum, 0.2f), 4);
}

static void test_volcanic_async_smp_pipelining(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   for (unsigned mode = 0; mode < 4; mode++) {
      const bool dependent = mode & 1;
      const bool taps = mode & 2;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT,
         pco_ctx_nir_options(ctx),
         dependent ? "volcanic_dep_smp_fs" : "volcanic_indep_smp_fs");
      b.shader->info.internal = false;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, in_uv);
      if (taps) {
         nir_store_var(&b, out_c, build_volcanic_taps(&b, uv, dependent), 0xf);
      } else {
         nir_def *c0 = build_volcanic_perf_tex2d(&b, 0, 0, uv, NULL);
         nir_def *uv2 = dependent
                           ? nir_fadd(&b, uv, nir_trim_vector(&b, c0, 2))
                           : nir_fadd_imm(&b, uv, 0.25);
         nir_def *c1 = build_volcanic_perf_tex2d(&b, 0, 1, uv2, NULL);
         nir_store_var(&b, out_c, nir_fadd(&b, c0, c1), 0xf);
      }

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = true;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data binds[2] = {
         { .is_img_smp = true, .used = true },
         { .is_img_smp = true, .used = true },
      };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 2;
      data.common.desc_sets[0].bindings = binds;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.common.coeffs = 9U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 24U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 12U, .stride = 12U };
      data.common.desc_sets[0].bindings[1].range =
         (pco_range){ .start = 12U, .count = 12U, .stride = 12U };
      data.common.shareds = 24U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "async_smp trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "async_smp encode ok");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned nwords = pco_shader_binary_size(shader) / sizeof(uint32_t);
      unsigned d0_drains = 0, samples = 0;
      for (unsigned i = 0, len; i < nwords; i += len) {
         len = pco_volcanic_packet_len(words + i, nwords - i);
         test_check(len && len <= nwords - i, "async_smp packet length");
         struct pco_volcanic_smp smp;
         struct pco_volcanic_ctrl ctrl;
         if (pco_volcanic_decode_smp(words + i, len, &smp, NULL)) {
            test_check(smp.sf == PCO_VOLCANIC_SF_1 && !smp.fence_set,
                       "async_smp issues on D0 without a self-wait");
            samples++;
         } else if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
                    ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_set & 1)) {
            d0_drains++;
         }
      }
      test_check(samples == (taps ? 5 : 2), "async_smp preserves all reads");
      if (taps) {
         /* Cap=3 batches 5 taps into 3+2; RA may reuse an earlier coordinate. */
         test_check(dependent ? d0_drains == 5 : d0_drains > 0 && d0_drains <= 3,
                    "async_smp tap drains");
         test_check(!shader->data.common.spilled_temps, "async_smp no spills");
      } else if (!dependent) {
         test_check(d0_drains == 1U,
                    "independent 2x SMP must coalesce into 1 D0 drain CTRL.NOP");
      } else {
         test_check(d0_drains >= 2U,
                    "dependent 2x SMP must drain D0 before reading tex0 into tex1 UV");
      }
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_async_uvsw_write_wait(pco_ctx *ctx)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                    pco_ctx_nir_options(ctx),
                                                    "volcanic_async_uvsw_wait_vs");
   pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&shader->binary, shader);
   shader->data.common.temps = 4;
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = &func->cf_node;
   list_addtail(&block->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));

   pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
   pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
   pco_ref r2 = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
   pco_ref r3 = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   /* Producer chain places r3 on W1 (after r0 on W0). */
   pco_fadd(&b, r0, r1, r2);
   pco_fadd(&b, r3, r0, r2);
   /* Inline W1 wait on UVSW_WRITE holds back only the export, not r2 = r3 + r1. */
   pco_uvsw_write(&b, r3, pco_ref_imm8(0));
   pco_fadd(&b, r2, r3, r1);
   pco_uvsw_write_emit_endtask(&b, r2, pco_ref_imm8(1));
   pco_nop(&b, .end = true);

   test_check(pco_encode_volcanic_shader(ctx, shader),
              "async_uvsw_wait_vs encode");
   const uint32_t *w = pco_shader_binary_data(shader);
   const unsigned ndw = pco_shader_binary_size(shader) / sizeof(*w);
   bool saw_uvsw_w1 = false, consumer_waited_w1 = false, saw_consumer = false;
   bool drained_before_consumer = false;
   for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(w[pos]);
      len = pco_volcanic_packet_len(w + pos, ndw - pos);
      test_check(len > 0U && pos + len <= ndw, "async_uvsw_wait_vs packet len");
      if (fam == PCO_VOLCANIC_FAM_EMI) {
         struct pco_volcanic_emi e;
         test_check(pco_volcanic_decode_emi(w + pos, ndw - pos, &e, NULL),
                    "async_uvsw_wait_vs emi");
         if (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE && (e.fence_wait & 2U))
            saw_uvsw_w1 = true;
      } else if (fam == PCO_VOLCANIC_FAM_CTRL && saw_uvsw_w1 && !saw_consumer) {
         struct pco_volcanic_ctrl c;
         test_check(pco_volcanic_decode_ctrl(w + pos, ndw - pos, &c, NULL),
                    "async_uvsw_wait_vs ctrl");
         if (c.op == PCO_VOLCANIC_CTRL_NOP &&
             ((c.fence_set & 1U) || (c.fence_wait & 2U)))
            drained_before_consumer = true;
      } else if (fam == PCO_VOLCANIC_FAM_FOP && saw_uvsw_w1 && !saw_consumer) {
         struct pco_volcanic_fop f;
         test_check(pco_volcanic_decode_fop(w + pos, ndw - pos, &f, NULL),
                    "async_uvsw_wait_vs fop");
         saw_consumer = true;
         consumer_waited_w1 = (f.fence_wait & 2U) != 0U;
      }
   }
   test_check(saw_uvsw_w1 && saw_consumer,
              "async_uvsw_wait_vs emitted UVSW_WRITE W1 wait and consumer FOP");
   test_check(consumer_waited_w1 || drained_before_consumer,
              "UVSW_WRITE inline W1 wait must leave W1 armed for later consumer");
   ralloc_free(nir.shader);
}

static nir_def *build_pbr_tex(nir_builder *b, nir_texop op,
                              enum glsl_sampler_dim dim, bool is_array,
                              bool is_shadow, unsigned desc_idx,
                              nir_def *coord, nir_def *bias_or_lod,
                              nir_def *ddx, nir_def *ddy, nir_def *dref)
{
   unsigned num_srcs = 1;
   if (bias_or_lod)
      num_srcs++;
   if (ddx && ddy)
      num_srcs += 2;
   if (dref)
      num_srcs++;

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = dim;
   tex->is_array = is_array;
   tex->is_shadow = is_shadow;
   tex->dest_type = nir_type_float32;
   tex->coord_components = coord->num_components;
   tex->texture_index = tex->sampler_index = pco_pack_desc(0, desc_idx);

   unsigned s = 0;
   tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (bias_or_lod) {
      tex->src[s++] = nir_tex_src_for_ssa(
         op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod, bias_or_lod);
   }
   if (ddx && ddy) {
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_ddx, ddx);
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_ddy, ddy);
   }
   if (dref)
      tex->src[s++] = nir_tex_src_for_ssa(nir_tex_src_comparator, dref);

   nir_def_init(&tex->instr, &tex->def, is_shadow ? 1 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return &tex->def;
}

static void count_volcanic_smp_drains(pco_shader *shader,
                                      unsigned *samples_out,
                                      unsigned *d0_drains_out,
                                      bool *saw_emi_between_smp_out,
                                      unsigned *drains_before_second_smp_out)
{
   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned nwords = pco_shader_binary_size(shader) / sizeof(uint32_t);
   unsigned d0_drains = 0, samples = 0, drains_before_second = 0;
   bool saw_emi_between = false;

   for (unsigned i = 0, len; i < nwords; i += len) {
      len = pco_volcanic_packet_len(words + i, nwords - i);
      test_check(len && len <= nwords - i, "pbr_smp packet length");
      struct pco_volcanic_smp smp;
      struct pco_volcanic_ctrl ctrl;
      enum pco_volcanic_family fam = PCO_VOLCANIC_FAM_CTRL;
      uint32_t unpacked[4];
      pco_volcanic_unpack_words(words + i, len, &fam, unpacked, NULL);

      if (pco_volcanic_decode_smp(words + i, len, &smp, NULL)) {
         test_check(smp.sf == PCO_VOLCANIC_SF_1 && !smp.fence_set,
                    "pbr_smp issues on D0 without a self-wait");
         if (samples == 1)
            drains_before_second = d0_drains;
         samples++;
      } else if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
                 ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_set & 1)) {
         d0_drains++;
      } else if (fam == PCO_VOLCANIC_FAM_EMI && samples == 1) {
         saw_emi_between = true;
      }
   }

   *samples_out = samples;
   *d0_drains_out = d0_drains;
   if (saw_emi_between_smp_out)
      *saw_emi_between_smp_out = saw_emi_between;
   if (drains_before_second_smp_out)
      *drains_before_second_smp_out = drains_before_second;
}

static void test_volcanic_pbr_smp_schedule(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   /* mode 0: 8 independent PBR taps (NORMAL, BIAS, GRADIENTS, array, dref,
    *         3D/cube) with interleaved ALU/UNPCK/BIT/LOGICAL/SHIFT/FRCP/FRSQ.
    * mode 1: dependent NORMAL-LOD chain (B UV depends on A).
    * mode 2: NORMAL-LOD A -> discard_if(A.x < 0.5) -> NORMAL-LOD B.
    * mode 3: 5 independent NORMAL-LOD taps with separate image+sampler
    *         descriptors (SSA descriptor regs).
    */
   for (unsigned mode = 0; mode < 4; mode++) {
      const bool separate = (mode == 3);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_pbr_smp_fs");
      b.shader->info.internal = false;

      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec2_type(), "uv");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *in_vec = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec_type(3), "dir");
      in_vec->data.location = VARYING_SLOT_VAR1;
      in_vec->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uv = nir_load_var(&b, in_uv);
      nir_def *dir = nir_load_var(&b, in_vec);
      nir_def *out = NULL;
      unsigned expected_samples = 0;

      if (mode == 0) {
         expected_samples = 8;
         nir_def *acc = nir_imm_float(&b, 0.0f);

         /* Tap 0: 2D NORMAL albedo + reciprocal math */
         nir_def *t0 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 0, uv, NULL, NULL, NULL, NULL);
         nir_def *l0 = nir_frcp(&b, nir_fadd_imm(&b, nir_channel(&b, t0, 0), 1.0f));
         acc = nir_fadd(&b, acc, l0);

         /* Tap 1: 2D NORMAL normal map + rsq math */
         nir_def *uv1 = nir_fadd_imm(&b, uv, 0.11f);
         nir_def *t1 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 1, uv1, NULL, NULL, NULL, NULL);
         nir_def *l1 = nir_frsq(&b, nir_fadd_imm(&b, nir_channel(&b, t1, 1), 1.0f));
         acc = nir_fadd(&b, acc, l1);

         /* Tap 2: 2D NORMAL roughness/metalness + unpack/bit/logical/shift */
         nir_def *uv2 = nir_fadd_imm(&b, uv, 0.22f);
         nir_def *t2 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 2, uv2, NULL, NULL, NULL, NULL);
         nir_def *u2 = nir_channel(&b, nir_unpack_half_2x16(&b, nir_f2u32(&b, nir_channel(&b, t2, 0))), 0);
         nir_def *b2 = nir_u2f32(&b, nir_iand_imm(&b, nir_ishl_imm(&b, nir_f2u32(&b, u2), 1), 0xff));
         acc = nir_fadd(&b, acc, b2);

         /* Tap 3: 2D BIAS AO */
         nir_def *uv3 = nir_fadd_imm(&b, uv, 0.33f);
         nir_def *t3 = build_pbr_tex(&b, nir_texop_txb, GLSL_SAMPLER_DIM_2D,
                                     false, false, 3, uv3, nir_imm_float(&b, 0.5f),
                                     NULL, NULL, NULL);
         acc = nir_fadd(&b, acc, nir_channel(&b, t3, 0));

         /* Tap 4: 2D GRADIENTS detail */
         nir_def *uv4 = nir_fadd_imm(&b, uv, 0.44f);
         nir_def *ddx = nir_imm_vec2(&b, 0.01f, 0.0f);
         nir_def *ddy = nir_imm_vec2(&b, 0.0f, 0.01f);
         nir_def *t4 = build_pbr_tex(&b, nir_texop_txd, GLSL_SAMPLER_DIM_2D,
                                     false, false, 4, uv4, NULL, ddx, ddy, NULL);
         acc = nir_fadd(&b, acc, nir_b2f32(&b, nir_flt_imm(&b, nir_channel(&b, t4, 0), 0.5f)));

         /* Tap 5: 2D array texture (NORMAL) */
         nir_def *uv5 = nir_vec3(&b, nir_channel(&b, uv, 0), nir_channel(&b, uv, 1),
                                 nir_imm_float(&b, 1.0f));
         nir_def *t5 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     true, false, 5, uv5, NULL, NULL, NULL, NULL);
         acc = nir_fadd(&b, acc, nir_channel(&b, t5, 2));

         /* Tap 6: 2D shadow map dref (NORMAL) */
         nir_def *uv6 = nir_fadd_imm(&b, uv, 0.55f);
         nir_def *t6 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, true, 6, uv6, NULL, NULL, NULL,
                                     nir_imm_float(&b, 0.5f));
         acc = nir_fadd(&b, acc, t6);

         /* Tap 7: 3D texture (NORMAL) */
         nir_def *t7 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_3D,
                                     false, false, 7, dir, NULL, NULL, NULL, NULL);
         acc = nir_fadd(&b, acc, nir_channel(&b, t7, 0));

         out = nir_replicate(&b, acc, 4);
      } else if (mode == 1) {
         expected_samples = 2;
         nir_def *t0 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 0, uv, NULL, NULL, NULL, NULL);
         nir_def *uv1 = nir_fadd(&b, uv, nir_trim_vector(&b, t0, 2));
         nir_def *t1 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 1, uv1, NULL, NULL, NULL, NULL);
         out = nir_fadd(&b, t0, t1);
      } else if (mode == 2) {
         expected_samples = 2;
         nir_def *t0 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 0, uv, NULL, NULL, NULL, NULL);
         nir_discard_if(&b, nir_flt_imm(&b, nir_channel(&b, t0, 0), 0.5f));
         nir_def *uv1 = nir_fadd_imm(&b, uv, 0.25f);
         nir_def *t1 = build_pbr_tex(&b, nir_texop_tex, GLSL_SAMPLER_DIM_2D,
                                     false, false, 1, uv1, NULL, NULL, NULL, NULL);
         out = nir_fadd(&b, t0, t1);
      } else {
         expected_samples = 5;
         nir_def *acc = nir_imm_float(&b, 0.0f);
         for (unsigned i = 0; i < 5; i++) {
            nir_def *coord = nir_fadd_imm(&b, uv, (i + 1) / 256.0f);
            nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
            tex->op = nir_texop_tex;
            tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
            tex->dest_type = nir_type_float32;
            tex->coord_components = 2;
            tex->texture_index = pco_pack_desc(0, i);
            tex->sampler_index = pco_pack_desc(0, 8);
            tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
            nir_def_init(&tex->instr, &tex->def, 4, 32);
            nir_builder_instr_insert(&b, &tex->instr);
            acc = nir_fadd(&b, acc, nir_channel(&b, &tex->def, 0));
         }
         out = nir_replicate(&b, acc, 4);
      }

      nir_store_var(&b, out_c, out, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = (mode != 2);
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data binds[9];
      memset(binds, 0, sizeof(binds));
      for (unsigned i = 0; i < 8; i++) {
         binds[i].used = true;
         binds[i].is_img_smp = !separate;
         if (!separate) {
            binds[i].range = (pco_range){ .start = i * 12U, .count = 12U, .stride = 12U };
         } else {
            binds[i].range = (pco_range){ .start = i * 4U, .count = 4U, .stride = 4U };
         }
      }
      binds[8].used = separate;
      binds[8].range = (pco_range){ .start = 32U, .count = 4U, .stride = 4U };

      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = separate ? 9 : 8;
      data.common.desc_sets[0].bindings = binds;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 6U };
      data.fs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 9U, .count = 9U };
      data.common.coeffs = 18U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = separate ? 36U : 96U };
      data.common.shareds = separate ? 36U : 96U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "pbr_smp trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "pbr_smp encode ok");

      unsigned samples = 0, d0_drains = 0, drains_before_second = 0;
      bool saw_emi_between = false;
      count_volcanic_smp_drains(shader, &samples, &d0_drains,
                                &saw_emi_between, &drains_before_second);

      fprintf(stderr,
              "pbr_smp[mode=%u]: samples=%u d0_drains=%u drains_before_2nd=%u emi_between=%u ctrl_nops=%u spilled=%u temps=%u\n",
              mode, samples, d0_drains, drains_before_second,
              saw_emi_between ? 1U : 0U, shader->data.volcanic.ctrl_nops,
              shader->data.common.spilled_temps, shader->data.common.temps);

      test_check(samples == expected_samples, "pbr_smp preserves all reads");
      test_check(!shader->data.common.spilled_temps, "pbr_smp no spills");

      if (mode == 0) {
         /* Cap=3 batches 8 independent PBR taps (NORMAL/BIAS/GRAD/array/dref/3D)
          * while keeping temps <= 20 to avoid the occupancy cliff (base 7/13/16
          * -> cap3 5/12/19).
          */
         test_check(d0_drains > 0 && d0_drains <= 5 &&
                       shader->data.volcanic.ctrl_nops <= 12 &&
                       shader->data.common.temps <= 20,
                    "pbr_smp batches independent PBR taps within temp budget");
      } else if (mode == 1) {
         test_check(d0_drains >= 2 && drains_before_second >= 1,
                    "pbr_smp dependent chain drains D0 before dependent SMP");
      } else if (mode == 2) {
         /* pco_nir uses discard_is_demote so NIR defers ISP feedback past
          * pure reads; assert clean compilation and verify the direct PCO IR
          * ALPHAF boundary below.
          */
         test_check(d0_drains > 0 && d0_drains <= 2,
                    "pbr_smp deferred discard compiles cleanly");
      } else {
         /* Cap=3 batches 5 SSA separate-descriptor taps (base 4/7/10 -> cap3
          * 2/4/14). Packets behind a sample wait for its coordinates too, which
          * leaves one run on W0 that needs a CTRL.NOP before the next sample.
          */
         test_check(d0_drains > 0 && d0_drains <= 2 &&
                       shader->data.volcanic.ctrl_nops <= 4 &&
                       shader->data.common.temps <= 20,
                    "pbr_smp batches SSA separate-descriptor taps within temp budget");
      }
   }

   /* Direct PCO IR boundary check: consumer of NORMAL-LOD SMP0 must NOT sink
    * past an ALPHAF (ISP discard feedback) boundary into SMP1's window.
    */
   {
      nir_builder nir = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_pbr_alphaf_guard");
      pco_shader *shader = pco_shader_create(ctx, nir.shader, nir.shader);
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));

      pco_ref sh_img = pco_ref_hwreg_vec(0, PCO_REG_CLASS_SHARED, 4);
      pco_ref sh_smp = pco_ref_hwreg_vec(4, PCO_REG_CLASS_SHARED, 4);
      pco_ref cf_uv = pco_ref_hwreg_vec(0, PCO_REG_CLASS_COEFF, 2);
      pco_ref s0 = pco_ref_new_ssa(func, 32, 4);
      pco_ref s1 = pco_ref_new_ssa(func, 32, 4);
      pco_ref use0 = pco_ref_new_ssa32(func);

      pco_smp(&b, s0, pco_ref_drc(PCO_DRC_0), sh_img, cf_uv, sh_smp,
              pco_ref_null(), pco_ref_imm8(4),
              .dim = PCO_DIM_2D, .fcnorm = true,
              .lod_mode = PCO_LOD_MODE_NORMAL, .sb_mode = PCO_SB_MODE_NONE);
      pco_fadd(&b, use0, pco_ref_chans(s0, 1), pco_fone);
      pco_alphaf(&b, pco_ref_null(), pco_ref_drc(PCO_DRC_0),
                 pco_zero, pco_zero, pco_7);
      pco_smp(&b, s1, pco_ref_drc(PCO_DRC_0), sh_img, cf_uv, sh_smp,
              pco_ref_null(), pco_ref_imm8(4),
              .dim = PCO_DIM_2D, .fcnorm = true,
              .lod_mode = PCO_LOD_MODE_NORMAL, .sb_mode = PCO_SB_MODE_NONE);

      pco_instr *smp0 = pco_first_instr(block);
      pco_instr *fadd0 = pco_next_instr(smp0);
      pco_instr *alphaf = pco_next_instr(fadd0);
      pco_instr *smp1 = pco_next_instr(alphaf);
      test_check(smp0->op == PCO_OP_SMP && fadd0->op == PCO_OP_FADD &&
                 alphaf->op == PCO_OP_ALPHAF && smp1->op == PCO_OP_SMP,
                 "pbr_smp alphaf guard IR setup");

      pco_schedule(shader);
      /* Verify exact order preserved: SMP0 -> FADD -> WDF -> ALPHAF -> SMP1 */
      pco_instr *it = pco_first_instr(block);
      int pos_smp0 = -1, pos_fadd = -1, pos_alphaf = -1, pos_smp1 = -1;
      for (int idx = 0; it && it->parent_block == block;
           it = pco_next_instr(it), idx++) {
         if (it == smp0) pos_smp0 = idx;
         if (it == fadd0) pos_fadd = idx;
         if (it == alphaf) pos_alphaf = idx;
         if (it == smp1) pos_smp1 = idx;
      }
      test_check(pos_smp0 >= 0 && pos_smp0 < pos_fadd &&
                 pos_fadd < pos_alphaf && pos_alphaf < pos_smp1,
                 "pbr_smp ALPHAF boundary prevents sinking consumer or crossing SMP");
      ralloc_free(nir.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_array_tao_elision(pco_ctx *ctx)
{
   const uint64_t saved_debug = pco_debug;
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };

   for (unsigned legacy = 0U; legacy <= 1U; legacy++) {
      if (legacy)
         pco_debug |= PCO_DEBUG_VOLCANIC_ARRAY_TAO;
      else
         pco_debug &= ~PCO_DEBUG_VOLCANIC_ARRAY_TAO;

      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_sampler2darray");
      b.shader->info.internal = false;
      nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                glsl_vec_type(3), "uvw");
      in_uv->data.location = VARYING_SLOT_VAR0;
      in_uv->data.interpolation = INTERP_MODE_SMOOTH;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_tex;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 3;
      tex->texture_index = pco_pack_desc(0, 0);
      tex->sampler_index = pco_pack_desc(0, 0);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_var(&b, in_uv));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_var(&b, out_c, &tex->def, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.uses.no_isp_feedback = true;
      data.fs.uses.w = true;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_binding_data bind0 = { .is_img_smp = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      test_check(data.common.uses.usclib == (legacy != 0U),
                 "sampler2DArray TAO elision drops unused usclib by default");

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 3U, .count = 9U };
      data.common.coeffs = 12U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;

      pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "sampler2DArray trans_nir");
      pco_process_ir(ctx, shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "sampler2DArray encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned ndw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      bool saw_smp = false;
      for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[pos]);
         len = pco_volcanic_packet_len(words + pos, ndw - pos);
         test_check(len > 0U && pos + len <= ndw, "sampler2DArray packet len");
         if (fam == PCO_VOLCANIC_FAM_SMP) {
            struct pco_volcanic_smp smp = { 0 };
            test_check(pco_volcanic_decode_smp(words + pos, len, &smp, NULL),
                       "sampler2DArray decode smp");
            if (legacy) {
               test_check(smp.lodm == 0U && smp.pplod && !smp.array,
                          "legacy array TAO uses BIAS+pplod");
            } else {
               test_check(smp.lodm == 3U && !smp.pplod && smp.array,
                          "elided array TAO keeps NORMAL lodm with HW array");
            }
            saw_smp = true;
         }
      }
      test_check(saw_smp, "sampler2DArray emitted ISA_SMP");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   pco_debug = saved_debug;
}

static pco_shader *
compile_volcanic_tex_test_fs(pco_ctx *ctx,
                             nir_builder *b,
                             void *mem_ctx,
                             unsigned samples,
                             bool has_sample_mask_out,
                             bool has_sampler_meta)
{
   pco_binding_data bind0 = {
      .range = { .start = 0U, .count = 16U, .stride = 16U },
      .is_img_smp = true,
      .used = true,
   };
   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.rasterization_samples = samples;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
   if (has_sample_mask_out)
      data.fs.outputs[FRAG_RESULT_SAMPLE_MASK] = (pco_range){ .start = 1U, .count = 1U };
   data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };
   data.fs.blend_opts.scalar_blend_const = true;
   data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].rgb = replace;
   data.fs.blend_opts.rt[0].alpha = replace;
   data.fs.blend_opts.rt[0].colormask = 0xfU;

   data.common.desc_sets[0].used = true;
   data.common.desc_sets[0].binding_count = 1U;
   data.common.desc_sets[0].bindings = &bind0;
   data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 16U };
   data.common.shareds = 16U;
   data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 12U };
   data.fs.varyings[VARYING_SLOT_VAR1] = (pco_range){ .start = 12U, .count = 12U };
   data.fs.varyings[VARYING_SLOT_VAR2] = (pco_range){ .start = 24U, .count = 12U };
   data.common.coeffs = 36U;

   pco_preprocess_nir(ctx, b->shader, &data);
   pco_lower_nir(ctx, b->shader, &data);
   pco_postprocess_nir(ctx, b->shader, &data);

   if (data.common.uses.point_sampler)
      data.common.point_sampler = pvr_volcanic_alloc_static_sampler(&data);
   if (data.common.uses.ia_sampler)
      data.common.ia_sampler = pvr_volcanic_alloc_static_sampler(&data);
   unsigned next_sh = data.common.shareds;
   if (has_sampler_meta) {
      data.fs.meta = (pco_range){ .start = next_sh, .count = 1U };
      next_sh += 1U;
   }
   data.common.shareds = MAX2(data.common.shareds, next_sh);

   pco_shader *sh = pco_trans_nir(ctx, b->shader, &data, mem_ctx);
   test_check(sh != NULL, "dxvk tex/cov/alphatst trans_nir");
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(sh) > 0U,
              "dxvk tex/cov/alphatst binary encode");
   const uint32_t *words = pco_shader_binary_data(sh);
   const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
   test_check(pco_volcanic_validate_binary(words, count, NULL),
              "dxvk tex/cov/alphatst binary validate");
   return sh;
}

static void test_volcanic_cube_gradients(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "cube_face_gradients");
   b.shader->info.internal = false;
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
   tex->op = nir_texop_txd;
   tex->sampler_dim = GLSL_SAMPLER_DIM_CUBE;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 3;
   tex->texture_index = tex->sampler_index = pco_pack_desc(0, 0);

   /* On -X the face axes are Z and -Y. Include radial components in
    * both derivatives; they must cancel, leaving positive zeroes.
    */
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                     nir_imm_vec3(&b, -2.0f, 0.5f, 1.0f));
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx,
                                     nir_imm_vec3(&b, -1.0f, 0.25f, 1.5f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy,
                                     nir_imm_vec3(&b, 1.0f, -0.75f, -0.5f));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   pco_data data = { 0 };
   test_check(pco_nir_lower_tex(b.shader, &data, ctx), "lower cube sample");
   while (nir_opt_constant_folding(b.shader) || nir_opt_copy_prop(b.shader))
      continue;

   const float expected[] = { -2.0f, 0.5f, 1.0f, 0.25f, 0, 0, 0.125f, 0, 0 };
   unsigned samples = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *smp = nir_instr_as_intrinsic(instr);
         if (smp->intrinsic != nir_intrinsic_smp_pco)
            continue;
         samples++;
         for (unsigned i = 0; i < ARRAY_SIZE(expected); i++) {
            nir_scalar value = nir_scalar_resolved(smp->src[0].ssa, i);
            test_check(nir_scalar_is_const(value) &&
                          nir_scalar_as_uint(value) == fui(expected[i]),
                       "cube direction and interleaved face gradients");
         }
      }
   }
   test_check(samples == 1, "one cube sample");
   ralloc_free(b.shader);
}

static void test_volcanic_dxvk_smp_alphatst_cov(pco_ctx *ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   assert(mem_ctx != NULL);

   /* 1. ISA_SMP encode/decode round-trip for 1D/2D/3D dims & all 4 LOD modes. */
   for (uint8_t dmn = 0U; dmn <= 2U; ++dmn) {
      for (uint8_t lodm = 0U; lodm <= 3U; ++lodm) {
         struct pco_volcanic_smp in = {
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 2U,
            .dmn = dmn,
            .lodm = lodm,
            .chan = 3U,
            .sb_mode = 3U,
            .pplod = (lodm <= 1U),
            .array = (dmn <= 1U && (lodm & 1U) != 0U),
            .img_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
            .smp_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4U),
            .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
            .lod = pco_vreg_none(),
         };
         uint32_t words[4] = { 0 };
         test_check(pco_volcanic_encode_smp(&in, words) == 3U,
                    "encode ISA_SMP 1D/2D/3D + lodm");
         struct pco_volcanic_smp dec = { 0 };
         unsigned len = 0U;
         test_check(pco_volcanic_decode_smp(words, 3U, &dec, &len) && len == 3U,
                    "decode ISA_SMP round-trip");
         test_check(dec.dmn == dmn && dec.lodm == lodm &&
                       dec.array == in.array,
                    "ISA_SMP dmn/lodm/array preserved");
      }
   }

   /* 2. Combined image samplers: texture() and unfiltered texelFetch(). */
   static const struct {
      enum glsl_sampler_dim dim;
      bool is_array;
      bool is_txf;
      unsigned coords;
      uint8_t expected_dmn;
   } smp_cases[] = {
      { GLSL_SAMPLER_DIM_1D, false, false, 1U, 0U },
      { GLSL_SAMPLER_DIM_1D, false, true, 1U, 0U },
      { GLSL_SAMPLER_DIM_3D, false, false, 3U, 2U },
      { GLSL_SAMPLER_DIM_3D, false, true, 3U, 2U },
      { GLSL_SAMPLER_DIM_2D, true, false, 3U, 1U },
      { GLSL_SAMPLER_DIM_2D, true, true, 3U, 1U },
      { GLSL_SAMPLER_DIM_CUBE, false, false, 3U, 2U },
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(smp_cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_smp_dim");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_variable *in_c = nir_variable_create(
         b.shader, nir_var_shader_in,
         smp_cases[i].is_txf ? glsl_ivec_type(smp_cases[i].coords)
                             : glsl_vector_type(GLSL_TYPE_FLOAT, smp_cases[i].coords),
         "coord");
      in_c->data.location = VARYING_SLOT_VAR0;
      if (smp_cases[i].is_txf)
         in_c->data.interpolation = INTERP_MODE_FLAT;

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, smp_cases[i].is_txf ? 2 : 1);
      tex->op = smp_cases[i].is_txf ? nir_texop_txf : nir_texop_tex;
      tex->sampler_dim = smp_cases[i].dim;
      tex->is_array = smp_cases[i].is_array;
      tex->dest_type = nir_type_float32;
      tex->coord_components = smp_cases[i].coords;
      tex->texture_index = pco_pack_desc(0U, 0U);
      tex->sampler_index = pco_pack_desc(0U, 0U);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_var(&b, in_c));
      if (smp_cases[i].is_txf)
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_var(&b, out_c, &tex->def, 0xf);

      pco_shader *sh = compile_volcanic_tex_test_fs(ctx, &b, mem_ctx, 1U, false, false);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool saw_dim = false;
      for (unsigned w = 0, len; w < count; w += len) {
         len = pco_volcanic_packet_len(words + w, count - w);
         struct pco_volcanic_smp dec;
         if (pco_volcanic_decode_smp(words + w, len, &dec, NULL) &&
             dec.dmn == smp_cases[i].expected_dmn &&
             dec.array == smp_cases[i].is_array) {
            const pco_range point = sh->data.common.point_sampler;
            test_check(sh->data.common.uses.point_sampler == smp_cases[i].is_txf,
                       "only fetches require the static point sampler");
            if (smp_cases[i].is_txf) {
               test_check(dec.smp_base.bank == PCO_VOLCANIC_BANK_SH &&
                             dec.smp_base.index == point.start + point.count,
                          "texelFetch uses the point sampler heap index");
            }
            saw_dim = true;
         }
      }
      test_check(saw_dim, "expected 1D/2D/3D ISA_SMP dmn emitted");
      ralloc_free(b.shader);
   }

   /* 2b. Vertex shader 1D & 3D textureLod(stage=0). */
   {
      for (unsigned d = 0U; d < 2U; ++d) {
         bool is_3d = (d == 1U);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(ctx), "volcanic_vs_smp_dim");
         b.shader->info.internal = false;
         nir_variable *in0 = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec4_type(), "in0");
         in0->data.location = VERT_ATTRIB_GENERIC0;
         nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                                 glsl_vec4_type(), "pos");
         pos->data.location = VARYING_SLOT_POS;

         nir_def *attr = nir_load_var(&b, in0);
         nir_def *coord = is_3d ? nir_channels(&b, attr, 0x7) : nir_channel(&b, attr, 0);
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
         tex->op = nir_texop_txl;
         tex->sampler_dim = is_3d ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_1D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = is_3d ? 3U : 1U;
         tex->texture_index = pco_pack_desc(0U, 0U);
         tex->sampler_index = pco_pack_desc(0U, 0U);
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_channel(&b, attr, 3));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_store_var(&b, pos, &tex->def, 0xf);

         pco_binding_data bind0 = {
            .range = { .start = 0U, .count = 16U, .stride = 16U },
            .is_img_smp = true,
            .used = true,
         };
         pco_data data = { 0 };
         data.vs.attrib_formats[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         data.common.desc_sets[0].used = true;
         data.common.desc_sets[0].binding_count = 1U;
         data.common.desc_sets[0].bindings = &bind0;
         data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 16U };
         data.common.shareds = 16U;
         pco_preprocess_nir(ctx, b.shader, &data);
         pco_lower_nir(ctx, b.shader, &data);
         pco_postprocess_nir(ctx, b.shader, &data);
         data.vs.attribs[VERT_ATTRIB_GENERIC0] = (pco_range){ .start = 0U, .count = 4U };
         data.common.vtxins = 4U;
         data.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
         data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){ .start = 4U, .count = 1U };
         data.vs.vtxouts = 5U;

         pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "vs 1D/3D smp trans_nir");
         pco_process_ir(ctx, sh);
         pco_encode_ir(ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                       pco_shader_binary_size(sh) > 0U,
                    "vs 1D/3D smp binary encode");
         const uint32_t *words = pco_shader_binary_data(sh);
         const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         test_check(pco_volcanic_validate_binary(words, count, NULL),
                    "vs 1D/3D smp validate");
         ralloc_free(b.shader);
      }
   }

   /* 3. textureGrad() (PCO_LOD_MODE_GRADIENTS -> ISA_SMP lodm=2) for 2D/3D/Cube. */
   const struct {
      enum glsl_sampler_dim dim;
      unsigned comps;
      bool array;
   } gradients[] = {
      { GLSL_SAMPLER_DIM_2D, 2, false },
      { GLSL_SAMPLER_DIM_3D, 3, false },
      { GLSL_SAMPLER_DIM_CUBE, 3, false },
      { GLSL_SAMPLER_DIM_CUBE, 3, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gradients); ++i) {
      const unsigned comps = gradients[i].comps;
      const unsigned coords = comps + gradients[i].array;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_txd_grad");
      b.shader->info.internal = false;
      nir_variable *in_c = nir_variable_create(
         b.shader, nir_var_shader_in,
         glsl_vector_type(GLSL_TYPE_FLOAT, coords), "uv");
      in_c->data.location = VARYING_SLOT_VAR0;
      nir_variable *in_ddx = nir_variable_create(
         b.shader, nir_var_shader_in,
         glsl_vector_type(GLSL_TYPE_FLOAT, comps), "ddx");
      in_ddx->data.location = VARYING_SLOT_VAR1;
      nir_variable *in_ddy = nir_variable_create(
         b.shader, nir_var_shader_in,
         glsl_vector_type(GLSL_TYPE_FLOAT, comps), "ddy");
      in_ddy->data.location = VARYING_SLOT_VAR2;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txd;
      tex->sampler_dim = gradients[i].dim;
      tex->is_array = gradients[i].array;
      tex->dest_type = nir_type_float32;
      tex->coord_components = coords;
      tex->texture_index = pco_pack_desc(0U, 0U);
      tex->sampler_index = pco_pack_desc(0U, 0U);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_var(&b, in_c));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_load_var(&b, in_ddx));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_load_var(&b, in_ddy));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_var(&b, out_c, &tex->def, 0xf);

      pco_shader *sh = compile_volcanic_tex_test_fs(ctx, &b, mem_ctx, 1U, false, false);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool saw_grad = false;
      for (unsigned w = 0, len; w < count; w += len) {
         len = pco_volcanic_packet_len(words + w, count - w);
         struct pco_volcanic_smp dec;
         if (pco_volcanic_decode_smp(words + w, len, &dec, NULL) &&
             dec.dmn == comps - 1 && dec.array == gradients[i].array &&
             !dec.dref && dec.lodm == 2U)
            saw_grad = true;
      }
      test_check(saw_grad, "textureGrad ISA_SMP LOD mode");
      ralloc_free(b.shader);
   }

   /* A shadow lookup must compare before filtering. Gathers still compare
    * individual raw taps, not a filtered result.
    */
   const struct {
      nir_texop op;
      bool array;
      unsigned lodm;
      bool cube;
   } shadows[] = {
      { nir_texop_tex, false, 3, false },
      { nir_texop_txl, true, 1, false },
      { nir_texop_txd, true, 2, false },
      { nir_texop_tg4, false, 1, false },
      { nir_texop_tex, false, 3, true },
      { nir_texop_txl, true, 1, true },
      { nir_texop_txd, false, 2, true },
      { nir_texop_txd, true, 2, true },
      { nir_texop_tg4, false, 1, true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(shadows); i++) {
      const bool gather = shadows[i].op == nir_texop_tg4;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_shadow");
      b.shader->info.internal = false;
      nir_variable *in_uvz = nir_variable_create(b.shader, nir_var_shader_in,
                                                 glsl_vec4_type(), "uvz");
      in_uvz->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *uvz = nir_load_var(&b, in_uvz);
      const unsigned extra = shadows[i].op == nir_texop_txd ? 2 :
                             shadows[i].op == nir_texop_txl ? 1 : 0;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2 + extra);
      tex->op = shadows[i].op;
      tex->sampler_dim = shadows[i].cube ? GLSL_SAMPLER_DIM_CUBE : GLSL_SAMPLER_DIM_2D;
      tex->is_shadow = true;
      tex->is_new_style_shadow = true;
      tex->dest_type = nir_type_float32;
      tex->is_array = shadows[i].array;
      tex->coord_components = (shadows[i].cube ? 3 : 2) + tex->is_array;
      tex->texture_index = pco_pack_desc(0U, 0U);
      tex->sampler_index = pco_pack_desc(0U, 0U);
      nir_def *coords = nir_trim_vector(&b, uvz, tex->coord_components);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coords);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_channel(&b, uvz, 2));
      if (tex->op == nir_texop_txl)
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_channel(&b, uvz, 0));
      if (tex->op == nir_texop_txd) {
         const unsigned mask = shadows[i].cube ? 0x7 : 0x3;
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ddx, nir_channels(&b, uvz, mask));
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_ddy, nir_channels(&b, uvz, mask << 1));
      }
      nir_def_init(&tex->instr, &tex->def, gather ? 4 : 1, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_var(&b, out_c, gather ? &tex->def : nir_replicate(&b, &tex->def, 4), 0xf);

      pco_shader *sh = compile_volcanic_tex_test_fs(ctx, &b, mem_ctx, 1U, false, true);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool post_sample_fcomp = false;
      unsigned samples = 0;
      for (unsigned w = 0, len; w < count; w += len) {
         len = pco_volcanic_packet_len(words + w, count - w);
         struct pco_volcanic_smp smp;
         if (pco_volcanic_decode_smp(words + w, len, &smp, NULL)) {
            samples++;
            test_check(smp.dref == !gather && !!(words[w + 2] & BITFIELD_BIT(7)) == !gather &&
                          smp.dmn == (shadows[i].cube ? 2 : 1) &&
                          smp.array == shadows[i].array && smp.lodm == shadows[i].lodm &&
                          smp.sb_mode == (gather ? 4 : 3),
                       "shadow SMP depth comparison, layer and LOD mode");
         }
         struct pco_volcanic_fop fop;
         /* Cube gradient projection also compares axes before the sample. */
         if (samples && pco_volcanic_decode_fop(words + w, len, &fop, NULL) &&
             fop.op == PCO_VOLCANIC_FOP_FCOMP)
            post_sample_fcomp = true;
      }
      test_check(samples == 1 && post_sample_fcomp == gather,
                 "only shadow gathers compare after sampling");
      ralloc_free(b.shader);
   }

   /* 5. alpha_to_coverage (PCO_PCK_FMT_COV) for 1x and 4x MSAA + gl_SampleMask. */
   for (unsigned s = 0U; s < 2U; ++s) {
      unsigned samples = (s == 0U) ? 1U : 4U;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "volcanic_pck_cov");
      b.shader->info.internal = false;
      nir_variable *in_a = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_float_type(), "alpha");
      in_a->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *a = nir_load_var(&b, in_a);
      nir_def *cov = nir_alpha_to_coverage(&b, a);
      if (samples == 1U) {
         nir_variable *out_m = nir_variable_create(b.shader, nir_var_shader_out,
                                                   glsl_int_type(), "smask");
         out_m->data.location = FRAG_RESULT_SAMPLE_MASK;
         nir_store_var(&b, out_m, nir_u2u32(&b, cov), 0x1);
         nir_store_var(&b, out_c, nir_vec4(&b, a, a, a, a), 0xf);
      } else {
         nir_def *cf = nir_u2f32(&b, nir_u2u32(&b, cov));
         nir_store_var(&b, out_c, nir_vec4(&b, cf, a, a, a), 0xf);
      }

      pco_shader *sh = compile_volcanic_tex_test_fs(
         ctx, &b, mem_ctx, samples, samples == 1U, true);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool saw_pix_x = false;
      for (unsigned w = 0, len; w < count; w += len) {
         len = pco_volcanic_packet_len(words + w, count - w);
         struct pco_volcanic_mov mv;
         struct pco_volcanic_int iv;
         struct pco_volcanic_bit bv;
         if ((pco_volcanic_decode_mov(words + w, len, &mv, NULL) &&
              mv.src.bank == PCO_VOLCANIC_BANK_SR &&
              mv.src.index == PCO_VOLCANIC_SR_PIX_X) ||
             (pco_volcanic_decode_int(words + w, len, &iv, NULL) &&
              iv.src0.bank == PCO_VOLCANIC_BANK_SR &&
              iv.src0.index == PCO_VOLCANIC_SR_PIX_X) ||
             (pco_volcanic_decode_bit(words + w, len, &bv, NULL) &&
              bv.src0.bank == PCO_VOLCANIC_BANK_SR &&
              bv.src0.index == PCO_VOLCANIC_SR_PIX_X))
            saw_pix_x = true;
      }
      test_check(saw_pix_x, "PCO_PCK_FMT_COV dithers using SR_PIX_X");
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_psb_wr_validator(pco_ctx *ctx)
{
   uint32_t w[4] = { 0 };
   struct pco_volcanic_psb_wr psb = {
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = 1U,
      .wr_mode = 1U,
      .end_flag = true,
      .fmt_src0 = 2U,
      .fmt_src1 = 1U,
      .write_mask = 2U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .src1 = pco_vreg_none(),
      .pout = 0U,
   };
   test_check(pco_volcanic_psb_wr_is_valid(&psb), "valid wr_mode=1 TEMP(0)");
   test_check(pco_volcanic_encode_psb_wr(&psb, w) == 1U,
              "encode wr_mode=1 TEMP(0)");

   psb.src0 = pco_vreg(PCO_VOLCANIC_BANK_VI, 0U);
   test_check(pco_volcanic_encode_psb_wr(&psb, w) > 0U,
              "encode wr_mode=1 VI(0)");

   /* Direct POUTWRITE (wr_mode=1) forbids SLOT, SC, and SH source banks. */
   const struct pco_volcanic_reg bad_srcs[] = {
      pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
      pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3U),
      pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_srcs); ++i) {
      struct pco_volcanic_psb_wr bad = psb;
      bad.src0 = bad_srcs[i];
      bad.src1 = pco_vreg_none();
      test_check(!pco_volcanic_psb_wr_is_valid(&bad),
                 "reject wr_mode=1 src0 SLOT/SC");
      test_check(pco_volcanic_encode_psb_wr(&bad, w) == 0U,
                 "encode rejects wr_mode=1 src0 SLOT/SC");

      bad.src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U);
      bad.src1 = bad_srcs[i];
      test_check(!pco_volcanic_psb_wr_is_valid(&bad),
                 "reject wr_mode=1 src1 SLOT/SC");
      test_check(pco_volcanic_encode_psb_wr(&bad, w) == 0U,
                 "encode rejects wr_mode=1 src1 SLOT/SC");
   }

   /* EMITPIX.FREEP (wr_mode=3) legitimately consumes SLOT(0) or SH(0). */
   struct pco_volcanic_psb_wr freep = {
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .wr_mode = 3U,
      .emit_tile_done = true,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
      .src1 = pco_vreg_none(),
      .pout = 0U,
   };
   uint32_t freep_w[4] = { 0 };
   unsigned freep_len = pco_volcanic_encode_psb_wr(&freep, freep_w);
   test_check(freep_len == 3U && pco_volcanic_psb_wr_is_valid(&freep),
              "encode wr_mode=3 SLOT(0)");

   /* Binary validator catches raw wr_mode=1 with SLOT src0 even if unencoded. */
   uint32_t bad_stream[6] = { 0 };
   uint32_t ctrl_w[4] = { 0 };
   test_check(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                 .op = PCO_VOLCANIC_CTRL_OLCHK,
                 .imm = 1U,
              }, ctrl_w) == 1U, "olchk prefix");
   bad_stream[0] = ctrl_w[0];
   memcpy(&bad_stream[1], freep_w, freep_len * sizeof(uint32_t));
   bad_stream[2] &= ~(1U << 24); /* flip wr_mode from 3 to 1 */
   struct pco_volcanic_psb_wr decoded = { 0 };
   unsigned dlen = 0U;
   test_check(pco_volcanic_decode_psb_wr(&bad_stream[1], freep_len, &decoded, &dlen) &&
              dlen == freep_len && decoded.wr_mode == 1U &&
              decoded.src0.bank == PCO_VOLCANIC_BANK_SLOT,
              "raw wr_mode=1 SLOT(0) bitstream decodes");
   test_check(pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                 .op = PCO_VOLCANIC_CTRL_END,
              }, ctrl_w) == 1U, "end suffix");
   bad_stream[1 + freep_len] = ctrl_w[0];
   unsigned fail_dw = 0U;
   test_check(!pco_volcanic_validate_binary(bad_stream, 2U + freep_len, &fail_dw) &&
              fail_dw == 1U,
              "binary validator rejects raw wr_mode=1 SLOT(0) at exact dword");

   /* bgnd_clear_usc must stage constants through distinct temp regs and pass validation. */
   const uint32_t packed[4] = { 0x3f800000U, 0x3f000000U, 0x3e800000U, 0x00000000U };
   const unsigned counts[3] = { 1U, 2U, 4U };
   for (unsigned ci = 0; ci < ARRAY_SIZE(counts); ++ci) {
      const unsigned wc = counts[ci];
      uint32_t usc[32] = { 0 };
      const uint32_t ndw = pco_volcanic_build_bgnd_clear_usc(packed, wc, usc);
      test_check(ndw > 0U && ndw <= ARRAY_SIZE(usc), "bgnd_clear_usc size");
      test_check(pco_volcanic_validate_binary(usc, ndw, NULL),
                 "bgnd_clear_usc passes binary validator");

      unsigned pos = 0U;
      for (unsigned i = 0; i < wc; ++i) {
         if (packed[i] != 0U) {
            struct pco_volcanic_ctrl limm = { 0 };
            unsigned len = 0U;
            test_check(pco_volcanic_decode_ctrl(usc + pos, ndw - pos, &limm, &len) &&
                       limm.op == PCO_VOLCANIC_CTRL_LIMM &&
                       limm.dst == (i & 3U) && limm.imm == packed[i],
                       "bgnd_clear_usc CTRL.LIMM sl");
            pos += len;
         }

         struct pco_volcanic_int iadd = { 0 };
         unsigned len = 0U;
         test_check(pco_volcanic_decode_int(usc + pos, ndw - pos, &iadd, &len) &&
                    iadd.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                    iadd.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                    iadd.dst0.index == i &&
                    iadd.src0.bank == (packed[i] != 0U ? PCO_VOLCANIC_BANK_SLOT
                                                       : PCO_VOLCANIC_BANK_SC) &&
                    iadd.src1.bank == PCO_VOLCANIC_BANK_SC &&
                    iadd.src1.index == 0U,
                    "bgnd_clear_usc stages through temp reg");
         pos += len;
      }

      unsigned len = 0U;
      struct pco_volcanic_ctrl olchk = { 0 };
      test_check(pco_volcanic_decode_ctrl(usc + pos, ndw - pos, &olchk, &len) &&
                 olchk.op == PCO_VOLCANIC_CTRL_OLCHK,
                 "bgnd_clear_usc CTRL.OLCHK");
      pos += len;

      for (unsigned i = 0; i < wc; ++i) {
         struct pco_volcanic_psb_wr wr = { 0 };
         test_check(pco_volcanic_decode_psb_wr(usc + pos, ndw - pos, &wr, &len) &&
                    wr.wr_mode == 1U && wr.pout == i &&
                    wr.fence_wait == (i == 0U ? 1U : 0U) &&
                    wr.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                    wr.src0.index == i &&
                    wr.end_flag == (i + 1U == wc),
                    "bgnd_clear_usc wr_mode=1 reads distinct temp reg");
         pos += len;
         if (i + 1U < wc) {
            test_check(pos + 2U <= ndw &&
                       usc[pos] == 0x0000029cU &&
                       usc[pos + 1U] == 0x80040000U,
                       "bgnd_clear_usc drains D0 before next PSB_WR");
            pos += 2U;
         }
      }

      struct pco_volcanic_ctrl end = { 0 };
      test_check(pco_volcanic_decode_ctrl(usc + pos, ndw - pos, &end, &len) &&
                 end.op == PCO_VOLCANIC_CTRL_END && pos + len == ndw,
                 "bgnd_clear_usc terminates with CTRL.END");
   }

   /* Constant-output fragment shader must pass binary validation without SLOT/SC PSB_WR. */
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_ctx_nir_options(ctx),
                                                  "volcanic_const_pout_validator");
   b.shader->info.internal = false;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_imm_vec4(&b, 0.125f, 0.25f, 0.5f, 1.0f), 0xf);

   pco_data data = { 0 };
   data.fs.z_replicate = ~0u;
   data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0, .count = 1 };
   data.fs.meta = (pco_range){ .start = 0, .count = 1 };
   data.common.shareds = 1U;
   data.fs.rasterization_samples = 1U;
   const nir_lower_blend_channel replace = {
      .func = PIPE_BLEND_ADD,
      .src_factor = PIPE_BLENDFACTOR_ONE,
      .dst_factor = PIPE_BLENDFACTOR_ZERO,
   };
   data.fs.blend_opts.scalar_blend_const = true;
   data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
   data.fs.blend_opts.rt[0].rgb = replace;
   data.fs.blend_opts.rt[0].alpha = replace;
   data.fs.blend_opts.rt[0].colormask = 0xfU;

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
   test_check(sh != NULL, "const_pout trans_nir");
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
              "const_pout encode OK");
   const uint32_t *words = pco_shader_binary_data(sh);
   const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
   test_check(pco_volcanic_validate_binary(words, ndw, NULL),
              "const_pout passes binary validator");
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_descriptor_indexing(pco_ctx *volcanic_ctx)
{
   /* 1. ISA_SMP 10-bit img_base/smp_base encoding/decoding across SH/TEMP/VI/SLOT. */
   const struct {
      struct pco_volcanic_reg img_base;
      struct pco_volcanic_reg smp_base;
   } smp_cases[] = {
      { { PCO_VOLCANIC_BANK_TEMP, 123U }, { PCO_VOLCANIC_BANK_SLOT, 3U } },
      { { PCO_VOLCANIC_BANK_VI, 45U }, { PCO_VOLCANIC_BANK_TEMP, 255U } },
      { { PCO_VOLCANIC_BANK_SH, 260U }, { PCO_VOLCANIC_BANK_VI, 7U } },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(smp_cases); i++) {
      struct pco_volcanic_smp smp = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_wait = 1U,
         .fence_set = 0U,
         .dmn = 1U,
         .lodm = 3U,
         .chan = 3U,
         .sb_mode = 3U,
         .fcnorm = true,
         .img_base = smp_cases[i].img_base,
         .smp_base = smp_cases[i].smp_base,
         .coord = { PCO_VOLCANIC_BANK_TEMP, 4U },
         .dst = { PCO_VOLCANIC_BANK_TEMP, 8U },
         .lod = { PCO_VOLCANIC_BANK_NONE, 0U },
         .lod_mode = 3U,
      };
      uint32_t enc[4] = { 0 };
      uint32_t rt[4] = { 0 };
      unsigned dlen = 0U;
      test_check(pco_volcanic_encode_smp(&smp, enc) == 3U,
                 "volcanic SMP encode with dynamic img_base/smp_base bank");
      struct pco_volcanic_smp dec = { 0 };
      test_check(pco_volcanic_decode_smp(enc, 3U, &dec, &dlen) && dlen == 3U,
                 "volcanic SMP decode with dynamic img_base/smp_base bank");
      test_check(dec.img_base.bank == smp.img_base.bank &&
                    dec.img_base.index == smp.img_base.index,
                 "volcanic SMP img_base bank/index round-trip");
      test_check(dec.smp_base.bank == smp.smp_base.bank &&
                    dec.smp_base.index == smp.smp_base.index,
                 "volcanic SMP smp_base bank/index round-trip");
      test_check(pco_volcanic_encode_smp(&dec, rt) == 3U &&
                    rt[0] == enc[0] && rt[1] == enc[1] && rt[2] == enc[2],
                 "volcanic SMP dynamic bank re-encode exact");
   }

   /* 2. FS read_first_invocation -> SETL/SAVL reserves sl3 cleanly. */
   {
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_fs_read_first");
      b.shader->info.internal = false;
      nir_variable *in_v = nir_variable_create(b.shader, nir_var_shader_in,
                                               glsl_vec4_type(), "v");
      in_v->data.location = VARYING_SLOT_VAR0;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *v = nir_load_var(&b, in_v);
      nir_def *x = nir_f2u32(&b, nir_channel(&b, v, 0));
      nir_def *first = nir_read_first_invocation(&b, x);
      nir_def *f0 = nir_fmul_imm(&b, nir_u2f32(&b, first), 0.1427f);
      nir_def *f1 = nir_fadd_imm(&b, f0, 0.5711f);
      nir_store_var(&b, out_c, nir_vec4(&b, f1, f0, nir_channel(&b, v, 2), nir_imm_float(&b, 1.0f)), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0U;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.scalar_blend_const = true;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].rgb = replace;
      data.fs.blend_opts.rt[0].alpha = replace;
      data.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 12U };
      data.common.coeffs = 12U;
      data.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      data.common.shareds = 1U;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "fs read_first_invocation trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "fs read_first_invocation encode OK");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_sl3_bit_wr = false;
      bool saw_sl3_int_rd = false;
      bool limm_hit_sl3 = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_bit bit;
         struct pco_volcanic_int alu_int;
         if (pco_volcanic_decode_bit(words + i, len, &bit, NULL) &&
             bit.dst0.bank == PCO_VOLCANIC_BANK_SLOT && bit.dst0.index == 3U) {
            saw_sl3_bit_wr = true;
         }
         if (pco_volcanic_decode_int(words + i, len, &alu_int, NULL) &&
             alu_int.src0.bank == PCO_VOLCANIC_BANK_SLOT && alu_int.src0.index == 3U) {
            saw_sl3_int_rd = true;
         }
         if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
             ctrl.op == PCO_VOLCANIC_CTRL_LIMM && ctrl.dst == 3U) {
            limm_hit_sl3 = true;
         }
      }
      test_check(saw_sl3_bit_wr && saw_sl3_int_rd && !limm_hit_sl3,
                 "FS read_first_invocation broadcasts via sl3 and keeps sl3 reserved");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 3. Compute in_memory dynamic descriptor indexing + inline UBO + non-uniform sampler2D[]. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_in_memory_desc_idx");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      const struct glsl_type *sampler_arr =
         glsl_array_type(glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
                         8, 0);
      nir_variable *tex_var = nir_variable_create(b.shader, nir_var_uniform, sampler_arr, "texs");
      tex_var->data.descriptor_set = 0;
      tex_var->data.binding = 3;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *idx = nir_iand_imm(&b, lid, 3U);

      /* Inline UBO load (binding 0, byte offset 4). */
      nir_def *iub_idx = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                                   .desc_set = 0, .binding = 0,
                                                   .desc_type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK);
      nir_def *iub_desc = nir_load_vulkan_descriptor(&b, 2, 32, iub_idx,
                                                     .desc_type = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK);
      nir_def *iub_val = nir_load_ubo(&b, 1, 32, iub_desc,
                                      nir_imm_int(&b, 4), .align_mul = 4, .range = 16);

      /* Dynamic UBO array load (binding 1). */
      nir_def *ubo_base = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                                    .desc_set = 0, .binding = 1,
                                                    .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_def *ubo_re = nir_vulkan_resource_reindex(&b, 32, ubo_base, idx,
                                                    .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_def *ubo_desc = nir_load_vulkan_descriptor(&b, 2, 32, ubo_re,
                                                     .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_def *ubo_val = nir_load_ubo(&b, 1, 32, ubo_desc,
                                      nir_imm_int(&b, 0), .align_mul = 4, .range = 16);

      /* Dynamic combined sampler2D array sample with non_uniform flags (binding 3). */
      nir_deref_instr *tex_deref =
         nir_build_deref_array(&b, nir_build_deref_var(&b, tex_var), idx);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_non_uniform = true;
      tex->sampler_non_uniform = true;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_vec2(&b, nir_imm_float(&b, 0.5f),
                                                 nir_imm_float(&b, 0.5f)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      /* Dynamic SSBO array store (binding 2). */
      nir_def *ssbo_base = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                                     .desc_set = 0, .binding = 2,
                                                     .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *ssbo_re = nir_vulkan_resource_reindex(&b, 32, ssbo_base, idx,
                                                     .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *ssbo_desc = nir_load_vulkan_descriptor(&b, 2, 32, ssbo_re,
                                                      .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_def *sum = nir_iadd(&b, nir_iadd(&b, iub_val, ubo_val),
                              nir_f2u32(&b, nir_channel(&b, &tex->def, 0)));
      nir_store_ssbo(&b, sum, ssbo_desc, nir_ishl_imm(&b, lid, 2),
                     .write_mask = 1, .align_mul = 4);

      pco_binding_data bindings[4] = {
         [0] = { .is_inline_ubo = true, .offset = 0U, .stride = 16U,
                 .tex_slot_offset = ~0U, .tex_slot_stride = 0U },
         [1] = { .offset = 64U, .stride = 16U,
                 .tex_slot_offset = ~0U, .tex_slot_stride = 0U },
         [2] = { .offset = 128U, .stride = 16U,
                 .tex_slot_offset = ~0U, .tex_slot_stride = 0U },
         [3] = { .is_img_smp = true, .offset = 192U, .stride = 32U,
                 .tex_slot_offset = 0U, .tex_slot_stride = 2U },
      };
      pco_data data = { 0 };
      data.common.desc_sets[0].binding_count = ARRAY_SIZE(bindings);
      data.common.desc_sets[0].bindings = bindings;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      test_check(data.common.desc_sets[0].dynamic_access &&
                    data.common.desc_sets[0].in_memory,
                 "volcanic promoted dynamic descriptor set to in_memory");

      data.cs.workgroup_size[0] = 128U;
      data.cs.workgroup_size[1] = 1U;
      data.cs.workgroup_size[2] = 1U;
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = (pco_range){ .start = 0U, .count = 1U };
      data.common.vtxins = 1U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      data.common.shareds = 4U;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "volcanic in_memory compute trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "volcanic in_memory compute encode OK");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_dyn_smp = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         struct pco_volcanic_smp smp;
         if (pco_volcanic_decode_smp(words + i, len, &smp, NULL) &&
             smp.img_base.bank != PCO_VOLCANIC_BANK_SH &&
             smp.smp_base.bank != PCO_VOLCANIC_BANK_SH) {
            saw_dyn_smp = true;
         }
      }
      test_check(saw_dyn_smp,
                 "volcanic in_memory compute emitted non-SH ISA_SMP img_base/smp_base");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_volcanic_pck_prog_and_smp_wrt(pco_ctx *volcanic_ctx)
{
   /* 1. ISA_TAP GetTexelAddress round-trip (1-dw default elision + 2-dw). */
   {
      struct pco_volcanic_tap tap_elided = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_wait = 0U,
         .fence_set = 0U,
         .oob_pred_en = true,
         .dim_flags = 2U,
         .dst = { PCO_VOLCANIC_BANK_TEMP, 8U },
         .img_base = { PCO_VOLCANIC_BANK_SH, 0U },
         .img_off = { PCO_VOLCANIC_BANK_IMM, 0U },
         .coord = { PCO_VOLCANIC_BANK_TEMP, 0U },
      };
      uint32_t enc1[4] = { 0 };
      unsigned len1 = pco_volcanic_encode_tap(&tap_elided, enc1);
      test_check(len1 == 1U, "default-W1 tap elides to 1 dword");
      struct pco_volcanic_tap dec1 = { 0 };
      unsigned dlen1 = 0U;
      test_check(pco_volcanic_decode_tap(enc1, len1, &dec1, &dlen1) && dlen1 == 1U,
                 "elided tap decode OK");
      test_check(dec1.cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                 dec1.sf == PCO_VOLCANIC_SF_1 &&
                 dec1.oob_pred_en && dec1.dim_flags == 2U &&
                 dec1.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec1.dst.index == 8U,
                 "elided tap roundtrip preserves fields");

      struct pco_volcanic_tap tap = tap_elided;
      tap.coord = (struct pco_volcanic_reg){ PCO_VOLCANIC_BANK_TEMP, 32U };
      tap.img_base = (struct pco_volcanic_reg){ PCO_VOLCANIC_BANK_SH, 16U };
      uint32_t enc[4] = { 0 };
      unsigned len = pco_volcanic_encode_tap(&tap, enc);
      test_check(len == 2U, "non-default tap encodes to 2 dwords");
      struct pco_volcanic_tap dec = { 0 };
      unsigned dlen = 0U;
      test_check(pco_volcanic_decode_tap(enc, len, &dec, &dlen) && dlen == 2U,
                 "tap decode OK");
      test_check(dec.cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                 dec.sf == PCO_VOLCANIC_SF_1 &&
                 dec.oob_pred_en && dec.dim_flags == 2U &&
                 dec.dst.bank == PCO_VOLCANIC_BANK_TEMP && dec.dst.index == 8U &&
                 dec.img_base.bank == PCO_VOLCANIC_BANK_SH && dec.img_base.index == 16U &&
                 dec.coord.bank == PCO_VOLCANIC_BANK_TEMP && dec.coord.index == 32U,
                 "tap roundtrip preserves fields");
   }

   /* 2. Direct PCO IR: PCO_OP_PCK compute multi-channel, PCO_OP_PCK_PROG
    *    (constant + dynamic), and PCO_OP_SMP_WRT.
    */
   {
      pco_builder b = volcanic_schedule_test_builder(volcanic_ctx,
                                                     "volcanic_direct_pck_prog");
      pco_shader *sh = b.func->parent_shader;
      sh->data.common.temps = 16U;
      sh->data.common.shareds = 16U;
      sh->data.common.uses.point_sampler = true;
      sh->data.common.point_sampler = (pco_range){ .start = 8U, .count = 4U };

      pco_ref dst0 = pco_ref_hwreg_vec(0U, PCO_REG_CLASS_TEMP, 4U);
      pco_ref src_v4 = pco_ref_hwreg_vec(4U, PCO_REG_CLASS_TEMP, 4U);
      pco_ref src_v2 = pco_ref_hwreg_vec(4U, PCO_REG_CLASS_TEMP, 2U);
      pco_ref fmt_dyn = pco_ref_hwreg(8U, PCO_REG_CLASS_TEMP);
      pco_ref coords_data = pco_ref_hwreg_vec(4U, PCO_REG_CLASS_TEMP, 7U);
      pco_ref img_sh = pco_ref_hwreg_vec(0U, PCO_REG_CLASS_SHARED, 4U);
      pco_ref smp_sh = pco_ref_hwreg_vec(8U, PCO_REG_CLASS_SHARED, 4U);

      /* Multi-channel compute PCO_OP_PCK must not clamp count to 1. */
      pco_pck(&b, pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP), src_v4,
              .pck_fmt = PCO_PCK_FMT_U8888, .scale = true, .rpt = 4U);
      pco_pck(&b, pco_ref_hwreg(1U, PCO_REG_CLASS_TEMP), src_v2,
              .pck_fmt = PCO_PCK_FMT_F16F16, .rpt = 2U);

      /* Constant PCO_OP_PCK_PROG across packed formats + INVALID skip. */
      const enum pco_pck_format fmts[] = {
         PCO_PCK_FORMAT_U8888,
         PCO_PCK_FORMAT_S8888,
         PCO_PCK_FORMAT_F111110,
         PCO_PCK_FORMAT_U1010102,
         PCO_PCK_FORMAT_S1010102,
         PCO_PCK_FORMAT_F16F16,
         PCO_PCK_FORMAT_U1616,
         PCO_PCK_FORMAT_S1616,
         PVR_PCK_FORMAT_INVALID,
      };
      for (unsigned i = 0U; i < ARRAY_SIZE(fmts); i++) {
         pco_pck_prog(&b, dst0, src_v4, pco_ref_imm32(fmts[i]),
                      .scale = (i < 2U || i == 3U || i == 4U || i >= 6U),
                      .roundzero = (i & 1U) != 0U,
                      .rpt = 4U);
      }

      /* Dynamic PCO_OP_PCK_PROG + PCO_OP_SMP_WRT. */
      pco_pck_prog(&b, dst0, src_v4, fmt_dyn, .scale = true, .rpt = 4U);
      pco_smp_wrt(&b, pco_ref_drc(PCO_DRC_0), img_sh, coords_data, smp_sh,
                  pco_ref_null(), pco_ref_imm8(4U),
                  .dim = PCO_DIM_2D, .lod_mode = PCO_LOD_MODE_REPLACE,
                  .nncoords = true, .pplod = true, .end = true);

      test_check(pco_encode_volcanic_shader(volcanic_ctx, sh),
                 "direct pck.prog + smp.wrt encode OK");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned dw = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, dw, NULL, NULL, NULL, NULL, NULL);

      bool saw_u8888_4 = false, saw_f16f16_2 = false, saw_pred_mov = false,
           saw_tap = false, saw_st = false;
      for (unsigned i = 0U, len; i < dw; i += len) {
         len = pco_volcanic_packet_len(words + i, dw - i);
         struct pco_volcanic_mov m;
         struct pco_volcanic_tap t;
         struct pco_volcanic_dma d;
         if (pco_volcanic_decode_mov(words + i, len, &m, NULL) &&
             m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
             m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM) {
            if (m.idx_addr.index == 59U && m.idx_mod.index == 4U)
               saw_u8888_4 = true;
            if (m.idx_addr.index == 14U && m.idx_mod.index == 2U)
               saw_f16f16_2 = true;
            if (m.cc == PCO_VOLCANIC_CC_P0 && m.idx_addr.index != 0U)
               saw_pred_mov = true;
         } else if (pco_volcanic_decode_tap(words + i, len, &t, NULL) &&
                    t.oob_pred_en && t.dim_flags == 2U) {
            saw_tap = true;
         } else if (pco_volcanic_decode_dma(words + i, len, &d, NULL) &&
                    d.op == PCO_VOLCANIC_DMA_ST &&
                    d.cc == PCO_VOLCANIC_CC_NOT_P0 &&
                    d.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
                    d.burst_bytes.index == 16U) {
            saw_st = true;
         }
      }
      test_check(saw_u8888_4 && saw_f16f16_2 && saw_pred_mov && saw_tap && saw_st,
                 "direct IR emitted multi-ch pck, predicated pck.prog, and tap+dma.st");
      ralloc_free(sh);
   }

   /* After skipping invalid formats, split uniquely identifies the two
    * unscaled conversions used by formatless stores.
    */
   for (unsigned fmt = 0; fmt < PIPE_FORMAT_COUNT; fmt++) {
      bool scale, roundzero, split;
      enum pco_pck_format pack =
         pco_pipe_to_pck_format(fmt, &scale, &roundzero, &split);
      if (pack != ~0U && !scale)
         assert(pack == (split ? PCO_PCK_FORMAT_F16F16 : PCO_PCK_FORMAT_F111110));
   }

   /* 3. Typed compute & fragment imageStore across packed/int formats +
    *    formatless dynamic imageStore + compute imageLoad+imageStore.
    */
   static const struct {
      enum pipe_format fmt;
      enum glsl_base_type base_type;
      uint16_t expected_conv_fmt;
      unsigned expected_pck_cnt;
      uint16_t expected_bytes;
   } cases[] = {
      { PIPE_FORMAT_R8G8B8A8_UNORM, GLSL_TYPE_FLOAT, 59U, 1U, 4U },
      { PIPE_FORMAT_R8G8B8A8_SNORM, GLSL_TYPE_FLOAT, 41U, 1U, 4U },
      { PIPE_FORMAT_R16G16B16A16_FLOAT, GLSL_TYPE_FLOAT, 14U, 2U, 8U },
      { PIPE_FORMAT_R11G11B10_FLOAT, GLSL_TYPE_FLOAT, 12U, 1U, 4U },
      { PIPE_FORMAT_R10G10B10A2_UNORM, GLSL_TYPE_FLOAT, 55U, 1U, 4U },
      { PIPE_FORMAT_R16G16B16A16_UINT, GLSL_TYPE_UINT, 0U, 0U, 8U },
      { PIPE_FORMAT_R16G16B16A16_SINT, GLSL_TYPE_INT, 0U, 0U, 8U },
      { PIPE_FORMAT_NONE, GLSL_TYPE_FLOAT, 0U, 8U, 0U },
   };
   const mesa_shader_stage stages[2] = {
      MESA_SHADER_COMPUTE,
      MESA_SHADER_FRAGMENT,
   };

   for (unsigned si = 0U; si < ARRAY_SIZE(stages); si++) {
      for (unsigned ci = 0U; ci < ARRAY_SIZE(cases); ci++) {
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(
            stages[si], pco_ctx_nir_options(volcanic_ctx), "volcanic_img_store");
         b.shader->info.internal = false;
         b.shader->info.writes_memory = true;
         if (stages[si] == MESA_SHADER_COMPUTE) {
            b.shader->info.workgroup_size[0] = 64U;
            b.shader->info.workgroup_size[1] = 1U;
            b.shader->info.workgroup_size[2] = 1U;
         }

         const struct glsl_type *img_type =
            glsl_image_type(GLSL_SAMPLER_DIM_2D, false, cases[ci].base_type);
         nir_variable *img_var =
            nir_variable_create(b.shader, nir_var_image, img_type, "out_img");
         img_var->data.descriptor_set = 0U;
         img_var->data.binding = 0U;
         img_var->data.image.format = cases[ci].fmt;

         nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
         nir_def *coord;
         if (stages[si] == MESA_SHADER_COMPUTE) {
            nir_def *lid = nir_load_local_invocation_index(&b);
            coord = nir_vec4(&b, lid, nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         } else {
            coord = nir_vec4(&b, nir_imm_int(&b, 3), nir_imm_int(&b, 5),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         }
         nir_def *val;
         nir_alu_type src_type;
         if (cases[ci].base_type == GLSL_TYPE_UINT) {
            val = nir_imm_ivec4(&b, 100, 2000, 30000, 65535);
            src_type = nir_type_uint32;
         } else if (cases[ci].base_type == GLSL_TYPE_INT) {
            val = nir_imm_ivec4(&b, -100, 2000, -30000, 32767);
            src_type = nir_type_int32;
         } else {
            val = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
            src_type = nir_type_float32;
         }
         nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                               val, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .src_type = src_type);

         if (stages[si] == MESA_SHADER_FRAGMENT) {
            nir_variable *out_c = nir_variable_create(
               b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
            out_c->data.location = FRAG_RESULT_DATA0;
            nir_store_var(&b, out_c, nir_imm_vec4(&b, 0.0f, 1.0f, 0.0f, 1.0f), 0xf);
         }

         pco_binding_data bind0 = {
            .used = true,
            .stride = 32U,
            .tex_slot_offset = ~0U,
         };
         pco_data data = { 0 };
         data.common.desc_sets[0].used = true;
         data.common.desc_sets[0].binding_count = 1U;
         data.common.desc_sets[0].bindings = &bind0;
         if (stages[si] == MESA_SHADER_FRAGMENT) {
            const nir_lower_blend_channel replace = {
               .func = PIPE_BLEND_ADD,
               .src_factor = PIPE_BLENDFACTOR_ONE,
               .dst_factor = PIPE_BLENDFACTOR_ZERO,
            };
            data.fs.z_replicate = ~0u;
            data.fs.rasterization_samples = 1U;
            data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
            data.fs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 3U };
            data.common.coeffs = 3U;
            data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
            data.fs.blend_opts.scalar_blend_const = true;
            data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
            data.fs.blend_opts.rt[0].rgb = replace;
            data.fs.blend_opts.rt[0].alpha = replace;
            data.fs.blend_opts.rt[0].colormask = 0xfU;
         }

         pco_preprocess_nir(volcanic_ctx, b.shader, &data);
         pco_lower_nir(volcanic_ctx, b.shader, &data);
         pco_postprocess_nir(volcanic_ctx, b.shader, &data);
         if (stages[si] == MESA_SHADER_COMPUTE) {
            if (BITSET_TEST(b.shader->info.system_values_read,
                            SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
               data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
                  (pco_range){ .start = 0U, .count = 1U };
               data.common.vtxins = 1U;
            }
            data.cs.workgroup_size[0] = 64U;
            data.cs.workgroup_size[1] = 1U;
            data.cs.workgroup_size[2] = 1U;
         }
         data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
         data.common.desc_sets[0].bindings[0].range =
            (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
         data.common.shareds = 8U;
         if (stages[si] == MESA_SHADER_FRAGMENT) {
            data.fs.meta = (pco_range){ .start = data.common.shareds, .count = 1U };
            data.common.shareds += 1U;
         }
         pvr_volcanic_alloc_shader_constants(&data, stages[si]);

         pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "imageStore trans_nir");
         pco_process_ir(volcanic_ctx, sh);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "imageStore encode OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

         unsigned pck_hits = 0U, tap_hits = 0U, st_hits = 0U;
         unsigned half_pairs = 0, packed_float = 0;
         for (unsigned i = 0U, len; i < count; i += len) {
            len = pco_volcanic_packet_len(words + i, count - i);
            struct pco_volcanic_mov m;
            struct pco_volcanic_tap t;
            struct pco_volcanic_dma d;
            if (cases[ci].expected_conv_fmt &&
                pco_volcanic_decode_mov(words + i, len, &m, NULL) &&
                m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
                m.idx_addr.index == cases[ci].expected_conv_fmt) {
               pck_hits++;
            } else if (cases[ci].fmt == PIPE_FORMAT_NONE &&
                       pco_volcanic_decode_mov(words + i, len, &m, NULL) &&
                       m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
                       m.idx_addr.index != 0U) {
               pck_hits += m.cc == PCO_VOLCANIC_CC_P0;
               if (m.cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                   m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM) {
                  half_pairs += m.idx_addr.index == 14U && m.idx_mod.index == 2U;
                  packed_float += m.idx_addr.index == 12U && m.idx_mod.index == 3U;
               }
            } else if (pco_volcanic_decode_tap(words + i, len, &t, NULL) &&
                       t.oob_pred_en && t.dim_flags == 2U) {
               tap_hits++;
            } else if (pco_volcanic_decode_dma(words + i, len, &d, NULL) &&
                       d.op == PCO_VOLCANIC_DMA_ST &&
                       d.cc == PCO_VOLCANIC_CC_NOT_P0 &&
                       d.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
                       (!cases[ci].expected_bytes ||
                        d.burst_bytes.index == cases[ci].expected_bytes)) {
               st_hits++;
            }
         }
         if (cases[ci].fmt == PIPE_FORMAT_NONE) {
            assert(half_pairs == 2 && packed_float == 1);
            assert(tap_hits == 5 && st_hits == 5);
         }
         if (cases[ci].expected_pck_cnt > 0U) {
            test_check(pck_hits >= cases[ci].expected_pck_cnt,
                       "imageStore emitted expected PCK conversion(s)");
         }
         test_check(tap_hits >= 1U && st_hits >= 1U,
                    "imageStore emitted ISA_TAP + predicated DMA.ST");

         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
   }

   /* 4. Compute imageLoad + imageStore combined path. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
         "volcanic_img_load_store");
      b.shader->info.internal = false;
      b.shader->info.writes_memory = true;
      b.shader->info.workgroup_size[0] = 64U;
      b.shader->info.workgroup_size[1] = 1U;
      b.shader->info.workgroup_size[2] = 1U;

      const struct glsl_type *img_type =
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
      nir_variable *img_var =
         nir_variable_create(b.shader, nir_var_image, img_type, "rw_img");
      img_var->data.descriptor_set = 0U;
      img_var->data.binding = 0U;
      img_var->data.image.format = PIPE_FORMAT_R8G8B8A8_UNORM;

      nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *coord = nir_vec4(&b, lid, nir_imm_int(&b, 0),
                                nir_imm_int(&b, 0), nir_imm_int(&b, 0));
      nir_def *loaded = nir_image_deref_load(&b, 4, 32, &deref->def, coord,
                                             nir_imm_int(&b, 0),
                                             nir_imm_int(&b, 0),
                                             .image_dim = GLSL_SAMPLER_DIM_2D,
                                             .dest_type = nir_type_float32);
      nir_def *biased = nir_fadd_imm(&b, loaded, 0.25f);
      nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                            biased, nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .src_type = nir_type_float32);

      pco_binding_data bind0 = {
         .used = true,
         .stride = 32U,
         .tex_slot_offset = ~0U,
      };
      pco_data data = { 0 };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0U, .count = 1U };
      data.common.vtxins = 1U;
      data.cs.workgroup_size[0] = 64U;
      data.cs.workgroup_size[1] = 1U;
      data.cs.workgroup_size[2] = 1U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;
      pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_COMPUTE);

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "imageLoad+imageStore trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "imageLoad+imageStore encode OK");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_rd = false, saw_tap = false, saw_st = false;
      for (unsigned i = 0U, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         struct pco_volcanic_smp s;
         struct pco_volcanic_tap t;
         struct pco_volcanic_dma d;
         if (pco_volcanic_decode_smp(words + i, len, &s, NULL) && !s.wrt)
            saw_rd = true;
         else if (pco_volcanic_decode_tap(words + i, len, &t, NULL) &&
                  t.oob_pred_en)
            saw_tap = true;
         else if (pco_volcanic_decode_dma(words + i, len, &d, NULL) &&
                  d.op == PCO_VOLCANIC_DMA_ST &&
                  d.cc == PCO_VOLCANIC_CC_NOT_P0)
            saw_st = true;
      }
      test_check(saw_rd && saw_tap && saw_st,
                 "imageLoad+imageStore emitted SMP read and TAP+DMA.ST write");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 4b. Multi-use image3D coords across two imageStore sites: preproc_vecs()
    *     inserts mbyp copies before each vec; verify pco_ra() reindexes them
    *     so pck.prog destinations are not clobbered before payload assembly.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
         "volcanic_img3d_multi_store_ra");
      b.shader->info.internal = false;
      b.shader->info.writes_memory = true;
      b.shader->info.workgroup_size[0] = 4U;
      b.shader->info.workgroup_size[1] = 4U;
      b.shader->info.workgroup_size[2] = 2U;

      const struct glsl_type *img_type =
         glsl_image_type(GLSL_SAMPLER_DIM_3D, false, GLSL_TYPE_FLOAT);
      nir_variable *img_var =
         nir_variable_create(b.shader, nir_var_image, img_type, "vol");
      img_var->data.descriptor_set = 0U;
      img_var->data.binding = 0U;
      img_var->data.image.format = PIPE_FORMAT_R16G16B16A16_FLOAT;

      nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *px = nir_channel(&b, gid, 0);
      nir_def *py = nir_channel(&b, gid, 1);
      nir_def *pz = nir_channel(&b, gid, 2);
      nir_def *coord = nir_vec4(&b, px, py, pz, nir_imm_int(&b, 0));
      nir_def *mode = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));

      nir_push_if(&b, nir_ieq_imm(&b, mode, 0));
      {
         nir_def *val = nir_vec4(&b,
                                 nir_fmul_imm(&b, nir_i2f32(&b, px), 0.0625f),
                                 nir_fmul_imm(&b, nir_i2f32(&b, py), 0.125f),
                                 nir_fmul_imm(&b, nir_i2f32(&b, pz), 1.0f / 24.0f),
                                 nir_imm_float(&b, 1.0f));
         nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                               val, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_3D,
                               .src_type = nir_type_float32);
      }
      nir_push_else(&b, NULL);
      {
         nir_def *cur = nir_image_deref_load(&b, 4, 32, &deref->def, coord,
                                             nir_imm_int(&b, 0),
                                             nir_imm_int(&b, 0),
                                             .image_dim = GLSL_SAMPLER_DIM_3D,
                                             .dest_type = nir_type_float32);
         nir_def *next = nir_fadd(&b,
                                  nir_fmul_imm(&b, cur, 0.5f),
                                  nir_imm_vec4(&b, 0.125f, 0.0f, 0.0f, 0.0f));
         nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                               next, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_3D,
                               .src_type = nir_type_float32);
      }
      nir_pop_if(&b, NULL);

      pco_binding_data bind0 = {
         .used = true,
         .stride = 32U,
         .tex_slot_offset = ~0U,
      };
      pco_data data = { 0 };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0U, .count = 1U };
      data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] =
         (pco_range){ .start = 0U, .count = 3U };
      data.common.vtxins = 1U;
      data.common.coeffs = 3U;
      data.common.push_consts.range = (pco_range){ .start = 8U, .count = 1U };
      data.common.push_consts.used = 1U;
      data.cs.workgroup_size[0] = 4U;
      data.cs.workgroup_size[1] = 4U;
      data.cs.workgroup_size[2] = 2U;
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 9U;
      pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_COMPUTE);

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "img3d multi-store trans_nir");
      pco_process_ir(volcanic_ctx, sh);

      /* Verify no pck.prog dest reg is overwritten before smp.wrt consumes it. */
      pco_func *entry = pco_entrypoint(sh);
      unsigned pck_seen = 0U;
      pco_foreach_block_in_func (blk, entry) {
         int pck_regs[4] = { -1, -1, -1, -1 };
         unsigned pck_cnt = 0U;
         bool clobbered[4] = { false, false, false, false };
         bool consumed[4] = { false, false, false, false };
         pco_foreach_instr_in_block (instr, blk) {
            if (instr->op == PCO_OP_SMP_WRT &&
                pco_ref_is_temp(instr->src[2])) {
               unsigned base = pco_ref_get_temp(instr->src[2]);
               unsigned chans = pco_ref_get_chans(instr->src[2]);
               for (unsigned i = 0U; i < pck_cnt; i++) {
                  test_check(consumed[i] ||
                                (!clobbered[i] &&
                                 (unsigned)pck_regs[i] >= base &&
                                 (unsigned)pck_regs[i] < base + chans),
                             "pck.prog dest reg clobbered or lost before smp.wrt");
               }
               test_check(chans >= 5U && base < 240U,
                          "img3d rgba16f smp.wrt payload shape");
               pck_cnt = 0U;
            } else if (instr->op == PCO_OP_PCK_PROG &&
                       pco_ref_is_temp(instr->dest[0])) {
               test_check(pck_cnt < ARRAY_SIZE(pck_regs), "pck_regs capacity");
               pck_regs[pck_cnt] = (int)pco_ref_get_temp(instr->dest[0]);
               clobbered[pck_cnt] = false;
               consumed[pck_cnt] = false;
               pck_cnt++;
               pck_seen++;
            } else if (instr->op == PCO_OP_MBYP &&
                       pco_ref_is_temp(instr->dest[0])) {
               int dreg = (int)pco_ref_get_temp(instr->dest[0]);
               int sreg = pco_ref_is_temp(instr->src[0])
                             ? (int)pco_ref_get_temp(instr->src[0])
                             : -1;
               /* Reading a clobbered pck.prog reg into the payload is the bug. */
               for (unsigned i = 0U; i < pck_cnt; i++) {
                  if (sreg == pck_regs[i]) {
                     test_check(!clobbered[i],
                                "mbyp reads clobbered pck.prog dest reg");
                     consumed[i] = true;
                  }
               }
               for (unsigned i = 0U; i < pck_cnt; i++) {
                  if (dreg == pck_regs[i] && dreg != sreg)
                     clobbered[i] = true;
               }
            }
         }
      }
      test_check(pck_seen == 4U, "img3d multi-store saw all 4 pck.prog ops");

      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "img3d multi-store encode OK");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 5. Non-2D PCO_OP_SMP_WRT across 1D, 1D-Array, 2D, 2D-Array, 3D, Cube, Cube-Array. */
   {
      static const struct {
         enum glsl_sampler_dim dim;
         bool is_array;
         uint8_t expect_dim_flags;
         unsigned expect_coords;
      } wrt_cases[] = {
         { GLSL_SAMPLER_DIM_1D, false, 6U, 1U },
         { GLSL_SAMPLER_DIM_1D, true, 7U, 2U },
         { GLSL_SAMPLER_DIM_2D, false, 2U, 2U },
         { GLSL_SAMPLER_DIM_2D, true, 3U, 3U },
         { GLSL_SAMPLER_DIM_3D, false, 3U, 3U },
         { GLSL_SAMPLER_DIM_CUBE, false, 3U, 3U },
         { GLSL_SAMPLER_DIM_CUBE, true, 3U, 3U },
      };

      for (unsigned i = 0U; i < ARRAY_SIZE(wrt_cases); ++i) {
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE,
            pco_ctx_nir_options(volcanic_ctx),
            "volcanic_smp_wrt_dims");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64U;
         b.shader->info.workgroup_size[1] = 1U;
         b.shader->info.workgroup_size[2] = 1U;

         const struct glsl_type *img_type =
            glsl_image_type(wrt_cases[i].dim, wrt_cases[i].is_array,
                            GLSL_TYPE_UINT);
         nir_variable *img_var =
            nir_variable_create(b.shader, nir_var_image, img_type, "img");
         img_var->data.descriptor_set = 0U;
         img_var->data.binding = 0U;
         img_var->data.image.format = PIPE_FORMAT_R32_UINT;
         img_var->data.access = ACCESS_NON_READABLE;

         nir_deref_instr *deref = nir_build_deref_var(&b, img_var);
         nir_def *lid = nir_load_local_invocation_index(&b);
         nir_def *coord = nir_vec4(&b, lid, nir_imm_int(&b, 1),
                                   nir_imm_int(&b, 2), nir_imm_int(&b, 0));
         nir_def *val = nir_vec4(&b, nir_iadd_imm(&b, lid, 0x100),
                                 nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                 nir_imm_int(&b, 0));
         nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                               val, nir_imm_int(&b, 0),
                               .image_dim = wrt_cases[i].dim,
                               .image_array = wrt_cases[i].is_array,
                               .src_type = nir_type_uint32);

         pco_binding_data bind0 = {
            .used = true,
            .stride = 32U,
            .tex_slot_offset = ~0U,
         };
         pco_data data = { 0 };
         data.common.desc_sets[0].used = true;
         data.common.desc_sets[0].binding_count = 1U;
         data.common.desc_sets[0].bindings = &bind0;

         pco_preprocess_nir(volcanic_ctx, b.shader, &data);
         pco_lower_nir(volcanic_ctx, b.shader, &data);
         pco_postprocess_nir(volcanic_ctx, b.shader, &data);
         data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
            (pco_range){ .start = 0U, .count = 1U };
         data.common.vtxins = 1U;
         data.cs.workgroup_size[0] = 64U;
         data.cs.workgroup_size[1] = 1U;
         data.cs.workgroup_size[2] = 1U;
         data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
         data.common.desc_sets[0].bindings[0].range =
            (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
         data.common.shareds = 8U;
         pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_COMPUTE);

         pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "non-2D imageStore trans_nir");
         pco_process_ir(volcanic_ctx, sh);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "non-2D imageStore encode OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

         bool saw_tap = false, saw_st = false;
         struct pco_volcanic_reg tap_coord = { 0 };
         struct pco_volcanic_reg st_data = { 0 };
         for (unsigned w = 0U, len; w < count; w += len) {
            len = pco_volcanic_packet_len(words + w, count - w);
            struct pco_volcanic_tap t;
            struct pco_volcanic_dma d;
            if (pco_volcanic_decode_tap(words + w, len, &t, NULL)) {
               test_check(t.dim_flags == wrt_cases[i].expect_dim_flags &&
                          t.oob_pred_en,
                          "ISA_TAP dim_flags matches dim/array");
               tap_coord = t.coord;
               saw_tap = true;
            } else if (pco_volcanic_decode_dma(words + w, len, &d, NULL) &&
                       d.op == PCO_VOLCANIC_DMA_ST) {
               st_data = d.data;
               saw_st = true;
            }
         }
         test_check(saw_tap && saw_st,
                    "non-2D imageStore emitted ISA_TAP + DMA.ST");
         test_check(st_data.bank == tap_coord.bank &&
                    st_data.index == tap_coord.index + wrt_cases[i].expect_coords,
                    "non-2D imageStore DMA.ST data offset follows packed coords");
         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
   }

   /* 6. PCO_OP_SMP sb_mode: RAWDATA (textureGather=4) and COEFFS (textureQueryLod=1). */
   {
      static const uint8_t sb_modes[3] = { 1U, 3U, 4U };
      for (unsigned i = 0U; i < ARRAY_SIZE(sb_modes); ++i) {
         struct pco_volcanic_smp in = {
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 1U,
            .dmn = 1U,
            .lodm = 3U,
            .chan = 3U,
            .sb_mode = sb_modes[i],
            .fcnorm = true,
            .img_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
            .smp_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8U),
            .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
            .lod = pco_vreg_none(),
         };
         uint32_t words[4] = { 0 };
         test_check(pco_volcanic_encode_smp(&in, words) == 3U,
                    "encode ISA_SMP sb_mode");
         struct pco_volcanic_smp dec = { 0 };
         unsigned len = 0U;
         test_check(pco_volcanic_decode_smp(words, 3U, &dec, &len) && len == 3U,
                    "decode ISA_SMP sb_mode");
         test_check(dec.sb_mode == sb_modes[i],
                    "ISA_SMP sb_mode round-trip preserved");
      }

      static const struct {
         nir_texop op;
         uint8_t expect_sb_mode;
      } sb_cases[] = {
         { nir_texop_tg4, 4U },
         { nir_texop_lod, 1U },
      };

      for (unsigned i = 0U; i < ARRAY_SIZE(sb_cases); ++i) {
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT,
            pco_ctx_nir_options(volcanic_ctx),
            "volcanic_smp_sb_mode");
         b.shader->info.internal = false;

         nir_variable *in_uv = nir_variable_create(b.shader, nir_var_shader_in,
                                                   glsl_vec2_type(), "uv");
         in_uv->data.location = VARYING_SLOT_VAR0;
         nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                   glsl_vec4_type(), "color");
         out_c->data.location = FRAG_RESULT_DATA0;

         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
         tex->op = sb_cases[i].op;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2U;
         tex->component = 0U;
         tex->texture_index = pco_pack_desc(0U, 0U);
         tex->sampler_index = pco_pack_desc(0U, 0U);
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_load_var(&b, in_uv));
         unsigned comps = (sb_cases[i].op == nir_texop_lod) ? 2U : 4U;
         nir_def_init(&tex->instr, &tex->def, comps, 32U);
         nir_builder_instr_insert(&b, &tex->instr);

         nir_def *res = &tex->def;
         if (comps == 2U) {
            res = nir_vec4(&b, nir_channel(&b, res, 0), nir_channel(&b, res, 1),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
         }
         nir_store_var(&b, out_c, res, 0xf);

         pco_binding_data bind0 = {
            .range = { .start = 0U, .count = 24U, .stride = 24U },
            .is_img_smp = true,
            .used = true,
         };
         pco_data data = { 0 };
         data.fs.z_replicate = ~0u;
         data.fs.rasterization_samples = 1U;
         data.fs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 0U, .count = 6U };
         data.common.coeffs = 6U;
         data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
         data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
         const nir_lower_blend_channel replace = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         };
         data.fs.blend_opts.scalar_blend_const = true;
         data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
         data.fs.blend_opts.rt[0].rgb = replace;
         data.fs.blend_opts.rt[0].alpha = replace;
         data.fs.blend_opts.rt[0].colormask = 0xfU;
         data.common.desc_sets[0].used = true;
         data.common.desc_sets[0].binding_count = 1U;
         data.common.desc_sets[0].bindings = &bind0;
         data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 24U };
         data.common.shareds = 24U;

         pco_preprocess_nir(volcanic_ctx, b.shader, &data);
         pco_lower_nir(volcanic_ctx, b.shader, &data);
         pco_postprocess_nir(volcanic_ctx, b.shader, &data);
         pvr_volcanic_alloc_shader_constants(&data, MESA_SHADER_FRAGMENT);

         pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
         test_check(sh != NULL, "tg4/lod trans_nir");
         pco_process_ir(volcanic_ctx, sh);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "tg4/lod encode OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

         bool saw_sb = false;
         for (unsigned w = 0U, len; w < count; w += len) {
            len = pco_volcanic_packet_len(words + w, count - w);
            struct pco_volcanic_smp dec;
            if (pco_volcanic_decode_smp(words + w, len, &dec, NULL) &&
                dec.sb_mode == sb_cases[i].expect_sb_mode) {
               saw_sb = true;
            }
         }
         test_check(saw_sb, "ISA_SMP emitted expected sb_mode");
         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
   }
}

static bool shader_has_loop(const nir_shader *nir)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         if (block->cf_node.parent &&
             block->cf_node.parent->type == nir_cf_node_loop)
            return true;
      }
   }
   return false;
}

static void test_volcanic_fragment_ubo_loop(pco_ctx *ctx)
{
   enum { INDEXED, DONT_UNROLL, LARGE_BODY, LONG_LOOP, INVARIANT };
   for (unsigned mode = INDEXED; mode <= INVARIANT; mode++) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "fragment_ubo_loop");
      b.shader->info.internal = false;
      nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_float_type(), "out");
      out->data.location = FRAG_RESULT_DATA0;
      nir_def *idx = nir_vulkan_resource_index(
         &b, 2, 32, nir_imm_int(&b, 0), .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, 3, 32, idx, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_deref_instr *array = nir_build_deref_cast(
         &b, desc, nir_var_mem_ubo, glsl_array_type(glsl_float_type(), 16, 16), 0);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "index");
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_float_type(), "sum");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_float(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      if (mode == DONT_UNROLL)
         loop->control = nir_loop_control_dont_unroll;
      nir_def *i = nir_load_var(&b, iv);
      nir_def *index = mode == INVARIANT ? nir_imm_int(&b, 0) : i;
      nir_def *x = nir_load_deref(&b, nir_build_deref_array(&b, array, index));
      nir_def *sum = nir_load_var(&b, acc);
      /* Keep the loop above the generic unroll cost threshold. */
      for (unsigned j = 0; j < (mode == LARGE_BODY ? 128 : 64); j++)
         sum = nir_ffma(&b, sum, x, x);
      nir_store_var(&b, acc, sum, 1);
      nir_def *next = nir_iadd_imm(&b, i, 1);
      nir_store_var(&b, iv, next, 1);
      nir_push_if(&b, nir_uge_imm(&b, next, mode == LONG_LOOP ? 16 : 8));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_pop_loop(&b, loop);
      nir_store_var(&b, out, nir_load_var(&b, acc), 1);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      test_check(shader_has_loop(b.shader) == (mode != INDEXED),
                 "fragment UBO expansion respects loop controls and size limits");
      unsigned seen = 0;
      nir_foreach_block (block, b.impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type == nir_deref_type_array &&
                nir_deref_mode_is(deref, nir_var_mem_ubo) &&
                nir_src_is_const(deref->arr.index))
               seen |= BITFIELD_BIT(nir_src_as_uint(deref->arr.index));
         }
      }
      const unsigned expected = mode == INDEXED ? 0xff : mode == INVARIANT;
      test_check(seen == expected, "constant UBO subscripts");
      ralloc_free(b.shader);
   }
}

static pco_shader *compile_volcanic_cs_lowered(pco_ctx *ctx,
                                               nir_shader *nir,
                                               pco_data *data,
                                               unsigned wg_x,
                                               void *mem_ctx)
{
   pco_data lowered = *data;
   init_compute_pco_data(data, nir);
   data->volcanic = lowered.volcanic;
   data->cs.workgroup_size[0] = wg_x;
   data->cs.workgroup_size[1] = 1;
   data->cs.workgroup_size[2] = 1;
   if (lowered.common.push_consts.used) {
      data->common.push_consts.range = (pco_range){
         .start = data->common.shareds,
         .count = lowered.common.push_consts.used,
      };
      data->common.shareds += lowered.common.push_consts.used;
   }
   pco_shader *shader = pco_trans_nir(ctx, nir, data, mem_ctx);
   test_check(shader != NULL, "compile_volcanic_cs_lowered trans_nir");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
              "compile_volcanic_cs_lowered encode OK");
   return shader;
}

static void test_volcanic_cluster_reduction_skip_init(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const struct {
      unsigned shift;
      bool expect_loop;
   } cases[] = {
      /* Cluster-uniform condition for cluster_size=4 on 128-wide skips init. */
      { 2U, false },
      /* Sub-cluster divergent condition must keep volcanic_init_invoc_var. */
      { 1U, true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "cluster_reduce_%u", cases[i].shift);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *addr = nir_vec2(&b, nir_ishl_imm(&b, lane, 2), nir_imm_int(&b, 0));
      nir_def *in = nir_u2f32(&b, lane);
      nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, nir_ushr_imm(&b, lane, cases[i].shift), 0));
      {
         nir_def *red = nir_reduce(&b, in, .reduction_op = nir_op_fadd, .cluster_size = 4);
         nir_store_global_2x32(&b, red, addr, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, nif);

      pco_data data = { .cs.global_shmem = true };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(!shader_has_intrinsic(b.shader, nir_intrinsic_reduce),
                 "cluster_size=4 nir_reduce lowered");
      test_check(shader_has_loop(b.shader) == cases[i].expect_loop,
                 cases[i].expect_loop ? "sub-cluster divergent reduce keeps init loop"
                                      : "cluster-uniform reduce skips init loop");

      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_multislot_shared_base_and_addr(pco_ctx *volcanic_ctx,
                                                         const struct pvr_device_runtime_info *rt_info)
{
   struct pvr_device_info csf4_info = { 0 };
   test_check(pvr_device_info_init(&csf4_info, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0,
              "init csf4 info");
   pco_ctx *csf4_ctx = pco_ctx_create(&csf4_info, rt_info, NULL);
   test_check(csf4_ctx != NULL, "csf4_ctx create");

   void *mem_ctx = ralloc_context(NULL);
   struct {
      pco_ctx *ctx;
      bool is_csf4;
   } targets[] = {
      { csf4_ctx, true },
      { volcanic_ctx, false },
   };

   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(targets[t].ctx),
                                                     "multislot_shmem_hoist_%u", t);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.shared_size = 1024;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, lid, 2);
      nir_def *peer = nir_ishl_imm(&b, nir_ixor(&b, lid, nir_imm_int(&b, 128)), 2);
      nir_store_shared(&b, lid, off, .write_mask = 1, .align_mul = 4);

      nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "idx");
      nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_uint_type(), "acc");
      nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *cur_idx = nir_load_var(&b, idx_var);
         nir_break_if(&b, nir_uge_imm(&b, cur_idx, 4));
         nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_def *val = nir_load_shared(&b, 1, 32, peer, .align_mul = 4);
         nir_store_shared(&b, nir_iadd(&b, val, cur_idx), off, .write_mask = 1, .align_mul = 4);
         nir_store_var(&b, acc_var, nir_iadd(&b, nir_load_var(&b, acc_var), val), 1);
         nir_store_var(&b, idx_var, nir_iadd_imm(&b, cur_idx, 1), 1);
      }
      nir_pop_loop(&b, loop);

      nir_def *gaddr = nir_vec2(&b, off, nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, nir_load_var(&b, acc_var), gaddr, .write_mask = 1, .align_mul = 4);

      pco_data data = {
         .cs.global_shmem = true,
         .common.uses.barriers = true,
      };
      pco_preprocess_nir(targets[t].ctx, b.shader, &data);
      pco_lower_nir(targets[t].ctx, b.shader, &data);
      pco_postprocess_nir(targets[t].ctx, b.shader, &data);

      if (targets[t].is_csf4) {
         test_check(shader_count_intrinsic(b.shader, nir_intrinsic_load_coeff_pco) == 1U,
                    "CSF4 multi-slot hoists load_coeff_pco to single load");
         nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
         bool saw_prologue_mutex = false;
         bool saw_coeff_before_prologue = false;
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_mutex_pco &&
                   nir_intrinsic_mutex_id_pco(intr) == PCO_MUTEX_ID_BARRIER &&
                   nir_intrinsic_mutex_op_pco(intr) == PCO_MUTEX_OP_RELEASE_WAKEUP) {
                  saw_prologue_mutex = true;
               } else if (intr->intrinsic == nir_intrinsic_load_coeff_pco &&
                          !saw_prologue_mutex) {
                  saw_coeff_before_prologue = true;
               }
            }
         }
         test_check(saw_prologue_mutex && !saw_coeff_before_prologue,
                    "CSF4 multi-slot hoists load_coeff_pco after prologue barrier");
      } else {
         test_check(shader_count_intrinsic(b.shader, nir_intrinsic_load_slot_num_pco) == 1U,
                    "CSF5+ multi-slot hoists load_slot_num_pco");
      }

      pco_shader *shader = compile_volcanic_cs_lowered(targets[t].ctx, b.shader, &data, 256U, mem_ctx);
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned nwords = pco_shader_binary_size(shader) / sizeof(uint32_t);
      unsigned cached_ld_buf = 0U, st_buf = 0U;
      for (unsigned off_w = 0U; off_w < nwords;
           off_w += pco_volcanic_packet_len(words + off_w, nwords - off_w)) {
         if (pco_volcanic_classify_w0(words[off_w]) != PCO_VOLCANIC_FAM_DMA)
            continue;
         struct pco_volcanic_dma dma;
         test_check(pco_volcanic_decode_dma(words + off_w, nwords - off_w, &dma, NULL),
                    "decode dma packet");
         if (dma.addr_base.bank != PCO_VOLCANIC_BANK_SH ||
             dma.addr_base.index != data.cs.shmem.start)
            continue;
         if (dma.op == PCO_VOLCANIC_DMA_LD && !dma.cache_bypass)
            cached_ld_buf++;
         else if (dma.op == PCO_VOLCANIC_DMA_ST)
            st_buf++;
      }
      test_check(cached_ld_buf > 0U,
                 "multi-slot global_shmem uses cached shmem ld_buffer");
      test_check(st_buf > 0U,
                 "multi-slot global_shmem uses shmem st32_buffer");

      ralloc_free(b.shader);
   }

   ralloc_free(csf4_ctx);
   ralloc_free(mem_ctx);
}

static unsigned
count_subgroup_barriers(const nir_shader *nir)
{
   unsigned count = 0U;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(intr) == SCOPE_SUBGROUP)
               count++;
         }
      }
   }
   return count;
}

static nir_def *
build_shuffle_xor_butterfly(nir_builder *b,
                            nir_def *val,
                            const unsigned *masks,
                            unsigned num_masks,
                            bool f16_widened)
{
   unsigned comps_cnt = val->num_components;
   nir_def *acc[4];
   for (unsigned c = 0; c < comps_cnt; ++c)
      acc[c] = nir_channel(b, val, c);

   for (unsigned s = 0; s < num_masks; ++s) {
      nir_def *shuf_in;
      if (f16_widened) {
         nir_def *comps[4];
         for (unsigned c = 0; c < comps_cnt; ++c)
            comps[c] = nir_u2u32(b, nir_f2f16(b, acc[c]));
         shuf_in = comps_cnt > 1U ? nir_vec(b, comps, comps_cnt) : comps[0];
      } else {
         shuf_in = comps_cnt > 1U ? nir_vec(b, acc, comps_cnt) : acc[0];
      }
      nir_def *peer = nir_shuffle_xor(b, shuf_in, nir_imm_int(b, masks[s]));
      for (unsigned c = 0; c < comps_cnt; ++c) {
         nir_def *pc = nir_channel(b, peer, c);
         if (f16_widened)
            pc = nir_f2f32(b, nir_u2u16(b, pc));
         acc[c] = nir_fadd(b, acc[c], pc);
      }
   }
   return comps_cnt > 1U ? nir_vec(b, acc, comps_cnt) : acc[0];
}

static void
test_volcanic_butterfly_shuffles(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   static const unsigned masks_direct[] = { 4U, 2U, 1U };
   static const unsigned masks_f16[] = { 8U, 16U, 32U, 64U };
   const struct {
      const char *name;
      unsigned num_comps;
      const unsigned *masks;
      unsigned num_masks;
      bool f16_widened;
   } cases[] = {
      { "bfly_direct_scalar", 1U, masks_direct, ARRAY_SIZE(masks_direct), false },
      { "bfly_f16_widened_vec4", 4U, masks_f16, ARRAY_SIZE(masks_f16), true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "%s", cases[i].name);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 4));
      nir_def *v = nir_load_global_2x32(&b, cases[i].num_comps, 32, addr, .align_mul = 16);
      nir_def *res = build_shuffle_xor_butterfly(&b, v, cases[i].masks,
                                                 cases[i].num_masks,
                                                 cases[i].f16_widened);
      nir_store_global_2x32(&b, res, addr,
                            .write_mask = BITFIELD_MASK(cases[i].num_comps),
                            .align_mul = 16);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      nir_validate_shader(b.shader, cases[i].name);

      test_check(count_subgroup_barriers(b.shader) == 1U,
                 "volcanic_lower_butterfly_shuffles collapses XOR chain to 1 subgroup barrier");
      compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void
test_volcanic_butterfly_leading_barrier_and_vec_alu(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);

   /* 1. Butterfly whose head_def comes from a dominating block must be lowered
    *    after any leading workgroup barrier rather than at nir_before_block().
    */
   {
      static const unsigned masks_fmax[] = { 8U, 16U, 32U, 64U };
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "bfly_leading_wg_barrier");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_variable *wg_sh = nir_variable_create(b.shader, nir_var_mem_shared,
                                                glsl_array_type(glsl_float_type(), 256, 0),
                                                "wg_sh");
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 2));
      nir_def *v = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      nir_store_deref(&b, nir_build_deref_array(&b, nir_build_deref_var(&b, wg_sh), lid),
                      v, 1);

      nir_push_if(&b, nir_fneu(&b, v, nir_imm_float(&b, 0.0f)));
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *peer_sh = nir_load_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, wg_sh),
                                   nir_ixor(&b, lid, nir_imm_int(&b, 128))));
      nir_def *acc = v;
      for (unsigned s = 0; s < ARRAY_SIZE(masks_fmax); ++s) {
         nir_def *peer = nir_shuffle_xor(&b, acc, nir_imm_int(&b, masks_fmax[s]));
         acc = nir_fmax(&b, acc, peer);
      }
      nir_store_global_2x32(&b, nir_fmax(&b, acc, peer_sh), addr, .write_mask = 1,
                            .align_mul = 4);
      nir_pop_if(&b, NULL);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      nir_validate_shader(b.shader, "bfly_leading_wg_barrier");

      bool checked_wg = false;
      nir_foreach_block(blk, b.impl) {
         bool seen_per_invoc = false;
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(intr) == SCOPE_SUBGROUP) {
               seen_per_invoc = true;
            } else if ((intr->intrinsic == nir_intrinsic_mutex_pco ||
                        (intr->intrinsic == nir_intrinsic_barrier &&
                         nir_intrinsic_memory_scope(intr) == SCOPE_WORKGROUP)) &&
                       !checked_wg) {
               test_check(!seen_per_invoc,
                          "butterfly lowering preserves leading workgroup barrier order");
               checked_wg = true;
            }
         }
      }
      test_check(checked_wg, "found workgroup barrier in bfly_leading_wg_barrier");
      test_check(count_subgroup_barriers(b.shader) == 1U,
                 "bfly_leading_wg_barrier lowered butterfly to 1 subgroup barrier");
      compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 256U, mem_ctx);
      ralloc_free(b.shader);
   }

   /* 2. scalar_is_cluster_uniform must safely reject multi-component ALU inputs
    *    such as fdot2 without tripping nir_scalar_chase_alu_src.
    */
   {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "cluster_uniform_vec_alu");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 3));
      nir_def *v = nir_load_global_2x32(&b, 2, 32, addr, .align_mul = 8);
      nir_def *dot = nir_fdot2(&b, v, nir_imm_vec2(&b, 1.0f, 2.0f));
      nir_def *cond = nir_flt(&b, nir_imm_float(&b, 0.0f),
                              nir_fadd_imm(&b, dot, 1.0f));
      nir_def *red = nir_reduce(&b, nir_bcsel(&b, cond, nir_imm_float(&b, 1.0f),
                                              nir_imm_float(&b, 2.0f)),
                                .reduction_op = nir_op_fadd);
      nir_store_global_2x32(&b, red, addr, .write_mask = 1, .align_mul = 8);

      pco_data data = { 0 };
      pco_nir_lower_subgroups(b.shader, 128U, 128U, true);
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      nir_validate_shader(b.shader, "cluster_uniform_vec_alu");
      compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
      ralloc_free(b.shader);
   }

   /* 3. Multi-subgroup (wg=512) widened-f16 butterfly aliasing per_invoc_vec4_var
    *    as uvec2 must scale subgroup_id by 2*subgroup_size (256 uvec2 slots = 2 KiB)
    *    so subgroup slots remain disjoint from subsequent uvec4 shuffles.
    */
   {
      static const unsigned masks_row[] = { 2U, 4U, 8U, 16U };
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "bfly_pack16_wg512_stride");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 4));
      nir_def *v = nir_load_global_2x32(&b, 4, 32, addr, .align_mul = 16);
      nir_def *acc = v;
      for (unsigned s = 0; s < ARRAY_SIZE(masks_row); ++s) {
         nir_def *sh_in = nir_u2u32(&b, nir_f2f16(&b, acc));
         nir_def *sh = nir_shuffle_xor(&b, sh_in, nir_imm_int(&b, masks_row[s]));
         acc = nir_fadd(&b, acc, nir_f2f32(&b, nir_u2u16(&b, sh)));
      }
      /* Unlowered trailing hop (mask=64) uses per_invoc_vec4_var directly. */
      nir_def *last_sh =
         nir_shuffle_xor(&b, nir_u2u32(&b, nir_f2f16(&b, acc)), nir_imm_int(&b, 64));
      acc = nir_fadd(&b, acc, nir_f2f32(&b, nir_u2u16(&b, last_sh)));
      nir_store_global_2x32(&b, acc, addr, .write_mask = 0xf, .align_mul = 16);

      nir_lower_system_values(b.shader);
      nir_lower_compute_system_values(b.shader,
         &(nir_lower_compute_system_values_options){
            .lower_cs_local_id_to_index = true,
         });
      nir_lower_subgroups(b.shader, &(nir_lower_subgroups_options){
         .subgroup_size = 128,
         .ballot_bit_size = 32,
         .ballot_components = 4,
         .lower_relative_shuffle = true,
         .lower_subgroup_masks = true,
      });
      nir_opt_constant_folding(b.shader);
      bool lowered = pco_nir_lower_subgroups(b.shader, 128U, 128U, true);
      test_check(lowered, "bfly_pack16_wg512_stride lowered subgroups");
      nir_validate_shader(b.shader, "bfly_pack16_wg512_stride");

      bool saw_uvec2_cast = false;
      bool saw_stride_256 = false;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_cast &&
                glsl_get_vector_elements(d->type) == 2U &&
                glsl_type_is_32bit(d->type))
               saw_uvec2_cast = true;
            if (d->deref_type != nir_deref_type_ptr_as_array)
               continue;
            nir_deref_instr *par = nir_deref_instr_parent(d);
            if (!par || par->deref_type != nir_deref_type_cast ||
                glsl_get_vector_elements(par->type) != 2U)
               continue;
            nir_scalar idx_s = nir_scalar_resolved(d->arr.index.ssa, 0);
            if (!nir_scalar_is_alu(idx_s) || nir_scalar_alu_op(idx_s) != nir_op_iadd)
               continue;
            for (unsigned c = 0; c < 2U; ++c) {
               nir_scalar sub = nir_scalar_chase_alu_src(idx_s, c);
               sub = nir_scalar_resolved(sub.def, sub.comp);
               if (!nir_scalar_is_alu(sub))
                  continue;
               nir_op sub_op = nir_scalar_alu_op(sub);
               if (sub_op != nir_op_imul && sub_op != nir_op_ishl)
                  continue;
               nir_scalar sc = nir_scalar_resolved(
                  nir_scalar_chase_alu_src(sub, 1).def,
                  nir_scalar_chase_alu_src(sub, 1).comp);
               if (!nir_scalar_is_const(sc))
                  continue;
               uint64_t val = nir_scalar_as_uint(sc);
               if ((sub_op == nir_op_imul && val == 256U) ||
                   (sub_op == nir_op_ishl && val == 8U))
                  saw_stride_256 = true;
            }
         }
      }
      test_check(saw_uvec2_cast && saw_stride_256,
                 "wg=512 uvec2 butterfly keeps 256-slot subgroup stride");
      pco_data stride_data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &stride_data);
      pco_lower_nir(volcanic_ctx, b.shader, &stride_data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &stride_data);
      compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &stride_data, 512U, mem_ctx);
      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void
test_volcanic_hoist_uniform_reduces(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_hoist_uniform_reduces");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *wgx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *wgy = nir_channel(&b, nir_load_workgroup_id(&b), 1);
   nir_def *ucond0 = nir_ine_imm(&b, wgx, 0);
   nir_def *ucond1 = nir_ine_imm(&b, wgy, 0);
   nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                 nir_ishl_imm(&b, lid, 2));
   nir_def *v0 = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
   nir_def *v1 = nir_fadd_imm(&b, v0, 1.0f);

   nir_if *if0 = nir_push_if(&b, ucond0);
   {
      nir_def *r0 = nir_reduce(&b, v0, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_if *if1 = nir_push_if(&b, ucond1);
      {
         nir_def *r1 = nir_reduce(&b, v1, .reduction_op = nir_op_fadd, .cluster_size = 128);
         nir_def *out_addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0),
                                           nir_ishl_imm(&b, lid, 2));
         nir_store_global_2x32(&b, nir_fadd(&b, r0, r1), out_addr, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, if1);
   }
   nir_pop_if(&b, if0);

   pco_data data = { 0 };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "hoist_uniform_reduces");

   unsigned nested_barriers = 0U;
   unsigned outer_if_barriers = 0U;
   nir_foreach_block(blk, nir_shader_get_entrypoint(b.shader)) {
      unsigned depth = 0U;
      for (const nir_cf_node *p = blk->cf_node.parent; p; p = p->parent) {
         if (p->type == nir_cf_node_if)
            ++depth;
      }
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier &&
             nir_intrinsic_execution_scope(intr) == SCOPE_SUBGROUP) {
            if (depth >= 2U)
               ++nested_barriers;
            else if (depth == 1U)
               ++outer_if_barriers;
         }
      }
   }
   test_check(nested_barriers == 0U && outer_if_barriers == 6U,
              "volcanic_hoist_uniform_reduces hoists r1 out of nested uniform if1");
   compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void
test_volcanic_lane0_reduce(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_lane0_reduce");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                 nir_ishl_imm(&b, lid, 2));
   nir_def *val = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
   nir_def *red = nir_reduce(&b, val, .reduction_op = nir_op_fadd, .cluster_size = 128);

   nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   {
      nir_def *out_addr = nir_vec2(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, red, out_addr, .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(&b, nif);

   pco_data data = { 0 };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "lane0_reduce");

   test_check(count_subgroup_barriers(b.shader) == 2U,
              "lane0-only scalar reduce omits final broadcast subgroup barrier");
   compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void
test_volcanic_pack_half_bcsel_self_regs(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "pack_half_bcsel_self_regs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_ishl_imm(&b, lid, 2);
   nir_def *in0 = nir_load_global_2x32(&b, 1, 32,
                                       nir_vec2(&b, nir_iadd_imm(&b, base, 0x10000), nir_imm_int(&b, 0)),
                                       .align_mul = 4);
   nir_def *in1 = nir_load_global_2x32(&b, 1, 32,
                                       nir_vec2(&b, nir_iadd_imm(&b, base, 0x20000), nir_imm_int(&b, 0)),
                                       .align_mul = 4);

   nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *a0 = nir_local_variable_create(b.impl, glsl_uint_type(), "a0");
   nir_variable *a1 = nir_local_variable_create(b.impl, glsl_uint_type(), "a1");
   nir_variable *b0 = nir_local_variable_create(b.impl, glsl_uint_type(), "b0");
   nir_variable *b1 = nir_local_variable_create(b.impl, glsl_uint_type(), "b1");
   nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, a0, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, a1, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, b0, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, b1, nir_imm_int(&b, 0), 1);

   nir_loop *loop = nir_push_loop(&b);
   loop->control = nir_loop_control_dont_unroll;
   {
      nir_def *cur_idx = nir_load_var(&b, idx_var);
      nir_def *cond = nir_ieq_imm(&b, nir_iand_imm(&b, cur_idx, 1), 0);

      nir_def *pa0 = nir_load_var(&b, a0);
      nir_def *pa1 = nir_load_var(&b, a1);
      nir_def *pb0 = nir_load_var(&b, b0);
      nir_def *pb1 = nir_load_var(&b, b1);

      nir_def *s0 = nir_f2f32(&b, nir_u2u16(&b, nir_bcsel(&b, cond, pa0, pb0)));
      nir_def *s1 = nir_f2f32(&b, nir_u2u16(&b, nir_bcsel(&b, cond, pa1, pb1)));
      nir_def *n0 = nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, s0, in0)));
      nir_def *n1 = nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, s1, in1)));

      nir_store_var(&b, a0, nir_bcsel(&b, cond, n0, nir_load_var(&b, a0)), 1);
      nir_store_var(&b, a1, nir_bcsel(&b, cond, n1, nir_load_var(&b, a1)), 1);
      nir_store_var(&b, b0, nir_bcsel(&b, cond, nir_load_var(&b, b0), n0), 1);
      nir_store_var(&b, b1, nir_bcsel(&b, cond, nir_load_var(&b, b1), n1), 1);

      nir_def *next_idx = nir_iadd_imm(&b, cur_idx, 1);
      nir_store_var(&b, idx_var, next_idx, 1);
      nir_break_if(&b, nir_uge_imm(&b, next_idx, 4));
   }
   nir_pop_loop(&b, loop);

   nir_def *sum =
      nir_fadd(&b,
               nir_fadd(&b, nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, a0))),
                        nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, a1)))),
               nir_fadd(&b, nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, b0))),
                        nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, b1)))));
   nir_store_global_2x32(&b, sum,
                         nir_vec2(&b, nir_iadd_imm(&b, base, 0x30000), nir_imm_int(&b, 0)),
                         .write_mask = 1, .align_mul = 4);

   pco_data data = { .cs.global_shmem = true };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "pack_half_bcsel_self_regs");

   test_check(shader_count_intrinsic(b.shader, nir_intrinsic_decl_reg) == 3U,
              "pack_volcanic_half_regs pairs bcsel self-reg half accumulators (5 -> 3 regs)");
   compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_pack_half_regs(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   const struct {
      bool match_cond;
      bool f2f32_use;
      unsigned expect_regs;
   } cases[] = {
      { true, true, 2U },
      { false, true, 3U },
      { true, false, 3U },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "pack_half_regs_%u", i);
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_ishl_imm(&b, lid, 2);
      nir_def *a = nir_load_global_2x32(&b, 1, 32,
                                        nir_vec2(&b, nir_iadd_imm(&b, base, 0x10000), nir_imm_int(&b, 0)),
                                        .align_mul = 4);
      nir_def *c = nir_load_global_2x32(&b, 1, 32,
                                        nir_vec2(&b, nir_iadd_imm(&b, base, 0x20000), nir_imm_int(&b, 0)),
                                        .align_mul = 4);

      nir_variable *idx_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_variable *lo_var = nir_local_variable_create(b.impl, glsl_uint_type(), "lo");
      nir_variable *hi_var = nir_local_variable_create(b.impl, glsl_uint_type(), "hi");
      nir_store_var(&b, idx_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, lo_var, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, hi_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      loop->control = nir_loop_control_dont_unroll;
      {
         nir_def *cur_idx = nir_load_var(&b, idx_var);
         nir_def *prev_lo = nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, lo_var)));
         nir_def *prev_hi = nir_f2f32(&b, nir_u2u16(&b, nir_load_var(&b, hi_var)));
         nir_def *cond0 = nir_ieq_imm(&b, nir_iand_imm(&b, nir_iadd(&b, cur_idx, lid), 1), 0);
         nir_def *cond1 = cases[i].match_cond
            ? cond0
            : nir_ieq_imm(&b, nir_iand_imm(&b, cur_idx, 1), 0);

         nir_def *next_lo = nir_bcsel(&b, cond0,
                                      nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, prev_lo, a))),
                                      nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, prev_lo, c))));
         nir_def *next_hi = nir_bcsel(&b, cond1,
                                      nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, prev_hi, c))),
                                      nir_u2u32(&b, nir_f2f16(&b, nir_fadd(&b, prev_hi, a))));
         nir_store_var(&b, lo_var, next_lo, 1);
         nir_store_var(&b, hi_var, next_hi, 1);
         nir_def *next_idx = nir_iadd_imm(&b, cur_idx, 1);
         nir_store_var(&b, idx_var, next_idx, 1);
         nir_break_if(&b, nir_uge_imm(&b, next_idx, 4));
      }
      nir_pop_loop(&b, loop);

      nir_def *lo_raw = nir_u2u16(&b, nir_load_var(&b, lo_var));
      nir_def *hi_raw = nir_u2u16(&b, nir_load_var(&b, hi_var));
      nir_def *out = cases[i].f2f32_use
         ? nir_fadd(&b, nir_f2f32(&b, lo_raw), nir_f2f32(&b, hi_raw))
         : nir_iadd(&b, nir_u2u32(&b, lo_raw), nir_u2u32(&b, hi_raw));
      nir_store_global_2x32(&b, out,
                            nir_vec2(&b, nir_iadd_imm(&b, base, 0x30000), nir_imm_int(&b, 0)),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { .cs.global_shmem = true };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      nir_validate_shader(b.shader, "pack_half_regs");

      test_check(shader_count_intrinsic(b.shader, nir_intrinsic_decl_reg) == cases[i].expect_regs,
                 "pack_volcanic_half_regs decl_reg count matches expectation");

      if (cases[i].match_cond && cases[i].f2f32_use)
         compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);

      ralloc_free(b.shader);
   }

   ralloc_free(mem_ctx);
}

static void test_volcanic_remat_block_inputs(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "remat_block_inputs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 128;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *pc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 4);
   nir_def *lane = nir_iand_imm(&b, nir_ushr_imm(&b, lid, 2), 7);
   nir_def *gaddr = nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0));

   nir_if *outer = nir_push_if(&b, nir_ult_imm(&b, lid, 64));
   {
      nir_if *inner_cond = nir_push_if(&b, nir_ine_imm(&b, pc, 0));
      {
         nir_def *v0 = nir_iadd(&b, pc, lane);
         nir_store_global_2x32(&b, v0, gaddr, .write_mask = 1, .align_mul = 4);
      }
      nir_push_else(&b, inner_cond);
      {
         nir_store_global_2x32(&b, lane, gaddr, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, inner_cond);
   }
   nir_push_else(&b, outer);
   {
      nir_def *v1 = nir_iadd(&b, nir_imul_imm(&b, pc, 3), lane);
      nir_if *only_if = nir_push_if(&b, nir_ieq_imm(&b, pc, 7));
      {
         nir_store_global_2x32(&b, v1, gaddr, .write_mask = 1, .align_mul = 4);
      }
      nir_pop_if(&b, only_if);
   }
   nir_pop_if(&b, outer);

   pco_data data = { .cs.global_shmem = true };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);
   nir_validate_shader(b.shader, "remat_volcanic_block_inputs");

   test_check(shader_count_intrinsic(b.shader, nir_intrinsic_load_push_constant) >= 2U,
              "remat_volcanic_block_inputs clones cross-block push constant");

   compile_volcanic_cs_lowered(volcanic_ctx, b.shader, &data, 128U, mem_ctx);
   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_vec_spill_comp_copy(pco_ctx *volcanic_ctx)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(volcanic_ctx),
                                                  "volcanic_vec_spill_comp_copy");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 256;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x40000), nir_imm_int(&b, 0));
   nir_def *lane_off = nir_ishl_imm(&b, lid, 9);

   enum { N_VECS = 64 };
   nir_def *vecs[N_VECS];
   for (unsigned i = 0; i < N_VECS; ++i) {
      nir_def *off = nir_iadd_imm(&b, lane_off, i * 16U);
      nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0), nir_channel(&b, base, 1), off);
      vecs[i] = nir_load_global_2x32(&b, 4, 32, addr, .align_mul = 16);
   }
   for (unsigned i = 0; i < N_VECS / 2U; ++i) {
      nir_def *off = nir_iadd_imm(&b, lane_off, i * 16U);
      nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0), nir_channel(&b, base, 1), off);
      nir_def *val = nir_fadd(&b, vecs[i], vecs[i + N_VECS / 2U]);
      nir_store_global_2x32(&b, val, addr, .write_mask = 0xf, .align_mul = 16);
   }

   pco_data data = { .cs.global_shmem = true };
   pco_preprocess_nir(volcanic_ctx, b.shader, &data);
   pco_lower_nir(volcanic_ctx, b.shader, &data);
   pco_postprocess_nir(volcanic_ctx, b.shader, &data);

   pco_data lowered = data;
   init_compute_pco_data(&data, b.shader);
   data.volcanic = lowered.volcanic;
   data.common.shareds = ALIGN_POT(data.common.shareds, 4U);
   data.common.spill_info = (pco_range){
      .start = data.common.shareds,
      .count = 3U,
   };
   data.common.shareds += 4U;

   pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
   test_check(sh != NULL, "vec_spill_comp_copy trans_nir");
   pco_process_ir(volcanic_ctx, sh);

   test_check(pco_shader_data(sh)->common.spilled_temps > 0U,
              "vec_spill_comp_copy triggers vector spilling");

   pco_foreach_func_in_shader (func, sh) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_MBYP && pco_ref_get_chans(instr->dest[0]) > 1U) {
            test_check(pco_instr_get_rpt(instr) == pco_ref_get_chans(instr->dest[0]),
                       "multi-channel mbyp after RA must repeat across all channels");
         }
      }
   }

   pco_encode_ir(volcanic_ctx, sh);
   test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
              "vec_spill_comp_copy encode OK");
   validate_volcanic_binary_stream(pco_shader_binary_data(sh),
                                   pco_shader_binary_size(sh) / sizeof(uint32_t),
                                   NULL, NULL, NULL, NULL, NULL);

   ralloc_free(b.shader);
   ralloc_free(mem_ctx);
}

static void test_volcanic_wide_vec_small_budget(pco_ctx *ctx)
{
   for (unsigned unsplittable = 0U; unsplittable < 2U; ++unsplittable) {
      pco_builder b =
         volcanic_schedule_test_builder(ctx,
                                        unsplittable
                                           ? "volcanic_wide_vec_unallocable"
                                           : "volcanic_wide_vec_small_budget");
      pco_shader *shader = b.func->parent_shader;
      shader->stage = MESA_SHADER_COMPUTE;
      shader->data.common.uses.barriers = true;
      shader->data.cs.workgroup_size[0] = 1024U;
      shader->data.cs.workgroup_size[1] = 1U;
      shader->data.cs.workgroup_size[2] = 1U;
      shader->data.common.spill_info = (pco_range){
         .start = 20U,
         .count = 3U,
      };
      shader->data.common.shareds = 24U;

      pco_ref base = pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2);
      pco_ref out_base = pco_ref_hwreg_vec(16, PCO_REG_CLASS_SHARED, 2);
      pco_ref lane = pco_ref_hwreg(0, PCO_REG_CLASS_VTXIN);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);

      enum { N_PRESSURE = 20 };
      pco_ref pressure[N_PRESSURE];
      for (unsigned i = 0U; i < N_PRESSURE; ++i) {
         pco_ref tmp = pco_ref_new_ssa32(b.func);
         pco_ref imm = pco_ref_new_ssa32(b.func);
         pco_movi32(&b, imm, pco_ref_imm32(i + 1U));
         pco_iadd32(&b, tmp, lane, imm, pco_ref_null());
         pressure[i] = tmp;
      }

      pco_ref wide = pco_ref_new_ssa(b.func, 32, 8);
      if (unsplittable) {
         pco_ref elems[8];
         for (unsigned c = 0U; c < 8U; ++c)
            elems[c] = pressure[c];
         pco_vec(&b, wide, 8U, elems);
         pco_ref copy = pco_ref_new_ssa(b.func, 32, 8);
         pco_mbyp(&b, copy, wide, .rpt = 8U);
         wide = copy;
      } else {
         pco_ld_buffer(&b, wide, drc, pco_ref_imm8(8), base, lane);
      }

      pco_ref acc = pco_ref_new_ssa32(b.func);
      pco_movi32(&b, acc, pco_ref_imm32(0U));
      for (unsigned i = 0U; i < N_PRESSURE; ++i) {
         pco_ref sum = pco_ref_new_ssa32(b.func);
         pco_iadd32(&b, sum, acc, pressure[i], pco_ref_null());
         acc = sum;
      }
      for (unsigned c = 0U; c < 8U; c += 3U) {
         pco_ref elem = pco_ref_new_ssa32(b.func);
         pco_ref sum = pco_ref_new_ssa32(b.func);
         pco_comp(&b, elem, wide, pco_ref_val16(c));
         pco_iadd32(&b, sum, acc, elem, pco_ref_null());
         acc = sum;
      }

      pco_st32_buffer(&b, acc, drc, pco_ref_imm8(1), out_base, pco_zero);

      test_check(pco_schedule(shader), "wide_vec_small_budget schedule");
      pco_pre_ra_legalize(shader);
      pco_ra(shader);

      if (unsplittable) {
         test_check(pco_shader_encode_status(shader) ==
                       PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA,
                    "unspittable wide vec with <8 allocable temps fails cleanly");
      } else {
         pco_post_ra_legalize(shader);
         pco_end(shader);
         pco_encode_ir(ctx, shader);
         test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                    "splittable 8ch load with <8 allocable temps encodes OK");
         validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                         pco_shader_binary_size(shader) /
                                            sizeof(uint32_t),
                                         NULL, NULL, NULL, NULL, NULL);
      }
      ralloc_free(shader->nir);
   }
}

static void test_volcanic_wide_vec_spill(pco_ctx *ctx)
{
   enum { N_WIDE = 48 };

   for (unsigned use_addr64 = 0U; use_addr64 < 2U; ++use_addr64) {
      pco_builder b =
         volcanic_schedule_test_builder(ctx,
                                        use_addr64
                                           ? "volcanic_wide_ld_spill"
                                           : "volcanic_wide_ld_buffer_spill");
      pco_shader *shader = b.func->parent_shader;
      shader->data.common.spill_info = (pco_range){
         .start = 20U,
         .count = 3U,
      };
      shader->data.common.shareds = 24U;

      pco_ref base = pco_ref_hwreg_vec(12, PCO_REG_CLASS_SHARED, 2);
      pco_ref out_base = pco_ref_hwreg_vec(16, PCO_REG_CLASS_SHARED, 2);
      pco_ref lane = pco_ref_hwreg(0, PCO_REG_CLASS_VTXIN);
      pco_ref drc = pco_ref_drc(PCO_DRC_0);

      pco_ref wide_vecs[N_WIDE];
      for (unsigned i = 0U; i < N_WIDE; ++i) {
         pco_ref off = pco_ref_new_ssa32(b.func);
         pco_ref imm = pco_ref_new_ssa32(b.func);
         pco_movi32(&b, imm, pco_ref_imm32(i * 32U));
         pco_iadd32(&b, off, lane, imm, pco_ref_null());

         wide_vecs[i] = pco_ref_new_ssa(b.func, 32, 8);
         if (use_addr64) {
            pco_ref lo = pco_ref_new_ssa32(b.func);
            pco_ref hi = pco_ref_new_ssa32(b.func);
            pco_add64_32(&b, lo, hi,
                         pco_ref_hwreg(12, PCO_REG_CLASS_SHARED),
                         pco_ref_hwreg(13, PCO_REG_CLASS_SHARED),
                         off, pco_ref_null());
            pco_ref addr = pco_ref_new_ssa(b.func, 32, 2);
            pco_ref comps[2] = { lo, hi };
            pco_vec(&b, addr, 2, comps);
            pco_ld(&b, wide_vecs[i], drc, pco_ref_imm8(8), addr);
         } else {
            pco_ld_buffer(&b, wide_vecs[i], drc, pco_ref_imm8(8), base, off);
         }
      }

      pco_ref acc = pco_ref_new_ssa32(b.func);
      pco_movi32(&b, acc, pco_ref_imm32(0U));
      for (unsigned i = 0U; i < N_WIDE; ++i) {
         pco_ref c0 = pco_ref_new_ssa32(b.func);
         pco_ref c4 = pco_ref_new_ssa32(b.func);
         pco_ref c7 = pco_ref_new_ssa32(b.func);
         pco_comp(&b, c0, wide_vecs[i], pco_ref_val16(0));
         pco_comp(&b, c4, wide_vecs[i], pco_ref_val16(4));
         pco_comp(&b, c7, wide_vecs[i], pco_ref_val16(7));

         pco_ref s0 = pco_ref_new_ssa32(b.func);
         pco_ref s1 = pco_ref_new_ssa32(b.func);
         pco_ref s2 = pco_ref_new_ssa32(b.func);
         pco_iadd32(&b, s0, acc, c0, pco_ref_null());
         pco_iadd32(&b, s1, s0, c4, pco_ref_null());
         pco_iadd32(&b, s2, s1, c7, pco_ref_null());
         acc = s2;
      }

      pco_st32_buffer(&b, acc, drc, pco_ref_imm8(1), out_base, pco_zero);

      test_check(pco_schedule(shader), "wide_vec_spill schedule");
      pco_pre_ra_legalize(shader);
      pco_ra(shader);

      unsigned ld4_count = 0U;
      unsigned wide_ld_count = 0U;
      enum pco_op expected_op = use_addr64 ? PCO_OP_LD : PCO_OP_LD_BUFFER;
      pco_foreach_func_in_shader (func, shader) {
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op != expected_op)
               continue;
            unsigned dwords = pco_ref_get_imm(instr->src[1]);
            if (dwords == 4U)
               ld4_count++;
            else if (dwords > 4U)
               wide_ld_count++;
         }
      }
      test_check(wide_ld_count == 0U && ld4_count >= N_WIDE * 2U,
                 "wide vec load split into 4-dword chunks on RA retry");
      test_check(pco_shader_data(shader)->common.spilled_temps > 0U,
                 "wide_vec_spill triggers spilling after chunk split");

      pco_post_ra_legalize(shader);
      pco_end(shader);
      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "wide_vec_spill encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(shader->nir);
   }
}

static void
test_volcanic_wide_subgroups(pco_ctx *ctx)
{
   static const struct {
      nir_op op;
      unsigned size;
      unsigned cluster;
      bool divergent;
   } cases[] = {
      { nir_op_iadd, 128, 0, false },
      { nir_op_imul, 193, 0, true },
      { nir_op_imin, 128, 0, true },
      { nir_op_imax, 193, 0, true },
      { nir_op_umin, 193, 0, false },
      { nir_op_umax, 193, 0, false },
      { nir_op_iand, 193, 0, false },
      { nir_op_ior, 193, 0, false },
      { nir_op_ixor, 193, 0, false },
      { nir_op_iadd, 193, 8, true },
      { nir_op_imin, 193, 32, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "wide_subgroup");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = cases[i].size;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *lo = nir_iadd_imm(&b, lane, -123);
      nir_def *hi = nir_iadd_imm(&b, lane, -64);
      nir_def *v = nir_pack_64_2x32_split(&b, lo, hi);
      nir_if *active = NULL;
      if (cases[i].divergent)
         active = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, lane, 3), 0));

      /* Keep both components live to exercise the vector dispatch as well. */
      if (cases[i].op == nir_op_ixor)
         v = nir_vec2(&b, v, nir_pack_64_2x32_split(&b, hi, lo));
      nir_def *out = nir_reduce(&b, v, .reduction_op = cases[i].op,
                                .cluster_size = cases[i].cluster);
      nir_def *results[3] = { out };
      if (out->num_components == 2) {
         results[0] = nir_channel(&b, out, 0);
         results[1] = nir_channel(&b, out, 1);
      } else if (cases[i].op == nir_op_iadd) {
         results[1] = nir_inclusive_scan(&b, v, .reduction_op = nir_op_iadd);
         results[2] = nir_exclusive_scan(&b, v, .reduction_op = nir_op_iadd);
      }
      for (unsigned j = 0; j < ARRAY_SIZE(results) && results[j]; j++) {
         nir_def *off = nir_iadd_imm(&b, nir_imul_imm(&b, lid, 24), j * 8);
         nir_store_global_2x32(&b, nir_unpack_64_2x32(&b, results[j]),
                               nir_vec2(&b, off, nir_imm_int(&b, 1)),
                               .write_mask = 3, .align_mul = 8);
      }
      if (active)
         nir_pop_if(&b, active);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(ctx, b.shader, &data, mem_ctx);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "64-bit integer subgroup operation encodes");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                     pco_shader_binary_size(shader) / sizeof(uint32_t),
                                     NULL, NULL, NULL, NULL, NULL);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void
test_volcanic_wave3c_subgroup_and_add64(pco_ctx *volcanic_ctx)
{
   /* 1. Multi-slot (wg=256) extended f16/u16 reductions + f16vec4 & coalesced shuffles:
    *    must encode with LD8 bursts, zero DMA_IDF barriers, and zero DMA_ATOM.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_subgroups");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *f16 = nir_f2f16(&b, nir_u2f32(&b, lane));
      nir_def *u16 = nir_u2u16(&b, lane);

      nir_def *r_f16 = nir_reduce(&b, f16, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_def *r_u16 = nir_reduce(&b, u16, .reduction_op = nir_op_umax, .cluster_size = 64);

      nir_def *f16v4 = nir_vec4(&b, f16, f16, f16, f16);
      nir_def *s_v4 = nir_shuffle_xor(&b, f16v4, nir_imm_int(&b, 16));

      nir_def *s0 = nir_shuffle_xor(&b, nir_u2f32(&b, lane), nir_imm_int(&b, 8));
      nir_def *s1 = nir_shuffle_xor(&b, nir_f2f32(&b, r_f16), nir_imm_int(&b, 8));
      nir_def *s2 = nir_shuffle_xor(&b, nir_u2u32(&b, r_u16), nir_imm_int(&b, 8));

      nir_def *sum = nir_fadd(&b, s0, s1);
      sum = nir_fadd(&b, sum, nir_f2f32(&b, nir_channel(&b, s_v4, 0)));
      nir_def *out = nir_iadd(&b, nir_f2u32(&b, sum), s2);
      nir_store_global_2x32(&b, out, nir_vec2(&b, nir_imm_int(&b, 0x4000), nir_imm_int(&b, 0)),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "wave3c subgroup encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, num_dw, NULL, NULL, NULL, NULL, NULL);

      unsigned dma_idf_cnt = 0U, ld8_cnt = 0U, ld4_cnt = 0U;
      for (unsigned off = 0U; off < num_dw;) {
         unsigned len = pco_volcanic_packet_len(words + off, num_dw - off);
         if (pco_volcanic_classify_w0(words[off]) == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma d;
            if (pco_volcanic_decode_dma(words + off, len, &d, NULL)) {
               if (d.op == PCO_VOLCANIC_DMA_IDF)
                  dma_idf_cnt++;
               if (d.op == PCO_VOLCANIC_DMA_LD && d.burst_bytes.index == 32U)
                  ld8_cnt++;
               if (d.op == PCO_VOLCANIC_DMA_LD && d.burst_bytes.index == 16U)
                  ld4_cnt++;
            }
         }
         off += len;
      }
      test_check(dma_idf_cnt == 0U, "multi-slot SCOPE_SUBGROUP barriers emit 0 DMA_IDF");
      test_check(ld8_cnt > 0U, "128-wide reduction uses LD8 bursts");
      test_check(ld4_cnt > 0U, "coalesced shuffle uses LD4 burst");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 2. High-temp PCO_OP_ADD64_32 (>= 128 TEMPs) must fall back to 32+32 carry cleanly. */
   {
      pco_builder b = volcanic_schedule_test_builder(volcanic_ctx, "wave3c_add64_hi_temp");
      pco_shader *shader = b.func->parent_shader;
      shader->data.common.temps = 230U;
      shader->data.common.shareds = 44U;
      const pco_ref dst0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
      const pco_ref dst1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      const pco_ref sh40 = pco_ref_hwreg(40, PCO_REG_CLASS_SHARED);
      const pco_ref sh41 = pco_ref_hwreg(41, PCO_REG_CLASS_SHARED);
      const pco_ref off = pco_ref_hwreg(131, PCO_REG_CLASS_TEMP);
      pco_add64_32(&b, dst0, dst1, sh40, sh41, off, pco_ref_null(), .s = true);
      pco_ld(&b, pco_ref_hwreg(4, PCO_REG_CLASS_TEMP), pco_ref_drc(PCO_DRC_0),
             pco_ref_imm8(1), pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 2));
      pco_end(shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "high-temp add64_32 fallback encodes OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(shader);
   }

   /* 3. Interleaved ALU + function_temp stores must coalesce shuffles into ST4/LD4
    *    while scalar subgroup reductions keep compact 16x8->16 LD8 trees.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_coalesce_interleaved");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_variable *sf_var =
         nir_local_variable_create(b.impl,
                                   glsl_array_type(glsl_float_type(), 4, 0),
                                   "Sf");
      nir_deref_instr *sf_base = nir_build_deref_var(&b, sf_var);

      nir_def *lane = nir_load_subgroup_invocation(&b);
      nir_def *in0 = nir_u2f32(&b, lane);
      nir_def *in1 = nir_fadd_imm(&b, in0, 1.0f);
      nir_def *in2 = nir_fadd_imm(&b, in0, 2.0f);
      nir_def *in3 = nir_fadd_imm(&b, in0, 3.0f);

      nir_def *mask = nir_imm_int(&b, 1);
      nir_def *sh0 = nir_shuffle_xor(&b, in0, mask);
      nir_store_deref(&b, nir_build_deref_array_imm(&b, sf_base, 0),
                      nir_fmul_imm(&b, sh0, 0.5f), 1);
      nir_def *h1 = nir_fadd(&b, in1, in2);
      nir_def *sh1 = nir_shuffle_xor(&b, h1, mask);
      nir_store_deref(&b, nir_build_deref_array_imm(&b, sf_base, 1), sh1, 1);
      nir_def *sh2 = nir_shuffle_xor(&b, in2, mask);
      nir_def *sh3 = nir_shuffle_xor(&b, in3, mask);

      nir_def *r0 = nir_reduce(&b, in0, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_store_deref(&b, nir_build_deref_array_imm(&b, sf_base, 2),
                      nir_fadd(&b, r0, nir_fadd(&b, sh2, sh3)), 1);
      nir_def *r1 = nir_reduce(&b, in1, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_def *r2 = nir_reduce(&b, in2, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_def *r3 = nir_reduce(&b, in3, .reduction_op = nir_op_fadd, .cluster_size = 128);

      nir_def *acc = nir_load_deref(&b, nir_build_deref_array_imm(&b, sf_base, 0));
      acc = nir_fadd(&b, acc, nir_load_deref(&b, nir_build_deref_array_imm(&b, sf_base, 1)));
      acc = nir_fadd(&b, acc, nir_load_deref(&b, nir_build_deref_array_imm(&b, sf_base, 2)));
      acc = nir_fadd(&b, acc, nir_fadd(&b, nir_fadd(&b, r1, r2), r3));

      nir_store_global_2x32(&b, acc, nir_vec2(&b, nir_imm_int(&b, 0x4000), nir_imm_int(&b, 0)),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "wave3c interleaved coalesce encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, num_dw, NULL, NULL, NULL, NULL, NULL);

      unsigned dma_idf_cnt = 0U, st4_cnt = 0U, ld8_cnt = 0U, ld4_cnt = 0U;
      for (unsigned off = 0U; off < num_dw;) {
         unsigned len = pco_volcanic_packet_len(words + off, num_dw - off);
         if (pco_volcanic_classify_w0(words[off]) == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma d;
            if (pco_volcanic_decode_dma(words + off, len, &d, NULL)) {
               if (d.op == PCO_VOLCANIC_DMA_IDF)
                  dma_idf_cnt++;
               if (d.op == PCO_VOLCANIC_DMA_ST && d.burst_bytes.index == 16U)
                  st4_cnt++;
               if (d.op == PCO_VOLCANIC_DMA_LD && d.burst_bytes.index == 32U)
                  ld8_cnt++;
               if (d.op == PCO_VOLCANIC_DMA_LD && d.burst_bytes.index == 16U)
                  ld4_cnt++;
            }
         }
         off += len;
      }
      test_check(dma_idf_cnt == 0U, "coalesced batch barriers emit 0 DMA_IDF");
      test_check(st4_cnt >= 1U && ld4_cnt >= 1U && ld8_cnt == 12U,
                 "interleaved shuffle emits ST4/LD4 while scalar reduces emit LD8 trees");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 4. High live vector pressure in wg=512 (44-temp multi-slot cap) must
    *    spill vregs and multi-channel SSA vectors cleanly without RA abort.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_wg512_vec_spill");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 512;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_variable *sh_var =
         nir_variable_create(b.shader,
                             nir_var_mem_shared,
                             glsl_array_type(glsl_uint_type(), 512, 0),
                             "wg512_scratch");
      nir_deref_instr *sh_deref = nir_build_deref_var(&b, sh_var);

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0));

      enum { N_VECS = 14 };
      nir_def *vecs[N_VECS];
      for (unsigned i = 0; i < N_VECS; ++i) {
         nir_def *off = nir_iadd_imm(&b, nir_ishl_imm(&b, lid, 4), i * 8192U);
         nir_def *addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                       nir_channel(&b, base, 1), off);
         vecs[i] = nir_load_global_2x32(&b, 4, 32, addr, .align_mul = 16);
      }

      nir_store_deref(&b, nir_build_deref_array(&b, sh_deref, lid), lid, 1);
      nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL,
                  nir_var_mem_shared);
      nir_def *peer =
         nir_load_deref(&b,
                        nir_build_deref_array(&b,
                                              sh_deref,
                                              nir_ixor(&b, lid, nir_imm_int(&b, 1))));
      nir_def *peer_f = nir_u2f32(&b, peer);

      nir_def *acc = nir_replicate(&b, peer_f, 4);
      for (unsigned i = 0; i < N_VECS; ++i)
         acc = nir_fadd(&b, acc, vecs[i]);

      nir_def *out = nir_fadd(&b,
                              nir_fadd(&b, nir_channel(&b, acc, 0), nir_channel(&b, acc, 1)),
                              nir_fadd(&b, nir_channel(&b, acc, 2), nir_channel(&b, acc, 3)));
      nir_store_global_2x32(&b, out,
                            nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                          nir_channel(&b, base, 1),
                                          nir_ishl_imm(&b, lid, 2)),
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      data.cs.workgroup_size[0] = b.shader->info.workgroup_size[0];
      data.cs.workgroup_size[1] = b.shader->info.workgroup_size[1];
      data.cs.workgroup_size[2] = b.shader->info.workgroup_size[2];
      data.common.spill_info = (pco_range){ .start = 24U, .count = 3U };
      data.common.shareds = MAX2(data.common.shareds, 32U);

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "wg=512 tight-temp vec spill trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "wg=512 tight-temp vec spill encode OK");
      const pco_common_data *compiled = &pco_shader_data(shader)->common;
      test_check(compiled->spilled_temps > 0U,
                 "wg=512 tight-temp vec spill actually spilled");
      test_check(compiled->temps <= 48U,
                 "wg=512 vec spill stays within tight USC temp cap");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 5. Two vec4 shuffles sharing an XOR mask coalesce into one 8-dword batch
    *    using ST4 pairs, one subgroup barrier, and one LD8 burst.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_vec8_shuffle");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 256;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *gidx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
      nir_def *base = nir_imul_imm(&b, nir_iadd(&b, gidx, tid), 32U);
      nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, base, 0x8000U), nir_imm_int(&b, 0));
      nir_def *v0 = nir_load_global_2x32(&b, 4, 32, addr, .align_mul = 16);
      nir_def *v1 = nir_load_global_2x32(&b, 4, 32,
                                         nir_vec2(&b, nir_iadd_imm(&b, base, 0x8010U),
                                                  nir_imm_int(&b, 0)),
                                         .align_mul = 16);
      nir_def *mask = nir_imm_int(&b, 8U);
      nir_def *s0 = nir_shuffle_xor(&b, v0, mask);
      nir_def *s1 = nir_shuffle_xor(&b, v1, mask);
      nir_store_global_2x32(&b, nir_fadd(&b, s0, s1), addr,
                            .write_mask = 0xf, .align_mul = 16);

      pco_data data = { .cs.workgroup_size = { 256U, 1U, 1U } };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "vec8 shuffle batch encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      unsigned num_dw = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, num_dw, NULL, NULL, NULL, NULL, NULL);

      unsigned ld8_cnt = 0U, wg_barrier_cnt = 0U;
      for (unsigned off = 0U; off < num_dw;) {
         unsigned len = pco_volcanic_packet_len(words + off, num_dw - off);
         enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
         if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma d;
            if (pco_volcanic_decode_dma(words + off, len, &d, NULL) &&
                d.op == PCO_VOLCANIC_DMA_LD && d.burst_bytes.index == 32U)
               ld8_cnt++;
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl cv;
            if (pco_volcanic_decode_ctrl(words + off, len, &cv, NULL) &&
                cv.op == PCO_VOLCANIC_CTRL_WGBARRIER)
               wg_barrier_cnt++;
         }
         off += len;
      }
      test_check(ld8_cnt >= 1U, "2x vec4 shuffle coalesces into LD8 burst");
      test_check(wg_barrier_cnt <= 2U, "2x vec4 shuffle emits single barrier pair");

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 6. Non-aliased load_deref(function_temp) hoists past shuffle batches, while
    *    RAW-aliased store_deref -> load_deref to the same variable breaks batching.
    */
   for (unsigned aliased = 0U; aliased < 2U; ++aliased) {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_deref_hoist");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_variable *sf_var =
         nir_local_variable_create(b.impl, glsl_array_type(glsl_float_type(), 2, 0), "sf");
      nir_variable *aux_var =
         nir_local_variable_create(b.impl, glsl_float_type(), "aux");
      nir_deref_instr *sf0 = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sf_var), 0);
      nir_deref_instr *sf1 = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, sf_var), 1);
      nir_deref_instr *aux = nir_build_deref_var(&b, aux_var);

      nir_def *v0 = nir_u2f32(&b, tid);
      nir_store_deref(&b, sf0, v0, 1);
      nir_store_deref(&b, sf1, nir_fadd_imm(&b, v0, 1.0f), 1);
      nir_store_deref(&b, aux, nir_fadd_imm(&b, v0, 2.0f), 1);

      nir_def *mask = nir_imm_int(&b, 4U);
      nir_def *a = nir_load_deref(&b, sf0);
      nir_def *sa = nir_shuffle(&b, a, nir_ixor(&b, tid, mask));
      if (aliased)
         nir_store_deref(&b, sf1, nir_fadd(&b, a, sa), 1);
      else
         nir_store_deref(&b, aux, nir_fadd(&b, a, sa), 1);

      nir_def *bval = nir_load_deref(&b, sf1);
      nir_def *sb = nir_shuffle(&b, bval, nir_ixor(&b, tid, mask));
      nir_def *res = nir_fadd(&b, nir_load_deref(&b, aux), nir_fadd(&b, bval, sb));

      nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x8000U),
                               nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, res, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { .cs.workgroup_size = { 128U, 1U, 1U } };
      pco_nir_lower_subgroups(b.shader, 128U, 128U, true);
      unsigned wg_barriers = 0U;
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
               wg_barriers++;
         }
      }
      if (!aliased)
         test_check(wg_barriers == 1U, "non-aliased load_deref coalesces shuffles");
      else
         test_check(wg_barriers >= 2U, "RAW-aliased store/load_deref prevents unsafe hoist");

      (void)data;
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* 7. Partial-live vec4 nir_reduce reduces only live channels in one 3-barrier
    *    parallel tree without per_subgroup_vec4_var.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_vec_reduce_live");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.api_subgroup_size = 128;

      nir_def *tid = nir_load_local_invocation_index(&b);
      nir_def *f = nir_u2f32(&b, tid);
      nir_def *v = nir_vec4(&b, f, nir_fadd_imm(&b, f, 1.0f),
                            nir_imm_float(&b, 0.0f), nir_imm_float(&b, 0.0f));
      nir_def *red = nir_reduce(&b, v, .reduction_op = nir_op_fadd);
      nir_def *out = nir_fadd(&b, nir_channel(&b, red, 0), nir_channel(&b, red, 1));
      nir_def *addr = nir_vec2(&b, nir_iadd_imm(&b, nir_ishl_imm(&b, tid, 2), 0x8000U),
                               nir_imm_int(&b, 0));
      nir_store_global_2x32(&b, out, addr, .write_mask = 1, .align_mul = 4);

      pco_nir_lower_subgroups(b.shader, 128U, 128U, true);
      unsigned sg_barriers = 0U;
      bool has_sg_vec4 = false;
      nir_foreach_variable_with_modes(var, b.shader, nir_var_mem_shared) {
         if (var->name && !strcmp(var->name, "per_subgroup_vec4_var"))
            has_sg_vec4 = true;
      }
      nir_foreach_block(blk, b.impl) {
         nir_foreach_instr(instr, blk) {
            if (instr->type == nir_instr_type_intrinsic &&
                nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_barrier)
               sg_barriers++;
         }
      }
      test_check(sg_barriers == 3U, "uniform vec reduce uses 3-barrier tree");
      test_check(!has_sg_vec4, "uniform vec reduce omits per_subgroup_vec4_var");

      pco_data data = { .cs.workgroup_size = { 128U, 1U, 1U } };
      pco_shader *shader = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "vec reduce encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);

      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_volcanic_multi_dest_no_alias(pco_ctx *ctx)
{
   /* 1. RA must separate an unused dest[0] from a live dest[1] even without DCE. */
   {
      pco_builder b =
         volcanic_schedule_test_builder(ctx, "volcanic_multi_dest_ra_no_alias");
      pco_shader *shader = b.func->parent_shader;
      pco_ref out_base = pco_ref_hwreg_vec(8, PCO_REG_CLASS_SHARED, 2);
      pco_ref lane = pco_ref_hwreg(0, PCO_REG_CLASS_VTXIN);
      pco_ref s0 = pco_ref_new_ssa32(b.func);
      pco_ref s1 = pco_ref_new_ssa32(b.func);
      pco_ref dead_sum = pco_ref_new_ssa32(b.func);
      pco_ref carry = pco_ref_new_ssa32(b.func);
      pco_ref off = pco_ref_new_ssa32(b.func);

      pco_iadd32(&b, s0, lane, pco_ref_imm32(0x7fffffffU), pco_ref_null());
      pco_iadd32(&b, s1, lane, pco_ref_imm32(32U), pco_ref_null());
      pco_iadd32(&b, off, lane, pco_ref_imm32(0U), pco_ref_null());
      pco_uadd_carry(&b, dead_sum, carry, s0, s1);
      pco_st32_buffer(&b, carry, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(1),
                      out_base, off);

      test_check(pco_schedule(shader), "multi_dest schedule");
      pco_pre_ra_legalize(shader);
      pco_ra(shader);
      pco_post_ra_legalize(shader);
      pco_end(shader);

      bool saw_uadd = false;
      pco_foreach_func_in_shader (func, shader) {
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op != PCO_OP_UADD_CARRY)
               continue;
            test_check(!pco_ref_is_null(instr->dest[0]) &&
                          !pco_ref_is_null(instr->dest[1]),
                       "no-DCE uadd_carry keeps both dests non-null");
            test_check(!pco_refs_are_equal(instr->dest[0], instr->dest[1], true),
                       "RA assigns distinct registers to dead dest[0] and live dest[1]");
            saw_uadd = true;
         }
      }
      test_check(saw_uadd, "saw uadd_carry after RA");

      pco_encode_ir(ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
                 "multi_dest RA no-alias encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(shader->nir);
   }

   /* 2. End-to-end NIR uadd_with_carry_out / usub_with_borrow_out with unused sum/diff:
    *    DCE drops unused dest[0] to null and binary encode succeeds cleanly.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "volcanic_uadd_carry_dead_sum");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, lid, 2);
      nir_def *addr_a = nir_uadd64_32(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0), off);
      nir_def *addr_b = nir_uadd64_32(&b, nir_imm_int(&b, 0x30000), nir_imm_int(&b, 0), off);
      nir_def *x = nir_load_global_2x32(&b, 1, 32, addr_a, .align_mul = 4);
      nir_def *y = nir_load_global_2x32(&b, 1, 32, addr_b, .align_mul = 4);

      nir_def *carry = nir_channel(&b, nir_uadd_with_carry_out(&b, x, y), 1);
      nir_def *borrow = nir_channel(&b, nir_usub_with_borrow_out(&b, x, y), 1);
      nir_store_global_2x32(&b, nir_iadd(&b, carry, borrow), addr_a,
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "uadd_carry_dead_sum trans_nir");
      pco_process_ir(ctx, sh);

      unsigned carry_ops = 0U;
      pco_foreach_func_in_shader (func, sh) {
         pco_foreach_instr_in_func (instr, func) {
            if (instr->op != PCO_OP_UADD_CARRY)
               continue;
            test_check(pco_ref_is_null(instr->dest[0]) &&
                          !pco_ref_is_null(instr->dest[1]),
                       "DCE nulls unused uadd_carry dest[0] while keeping carry");
            carry_ops++;
         }
      }
      test_check(carry_ops == 2U, "saw both uadd_carry and usub_borrow ops");

      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "uadd_carry_dead_sum encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(sh),
                                      pco_shader_binary_size(sh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_compute_ubo_budget(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "ubo_budget");
   nir_def *x = nir_load_local_invocation_index(&b);
   x = nir_iadd_imm(&b, x, 1); /* Hardware constant. */
   nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 1020),
                .align_mul = 4, .range = 4);
   assert(pco_volcanic_alu_const_reserve(b.shader) == 0);
   x = nir_iadd_imm(&b, x, 12345);
   x = nir_imul_imm(&b, x, 12345);
   assert(pco_volcanic_alu_const_reserve(b.shader) == 1);
   for (unsigned i = 0; i < PCO_VOLCANIC_MAX_CONST_POOL; i++)
      x = nir_iadd_imm(&b, x, 20000 + i);
   assert(pco_volcanic_alu_const_reserve(b.shader) ==
          PCO_VOLCANIC_MAX_CONST_POOL - PCO_VOLCANIC_CONST_POOL_HEADROOM);
   ralloc_free(b.shader);

   const pco_ubo_sh_span spans[] = {
      { .ubo_dword_offset = 8, .dword_count = 4 },
      { .ubo_dword_offset = 4, .dword_count = 4 },
      { .binding = 1, .ubo_dword_offset = 4, .dword_count = 4 },
      { .set = 1, .ubo_dword_offset = 4, .dword_count = 4 },
      { .ubo_dword_offset = 6, .dword_count = 4 },
   };
   unsigned budget = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(spans); i++)
      budget += pvr_volcanic_ubo_span_bursts(spans, i, &spans[i]);
   assert(budget == 9);

   /* Two overlapping spans may both need a zero-filled tail. */
   for (unsigned size = 0; size <= 48; size++) {
      unsigned bursts = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(spans); i++) {
         unsigned valid = pvr_volcanic_ubo_dma_dwords(&spans[i], 0x1000, size);
         bursts += (valid > 0) + (valid < spans[i].dword_count);
      }
      assert(bursts <= budget);
   }
}

void test_volcanic_robust_ubo(pco_ctx *ctx);

int main(void)
{
   struct pvr_device_info rogue_info = { 0 };
   struct pvr_device_info volcanic_info = { 0 };
   struct pvr_device_runtime_info runtime_info = {
      .cdm_max_local_mem_size_regs = 4096U,
   };

   test_check(pvr_device_info_init(&rogue_info, PVR_BVNC_PACK(36, 53, 104, 796)) == 0,
              "pvr_device_info_init(rogue) == 0");
   test_check(pvr_device_info_init(&volcanic_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0,
              "pvr_device_info_init(volcanic) == 0");

   test_target_metadata(&rogue_info, &volcanic_info, &runtime_info);
   test_volcanic_isa_roundtrip_vectors();

   pco_ctx *rogue_ctx = pco_ctx_create(&rogue_info, &runtime_info, NULL);
   pco_ctx *volcanic_ctx = pco_ctx_create(&volcanic_info, &runtime_info, NULL);
   test_check(rogue_ctx != NULL && volcanic_ctx != NULL,
              "pco_ctx_create rogue and volcanic");
   pco_ctx_setup_usclib(rogue_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));
   pco_ctx_setup_usclib(volcanic_ctx,
                        pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   test_compute_ubo_budget(volcanic_ctx);
   test_volcanic_robust_ubo(volcanic_ctx);
   test_volcanic_signed_dot8(volcanic_ctx);
   test_volcanic_128wide_ballot(volcanic_ctx);
   test_volcanic_128wide_shuffle_rotate(volcanic_ctx);
   test_volcanic_128wide_vote_and_reductions(volcanic_ctx);
   test_forward_lane_loads(volcanic_ctx);
   test_shared_reductions(volcanic_ctx);
   test_volcanic_int64_shifts(volcanic_ctx);
   test_indexed_push_constants(volcanic_ctx);
   for (unsigned chans = 1; chans <= 4; ++chans)
      test_indexed_inline_ubo(volcanic_ctx, chans);
   test_fsqrt(volcanic_ctx, rogue_ctx);
   test_volcanic_barriers(volcanic_ctx, rogue_ctx);
   for (unsigned vis_avail = 0; vis_avail < 2; ++vis_avail) {
      test_memory_model_access(volcanic_ctx, 64, vis_avail);
      test_memory_model_access(volcanic_ctx, 512, vis_avail);
      test_memory_model_access(rogue_ctx, 128, vis_avail);
   }
   test_volcanic_shared_io_to_global(volcanic_ctx, rogue_ctx);
   test_volcanic_shared_lane_loop(volcanic_ctx);
   test_volcanic_halfword_ssbo_burst(volcanic_ctx);
   test_volcanic_reuse_consts(volcanic_ctx, 1, 0x3f000000, true);
   test_volcanic_reuse_consts(volcanic_ctx, 7, 0x3f000000, true);
   test_volcanic_reuse_consts(volcanic_ctx, 8, 0x3f000000, false);
   test_volcanic_reuse_consts(volcanic_ctx, 1, 0x3f800000, false);
   test_volcanic_select_group(volcanic_ctx, false, false);
   test_volcanic_select_group(volcanic_ctx, true, false);
   test_volcanic_select_group(volcanic_ctx, false, true);
   test_volcanic_dma_offset_lifetime(volcanic_ctx, (unsigned[]){ 2, 4, 2 }, 3);
   test_volcanic_dma_offset_lifetime(volcanic_ctx, (unsigned[]){ 2, 4, 4, 4 }, 4);
   test_volcanic_dma_offset_lifetime(volcanic_ctx, (unsigned[]){ 1, 2, 8, 1, 2, 8 }, 6);
   test_volcanic_fmad_rows(volcanic_ctx, false);
   test_volcanic_fmad_rows(volcanic_ctx, true);
   test_volcanic_address_iv_schedule();
   test_floor_sources(volcanic_ctx);
   test_vertex_dma_address(volcanic_ctx);
   test_imadd64_dma_address(volcanic_ctx, false, 0);
   test_imadd64_dma_address(volcanic_ctx, true, 0);
   test_imadd64_dma_address(volcanic_ctx, true, UINT16_MAX);
   test_imadd64_dma_address(volcanic_ctx, true, UINT16_MAX + 1u);
   test_volcanic_pre_dma_wait(volcanic_ctx, false);
   test_volcanic_pre_dma_wait(volcanic_ctx, true);
   test_volcanic_dot_tree(volcanic_ctx, 2, false);
   test_volcanic_dot_tree(volcanic_ctx, 4, false);
   test_volcanic_dot_tree(volcanic_ctx, 2, true);
   test_volcanic_dual_batch(volcanic_ctx);
   test_volcanic_packed_stream(volcanic_ctx, false);
   test_volcanic_packed_stream(volcanic_ctx, true);
   test_volcanic_address_iv(volcanic_ctx, 10, 34);
   test_volcanic_address_iv(volcanic_ctx, 10, 32);
   test_volcanic_address_iv(volcanic_ctx, 3, 34);
   test_volcanic_wgid_conversion(volcanic_ctx);
   test_volcanic_wgid_and_shared_burst(volcanic_ctx, false);
   test_volcanic_wgid_and_shared_burst(volcanic_ctx, true);
   test_volcanic_half_to_float(volcanic_ctx);
   test_volcanic_flat_local(volcanic_ctx);
   test_volcanic_descriptor_atomics(volcanic_ctx);
   test_volcanic_atomic_wait(volcanic_ctx);
   test_volcanic_smp_coordinate_lifetime(volcanic_ctx);
   test_volcanic_cs_common_store_shmem(volcanic_ctx);
   test_volcanic_single_fence_tail(volcanic_ctx);
   test_volcanic_gfx_wait_and_f16_tail(volcanic_ctx);
   test_volcanic_unpack_access(volcanic_ctx);
   test_volcanic_wait_scoreboard(volcanic_ctx);
   compile_and_check_minimal_shaders(rogue_ctx, true);
   compile_and_check_minimal_shaders(volcanic_ctx, true);
   test_volcanic_compute_binary_e2e(volcanic_ctx);
   test_volcanic_descriptor_indexing(volcanic_ctx);
   test_volcanic_graphics_floor(volcanic_ctx, MESA_SHADER_VERTEX);
   test_volcanic_graphics_floor(volcanic_ctx, MESA_SHADER_FRAGMENT);
   test_volcanic_graphics_constant_moves(volcanic_ctx, MESA_SHADER_VERTEX);
   test_volcanic_graphics_constant_moves(volcanic_ctx, MESA_SHADER_FRAGMENT);
   test_volcanic_shader_constants(volcanic_ctx);
   test_volcanic_view_index(volcanic_ctx);
   test_volcanic_half_blend(volcanic_ctx);
   test_volcanic_3d_blend_and_bit_fixes(volcanic_ctx);
   test_volcanic_quad_derivatives(volcanic_ctx);
   test_volcanic_sample_positions(volcanic_ctx);
   test_volcanic_msaa_no_isp_feedback(volcanic_ctx);
   test_volcanic_fragment_global_writes(volcanic_ctx);
   test_volcanic_color_only_discard(volcanic_ctx);
   test_volcanic_gpl_alpha(volcanic_ctx);
   test_volcanic_int_minmax_and_tiled_bounds(volcanic_ctx);
   test_volcanic_csf4_global_shmem_slot_sr(volcanic_ctx, &runtime_info);
   test_volcanic_register_spill(volcanic_ctx);
   test_volcanic_register_spill_multi_src_and_vec(volcanic_ctx);
   {
      struct pvr_device_info csf4_info = { 0 };
      test_check(pvr_device_info_init(&csf4_info, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0,
                 "pvr_device_info_init(csf4) == 0");
      pco_ctx *csf4_ctx = pco_ctx_create(&csf4_info, &runtime_info, NULL);
      test_volcanic_barrier_temps(volcanic_ctx, csf4_ctx);
      ralloc_free(csf4_ctx);
   }
   test_volcanic_register_spill_vec4_comp_phi_and_graceful_fail(volcanic_ctx);
   test_volcanic_isp_feedback_and_large_shareds(volcanic_ctx);
   test_volcanic_fragment_ubo_loop(volcanic_ctx);
   test_volcanic_graphics_codegen_perf(volcanic_ctx);
   test_volcanic_async_smp_pipelining(volcanic_ctx);
   test_volcanic_async_uvsw_write_wait(volcanic_ctx);
   test_volcanic_pbr_smp_schedule(volcanic_ctx);
   test_volcanic_dxvk_zink_shaders(volcanic_ctx);
   test_volcanic_tail_fence_block_boundary(volcanic_ctx);
   test_volcanic_psb_wr_validator(volcanic_ctx);
   test_volcanic_array_tao_elision(volcanic_ctx);
   test_volcanic_cube_gradients(volcanic_ctx);
   test_volcanic_dxvk_smp_alphatst_cov(volcanic_ctx);
   test_volcanic_wide_subgroups(volcanic_ctx);
   test_volcanic_wave3c_subgroup_and_add64(volcanic_ctx);

   /* Intra-block vreg dead-gap liveness: 128 loop-carried accumulators updated
    * through 128 simultaneously live SSA intermediates must reuse vacated vreg
    * physical registers instead of spilling (> 240 temps without dead gaps).
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_vreg_dead_gap");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *base = nir_vec2(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0));
      nir_def *scale_addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                          nir_channel(&b, base, 1),
                                          nir_ishl_imm(&b, lid, 2));
      nir_def *scale = nir_load_global_2x32(&b, 1, 32, scale_addr, .align_mul = 4);
      nir_def *limit = nir_load_global_2x32(
         &b, 1, 32,
         nir_uadd64_32(&b, nir_channel(&b, base, 0), nir_channel(&b, base, 1),
                       nir_imm_int(&b, 0x400)),
         .align_mul = 4);

      enum { N_ACC = 128 };
      nir_variable *acc[N_ACC];
      for (unsigned i = 0; i < N_ACC; i++) {
         acc[i] = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
         nir_store_var(&b, acc[i], nir_imm_float(&b, (float)i * 0.25f), 1);
      }
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      nir_def *cur = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, cur, limit));

      nir_def *step_addr = nir_uadd64_32(&b, nir_channel(&b, base, 0),
                                         nir_channel(&b, base, 1),
                                         nir_ishl_imm(&b, nir_iadd(&b, lid, cur), 2));
      nir_def *x = nir_load_global_2x32(&b, 1, 32, step_addr, .align_mul = 4);
      nir_def *next[N_ACC];
      for (unsigned i = 0; i < N_ACC; i++)
         next[i] = nir_ffma(&b, x, scale, nir_load_var(&b, acc[i]));
      /* Second wave keeps all 128 next[i] live simultaneously before writing back. */
      for (unsigned i = 0; i < N_ACC; i++)
         nir_store_var(&b, acc[i], nir_ffma(&b, next[i], scale, x), 1);

      nir_store_var(&b, iv, nir_iadd_imm(&b, cur, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_def *total = nir_imm_float(&b, 0.0f);
      for (unsigned i = 0; i < N_ACC; i++)
         total = nir_fadd(&b, total, nir_load_var(&b, acc[i]));
      nir_store_global_2x32(&b, total, scale_addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "vreg_dead_gap trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "vreg_dead_gap encode OK");
      const pco_common_data *compiled = &pco_shader_data(sh)->common;
      test_check(compiled->spilled_temps == 0U && compiled->temps <= 180U,
                 "vreg_dead_gap reuses vacated vreg temps without spilling");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* CSF4 global atomics also require coherent bypass. */
   {
      struct pvr_device_info csf4_info = volcanic_info;
      csf4_info.features.has_cdm_control_stream_format = true;
      csf4_info.features.cdm_control_stream_format = 4U;
      pco_ctx *csf4_ctx = pco_ctx_create(&csf4_info, &runtime_info, NULL);
      test_check(csf4_ctx != NULL, "pco_ctx_create csf4");
      test_volcanic_atomic_wait(csf4_ctx);
      test_volcanic_cube_gradients(csf4_ctx);
      test_volcanic_dxvk_smp_alphatst_cov(csf4_ctx);

      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(csf4_ctx),
                                                     "volcanic_atom32_bypass");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x30000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 2));
      nir_def *prev = nir_global_atomic_2x32(&b, 32, addr, nir_imm_int(&b, 1),
                                             .atomic_op = nir_atomic_op_iadd);
      nir_store_global_2x32(&b, prev, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(csf4_ctx, b.shader, &data);
      pco_lower_nir(csf4_ctx, b.shader, &data);
      pco_postprocess_nir(csf4_ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;

      pco_shader *sh = pco_trans_nir(csf4_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "atom32_bypass trans_nir");
      pco_process_ir(csf4_ctx, sh);
      pco_encode_ir(csf4_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "atom32_bypass encode OK");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool saw_atom32_bypass = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "atom32_bypass packet length");
         struct pco_volcanic_dma dma;
         if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
             dma.op == PCO_VOLCANIC_DMA_ATOM32) {
            test_check(dma.cache_bypass && dma.cache_coherent,
                       "CSF4 DMA_ATOM32 sets cache_bypass and cache_coherent");
            saw_atom32_bypass = true;
         }
      }
      test_check(saw_atom32_bypass, "atom32_bypass emitted DMA_ATOM32");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
      ralloc_free(csf4_ctx);
   }

   /* Packet 54 §2.3: ISA_PSB_RD r0 <- pout0 must encode 0x802000ac. */
   {
      uint32_t w[4] = { 0 };
      const unsigned len = pco_volcanic_encode_psb_rd(
         &(struct pco_volcanic_psb_rd){
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .pout = 0U,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
         },
         w);
      test_check(len == 1U && w[0] == 0x802000acU, "psb_rd r0 <- pout0");
   }

   /* Rank 3 BDA compiler tests: 8/16/64-bit, unaligned, PtrDiff, CMPXCHG/SUB,
    * and fragment coherent global IO.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_bda_bit_sizes_ptrdiff");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *off = nir_ishl_imm(&b, lid, 4);
      nir_def *addr0 = nir_uadd64_32(&b, nir_imm_int(&b, 0x40000), nir_imm_int(&b, 0), off);
      nir_def *addr1 = nir_uadd64_32(&b, nir_imm_int(&b, 0x40000), nir_imm_int(&b, 0),
                                     nir_iadd_imm(&b, off, 1));

      /* 64-bit PtrDiff regression guard (must return 1x64, not uvec2). */
      nir_def *diff = nir_build_addr_isub(&b, addr1, addr0,
                                          nir_address_format_2x32bit_global);
      test_check(diff->num_components == 1 && diff->bit_size == 64,
                 "PtrDiff 2x32bit_global returns scalar 64-bit");
      nir_store_global_2x32(&b, diff, addr0, .write_mask = 1, .align_mul = 8);

      /* Unaligned 8-bit load and store must lower cleanly via RMW atomics. */
      nir_def *byte_val = nir_load_global_2x32(&b, 1, 8, addr1, .align_mul = 1);
      nir_store_global_2x32(&b, byte_val, addr1, .write_mask = 1, .align_mul = 1);

      /* >4-component 32-bit and sparse write_mask store. */
      nir_def *vec8 = nir_load_global_2x32(&b, 8, 32, addr0, .align_mul = 8);
      nir_def *first4 = nir_channels(&b, vec8, 0xf);
      nir_store_global_2x32(&b, first4, addr0, .write_mask = 0x5, .align_mul = 8);

      /* Native 32-bit global atomic SUB + CMPXCHG. */
      nir_def *sub_old = nir_global_atomic_2x32(&b, 32, addr0, nir_imm_int(&b, 3),
                                                .atomic_op = nir_atomic_op_isub);
      nir_def *cas_old = nir_global_atomic_swap_2x32(&b, 32, addr0, sub_old,
                                                     nir_imm_int(&b, 9),
                                                     .atomic_op = nir_atomic_op_cmpxchg);
      nir_store_global_2x32(&b, cas_old, addr0, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_shader *sh = compile_compute_end_to_end(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL && pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "bda compute shader encode OK");
      test_check(!data.common.uses.usclib, "native CMPXCHG avoids usclib");

      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_sub = false, saw_cmpxchg = false, saw_and = false, saw_or = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "bda packet length");
         struct pco_volcanic_dma dma;
         if (pco_volcanic_decode_dma(words + i, len, &dma, NULL) &&
             dma.op == PCO_VOLCANIC_DMA_ATOM32) {
            test_check(dma.cache_bypass && dma.cache_coherent,
                       "CSF5 global DMA_ATOM32 requires coherent bypass");
            if (dma.atomop == PCO_VOLCANIC_ATOM_SUB) {
               test_check(dma.burst_bytes.index == 4U, "SUB burst_bytes=4");
               saw_sub = true;
            } else if (dma.atomop == PCO_VOLCANIC_ATOM_CMPXCHG) {
               test_check(dma.burst_bytes.index == 8U, "CMPXCHG burst_bytes=8");
               saw_cmpxchg = true;
            } else if (dma.atomop == PCO_VOLCANIC_ATOM_AND) {
               saw_and = true;
            } else if (dma.atomop == PCO_VOLCANIC_ATOM_OR) {
               saw_or = true;
            }
         }
      }
      test_check(saw_sub && saw_cmpxchg && saw_and && saw_or,
                 "bda compute emitted ATOM32 SUB, CMPXCHG, AND, and OR");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* Unbound or missing-var VS vertex attributes must not dereference NULL
    * in pco_nir_pvi / lower_pvi:
    *   - PIPE_FORMAT_NONE drops unused shader-in var and lowers load_input to (0,0,0,1).
    *   - Bound format with already-removed shader-in var creates canonical slot var and encodes.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "pvi_unbound_and_missing_var");
      b.shader->info.internal = false;

      nir_variable *in_pos =
         nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in_pos");
      in_pos->data.location = VERT_ATTRIB_GENERIC0;
      nir_variable *in_unbound =
         nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "in_unbound");
      in_unbound->data.location = VERT_ATTRIB_GENERIC1;
      nir_variable *out_pos =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;

      nir_def *pos = nir_load_var(&b, in_pos);
      nir_def *unbound = nir_load_var(&b, in_unbound);
      nir_store_var(&b, out_pos, nir_fadd(&b, pos, unbound), 0xf);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      data.vs.attrib_formats[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      /* Intentionally leave VERT_ATTRIB_GENERIC1 as PIPE_FORMAT_NONE. */
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      test_check(nir_find_variable_with_location(b.shader, nir_var_shader_in,
                                                 VERT_ATTRIB_GENERIC1) == NULL,
                 "pco_nir_pvi drops unbound shader_in var");
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.vs.attribs[VERT_ATTRIB_GENERIC0] = (pco_range){ .start = 0U, .count = 4U };
      data.common.vtxins = 4U;
      data.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
      data.vs.varyings[VARYING_SLOT_PSIZ] = (pco_range){ .start = 4U, .count = 1U };
      data.vs.vtxouts = 5U;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "pvi_unbound trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "pvi_unbound encode OK");

      /* Case B: bound format when nir_var_shader_in var was already removed. */
      nir_builder b2 = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "pvi_missing_var");
      b2.shader->info.internal = false;
      nir_variable *out_pos2 =
         nir_variable_create(b2.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      out_pos2->data.location = VARYING_SLOT_POS;
      nir_def *loaded = nir_load_input(&b2, 4, 32, nir_imm_int(&b2, 0),
                                       .dest_type = nir_type_float32,
                                       .io_semantics = {
                                          .location = VERT_ATTRIB_GENERIC2,
                                          .num_slots = 1,
                                       });
      nir_store_output(&b2, loaded, nir_imm_int(&b2, 0),
                       .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = {
                          .location = VARYING_SLOT_POS,
                          .num_slots = 1,
                       });

      pco_data data2 = { 0 };
      data2.vs.attrib_formats[VERT_ATTRIB_GENERIC2] = PIPE_FORMAT_R32G32B32A32_FLOAT;
      test_check(pco_lower_vertex_inputs(b2.shader, &data2),
                 "pco_lower_vertex_inputs lowers load_input without var");
      test_check(nir_find_variable_with_location(b2.shader, nir_var_shader_in,
                                                 VERT_ATTRIB_GENERIC2) != NULL,
                 "pco_nir_pvi recreates canonical slot var");

      ralloc_free(b2.shader);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* Fragment shader coherent BDA load/store must set bypass + coherent + IDF. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_fs_bda_coherent");
      fb.shader->info.internal = false;

      nir_def *addr = nir_vec2(&fb, nir_imm_int(&fb, 0x50000), nir_imm_int(&fb, 0));
      nir_def *val = nir_load_global_2x32(&fb, 1, 32, addr,
                                          .access = ACCESS_COHERENT,
                                          .align_mul = 4);
      nir_store_global_2x32(&fb, nir_iadd_imm(&fb, val, 1), addr,
                            .write_mask = 1,
                            .access = ACCESS_COHERENT,
                            .align_mul = 4);

      nir_variable *out_c = nir_variable_create(fb.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fb, out_c, nir_imm_vec4(&fb, 0.0f, 1.0f, 0.0f, 1.0f), 0xf);

      pco_data fdata = { 0 };
      fdata.fs.z_replicate = ~0u;
      fdata.fs.rasterization_samples = 1U;
      fdata.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      fdata.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      fdata.common.shareds = 1U;
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      fdata.fs.blend_opts.scalar_blend_const = true;
      fdata.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.blend_opts.rt[0].rgb = replace;
      fdata.fs.blend_opts.rt[0].alpha = replace;
      fdata.fs.blend_opts.rt[0].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, fb.shader, &fdata);
      pco_lower_nir(volcanic_ctx, fb.shader, &fdata);
      pco_postprocess_nir(volcanic_ctx, fb.shader, &fdata);
      pco_shader *fsh = pco_trans_nir(volcanic_ctx, fb.shader, &fdata, mem_ctx);
      test_check(fsh != NULL, "fs bda trans_nir");
      pco_process_ir(volcanic_ctx, fsh);
      pco_encode_ir(volcanic_ctx, fsh);
      test_check(pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK,
                 "fs bda encode OK");

      const uint32_t *words = pco_shader_binary_data(fsh);
      const unsigned count = pco_shader_binary_size(fsh) / sizeof(*words);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_ld = false, saw_st = false, saw_idf = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "fs bda packet length");
         struct pco_volcanic_dma dma;
         if (pco_volcanic_decode_dma(words + i, len, &dma, NULL)) {
            if (dma.op == PCO_VOLCANIC_DMA_LD) {
               test_check(dma.cache_bypass && dma.cache_coherent,
                          "FS coherent LD sets bypass and coherent");
               saw_ld = true;
            } else if (dma.op == PCO_VOLCANIC_DMA_ST) {
               test_check(dma.cache_bypass && dma.cache_coherent,
                          "FS coherent ST sets bypass and coherent");
               saw_st = true;
            } else if (dma.op == PCO_VOLCANIC_DMA_IDF) {
               saw_idf = true;
            }
         }
      }
      test_check(saw_ld && saw_st && saw_idf, "fs bda emitted LD, ST, and IDF");
      ralloc_free(fb.shader);
      ralloc_free(mem_ctx);
   }
   test_volcanic_pck_prog_and_smp_wrt(volcanic_ctx);

   /* Rank 4: Compute-lowered tessellation compiler readiness:
    *  1. pco_tess_count() lowers and encodes to Volcanic compute ISA.
    *  2. tess_tri_gen / tess_quad_gen / tess_iso_gen SPIR-V kernels lower and
    *     encode cleanly to Volcanic compute ISA with zero scratch/constant leaks.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_tess_count_test");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *outer = nir_vec4(&b, nir_imm_float(&b, 4.0f), nir_imm_float(&b, 5.0f),
                                nir_imm_float(&b, 6.0f), nir_imm_float(&b, 7.0f));
      nir_def *inner = nir_vec2(&b, nir_imm_float(&b, 3.5f), nir_imm_float(&b, 4.5f));
      nir_def *counts = pco_tess_count(&b, outer, inner,
                                       nir_iand_imm(&b, lid, 1),
                                       nir_iand_imm(&b, lid, 2),
                                       nir_imm_int(&b, 0));
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x10000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 3));
      nir_store_global_2x32(&b, counts, addr, .write_mask = 0x3, .align_mul = 8);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;

      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "tess_count trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "tess_count encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(sh),
                                      pco_shader_binary_size(sh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* Wave 3C: loop-carried 16-bit accumulators through conditional bcsel must
    * not leave u2u32(u2u16(x)) roundtrips where upper-16 bits are provably 0.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_u16_roundtrip");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 2));
      nir_def *limit = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);

      nir_variable *acc = nir_local_variable_create(b.impl, glsl_float16_t_type(), "acc");
      nir_store_var(&b, acc, nir_imm_float16(&b, 0.0f), 1);
      nir_variable *iv = nir_local_variable_create(b.impl, glsl_uint_type(), "iv");
      nir_store_var(&b, iv, nir_imm_int(&b, 0), 1);

      nir_push_loop(&b);
      nir_def *cur = nir_load_var(&b, iv);
      nir_break_if(&b, nir_uge(&b, cur, limit));

      nir_def *step_addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x30000), nir_imm_int(&b, 0),
                                         nir_ishl_imm(&b, nir_iadd(&b, lid, cur), 2));
      nir_def *x = nir_load_global_2x32(&b, 1, 32, step_addr, .align_mul = 4);
      nir_def *xh = nir_f2f16(&b, x);
      nir_def *cond = nir_fgt_imm(&b, x, 0.0f);
      nir_def *cur_acc = nir_load_var(&b, acc);
      nir_store_var(&b, acc, nir_bcsel(&b, cond, nir_fadd(&b, cur_acc, xh), cur_acc), 1);

      nir_store_var(&b, iv, nir_iadd_imm(&b, cur, 1), 1);
      nir_pop_loop(&b, NULL);

      nir_store_global_2x32(&b, nir_f2f32(&b, nir_load_var(&b, acc)), addr,
                            .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      unsigned roundtrips = 0U;
      nir_foreach_function_impl (impl, b.shader) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_alu)
                  continue;
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->op == nir_op_u2u32 && alu->src[0].src.ssa->bit_size == 16 &&
                   nir_def_instr(alu->src[0].src.ssa)->type == nir_instr_type_alu &&
                   nir_instr_as_alu(nir_def_instr(alu->src[0].src.ssa))->op == nir_op_u2u16)
                  roundtrips++;
            }
         }
      }
      test_check(roundtrips == 0U,
                 "loop-carried 16-bit bcsel eliminates u2u32(u2u16) roundtrips");

      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "wave3c u16_roundtrip trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_data(sh)->common.spilled_temps == 0U,
                 "wave3c u16_roundtrip encode OK with zero spills");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

#ifdef HAVE_PVR_VK_TESS_GEN_SPV
   {
      static const char *const eps[3] = {
         "tess_tri_gen",
         "tess_quad_gen",
         "tess_iso_gen",
      };
      const struct spirv_to_nir_options spv_opts = {
         .environment = NIR_SPIRV_OPENCL,
         .create_library = true,
         .shared_addr_format = nir_address_format_62bit_generic,
         .global_addr_format = nir_address_format_62bit_generic,
         .temp_addr_format = nir_address_format_62bit_generic,
         .constant_addr_format = nir_address_format_64bit_global,
      };
      const nir_lower_compute_system_values_options cs_opts = {
         .global_id_is_32bit = true,
      };
      uint32_t *aligned_spv = malloc(sizeof(pvr_volcanic_tess_gen_spv));
      memcpy(aligned_spv, pvr_volcanic_tess_gen_spv, sizeof(pvr_volcanic_tess_gen_spv));
      for (unsigned e = 0; e < 3U; ++e) {
         void *mem_ctx = ralloc_context(NULL);
         nir_shader *nir = spirv_to_nir(aligned_spv,
                                        sizeof(pvr_volcanic_tess_gen_spv) / sizeof(uint32_t),
                                        NULL, MESA_SHADER_KERNEL, eps[e],
                                        &spv_opts, pco_ctx_nir_options(volcanic_ctx));
         test_check(nir != NULL, "tess_gen spirv_to_nir");
         nir->info.stage = MESA_SHADER_COMPUTE;
         nir->info.internal = false;
         nir->info.workgroup_size_variable = false;
         nir->info.workgroup_size[0] = 64U;
         nir->info.workgroup_size[1] = 1U;
         nir->info.workgroup_size[2] = 1U;

         bool found_ep = false;
         nir_foreach_function (fn, nir) {
            fn->is_entrypoint = !fn->is_exported && fn->name &&
                                strcmp(fn->name, eps[e]) == 0;
            if (fn->is_entrypoint)
               found_ep = true;
         }
         test_check(found_ep, "tess_gen found entrypoint");

         NIR_PASS(_, nir, nir_lower_system_values);
         NIR_PASS(_, nir, nir_lower_calls_to_builtins);
         NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
         NIR_PASS(_, nir, nir_lower_returns);
         NIR_PASS(_, nir, nir_inline_functions);
         nir_remove_non_entrypoints(nir);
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
                  nir_var_function_temp | nir_var_shader_temp, 64);
         NIR_PASS(_, nir, nir_lower_vars_to_ssa);
         NIR_PASS(_, nir, nir_remove_dead_derefs);
         NIR_PASS(_, nir, nir_remove_dead_variables,
                  nir_var_function_temp | nir_var_shader_temp, NULL);
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
                  nir_var_shader_temp | nir_var_function_temp,
                  glsl_get_cl_type_size_align);
         NIR_PASS(_, nir, nir_lower_explicit_io,
                  nir_var_shader_temp | nir_var_function_temp | nir_var_mem_global,
                  nir_address_format_62bit_generic);
         NIR_PASS(_, nir, nir_opt_constant_folding);

         pco_data data = { 0 };
         pco_preprocess_nir(volcanic_ctx, nir, &data);
         pco_lower_nir(volcanic_ctx, nir, &data);
         pco_postprocess_nir(volcanic_ctx, nir, &data);
         pco_data lowered = data;
         init_compute_pco_data(&data, nir);
         data.volcanic = lowered.volcanic;
         if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
            data.common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] =
               (pco_range){ .start = 0, .count = 3 };
            data.common.coeffs = 3;
         }
         if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
            data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
               (pco_range){ .start = 0, .count = 1 };
            data.common.vtxins = 1;
         }
         data.common.preamble = (pco_range){
            .start = 0U,
            .count = MAX2(data.common.shareds, 10U),
         };
         data.common.shareds = MAX2(data.common.shareds, 10U);
         /* Check NIR directly: init_compute_pco_data resets common.scratch. */
         test_check(nir->scratch_size == 0, "tess_gen uses no per-instance scratch");

         pco_shader *sh = pco_trans_nir(volcanic_ctx, nir, &data, mem_ctx);
         test_check(sh != NULL, "tess_gen trans_nir");
         pco_process_ir(volcanic_ctx, sh);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "tess_gen encode OK");
         test_check(!pco_shader_data(sh)->common.spilled_temps,
                    "tess_gen uses no per-instance spills");
         unsigned dw = pco_shader_binary_size(sh) / sizeof(uint32_t);
         validate_volcanic_binary_stream(pco_shader_binary_data(sh), dw,
                                         NULL, NULL, NULL, NULL, NULL);
         ralloc_free(nir);
         ralloc_free(mem_ctx);
      }
      free(aligned_spv);
   }
#endif
   /* Verify PCO_SR_RENDER_TGT_ID lowers to Volcanic sr37 cleanly. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_layer_id_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_int_type(), "out_layer");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&b, out_c, nir_load_layer_id(&b), 0x1);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R32_SINT;
      data.fs.uses.olchk_skip = true;
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "layer_id_fs trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(shader) > 0U,
                 "layer_id_fs encode OK");
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      bool saw_rta_sr = false;
      for (unsigned i = 0, len; i < count; i += len) {
         len = pco_volcanic_packet_len(words + i, count - i);
         test_check(len && i + len <= count, "layer_id_fs valid packet len");
         struct pco_volcanic_int iv;
         if (pco_volcanic_decode_int(words + i, len, &iv, NULL) &&
             ((iv.src0.bank == PCO_VOLCANIC_BANK_SR &&
               iv.src0.index == PCO_VOLCANIC_SR_RENDER_TGT_ID) ||
              (iv.src1.bank == PCO_VOLCANIC_BANK_SR &&
               iv.src1.index == PCO_VOLCANIC_SR_RENDER_TGT_ID))) {
            saw_rta_sr = true;
         }
         struct pco_volcanic_bit bv;
         if (pco_volcanic_decode_bit(words + i, len, &bv, NULL) &&
             ((bv.src0.bank == PCO_VOLCANIC_BANK_SR &&
               bv.src0.index == PCO_VOLCANIC_SR_RENDER_TGT_ID) ||
              (bv.src1.bank == PCO_VOLCANIC_BANK_SR &&
               bv.src1.index == PCO_VOLCANIC_SR_RENDER_TGT_ID))) {
            saw_rta_sr = true;
         }
         struct pco_volcanic_mov mv;
         if (pco_volcanic_decode_mov(words + i, len, &mv, NULL) &&
             mv.src.bank == PCO_VOLCANIC_BANK_SR &&
             mv.src.index == PCO_VOLCANIC_SR_RENDER_TGT_ID) {
            saw_rta_sr = true;
         }
      }
      test_check(saw_rta_sr, "load_layer_id reads sr37 RENDER_TGT_ID");
      ralloc_free(mem_ctx);
      ralloc_free(b.shader);
   }

   /* Wave 3C: uniform scalar subgroup reduction reuses per-invocation scratch
    * without allocating a separate per_subgroup shared variable (<= 512 B).
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_wave3c_scalar_reduce");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *addr = nir_uadd64_32(&b, nir_imm_int(&b, 0x20000), nir_imm_int(&b, 0),
                                    nir_ishl_imm(&b, lid, 2));
      nir_def *val = nir_load_global_2x32(&b, 1, 32, addr, .align_mul = 4);
      nir_def *red = nir_reduce(&b, val, .reduction_op = nir_op_fadd, .cluster_size = 128);
      nir_store_global_2x32(&b, red, addr, .write_mask = 1, .align_mul = 4);

      pco_data data = { 0 };
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      test_check(b.shader->info.shared_size == 128U * sizeof(uint32_t),
                 "uniform scalar reduce omits per_subgroup shared word");

      pco_data lowered = data;
      init_compute_pco_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "wave3c scalar_reduce trans_nir");
      pco_process_ir(volcanic_ctx, sh);
      pco_encode_ir(volcanic_ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_data(sh)->common.spilled_temps == 0U,
                 "wave3c scalar_reduce encode OK with zero spills");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   test_volcanic_butterfly_shuffles(volcanic_ctx);
   test_volcanic_butterfly_leading_barrier_and_vec_alu(volcanic_ctx);
   test_volcanic_hoist_uniform_reduces(volcanic_ctx);
   test_volcanic_lane0_reduce(volcanic_ctx);
   test_volcanic_pack_half_bcsel_self_regs(volcanic_ctx);
   test_volcanic_cluster_reduction_skip_init(volcanic_ctx);
   test_volcanic_multislot_shared_base_and_addr(volcanic_ctx, &runtime_info);
   test_volcanic_pack_half_regs(volcanic_ctx);
   test_volcanic_remat_block_inputs(volcanic_ctx);
   test_volcanic_vec_spill_comp_copy(volcanic_ctx);
   test_volcanic_wide_vec_spill(volcanic_ctx);
   test_volcanic_wide_vec_small_budget(volcanic_ctx);
   test_volcanic_multi_dest_no_alias(volcanic_ctx);

   /* Verify multi-RT BGND clear encoding (including multi-dword pout>=2 PSB_WR). */
   {
      const struct pco_volcanic_bgnd_clear_rt rts[2] = {
         { .pout_offset = 0U, .word_count = 1U, .packed_words = { 0x11223344U } },
         { .pout_offset = 2U, .word_count = 2U, .packed_words = { 0x55667788U, 0x99aabbccU } },
      };
      uint32_t usc[64] = { 0 };
      const uint32_t ndw =
         pco_volcanic_build_bgnd_clear_mrt_usc(rts, ARRAY_SIZE(rts), usc, ARRAY_SIZE(usc));
      test_check(ndw > 0U && ndw <= ARRAY_SIZE(usc), "bgnd_clear_mrt_usc size");
      test_check(pco_volcanic_validate_binary(usc, ndw, NULL),
                 "bgnd_clear_mrt_usc passes binary validator");
      unsigned wr_idx = 0U;
      const unsigned exp_pout[3] = { 0U, 2U, 3U };
      for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
         len = pco_volcanic_packet_len(usc + pos, ndw - pos);
         test_check(len > 0U && pos + len <= ndw, "bgnd_clear_mrt_usc packet len");
         if (pco_volcanic_classify_w0(usc[pos]) == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr = { 0 };
            test_check(pco_volcanic_decode_psb_wr(usc + pos, len, &wr, NULL),
                       "bgnd_clear_mrt_usc decode psb_wr");
            test_check(wr_idx < ARRAY_SIZE(exp_pout) &&
                       wr.wr_mode == 1U && wr.pout == exp_pout[wr_idx] &&
                       wr.end_flag == (wr_idx + 1U == ARRAY_SIZE(exp_pout)),
                       "bgnd_clear_mrt_usc pout & end_flag");
            wr_idx++;
         }
      }
      test_check(wr_idx == ARRAY_SIZE(exp_pout), "bgnd_clear_mrt_usc write count");

      /* Duplicate zero words reuse r0 (only 1 W0-wait on emit 0) and drain D0
       * between consecutive PSB_WR instructions.
       */
      const struct pco_volcanic_bgnd_clear_rt z_rts[4] = {
         { .pout_offset = 0U, .word_count = 1U, .packed_words = { 0U } },
         { .pout_offset = 2U, .word_count = 2U, .packed_words = { 0U, 0U } },
         { .pout_offset = 4U, .word_count = 1U, .packed_words = { 0U } },
         { .pout_offset = 5U, .word_count = 1U, .packed_words = { 0U } },
      };
      uint32_t z_usc[64] = { 0 };
      const uint32_t z_ndw =
         pco_volcanic_build_bgnd_clear_mrt_usc(z_rts, ARRAY_SIZE(z_rts), z_usc, ARRAY_SIZE(z_usc));
      test_check(z_ndw > 0U && z_ndw <= 28U, "bgnd_clear_mrt_usc zero-dedup compact");
      test_check(pco_volcanic_validate_binary(z_usc, z_ndw, NULL),
                 "bgnd_clear_mrt_usc zero-dedup passes binary validator");
      unsigned nop_cnt = 0U;
      unsigned psb_cnt = 0U;
      for (unsigned pos = 0U, len = 0U; pos < z_ndw; pos += len) {
         len = pco_volcanic_packet_len(z_usc + pos, z_ndw - pos);
         if (pco_volcanic_classify_w0(z_usc[pos]) == PCO_VOLCANIC_FAM_CTRL) {
            struct pco_volcanic_ctrl c = { 0 };
            if (pco_volcanic_decode_ctrl(z_usc + pos, len, &c, NULL) &&
                c.op == PCO_VOLCANIC_CTRL_NOP)
               nop_cnt++;
         } else if (pco_volcanic_classify_w0(z_usc[pos]) == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr = { 0 };
            test_check(pco_volcanic_decode_psb_wr(z_usc + pos, len, &wr, NULL) &&
                       wr.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                       wr.src0.index == 0U &&
                       wr.fence_wait == (psb_cnt == 0U ? 1U : 0U),
                       "bgnd_clear_mrt_usc zero-dedup reuses r0");
            psb_cnt++;
         }
      }
      test_check(psb_cnt == 5U && nop_cnt == 4U,
                 "bgnd_clear_mrt_usc drains D0 between consecutive PSB_WRs");
   }

   /* Verify Volcanic txs lowers against tex_meta (IMAGE_WORD2) and encodes cleanly. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_txs_fs");
      b.shader->info.internal = false;
      nir_variable *out_c = nir_variable_create(b.shader, nir_var_shader_out,
                                                glsl_ivec_type(2), "out_sz");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_tex_instr *txs = nir_tex_instr_create(b.shader, 1);
      txs->op = nir_texop_txs;
      txs->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txs->dest_type = nir_type_int32;
      txs->texture_index = pco_pack_desc(0, 0);
      txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&txs->instr, &txs->def, 2, 32);
      nir_builder_instr_insert(&b, &txs->instr);
      nir_store_var(&b, out_c, &txs->def, 0x3);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R32G32_SINT;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R32G32_SINT;
      data.fs.blend_opts.rt[0].colormask = 0xfU;
      data.fs.uses.olchk_skip = true;
      pco_binding_data bind0 = { .is_img_smp = true, .used = true };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;
      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      test_check(data.common.uses.usclib, "volcanic_txs_fs lowers via usclib");
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 2U };
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 8U };
      data.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 8U, .stride = 8U };
      data.common.shareds = 8U;
      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "volcanic_txs_fs trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(shader) > 0U,
                 "volcanic_txs_fs encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(shader),
                                      pco_shader_binary_size(shader) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(mem_ctx);
      ralloc_free(b.shader);
   }

   /* Verify Volcanic fragment nonuniformEXT texture waterfall drains D0
    * (CTRL.NOP fence_set=1) after ISA_SMP and strictly before CNDSM/CNDEND
    * changes EMC, preventing slow TPU writebacks from being dropped.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(volcanic_ctx),
                                                     "volcanic_fs_nonuniform_smp_cndsm");
      b.shader->info.internal = false;

      const struct glsl_type *sampler_type =
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
      const struct glsl_type *arr_type = glsl_array_type(sampler_type, 4, 0);
      nir_variable *tex_var =
         nir_variable_create(b.shader, nir_var_uniform, arr_type, "c_imgs");
      tex_var->data.descriptor_set = 0;
      tex_var->data.binding = 0;

      nir_variable *out_c =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out_color");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *px = nir_f2u32(&b, nir_channel(&b, fc, 0));
      nir_def *py = nir_f2u32(&b, nir_channel(&b, fc, 1));
      nir_def *idx = nir_iand_imm(&b, nir_iadd(&b, px, nir_ishl_imm(&b, py, 1)), 3);

      nir_deref_instr *tex_deref =
         nir_build_deref_array(&b, nir_build_deref_var(&b, tex_var), idx);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_non_uniform = true;
      tex->sampler_non_uniform = true;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_vec2(&b, nir_imm_float(&b, 0.5f),
                                                 nir_imm_float(&b, 0.5f)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_var(&b, out_c, &tex->def, 0xf);

      pco_binding_data bind0 = {
         .is_img_smp = true,
         .offset = 0U,
         .stride = 64U,
         .tex_slot_offset = 0U,
         .tex_slot_stride = 4U,
      };
      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      data.fs.blend_opts.rt[0].colormask = 0xfU;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);
      test_check(data.common.desc_sets[0].dynamic_access &&
                    data.common.desc_sets[0].in_memory,
                 "volcanic fs nonuniform smp promotes descriptor set to in_memory");

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      data.common.shareds = 4U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "volcanic_fs_nonuniform_smp_cndsm trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(shader) > 0U,
                 "volcanic_fs_nonuniform_smp_cndsm encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool d0_pending = false;
      bool saw_smp_drain_before_cond = false;
      for (unsigned pos = 0U, len = 0U; pos < count; pos += len) {
         len = pco_volcanic_packet_len(words + pos, count - pos);
         test_check(len > 0U && pos + len <= count,
                    "volcanic_fs_nonuniform_smp_cndsm packet len");
         struct pco_volcanic_smp smp;
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_cond cond;
         if (pco_volcanic_decode_smp(words + pos, len, &smp, NULL)) {
            if (smp.sf == PCO_VOLCANIC_SF_1 && smp.fence_set == 0U)
               d0_pending = true;
         } else if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL)) {
            if (ctrl.op == PCO_VOLCANIC_CTRL_NOP && (ctrl.fence_set & 1U)) {
               if (d0_pending)
                  saw_smp_drain_before_cond = true;
               d0_pending = false;
            }
         } else if (pco_volcanic_decode_cond(words + pos, len, &cond, NULL)) {
            test_check(!d0_pending,
                       "ISA_COND must never run with pending D0 SMP/TAP");
         }
      }
      test_check(saw_smp_drain_before_cond,
                 "volcanic_fs_nonuniform_smp_cndsm drained D0 before ISA_COND");

      ralloc_free(mem_ctx);
      ralloc_free(b.shader);
   }

   /* A pending read of sl0 forces the first IMAD literal to skip a slot.
    * The second literal must not overwrite the still-unconsumed first one.
    */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(volcanic_ctx),
                                                       "volcanic_fs_imad_literals");
      pco_shader *shader = pco_shader_create(volcanic_ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 2;
      pco_builder b = volcanic_test_entrypoint(shader);
      const pco_ref r0 = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
      const pco_ref r1 = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);
      const uint32_t mul = 0x130f2187U, add = 0x83514325U;
      pco_mbyp(&b, r0, pco_ref_imm32(0x12345678U));
      pco_imadd32(&b, r1, r0, pco_ref_imm32(mul), pco_ref_imm32(add),
                  pco_ref_null(), .s = true);
      pco_mbyp(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), r1, .end = true);
      test_check(pco_encode_volcanic_shader(volcanic_ctx, shader),
                 "fragment IMAD literals encode");
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
      uint32_t slots[4] = { 0 };
      bool saw_mad = false;
      for (unsigned pos = 0, len; pos < count; pos += len) {
         len = pco_volcanic_packet_len(words + pos, count - pos);
         test_check(len && pos + len <= count, "IMAD literals packet length");
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_int alu;
         if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL) &&
             ctrl.op == PCO_VOLCANIC_CTRL_LIMM) {
            test_check(ctrl.dst < ARRAY_SIZE(slots), "literal slot in range");
            slots[ctrl.dst] = ctrl.imm;
         } else if (pco_volcanic_decode_int(words + pos, len, &alu, NULL) &&
                    alu.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) {
            test_check(alu.src1.bank == PCO_VOLCANIC_BANK_SLOT &&
                       alu.src2.bank == PCO_VOLCANIC_BANK_SLOT &&
                       alu.src1.index < ARRAY_SIZE(slots) &&
                       alu.src2.index < ARRAY_SIZE(slots) &&
                       slots[alu.src1.index] == add && slots[alu.src2.index] == mul,
                       "IMAD retains distinct addend and multiplier literals");
            saw_mad = true;
         }
      }
      test_check(saw_mad, "IMAD consumes both literals");
      ralloc_free(nir.shader);
   }

   /* Regression: CTRL.LIMM must preserve transitive Wait-Fence dependencies across
    * non-CTRL consumers of SLOT registers and rotate sl0..sl3 when live.
    */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(volcanic_ctx),
                                                       "volcanic_fs_ctrl_limm_slot_fence");
      pco_shader *shader = pco_shader_create(volcanic_ctx, nir.shader, nir.shader);
      util_dynarray_init(&shader->binary, shader);
      shader->data.common.temps = 6;
      pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *block = pco_block_create(func);
      block->cf_node.parent = &func->cf_node;
      list_addtail(&block->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));

      /* 5 non-SC constants so the 5th LIMM wraps around sl0..sl3 while
       * earlier SLOT readers have chained through non-CTRL ALU ops (W0 -> W1).
       */
      const uint32_t imms[5] = {
         0xbf000000U, 0x40800000U, 0x41f00000U, 0x40200000U, 0x40c00000U,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(imms); ++i) {
         pco_ref dst = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);
         pco_mbyp(&b, dst, pco_ref_imm32(imms[i]));
         pco_fadd(&b, dst, dst, pco_ref_hwreg(76, PCO_REG_CLASS_CONST));
      }
      pco_ref packed = pco_ref_hwreg(5, PCO_REG_CLASS_TEMP);
      pco_pck(&b, packed, pco_ref_hwreg_vec(0, PCO_REG_CLASS_TEMP, 4),
              .pck_fmt = PCO_PCK_FMT_U8888, .scale = true, .rpt = 4);
      pco_mbyp(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), packed, .end = true);

      test_check(pco_encode_volcanic_shader(volcanic_ctx, shader),
                 "volcanic_fs_ctrl_limm_slot_fence encode OK");
      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      uint8_t slot_pending_wf[16] = { 0 };
      uint8_t distinct_slot_mask = 0U;
      unsigned limm_count = 0U;
      bool saw_wrapped_limm_wait = false;
      for (unsigned pos = 0U, len = 0U; pos < count; pos += len) {
         len = pco_volcanic_packet_len(words + pos, count - pos);
         test_check(len > 0U && pos + len <= count,
                    "volcanic_fs_ctrl_limm_slot_fence packet len");
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_int alu_int;
         struct pco_volcanic_fop fop;
         if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL)) {
            for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s)
               slot_pending_wf[s] &= ~ctrl.fence_wait;
            if (ctrl.op == PCO_VOLCANIC_CTRL_LIMM) {
               test_check(ctrl.dst < 4U, "CTRL.LIMM uses valid DXT slot");
               test_check(slot_pending_wf[ctrl.dst] == 0U,
                          "CTRL.LIMM must not overwrite slot with unsynchronized WF");
               if (limm_count == 4U && ctrl.fence_wait != 0U)
                  saw_wrapped_limm_wait = true;
               distinct_slot_mask |= 1U << ctrl.dst;
               limm_count++;
            }
         } else if (pco_volcanic_decode_int(words + pos, len, &alu_int, NULL)) {
            uint8_t prod = alu_int.sf == PCO_VOLCANIC_SF_0 ? 1U :
                           alu_int.sf == PCO_VOLCANIC_SF_ALT ? 2U : 0U;
            for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
               if (slot_pending_wf[s] & alu_int.fence_wait)
                  slot_pending_wf[s] = (slot_pending_wf[s] & ~alu_int.fence_wait) | prod;
            }
            if (prod && alu_int.src0.bank == PCO_VOLCANIC_BANK_SLOT)
               slot_pending_wf[alu_int.src0.index] |= prod;
         } else if (pco_volcanic_decode_fop(words + pos, len, &fop, NULL)) {
            uint8_t prod = fop.sf == PCO_VOLCANIC_SF_0 ? 1U :
                           fop.sf == PCO_VOLCANIC_SF_ALT ? 2U : 0U;
            for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
               if (slot_pending_wf[s] & fop.fence_wait)
                  slot_pending_wf[s] = (slot_pending_wf[s] & ~fop.fence_wait) | prod;
            }
         }
      }
      test_check(limm_count == 5U && distinct_slot_mask == 0xfU &&
                 saw_wrapped_limm_wait,
                 "volcanic_fs_ctrl_limm_slot_fence rotates sl0..sl3 and serializes wrap");

      ralloc_free(nir.shader);
   }

   /* Verify fragment shader MRT tile-buffer spill lowers & encodes PCO_OP_ST_TILED
    * with fragment CTRL.OLCHK + DMA.ST + DMA.IDF targeting SH tile_buffers.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_nir_options(),
                                                     "volcanic_fs_mrt_tile_buffer_store");

      nir_variable *out0 =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
      out0->data.location = FRAG_RESULT_DATA0;
      nir_variable *out1 =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out1");
      out1->data.location = FRAG_RESULT_DATA1;

      nir_def *c0 = nir_imm_vec4(&b, 1.0f, 0.25f, 0.5f, 1.0f);
      nir_def *c1 = nir_imm_vec4(&b, 0.1f, 0.2f, 0.3f, 0.4f);
      nir_store_var(&b, out0, c0, 0xf);
      nir_store_var(&b, out1, c1, 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.output_formats[FRAG_RESULT_DATA1] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[0].colormask = 0xfU;
      data.fs.blend_opts.rt[1].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[1].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 2U };
      data.fs.outputs[FRAG_RESULT_DATA1] = (pco_range){ .start = 0U, .count = 2U };
      data.fs.output_tile_buffers = BITFIELD_BIT(1);
      data.fs.num_tile_buffers = 1U;
      data.fs.tile_buffers = (pco_range){ .start = 4U, .count = 2U, .stride = 2U };
      data.common.shareds = 6U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "volcanic_fs_mrt_tile_buffer_store trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(shader) > 0U,
                 "volcanic_fs_mrt_tile_buffer_store encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      bool saw_olchk = false;
      bool saw_dma_st = false;
      bool saw_dma_idf = false;
      unsigned dma_st_folded = 0U;
      for (unsigned pos = 0U, len = 0U; pos < count; pos += len) {
         len = pco_volcanic_packet_len(words + pos, count - pos);
         test_check(len > 0U && pos + len <= count,
                    "volcanic_fs_mrt_tile_buffer_store packet len");
         struct pco_volcanic_ctrl ctrl;
         struct pco_volcanic_dma dma;
         if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL)) {
            if (ctrl.op == PCO_VOLCANIC_CTRL_OLCHK)
               saw_olchk = true;
         } else if (pco_volcanic_decode_dma(words + pos, len, &dma, NULL)) {
            if (dma.op == PCO_VOLCANIC_DMA_ST && dma.cc == PCO_VOLCANIC_CC_P0) {
               saw_dma_st = true;
               test_check(!dma.cache_bypass && !dma.cache_coherent,
                          "volcanic_fs_mrt_tile_buffer_store cached write-back DMA.ST");
               if (dma.addr_base.bank == PCO_VOLCANIC_BANK_SH)
                  dma_st_folded++;
            } else if (dma.op == PCO_VOLCANIC_DMA_IDF && dma.cc == PCO_VOLCANIC_CC_P0) {
               saw_dma_idf = true;
            }
         }
      }
      test_check(saw_olchk && saw_dma_st && !saw_dma_idf && dma_st_folded == 2U,
                 "volcanic_fs_mrt_tile_buffer_store emitted cached folded DMA.ST without DMA.IDF");

      unsigned savmsk_ss = 0U;
      pco_foreach_func_in_shader (fn, shader) {
         pco_foreach_instr_in_func (ins, fn) {
            if (ins->op == PCO_OP_SAVMSK)
               savmsk_ss++;
         }
      }
      test_check(savmsk_ss == 2U,
                 "volcanic_fs_mrt_tile_buffer_store 1x MSAA skips ICM savmsk");

      ralloc_free(mem_ctx);
      ralloc_free(b.shader);
   }

   /* Verify MSAA (samples > 1) keeps dynamic VM/ICM coverage selection on tile DMA.ST. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_nir_options(),
                                                     "volcanic_fs_mrt_tile_buffer_msaa");

      nir_variable *out0 =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
      out0->data.location = FRAG_RESULT_DATA0;
      nir_variable *out1 =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out1");
      out1->data.location = FRAG_RESULT_DATA1;

      nir_store_var(&b, out0, nir_imm_vec4(&b, 1.0f, 0.25f, 0.5f, 1.0f), 0xf);
      nir_store_var(&b, out1, nir_imm_vec4(&b, 0.1f, 0.2f, 0.3f, 0.4f), 0xf);

      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 4U;
      data.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.output_formats[FRAG_RESULT_DATA1] = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[0].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[0].colormask = 0xfU;
      data.fs.blend_opts.rt[1].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      data.fs.blend_opts.rt[1].colormask = 0xfU;

      pco_preprocess_nir(volcanic_ctx, b.shader, &data);
      pco_lower_nir(volcanic_ctx, b.shader, &data);
      pco_postprocess_nir(volcanic_ctx, b.shader, &data);

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 2U };
      data.fs.outputs[FRAG_RESULT_DATA1] = (pco_range){ .start = 0U, .count = 2U };
      data.fs.output_tile_buffers = BITFIELD_BIT(1);
      data.fs.num_tile_buffers = 1U;
      data.fs.tile_buffers = (pco_range){ .start = 4U, .count = 2U, .stride = 2U };
      data.common.shareds = 6U;

      pco_shader *shader = pco_trans_nir(volcanic_ctx, b.shader, &data, mem_ctx);
      test_check(shader != NULL, "volcanic_fs_mrt_tile_buffer_msaa trans_nir");
      pco_process_ir(volcanic_ctx, shader);
      pco_encode_ir(volcanic_ctx, shader);
      test_check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(shader) > 0U,
                 "volcanic_fs_mrt_tile_buffer_msaa encode OK");

      const uint32_t *words = pco_shader_binary_data(shader);
      const unsigned count = pco_shader_binary_size(shader) / sizeof(uint32_t);
      validate_volcanic_binary_stream(words, count, NULL, NULL, NULL, NULL, NULL);

      unsigned dma_st_msaa = 0U;
      bool saw_idf_msaa = false;
      for (unsigned pos = 0U, len = 0U; pos < count; pos += len) {
         len = pco_volcanic_packet_len(words + pos, count - pos);
         struct pco_volcanic_dma dma;
         if (pco_volcanic_decode_dma(words + pos, len, &dma, NULL)) {
            if (dma.op == PCO_VOLCANIC_DMA_ST && dma.cc == PCO_VOLCANIC_CC_P0) {
               test_check(!dma.cache_bypass && !dma.cache_coherent &&
                          dma.addr_base.bank == PCO_VOLCANIC_BANK_SH,
                          "volcanic_fs_mrt_tile_buffer_msaa folded cached DMA.ST");
               dma_st_msaa++;
            } else if (dma.op == PCO_VOLCANIC_DMA_IDF && dma.cc == PCO_VOLCANIC_CC_P0) {
               saw_idf_msaa = true;
            }
         }
      }
      unsigned savmsk_msaa = 0U;
      pco_foreach_func_in_shader (fn, shader) {
         pco_foreach_instr_in_func (ins, fn) {
            if (ins->op == PCO_OP_SAVMSK)
               savmsk_msaa++;
         }
      }
      test_check(dma_st_msaa == 2U && !saw_idf_msaa && savmsk_msaa == 4U,
                 "volcanic_fs_mrt_tile_buffer_msaa keeps VM+ICM savmsk");

      ralloc_free(mem_ctx);
      ralloc_free(b.shader);
   }

   /* FS reading >= 45 varying components (cf135+ > 131U) encodes cleanly. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_fs_cf_above_131");
      fb.shader->info.internal = false;

      pco_data fdata = { 0 };
      fdata.fs.z_replicate = ~0u;
      fdata.fs.rasterization_samples = 1U;
      fdata.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      fdata.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      fdata.common.shareds = 1U;
      const nir_lower_blend_channel replace = {
         .func = PIPE_BLEND_ADD,
         .src_factor = PIPE_BLENDFACTOR_ONE,
         .dst_factor = PIPE_BLENDFACTOR_ZERO,
      };
      fdata.fs.blend_opts.scalar_blend_const = true;
      fdata.fs.blend_opts.rt[0].format = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.blend_opts.rt[0].rgb = replace;
      fdata.fs.blend_opts.rt[0].alpha = replace;
      fdata.fs.blend_opts.rt[0].colormask = 0xfU;

      nir_def *acc = nir_imm_vec4(&fb, 0.0f, 0.0f, 0.0f, 0.0f);
      unsigned cf = 0U;
      for (unsigned i = 0; i < 12U; ++i) {
         unsigned comps = i < 11U ? 4U : 1U;
         gl_varying_slot slot = VARYING_SLOT_VAR0 + i;
         nir_variable *ivar = nir_variable_create(
            fb.shader, nir_var_shader_in,
            comps == 4U ? glsl_vec4_type() : glsl_float_type(), "v");
         ivar->data.location = slot;
         ivar->data.interpolation = INTERP_MODE_SMOOTH;
         nir_def *val = nir_load_input(&fb, comps, 32, nir_imm_int(&fb, 0),
                                       .dest_type = nir_type_float32,
                                       .io_semantics = { .location = slot, .num_slots = 1 });
         if (comps == 4U)
            acc = nir_fadd(&fb, acc, val);
         else
            acc = nir_fadd(&fb, acc, nir_vec4(&fb, val, val, val, val));
         fdata.fs.varyings[slot] = (pco_range){ .start = cf, .count = comps };
         cf += comps * 3U;
      }
      fdata.common.coeffs = cf;
      nir_variable *out_c = nir_variable_create(fb.shader, nir_var_shader_out,
                                                glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fb, out_c, acc, 0xf);

      pco_preprocess_nir(volcanic_ctx, fb.shader, &fdata);
      pco_lower_nir(volcanic_ctx, fb.shader, &fdata);
      pco_postprocess_nir(volcanic_ctx, fb.shader, &fdata);
      pco_shader *fsh = pco_trans_nir(volcanic_ctx, fb.shader, &fdata, mem_ctx);
      test_check(fsh != NULL, "volcanic_fs_cf_above_131 trans_nir");
      pco_process_ir(volcanic_ctx, fsh);
      pco_encode_ir(volcanic_ctx, fsh);
      test_check(pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK,
                 "volcanic_fs_cf_above_131 encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(fsh),
                                      pco_shader_binary_size(fsh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(fb.shader);
      ralloc_free(mem_ctx);
   }

   /* wg=1024 + barrier() tight temp budget (16 temps, 6 allocable during
    * spilling) must split wide vec stores/loads and spill cleanly.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_cs_wg1024_barrier_spill");
      cb.shader->info.internal = false;
      cb.shader->info.workgroup_size[0] = 1024U;
      cb.shader->info.workgroup_size[1] = 1U;
      cb.shader->info.workgroup_size[2] = 1U;

      nir_def *lid = nir_load_local_invocation_index(&cb);
      nir_def *base = nir_vec2(&cb, nir_imm_int(&cb, 0x100000), nir_imm_int(&cb, 0));
      nir_def *byte_off = nir_u2u64(&cb, nir_imul_imm(&cb, lid, 16U));
      nir_def *addr = nir_iadd(&cb, nir_pack_64_2x32(&cb, base), byte_off);
      nir_def *addr2 = nir_unpack_64_2x32(&cb, addr);

      nir_def *vals[6];
      for (unsigned i = 0; i < ARRAY_SIZE(vals); ++i) {
         nir_def *a = nir_iadd(&cb, addr, nir_imm_int64(&cb, (int64_t)(i * 16U)));
         vals[i] = nir_load_global_2x32(&cb, 4, 32, nir_unpack_64_2x32(&cb, a),
                                        .align_mul = 16);
      }
      nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *sum = vals[0];
      for (unsigned i = 1; i < ARRAY_SIZE(vals); ++i)
         sum = nir_fadd(&cb, sum, vals[i]);
      nir_store_global_2x32(&cb, sum, addr2, .write_mask = 0xf, .align_mul = 16);

      pco_data cdata = { 0 };
      pco_preprocess_nir(volcanic_ctx, cb.shader, &cdata);
      pco_lower_nir(volcanic_ctx, cb.shader, &cdata);
      pco_postprocess_nir(volcanic_ctx, cb.shader, &cdata);
      pco_data lowered = cdata;
      init_compute_pco_data(&cdata, cb.shader);
      cdata.volcanic = lowered.volcanic;
      cdata.cs.workgroup_size[0] = cb.shader->info.workgroup_size[0];
      cdata.cs.workgroup_size[1] = cb.shader->info.workgroup_size[1];
      cdata.cs.workgroup_size[2] = cb.shader->info.workgroup_size[2];
      cdata.common.spill_info = (pco_range){ .start = 24U, .count = 3U };
      cdata.common.shareds = MAX2(cdata.common.shareds, 32U);
      pco_shader *csh = pco_trans_nir(volcanic_ctx, cb.shader, &cdata, mem_ctx);
      test_check(csh != NULL, "volcanic_cs_wg1024_barrier_spill trans_nir");
      pco_process_ir(volcanic_ctx, csh);
      pco_encode_ir(volcanic_ctx, csh);
      test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK,
                 "volcanic_cs_wg1024_barrier_spill encode OK");
      test_check(pco_shader_data(csh)->common.spilled_temps > 0U,
                 "volcanic_cs_wg1024_barrier_spill actually spilled");
      test_check(pco_shader_data(csh)->common.temps <= 24U,
                 "volcanic_cs_wg1024_barrier_spill obeys tight barrier temp ceiling");
      validate_volcanic_binary_stream(pco_shader_binary_data(csh),
                                      pco_shader_binary_size(csh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(cb.shader);
      ralloc_free(mem_ctx);
   }

   /* VS with 17 vertex attributes (location 16, > 32 vi dwords) encodes OK. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_vs_17_attribs");
      vb.shader->info.internal = false;
      pco_data vdata = { 0 };
      nir_def *sum = nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f);
      unsigned vi = 0U;
      for (unsigned i = 0; i <= 16U; ++i) {
         gl_vert_attrib loc = VERT_ATTRIB_GENERIC0 + i;
         nir_variable *ivar = nir_variable_create(vb.shader, nir_var_shader_in,
                                                  glsl_vec4_type(), "a");
         ivar->data.location = loc;
         vdata.vs.attrib_formats[loc] = PIPE_FORMAT_R32G32B32A32_FLOAT;
         nir_def *v = nir_load_input(&vb, 4, 32, nir_imm_int(&vb, 0),
                                     .dest_type = nir_type_float32,
                                     .io_semantics = { .location = loc, .num_slots = 1 });
         sum = nir_fadd(&vb, sum, v);
         vdata.vs.attribs[loc] = (pco_range){ .start = vi, .count = 4U };
         vi += 4U;
      }
      vdata.common.vtxins = vi;
      nir_variable *out_pos = nir_variable_create(vb.shader, nir_var_shader_out,
                                                  glsl_vec4_type(), "gl_Position");
      out_pos->data.location = VARYING_SLOT_POS;
      nir_store_output(&vb, sum, nir_imm_int(&vb, 0), .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics = { .location = VARYING_SLOT_POS, .num_slots = 1 });
      vdata.vs.varyings[VARYING_SLOT_POS] = (pco_range){ .start = 0U, .count = 4U };
      vdata.vs.vtxouts = 4U;

      pco_preprocess_nir(volcanic_ctx, vb.shader, &vdata);
      pco_lower_nir(volcanic_ctx, vb.shader, &vdata);
      pco_postprocess_nir(volcanic_ctx, vb.shader, &vdata);
      pco_shader *vsh = pco_trans_nir(volcanic_ctx, vb.shader, &vdata, mem_ctx);
      test_check(vsh != NULL, "volcanic_vs_17_attribs trans_nir");
      pco_process_ir(volcanic_ctx, vsh);
      pco_encode_ir(volcanic_ctx, vsh);
      test_check(pco_shader_encode_status(vsh) == PCO_ENCODE_STATUS_OK,
                 "volcanic_vs_17_attribs encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(vsh),
                                      pco_shader_binary_size(vsh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(vb.shader);
      ralloc_free(mem_ctx);
   }

   /* Volcanic pco_const_imms skips Rogue const_reg_defs[], compute const_pool
    * works across sh128..sh511 and rejects >= 512U, and SH 128..511 round-trips
    * across all Volcanic ISA encoders.
    */
   {
      void *mem_ctx = ralloc_context(NULL);

      /* 1. pco_const_imms leaves Rogue-only constants as MOVI32 on Volcanic. */
      nir_builder nb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_const_imms_only_sc");
      nb.shader->info.internal = false;
      pco_shader *sh = pco_shader_create(volcanic_ctx, nb.shader, mem_ctx);
      pco_func *func = pco_func_create(sh, PCO_FUNC_TYPE_ENTRYPOINT, 0);
      pco_block *blk = pco_block_create(func);
      blk->cf_node.parent = &func->cf_node;
      list_addtail(&blk->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(blk));
      pco_movi32(&b, pco_ref_new_ssa32(func), pco_ref_imm32(0x3f800000U));
      pco_movi32(&b, pco_ref_new_ssa32(func), pco_ref_imm32(0x7f7fffffU));
      pco_movi32(&b, pco_ref_new_ssa32(func), pco_ref_imm32(0x3ea2f983U));
      pco_movi32(&b, pco_ref_new_ssa32(func), pco_ref_imm32(0x3e2aaaabU));

      test_check(pco_const_imms(sh), "volcanic pco_const_imms lowered 1.0f");
      unsigned vsc_movs = 0U, movi32_left = 0U;
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_MOV) {
            test_check(pco_ref_get_reg_class(instr->src[0]) ==
                          PCO_REG_CLASS_VOLCANIC_CONST &&
                          instr->src[0].val == 1U,
                       "volcanic pco_const_imms uses VOLCANIC_CONST sc1");
            vsc_movs++;
         } else if (instr->op == PCO_OP_MOVI32) {
            movi32_left++;
         }
      }
      test_check(vsc_movs == 1U && movi32_left == 3U,
                 "volcanic pco_const_imms kept non-Volcanic-SC immediates as MOVI32");
      ralloc_free(nb.shader);

      /* 2. Compute NIR shader with shareds=145, 16x16 WG, shared atomicMin +
       *    barrier + Rogue-only constants compiles cleanly without bloating const_pool.
       */
      nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_cs_shareds_145_rogue_consts");
      cb.shader->info.internal = false;
      cb.shader->info.workgroup_size[0] = 16U;
      cb.shader->info.workgroup_size[1] = 16U;
      cb.shader->info.workgroup_size[2] = 1U;
      cb.shader->info.shared_size = 1028U;

      nir_def *lid = nir_load_local_invocation_index(&cb);
      nir_def *wgid = nir_load_workgroup_id(&cb);
      nir_def *init_val = nir_imm_int(&cb, 0x7f7fffff);
      nir_if *nif = nir_push_if(&cb, nir_ieq_imm(&cb, lid, 0U));
      nir_store_shared(&cb, init_val, nir_imm_int(&cb, 0U));
      nir_pop_if(&cb, nif);
      nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *k1 = nir_imm_float(&cb, uif(0x3ea2f983U));
      nir_def *k2 = nir_imm_float(&cb, uif(0x3e2aaaabU));
      nir_def *fval = nir_fadd(&cb, nir_fmul(&cb, nir_u2f32(&cb, lid), k1), k2);
      nir_shared_atomic(&cb, 32, nir_imm_int(&cb, 0U), fval,
                        .atomic_op = nir_atomic_op_umin);
      nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *res_u = nir_iadd(&cb, nir_load_shared(&cb, 1, 32, nir_imm_int(&cb, 0U)),
                                nir_channel(&cb, wgid, 0U));
      nir_def *base = nir_pack_64_2x32(
         &cb, nir_vec2(&cb, nir_imm_int(&cb, 0x100000), nir_imm_int(&cb, 0)));
      nir_def *addr = nir_iadd(&cb, base, nir_u2u64(&cb, nir_imul_imm(&cb, lid, 4U)));
      nir_store_global_2x32(&cb, res_u, nir_unpack_64_2x32(&cb, addr),
                            .write_mask = 0x1, .align_mul = 4);

      pco_data cdata = { 0 };
      pco_preprocess_nir(volcanic_ctx, cb.shader, &cdata);
      pco_lower_nir(volcanic_ctx, cb.shader, &cdata);
      pco_postprocess_nir(volcanic_ctx, cb.shader, &cdata);
      pco_data lowered = cdata;
      init_compute_pco_data(&cdata, cb.shader);
      cdata.volcanic = lowered.volcanic;
      cdata.cs.workgroup_size[0] = 16U;
      cdata.cs.workgroup_size[1] = 16U;
      cdata.cs.workgroup_size[2] = 1U;
      cdata.cs.global_shmem = true;
      cdata.cs.shmem = (pco_range){ .start = 8U, .count = 2U };
      cdata.common.spill_info = (pco_range){ .start = 141U, .count = 3U };
      cdata.common.shareds = 145U;

      pco_shader *csh = pco_trans_nir(volcanic_ctx, cb.shader, &cdata, mem_ctx);
      test_check(csh != NULL, "volcanic_cs_shareds_145_rogue_consts trans_nir");
      pco_process_ir(volcanic_ctx, csh);
      pco_encode_ir(volcanic_ctx, csh);
      test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(csh) > 0U,
                 "volcanic_cs_shareds_145_rogue_consts encode OK");
      test_check(pco_shader_data(csh)->common.const_pool_count > 0U &&
                 pco_shader_data(csh)->common.const_pool_sh_start == 145U,
                 "volcanic_cs_shareds_145 pools MOVI32 into const_pool");
      validate_volcanic_binary_stream(pco_shader_binary_data(csh),
                                      pco_shader_binary_size(csh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);
      ralloc_free(cb.shader);

      /* 3. Compute const_pool succeeds at sh145..sh147 and sh509..sh511, and
       *    fails cleanly at shareds >= 512U.
       */
      const unsigned start_cases[] = { 145U, 509U, 512U };
      for (unsigned ci = 0U; ci < ARRAY_SIZE(start_cases); ++ci) {
         nir_builder pb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(volcanic_ctx),
                                                         "volcanic_cs_const_pool_sh_limit");
         pb.shader->info.internal = false;
         pco_shader *psh = pco_shader_create(volcanic_ctx, pb.shader, mem_ctx);
         util_dynarray_init(&psh->binary, psh);
         psh->data.common.temps = 3U;
         psh->data.common.shareds = start_cases[ci];
         pco_func *pf = pco_func_create(psh, PCO_FUNC_TYPE_ENTRYPOINT, 0);
         pco_block *pb_blk = pco_block_create(pf);
         pb_blk->cf_node.parent = &pf->cf_node;
         list_addtail(&pb_blk->cf_node.link, &pf->body);
         pco_builder pbb = pco_builder_create(pf, pco_cursor_after_block(pb_blk));
         pco_mbyp(&pbb, pco_ref_hwreg(0, PCO_REG_CLASS_TEMP),
                  pco_ref_hwreg(148, PCO_REG_CLASS_CONST));
         pco_mbyp(&pbb, pco_ref_hwreg(1, PCO_REG_CLASS_TEMP),
                  pco_ref_hwreg(128, PCO_REG_CLASS_CONST));
         pco_mbyp(&pbb, pco_ref_hwreg(2, PCO_REG_CLASS_TEMP),
                  pco_ref_hwreg(153, PCO_REG_CLASS_CONST));
         pco_nop(&pbb, .end = true);

         bool ok = pco_encode_volcanic_shader(volcanic_ctx, psh);
         if (start_cases[ci] < 512U) {
            test_check(ok, "volcanic_cs_const_pool_sh_limit encode OK below 512");
            test_check(psh->data.common.const_pool_count == 3U &&
                       psh->data.common.const_pool_sh_start == start_cases[ci] &&
                       psh->data.common.shareds == start_cases[ci] + 3U,
                       "volcanic_cs_const_pool_sh_limit allocated expected SH slots");
            validate_volcanic_binary_stream(psh->binary.data,
                                            psh->binary.size / sizeof(uint32_t),
                                            NULL, NULL, NULL, NULL, NULL);
         } else {
            test_check(!ok, "volcanic_cs_const_pool_sh_limit rejects >= 512U");
         }
         ralloc_free(pb.shader);
      }

      /* 4. Audit SH indices 128..511 round-trip across Volcanic ISA encoders. */
      const uint16_t sh_vals[] = { 128U, 145U, 255U, 256U, 384U, 510U, 511U };
      for (unsigned si = 0U; si < ARRAY_SIZE(sh_vals); ++si) {
         const uint16_t idx = sh_vals[si];
         const struct pco_volcanic_reg sh = pco_vreg(PCO_VOLCANIC_BANK_SH, idx);
         const struct pco_volcanic_reg sh_even =
            pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)(idx & ~1U));
         uint32_t w[4] = { 0 };
         unsigned len = 0U, dlen = 0U;

         struct pco_volcanic_fop fop_in = {
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_0,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst1 = pco_vreg_none(),
            .src0 = sh,
            .src1 = sh,
            .src2 = sh,
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         }, fop_out;
         len = pco_volcanic_encode_fop(&fop_in, w);
         test_check(len > 0U && pco_volcanic_decode_fop(w, len, &fop_out, &dlen) &&
                    dlen == len && fop_out.src0.bank == PCO_VOLCANIC_BANK_SH &&
                    fop_out.src0.index == idx && fop_out.src1.index == idx &&
                    fop_out.src2.index == idx,
                    "FOP SH 128..511 round-trip");

         struct pco_volcanic_int int_in = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_0,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .dest_mask = true,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst1 = pco_vreg_none(),
            .src0 = sh,
            .src1 = sh,
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
         }, int_out;
         len = pco_volcanic_encode_int(&int_in, w);
         test_check(len > 0U && pco_volcanic_decode_int(w, len, &int_out, &dlen) &&
                    dlen == len && int_out.src0.bank == PCO_VOLCANIC_BANK_SH &&
                    int_out.src0.index == idx && int_out.src1.index == idx,
                    "INT SH 128..511 round-trip");

         struct pco_volcanic_dma dma_in = {
            .op = PCO_VOLCANIC_DMA_LD,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = 1U,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = sh_even,
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1U),
            .stride_src = sh,
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4U),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
            .aux_state = sh,
         }, dma_out;
         len = pco_volcanic_encode_dma(&dma_in, w);
         test_check(len > 0U && pco_volcanic_decode_dma(w, len, &dma_out, &dlen) &&
                    dlen == len && dma_out.addr_base.bank == PCO_VOLCANIC_BANK_SH &&
                    dma_out.addr_base.index == sh_even.index &&
                    dma_out.stride_src.index == idx && dma_out.aux_state.index == idx,
                    "DMA SH 128..511 round-trip");

         struct pco_volcanic_smp smp_in = {
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_1,
            .dmn = 1U,
            .lodm = 1U,
            .chan = 3U,
            .soo = true,
            .sno = true,
            .img_base = sh,
            .smp_base = sh,
            .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
            .lod = sh,
         }, smp_out;
         len = pco_volcanic_encode_smp(&smp_in, w);
         test_check(len > 0U && pco_volcanic_decode_smp(w, len, &smp_out, &dlen) &&
                    dlen == len && smp_out.img_base.bank == PCO_VOLCANIC_BANK_SH &&
                    smp_out.img_base.index == idx && smp_out.smp_base.index == idx &&
                    smp_out.lod.index == idx && smp_out.soo && smp_out.sno,
                    "SMP SH 128..511 + soo/sno round-trip");

         struct pco_volcanic_tap tap_in = {
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_1,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .img_base = sh,
            .img_off = pco_vreg_none(),
            .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
         }, tap_out;
         len = pco_volcanic_encode_tap(&tap_in, w);
         test_check(len > 0U && pco_volcanic_decode_tap(w, len, &tap_out, &dlen) &&
                    dlen == len && tap_out.img_base.bank == PCO_VOLCANIC_BANK_SH &&
                    tap_out.img_base.index == idx,
                    "TAP SH 128..511 round-trip");
      }

      /* 5. MSAA 2DMS texelFetch + gl_SampleID + non-TEMP DEPTHF staging. */
      {
         nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                         pco_ctx_nir_options(volcanic_ctx),
                                                         "volcanic_msaa_txf_ms_depthf_fs");
         fb.shader->info.internal = false;
         nir_variable *in_xy = nir_variable_create(fb.shader, nir_var_shader_in,
                                                   glsl_ivec2_type(), "xy");
         in_xy->data.location = VARYING_SLOT_VAR0;
         in_xy->data.interpolation = INTERP_MODE_FLAT;
         nir_variable *out_c = nir_variable_create(fb.shader, nir_var_shader_out,
                                                   glsl_vec4_type(), "color");
         out_c->data.location = FRAG_RESULT_DATA0;
         nir_variable *out_z = nir_variable_create(fb.shader, nir_var_shader_out,
                                                   glsl_float_type(), "depth");
         out_z->data.location = FRAG_RESULT_DEPTH;

         nir_def *sid = nir_load_sample_id(&fb);
         nir_tex_instr *tex = nir_tex_instr_create(fb.shader, 2);
         tex->op = nir_texop_txf_ms;
         tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2U;
         tex->texture_index = pco_pack_desc(0U, 0U);
         tex->sampler_index = pco_pack_desc(0U, 0U);
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_var(&fb, in_xy));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sid);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&fb, &tex->instr);
         nir_store_var(&fb, out_c, &tex->def, 0xf);
         nir_store_var(&fb, out_z, nir_imm_float(&fb, 0.375f), 0x1);

         pco_shader *fsh = compile_volcanic_tex_test_fs(volcanic_ctx, &fb, mem_ctx, 1U, false, false);
         const uint32_t *words = pco_shader_binary_data(fsh);
         const unsigned count = pco_shader_binary_size(fsh) / sizeof(*words);
         bool saw_sno_smp = false;
         for (unsigned w = 0, len; w < count; w += len) {
            len = pco_volcanic_packet_len(words + w, count - w);
            struct pco_volcanic_smp dec;
            if (pco_volcanic_decode_smp(words + w, len, &dec, NULL) && dec.sno)
               saw_sno_smp = true;
         }
         test_check(saw_sno_smp, "2DMS txf_ms emits ISA_SMP.sno");
         ralloc_free(fb.shader);
      }

      /* 6. Compute indirect function_temp unroll + UBO-to-sh spans + FMA const/vreg folding. */
      {
         nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(volcanic_ctx),
                                                         "volcanic_cs_unroll_ubo_sh_fma_opt");
         cb.shader->info.internal = false;
         cb.shader->info.workgroup_size[0] = 16U;
         cb.shader->info.workgroup_size[1] = 16U;
         cb.shader->info.workgroup_size[2] = 1U;

         nir_variable *arr_var = nir_local_variable_create(
            cb.impl, glsl_array_type(glsl_float_type(), 8U, 4U), "arr");
         nir_def *lid = nir_load_local_invocation_index(&cb);
         nir_def *ubo_idx = nir_vec2(&cb, nir_imm_int(&cb, pco_pack_desc(0U, 0U)),
                                     nir_imm_int(&cb, 0));
         nir_def *ubo_v = nir_load_ubo(&cb, 4, 32, ubo_idx, nir_imm_int(&cb, 0),
                                       .align_mul = 16, .range = 16);

         /* Indirect write then loop-accumulated FMA read over function_temp array. */
         nir_def *init_idx = nir_iand_imm(&cb, lid, 7U);
         for (unsigned k = 0U; k < 8U; ++k) {
            nir_deref_instr *d = nir_build_deref_array_imm(&cb, nir_build_deref_var(&cb, arr_var), k);
            nir_store_deref(&cb, d, nir_imm_float(&cb, (float)k * 0.25f), 0x1);
         }
         nir_deref_instr *dyn_w = nir_build_deref_array(&cb, nir_build_deref_var(&cb, arr_var), init_idx);
         nir_store_deref(&cb, dyn_w, nir_channel(&cb, ubo_v, 0), 0x1);

         nir_variable *iv = nir_local_variable_create(cb.impl, glsl_uint_type(), "i");
         nir_variable *accv = nir_local_variable_create(cb.impl, glsl_float_type(), "acc");
         nir_store_var(&cb, iv, nir_imm_int(&cb, 0), 0x1);
         nir_store_var(&cb, accv, nir_channel(&cb, ubo_v, 1), 0x1);
         nir_loop *loop = nir_push_loop(&cb);
         nir_def *ci = nir_load_var(&cb, iv);
         nir_break_if(&cb, nir_uge_imm(&cb, ci, 8U));
         nir_deref_instr *dyn_r = nir_build_deref_array(&cb, nir_build_deref_var(&cb, arr_var), ci);
         nir_def *elem = nir_load_deref(&cb, dyn_r);
         nir_def *cur = nir_load_var(&cb, accv);
         nir_def *next = nir_ffma(&cb, cur, nir_imm_float(&cb, 0.5f),
                                  nir_fadd(&cb, elem, nir_imm_float(&cb, 1.25f)));
         nir_store_var(&cb, accv, next, 0x1);
         nir_store_var(&cb, iv, nir_iadd_imm(&cb, ci, 1), 0x1);
         nir_pop_loop(&cb, loop);

         nir_def *base = nir_vec2(&cb, nir_imm_int(&cb, 0x200000), nir_imm_int(&cb, 0));
         nir_def *byte_off = nir_u2u64(&cb, nir_imul_imm(&cb, lid, 4U));
         nir_def *addr = nir_unpack_64_2x32(&cb, nir_iadd(&cb, nir_pack_64_2x32(&cb, base), byte_off));
         nir_store_global_2x32(&cb, nir_load_var(&cb, accv), addr, .write_mask = 0x1, .align_mul = 4);

         pco_binding_data binds[1] = {
            [0] = { .buffer_offset_is_zero = true, .used = true },
         };
         pco_data cdata = { 0 };
         cdata.common.desc_sets[0].used = true;
         cdata.common.desc_sets[0].binding_count = 1U;
         cdata.common.desc_sets[0].bindings = binds;
         pco_preprocess_nir(volcanic_ctx, cb.shader, &cdata);
         pco_lower_nir(volcanic_ctx, cb.shader, &cdata);
         pco_postprocess_nir(volcanic_ctx, cb.shader, &cdata);
         pco_data lowered = cdata;
         init_compute_pco_data(&cdata, cb.shader);
         cdata.volcanic = lowered.volcanic;
         cdata.common.desc_sets[0].used = true;
         cdata.common.desc_sets[0].binding_count = 1U;
         cdata.common.desc_sets[0].bindings = binds;
         cdata.cs.workgroup_size[0] = 16U;
         cdata.cs.workgroup_size[1] = 16U;
         cdata.cs.workgroup_size[2] = 1U;
         cdata.common.shareds = MAX2(cdata.common.shareds, 16U);
         cdata.cs.ubo_sh_spans[0] = (pco_ubo_sh_span){
            .set = 0U,
            .binding = 0U,
            .ubo_dword_offset = 0U,
            .dword_count = 4U,
            .sh_start = cdata.common.shareds,
         };
         cdata.cs.ubo_sh_span_count = 1U;
         cdata.common.shareds += 4U;

         pco_shader *csh = pco_trans_nir(volcanic_ctx, cb.shader, &cdata, mem_ctx);
         test_check(csh != NULL, "volcanic_cs_unroll_ubo_sh_fma_opt trans_nir");
         pco_process_ir(volcanic_ctx, csh);
         pco_encode_ir(volcanic_ctx, csh);
         test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK,
                    "volcanic_cs_unroll_ubo_sh_fma_opt encode OK");
         test_check(pco_shader_data(csh)->common.scratch == 0U &&
                    !pco_shader_data(csh)->common.spilled_temps,
                    "indirect function_temp loop unrolls with zero scratch/spill");
         bool saw_dma_ld = false;
         validate_volcanic_binary_stream(pco_shader_binary_data(csh),
                                         pco_shader_binary_size(csh) / sizeof(uint32_t),
                                         NULL, &saw_dma_ld, NULL, NULL, NULL);
         test_check(!saw_dma_ld, "UBO-to-sh span lowers load_ubo without DMA.LD");
         ralloc_free(cb.shader);
      }

      /* A variable offset and a widened halfword must still issue guarded
       * DMA.LDs even if the same binding and dword have a promoted span.
       * Also exercise the bounded fallback when the span budget runs out.
       */
      enum { CONSTANT, VARIABLE, HALFWORD, NO_SPAN };
      for (unsigned mode = CONSTANT; mode <= NO_SPAN; mode++) {
         nir_builder cb = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
            "volcanic_robust_ubo_sh_%u", mode);
         cb.shader->info.internal = false;
         cb.shader->info.workgroup_size[0] = 16;
         cb.shader->info.workgroup_size[1] = cb.shader->info.workgroup_size[2] = 1;
         nir_def *idx = nir_vulkan_resource_index(
            &cb, 2, 32, nir_imm_int(&cb, 0), .desc_set = 0, .binding = 0,
            .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         nir_def *desc = nir_load_vulkan_descriptor(
            &cb, 3, 32, idx, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
         nir_deref_instr *array = nir_build_deref_cast(
            &cb, desc, nir_var_mem_ubo, glsl_uint_type(), 4);
         nir_def *lid = nir_load_local_invocation_index(&cb);
         nir_def *val = nir_load_deref(&cb, array);
         if (mode == VARIABLE) {
            nir_deref_instr *elem = nir_build_deref_ptr_as_array(&cb, array, lid);
            val = nir_iadd(&cb, val, nir_load_deref(&cb, elem));
         } else if (mode == HALFWORD) {
            nir_deref_instr *half = nir_build_deref_cast(
               &cb, desc, nir_var_mem_ubo, glsl_uint16_t_type(), 2);
            val = nir_iadd(&cb, val, nir_u2u32(&cb, nir_load_deref(&cb, half)));
         }
         nir_def *out = nir_vec2(&cb, nir_ishl_imm(&cb, lid, 2), nir_imm_int(&cb, 0));
         nir_store_global_2x32(&cb, val, out, .write_mask = 1, .align_mul = 4);

         pco_binding_data binding = {
            .range = { .count = 4, .stride = 4 }, .buffer_offset_is_zero = true,
            .ubo_sh_eligible = true,
         };
         pco_data data = { .common.robust_buffer_access = true };
         data.common.desc_sets[0] = (pco_descriptor_set_data){
            .binding_count = 1, .bindings = &binding, .used = true,
            .range = { .count = 4 },
         };
         pco_preprocess_nir(volcanic_ctx, cb.shader, &data);
         pco_lower_nir(volcanic_ctx, cb.shader, &data);
         pco_postprocess_nir(volcanic_ctx, cb.shader, &data);
         data.cs.workgroup_size[0] = 16;
         data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
         data.common.shareds = 20;
         data.cs.ubo_sh_spans[0] = (pco_ubo_sh_span){ .sh_start = 16, .dword_count = 4 };
         data.cs.ubo_sh_span_count = mode != NO_SPAN;
         pco_shader *sh = pco_trans_nir(volcanic_ctx, cb.shader, &data, mem_ctx);
         test_check(sh != NULL, "robust compute UBO translation");
         pco_process_ir(volcanic_ctx, sh);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK &&
                       pco_shader_data(sh)->volcanic.dma_loads == (mode != CONSTANT),
                    "only promoted whole dwords bypass robust DMA.LD");
         ralloc_free(cb.shader);
      }

      /* 7. Compute shared atomic + redundant SCOPE_NONE barrier compiles on CSF4. */
      {
         struct pvr_device_info dev70;
         test_check(pvr_device_info_init(&dev70, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0,
                    "init dev70 for CSF4 barrier test");
         pco_ctx *ctx70 = pco_ctx_create(&dev70, &runtime_info, mem_ctx);
         nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(ctx70),
                                                         "volcanic_cs_csf4_barrier_atomic");
         cb.shader->info.internal = false;
         cb.shader->info.workgroup_size[0] = 16U;
         cb.shader->info.workgroup_size[1] = 16U;
         cb.shader->info.workgroup_size[2] = 1U;
         nir_variable *shv = nir_variable_create(cb.shader, nir_var_mem_shared,
                                                 glsl_uint_type(), "acc");
         cb.shader->info.shared_size = 4U;
         nir_def *lid = nir_load_local_invocation_index(&cb);
         nir_deref_instr *sd = nir_build_deref_var(&cb, shv);
         nir_def *prev = nir_deref_atomic(&cb, 32, &sd->def, lid,
                                          .atomic_op = nir_atomic_op_iadd);
         nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_NONE);
         nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
         nir_def *rval = nir_load_deref(&cb, sd);
         nir_def *base = nir_vec2(&cb, nir_imm_int(&cb, 0x300000), nir_imm_int(&cb, 0));
         nir_def *addr = nir_unpack_64_2x32(&cb, nir_iadd(&cb, nir_pack_64_2x32(&cb, base),
                                                          nir_u2u64(&cb, nir_imul_imm(&cb, lid, 4U))));
         nir_store_global_2x32(&cb, nir_iadd(&cb, prev, rval), addr, .write_mask = 0x1, .align_mul = 4);

         pco_data cdata = { .cs.global_shmem = true };
         pco_shader *csh = compile_compute_end_to_end(ctx70, cb.shader, &cdata, mem_ctx);
         test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK &&
                    pco_shader_binary_size(csh) > 0U,
                    "CSF4 atomic+barrier encode OK");
         ralloc_free(cb.shader);
      }

      /* 8. Parallel MBYP2 swap (r0, r1 = r1, r0) must stage through scratch. */
      {
         nir_builder pb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(volcanic_ctx),
                                                         "volcanic_mbyp2_swap");
         pb.shader->info.internal = false;
         pco_shader *psh = pco_shader_create(volcanic_ctx, pb.shader, mem_ctx);
         util_dynarray_init(&psh->binary, psh);
         psh->data.common.temps = 2U;
         pco_func *pf = pco_func_create(psh, PCO_FUNC_TYPE_ENTRYPOINT, 0);
         pco_block *pb_blk = pco_block_create(pf);
         pb_blk->cf_node.parent = &pf->cf_node;
         list_addtail(&pb_blk->cf_node.link, &pf->body);
         pco_builder pbb = pco_builder_create(pf, pco_cursor_after_block(pb_blk));
         pco_instr *swap = pco_mbyp2(&pbb,
                                     pco_ref_hwreg(0, PCO_REG_CLASS_TEMP),
                                     pco_ref_hwreg(1, PCO_REG_CLASS_TEMP),
                                     pco_ref_hwreg(1, PCO_REG_CLASS_TEMP),
                                     pco_ref_hwreg(0, PCO_REG_CLASS_TEMP));
         swap->live_temps = 2U;
         pco_nop(&pbb, .end = true);

         test_check(pco_encode_volcanic_shader(volcanic_ctx, psh),
                    "MBYP2 parallel swap encodes cleanly");
         test_check(psh->data.common.temps >= 3U,
                    "MBYP2 parallel swap allocates scratch TEMP >= 3");
         unsigned sw_insts = 0U;
         validate_volcanic_binary_stream(psh->binary.data,
                                         psh->binary.size / sizeof(uint32_t),
                                         &sw_insts, NULL, NULL, NULL, NULL);
         test_check(sw_insts >= 4U,
                    "MBYP2 parallel swap emits 3 copies + NOP.END");
         ralloc_free(pb.shader);
      }

      /* 9. Compute shaders with >256 unique non-SC ALU/bcmp immediates under
       *    robustBufferAccess=true + dynamic pck.prog imageStore must cap
       *    const_pool folding and preserve headroom for late vemit_const_u32().
       */
      {
         const unsigned test_shareds[] = { 145U, 470U };
         for (unsigned si = 0U; si < ARRAY_SIZE(test_shareds); ++si) {
            nir_builder cb = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
               "volcanic_cs_const_pool_imm_cap");
            cb.shader->info.internal = false;
            cb.shader->info.writes_memory = true;
            cb.shader->info.workgroup_size[0] = 64U;
            cb.shader->info.workgroup_size[1] = 1U;
            cb.shader->info.workgroup_size[2] = 1U;

            const struct glsl_type *img_type =
               glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
            nir_variable *img_var =
               nir_variable_create(cb.shader, nir_var_image, img_type, "out_img");
            img_var->data.descriptor_set = 0U;
            img_var->data.binding = 1U;
            img_var->data.image.format = PIPE_FORMAT_NONE;

            nir_def *lid = nir_load_local_invocation_index(&cb);
            nir_def *ubo_idx = nir_vec2(&cb, nir_imm_int(&cb, pco_pack_desc(0U, 0U)),
                                        nir_imm_int(&cb, 0));
            nir_def *ubo_v = nir_load_ubo(&cb, 4, 32, ubo_idx, nir_imm_int(&cb, 0),
                                          .align_mul = 16, .range = 16);
            nir_def *acc_u = nir_iadd(&cb, lid, nir_channel(&cb, ubo_v, 0));
            nir_def *acc_f = nir_u2f32(&cb, acc_u);

            const unsigned n_imms = (test_shareds[si] < 400U) ? 300U : 80U;
            for (unsigned i = 0U; i < n_imms; ++i) {
               uint32_t imm_u = 0x100001U + i * 17U;
               nir_def *cmp = nir_ult_imm(&cb, acc_u, imm_u);
               nir_def *step = nir_bcsel(&cb, cmp, nir_imm_int(&cb, imm_u ^ 0x55aa0001U), lid);
               acc_u = nir_ixor(&cb, acc_u, step);

               float imm_f = 1.125f + (float)i * 0.03125f;
               acc_f = nir_fmax(&cb, acc_f,
                                nir_fadd(&cb, nir_u2f32(&cb, acc_u),
                                         nir_imm_float(&cb, imm_f)));
            }
            /* Re-use an already-tracked constant + SC-native constants after cap. */
            acc_u = nir_iadd_imm(&cb, acc_u, 0x100001U);
            acc_f = nir_ffma(&cb, acc_f, nir_imm_float(&cb, 0.5f),
                             nir_imm_float(&cb, 1.0f));

            nir_deref_instr *deref = nir_build_deref_var(&cb, img_var);
            nir_def *coord = nir_vec4(&cb, lid, nir_imm_int(&cb, 0),
                                      nir_imm_int(&cb, 0), nir_imm_int(&cb, 0));
            nir_def *out_val = nir_vec4(&cb, acc_f, nir_u2f32(&cb, acc_u),
                                        nir_imm_float(&cb, 0.25f),
                                        nir_imm_float(&cb, 1.0f));
            nir_image_deref_store(&cb, &deref->def, coord, nir_imm_int(&cb, 0),
                                  out_val, nir_imm_int(&cb, 0),
                                  .image_dim = GLSL_SAMPLER_DIM_2D,
                                  .src_type = nir_type_float32);

            pco_binding_data binds[2] = {
               [0] = { .buffer_offset_is_zero = true, .used = true },
               [1] = { .used = true, .stride = 32U, .tex_slot_offset = ~0U },
            };
            pco_data cdata = {
               .common = {
                  .robust_buffer_access = true,
               },
            };
            cdata.common.desc_sets[0].used = true;
            cdata.common.desc_sets[0].binding_count = 2U;
            cdata.common.desc_sets[0].bindings = binds;
            pco_preprocess_nir(volcanic_ctx, cb.shader, &cdata);
            pco_lower_nir(volcanic_ctx, cb.shader, &cdata);
            pco_postprocess_nir(volcanic_ctx, cb.shader, &cdata);

            pco_data lowered = cdata;
            init_compute_pco_data(&cdata, cb.shader);
            cdata.volcanic = lowered.volcanic;
            cdata.common.robust_buffer_access = true;
            cdata.common.desc_sets[0].used = true;
            cdata.common.desc_sets[0].binding_count = 2U;
            cdata.common.desc_sets[0].bindings = binds;
            cdata.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 16U };
            cdata.common.desc_sets[0].bindings[0].range =
               (pco_range){ .start = 0U, .count = 4U };
            cdata.common.desc_sets[0].bindings[1].range =
               (pco_range){ .start = 4U, .count = 8U, .stride = 8U };
            cdata.cs.workgroup_size[0] = 64U;
            cdata.cs.workgroup_size[1] = 1U;
            cdata.cs.workgroup_size[2] = 1U;
            cdata.common.shareds = test_shareds[si];
            pvr_volcanic_alloc_shader_constants(&cdata, MESA_SHADER_COMPUTE);

            pco_shader *csh = pco_trans_nir(volcanic_ctx, cb.shader, &cdata, mem_ctx);
            test_check(csh != NULL, "volcanic_cs_const_pool_imm_cap trans_nir");
            pco_process_ir(volcanic_ctx, csh);
            pco_encode_ir(volcanic_ctx, csh);
            test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK &&
                       pco_shader_binary_size(csh) > 0U,
                       "volcanic_cs_const_pool_imm_cap encode OK with pck.prog");
            const pco_common_data *common = &pco_shader_data(csh)->common;
            test_check(common->const_pool_count <= PCO_VOLCANIC_MAX_CONST_POOL &&
                       common->const_pool_sh_start + common->const_pool_count <= 512U &&
                       common->shareds <= 512U,
                       "volcanic_cs_const_pool_imm_cap stays within const_pool and SH512 limits");
            validate_volcanic_binary_stream(pco_shader_binary_data(csh),
                                            pco_shader_binary_size(csh) / sizeof(uint32_t),
                                            NULL, NULL, NULL, NULL, NULL);
            ralloc_free(cb.shader);
         }
      }

      ralloc_free(mem_ctx);
   }

   /* Verify sub-32-bit widening conversions (u2u16/i2i16 from 8-bit) zero- or
    * sign-extend the source instead of leaking upper bits into packed stores
    * such as i8vec2/u8vec2 SSBO writes and in-place RMW updates.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                      pco_ctx_nir_options(volcanic_ctx),
                                                      "volcanic_cs_i8vec2_pack_ext");
      cb.shader->info.internal = false;
      cb.shader->info.workgroup_size[0] = 64U;
      cb.shader->info.workgroup_size[1] = 1U;
      cb.shader->info.workgroup_size[2] = 1U;

      nir_def *gid = nir_channel(&cb, nir_load_global_invocation_id(&cb, 32), 0);
      nir_def *x = nir_i2i8(&cb, nir_iadd_imm(&cb, gid, -32));
      nir_def *y = nir_i2i8(&cb, nir_isub_imm(&cb, 31, gid));
      nir_def *idx = nir_imm_int(&cb, 0);
      nir_def *buf = nir_vec2(&cb, idx, idx);
      nir_def *off = nir_ishl_imm(&cb, gid, 1);

      /* Direct i8vec2 SSBO store (lowers via pack_bits -> u2u16(i8)). */
      nir_store_ssbo(&cb, nir_vec2(&cb, x, y), buf, off,
                     .write_mask = 0x3,
                     .align_mul = 2,
                     .align_offset = 0);

      /* Explicit i2i16(int8) widened to u32 and stored to check sign-extension. */
      nir_def *sx = nir_u2u32(&cb, nir_i2i16(&cb, x));
      nir_store_ssbo(&cb, sx, buf, nir_iadd_imm(&cb, nir_ishl_imm(&cb, gid, 2), 256),
                     .write_mask = 0x1,
                     .align_mul = 4,
                     .align_offset = 0);

      /* In-place i8vec2 RMW (load + add + pack/store). */
      nir_def *rmw_off = nir_iadd_imm(&cb, off, 512);
      nir_def *old_v = nir_load_ssbo(&cb, 2, 8, buf, rmw_off,
                                     .align_mul = 2,
                                     .align_offset = 0);
      nir_def *new_v = nir_iadd(&cb, old_v,
                                nir_vec2(&cb, nir_imm_intN_t(&cb, 10, 8),
                                         nir_imm_intN_t(&cb, 20, 8)));
      nir_store_ssbo(&cb, new_v, buf, rmw_off,
                     .write_mask = 0x3,
                     .align_mul = 2,
                     .align_offset = 0);

      pco_binding_data bind0 = {
         .buffer_offset_is_zero = true,
         .used = true,
      };
      pco_data cdata = { 0 };
      cdata.common.desc_sets[0].used = true;
      cdata.common.desc_sets[0].binding_count = 1U;
      cdata.common.desc_sets[0].bindings = &bind0;
      pco_preprocess_nir(volcanic_ctx, cb.shader, &cdata);
      pco_lower_nir(volcanic_ctx, cb.shader, &cdata);
      pco_postprocess_nir(volcanic_ctx, cb.shader, &cdata);

      pco_data lowered = cdata;
      init_compute_pco_data(&cdata, cb.shader);
      cdata.volcanic = lowered.volcanic;
      cdata.common.desc_sets[0].used = true;
      cdata.common.desc_sets[0].binding_count = 1U;
      cdata.common.desc_sets[0].bindings = &bind0;
      cdata.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      cdata.common.desc_sets[0].bindings[0].range =
         (pco_range){ .start = 0U, .count = 4U };
      cdata.cs.workgroup_size[0] = 64U;
      cdata.cs.workgroup_size[1] = 1U;
      cdata.cs.workgroup_size[2] = 1U;
      pvr_volcanic_alloc_shader_constants(&cdata, MESA_SHADER_COMPUTE);

      pco_shader *csh = pco_trans_nir(volcanic_ctx, cb.shader, &cdata, mem_ctx);
      test_check(csh != NULL, "volcanic_cs_i8vec2_pack_ext trans_nir");

      bool saw_mask_ff = false;
      bool saw_asr_24 = false;
      pco_foreach_func_in_shader (func, csh) {
         pco_foreach_block_in_func (block, func) {
            pco_foreach_instr_in_block (instr, block) {
               if (instr->op == PCO_OP_MOVI32 &&
                   pco_ref_get_imm(instr->src[0]) == 0xffU) {
                  saw_mask_ff = true;
               } else if (instr->op == PCO_OP_SHIFT &&
                          pco_instr_get_shiftop(instr) == PCO_SHIFTOP_ASR_TWB) {
                  pco_foreach_instr_in_block_rev (prev, block) {
                     if (prev->op == PCO_OP_MOVI32 &&
                         prev->dest[0].val == instr->src[1].val &&
                         pco_ref_get_imm(prev->src[0]) == 24U) {
                        saw_asr_24 = true;
                        break;
                     }
                  }
               }
            }
         }
      }
      test_check(saw_mask_ff,
                 "volcanic_cs_i8vec2_pack_ext zero-extends 8-bit lanes with 0xff");
      test_check(saw_asr_24,
                 "volcanic_cs_i8vec2_pack_ext sign-extends i2i16(int8) with ASR 24");

      pco_process_ir(volcanic_ctx, csh);
      pco_encode_ir(volcanic_ctx, csh);
      test_check(pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK &&
                 pco_shader_binary_size(csh) > 0U,
                 "volcanic_cs_i8vec2_pack_ext encode OK");
      validate_volcanic_binary_stream(pco_shader_binary_data(csh),
                                      pco_shader_binary_size(csh) / sizeof(uint32_t),
                                      NULL, NULL, NULL, NULL, NULL);

      ralloc_free(cb.shader);
      ralloc_free(mem_ctx);
   }

   /* Regression: cached_xyz (12-byte SH+TEMP DMA.LD) must bound its
    * W1-to-D0 loop and fail closed instead of spinning forever when addr_off
    * falls outside the VWF tracked TEMP range (>= 256).
    */
   {
      for (unsigned case_idx = 0U; case_idx < 2U; ++case_idx) {
         const bool expect_ok = (case_idx == 0U);
         const unsigned off_reg = expect_ok ? 0U : 260U;
         nir_builder nir = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
            expect_ok ? "volcanic_cs_cached_xyz_ok"
                      : "volcanic_cs_cached_xyz_oob_fail_closed");
         nir.shader->info.workgroup_size[0] = 32U;
         nir.shader->info.workgroup_size[1] = 1U;
         nir.shader->info.workgroup_size[2] = 1U;
         pco_shader *shader = pco_shader_create(volcanic_ctx, nir.shader, nir.shader);
         util_dynarray_init(&shader->binary, shader);
         shader->data.common.temps = 8U;
         shader->data.common.shareds = 4U;
         shader->data.cs.workgroup_size[0] = 32U;
         shader->data.cs.workgroup_size[1] = 1U;
         shader->data.cs.workgroup_size[2] = 1U;

         pco_builder b = volcanic_test_entrypoint(shader);
         pco_ref sh_base = pco_ref_hwreg_vec(0, PCO_REG_CLASS_SHARED, 2);
         pco_ref addr_off = pco_ref_hwreg(off_reg, PCO_REG_CLASS_TEMP);
         pco_ref dst = pco_ref_hwreg_vec(4, PCO_REG_CLASS_TEMP, 3);
         pco_ld_buffer(&b, dst, pco_ref_drc(PCO_DRC_0), pco_ref_imm8(3),
                       sh_base, addr_off);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         pco_nop(&b, .end = true);

         bool ok = pco_encode_volcanic_shader(volcanic_ctx, shader);
         if (expect_ok) {
            test_check(ok && pco_shader_binary_size(shader) > 0U,
                       "cached_xyz valid TEMP addr_off encodes cleanly");
         } else {
            test_check(!ok,
                       "cached_xyz OOB TEMP addr_off (>=256) fails closed without hanging");
         }
         ralloc_free(nir.shader);
      }
   }

   /* Regression: pco_nir_link_clip_cull_vars() and pco_nir_link_multiview()
    * must allocate generic varying slots from a free-slot bitmask accounting
    * for glsl_count_attribute_slots(), both producer outputs and consumer
    * inputs, and fail cleanly instead of overflowing VARYING_SLOT_MAX or
    * overlapping multi-slot arrays.
    */
   {
      /* Case 1: ClipDistance[4] with VAR31 occupied and VAR0..VAR3 free. */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_var31_high");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_clip_var31_high");
         nir_variable *v31_out = nir_variable_create(
            vs.shader, nir_var_shader_out, glsl_vec4_type(), "v31");
         v31_out->data.location = VARYING_SLOT_VAR31;
         nir_store_var(&vs, v31_out, nir_imm_vec4(&vs, 1, 2, 3, 4), 0xf);
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 4, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         for (unsigned i = 0; i < 4; i++) {
            nir_deref_instr *d = nir_build_deref_array_imm(
               &vs, nir_build_deref_var(&vs, clip_out), i);
            nir_store_deref(&vs, d, nir_imm_float(&vs, (float)i), 0x1);
         }
         vs.shader->info.clip_distance_array_size = 4;

         nir_variable *v31_in = nir_variable_create(
            fs.shader, nir_var_shader_in, glsl_vec4_type(), "v31_in");
         v31_in->data.location = VARYING_SLOT_VAR31;
         nir_variable *clip_in = nir_variable_create(
            fs.shader, nir_var_shader_in,
            glsl_array_type(glsl_float_type(), 4, 0), "clip_in");
         clip_in->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_in->data.compact = true;
         nir_def *sum = nir_load_var(&fs, v31_in);
         for (unsigned i = 0; i < 4; i++) {
            nir_deref_instr *d = nir_build_deref_array_imm(
               &fs, nir_build_deref_var(&fs, clip_in), i);
            sum = nir_fadd(&fs, sum, nir_load_deref(&fs, d));
         }
         nir_variable *col = nir_variable_create(
            fs.shader, nir_var_shader_out, glsl_vec4_type(), "col");
         col->data.location = FRAG_RESULT_COLOR;
         nir_store_var(&fs, col, sum, 0xf);
         fs.shader->info.clip_distance_array_size = 4;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, fs.shader);
         test_check(linked, "clip_cull links when VAR31 occupied and VAR0..VAR3 free");
         bool found_clone = false;
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "clip_cull producer output location < VARYING_SLOT_MAX");
            if (var->data.location >= VARYING_SLOT_VAR0 && var != v31_out) {
               test_check(var->data.location == VARYING_SLOT_VAR0,
                          "clip_cull picks lowest free contiguous range (VAR0..VAR3)");
               found_clone = true;
            }
         }
         test_check(found_clone, "clip_cull created clone output var");
         nir_foreach_shader_in_variable (var, fs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "clip_cull consumer input location < VARYING_SLOT_MAX");
         }
         nir_validate_shader(vs.shader, "clip_var31_high vs");
         nir_validate_shader(fs.shader, "clip_var31_high fs");
         /* End-to-end link must also stay clean through IO lowering/opt. */
         pco_data vs_data = { 0 }, fs_data = { 0 };
         pco_link_nir(volcanic_ctx, vs.shader, fs.shader, &vs_data, &fs_data);
         nir_validate_shader(vs.shader, "clip_var31_high linked vs");
         nir_validate_shader(fs.shader, "clip_var31_high linked fs");
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }

      /* Case 2: Multi-slot array vec4[4] at VAR0 + ClipDistance[2] must not overlap VAR1..VAR3. */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_multislot_arr");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_clip_multislot_arr");
         nir_variable *arr_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_vec4_type(), 4, 0), "arr");
         arr_out->data.location = VARYING_SLOT_VAR0;
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         for (unsigned i = 0; i < 2; i++) {
            nir_deref_instr *d = nir_build_deref_array_imm(
               &vs, nir_build_deref_var(&vs, clip_out), i);
            nir_store_deref(&vs, d, nir_imm_float(&vs, 1.0f), 0x1);
         }
         vs.shader->info.clip_distance_array_size = 2;

         nir_variable *clip_in = nir_variable_create(
            fs.shader, nir_var_shader_in,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_in");
         clip_in->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_in->data.compact = true;
         fs.shader->info.clip_distance_array_size = 2;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, fs.shader);
         test_check(linked, "clip_cull links alongside vec4[4] array at VAR0");
         nir_foreach_shader_out_variable (var, vs.shader) {
            if (var->data.location >= VARYING_SLOT_VAR0 && var != arr_out) {
               test_check(var->data.location >= VARYING_SLOT_VAR0 + 4 &&
                             var->data.location + 2 <= VARYING_SLOT_MAX,
                          "clip_cull clone does not overlap vec4[4] at VAR0..VAR3");
            }
         }
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }

      /* Case 3: Consumer-only varying at VAR0 + producer-free VAR0 must pick VAR1. */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_consumer_busy");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_clip_consumer_busy");
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 1, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         nir_store_deref(&vs, nir_build_deref_array_imm(
            &vs, nir_build_deref_var(&vs, clip_out), 0), nir_imm_float(&vs, 1.0f), 0x1);
         vs.shader->info.clip_distance_array_size = 1;

         nir_variable *fs_v0 = nir_variable_create(
            fs.shader, nir_var_shader_in, glsl_vec4_type(), "fs_v0");
         fs_v0->data.location = VARYING_SLOT_VAR0;
         nir_variable *clip_in = nir_variable_create(
            fs.shader, nir_var_shader_in,
            glsl_array_type(glsl_float_type(), 1, 0), "clip_in");
         clip_in->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_in->data.compact = true;
         fs.shader->info.clip_distance_array_size = 1;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, fs.shader);
         test_check(linked, "clip_cull links when consumer occupies VAR0");
         nir_foreach_shader_out_variable (var, vs.shader) {
            if (var->data.location >= VARYING_SLOT_VAR0) {
               test_check(var->data.location == VARYING_SLOT_VAR0 + 1,
                          "clip_cull respects consumer-occupied VAR0 and picks VAR1");
            }
         }
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }

      /* Case 4: Contiguous gap too small (only VAR31 free for ClipDistance[2])
       * and all 32 slots VAR0..VAR31 full must return false without emitting
       * any variable >= VARYING_SLOT_MAX.
       */
      for (unsigned fill = 31U; fill <= 32U; ++fill) {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_full");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_clip_full");
         for (unsigned i = 0; i < fill; i++) {
            nir_variable *v = nir_variable_create(
               vs.shader, nir_var_shader_out, glsl_vec4_type(), "v");
            v->data.location = VARYING_SLOT_VAR0 + i;
         }
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         vs.shader->info.clip_distance_array_size = 2;

         nir_variable *clip_in = nir_variable_create(
            fs.shader, nir_var_shader_in,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_in");
         clip_in->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_in->data.compact = true;
         fs.shader->info.clip_distance_array_size = 2;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, fs.shader);
         test_check(!linked,
                    "clip_cull fails cleanly when fewer than needed contiguous slots are free");
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "clip_cull full case emits no output >= VARYING_SLOT_MAX");
         }
         nir_foreach_shader_in_variable (var, fs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "clip_cull full case emits no input >= VARYING_SLOT_MAX");
         }
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }

      /* Case 5: XFB (consumer == NULL) with VAR31 occupied + ClipDistance[2]. */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_xfb_var31");
         nir_variable *v31 = nir_variable_create(
            vs.shader, nir_var_shader_out, glsl_vec4_type(), "v31");
         v31->data.location = VARYING_SLOT_VAR31;
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         vs.shader->info.clip_distance_array_size = 2;

         nir_xfb_info *xfb = rzalloc_size(vs.shader, nir_xfb_info_size(1));
         xfb->output_count = 1;
         xfb->outputs[0] = (nir_xfb_output_info){
            .location = VARYING_SLOT_CLIP_DIST0,
            .component_mask = 0x3,
         };
         vs.shader->xfb_info = xfb;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, NULL);
         test_check(linked, "clip_cull XFB links when VAR31 occupied");
         test_check(vs.shader->xfb_info->output_count == 2,
                    "clip_cull XFB expands two components");
         for (unsigned u = 0; u < vs.shader->xfb_info->output_count; u++) {
            test_check(vs.shader->xfb_info->outputs[u].location ==
                          VARYING_SLOT_VAR0 + u,
                       "clip_cull XFB outputs land in VAR0..VAR1");
         }
         ralloc_free(vs.shader);
      }

      /* Case 6: pco_nir_link_multiview() with VAR31 occupied, vec4[4] at VAR0,
       * consumer-occupied VAR4, and all 32 slots full.
       */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_mv_var31");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_mv_var31");
         nir_variable *v31 = nir_variable_create(
            vs.shader, nir_var_shader_out, glsl_vec4_type(), "v31");
         v31->data.location = VARYING_SLOT_VAR31;
         nir_variable *out_c = nir_variable_create(
            fs.shader, nir_var_shader_out, glsl_uint_type(), "out_c");
         out_c->data.location = FRAG_RESULT_COLOR;
         nir_store_var(&fs, out_c, nir_load_view_index(&fs), 0x1);
         pco_data fs_data = { .common.multiview = true };
         test_check(pco_nir_link_multiview(vs.shader, fs.shader, &fs_data),
                    "multiview links when VAR31 occupied and VAR0 free");
         test_check(fs_data.fs.view_index_slot == VARYING_SLOT_VAR0,
                    "multiview picks free VAR0 instead of overflowing past VAR31");
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_mv_multislot");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_mv_multislot");
         nir_variable *arr = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_vec4_type(), 4, 0), "arr");
         arr->data.location = VARYING_SLOT_VAR0;
         nir_variable *fs_v4 = nir_variable_create(
            fs.shader, nir_var_shader_in, glsl_vec4_type(), "fs_v4");
         fs_v4->data.location = VARYING_SLOT_VAR0 + 4;
         pco_data fs_data = { .common.multiview = true };
         test_check(pco_nir_link_multiview(vs.shader, fs.shader, &fs_data),
                    "multiview links with vec4[4] at VAR0 and consumer VAR4");
         test_check(fs_data.fs.view_index_slot == VARYING_SLOT_VAR0 + 5,
                    "multiview skips producer vec4[4] and consumer VAR4");
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_mv_full");
         nir_builder fs = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
            "fs_mv_full");
         for (unsigned i = 0; i < MAX_VARYING; i++) {
            nir_variable *v = nir_variable_create(
               vs.shader, nir_var_shader_out, glsl_vec4_type(), "v");
            v->data.location = VARYING_SLOT_VAR0 + i;
         }
         pco_data fs_data = { .common.multiview = true };
         test_check(!pco_nir_link_multiview(vs.shader, fs.shader, &fs_data),
                    "multiview fails cleanly when all 32 generic varying slots are occupied");
         test_check(fs_data.fs.view_index_slot < VARYING_SLOT_MAX,
                    "multiview leaves view_index_slot < VARYING_SLOT_MAX");
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "multiview full case emits no output >= VARYING_SLOT_MAX");
         }
         ralloc_free(vs.shader);
         ralloc_free(fs.shader);
      }

      /* Case 7: VS-only (consumer == NULL) with xfb_info == NULL must not
       * dereference producer->xfb_info and must skip cloning entirely.
       */
      {
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_clip_no_consumer_no_xfb");
         nir_variable *clip_out = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_float_type(), 2, 0), "clip_out");
         clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
         clip_out->data.compact = true;
         for (unsigned i = 0; i < 2; i++) {
            nir_deref_instr *d = nir_build_deref_array_imm(
               &vs, nir_build_deref_var(&vs, clip_out), i);
            nir_store_deref(&vs, d, nir_imm_float(&vs, (float)i), 0x1);
         }
         vs.shader->info.clip_distance_array_size = 2;
         vs.shader->xfb_info = NULL;

         bool linked = pco_nir_link_clip_cull_vars(vs.shader, NULL);
         test_check(!linked,
                    "clip_cull skips cloning when consumer == NULL and xfb_info == NULL");
         unsigned out_count = 0;
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var == clip_out,
                       "clip_cull creates no clone varying without consumer or xfb_info");
            out_count++;
         }
         test_check(out_count == 1,
                    "clip_cull leaves producer outputs unchanged without consumer or xfb_info");
         nir_validate_shader(vs.shader, "vs_clip_no_consumer_no_xfb");
         ralloc_free(vs.shader);
      }

      /* Case 8: pco_nir_point_size_xfb() must allocate via
       * alloc_free_varying_slots() instead of max(location + 1).
       */
      {
         /* Subcase 8a: VAR31 occupied and VAR0 free -> picks VAR0. */
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_psiz_xfb_var31");
         nir_variable *v31 = nir_variable_create(
            vs.shader, nir_var_shader_out, glsl_vec4_type(), "v31");
         v31->data.location = VARYING_SLOT_VAR31;
         nir_store_output(&vs, nir_imm_float(&vs, 4.0f), nir_imm_int(&vs, 0),
                          .base = 0, .range = 1, .write_mask = 1,
                          .component = 0, .src_type = nir_type_float32,
                          .io_semantics = {
                             .location = VARYING_SLOT_PSIZ,
                             .num_slots = 1,
                          });
         nir_xfb_info *xfb = rzalloc_size(vs.shader, nir_xfb_info_size(1));
         xfb->output_count = 1;
         xfb->outputs[0] = (nir_xfb_output_info){
            .location = VARYING_SLOT_PSIZ,
            .component_mask = 0x1,
         };
         vs.shader->xfb_info = xfb;

         bool progress = pco_nir_point_size_xfb(vs.shader);
         test_check(progress, "point_size_xfb succeeds when VAR31 occupied and VAR0 free");
         test_check(vs.shader->xfb_info->outputs[0].location == VARYING_SLOT_VAR0,
                    "point_size_xfb picks free VAR0 instead of overflowing past VAR31");
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "point_size_xfb emits no output >= VARYING_SLOT_MAX");
         }
         nir_validate_shader(vs.shader, "vs_psiz_xfb_var31");
         ralloc_free(vs.shader);
      }
      {
         /* Subcase 8b: multi-slot vec4[4] at VAR0 -> picks VAR4. */
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_psiz_xfb_multislot");
         nir_variable *arr = nir_variable_create(
            vs.shader, nir_var_shader_out,
            glsl_array_type(glsl_vec4_type(), 4, 0), "arr");
         arr->data.location = VARYING_SLOT_VAR0;
         nir_store_output(&vs, nir_imm_float(&vs, 2.0f), nir_imm_int(&vs, 0),
                          .base = 0, .range = 1, .write_mask = 1,
                          .component = 0, .src_type = nir_type_float32,
                          .io_semantics = {
                             .location = VARYING_SLOT_PSIZ,
                             .num_slots = 1,
                          });
         nir_xfb_info *xfb = rzalloc_size(vs.shader, nir_xfb_info_size(1));
         xfb->output_count = 1;
         xfb->outputs[0] = (nir_xfb_output_info){
            .location = VARYING_SLOT_PSIZ,
            .component_mask = 0x1,
         };
         vs.shader->xfb_info = xfb;

         bool progress = pco_nir_point_size_xfb(vs.shader);
         test_check(progress, "point_size_xfb succeeds alongside vec4[4] at VAR0");
         test_check(vs.shader->xfb_info->outputs[0].location == VARYING_SLOT_VAR0 + 4,
                    "point_size_xfb does not overlap vec4[4] at VAR0..VAR3");
         nir_validate_shader(vs.shader, "vs_psiz_xfb_multislot");
         ralloc_free(vs.shader);
      }
      {
         /* Subcase 8c: all 32 generic varying slots occupied -> fails cleanly. */
         nir_builder vs = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
            "vs_psiz_xfb_full");
         for (unsigned i = 0; i < MAX_VARYING; i++) {
            nir_variable *v = nir_variable_create(
               vs.shader, nir_var_shader_out, glsl_vec4_type(), "v");
            v->data.location = VARYING_SLOT_VAR0 + i;
         }
         nir_store_output(&vs, nir_imm_float(&vs, 3.0f), nir_imm_int(&vs, 0),
                          .base = 0, .range = 1, .write_mask = 1,
                          .component = 0, .src_type = nir_type_float32,
                          .io_semantics = {
                             .location = VARYING_SLOT_PSIZ,
                             .num_slots = 1,
                          });
         nir_xfb_info *xfb = rzalloc_size(vs.shader, nir_xfb_info_size(1));
         xfb->output_count = 1;
         xfb->outputs[0] = (nir_xfb_output_info){
            .location = VARYING_SLOT_PSIZ,
            .component_mask = 0x1,
         };
         vs.shader->xfb_info = xfb;

         bool progress = pco_nir_point_size_xfb(vs.shader);
         test_check(!progress,
                    "point_size_xfb returns false when all 32 generic varying slots are occupied");
         test_check(vs.shader->xfb_info->outputs[0].location == VARYING_SLOT_PSIZ,
                    "point_size_xfb leaves xfb location untouched when no slot is free");
         nir_foreach_shader_out_variable (var, vs.shader) {
            test_check(var->data.location < VARYING_SLOT_MAX,
                       "point_size_xfb full case emits no output >= VARYING_SLOT_MAX");
         }
         nir_validate_shader(vs.shader, "vs_psiz_xfb_full");
         ralloc_free(vs.shader);
      }
   }

   /* Regression: clone_clip_cull_stores() and swap_clip_cull_load() run in
    * pco_link_nir() before nir_lower_explicit_io(), when UBO/SSBO/BDA
    * accesses are still nir_deref_type_cast -> nir_deref_type_array chains
    * whose nir_deref_instr_get_variable() returns NULL. Also verify non-I/O
    * array variables whose data.location collides with VARYING_SLOT_CLIP_DIST0
    * are ignored and real gl_ClipDistance accesses still link cleanly.
    */
   {
      nir_builder vs = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, pco_ctx_nir_options(volcanic_ctx),
         "vs_clip_cast_array_deref");
      nir_builder fs = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
         "fs_clip_cast_array_deref");

      nir_variable *clip_out = nir_variable_create(
         vs.shader, nir_var_shader_out,
         glsl_array_type(glsl_float_type(), 4, 0), "clip_out");
      clip_out->data.location = VARYING_SLOT_CLIP_DIST0;
      clip_out->data.compact = true;
      nir_def *vid_f = nir_u2f32(&vs, nir_load_vertex_id(&vs));
      for (unsigned i = 0; i < 4; i++) {
         nir_deref_instr *d = nir_build_deref_array_imm(
            &vs, nir_build_deref_var(&vs, clip_out), i);
         nir_store_deref(&vs, d, nir_fadd_imm(&vs, vid_f, (float)i), 0x1);
      }
      vs.shader->info.clip_distance_array_size = 4;

      /* SSBO cast -> array store_deref in VS (var == NULL). */
      nir_def *ssbo_desc = nir_load_vulkan_descriptor(
         &vs, 2, 32,
         nir_vulkan_resource_index(&vs, 2, 32, nir_imm_int(&vs, 0),
                                   .desc_set = 0, .binding = 0,
                                   .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      nir_deref_instr *ssbo_cast = nir_build_deref_cast(
         &vs, ssbo_desc, nir_var_mem_ssbo,
         glsl_array_type(glsl_float_type(), 4, 4), 4);
      nir_deref_instr *ssbo_elem = nir_build_deref_array_imm(&vs, ssbo_cast, 1);
      nir_store_deref(&vs, ssbo_elem, nir_imm_float(&vs, 2.0f), 0x1);

      nir_variable *clip_in = nir_variable_create(
         fs.shader, nir_var_shader_in,
         glsl_array_type(glsl_float_type(), 4, 0), "clip_in");
      clip_in->data.location = VARYING_SLOT_CLIP_DIST0;
      clip_in->data.compact = true;
      nir_def *sum = nir_imm_float(&fs, 0.0f);
      for (unsigned i = 0; i < 4; i++) {
         nir_deref_instr *d = nir_build_deref_array_imm(
            &fs, nir_build_deref_var(&fs, clip_in), i);
         sum = nir_fadd(&fs, sum, nir_load_deref(&fs, d));
      }
      fs.shader->info.clip_distance_array_size = 4;

      /* UBO cast -> array load_deref in FS (var == NULL). */
      nir_def *ubo_desc = nir_load_vulkan_descriptor(
         &fs, 2, 32,
         nir_vulkan_resource_index(&fs, 2, 32, nir_imm_int(&fs, 0),
                                   .desc_set = 0, .binding = 1,
                                   .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER),
         .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
      nir_deref_instr *ubo_cast = nir_build_deref_cast(
         &fs, ubo_desc, nir_var_mem_ubo,
         glsl_array_type(glsl_float_type(), 4, 4), 4);
      nir_deref_instr *ubo_elem = nir_build_deref_array_imm(&fs, ubo_cast, 2);
      sum = nir_fadd(&fs, sum, nir_load_deref(&fs, ubo_elem));

      /* Non-I/O function_temp array must be ignored even if data.location
       * happens to equal VARYING_SLOT_CLIP_DIST0.
       */
      nir_variable *tmp_arr = nir_local_variable_create(
         nir_shader_get_entrypoint(fs.shader),
         glsl_array_type(glsl_float_type(), 4, 0), "tmp_arr");
      tmp_arr->data.location = VARYING_SLOT_CLIP_DIST0;
      nir_deref_instr *tmp_elem = nir_build_deref_array_imm(
         &fs, nir_build_deref_var(&fs, tmp_arr), 0);
      nir_store_deref(&fs, tmp_elem, nir_imm_float(&fs, 3.0f), 0x1);
      sum = nir_fadd(&fs, sum, nir_load_deref(&fs, tmp_elem));

      nir_variable *col = nir_variable_create(
         fs.shader, nir_var_shader_out, glsl_vec4_type(), "col");
      col->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fs, col, nir_vec4(&fs, sum, sum, sum, sum), 0xf);

      nir_validate_shader(vs.shader, "clip_cast_array_deref pre-link vs");
      nir_validate_shader(fs.shader, "clip_cast_array_deref pre-link fs");

      pco_data vs_data = { 0 }, fs_data = { 0 };
      pco_link_nir(volcanic_ctx, vs.shader, fs.shader, &vs_data, &fs_data);

      nir_validate_shader(vs.shader, "clip_cast_array_deref linked vs");
      nir_validate_shader(fs.shader, "clip_cast_array_deref linked fs");

      /* Confirm gl_ClipDistance clone varying survived link in VS and FS. */
      bool found_vs_clone = false, found_fs_clone = false;
      nir_foreach_shader_out_variable (var, vs.shader) {
         if (var->data.location >= VARYING_SLOT_VAR0 &&
             var->data.location < VARYING_SLOT_MAX)
            found_vs_clone = true;
      }
      nir_foreach_shader_in_variable (var, fs.shader) {
         if (var->data.location >= VARYING_SLOT_VAR0 &&
             var->data.location < VARYING_SLOT_MAX)
            found_fs_clone = true;
      }
      test_check(found_vs_clone,
                 "clip_cast_array_deref cloned gl_ClipDistance out in VS");
      test_check(found_fs_clone,
                 "clip_cast_array_deref cloned gl_ClipDistance in in FS");

      ralloc_free(vs.shader);
      ralloc_free(fs.shader);
   }

   /* Volcanic MSAA sample-rate gl_FragCoord.xy: PCO_SR_X_S/Y_S map to hardware
    * POSITIONSAMPLE.{x,y} (SR 28/30) while PCO_SR_X_P/Y_P remain on PIX_{X,Y}
    * (SR 33/35), and PCO_OP_UBFE extracts fs_meta[26] via shift+mask (sh_c=2
    * with amt in src0, val in src1) rather than (val & off) >> val.
    */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, pco_ctx_nir_options(volcanic_ctx),
         "volcanic_fragcoord_sample_sr");
      b.shader->info.internal = false;
      b.shader->info.fs.uses_sample_shading = true;

      nir_variable *out_c = nir_variable_create(
         b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_def *fc = nir_load_frag_coord(&b);
      nir_store_var(&b, out_c, fc, 0xf);

      pco_shader *sh = compile_volcanic_tex_test_fs(
         volcanic_ctx, &b, mem_ctx, 4U, true, true);
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
      bool saw_pix_x = false, saw_pix_y = false;
      bool saw_sample_x = false, saw_sample_y = false;
      bool saw_ubfe_lsr_26 = false;
      uint32_t slot_val[16] = { 0 };
      bool slot_valid[16] = { false };
      uint32_t temp_val[256] = { 0 };
      bool temp_valid[256] = { false };

      for (unsigned w = 0, len; w < count; w += len) {
         len = pco_volcanic_packet_len(words + w, count - w);
         struct pco_volcanic_ctrl cv;
         struct pco_volcanic_mov mv;
         struct pco_volcanic_fop fv;
         struct pco_volcanic_int iv;
         struct pco_volcanic_bit bv;
         if (pco_volcanic_decode_ctrl(words + w, len, &cv, NULL) &&
             cv.op == PCO_VOLCANIC_CTRL_LIMM && cv.dst < 16U) {
            slot_val[cv.dst] = cv.imm;
            slot_valid[cv.dst] = true;
         }
         struct pco_volcanic_reg sr_srcs[4] = { 0 };
         unsigned n_sr = 0U;
         if (pco_volcanic_decode_mov(words + w, len, &mv, NULL)) {
            sr_srcs[n_sr++] = mv.src;
            if (mv.dst.bank == PCO_VOLCANIC_BANK_TEMP && mv.dst.index < 256U) {
               if (mv.src.bank == PCO_VOLCANIC_BANK_SLOT && mv.src.index < 16U &&
                   slot_valid[mv.src.index]) {
                  temp_val[mv.dst.index] = slot_val[mv.src.index];
                  temp_valid[mv.dst.index] = true;
               } else if (mv.src.bank == PCO_VOLCANIC_BANK_SC &&
                          mv.src.index < PCO_VOLCANIC_SC_COUNT) {
                  temp_val[mv.dst.index] = pco_volcanic_sc_table[mv.src.index];
                  temp_valid[mv.dst.index] = true;
               }
            }
         } else if (pco_volcanic_decode_fop(words + w, len, &fv, NULL)) {
            sr_srcs[n_sr++] = fv.src0;
            sr_srcs[n_sr++] = fv.src1;
            sr_srcs[n_sr++] = fv.src2;
         } else if (pco_volcanic_decode_int(words + w, len, &iv, NULL)) {
            sr_srcs[n_sr++] = iv.src0;
            sr_srcs[n_sr++] = iv.src1;
            if (iv.alu_mode == PCO_VOLCANIC_INT_MODE_ALU &&
                iv.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                iv.src1.bank == PCO_VOLCANIC_BANK_SC && iv.src1.index == 0U &&
                iv.dst0.bank == PCO_VOLCANIC_BANK_TEMP && iv.dst0.index < 256U) {
               if (iv.src0.bank == PCO_VOLCANIC_BANK_SLOT && iv.src0.index < 16U &&
                   slot_valid[iv.src0.index]) {
                  temp_val[iv.dst0.index] = slot_val[iv.src0.index];
                  temp_valid[iv.dst0.index] = true;
               } else if (iv.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                          iv.src0.index < 256U && temp_valid[iv.src0.index]) {
                  temp_val[iv.dst0.index] = temp_val[iv.src0.index];
                  temp_valid[iv.dst0.index] = true;
               }
            }
         } else if (pco_volcanic_decode_bit(words + w, len, &bv, NULL)) {
            sr_srcs[n_sr++] = bv.src0;
            sr_srcs[n_sr++] = bv.src1;
            if (bv.sh_c == 0U && bv.src_sel == 2U && bv.lut == 0xccccU &&
                bv.dst0.bank == PCO_VOLCANIC_BANK_TEMP && bv.dst0.index < 256U) {
               if (bv.src1.bank == PCO_VOLCANIC_BANK_SLOT && bv.src1.index < 16U &&
                   slot_valid[bv.src1.index]) {
                  temp_val[bv.dst0.index] = slot_val[bv.src1.index];
                  temp_valid[bv.dst0.index] = true;
               } else if (bv.src1.bank == PCO_VOLCANIC_BANK_SC &&
                          bv.src1.index < PCO_VOLCANIC_SC_COUNT) {
                  temp_val[bv.dst0.index] = pco_volcanic_sc_table[bv.src1.index];
                  temp_valid[bv.dst0.index] = true;
               }
            }
            if (bv.sh_c == 2U && bv.mask_mode == 4U) {
               const bool is_sc_26 =
                  bv.src0.bank == PCO_VOLCANIC_BANK_SC &&
                  bv.src0.index < PCO_VOLCANIC_SC_COUNT &&
                  pco_volcanic_sc_table[bv.src0.index] == PVR_FS_META_SAMPLE_SHADING;
               const bool is_slot_26 =
                  bv.src0.bank == PCO_VOLCANIC_BANK_SLOT &&
                  bv.src0.index < 16U && slot_valid[bv.src0.index] &&
                  slot_val[bv.src0.index] == PVR_FS_META_SAMPLE_SHADING;
               const bool is_temp_26 =
                  bv.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                  bv.src0.index < 256U && temp_valid[bv.src0.index] &&
                  temp_val[bv.src0.index] == PVR_FS_META_SAMPLE_SHADING;
               if (is_sc_26 || is_slot_26 || is_temp_26)
                  saw_ubfe_lsr_26 = true;
            }
         }
         for (unsigned i = 0; i < n_sr; i++) {
            if (sr_srcs[i].bank != PCO_VOLCANIC_BANK_SR)
               continue;
            if (sr_srcs[i].index == PCO_VOLCANIC_SR_PIX_X)
               saw_pix_x = true;
            if (sr_srcs[i].index == PCO_VOLCANIC_SR_PIX_Y)
               saw_pix_y = true;
            if (sr_srcs[i].index == PCO_VOLCANIC_SR_POS_SAMPLE_X)
               saw_sample_x = true;
            if (sr_srcs[i].index == PCO_VOLCANIC_SR_POS_SAMPLE_Y)
               saw_sample_y = true;
         }
      }
      test_check(saw_pix_x && saw_pix_y,
                 "FragCoord pixel path emits SR_PIX_X/Y (33/35)");
      test_check(saw_sample_x && saw_sample_y,
                 "FragCoord sample path emits SR_POS_SAMPLE_X/Y (28/30)");
      test_check(saw_ubfe_lsr_26,
                 "fs_is_single_sampled_meta UBFE shifts by 26 in src0");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* Volcanic DXT-48-1536 (CSF5) and CXTP-48-1536 (CSF4): FOP.FMAD F16X2.F16X2 -> F32 two-way dot2 */
   {
      /* 1. Exact encode/decode round-trip: i0.f32 = dot2(r16.x2, r8.x2) + r0.f32 */
      const uint32_t spec_words[3] = { 0x24048729U, 0x00400908U, 0x80030400U };
      struct pco_volcanic_fop dec;
      unsigned dlen = 0;
      test_check(pco_volcanic_decode_fop(spec_words, 3, &dec, &dlen) && dlen == 3,
                 "decode FOP.FMAD dot2 spec vector");
      test_check(dec.op == PCO_VOLCANIC_FOP_FMAD &&
                 dec.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL && dec.dst0.index == 0 &&
                 dec.src0.bank == PCO_VOLCANIC_BANK_TEMP && dec.src0.index == 16 &&
                 dec.src1.bank == PCO_VOLCANIC_BANK_TEMP && dec.src1.index == 8 &&
                 dec.src2.bank == PCO_VOLCANIC_BANK_TEMP && dec.src2.index == 0 &&
                 dec.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
                 dec.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                 dec.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                 dec.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32,
                 "FOP.FMAD dot2 decoded fields match spec");
      uint32_t enc_words[4] = { 0 };
      unsigned elen = pco_volcanic_encode_fop(&dec, enc_words);
      test_check(elen == 3 &&
                 enc_words[0] == spec_words[0] &&
                 enc_words[1] == spec_words[1] &&
                 enc_words[2] == spec_words[2],
                 "FOP.FMAD dot2 re-encode matches 24048729 00400908 80030400");

      /* 2. End-to-end NIR -> Volcanic binary folding tests */
      enum dot2_case {
         DOT2_LO_THEN_HI,
         DOT2_HI_THEN_LO_EXACT,
         DOT2_LO_THEN_HI_EXACT,
         DOT2_FADD_FMUL,
         DOT2_DISABLED_ENV,
         DOT2_CXTP_ENABLED,
         DOT2_CXTP_DISABLED_ENV,
      };
      struct pvr_device_info cxtp_info;
      struct pvr_device_runtime_info cxtp_rt = runtime_info;
      test_check(pvr_device_info_init(&cxtp_info, PVR_BVNC_PACK(70, 3, 2448, 1042)) == 0,
                 "pvr_device_info_init(cxtp dot2) == 0");
      pco_ctx *cxtp_ctx = pco_ctx_create(&cxtp_info, &cxtp_rt, NULL);
      test_check(cxtp_ctx != NULL, "pco_ctx_create(cxtp dot2)");

      for (unsigned tc = 0; tc <= DOT2_CXTP_DISABLED_ENV; tc++) {
         if (tc == DOT2_DISABLED_ENV || tc == DOT2_CXTP_DISABLED_ENV)
            assert(setenv("PVR_VOLCANIC_FMAD_DOT2", "0", 1) == 0);
         else
            assert(unsetenv("PVR_VOLCANIC_FMAD_DOT2") == 0);

         pco_ctx *tctx = (tc == DOT2_CXTP_ENABLED || tc == DOT2_CXTP_DISABLED_ENV) ?
                         cxtp_ctx : volcanic_ctx;
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                         pco_ctx_nir_options(tctx),
                                                         "volcanic_fmad_dot2");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
         nir_def *lane = nir_load_local_invocation_index(&b);
         nir_def *off = nir_ishl_imm(&b, lane, 2);
         nir_def *in0 = nir_load_global_2x32(&b, 1, 32,
            nir_vec2(&b, off, nir_imm_int(&b, 0)), .align_mul = 4);
         nir_def *in1 = nir_load_global_2x32(&b, 1, 32,
            nir_vec2(&b, off, nir_imm_int(&b, 1)), .align_mul = 4);
         nir_def *acc = nir_load_global_2x32(&b, 1, 32,
            nir_vec2(&b, off, nir_imm_int(&b, 2)), .align_mul = 4);
         nir_def *a_lo = nir_f2f32(&b, nir_u2u16(&b, in0));
         nir_def *a_hi = nir_f2f32(&b, nir_u2u16(&b, nir_ushr_imm(&b, in0, 16)));
         nir_def *b_lo = nir_f2f32(&b, nir_u2u16(&b, in1));
         nir_def *b_hi = nir_f2f32(&b, nir_u2u16(&b, nir_ushr_imm(&b, in1, 16)));
         nir_def *res;
         if (tc == DOT2_FADD_FMUL) {
            nir_def *p0 = nir_fmul(&b, a_lo, b_lo);
            nir_def *p1 = nir_fmul(&b, a_hi, b_hi);
            res = nir_fadd(&b, p0, p1);
         } else if (tc == DOT2_HI_THEN_LO_EXACT) {
            b.fp_math_ctrl = nir_fp_exact;
            nir_def *t = nir_ffma(&b, a_hi, b_hi, acc);
            res = nir_ffma(&b, a_lo, b_lo, t);
            b.fp_math_ctrl = nir_fp_fast_math;
         } else if (tc == DOT2_LO_THEN_HI_EXACT) {
            b.fp_math_ctrl = nir_fp_exact;
            nir_def *t = nir_ffma(&b, a_lo, b_lo, acc);
            res = nir_ffma(&b, a_hi, b_hi, t);
            b.fp_math_ctrl = nir_fp_fast_math;
         } else {
            nir_def *t = nir_ffma(&b, a_lo, b_lo, acc);
            res = nir_ffma(&b, a_hi, b_hi, t);
         }
         nir_store_global_2x32(&b, res, nir_vec2(&b, off, nir_imm_int(&b, 3)),
                               .write_mask = 1, .align_mul = 4);

         pco_data d = { 0 };
         pco_shader *sh = compile_compute_end_to_end(tctx, b.shader, &d, mem_ctx);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "volcanic_fmad_dot2 compile OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         unsigned dot2_cnt = 0, fmad_cnt = 0;
         bool dot2_sc0 = false;
         for (unsigned i = 0, len; i < count; i += len) {
            len = pco_volcanic_packet_len(words + i, count - i);
            test_check(len && i + len <= count, "volcanic_fmad_dot2 packet len");
            struct pco_volcanic_fop fop;
            if (pco_volcanic_decode_fop(words + i, len, &fop, NULL) &&
                fop.op == PCO_VOLCANIC_FOP_FMAD) {
               fmad_cnt++;
               if (fop.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
                   fop.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                   fop.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                   fop.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32) {
                  dot2_cnt++;
                  if (fop.src2.bank == PCO_VOLCANIC_BANK_SC && fop.src2.index == 0)
                     dot2_sc0 = true;
               }
            }
         }
         bool expect_fold = (tc == DOT2_LO_THEN_HI ||
                             tc == DOT2_HI_THEN_LO_EXACT ||
                             tc == DOT2_FADD_FMUL ||
                             tc == DOT2_CXTP_ENABLED);
         if (expect_fold) {
            test_check(dot2_cnt == 1 && fmad_cnt == 1,
                       "volcanic_fmad_dot2 folds to single FOP.FMAD dot2");
            if (tc == DOT2_FADD_FMUL)
               test_check(dot2_sc0, "volcanic_fmad_dot2 fadd(fmul,fmul) uses sc0");
         } else {
            test_check(dot2_cnt == 0 && fmad_cnt >= 1,
                       "volcanic_fmad_dot2 respects exact/env/device gates");
         }
         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
      assert(unsetenv("PVR_VOLCANIC_FMAD_DOT2") == 0);
      ralloc_free(cxtp_ctx);
   }

   /* Volcanic PCO_OP_IBFE: replace broken legacy BIT(sh_c=5) encoding with
    * verified sign-extending BIT LSL+ASR lowering (const fast paths +
    * branchless predicate-free dynamic path).
    */
   {
      struct ibfe_case {
         const char *name;
         bool is_const;
         uint32_t off;
         uint32_t width;
         bool expect_lsl;
         bool expect_asr;
         bool expect_lsr;
      };
      const struct ibfe_case cases[] = {
         { "dynamic", false, 0, 0, true, true, true },
         { "const_w0", true, 4, 0, false, false, false },
         { "const_off32", true, 32, 4, false, false, false },
         { "const_w32", true, 0, 32, false, false, false },
         { "const_sum32", true, 16, 16, false, true, false },
         { "const_sum_gt32", true, 28, 8, false, true, false },
         { "const_mid", true, 8, 8, true, true, false },
         { "const_lsb1", true, 0, 1, true, true, false },
         { "const_msb1", true, 31, 1, false, true, false },
      };

      for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
         const struct ibfe_case *tc = &cases[i];
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
            "volcanic_ibfe_%s", tc->name);
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *idx = nir_channel(&b, gid, 0);
         nir_def *byte_off = nir_ishl_imm(&b, idx, 2);
         nir_def *val_addr = nir_vec2(&b, byte_off, nir_imm_int(&b, 1));
         nir_def *val = nir_load_global_2x32(&b, 1, 32, val_addr, .align_mul = 4);
         nir_def *off_def;
         nir_def *wid_def;
         if (tc->is_const) {
            off_def = nir_imm_int(&b, tc->off);
            wid_def = nir_imm_int(&b, tc->width);
         } else {
            nir_def *off_addr = nir_vec2(&b, byte_off, nir_imm_int(&b, 2));
            nir_def *wid_addr = nir_vec2(&b, byte_off, nir_imm_int(&b, 3));
            off_def = nir_load_global_2x32(&b, 1, 32, off_addr, .align_mul = 4);
            wid_def = nir_load_global_2x32(&b, 1, 32, wid_addr, .align_mul = 4);
         }
         nir_def *res = nir_ibitfield_extract(&b, val, off_def, wid_def);
         nir_store_global_2x32(&b, res, nir_vec2(&b, byte_off, nir_imm_int(&b, 4)),
                               .write_mask = 1, .align_mul = 4);

         pco_data d = { 0 };
         pco_shader *sh = compile_compute_end_to_end(volcanic_ctx, b.shader, &d, mem_ctx);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "volcanic_ibfe compile OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         bool saw_legacy_shc5 = false;
         bool saw_lsl = false, saw_asr = false, saw_lsr = false;
         for (unsigned w = 0, len; w < count; w += len) {
            len = pco_volcanic_packet_len(words + w, count - w);
            test_check(len && w + len <= count, "volcanic_ibfe packet len");
            struct pco_volcanic_bit bv;
            if (pco_volcanic_decode_bit(words + w, len, &bv, NULL)) {
               if (bv.sh_c == 5U)
                  saw_legacy_shc5 = true;
               if (bv.sh_c == 0U && bv.src_sel == 2U && bv.lut == 0xccccU &&
                   !bv.mask_en &&
                   !(bv.src0.bank == PCO_VOLCANIC_BANK_SC &&
                     bv.src0.index == 0U))
                  saw_lsl = true;
               if (bv.sh_c == 3U && bv.mask_mode == 4U && bv.lut == 0xaaaaU)
                  saw_asr = true;
               if (bv.sh_c == 2U && bv.mask_mode == 4U && bv.lut == 0xaaaaU)
                  saw_lsr = true;
            }
         }
         test_check(!saw_legacy_shc5, "volcanic_ibfe never emits legacy BIT sh_c=5");
         /* Note: Volcanic sets lower_bitfield_extract=true in pco_nir.c, so
          * NIR-level ibitfield_extract lowers before PCO_OP_IBFE. Direct
          * PCO_OP_IBFE emission (const + dynamic) is verified below.
          */
         (void)saw_lsl;
         (void)saw_asr;
         (void)saw_lsr;
         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
   }

   /* Direct PCO_OP_IBFE IR check (bypassing NIR lowering and constant
    * folding/poison): verifies const fast paths (width=0, width=32,
    * offset>=32, offset+width>=32, mid/lsb1/msb1), dynamic path (including
    * dst aliasing s0/s1/s2), zero legacy BIT(sh_c=5), and executes the
    * decoded Volcanic packet stream on a software reference model across
    * every (off, width) in 0..32 x 0..32 plus OOB values.
    */
   {
      struct pco_ibfe_case {
         const char *name;
         bool is_const;
         uint32_t off;
         uint32_t width;
         unsigned dst_reg;
         unsigned val_reg;
         unsigned off_reg;
         unsigned wid_reg;
         bool expect_lsl;
         bool expect_asr;
         bool expect_lsr;
      };
      const struct pco_ibfe_case pcases[] = {
         { "const_w0",       true,  4U,  0U, 1U, 0U, 0U, 0U, false, false, false },
         { "const_off32",    true, 32U,  4U, 1U, 0U, 0U, 0U, false, false, false },
         { "const_w32",      true,  0U, 32U, 1U, 0U, 0U, 0U, false, false, false },
         { "const_sum32",    true, 16U, 16U, 1U, 0U, 0U, 0U, false, true,  false },
         { "const_sum_gt32", true, 28U,  8U, 1U, 0U, 0U, 0U, false, true,  false },
         { "const_mid",      true,  8U,  8U, 1U, 0U, 0U, 0U, true,  true,  false },
         { "const_lsb1",     true,  0U,  1U, 1U, 0U, 0U, 0U, true,  true,  false },
         { "const_msb1",     true, 31U,  1U, 1U, 0U, 0U, 0U, false, true,  false },
         { "const_alias",    true,  8U,  8U, 0U, 0U, 0U, 0U, true,  true,  false },
         { "dyn_distinct",  false,  0U,  0U, 3U, 0U, 1U, 2U, true,  true,  true  },
         { "dyn_alias_val", false,  0U,  0U, 0U, 0U, 1U, 2U, true,  true,  true  },
         { "dyn_alias_off", false,  0U,  0U, 1U, 0U, 1U, 2U, true,  true,  true  },
         { "dyn_alias_wid", false,  0U,  0U, 2U, 0U, 1U, 2U, true,  true,  true  },
      };
      static const uint32_t vals[] = {
         0x00000000U, 0xffffffffU, 0x80000000U, 0x7fffffffU,
         0x12345678U, 0xdeadbeefU, 0xf0e1d2c3U, 0xa5a55a5aU,
         0x00000080U, 0x00008000U, 0x00800000U, 0x55aa33ccU,
      };
      static const uint32_t extra_offs[] = { 33U, 40U, 63U, 64U, 0x80000000U, 0xffffffffU };
      static const uint32_t extra_wids[] = { 33U, 64U, 0xffffffffU };

      for (unsigned i = 0; i < ARRAY_SIZE(pcases); i++) {
         const struct pco_ibfe_case *tc = &pcases[i];
         void *mem_ctx = ralloc_context(NULL);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, pco_ctx_nir_options(volcanic_ctx),
            "volcanic_pco_ibfe_%s", tc->name);
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         pco_data d = { 0 };
         init_compute_pco_data(&d, b.shader);
         d.cs.workgroup_size[0] = 64;
         d.cs.workgroup_size[1] = 1;
         d.cs.workgroup_size[2] = 1;
         d.common.temps = 4U;
         pco_shader *sh = pco_trans_nir(volcanic_ctx, b.shader, &d, mem_ctx);
         pco_func *func = pco_entrypoint(sh);
         pco_block *blk = pco_func_first_block(func);
         pco_builder pb = pco_builder_create(func, pco_cursor_before_block(blk));
         pco_ref dst = pco_ref_hwreg(tc->dst_reg, PCO_REG_CLASS_TEMP);
         pco_ref val = pco_ref_hwreg(tc->val_reg, PCO_REG_CLASS_TEMP);
         pco_ref off = tc->is_const ? pco_ref_imm32(tc->off)
                                    : pco_ref_hwreg(tc->off_reg, PCO_REG_CLASS_TEMP);
         pco_ref wid = tc->is_const ? pco_ref_imm32(tc->width)
                                    : pco_ref_hwreg(tc->wid_reg, PCO_REG_CLASS_TEMP);
         pco_ibfe(&pb, dst, val, off, wid);
         pco_encode_ir(volcanic_ctx, sh);
         test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                    "direct PCO_OP_IBFE encode OK");

         const uint32_t *words = pco_shader_binary_data(sh);
         unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
         bool saw_shc5 = false, saw_lsl = false, saw_asr = false, saw_lsr = false;
         bool saw_p0_write = false;
         for (unsigned w = 0, len; w < count; w += len) {
            len = pco_volcanic_packet_len(words + w, count - w);
            test_check(len && w + len <= count, "direct PCO_OP_IBFE packet len");
            struct pco_volcanic_bit bv;
            struct pco_volcanic_int iv;
            if (pco_volcanic_decode_bit(words + w, len, &bv, NULL)) {
               if (bv.sh_c == 5U)
                  saw_shc5 = true;
               if (bv.sh_c == 0U && bv.src_sel == 2U && bv.lut == 0xccccU &&
                   !bv.mask_en &&
                   !(bv.src0.bank == PCO_VOLCANIC_BANK_SC &&
                     bv.src0.index == 0U))
                  saw_lsl = true;
               if (bv.sh_c == 3U && bv.mask_mode == 4U && bv.lut == 0xaaaaU)
                  saw_asr = true;
               if (bv.sh_c == 2U && bv.mask_mode == 4U && bv.lut == 0xaaaaU)
                  saw_lsr = true;
               if (bv.dst0.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST ||
                   bv.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST)
                  saw_p0_write = true;
            } else if (pco_volcanic_decode_int(words + w, len, &iv, NULL)) {
               if (iv.pred_out_en)
                  saw_p0_write = true;
            }
         }
         test_check(!saw_shc5, "direct PCO_OP_IBFE never emits sh_c=5");
         test_check(!saw_p0_write, "direct PCO_OP_IBFE never clobbers P0");
         test_check(saw_lsl == tc->expect_lsl, "direct PCO_OP_IBFE LSL match");
         test_check(saw_asr == tc->expect_asr, "direct PCO_OP_IBFE ASR match");
         test_check(saw_lsr == tc->expect_lsr, "direct PCO_OP_IBFE LSR match");

         /* Simulate the emitted Volcanic instructions across the edge matrix. */
         unsigned n_offs = tc->is_const ? 1U : (33U + ARRAY_SIZE(extra_offs));
         unsigned n_wids = tc->is_const ? 1U : (33U + ARRAY_SIZE(extra_wids));
         for (unsigned vi = 0; vi < ARRAY_SIZE(vals); vi++) {
            for (unsigned oi = 0; oi < n_offs; oi++) {
               uint32_t o_val = tc->is_const ? tc->off
                              : (oi < 33U ? oi : extra_offs[oi - 33U]);
               for (unsigned wi = 0; wi < n_wids; wi++) {
                  uint32_t w_val = tc->is_const ? tc->width
                                 : (wi < 33U ? wi : extra_wids[wi - 33U]);
                  uint32_t temps[256] = { 0 };
                  uint32_t internals[8] = { 0 };
                  uint32_t shareds[512] = { 0 };
                  temps[tc->val_reg] = vals[vi];
                  if (!tc->is_const) {
                     temps[tc->off_reg] = o_val;
                     temps[tc->wid_reg] = w_val;
                  }
                  for (unsigned cp = 0; cp < sh->data.common.const_pool_count; cp++)
                     shareds[sh->data.common.const_pool_sh_start + cp] =
                        sh->data.common.const_pool[cp];

                  for (unsigned w = 0, len; w < count; w += len) {
                     len = pco_volcanic_packet_len(words + w, count - w);
                     struct pco_volcanic_bit bv;
                     struct pco_volcanic_int iv;
                     struct pco_volcanic_fop fv;
                     struct pco_volcanic_mov mv;
                     struct pco_volcanic_ctrl cv;
                     if (pco_volcanic_decode_ctrl(words + w, len, &cv, NULL)) {
                        if (cv.op == PCO_VOLCANIC_CTRL_END)
                           break;
                        continue;
                     }
                     if (pco_volcanic_decode_mov(words + w, len, &mv, NULL)) {
                        uint32_t sv = 0U;
                        if (mv.src.bank == PCO_VOLCANIC_BANK_TEMP) sv = temps[mv.src.index];
                        else if (mv.src.bank == PCO_VOLCANIC_BANK_SC) sv = pco_volcanic_sc_table[mv.src.index];
                        else if (mv.src.bank == PCO_VOLCANIC_BANK_SH) sv = shareds[mv.src.index];
                        else if (mv.src.bank == PCO_VOLCANIC_BANK_INTERNAL) sv = internals[mv.src.index];
                        if (mv.dst.bank == PCO_VOLCANIC_BANK_TEMP) temps[mv.dst.index] = sv;
                        else if (mv.dst.bank == PCO_VOLCANIC_BANK_INTERNAL) internals[mv.dst.index] = sv;
                     } else if (pco_volcanic_decode_fop(words + w, len, &fv, NULL)) {
                        uint32_t sv = 0U;
                        if (fv.src0.bank == PCO_VOLCANIC_BANK_TEMP) sv = temps[fv.src0.index];
                        else if (fv.src0.bank == PCO_VOLCANIC_BANK_SC) sv = pco_volcanic_sc_table[fv.src0.index];
                        else if (fv.src0.bank == PCO_VOLCANIC_BANK_SH) sv = shareds[fv.src0.index];
                        if (fv.op == PCO_VOLCANIC_FOP_FMOV &&
                            fv.dst0.bank == PCO_VOLCANIC_BANK_TEMP)
                           temps[fv.dst0.index] = sv;
                     } else if (pco_volcanic_decode_int(words + w, len, &iv, NULL)) {
                        uint32_t a = 0U, bb = 0U;
                        if (iv.src0.bank == PCO_VOLCANIC_BANK_TEMP) a = temps[iv.src0.index];
                        else if (iv.src0.bank == PCO_VOLCANIC_BANK_SC) a = pco_volcanic_sc_table[iv.src0.index];
                        else if (iv.src0.bank == PCO_VOLCANIC_BANK_SH) a = shareds[iv.src0.index];
                        else if (iv.src0.bank == PCO_VOLCANIC_BANK_INTERNAL) a = internals[iv.src0.index];
                        if (iv.src1.bank == PCO_VOLCANIC_BANK_TEMP) bb = temps[iv.src1.index];
                        else if (iv.src1.bank == PCO_VOLCANIC_BANK_SC) bb = pco_volcanic_sc_table[iv.src1.index];
                        else if (iv.src1.bank == PCO_VOLCANIC_BANK_SH) bb = shareds[iv.src1.index];
                        else if (iv.src1.bank == PCO_VOLCANIC_BANK_INTERNAL) bb = internals[iv.src1.index];
                        if (iv.src0_neg) a = 0U - a;
                        if (iv.src1_neg) bb = 0U - bb;
                        uint32_t r = a + bb;
                        if (iv.dst0.bank == PCO_VOLCANIC_BANK_TEMP) temps[iv.dst0.index] = r;
                        else if (iv.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL) internals[iv.dst0.index] = r;
                     } else if (pco_volcanic_decode_bit(words + w, len, &bv, NULL)) {
                        uint32_t s0v = 0U, s1v = 0U;
                        if (bv.src0.bank == PCO_VOLCANIC_BANK_TEMP) s0v = temps[bv.src0.index];
                        else if (bv.src0.bank == PCO_VOLCANIC_BANK_SC) s0v = pco_volcanic_sc_table[bv.src0.index];
                        else if (bv.src0.bank == PCO_VOLCANIC_BANK_SH) s0v = shareds[bv.src0.index];
                        else if (bv.src0.bank == PCO_VOLCANIC_BANK_INTERNAL) s0v = internals[bv.src0.index];
                        if (bv.src1.bank == PCO_VOLCANIC_BANK_TEMP) s1v = temps[bv.src1.index];
                        else if (bv.src1.bank == PCO_VOLCANIC_BANK_SC) s1v = pco_volcanic_sc_table[bv.src1.index];
                        else if (bv.src1.bank == PCO_VOLCANIC_BANK_SH) s1v = shareds[bv.src1.index];
                        else if (bv.src1.bank == PCO_VOLCANIC_BANK_INTERNAL) s1v = internals[bv.src1.index];
                        uint32_t in0 = (bv.mask_mode == 4U) ? s1v : s0v;
                        uint32_t in1 = (bv.src_sel == 2U) ? (s1v << (s0v & 31U)) : s1v;
                        uint32_t lut_out = 0U;
                        for (unsigned bit = 0; bit < 32U; bit++) {
                           unsigned idx = (((in0 >> bit) & 1U) << 0) |
                                          (((in1 >> bit) & 1U) << 1);
                           if ((bv.lut >> idx) & 1U)
                              lut_out |= (1U << bit);
                        }
                        uint32_t res = lut_out;
                        if (bv.sh_c == 2U)
                           res = lut_out >> (s0v & 31U);
                        else if (bv.sh_c == 3U)
                           res = (uint32_t)((int32_t)lut_out >> (s0v & 31U));
                        if (bv.dst0.bank == PCO_VOLCANIC_BANK_TEMP) temps[bv.dst0.index] = res;
                        else if (bv.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL) internals[bv.dst0.index] = res;
                     }
                  }

                  int32_t exp = 0;
                  if (w_val != 0U && o_val < 32U) {
                     uint32_t eff_w = MIN2(w_val, 32U - o_val);
                     uint32_t lsl = 32U - o_val - eff_w;
                     uint32_t asr = 32U - eff_w;
                     exp = ((int32_t)(vals[vi] << lsl)) >> asr;
                  }
                  if ((int32_t)temps[tc->dst_reg] != exp) {
                     fprintf(stderr,
                             "FAIL: direct PCO_OP_IBFE %s val=0x%08x off=0x%x wid=0x%x got=0x%08x exp=0x%08x\n",
                             tc->name, vals[vi], o_val, w_val, temps[tc->dst_reg], (uint32_t)exp);
                     test_check(false, "direct PCO_OP_IBFE simulated value match");
                  }
               }
            }
         }
         ralloc_free(b.shader);
         ralloc_free(mem_ctx);
      }
   }

   ralloc_free(volcanic_ctx);
   ralloc_free(rogue_ctx);

   printf("PASS: pvr_volcanic_compiler (FreeUSC ISA round-trip, real Volcanic compute+triangle binary emit, 128-wide subgroups, fail-closed [OPEN] ops)\n");
   return 0;
}
