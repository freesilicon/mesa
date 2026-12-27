/*
 * Copyright © 2026 FreeSilicon.org
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_uscgen_programs.h"
#include "pco_volcanic_isa.h"
#include "pvr_csb.h"
#include "pvr_device_info.h"
#include "pvr_formats.h"
#include "pvr_iface.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "volcanic/pvr_volcanic_csb.h"
#include "volcanic/pvr_volcanic_fbcdc.h"
#include "volcanic/pvr_volcanic_private.h"
#include "vk_format.h"

uint32_t pvr_get_pbe_accum_format_size_in_bytes(VkFormat vk_format)
{
   return vk_format_get_blocksize(vk_format);
}

static void test_check(bool cond, const char *expr)
{
   if (!cond) {
      fprintf(stderr, "FAIL: %s\n", expr);
      abort();
   }
}

static void init_compute_data(pco_data *data, const nir_shader *nir)
{
   bool uses_barriers = data->common.uses.barriers;
   memset(data, 0, sizeof(*data));
   data->common.uses.barriers = uses_barriers;

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
      data->common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = (pco_range){
         .start = 0U,
         .count = 1U,
      };
      data->common.vtxins = 1U;
   }

   if (nir->info.shared_size > 0U) {
      unsigned shared_dwords = DIV_ROUND_UP(nir->info.shared_size, 4U);
      data->cs.shmem = (pco_range){
         .start = 0U,
         .count = shared_dwords,
      };
      data->common.coeffs = shared_dwords;
   }

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_WORKGROUP_ID)) {
      data->common.sys_vals[SYSTEM_VALUE_WORKGROUP_ID] = (pco_range){
         .start = 0U,
         .count = 3U,
      };
      data->common.coeffs = MAX2(data->common.coeffs, 3U);
      data->common.shareds = MAX2(data->common.shareds, 8U);
   }

   if (uses_barriers)
      data->common.coeffs = MAX2(data->common.coeffs, 4U);

   data->cs.workgroup_size[0] = MAX2(nir->info.workgroup_size[0], 1U);
   data->cs.workgroup_size[1] = MAX2(nir->info.workgroup_size[1], 1U);
   data->cs.workgroup_size[2] = MAX2(nir->info.workgroup_size[2], 1U);
}

static void validate_volcanic_stream(const uint32_t *words, unsigned num_dwords)
{
   test_check(words != NULL && num_dwords > 0U, "stream non-empty");
   bool *is_boundary = calloc(num_dwords, sizeof(bool));
   test_check(is_boundary != NULL, "alloc boundary map");

   unsigned off = 0U;
   bool last_is_end = false;
   while (off < num_dwords) {
      is_boundary[off] = true;
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
      test_check(fam != PCO_VOLCANIC_FAM_INVALID, "valid packet family");
      unsigned len = pco_volcanic_packet_len(words + off, num_dwords - off);
      test_check(len >= 1U && len <= pco_volcanic_family_max_words(fam),
                 "valid packet len");
      test_check(off + len <= num_dwords, "packet within stream");
      last_is_end = false;

      if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl c = { 0 };
         unsigned dlen = 0U;
         test_check(pco_volcanic_decode_ctrl(words + off, len, &c, &dlen) &&
                       dlen == len,
                    "decode ctrl");
         if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
            test_check(c.dst < 4U, "CTRL.LIMM slot < 4");
            if (len >= 2U)
               test_check(c.bcc != 0U, "multi-word CTRL.LIMM sets bcc=1");
         }
         if (c.op == PCO_VOLCANIC_CTRL_END)
            last_is_end = true;
      }
      off += len;
   }
   test_check(off == num_dwords && last_is_end, "stream ends with CTRL.END");

   off = 0U;
   while (off < num_dwords) {
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[off]);
      unsigned len = pco_volcanic_packet_len(words + off, num_dwords - off);
      if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl c = { 0 };
         test_check(pco_volcanic_decode_ctrl(words + off, len, &c, NULL),
                    "decode ctrl pass 2");
         if (c.op == PCO_VOLCANIC_CTRL_BR) {
            int32_t rel = (int32_t)(c.imm << 2) >> 2;
            int32_t target = (int32_t)off + rel;
            test_check(target >= 0 && (unsigned)target < num_dwords &&
                          is_boundary[target],
                       "CTRL.BR target on instruction boundary");
         }
      }
      off += len;
   }

   free(is_boundary);
}

/* #60 invariant: async D0 operations (SMP/TAP/DMA) must drain via CTRL.NOP
 * before any ISA_COND alters execution mask / waterfall state.
 */
static void verify_d0_drained_before_cond(const uint32_t *words,
                                          unsigned num_dwords,
                                          const char *label)
{
   bool d0_pending = false;
   bool saw_smp = false;
   bool saw_cond = false;
   bool saw_drain = false;

   for (unsigned pos = 0U, len = 0U; pos < num_dwords; pos += len) {
      len = pco_volcanic_packet_len(words + pos, num_dwords - pos);
      test_check(len > 0U && pos + len <= num_dwords, label);
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[pos]);

      if (fam == PCO_VOLCANIC_FAM_SMP) {
         struct pco_volcanic_smp smp = { 0 };
         test_check(pco_volcanic_decode_smp(words + pos, len, &smp, NULL), label);
         saw_smp = true;
         d0_pending = true;
      } else if (fam == PCO_VOLCANIC_FAM_TAP) {
         d0_pending = true;
      } else if (fam == PCO_VOLCANIC_FAM_DMA) {
         struct pco_volcanic_dma dma = { 0 };
         test_check(pco_volcanic_decode_dma(words + pos, len, &dma, NULL), label);
         if (dma.op == PCO_VOLCANIC_DMA_LD || dma.op == PCO_VOLCANIC_DMA_ST)
            d0_pending = true;
      } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl ctrl = { 0 };
         test_check(pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL), label);
         if (ctrl.op == PCO_VOLCANIC_CTRL_NOP && ctrl.fence_set == 1U) {
            if (d0_pending)
               saw_drain = true;
            d0_pending = false;
         }
      } else if (fam == PCO_VOLCANIC_FAM_COND) {
         struct pco_volcanic_cond cond = { 0 };
         test_check(pco_volcanic_decode_cond(words + pos, len, &cond, NULL), label);
         saw_cond = true;
         test_check(!d0_pending,
                    "ISA_COND must not execute with pending undrained D0 op");
      }
   }
   test_check(saw_smp && saw_cond && saw_drain, label);
}

/* #63 invariant: track transitive Wait-Fence dependencies across non-CTRL ops
 * for all 16 SLOT registers and verify CTRL.LIMM rotates sl0..sl3 safely.
 */
static void verify_slot_ctrl_fence_invariant(const uint32_t *words,
                                             unsigned num_dwords,
                                             unsigned min_limms,
                                             bool require_rotation,
                                             const char *label)
{
   uint8_t slot_pending_wf[16] = { 0 };
   uint8_t slot_mask = 0U;
   unsigned limms = 0U;

   for (unsigned pos = 0U, len = 0U; pos < num_dwords; pos += len) {
      len = pco_volcanic_packet_len(words + pos, num_dwords - pos);
      test_check(len > 0U && pos + len <= num_dwords, label);

      struct pco_volcanic_ctrl ctrl = { 0 };
      struct pco_volcanic_int alu_int = { 0 };
      struct pco_volcanic_fop fop = { 0 };
      struct pco_volcanic_bit bit = { 0 };
      struct pco_volcanic_mov mov = { 0 };
      struct pco_volcanic_af32 af32 = { 0 };

      if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL)) {
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s)
            slot_pending_wf[s] &= ~ctrl.fence_wait;
         if (ctrl.op == PCO_VOLCANIC_CTRL_LIMM) {
            test_check(ctrl.dst < 4U, "CTRL.LIMM uses sl0..sl3");
            test_check(slot_pending_wf[ctrl.dst] == 0U,
                       "CTRL.LIMM must not overwrite slot with transitive WF");
            slot_mask |= 1U << ctrl.dst;
            limms++;
         }
      } else if (pco_volcanic_decode_int(words + pos, len, &alu_int, NULL)) {
         uint8_t prod = alu_int.sf == PCO_VOLCANIC_SF_0     ? 1U
                        : alu_int.sf == PCO_VOLCANIC_SF_ALT ? 2U
                                                            : 0U;
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
            if (slot_pending_wf[s] & alu_int.fence_wait)
               slot_pending_wf[s] = (slot_pending_wf[s] & ~alu_int.fence_wait) | prod;
         }
         const struct pco_volcanic_reg srcs[4] = {
            alu_int.src0, alu_int.src1, alu_int.src2, alu_int.src3,
         };
         for (unsigned k = 0U; k < 4U; ++k) {
            if (prod && srcs[k].bank == PCO_VOLCANIC_BANK_SLOT) {
               test_check(srcs[k].index < 16U, label);
               slot_pending_wf[srcs[k].index] |= prod;
            }
         }
      } else if (pco_volcanic_decode_fop(words + pos, len, &fop, NULL)) {
         uint8_t prod = fop.sf == PCO_VOLCANIC_SF_0     ? 1U
                        : fop.sf == PCO_VOLCANIC_SF_ALT ? 2U
                                                        : 0U;
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
            if (slot_pending_wf[s] & fop.fence_wait)
               slot_pending_wf[s] = (slot_pending_wf[s] & ~fop.fence_wait) | prod;
         }
         const struct pco_volcanic_reg srcs[3] = {
            fop.src0, fop.src1, fop.src2,
         };
         for (unsigned k = 0U; k < 3U; ++k) {
            if (prod && srcs[k].bank == PCO_VOLCANIC_BANK_SLOT) {
               test_check(srcs[k].index < 16U, label);
               slot_pending_wf[srcs[k].index] |= prod;
            }
         }
      } else if (pco_volcanic_decode_bit(words + pos, len, &bit, NULL)) {
         uint8_t prod = bit.sf == PCO_VOLCANIC_SF_0     ? 1U
                        : bit.sf == PCO_VOLCANIC_SF_ALT ? 2U
                                                        : 0U;
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
            if (slot_pending_wf[s] & bit.fence_wait)
               slot_pending_wf[s] = (slot_pending_wf[s] & ~bit.fence_wait) | prod;
         }
      } else if (pco_volcanic_decode_mov(words + pos, len, &mov, NULL)) {
         uint8_t prod = mov.sf == PCO_VOLCANIC_SF_0     ? 1U
                        : mov.sf == PCO_VOLCANIC_SF_ALT ? 2U
                                                        : 0U;
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
            if (slot_pending_wf[s] & mov.fence_wait)
               slot_pending_wf[s] = (slot_pending_wf[s] & ~mov.fence_wait) | prod;
         }
         if (prod && mov.src.bank == PCO_VOLCANIC_BANK_SLOT) {
            test_check(mov.src.index < 16U, label);
            slot_pending_wf[mov.src.index] |= prod;
         }
      } else if (pco_volcanic_decode_af32(words + pos, len, &af32, NULL)) {
         uint8_t prod = af32.sf == PCO_VOLCANIC_SF_0     ? 1U
                        : af32.sf == PCO_VOLCANIC_SF_ALT ? 2U
                                                         : 0U;
         for (unsigned s = 0U; s < ARRAY_SIZE(slot_pending_wf); ++s) {
            if (slot_pending_wf[s] & af32.fence_wait)
               slot_pending_wf[s] = (slot_pending_wf[s] & ~af32.fence_wait) | prod;
         }
      }
   }

   test_check(limms >= min_limms, label);
   if (require_rotation)
      test_check(slot_mask == 0xfU, label);
}

static void test_reg_60_d0_drain_before_cond(pco_ctx *ctx)
{
   /* Variant A: FS nonuniformEXT sampler waterfall inside divergent branch. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "c3_fs_nonuniform_smp_cond");
      b.shader->info.internal = false;

      const struct glsl_type *smp_t =
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
      nir_variable *tex_var =
         nir_variable_create(b.shader, nir_var_uniform,
                             glsl_array_type(smp_t, 4U, 0U), "tex_arr");
      tex_var->data.descriptor_set = 0U;
      tex_var->data.binding = 0U;

      nir_variable *out_c =
         nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
      out_c->data.location = FRAG_RESULT_DATA0;

      nir_def *fc = nir_load_frag_coord(&b);
      nir_def *px = nir_f2u32(&b, nir_channel(&b, fc, 0));
      nir_def *idx = nir_iand_imm(&b, px, 3);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, px, 1), 0);

      nir_def *then_val = NULL, *else_val = NULL;
      nir_push_if(&b, cond);
      {
         nir_deref_instr *deref =
            nir_build_deref_array(&b, nir_build_deref_var(&b, tex_var), idx);
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->texture_non_uniform = true;
         tex->sampler_non_uniform = true;
         tex->src[0] = nir_tex_src_for_ssa(
            nir_tex_src_coord,
            nir_vec2(&b, nir_imm_float(&b, 0.25f), nir_imm_float(&b, 0.75f)));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         then_val = &tex->def;
      }
      nir_push_else(&b, NULL);
      {
         else_val = nir_imm_vec4(&b, 0.2f, 0.4f, 0.6f, 1.0f);
      }
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, then_val, else_val);
      nir_store_var(&b, out_c, phi, 0xf);

      pco_binding_data bind0 = {
         .used = true,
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
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      data.common.shareds = 4U;
      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "c3_fs_nonuniform_smp_cond trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "c3_fs_nonuniform_smp_cond encode");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      validate_volcanic_stream(words, ndw);
      verify_d0_drained_before_cond(words, ndw, "c3_fs_nonuniform_smp_cond D0 drain");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }

   /* Variant B: Compute shader nonuniform sampler waterfall inside branch. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                     pco_ctx_nir_options(ctx),
                                                     "c3_cs_nonuniform_smp_cond");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 128U;
      b.shader->info.workgroup_size[1] = 1U;
      b.shader->info.workgroup_size[2] = 1U;

      const struct glsl_type *smp_t =
         glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT);
      nir_variable *tex_var =
         nir_variable_create(b.shader, nir_var_uniform,
                             glsl_array_type(smp_t, 4U, 0U), "tex_arr");
      tex_var->data.descriptor_set = 0U;
      tex_var->data.binding = 0U;

      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *idx = nir_iand_imm(&b, lid, 3);
      nir_def *cond = nir_ine_imm(&b, nir_iand_imm(&b, lid, 1), 0);
      nir_def *then_s = NULL, *else_s = NULL;
      nir_push_if(&b, cond);
      {
         nir_deref_instr *deref =
            nir_build_deref_array(&b, nir_build_deref_var(&b, tex_var), idx);
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
         tex->op = nir_texop_txl;
         tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 2;
         tex->texture_non_uniform = true;
         tex->sampler_non_uniform = true;
         tex->src[0] = nir_tex_src_for_ssa(
            nir_tex_src_coord,
            nir_vec2(&b, nir_imm_float(&b, 0.5f), nir_imm_float(&b, 0.5f)));
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
         tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         then_s = &tex->def;
      }
      nir_push_else(&b, NULL);
      {
         else_s = nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f);
      }
      nir_pop_if(&b, NULL);
      nir_def *phi = nir_if_phi(&b, then_s, else_s);
      nir_def *addr = nir_pack_64_2x32(
         &b, nir_vec2(&b, nir_imm_int(&b, 0x200000), nir_imm_int(&b, 0)));
      nir_def *off = nir_u2u64(&b, nir_imul_imm(&b, lid, 16U));
      nir_store_global_2x32(&b, phi, nir_unpack_64_2x32(&b, nir_iadd(&b, addr, off)),
                            .write_mask = 0xf, .align_mul = 16);

      pco_binding_data bind0 = {
         .used = true,
         .is_img_smp = true,
         .offset = 0U,
         .stride = 64U,
         .tex_slot_offset = 0U,
         .tex_slot_stride = 4U,
      };
      pco_data data = { 0 };
      data.common.desc_sets[0].used = true;
      data.common.desc_sets[0].binding_count = 1U;
      data.common.desc_sets[0].bindings = &bind0;

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);
      pco_data lowered = data;
      init_compute_data(&data, b.shader);
      data.volcanic = lowered.volcanic;
      data.common.desc_sets[0] = lowered.common.desc_sets[0];
      data.common.desc_sets[0].range = (pco_range){ .start = 0U, .count = 4U };
      data.common.shareds = MAX2(data.common.shareds, 4U);
      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "c3_cs_nonuniform_smp_cond trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "c3_cs_nonuniform_smp_cond encode");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      validate_volcanic_stream(words, ndw);
      verify_d0_drained_before_cond(words, ndw, "c3_cs_nonuniform_smp_cond D0 drain");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_reg_62_fbcdc_and_bgnd_clear_usc(void)
{
   /* FBCDC GPU transfer whitelist & bpp/mode invariant. */
   static const struct {
      VkFormat fmt;
      bool supported;
      uint32_t mode;
      uint32_t bpp;
   } fbcdc_cases[] = {
      { VK_FORMAT_R8G8B8A8_UNORM, true, 0U, 4U },
      { VK_FORMAT_R8G8B8A8_SRGB, true, 0U, 4U },
      { VK_FORMAT_B8G8R8A8_UNORM, true, 1U, 4U },
      { VK_FORMAT_B8G8R8A8_SRGB, true, 1U, 4U },
      { VK_FORMAT_R16G16B16A16_SFLOAT, true, 2U, 8U },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, true, 3U, 4U },
      { VK_FORMAT_A2B10G10R10_UNORM_PACK32, true, 4U, 4U },
      { VK_FORMAT_R32_SFLOAT, true, 5U, 4U },
      { VK_FORMAT_D32_SFLOAT, true, 5U, 4U },
      { VK_FORMAT_R32G32B32A32_SFLOAT, true, 6U, 16U },
      { VK_FORMAT_D32_SFLOAT_S8_UINT, false, 0U, 0U },
      { VK_FORMAT_D24_UNORM_S8_UINT, true, 14U, 4U },
      { VK_FORMAT_S8_UINT, true, 15U, 1U },
      { VK_FORMAT_R8_UNORM, true, 7U, 1U },
      { VK_FORMAT_R8G8_UNORM, true, 8U, 2U },
      { VK_FORMAT_R16_UNORM, true, 9U, 2U },
      { VK_FORMAT_D16_UNORM, true, 9U, 2U },
      { VK_FORMAT_R16_SFLOAT, true, 10U, 2U },
      { VK_FORMAT_R16G16_SFLOAT, true, 11U, 4U },
      { VK_FORMAT_R32G32_SFLOAT, true, 12U, 8U },
      { VK_FORMAT_R16G16_UNORM, true, 13U, 4U },
      { VK_FORMAT_X8_D24_UNORM_PACK32, true, 14U, 4U },
      { VK_FORMAT_R8_SNORM, true, 16U, 1U },
      { VK_FORMAT_R8_UINT, true, 16U, 1U },
      { VK_FORMAT_R8G8_SINT, true, 17U, 2U },
      { VK_FORMAT_R8G8B8A8_SNORM, true, 18U, 4U },
      { VK_FORMAT_R8G8B8A8_UINT, true, 18U, 4U },
      { VK_FORMAT_A8B8G8R8_SNORM_PACK32, true, 18U, 4U },
      { VK_FORMAT_R16_SNORM, true, 19U, 2U },
      { VK_FORMAT_R16G16_UINT, true, 20U, 4U },
      { VK_FORMAT_R16G16B16A16_UNORM, true, 21U, 8U },
      { VK_FORMAT_R16G16B16A16_SNORM, true, 21U, 8U },
      { VK_FORMAT_R32_UINT, true, 22U, 4U },
      { VK_FORMAT_R32_SINT, true, 22U, 4U },
      { VK_FORMAT_R32G32_UINT, true, 23U, 8U },
      { VK_FORMAT_R32G32B32A32_SINT, true, 24U, 16U },
      { VK_FORMAT_A2B10G10R10_UINT_PACK32, true, 25U, 4U },
      { VK_FORMAT_R5G6B5_UNORM_PACK16, false, 0U, 0U },
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(fbcdc_cases); ++i) {
      uint32_t m = 0U, bpp = 0U;
      test_check(pvr_volcanic_fbcdc_supports_gpu_transfer(fbcdc_cases[i].fmt) ==
                    fbcdc_cases[i].supported,
                 "fbcdc_supports_gpu_transfer");
      bool ok = pvr_volcanic_fbcdc_gpu_transfer_info(fbcdc_cases[i].fmt, &m, &bpp);
      test_check(ok == fbcdc_cases[i].supported, "fbcdc_gpu_transfer_info ok");
      if (ok) {
         test_check(m == fbcdc_cases[i].mode && bpp == fbcdc_cases[i].bpp,
                    "fbcdc_gpu_transfer_info mode/bpp");
      }
   }

   /* BGND MRT clear USC: deduplicate repeated zero & non-zero clear words,
    * wait W0 only on first PSB_WR, and drain D0 between consecutive PSB_WRs.
    */
   const uint32_t w0 = 0x3f800000U;
   const uint32_t w1 = 0x3f000000U;
   const struct pco_volcanic_bgnd_clear_rt rts[4] = {
      { .packed_words = { 0U, w0, w1, 0U }, .word_count = 4U, .pout_offset = 0U },
      { .packed_words = { 0U, w0 }, .word_count = 2U, .pout_offset = 4U },
      { .packed_words = { w1, 0U }, .word_count = 2U, .pout_offset = 6U },
      { .packed_words = { 0U }, .word_count = 1U, .pout_offset = 8U },
   };
   uint32_t usc[256] = { 0 };
   const uint32_t ndw = pco_volcanic_build_bgnd_clear_mrt_usc(rts, 4U, usc, ARRAY_SIZE(usc));
   test_check(ndw > 0U, "bgnd_clear_mrt_usc non-empty");
   validate_volcanic_stream(usc, ndw);

   unsigned limm_cnt = 0U, nop_cnt = 0U, psb_cnt = 0U;
   for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
      len = pco_volcanic_packet_len(usc + pos, ndw - pos);
      enum pco_volcanic_family fam = pco_volcanic_classify_w0(usc[pos]);
      if (fam == PCO_VOLCANIC_FAM_CTRL) {
         struct pco_volcanic_ctrl c = { 0 };
         test_check(pco_volcanic_decode_ctrl(usc + pos, len, &c, NULL), "decode ctrl");
         if (c.op == PCO_VOLCANIC_CTRL_LIMM)
            limm_cnt++;
         else if (c.op == PCO_VOLCANIC_CTRL_NOP && c.fence_set == 1U)
            nop_cnt++;
      } else if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
         struct pco_volcanic_psb_wr wr = { 0 };
         test_check(pco_volcanic_decode_psb_wr(usc + pos, len, &wr, NULL), "decode psb_wr");
         test_check(wr.fence_wait == (psb_cnt == 0U ? 1U : 0U),
                    "first PSB_WR waits W0, subsequent rely on D0 drain");
         psb_cnt++;
      }
   }
   test_check(limm_cnt == 2U, "duplicate non-zero clear words deduplicated to 2 LIMMs");
   test_check(psb_cnt == 9U && nop_cnt == 8U, "9 PSB_WRs separated by 8 D0 drains");
}

static void test_reg_63_transitive_slot_ctrl_fence(pco_ctx *ctx)
{
   /* A: PCO IR multi-hop W0 -> W1 -> W0 across 8 non-SC immediates. */
   {
      nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                       pco_ctx_nir_options(ctx),
                                                       "c3_slot_ctrl_fence_multihop");
      pco_shader *sh = pco_shader_create(ctx, nir.shader, nir.shader);
      util_dynarray_init(&sh->binary, sh);
      sh->data.common.temps = 10U;
      /* Fill SH headroom to exercise the multi-hop SLOT/LIMM fence invariant. */
      sh->data.common.shareds = 512U - PCO_VOLCANIC_CONST_POOL_HEADROOM;
      pco_func *func = pco_func_create(sh, PCO_FUNC_TYPE_ENTRYPOINT, 0U);
      pco_block *blk = pco_block_create(func);
      blk->cf_node.parent = &func->cf_node;
      list_addtail(&blk->cf_node.link, &func->body);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(blk));

      const uint32_t imms[8] = {
         0xbf120000U, 0x40810000U, 0x41f30000U, 0x40240000U,
         0x40c50000U, 0xc0160000U, 0x42370000U, 0x3e980000U,
      };
      for (unsigned i = 0U; i < ARRAY_SIZE(imms); ++i) {
         pco_ref dst = pco_ref_hwreg(i, PCO_REG_CLASS_TEMP);
         pco_mbyp(&b, dst, pco_ref_imm32(imms[i]));
         pco_fadd(&b, dst, dst, pco_ref_hwreg(76U, PCO_REG_CLASS_CONST));
         pco_fadd(&b, dst, dst, pco_ref_hwreg(76U, PCO_REG_CLASS_CONST));
      }
      pco_ref acc = pco_ref_hwreg(8U, PCO_REG_CLASS_TEMP);
      pco_mbyp(&b, acc, pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP));
      for (unsigned i = 1U; i < ARRAY_SIZE(imms); ++i)
         pco_fadd(&b, acc, acc, pco_ref_hwreg(i, PCO_REG_CLASS_TEMP));
      pco_ref packed = pco_ref_hwreg(9U, PCO_REG_CLASS_TEMP);
      pco_pck(&b, packed, pco_ref_hwreg_vec(0U, PCO_REG_CLASS_TEMP, 4U),
              .pck_fmt = PCO_PCK_FMT_U8888, .scale = true, .rpt = 4U);
      pco_mbyp(&b, pco_ref_hwreg(0U, PCO_REG_CLASS_PIXOUT), packed, .end = true);
      test_check(pco_encode_volcanic_shader(ctx, sh),
                 "c3_slot_ctrl_fence_multihop encode OK");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      validate_volcanic_stream(words, ndw);
      verify_slot_ctrl_fence_invariant(words, ndw, 8U, true,
                                       "c3_slot_ctrl_fence_multihop");
      ralloc_free(nir.shader);
   }

   /* B: End-to-end NIR -> Volcanic binary FS with 10 distinct non-SC constants. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                      pco_ctx_nir_options(ctx),
                                                      "c3_fs_nir_slot_rotation");
      fb.shader->info.internal = false;
      nir_def *fc = nir_load_frag_coord(&fb);
      nir_def *x = nir_channel(&fb, fc, 0U);
      nir_def *acc = x;
      for (unsigned i = 0U; i < 10U; ++i) {
         uint32_t bits = 0x3f130000U + i * 0x00170000U;
         float c = 0.0f;
         memcpy(&c, &bits, sizeof(c));
         acc = nir_fmul(&fb, acc, nir_imm_float(&fb, c));
         acc = nir_fadd(&fb, acc, x);
      }
      nir_variable *out_c =
         nir_variable_create(fb.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
      out_c->data.location = FRAG_RESULT_DATA0;
      nir_store_var(&fb, out_c, nir_vec4(&fb, acc, acc, acc, acc), 0xf);

      pco_data fdata = { 0 };
      fdata.fs.z_replicate = ~0u;
      fdata.fs.rasterization_samples = 1U;
      fdata.fs.output_formats[FRAG_RESULT_DATA0] = PIPE_FORMAT_R8G8B8A8_UNORM;
      fdata.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 1U };
      fdata.fs.meta = (pco_range){ .start = 0U, .count = 1U };
      /* Fill SH headroom to exercise 10-constant SLOT rotation fallback. */
      fdata.common.shareds = 512U - PCO_VOLCANIC_CONST_POOL_HEADROOM;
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

      pco_preprocess_nir(ctx, fb.shader, &fdata);
      pco_lower_nir(ctx, fb.shader, &fdata);
      pco_postprocess_nir(ctx, fb.shader, &fdata);
      pco_shader *fsh = pco_trans_nir(ctx, fb.shader, &fdata, mem_ctx);
      test_check(fsh != NULL, "c3_fs_nir_slot_rotation trans_nir");
      pco_process_ir(ctx, fsh);
      pco_encode_ir(ctx, fsh);
      test_check(pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK,
                 "c3_fs_nir_slot_rotation encode OK");
      const uint32_t *words = pco_shader_binary_data(fsh);
      const unsigned ndw = pco_shader_binary_size(fsh) / sizeof(uint32_t);
      validate_volcanic_stream(words, ndw);
      verify_slot_ctrl_fence_invariant(words, ndw, 4U, false,
                                       "c3_fs_nir_slot_rotation");
      ralloc_free(fb.shader);
      ralloc_free(mem_ctx);
   }
}

static void test_clear_attachments(void)
{
   const VkFormat formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = {
      [0] = VK_FORMAT_R8G8B8A8_UNORM,
      [2] = VK_FORMAT_R16G16B16A16_SFLOAT,
      [3] = VK_FORMAT_R32_UINT,
      [7] = VK_FORMAT_R32_SINT,
   };
   const VkClearAttachment clears[] = {
      { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 2,
        .clearValue.color.float32 = { 0.25f, -1.0f, 0.5f, 1.0f } },
      { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 1 },
      { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .colorAttachment = UINT32_MAX },
      { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 7,
        .clearValue.color.int32 = { -17 } },
      { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 3,
        .clearValue.color.uint32 = { 0x87654321 } },
      { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 0 },
   };
   struct pvr_volcanic_mrt_layout mrt;
   pvr_volcanic_alloc_mrt_layout(NULL, formats, ARRAY_SIZE(formats), &mrt);
   struct pvr_volcanic_clear_targets targets =
      pvr_volcanic_select_clear_targets(formats, 4, clears);
   test_check(!targets.opaque &&
              targets.color_mask == (BITFIELD_BIT(2) | BITFIELD_BIT(7)) &&
              targets.colors[2]->float32[1] == -1.0f && targets.colors[7]->int32[0] == -17,
              "partial clear ignores unused and depth slots, retains typed values");
   test_check(mrt.rts[7].in_tile_buffer &&
              pvr_volcanic_clear_preserve_pouts(&mrt, targets.color_mask) == 0x3,
              "preserve RT0 and RT3, not the selected aligned pair or spill");
   targets = pvr_volcanic_select_clear_targets(formats, 1, &clears[4]);
   test_check(targets.colors[3]->uint32[0] == 0x87654321 &&
              pvr_volcanic_clear_preserve_pouts(&mrt, targets.color_mask) == 0xd,
              "RT3-only clear preserves both words of RT2");
   targets = pvr_volcanic_select_clear_targets(formats, 1, &clears[5]);
   test_check(!targets.opaque &&
              pvr_volcanic_clear_preserve_pouts(&mrt, targets.color_mask) == 0xe,
              "RT0-only clear preserves all other on-chip outputs");
   targets = pvr_volcanic_select_clear_targets(formats, ARRAY_SIZE(clears), clears);
   test_check(targets.opaque &&
              !pvr_volcanic_clear_preserve_pouts(&mrt, targets.color_mask),
              "full clear requires no pixel feedback");

   const VkClearRect rects[] = {
      { .baseArrayLayer = 1, .layerCount = 2 },
      { .baseArrayLayer = 2, .layerCount = 1 },
      { .baseArrayLayer = 0, .layerCount = 1 },
      { .baseArrayLayer = 0, .layerCount = 4 },
   };
   const unsigned expected[] = { 0x6, 0x4, 0x1, 0xf };
   for (unsigned r = 0; r < ARRAY_SIZE(rects); r++) {
      const struct pvr_volcanic_dce_non_indexed_draw_data draw =
         pvr_volcanic_clear_draw(&rects[r]);
      unsigned mask = 0;
      for (unsigned v = 0; v < draw.vertex_count; v += 3)
         mask |= BITFIELD_BIT((draw.first_vertex + v) / 3);
      test_check(draw.instance_count == 1 && mask == expected[r],
                 "each clear rect selects its own view-relative triangles");
   }
}

static void test_reg_65_mrt_layout_pbe_and_spill(pco_ctx *ctx)
{
   /* Verify PBESTATE_STATE_WORD1.source_pos vs WORD2.mrt_index encoding (#65). */
   for (uint32_t mrt = 0U; mrt < 8U; ++mrt) {
      const uint32_t src_pos = (mrt * 2U) & 7U;
      const struct pvr_volcanic_pbe_info info = {
         .surface_addr = PVR_DEV_ADDR(UINT64_C(0x8000100000)),
         .packmode = VOLCANIC_PBESTATE_PACKMODE_U8U8U8U8,
         .memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE,
         .size_x_log2 = 6U,
         .size_y_log2 = 6U,
         .maxclip_x = 63U,
         .maxclip_y = 63U,
         .linestride = 64U,
         .source_pos = src_pos,
         .mrt_index = mrt,
      };
      uint32_t sw[3] = { 0 };
      pvr_volcanic_pack_pbe_state_words(&info, sw);
      struct VOLCANIC_PBESTATE_STATE_WORD1 w1 =
         pvr_csb_unpack(&sw[1], PBESTATE_STATE_WORD1);
      struct VOLCANIC_PBESTATE_STATE_WORD2 w2 =
         pvr_csb_unpack(&sw[2], PBESTATE_STATE_WORD2);
      test_check(w1.source_pos == src_pos && w2.mrt_index == mrt,
                 "PBESTATE source_pos and mrt_index do not alias");
   }

   /* Verify MRT layout and tile-buffer bounds on 4-output vs 8-output targets. */
   struct pvr_device_info dev4 = { 0 };
   test_check(pvr_device_info_init(&dev4, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0,
              "init dev4");
   dev4.features.has_eight_output_registers = false;
   struct pvr_device_info dev8 = dev4;
   dev8.features.has_eight_output_registers = true;

   /* Below capacity: 4x RGBA8 fits on-chip on both 4-out and 8-out. */
   const VkFormat fmts_4_1dw[4] = {
      VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
   };
   struct pvr_volcanic_mrt_layout l4 = { 0 }, l8 = { 0 };
   pvr_volcanic_alloc_mrt_layout(&dev4, fmts_4_1dw, 4U, &l4);
   pvr_volcanic_alloc_mrt_layout(&dev8, fmts_4_1dw, 4U, &l8);
   test_check(l4.num_tile_buffers == 0U && l4.onchip_dwords == 4U,
              "4x RGBA8 fits on-chip (4-out)");
   test_check(l8.num_tile_buffers == 0U && l8.onchip_dwords == 4U,
              "4x RGBA8 fits on-chip (8-out)");

   /* At capacity: 8x RGBA32F -> 1 on-chip + 7 tile buffers on 4-out (max=7),
    * and 2 on-chip + 3 tile buffers on 8-out.
    */
   const VkFormat fmts_8_4dw[10] = {
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
      VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
   };
   pvr_volcanic_alloc_mrt_layout(&dev4, fmts_8_4dw, 8U, &l4);
   pvr_volcanic_alloc_mrt_layout(&dev8, fmts_8_4dw, 8U, &l8);
   test_check(!l4.rts[0].in_tile_buffer && l4.num_tile_buffers == PVR_MAX_TILE_BUFFER_COUNT,
              "8x RGBA32F hits exact PVR_MAX_TILE_BUFFER_COUNT=7 on 4-out");
   test_check(!l8.rts[0].in_tile_buffer && !l8.rts[1].in_tile_buffer &&
                 l8.num_tile_buffers == 3U && l8.onchip_dwords == 8U,
              "8x RGBA32F puts 2 on-chip + 3 tile buffers on 8-out");

   /* Above rt_count=8 clamp: passing 10 clamps safely to 8 without OOB. */
   struct pvr_volcanic_mrt_layout l_clamped = { 0 };
   pvr_volcanic_alloc_mrt_layout(&dev8, fmts_8_4dw, 10U, &l_clamped);
   test_check(memcmp(&l_clamped, &l8, sizeof(l8)) == 0,
              "rt_count > 8 clamps cleanly to PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS");

   /* Slot allocator above max_out_regs rejects cleanly with -1. */
   uint32_t mask = 0U;
   test_check(pvr_volcanic_mrt_alloc_slot(&mask, 4U, 5U) == -1 && mask == 0U,
              "dwords > max_out_regs rejected cleanly");
   test_check(pvr_volcanic_mrt_alloc_slot(&mask, 8U, 9U) == -1 && mask == 0U,
              "dwords > 8 rejected cleanly");

   /* FS writing 8 RTs (>4 dw/px) spills RT[2..7] via PCO_OP_ST_TILED. */
   {
      void *mem_ctx = ralloc_context(NULL);
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_ctx_nir_options(ctx),
                                                     "c3_fs_8rt_tile_spill");
      b.shader->info.internal = false;
      pco_data data = { 0 };
      data.fs.z_replicate = ~0u;
      data.fs.rasterization_samples = 1U;
      for (unsigned rt = 0U; rt < 8U; ++rt) {
         nir_variable *ov =
            nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "rt");
         ov->data.location = FRAG_RESULT_DATA0 + rt;
         nir_def *c = nir_imm_vec4(&b, 0.1f * (rt + 1U), 0.25f, 0.5f, 1.0f);
         nir_store_var(&b, ov, c, 0xf);
         data.fs.output_formats[FRAG_RESULT_DATA0 + rt] = PIPE_FORMAT_R16G16B16A16_FLOAT;
         data.fs.blend_opts.rt[rt].format = PIPE_FORMAT_R16G16B16A16_FLOAT;
         data.fs.blend_opts.rt[rt].colormask = 0xfU;
      }

      pco_preprocess_nir(ctx, b.shader, &data);
      pco_lower_nir(ctx, b.shader, &data);
      pco_postprocess_nir(ctx, b.shader, &data);

      data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){ .start = 0U, .count = 2U };
      data.fs.outputs[FRAG_RESULT_DATA1] = (pco_range){ .start = 2U, .count = 2U };
      data.fs.outputs[FRAG_RESULT_DATA2] = (pco_range){ .start = 4U, .count = 2U };
      data.fs.outputs[FRAG_RESULT_DATA3] = (pco_range){ .start = 6U, .count = 2U };
      for (unsigned rt = 4U; rt < 8U; ++rt) {
         data.fs.output_tile_buffers |= BITFIELD_BIT(rt);
         data.fs.outputs[FRAG_RESULT_DATA0 + rt] = (pco_range){
            .start = 0U,
            .offset = (rt - 4U) * 2U,
            .count = 2U,
         };
      }
      data.fs.num_tile_buffers = 1U;
      data.fs.tile_buffers = (pco_range){ .start = 0U, .count = 2U, .stride = 2U };
      data.common.shareds = 2U;

      pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, mem_ctx);
      test_check(sh != NULL, "c3_fs_8rt_tile_spill trans_nir");
      pco_process_ir(ctx, sh);
      pco_encode_ir(ctx, sh);
      test_check(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK,
                 "c3_fs_8rt_tile_spill encode OK");
      const uint32_t *words = pco_shader_binary_data(sh);
      const unsigned ndw = pco_shader_binary_size(sh) / sizeof(uint32_t);
      validate_volcanic_stream(words, ndw);

      unsigned dma_st_cnt = 0U, dma_st_folded = 0U;
      bool saw_olchk = false, saw_idf = false;
      for (unsigned pos = 0U, len = 0U; pos < ndw; pos += len) {
         len = pco_volcanic_packet_len(words + pos, ndw - pos);
         struct pco_volcanic_ctrl ctrl = { 0 };
         struct pco_volcanic_dma dma = { 0 };
         if (pco_volcanic_decode_ctrl(words + pos, len, &ctrl, NULL) &&
             ctrl.op == PCO_VOLCANIC_CTRL_OLCHK) {
            saw_olchk = true;
         } else if (pco_volcanic_decode_dma(words + pos, len, &dma, NULL)) {
            if (dma.op == PCO_VOLCANIC_DMA_ST && dma.cc == PCO_VOLCANIC_CC_P0) {
               test_check(!dma.cache_bypass && !dma.cache_coherent,
                          "c3_fs_8rt_tile_spill cached DMA.ST");
               if (dma.addr_base.bank == PCO_VOLCANIC_BANK_SH)
                  dma_st_folded++;
               dma_st_cnt++;
            } else if (dma.op == PCO_VOLCANIC_DMA_IDF && dma.cc == PCO_VOLCANIC_CC_P0) {
               saw_idf = true;
            }
         }
      }
      test_check(saw_olchk && dma_st_cnt == 8U && dma_st_folded == 8U && !saw_idf,
                 "c3_fs_8rt_tile_spill emitted OLCHK + 8 cached folded DMA.ST without DMA.IDF");
      ralloc_free(b.shader);
      ralloc_free(mem_ctx);
   }
}

static bool try_compile_fs_cf(pco_ctx *ctx, unsigned cf_groups, unsigned tail_comps)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder fb = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                   pco_ctx_nir_options(ctx),
                                                   "c3_fs_cf_boundary");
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
   for (unsigned i = 0U; i < cf_groups; ++i) {
      unsigned comps = (i + 1U == cf_groups) ? tail_comps : 4U;
      gl_varying_slot slot = VARYING_SLOT_VAR0 + i;
      nir_variable *ivar = nir_variable_create(
         fb.shader, nir_var_shader_in,
         comps == 4U ? glsl_vec4_type() : glsl_vector_type(GLSL_TYPE_FLOAT, comps),
         "v");
      ivar->data.location = slot;
      ivar->data.interpolation = INTERP_MODE_SMOOTH;
      nir_def *val = nir_load_input(&fb, comps, 32, nir_imm_int(&fb, 0),
                                    .dest_type = nir_type_float32,
                                    .io_semantics = { .location = slot, .num_slots = 1 });
      if (comps == 4U) {
         acc = nir_fadd(&fb, acc, val);
      } else {
         nir_def *c0 = nir_channel(&fb, val, 0U);
         acc = nir_fadd(&fb, acc, nir_vec4(&fb, c0, c0, c0, c0));
      }
      fdata.fs.varyings[slot] = (pco_range){ .start = cf, .count = comps };
      cf += comps * 3U;
   }
   fdata.common.coeffs = cf;
   nir_variable *out_c =
      nir_variable_create(fb.shader, nir_var_shader_out, glsl_vec4_type(), "out0");
   out_c->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&fb, out_c, acc, 0xf);

   pco_preprocess_nir(ctx, fb.shader, &fdata);
   pco_lower_nir(ctx, fb.shader, &fdata);
   pco_postprocess_nir(ctx, fb.shader, &fdata);
   pco_shader *fsh = pco_trans_nir(ctx, fb.shader, &fdata, mem_ctx);
   if (!fsh) {
      ralloc_free(fb.shader);
      ralloc_free(mem_ctx);
      return false;
   }
   pco_process_ir(ctx, fsh);
   pco_encode_ir(ctx, fsh);
   bool ok = pco_shader_encode_status(fsh) == PCO_ENCODE_STATUS_OK;
   if (ok) {
      validate_volcanic_stream(pco_shader_binary_data(fsh),
                               pco_shader_binary_size(fsh) / sizeof(uint32_t));
   }
   ralloc_free(fb.shader);
   ralloc_free(mem_ctx);
   return ok;
}

static bool try_encode_direct_fs_cf(pco_ctx *ctx, unsigned cf_index)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                    pco_ctx_nir_options(ctx),
                                                    "c3_direct_cf_bound");
   pco_shader *sh = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&sh->binary, sh);
   sh->data.common.temps = 2U;
   sh->data.common.coeffs = cf_index + 1U;
   pco_func *func = pco_func_create(sh, PCO_FUNC_TYPE_ENTRYPOINT, 0U);
   pco_block *blk = pco_block_create(func);
   blk->cf_node.parent = &func->cf_node;
   list_addtail(&blk->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(blk));

   pco_mbyp(&b, pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP),
            pco_ref_hwreg(cf_index, PCO_REG_CLASS_COEFF));
   pco_mbyp(&b, pco_ref_hwreg(0U, PCO_REG_CLASS_PIXOUT),
            pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP), .end = true);

   bool ok = pco_encode_volcanic_shader(ctx, sh);
   if (ok) {
      validate_volcanic_stream(pco_shader_binary_data(sh),
                               pco_shader_binary_size(sh) / sizeof(uint32_t));
   }
   ralloc_free(nir.shader);
   return ok;
}

static bool try_compile_vs_attribs(pco_ctx *ctx,
                                   unsigned attr_count,
                                   unsigned comps_per_attr,
                                   unsigned *vtxins_out)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder vb = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                   pco_ctx_nir_options(ctx),
                                                   "c3_vs_attrib_boundary");
   vb.shader->info.internal = false;
   pco_data vdata = { 0 };
   nir_def *sum = nir_imm_vec4(&vb, 0.0f, 0.0f, 0.0f, 1.0f);
   unsigned vi = 0U;

   for (unsigned i = 0U; i < attr_count; ++i) {
      gl_vert_attrib loc = VERT_ATTRIB_GENERIC0 + i;
      nir_variable *ivar = nir_variable_create(
         vb.shader, nir_var_shader_in,
         comps_per_attr == 4U ? glsl_vec4_type()
                              : glsl_vector_type(GLSL_TYPE_FLOAT, comps_per_attr),
         "a");
      ivar->data.location = loc;
      if (i < PCO_MAX_VERTEX_ATTRIBS) {
         vdata.vs.attrib_formats[loc] = comps_per_attr == 4U
                                           ? PIPE_FORMAT_R32G32B32A32_FLOAT
                                           : PIPE_FORMAT_R32G32B32_FLOAT;
      }
      nir_def *v = nir_load_input(&vb, comps_per_attr, 32, nir_imm_int(&vb, 0),
                                  .dest_type = nir_type_float32,
                                  .io_semantics = { .location = loc, .num_slots = 1 });
      if (comps_per_attr == 4U) {
         sum = nir_fadd(&vb, sum, v);
      } else {
         nir_def *c0 = nir_channel(&vb, v, 0U);
         sum = nir_fadd(&vb, sum, nir_vec4(&vb, c0, c0, c0, c0));
      }
      if (i < PCO_MAX_VERTEX_ATTRIBS) {
         vdata.vs.attribs[loc] = (pco_range){ .start = vi, .count = comps_per_attr };
         vi += comps_per_attr;
      }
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

   pco_preprocess_nir(ctx, vb.shader, &vdata);
   pco_lower_nir(ctx, vb.shader, &vdata);
   pco_postprocess_nir(ctx, vb.shader, &vdata);
   pco_shader *vsh = pco_trans_nir(ctx, vb.shader, &vdata, mem_ctx);
   if (!vsh) {
      ralloc_free(vb.shader);
      ralloc_free(mem_ctx);
      return false;
   }
   pco_process_ir(ctx, vsh);
   pco_encode_ir(ctx, vsh);
   bool ok = pco_shader_encode_status(vsh) == PCO_ENCODE_STATUS_OK;
   if (vtxins_out)
      *vtxins_out = pco_shader_data(vsh)->common.vtxins;
   if (ok) {
      validate_volcanic_stream(pco_shader_binary_data(vsh),
                               pco_shader_binary_size(vsh) / sizeof(uint32_t));
   }
   ralloc_free(vb.shader);
   ralloc_free(mem_ctx);
   return ok;
}

static bool try_encode_direct_vs_vtxin(pco_ctx *ctx, unsigned vi_index)
{
   nir_builder nir = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                    pco_ctx_nir_options(ctx),
                                                    "c3_direct_vi_bound");
   pco_shader *sh = pco_shader_create(ctx, nir.shader, nir.shader);
   util_dynarray_init(&sh->binary, sh);
   sh->data.common.temps = 1U;
   sh->data.common.vtxins = vi_index + 1U;
   sh->data.vs.vtxouts = 4U;
   pco_func *func = pco_func_create(sh, PCO_FUNC_TYPE_ENTRYPOINT, 0U);
   pco_block *blk = pco_block_create(func);
   blk->cf_node.parent = &func->cf_node;
   list_addtail(&blk->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(blk));

   pco_mbyp(&b, pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP),
            pco_ref_hwreg(vi_index, PCO_REG_CLASS_VTXIN));
   pco_uvsw_write_emit_endtask(&b, pco_ref_imm32(0U),
                               pco_ref_hwreg(0U, PCO_REG_CLASS_TEMP));

   bool ok = pco_encode_volcanic_shader(ctx, sh);
   ralloc_free(nir.shader);
   return ok;
}

static bool try_compile_wg_barrier(pco_ctx *ctx,
                                   unsigned wg_x,
                                   bool with_barrier,
                                   bool allow_spill,
                                   unsigned live_vecs,
                                   unsigned *temps_out,
                                   unsigned *spilled_out)
{
   void *mem_ctx = ralloc_context(NULL);
   nir_builder cb = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                   pco_ctx_nir_options(ctx),
                                                   "c3_cs_wg_boundary");
   cb.shader->info.internal = false;
   cb.shader->info.workgroup_size[0] = wg_x;
   cb.shader->info.workgroup_size[1] = 1U;
   cb.shader->info.workgroup_size[2] = 1U;

   nir_def *lid = nir_load_local_invocation_index(&cb);
   nir_def *base = nir_vec2(&cb, nir_imm_int(&cb, 0x100000), nir_imm_int(&cb, 0));
   nir_def *byte_off = nir_u2u64(&cb, nir_imul_imm(&cb, lid, 16U));
   nir_def *addr = nir_iadd(&cb, nir_pack_64_2x32(&cb, base), byte_off);

   nir_def *vals[10];
   test_check(live_vecs >= 1U && live_vecs <= ARRAY_SIZE(vals), "live_vecs");
   for (unsigned i = 0U; i < live_vecs; ++i) {
      nir_def *a = nir_iadd(&cb, addr, nir_imm_int64(&cb, (int64_t)(i * 16U)));
      vals[i] = nir_load_global_2x32(&cb, 4, 32, nir_unpack_64_2x32(&cb, a),
                                     .align_mul = 16);
   }
   if (with_barrier) {
      nir_barrier(&cb, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_def *sum = vals[0];
   for (unsigned i = 1U; i < live_vecs; ++i)
      sum = nir_fadd(&cb, sum, vals[i]);
   nir_store_global_2x32(&cb, sum, nir_unpack_64_2x32(&cb, addr),
                         .write_mask = 0xf, .align_mul = 16);

   pco_data cdata = { 0 };
   pco_preprocess_nir(ctx, cb.shader, &cdata);
   pco_lower_nir(ctx, cb.shader, &cdata);
   pco_postprocess_nir(ctx, cb.shader, &cdata);
   pco_data lowered = cdata;
   init_compute_data(&cdata, cb.shader);
   cdata.volcanic = lowered.volcanic;
   if (allow_spill) {
      cdata.common.spill_info = (pco_range){ .start = 24U, .count = 3U };
      cdata.common.shareds = MAX2(cdata.common.shareds, 32U);
   }
   pco_shader *csh = pco_trans_nir(ctx, cb.shader, &cdata, mem_ctx);
   if (!csh) {
      ralloc_free(cb.shader);
      ralloc_free(mem_ctx);
      return false;
   }
   pco_process_ir(ctx, csh);
   pco_encode_ir(ctx, csh);
   bool ok = pco_shader_encode_status(csh) == PCO_ENCODE_STATUS_OK;
   if (temps_out)
      *temps_out = pco_shader_data(csh)->common.temps;
   if (spilled_out)
      *spilled_out = pco_shader_data(csh)->common.spilled_temps;
   if (ok) {
      validate_volcanic_stream(pco_shader_binary_data(csh),
                               pco_shader_binary_size(csh) / sizeof(uint32_t));
   }
   ralloc_free(cb.shader);
   ralloc_free(mem_ctx);
   return ok;
}

static void test_reg_66_and_d7_limit_boundaries(pco_ctx *ctx)
{
   /* 1. CF coeff bank (395U): below / at / above capacity. */
   test_check(try_compile_fs_cf(ctx, 11U, 4U), "FS CF below boundary (44 comps / cf132)");
   test_check(try_compile_fs_cf(ctx, 32U, 4U), "FS CF 128 comps (cf384)");
   test_check(try_encode_direct_fs_cf(ctx, 394U), "FS CF below 395U (cf394)");
   test_check(try_encode_direct_fs_cf(ctx, 395U), "FS CF at capacity (cf395)");
   test_check(!try_encode_direct_fs_cf(ctx, 396U),
              "FS CF above capacity (cf396) rejected cleanly");

   /* 2. Vertex attributes (32U) & vs_usc_vtxins (128U): below / at / above. */
   unsigned vtxins = 0U;
   test_check(try_compile_vs_attribs(ctx, 15U, 4U, &vtxins) && vtxins == 60U,
              "VS 15 vec4 attrs (60 vtxins)");
   test_check(try_compile_vs_attribs(ctx, 17U, 4U, &vtxins) && vtxins == 68U,
              "VS 17 vec4 attrs (68 vtxins)");
   test_check(try_compile_vs_attribs(ctx, 31U, 4U, &vtxins) && vtxins == 124U,
              "VS below vtxins boundary (31 vec4 attrs = 124 vtxins)");
   test_check(try_compile_vs_attribs(ctx, 32U, 4U, &vtxins) && vtxins == 128U,
              "VS at capacity (32 vec4 attrs = 128 vtxins)");
   /* 33rd attribute exceeds PCO_MAX_VERTEX_ATTRIBS=32; PVFIO skips without OOB. */
   test_check(try_compile_vs_attribs(ctx, 33U, 4U, &vtxins) && vtxins == 128U,
              "VS 33 attrs clamped safely at PCO_MAX_VERTEX_ATTRIBS=32");
   test_check(try_encode_direct_vs_vtxin(ctx, 127U),
              "VS direct vtxin at capacity (vi127 = 128 dwords)");
   test_check(!try_encode_direct_vs_vtxin(ctx, 128U),
              "VS direct vtxin above capacity (vi128 = 129 dwords) rejected cleanly");

   /* Multi-VBO PDS + DCE_SHADER_STATE0 clamping at 15, 18, and 32 DMAs. */
   static const uint32_t dma_counts[] = { 15U, 18U, 32U };
   for (unsigned di = 0U; di < ARRAY_SIZE(dma_counts); ++di) {
      const uint32_t n = dma_counts[di];
      struct pvr_volcanic_vertex_vbo_dma dmas[32] = { 0 };
      for (uint32_t i = 0U; i < n; ++i) {
         dmas[i] = (struct pvr_volcanic_vertex_vbo_dma){
            .buffer_addr = PVR_DEV_ADDR(UINT64_C(0x200000) + i * 16U),
            .stride = 128U,
            .copy_dwords = 4U,
            .dst_vi_offset = i * 4U,
            .instanced = (i & 1U) != 0U,
         };
      }
      struct pvr_volcanic_vertex_pds_info vinfo = {
         .usc_exec_offset = PVR_DEV_ADDR(UINT64_C(0x400)),
         .usc_temps = 4U,
         .has_instance_id = true,
         .instance_id_reg = n * 4U,
      };
      struct pvr_volcanic_compute_pds_prog prog = { 0 };
      pvr_volcanic_emit_vertex_pds_vbo_multi(NULL, dmas, n, &vinfo, 0U, 0U, &prog);
      test_check(prog.code_size_dw == n + 2U &&
                    prog.code_size_dw <= ARRAY_SIZE(prog.code) &&
                    prog.data_size_dw <= ARRAY_SIZE(prog.data),
                 "multi-VBO PDS fits inside prog_out arrays up to 32 DMAs");

      const struct pvr_volcanic_dce_shader_info dce_info = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
         .present = true,
         .max_instances = 64U,
         .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
         .vertex_output_stride = 1U,
         .output_size = 8U,
         .input_size = n * 4U,
         .usc_unified_size = DIV_ROUND_UP(n * 4U, 2U),
         .pds_data_size = DIV_ROUND_UP(4U + prog.data_size_dw, 4U),
         .pds_temp_size = 1U,
         .pds_code_addr = PVR_DEV_ADDR(UINT64_C(0x600)),
      };
      uint64_t qws[3] = { 0 };
      pvr_volcanic_pack_dce_shader_state(&dce_info, qws);
      struct VOLCANIC_DCE_SHADER_STATE0 s0 =
         pvr_csb_unpack(&qws[0], DCE_SHADER_STATE0);
      struct VOLCANIC_DCE_SHADER_STATE1 s1 =
         pvr_csb_unpack(&qws[1], DCE_SHADER_STATE1);
      test_check(s0.input_size_m1 == 31U &&
                    s1.usc_unified_size == DIV_ROUND_UP(n * 4U, 2U),
                 "DCE_SHADER_STATE clamps 5-bit input_size_m1 while keeping full usc_unified_size");
   }

   /* 3. wg=1024 + barrier() below / at / above capacity. */
   unsigned temps = 0U, spilled = 0U;
   test_check(try_compile_wg_barrier(ctx, 512U, true, true, 6U, &temps, &spilled) &&
                 temps <= 48U,
              "wg=512 + barrier() (below 1024) compiles within budget");
   test_check(try_compile_wg_barrier(ctx, 1024U, false, false, 6U, &temps, &spilled) &&
                 spilled == 0U,
              "wg=1024 without barrier compiles without barrier spill");
   test_check(try_compile_wg_barrier(ctx, 1024U, true, true, 6U, &temps, &spilled) &&
                 temps <= 24U && spilled > 0U,
              "wg=1024 + barrier() at capacity spills cleanly within 24 temps");
   test_check(!try_compile_wg_barrier(ctx, 1024U, true, false, 8U, &temps, &spilled),
              "wg=1024 + barrier() exceeding temp budget without spill fails cleanly");
   test_check(try_compile_wg_barrier(ctx, 1536U, true, true, 1U, &temps, &spilled) &&
                 temps <= 16U && spilled == 0U,
              "wg=1536 + barrier() drops budget to <=16 temps");
   test_check(try_compile_wg_barrier(ctx, 1536U, true, true, 6U, &temps, &spilled) &&
                 spilled > 0U && temps <= 24U,
              "wg=1536 + barrier() with 6 live vec4s spills cleanly");
   test_check(!try_compile_wg_barrier(ctx, 1536U, true, false, 6U, &temps, &spilled),
              "wg=1536 + barrier() exceeding 16-temp budget without spill fails cleanly");
}

int main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   struct pvr_device_info volcanic_info = { 0 };
   struct pvr_device_runtime_info rt_info = {
      .cdm_max_local_mem_size_regs = 4096U,
   };
   test_check(pvr_device_info_init(&volcanic_info, PVR_BVNC_PACK(71, 2, 2448, 1212)) == 0,
              "pvr_device_info_init(DXT-48-1536)");

   pco_ctx *ctx = pco_ctx_create(&volcanic_info, &rt_info, NULL);
   test_check(ctx != NULL, "pco_ctx_create(volcanic)");
   pco_ctx_setup_usclib(ctx, pco_usclib_0_nir, sizeof(pco_usclib_0_nir));

   test_reg_60_d0_drain_before_cond(ctx);
   printf("PASS: reg_60 D0 drain before ISA_COND\n");
   test_reg_62_fbcdc_and_bgnd_clear_usc();
   printf("PASS: reg_62 FBCDC + BGND MRT clear USC\n");
   test_reg_63_transitive_slot_ctrl_fence(ctx);
   printf("PASS: reg_63 transitive slot_ctrl_fence\n");
   test_clear_attachments();
   printf("PASS: clear attachment selection, preservation and layer ranges\n");
   test_reg_65_mrt_layout_pbe_and_spill(ctx);
   printf("PASS: reg_65 MRT layout + PBESTATE + 8-RT spill\n");
   test_reg_66_and_d7_limit_boundaries(ctx);
   printf("PASS: reg_66 + D7 limit boundaries\n");

   ralloc_free(ctx);

   printf("PASS: pvr_volcanic_regression_corpus (#60/#62/#63/#65/#66 + D7 offline boundary table)\n");
   return 0;
}
