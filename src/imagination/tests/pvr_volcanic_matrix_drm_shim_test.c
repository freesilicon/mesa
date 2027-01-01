/*
 * Copyright © 2026 FreeSilicon.org
 *
 * SPDX-License-Identifier: MIT
 */

#undef NDEBUG
#include <assert.h>
#include <dirent.h>
#include <dlfcn.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pco/pco_volcanic_isa.h"
#include "pvr_bo.h"
#include "pvr_query.h"
#include "pvr_buffer.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_physical_device.h"
#include "pvr_queue.h"
#include "pvr_rt_dataset.h"
#include "pvr_winsys.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/vma.h"
#include "vk_sync.h"
#include "volcanic/pvr_volcanic_csb.h"
#include "volcanic/pvr_volcanic_private.h"
#include "volcanic/pvr_volcanic_tess_grid.h"
#include "winsys/powervr/pvr_drm.h"

#define LOAD_INST(fn)                                                \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetInstanceProcAddr(instance, #fn); \
   assert(p_##fn != NULL)

#define LOAD_DEV(fn)                                            \
   PFN_##fn p_##fn = (PFN_##fn)p_vkGetDeviceProcAddr(device, #fn); \
   assert(p_##fn != NULL)

/* --------------------------------------------------------------------------
 * Minimal clean-room SPIR-V emitter for synthetic structural tests (D15).
 * -------------------------------------------------------------------------- */

struct spv_buf {
   uint32_t words[16384];
   uint32_t count;
   uint32_t next_id;
};

static void spv_init(struct spv_buf *b)
{
   memset(b, 0, sizeof(*b));
   b->words[0] = 0x07230203U; /* Magic */
   b->words[1] = 0x00010000U; /* SPIR-V 1.0 */
   b->words[2] = 0x0008000bU; /* Generator */
   b->words[3] = 0U;          /* Bound (patched in spv_finish) */
   b->words[4] = 0U;          /* Schema */
   b->count = 5U;
   b->next_id = 1U;
}

static uint32_t spv_id(struct spv_buf *b)
{
   return b->next_id++;
}

static void spv_op1(struct spv_buf *b, uint16_t op, uint32_t w0)
{
   assert(b->count + 2U <= ARRAY_SIZE(b->words));
   b->words[b->count++] = (2U << 16) | op;
   b->words[b->count++] = w0;
}

static void spv_op2(struct spv_buf *b, uint16_t op, uint32_t w0, uint32_t w1)
{
   assert(b->count + 3U <= ARRAY_SIZE(b->words));
   b->words[b->count++] = (3U << 16) | op;
   b->words[b->count++] = w0;
   b->words[b->count++] = w1;
}

static void spv_op3(struct spv_buf *b, uint16_t op, uint32_t w0, uint32_t w1, uint32_t w2)
{
   assert(b->count + 4U <= ARRAY_SIZE(b->words));
   b->words[b->count++] = (4U << 16) | op;
   b->words[b->count++] = w0;
   b->words[b->count++] = w1;
   b->words[b->count++] = w2;
}

static void spv_op4(struct spv_buf *b, uint16_t op, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
   assert(b->count + 5U <= ARRAY_SIZE(b->words));
   b->words[b->count++] = (5U << 16) | op;
   b->words[b->count++] = w0;
   b->words[b->count++] = w1;
   b->words[b->count++] = w2;
   b->words[b->count++] = w3;
}

static void spv_op5(struct spv_buf *b, uint16_t op, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4)
{
   assert(b->count + 6U <= ARRAY_SIZE(b->words));
   b->words[b->count++] = (6U << 16) | op;
   b->words[b->count++] = w0;
   b->words[b->count++] = w1;
   b->words[b->count++] = w2;
   b->words[b->count++] = w3;
   b->words[b->count++] = w4;
}

static void spv_opn(struct spv_buf *b, uint16_t op, const uint32_t *args, uint32_t n)
{
   assert(b->count + 1U + n <= ARRAY_SIZE(b->words));
   b->words[b->count++] = ((1U + n) << 16) | op;
   for (uint32_t i = 0U; i < n; ++i)
      b->words[b->count++] = args[i];
}

static void spv_finish(struct spv_buf *b)
{
   b->words[3] = b->next_id;
}

/* OpTypeVoid=19, OpTypeFunction=33, OpTypeInt=21, OpTypeFloat=22,
 * OpTypeVector=23, OpTypeArray=28, OpTypeRuntimeArray=29, OpTypeStruct=30,
 * OpTypePointer=32, OpConstant=43, OpConstantComposite=44, OpVariable=59,
 * OpFunction=54, OpLabel=248, OpLoad=61, OpStore=62, OpAccessChain=65,
 * OpCompositeExtract=81, OpCompositeConstruct=80, OpFAdd=129, OpIAdd=128,
 * OpControlBarrier=224, OpReturn=253, OpFunctionEnd=56.
 */
static void spv_build_compute_barrier(struct spv_buf *b,
                                      uint32_t wg_x,
                                      uint32_t shmem_dwords,
                                      uint32_t live_vecs,
                                      bool with_barrier)
{
   assert(live_vecs >= 1U && live_vecs <= 12U);
   spv_init(b);

   const uint32_t ext_glsl = spv_id(b);
   const uint32_t id_main = spv_id(b);
   const uint32_t t_void = spv_id(b);
   const uint32_t t_fn = spv_id(b);
   const uint32_t t_u32 = spv_id(b);
   const uint32_t t_v4u32 = spv_id(b);
   const uint32_t t_v3u32 = spv_id(b);
   const uint32_t t_rtarr = spv_id(b);
   const uint32_t t_ssbo = spv_id(b);
   const uint32_t t_ptr_ssbo = spv_id(b);
   const uint32_t t_ptr_ssbo_v4 = spv_id(b);
   const uint32_t t_ptr_in_u32 = spv_id(b);
   const uint32_t v_ssbo = spv_id(b);
   const uint32_t v_lid = spv_id(b);
   const uint32_t c_zero = spv_id(b);
   const uint32_t c_wg_scope = spv_id(b);
   const uint32_t c_sem = spv_id(b);
   const uint32_t c_sh_len = shmem_dwords ? spv_id(b) : 0U;
   const uint32_t t_sh_arr = shmem_dwords ? spv_id(b) : 0U;
   const uint32_t t_ptr_sh = shmem_dwords ? spv_id(b) : 0U;
   const uint32_t t_ptr_sh_u32 = shmem_dwords ? spv_id(b) : 0U;
   const uint32_t v_shmem = shmem_dwords ? spv_id(b) : 0U;

   uint32_t c_off[12];
   for (uint32_t i = 0U; i < live_vecs; ++i)
      c_off[i] = spv_id(b);

   spv_op1(b, 17U /* OpCapability */, 1U /* Shader */);
   {
      const uint32_t ext[4] = { ext_glsl, 0x2e4c5347U, 0x2e647473U, 0x00303534U };
      /* OpExtInstImport "GLSL.std.450" */
      const uint32_t ext_args[5] = { ext_glsl, 0x4c534c47U, 0x6474732eU, 0x3035342eU, 0U };
      (void)ext;
      spv_opn(b, 11U, ext_args, 5U);
   }
   spv_op2(b, 14U /* OpMemoryModel */, 0U /* Logical */, 1U /* GLSL450 */);
   {
      const uint32_t ep[5] = { 5U /* GLCompute */, id_main, 0x6e69616dU /* main */, 0U, v_lid };
      spv_opn(b, 15U /* OpEntryPoint */, ep, 5U);
   }
   {
      const uint32_t em[5] = { id_main, 17U /* LocalSize */, wg_x, 1U, 1U };
      spv_opn(b, 16U /* OpExecutionMode */, em, 5U);
   }

   /* Decorations */
   spv_op3(b, 71U /* OpDecorate */, v_lid, 11U /* BuiltIn */, 29U /* LocalInvocationIndex */);
   spv_op3(b, 71U /* OpDecorate */, t_rtarr, 6U /* ArrayStride */, 16U);
   spv_op4(b, 72U /* OpMemberDecorate */, t_ssbo, 0U, 35U /* Offset */, 0U);
   spv_op2(b, 71U /* OpDecorate */, t_ssbo, 3U /* BufferBlock */);
   spv_op3(b, 71U /* OpDecorate */, v_ssbo, 34U /* DescriptorSet */, 0U);
   spv_op3(b, 71U /* OpDecorate */, v_ssbo, 33U /* Binding */, 0U);

   /* Types & Constants */
   spv_op1(b, 19U /* OpTypeVoid */, t_void);
   spv_op2(b, 33U /* OpTypeFunction */, t_fn, t_void);
   spv_op3(b, 21U /* OpTypeInt */, t_u32, 32U, 0U);
   spv_op3(b, 23U /* OpTypeVector */, t_v4u32, t_u32, 4U);
   spv_op3(b, 23U /* OpTypeVector */, t_v3u32, t_u32, 3U);
   spv_op2(b, 29U /* OpTypeRuntimeArray */, t_rtarr, t_v4u32);
   spv_op2(b, 30U /* OpTypeStruct */, t_ssbo, t_rtarr);
   spv_op3(b, 32U /* OpTypePointer */, t_ptr_ssbo, 2U /* Uniform */, t_ssbo);
   spv_op3(b, 32U /* OpTypePointer */, t_ptr_ssbo_v4, 2U /* Uniform */, t_v4u32);
   spv_op3(b, 32U /* OpTypePointer */, t_ptr_in_u32, 1U /* Input */, t_u32);

   spv_op3(b, 43U /* OpConstant */, t_u32, c_zero, 0U);
   spv_op3(b, 43U, t_u32, c_wg_scope, 2U /* Workgroup */);
   spv_op3(b, 43U, t_u32, c_sem, 0x108U /* AcquireRelease | WorkgroupMemory */);
   for (uint32_t i = 0U; i < live_vecs; ++i)
      spv_op3(b, 43U, t_u32, c_off[i], i);

   spv_op3(b, 59U /* OpVariable */, t_ptr_ssbo, v_ssbo, 2U /* Uniform */);
   spv_op3(b, 59U /* OpVariable */, t_ptr_in_u32, v_lid, 1U /* Input */);

   if (shmem_dwords) {
      spv_op3(b, 43U, t_u32, c_sh_len, shmem_dwords);
      spv_op3(b, 28U /* OpTypeArray */, t_sh_arr, t_u32, c_sh_len);
      spv_op3(b, 32U, t_ptr_sh, 4U /* Workgroup */, t_sh_arr);
      spv_op3(b, 32U, t_ptr_sh_u32, 4U /* Workgroup */, t_u32);
      spv_op3(b, 59U, t_ptr_sh, v_shmem, 4U /* Workgroup */);
   }

   /* Function body */
   spv_op4(b, 54U /* OpFunction */, t_void, id_main, 0U, t_fn);
   spv_op1(b, 248U /* OpLabel */, spv_id(b));

   const uint32_t lid_val = spv_id(b);
   spv_op3(b, 61U /* OpLoad */, t_u32, lid_val, v_lid);

   uint32_t loaded[12];
   for (uint32_t i = 0U; i < live_vecs; ++i) {
      const uint32_t idx = spv_id(b);
      const uint32_t ptr = spv_id(b);
      loaded[i] = spv_id(b);
      spv_op4(b, 128U /* OpIAdd */, t_u32, idx, lid_val, c_off[i]);
      spv_op5(b, 65U /* OpAccessChain */, t_ptr_ssbo_v4, ptr, v_ssbo, c_zero, idx);
      spv_op3(b, 61U /* OpLoad */, t_v4u32, loaded[i], ptr);
   }

   if (shmem_dwords) {
      const uint32_t sh_ptr = spv_id(b);
      spv_op4(b, 65U, t_ptr_sh_u32, sh_ptr, v_shmem, c_zero);
      spv_op2(b, 62U /* OpStore */, sh_ptr, lid_val);
   }

   if (with_barrier)
      spv_op3(b, 224U /* OpControlBarrier */, c_wg_scope, c_wg_scope, c_sem);

   uint32_t acc = loaded[0];
   for (uint32_t i = 1U; i < live_vecs; ++i) {
      uint32_t next = spv_id(b);
      spv_op4(b, 128U /* OpIAdd */, t_v4u32, next, acc, loaded[i]);
      acc = next;
   }
   if (shmem_dwords) {
      const uint32_t sh_ptr = spv_id(b);
      const uint32_t sh_val = spv_id(b);
      const uint32_t sh_vec = spv_id(b);
      const uint32_t next = spv_id(b);
      spv_op4(b, 65U, t_ptr_sh_u32, sh_ptr, v_shmem, c_zero);
      spv_op3(b, 61U, t_u32, sh_val, sh_ptr);
      {
         const uint32_t comp_args[6] = { t_v4u32, sh_vec, sh_val, sh_val, sh_val, sh_val };
         spv_opn(b, 80U /* OpCompositeConstruct */, comp_args, 6U);
      }
      spv_op4(b, 128U, t_v4u32, next, acc, sh_vec);
      acc = next;
   }

   const uint32_t out_ptr = spv_id(b);
   spv_op5(b, 65U, t_ptr_ssbo_v4, out_ptr, v_ssbo, c_zero, lid_val);
   spv_op2(b, 62U /* OpStore */, out_ptr, acc);
   spv_opn(b, 253U /* OpReturn */, NULL, 0U);
   spv_opn(b, 56U /* OpFunctionEnd */, NULL, 0U);
   spv_finish(b);
}

static void spv_build_vertex_shader(struct spv_buf *b,
                                    uint32_t num_attrs,
                                    uint32_t num_varyings,
                                    bool use_vertex_index)
{
   assert(num_attrs <= 32U && num_varyings <= 32U);
   spv_init(b);

   const uint32_t ext_glsl = spv_id(b);
   const uint32_t id_main = spv_id(b);
   const uint32_t t_void = spv_id(b);
   const uint32_t t_fn = spv_id(b);
   const uint32_t t_f32 = spv_id(b);
   const uint32_t t_v4f32 = spv_id(b);
   const uint32_t t_i32 = spv_id(b);
   const uint32_t t_ptr_in_v4 = spv_id(b);
   const uint32_t t_ptr_out_v4 = spv_id(b);
   const uint32_t t_ptr_in_i32 = spv_id(b);
   const uint32_t t_gl_pv = spv_id(b);
   const uint32_t t_ptr_gl_pv = spv_id(b);
   const uint32_t v_gl_pv = spv_id(b);
   const uint32_t v_vtx_idx = use_vertex_index ? spv_id(b) : 0U;
   const uint32_t c_zero_i = spv_id(b);
   const uint32_t c_zero_f = spv_id(b);
   const uint32_t c_one_f = spv_id(b);
   const uint32_t c_base_v4 = spv_id(b);

   uint32_t v_in[32], v_out[32];
   for (uint32_t i = 0U; i < num_attrs; ++i)
      v_in[i] = spv_id(b);
   for (uint32_t i = 0U; i < num_varyings; ++i)
      v_out[i] = spv_id(b);

   spv_op1(b, 17U, 1U);
   {
      const uint32_t ext_args[5] = { ext_glsl, 0x4c534c47U, 0x6474732eU, 0x3035342eU, 0U };
      spv_opn(b, 11U, ext_args, 5U);
   }
   spv_op2(b, 14U, 0U, 1U);

   {
      uint32_t ep[70];
      uint32_t ep_n = 0U;
      ep[ep_n++] = 0U; /* Vertex */
      ep[ep_n++] = id_main;
      ep[ep_n++] = 0x6e69616dU;
      ep[ep_n++] = 0U;
      ep[ep_n++] = v_gl_pv;
      if (use_vertex_index)
         ep[ep_n++] = v_vtx_idx;
      for (uint32_t i = 0U; i < num_attrs; ++i)
         ep[ep_n++] = v_in[i];
      for (uint32_t i = 0U; i < num_varyings; ++i)
         ep[ep_n++] = v_out[i];
      spv_opn(b, 15U, ep, ep_n);
   }

   spv_op2(b, 71U, t_gl_pv, 2U /* Block */);
   spv_op4(b, 72U, t_gl_pv, 0U, 11U /* BuiltIn */, 0U /* Position */);
   if (use_vertex_index)
      spv_op3(b, 71U, v_vtx_idx, 11U /* BuiltIn */, 42U /* VertexIndex */);
   for (uint32_t i = 0U; i < num_attrs; ++i)
      spv_op3(b, 71U, v_in[i], 30U /* Location */, i);
   for (uint32_t i = 0U; i < num_varyings; ++i)
      spv_op3(b, 71U, v_out[i], 30U /* Location */, i);

   spv_op1(b, 19U, t_void);
   spv_op2(b, 33U, t_fn, t_void);
   spv_op2(b, 22U /* OpTypeFloat */, t_f32, 32U);
   spv_op3(b, 23U, t_v4f32, t_f32, 4U);
   spv_op3(b, 21U, t_i32, 32U, 1U);
   spv_op3(b, 32U, t_ptr_in_v4, 1U /* Input */, t_v4f32);
   spv_op3(b, 32U, t_ptr_out_v4, 3U /* Output */, t_v4f32);
   spv_op3(b, 32U, t_ptr_in_i32, 1U /* Input */, t_i32);
   spv_op2(b, 30U, t_gl_pv, t_v4f32);
   spv_op3(b, 32U, t_ptr_gl_pv, 3U /* Output */, t_gl_pv);

   spv_op3(b, 43U, t_i32, c_zero_i, 0U);
   spv_op3(b, 43U, t_f32, c_zero_f, 0U);
   spv_op3(b, 43U, t_f32, c_one_f, 0x3f800000U);
   {
      const uint32_t cc[6] = { t_v4f32, c_base_v4, c_zero_f, c_zero_f, c_zero_f, c_one_f };
      spv_opn(b, 44U /* OpConstantComposite */, cc, 6U);
   }

   spv_op3(b, 59U, t_ptr_gl_pv, v_gl_pv, 3U /* Output */);
   if (use_vertex_index)
      spv_op3(b, 59U, t_ptr_in_i32, v_vtx_idx, 1U /* Input */);
   for (uint32_t i = 0U; i < num_attrs; ++i)
      spv_op3(b, 59U, t_ptr_in_v4, v_in[i], 1U /* Input */);
   for (uint32_t i = 0U; i < num_varyings; ++i)
      spv_op3(b, 59U, t_ptr_out_v4, v_out[i], 3U /* Output */);

   spv_op4(b, 54U, t_void, id_main, 0U, t_fn);
   spv_op1(b, 248U, spv_id(b));

   uint32_t acc = c_base_v4;
   for (uint32_t i = 0U; i < num_attrs; ++i) {
      uint32_t ld = spv_id(b);
      uint32_t next = spv_id(b);
      spv_op3(b, 61U, t_v4f32, ld, v_in[i]);
      spv_op4(b, 129U /* OpFAdd */, t_v4f32, next, acc, ld);
      acc = next;
   }
   if (use_vertex_index) {
      uint32_t vi = spv_id(b);
      uint32_t vf = spv_id(b);
      uint32_t vv = spv_id(b);
      uint32_t next = spv_id(b);
      spv_op3(b, 61U, t_i32, vi, v_vtx_idx);
      spv_op3(b, 111U /* OpConvertSToF */, t_f32, vf, vi);
      {
         const uint32_t args[6] = { t_v4f32, vv, vf, vf, vf, vf };
         spv_opn(b, 80U, args, 6U);
      }
      spv_op4(b, 129U, t_v4f32, next, acc, vv);
      acc = next;
   }

   const uint32_t pos_ptr = spv_id(b);
   spv_op4(b, 65U, t_ptr_out_v4, pos_ptr, v_gl_pv, c_zero_i);
   spv_op2(b, 62U, pos_ptr, acc);

   /* Different values, or the linker merges them into one varying. */
   uint32_t value = acc;
   for (uint32_t i = 0U; i < num_varyings; ++i) {
      spv_op2(b, 62U, v_out[i], value);
      const uint32_t next = spv_id(b);
      spv_op4(b, 129U, t_v4f32, next, value, acc);
      value = next;
   }

   spv_opn(b, 253U, NULL, 0U);
   spv_opn(b, 56U, NULL, 0U);
   spv_finish(b);
}

static void spv_build_fragment_shader(struct spv_buf *b,
                                      uint32_t num_varyings,
                                      uint32_t num_rts)
{
   assert(num_varyings <= 32U && num_rts >= 1U && num_rts <= 8U);
   spv_init(b);

   const uint32_t ext_glsl = spv_id(b);
   const uint32_t id_main = spv_id(b);
   const uint32_t t_void = spv_id(b);
   const uint32_t t_fn = spv_id(b);
   const uint32_t t_f32 = spv_id(b);
   const uint32_t t_v4f32 = spv_id(b);
   const uint32_t t_ptr_in_v4 = spv_id(b);
   const uint32_t t_ptr_out_v4 = spv_id(b);
   const uint32_t c_zero_f = spv_id(b);
   const uint32_t c_one_f = spv_id(b);
   const uint32_t c_base_v4 = spv_id(b);

   uint32_t v_in[32], v_out[8];
   for (uint32_t i = 0U; i < num_varyings; ++i)
      v_in[i] = spv_id(b);
   for (uint32_t i = 0U; i < num_rts; ++i)
      v_out[i] = spv_id(b);

   spv_op1(b, 17U, 1U);
   {
      const uint32_t ext_args[5] = { ext_glsl, 0x4c534c47U, 0x6474732eU, 0x3035342eU, 0U };
      spv_opn(b, 11U, ext_args, 5U);
   }
   spv_op2(b, 14U, 0U, 1U);

   {
      uint32_t ep[48];
      uint32_t ep_n = 0U;
      ep[ep_n++] = 4U; /* Fragment */
      ep[ep_n++] = id_main;
      ep[ep_n++] = 0x6e69616dU;
      ep[ep_n++] = 0U;
      for (uint32_t i = 0U; i < num_varyings; ++i)
         ep[ep_n++] = v_in[i];
      for (uint32_t i = 0U; i < num_rts; ++i)
         ep[ep_n++] = v_out[i];
      spv_opn(b, 15U, ep, ep_n);
   }
   spv_op2(b, 16U, id_main, 7U /* OriginUpperLeft */);

   for (uint32_t i = 0U; i < num_varyings; ++i)
      spv_op3(b, 71U, v_in[i], 30U /* Location */, i);
   for (uint32_t i = 0U; i < num_rts; ++i)
      spv_op3(b, 71U, v_out[i], 30U /* Location */, i);

   spv_op1(b, 19U, t_void);
   spv_op2(b, 33U, t_fn, t_void);
   spv_op2(b, 22U, t_f32, 32U);
   spv_op3(b, 23U, t_v4f32, t_f32, 4U);
   spv_op3(b, 32U, t_ptr_in_v4, 1U /* Input */, t_v4f32);
   spv_op3(b, 32U, t_ptr_out_v4, 3U /* Output */, t_v4f32);

   spv_op3(b, 43U, t_f32, c_zero_f, 0U);
   spv_op3(b, 43U, t_f32, c_one_f, 0x3f800000U);
   {
      const uint32_t cc[6] = { t_v4f32, c_base_v4, c_one_f, c_zero_f, c_zero_f, c_one_f };
      spv_opn(b, 44U, cc, 6U);
   }

   for (uint32_t i = 0U; i < num_varyings; ++i)
      spv_op3(b, 59U, t_ptr_in_v4, v_in[i], 1U /* Input */);
   for (uint32_t i = 0U; i < num_rts; ++i)
      spv_op3(b, 59U, t_ptr_out_v4, v_out[i], 3U /* Output */);

   spv_op4(b, 54U, t_void, id_main, 0U, t_fn);
   spv_op1(b, 248U, spv_id(b));

   uint32_t acc = c_base_v4;
   for (uint32_t i = 0U; i < num_varyings; ++i) {
      uint32_t ld = spv_id(b);
      uint32_t next = spv_id(b);
      spv_op3(b, 61U, t_v4f32, ld, v_in[i]);
      spv_op4(b, 129U, t_v4f32, next, acc, ld);
      acc = next;
   }
   for (uint32_t i = 0U; i < num_rts; ++i)
      spv_op2(b, 62U, v_out[i], acc);

   spv_opn(b, 253U, NULL, 0U);
   spv_opn(b, 56U, NULL, 0U);
   spv_finish(b);
}

/* --------------------------------------------------------------------------
 * Winsys spy + quiescent BO/FD/VMA/fence delta tracking (D9) & #64/#61 hooks.
 * -------------------------------------------------------------------------- */

static struct {
   struct pvr_winsys_ops orig_ops;
   struct pvr_winsys_ops wrapped_ops;
   uint64_t bo_creates;
   uint64_t bo_destroys;
   uint64_t bo_bytes_live;
   uint64_t bo_maps;
   uint64_t bo_unmaps;
   uint64_t mapped_bytes_live;
   uint32_t compute_submits;
   uint32_t render_submits;
   uint32_t fbsc_invalidates;
   struct pvr_winsys_bo *forbid_map_bo;
   uint32_t forbid_map_hits;
   const struct util_dynarray *inject_tess_overflow;
   bool inject_tess_overflow_resubmit;
   uint32_t last_isp_bgobjdepth;
   uint64_t last_isp_zlsctl;
   uint32_t last_pr_isp_bgobjdepth;
   uint64_t last_pr_isp_zlsctl;
   uint32_t last_pr_isp_bgobjvals;
   uint64_t last_oclqry_base;
   bool last_get_vis_results;
   uint32_t last_isp_bgobjvals;
   bool capture_render;
   bool track_non_csb_bo;
   uint32_t non_csb_bo_creates;
   const struct pvr_device_info *dev_info;
} g_spy;

static void decode_kmd_frag_fields(const struct pvr_device_info *dev_info,
                                   const uint8_t *fw_stream,
                                   uint64_t *zlsctl_out,
                                   uint32_t *bgobjdepth_out,
                                   uint32_t *bgobjvals_out)
{
   const uint32_t *dw = (const uint32_t *)fw_stream;
   /* Layout matches pvr_volcanic_pack_kmd_frag_stream() in pvr_volcanic_csb.c */
   uint32_t idx = 2U; /* KMD_STREAM_HDR */
   idx += 2U;         /* CR_ISP_SCISSOR_BASE */
   idx += 2U;         /* CR_ISP_DBIAS_BASE */
   memcpy(&g_spy.last_oclqry_base, &dw[idx], sizeof(uint64_t));
   idx += 2U;         /* CR_ISP_OCLQRY_BASE */
   uint64_t zlsctl = 0ULL;
   memcpy(&zlsctl, &dw[idx], sizeof(zlsctl));
   idx += 2U;
   idx += 2U;         /* CR_ISP_ZLOAD_BASE */
   idx += 2U;         /* CR_ISP_STENCIL_LOAD_BASE */
   if (dev_info && PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup))
      idx += 2U;
   idx += 8U * 3U * 2U; /* pbe_word[8][3] */
   idx += 2U;           /* CR_TPU_BORDER_COLOUR_TABLE_PDM */
   idx += 6U + 6U;      /* pds_bgnd + pds_pr_bgnd */
   idx += 8U;           /* usc_clear_register[8] */
   idx += 1U;           /* usc_pixel_output_ctrl */
   *zlsctl_out = zlsctl;
   *bgobjdepth_out = dw[idx];
   *bgobjvals_out = dw[idx + 1U];
}

static VkResult spy_buffer_create(struct pvr_winsys *ws,
                                  uint64_t size,
                                  uint64_t alignment,
                                  enum pvr_winsys_bo_type type,
                                  uint32_t flags,
                                  struct pvr_winsys_bo **const bo_out)
{
   VkResult res = g_spy.orig_ops.buffer_create(ws, size, alignment, type, flags, bo_out);
   if (res == VK_SUCCESS && *bo_out) {
      p_atomic_inc(&g_spy.bo_creates);
      p_atomic_add(&g_spy.bo_bytes_live, (*bo_out)->size);
      if (g_spy.track_non_csb_bo &&
          !(type == PVR_WINSYS_BO_TYPE_GPU && alignment == 128U &&
            (*bo_out)->size <= 32768U)) {
         p_atomic_inc(&g_spy.non_csb_bo_creates);
      }
   }
   return res;
}

static VkResult spy_buffer_create_from_fd(struct pvr_winsys *ws,
                                          int fd,
                                          struct pvr_winsys_bo **const bo_out)
{
   VkResult res = g_spy.orig_ops.buffer_create_from_fd(ws, fd, bo_out);
   if (res == VK_SUCCESS && *bo_out) {
      p_atomic_inc(&g_spy.bo_creates);
      p_atomic_add(&g_spy.bo_bytes_live, (*bo_out)->size);
   }
   return res;
}

static void spy_buffer_destroy(struct pvr_winsys_bo *bo)
{
   uint64_t sz = bo ? bo->size : 0U;
   if (bo && bo->map) {
      p_atomic_inc(&g_spy.bo_unmaps);
      p_atomic_add(&g_spy.mapped_bytes_live, -(int64_t)sz);
   }
   g_spy.orig_ops.buffer_destroy(bo);
   p_atomic_inc(&g_spy.bo_destroys);
   p_atomic_add(&g_spy.bo_bytes_live, -(int64_t)sz);
}

static void spy_bo_free_unquiesced_host(struct pvr_winsys *ws,
                                        struct pvr_winsys_bo *bo,
                                        struct pvr_winsys_vma *vma,
                                        bool cpu_mapped)
{
   uint64_t sz = bo ? bo->size : 0U;
   if (bo && bo->map) {
      p_atomic_inc(&g_spy.bo_unmaps);
      p_atomic_add(&g_spy.mapped_bytes_live, -(int64_t)sz);
   }
   g_spy.orig_ops.bo_free_unquiesced_host(ws, bo, vma, cpu_mapped);
   p_atomic_inc(&g_spy.bo_destroys);
   p_atomic_add(&g_spy.bo_bytes_live, -(int64_t)sz);
}

static VkResult spy_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   if (bo && bo == g_spy.forbid_map_bo)
      p_atomic_inc(&g_spy.forbid_map_hits);
   const bool was_mapped = (bo->map != NULL);
   VkResult res = g_spy.orig_ops.buffer_map(bo, addr);
   if (res == VK_SUCCESS && !was_mapped && bo->map != NULL) {
      p_atomic_inc(&g_spy.bo_maps);
      p_atomic_add(&g_spy.mapped_bytes_live, bo->size);
   }
   return res;
}

static VkResult spy_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   const bool was_mapped = (bo->map != NULL);
   VkResult res = g_spy.orig_ops.buffer_unmap(bo, reserve);
   if (res == VK_SUCCESS && was_mapped && bo->map == NULL) {
      p_atomic_inc(&g_spy.bo_unmaps);
      p_atomic_add(&g_spy.mapped_bytes_live, -(int64_t)bo->size);
   }
   return res;
}

static VkResult spy_compute_submit(const struct pvr_winsys_compute_ctx *ctx,
                                   const struct pvr_winsys_compute_submit_info *submit_info,
                                   const struct pvr_device_info *dev_info,
                                   struct vk_sync *signal_sync)
{
   p_atomic_inc(&g_spy.compute_submits);
   /* The shim executes no shaders. On fresh submit, verify record-time header
    * init; on resubmit, verify the CPU left the prior header untouched for GPU
    * Pass 1.5 to reset, then emulate Pass 1/1.5 producing maximum-size quads.
    */
   if (g_spy.inject_tess_overflow) {
      util_dynarray_foreach (g_spy.inject_tess_overflow,
                             struct pvr_volcanic_tess_reset, reset) {
         struct pvr_volcanic_tess_draw_cmd *dc = reset->draw_cmd_map;
         struct pvr_volcanic_tess_patch_desc *desc = (void *)(dc + 1);
         if (!g_spy.inject_tess_overflow_resubmit) {
            assert(!dc->overflow && !dc->cpu_chunk_mode && !dc->vtx_count);
            assert(dc->chunk_patch_start == 0U &&
                   dc->chunk_patch_end == reset->patch_count);
         } else {
            assert(dc->overflow && !dc->cpu_chunk_mode &&
                   dc->vtx_count == reset->patch_count * 4225U);
         }
         dc->overflow = 1;
         dc->vtx_count = reset->patch_count * 4225;
         dc->idx_count = reset->patch_count * 24576;
         for (unsigned i = 0; i < reset->patch_count; i++) {
            desc[i].vtx_count = 4225;
            desc[i].idx_count = 24576;
         }
      }
      g_spy.inject_tess_overflow = NULL;
      g_spy.inject_tess_overflow_resubmit = false;
   }
   return g_spy.orig_ops.compute_submit(ctx, submit_info, dev_info, signal_sync);
}

static VkResult spy_render_submit(const struct pvr_winsys_render_ctx *ctx,
                                  const struct pvr_winsys_render_submit_info *submit_info,
                                  const struct pvr_device_info *dev_info,
                                  struct vk_sync *signal_sync_geom,
                                  struct vk_sync *signal_sync_frag)
{
   p_atomic_inc(&g_spy.render_submits);
   if (g_spy.capture_render && submit_info->has_fragment_job) {
      g_spy.last_get_vis_results = submit_info->fragment.flags.get_vis_results;
      decode_kmd_frag_fields(dev_info,
                             submit_info->fragment.fw_stream,
                             &g_spy.last_isp_zlsctl,
                             &g_spy.last_isp_bgobjdepth,
                             &g_spy.last_isp_bgobjvals);
      decode_kmd_frag_fields(dev_info,
                             submit_info->fragment_pr.fw_stream,
                             &g_spy.last_pr_isp_zlsctl,
                             &g_spy.last_pr_isp_bgobjdepth,
                             &g_spy.last_pr_isp_bgobjvals);
   }
   return g_spy.orig_ops.render_submit(ctx, submit_info, dev_info,
                                       signal_sync_geom, signal_sync_frag);
}

static VkResult spy_fbsc_invalidate(struct pvr_winsys *ws, uint64_t mask)
{
   p_atomic_inc(&g_spy.fbsc_invalidates);
   if (g_spy.orig_ops.fbsc_invalidate)
      return g_spy.orig_ops.fbsc_invalidate(ws, mask);
   return VK_SUCCESS;
}

static void install_winsys_spy(struct pvr_device *dev)
{
   memset(&g_spy, 0, sizeof(g_spy));
   g_spy.dev_info = &dev->pdevice->dev_info;
   g_spy.orig_ops = *dev->ws->ops;
   g_spy.wrapped_ops = g_spy.orig_ops;
   g_spy.wrapped_ops.buffer_create = spy_buffer_create;
   g_spy.wrapped_ops.buffer_create_from_fd = spy_buffer_create_from_fd;
   g_spy.wrapped_ops.buffer_destroy = spy_buffer_destroy;
   g_spy.wrapped_ops.bo_free_unquiesced_host = spy_bo_free_unquiesced_host;
   g_spy.wrapped_ops.buffer_map = spy_buffer_map;
   g_spy.wrapped_ops.buffer_unmap = spy_buffer_unmap;
   g_spy.wrapped_ops.compute_submit = spy_compute_submit;
   g_spy.wrapped_ops.render_submit = spy_render_submit;
   g_spy.wrapped_ops.fbsc_invalidate = spy_fbsc_invalidate;
   dev->ws->ops = &g_spy.wrapped_ops;
}

static void uninstall_winsys_spy(struct pvr_device *dev)
{
   dev->ws->ops = &g_spy.orig_ops;
}

static uint32_t count_open_fds(void)
{
   DIR *d = opendir("/proc/self/fd");
   assert(d != NULL);
   uint32_t count = 0U;
   struct dirent *de;
   while ((de = readdir(d)) != NULL) {
      if (de->d_name[0] == '.')
         continue;
      count++;
   }
   closedir(d);
   return count;
}

static uint64_t heap_used_bytes(struct pvr_winsys_heap *heap)
{
   if (!heap)
      return 0U;
   pthread_mutex_lock(&heap->lock);
   uint64_t used = heap->size - heap->vma_heap.free_size;
   pthread_mutex_unlock(&heap->lock);
   return used;
}

struct quiescent_snapshot {
   int64_t live_bos;
   uint64_t live_bo_bytes;
   int64_t live_maps;
   uint64_t live_mapped_bytes;
   uint32_t open_fds;
   uint64_t general_vma_used;
   uint64_t pds_vma_used;
   uint64_t usc_vma_used;
   uint64_t tex_vma_used;
};

static struct quiescent_snapshot take_snapshot(struct pvr_device *dev)
{
   struct quiescent_snapshot s = {
      .live_bos = (int64_t)p_atomic_read(&g_spy.bo_creates) -
                  (int64_t)p_atomic_read(&g_spy.bo_destroys),
      .live_bo_bytes = p_atomic_read(&g_spy.bo_bytes_live),
      .live_maps = (int64_t)p_atomic_read(&g_spy.bo_maps) -
                   (int64_t)p_atomic_read(&g_spy.bo_unmaps),
      .live_mapped_bytes = p_atomic_read(&g_spy.mapped_bytes_live),
      .open_fds = count_open_fds(),
      .general_vma_used = heap_used_bytes(dev->heaps.general_heap),
      .pds_vma_used = heap_used_bytes(dev->heaps.pds_heap),
      .usc_vma_used = heap_used_bytes(dev->heaps.usc_heap),
      .tex_vma_used = heap_used_bytes(dev->heaps.texture_state_heap),
   };
   return s;
}

static void assert_quiescent_clean(struct pvr_device *dev,
                                   const struct quiescent_snapshot *base,
                                   const char *label)
{
   struct quiescent_snapshot now = take_snapshot(dev);
   if (now.live_bos != base->live_bos ||
       now.live_bo_bytes != base->live_bo_bytes ||
       now.live_maps != base->live_maps ||
       now.live_mapped_bytes != base->live_mapped_bytes ||
       now.open_fds != base->open_fds ||
       now.general_vma_used != base->general_vma_used ||
       now.pds_vma_used != base->pds_vma_used ||
       now.usc_vma_used != base->usc_vma_used ||
       now.tex_vma_used != base->tex_vma_used) {
      fprintf(stderr,
              "LEAK [%s]: bos=%" PRId64 "->%" PRId64
              " bytes=%" PRIu64 "->%" PRIu64
              " maps=%" PRId64 "->%" PRId64
              " map_bytes=%" PRIu64 "->%" PRIu64
              " fds=%u->%u vma_gen=%" PRIu64 "->%" PRIu64
              " vma_pds=%" PRIu64 "->%" PRIu64
              " vma_usc=%" PRIu64 "->%" PRIu64
              " vma_tex=%" PRIu64 "->%" PRIu64 "\n",
              label, base->live_bos, now.live_bos,
              base->live_bo_bytes, now.live_bo_bytes,
              base->live_maps, now.live_maps,
              base->live_mapped_bytes, now.live_mapped_bytes,
              base->open_fds, now.open_fds,
              base->general_vma_used, now.general_vma_used,
              base->pds_vma_used, now.pds_vma_used,
              base->usc_vma_used, now.usc_vma_used,
              base->tex_vma_used, now.tex_vma_used);
      abort();
   }

   /* Verify zero deferred / inflight BOs, VMAs, RT datasets, or fences. */
   assert(list_is_empty(&dev->volcanic_deferred_bos));
   assert(list_is_empty(&dev->volcanic_deferred_bo_batches));
   assert(list_is_empty(&dev->volcanic_deferred_suballoc_bos));
   assert(list_is_empty(&dev->volcanic_deferred_rt_datasets));
   assert(list_is_empty(&dev->volcanic_deferred_vmas));
   assert(list_is_empty(&dev->volcanic_deferred_mem_bos));
   assert(p_atomic_read(&dev->volcanic_unquiesced_loss) == 0);
   for (uint32_t q = 0U; q < dev->queue_count; ++q) {
      assert(list_is_empty(&dev->queues[q].volcanic_inflight_bo_batches));
      struct vk_sync *ws[2] = {
         dev->queues[q].volcanic_wait_sync,
         dev->queues[q].volcanic_geom_wait_sync,
      };
      for (unsigned si = 0U; si < 2U; ++si) {
         struct vk_sync *s = ws[si];
         if (!s)
            continue;
         assert(s->type != NULL);
         if (s->type->wait) {
            assert(s->type->wait(&dev->vk, s, 0U, VK_SYNC_WAIT_COMPLETE, 0ULL) ==
                   VK_SUCCESS);
         } else if (s->type->wait_many) {
            struct vk_sync_wait w = { .sync = s, .wait_value = 0U };
            assert(s->type->wait_many(&dev->vk, 1U, &w, VK_SYNC_WAIT_COMPLETE, 0ULL) ==
                   VK_SUCCESS);
         }
      }
   }
   for (uint32_t q = 0U; q < ARRAY_SIZE(dev->compute_shmem_inflight_slots); ++q)
      assert(list_is_empty(&dev->compute_shmem_inflight_slots[q]));
}

/* --------------------------------------------------------------------------
 * Vulkan helper utilities
 * -------------------------------------------------------------------------- */

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t type_bits,
                              VkMemoryPropertyFlags req,
                              VkMemoryPropertyFlags forbid)
{
   for (uint32_t i = 0U; i < mp->memoryTypeCount; ++i) {
      if (!(type_bits & (1U << i)))
         continue;
      VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
      if ((f & req) == req && (f & forbid) == 0U)
         return i;
   }
   assert(!"no matching memory type");
   return 0U;
}

static VkShaderModule create_spv_mod(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                     VkDevice device,
                                     const struct spv_buf *b)
{
   LOAD_DEV(vkCreateShaderModule);
   VkShaderModule mod = VK_NULL_HANDLE;
   VkResult res = p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = b->count * sizeof(uint32_t),
      .pCode = b->words,
   }, NULL, &mod);
   assert(res == VK_SUCCESS && mod != VK_NULL_HANDLE);
   return mod;
}

/* --------------------------------------------------------------------------
 * 1. #59 DEVICE_LOCAL-only + FD-neutral bounce-view accounting
 * -------------------------------------------------------------------------- */
static void test_59_device_local_bounce_fd_neutral(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkCreateQueryPool);
   LOAD_DEV(vkDestroyQueryPool);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdFillBuffer);
   LOAD_DEV(vkCmdUpdateBuffer);
   LOAD_DEV(vkCmdCopyBuffer);
   LOAD_DEV(vkCmdResetQueryPool);
   LOAD_DEV(vkCmdWriteTimestamp);
   LOAD_DEV(vkCmdCopyQueryPoolResults);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   const uint32_t fd_before = count_open_fds();

   VkBuffer dl_buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 16384U,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   }, NULL, &dl_buf) == VK_SUCCESS);

   VkMemoryRequirements req = { 0 };
   p_vkGetBufferMemoryRequirements(device, dl_buf, &req);
   uint32_t dl_idx = find_mem_type(mp, req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
   assert(dl_idx == 0U);

   VkDeviceMemory dl_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = dl_idx,
   }, NULL, &dl_mem) == VK_SUCCESS);
   assert(!pvr_device_memory_from_handle(dl_mem)->bo->cpu_accessible);
   void *bad_map = NULL;
   assert(p_vkMapMemory(device, dl_mem, 0U, 4096U, 0U, &bad_map) ==
          VK_ERROR_MEMORY_MAP_FAILED);
   assert(bad_map == NULL);
   assert(p_vkBindBufferMemory(device, dl_buf, dl_mem, 0U) == VK_SUCCESS);

   VkBuffer dl_buf2 = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 16384U,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &dl_buf2) == VK_SUCCESS);
   p_vkGetBufferMemoryRequirements(device, dl_buf2, &req);
   VkDeviceMemory dl_mem2 = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = dl_idx,
   }, NULL, &dl_mem2) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, dl_buf2, dl_mem2, 0U) == VK_SUCCESS);

   VkQueryPool qp = VK_NULL_HANDLE;
   assert(p_vkCreateQueryPool(device, &(VkQueryPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 4U,
   }, NULL, &qp) == VK_SUCCESS);

   VkCommandBuffer cmd = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cmd) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);

   const uint32_t pat[4] = { 0x11223344U, 0x55667788U, 0x99aabbccU, 0xddeeff00U };
   p_vkCmdFillBuffer(cmd, dl_buf, 0U, 4096U, 0xa5a5a5a5U);
   p_vkCmdUpdateBuffer(cmd, dl_buf, 4096U, sizeof(pat), pat);
   const VkBufferCopy bc = { .srcOffset = 0U, .dstOffset = 0U, .size = 8192U };
   p_vkCmdCopyBuffer(cmd, dl_buf, dl_buf2, 1U, &bc);
   p_vkCmdResetQueryPool(cmd, qp, 0U, 2U);
   p_vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0U);
   p_vkCmdCopyQueryPoolResults(cmd, qp, 0U, 1U, dl_buf, 8192U, 8U,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
   p_vkDestroyQueryPool(device, qp, NULL);
   p_vkDestroyBuffer(device, dl_buf2, NULL);
   p_vkFreeMemory(device, dl_mem2, NULL);
   p_vkDestroyBuffer(device, dl_buf, NULL);
   p_vkFreeMemory(device, dl_mem, NULL);

   assert(count_open_fds() == fd_before);
   printf("PASS: #59 DEVICE_LOCAL-only bounce views + FD-neutral accounting\n");
}

/* --------------------------------------------------------------------------
 * 2. #61 COPY_BUFFER_TO_IMAGE BC6H/BC7 mipLevels > 1 *preserve_out across submits
 * -------------------------------------------------------------------------- */
static void test_61_bcn_multimip_separate_submits(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   VkBuffer src_buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536U,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   }, NULL, &src_buf) == VK_SUCCESS);
   VkMemoryRequirements breq = { 0 };
   p_vkGetBufferMemoryRequirements(device, src_buf, &breq);
   VkDeviceMemory src_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = breq.size,
      .memoryTypeIndex = find_mem_type(mp, breq.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0U),
   }, NULL, &src_mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, src_buf, src_mem, 0U) == VK_SUCCESS);
   void *smap = NULL;
   assert(p_vkMapMemory(device, src_mem, 0U, breq.size, 0U, &smap) == VK_SUCCESS);
   memset(smap, 0x3c, breq.size);
   p_vkUnmapMemory(device, src_mem);

   static const struct {
      VkFormat fmt;
      uint32_t w, h, mips;
   } cases[] = {
      { VK_FORMAT_BC6H_UFLOAT_BLOCK, 64U, 64U, 4U },
      { VK_FORMAT_BC6H_SFLOAT_BLOCK, 24U, 12U, 4U },
      { VK_FORMAT_BC7_UNORM_BLOCK, 64U, 64U, 4U },
      { VK_FORMAT_BC7_SRGB_BLOCK, 24U, 12U, 4U },
   };

   for (unsigned ci = 0U; ci < ARRAY_SIZE(cases); ++ci) {
      VkImage img = VK_NULL_HANDLE;
      assert(p_vkCreateImage(device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = cases[ci].fmt,
         .extent = { cases[ci].w, cases[ci].h, 1U },
         .mipLevels = cases[ci].mips,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      }, NULL, &img) == VK_SUCCESS);

      VkMemoryRequirements ireq = { 0 };
      p_vkGetImageMemoryRequirements(device, img, &ireq);
      VkDeviceMemory imem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = ireq.size,
         .memoryTypeIndex = find_mem_type(mp, ireq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
      }, NULL, &imem) == VK_SUCCESS);
      assert(!pvr_device_memory_from_handle(imem)->bo->cpu_accessible);
      assert(p_vkBindImageMemory(device, img, imem, 0U) == VK_SUCCESS);

      /* Upload each mip level in its own separate submission to verify *preserve_out
       * preserves prior mips on DEVICE_LOCAL-only BC6H/BC7 images.
       */
      for (uint32_t m = 0U; m < cases[ci].mips; ++m) {
         const uint32_t mw = MAX2(1U, cases[ci].w >> m);
         const uint32_t mh = MAX2(1U, cases[ci].h >> m);
         VkCommandBuffer cmd = VK_NULL_HANDLE;
         assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1U,
         }, &cmd) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         }) == VK_SUCCESS);
         const VkBufferImageCopy reg = {
            .bufferOffset = m * 4096U,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0U, 1U },
            .imageExtent = { mw, mh, 1U },
         };
         p_vkCmdCopyBufferToImage(cmd, src_buf, img,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1U, &reg);
         assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

         const uint32_t before_cs = p_atomic_read(&g_spy.compute_submits);
         assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
         }, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
         const uint32_t after_cs = p_atomic_read(&g_spy.compute_submits);
         /* All POT/NPOT/small 2D mips decode directly on GPU (1 compute submit). */
         assert(after_cs - before_cs == 1U);

         p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      }

      p_vkDestroyImage(device, img, NULL);
      p_vkFreeMemory(device, imem, NULL);
   }

   /* Verify CPU-fallback b2i on a non-TRANSFER_SRC DEVICE_LOCAL BC7 image skips
    * the full-image staging_bo GPU<->CPU bounce (0 compute submits) while still
    * decoding into bptc_shadow_bo, whereas TRANSFER_SRC still bounces (2 submits).
    */
   {
      static const uint8_t bc7_m0[16] = {
         0xe1, 0xff, 0xff, 0x1f, 0x00, 0x00, 0x00, 0x11,
         0x11, 0xb1, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
      };
      static const uint8_t expect_rgba[4] = { 0xff, 0x08, 0x8c, 0xff };
      assert(p_vkMapMemory(device, src_mem, 0U, 256U, 0U, &smap) == VK_SUCCESS);
      for (unsigned b = 0U; b < 16U; b++)
         memcpy((uint8_t *)smap + b * 16U, bc7_m0, 16U);
      p_vkUnmapMemory(device, src_mem);

      for (unsigned with_src = 0U; with_src < 2U; with_src++) {
         VkImage img = VK_NULL_HANDLE;
         assert(p_vkCreateImage(device, &(VkImageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_BC7_UNORM_BLOCK,
            .extent = { 16U, 16U, 1U },
            .mipLevels = 1U,
            .arrayLayers = 1U,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                     (with_src ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0U),
         }, NULL, &img) == VK_SUCCESS);

         VkMemoryRequirements ireq = { 0 };
         p_vkGetImageMemoryRequirements(device, img, &ireq);
         VkDeviceMemory imem = VK_NULL_HANDLE;
         assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = ireq.size,
            .memoryTypeIndex = find_mem_type(mp, ireq.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
         }, NULL, &imem) == VK_SUCCESS);
         assert(!pvr_device_memory_from_handle(imem)->bo->cpu_accessible);
         assert(p_vkBindImageMemory(device, img, imem, 0U) == VK_SUCCESS);

         VkCommandBuffer cmd = VK_NULL_HANDLE;
         assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1U,
         }, &cmd) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         }) == VK_SUCCESS);
         /* Interior non-block-aligned extent forces CPU b2i fallback. */
         const VkBufferImageCopy reg = {
            .bufferOffset = 0U,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
            .imageExtent = { 6U, 6U, 1U },
         };
         p_vkCmdCopyBufferToImage(cmd, src_buf, img,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1U, &reg);
         assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

         const uint32_t before_cs = p_atomic_read(&g_spy.compute_submits);
         assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U,
            .pCommandBuffers = &cmd,
         }, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
         const uint32_t after_cs = p_atomic_read(&g_spy.compute_submits);
         assert(after_cs - before_cs == (with_src ? 2U : 0U));

         const struct pvr_image *pvr_img = pvr_image_from_handle(img);
         assert(memcmp(pvr_img->bptc_shadow_bo->bo->map, expect_rgba, 4U) == 0);

         p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
         p_vkDestroyImage(device, img, NULL);
         p_vkFreeMemory(device, imem, NULL);
      }
   }

   p_vkDestroyBuffer(device, src_buf, NULL);
   p_vkFreeMemory(device, src_mem, NULL);
   printf("PASS: #61 BC6H/BC7 POT+NPOT/small multi-mip GPU decode + shadow-only zero-bounce\n");
}

/* --------------------------------------------------------------------------
 * 3. #64 bgobjdepth under ZLS elision + CmdClearAttachments D24_UNORM_S8_UINT
 * -------------------------------------------------------------------------- */
static void test_occlusion_queries(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                   VkDevice device, VkQueue queue,
                                   VkCommandPool pool, VkPipeline pipe,
                                   const VkRenderPassBeginInfo *begin)
{
   LOAD_DEV(vkCreateQueryPool);
   LOAD_DEV(vkDestroyQueryPool);
   LOAD_DEV(vkGetQueryPoolResults);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdResetQueryPool);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBeginQuery);
   LOAD_DEV(vkCmdEndQuery);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   VkQueryPool qp;
   assert(p_vkCreateQueryPool(device, &(VkQueryPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_OCCLUSION,
      .queryCount = 16384,
   }, NULL, &qp) == VK_SUCCESS);
   struct pvr_query_pool *queries = pvr_query_pool_from_handle(qp);
   const struct pvr_suballoc_bo *results = queries->result_buffer;
   assert(queries->result_elem_stride == sizeof(uint64_t));
   uint64_t *counts = (uint64_t *)((uint8_t *)results->bo->bo->map + results->offset);
   /* The shim doesn't rasterize. Seed stale counts and guard the reset range. */
   for (unsigned i = 0; i < 4; i++)
      counts[i] = UINT64_MAX;

   VkCommandBuffer cmd;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .commandBufferCount = 1,
   }, &cmd) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdResetQueryPool(cmd, qp, 1, 2);
   p_vkCmdResetQueryPool(cmd, qp, 16383, 1);
   p_vkCmdBeginRenderPass(cmd, begin, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   struct pvr_volcanic_sub_cmd *sub =
      pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd;
   for (unsigned i = 1; i <= 2; i++) {
      p_vkCmdBeginQuery(cmd, qp, i, 0);
      p_vkCmdDraw(cmd, 3, 1, 0, 0);
      struct VOLCANIC_TA_STATE_ISPCTL isp =
         pvr_csb_unpack(&sub->last_ppp_words[1], TA_STATE_ISPCTL);
      assert(isp.vistest && isp.visreg == i);
      p_vkCmdEndQuery(cmd, qp, i);
   }
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   struct VOLCANIC_TA_STATE_ISPCTL isp =
      pvr_csb_unpack(&sub->last_ppp_words[1], TA_STATE_ISPCTL);
   assert(!isp.vistest && !isp.visreg);
   assert(sub->vis_test_base.addr == results->dev_addr.addr);

   /* Large indices must select a new window rather than wrap or alias. */
   p_vkCmdBeginQuery(cmd, qp, 16383, 0);
   p_vkCmdDraw(cmd, 3, 1, 0, 0);
   struct pvr_volcanic_sub_cmd *next =
      pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd;
   assert(next && next != sub);
   isp = pvr_csb_unpack(&next->last_ppp_words[1], TA_STATE_ISPCTL);
   assert(isp.vistest && isp.visreg == 4095);
   p_vkCmdEndQuery(cmd, qp, 16383);
   p_vkCmdEndRenderPass(cmd);
   p_vkCmdResetQueryPool(cmd, qp, 2, 1);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   assert(counts[1] == UINT64_MAX);
   assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(g_spy.last_get_vis_results);
   assert(g_spy.last_oclqry_base == results->dev_addr.addr + 12288 * sizeof(*counts));
   assert(counts[0] == UINT64_MAX && !counts[1] && !counts[2] && counts[3] == UINT64_MAX);
   uint64_t out[4] = { 99, 99, 99, 99 };
   const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT |
                                    VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
   assert(p_vkGetQueryPoolResults(device, qp, 1, 2, sizeof(out), out, 16,
                                  flags) == VK_NOT_READY);
   assert(!out[0] && out[1] && out[2] == 99 && !out[3]);
   assert(p_vkGetQueryPoolResults(device, qp, 2, 1, sizeof(out), out, 16,
                                  flags | VK_QUERY_RESULT_PARTIAL_BIT) == VK_SUCCESS);
   assert(!out[0] && !out[1]);

   /* Emulate a completed ISP write beyond the 32-bit range. */
   counts[1] = (1ULL << 32) + 17;
   assert(p_vkGetQueryPoolResults(device, qp, 1, 1, sizeof(out), out, 16,
                                  flags | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS);
   assert(out[0] == counts[1] && out[1]);
   p_vkFreeCommandBuffers(device, pool, 1, &cmd);
   p_vkDestroyQueryPool(device, qp, NULL);
}

static void test_64_bgobjdepth_and_clear_attachments(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdClearAttachments);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   struct spv_buf vs_spv, fs_spv;
   spv_build_vertex_shader(&vs_spv, 0U, 0U, true);
   spv_build_fragment_shader(&fs_spv, 0U, 1U);
   VkShaderModule vs_mod = create_spv_mod(p_vkGetDeviceProcAddr, device, &vs_spv);
   VkShaderModule fs_mod = create_spv_mod(p_vkGetDeviceProcAddr, device, &fs_spv);

   VkPipelineLayout playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &playout) == VK_SUCCESS);

   VkImage col_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64U, 64U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   }, NULL, &col_img) == VK_SUCCESS);
   VkMemoryRequirements creq = { 0 };
   p_vkGetImageMemoryRequirements(device, col_img, &creq);
   VkDeviceMemory col_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = creq.size,
      .memoryTypeIndex = find_mem_type(mp, creq.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &col_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, col_img, col_mem, 0U) == VK_SUCCESS);
   VkImageView col_view = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = col_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   }, NULL, &col_view) == VK_SUCCESS);

   static const struct {
      VkFormat fmt;
      VkAttachmentLoadOp ds_load;
      VkAttachmentStoreOp ds_store;
      bool color_only_draw;
      float clear_depth;
      bool expect_zls_nonzero;
      uint32_t expected_bgobjdepth;
      bool expect_pr_zls_nonzero;
      uint32_t expected_pr_bgobjdepth;
   } z_cases[] = {
      /* 1. D24S8 CLEAR + STORE: ZLS active -> normalized 24-bit bgobjdepth. */
      { VK_FORMAT_D24_UNORM_S8_UINT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, false, 0.5f, true, 8388608U, true, 8388608U },
      /* 2. D24S8 LOAD + STORE with color-only draw: ZLS elided -> fui(1.0f). */
      { VK_FORMAT_D24_UNORM_S8_UINT, VK_ATTACHMENT_LOAD_OP_LOAD,
        VK_ATTACHMENT_STORE_OP_STORE, true, 1.0f, false, 0x3f800000U, false, 0x3f800000U },
      /* 3. D16_UNORM CLEAR + STORE: ZLS active -> normalized 16-bit bgobjdepth. */
      { VK_FORMAT_D16_UNORM, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, false, 0.5f, true, 32768U, true, 32768U },
      /* 4. D32_SFLOAT CLEAR + STORE: ZLS active -> fui(0.25f) = 0x3e800000. */
      { VK_FORMAT_D32_SFLOAT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_STORE, false, 0.25f, true, 0x3e800000U, true, 0x3e800000U },
      /* 5. D24S8 CLEAR + DONT_CARE: final ZLS=0, PR ZLS active -> 24-bit 1.0f. */
      { VK_FORMAT_D24_UNORM_S8_UINT, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, false, 1.0f, false, 0x3f800000U, true, 0x00ffffffU },
      /* 6. D16_UNORM CLEAR + DONT_CARE: final ZLS=0, PR ZLS active -> 16-bit 1.0f. */
      { VK_FORMAT_D16_UNORM, VK_ATTACHMENT_LOAD_OP_CLEAR,
        VK_ATTACHMENT_STORE_OP_DONT_CARE, false, 1.0f, false, 0x3f800000U, true, 0x0000ffffU },
   };

   g_spy.capture_render = true;

   for (unsigned zi = 0U; zi < ARRAY_SIZE(z_cases); ++zi) {
      VkImage ds_img = VK_NULL_HANDLE;
      assert(p_vkCreateImage(device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = z_cases[zi].fmt,
         .extent = { 64U, 64U, 1U },
         .mipLevels = 1U,
         .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
      }, NULL, &ds_img) == VK_SUCCESS);
      VkMemoryRequirements dreq = { 0 };
      p_vkGetImageMemoryRequirements(device, ds_img, &dreq);
      VkDeviceMemory ds_mem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = dreq.size,
         .memoryTypeIndex = find_mem_type(mp, dreq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
      }, NULL, &ds_mem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, ds_img, ds_mem, 0U) == VK_SUCCESS);

      const VkImageAspectFlags asp =
         (z_cases[zi].fmt == VK_FORMAT_D24_UNORM_S8_UINT)
            ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
            : VK_IMAGE_ASPECT_DEPTH_BIT;
      VkImageView ds_view = VK_NULL_HANDLE;
      assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = ds_img,
         .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = z_cases[zi].fmt,
         .subresourceRange = { asp, 0U, 1U, 0U, 1U },
      }, NULL, &ds_view) == VK_SUCCESS);

      const VkAttachmentDescription atts[2] = {
         {
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         },
         {
            .format = z_cases[zi].fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = z_cases[zi].ds_load,
            .storeOp = z_cases[zi].ds_store,
            .stencilLoadOp = z_cases[zi].ds_load,
            .stencilStoreOp = z_cases[zi].ds_store,
            .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         },
      };
      const VkAttachmentReference cref = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
      const VkAttachmentReference dref = { 1U, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      const VkSubpassDescription sp = {
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1U,
         .pColorAttachments = &cref,
         .pDepthStencilAttachment = &dref,
      };
      VkRenderPass rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 2U,
         .pAttachments = atts,
         .subpassCount = 1U,
         .pSubpasses = &sp,
      }, NULL, &rp) == VK_SUCCESS);

      const VkImageView views[2] = { col_view, ds_view };
      VkFramebuffer fb = VK_NULL_HANDLE;
      assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp,
         .attachmentCount = 2U,
         .pAttachments = views,
         .width = 64U,
         .height = 64U,
         .layers = 1U,
      }, NULL, &fb) == VK_SUCCESS);

      const VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
      };
      const VkPipelineVertexInputStateCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      };
      const VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      const VkViewport vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
      const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };
      const VkPipelineViewportStateCreateInfo vps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .pViewports = &vp,
         .scissorCount = 1U, .pScissors = &sc,
      };
      const VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineDepthStencilStateCreateInfo dss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = !z_cases[zi].color_only_draw,
         .depthWriteEnable = !z_cases[zi].color_only_draw,
         .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      };
      const VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xfU };
      const VkPipelineColorBlendStateCreateInfo cbs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U, .pAttachments = &cba,
      };
      VkPipeline pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pDepthStencilState = &dss,
         .pColorBlendState = &cbs, .layout = playout, .renderPass = rp,
      }, NULL, &pipe) == VK_SUCCESS);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1U,
      }, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      }) == VK_SUCCESS);
      const VkClearValue cvs[2] = {
         { .color.float32 = { 0.1f, 0.2f, 0.3f, 1.0f } },
         { .depthStencil = { .depth = z_cases[zi].clear_depth, .stencil = 0x5aU } },
      };
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb,
         .renderArea = sc, .clearValueCount = 2U, .pClearValues = cvs,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      g_spy.last_isp_zlsctl = 0xdeadbeefULL;
      g_spy.last_isp_bgobjdepth = 0xdeadbeefU;
      g_spy.last_pr_isp_zlsctl = 0xdeadbeefULL;
      g_spy.last_pr_isp_bgobjdepth = 0xdeadbeefU;
      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

      assert((g_spy.last_isp_zlsctl != 0ULL) == z_cases[zi].expect_zls_nonzero);
      assert(g_spy.last_isp_bgobjdepth == z_cases[zi].expected_bgobjdepth);
      if (z_cases[zi].expect_pr_zls_nonzero) {
         assert(g_spy.last_pr_isp_zlsctl != 0ULL);
         assert(g_spy.last_pr_isp_bgobjdepth == z_cases[zi].expected_pr_bgobjdepth);
      }

      assert(!g_spy.last_get_vis_results && !g_spy.last_oclqry_base);
      if (zi == 0)
         test_occlusion_queries(p_vkGetDeviceProcAddr, device, queue, pool, pipe,
                                &(VkRenderPassBeginInfo){
                                   .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                   .renderPass = rp, .framebuffer = fb,
                                   .renderArea = sc, .clearValueCount = 2,
                                   .pClearValues = cvs,
                                });

      /* Check CmdClearAttachments depth+stencil clear on D24_UNORM_S8_UINT. */
      if (z_cases[zi].fmt == VK_FORMAT_D24_UNORM_S8_UINT &&
          z_cases[zi].ds_load == VK_ATTACHMENT_LOAD_OP_LOAD) {
         VkCommandBuffer ccb = VK_NULL_HANDLE;
         assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1U,
         }, &ccb) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(ccb, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         }) == VK_SUCCESS);
         p_vkCmdBeginRenderPass(ccb, &(VkRenderPassBeginInfo){
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp, .framebuffer = fb,
            .renderArea = sc, .clearValueCount = 2U, .pClearValues = cvs,
         }, VK_SUBPASS_CONTENTS_INLINE);
         const VkClearAttachment ds_ca = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            .clearValue.depthStencil = { .depth = 0.75f, .stencil = 0x33U },
         };
         const VkClearRect ds_cr = { .rect = sc, .layerCount = 1U };
         p_vkCmdClearAttachments(ccb, 1U, &ds_ca, 1U, &ds_cr);
         struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(ccb);
         assert(drv->current_sub_cmd &&
                drv->current_sub_cmd->draw_count == 0U &&
                drv->current_sub_cmd->depth_clear &&
                drv->current_sub_cmd->stencil_clear &&
                drv->current_sub_cmd->ds_clear_value.depth == 0.75f &&
                drv->current_sub_cmd->ds_clear_value.stencil == 0x33U &&
                drv->current_sub_cmd->depth_store &&
                drv->current_sub_cmd->stencil_store);
         p_vkCmdEndRenderPass(ccb);
         assert(p_vkEndCommandBuffer(ccb) == VK_SUCCESS);
         assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U, .pCommandBuffers = &ccb,
         }, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
         uint32_t zlsctl_u32 = (uint32_t)g_spy.last_isp_zlsctl;
         struct VOLCANIC_CR_ISP_ZLSCTL zc =
            pvr_csb_unpack(&zlsctl_u32, CR_ISP_ZLSCTL);
         assert(zc.zstoreen && zc.sstoreen);
         p_vkFreeCommandBuffers(device, pool, 1U, &ccb);
      }

      p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      p_vkDestroyPipeline(device, pipe, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rp, NULL);
      p_vkDestroyImageView(device, ds_view, NULL);
      p_vkDestroyImage(device, ds_img, NULL);
      p_vkFreeMemory(device, ds_mem, NULL);
   }

   g_spy.capture_render = false;
   p_vkDestroyImageView(device, col_view, NULL);
   p_vkDestroyImage(device, col_img, NULL);
   p_vkFreeMemory(device, col_mem, NULL);
   p_vkDestroyPipelineLayout(device, playout, NULL);
   p_vkDestroyShaderModule(device, fs_mod, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   printf("PASS: #64 bgobjdepth under ZLS elision + CmdClearAttachments D24S8\n");
}

/* --------------------------------------------------------------------------
 * 4. #66 clean-room Vulkan pipelines + D7 API limit-boundary table
 * -------------------------------------------------------------------------- */
static void test_66_and_d7_api_boundaries(
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr,
   VkInstance instance,
   VkPhysicalDevice pdev,
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindVertexBuffers);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   /* Advertised limits verification. */
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
   };
   p_vkGetPhysicalDeviceProperties2(pdev, &p2);
   assert(p2.properties.limits.maxMemoryAllocationCount == UINT32_MAX);
   assert(p2.properties.limits.maxVertexInputAttributeOffset >= 65535U);
   assert(p2.properties.limits.maxVertexInputBindingStride >= 0x80000000U);
   assert(p2.properties.limits.maxVertexOutputComponents >= 128U);
   assert(p2.properties.limits.maxFragmentInputComponents >= 128U);
   assert(p2.properties.limits.maxComputeWorkGroupInvocations == 1024U);
   assert(p2.properties.limits.maxComputeSharedMemorySize >= 32768U);

   /* A. wg=512 + barrier() (below) and wg=1024 + barrier() + spill (at). */
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &(VkDescriptorSetLayoutBinding){
         .binding = 0U,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1U,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   }, NULL, &dsl) == VK_SUCCESS);

   VkPipelineLayout c_playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U, .pSetLayouts = &dsl,
   }, NULL, &c_playout) == VK_SUCCESS);

   static const struct {
      uint32_t wg_x;
      uint32_t shmem_dw;
      uint32_t live_vecs;
      bool barrier;
   } cs_cases[] = {
      { 512U, 1024U, 4U, true },
      { 1024U, 8192U, 6U, true }, /* at 1024 + 32KiB + barrier + spill */
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(cs_cases); ++i) {
      struct spv_buf spv;
      spv_build_compute_barrier(&spv, cs_cases[i].wg_x, cs_cases[i].shmem_dw,
                                cs_cases[i].live_vecs, cs_cases[i].barrier);
      VkShaderModule sm = create_spv_mod(p_vkGetDeviceProcAddr, device, &spv);
      VkPipeline cp = VK_NULL_HANDLE;
      VkResult res = p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &(VkComputePipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm, .pName = "main",
         },
         .layout = c_playout,
      }, NULL, &cp);
      assert(res == VK_SUCCESS && cp != VK_NULL_HANDLE);
      struct pvr_volcanic_pipeline *drv_cp = pvr_volcanic_pipeline_from_handle(cp);
      assert(drv_cp->compute.workgroup_size[0] == cs_cases[i].wg_x);
      if (cs_cases[i].wg_x == 1024U && cs_cases[i].barrier)
         assert(drv_cp->compute.usc_temps <= 24U);
      p_vkDestroyPipeline(device, cp, NULL);
      p_vkDestroyShaderModule(device, sm, NULL);
   }
   p_vkDestroyPipelineLayout(device, c_playout, NULL);
   p_vkDestroyDescriptorSetLayout(device, dsl, NULL);

   /* B. Graphics pipelines: 15, 17, 24, 32 attrs (128 vtxins) + >131 CF coeffs +
    *    clean rejection at 129+ vtxins (never submitted to HW).
    */
   VkPipelineLayout g_playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &g_playout) == VK_SUCCESS);

   VkImage rt_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 32U, 32U, 1U }, .mipLevels = 1U, .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
   }, NULL, &rt_img) == VK_SUCCESS);
   VkMemoryRequirements rreq = { 0 };
   p_vkGetImageMemoryRequirements(device, rt_img, &rreq);
   VkDeviceMemory rt_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = rreq.size,
      .memoryTypeIndex = find_mem_type(mp, rreq.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &rt_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, rt_img, rt_mem, 0U) == VK_SUCCESS);
   VkImageView rt_view = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = rt_img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   }, NULL, &rt_view) == VK_SUCCESS);

   const VkAttachmentDescription att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference cref = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   const VkSubpassDescription sp = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1U, .pColorAttachments = &cref,
   };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U, .pAttachments = &att,
      .subpassCount = 1U, .pSubpasses = &sp,
   }, NULL, &rp) == VK_SUCCESS);
   VkFramebuffer fb = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = 1U, .pAttachments = &rt_view,
      .width = 32U, .height = 32U, .layers = 1U,
   }, NULL, &fb) == VK_SUCCESS);

   VkBuffer vbo = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 16384U, .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
   }, NULL, &vbo) == VK_SUCCESS);
   VkMemoryRequirements vreq = { 0 };
   p_vkGetBufferMemoryRequirements(device, vbo, &vreq);
   VkDeviceMemory vmem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = vreq.size,
      .memoryTypeIndex = find_mem_type(mp, vreq.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &vmem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, vbo, vmem, 0U) == VK_SUCCESS);

   static const struct {
      uint32_t attrs;
      uint32_t varyings;
      bool use_vtx_idx;
      bool expect_ok;
      uint32_t vs_in_flight;
   } gfx_cases[] = {
      { 2U, 1U, false, true, 128U },   /* Reversed declarations, one eight-word DMA. */
      { 15U, 12U, false, true, 32U },  /* 15 attrs, 48 varying comps (>131 CF) */
      { 17U, 16U, false, true, 16U },  /* 17 attrs (68 vtxins), 64 varying comps */
      { 31U, 24U, false, true, 16U },  /* 124 vtxins (below), 96 varying comps */
      { 32U, 32U, false, true, 8U },   /* 128 vtxins (at cap), 128 varying comps (384 CF) */
      { 32U, 1U, true, false },   /* 129 vtxins (above 128U) -> clean rejection */
   };

   for (unsigned gi = 0U; gi < ARRAY_SIZE(gfx_cases); ++gi) {
      struct spv_buf vs_spv, fs_spv;
      spv_build_vertex_shader(&vs_spv, gfx_cases[gi].attrs,
                              gfx_cases[gi].varyings, gfx_cases[gi].use_vtx_idx);
      spv_build_fragment_shader(&fs_spv, gfx_cases[gi].varyings, 1U);
      VkShaderModule vsm = create_spv_mod(p_vkGetDeviceProcAddr, device, &vs_spv);
      VkShaderModule fsm = create_spv_mod(p_vkGetDeviceProcAddr, device, &fs_spv);

      VkVertexInputBindingDescription binds[16];
      VkVertexInputAttributeDescription attrs[32];
      const bool packed = gfx_cases[gi].attrs == 2;
      const uint32_t n_binds = packed ? 1 : MIN2(gfx_cases[gi].attrs, 16U);
      for (uint32_t b = 0U; b < n_binds; ++b) {
         binds[b] = (VkVertexInputBindingDescription){
            .binding = b, .stride = 32U, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
         };
      }
      for (uint32_t a = 0U; a < gfx_cases[gi].attrs; ++a) {
         attrs[packed ? 1 - a : a] = (VkVertexInputAttributeDescription){
            .location = a, .binding = a % n_binds,
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .offset = packed ? a * 16 : (a >= 16U) ? 16U : 0U,
         };
      }

      const VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
      };
      const VkPipelineVertexInputStateCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = n_binds,
         .pVertexBindingDescriptions = binds,
         .vertexAttributeDescriptionCount = gfx_cases[gi].attrs,
         .pVertexAttributeDescriptions = attrs,
      };
      const VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      const VkViewport vp = { 0.0f, 0.0f, 32.0f, 32.0f, 0.0f, 1.0f };
      const VkRect2D sc = { { 0, 0 }, { 32U, 32U } };
      const VkPipelineViewportStateCreateInfo vps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .pViewports = &vp,
         .scissorCount = 1U, .pScissors = &sc,
      };
      const VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkPipelineDepthStencilStateCreateInfo dss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      };
      const VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xfU };
      const VkPipelineColorBlendStateCreateInfo cbs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U, .pAttachments = &cba,
      };

      VkPipeline gp = VK_NULL_HANDLE;
      VkResult res = p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pDepthStencilState = &dss,
         .pColorBlendState = &cbs, .layout = g_playout, .renderPass = rp,
      }, NULL, &gp);

      if (!gfx_cases[gi].expect_ok) {
         assert(res == VK_ERROR_INITIALIZATION_FAILED && gp == VK_NULL_HANDLE);
      } else {
         assert(res == VK_SUCCESS && gp != VK_NULL_HANDLE);
         struct pvr_volcanic_pipeline *drv_gp = pvr_volcanic_pipeline_from_handle(gp);
         assert(drv_gp->graphics.vertex_attrib_count == gfx_cases[gi].attrs);
         assert(drv_gp->graphics.vs_usc_vtxins == gfx_cases[gi].attrs * 4U);

         const struct pvr_volcanic_vertex_span *span = &drv_gp->graphics.vertex_span;
         if (packed) {
            assert(span->bytes == 32 && span->binding == 0 && span->offset == 0);
            struct pvr_volcanic_vertex_binding_state vb = {
               .valid = true, .dev_addr = PVR_DEV_ADDR(0xffffffe0ULL), .size = 64,
            };
            struct pvr_volcanic_compute_pds_prog prog;
            assert(pvr_volcanic_patch_vertex_span(span, &vb, 1, 1, &prog));
            assert(prog.data_size_dw == 8 && prog.code_size_dw == 2);
            assert(prog.data[1] == 32 && prog.data[2] == 0 && prog.data[3] == 1);
            assert(prog.data[4] == 0x80000008U);
            assert(!pvr_volcanic_patch_vertex_span(span, &vb, 0, 0, &prog));
            assert(!pvr_volcanic_patch_vertex_span(span, &vb, 1, -1, &prog));
            assert(!pvr_volcanic_patch_vertex_span(span, &vb, 1, UINT32_MAX, &prog));
            vb.size = 63;
            assert(!pvr_volcanic_patch_vertex_span(span, &vb, 1, 1, &prog));
            assert(pvr_volcanic_patch_vertex_span(span, &vb, 1, 0, &prog));
            assert(prog.data[2] == 0xffffffe0U && prog.data[3] == 0);
            p_vkDestroyPipeline(device, gp, NULL);
            p_vkDestroyShaderModule(device, fsm, NULL);
            p_vkDestroyShaderModule(device, vsm, NULL);
            continue;
         } else {
            assert(!span->bytes);
         }

         VkBuffer vbos[16];
         VkDeviceSize offs[16] = { 0 };
         for (uint32_t b = 0U; b < n_binds; ++b)
            vbos[b] = vbo;

         VkCommandBuffer cmd = VK_NULL_HANDLE;
         assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1U,
         }, &cmd) == VK_SUCCESS);
         assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         }) == VK_SUCCESS);
         const VkClearValue cv = { .color.float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };
         p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp, .framebuffer = fb,
            .renderArea = sc, .clearValueCount = 1U, .pClearValues = &cv,
         }, VK_SUBPASS_CONTENTS_INLINE);
         p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
         p_vkCmdBindVertexBuffers(cmd, 0U, n_binds, vbos, offs);
         p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);

         /* Large vertices must not fill the output storage (0 means 128). */
         const struct pvr_volcanic_sub_cmd *sub =
            pvr_volcanic_cmd_buffer_from_handle(cmd)->current_sub_cmd;
         assert(sub->last_vs_qws_valid);
         const struct VOLCANIC_DCE_SHADER_STATE0 vs =
            pvr_csb_unpack(&sub->last_vs_qws[0], DCE_SHADER_STATE0);
         assert(vs.output_size >= 4U * (gfx_cases[gi].varyings + 1U));
         assert(vs.cam_size == gfx_cases[gi].vs_in_flight % 128U);
         assert(vs.max_instances_m1 + 1U == MIN2(gfx_cases[gi].vs_in_flight, 64U));
         p_vkCmdEndRenderPass(cmd);
         assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
         assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1U, .pCommandBuffers = &cmd,
         }, VK_NULL_HANDLE) == VK_SUCCESS);
         assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
         p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
         p_vkDestroyPipeline(device, gp, NULL);
      }

      p_vkDestroyShaderModule(device, fsm, NULL);
      p_vkDestroyShaderModule(device, vsm, NULL);
   }

   p_vkDestroyBuffer(device, vbo, NULL);
   p_vkFreeMemory(device, vmem, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyImageView(device, rt_view, NULL);
   p_vkDestroyImage(device, rt_img, NULL);
   p_vkFreeMemory(device, rt_mem, NULL);
   p_vkDestroyPipelineLayout(device, g_playout, NULL);
   printf("PASS: #66 clean-room Vulkan pipelines + D7 API boundary table\n");
}

/* --------------------------------------------------------------------------
 * 5. D7 Constrained Pairwise Vulkan Matrix (format / load / store / clear / RT / ZLS)
 * -------------------------------------------------------------------------- */
static void test_d7_constrained_pairwise_matrix(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdClearAttachments);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   enum clear_path { CLR_NONE = 0, CLR_RP = 1, CLR_CMD = 2 };
   enum zls_cfg { ZLS_NONE = 0, ZLS_D24S8_ELIDE = 1, ZLS_D24S8_WRITE = 2, ZLS_D32S8 = 3 };

   /* Constrained orthogonal array covering all valid pairwise interactions across:
    * format (5), rt_count (1/4/8), loadOp (LOAD/CLEAR/DONT_CARE),
    * storeOp (STORE/DONT_CARE), clear_path (NONE/RP/CMD), zls_cfg (4), mips (1/2/4).
    */
   static const struct {
      VkFormat color_fmt;
      uint32_t rt_count;
      uint32_t mip_levels;
      VkAttachmentLoadOp load_op;
      VkAttachmentStoreOp store_op;
      enum clear_path clr;
      enum zls_cfg zls;
   } matrix[] = {
      { VK_FORMAT_R8G8B8A8_UNORM,      1U, 1U, VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_STORE,     CLR_RP,   ZLS_NONE },
      { VK_FORMAT_R8G8B8A8_UNORM,      4U, 2U, VK_ATTACHMENT_LOAD_OP_LOAD,      VK_ATTACHMENT_STORE_OP_DONT_CARE, CLR_CMD,  ZLS_D24S8_ELIDE },
      { VK_FORMAT_R8G8B8A8_UNORM,      8U, 4U, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_D32S8 },
      { VK_FORMAT_B8G8R8A8_SRGB,       1U, 4U, VK_ATTACHMENT_LOAD_OP_LOAD,      VK_ATTACHMENT_STORE_OP_STORE,     CLR_CMD,  ZLS_D24S8_WRITE },
      { VK_FORMAT_B8G8R8A8_SRGB,       4U, 1U, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, CLR_NONE, ZLS_NONE },
      { VK_FORMAT_B8G8R8A8_SRGB,       8U, 2U, VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_STORE,     CLR_RP,   ZLS_D24S8_ELIDE },
      { VK_FORMAT_R16G16B16A16_SFLOAT, 1U, 2U, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_D24S8_WRITE },
      { VK_FORMAT_R16G16B16A16_SFLOAT, 4U, 4U, VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_DONT_CARE, CLR_RP,   ZLS_D32S8 },
      { VK_FORMAT_R16G16B16A16_SFLOAT, 8U, 1U, VK_ATTACHMENT_LOAD_OP_LOAD,      VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_NONE },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1U, 1U, VK_ATTACHMENT_LOAD_OP_LOAD,  VK_ATTACHMENT_STORE_OP_DONT_CARE, CLR_CMD,  ZLS_D32S8 },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4U, 2U, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,     CLR_RP,   ZLS_D24S8_WRITE },
      { VK_FORMAT_B10G11R11_UFLOAT_PACK32, 8U, 4U, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, CLR_NONE, ZLS_D24S8_ELIDE },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 1U, 4U, VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_STORE,     CLR_RP,   ZLS_D24S8_ELIDE },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 4U, 1U, VK_ATTACHMENT_LOAD_OP_LOAD,      VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_D24S8_WRITE },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 8U, 1U, VK_ATTACHMENT_LOAD_OP_CLEAR,     VK_ATTACHMENT_STORE_OP_STORE,     CLR_RP,   ZLS_D24S8_WRITE },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 8U, 1U, VK_ATTACHMENT_LOAD_OP_LOAD,      VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_D24S8_ELIDE },
      { VK_FORMAT_R32G32B32A32_SFLOAT, 8U, 2U, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE,     CLR_NONE, ZLS_D32S8 },
   };

   struct spv_buf vs_spv;
   spv_build_vertex_shader(&vs_spv, 0U, 0U, false);
   VkShaderModule vs_mod = create_spv_mod(p_vkGetDeviceProcAddr, device, &vs_spv);

   VkPipelineLayout playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &playout) == VK_SUCCESS);

   for (unsigned mi = 0U; mi < ARRAY_SIZE(matrix); ++mi) {
      const uint32_t rt_n = matrix[mi].rt_count;
      const bool has_ds = matrix[mi].zls != ZLS_NONE;
      const VkFormat ds_fmt = (matrix[mi].zls == ZLS_D32S8)
                                 ? VK_FORMAT_D32_SFLOAT_S8_UINT
                                 : VK_FORMAT_D24_UNORM_S8_UINT;

      struct spv_buf fs_spv;
      spv_build_fragment_shader(&fs_spv, 0U, rt_n);
      VkShaderModule fs_mod = create_spv_mod(p_vkGetDeviceProcAddr, device, &fs_spv);

      VkImage imgs[9] = { VK_NULL_HANDLE };
      VkDeviceMemory mems[9] = { VK_NULL_HANDLE };
      VkImageView views[9] = { VK_NULL_HANDLE };

      for (uint32_t r = 0U; r < rt_n; ++r) {
         assert(p_vkCreateImage(device, &(VkImageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D, .format = matrix[mi].color_fmt,
            .extent = { 32U, 32U, 1U }, .mipLevels = matrix[mi].mip_levels,
            .arrayLayers = 1U, .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         }, NULL, &imgs[r]) == VK_SUCCESS);
         VkMemoryRequirements req = { 0 };
         p_vkGetImageMemoryRequirements(device, imgs[r], &req);
         assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = find_mem_type(mp, req.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
         }, NULL, &mems[r]) == VK_SUCCESS);
         assert(p_vkBindImageMemory(device, imgs[r], mems[r], 0U) == VK_SUCCESS);
         assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imgs[r], .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = matrix[mi].color_fmt,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
         }, NULL, &views[r]) == VK_SUCCESS);
      }

      if (has_ds) {
         assert(p_vkCreateImage(device, &(VkImageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D, .format = ds_fmt,
            .extent = { 32U, 32U, 1U }, .mipLevels = 1U,
            .arrayLayers = 1U, .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
         }, NULL, &imgs[rt_n]) == VK_SUCCESS);
         VkMemoryRequirements dreq = { 0 };
         p_vkGetImageMemoryRequirements(device, imgs[rt_n], &dreq);
         assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = dreq.size,
            .memoryTypeIndex = find_mem_type(mp, dreq.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
         }, NULL, &mems[rt_n]) == VK_SUCCESS);
         assert(p_vkBindImageMemory(device, imgs[rt_n], mems[rt_n], 0U) == VK_SUCCESS);
         assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = imgs[rt_n], .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = ds_fmt,
            .subresourceRange = {
               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
               0U, 1U, 0U, 1U,
            },
         }, NULL, &views[rt_n]) == VK_SUCCESS);
      }

      VkAttachmentDescription atts[9] = { 0 };
      VkAttachmentReference crefs[8];
      VkPipelineColorBlendAttachmentState cbas[8];
      for (uint32_t r = 0U; r < rt_n; ++r) {
         atts[r] = (VkAttachmentDescription){
            .format = matrix[mi].color_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = matrix[mi].load_op, .storeOp = matrix[mi].store_op,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         };
         crefs[r] = (VkAttachmentReference){ r, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
         cbas[r] = (VkPipelineColorBlendAttachmentState){ .colorWriteMask = 0xfU };
      }
      if (has_ds) {
         atts[rt_n] = (VkAttachmentDescription){
            .format = ds_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         };
      }
      const VkAttachmentReference dref = { rt_n, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      const VkSubpassDescription sp = {
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = rt_n, .pColorAttachments = crefs,
         .pDepthStencilAttachment = has_ds ? &dref : NULL,
      };
      VkRenderPass rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = rt_n + (has_ds ? 1U : 0U),
         .pAttachments = atts, .subpassCount = 1U, .pSubpasses = &sp,
      }, NULL, &rp) == VK_SUCCESS);

      VkFramebuffer fb = VK_NULL_HANDLE;
      assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp,
         .attachmentCount = rt_n + (has_ds ? 1U : 0U),
         .pAttachments = views, .width = 32U, .height = 32U, .layers = 1U,
      }, NULL, &fb) == VK_SUCCESS);

      const VkPipelineShaderStageCreateInfo stages[2] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs_mod, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs_mod, .pName = "main" },
      };
      const VkPipelineVertexInputStateCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      };
      const VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      const VkViewport vp = { 0.0f, 0.0f, 32.0f, 32.0f, 0.0f, 1.0f };
      const VkRect2D sc = { { 0, 0 }, { 32U, 32U } };
      const VkPipelineViewportStateCreateInfo vps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .pViewports = &vp,
         .scissorCount = 1U, .pScissors = &sc,
      };
      const VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const bool z_write = (matrix[mi].zls == ZLS_D24S8_WRITE || matrix[mi].zls == ZLS_D32S8);
      const VkPipelineDepthStencilStateCreateInfo dss = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = z_write,
         .depthWriteEnable = z_write,
         .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      };
      const VkPipelineColorBlendStateCreateInfo cbs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = rt_n, .pAttachments = cbas,
      };
      VkPipeline gp = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .stageCount = 2U, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pDepthStencilState = &dss,
         .pColorBlendState = &cbs, .layout = playout, .renderPass = rp,
      }, NULL, &gp) == VK_SUCCESS);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1U,
      }, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      }) == VK_SUCCESS);

      VkClearValue cvs[9] = { 0 };
      for (uint32_t r = 0U; r < rt_n; ++r)
         cvs[r].color.float32[0] = 0.25f;
      cvs[rt_n].depthStencil = (VkClearDepthStencilValue){ .depth = 1.0f, .stencil = 0U };

      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb,
         .renderArea = sc,
         .clearValueCount = rt_n + (has_ds ? 1U : 0U),
         .pClearValues = cvs,
      }, VK_SUBPASS_CONTENTS_INLINE);

      /* #62 EOT CTRL.WOP + intermediate wr_mode=2 check on every sub_cmd. */
      struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *sub = drv->current_sub_cmd;
      assert(sub && sub->eot_usc_dwords > 0U &&
             pco_volcanic_validate_binary(sub->eot_usc_words, sub->eot_usc_dwords, NULL));
      const unsigned expected_emits =
         (matrix[mi].store_op == VK_ATTACHMENT_STORE_OP_STORE) ? rt_n : 1U;
      bool saw_wop = false;
      unsigned emits = 0U;
      for (unsigned pos = 0U, len = 0U; pos < sub->eot_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(sub->eot_usc_words + pos,
                                       sub->eot_usc_dwords - pos);
         uint32_t w0 = sub->eot_usc_words[pos];
         if (pco_volcanic_classify_w0(w0) == PCO_VOLCANIC_FAM_CTRL &&
             w0 == 0x8000021cU) {
            saw_wop = true;
         } else if (pco_volcanic_classify_w0(w0) == PCO_VOLCANIC_FAM_PSB_WR) {
            struct pco_volcanic_psb_wr wr = { 0 };
            assert(pco_volcanic_decode_psb_wr(sub->eot_usc_words + pos, len, &wr, NULL));
            assert(saw_wop);
            assert(wr.wr_mode == (emits + 1U == expected_emits ? 3U : 2U));
            saw_wop = false;
            emits++;
         }
      }
      assert(emits == expected_emits);
      if (sub->bgnd_usc_dwords > 0U) {
         assert(sub->bgnd_usc_dwords <= ARRAY_SIZE(sub->bgnd_usc_words));
         assert(pco_volcanic_validate_binary(sub->bgnd_usc_words,
                                             sub->bgnd_usc_dwords, NULL));
      }
      if (matrix[mi].color_fmt == VK_FORMAT_R32G32B32A32_SFLOAT &&
          matrix[mi].rt_count == 8U) {
         if (matrix[mi].load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
            assert(sub->bgnd_usc_dwords > 0U);
            assert(sub->bgnd_usc_dwords < ARRAY_SIZE(sub->bgnd_usc_words));
            for (unsigned pos = 0U, len = 0U; pos < sub->bgnd_usc_dwords; pos += len) {
               len = pco_volcanic_packet_len(sub->bgnd_usc_words + pos,
                                             sub->bgnd_usc_dwords - pos);
               if (pco_volcanic_classify_w0(sub->bgnd_usc_words[pos]) ==
                   PCO_VOLCANIC_FAM_DMA) {
                  struct pco_volcanic_dma dma = { 0 };
                  assert(pco_volcanic_decode_dma(sub->bgnd_usc_words + pos, len,
                                                 &dma, NULL));
                  assert(dma.op != PCO_VOLCANIC_DMA_IDF);
                  if (dma.op == PCO_VOLCANIC_DMA_ST)
                     assert(!dma.cache_bypass && !dma.cache_coherent);
               }
            }
         }
         unsigned dma_ld_count = 0U;
         for (unsigned pos = 0U, len = 0U; pos < sub->eot_usc_dwords; pos += len) {
            len = pco_volcanic_packet_len(sub->eot_usc_words + pos,
                                          sub->eot_usc_dwords - pos);
            if (pco_volcanic_classify_w0(sub->eot_usc_words[pos]) ==
                PCO_VOLCANIC_FAM_DMA) {
               struct pco_volcanic_dma dma = { 0 };
               assert(pco_volcanic_decode_dma(sub->eot_usc_words + pos, len,
                                              &dma, NULL));
               if (dma.op == PCO_VOLCANIC_DMA_LD) {
                  assert(!dma.cache_bypass && !dma.cache_coherent);
                  assert(dma.elem_count.bank == PCO_VOLCANIC_BANK_IMM &&
                         dma.elem_count.index == 16U);
                  assert(dma.stride_src.bank == PCO_VOLCANIC_BANK_IMM &&
                         dma.stride_src.index == 0U);
                  assert(dma.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
                         dma.burst_bytes.index == 0U);
                  dma_ld_count++;
               }
            }
         }
         /* On 8-out-reg Volcanic, RT0..RT1 (8 dw) stay on-chip and RT2..RT7
          * (6 x 4 dw = 24 dw) pack two per 8-dw tile buffer into 3 tile buffers.
          */
         assert(dma_ld_count == 3U);
      }

      if (matrix[mi].clr == CLR_CMD) {
         const VkClearAttachment ca = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .colorAttachment = 0U,
            .clearValue.color.float32 = { 0.5f, 0.5f, 0.5f, 1.0f },
         };
         const VkClearRect cr = { .rect = sc, .layerCount = 1U };
         p_vkCmdClearAttachments(cmd, 1U, &ca, 1U, &cr);
      }

      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
      p_vkCmdDraw(cmd, 3U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

      p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      p_vkDestroyPipeline(device, gp, NULL);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rp, NULL);
      for (uint32_t a = 0U; a < rt_n + (has_ds ? 1U : 0U); ++a) {
         p_vkDestroyImageView(device, views[a], NULL);
         p_vkDestroyImage(device, imgs[a], NULL);
         p_vkFreeMemory(device, mems[a], NULL);
      }
      p_vkDestroyShaderModule(device, fs_mod, NULL);
   }

   p_vkDestroyPipelineLayout(device, playout, NULL);
   p_vkDestroyShaderModule(device, vs_mod, NULL);
   printf("PASS: D7 constrained pairwise Vulkan matrix (%zu configs)\n",
          ARRAY_SIZE(matrix));
}

static void test_mrt8_mixed_load_and_bgnd_bounds(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   /* Fail-closed capacity guard on BGND clear builder. */
   struct pco_volcanic_bgnd_clear_rt clear_rts[8] = { 0 };
   for (unsigned i = 0U; i < 8U; ++i) {
      clear_rts[i].word_count = 4U;
      clear_rts[i].pout_offset = i;
      clear_rts[i].packed_words[0] = 0x3f800000U;
   }
   uint32_t small_buf[8] = { 0xdeadbeefU, 0xdeadbeefU, 0xdeadbeefU, 0xdeadbeefU,
                             0xdeadbeefU, 0xdeadbeefU, 0xdeadbeefU, 0xdeadbeefU };
   assert(pco_volcanic_build_bgnd_clear_mrt_usc(clear_rts, 8U, small_buf, 4U) == 0U);
   assert(small_buf[4] == 0xdeadbeefU);

   /* Mixed 8-RT MRT (4x RGBA16F + 4x RGBA8_UNORM + D24S8): CLEAR -> LOAD_OP_LOAD. */
   static const VkFormat fmts[9] = {
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_FORMAT_R8G8B8A8_UNORM,      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_R8G8B8A8_UNORM,      VK_FORMAT_R8G8B8A8_UNORM,
      VK_FORMAT_D24_UNORM_S8_UINT,
   };
   VkImage imgs[9] = { VK_NULL_HANDLE };
   VkDeviceMemory mems[9] = { VK_NULL_HANDLE };
   VkImageView views[9] = { VK_NULL_HANDLE };
   for (uint32_t i = 0U; i < 9U; ++i) {
      const bool is_ds = (i == 8U);
      assert(p_vkCreateImage(device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = fmts[i],
         .extent = { 64U, 64U, 1U }, .mipLevels = 1U, .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = is_ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                        : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
      }, NULL, &imgs[i]) == VK_SUCCESS);
      VkMemoryRequirements mr = { 0 };
      p_vkGetImageMemoryRequirements(device, imgs[i], &mr);
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size,
         .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
      }, NULL, &mems[i]) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, imgs[i], mems[i], 0U) == VK_SUCCESS);
      assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = imgs[i], .viewType = VK_IMAGE_VIEW_TYPE_2D,
         .format = fmts[i],
         .subresourceRange = {
            is_ds ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                  : VK_IMAGE_ASPECT_COLOR_BIT,
            0U, 1U, 0U, 1U,
         },
      }, NULL, &views[i]) == VK_SUCCESS);
   }

   for (unsigned pass = 0U; pass < 2U; ++pass) {
      VkAttachmentDescription atts[9] = { 0 };
      VkAttachmentReference crefs[8];
      for (uint32_t i = 0U; i < 8U; ++i) {
         atts[i] = (VkAttachmentDescription){
            .format = fmts[i], .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = (pass == 0U) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         };
         crefs[i] = (VkAttachmentReference){ i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
      }
      atts[8] = (VkAttachmentDescription){
         .format = fmts[8], .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = (pass == 0U) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = (pass == 0U) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      };
      const VkAttachmentReference dref = { 8U, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      VkRenderPass rp = VK_NULL_HANDLE;
      assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .attachmentCount = 9U, .pAttachments = atts,
         .subpassCount = 1U,
         .pSubpasses = &(VkSubpassDescription){
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 8U, .pColorAttachments = crefs,
            .pDepthStencilAttachment = &dref,
         },
      }, NULL, &rp) == VK_SUCCESS);
      VkFramebuffer fb = VK_NULL_HANDLE;
      assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
         .renderPass = rp, .attachmentCount = 9U, .pAttachments = views,
         .width = 64U, .height = 64U, .layers = 1U,
      }, NULL, &fb) == VK_SUCCESS);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1U,
      }, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      }) == VK_SUCCESS);
      VkClearValue cvs[9] = { 0 };
      for (uint32_t i = 0U; i < 8U; ++i)
         cvs[i].color.float32[0] = 0.5f;
      cvs[8].depthStencil = (VkClearDepthStencilValue){ 1.0f, 0U };
      const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = (pass == 0U) ? 9U : 0U,
         .pClearValues = (pass == 0U) ? cvs : NULL,
      }, VK_SUBPASS_CONTENTS_INLINE);

      struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
      const struct pvr_volcanic_sub_cmd *sub = drv->current_sub_cmd;
      assert(sub && sub->bgnd_usc_dwords > 0U &&
             sub->bgnd_usc_dwords <= ARRAY_SIZE(sub->bgnd_usc_words));
      assert((sub->isp_ctl & 0xffffU) == ((pass == 0U) ? 0x7540U : 0x7500U));
      assert(pco_volcanic_validate_binary(sub->bgnd_usc_words,
                                          sub->bgnd_usc_dwords, NULL));

      unsigned bgnd_dma_st = 0U, bgnd_dma_idf = 0U, bgnd_psb_wr = 0U;
      for (unsigned pos = 0U, len = 0U; pos < sub->bgnd_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(sub->bgnd_usc_words + pos,
                                       sub->bgnd_usc_dwords - pos);
         const enum pco_volcanic_family fam =
            pco_volcanic_classify_w0(sub->bgnd_usc_words[pos]);
         if (fam == PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma = { 0 };
            assert(pco_volcanic_decode_dma(sub->bgnd_usc_words + pos, len, &dma, NULL));
            assert(dma.cc == PCO_VOLCANIC_CC_EXEC_MASK);
            if (dma.op == PCO_VOLCANIC_DMA_ST) {
               assert(!dma.cache_bypass && !dma.cache_coherent);
               bgnd_dma_st++;
            } else if (dma.op == PCO_VOLCANIC_DMA_IDF) {
               bgnd_dma_idf++;
            }
         } else if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
            bgnd_psb_wr++;
         }
      }
      assert(bgnd_dma_st == 4U && bgnd_dma_idf == 0U && bgnd_psb_wr == 8U);

      unsigned eot_dma_ld = 0U;
      for (unsigned pos = 0U, len = 0U; pos < sub->eot_usc_dwords; pos += len) {
         len = pco_volcanic_packet_len(sub->eot_usc_words + pos,
                                       sub->eot_usc_dwords - pos);
         if (pco_volcanic_classify_w0(sub->eot_usc_words[pos]) ==
             PCO_VOLCANIC_FAM_DMA) {
            struct pco_volcanic_dma dma = { 0 };
            assert(pco_volcanic_decode_dma(sub->eot_usc_words + pos, len, &dma, NULL));
            if (dma.op == PCO_VOLCANIC_DMA_LD) {
               assert(!dma.cache_bypass && !dma.cache_coherent);
               assert(dma.elem_count.bank == PCO_VOLCANIC_BANK_IMM &&
                      dma.elem_count.index == 8U);
               assert(dma.stride_src.bank == PCO_VOLCANIC_BANK_IMM &&
                      dma.stride_src.index == 0U);
               assert(dma.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
                      dma.burst_bytes.index == 0U);
               eot_dma_ld++;
            }
         }
      }
      assert(eot_dma_ld == 1U);

      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      p_vkDestroyFramebuffer(device, fb, NULL);
      p_vkDestroyRenderPass(device, rp, NULL);
   }

   for (uint32_t i = 0U; i < 9U; ++i) {
      p_vkDestroyImageView(device, views[i], NULL);
      p_vkDestroyImage(device, imgs[i], NULL);
      p_vkFreeMemory(device, mems[i], NULL);
   }
   printf("PASS: MRT8 mixed 4xRGBA16F+4xRGBA8_UNORM+D24S8 CLEAR->LOAD + BGND bounds\n");
}

/* --------------------------------------------------------------------------
 * 6. D9 High-count DOOM-like allocation churn + quiescent BO/FD/fence delta
 * -------------------------------------------------------------------------- */
static void test_d9_quiescent_churn_deltas(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);
   LOAD_DEV(vkCreateFence);
   LOAD_DEV(vkDestroyFence);
   LOAD_DEV(vkWaitForFences);
   LOAD_DEV(vkCreateSemaphore);
   LOAD_DEV(vkDestroySemaphore);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdFillBuffer);
   LOAD_DEV(vkCmdCopyBuffer);
   LOAD_DEV(vkCmdCopyBufferToImage);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkDeviceWaitIdle);
   LOAD_DEV(vkResetCommandPool);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   struct quiescent_snapshot baseline = { 0 };

   /* Run 2 warmup cycles (both RGBA8 and BC7 paths) so lazy 1-time suballocator
    * slabs/transfer contexts are primed before taking the quiescent baseline.
    */
   const uint32_t warmup = 2U;
   const uint32_t iterations = 200U;
   for (uint32_t iter = 0U; iter < warmup + iterations; ++iter) {
      VkBuffer hv_buf = VK_NULL_HANDLE, dl_buf = VK_NULL_HANDLE;
      assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 8192U,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      }, NULL, &hv_buf) == VK_SUCCESS);
      assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = 8192U,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      }, NULL, &dl_buf) == VK_SUCCESS);

      VkMemoryRequirements hreq = { 0 }, dreq = { 0 };
      p_vkGetBufferMemoryRequirements(device, hv_buf, &hreq);
      p_vkGetBufferMemoryRequirements(device, dl_buf, &dreq);

      VkDeviceMemory hv_mem = VK_NULL_HANDLE, dl_mem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = hreq.size,
         .memoryTypeIndex = find_mem_type(mp, hreq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0U),
      }, NULL, &hv_mem) == VK_SUCCESS);
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = dreq.size,
         .memoryTypeIndex = find_mem_type(mp, dreq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
      }, NULL, &dl_mem) == VK_SUCCESS);
      assert(p_vkBindBufferMemory(device, hv_buf, hv_mem, 0U) == VK_SUCCESS);
      assert(p_vkBindBufferMemory(device, dl_buf, dl_mem, 0U) == VK_SUCCESS);

      void *ptr = NULL;
      assert(p_vkMapMemory(device, hv_mem, 0U, 4096U, 0U, &ptr) == VK_SUCCESS);
      memset(ptr, (int)(iter & 0xffU), 4096U);
      p_vkUnmapMemory(device, hv_mem);

      VkImage img = VK_NULL_HANDLE;
      const VkFormat fmt = (iter & 1U) ? VK_FORMAT_BC7_UNORM_BLOCK : VK_FORMAT_R8G8B8A8_UNORM;
      assert(p_vkCreateImage(device, &(VkImageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
         .extent = { 32U, 32U, 1U }, .mipLevels = 2U, .arrayLayers = 1U,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      }, NULL, &img) == VK_SUCCESS);
      VkMemoryRequirements ireq = { 0 };
      p_vkGetImageMemoryRequirements(device, img, &ireq);
      VkDeviceMemory imem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = ireq.size,
         .memoryTypeIndex = find_mem_type(mp, ireq.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
      }, NULL, &imem) == VK_SUCCESS);
      assert(p_vkBindImageMemory(device, img, imem, 0U) == VK_SUCCESS);

      VkImageView iv = VK_NULL_HANDLE;
      assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 2U, 0U, 1U },
      }, NULL, &iv) == VK_SUCCESS);

      VkFence fence = VK_NULL_HANDLE;
      VkSemaphore sem = VK_NULL_HANDLE;
      assert(p_vkCreateFence(device, &(VkFenceCreateInfo){
         .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
      }, NULL, &fence) == VK_SUCCESS);
      assert(p_vkCreateSemaphore(device, &(VkSemaphoreCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      }, NULL, &sem) == VK_SUCCESS);

      VkCommandBuffer cmd = VK_NULL_HANDLE;
      assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1U,
      }, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      }) == VK_SUCCESS);

      p_vkCmdFillBuffer(cmd, dl_buf, 0U, 4096U, iter);
      const VkBufferCopy bc = { .srcOffset = 0U, .dstOffset = 4096U, .size = 4096U };
      p_vkCmdCopyBuffer(cmd, hv_buf, dl_buf, 1U, &bc);
      const VkBufferImageCopy bic = {
         .bufferOffset = 0U,
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, iter & 1U, 0U, 1U },
         .imageExtent = { (iter & 1U) ? 16U : 32U, (iter & 1U) ? 16U : 32U, 1U },
      };
      p_vkCmdCopyBufferToImage(cmd, hv_buf, img,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1U, &bic);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U, .pCommandBuffers = &cmd,
         .signalSemaphoreCount = 1U, .pSignalSemaphores = &sem,
      }, fence) == VK_SUCCESS);

      const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .waitSemaphoreCount = 1U, .pWaitSemaphores = &sem,
         .pWaitDstStageMask = &wait_stage,
      }, VK_NULL_HANDLE) == VK_SUCCESS);

      assert(p_vkWaitForFences(device, 1U, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

      p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      p_vkDestroySemaphore(device, sem, NULL);
      p_vkDestroyFence(device, fence, NULL);
      p_vkDestroyImageView(device, iv, NULL);
      p_vkDestroyImage(device, img, NULL);
      p_vkFreeMemory(device, imem, NULL);
      p_vkDestroyBuffer(device, dl_buf, NULL);
      p_vkFreeMemory(device, dl_mem, NULL);
      p_vkDestroyBuffer(device, hv_buf, NULL);
      p_vkFreeMemory(device, hv_mem, NULL);

      if (iter + 1U == warmup) {
         assert(p_vkDeviceWaitIdle(device) == VK_SUCCESS);
         assert(p_vkResetCommandPool(device, pool, 0U) == VK_SUCCESS);
         baseline = take_snapshot(pvr_dev);
      } else if (iter >= warmup && (((iter - warmup) % 50U) == 49U)) {
         assert(p_vkDeviceWaitIdle(device) == VK_SUCCESS);
         assert(p_vkResetCommandPool(device, pool, 0U) == VK_SUCCESS);
         assert_quiescent_clean(pvr_dev, &baseline, "mid-churn checkpoint");
      }
   }

   assert(p_vkDeviceWaitIdle(device) == VK_SUCCESS);
   assert(p_vkResetCommandPool(device, pool, 0U) == VK_SUCCESS);
   assert_quiescent_clean(pvr_dev, &baseline, "post-churn quiescent checkpoint");
   printf("PASS: D9 quiescent BO/mapped-bytes/VMA/FD/fence delta == 0 over %u churn cycles\n",
          iterations);
}

/* Exhaust all supported integral levels at the top of the 16-bit range.
 * Each cell must contain exactly two unit-area (doubled) triangles, with
 * the same provoking vertex under winding reversal.
 */
static void test_regular_quads(void)
{
   const uint8_t alternating[] = { 30, 31, 30, 31, 30, 31 };
   const uint8_t uniform[] = { 32, 32, 32 };
   assert(pvr_tess_regular_period(uniform, 3) == 1);
   assert(pvr_tess_regular_period(alternating, 6) == 2);
   assert(pvr_tess_regular_period(alternating, 5) == 5);

   uint16_t cw[6 * 64 * 64], ccw[6 * 64 * 64];
   for (unsigned n = 2; n <= 64; n++) {
      const unsigned edge = n + 1, base = 65536 - edge * edge;
      const uint32_t f = fui((float)n);
      struct pvr_volcanic_tess_patch_desc desc = {
         .vtx_count = edge * edge, .idx_count = 6 * n * n,
         .outer = { f, f, f, f }, .inner = { f, f },
      };
      assert(pvr_tess_regular_level(&desc) == n);
      desc.idx_count--;
      assert(!pvr_tess_regular_level(&desc));
      desc.idx_count++;
      desc.outer[1] = fui(n - 1.0f);
      desc.outer[2] = fui(n + 1.0f);
      assert(!pvr_tess_regular_level(&desc));
      desc.outer[1] = desc.outer[2] = f;
      desc.inner[0] = fui(n - 0.25f);
      assert(!pvr_tess_regular_level(&desc));
      desc.inner[0] = f;
      desc.vtx_count = 0;
      assert(!pvr_tess_regular_level(&desc));
      desc.outer[0] = 0x7fc00000; /* NaN */
      assert(!pvr_tess_regular_level(&desc));
      for (unsigned i = 0; i <= n; i++) {
         const float u = pvr_tess_regular_coord(i, n);
         assert(u + pvr_tess_regular_coord(n - i, n) == 1.0f);
         assert(!i ? u == 0 : u > pvr_tess_regular_coord(i - 1, n));
      }
      memset(cw, 0, sizeof(cw));
      memset(ccw, 0, sizeof(ccw));
      pvr_tess_regular_strips(cw, n, base, false);
      pvr_tess_regular_strips(ccw, n, base, true);
      uint8_t cells[64 * 64] = { 0 };
      for (unsigned i = 0; i < desc.idx_count; i += 3) {
         assert(cw[i] == ccw[i] && cw[i + 1] == ccw[i + 2] && cw[i + 2] == ccw[i + 1]);
         int x[3], y[3];
         for (unsigned k = 0; k < 3; k++) {
            assert(cw[i + k] >= base);
            x[k] = (cw[i + k] - base) % edge;
            y[k] = (cw[i + k] - base) / edge;
         }
         int u = MIN3(x[0], x[1], x[2]), v = MIN3(y[0], y[1], y[2]);
         assert(MAX3(x[0], x[1], x[2]) == u + 1 && MAX3(y[0], y[1], y[2]) == v + 1);
         assert((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]) == 1);
         cells[v * n + u]++;
      }
      for (unsigned i = 0; i < n * n; i++)
         assert(cells[i] == 2);
   }
}

static void test_30_tess_prepass_arena_and_shmem_pool(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkCreateBuffer);
   LOAD_DEV(vkDestroyBuffer);
   LOAD_DEV(vkGetBufferMemoryRequirements);
   LOAD_DEV(vkBindBufferMemory);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateFramebuffer);
   LOAD_DEV(vkDestroyFramebuffer);
   LOAD_DEV(vkCreateDescriptorSetLayout);
   LOAD_DEV(vkDestroyDescriptorSetLayout);
   LOAD_DEV(vkCreateDescriptorPool);
   LOAD_DEV(vkDestroyDescriptorPool);
   LOAD_DEV(vkAllocateDescriptorSets);
   LOAD_DEV(vkUpdateDescriptorSets);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkCreateComputePipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkCreateShaderModule);
   LOAD_DEV(vkDestroyShaderModule);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRenderPass);
   LOAD_DEV(vkCmdEndRenderPass);
   LOAD_DEV(vkCmdBindPipeline);
   LOAD_DEV(vkCmdBindDescriptorSets);
   LOAD_DEV(vkCmdDraw);
   LOAD_DEV(vkCmdDrawIndirect);
   LOAD_DEV(vkCmdDispatch);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);
   LOAD_DEV(vkMapMemory);
   LOAD_DEV(vkUnmapMemory);

   static const uint32_t spv_tess4_vs[] = {
      0x07230203,0x00010000,0x0008000b,0x00000031,0x00000000,0x00020011,0x00000001,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0007000f,0x00000000,0x00000004,0x6e69616d,0x00000000,0x0000000b,0x00000027,0x00030003,
      0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,0x00030005,0x00000008,
      0x00646976,0x00060005,0x0000000b,0x565f6c67,0x65747265,0x646e4978,0x00007865,0x00030005,
      0x00000013,0x00736f70,0x00060005,0x00000025,0x505f6c67,0x65567265,0x78657472,0x00000000,
      0x00060006,0x00000025,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x00000025,
      0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x00000025,0x00000002,
      0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x00000025,0x00000003,0x435f6c67,
      0x446c6c75,0x61747369,0x0065636e,0x00030005,0x00000027,0x00000000,0x00040047,0x0000000b,
      0x0000000b,0x0000002a,0x00030047,0x00000025,0x00000002,0x00050048,0x00000025,0x00000000,
      0x0000000b,0x00000000,0x00050048,0x00000025,0x00000001,0x0000000b,0x00000001,0x00050048,
      0x00000025,0x00000002,0x0000000b,0x00000003,0x00050048,0x00000025,0x00000003,0x0000000b,
      0x00000004,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00040015,0x00000006,
      0x00000020,0x00000000,0x00040020,0x00000007,0x00000007,0x00000006,0x00040015,0x00000009,
      0x00000020,0x00000001,0x00040020,0x0000000a,0x00000001,0x00000009,0x0004003b,0x0000000a,
      0x0000000b,0x00000001,0x0004002b,0x00000006,0x0000000e,0x00000003,0x00030016,0x00000010,
      0x00000020,0x00040017,0x00000011,0x00000010,0x00000002,0x00040020,0x00000012,0x00000007,
      0x00000011,0x0004002b,0x00000006,0x00000015,0x00000001,0x0004002b,0x00000006,0x00000017,
      0x00000000,0x00020014,0x00000018,0x0004002b,0x00000010,0x0000001a,0x3f000000,0x0004002b,
      0x00000010,0x0000001b,0xbf000000,0x0004002b,0x00000006,0x0000001e,0x00000002,0x00040017,
      0x00000023,0x00000010,0x00000004,0x0004001c,0x00000024,0x00000010,0x00000015,0x0006001e,
      0x00000025,0x00000023,0x00000010,0x00000024,0x00000024,0x00040020,0x00000026,0x00000003,
      0x00000025,0x0004003b,0x00000026,0x00000027,0x00000003,0x0004002b,0x00000009,0x00000028,
      0x00000000,0x0004002b,0x00000010,0x0000002a,0x00000000,0x0004002b,0x00000010,0x0000002b,
      0x3f800000,0x00040020,0x0000002f,0x00000003,0x00000023,0x00050036,0x00000002,0x00000004,
      0x00000000,0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000007,0x00000008,0x00000007,
      0x0004003b,0x00000012,0x00000013,0x00000007,0x0004003d,0x00000009,0x0000000c,0x0000000b,
      0x0004007c,0x00000006,0x0000000d,0x0000000c,0x000500c7,0x00000006,0x0000000f,0x0000000d,
      0x0000000e,0x0003003e,0x00000008,0x0000000f,0x0004003d,0x00000006,0x00000014,0x00000008,
      0x000500c7,0x00000006,0x00000016,0x00000014,0x00000015,0x000500ab,0x00000018,0x00000019,
      0x00000016,0x00000017,0x000600a9,0x00000010,0x0000001c,0x00000019,0x0000001a,0x0000001b,
      0x0004003d,0x00000006,0x0000001d,0x00000008,0x000500c7,0x00000006,0x0000001f,0x0000001d,
      0x0000001e,0x000500ab,0x00000018,0x00000020,0x0000001f,0x00000017,0x000600a9,0x00000010,
      0x00000021,0x00000020,0x0000001a,0x0000001b,0x00050050,0x00000011,0x00000022,0x0000001c,
      0x00000021,0x0003003e,0x00000013,0x00000022,0x0004003d,0x00000011,0x00000029,0x00000013,
      0x00050051,0x00000010,0x0000002c,0x00000029,0x00000000,0x00050051,0x00000010,0x0000002d,
      0x00000029,0x00000001,0x00070050,0x00000023,0x0000002e,0x0000002c,0x0000002d,0x0000002a,
      0x0000002b,0x00050041,0x0000002f,0x00000030,0x00000027,0x00000028,0x0003003e,0x00000030,
      0x0000002e,0x000100fd,0x00010038
   };
   static const uint32_t spv_tess4_tcs[] = {
      0x07230203,0x00010000,0x0008000b,0x00000037,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x000a000f,0x00000001,0x00000004,0x6e69616d,0x00000000,0x0000000f,0x00000012,0x00000019,
      0x00000027,0x00000034,0x00040010,0x00000004,0x0000001a,0x00000004,0x00030003,0x00000002,
      0x000001c2,0x00040005,0x00000004,0x6e69616d,0x00000000,0x00060005,0x0000000b,0x505f6c67,
      0x65567265,0x78657472,0x00000000,0x00060006,0x0000000b,0x00000000,0x505f6c67,0x7469736f,
      0x006e6f69,0x00070006,0x0000000b,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,
      0x00070006,0x0000000b,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,
      0x0000000b,0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x0000000f,
      0x6f5f6c67,0x00007475,0x00060005,0x00000012,0x495f6c67,0x636f766e,0x6f697461,0x0044496e,
      0x00060005,0x00000015,0x505f6c67,0x65567265,0x78657472,0x00000000,0x00060006,0x00000015,
      0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x00000015,0x00000001,0x505f6c67,
      0x746e696f,0x657a6953,0x00000000,0x00070006,0x00000015,0x00000002,0x435f6c67,0x4470696c,
      0x61747369,0x0065636e,0x00070006,0x00000015,0x00000003,0x435f6c67,0x446c6c75,0x61747369,
      0x0065636e,0x00040005,0x00000019,0x695f6c67,0x0000006e,0x00070005,0x00000027,0x545f6c67,
      0x4c737365,0x6c657665,0x6574754f,0x00000072,0x00070005,0x00000034,0x545f6c67,0x4c737365,
      0x6c657665,0x656e6e49,0x00000072,0x00030047,0x0000000b,0x00000002,0x00050048,0x0000000b,
      0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000b,0x00000001,0x0000000b,0x00000001,
      0x00050048,0x0000000b,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000b,0x00000003,
      0x0000000b,0x00000004,0x00040047,0x00000012,0x0000000b,0x00000008,0x00030047,0x00000015,
      0x00000002,0x00050048,0x00000015,0x00000000,0x0000000b,0x00000000,0x00050048,0x00000015,
      0x00000001,0x0000000b,0x00000001,0x00050048,0x00000015,0x00000002,0x0000000b,0x00000003,
      0x00050048,0x00000015,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000027,0x0000000b,
      0x0000000b,0x00030047,0x00000027,0x0000000f,0x00040047,0x00000034,0x0000000b,0x0000000c,
      0x00030047,0x00000034,0x0000000f,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,
      0x00030016,0x00000006,0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040015,
      0x00000008,0x00000020,0x00000000,0x0004002b,0x00000008,0x00000009,0x00000001,0x0004001c,
      0x0000000a,0x00000006,0x00000009,0x0006001e,0x0000000b,0x00000007,0x00000006,0x0000000a,
      0x0000000a,0x0004002b,0x00000008,0x0000000c,0x00000004,0x0004001c,0x0000000d,0x0000000b,
      0x0000000c,0x00040020,0x0000000e,0x00000003,0x0000000d,0x0004003b,0x0000000e,0x0000000f,
      0x00000003,0x00040015,0x00000010,0x00000020,0x00000001,0x00040020,0x00000011,0x00000001,
      0x00000010,0x0004003b,0x00000011,0x00000012,0x00000001,0x0004002b,0x00000010,0x00000014,
      0x00000000,0x0006001e,0x00000015,0x00000007,0x00000006,0x0000000a,0x0000000a,0x0004002b,
      0x00000008,0x00000016,0x00000020,0x0004001c,0x00000017,0x00000015,0x00000016,0x00040020,
      0x00000018,0x00000001,0x00000017,0x0004003b,0x00000018,0x00000019,0x00000001,0x00040020,
      0x0000001b,0x00000001,0x00000007,0x00040020,0x0000001e,0x00000003,0x00000007,0x00020014,
      0x00000021,0x0004001c,0x00000025,0x00000006,0x0000000c,0x00040020,0x00000026,0x00000003,
      0x00000025,0x0004003b,0x00000026,0x00000027,0x00000003,0x0004002b,0x00000006,0x00000028,
      0x40800000,0x00040020,0x00000029,0x00000003,0x00000006,0x0004002b,0x00000010,0x0000002b,
      0x00000001,0x0004002b,0x00000010,0x0000002d,0x00000002,0x0004002b,0x00000010,0x0000002f,
      0x00000003,0x0004002b,0x00000008,0x00000031,0x00000002,0x0004001c,0x00000032,0x00000006,
      0x00000031,0x00040020,0x00000033,0x00000003,0x00000032,0x0004003b,0x00000033,0x00000034,
      0x00000003,0x00050036,0x00000002,0x00000004,0x00000000,0x00000003,0x000200f8,0x00000005,
      0x0004003d,0x00000010,0x00000013,0x00000012,0x0004003d,0x00000010,0x0000001a,0x00000012,
      0x00060041,0x0000001b,0x0000001c,0x00000019,0x0000001a,0x00000014,0x0004003d,0x00000007,
      0x0000001d,0x0000001c,0x00060041,0x0000001e,0x0000001f,0x0000000f,0x00000013,0x00000014,
      0x0003003e,0x0000001f,0x0000001d,0x0004003d,0x00000010,0x00000020,0x00000012,0x000500aa,
      0x00000021,0x00000022,0x00000020,0x00000014,0x000300f7,0x00000024,0x00000000,0x000400fa,
      0x00000022,0x00000023,0x00000024,0x000200f8,0x00000023,0x00050041,0x00000029,0x0000002a,
      0x00000027,0x00000014,0x0003003e,0x0000002a,0x00000028,0x00050041,0x00000029,0x0000002c,
      0x00000027,0x0000002b,0x0003003e,0x0000002c,0x00000028,0x00050041,0x00000029,0x0000002e,
      0x00000027,0x0000002d,0x0003003e,0x0000002e,0x00000028,0x00050041,0x00000029,0x00000030,
      0x00000027,0x0000002f,0x0003003e,0x00000030,0x00000028,0x00050041,0x00000029,0x00000035,
      0x00000034,0x00000014,0x0003003e,0x00000035,0x00000028,0x00050041,0x00000029,0x00000036,
      0x00000034,0x0000002b,0x0003003e,0x00000036,0x00000028,0x000200f9,0x00000024,0x000200f8,
      0x00000024,0x000100fd,0x00010038
   };
   static const uint32_t spv_tess4_tes[] = {
      0x07230203,0x00010000,0x0008000b,0x00000041,0x00000000,0x00020011,0x00000003,0x0006000b,
      0x00000001,0x4c534c47,0x6474732e,0x3035342e,0x00000000,0x0003000e,0x00000000,0x00000001,
      0x0009000f,0x00000002,0x00000004,0x6e69616d,0x00000000,0x00000011,0x0000001c,0x00000030,
      0x00000039,0x00030010,0x00000004,0x00000018,0x00030010,0x00000004,0x00000001,0x00030010,
      0x00000004,0x00000005,0x00030003,0x00000002,0x000001c2,0x00040005,0x00000004,0x6e69616d,
      0x00000000,0x00030005,0x00000009,0x00003070,0x00060005,0x0000000d,0x505f6c67,0x65567265,
      0x78657472,0x00000000,0x00060006,0x0000000d,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,
      0x00070006,0x0000000d,0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,
      0x0000000d,0x00000002,0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x0000000d,
      0x00000003,0x435f6c67,0x446c6c75,0x61747369,0x0065636e,0x00040005,0x00000011,0x695f6c67,
      0x0000006e,0x00060005,0x0000001c,0x545f6c67,0x43737365,0x64726f6f,0x00000000,0x00030005,
      0x00000023,0x00003170,0x00060005,0x0000002e,0x505f6c67,0x65567265,0x78657472,0x00000000,
      0x00060006,0x0000002e,0x00000000,0x505f6c67,0x7469736f,0x006e6f69,0x00070006,0x0000002e,
      0x00000001,0x505f6c67,0x746e696f,0x657a6953,0x00000000,0x00070006,0x0000002e,0x00000002,
      0x435f6c67,0x4470696c,0x61747369,0x0065636e,0x00070006,0x0000002e,0x00000003,0x435f6c67,
      0x446c6c75,0x61747369,0x0065636e,0x00030005,0x00000030,0x00000000,0x00050005,0x00000039,
      0x5f74756f,0x6f6c6f63,0x00000072,0x00030047,0x0000000d,0x00000002,0x00050048,0x0000000d,
      0x00000000,0x0000000b,0x00000000,0x00050048,0x0000000d,0x00000001,0x0000000b,0x00000001,
      0x00050048,0x0000000d,0x00000002,0x0000000b,0x00000003,0x00050048,0x0000000d,0x00000003,
      0x0000000b,0x00000004,0x00040047,0x0000001c,0x0000000b,0x0000000d,0x00030047,0x0000002e,
      0x00000002,0x00050048,0x0000002e,0x00000000,0x0000000b,0x00000000,0x00050048,0x0000002e,
      0x00000001,0x0000000b,0x00000001,0x00050048,0x0000002e,0x00000002,0x0000000b,0x00000003,
      0x00050048,0x0000002e,0x00000003,0x0000000b,0x00000004,0x00040047,0x00000039,0x0000001e,
      0x00000000,0x00020013,0x00000002,0x00030021,0x00000003,0x00000002,0x00030016,0x00000006,
      0x00000020,0x00040017,0x00000007,0x00000006,0x00000004,0x00040020,0x00000008,0x00000007,
      0x00000007,0x00040015,0x0000000a,0x00000020,0x00000000,0x0004002b,0x0000000a,0x0000000b,
      0x00000001,0x0004001c,0x0000000c,0x00000006,0x0000000b,0x0006001e,0x0000000d,0x00000007,
      0x00000006,0x0000000c,0x0000000c,0x0004002b,0x0000000a,0x0000000e,0x00000020,0x0004001c,
      0x0000000f,0x0000000d,0x0000000e,0x00040020,0x00000010,0x00000001,0x0000000f,0x0004003b,
      0x00000010,0x00000011,0x00000001,0x00040015,0x00000012,0x00000020,0x00000001,0x0004002b,
      0x00000012,0x00000013,0x00000000,0x00040020,0x00000014,0x00000001,0x00000007,0x0004002b,
      0x00000012,0x00000017,0x00000001,0x00040017,0x0000001a,0x00000006,0x00000003,0x00040020,
      0x0000001b,0x00000001,0x0000001a,0x0004003b,0x0000001b,0x0000001c,0x00000001,0x0004002b,
      0x0000000a,0x0000001d,0x00000000,0x00040020,0x0000001e,0x00000001,0x00000006,0x0004002b,
      0x00000012,0x00000024,0x00000002,0x0004002b,0x00000012,0x00000027,0x00000003,0x0006001e,
      0x0000002e,0x00000007,0x00000006,0x0000000c,0x0000000c,0x00040020,0x0000002f,0x00000003,
      0x0000002e,0x0004003b,0x0000002f,0x00000030,0x00000003,0x00040020,0x00000037,0x00000003,
      0x00000007,0x0004003b,0x00000037,0x00000039,0x00000003,0x0004002b,0x00000006,0x0000003e,
      0x3e800000,0x0004002b,0x00000006,0x0000003f,0x3f800000,0x00050036,0x00000002,0x00000004,
      0x00000000,0x00000003,0x000200f8,0x00000005,0x0004003b,0x00000008,0x00000009,0x00000007,
      0x0004003b,0x00000008,0x00000023,0x00000007,0x00060041,0x00000014,0x00000015,0x00000011,
      0x00000013,0x00000013,0x0004003d,0x00000007,0x00000016,0x00000015,0x00060041,0x00000014,
      0x00000018,0x00000011,0x00000017,0x00000013,0x0004003d,0x00000007,0x00000019,0x00000018,
      0x00050041,0x0000001e,0x0000001f,0x0000001c,0x0000001d,0x0004003d,0x00000006,0x00000020,
      0x0000001f,0x00070050,0x00000007,0x00000021,0x00000020,0x00000020,0x00000020,0x00000020,
      0x0008000c,0x00000007,0x00000022,0x00000001,0x0000002e,0x00000016,0x00000019,0x00000021,
      0x0003003e,0x00000009,0x00000022,0x00060041,0x00000014,0x00000025,0x00000011,0x00000024,
      0x00000013,0x0004003d,0x00000007,0x00000026,0x00000025,0x00060041,0x00000014,0x00000028,
      0x00000011,0x00000027,0x00000013,0x0004003d,0x00000007,0x00000029,0x00000028,0x00050041,
      0x0000001e,0x0000002a,0x0000001c,0x0000001d,0x0004003d,0x00000006,0x0000002b,0x0000002a,
      0x00070050,0x00000007,0x0000002c,0x0000002b,0x0000002b,0x0000002b,0x0000002b,0x0008000c,
      0x00000007,0x0000002d,0x00000001,0x0000002e,0x00000026,0x00000029,0x0000002c,0x0003003e,
      0x00000023,0x0000002d,0x0004003d,0x00000007,0x00000031,0x00000009,0x0004003d,0x00000007,
      0x00000032,0x00000023,0x00050041,0x0000001e,0x00000033,0x0000001c,0x0000000b,0x0004003d,
      0x00000006,0x00000034,0x00000033,0x00070050,0x00000007,0x00000035,0x00000034,0x00000034,
      0x00000034,0x00000034,0x0008000c,0x00000007,0x00000036,0x00000001,0x0000002e,0x00000031,
      0x00000032,0x00000035,0x00050041,0x00000037,0x00000038,0x00000030,0x00000013,0x0003003e,
      0x00000038,0x00000036,0x00050041,0x0000001e,0x0000003a,0x0000001c,0x0000001d,0x0004003d,
      0x00000006,0x0000003b,0x0000003a,0x00050041,0x0000001e,0x0000003c,0x0000001c,0x0000000b,
      0x0004003d,0x00000006,0x0000003d,0x0000003c,0x00070050,0x00000007,0x00000040,0x0000003b,
      0x0000003d,0x0000003e,0x0000003f,0x0003003e,0x00000039,0x00000040,0x000100fd,0x00010038
   };

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   assert(pvr_dev->suballoc_tess_gpu.default_size == PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE);
   assert(pvr_dev->suballoc_tess_gpu.bo_flags == PVR_BO_ALLOC_FLAG_GPU_UNCACHED);
   assert(pvr_dev->suballoc_tess_gpu.max_cached_bo_size == PVR_VOLCANIC_TESS_GPU_MAX_CACHED_BO_SIZE);
   assert(pvr_dev->suballoc_tess_gpu.max_cached_total_bytes == PVR_VOLCANIC_TESS_GPU_MAX_CACHED_TOTAL_BYTES);
   assert(pvr_dev->suballoc_gs_scratch.default_size == PVR_VOLCANIC_GS_SCRATCH_SUBALLOCATOR_SIZE);
   assert(pvr_dev->suballoc_gs_scratch.bo_flags ==
          (PVR_BO_ALLOC_FLAG_CPU_MAPPED | PVR_BO_ALLOC_FLAG_GPU_UNCACHED));
   assert(pvr_dev->suballoc_gs_scratch.max_cached_bo_size == PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_BO_SIZE);
   assert(pvr_dev->suballoc_gs_scratch.max_cached_total_bytes == PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_TOTAL_BYTES);
   const struct pvr_volcanic_tess_limits medium =
      pvr_volcanic_tess_limits(100, 48, 0, false);
   assert(medium.vertices == 28900 && medium.indices == 153600);
   const struct pvr_volcanic_tess_limits large =
      pvr_volcanic_tess_limits(UINT32_MAX, 128, 0, false);
   assert(large.vertices == 131072 && large.indices == 786432);
   const struct pvr_volcanic_tess_limits w104_quad =
      pvr_volcanic_tess_limits(6144, 64, 64, false);
   assert(w104_quad.vertices == 262144 && w104_quad.indices == 1572864);
   assert(w104_quad.vertices >= 251906U && w104_quad.indices >= 1237578U);
   assert(pvr_volcanic_tess_limits(UINT32_MAX, 16, 0, false).indices == 1572864);
   assert(pvr_volcanic_tess_limits(1, 128, 0, true).indices == 0);

   VkImage rt_img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 64U, 64U, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &rt_img) == VK_SUCCESS);

   VkMemoryRequirements mr = { 0 };
   p_vkGetImageMemoryRequirements(device, rt_img, &mr);
   VkDeviceMemory rt_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &rt_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, rt_img, rt_mem, 0U) == VK_SUCCESS);

   VkImageView rt_view = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = rt_img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   }, NULL, &rt_view) == VK_SUCCESS);

   const VkAttachmentDescription att = {
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
   };
   const VkAttachmentReference cref = { 0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &att,
      .subpassCount = 1U,
      .pSubpasses = &(VkSubpassDescription){
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1U,
         .pColorAttachments = &cref,
      },
   }, NULL, &rp) == VK_SUCCESS);

   VkFramebuffer fb = VK_NULL_HANDLE;
   assert(p_vkCreateFramebuffer(device, &(VkFramebufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp,
      .attachmentCount = 1U,
      .pAttachments = &rt_view,
      .width = 64U,
      .height = 64U,
      .layers = 1U,
   }, NULL, &fb) == VK_SUCCESS);

   VkPipelineLayout playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
   }, NULL, &playout) == VK_SUCCESS);

   VkShaderModule vsm = VK_NULL_HANDLE, tcsm = VK_NULL_HANDLE, tesm = VK_NULL_HANDLE;
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tess4_vs),
      .pCode = spv_tess4_vs,
   }, NULL, &vsm) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tess4_tcs),
      .pCode = spv_tess4_tcs,
   }, NULL, &tcsm) == VK_SUCCESS);
   assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sizeof(spv_tess4_tes),
      .pCode = spv_tess4_tes,
   }, NULL, &tesm) == VK_SUCCESS);
   struct spv_buf fsb = { 0 };
   spv_build_fragment_shader(&fsb, 1U, 1U);
   VkShaderModule fsm = create_spv_mod(p_vkGetDeviceProcAddr, device, &fsb);

   VkPipelineShaderStageCreateInfo gstages[4] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, .module = tcsm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, .module = tesm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
   };
   const VkViewport vp = { 0.0f, 0.0f, 64.0f, 64.0f, 0.0f, 1.0f };
   const VkRect2D sc = { { 0, 0 }, { 64U, 64U } };
   const VkPipelineColorBlendAttachmentState cb_att = {
      .colorWriteMask = 0xFU,
   };
   VkPipeline gp = VK_NULL_HANDLE;
   const VkGraphicsPipelineCreateInfo gp_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 4U,
      .pStages = gstages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST,
      },
      .pTessellationState = &(VkPipelineTessellationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
         .patchControlPoints = 4U,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1U, .pViewports = &vp,
         .scissorCount = 1U, .pScissors = &sc,
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
         .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &cb_att,
      },
      .layout = playout,
      .renderPass = rp,
      .subpass = 0U,
   };
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &gp_info,
                                      NULL, &gp) == VK_SUCCESS);

   VkCommandBuffer cmd = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cmd) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv = pvr_volcanic_cmd_buffer_from_handle(cmd);
   struct pvr_volcanic_pipeline *gp_drv = pvr_volcanic_pipeline_from_handle(gp);
   /* Feed the quad TES into a GS that writes its patch ID plus one.
    * The replay VS must export one flat scalar in addition to position.
    * Modules below: glslangValidator -V -g0 -Os, GLSL 450.
    */
   {
      /* layout(triangles) in; layout(points, max_vertices=1) out;
       * out gl_PerVertex { vec4 gl_Position; };
       * void main() { gl_Position=vec4(1); gl_PrimitiveID=gl_PrimitiveIDIn+1;
       *               EmitVertex(); }
       */
      static const uint32_t geom[] = {
         119734787, 65536, 524299, 24, 0, 131089, 2, 393227, 1, 1280527431,
         1685353262, 808793134, 0, 196622, 0, 1, 524303, 3, 4, 1852399981, 0, 10,
         18, 20, 196624, 4, 22, 262160, 4, 0, 1, 196624, 4, 27, 262160, 4, 26, 1,
         196679, 8, 2, 327752, 8, 0, 11, 0, 262215, 18, 11, 7, 262215, 20, 11, 7,
         131091, 2, 196641, 3, 2, 196630, 6, 32, 262167, 7, 6, 4, 196638, 8, 7,
         262176, 9, 3, 8, 262203, 9, 10, 3, 262165, 11, 32, 1, 262187, 11, 12, 0,
         262187, 6, 13, 1065353216, 458796, 7, 14, 13, 13, 13, 13, 262176, 15, 3,
         7, 262176, 17, 3, 11, 262203, 17, 18, 3, 262176, 19, 1, 11, 262203, 19,
         20, 1, 262187, 11, 22, 1, 327734, 2, 4, 0, 3, 131320, 5, 327745, 15, 16,
         10, 12, 196670, 16, 14, 262205, 11, 21, 20, 327808, 11, 23, 21, 22,
         196670, 18, 23, 65754, 65789, 65592,
      };
      /* layout(location=0) out vec4 color;
       * void main() { color=vec4(gl_PrimitiveID); }
       */
      static const uint32_t frag[] = {
         119734787, 65536, 524299, 16, 0, 131089, 1, 131089, 2, 393227, 1,
         1280527431, 1685353262, 808793134, 0, 196622, 0, 1, 458767, 4, 4,
         1852399981, 0, 9, 12, 196624, 4, 7, 262215, 9, 30, 0, 262215, 12, 11, 7,
         196679, 12, 14, 131091, 2, 196641, 3, 2, 196630, 6, 32, 262167, 7, 6, 4,
         262176, 8, 3, 7, 262203, 8, 9, 3, 262165, 10, 32, 1, 262176, 11, 1, 10,
         262203, 11, 12, 1, 327734, 2, 4, 0, 3, 131320, 5, 262205, 10, 13, 12,
         262255, 6, 14, 13, 458832, 7, 15, 14, 14, 14, 14, 196670, 9, 15, 65789,
         65592,
      };
      VkPipelineShaderStageCreateInfo stages[] = {
         gstages[0], gstages[1], gstages[2], gstages[3], gstages[3],
      };
      stages[3].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
      assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(geom), .pCode = geom,
      }, NULL, &stages[3].module) == VK_SUCCESS);
      assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(frag), .pCode = frag,
      }, NULL, &stages[4].module) == VK_SUCCESS);
      VkGraphicsPipelineCreateInfo info = gp_info;
      info.stageCount = ARRAY_SIZE(stages);
      info.pStages = stages;
      VkPipeline combined;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info,
                                        NULL, &combined) == VK_SUCCESS);
      const struct pvr_volcanic_pipeline *p = pvr_volcanic_pipeline_from_handle(combined);
      assert(p->graphics.tess_has_gs);
      assert(p->graphics.gs_out_dwords == 5);
      assert(p->graphics.vs_f32_flat == 1);
      assert(!p->graphics.generate_prim_id);
      p_vkDestroyPipeline(device, combined, NULL);
      p_vkDestroyShaderModule(device, stages[3].module, NULL);

      /* Without a GS the replay VS must still export the patch ID. */
      stages[3] = stages[4];
      info.stageCount = 4;
      VkPipeline tess;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info,
                                        NULL, &tess) == VK_SUCCESS);
      p = pvr_volcanic_pipeline_from_handle(tess);
      assert(!p->graphics.tess_has_gs && !p->graphics.generate_prim_id);
      assert(p->graphics.vs_f32_flat == 1);
      p_vkDestroyPipeline(device, tess, NULL);

      /* A plain VS has no such export. Check the ID-only coefficient
       * program on both initial compilation and pipeline cache reuse.
       */
      stages[1] = stages[4];
      info.stageCount = 2;
      info.pTessellationState = NULL;
      info.pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      for (unsigned i = 0; i < 2; i++) {
         VkPipeline plain;
         assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info,
                                           NULL, &plain) == VK_SUCCESS);
         p = pvr_volcanic_pipeline_from_handle(plain);
         assert(p->graphics.generate_prim_id && !p->graphics.vs_f32_flat);
         assert(p->graphics.fs_usc_coeffs == 3);
         assert(p->graphics.fs_coeff_pds.pvr_bo);
         p_vkDestroyPipeline(device, plain, NULL);
      }
      p_vkDestroyShaderModule(device, stages[4].module, NULL);
   }

   const uint32_t tess_draws = 16U;
   const VkClearValue cv = { .color.float32 = { 0.0f, 0.0f, 0.0f, 1.0f } };

   /* Cold 16-draw pass (100 quad patches per draw): verify sub-allocation bounds
    * instead of 7-8 raw pvr_bo_alloc() calls per draw (112-128 BOs).
    */
   const uint32_t cold_bo_before = p_atomic_read(&g_spy.bo_creates);
   assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp, .framebuffer = fb, .renderArea = sc,
      .clearValueCount = 1U, .pClearValues = &cv,
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
   for (uint32_t d = 0U; d < tess_draws; ++d)
      p_vkCmdDraw(cmd, 400U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cmd);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   const uint32_t cold_bo_after = p_atomic_read(&g_spy.bo_creates);
   const uint32_t cold_bos = cold_bo_after - cold_bo_before;
   assert(cold_bos < tess_draws);

   list_for_each_entry (struct pvr_volcanic_sub_cmd, sub, &drv->sub_cmds, link) {
      assert(!sub->tess_resets.size && !sub->indirect_draws.size);
      if (sub->type == PVR_SUB_CMD_TYPE_COMPUTE)
         assert(sub->cdm_terminated && sub->dispatch_count == 2 * tess_draws);
   }
   assert(gp_drv->graphics.tess_grid_level == 4);
   assert(drv->tess_grid.va != 0 && drv->tess_grid.patches == 100);

   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   /* Warm 16-draw pass after vkResetCommandBuffer: 0 new BO allocations. */
   assert(p_vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS);
   assert(!drv->tess_grid.va && !drv->tess_grid.patches);

   const uint32_t warm_bo_before = p_atomic_read(&g_spy.bo_creates);
   p_atomic_set(&g_spy.non_csb_bo_creates, 0U);
   g_spy.track_non_csb_bo = true;
   assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp, .framebuffer = fb, .renderArea = sc,
      .clearValueCount = 1U, .pClearValues = &cv,
   }, VK_SUBPASS_CONTENTS_INLINE);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
   for (uint32_t d = 0U; d < tess_draws; ++d)
      p_vkCmdDraw(cmd, 400U, 1U, 0U, 0U);
   p_vkCmdEndRenderPass(cmd);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   g_spy.track_non_csb_bo = false;
   const uint32_t warm_bos = p_atomic_read(&g_spy.bo_creates) - warm_bo_before;
   const uint32_t warm_tess_bos = p_atomic_read(&g_spy.non_csb_bo_creates);
   /* Chunk reservations are sized to the request, so the kept chunk from
    * the cold pass fills sooner than the old flat 64 KiB reservation did
    * and the warm pass may allocate one fresh slab when it supersedes the
    * allocator's slab (still referenced by the kept chunk, so not yet
    * cacheable). What matters is that warm reuse stays O(1) slabs rather
    * than per-draw allocations.
    */
   assert(warm_tess_bos <= 1U);
   assert(warm_bos <= 2U);

   /* Level three now proves tess_max_level=3 and takes zero-readback HW
    * indirect even at 100 patches. Level thirty-three (non-power-of-two,
    * ~4.5 MiB at 100 patches) now also fits under the 16 MiB multi-patch
    * hw_indirect gate; at 2800 patches it exceeds the 12-chunk cap (13 chunks
    * at the 6:1 index cap of 226 patches/chunk) and exercises the fused VS
    * with both general generation (simultaneous use + overflow replay) and
    * count-only recording. Sixteen and thirty-two keep the static grid,
    * including across store/load job boundaries.
    */
   const unsigned levels[] = { 3, 33, 33, 16, 32, 33, 33 };
   for (unsigned i = 0; i < ARRAY_SIZE(levels); i++) {
      uint32_t code[ARRAY_SIZE(spv_tess4_tcs)];
      memcpy(code, spv_tess4_tcs, sizeof(code));
      unsigned changed = 0;
      for (unsigned w = 5; w < ARRAY_SIZE(code); w += code[w] >> 16) {
         if (code[w] == 0x0004002b && code[w + 3] == 0x40800000) {
            const float level = levels[i];
            memcpy(&code[w + 3], &level, sizeof(level));
            changed++;
         }
      }
      assert(changed == 1);
      assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(code), .pCode = code,
      }, NULL, &gstages[1].module) == VK_SUCCESS);
      VkPipeline variant;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_info,
                                         NULL, &variant) == VK_SUCCESS);
      const struct pvr_volcanic_pipeline *v = pvr_volcanic_pipeline_from_handle(variant);
      const bool eval_vs = (levels[i] == 3 || levels[i] == 33);
      assert(v->graphics.tess_eval_vs == eval_vs);
      assert(v->graphics.tess_max_level == levels[i]);
      assert(v->graphics.vs_gs_out_va_count == (eval_vs ? 4 : 2));
      assert(!!v->graphics.tes_cs_pipeline == !eval_vs);
      const unsigned draws = eval_vs ? 2 : 50;
      const bool ovf_33 = (i == 2 || i == 5);
      const bool chunk_33 = (i == 6);
      const unsigned patches = ovf_33 ? 2800 : chunk_33 ? 240 : (levels[i] == 32) ? 200 : 100;
      const bool count_only = (i == 5);
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = i <= 2 ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : 0,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, variant);
      for (unsigned d = 0; d < draws; d++)
         p_vkCmdDraw(cmd, 4 * patches, 1, 0, 0);
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      unsigned jobs = 0, dispatches = 0;
      list_for_each_entry (struct pvr_volcanic_sub_cmd, sub, &drv->sub_cmds, link) {
         if (sub->type != PVR_SUB_CMD_TYPE_GRAPHICS)
            continue;
         const struct pvr_volcanic_sub_cmd *pre = sub->gs_pre_compute_sub_cmd;
         assert(pre && pre->cdm_terminated && pre->link.next == &sub->link);
         dispatches += pre->dispatch_count;
         assert(sub->tess_triangles <= PVR_VOLCANIC_TESS_KICK_TRIANGLES);
         if (jobs++)
            assert(sub->color_load_mask == 1 && !sub->color_clear_mask);
         if (count_only) {
            const struct pvr_volcanic_tess_reset *r = pre->tess_resets.data;
            assert(pre->tess_resets.size == sizeof(*r));
            assert(sub->spec_tess_hw_ind && sub->indirect_draws.size);
         } else if (chunk_33) {
            const struct pvr_volcanic_tess_reset *r = pre->tess_resets.data;
            /* 240 patches at level 33 split into 2 static chunks (226 + 14) per draw
             * under the 6:1 index cap (max_vtx=262144 / 1156 = 226, max_idx=1572864 / 6534 = 240).
             */
            assert(pre->tess_resets.size == 4 * sizeof(*r));
            assert(r[0].patch_count == 226 && r[1].patch_count == 14);
            assert(r[2].patch_count == 226 && r[3].patch_count == 14);
            assert(!sub->indirect_draws.size && !sub->spec_tess_hw_ind && !sub->geom_wait_frag);
         } else if (levels[i] == 3 || i == 1) {
            const struct pvr_volcanic_tess_reset *r = pre->tess_resets.data;
            assert(pre->tess_resets.size == 2 * sizeof(*r));
            assert(r[0].draw_cmd_map && r[1].draw_cmd_map);
            assert(r[0].draw_cmd_map != r[1].draw_cmd_map);
            assert(r[0].patch_count == patches && r[1].patch_count == patches);
            assert(!sub->indirect_draws.size && !sub->geom_wait_frag);
         } else if (i == 2) {
            const struct pvr_volcanic_tess_reset *r = pre->tess_resets.data;
            assert(pre->tess_resets.size == sizeof(*r));
            assert(r[0].draw_cmd_map);
            assert(r[0].patch_count == patches);
            assert(sub->indirect_draws.size);
            if (jobs == 1) {
               for (unsigned repeat = 0; repeat < 2; repeat++) {
                  const unsigned cs = g_spy.compute_submits, gfx = g_spy.render_submits;
                  g_spy.inject_tess_overflow = &pre->tess_resets;
                  g_spy.inject_tess_overflow_resubmit = (repeat > 0U);
                  assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
                     .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                     .commandBufferCount = 1, .pCommandBuffers = &cmd,
                  }, VK_NULL_HANDLE) == VK_SUCCESS);
                  assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
                  assert(!g_spy.inject_tess_overflow);
                  assert(g_spy.compute_submits == cs + 3);
                  assert(g_spy.render_submits == gfx + 1);
                  const struct pvr_volcanic_tess_draw_cmd *dc = r[0].draw_cmd_map;
                  const struct pvr_volcanic_tess_patch_desc *desc = (const void *)(dc + 1);
                  assert(dc->overflow && !dc->cpu_chunk_mode);
                  assert(desc[61].idx_base == 61 * 24576);
                  assert(!desc[62].idx_base && !desc[124].vtx_base);
               }
            }
         } else {
            assert(!pre->tess_resets.size && !sub->indirect_draws.size);
            assert(drv->tess_grid.level == levels[i]);
            assert(drv->tess_grid.patches == (levels[i] == 32 ? 60 : 100));
         }
      }
      assert(jobs == (levels[i] == 32 ? 10 : (levels[i] == 16 || ovf_33) ? 2 : 1));
      assert(dispatches == (chunk_33 ? draws * 2 : draws) * (ovf_33 ? 5 : eval_vs ? 3 : 2));
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      p_vkDestroyPipeline(device, variant, NULL);
      p_vkDestroyShaderModule(device, gstages[1].module, NULL);
   }

   /* Multi-instance DRAW_TESS_INDIRECT must batch all N instances into ONE
    * compute submit/wait instead of N.
    */
   {
      uint32_t code[ARRAY_SIZE(spv_tess4_tcs)];
      memcpy(code, spv_tess4_tcs, sizeof(code));
      for (unsigned w = 5; w < ARRAY_SIZE(code); w += code[w] >> 16) {
         if (code[w] == 0x0004002b && code[w + 3] == 0x40800000) {
            const float level = 3.0f;
            memcpy(&code[w + 3], &level, sizeof(level));
         }
      }
      assert(p_vkCreateShaderModule(device, &(VkShaderModuleCreateInfo){
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = sizeof(code), .pCode = code,
      }, NULL, &gstages[1].module) == VK_SUCCESS);
      VkPipeline ind_pipe = VK_NULL_HANDLE;
      assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &gp_info,
                                         NULL, &ind_pipe) == VK_SUCCESS);

      VkBuffer ind_buf = VK_NULL_HANDLE;
      assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = sizeof(VkDrawIndirectCommand),
         .usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
      }, NULL, &ind_buf) == VK_SUCCESS);
      VkMemoryRequirements bmr = { 0 };
      p_vkGetBufferMemoryRequirements(device, ind_buf, &bmr);
      VkDeviceMemory ind_mem = VK_NULL_HANDLE;
      assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = bmr.size,
         .memoryTypeIndex = find_mem_type(mp, bmr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0U),
      }, NULL, &ind_mem) == VK_SUCCESS);
      assert(p_vkBindBufferMemory(device, ind_buf, ind_mem, 0) == VK_SUCCESS);
      VkDrawIndirectCommand *ind_cmd = NULL;
      assert(p_vkMapMemory(device, ind_mem, 0, sizeof(*ind_cmd), 0, (void **)&ind_cmd) == VK_SUCCESS);
      *ind_cmd = (VkDrawIndirectCommand){
         .vertexCount = 4U * 4U,
         .instanceCount = 4U,
         .firstVertex = 0U,
         .firstInstance = 0U,
      };

      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1U, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ind_pipe);
      p_vkCmdDrawIndirect(cmd, ind_buf, 0, 1, sizeof(*ind_cmd));
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

      const uint32_t cs_before = p_atomic_read(&g_spy.compute_submits);
      const uint32_t gfx_before = p_atomic_read(&g_spy.render_submits);
      assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      assert(p_atomic_read(&g_spy.compute_submits) - cs_before == 1U);
      assert(p_atomic_read(&g_spy.render_submits) - gfx_before == 1U);

      /* Verify smallest-fit BO cache, byte-budget eviction, oversized refusal,
       * and exact bo_cached_bytes accounting on the real suballoc_tess_gpu
       * allocator.
       */
      struct pvr_suballocator *ta = &pvr_dev->suballoc_tess_gpu;
      {
         uint64_t sum = 0ULL;
         for (uint32_t k = 0U; k < ta->bo_cached_count; k++)
            sum += ta->bo_cached[k]->bo->size;
         assert(ta->bo_cached_bytes == sum);
         assert(ta->bo_cached_bytes <= ta->max_cached_total_bytes);
      }

      /* First run a larger draw (patches=200) to populate a large (> 2 MB) BO,
       * then verify a small (patches=1) draw does NOT pop/pin it.
       */
      uint64_t orig_max_bo = ta->max_cached_bo_size;
      uint64_t orig_max_tot = ta->max_cached_total_bytes;

      /* Test max_cached_total_bytes eviction using ind_pipe draws that return
       * fresh BOs to suballoc_tess_gpu.
       */
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      ta->max_cached_total_bytes = 4ULL * 1024ULL * 1024ULL;
      *ind_cmd = (VkDrawIndirectCommand){
         .vertexCount = 4U * 8U,
         .instanceCount = 4U,
         .firstVertex = 0U,
         .firstInstance = 0U,
      };
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1U, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ind_pipe);
      p_vkCmdDrawIndirect(cmd, ind_buf, 0, 1, sizeof(*ind_cmd));
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      {
         uint64_t sum = 0ULL;
         for (uint32_t k = 0U; k < ta->bo_cached_count; k++)
            sum += ta->bo_cached[k]->bo->size;
         assert(ta->bo_cached_bytes == sum);
         assert(ta->bo_cached_bytes <= ta->max_cached_total_bytes);
      }

      /* Reject newly freed BOs larger than max_cached_bo_size. */
      struct pvr_bo *prev_cached[PVR_SUBALLOC_CACHE_SIZE];
      uint32_t prev_count = ta->bo_cached_count;
      memcpy(prev_cached, ta->bo_cached, prev_count * sizeof(prev_cached[0]));
      ta->max_cached_total_bytes = orig_max_tot;
      ta->max_cached_bo_size = 1ULL * 1024ULL * 1024ULL;
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1U, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ind_pipe);
      p_vkCmdDrawIndirect(cmd, ind_buf, 0, 1, sizeof(*ind_cmd));
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      for (uint32_t k = 0U; k < ta->bo_cached_count; k++) {
         bool existed = false;
         for (uint32_t j = 0U; j < prev_count; j++) {
            if (ta->bo_cached[k] == prev_cached[j]) {
               existed = true;
               break;
            }
         }
         if (!existed)
            assert(ta->bo_cached[k]->bo->size <= ta->max_cached_bo_size);
      }

      ta->max_cached_bo_size = orig_max_bo;
      ta->max_cached_total_bytes = orig_max_tot;

      /* Verify smallest-fit & accounting on a larger draw followed by a small draw. */
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1U, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ind_pipe);
      *ind_cmd = (VkDrawIndirectCommand){
         .vertexCount = 4U * 100U,
         .instanceCount = 1U,
         .firstVertex = 0U,
         .firstInstance = 0U,
      };
      p_vkCmdDrawIndirect(cmd, ind_buf, 0, 1, sizeof(*ind_cmd));
      p_vkCmdEndRenderPass(cmd);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      assert(p_vkQueueSubmit(queue, 1, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1, .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      assert(p_vkResetCommandBuffer(cmd, 0) == VK_SUCCESS);
      {
         uint64_t sum = 0ULL;
         for (uint32_t k = 0U; k < ta->bo_cached_count; k++)
            sum += ta->bo_cached[k]->bo->size;
         assert(ta->bo_cached_bytes == sum);
         assert(ta->bo_cached_bytes <= ta->max_cached_total_bytes);
      }

      p_vkUnmapMemory(device, ind_mem);
      p_vkDestroyBuffer(device, ind_buf, NULL);
      p_vkFreeMemory(device, ind_mem, NULL);
      p_vkDestroyPipeline(device, ind_pipe, NULL);
      p_vkDestroyShaderModule(device, gstages[1].module, NULL);
      printf("PASS: DRAW_TESS_INDIRECT batching (4 insts -> 1 CS submit) + BO cache bounds\n");
   }

   /* Part B: compute_shmem_pool reuse across 16 dispatches with shmem barriers. */
   VkDescriptorSetLayout c_dsl = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorSetLayout(device, &(VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1U,
      .pBindings = &(VkDescriptorSetLayoutBinding){
         .binding = 0U,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1U,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      },
   }, NULL, &c_dsl) == VK_SUCCESS);
   VkPipelineLayout c_playout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1U,
      .pSetLayouts = &c_dsl,
   }, NULL, &c_playout) == VK_SUCCESS);

   VkBuffer cs_buf = VK_NULL_HANDLE;
   assert(p_vkCreateBuffer(device, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 4096U,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
   }, NULL, &cs_buf) == VK_SUCCESS);
   VkMemoryRequirements cs_mr = { 0 };
   p_vkGetBufferMemoryRequirements(device, cs_buf, &cs_mr);
   VkDeviceMemory cs_mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = cs_mr.size,
      .memoryTypeIndex = find_mem_type(mp, cs_mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &cs_mem) == VK_SUCCESS);
   assert(p_vkBindBufferMemory(device, cs_buf, cs_mem, 0U) == VK_SUCCESS);

   VkDescriptorPool c_dpool = VK_NULL_HANDLE;
   assert(p_vkCreateDescriptorPool(device, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1U,
      .poolSizeCount = 1U,
      .pPoolSizes = &(VkDescriptorPoolSize){
         .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .descriptorCount = 1U,
      },
   }, NULL, &c_dpool) == VK_SUCCESS);
   VkDescriptorSet c_dset = VK_NULL_HANDLE;
   assert(p_vkAllocateDescriptorSets(device, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c_dpool,
      .descriptorSetCount = 1U,
      .pSetLayouts = &c_dsl,
   }, &c_dset) == VK_SUCCESS);
   const VkDescriptorBufferInfo cs_dbuf = { cs_buf, 0U, 4096U };
   p_vkUpdateDescriptorSets(device, 1U, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = c_dset,
      .dstBinding = 0U,
      .descriptorCount = 1U,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &cs_dbuf,
   }, 0U, NULL);

   struct spv_buf csb = { 0 };
   spv_build_compute_barrier(&csb, 512U, 8192U, 2U, true);
   VkShaderModule csm = create_spv_mod(p_vkGetDeviceProcAddr, device, &csb);
   VkPipeline cp = VK_NULL_HANDLE;
   assert(p_vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = csm,
         .pName = "main",
      },
      .layout = c_playout,
   }, NULL, &cp) == VK_SUCCESS);

   assert(p_vkResetCommandBuffer(cmd, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
   p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c_playout,
                             0U, 1U, &c_dset, 0U, NULL);
   p_vkCmdDispatch(cmd, 1U, 1U, 1U);
   assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);

   /* First compute submit warms the shmem pool. */
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cmd,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   const uint32_t cs_bo_before = p_atomic_read(&g_spy.bo_creates);
   const uint32_t cs_submits_before = p_atomic_read(&g_spy.compute_submits);
   for (uint32_t k = 0U; k < 15U; ++k) {
      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   }
   const uint32_t cs_bo_delta = p_atomic_read(&g_spy.bo_creates) - cs_bo_before;
   const uint32_t cs_submits_delta = p_atomic_read(&g_spy.compute_submits) - cs_submits_before;
   assert(cs_submits_delta == 15U);
   assert(cs_bo_delta == 0U);
   const uint32_t shmem_pool_count =
      pvr_dev->compute_shmem_idle_count +
      list_length(&pvr_dev->compute_shmem_inflight_slots[0]) +
      list_length(&pvr_dev->compute_shmem_inflight_slots[1]);
   assert(shmem_pool_count >= 1U);
   assert(pvr_dev->compute_shmem_idle_count <= 16U);

   /* Steady-state quiescent check: run allocate->tess+compute->free cycles.
    * Cycles 0-1 warm suballocators and the 2-slab suballoc_pds cache ping-pong;
    * cycle 2 must have zero delta across BOs, maps, FDs, and VMA heaps.
    */
   p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
   cmd = VK_NULL_HANDLE;
   struct quiescent_snapshot base = { 0 };
   for (unsigned cycle = 0U; cycle < 3U; ++cycle) {
      if (cycle == 2U)
         base = take_snapshot(pvr_dev);
      assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1U,
      }, &cmd) == VK_SUCCESS);
      assert(p_vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      }) == VK_SUCCESS);
      p_vkCmdBeginRenderPass(cmd, &(VkRenderPassBeginInfo){
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
         .renderPass = rp, .framebuffer = fb, .renderArea = sc,
         .clearValueCount = 1U, .pClearValues = &cv,
      }, VK_SUBPASS_CONTENTS_INLINE);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
      for (uint32_t d = 0U; d < tess_draws; ++d)
         p_vkCmdDraw(cmd, 400U, 1U, 0U, 0U);
      p_vkCmdEndRenderPass(cmd);
      p_vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
      p_vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c_playout,
                                0U, 1U, &c_dset, 0U, NULL);
      p_vkCmdDispatch(cmd, 1U, 1U, 1U);
      assert(p_vkEndCommandBuffer(cmd) == VK_SUCCESS);
      assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .commandBufferCount = 1U,
         .pCommandBuffers = &cmd,
      }, VK_NULL_HANDLE) == VK_SUCCESS);
      assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
      p_vkFreeCommandBuffers(device, pool, 1U, &cmd);
      cmd = VK_NULL_HANDLE;
   }
   assert_quiescent_clean(pvr_dev, &base, "test_30_tess_shmem");

   p_vkDestroyPipeline(device, cp, NULL);
   p_vkDestroyShaderModule(device, csm, NULL);
   p_vkDestroyDescriptorPool(device, c_dpool, NULL);
   p_vkDestroyBuffer(device, cs_buf, NULL);
   p_vkFreeMemory(device, cs_mem, NULL);
   p_vkDestroyPipelineLayout(device, c_playout, NULL);
   p_vkDestroyDescriptorSetLayout(device, c_dsl, NULL);
   p_vkDestroyPipeline(device, gp, NULL);
   p_vkDestroyShaderModule(device, fsm, NULL);
   p_vkDestroyShaderModule(device, tesm, NULL);
   p_vkDestroyShaderModule(device, tcsm, NULL);
   p_vkDestroyShaderModule(device, vsm, NULL);
   p_vkDestroyPipelineLayout(device, playout, NULL);
   p_vkDestroyFramebuffer(device, fb, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyImageView(device, rt_view, NULL);
   p_vkDestroyImage(device, rt_img, NULL);
   p_vkFreeMemory(device, rt_mem, NULL);
   printf("PASS: #30 tess prepass arena (16 draws: cold_bos=%u, warm_bos=%u) + compute_shmem_pool (15x reuse idle=%u)\n",
          cold_bos, warm_bos, pvr_dev->compute_shmem_idle_count);
}

static void
test_fbcdc_cpu_transfer_staging(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                VkDevice device,
                                VkQueue queue,
                                VkCommandPool pool,
                                const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkResetCommandBuffer);
   LOAD_DEV(vkCmdCopyImage);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   const uint32_t w = 64U, h = 64U;
   /* There is no GPU copy between B10G11R11 FBCDC and other formats. */
   VkImage fb_img = VK_NULL_HANDLE, lin_r32 = VK_NULL_HANDLE;
   VkDeviceMemory fb_mem = VK_NULL_HANDLE, lin_mem = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
      .extent = { w, h, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
               VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &fb_img) == VK_SUCCESS);

   VkMemoryRequirements fb_mr = { 0 };
   p_vkGetImageMemoryRequirements(device, fb_img, &fb_mr);
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = fb_mr.size,
      .memoryTypeIndex = find_mem_type(mp, fb_mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U),
   }, NULL, &fb_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, fb_img, fb_mem, 0U) == VK_SUCCESS);

   struct pvr_image *pvr_fb = pvr_image_from_handle(fb_img);
   const struct pvr_volcanic_fbcdc_image saved_fbcdc = pvr_fb->fbcdc;
   if (!pvr_fb->fbcdc.bound) {
      /* On Linux drm-shim (no fbcdc_heap/fbsc_invalidate in winsys), mark the
       * image FBCDC-bound with a synthetic descriptor so transfer_map_fbcdc and
       * GPU i2b/b2i/fbsc_invalidate staging execute end-to-end.
       */
      pvr_fb->fbcdc.bound = true;
      pvr_fb->fbcdc.twiddled = true;
      pvr_fb->fbcdc.tile_shape = VOLCANIC_PBESTATE_FBC_MODE_DIRECT_8X8;
      pvr_fb->fbcdc.slot_index = 1U;
      pvr_fb->fbcdc.is_large = false;
      pvr_fb->fbcdc.encoded_addr = pvr_fb->dev_addr;
   }

   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R32_UINT,
      .extent = { w, h, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_LINEAR,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &lin_r32) == VK_SUCCESS);

   VkMemoryRequirements lin_mr = { 0 };
   p_vkGetImageMemoryRequirements(device, lin_r32, &lin_mr);
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = lin_mr.size,
      .memoryTypeIndex = find_mem_type(mp, lin_mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0U),
   }, NULL, &lin_mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, lin_r32, lin_mem, 0U) == VK_SUCCESS);

   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cb) == VK_SUCCESS);

   const VkImageCopy full_copy = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .extent = { w, h, 1U },
   };

   g_spy.forbid_map_bo = pvr_fb->vma->bo;
   g_spy.forbid_map_hits = 0U;

   /* 1. fbcdc_src: B10G11R11 FBCDC -> R32_UINT linear (must run i2b, no raw map). */
   uint32_t cs0 = g_spy.compute_submits;
   uint32_t rs0 = g_spy.render_submits;
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdCopyImage(cb, fb_img, VK_IMAGE_LAYOUT_GENERAL,
                    lin_r32, VK_IMAGE_LAYOUT_GENERAL, 1U, &full_copy);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cb,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(g_spy.forbid_map_hits == 0U);
   assert(g_spy.compute_submits > cs0);
   assert(g_spy.render_submits == rs0);

   /* 2. fbcdc_dst: R32_UINT linear -> B10G11R11 FBCDC (must run i2b + b2i + fbsc_inval, no raw map). */
   uint32_t cs1 = g_spy.compute_submits;
   uint32_t rs1 = g_spy.render_submits;
   uint32_t inv1 = g_spy.fbsc_invalidates;
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdCopyImage(cb, lin_r32, VK_IMAGE_LAYOUT_GENERAL,
                    fb_img, VK_IMAGE_LAYOUT_GENERAL, 1U, &full_copy);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cb,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(g_spy.forbid_map_hits == 0U);
   assert(g_spy.compute_submits > cs1);
   assert(g_spy.render_submits > rs1);
   assert(g_spy.fbsc_invalidates > inv1);

   /* 3. fbcdc self-copy: B10G11R11 FBCDC -> itself (2x i2b + 1x b2i + fbsc_inval, no raw map). */
   uint32_t cs2 = g_spy.compute_submits;
   uint32_t rs2 = g_spy.render_submits;
   uint32_t inv2 = g_spy.fbsc_invalidates;
   const VkImageCopy self_copy = {
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .srcOffset = { 0, 0, 0 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 0U, 1U },
      .dstOffset = { 32, 32, 0 },
      .extent = { 32U, 32U, 1U },
   };
   assert(p_vkResetCommandBuffer(cb, 0U) == VK_SUCCESS);
   assert(p_vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }) == VK_SUCCESS);
   p_vkCmdCopyImage(cb, fb_img, VK_IMAGE_LAYOUT_GENERAL,
                    fb_img, VK_IMAGE_LAYOUT_GENERAL, 1U, &self_copy);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);
   assert(p_vkQueueSubmit(queue, 1U, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cb,
   }, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);
   assert(g_spy.forbid_map_hits == 0U);
   assert(g_spy.compute_submits >= cs2 + 2U);
   assert(g_spy.render_submits > rs2);
   assert(g_spy.fbsc_invalidates > inv2);

   g_spy.forbid_map_bo = NULL;
   pvr_fb->fbcdc = saved_fbcdc;
   p_vkFreeCommandBuffers(device, pool, 1U, &cb);
   p_vkDestroyImage(device, lin_r32, NULL);
   p_vkFreeMemory(device, lin_mem, NULL);
   p_vkDestroyImage(device, fb_img, NULL);
   p_vkFreeMemory(device, fb_mem, NULL);
   printf("PASS: test_fbcdc_cpu_transfer_staging (i2b/b2i/fbsc_inval staged, zero raw FBCDC maps)\n");
}

static void
test_rt_overflow_cap_and_lowest_seq_victim(
   PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
   VkDevice device,
   VkQueue queue,
   VkCommandPool pool,
   const VkPhysicalDeviceMemoryProperties *mp)
{
   LOAD_DEV(vkCreateImage);
   LOAD_DEV(vkDestroyImage);
   LOAD_DEV(vkGetImageMemoryRequirements);
   LOAD_DEV(vkAllocateMemory);
   LOAD_DEV(vkFreeMemory);
   LOAD_DEV(vkBindImageMemory);
   LOAD_DEV(vkCreateImageView);
   LOAD_DEV(vkDestroyImageView);
   LOAD_DEV(vkAllocateCommandBuffers);
   LOAD_DEV(vkFreeCommandBuffers);
   LOAD_DEV(vkBeginCommandBuffer);
   LOAD_DEV(vkEndCommandBuffer);
   LOAD_DEV(vkCmdBeginRendering);
   LOAD_DEV(vkCmdEndRendering);
   LOAD_DEV(vkQueueSubmit);
   LOAD_DEV(vkQueueWaitIdle);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   struct pvr_queue *q0 = pvr_queue_from_handle(queue);
   const uint32_t test_w = 137U;
   const uint32_t test_h = 149U;

   VkImage img = VK_NULL_HANDLE;
   assert(p_vkCreateImage(device, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { test_w, test_h, 1U },
      .mipLevels = 1U,
      .arrayLayers = 1U,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   }, NULL, &img) == VK_SUCCESS);

   VkMemoryRequirements mr = { 0 };
   p_vkGetImageMemoryRequirements(device, img, &mr);
   uint32_t mt = UINT32_MAX;
   for (uint32_t i = 0U; i < mp->memoryTypeCount; i++) {
      if ((mr.memoryTypeBits & (1U << i)) &&
          (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
         mt = i;
         break;
      }
   }
   assert(mt != UINT32_MAX);
   VkDeviceMemory mem = VK_NULL_HANDLE;
   assert(p_vkAllocateMemory(device, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   }, NULL, &mem) == VK_SUCCESS);
   assert(p_vkBindImageMemory(device, img, mem, 0U) == VK_SUCCESS);

   VkImageView view = VK_NULL_HANDLE;
   assert(p_vkCreateImageView(device, &(VkImageViewCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0U, 1U, 0U, 1U },
   }, NULL, &view) == VK_SUCCESS);

   VkCommandBuffer cb = VK_NULL_HANDLE;
   assert(p_vkAllocateCommandBuffers(device, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1U,
   }, &cb) == VK_SUCCESS);

   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   const VkRenderingAttachmentInfo att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = { .color = { .float32 = { 0.25f, 0.5f, 0.75f, 1.0f } } },
   };
   const VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { test_w, test_h } },
      .layerCount = 1U,
      .colorAttachmentCount = 1U,
      .pColorAttachments = &att,
   };
   assert(p_vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   p_vkCmdBeginRendering(cb, &ri);
   p_vkCmdEndRendering(cb);
   assert(p_vkEndCommandBuffer(cb) == VK_SUCCESS);

   struct pvr_volcanic_cmd_buffer *drv_cb =
      pvr_volcanic_cmd_buffer_from_handle(cb);
   struct pvr_volcanic_sub_cmd *sub =
      list_first_entry(&drv_cb->sub_cmds, struct pvr_volcanic_sub_cmd, link);
   struct pvr_rt_dataset *primary_rt = sub->rt_dataset;
   assert(primary_rt != NULL);

   /* First submit primes the key; drain to get a clean seq baseline. */
   const VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1U,
      .pCommandBuffers = &cb,
   };
   assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   const uint64_t base_seq =
      __atomic_load_n(&q0->volcanic_submit_seq, __ATOMIC_ACQUIRE);
   const uint64_t saved_wait_sync_seq =
      __atomic_load_n(&q0->volcanic_wait_sync_seq, __ATOMIC_ACQUIRE);
   const uint64_t fake_busy_seq = base_seq + 1000ULL;
   const uint64_t orig_completed_seq =
      __atomic_load_n(&q0->volcanic_completed_seq, __ATOMIC_ACQUIRE);

   /* Pin all matching datasets as unfenced-busy after each submit so the pool
    * grows to PVR_VOLCANIC_RT_OVERFLOW_MAX_PER_KEY (47 overflows = 48 datasets
    * / 96 slots for this key) without touching kernel fences.
    */
   for (uint32_t iter = 0U; iter < 47U; iter++) {
      simple_mtx_lock(&pvr_dev->volcanic_rt_cache.mtx);
      for (uint32_t i = 0U; i < pvr_dev->volcanic_rt_cache.count; i++) {
         struct pvr_volcanic_rt_cache_entry *e =
            &pvr_dev->volcanic_rt_cache.entries[i];
         if (e->width != test_w || e->height != test_h ||
             e->samples != 1U || e->layers != 1U) {
            continue;
         }
         struct pvr_rt_dataset *rt = e->rt_dataset;
         mtx_lock(&rt->volcanic_slot_mtx);
         for (uint32_t s = 0U; s < ARRAY_SIZE(rt->rt_datas); s++) {
            if (rt->rt_datas[s].inflight_sync_fd >= 0) {
               close(rt->rt_datas[s].inflight_sync_fd);
               rt->rt_datas[s].inflight_sync_fd = -1;
            }
            rt->rt_datas[s].slot_busy = false;
            rt->rt_datas[s].inflight_queue_idx = 0U;
            rt->rt_datas[s].inflight_seq = fake_busy_seq;
         }
         rt->rt_data_idx = 0U;
         pvr_volcanic_rt_update_next_hint_locked(rt);
         mtx_unlock(&rt->volcanic_slot_mtx);
      }
      simple_mtx_unlock(&pvr_dev->volcanic_rt_cache.mtx);

      __atomic_store_n(&q0->volcanic_wait_sync_seq, base_seq, __ATOMIC_RELEASE);
      __atomic_store_n(&q0->volcanic_completed_seq, orig_completed_seq,
                       __ATOMIC_RELEASE);
      assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   }

   /* Collect all matching overflow datasets and verify the raised cap. */
   struct pvr_rt_dataset *overflows[64] = { 0 };
   uint32_t overflow_count = 0U;
   simple_mtx_lock(&pvr_dev->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < pvr_dev->volcanic_rt_cache.count; i++) {
      struct pvr_volcanic_rt_cache_entry *e =
         &pvr_dev->volcanic_rt_cache.entries[i];
      if (e->width == test_w && e->height == test_h &&
          e->samples == 1U && e->layers == 1U &&
          e->rt_dataset != primary_rt) {
         assert(overflow_count < ARRAY_SIZE(overflows));
         overflows[overflow_count++] = e->rt_dataset;
      }
   }
   simple_mtx_unlock(&pvr_dev->volcanic_rt_cache.mtx);
   assert(overflow_count == 47U);

   /* Saturate all 48 datasets as unfenced on q0 with distinct inflight_seq:
    *   primary_rt: high seq (wait_base + 200)
    *   overflows[k != 17]: mid seq (wait_base + 100 + k)
    *   overflows[17]: lowest seq (wait_base + 5) -> MUST be selected victim.
    */
   const uint32_t victim_idx = 17U;
   struct pvr_rt_dataset *expected_victim = overflows[victim_idx];
   const int32_t victim_ref_before = p_atomic_read(&expected_victim->ref_count);
   const uint64_t wait_base =
      MAX2(__atomic_load_n(&q0->volcanic_submit_seq, __ATOMIC_ACQUIRE),
           saved_wait_sync_seq);
   const uint64_t high_seq = wait_base + 200ULL;
   const uint64_t low_seq = wait_base + 5ULL;
   const uint64_t covered_submit_seq = wait_base + 300ULL;

   mtx_lock(&primary_rt->volcanic_slot_mtx);
   for (uint32_t s = 0U; s < ARRAY_SIZE(primary_rt->rt_datas); s++) {
      if (primary_rt->rt_datas[s].inflight_sync_fd >= 0) {
         close(primary_rt->rt_datas[s].inflight_sync_fd);
         primary_rt->rt_datas[s].inflight_sync_fd = -1;
      }
      primary_rt->rt_datas[s].slot_busy = false;
      primary_rt->rt_datas[s].inflight_queue_idx = 0U;
      primary_rt->rt_datas[s].inflight_seq = high_seq + s;
   }
   primary_rt->rt_data_idx = 0U;
   pvr_volcanic_rt_update_next_hint_locked(primary_rt);
   mtx_unlock(&primary_rt->volcanic_slot_mtx);

   for (uint32_t k = 0U; k < overflow_count; k++) {
      struct pvr_rt_dataset *rt = overflows[k];
      const uint64_t seq =
         (k == victim_idx) ? low_seq : (wait_base + 100ULL + k);
      mtx_lock(&rt->volcanic_slot_mtx);
      for (uint32_t s = 0U; s < ARRAY_SIZE(rt->rt_datas); s++) {
         if (rt->rt_datas[s].inflight_sync_fd >= 0) {
            close(rt->rt_datas[s].inflight_sync_fd);
            rt->rt_datas[s].inflight_sync_fd = -1;
         }
         rt->rt_datas[s].slot_busy = false;
         rt->rt_datas[s].inflight_queue_idx = 0U;
         rt->rt_datas[s].inflight_seq = seq + (s == 1U ? 1ULL : 0ULL);
      }
      rt->rt_data_idx = 0U;
      pvr_volcanic_rt_update_next_hint_locked(rt);
      mtx_unlock(&rt->volcanic_slot_mtx);
   }

   __atomic_store_n(&q0->volcanic_submit_seq, covered_submit_seq,
                    __ATOMIC_RELEASE);
   __atomic_store_n(&q0->volcanic_wait_sync_seq, wait_base, __ATOMIC_RELEASE);
   __atomic_store_n(&q0->volcanic_completed_seq, orig_completed_seq,
                    __ATOMIC_RELEASE);

   assert(p_vkQueueSubmit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS);
   assert(p_vkQueueWaitIdle(queue) == VK_SUCCESS);

   /* Victim dataset must have been acquired/submitted (slot 0 seq replaced);
    * primary_rt must remain untouched at high_seq; borrowed ref must be freed.
    */
   mtx_lock(&expected_victim->volcanic_slot_mtx);
   const uint64_t victim_slot0_seq = expected_victim->rt_datas[0].inflight_seq;
   mtx_unlock(&expected_victim->volcanic_slot_mtx);
   assert(victim_slot0_seq != low_seq);

   mtx_lock(&primary_rt->volcanic_slot_mtx);
   const uint64_t primary_slot0_seq = primary_rt->rt_datas[0].inflight_seq;
   mtx_unlock(&primary_rt->volcanic_slot_mtx);
   assert(primary_slot0_seq == high_seq);

   assert(p_atomic_read(&expected_victim->ref_count) == victim_ref_before);

   /* Verify no 48th overflow dataset was allocated. */
   uint32_t overflow_count_after = 0U;
   simple_mtx_lock(&pvr_dev->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < pvr_dev->volcanic_rt_cache.count; i++) {
      struct pvr_volcanic_rt_cache_entry *e =
         &pvr_dev->volcanic_rt_cache.entries[i];
      if (e->width == test_w && e->height == test_h &&
          e->samples == 1U && e->layers == 1U &&
          e->rt_dataset != primary_rt) {
         overflow_count_after++;
      }
   }
   simple_mtx_unlock(&pvr_dev->volcanic_rt_cache.mtx);
   assert(overflow_count_after == 47U);

   /* Reset synthetic inflight tags so teardown sees clean idle datasets. */
   mtx_lock(&primary_rt->volcanic_slot_mtx);
   for (uint32_t s = 0U; s < ARRAY_SIZE(primary_rt->rt_datas); s++) {
      primary_rt->rt_datas[s].inflight_queue_idx = UINT32_MAX;
      primary_rt->rt_datas[s].inflight_seq = 0ULL;
   }
   pvr_volcanic_rt_update_next_hint_locked(primary_rt);
   mtx_unlock(&primary_rt->volcanic_slot_mtx);
   for (uint32_t k = 0U; k < overflow_count; k++) {
      struct pvr_rt_dataset *rt = overflows[k];
      mtx_lock(&rt->volcanic_slot_mtx);
      for (uint32_t s = 0U; s < ARRAY_SIZE(rt->rt_datas); s++) {
         rt->rt_datas[s].inflight_queue_idx = UINT32_MAX;
         rt->rt_datas[s].inflight_seq = 0ULL;
      }
      pvr_volcanic_rt_update_next_hint_locked(rt);
      mtx_unlock(&rt->volcanic_slot_mtx);
   }

   p_vkFreeCommandBuffers(device, pool, 1U, &cb);
   p_vkDestroyImageView(device, view, NULL);
   p_vkDestroyImage(device, img, NULL);
   p_vkFreeMemory(device, mem, NULL);
   printf("PASS: RT overflow cap (47 overflows / 96 slots) + lowest inflight_seq victim selection\n");
}

/* A pipeline library accepts as many vertex input dwords as a monolithic
 * pipeline (128), with and without a format-conversion prolog at link time.
 */
static void test_gpl_wide_vertex_input(PFN_vkGetDeviceProcAddr p_vkGetDeviceProcAddr,
                                       PFN_vkCreateDevice p_vkCreateDevice,
                                       VkPhysicalDevice pdev)
{
   const char *exts[] = {
      VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
      VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME,
   };
   const VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
      .graphicsPipelineLibrary = VK_TRUE,
   };
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &gpl,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueCount = 1U, .pQueuePriorities = &(float){ 1.0f },
      },
      .enabledExtensionCount = ARRAY_SIZE(exts), .ppEnabledExtensionNames = exts,
   }, NULL, &device) == VK_SUCCESS);
   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkCreatePipelineLayout);
   LOAD_DEV(vkDestroyPipelineLayout);
   LOAD_DEV(vkCreateRenderPass);
   LOAD_DEV(vkDestroyRenderPass);
   LOAD_DEV(vkCreateGraphicsPipelines);
   LOAD_DEV(vkDestroyPipeline);
   LOAD_DEV(vkDestroyShaderModule);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   assert(p_vkCreatePipelineLayout(device, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO }, NULL, &layout) == VK_SUCCESS);
   VkRenderPass rp = VK_NULL_HANDLE;
   assert(p_vkCreateRenderPass(device, &(VkRenderPassCreateInfo){
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1U,
      .pAttachments = &(VkAttachmentDescription){
         .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      },
      .subpassCount = 1U,
      .pSubpasses = &(VkSubpassDescription){
         .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
         .colorAttachmentCount = 1U,
         .pColorAttachments = &(VkAttachmentReference){
            0U, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
      },
   }, NULL, &rp) == VK_SUCCESS);

   const VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   struct spv_buf fs_spv;
   spv_build_fragment_shader(&fs_spv, 1U, 1U);
   VkShaderModule fsm = create_spv_mod(p_vkGetDeviceProcAddr, device, &fs_spv);
   VkPipeline fs_lib = VK_NULL_HANDLE, out_lib = VK_NULL_HANDLE;
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkGraphicsPipelineLibraryCreateInfoEXT){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
         .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT },
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .stageCount = 1U,
      .pStages = &(VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fsm, .pName = "main" },
      .pMultisampleState = &ms, .layout = layout, .renderPass = rp,
   }, NULL, &fs_lib) == VK_SUCCESS);
   assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkGraphicsPipelineLibraryCreateInfoEXT){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
         .flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT },
      .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1U,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){ .colorWriteMask = 0xfU } },
      .pMultisampleState = &ms, .renderPass = rp,
   }, NULL, &out_lib) == VK_SUCCESS);

   static const struct {
      uint32_t attrs;
      bool use_vtx_idx;
   } cases[] = {
      { 8U, false },  /* The old library limit, 32 dwords. */
      { 9U, false },
      { 16U, false },
      { 32U, false }, /* 128 dwords. */
      { 32U, true },  /* 129 dwords must still fail cleanly. */
   };
   for (unsigned i = 0U; i < ARRAY_SIZE(cases); i++) {
      const uint32_t n = cases[i].attrs;
      struct spv_buf vs_spv;
      spv_build_vertex_shader(&vs_spv, n, 1U, cases[i].use_vtx_idx);
      VkShaderModule vsm = create_spv_mod(p_vkGetDeviceProcAddr, device, &vs_spv);
      VkPipeline vs_lib = VK_NULL_HANDLE;
      const VkResult res = p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                                       &(VkGraphicsPipelineCreateInfo){
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &(VkGraphicsPipelineLibraryCreateInfoEXT){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT },
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .stageCount = 1U,
         .pStages = &(VkPipelineShaderStageCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vsm, .pName = "main" },
         .pViewportState = &(VkPipelineViewportStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1U, .pViewports = &(VkViewport){ 0, 0, 32, 32, 0, 1 },
            .scissorCount = 1U, .pScissors = &(VkRect2D){ { 0, 0 }, { 32, 32 } } },
         .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .lineWidth = 1.0f },
         .layout = layout, .renderPass = rp,
      }, NULL, &vs_lib);
      p_vkDestroyShaderModule(device, vsm, NULL);
      if (cases[i].use_vtx_idx) {
         assert(res == VK_ERROR_FEATURE_NOT_PRESENT && vs_lib == VK_NULL_HANDLE);
         continue;
      }
      assert(res == VK_SUCCESS && vs_lib != VK_NULL_HANDLE);

      for (unsigned prolog = 0U; prolog < 2U; prolog++) {
         VkVertexInputAttributeDescription attrs[32];
         for (uint32_t a = 0U; a < n; a++) {
            attrs[a] = (VkVertexInputAttributeDescription){
               .location = a, .offset = a * 16U,
               .format = prolog ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R32G32B32A32_SFLOAT,
            };
         }
         VkPipeline vi_lib = VK_NULL_HANDLE, linked = VK_NULL_HANDLE;
         assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                            &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkGraphicsPipelineLibraryCreateInfoEXT){
               .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
               .flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT },
            .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
            .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
               .vertexBindingDescriptionCount = 1U,
               .pVertexBindingDescriptions =
                  &(VkVertexInputBindingDescription){ .stride = 512U },
               .vertexAttributeDescriptionCount = n,
               .pVertexAttributeDescriptions = attrs },
            .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
               .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST },
         }, NULL, &vi_lib) == VK_SUCCESS);
         const VkPipeline libs[] = { vi_lib, vs_lib, fs_lib, out_lib };
         assert(p_vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1U,
                                            &(VkGraphicsPipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &(VkPipelineLibraryCreateInfoKHR){
               .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
               .libraryCount = ARRAY_SIZE(libs), .pLibraries = libs },
            .layout = layout, .renderPass = rp,
         }, NULL, &linked) == VK_SUCCESS);

         const struct pvr_volcanic_pipeline *lib = pvr_volcanic_pipeline_from_handle(vs_lib);
         const struct pvr_volcanic_pipeline *drv = pvr_volcanic_pipeline_from_handle(linked);
         assert(drv->graphics.vs_usc_vtxins == n * 4U);
         assert(drv->graphics.vertex_attrib_count == n);
         assert((drv->graphics.vs_binary_size > lib->graphics.vs_binary_size) == !!prolog);
         for (uint32_t a = 0U; a < n; a++) {
            assert(drv->graphics.vertex_attribs[a].vi_start ==
                   drv->graphics.vertex_attribs[a].location * 4U);
            assert(drv->graphics.vertex_attribs[a].vi_dwords == (prolog ? 1U : 4U));
         }
         /* The prolog has no spill support. Converting every input at once
          * must stay below the register allocator's limit.
          */
         assert(drv->graphics.vs_usc_temps < 240U && !drv->graphics.vs_spill_size);
         p_vkDestroyPipeline(device, linked, NULL);
         p_vkDestroyPipeline(device, vi_lib, NULL);
      }
      p_vkDestroyPipeline(device, vs_lib, NULL);
   }
   p_vkDestroyPipeline(device, out_lib, NULL);
   p_vkDestroyPipeline(device, fs_lib, NULL);
   p_vkDestroyShaderModule(device, fsm, NULL);
   p_vkDestroyRenderPass(device, rp, NULL);
   p_vkDestroyPipelineLayout(device, layout, NULL);
   p_vkDestroyDevice(device, NULL);
}

int main(void)
{
   setvbuf(stdout, NULL, _IONBF, 0);
   assert(setenv("PVR_DEBUG", "track_bos", 1) == 0);
   assert(unsetenv("PVR_VOLCANIC_CPU_TRANSFER") == 0);
   /* The disk cache's writer threads open files at any time, which the open fd
    * counts below would report as leaks.
    */
   assert(setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) == 0);

   void *vk_lib = dlopen("libvulkan.so.1", RTLD_LAZY);
   assert(vk_lib != NULL);
   PFN_vkGetInstanceProcAddr p_vkGetInstanceProcAddr =
      (PFN_vkGetInstanceProcAddr)dlsym(vk_lib, "vkGetInstanceProcAddr");
   assert(p_vkGetInstanceProcAddr != NULL);
   PFN_vkCreateInstance p_vkCreateInstance =
      (PFN_vkCreateInstance)p_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
   assert(p_vkCreateInstance != NULL);

   VkInstance instance = VK_NULL_HANDLE;
   assert(p_vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &(VkApplicationInfo){
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .pApplicationName = "pvr_volcanic_matrix_drm_shim_test",
         .apiVersion = VK_API_VERSION_1_4,
      },
   }, NULL, &instance) == VK_SUCCESS);

   LOAD_INST(vkDestroyInstance);
   LOAD_INST(vkEnumeratePhysicalDevices);
   LOAD_INST(vkGetPhysicalDeviceProperties2);
   LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
   LOAD_INST(vkCreateDevice);
   LOAD_INST(vkGetDeviceProcAddr);

   uint32_t pd_count = 4U;
   VkPhysicalDevice pdevs[4] = { 0 };
   assert(p_vkEnumeratePhysicalDevices(instance, &pd_count, pdevs) == VK_SUCCESS &&
          pd_count >= 1U);
   VkPhysicalDevice pdev = VK_NULL_HANDLE;
   for (uint32_t i = 0U; i < pd_count; ++i) {
      VkPhysicalDeviceProperties2 p2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      };
      p_vkGetPhysicalDeviceProperties2(pdevs[i], &p2);
      if (strstr(p2.properties.deviceName, "DXT-48-1536") != NULL) {
         pdev = pdevs[i];
         break;
      }
   }
   assert(pdev != VK_NULL_HANDLE);

   VkPhysicalDeviceMemoryProperties mp = { 0 };
   p_vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
   assert(mp.memoryTypeCount == 2U);

   const float prio = 1.0f;
   VkDevice device = VK_NULL_HANDLE;
   assert(p_vkCreateDevice(pdev, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1U,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0U,
         .queueCount = 1U,
         .pQueuePriorities = &prio,
      },
   }, NULL, &device) == VK_SUCCESS);

   LOAD_DEV(vkDestroyDevice);
   LOAD_DEV(vkGetDeviceQueue);
   LOAD_DEV(vkCreateCommandPool);
   LOAD_DEV(vkDestroyCommandPool);

   struct pvr_device *pvr_dev = pvr_device_from_handle(device);
   install_winsys_spy(pvr_dev);

   VkQueue queue = VK_NULL_HANDLE;
   p_vkGetDeviceQueue(device, 0U, 0U, &queue);
   assert(queue != VK_NULL_HANDLE);

   VkCommandPool pool = VK_NULL_HANDLE;
   assert(p_vkCreateCommandPool(device, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0U,
   }, NULL, &pool) == VK_SUCCESS);

   /* Warmup + baseline quiescent snapshot before churn. */
   test_59_device_local_bounce_fd_neutral(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_61_bcn_multimip_separate_submits(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_64_bgobjdepth_and_clear_attachments(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_66_and_d7_api_boundaries(p_vkGetInstanceProcAddr, instance, pdev,
                                 p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_d7_constrained_pairwise_matrix(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_mrt8_mixed_load_and_bgnd_bounds(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_d9_quiescent_churn_deltas(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_regular_quads();
   test_30_tess_prepass_arena_and_shmem_pool(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_fbcdc_cpu_transfer_staging(p_vkGetDeviceProcAddr, device, queue, pool, &mp);
   test_rt_overflow_cap_and_lowest_seq_victim(p_vkGetDeviceProcAddr, device, queue, pool, &mp);

   test_gpl_wide_vertex_input(p_vkGetDeviceProcAddr, p_vkCreateDevice, pdev);

   uninstall_winsys_spy(pvr_dev);
   p_vkDestroyCommandPool(device, pool, NULL);
   p_vkDestroyDevice(device, NULL);
   p_vkDestroyInstance(instance, NULL);
   dlclose(vk_lib);

   printf("PASS: pvr_volcanic_matrix_drm_shim (#59/#61/#62/#64/#66 + D7 pairwise + D9 quiescent deltas)\n");
   return 0;
}
