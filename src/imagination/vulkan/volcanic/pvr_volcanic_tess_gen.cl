/*
 * Copyright © 2026 Omamobile Contributors
 * Copyright (c) Microsoft Corporation
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room fixed-function Vulkan tessellator point and index generator
 * (Pass 2 of compute-lowered tessellation for PowerVR Volcanic).
 */

#include "pco/usclib/libcl.h"

#define TESS_SPACING_EQUAL     0u
#define TESS_SPACING_FRAC_ODD  1u
#define TESS_SPACING_FRAC_EVEN 2u

#define TESS_FLAG_SPACING_MASK 0x3u
#define TESS_FLAG_POINT_MODE   (1u << 2)
#define TESS_FLAG_SWAP_WINDING (1u << 3)

/* Parameter block passed via sh[8..9] (PVR_VOLCANIC_GS_PARAMS_SH_START). */
#define TESS_PARAM_DRAW_CMD_LO    0u
#define TESS_PARAM_PATCH_DESC_LO  8u
#define TESS_PARAM_COORD_LO       16u
#define TESS_PARAM_IBO_LO         24u
#define TESS_PARAM_FLAGS          32u

#define TESS_PATCH_DESC_STRIDE    48u

#define FXP_FRACTION_BITS 16u
#define FXP_FRACTION_MASK 0x0000ffffu
#define FXP_INTEGER_MASK  0x7fff0000u
#define FXP_ONE           (1u << FXP_FRACTION_BITS)
#define FXP_ONE_HALF      0x00008000u
#define FXP_ONE_THIRD     0x00005555u
#define FXP_TWO_THIRDS    0x0000aaaau

#define TESS_EPSILON                   0.0000152587890625f
#define TESS_MIN_ODD_PLUS_HALF_EPSILON (1.0f + TESS_EPSILON * 0.5f)

static inline uint
tess_fixed_reciprocal(uint k)
{
   return (k == 0u) ? 0xffffffffu : ((FXP_ONE + (k >> 1)) / k);
}

static inline int
tess_final_point_pos(int i)
{
   uint u = (uint)i;
   uint idx = u / 5u;
   uint sh = (u - idx * 5u) * 6u;
   uint w = 0u;
   if (idx == 0u)      w = 0x11210800u;
   else if (idx == 1u) w = 0x024c9484u;
   else if (idx == 2u) w = 0x16155294u;
   else if (idx == 3u) w = 0x0c6015cbu;
   else if (idx == 4u) w = 0x1b35a199u;
   else if (idx == 5u) w = 0x0774e703u;
   else                w = 0x0001f3deu;
   return (int)((w >> sh) & 0x3fu);
}

static inline int
tess_loop_start(int n)
{
   if (n <= 1)
      return 1;
   if (n == 2)
      return 17;
   if (n <= 4)
      return 9;
   if (n <= 8)
      return 5;
   if (n <= 16)
      return 3;
   return 2;
}

static inline int
tess_loop_end(int n)
{
   if (n <= 1)
      return 0;
   if (n <= 3)
      return 17;
   if (n <= 7)
      return 25;
   if (n <= 15)
      return 29;
   if (n <= 31)
      return 31;
   return 32;
}

static inline float
tess_clamp_factor(float factor, uint spacing, bool force_gt_one)
{
   float lower = (spacing == TESS_SPACING_FRAC_EVEN) ? 2.0f : 1.0f;
   float upper = (spacing == TESS_SPACING_FRAC_ODD) ? 63.0f : 64.0f;

   if (spacing == TESS_SPACING_FRAC_ODD && force_gt_one)
      lower = 1.0f + TESS_EPSILON;

   if (!(factor > lower))
      factor = lower;
   if (factor > upper)
      factor = upper;

   if (spacing == TESS_SPACING_EQUAL)
      factor = ceil(factor);

   return factor;
}

static inline uint
tess_float_to_fxp(float input)
{
   return (uint)(input * (float)FXP_ONE + 0.5f);
}

static inline bool
tess_is_odd_float(float input)
{
   return (((int)input) & 1) != 0;
}

static inline uint
tess_fxp_ceil(uint input)
{
   if (input & FXP_FRACTION_MASK)
      return (input & FXP_INTEGER_MASK) + FXP_ONE;
   return input;
}

static inline uint
tess_fxp_floor(uint input)
{
   return input & FXP_INTEGER_MASK;
}

static inline uint
tess_remove_msb(uint val)
{
   if (val == 0u)
      return 0u;
   uint msb = nir_ufind_msb(val);
   return val & ~(1u << msb);
}

static inline int
tess_num_points_for_factor(bool odd, uint fxp_factor)
{
   uint f = fxp_factor + (odd ? (FXP_ONE + 1u) : 1u);
   int r = (int)(tess_fxp_ceil(f >> 1) >> (FXP_FRACTION_BITS - 1u));
   return odd ? r : (r + 1);
}

/* Packed tess_factor_ctx in uint4:
 *   .x = num_half_points | ((uint)split_point << 16)
 *   .y = fxp_inv_floor
 *   .z = fxp_inv_ceil
 *   .w = fxp_half_fraction
 */
static inline uint4
make_tess_factor_ctx(bool odd, uint fxp_factor)
{
   uint fxp_half = (fxp_factor + 1u) >> 1;
   if (odd || fxp_half == FXP_ONE_HALF)
      fxp_half += FXP_ONE_HALF;

   uint fxp_floor = tess_fxp_floor(fxp_half);
   uint fxp_ceil = tess_fxp_ceil(fxp_half);

   uint fxp_half_fraction = fxp_half - fxp_floor;
   uint num_half_points = fxp_ceil >> FXP_FRACTION_BITS;
   uint split_point;

   if (fxp_ceil == fxp_floor) {
      split_point = num_half_points + 1u;
   } else if (odd) {
      if (fxp_floor == FXP_ONE) {
         split_point = 0u;
      } else {
         uint n = (fxp_floor >> FXP_FRACTION_BITS) - 1u;
         split_point = (tess_remove_msb(n) << 1) + 1u;
      }
   } else {
      uint n = fxp_floor >> FXP_FRACTION_BITS;
      split_point = (tess_remove_msb(n) << 1) + 1u;
   }

   uint num_floor_segs = (fxp_floor * 2u) >> FXP_FRACTION_BITS;
   uint num_ceil_segs = (fxp_ceil * 2u) >> FXP_FRACTION_BITS;
   if (odd) {
      num_floor_segs -= 1u;
      num_ceil_segs -= 1u;
   }

   return (uint4)(num_half_points | (split_point << 16),
                  tess_fixed_reciprocal(num_floor_segs),
                  tess_fixed_reciprocal(num_ceil_segs),
                  fxp_half_fraction);
}

static inline int
ctx_num_half_points(uint4 ctx)
{
   return (int)(ctx.x & 0xffffu);
}

static inline uint
place_point_1d(bool odd, uint4 ctx, int point)
{
   int num_half = ctx_num_half_points(ctx);
   int split_pt = (int)(ctx.x >> 16);

   bool flip = false;
   if (point >= num_half) {
      point = (num_half << 1) - point;
      if (odd)
         point -= 1;
      flip = true;
   }
   if (point == num_half)
      return FXP_ONE_HALF;

   uint idx_ceil = (uint)point;
   uint idx_floor = (point > split_pt) ? (idx_ceil - 1u) : idx_ceil;

   uint loc_floor = idx_floor * ctx.y;
   uint loc_ceil = idx_ceil * ctx.z;

   uint loc = loc_floor * (FXP_ONE - ctx.w) + loc_ceil * ctx.w;
   loc = (loc + FXP_ONE_HALF) >> FXP_FRACTION_BITS;

   return flip ? (FXP_ONE - loc) : loc;
}

static inline void
emit_point(uint2 coord_base, uint vtx_off, uint patch, uint fxp_u, uint fxp_v)
{
   float u = (float)fxp_u * (1.0f / (float)FXP_ONE);
   float v = (float)fxp_v * (1.0f / (float)FXP_ONE);
   uint byte_off = vtx_off * 16u;
   uint2 a0 = nir_uadd64_32(coord_base.x, coord_base.y, byte_off);
   uint2 a1 = nir_uadd64_32(coord_base.x, coord_base.y, byte_off + 8u);
   nir_dma_st_pco(false, a0, as_uint(u), as_uint(v));
   nir_dma_st_pco(false, a1, patch, 0u);
}

/* Packed index patching state in two int4 vectors:
 *   p0 = (mode, in_delta_or_inv_base, in_bad_or_corner_bad, in_repl_or_corner_repl)
 *   p1 = (out_patch_base_or_inv_end, out_delta, out_bad, out_repl)
 */
static inline int
patch_index_value(int idx, int4 p0, int4 p1)
{
   if (p0.x == 1) {
      if (idx >= p1.x)
         return (idx == p1.z) ? p1.w : (idx + p1.y);
      return (idx == p0.z) ? p0.w : (idx + p0.y);
   }
   if (p0.x == 2) {
      if (idx >= p0.y)
         return (idx == p0.z) ? p0.w : (p1.x - idx);
      if (idx == p0.z)
         return p0.w;
   }
   return idx;
}

static inline void
emit_idx(uint2 ibo_base, uint idx_off, uint vtx_base, int index)
{
   uint2 addr = nir_uadd64_32(ibo_base.x, ibo_base.y, idx_off * 4u);
   /* A uint3 literal is padded to uint4 in memory. The resulting pointer
    * casts prevent SSA promotion and cost 16 scratch bytes per inlined store
    * per hardware instance. Keep the payload in SSA and store one index.
    */
   uint4 payload = (uint4)(addr, vtx_base + (uint)index, 0u);
   nir_dma_st_pco__1(payload.xyz, false);
}

static inline void
emit_tri(uint2 ibo_base,
         uint idx_off,
         uint vtx_base,
         bool swap_winding,
         int4 p0,
         int4 p1,
         int i0,
         int i1,
         int i2)
{
   int a = patch_index_value(i0, p0, p1);
   int b = patch_index_value(i1, p0, p1);
   int c = patch_index_value(i2, p0, p1);

   if (swap_winding) {
      int tmp = b;
      b = c;
      c = tmp;
   }

   emit_idx(ibo_base, idx_off, vtx_base, a);
   emit_idx(ibo_base, idx_off + 1u, vtx_base, b);
   emit_idx(ibo_base, idx_off + 2u, vtx_base, c);
}

static void
stitch_regular(uint2 ibo_base,
               uint vtx_base,
               bool swap_winding,
               int4 p0,
               int4 p1,
               bool trapezoid,
               int diag_mode,
               uint base_idx_off,
               int num_inside_pts,
               int inside_pt,
               int outside_pt)
{
   if (trapezoid) {
      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, outside_pt + 1, inside_pt);
      base_idx_off += 3u;
      outside_pt++;
   }

   int p;
   if (diag_mode == 1) {
      for (p = 0; p < num_inside_pts - 1; p++) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, outside_pt + 1);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt + 1, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      }
   } else if (diag_mode == 2) {
      for (p = 0; p < num_inside_pts / 2 - 1; p++) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, outside_pt + 1, inside_pt);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt + 1, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      }

      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, inside_pt + 1, inside_pt);
      base_idx_off += 3u;
      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, outside_pt + 1, inside_pt + 1);
      base_idx_off += 3u;
      inside_pt++;
      outside_pt++;
      p += 2;

      for (; p < num_inside_pts; p++) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, outside_pt + 1, inside_pt);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt + 1, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      }
   } else {
      for (p = 0; p < num_inside_pts / 2; p++) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, inside_pt + 1, inside_pt);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, outside_pt + 1, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      }
      for (; p < num_inside_pts - 1; p++) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, outside_pt + 1);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt + 1, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      }
   }

   if (trapezoid) {
      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, outside_pt + 1, inside_pt);
   }
}

static void
stitch_transition(uint2 ibo_base,
                  uint vtx_base,
                  bool swap_winding,
                  int4 p0,
                  int4 p1,
                  uint base_idx_off,
                  int inside_pt,
                  int inside_half_pts,
                  bool inside_odd,
                  int outside_pt,
                  int outside_half_pts,
                  bool outside_odd)
{
   if (inside_odd)
      inside_half_pts -= 1;
   if (outside_odd)
      outside_half_pts -= 1;

   int i_start = min(tess_loop_start(inside_half_pts), tess_loop_start(outside_half_pts));
   int i_end = max(tess_loop_end(inside_half_pts), tess_loop_end(outside_half_pts));

   if (tess_final_point_pos(0) < outside_half_pts) {
      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, outside_pt + 1, inside_pt);
      base_idx_off += 3u;
      outside_pt++;
   }

   for (int i = i_start; i <= i_end; i++) {
      int pos = tess_final_point_pos(i);
      if (pos < inside_half_pts) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
      }
      if (pos < outside_half_pts) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, outside_pt + 1, inside_pt);
         base_idx_off += 3u;
         outside_pt++;
      }
   }

   if (inside_odd != outside_odd || inside_odd) {
      if (inside_odd == outside_odd) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, inside_pt + 1);
         base_idx_off += 3u;
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt + 1, outside_pt, outside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
         outside_pt++;
      } else if (!inside_odd) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, outside_pt + 1);
         base_idx_off += 3u;
         outside_pt++;
      } else {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
      }
   }

   for (int i = i_end; i >= i_start; i--) {
      int pos = tess_final_point_pos(i);
      if (pos < outside_half_pts) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  outside_pt, outside_pt + 1, inside_pt);
         base_idx_off += 3u;
         outside_pt++;
      }
      if (pos < inside_half_pts) {
         emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
                  inside_pt, outside_pt, inside_pt + 1);
         base_idx_off += 3u;
         inside_pt++;
      }
   }

   if (tess_final_point_pos(0) < outside_half_pts) {
      emit_tri(ibo_base, base_idx_off, vtx_base, swap_winding, p0, p1,
               outside_pt, outside_pt + 1, inside_pt);
   }
}

static inline uint4
select_ctx4(int idx, uint4 c0, uint4 c1, uint4 c2, uint4 c3)
{
   if (idx == 0)
      return c0;
   if (idx == 1)
      return c1;
   if (idx == 2)
      return c2;
   return c3;
}

static inline int
select_int4_comp(int idx, int4 v)
{
   if (idx == 0)
      return v.x;
   if (idx == 1)
      return v.y;
   if (idx == 2)
      return v.z;
   return v.w;
}

static inline int4
set_int4_comp(int idx, int4 v, int val)
{
   if (idx == 0)
      v.x = val;
   else if (idx == 1)
      v.y = val;
   else if (idx == 2)
      v.z = val;
   else
      v.w = val;
   return v;
}

#define LOAD_TESS_JOB()                                                                   \
   uint params_lo = nir_load_preamble(1, 8, 0);                                           \
   uint params_hi = nir_load_preamble(1, 9, 0);                                           \
   uint2 cmd_va = nir_dma_ld_pco(2, nir_uadd64_32(params_lo, params_hi, TESS_PARAM_DRAW_CMD_LO)); \
   uint4 cmd0 = nir_dma_ld_pco(4, cmd_va);                                                \
   uint2 cmd1 = nir_dma_ld_pco(2, nir_uadd64_32(cmd_va.x, cmd_va.y, 16u));                \
   if (cmd0.z != 0u && cmd0.w == 0u)                                                      \
      return;                                                                             \
   uint patch = cmd1.x + get_global_id(0);                                                \
   if (patch >= cmd1.y)                                                                   \
      return;                                                                             \
   uint2 pdesc_va = nir_dma_ld_pco(2, nir_uadd64_32(params_lo, params_hi, TESS_PARAM_PATCH_DESC_LO)); \
   uint2 paddr0 = nir_umad64_32(patch, TESS_PATCH_DESC_STRIDE, pdesc_va.x, pdesc_va.y);   \
   uint4 pd0 = nir_dma_ld_pco(4, paddr0);                                                 \
   if (pd0.z == 0u)                                                                       \
      return;                                                                             \
   float4 outer = as_float4(nir_dma_ld_pco(4, nir_uadd64_32(paddr0.x, paddr0.y, 16u)));   \
   float2 inner = as_float2(nir_dma_ld_pco(2, nir_uadd64_32(paddr0.x, paddr0.y, 32u)));   \
   uint2 coord_va = nir_dma_ld_pco(2, nir_uadd64_32(params_lo, params_hi, TESS_PARAM_COORD_LO)); \
   uint2 ibo_va = nir_dma_ld_pco(2, nir_uadd64_32(params_lo, params_hi, TESS_PARAM_IBO_LO)); \
   uint tess_flags = nir_dma_ld_pco(1, nir_uadd64_32(params_lo, params_hi, TESS_PARAM_FLAGS)); \
   uint vtx_base = pd0.x;                                                                 \
   uint idx_base = pd0.y;                                                                 \
   uint2 coord_base = nir_umad64_32(vtx_base, 16u, coord_va.x, coord_va.y);               \
   uint2 ibo_base = nir_umad64_32(idx_base, 4u, ibo_va.x, ibo_va.y)

KERNEL(64)
tess_tri_gen(void)
{
   LOAD_TESS_JOB();

   uint spacing = tess_flags & TESS_FLAG_SPACING_MASK;
   bool point_mode = (tess_flags & TESS_FLAG_POINT_MODE) != 0u;
   bool swap_winding = (tess_flags & TESS_FLAG_SWAP_WINDING) != 0u;

   float o0 = outer.x;
   float o1 = outer.y;
   float o2 = outer.z;
   float in_f = inner.x;
   if (!(o0 > 0.0f) || !(o1 > 0.0f) || !(o2 > 0.0f))
      return;

   o0 = tess_clamp_factor(o0, spacing, false);
   o1 = tess_clamp_factor(o1, spacing, false);
   o2 = tess_clamp_factor(o2, spacing, false);

   bool force_gt_one = (o0 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (o1 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (o2 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (in_f > TESS_MIN_ODD_PLUS_HALF_EPSILON);
   in_f = tess_clamp_factor(in_f, spacing, force_gt_one);

   bool odd0 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o0) : (spacing == TESS_SPACING_FRAC_ODD);
   bool odd1 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o1) : (spacing == TESS_SPACING_FRAC_ODD);
   bool odd2 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o2) : (spacing == TESS_SPACING_FRAC_ODD);
   bool in_odd = (spacing == TESS_SPACING_EQUAL)
                    ? (tess_is_odd_float(in_f) && (in_f != 1.0f))
                    : (spacing == TESS_SPACING_FRAC_ODD);
   uint odd_mask = (odd0 ? 1u : 0u) | (odd1 ? 2u : 0u) | (odd2 ? 4u : 0u);

   uint fx0 = tess_float_to_fxp(o0);
   uint fx1 = tess_float_to_fxp(o1);
   uint fx2 = tess_float_to_fxp(o2);
   uint f_in = tess_float_to_fxp(in_f);

   if (spacing != TESS_SPACING_FRAC_EVEN &&
       f_in == FXP_ONE && fx0 == FXP_ONE && fx1 == FXP_ONE && fx2 == FXP_ONE) {
      emit_point(coord_base, 0u, patch, 0u, FXP_ONE);
      emit_point(coord_base, 1u, patch, 0u, 0u);
      emit_point(coord_base, 2u, patch, FXP_ONE, 0u);
      if (!point_mode)
         emit_tri(ibo_base, 0u, vtx_base, swap_winding, (int4)(0), (int4)(0), 0, 1, 2);
      return;
   }

   uint4 out_c0 = make_tess_factor_ctx(odd0, fx0);
   uint4 out_c1 = make_tess_factor_ctx(odd1, fx1);
   uint4 out_c2 = make_tess_factor_ctx(odd2, fx2);
   uint4 in_ctx = make_tess_factor_ctx(in_odd, f_in);

   int4 n_out = (int4)(tess_num_points_for_factor(odd0, fx0),
                       tess_num_points_for_factor(odd1, fx1),
                       tess_num_points_for_factor(odd2, fx2),
                       0);
   int n_in = max(in_odd ? 4 : 3, tess_num_points_for_factor(in_odd, f_in));

   int point_off = 0;
   for (int e = 0; e < 3; e++) {
      int parity = e & 1;
      int end_pt = select_int4_comp(e, n_out) - 1;
      uint4 ec = select_ctx4(e, out_c0, out_c1, out_c2, out_c2);
      bool eodd = (odd_mask >> (uint)e) & 1u;
      for (int p = 0; p < end_pt; p++, point_off++) {
         int q = parity ? p : (end_pt - p);
         uint fxp_param = place_point_1d(eodd, ec, q);
         if (e == 0)
            emit_point(coord_base, (uint)point_off, patch, 0u, fxp_param);
         else
            emit_point(coord_base, (uint)point_off, patch, fxp_param,
                       (e == 2) ? (FXP_ONE - fxp_param) : 0u);
      }
   }

   int inside_base_pt = point_off;
   int gen_rings = n_in >> 1;
   for (int ring = 1; ring < gen_rings; ring++) {
      int start_pt = ring;
      int end_pt = n_in - 1 - start_pt;
      uint fxp_perp = place_point_1d(in_odd, in_ctx, start_pt);
      fxp_perp = (fxp_perp * FXP_TWO_THIRDS + FXP_ONE_HALF) >> FXP_FRACTION_BITS;
      uint half_perp = (fxp_perp + 1u) >> 1;
      for (int e = 0; e < 3; e++) {
         int parity = e & 1;
         for (int p = start_pt; p < end_pt; p++, point_off++) {
            int q = parity ? p : (end_pt - (p - start_pt));
            uint fxp_param = place_point_1d(in_odd, in_ctx, q);
            uint par_sub = fxp_param - half_perp;
            if (e == 0)
               emit_point(coord_base, (uint)point_off, patch, fxp_perp, par_sub);
            else if (e == 1)
               emit_point(coord_base, (uint)point_off, patch, par_sub, fxp_perp);
            else
               emit_point(coord_base, (uint)point_off, patch, par_sub, FXP_ONE - par_sub - fxp_perp);
         }
      }
   }

   if (!in_odd)
      emit_point(coord_base, (uint)point_off, patch, FXP_ONE_THIRD, FXP_ONE_THIRD);

   if (point_mode)
      return;

   int num_rings = (n_in + 1) >> 1;
   int inside_pt_base = inside_base_pt;
   int outside_pt_base = 0;
   uint idx_off = 0u;

   for (int ring = 1; ring < num_rings; ring++) {
      int num_in_edge = n_in - 2 * ring;
      int edge0_in_base = inside_pt_base;
      int edge0_out_base = outside_pt_base;

      for (int e = 0; e < 3; e++) {
         int ne = select_int4_comp(e, n_out);
         int num_tris = num_in_edge + ne - 2;
         int4 p0 = (int4)(0);
         int4 p1 = (int4)(0);
         int in_base;
         int out_base;

         if (e == 2) {
            int in_bad = num_in_edge - 1;
            int out_patch_base = in_bad + 1;
            p0 = (int4)(1, inside_pt_base, in_bad, edge0_in_base);
            p1 = (int4)(out_patch_base, outside_pt_base - out_patch_base,
                        out_patch_base + ne - 1, edge0_out_base);
            in_base = 0;
            out_base = out_patch_base;
         } else {
            in_base = inside_pt_base;
            out_base = outside_pt_base;
         }

         if (ring == 1) {
            uint4 ec = select_ctx4(e, out_c0, out_c1, out_c2, out_c2);
            bool eodd = (odd_mask >> (uint)e) & 1u;
            stitch_transition(ibo_base, vtx_base, swap_winding, p0, p1, idx_off,
                              in_base, ctx_num_half_points(in_ctx), in_odd,
                              out_base, ctx_num_half_points(ec), eodd);
         } else {
            stitch_regular(ibo_base, vtx_base, swap_winding, p0, p1, true, 0,
                           idx_off, num_in_edge, in_base, out_base);
         }

         idx_off += (uint)(num_tris * 3);
         outside_pt_base += ne - 1;
         inside_pt_base += num_in_edge - 1;
         n_out = set_int4_comp(e, n_out, num_in_edge);
      }
   }

   if (in_odd) {
      emit_tri(ibo_base, idx_off, vtx_base, swap_winding, (int4)(0), (int4)(0),
               outside_pt_base, outside_pt_base + 1, outside_pt_base + 2);
   }
}

KERNEL(64)
tess_quad_gen(void)
{
   LOAD_TESS_JOB();

   uint spacing = tess_flags & TESS_FLAG_SPACING_MASK;
   bool point_mode = (tess_flags & TESS_FLAG_POINT_MODE) != 0u;
   bool swap_winding = (tess_flags & TESS_FLAG_SWAP_WINDING) != 0u;

   float o0 = outer.x;
   float o1 = outer.y;
   float o2 = outer.z;
   float o3 = outer.w;
   float iu = inner.x;
   float iv = inner.y;
   if (!(o0 > 0.0f) || !(o1 > 0.0f) || !(o2 > 0.0f) || !(o3 > 0.0f))
      return;

   o0 = tess_clamp_factor(o0, spacing, false);
   o1 = tess_clamp_factor(o1, spacing, false);
   o2 = tess_clamp_factor(o2, spacing, false);
   o3 = tess_clamp_factor(o3, spacing, false);

   bool force_gt_one = (o0 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (o1 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (o2 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (o3 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (iu > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                       (iv > TESS_MIN_ODD_PLUS_HALF_EPSILON);
   iu = tess_clamp_factor(iu, spacing, force_gt_one);
   iv = tess_clamp_factor(iv, spacing, force_gt_one);

   bool odd0 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o0) : (spacing == TESS_SPACING_FRAC_ODD);
   bool odd1 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o1) : (spacing == TESS_SPACING_FRAC_ODD);
   bool odd2 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o2) : (spacing == TESS_SPACING_FRAC_ODD);
   bool odd3 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o3) : (spacing == TESS_SPACING_FRAC_ODD);
   bool in_odd0 = (spacing == TESS_SPACING_EQUAL) ? (tess_is_odd_float(iu) && (iu != 1.0f)) : (spacing == TESS_SPACING_FRAC_ODD);
   bool in_odd1 = (spacing == TESS_SPACING_EQUAL) ? (tess_is_odd_float(iv) && (iv != 1.0f)) : (spacing == TESS_SPACING_FRAC_ODD);
   uint odd_mask = (odd0 ? 1u : 0u) | (odd1 ? 2u : 0u) | (odd2 ? 4u : 0u) | (odd3 ? 8u : 0u);

   uint fx0 = tess_float_to_fxp(o0);
   uint fx1 = tess_float_to_fxp(o1);
   uint fx2 = tess_float_to_fxp(o2);
   uint fx3 = tess_float_to_fxp(o3);
   uint fiu = tess_float_to_fxp(iu);
   uint fiv = tess_float_to_fxp(iv);

   if (spacing != TESS_SPACING_FRAC_EVEN &&
       fiu == FXP_ONE && fiv == FXP_ONE &&
       fx0 == FXP_ONE && fx1 == FXP_ONE && fx2 == FXP_ONE && fx3 == FXP_ONE) {
      emit_point(coord_base, 0u, patch, 0u, 0u);
      emit_point(coord_base, 1u, patch, FXP_ONE, 0u);
      emit_point(coord_base, 2u, patch, FXP_ONE, FXP_ONE);
      emit_point(coord_base, 3u, patch, 0u, FXP_ONE);
      if (!point_mode) {
         emit_tri(ibo_base, 0u, vtx_base, swap_winding, (int4)(0), (int4)(0), 0, 1, 3);
         emit_tri(ibo_base, 3u, vtx_base, swap_winding, (int4)(0), (int4)(0), 1, 2, 3);
      }
      return;
   }

   uint4 out_c0 = make_tess_factor_ctx(odd0, fx0);
   uint4 out_c1 = make_tess_factor_ctx(odd1, fx1);
   uint4 out_c2 = make_tess_factor_ctx(odd2, fx2);
   uint4 out_c3 = make_tess_factor_ctx(odd3, fx3);
   uint4 in_c0 = make_tess_factor_ctx(in_odd0, fiu);
   uint4 in_c1 = make_tess_factor_ctx(in_odd1, fiv);

   int4 n_out = (int4)(tess_num_points_for_factor(odd0, fx0),
                       tess_num_points_for_factor(odd1, fx1),
                       tess_num_points_for_factor(odd2, fx2),
                       tess_num_points_for_factor(odd3, fx3));
   int n_in0 = max(in_odd0 ? 4 : 3, tess_num_points_for_factor(in_odd0, fiu));
   int n_in1 = max(in_odd1 ? 4 : 3, tess_num_points_for_factor(in_odd1, fiv));

   int point_off = 0;
   for (int e = 0; e < 4; e++) {
      int parity = e & 1;
      int end_pt = select_int4_comp(e, n_out) - 1;
      uint4 ec = select_ctx4(e, out_c0, out_c1, out_c2, out_c3);
      bool eodd = (odd_mask >> (uint)e) & 1u;
      for (int p = 0; p < end_pt; p++, point_off++) {
         int q = (e == 1 || e == 2) ? p : (end_pt - p);
         uint fxp_param = place_point_1d(eodd, ec, q);
         if (parity)
            emit_point(coord_base, (uint)point_off, patch, fxp_param, (e == 3) ? FXP_ONE : 0u);
         else
            emit_point(coord_base, (uint)point_off, patch, (e == 2) ? FXP_ONE : 0u, fxp_param);
      }
   }

   int inside_base_pt = point_off;
   int min_in = min(n_in0, n_in1);
   int gen_rings = min_in >> 1;
   for (int ring = 1; ring < gen_rings; ring++) {
      int start_pt = ring;
      int end0 = n_in0 - 1 - start_pt;
      int end1 = n_in1 - 1 - start_pt;
      for (int e = 0; e < 4; e++) {
         int p0_idx = e & 1;
         int p1_idx = (e + 1) & 1;
         int perp_pt = (e < 2) ? start_pt : (p0_idx ? end1 : end0);
         uint fxp_perp = place_point_1d(p0_idx ? in_odd1 : in_odd0, p0_idx ? in_c1 : in_c0, perp_pt);
         int end_p1 = p1_idx ? end1 : end0;
         uint4 c_p1 = p1_idx ? in_c1 : in_c0;
         bool o_p1 = p1_idx ? in_odd1 : in_odd0;
         for (int p = start_pt; p < end_p1; p++, point_off++) {
            int q = (e == 1 || e == 2) ? p : (end_p1 - (p - start_pt));
            uint fxp_param = place_point_1d(o_p1, c_p1, q);
            if (p1_idx)
               emit_point(coord_base, (uint)point_off, patch, fxp_perp, fxp_param);
            else
               emit_point(coord_base, (uint)point_off, patch, fxp_param, fxp_perp);
         }
      }
   }

   if (n_in0 > n_in1 && !in_odd1) {
      int start_pt = gen_rings;
      int end_pt = n_in0 - 1 - start_pt;
      for (int p = start_pt; p <= end_pt; p++, point_off++) {
         uint fxp_param = place_point_1d(in_odd0, in_c0, p);
         emit_point(coord_base, (uint)point_off, patch, fxp_param, FXP_ONE_HALF);
      }
   } else if (n_in1 >= n_in0 && !in_odd0) {
      int start_pt = gen_rings;
      int end_pt = n_in1 - 1 - start_pt;
      for (int p = end_pt; p >= start_pt; p--, point_off++) {
         uint fxp_param = place_point_1d(in_odd1, in_c1, p);
         emit_point(coord_base, (uint)point_off, patch, FXP_ONE_HALF, fxp_param);
      }
   }

   if (point_mode)
      return;

   int rows_u = (n_in0 + 1) >> 1;
   int rows_v = (n_in1 + 1) >> 1;
   int num_rings = min(rows_u, rows_v);
   int deg_ring0 = (!in_odd1) ? (rows_v - 1) : -1;
   int deg_ring1 = (!in_odd0) ? (rows_u - 1) : -1;

   int inside_pt_base = inside_base_pt;
   int outside_pt_base = 0;
   uint idx_off = 0u;

   for (int ring = 1; ring < num_rings; ring++) {
      int num_in0 = n_in0 - 2 * ring;
      int num_in1 = n_in1 - 2 * ring;
      int edge0_in_base = inside_pt_base;
      int edge0_out_base = outside_pt_base;

      for (int e = 0; e < 4; e++) {
         int parity = (e + 1) & 1;
         int num_in_p = parity ? num_in1 : num_in0;
         int deg_r = parity ? deg_ring1 : deg_ring0;
         int ne = select_int4_comp(e, n_out);
         int num_tris = num_in_p + ne - 2;
         int4 p0 = (int4)(0);
         int4 p1 = (int4)(0);
         int in_base;
         int out_base;

         if (e == 3) {
            if (ring == deg_r) {
               int inv_base = inside_pt_base + 1;
               p0 = (int4)(2, inv_base, outside_pt_base + ne - 1, edge0_out_base);
               p1 = (int4)((inv_base << 1) - 1, 0, 0, 0);
               in_base = inv_base;
               out_base = outside_pt_base;
            } else {
               int in_bad = num_in_p - 1;
               int out_patch_base = in_bad + 1;
               p0 = (int4)(1, inside_pt_base, in_bad, edge0_in_base);
               p1 = (int4)(out_patch_base, outside_pt_base - out_patch_base,
                           out_patch_base + ne - 1, edge0_out_base);
               in_base = 0;
               out_base = out_patch_base;
            }
         } else if (e == 2 && ring == deg_r) {
            int inv_base = inside_pt_base;
            p0 = (int4)(2, inv_base, -1, -1);
            p1 = (int4)(inv_base << 1, 0, 0, 0);
            in_base = inv_base;
            out_base = outside_pt_base;
         } else {
            in_base = inside_pt_base;
            out_base = outside_pt_base;
         }

         if (ring == 1) {
            uint4 ec = select_ctx4(e, out_c0, out_c1, out_c2, out_c3);
            bool eodd = (odd_mask >> (uint)e) & 1u;
            uint4 ic = parity ? in_c1 : in_c0;
            bool iodd = parity ? in_odd1 : in_odd0;
            stitch_transition(ibo_base, vtx_base, swap_winding, p0, p1, idx_off,
                              in_base, ctx_num_half_points(ic), iodd,
                              out_base, ctx_num_half_points(ec), eodd);
         } else {
            stitch_regular(ibo_base, vtx_base, swap_winding, p0, p1, true, 0,
                           idx_off, num_in_p, in_base, out_base);
         }

         idx_off += (uint)(num_tris * 3);
         outside_pt_base += ne - 1;
         if (e == 2 && ring == deg_r)
            inside_pt_base -= num_in_p - 1;
         else
            inside_pt_base += num_in_p - 1;
         n_out = set_int4_comp(e, n_out, num_in_p);
      }
   }

   if (n_in0 > n_in1 && in_odd1) {
      int strip_quads = (((n_in0 >> 1) - (n_in1 >> 1)) << 1) + (!in_odd0 ? 2 : 1);
      int inv_base = outside_pt_base + strip_quads + 2;
      int4 p0 = (int4)(2, inv_base, inv_base, outside_pt_base);
      int4 p1 = (int4)(inv_base + inv_base + strip_quads, 0, 0, 0);
      stitch_regular(ibo_base, vtx_base, swap_winding, p0, p1, false, 1,
                     idx_off, strip_quads + 1, inv_base, outside_pt_base + 1);
   } else if (n_in1 >= n_in0 && in_odd0) {
      int strip_quads = (((n_in1 >> 1) - (n_in0 >> 1)) << 1) + (!in_odd1 ? 2 : 1);
      int inv_base = outside_pt_base + strip_quads + 1;
      int4 p0 = (int4)(2, inv_base, -1, -1);
      int4 p1 = (int4)(inv_base + inv_base + strip_quads, 0, 0, 0);
      int diag_mode = (!in_odd1) ? 1 : 2;
      stitch_regular(ibo_base, vtx_base, swap_winding, p0, p1, false, diag_mode,
                     idx_off, strip_quads + 1, inv_base, outside_pt_base);
   }
}

KERNEL(64)
tess_iso_gen(void)
{
   LOAD_TESS_JOB();

   uint spacing = tess_flags & TESS_FLAG_SPACING_MASK;
   bool point_mode = (tess_flags & TESS_FLAG_POINT_MODE) != 0u;

   float density = outer.x;
   float detail = outer.y;
   if (!(density > 0.0f) || !(detail > 0.0f))
      return;

   density = tess_clamp_factor(density, TESS_SPACING_EQUAL, false);
   detail = tess_clamp_factor(detail, spacing, false);

   bool detail_odd = (spacing == TESS_SPACING_EQUAL)
                        ? tess_is_odd_float(detail)
                        : (spacing == TESS_SPACING_FRAC_ODD);
   bool density_odd = tess_is_odd_float(density);

   uint fx_detail = tess_float_to_fxp(detail);
   uint fx_density = tess_float_to_fxp(density);

   uint4 detail_ctx = make_tess_factor_ctx(detail_odd, fx_detail);
   uint4 density_ctx = make_tess_factor_ctx(density_odd, fx_density);

   int num_pts_per_line = tess_num_points_for_factor(detail_odd, fx_detail);
   int num_lines = tess_num_points_for_factor(density_odd, fx_density) - 1;

   uint point_off = 0u;
   uint idx_off = 0u;
   for (int line = 0; line < num_lines; line++) {
      uint fxp_v = place_point_1d(density_odd, density_ctx, line);
      for (int pt = 0; pt < num_pts_per_line; pt++) {
         uint fxp_u = place_point_1d(detail_odd, detail_ctx, pt);
         emit_point(coord_base, point_off, patch, fxp_u, fxp_v);
         if (!point_mode && pt > 0) {
            emit_idx(ibo_base, idx_off++, vtx_base, (int)point_off - 1);
            emit_idx(ibo_base, idx_off++, vtx_base, (int)point_off);
         }
         point_off++;
      }
   }
}
