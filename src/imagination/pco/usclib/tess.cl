/*
 * Copyright © 2026 Omamobile Contributors
 * Copyright (c) Microsoft Corporation
 *
 * SPDX-License-Identifier: MIT
 *
 * Clean-room fixed-function Vulkan tessellator count calculation for Pass 1
 * (VS + TCS) compute-lowered tessellation.
 */

#include "libcl.h"

#define TESS_DOMAIN_TRIANGLES 0u
#define TESS_DOMAIN_QUADS     1u
#define TESS_DOMAIN_ISOLINES  2u

#define TESS_SPACING_EQUAL     0u
#define TESS_SPACING_FRAC_ODD  1u
#define TESS_SPACING_FRAC_EVEN 2u

#define FXP_FRACTION_BITS 16u
#define FXP_FRACTION_MASK 0x0000ffffu
#define FXP_INTEGER_MASK  0x7fff0000u
#define FXP_ONE           (1u << FXP_FRACTION_BITS)

#define TESS_EPSILON                   0.0000152587890625f
#define TESS_MIN_ODD_PLUS_HALF_EPSILON (1.0f + TESS_EPSILON * 0.5f)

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

static inline int
tess_num_points_for_factor(bool odd, uint fxp_factor)
{
   uint f = fxp_factor + (odd ? (FXP_ONE + 1u) : 1u);
   int r = (int)(tess_fxp_ceil(f >> 1) >> (FXP_FRACTION_BITS - 1u));
   return odd ? r : (r + 1);
}

uint2
usclib_tess_count(float4 outer,
                  float2 inner,
                  uint domain,
                  uint spacing,
                  uint point_mode)
{
   bool pm = point_mode != 0u;

   if (domain == TESS_DOMAIN_TRIANGLES) {
      float o0 = outer.x;
      float o1 = outer.y;
      float o2 = outer.z;
      float in_f = inner.x;

      if (!(o0 > 0.0f) || !(o1 > 0.0f) || !(o2 > 0.0f))
         return (uint2)(0u, 0u);

      o0 = tess_clamp_factor(o0, spacing, false);
      o1 = tess_clamp_factor(o1, spacing, false);
      o2 = tess_clamp_factor(o2, spacing, false);

      bool force_gt_one = (o0 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                          (o1 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                          (o2 > TESS_MIN_ODD_PLUS_HALF_EPSILON) ||
                          (in_f > TESS_MIN_ODD_PLUS_HALF_EPSILON);
      in_f = tess_clamp_factor(in_f, spacing, force_gt_one);

      bool odd0 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o0)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool odd1 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o1)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool odd2 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o2)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool in_odd = (spacing == TESS_SPACING_EQUAL)
                       ? (tess_is_odd_float(in_f) && (in_f != 1.0f))
                       : (spacing == TESS_SPACING_FRAC_ODD);

      uint f0 = tess_float_to_fxp(o0);
      uint f1 = tess_float_to_fxp(o1);
      uint f2 = tess_float_to_fxp(o2);
      uint fin = tess_float_to_fxp(in_f);

      if (spacing != TESS_SPACING_FRAC_EVEN &&
          fin == FXP_ONE && f0 == FXP_ONE && f1 == FXP_ONE && f2 == FXP_ONE)
         return (uint2)(3u, pm ? 0u : 3u);

      int n0 = tess_num_points_for_factor(odd0, f0);
      int n1 = tess_num_points_for_factor(odd1, f1);
      int n2 = tess_num_points_for_factor(odd2, f2);
      int nin = max(in_odd ? 4 : 3, tess_num_points_for_factor(in_odd, fin));

      int interior_rings = (nin >> 1) - 1;
      int even = in_odd ? 0 : 1;
      int num_pts = n0 + n1 + n2 - 3 + 3 * (interior_rings * (interior_rings + even)) + even;

      int num_rings_tri = (nin + 1) >> 1;
      int outer_sum = n0 + n1 + n2;
      int rings18 = num_rings_tri * 18;
      int num_idx = pm ? 0
                       : (((rings18 - 27) * nin) + (3 * outer_sum) -
                          (rings18 * (num_rings_tri - 1)) + (in_odd ? 3 : 0));
      return (uint2)((uint)num_pts, (uint)num_idx);
   }

   if (domain == TESS_DOMAIN_QUADS) {
      float o0 = outer.x;
      float o1 = outer.y;
      float o2 = outer.z;
      float o3 = outer.w;
      float iu = inner.x;
      float iv = inner.y;

      if (!(o0 > 0.0f) || !(o1 > 0.0f) || !(o2 > 0.0f) || !(o3 > 0.0f))
         return (uint2)(0u, 0u);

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

      bool odd0 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o0)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool odd1 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o1)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool odd2 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o2)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool odd3 = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(o3)
                                                  : (spacing == TESS_SPACING_FRAC_ODD);
      bool in_odd_u = (spacing == TESS_SPACING_EQUAL)
                         ? (tess_is_odd_float(iu) && (iu != 1.0f))
                         : (spacing == TESS_SPACING_FRAC_ODD);
      bool in_odd_v = (spacing == TESS_SPACING_EQUAL)
                         ? (tess_is_odd_float(iv) && (iv != 1.0f))
                         : (spacing == TESS_SPACING_FRAC_ODD);

      uint f0 = tess_float_to_fxp(o0);
      uint f1 = tess_float_to_fxp(o1);
      uint f2 = tess_float_to_fxp(o2);
      uint f3 = tess_float_to_fxp(o3);
      uint fiu = tess_float_to_fxp(iu);
      uint fiv = tess_float_to_fxp(iv);

      if (spacing != TESS_SPACING_FRAC_EVEN &&
          fiu == FXP_ONE && fiv == FXP_ONE &&
          f0 == FXP_ONE && f1 == FXP_ONE && f2 == FXP_ONE && f3 == FXP_ONE)
         return (uint2)(4u, pm ? 0u : 6u);

      int n0 = tess_num_points_for_factor(odd0, f0);
      int n1 = tess_num_points_for_factor(odd1, f1);
      int n2 = tess_num_points_for_factor(odd2, f2);
      int n3 = tess_num_points_for_factor(odd3, f3);
      int niu = max(in_odd_u ? 4 : 3, tess_num_points_for_factor(in_odd_u, fiu));
      int niv = max(in_odd_v ? 4 : 3, tess_num_points_for_factor(in_odd_v, fiv));

      int num_pts = n0 + n1 + n2 + n3 - 4 + (niu - 2) * (niv - 2);
      int num_idx = 0;
      if (!pm) {
         int rows_u = (niu + 1) >> 1;
         int rows_v = (niv + 1) >> 1;
         int num_rings = min(rows_u, rows_v);
         int outer_pts = n0 + n1 + n2 + n3;
         int inner_pts = niu + niv;
         num_idx = (outer_pts * 3) + (12 * num_rings * inner_pts) -
                   (inner_pts * 18) - (24 * num_rings * (num_rings - 1));
         bool u_major = niu > niv;
         int maj_n = u_major ? niu : niv;
         int min_n = u_major ? niv : niu;
         bool maj_odd = u_major ? in_odd_u : in_odd_v;
         bool min_odd = u_major ? in_odd_v : in_odd_u;
         if (min_odd) {
            num_idx += 12 * ((maj_n >> 1) - (min_n >> 1));
            num_idx += maj_odd ? 6 : 12;
         }
      }
      return (uint2)((uint)num_pts, (uint)num_idx);
   }

   /* TESS_DOMAIN_ISOLINES */
   float density = outer.x;
   float detail = outer.y;
   if (!(density > 0.0f) || !(detail > 0.0f))
      return (uint2)(0u, 0u);

   density = tess_clamp_factor(density, TESS_SPACING_EQUAL, false);
   detail = tess_clamp_factor(detail, spacing, false);

   bool detail_odd = (spacing == TESS_SPACING_EQUAL) ? tess_is_odd_float(detail)
                                                     : (spacing == TESS_SPACING_FRAC_ODD);
   int num_pts_per_line =
      tess_num_points_for_factor(detail_odd, tess_float_to_fxp(detail));
   int num_lines =
      tess_num_points_for_factor(tess_is_odd_float(density), tess_float_to_fxp(density)) - 1;
   int num_pts = num_pts_per_line * num_lines;
   int num_idx = pm ? 0 : (num_lines * (num_pts_per_line - 1) * 2);
   return (uint2)((uint)num_pts, (uint)num_idx);
}
