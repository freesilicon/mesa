/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 *
 * Compute-lowered Vulkan Tessellation (TCS / TES -> CDM prepass -> indirect draw)
 * for PowerVR Volcanic.
 */

#include "pvr_device.h"
#include "pvr_physical_device.h"
#include "pvr_volcanic_private.h"
#include "pco/pco.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "pvr_volcanic_tess_gen_spv.h"
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/rounding.h"
#include "util/set.h"
#include "vk_format.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

static_assert(offsetof(struct pvr_volcanic_tess_params, draw_cmd_va) == 0U,
              "TESS_PARAM_DRAW_CMD_LO mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_params, patch_desc_va) == 8U,
              "TESS_PARAM_PATCH_DESC_LO mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_params, tess_coord_va) == 16U,
              "TESS_PARAM_COORD_LO mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_params, tess_ibo_va) == 24U,
              "TESS_PARAM_IBO_LO mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_params, tess_flags) == 32U,
              "TESS_PARAM_FLAGS mismatch");
static_assert(sizeof(struct pvr_volcanic_tess_patch_desc) == 48U,
              "TESS_PATCH_DESC_STRIDE mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_patch_desc, vtx_base) == 0U &&
                 offsetof(struct pvr_volcanic_tess_patch_desc, idx_base) == 4U &&
                 offsetof(struct pvr_volcanic_tess_patch_desc, vtx_count) == 8U &&
                 offsetof(struct pvr_volcanic_tess_patch_desc, idx_count) == 12U,
              "pvr_volcanic_tess_patch_desc prefix layout mismatch");
static_assert(offsetof(struct pvr_volcanic_tess_draw_cmd, vtx_count) == 0U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, idx_count) == 4U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, overflow) == 8U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, cpu_chunk_mode) == 12U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, hw_draw) == 24U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, hw_draw.ni.vertex_count) == 24U &&
                 offsetof(struct pvr_volcanic_tess_draw_cmd, hw_draw.idx.index_count) == 40U &&
                 sizeof(struct pvr_volcanic_tess_draw_cmd) == 64U,
              "pvr_volcanic_tess_draw_cmd header layout mismatch");

#define PVR_TESS_MAX_SHARED_BYTES 12288U

static void
pvr_tess_lower_compact_indirects(nir_shader *nir)
{
   struct set *compact_vars = _mesa_pointer_set_create(NULL);
   nir_foreach_variable_with_modes (var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (var->data.compact)
         _mesa_set_add(compact_vars, var);
   }
   if (compact_vars->entries > 0U)
      NIR_PASS(_, nir, nir_lower_indirect_var_derefs_to_if_else_trees, compact_vars);
   _mesa_set_destroy(compact_vars, NULL);
}

static void
pvr_tess_preprocess_stage_io(nir_shader *nir, bool lower_out_to_temps)
{
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_system_values);
   if (lower_out_to_temps) {
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir), nir_var_shader_out);
   }
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_lower_clip_cull_distance_to_vec4s);
   pvr_tess_lower_compact_indirects(nir);
   NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in | nir_var_shader_out,
            NULL, NULL);
   NIR_PASS(_, nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            pvr_gs_type_size_vec4,
            nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, nir, nir_opt_dce);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* Recognize unconditional stores and the common invocation-zero idiom.
 * Do not infer a grid from constants written only on a data-dependent path:
 * that would turn culled patches into live geometry.
 */
static uint32_t pvr_tess_grid_level(nir_shader *tcs)
{
   uint32_t mask = 0, level = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(tcs);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         unsigned loc = nir_intrinsic_io_semantics(intr).location;
         if (loc != VARYING_SLOT_TESS_LEVEL_OUTER && loc != VARYING_SLOT_TESS_LEVEL_INNER)
            continue;
         nir_src *offset = nir_get_io_offset_src(intr);
         if (!nir_src_is_const(*offset) || nir_src_as_uint(*offset))
            return 0;

         nir_cf_node *parent = block->cf_node.parent;
         if (parent->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(parent);
            nir_alu_instr *cond = nir_src_as_alu(nif->condition);
            if (block != nir_if_first_then_block(nif) || !cond || cond->op != nir_op_ieq)
               return 0;
            nir_src a = cond->src[0].src, b = cond->src[1].src;
            if (nir_src_is_const(a))
               SWAP(a, b);
            nir_intrinsic_instr *id = nir_src_as_intrinsic(a);
            if (!id || id->intrinsic != nir_intrinsic_load_invocation_id ||
                !nir_src_is_const(b) || nir_src_as_uint(b) != 0)
               return 0;
            parent = parent->parent;
         }
         if (parent->type != nir_cf_node_function)
            return 0;

         u_foreach_bit (c, nir_intrinsic_write_mask(intr)) {
            nir_scalar value = nir_scalar_resolved(intr->src[0].ssa, c);
            if (!nir_scalar_is_const(value))
               return 0;
            float f = nir_scalar_as_float(value);
            if (!(f >= 2.0f && f <= 64.0f) || (uint32_t)f != f ||
                !util_is_power_of_two_nonzero((uint32_t)f) || (level && level != f))
               return 0;
            level = (uint32_t)f;
            unsigned comp = nir_intrinsic_component(intr) + c;
            if (comp >= (loc == VARYING_SLOT_TESS_LEVEL_OUTER ? 4 : 2))
               return 0;
            mask |= BITFIELD_BIT(comp + (loc == VARYING_SLOT_TESS_LEVEL_INNER ? 4 : 0));
         }
      }
   }
   return mask == 0x3f ? level : 0;
}

/* Sound conservative interval [lo, hi] with !isnan(lo) && !isnan(hi) && lo <= hi.
 * Intermediate endpoints may be -INFINITY / +INFINITY for half-bounded values
 * (e.g. fmax(unknown, 0.0) -> [0.0, +inf], fmin(unknown, 8.0) -> [-inf, 8.0]);
 * the top-level bound only accepts strictly finite intervals.
 * A `true` return guarantees the scalar cannot evaluate to NaN.
 */
struct pvr_tess_interval {
   double lo;
   double hi;
};

static bool
pvr_tess_f16_exact(double v)
{
   if (!isfinite(v) || fabs(v) > 65504.0)
      return false;
   const float f = (float)v;
   if ((double)f != v)
      return false;
   const uint16_t h = _mesa_float_to_half(f);
   return (double)_mesa_half_to_float(h) == v;
}

static double
pvr_tess_round_down_f(double v, unsigned bit_size)
{
   if (v == -INFINITY)
      return -INFINITY;
   if (!isfinite(v))
      return NAN;
   if (bit_size == 16U) {
      if (fabs(v) > 65504.0)
         return NAN;
      /* Enclose FTZ and all IEEE-754 rounding modes for FP16 subnormals. */
      if (v > 0.0 && v < 6.103515625e-5)
         return 0.0;
      if (v < 0.0 && v > -6.103515625e-5)
         return -6.103515625e-5;
      if (pvr_tess_f16_exact(v))
         return v;
      int exp = 0;
      frexp(fabs(v), &exp);
      const double r = nextafter(v - ldexp(1.0, exp - 11), -INFINITY);
      return (r < -65504.0) ? NAN : r;
   }
   /* FP32: enclose FTZ for positive subnormals and subnormal rounding. */
   if (v > 0.0 && v < (double)FLT_MIN)
      return 0.0;
   if (v < 0.0 && v > -(double)FLT_MIN)
      return -(double)FLT_MIN;
   float f = (float)v;
   if (!isfinite(f))
      return NAN;
   if ((double)f > v)
      f = nextafterf(f, -INFINITY);
   return isfinite(f) ? (double)f : NAN;
}

static double
pvr_tess_round_up_f(double v, unsigned bit_size)
{
   if (v == +INFINITY)
      return +INFINITY;
   if (!isfinite(v))
      return NAN;
   if (bit_size == 16U) {
      if (fabs(v) > 65504.0)
         return NAN;
      /* Enclose FTZ and all IEEE-754 rounding modes for FP16 subnormals. */
      if (v < 0.0 && v > -6.103515625e-5)
         return 0.0;
      if (v > 0.0 && v < 6.103515625e-5)
         return 6.103515625e-5;
      if (pvr_tess_f16_exact(v))
         return v;
      int exp = 0;
      frexp(fabs(v), &exp);
      const double r = nextafter(v + ldexp(1.0, exp - 11), +INFINITY);
      return (r > 65504.0) ? NAN : r;
   }
   /* FP32: enclose FTZ for negative subnormals and subnormal rounding. */
   if (v < 0.0 && v > -(double)FLT_MIN)
      return 0.0;
   if (v > 0.0 && v < (double)FLT_MIN)
      return (double)FLT_MIN;
   float f = (float)v;
   if (!isfinite(f))
      return NAN;
   if ((double)f < v)
      f = nextafterf(f, +INFINITY);
   return isfinite(f) ? (double)f : NAN;
}

static bool
pvr_tess_iv_finalize(double lo, double hi, unsigned bit_size,
                     struct pvr_tess_interval *out)
{
   lo = pvr_tess_round_down_f(lo, bit_size);
   hi = pvr_tess_round_up_f(hi, bit_size);
   if (isnan(lo) || isnan(hi) || lo > hi)
      return false;
   if (!isfinite(lo) && !isfinite(hi))
      return false;
   out->lo = lo;
   out->hi = hi;
   return true;
}

static bool
pvr_tess_iv_exact_add(double a, double b, double *lo_out, double *hi_out)
{
   if (fabs(a) > DBL_MAX * 0.25 || fabs(b) > DBL_MAX * 0.25)
      return false;
   const double s = a + b;
   if (!isfinite(s))
      return false;
   const double v = s - a;
   const double e = (a - (s - v)) + (b - v);
   if (!isfinite(v) || !isfinite(e))
      return false;
   if (e < 0.0) {
      *lo_out = nextafter(s, -INFINITY);
      *hi_out = s;
   } else if (e > 0.0) {
      *lo_out = s;
      *hi_out = nextafter(s, +INFINITY);
   } else {
      *lo_out = s;
      *hi_out = s;
   }
   return isfinite(*lo_out) && isfinite(*hi_out);
}

static bool
pvr_tess_iv_exact_mul(double a, double b, double *lo_out, double *hi_out)
{
   const double p = a * b;
   if (!isfinite(p))
      return false;
   const double e = fma(a, b, -p);
   if (!isfinite(e))
      return false;
   if (p == 0.0 && a != 0.0 && b != 0.0) {
      const bool pos = (a > 0.0) == (b > 0.0);
      *lo_out = pos ? 0.0 : -DBL_TRUE_MIN;
      *hi_out = pos ? DBL_TRUE_MIN : 0.0;
      return true;
   }
   if (e < 0.0) {
      *lo_out = nextafter(p, -INFINITY);
      *hi_out = p;
   } else if (e > 0.0) {
      *lo_out = p;
      *hi_out = nextafter(p, +INFINITY);
   } else {
      *lo_out = p;
      *hi_out = p;
   }
   return isfinite(*lo_out) && isfinite(*hi_out);
}

static bool
pvr_tess_iv_fma_point(double a, double b, double c, unsigned bit_size,
                      double *lo_out, double *hi_out)
{
   const double fused = fma(a, b, c);
   if (!isfinite(fused))
      return false;
   double plo = 0.0, phi = 0.0;
   if (!pvr_tess_iv_exact_mul(a, b, &plo, &phi))
      return false;
   /* Enclose both fused fma(a, b, c) and unfused fl(fl(a * b) + c). */
   const double r_plo = pvr_tess_round_down_f(plo, bit_size);
   const double r_phi = pvr_tess_round_up_f(phi, bit_size);
   if (isnan(r_plo) || isnan(r_phi))
      return false;
   double alo = 0.0, ahi = 0.0, blo = 0.0, bhi = 0.0;
   if (!pvr_tess_iv_exact_add(MIN2(plo, r_plo), c, &alo, &ahi) ||
       !pvr_tess_iv_exact_add(MAX2(phi, r_phi), c, &blo, &bhi))
      return false;
   double lo = MIN2(alo, blo);
   double hi = MAX2(ahi, bhi);
   if (fused < lo)
      lo = fused;
   if (fused > hi)
      hi = fused;
   *lo_out = lo;
   *hi_out = hi;
   return isfinite(lo) && isfinite(hi);
}

static bool
pvr_tess_iv_add(struct pvr_tess_interval a, struct pvr_tess_interval b,
                unsigned bit_size, struct pvr_tess_interval *out)
{
   if ((a.lo == -INFINITY && b.hi == +INFINITY) ||
       (a.hi == +INFINITY && b.lo == -INFINITY))
      return false;

   double lo = -INFINITY, hi = +INFINITY;
   if (a.lo != -INFINITY && b.lo != -INFINITY) {
      double dummy = 0.0;
      if (!pvr_tess_iv_exact_add(a.lo, b.lo, &lo, &dummy))
         return false;
   }
   if (a.hi != +INFINITY && b.hi != +INFINITY) {
      double dummy = 0.0;
      if (!pvr_tess_iv_exact_add(a.hi, b.hi, &dummy, &hi))
         return false;
   }
   return pvr_tess_iv_finalize(lo, hi, bit_size, out);
}

static bool
pvr_tess_iv_mul(struct pvr_tess_interval a, struct pvr_tess_interval b,
                unsigned bit_size, struct pvr_tess_interval *out)
{
   const bool a_inf = !isfinite(a.lo) || !isfinite(a.hi);
   const bool b_inf = !isfinite(b.lo) || !isfinite(b.hi);
   /* Reject 0 * +/-Inf (NaN). */
   if ((a_inf && b.lo <= 0.0 && b.hi >= 0.0) ||
       (b_inf && a.lo <= 0.0 && a.hi >= 0.0))
      return false;

   const double as[2] = { a.lo, a.hi };
   const double bs[2] = { b.lo, b.hi };
   double lo = +INFINITY, hi = -INFINITY;
   for (unsigned i = 0U; i < 2U; i++) {
      for (unsigned j = 0U; j < 2U; j++) {
         double plo = 0.0, phi = 0.0;
         if (!isfinite(as[i]) || !isfinite(bs[j])) {
            const bool neg = (as[i] < 0.0) != (bs[j] < 0.0);
            plo = phi = neg ? -INFINITY : +INFINITY;
         } else if (!pvr_tess_iv_exact_mul(as[i], bs[j], &plo, &phi)) {
            return false;
         }
         lo = MIN2(lo, plo);
         hi = MAX2(hi, phi);
      }
   }
   return pvr_tess_iv_finalize(lo, hi, bit_size, out);
}

static bool
pvr_tess_iv_fma(struct pvr_tess_interval a, struct pvr_tess_interval b,
                struct pvr_tess_interval c, unsigned bit_size,
                struct pvr_tess_interval *out)
{
   if (!isfinite(a.lo) || !isfinite(a.hi) ||
       !isfinite(b.lo) || !isfinite(b.hi) ||
       !isfinite(c.lo) || !isfinite(c.hi)) {
      struct pvr_tess_interval ab;
      return pvr_tess_iv_mul(a, b, bit_size, &ab) &&
             pvr_tess_iv_add(ab, c, bit_size, out);
   }

   const double as[2] = { a.lo, a.hi };
   const double bs[2] = { b.lo, b.hi };
   const double cs[2] = { c.lo, c.hi };
   double lo = +INFINITY, hi = -INFINITY;
   for (unsigned i = 0U; i < 2U; i++) {
      for (unsigned j = 0U; j < 2U; j++) {
         for (unsigned k = 0U; k < 2U; k++) {
            double plo = 0.0, phi = 0.0;
            if (!pvr_tess_iv_fma_point(as[i], bs[j], cs[k], bit_size,
                                       &plo, &phi))
               return false;
            lo = MIN2(lo, plo);
            hi = MAX2(hi, phi);
         }
      }
   }
   return pvr_tess_iv_finalize(lo, hi, bit_size, out);
}

static bool
pvr_tess_iv_flrp(struct pvr_tess_interval a, struct pvr_tess_interval b,
                 struct pvr_tess_interval t, unsigned bit_size,
                 struct pvr_tess_interval *out)
{
   if (!isfinite(a.lo) || !isfinite(a.hi) ||
       !isfinite(b.lo) || !isfinite(b.hi) ||
       !isfinite(t.lo) || !isfinite(t.hi))
      return false;

   /* Evaluate a + t * (b - a) over the 8 vertices of the multilinear box,
    * enclosing both exact flrp and rounded fma/add+mul decompositions.
    */
   const double as[2] = { a.lo, a.hi };
   const double bs[2] = { b.lo, b.hi };
   const double ts[2] = { t.lo, t.hi };
   double lo = +INFINITY, hi = -INFINITY;
   for (unsigned i = 0U; i < 2U; i++) {
      for (unsigned j = 0U; j < 2U; j++) {
         double dlo = 0.0, dhi = 0.0;
         if (!pvr_tess_iv_exact_add(bs[j], -as[i], &dlo, &dhi))
            return false;
         dlo = pvr_tess_round_down_f(dlo, bit_size);
         dhi = pvr_tess_round_up_f(dhi, bit_size);
         if (!isfinite(dlo) || !isfinite(dhi))
            return false;
         for (unsigned k = 0U; k < 2U; k++) {
            double p0l = 0.0, p0h = 0.0, p1l = 0.0, p1h = 0.0;
            if (!pvr_tess_iv_fma_point(ts[k], dlo, as[i], bit_size, &p0l, &p0h) ||
                !pvr_tess_iv_fma_point(ts[k], dhi, as[i], bit_size, &p1l, &p1h))
               return false;
            lo = MIN2(lo, MIN2(p0l, p1l));
            hi = MAX2(hi, MAX2(p0h, p1h));
         }
      }
   }
   return pvr_tess_iv_finalize(lo, hi, bit_size, out);
}

static double
pvr_tess_step_f(double v, unsigned bit_size, int dir, unsigned ulps)
{
   if (!isfinite(v) || ulps == 0U)
      return v;
   const double target = dir > 0 ? +INFINITY : -INFINITY;
   if (bit_size == 16U) {
      for (unsigned i = 0U; i < ulps; i++) {
         const uint16_t h = _mesa_float_to_half((float)v);
         const double hv = (double)_mesa_half_to_float(h);
         if ((dir > 0 && hv > v) || (dir < 0 && hv < v)) {
            v = hv;
            continue;
         }
         if (v == 0.0) {
            v = dir > 0 ? 6.103515625e-5 : -6.103515625e-5;
            continue;
         }
         int exp = 0;
         frexp(fabs(v), &exp);
         double step = ldexp(1.0, MAX2(exp - 11, -14));
         v = nextafter(v + dir * step, target);
         if (fabs(v) > 65504.0)
            return NAN;
      }
      return v;
   }
   float f = (float)v;
   if (!isfinite(f))
      return NAN;
   if (dir > 0 && (double)f < v)
      f = nextafterf(f, +INFINITY);
   else if (dir < 0 && (double)f > v)
      f = nextafterf(f, -INFINITY);
   for (unsigned i = 0U; i < ulps && isfinite(f); i++)
      f = nextafterf(f, (float)target);
   return isfinite(f) ? (double)f : NAN;
}

static bool
pvr_tess_iv_finalize_approx(double lo, double hi, unsigned bit_size,
                            unsigned ulps, struct pvr_tess_interval *out)
{
   if (!isfinite(lo) || !isfinite(hi) || lo > hi)
      return false;
   lo = pvr_tess_round_down_f(lo, bit_size);
   hi = pvr_tess_round_up_f(hi, bit_size);
   if (!isfinite(lo) || !isfinite(hi))
      return false;
   lo = pvr_tess_step_f(lo, bit_size, -1, ulps);
   hi = pvr_tess_step_f(hi, bit_size, +1, ulps);
   if (!isfinite(lo) || !isfinite(hi) || lo > hi)
      return false;
   out->lo = lo;
   out->hi = hi;
   return true;
}

struct pvr_tess_cond_bound {
   nir_scalar target;
   bool has_lo;
   double lo;
   bool has_hi;
   double hi;
   bool requires_non_nan;
};

struct pvr_tess_iv_ctx {
   struct pvr_tess_cond_bound bounds[8];
   unsigned num_bounds;
};

static bool
pvr_tess_iv_ctx_push_cmp_into(struct pvr_tess_iv_ctx *dst,
                              nir_scalar cond,
                              bool is_true,
                              unsigned depth)
{
   if (depth > 8U)
      return false;
   cond = nir_scalar_chase_movs(cond);
   while (nir_scalar_is_alu(cond) && nir_scalar_alu_op(cond) == nir_op_inot) {
      is_true = !is_true;
      cond = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   }
   if (!nir_scalar_is_alu(cond))
      return false;
   const nir_op op = nir_scalar_alu_op(cond);
   if ((op == nir_op_iand && is_true) || (op == nir_op_ior && !is_true)) {
      const bool ok0 = pvr_tess_iv_ctx_push_cmp_into(
         dst, nir_scalar_chase_alu_src(cond, 0), is_true, depth + 1U);
      const bool ok1 = pvr_tess_iv_ctx_push_cmp_into(
         dst, nir_scalar_chase_alu_src(cond, 1), is_true, depth + 1U);
      return ok0 || ok1;
   }
   if (dst->num_bounds >= ARRAY_SIZE(dst->bounds))
      return false;
   if (op != nir_op_flt && op != nir_op_fge &&
       !(op == nir_op_feq && is_true) && !(op == nir_op_fneu && !is_true))
      return false;

   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(cond, 1));
   const bool a_const = nir_scalar_is_const(a);
   const bool b_const = nir_scalar_is_const(b);
   if (a_const == b_const)
      return false;

   double k = a_const ? nir_scalar_as_float(a) : nir_scalar_as_float(b);
   if (!isfinite(k))
      return false;
   nir_scalar target = a_const ? b : a;
   if (op == nir_op_feq || op == nir_op_fneu) {
      dst->bounds[dst->num_bounds++] = (struct pvr_tess_cond_bound){
         .target = target,
         .has_lo = true,
         .lo = k,
         .has_hi = true,
         .hi = k,
         .requires_non_nan = !is_true,
      };
      return true;
   }
   /* Normalize to relation on `target` relative to `k`:
    * true branch of flt(a, b) / fge(a, b) guarantees both operands non-NaN.
    * false branch may include NaN, so requires_non_nan = !is_true.
    */
   bool is_upper;
   if (!a_const) {
      /* target < k  (flt) or target >= k (fge) */
      is_upper = (op == nir_op_flt) ? is_true : !is_true;
   } else {
      /* k < target  (flt) or k >= target (fge) */
      is_upper = (op == nir_op_flt) ? !is_true : is_true;
   }

   struct pvr_tess_cond_bound cb = {
      .target = target,
      .has_lo = !is_upper,
      .lo = !is_upper ? k : -INFINITY,
      .has_hi = is_upper,
      .hi = is_upper ? k : +INFINITY,
      .requires_non_nan = !is_true,
   };
   dst->bounds[dst->num_bounds++] = cb;
   return true;
}

static bool
pvr_tess_iv_ctx_push_cmp(struct pvr_tess_iv_ctx *dst,
                         const struct pvr_tess_iv_ctx *src,
                         nir_scalar cond,
                         bool is_true)
{
   *dst = *src;
   return pvr_tess_iv_ctx_push_cmp_into(dst, cond, is_true, 0U);
}

static bool
pvr_tess_derefs_equal(const nir_deref_instr *a, const nir_deref_instr *b)
{
   while (a && b) {
      if (a->deref_type != b->deref_type)
         return false;
      switch (a->deref_type) {
      case nir_deref_type_var:
         return a->var == b->var;
      case nir_deref_type_struct:
         if (a->strct.index != b->strct.index)
            return false;
         break;
      case nir_deref_type_array:
         if (!nir_src_is_const(a->arr.index) ||
             !nir_src_is_const(b->arr.index) ||
             nir_src_as_uint(a->arr.index) != nir_src_as_uint(b->arr.index))
            return false;
         break;
      default:
         return false;
      }
      a = nir_deref_instr_parent(a);
      b = nir_deref_instr_parent(b);
   }
   return false;
}

static bool
pvr_tess_scalar_same_value(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_equal(a, b))
      return true;
   if (!a.def || !b.def || a.comp != b.comp ||
       a.def->bit_size != b.def->bit_size)
      return false;
   const nir_instr *ia = nir_def_instr(a.def);
   const nir_instr *ib = nir_def_instr(b.def);
   if (ia->type != nir_instr_type_intrinsic ||
       ib->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *ina = nir_instr_as_intrinsic(ia);
   const nir_intrinsic_instr *inb = nir_instr_as_intrinsic(ib);
   if (ina->intrinsic != inb->intrinsic)
      return false;
   if (ina->intrinsic == nir_intrinsic_load_push_constant) {
      return nir_intrinsic_base(ina) == nir_intrinsic_base(inb) &&
             nir_src_is_const(ina->src[0]) && nir_src_is_const(inb->src[0]) &&
             nir_src_as_uint(ina->src[0]) == nir_src_as_uint(inb->src[0]);
   }
   if (ina->intrinsic == nir_intrinsic_load_deref) {
      const nir_deref_instr *da = nir_src_as_deref(ina->src[0]);
      const nir_deref_instr *db = nir_src_as_deref(inb->src[0]);
      return da && db &&
             nir_deref_mode_is(da, nir_var_mem_push_const) &&
             nir_deref_mode_is(db, nir_var_mem_push_const) &&
             pvr_tess_derefs_equal(da, db);
   }
   return false;
}

static bool
pvr_tess_iv_apply_bounds(nir_scalar s,
                         const struct pvr_tess_iv_ctx *ctx,
                         bool have_base,
                         struct pvr_tess_interval *iv)
{
   bool ok = have_base;
   double lo = have_base ? iv->lo : -INFINITY;
   double hi = have_base ? iv->hi : +INFINITY;
   for (unsigned i = 0U; i < ctx->num_bounds; i++) {
      const struct pvr_tess_cond_bound *b = &ctx->bounds[i];
      if (!pvr_tess_scalar_same_value(s, b->target))
         continue;
      if (b->requires_non_nan && !ok)
         continue;
      ok = true;
      if (b->has_lo)
         lo = MAX2(lo, b->lo);
      if (b->has_hi)
         hi = MIN2(hi, b->hi);
   }
   if (!ok || isnan(lo) || isnan(hi) || lo > hi)
      return false;
   iv->lo = lo;
   iv->hi = hi;
   return true;
}

/* Sound conservative interval bound on a scalar tessellation factor value.
 * Returns true if `s` is guaranteed non-NaN and contained in *iv_out.
 * Never underestimates.
 */
static bool
pvr_tess_scalar_interval_ctx(nir_scalar s, unsigned depth,
                             const struct pvr_tess_iv_ctx *ctx,
                             struct pvr_tess_interval *iv_out)
{
   if (depth > 16U || !s.def)
      return false;

   s = nir_scalar_chase_movs(s);
   if (!s.def || (s.def->bit_size != 32U && s.def->bit_size != 16U))
      return false;
   const unsigned bs = s.def->bit_size;
   const double min_normal = (bs == 16U) ? 6.103515625e-5 : (double)FLT_MIN;

   if (nir_scalar_is_const(s)) {
      const double v = nir_scalar_as_float(s);
      if (!isfinite(v))
         return false;
      struct pvr_tess_interval iv = { .lo = v, .hi = v };
      return pvr_tess_iv_apply_bounds(s, ctx, true, &iv) &&
             ((*iv_out = iv), true);
   }

   bool have_base = false;
   struct pvr_tess_interval base = { .lo = -INFINITY, .hi = +INFINITY };

   if (nir_scalar_is_alu(s)) {
      const nir_op op = nir_scalar_alu_op(s);
      switch (op) {
      case nir_op_fsat: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x)) {
            base.lo = CLAMP(x.lo, 0.0, 1.0);
            base.hi = CLAMP(x.hi, 0.0, 1.0);
         } else {
            /* util_min_num(util_max_num(x, 0), 1) maps NaN/±Inf into [0, 1]. */
            base.lo = 0.0;
            base.hi = 1.0;
         }
         have_base = true;
         break;
      }
      case nir_op_b2f32:
      case nir_op_b2f16:
         base.lo = 0.0;
         base.hi = 1.0;
         have_base = true;
         break;
      case nir_op_ffract: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi)) {
            base.lo = 0.0;
            base.hi = 1.0;
            have_base = true;
         }
         break;
      }
      case nir_op_f2f32:
         have_base = pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                                  depth + 1U, ctx, &base);
         break;
      case nir_op_f2f16: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x))
            have_base = pvr_tess_iv_finalize(x.lo, x.hi, 16U, &base);
         break;
      }
      case nir_op_fabs: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x)) {
            if (x.lo >= 0.0) {
               base = x;
            } else if (x.hi <= 0.0) {
               base.lo = -x.hi;
               base.hi = -x.lo;
            } else {
               base.lo = 0.0;
               base.hi = MAX2(-x.lo, x.hi);
            }
            have_base = true;
         }
         break;
      }
      case nir_op_fneg: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x)) {
            base.lo = -x.hi;
            base.hi = -x.lo;
            have_base = true;
         }
         break;
      }
      case nir_op_ffloor:
      case nir_op_fceil:
      case nir_op_ftrunc:
      case nir_op_fround_even: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x)) {
            double lo = x.lo, hi = x.hi;
            if (op == nir_op_ffloor) {
               if (isfinite(lo)) lo = floor(lo);
               if (isfinite(hi)) hi = floor(hi);
            } else if (op == nir_op_fceil) {
               if (isfinite(lo)) lo = ceil(lo);
               if (isfinite(hi)) hi = ceil(hi);
            } else if (op == nir_op_ftrunc) {
               if (isfinite(lo)) lo = trunc(lo);
               if (isfinite(hi)) hi = trunc(hi);
            } else {
               if (isfinite(lo)) lo = _mesa_roundeven(lo);
               if (isfinite(hi)) hi = _mesa_roundeven(hi);
            }
            have_base = pvr_tess_iv_finalize(lo, hi, bs, &base);
         }
         break;
      }
      case nir_op_fadd:
      case nir_op_fsub: {
         struct pvr_tess_interval a, b;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, ctx, &b)) {
            if (op == nir_op_fsub) {
               const double tmp = b.lo;
               b.lo = -b.hi;
               b.hi = -tmp;
            }
            have_base = pvr_tess_iv_add(a, b, bs, &base);
         }
         break;
      }
      case nir_op_fmul: {
         struct pvr_tess_interval a, b;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, ctx, &b))
            have_base = pvr_tess_iv_mul(a, b, bs, &base);
         break;
      }
      case nir_op_fdiv: {
         struct pvr_tess_interval a, b;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, ctx, &b) &&
             isfinite(a.lo) && isfinite(a.hi) &&
             isfinite(b.lo) && isfinite(b.hi) &&
             (b.lo >= min_normal || b.hi <= -min_normal)) {
            const double as[2] = { a.lo, a.hi };
            const double bs_arr[2] = { b.lo, b.hi };
            double lo = +INFINITY, hi = -INFINITY;
            bool ok = true;
            for (unsigned i = 0U; i < 2U; i++) {
               for (unsigned j = 0U; j < 2U; j++) {
                  const double q = as[i] / bs_arr[j];
                  if (!isfinite(q)) {
                     ok = false;
                     break;
                  }
                  lo = MIN2(lo, q);
                  hi = MAX2(hi, q);
               }
            }
            if (ok)
               have_base = pvr_tess_iv_finalize_approx(lo, hi, bs, 4U, &base);
         }
         break;
      }
      case nir_op_frcp: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi) &&
             (x.lo >= min_normal || x.hi <= -min_normal)) {
            const double lo = 1.0 / x.hi;
            const double hi = 1.0 / x.lo;
            have_base = pvr_tess_iv_finalize_approx(lo, hi, bs, 4U, &base);
         }
         break;
      }
      case nir_op_fsqrt: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi) && x.lo >= 0.0) {
            if (pvr_tess_iv_finalize_approx(sqrt(x.lo), sqrt(x.hi), bs, 4U,
                                            &base)) {
               base.lo = MAX2(base.lo, 0.0);
               have_base = true;
            }
         }
         break;
      }
      case nir_op_frsq: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi) && x.lo >= min_normal) {
            const double lo = 1.0 / sqrt(x.hi);
            const double hi = 1.0 / sqrt(x.lo);
            if (pvr_tess_iv_finalize_approx(lo, hi, bs, 4U, &base)) {
               base.lo = MAX2(base.lo, 0.0);
               have_base = true;
            }
         }
         break;
      }
      case nir_op_fexp2: {
         struct pvr_tess_interval x;
         const double max_exp = (bs == 16U) ? 15.0 : 126.0;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi) && x.hi <= max_exp) {
            const double lo = (x.lo < -150.0) ? 0.0 : exp2(x.lo);
            const double hi = exp2(x.hi);
            const double pad_exp =
               MIN2(MAX2(fabs(x.hi), x.lo < -126.0 ? 0.0 : fabs(x.lo)), 128.0);
            const unsigned ulps = 4U + 2U * (unsigned)ceil(pad_exp);
            if (pvr_tess_iv_finalize_approx(lo, hi, bs, ulps, &base)) {
               base.lo = MAX2(base.lo, 0.0);
               have_base = true;
            }
         }
         break;
      }
      case nir_op_flog2: {
         struct pvr_tess_interval x;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &x) &&
             isfinite(x.lo) && isfinite(x.hi) && x.lo >= min_normal) {
            double lo = log2(x.lo);
            double hi = log2(x.hi);
            if (pvr_tess_iv_finalize_approx(lo, hi, bs, 8U, &base)) {
               if (x.lo <= 2.0 && x.hi >= 0.5) {
                  const double abs_err = ldexp(1.0, -21);
                  have_base = pvr_tess_iv_finalize(base.lo - abs_err,
                                                   base.hi + abs_err, bs, &base);
               } else {
                  have_base = true;
               }
            }
         }
         break;
      }
      case nir_op_ffma:
      case nir_op_ffma_weak: {
         struct pvr_tess_interval a, b, c;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, ctx, &b) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 2),
                                          depth + 1U, ctx, &c))
            have_base = pvr_tess_iv_fma(a, b, c, bs, &base);
         break;
      }
      case nir_op_flrp: {
         struct pvr_tess_interval a, b, t;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 0),
                                          depth + 1U, ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, ctx, &b) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 2),
                                          depth + 1U, ctx, &t))
            have_base = pvr_tess_iv_flrp(a, b, t, bs, &base);
         break;
      }
      case nir_op_fmin: {
         struct pvr_tess_interval a, b;
         const bool ok0 = pvr_tess_scalar_interval_ctx(
            nir_scalar_chase_alu_src(s, 0), depth + 1U, ctx, &a);
         const bool ok1 = pvr_tess_scalar_interval_ctx(
            nir_scalar_chase_alu_src(s, 1), depth + 1U, ctx, &b);
         if (ok0 && ok1) {
            base.lo = MIN2(a.lo, b.lo);
            base.hi = MIN2(a.hi, b.hi);
            have_base = true;
         } else if (ok0 || ok1) {
            const struct pvr_tess_interval known = ok0 ? a : b;
            base.lo = -INFINITY;
            base.hi = known.hi;
            have_base = true;
         }
         break;
      }
      case nir_op_fmax: {
         struct pvr_tess_interval a, b;
         const bool ok0 = pvr_tess_scalar_interval_ctx(
            nir_scalar_chase_alu_src(s, 0), depth + 1U, ctx, &a);
         const bool ok1 = pvr_tess_scalar_interval_ctx(
            nir_scalar_chase_alu_src(s, 1), depth + 1U, ctx, &b);
         if (ok0 && ok1) {
            base.lo = MAX2(a.lo, b.lo);
            base.hi = MAX2(a.hi, b.hi);
            have_base = true;
         } else if (ok0 || ok1) {
            const struct pvr_tess_interval known = ok0 ? a : b;
            base.lo = known.lo;
            base.hi = +INFINITY;
            have_base = true;
         }
         break;
      }
      case nir_op_bcsel:
      case nir_op_b32csel: {
         const nir_scalar cond = nir_scalar_chase_alu_src(s, 0);
         struct pvr_tess_iv_ctx then_ctx, else_ctx;
         pvr_tess_iv_ctx_push_cmp(&then_ctx, ctx, cond, true);
         pvr_tess_iv_ctx_push_cmp(&else_ctx, ctx, cond, false);
         struct pvr_tess_interval a, b;
         if (pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 1),
                                          depth + 1U, &then_ctx, &a) &&
             pvr_tess_scalar_interval_ctx(nir_scalar_chase_alu_src(s, 2),
                                          depth + 1U, &else_ctx, &b)) {
            base.lo = MIN2(a.lo, b.lo);
            base.hi = MAX2(a.hi, b.hi);
            have_base = true;
         }
         break;
      }
      default:
         break;
      }
   } else if (nir_def_instr(s.def)->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_def_as_phi(s.def);
      nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
      nir_if *nif = (prev && prev->type == nir_cf_node_if)
                       ? nir_cf_node_as_if(prev)
                       : NULL;
      double lo = +INFINITY, hi = -INFINITY;
      bool any = false;
      bool ok = true;
      nir_foreach_phi_src (src, phi) {
         const struct pvr_tess_iv_ctx *arm_ctx = ctx;
         struct pvr_tess_iv_ctx refined_ctx;
         if (nif) {
            if (src->pred == nir_if_last_then_block(nif)) {
               pvr_tess_iv_ctx_push_cmp(&refined_ctx, ctx,
                                        nir_get_scalar(nif->condition.ssa, 0),
                                        true);
               arm_ctx = &refined_ctx;
            } else if (src->pred == nir_if_last_else_block(nif)) {
               pvr_tess_iv_ctx_push_cmp(&refined_ctx, ctx,
                                        nir_get_scalar(nif->condition.ssa, 0),
                                        false);
               arm_ctx = &refined_ctx;
            }
         }
         struct pvr_tess_interval arm;
         if (!pvr_tess_scalar_interval_ctx(nir_get_scalar(src->src.ssa, s.comp),
                                           depth + 1U, arm_ctx, &arm) ||
             isnan(arm.lo) || isnan(arm.hi) ||
             (!isfinite(arm.lo) && !isfinite(arm.hi))) {
            ok = false;
            break;
         }
         lo = any ? MIN2(lo, arm.lo) : arm.lo;
         hi = any ? MAX2(hi, arm.hi) : arm.hi;
         any = true;
      }
      if (ok && any && lo <= hi) {
         base.lo = lo;
         base.hi = hi;
         have_base = true;
      }
   }

   if (!pvr_tess_iv_apply_bounds(s, ctx, have_base, &base))
      return false;
   *iv_out = base;
   return true;
}

static bool
pvr_tess_scalar_upper_bound(nir_scalar s, unsigned depth, float *bound_out)
{
   struct pvr_tess_iv_ctx ctx = { .num_bounds = 0U };
   struct pvr_tess_interval iv;
   if (!pvr_tess_scalar_interval_ctx(s, depth, &ctx, &iv))
      return false;
   if (!isfinite(iv.lo) || !isfinite(iv.hi) || iv.hi > 64.0)
      return false;
   *bound_out = (float)MAX2(iv.hi, 0.0);
   if ((double)*bound_out < MAX2(iv.hi, 0.0))
      *bound_out = nextafterf(*bound_out, +INFINITY);
   return isfinite(*bound_out) && *bound_out <= 64.0f;
}

static uint8_t
pvr_tess_max_level(nir_shader *tcs, uint32_t tess_domain)
{
   const unsigned outer_used =
      (tess_domain == 0U) ? 3U : (tess_domain == 1U ? 4U : 2U);
   const unsigned inner_used =
      (tess_domain == 0U) ? 1U : (tess_domain == 1U ? 2U : 0U);
   float max_f = 0.0f;
   nir_function_impl *impl = nir_shader_get_entrypoint(tcs);
   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         const unsigned loc = sem.location;
         const bool is_outer = (loc == VARYING_SLOT_TESS_LEVEL_OUTER);
         const bool is_inner = (loc == VARYING_SLOT_TESS_LEVEL_INNER);
         if (!is_outer && !is_inner) {
            const unsigned end_loc = loc + MAX2(sem.num_slots, 1U);
            if ((loc < VARYING_SLOT_TESS_LEVEL_OUTER &&
                 end_loc > VARYING_SLOT_TESS_LEVEL_OUTER) ||
                (loc < VARYING_SLOT_TESS_LEVEL_INNER &&
                 end_loc > VARYING_SLOT_TESS_LEVEL_INNER))
               return 64U;
            continue;
         }
         nir_src *offset = nir_get_io_offset_src(intr);
         if (!nir_src_is_const(*offset) || nir_src_as_uint(*offset) != 0U)
            return 64U;
         const unsigned used = is_outer ? outer_used : inner_used;
         const unsigned base_comp = nir_intrinsic_component(intr);
         u_foreach_bit (c, nir_intrinsic_write_mask(intr)) {
            if (base_comp + c >= used)
               continue;
            float b = 64.0f;
            if (!pvr_tess_scalar_upper_bound(
                   nir_get_scalar(intr->src[0].ssa, c), 0U, &b))
               return 64U;
            max_f = MAX2(max_f, b);
         }
      }
   }
   if (!(max_f >= 0.0f && max_f <= 64.0f))
      return 64U;
   return (uint8_t)CLAMP((uint32_t)ceilf(max_f), 1U, 64U);
}

static nir_def *pvr_tess_is_grid(nir_builder *b, nir_def *params)
{
   nir_def *flags = pvr_gs_load_u32(b, params, offsetof(struct pvr_volcanic_tess_params, tess_flags));
   return nir_ine_imm(b, nir_iand_imm(b, flags, PVR_VOLCANIC_TESS_GRID_BIT), 0);
}

static void
pvr_tess_collect_stage_slots_union(const nir_shader *producer,
                                     const nir_shader *consumer,
                                     bool only_patch,
                                     struct pvr_gs_slot_table *tbl)
{
   memset(tbl, 0, sizeof(*tbl));
   struct pvr_gs_slot_table prod_tbl;
   struct pvr_gs_slot_table cons_tbl;
   pvr_gs_collect_slots_from_shader_outputs(producer, &prod_tbl, !only_patch);
   pvr_gs_collect_slots_from_shader_inputs(consumer, &cons_tbl, !only_patch, !only_patch);

   /* If only_patch, collect only patch variables (excluding tess levels). */
   if (only_patch) {
      memset(&prod_tbl, 0, sizeof(prod_tbl));
      memset(&cons_tbl, 0, sizeof(cons_tbl));
      nir_foreach_shader_out_variable (var, producer) {
         if (!var->data.patch)
            continue;
         if (var->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
             var->data.location == VARYING_SLOT_TESS_LEVEL_INNER)
            continue;
         pvr_gs_add_var_slots(&prod_tbl, var, false);
      }
      nir_foreach_shader_in_variable (var, consumer) {
         if (!var->data.patch)
            continue;
         if (var->data.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
             var->data.location == VARYING_SLOT_TESS_LEVEL_INNER)
            continue;
         pvr_gs_add_var_slots(&cons_tbl, var, false);
      }
   }

   for (uint32_t i = 0U; i < prod_tbl.count; i++) {
      pvr_gs_add_slot(tbl, prod_tbl.slots[i].location, prod_tbl.slots[i].comps,
                      prod_tbl.slots[i].base_type, prod_tbl.slots[i].interp);
   }
   for (uint32_t i = 0U; i < cons_tbl.count; i++) {
      pvr_gs_add_slot(tbl, cons_tbl.slots[i].location, cons_tbl.slots[i].comps,
                      cons_tbl.slots[i].base_type, cons_tbl.slots[i].interp);
   }
   if (!only_patch &&
       ((producer->info.outputs_written | consumer->info.inputs_read) & VARYING_BIT_POS)) {
      pvr_gs_add_slot(tbl, VARYING_SLOT_POS, 4U, GLSL_TYPE_FLOAT, INTERP_MODE_NONE);
   }
   pvr_gs_finalize_slot_table(tbl);
}

static nir_def *
pvr_tess_load_dw(nir_builder *b,
                 nir_deref_instr *sh_var,
                 nir_def *global_va,
                 nir_def *dw_idx)
{
   if (global_va) {
      return nir_load_global_2x32(
         b, 1, 32, pvr_gs_addr_add(b, global_va, nir_ishl_imm(b, dw_idx, 2U)),
         .access = ACCESS_COHERENT, .align_mul = 4);
   }
   return nir_load_deref(b, nir_build_deref_array(b, sh_var, dw_idx));
}

static void
pvr_tess_store_dw(nir_builder *b,
                  nir_deref_instr *sh_var,
                  nir_def *global_va,
                  nir_def *dw_idx,
                  nir_def *val)
{
   if (val->bit_size != 32)
      val = nir_u2u32(b, val);
   if (global_va) {
      nir_store_global_2x32(
         b, val, pvr_gs_addr_add(b, global_va, nir_ishl_imm(b, dw_idx, 2U)),
         .access = ACCESS_COHERENT, .align_mul = 4);
      return;
   }
   for (unsigned c = 0U; c < val->num_components; c++) {
      nir_store_deref(b, nir_build_deref_array(b, sh_var, nir_iadd_imm(b, dw_idx, c)),
                      nir_channel(b, val, c), 1);
   }
}

/* Store each run of written components at once. */
static void
pvr_tess_store_masked(nir_builder *b,
                      nir_deref_instr *sh_var,
                      nir_def *global_va,
                      nir_def *dw_idx,
                      nir_def *val,
                      unsigned mask)
{
   while (mask) {
      int start, count;
      u_bit_scan_consecutive_range(&mask, &start, &count);
      pvr_tess_store_dw(b, sh_var, global_va, nir_iadd_imm(b, dw_idx, start),
                        nir_channels(b, val, BITFIELD_RANGE(start, count)));
   }
}

struct pvr_tess_tcs_rewrite_ctx {
   const struct pvr_gs_slot_table *vs_to_tcs;
   const struct pvr_gs_slot_table *tcs_vtx_out;
   const struct pvr_gs_slot_table *tcs_patch_out;
   nir_deref_instr *sh_var;
   nir_def *vs_global_va;
   nir_def *tcs_global_va;
   uint32_t input_cps;
   uint32_t tcs_vtx_sh_base;
   uint32_t tcs_patch_sh_base;
   uint32_t tess_lvl_sh_base;
   bool use_global_tcs;
   nir_def *lid;
   nir_def *prim_id;
   nir_def *inst_id;
   nir_def *first_inst;
   nir_def *patch_cp;
   nir_def *draw_id;
};

static bool
pvr_tess_rewrite_tcs_intrinsics(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_tess_tcs_rewrite_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_invocation_id:
      nir_def_replace(&intr->def, ctx->lid);
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&intr->def, ctx->prim_id);
      return true;
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&intr->def, ctx->patch_cp);
      return true;
   case nir_intrinsic_load_instance_id:
      nir_def_replace(&intr->def, nir_iadd(b, ctx->first_inst, ctx->inst_id));
      return true;
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, ctx->first_inst);
      return true;
   case nir_intrinsic_load_draw_id:
      nir_def_replace(&intr->def, ctx->draw_id);
      return true;

   case nir_intrinsic_barrier:
      nir_intrinsic_set_execution_scope(intr, SCOPE_WORKGROUP);
      nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
      nir_intrinsic_set_memory_modes(
         intr, nir_var_mem_shared | (ctx->use_global_tcs ? nir_var_mem_global : 0U));
      return true;

   case nir_intrinsic_load_per_vertex_input: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->vs_to_tcs, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      nir_def *vtx_idx = intr->src[0].ssa;
      if (ctx->input_cps == 32U)
         vtx_idx = nir_umod_imm(b, vtx_idx, 32U);
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
      nir_def *vtx_base = nir_imul_imm(b, vtx_idx, ctx->vs_to_tcs->total_dwords);
      nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp);
      nir_def *base_dw = nir_iadd(b, vtx_base, slot_dw);

      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         nir_def *val = pvr_tess_load_dw(b, ctx->sh_var, ctx->vs_global_va,
                                         nir_iadd_imm(b, base_dw, c));
         if (intr->def.bit_size == 16U)
            val = nir_u2u16(b, val);
         chans[c] = val;
      }
      nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
      return true;
   }

   case nir_intrinsic_store_per_vertex_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_vtx_out, loc);
      if (slot) {
         const unsigned comp = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *src = intr->src[0].ssa;
         nir_def *vtx_idx = intr->src[1].ssa;
         nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
         nir_def *vtx_base = nir_imul_imm(b, vtx_idx, ctx->tcs_vtx_out->total_dwords);
         if (!ctx->use_global_tcs && ctx->tcs_vtx_sh_base)
            vtx_base = nir_iadd_imm(b, vtx_base, ctx->tcs_vtx_sh_base);
         nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp);
         nir_def *base_dw = nir_iadd(b, vtx_base, slot_dw);

         if (nir_src_is_const(*nir_get_io_offset_src(intr)) &&
             nir_src_as_uint(*nir_get_io_offset_src(intr)) == 0U)
            wmask &= BITFIELD_MASK(slot->comps) >> comp;
         pvr_tess_store_masked(b, ctx->sh_var,
                               ctx->use_global_tcs ? ctx->tcs_global_va : NULL,
                               base_dw, src, wmask);
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_per_vertex_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_vtx_out, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      nir_def *vtx_idx = intr->src[0].ssa;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
      nir_def *vtx_base = nir_imul_imm(b, vtx_idx, ctx->tcs_vtx_out->total_dwords);
      if (!ctx->use_global_tcs && ctx->tcs_vtx_sh_base)
         vtx_base = nir_iadd_imm(b, vtx_base, ctx->tcs_vtx_sh_base);
      nir_def *slot_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp);
      nir_def *base_dw = nir_iadd(b, vtx_base, slot_dw);

      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         nir_def *val = pvr_tess_load_dw(b, ctx->sh_var,
                                         ctx->use_global_tcs ? ctx->tcs_global_va : NULL,
                                         nir_iadd_imm(b, base_dw, c));
         if (intr->def.bit_size == 16U)
            val = nir_u2u16(b, val);
         chans[c] = val;
      }
      nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
      return true;
   }

   case nir_intrinsic_store_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned wmask = nir_intrinsic_write_mask(intr);
      nir_def *src = intr->src[0].ssa;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;

      if (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER) {
         const uint32_t lvl_base =
            ctx->tess_lvl_sh_base + (loc == VARYING_SLOT_TESS_LEVEL_INNER ? 4U : 0U);
         const uint32_t max_c = (loc == VARYING_SLOT_TESS_LEVEL_INNER) ? 2U : 4U;
         nir_def *base_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), lvl_base + comp);
         u_foreach_bit (c, wmask) {
            if (comp + c < max_c) {
               pvr_tess_store_dw(b, ctx->sh_var, NULL,
                                 nir_iadd_imm(b, base_dw, c),
                                 nir_channel(b, src, c));
            }
         }
      } else {
         const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_patch_out, loc);
         if (slot) {
            nir_def *base_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U),
                                            (ctx->use_global_tcs ? 0U : ctx->tcs_patch_sh_base) +
                                            slot->offset_dw + comp);
            if (ctx->use_global_tcs) {
               /* Patch outputs follow per-vertex TCS outputs in patch_buf. */
               base_dw = nir_iadd_imm(b, base_dw,
                                      ctx->tcs_vtx_sh_base); /* passed as tcs_vtx_total_dw */
            }
            pvr_tess_store_masked(b, ctx->sh_var,
                                  ctx->use_global_tcs ? ctx->tcs_global_va : NULL,
                                  base_dw, src, wmask);
         }
      }
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_load_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;

      if (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER) {
         const uint32_t lvl_base =
            ctx->tess_lvl_sh_base + (loc == VARYING_SLOT_TESS_LEVEL_INNER ? 4U : 0U);
         nir_def *base_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), lvl_base + comp);
         nir_def *chans[4] = { NULL };
         for (unsigned c = 0U; c < ncomps; c++)
            chans[c] = pvr_tess_load_dw(b, ctx->sh_var, NULL, nir_iadd_imm(b, base_dw, c));
         nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
         return true;
      }

      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_patch_out, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      nir_def *base_dw = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U),
                                      (ctx->use_global_tcs ? ctx->tcs_vtx_sh_base
                                                           : ctx->tcs_patch_sh_base) +
                                      slot->offset_dw + comp);
      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         nir_def *val = pvr_tess_load_dw(b, ctx->sh_var,
                                         ctx->use_global_tcs ? ctx->tcs_global_va : NULL,
                                         nir_iadd_imm(b, base_dw, c));
         if (intr->def.bit_size == 16U)
            val = nir_u2u16(b, val);
         chans[c] = val;
      }
      nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
      return true;
   }

   default:
      return false;
   }
}

struct pvr_tess_tes_rewrite_ctx {
   const struct pvr_gs_slot_table *tcs_vtx_out;
   const struct pvr_gs_slot_table *tcs_patch_out;
   const struct pvr_gs_slot_table *tes_out;
   uint32_t tcs_out_cp;
   nir_variable *tes_out_var;
   bool eval_vs;
   nir_def *patch_ptr_va;
   nir_def *pdesc_addr;
   nir_def *tess_coord_xy;
   nir_def *prim_id;
   nir_def *inst_id;
   nir_def *first_inst;
   nir_def *draw_id;
};

static bool
pvr_tess_rewrite_tes_intrinsics(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct pvr_tess_tes_rewrite_ctx *ctx = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_tess_coord_xy:
      nir_def_replace(&intr->def, ctx->tess_coord_xy);
      return true;
   case nir_intrinsic_load_tess_coord: {
      nir_def *u = nir_channel(b, ctx->tess_coord_xy, 0);
      nir_def *v = nir_channel(b, ctx->tess_coord_xy, 1);
      nir_def *z = nir_fsub(b, nir_imm_float(b, 1.0f), nir_fadd(b, u, v));
      nir_def_replace(&intr->def, nir_vec3(b, u, v, z));
      return true;
   }
   case nir_intrinsic_load_patch_vertices_in:
      nir_def_replace(&intr->def, nir_imm_int(b, ctx->tcs_out_cp));
      return true;
   case nir_intrinsic_load_primitive_id:
      nir_def_replace(&intr->def, ctx->prim_id);
      return true;
   case nir_intrinsic_load_instance_id:
      nir_def_replace(&intr->def, nir_iadd(b, ctx->first_inst, ctx->inst_id));
      return true;
   case nir_intrinsic_load_base_instance:
      nir_def_replace(&intr->def, ctx->first_inst);
      return true;
   case nir_intrinsic_load_draw_id:
      nir_def_replace(&intr->def, ctx->draw_id);
      return true;

   case nir_intrinsic_load_tess_level_outer:
      nir_def_replace(
         &intr->def,
         nir_load_global_2x32(
            b, intr->def.num_components, 32,
            pvr_gs_addr_add_imm(b, ctx->pdesc_addr,
                                offsetof(struct pvr_volcanic_tess_patch_desc, outer)),
            .access = ACCESS_NON_WRITEABLE, .align_mul = 4));
      return true;

   case nir_intrinsic_load_tess_level_inner:
      nir_def_replace(
         &intr->def,
         nir_load_global_2x32(
            b, intr->def.num_components, 32,
            pvr_gs_addr_add_imm(b, ctx->pdesc_addr,
                                offsetof(struct pvr_volcanic_tess_patch_desc, inner)),
            .access = ACCESS_NON_WRITEABLE, .align_mul = 4));
      return true;

   case nir_intrinsic_load_per_vertex_input: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_vtx_out, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      nir_def *vtx_idx = nir_umod_imm(b, intr->src[0].ssa, MAX2(ctx->tcs_out_cp, 1U));
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
      nir_def *dw_off = nir_iadd(
         b,
         nir_imul_imm(b, vtx_idx, ctx->tcs_vtx_out->total_dwords),
         nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U), slot->offset_dw + comp));
      /* The TCS exports contiguous dwords. Load exactly the requested
       * channels in one burst, without reading past the last control point.
       */
      nir_def *addr = pvr_gs_addr_add(b, ctx->patch_ptr_va, nir_ishl_imm(b, dw_off, 2U));
      nir_def *val = nir_load_global_2x32(b, ncomps, 32, addr,
         .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
      nir_def_replace(&intr->def, intr->def.bit_size == 16U ? nir_u2u16(b, val) : val);
      return true;
   }

   case nir_intrinsic_load_input: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const unsigned comp = nir_intrinsic_component(intr);
      const unsigned ncomps = intr->def.num_components;
      nir_def *io_off = nir_get_io_offset_src(intr)->ssa;

      if (loc == VARYING_SLOT_TESS_LEVEL_OUTER || loc == VARYING_SLOT_TESS_LEVEL_INNER) {
         const uint32_t off_b =
            (loc == VARYING_SLOT_TESS_LEVEL_INNER)
               ? offsetof(struct pvr_volcanic_tess_patch_desc, inner)
               : offsetof(struct pvr_volcanic_tess_patch_desc, outer);
         nir_def *byte_off = nir_iadd_imm(b, nir_imul_imm(b, io_off, 16U), off_b + comp * 4U);
         nir_def *chans[4] = { NULL };
         for (unsigned c = 0U; c < ncomps; c++) {
            chans[c] = nir_load_global_2x32(
               b, 1, 32,
               pvr_gs_addr_add(b, ctx->pdesc_addr, nir_iadd_imm(b, byte_off, c * 4U)),
               .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
         }
         nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
         return true;
      }

      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tcs_patch_out, loc);
      if (!slot) {
         nir_def_replace(&intr->def, nir_imm_zero(b, ncomps, intr->def.bit_size));
         return true;
      }
      const uint32_t patch_base_dw = ctx->tcs_out_cp * ctx->tcs_vtx_out->total_dwords;
      nir_def *dw_off = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U),
                                     patch_base_dw + slot->offset_dw + comp);
      nir_def *chans[4] = { NULL };
      for (unsigned c = 0U; c < ncomps; c++) {
         nir_def *addr =
            pvr_gs_addr_add(b, ctx->patch_ptr_va, nir_ishl_imm(b, nir_iadd_imm(b, dw_off, c), 2U));
         nir_def *val = nir_load_global_2x32(b, 1, 32, addr,
                                             .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
         if (intr->def.bit_size == 16U)
            val = nir_u2u16(b, val);
         chans[c] = val;
      }
      nir_def_replace(&intr->def, nir_vec(b, chans, ncomps));
      return true;
   }

   case nir_intrinsic_store_output: {
      const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
      const struct pvr_gs_slot_info *slot = pvr_gs_find_slot(ctx->tes_out, loc);
      if (slot) {
         const unsigned comp = nir_intrinsic_component(intr);
         const unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *src = intr->src[0].ssa;
         nir_def *io_off = nir_get_io_offset_src(intr)->ssa;
         nir_def *dw_base = nir_iadd_imm(b, nir_imul_imm(b, io_off, 4U),
                                         slot->offset_dw + comp);
         nir_deref_instr *arr_d = nir_build_deref_var(b, ctx->tes_out_var);
         u_foreach_bit (c, wmask) {
            if (nir_src_is_const(*nir_get_io_offset_src(intr)) &&
                nir_src_as_uint(*nir_get_io_offset_src(intr)) == 0U &&
                comp + c >= slot->comps)
               continue;
            nir_def *val = nir_channel(b, src, c);
            if (val->bit_size != 32)
               val = nir_u2u32(b, val);
            nir_store_deref(
               b, nir_build_deref_array(b, arr_d, nir_iadd_imm(b, dw_base, c)), val, 1);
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
pvr_tess_lower_temp_vars(nir_shader *nir)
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

static bool
pvr_tess_cf_has_loop(const struct exec_list *cf_list)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_loop:
         return true;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (pvr_tess_cf_has_loop(&nif->then_list) ||
             pvr_tess_cf_has_loop(&nif->else_list))
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static void
pvr_tess_mark_outer_loops_dont_unroll(struct exec_list *cf_list)
{
   foreach_list_typed (nir_cf_node, node, node, cf_list) {
      switch (node->type) {
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (pvr_tess_cf_has_loop(&loop->body))
            loop->control = nir_loop_control_dont_unroll;
         pvr_tess_mark_outer_loops_dont_unroll(&loop->body);
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         pvr_tess_mark_outer_loops_dont_unroll(&nif->then_list);
         pvr_tess_mark_outer_loops_dont_unroll(&nif->else_list);
         break;
      }
      default:
         break;
      }
   }
}

static VkResult
pvr_tess_build_gen_pipeline(struct pvr_device *device,
                            uint32_t tess_domain,
                            void *mem_ctx,
                            struct pvr_volcanic_pipeline **pipeline_out)
{
   static const char *const ep_names[3] = {
      "tess_tri_gen",
      "tess_quad_gen",
      "tess_iso_gen",
   };
   const char *ep = ep_names[MIN2(tess_domain, 2U)];
   pco_ctx *ctx = device->pdevice->pco_ctx;

   const struct spirv_to_nir_options spv_opts = {
      .environment = NIR_SPIRV_OPENCL,
      .create_library = true,
      .shared_addr_format = nir_address_format_62bit_generic,
      .global_addr_format = nir_address_format_62bit_generic,
      .temp_addr_format = nir_address_format_62bit_generic,
      .constant_addr_format = nir_address_format_64bit_global,
   };
   nir_shader *nir = spirv_to_nir((const uint32_t *)pvr_volcanic_tess_gen_spv,
                                  sizeof(pvr_volcanic_tess_gen_spv) / sizeof(uint32_t),
                                  NULL, MESA_SHADER_KERNEL, ep,
                                  &spv_opts, pco_ctx_nir_options(ctx));
   if (!nir)
      return vk_errorf(device, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "pvr/volcanic: failed to parse tess_gen SPIR-V (%s)", ep);

   ralloc_steal(mem_ctx, nir);
   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.internal = false;
   nir->info.workgroup_size_variable = false;
   nir->info.workgroup_size[0] = PVR_VOLCANIC_TESS_WORKGROUP_SIZE;
   nir->info.workgroup_size[1] = 1U;
   nir->info.workgroup_size[2] = 1U;

   /* Keep only the OpEntryPoint wrapper, not the exported helper body sharing
    * the same OpName.
    */
   bool found_ep = false;
   nir_foreach_function (fn, nir) {
      const bool match = !found_ep && fn->is_entrypoint && !fn->is_exported &&
                         fn->name && strcmp(fn->name, ep) == 0;
      fn->is_entrypoint = match;
      if (match)
         found_ep = true;
   }
   if (!found_ep)
      return vk_errorf(device, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "pvr/volcanic: missing tess_gen entrypoint %s", ep);

   const nir_lower_compute_system_values_options cs_opts = {
      .global_id_is_32bit = true,
   };
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_calls_to_builtins);
   NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   pvr_tess_mark_outer_loops_dont_unroll(&nir_shader_get_entrypoint(nir)->body);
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

   pco_data cs_data = {
      .common = {
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   /* Compile with layout=NULL and allocator=NULL so the device-owned pipeline
    * outlives any individual graphics pipeline or caller allocator.
    */
   return pvr_volcanic_compile_compute_nir_ex(
      device, NULL, 0U, nir, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, NULL, mem_ctx,
      pipeline_out);
}

VkResult
pvr_volcanic_get_tess_gen_pipeline(struct pvr_device *device,
                                   uint32_t tess_domain,
                                   struct pvr_volcanic_pipeline **pipeline_out)
{
   const uint32_t domain = MIN2(tess_domain, 2U);
   *pipeline_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   struct pvr_volcanic_pipeline *gen = device->volcanic.tess_gen_pipeline[domain];
   VkResult res = VK_SUCCESS;
   if (!gen) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         res = pvr_tess_build_gen_pipeline(device, domain, local_ctx, &gen);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.tess_gen_pipeline[domain] = gen;
      }
   }
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);

   if (res == VK_SUCCESS)
      *pipeline_out = gen;
   return res;
}

enum pvr_tess_prefix_mode {
   PVR_TESS_PREFIX_SERIAL,
   PVR_TESS_PREFIX_BLOCK,
   PVR_TESS_PREFIX_SCAN_BLOCKS,
};

static VkResult
pvr_tess_build_prefix_pipeline_mode(struct pvr_device *device,
                                    void *mem_ctx,
                                    enum pvr_tess_prefix_mode mode,
                                    struct pvr_volcanic_pipeline **pipeline_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t wg = PVR_VOLCANIC_TESS_WORKGROUP_SIZE;
   const uint32_t items = PVR_VOLCANIC_TESS_PREFIX_ITEMS;
   const uint32_t chunk_patches = PVR_VOLCANIC_TESS_PREFIX_BLOCK_PATCHES;
   /* Double-buffered (ping-pong) Hillis-Steele arrays: each scan step needs
    * 1 barrier instead of 2, and consecutive chunks alternate buffers so no
    * trailing loop barrier is required.
    *   buf0: v[0..wg), i[wg..2*wg)
    *   buf1: v[2*wg..3*wg), i[3*wg..4*wg)
    *   wrap: w[4*wg..5*wg)
    */
   const uint32_t buf_stride = wg * 2U;
   const uint32_t w_sh_base = wg * 4U;

   const char *name =
      mode == PVR_TESS_PREFIX_BLOCK ? "pvr_volcanic_tess_prefix_block" :
      mode == PVR_TESS_PREFIX_SCAN_BLOCKS ? "pvr_volcanic_tess_prefix_scan_blocks" :
      "pvr_volcanic_tess_prefix";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "%s", name);
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   const struct glsl_type *sh_arr_t =
      glsl_array_type(glsl_uint_type(), wg * 5U, 4U);
   nir_deref_instr *sh_var = nir_build_deref_var(
      &b, nir_variable_create(b.shader, nir_var_mem_shared, sh_arr_t, "tess_pfx_sh"));

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *wg_id = (mode == PVR_TESS_PREFIX_BLOCK)
      ? nir_channel(&b, nir_load_workgroup_id(&b), 0)
      : NULL;

   nir_def *draw_cmd_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, draw_cmd_va));
   nir_def *patch_desc_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_desc_va));
   nir_def *prefix_blocks_va =
      (mode != PVR_TESS_PREFIX_SERIAL)
         ? pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, prefix_blocks_va))
         : NULL;
   nir_def *patch_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_count));
   nir_def *scan_count =
      (mode == PVR_TESS_PREFIX_SCAN_BLOCKS)
         ? nir_ushr_imm(&b, nir_iadd_imm(&b, patch_count, chunk_patches - 1U), 9U)
         : patch_count;
   static_assert(PVR_VOLCANIC_TESS_PREFIX_BLOCK_PATCHES == 512U,
                 "block shift mismatch");
   nir_def *chunk_vtx_limit =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, chunk_vtx_limit));
   nir_def *chunk_idx_limit =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, chunk_idx_limit));

   const uint32_t elem_stride =
      (mode == PVR_TESS_PREFIX_SCAN_BLOCKS)
         ? 16U
         : (uint32_t)sizeof(struct pvr_volcanic_tess_patch_desc);
   nir_def *elem_base_va =
      (mode == PVR_TESS_PREFIX_SCAN_BLOCKS) ? prefix_blocks_va : patch_desc_va;

   nir_def *zero = nir_imm_int(&b, 0U);
   nir_def *umax = nir_imm_int(&b, UINT32_MAX);

   nir_variable *base_var = nir_local_variable_create(b.impl, glsl_uint_type(), "base");
   nir_variable *cur_v_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cur_v");
   nir_variable *cur_i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "cur_i");
   nir_variable *wrap_var = nir_local_variable_create(b.impl, glsl_uint_type(), "wrap");
   nir_variable *buf_var = nir_local_variable_create(b.impl, glsl_uint_type(), "buf");
   nir_store_var(&b, base_var,
                 mode == PVR_TESS_PREFIX_BLOCK
                    ? nir_imul_imm(&b, wg_id, chunk_patches)
                    : zero,
                 1);
   nir_store_var(&b, cur_v_var, zero, 1);
   nir_store_var(&b, cur_i_var, zero, 1);
   nir_store_var(&b, wrap_var, zero, 1);
   nir_store_var(&b, buf_var, zero, 1);

   /* Deterministic submission-order exclusive prefix sum in uniform chunks of
    * (wg * items) elements. Keeping wg=64 stays single-slot on 128-lane
    * Volcanic hardware (zero CTRL.WGBARRIER); all barriers execute in uniform
    * control flow.
    */
   if (mode != PVR_TESS_PREFIX_BLOCK)
      nir_push_loop(&b);
   {
      nir_def *base = nir_load_var(&b, base_var);
      if (mode != PVR_TESS_PREFIX_BLOCK) {
         nir_push_if(&b, nir_uge(&b, base, scan_count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
      }

      nir_def *p_base = nir_iadd(&b, base, nir_imul_imm(&b, lid, items));
      nir_def *pdesc_base = pvr_gs_addr_add(
         &b, elem_base_va, nir_imul_imm(&b, p_base, elem_stride));

      nir_variable *pv_vars[8] = { NULL };
      nir_variable *pi_vars[8] = { NULL };
      nir_def *lane_v = zero;
      nir_def *lane_i = zero;

      /* Load consecutive items per lane and compute saturating lane totals. */
      for (uint32_t j = 0U; j < items; j++) {
         pv_vars[j] = nir_local_variable_create(b.impl, glsl_uint_type(), "npts");
         pi_vars[j] = nir_local_variable_create(b.impl, glsl_uint_type(), "nidx");
         nir_store_var(&b, pv_vars[j], zero, 1);
         nir_store_var(&b, pi_vars[j], zero, 1);

         nir_def *p = nir_iadd_imm(&b, p_base, j);
         nir_def *pdesc_addr = pvr_gs_addr_add_imm(&b, pdesc_base, j * elem_stride);
         nir_push_if(&b, nir_ult(&b, p, scan_count));
         {
            if (mode == PVR_TESS_PREFIX_SCAN_BLOCKS) {
               nir_def *blk3 = nir_load_global_2x32(
                  &b, 3, 32, pdesc_addr, .align_mul = 16);
               nir_def *bv = nir_channel(&b, blk3, 0);
               nir_def *bi = nir_channel(&b, blk3, 1);
               nir_def *bw = nir_channel(&b, blk3, 2);
               nir_store_var(&b, pv_vars[j], bv, 1);
               nir_store_var(&b, pi_vars[j], bi, 1);
               nir_store_var(&b, wrap_var,
                             nir_ior(&b, nir_load_var(&b, wrap_var), bw), 1);
            } else {
               nir_def *counts2 = nir_load_global_2x32(
                  &b, 2, 32,
                  pvr_gs_addr_add_imm(&b, pdesc_addr,
                                      (uint32_t)offsetof(struct pvr_volcanic_tess_patch_desc, vtx_count)),
                  .align_mul = 8);
               nir_def *npts = nir_channel(&b, counts2, 0);
               nir_def *nidx = nir_channel(&b, counts2, 1);
               nir_store_var(&b, pv_vars[j], npts, 1);
               nir_store_var(&b, pi_vars[j], nir_bcsel(&b, nir_ugt_imm(&b, npts, 0U), nidx, zero), 1);
            }
         }
         nir_pop_if(&b, NULL);

         nir_def *pj_v = nir_load_var(&b, pv_vars[j]);
         nir_def *pj_i = nir_load_var(&b, pi_vars[j]);
         if (j == 0U) {
            lane_v = pj_v;
            lane_i = pj_i;
         } else {
            nir_def *sv = nir_iadd(&b, lane_v, pj_v);
            nir_def *wv = nir_ult(&b, sv, lane_v);
            nir_def *si = nir_iadd(&b, lane_i, pj_i);
            nir_def *wi = nir_ult(&b, si, lane_i);
            nir_store_var(&b, wrap_var,
                          nir_ior(&b, nir_load_var(&b, wrap_var),
                                  nir_b2i32(&b, nir_ior(&b, wv, wi))),
                          1);
            lane_v = nir_bcsel(&b, wv, umax, sv);
            lane_i = nir_bcsel(&b, wi, umax, si);
         }
      }

      nir_def *buf = nir_load_var(&b, buf_var);
      nir_def *init_off = nir_bcsel(&b, nir_ine_imm(&b, buf, 0U),
                                    nir_imm_int(&b, buf_stride), zero);
      nir_def *alt_off = nir_bcsel(&b, nir_ine_imm(&b, buf, 0U),
                                   zero, nir_imm_int(&b, buf_stride));

      pvr_tess_store_dw(&b, sh_var, NULL, nir_iadd(&b, init_off, lid), lane_v);
      pvr_tess_store_dw(&b, sh_var, NULL, nir_iadd(&b, nir_iadd_imm(&b, init_off, wg), lid), lane_i);
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);

      /* Ping-pong saturating Hillis-Steele inclusive scan across the 64 lanes. */
      uint32_t s = 0U;
      for (uint32_t step = 1U; step < wg; step <<= 1U, s++) {
         nir_def *src_v_base = (s & 1U) ? alt_off : init_off;
         nir_def *dst_v_base = (s & 1U) ? init_off : alt_off;
         nir_def *src_i_base = nir_iadd_imm(&b, src_v_base, wg);
         nir_def *dst_i_base = nir_iadd_imm(&b, dst_v_base, wg);

         nir_def *cv = pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, src_v_base, lid));
         nir_def *ci = pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, src_i_base, lid));
         nir_variable *av_var = nir_local_variable_create(b.impl, glsl_uint_type(), "av");
         nir_variable *ai_var = nir_local_variable_create(b.impl, glsl_uint_type(), "ai");
         nir_store_var(&b, av_var, zero, 1);
         nir_store_var(&b, ai_var, zero, 1);

         nir_push_if(&b, nir_uge_imm(&b, lid, step));
         {
            nir_def *src = nir_iadd_imm(&b, lid, 0U - step);
            nir_store_var(&b, av_var,
                          pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, src_v_base, src)), 1);
            nir_store_var(&b, ai_var,
                          pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, src_i_base, src)), 1);
         }
         nir_pop_if(&b, NULL);

         nir_def *av = nir_load_var(&b, av_var);
         nir_def *ai = nir_load_var(&b, ai_var);
         nir_def *sv = nir_iadd(&b, cv, av);
         nir_def *wv = nir_ult(&b, sv, cv);
         nir_def *si = nir_iadd(&b, ci, ai);
         nir_def *wi = nir_ult(&b, si, ci);
         nir_store_var(&b, wrap_var,
                       nir_ior(&b, nir_load_var(&b, wrap_var),
                               nir_b2i32(&b, nir_ior(&b, wv, wi))),
                       1);
         pvr_tess_store_dw(&b, sh_var, NULL, nir_iadd(&b, dst_v_base, lid),
                           nir_bcsel(&b, wv, umax, sv));
         pvr_tess_store_dw(&b, sh_var, NULL, nir_iadd(&b, dst_i_base, lid),
                           nir_bcsel(&b, wi, umax, si));
         nir_barrier(&b,
                     .execution_scope = SCOPE_WORKGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }

      /* log2(64) == 6 steps (even), so the final scan resides in init_off. */
      nir_def *fin_v_base = init_off;
      nir_def *fin_i_base = nir_iadd_imm(&b, init_off, wg);
      nir_def *cur_v = nir_load_var(&b, cur_v_var);
      nir_def *cur_i = nir_load_var(&b, cur_i_var);

      nir_variable *ex_v_var = nir_local_variable_create(b.impl, glsl_uint_type(), "exv");
      nir_variable *ex_i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "exi");
      nir_store_var(&b, ex_v_var, zero, 1);
      nir_store_var(&b, ex_i_var, zero, 1);
      nir_push_if(&b, nir_ugt_imm(&b, lid, 0U));
      {
         nir_def *prev = nir_iadd_imm(&b, lid, 0U - 1U);
         nir_store_var(&b, ex_v_var,
                       pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, fin_v_base, prev)), 1);
         nir_store_var(&b, ex_i_var,
                       pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd(&b, fin_i_base, prev)), 1);
      }
      nir_pop_if(&b, NULL);

      nir_def *ex_v = nir_load_var(&b, ex_v_var);
      nir_def *ex_i = nir_load_var(&b, ex_i_var);
      nir_def *off_v = nir_iadd(&b, cur_v, ex_v);
      nir_def *w_off_v = nir_ult(&b, off_v, cur_v);
      off_v = nir_bcsel(&b, w_off_v, umax, off_v);
      nir_def *off_i = nir_iadd(&b, cur_i, ex_i);
      nir_def *w_off_i = nir_ult(&b, off_i, cur_i);
      off_i = nir_bcsel(&b, w_off_i, umax, off_i);

      for (uint32_t j = 0U; j < items; j++) {
         nir_def *p = nir_iadd_imm(&b, p_base, j);
         nir_def *pv = nir_load_var(&b, pv_vars[j]);
         nir_def *pi = nir_load_var(&b, pi_vars[j]);
         nir_def *has_pts = (mode == PVR_TESS_PREFIX_SCAN_BLOCKS)
            ? nir_imm_true(&b)
            : nir_ugt_imm(&b, pv, 0U);
         nir_def *has_idx = (mode == PVR_TESS_PREFIX_SCAN_BLOCKS)
            ? nir_imm_true(&b)
            : nir_iand(&b, has_pts, nir_ugt_imm(&b, pi, 0U));
         nir_def *pdesc_addr = pvr_gs_addr_add_imm(&b, pdesc_base, j * elem_stride);

         nir_push_if(&b, nir_ult(&b, p, scan_count));
         {
            nir_def *w_vb = nir_iand(&b, has_pts, w_off_v);
            nir_def *w_ib = nir_iand(&b, has_idx, w_off_i);
            nir_store_var(&b, wrap_var,
                          nir_ior(&b, nir_load_var(&b, wrap_var),
                                  nir_b2i32(&b, nir_ior(&b, w_vb, w_ib))),
                          1);
            nir_def *vb_out = nir_bcsel(&b, has_pts, off_v, zero);
            nir_def *ib_out = nir_bcsel(&b, has_idx, off_i, zero);
            nir_store_global_2x32(&b, nir_vec2(&b, vb_out, ib_out), pdesc_addr,
                                  .write_mask = 0x3, .access = ACCESS_COHERENT, .align_mul = 8);
         }
         nir_pop_if(&b, NULL);

         if (j + 1U < items) {
            nir_def *nv_j = nir_iadd(&b, off_v, pv);
            nir_def *wv_j = nir_ult(&b, nv_j, off_v);
            w_off_v = nir_ior(&b, w_off_v, wv_j);
            off_v = nir_bcsel(&b, wv_j, umax, nv_j);
            nir_def *ni_j = nir_iadd(&b, off_i, pi);
            nir_def *wi_j = nir_ult(&b, ni_j, off_i);
            w_off_i = nir_ior(&b, w_off_i, wi_j);
            off_i = nir_bcsel(&b, wi_j, umax, ni_j);
         }
      }

      nir_def *cv_tot = pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd_imm(&b, fin_v_base, wg - 1U));
      nir_def *ci_tot = pvr_tess_load_dw(&b, sh_var, NULL, nir_iadd_imm(&b, fin_i_base, wg - 1U));
      nir_def *nv = nir_iadd(&b, cur_v, cv_tot);
      nir_def *wnv = nir_ult(&b, nv, cur_v);
      nir_def *ni = nir_iadd(&b, cur_i, ci_tot);
      nir_def *wni = nir_ult(&b, ni, cur_i);
      nir_store_var(&b, wrap_var,
                    nir_ior(&b, nir_load_var(&b, wrap_var),
                            nir_b2i32(&b, nir_ior(&b, wnv, wni))),
                    1);
      nir_store_var(&b, cur_v_var, nir_bcsel(&b, wnv, umax, nv), 1);
      nir_store_var(&b, cur_i_var, nir_bcsel(&b, wni, umax, ni), 1);
      if (mode != PVR_TESS_PREFIX_BLOCK) {
         nir_store_var(&b, base_var, nir_iadd_imm(&b, base, chunk_patches), 1);
         nir_store_var(&b, buf_var, nir_ixor(&b, buf, nir_imm_int(&b, 1U)), 1);
      }
   }
   if (mode != PVR_TESS_PREFIX_BLOCK)
      nir_pop_loop(&b, NULL);

   pvr_tess_store_dw(&b, sh_var, NULL, nir_iadd_imm(&b, lid, w_sh_base),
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
                            pvr_tess_load_dw(&b, sh_var, NULL, nir_imm_int(&b, w_sh_base + k)));
      }
      nir_def *tot_v = nir_load_var(&b, cur_v_var);
      nir_def *tot_i = nir_load_var(&b, cur_i_var);
      if (mode == PVR_TESS_PREFIX_BLOCK) {
         nir_def *blk_addr = pvr_gs_addr_add(
            &b, prefix_blocks_va, nir_imul_imm(&b, wg_id, 16U));
         nir_def *blk4 = nir_vec4(&b, tot_v, tot_i,
                                  nir_b2i32(&b, nir_ine_imm(&b, any_wrap, 0U)),
                                  zero);
         nir_store_global_2x32(&b, blk4, blk_addr,
                               .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);
      } else {
         nir_def *is_ovf = nir_ior(&b,
                                   nir_ine_imm(&b, any_wrap, 0U),
                                   nir_ior(&b,
                                           nir_ult(&b, chunk_vtx_limit, tot_v),
                                           nir_ult(&b, chunk_idx_limit, tot_i)));
         static_assert(offsetof(struct pvr_volcanic_tess_draw_cmd, chunk_patch_end) ==
                          offsetof(struct pvr_volcanic_tess_draw_cmd, chunk_patch_start) + 4U,
                       "chunk_patch_start/end must be contiguous");
         nir_def *cmd4 = nir_vec4(&b, tot_v, tot_i, nir_b2i32(&b, is_ovf), zero);
         nir_store_global_2x32(&b, cmd4, draw_cmd_va,
                               .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);
         /* Reset chunk patch range [0, patch_count) on the GPU ahead of Pass 2 so
          * resubmitting a recorded CB (including after a prior !batch overflow
          * replay mutated bytes 16..23) never needs a host queue drain or memcpy.
          */
         nir_def *cmd_range = nir_vec2(&b, zero, patch_count);
         nir_def *cmd_range_va = pvr_gs_addr_add_imm(
            &b, draw_cmd_va,
            (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd, chunk_patch_start));
         nir_store_global_2x32(&b, cmd_range, cmd_range_va,
                               .write_mask = 0x3, .access = ACCESS_COHERENT, .align_mul = 8);
         /* Publish the final vertex/index count directly into the embedded DCE
          * indirect draw record so guaranteed non-overflowing draws skip CPU
          * readback and queue drains completely. Zero the count if overflowed.
          */
         nir_def *tess_flags =
            pvr_gs_load_u32(&b, params_va,
                            (uint32_t)offsetof(struct pvr_volcanic_tess_params, tess_flags));
         nir_def *is_point =
            nir_ine_imm(&b, nir_iand_imm(&b, tess_flags, PVR_VOLCANIC_TESS_POINT_MODE_BIT), 0U);
         nir_def *hw_cnt = nir_bcsel(&b, is_ovf, zero, nir_bcsel(&b, is_point, tot_v, tot_i));
         nir_def *hw_off = nir_bcsel(
            &b, is_point,
            nir_imm_int(&b, (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd,
                                               hw_draw.ni.vertex_count)),
            nir_imm_int(&b, (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd,
                                               hw_draw.idx.index_count)));
         nir_store_global_2x32(&b, hw_cnt, pvr_gs_addr_add(&b, draw_cmd_va, hw_off),
                               .write_mask = 0x1, .access = ACCESS_COHERENT, .align_mul = 4);
      }
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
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
pvr_tess_build_prefix_pipeline(struct pvr_device *device,
                               void *mem_ctx,
                               struct pvr_volcanic_pipeline **pipeline_out)
{
   return pvr_tess_build_prefix_pipeline_mode(device, mem_ctx,
                                              PVR_TESS_PREFIX_SERIAL,
                                              pipeline_out);
}

static VkResult
pvr_tess_build_prefix_add_pipeline(struct pvr_device *device,
                                   void *mem_ctx,
                                   struct pvr_volcanic_pipeline **pipeline_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t wg = PVR_VOLCANIC_TESS_WORKGROUP_SIZE;
   const uint32_t items = PVR_VOLCANIC_TESS_PREFIX_ITEMS;
   const uint32_t chunk_patches = PVR_VOLCANIC_TESS_PREFIX_BLOCK_PATCHES;

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_prefix_add");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *wg_id = nir_channel(&b, nir_load_workgroup_id(&b), 0);

   nir_push_if(&b, nir_ugt_imm(&b, wg_id, 0U));
   {
      nir_def *prefix_blocks_va =
         pvr_gs_load_u64(&b, params_va,
                         (uint32_t)offsetof(struct pvr_volcanic_tess_params, prefix_blocks_va));
      nir_def *blk_addr =
         pvr_gs_addr_add(&b, prefix_blocks_va, nir_imul_imm(&b, wg_id, 16U));
      nir_def *blk_off = nir_load_global_2x32(
         &b, 2, 32, blk_addr, .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
      nir_def *blk_v = nir_channel(&b, blk_off, 0);
      nir_def *blk_i = nir_channel(&b, blk_off, 1);

      nir_push_if(&b, nir_ine_imm(&b, nir_ior(&b, blk_v, blk_i), 0U));
      {
         nir_def *patch_desc_va =
            pvr_gs_load_u64(&b, params_va,
                            (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_desc_va));
         nir_def *patch_count =
            pvr_gs_load_u32(&b, params_va,
                            (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_count));
         nir_def *p_base = nir_iadd(&b, nir_imul_imm(&b, wg_id, chunk_patches),
                                    nir_imul_imm(&b, lid, items));
         nir_def *pdesc_base = pvr_gs_addr_add(
            &b, patch_desc_va,
            nir_imul_imm(&b, p_base,
                         (uint32_t)sizeof(struct pvr_volcanic_tess_patch_desc)));
         nir_def *zero = nir_imm_int(&b, 0U);
         nir_def *umax = nir_imm_int(&b, UINT32_MAX);

         for (uint32_t j = 0U; j < items; j++) {
            nir_def *p = nir_iadd_imm(&b, p_base, j);
            nir_def *pdesc_addr = pvr_gs_addr_add_imm(
               &b, pdesc_base,
               j * (uint32_t)sizeof(struct pvr_volcanic_tess_patch_desc));
            nir_push_if(&b, nir_ult(&b, p, patch_count));
            {
               nir_def *pd4 = nir_load_global_2x32(
                  &b, 4, 32, pdesc_addr, .align_mul = 16);
               nir_def *lb_v = nir_channel(&b, pd4, 0);
               nir_def *lb_i = nir_channel(&b, pd4, 1);
               nir_def *npts = nir_channel(&b, pd4, 2);
               nir_def *nidx = nir_channel(&b, pd4, 3);
               nir_def *has_pts = nir_ugt_imm(&b, npts, 0U);
               nir_def *has_idx = nir_iand(&b, has_pts, nir_ugt_imm(&b, nidx, 0U));
               nir_def *sv = nir_iadd(&b, lb_v, blk_v);
               nir_def *si = nir_iadd(&b, lb_i, blk_i);
               nir_def *vb_out = nir_bcsel(&b, has_pts,
                                           nir_bcsel(&b, nir_ult(&b, sv, lb_v), umax, sv),
                                           zero);
               nir_def *ib_out = nir_bcsel(&b, has_idx,
                                           nir_bcsel(&b, nir_ult(&b, si, lb_i), umax, si),
                                           zero);
               nir_store_global_2x32(&b, nir_vec2(&b, vb_out, ib_out), pdesc_addr,
                                     .write_mask = 0x3, .access = ACCESS_COHERENT,
                                     .align_mul = 8);
            }
            nir_pop_if(&b, NULL);
         }
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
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
pvr_volcanic_get_tess_prefix_parallel_pipelines(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **block_out,
   struct pvr_volcanic_pipeline **scan_blocks_out,
   struct pvr_volcanic_pipeline **add_out)
{
   *block_out = NULL;
   *scan_blocks_out = NULL;
   *add_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   VkResult res = VK_SUCCESS;
   void *local_ctx = NULL;
   if (!device->volcanic.tess_prefix_block_pipeline ||
       !device->volcanic.tess_prefix_scan_blocks_pipeline ||
       !device->volcanic.tess_prefix_add_pipeline) {
      local_ctx = ralloc_context(NULL);
      if (!local_ctx)
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   if (res == VK_SUCCESS && !device->volcanic.tess_prefix_block_pipeline) {
      struct pvr_volcanic_pipeline *p = NULL;
      res = pvr_tess_build_prefix_pipeline_mode(device, local_ctx,
                                                PVR_TESS_PREFIX_BLOCK, &p);
      if (res == VK_SUCCESS)
         device->volcanic.tess_prefix_block_pipeline = p;
   }
   if (res == VK_SUCCESS && !device->volcanic.tess_prefix_scan_blocks_pipeline) {
      struct pvr_volcanic_pipeline *p = NULL;
      res = pvr_tess_build_prefix_pipeline_mode(device, local_ctx,
                                                PVR_TESS_PREFIX_SCAN_BLOCKS, &p);
      if (res == VK_SUCCESS)
         device->volcanic.tess_prefix_scan_blocks_pipeline = p;
   }
   if (res == VK_SUCCESS && !device->volcanic.tess_prefix_add_pipeline) {
      struct pvr_volcanic_pipeline *p = NULL;
      res = pvr_tess_build_prefix_add_pipeline(device, local_ctx, &p);
      if (res == VK_SUCCESS)
         device->volcanic.tess_prefix_add_pipeline = p;
   }
   if (local_ctx)
      ralloc_free(local_ctx);
   if (res == VK_SUCCESS) {
      *block_out = device->volcanic.tess_prefix_block_pipeline;
      *scan_blocks_out = device->volcanic.tess_prefix_scan_blocks_pipeline;
      *add_out = device->volcanic.tess_prefix_add_pipeline;
   }
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);
   return res;
}

VkResult
pvr_volcanic_get_tess_prefix_pipeline(struct pvr_device *device,
                                      struct pvr_volcanic_pipeline **pipeline_out)
{
   *pipeline_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   struct pvr_volcanic_pipeline *pfx = device->volcanic.tess_prefix_pipeline;
   VkResult res = VK_SUCCESS;
   if (!pfx) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         res = pvr_tess_build_prefix_pipeline(device, local_ctx, &pfx);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.tess_prefix_pipeline = pfx;
      }
   }
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);

   if (res == VK_SUCCESS)
      *pipeline_out = pfx;
   return res;
}

static VkResult
pvr_tess_build_pass_abort_pipeline(struct pvr_device *device,
                                   void *mem_ctx,
                                   struct pvr_volcanic_pipeline **pipeline_out)
{
   static_assert(sizeof(struct pvr_volcanic_tess_pass_abort_params) == 32U,
                 "pass abort header must be 32 bytes");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_params,
                          normal_handle_count) == 4U,
                 "normal_handle_count must be at offset 4");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_params,
                          dce_rdesc_va) == 8U,
                 "dce_rdesc_va must be at offset 8");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_params,
                          normal_rdesc0) == 16U,
                 "normal_rdesc0 must be at offset 16");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_params,
                          abort_rdesc0) == 24U,
                 "abort_rdesc0 must be at offset 24");
   static_assert(sizeof(struct pvr_volcanic_tess_pass_abort_entry) == 16U,
                 "pass abort entry must be 16 bytes");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_entry, draw_cmd_va) == 0U,
                 "draw_cmd_va must be at offset 0");
   static_assert(offsetof(struct pvr_volcanic_tess_pass_abort_entry, hw_cnt_offset) == 8U,
                 "hw_cnt_offset must be at offset 8");

   pco_ctx *ctx = device->pdevice->pco_ctx;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_pass_abort");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 1U;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *draw_count = pvr_gs_load_u32(
      &b, params_va,
      (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params, draw_count));
   nir_def *entries_va = pvr_gs_addr_add_imm(
      &b, params_va, (uint32_t)sizeof(struct pvr_volcanic_tess_pass_abort_params));
   nir_def *zero = nir_imm_int(&b, 0U);

   nir_variable *i_var = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *any_ovf_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "any_ovf");
   nir_store_var(&b, i_var, zero, 1);
   nir_store_var(&b, any_ovf_var, zero, 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, i, draw_count));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *entry_va = pvr_gs_addr_add(&b, entries_va, nir_ishl_imm(&b, i, 4U));
      nir_def *dc_va = pvr_gs_load_u64(&b, entry_va, 0U);
      nir_def *ovf = nir_load_global_2x32(
         &b, 1, 32,
         pvr_gs_addr_add_imm(&b, dc_va,
                             (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd,
                                                overflow)),
         .access = ACCESS_COHERENT, .align_mul = 4);
      nir_store_var(&b, any_ovf_var,
                    nir_ior(&b, nir_load_var(&b, any_ovf_var), ovf), 1);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1U), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *any_ovf = nir_load_var(&b, any_ovf_var);
   nir_def *is_ovf = nir_ine_imm(&b, any_ovf, 0U);
   nir_def *normal_handle_count = pvr_gs_load_u32(
      &b, params_va,
      (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                         normal_handle_count));
   nir_push_if(&b, nir_ine_imm(&b, normal_handle_count, 0U));
   {
      nir_def *rdesc_va = pvr_gs_load_u64(
         &b, params_va,
         (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                            dce_rdesc_va));
      nir_def *norm_lo = pvr_gs_load_u32(
         &b, params_va,
         (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                            normal_rdesc0));
      nir_def *norm_hi = pvr_gs_load_u32(
         &b, params_va,
         (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                            normal_rdesc0) + 4U);
      nir_def *abrt_lo = pvr_gs_load_u32(
         &b, params_va,
         (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                            abort_rdesc0));
      nir_def *abrt_hi = pvr_gs_load_u32(
         &b, params_va,
         (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_params,
                            abort_rdesc0) + 4U);
      nir_def *sel_lo = nir_bcsel(&b, is_ovf, abrt_lo, norm_lo);
      nir_def *sel_hi = nir_bcsel(&b, is_ovf, abrt_hi, norm_hi);
      nir_def *sel_hcnt = nir_bcsel(&b, is_ovf, nir_imm_int(&b, 1U),
                                    normal_handle_count);
      nir_store_global_2x32(&b, sel_lo, rdesc_va,
                            .write_mask = 0x1, .access = ACCESS_COHERENT,
                            .align_mul = 4);
      nir_store_global_2x32(&b, sel_hi, pvr_gs_addr_add_imm(&b, rdesc_va, 4U),
                            .write_mask = 0x1, .access = ACCESS_COHERENT,
                            .align_mul = 4);
      nir_store_global_2x32(&b, sel_hcnt,
                            pvr_gs_addr_add_imm(&b, rdesc_va, 40U),
                            .write_mask = 0x1, .access = ACCESS_COHERENT,
                            .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   nir_push_if(&b, is_ovf);
   {
      nir_store_var(&b, i_var, zero, 1);
      nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, i_var);
         nir_push_if(&b, nir_uge(&b, i, draw_count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         nir_def *entry_va = pvr_gs_addr_add(&b, entries_va, nir_ishl_imm(&b, i, 4U));
         nir_def *dc_va = pvr_gs_load_u64(&b, entry_va, 0U);
         nir_def *hw_off = pvr_gs_load_u32(
            &b, entry_va,
            (uint32_t)offsetof(struct pvr_volcanic_tess_pass_abort_entry,
                               hw_cnt_offset));
         nir_store_global_2x32(&b, zero, pvr_gs_addr_add(&b, dc_va, hw_off),
                               .write_mask = 0x1, .access = ACCESS_COHERENT,
                               .align_mul = 4);
         nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1U), 1);
      }
      nir_pop_loop(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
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
pvr_volcanic_get_tess_pass_abort_pipeline(
   struct pvr_device *device,
   struct pvr_volcanic_pipeline **pipeline_out)
{
   *pipeline_out = NULL;

   simple_mtx_lock(&device->volcanic.tess_gen_mtx);
   struct pvr_volcanic_pipeline *abort_pipe =
      device->volcanic.tess_pass_abort_pipeline;
   VkResult res = VK_SUCCESS;
   if (!abort_pipe) {
      void *local_ctx = ralloc_context(NULL);
      if (!local_ctx) {
         res = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      } else {
         res = pvr_tess_build_pass_abort_pipeline(device, local_ctx, &abort_pipe);
         ralloc_free(local_ctx);
         if (res == VK_SUCCESS)
            device->volcanic.tess_pass_abort_pipeline = abort_pipe;
      }
   }
   simple_mtx_unlock(&device->volcanic.tess_gen_mtx);

   if (res == VK_SUCCESS)
      *pipeline_out = abort_pipe;
   return res;
}

static void
pvr_tess_copy_to_patch(nir_builder *b,
                       nir_deref_instr *sh_var,
                       nir_def *src_dw,
                       nir_def *patch_va,
                       nir_def *dst_dw,
                       unsigned count)
{
   nir_def *chans[4];
   for (unsigned c = 0U; c < count; c++)
      chans[c] = pvr_tess_load_dw(b, sh_var, NULL, nir_iadd_imm(b, src_dw, c));
   pvr_tess_store_dw(b, NULL, patch_va, dst_dw, nir_vec(b, chans, count));
}

struct pvr_tess_tcs_access {
   uint32_t input_cps; /* Input control points which can be read, 32 if unknown. */
   bool reads_outputs; /* Other than the tessellation levels. */
   bool indirect;
};

static struct pvr_tess_tcs_access
pvr_tess_gather_tcs_access(nir_shader *vs, nir_shader *tcs, uint32_t tcs_out_cp)
{
   /* Never skip vertices whose shader has side effects. */
   struct pvr_tess_tcs_access access = {
      .input_cps = vs->info.writes_memory ? 32U : 1U,
   };

   nir_foreach_block (block, nir_shader_get_entrypoint(tcs)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         const nir_src *vertex = NULL;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input:
         case nir_intrinsic_load_per_vertex_output:
            vertex = &intr->src[0];
            break;
         case nir_intrinsic_store_per_vertex_output:
            vertex = &intr->src[1];
            break;
         case nir_intrinsic_load_output:
         case nir_intrinsic_store_output:
            break;
         default:
            continue;
         }

         const gl_varying_slot loc = nir_intrinsic_io_semantics(intr).location;
         if (intr->intrinsic == nir_intrinsic_load_per_vertex_output ||
             (intr->intrinsic == nir_intrinsic_load_output &&
              loc != VARYING_SLOT_TESS_LEVEL_OUTER && loc != VARYING_SLOT_TESS_LEVEL_INNER))
            access.reads_outputs = true;

         if (!nir_src_is_const(*nir_get_io_offset_src(intr)))
            access.indirect = true;
         if (!vertex)
            continue;

         uint32_t cps = 32U;
         if (nir_src_is_const(*vertex)) {
            cps = MIN2(nir_src_as_uint(*vertex), 31U) + 1U;
         } else {
            nir_intrinsic_instr *id = nir_src_as_intrinsic(*vertex);
            if (id && id->intrinsic == nir_intrinsic_load_invocation_id)
               cps = tcs_out_cp;
            else
               access.indirect = true;
         }
         if (intr->intrinsic == nir_intrinsic_load_per_vertex_input)
            access.input_cps = MAX2(access.input_cps, cps);
      }
   }
   return access;
}

/* Run as many patches per workgroup as possible. A workgroup occupies a USC
 * slot of its own, which would otherwise only use one lane for each output
 * control point.
 */
static VkResult
pvr_tess_build_pass1_cs(struct pvr_device *device,
                        struct pvr_volcanic_pipeline *pipeline,
                        nir_shader *vs_nir,
                        nir_shader *tcs_nir,
                        const struct pvr_gs_slot_table *vs_to_tcs,
                        const struct pvr_gs_slot_table *tcs_vtx_out,
                        const struct pvr_gs_slot_table *tcs_patch_out,
                        uint32_t tcs_out_cp,
                        uint32_t tess_domain,
                        uint32_t tess_spacing,
                        bool point_mode,
                        bool vs_robust,
                        bool tcs_robust,
                        const VkAllocationCallbacks *allocator,
                        void *mem_ctx)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const struct pvr_tess_tcs_access access =
      pvr_tess_gather_tcs_access(vs_nir, tcs_nir, tcs_out_cp);
   const uint32_t vs_ring_dw = access.input_cps * vs_to_tcs->total_dwords;
   const uint32_t tcs_vtx_dw = tcs_out_cp * tcs_vtx_out->total_dwords;
   const uint32_t tcs_patch_dw = tcs_patch_out->total_dwords;
   const uint32_t tess_lvl_dw = 6U;
   const uint32_t patch_stride_dw = MAX2(tcs_vtx_dw + tcs_patch_dw, 4U);

   /* A patch which only needs one lane doesn't share anything. */
   const bool use_temps =
      tcs_out_cp == 1U && access.input_cps == 1U && !access.indirect;
   /* Write outputs to their buffer right away unless the TCS reads them. */
   const bool use_global_tcs = !use_temps &&
      (!access.reads_outputs ||
       (tcs_vtx_dw + tcs_patch_dw + tess_lvl_dw) * 4U > PVR_TESS_MAX_SHARED_BYTES);
   const uint32_t tcs_sh_dw = use_global_tcs ? 0U : tcs_vtx_dw + tcs_patch_dw;
   const bool use_global_vs = !use_temps &&
      (vs_ring_dw + tcs_sh_dw + tess_lvl_dw) * 4U > PVR_TESS_MAX_SHARED_BYTES;
   pipeline->graphics.tess_use_global_vs = use_global_vs;

   const uint32_t tcs_vtx_sh_base = use_global_vs ? 0U : vs_ring_dw;
   const uint32_t tcs_patch_sh_base = tcs_vtx_sh_base + tcs_vtx_dw;
   const uint32_t tess_lvl_sh_base = tcs_vtx_sh_base + tcs_sh_dw;
   const uint32_t total_sh_dw = ALIGN_POT(tess_lvl_sh_base + tess_lvl_dw, 4U);

   uint32_t group_patches = PVR_VOLCANIC_TESS_WORKGROUP_SIZE / tcs_out_cp;
   if (!use_temps) {
      /* Don't move shared memory out of the Common Store for more patches. */
      const uint32_t local_patches = pco_volcanic_shmem_budget(ctx) / (total_sh_dw * 4U);
      group_patches = MIN2(group_patches,
                           local_patches ? local_patches
                                         : PVR_TESS_MAX_SHARED_BYTES / (total_sh_dw * 4U));
   }
   /* Subgroups must not contain several patches. */
   if (vs_nir->info.uses_wide_subgroup_intrinsics ||
       tcs_nir->info.uses_wide_subgroup_intrinsics)
      group_patches = 1U;

   const nir_variable_mode sh_mode = use_temps ? nir_var_shader_temp : nir_var_mem_shared;
   const struct glsl_type *sh_arr_t =
      glsl_array_type(glsl_array_type(glsl_uint_type(), total_sh_dw, 4U),
                      use_temps ? 1U : group_patches, total_sh_dw * 4U);

   nir_variable *vs_placeholder =
      nir_variable_create(vs_nir, sh_mode, sh_arr_t, "vs_tcs_sh");
   nir_function_impl *vs_impl = nir_shader_get_entrypoint(vs_nir);
   nir_function *vs_fn = vs_impl->function;
   vs_fn->is_entrypoint = false;
   nir_parameter vs_param_specs[9] = {
      { .num_components = 2, .bit_size = 32 }, /* 0: params_va */
      { .num_components = 1, .bit_size = 32 }, /* 1: v_idx */
      { .num_components = 1, .bit_size = 32 }, /* 2: base_v */
      { .num_components = 1, .bit_size = 32 }, /* 3: inst_idx */
      { .num_components = 1, .bit_size = 32 }, /* 4: first_inst */
      { .num_components = 1, .bit_size = 32 }, /* 5: draw_id */
      { .num_components = 1, .bit_size = 32 }, /* 6: k_idx */
      { .num_components = 2, .bit_size = 32 }, /* 7: vs_global_va */
      { .num_components = 1, .bit_size = 32 }, /* 8: sh_patch */
   };
   vs_fn->num_params = ARRAY_SIZE(vs_param_specs);
   vs_fn->params = ralloc_array(vs_nir, nir_parameter, vs_fn->num_params);
   memcpy(vs_fn->params, vs_param_specs, sizeof(vs_param_specs));

   {
      nir_builder vb = nir_builder_at(nir_before_impl(vs_impl));
      struct pvr_gs_vs_rewrite_ctx rctx = {
         .pipeline = pipeline,
         .vs_to_gs = vs_to_tcs,
         .vs_out_var = use_global_vs ? NULL : vs_placeholder,
         .vs_out_patch = nir_load_param(&vb, 8),
         .vs_out_global_va = use_global_vs ? nir_load_param(&vb, 7) : NULL,
         .params_va = nir_load_param(&vb, 0),
         .vbos_param_off = (uint32_t)offsetof(struct pvr_volcanic_tess_params, vbos),
         .v_idx = nir_load_param(&vb, 1),
         .base_v = nir_load_param(&vb, 2),
         .inst_idx = nir_load_param(&vb, 3),
         .first_inst = nir_load_param(&vb, 4),
         .draw_id = nir_load_param(&vb, 5),
         .k_idx = nir_load_param(&vb, 6),
      };
      struct util_dynarray vs_intrs = UTIL_DYNARRAY_INIT;
      pvr_gs_coalesce_vs_load_inputs(vs_impl);
      pvr_gs_collect_intrinsics(vs_impl, &vs_intrs);
      util_dynarray_foreach (&vs_intrs, nir_intrinsic_instr *, intr_ptr) {
         pvr_gs_rewrite_vs_intrinsics(&vb, *intr_ptr, &rctx);
      }
      util_dynarray_fini(&vs_intrs);
      nir_progress(true, vs_impl, nir_metadata_none);
   }

   nir_variable *tcs_placeholder =
      nir_variable_create(tcs_nir, sh_mode, sh_arr_t, "tcs_sh");
   nir_function_impl *tcs_impl = nir_shader_get_entrypoint(tcs_nir);
   nir_function *tcs_fn = tcs_impl->function;
   tcs_fn->is_entrypoint = false;
   nir_parameter tcs_param_specs[9] = {
      { .num_components = 1, .bit_size = 32 }, /* 0: lid */
      { .num_components = 1, .bit_size = 32 }, /* 1: prim_id */
      { .num_components = 1, .bit_size = 32 }, /* 2: inst_id */
      { .num_components = 1, .bit_size = 32 }, /* 3: first_inst */
      { .num_components = 1, .bit_size = 32 }, /* 4: patch_cp */
      { .num_components = 1, .bit_size = 32 }, /* 5: draw_id */
      { .num_components = 2, .bit_size = 32 }, /* 6: vs_global_va */
      { .num_components = 2, .bit_size = 32 }, /* 7: tcs_global_va */
      { .num_components = 1, .bit_size = 32 }, /* 8: sh_patch */
   };
   tcs_fn->num_params = ARRAY_SIZE(tcs_param_specs);
   tcs_fn->params = ralloc_array(tcs_nir, nir_parameter, tcs_fn->num_params);
   memcpy(tcs_fn->params, tcs_param_specs, sizeof(tcs_param_specs));

   {
      nir_builder tb = nir_builder_at(nir_before_impl(tcs_impl));
      struct pvr_tess_tcs_rewrite_ctx tctx = {
         .vs_to_tcs = vs_to_tcs,
         .tcs_vtx_out = tcs_vtx_out,
         .tcs_patch_out = tcs_patch_out,
         .sh_var = nir_build_deref_array(&tb, nir_build_deref_var(&tb, tcs_placeholder),
                                         nir_load_param(&tb, 8)),
         .vs_global_va = use_global_vs ? nir_load_param(&tb, 6) : NULL,
         .tcs_global_va = use_global_tcs ? nir_load_param(&tb, 7) : NULL,
         .input_cps = access.input_cps,
         .tcs_vtx_sh_base = use_global_tcs ? tcs_vtx_dw : tcs_vtx_sh_base,
         .tcs_patch_sh_base = tcs_patch_sh_base,
         .tess_lvl_sh_base = tess_lvl_sh_base,
         .use_global_tcs = use_global_tcs,
         .lid = nir_load_param(&tb, 0),
         .prim_id = nir_load_param(&tb, 1),
         .inst_id = nir_load_param(&tb, 2),
         .first_inst = nir_load_param(&tb, 3),
         .patch_cp = nir_load_param(&tb, 4),
         .draw_id = nir_load_param(&tb, 5),
      };
      struct util_dynarray tcs_intrs = UTIL_DYNARRAY_INIT;
      pvr_gs_collect_intrinsics(tcs_impl, &tcs_intrs);
      util_dynarray_foreach (&tcs_intrs, nir_intrinsic_instr *, intr_ptr) {
         pvr_tess_rewrite_tcs_intrinsics(&tb, *intr_ptr, &tctx);
      }
      util_dynarray_fini(&tcs_intrs);
      nir_progress(true, tcs_impl, nir_metadata_none);
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_p1");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.api_subgroup_size = tcs_nir->info.api_subgroup_size;
   b.shader->info.workgroup_size[0] = group_patches * tcs_out_cp;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;
   b.shader->info.shared_size = 0U;

   nir_variable *cs_var = nir_variable_create(b.shader, sh_mode, sh_arr_t, "tess_sh");

   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);
   nir_def *patch_idx = nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *sh_patch = nir_imm_int(&b, 0);
   if (group_patches > 1U) {
      nir_def *group_patch = nir_udiv_imm(&b, lid, tcs_out_cp);
      lid = nir_umod_imm(&b, lid, tcs_out_cp);
      patch_idx = nir_iadd(&b, nir_imul_imm(&b, patch_idx, group_patches), group_patch);
      if (!use_temps)
         sh_patch = group_patch;
   }
   nir_deref_instr *cs_sh_var =
      nir_build_deref_array(&b, nir_build_deref_var(&b, cs_var), sh_patch);

   nir_def *patch_desc_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_desc_va));
   nir_def *patch_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_count));
   nir_def *prims_per_inst =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, prims_per_instance));
   nir_def *patch_cp =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_cp));
   nir_def *first_v =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, first_vertex_or_index));
   nir_def *vertex_offset =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, vertex_offset));
   nir_def *first_inst =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, first_instance));
   nir_def *index_type =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, index_type));
   nir_def *prim_restart =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, prim_restart));
   nir_def *index_count =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, index_count));
   nir_def *draw_id =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, draw_id));
   nir_def *index_buf_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, index_buf_va));
   nir_def *vs_scratch_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, vs_scratch_va));
   nir_def *patch_buf_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_buf_va));

   nir_def *inst_idx = nir_udiv(&b, patch_idx, nir_umax(&b, prims_per_inst, nir_imm_int(&b, 1U)));
   nir_def *prim_idx = nir_isub(&b, patch_idx, nir_imul(&b, inst_idx, prims_per_inst));
   nir_def *base_v = nir_bcsel(&b, nir_ine_imm(&b, index_type, 0U), vertex_offset, first_v);

   nir_def *vs_patch_va = pvr_gs_addr_add(
      &b, vs_scratch_va, nir_imul_imm(&b, patch_idx, vs_ring_dw * 4U));
   nir_def *tcs_patch_va = pvr_gs_addr_add(
      &b, patch_buf_va, nir_imul_imm(&b, patch_idx, patch_stride_dw * 4U));

   /* Zero-initialize shared tessellation levels before pre-TCS barrier. */
   nir_push_if(&b, nir_ieq_imm(&b, lid, 0U));
   for (uint32_t i = 0U; i < 6U; i++)
      pvr_tess_store_dw(&b, cs_sh_var, NULL, nir_imm_int(&b, tess_lvl_sh_base + i),
                        nir_imm_int(&b, 0U));
   nir_pop_if(&b, NULL);

   /* Run VS across the input vertices which the TCS reads, strided over
    * lid .. patch_cp.
    */
   nir_push_if(&b, nir_ult(&b, patch_idx, patch_count));
   {
      nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "tess_k");
      nir_store_var(&b, k_var, lid, 1);

      struct hash_table *vs_remap = _mesa_pointer_hash_table_create(mem_ctx);
      _mesa_hash_table_insert(vs_remap, vs_placeholder, cs_var);

      const bool loop = access.input_cps > tcs_out_cp;
      nir_def *vs_count = nir_umin_imm(&b, patch_cp, access.input_cps);
      if (loop)
         nir_push_loop(&b);
      else
         nir_push_if(&b, nir_ult(&b, lid, vs_count));
      {
         nir_def *k = nir_load_var(&b, k_var);
         if (loop) {
            nir_push_if(&b, nir_uge(&b, k, vs_count));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);
         }

         nir_def *raw_idx = nir_iadd(&b, nir_imul(&b, prim_idx, patch_cp), k);
         nir_variable *valid_var = nir_local_variable_create(b.impl, glsl_bool_type(), "vs_valid");
         nir_store_var(&b, valid_var, nir_imm_true(&b), 1);
         nir_def *v_idx = pvr_gs_fetch_vertex_index(&b, raw_idx, first_v, vertex_offset,
                                                    index_buf_va, index_type, prim_restart,
                                                    index_count, valid_var);

         nir_def *vs_args[9] = {
            params_va, v_idx, base_v, inst_idx, first_inst, draw_id, k, vs_patch_va,
            sh_patch,
         };
         nir_inline_function_impl(&b, vs_impl, vs_args, vs_remap);

         if (loop)
            nir_store_var(&b, k_var, nir_iadd_imm(&b, k, tcs_out_cp), 1);
      }
      if (loop)
         nir_pop_loop(&b, NULL);
      else
         nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* Uniform workgroup barrier separating VS outputs from TCS reads. */
   if (!use_temps) {
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared | (use_global_vs ? nir_var_mem_global : 0U));
   }

   /* Run TCS invocation `lid`. */
   nir_push_if(&b, nir_ult(&b, patch_idx, patch_count));
   {
      struct hash_table *tcs_remap = _mesa_pointer_hash_table_create(mem_ctx);
      _mesa_hash_table_insert(tcs_remap, tcs_placeholder, cs_var);
      nir_def *tcs_args[9] = {
         lid, nir_iadd(&b, prim_idx, pvr_gs_load_u32(
                 &b, params_va, offsetof(struct pvr_volcanic_tess_params, first_patch))),
         inst_idx, first_inst, patch_cp, draw_id, vs_patch_va, tcs_patch_va, sh_patch,
      };
      nir_inline_function_impl(&b, tcs_impl, tcs_args, tcs_remap);
   }
   nir_pop_if(&b, NULL);

   /* Uniform post-TCS barrier before flushing shared outputs and counting tessellation. */
   if (!use_temps) {
      nir_barrier(&b,
                  .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared | (use_global_tcs ? nir_var_mem_global : 0U));
   }

   nir_push_if(&b, nir_ult(&b, patch_idx, patch_count));
   {
      if (!use_global_tcs) {
         /* Thread `lid` flushes its output control point's per-vertex varyings. */
         nir_def *vtx_dw = nir_imul_imm(&b, lid, tcs_vtx_out->total_dwords);
         for (uint32_t d = 0U; d < tcs_vtx_out->total_dwords; d += 4U) {
            pvr_tess_copy_to_patch(&b, cs_sh_var, nir_iadd_imm(&b, vtx_dw, tcs_vtx_sh_base + d),
                                   tcs_patch_va, nir_iadd_imm(&b, vtx_dw, d),
                                   MIN2(tcs_vtx_out->total_dwords - d, 4U));
         }

         /* Distribute the per-patch TCS outputs over all threads. */
         for (uint32_t d = 0U; d < tcs_patch_dw; d += 4U) {
            nir_push_if(&b, nir_ieq_imm(&b, lid, d / 4U % tcs_out_cp));
            pvr_tess_copy_to_patch(&b, cs_sh_var, nir_imm_int(&b, tcs_patch_sh_base + d),
                                   tcs_patch_va, nir_imm_int(&b, tcs_vtx_dw + d),
                                   MIN2(tcs_patch_dw - d, 4U));
            nir_pop_if(&b, NULL);
         }
      }

      /* Thread 0 computes counts, allocates chunk space, and writes patch_desc. */
      nir_push_if(&b, nir_ieq_imm(&b, lid, 0U));
      {
         nir_def *o_c[4];
         for (uint32_t i = 0U; i < 4U; i++) {
            o_c[i] = pvr_tess_load_dw(&b, cs_sh_var, NULL,
                                      nir_imm_int(&b, tess_lvl_sh_base + i));
         }
         nir_def *i_c[2];
         for (uint32_t i = 0U; i < 2U; i++) {
            i_c[i] = pvr_tess_load_dw(&b, cs_sh_var, NULL,
                                      nir_imm_int(&b, tess_lvl_sh_base + 4U + i));
         }
         nir_def *outer_vec = nir_vec(&b, o_c, 4U);
         nir_def *inner_vec = nir_vec(&b, i_c, 2U);

         nir_def *counts = pco_tess_count(&b, outer_vec, inner_vec,
                                          nir_imm_int(&b, tess_domain),
                                          nir_imm_int(&b, tess_spacing),
                                          nir_imm_int(&b, point_mode ? 1U : 0U));
         nir_def *num_pts = nir_channel(&b, counts, 0);
         nir_def *num_idx = nir_channel(&b, counts, 1);

         /* Record per-patch counts here; the deterministic prefix-sum pass
          * assigns submission-order vtx_base/idx_base and totals before Pass 2.
          */
         nir_def *zero = nir_imm_int(&b, 0U);
         nir_def *pdesc_addr = pvr_gs_addr_add(
            &b, patch_desc_va,
            nir_imul_imm(&b, patch_idx, (uint32_t)sizeof(struct pvr_volcanic_tess_patch_desc)));
         nir_def *hdr4 = nir_vec4(&b, zero, zero, num_pts, num_idx);
         nir_store_global_2x32(&b, hdr4, pdesc_addr,
                               .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);
         nir_store_global_2x32(
            &b, outer_vec,
            pvr_gs_addr_add_imm(&b, pdesc_addr,
                                (uint32_t)offsetof(struct pvr_volcanic_tess_patch_desc, outer)),
            .write_mask = 0xf, .access = ACCESS_COHERENT, .align_mul = 16);
         nir_store_global_2x32(
            &b, inner_vec,
            pvr_gs_addr_add_imm(&b, pdesc_addr,
                                (uint32_t)offsetof(struct pvr_volcanic_tess_patch_desc, inner)),
            .write_mask = 0x3, .access = ACCESS_COHERENT, .align_mul = 8);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
   b.shader->num_uniforms = MAX2(vs_nir->num_uniforms, tcs_nir->num_uniforms);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .robust_buffer_access = vs_robust || tcs_robust,
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, pipeline->layout,
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
      b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, allocator, mem_ctx,
      &pipeline->graphics.tcs_cs_pipeline);
}

/* A vertex cache miss may evaluate the same domain point again. Admit only
 * local arithmetic and patch reads, never resources, subgroup operations or
 * externally visible side effects. The template's patch numbers are relative
 * to a chunk, so system values such as PrimitiveId also stay on the CS path.
 */
static bool
pvr_tess_can_eval_vs(nir_shader *tes)
{
   if (tes->xfb_info && tes->xfb_info->output_count)
      return false;

   nir_foreach_block (block, nir_shader_get_entrypoint(tes)) {
      nir_foreach_instr (instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu:
         case nir_instr_type_load_const:
         case nir_instr_type_deref:
         case nir_instr_type_phi:
         case nir_instr_type_jump:
         case nir_instr_type_undef:
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_deref:
            case nir_intrinsic_store_deref:
               if (!nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_function_temp))
                  return false;
               break;
            case nir_intrinsic_load_tess_coord_xy:
            case nir_intrinsic_load_tess_coord:
            case nir_intrinsic_load_patch_vertices_in:
            case nir_intrinsic_load_per_vertex_input:
            case nir_intrinsic_store_output:
               break;
            default:
               return false;
            }
            break;
         }
         default:
            return false;
         }
      }
   }
   return true;
}

static nir_shader *
pvr_tess_build_eval_vs(pco_ctx *ctx, nir_function_impl *impl, nir_variable *placeholder,
                       const struct pvr_gs_slot_table *outputs,
                       unsigned patch_stride_dw, void *mem_ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_eval_vs");
   ralloc_steal(mem_ctx, b.shader);
   const nir_shader *tes = impl->function->shader;
   b.shader->info.clip_distance_array_size = tes->info.clip_distance_array_size;
   b.shader->info.cull_distance_array_size = tes->info.cull_distance_array_size;
   b.shader->info.float_controls_execution_mode = tes->info.float_controls_execution_mode;

   /* Both inputs are immutable for this graphics job. Pass their addresses
    * directly in shared registers to avoid a dependent parameter fetch.
    */
   nir_def *coords = pvr_gs_load_va_preamble(&b, 0);
   nir_def *patches = pvr_gs_load_va_preamble(&b, 2);
   nir_def *addr = pvr_gs_addr_add(&b, coords, nir_ishl_imm(&b, nir_load_vertex_id(&b), 4));
   nir_def *coord = nir_load_global_2x32(&b, 4, 32, addr,
                                         .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
   /* The general generator emits a zero stride and an absolute patch ID. */
   nir_def *offset = nir_imul(&b, nir_channel(&b, coord, 3), nir_load_instance_id(&b));
   nir_def *id = nir_iadd(&b, nir_channel(&b, coord, 2), offset);
   nir_def *patch = pvr_gs_addr_add(&b, patches, nir_imul_imm(&b, id, patch_stride_dw * 4));
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *zero2 = nir_vec2(&b, zero, zero);
   nir_def *args[] = { patch, zero2, nir_channels(&b, coord, 3), zero, zero, zero2 };
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_temp,
                                            placeholder->type, "tes_out");
   struct hash_table *remap = _mesa_pointer_hash_table_create(mem_ctx);
   _mesa_hash_table_insert(remap, placeholder, out);
   nir_deref_instr *arr = nir_build_deref_var(&b, out);
   for (unsigned d = 0; d < outputs->total_dwords; d++)
      nir_store_deref(&b, nir_build_deref_array_imm(&b, arr, d), zero, 1);
   nir_inline_function_impl(&b, impl, args, remap);
   for (unsigned i = 0; i < outputs->count; i++) {
      const struct pvr_gs_slot_info *slot = &outputs->slots[i];
      nir_variable *var = nir_variable_create(b.shader, nir_var_shader_out,
         glsl_vector_type(slot->base_type, slot->comps), NULL);
      var->data.location = slot->location;
      var->data.interpolation = slot->interp;
      nir_def *values[4];
      for (unsigned c = 0; c < slot->comps; c++)
         values[c] = nir_load_deref(&b, nir_build_deref_array_imm(&b, arr, slot->offset_dw + c));
      nir_store_var(&b, var, nir_vec(&b, values, slot->comps), BITFIELD_MASK(slot->comps));
      b.shader->info.outputs_written |= BITFIELD64_BIT(slot->location);
   }
   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
   return b.shader;
}

static VkResult
pvr_tess_build_pass3(struct pvr_device *device,
                     struct pvr_volcanic_pipeline *pipeline,
                     nir_shader *tes_nir,
                     const struct pvr_gs_slot_table *tcs_vtx_out,
                     const struct pvr_gs_slot_table *tcs_patch_out,
                     const struct pvr_gs_slot_table *tes_out,
                     uint32_t tcs_out_cp,
                     bool tes_robust,
                     const VkAllocationCallbacks *allocator,
                     void *mem_ctx,
                     nir_shader **eval_vs)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const struct glsl_type *vtx_arr_t =
      glsl_array_type(glsl_uint_type(), tes_out->total_dwords, 4U);
   nir_variable *tes_placeholder =
      nir_variable_create(tes_nir, nir_var_shader_temp, vtx_arr_t, "tes_out_tmp");

   nir_function_impl *tes_impl = nir_shader_get_entrypoint(tes_nir);
   nir_function *tes_fn = tes_impl->function;
   tes_fn->is_entrypoint = false;
   nir_parameter tes_param_specs[6] = {
      { .num_components = 2, .bit_size = 32 }, /* 0: patch_ptr_va */
      { .num_components = 2, .bit_size = 32 }, /* 1: pdesc_addr */
      { .num_components = 2, .bit_size = 32 }, /* 2: tess_coord_xy */
      { .num_components = 1, .bit_size = 32 }, /* 3: prim_id */
      { .num_components = 1, .bit_size = 32 }, /* 4: inst_id */
      { .num_components = 2, .bit_size = 32 }, /* 5: first_inst_draw_id */
   };
   tes_fn->num_params = ARRAY_SIZE(tes_param_specs);
   tes_fn->params = ralloc_array(tes_nir, nir_parameter, tes_fn->num_params);
   memcpy(tes_fn->params, tes_param_specs, sizeof(tes_param_specs));

   {
      nir_builder eb = nir_builder_at(nir_before_impl(tes_impl));
      nir_def *fi_di = nir_load_param(&eb, 5);
      struct pvr_tess_tes_rewrite_ctx ectx = {
         .tcs_vtx_out = tcs_vtx_out,
         .tcs_patch_out = tcs_patch_out,
         .tes_out = tes_out,
         .tcs_out_cp = tcs_out_cp,
         .tes_out_var = tes_placeholder,
         .eval_vs = pipeline->graphics.tess_eval_vs,
         .patch_ptr_va = nir_load_param(&eb, 0),
         .pdesc_addr = nir_load_param(&eb, 1),
         .tess_coord_xy = nir_load_param(&eb, 2),
         .prim_id = nir_load_param(&eb, 3),
         .inst_id = nir_load_param(&eb, 4),
         .first_inst = nir_channel(&eb, fi_di, 0),
         .draw_id = nir_channel(&eb, fi_di, 1),
      };
      struct util_dynarray tes_intrs = UTIL_DYNARRAY_INIT;
      pvr_gs_collect_intrinsics(tes_impl, &tes_intrs);
      util_dynarray_foreach (&tes_intrs, nir_intrinsic_instr *, intr_ptr) {
         pvr_tess_rewrite_tes_intrinsics(&eb, *intr_ptr, &ectx);
      }
      util_dynarray_fini(&tes_intrs);
      nir_progress(true, tes_impl, nir_metadata_none);
   }

   const uint32_t patch_stride_dw =
      MAX2(tcs_out_cp * tcs_vtx_out->total_dwords + tcs_patch_out->total_dwords, 4U);
   if (pipeline->graphics.tess_eval_vs) {
      *eval_vs = pvr_tess_build_eval_vs(ctx, tes_impl, tes_placeholder, tes_out,
                                         patch_stride_dw, mem_ctx);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_p3_tes");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.api_subgroup_size = tes_nir->info.api_subgroup_size;
   b.shader->info.workgroup_size[0] = PVR_VOLCANIC_TESS_WORKGROUP_SIZE;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;

   nir_variable *cs_tes_out_var =
      nir_variable_create(b.shader, nir_var_shader_temp, vtx_arr_t, "cs_tes_out");

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);

   nir_def *draw_cmd_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, draw_cmd_va));
   nir_def *patch_desc_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_desc_va));
   nir_def *tess_coord_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, tess_coord_va));
   nir_def *patch_buf_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, patch_buf_va));
   nir_def *tes_vbo_va =
      pvr_gs_load_u64(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, tes_vbo_va));

   nir_def *prims_per_inst =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, prims_per_instance));
   nir_def *first_inst =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, first_instance));
   nir_def *draw_id =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, draw_id));
   nir_def *tes_threads =
      pvr_gs_load_u32(&b, params_va, (uint32_t)offsetof(struct pvr_volcanic_tess_params, tes_threads));

   nir_def *vtx_count =
      pvr_gs_load_u32(&b, draw_cmd_va, (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd, vtx_count));
   nir_def *overflow =
      pvr_gs_load_u32(&b, draw_cmd_va, (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd, overflow));
   nir_def *cpu_chunk_mode =
      pvr_gs_load_u32(&b, draw_cmd_va, (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd, cpu_chunk_mode));

   nir_def *skip = nir_iand(&b, nir_ine_imm(&b, overflow, 0U), nir_ieq_imm(&b, cpu_chunk_mode, 0U));

   nir_push_if(&b, nir_inot(&b, skip));
   {
      nir_variable *vid_var = nir_local_variable_create(b.impl, glsl_uint_type(), "tes_vid");
      nir_store_var(&b, vid_var, gid, 1);

      struct hash_table *tes_remap = _mesa_pointer_hash_table_create(mem_ctx);
      _mesa_hash_table_insert(tes_remap, tes_placeholder, cs_tes_out_var);

      nir_push_loop(&b);
      {
         nir_def *vid = nir_load_var(&b, vid_var);
         nir_push_if(&b, nir_uge(&b, vid, vtx_count));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);

         /* With power-of-two spacing the 16.16 generator coordinates are
          * exact binary fractions. Reconstruct them in parallel, rather than
          * serially generating and reloading a 16-byte record per vertex.
          */
         const unsigned level = pipeline->graphics.tess_grid_level;
         nir_def *grid_uv = NULL, *grid_patch = NULL;
         if (level) {
            nir_push_if(&b, pvr_tess_is_grid(&b, params_va));
            const unsigned edge = level + 1;
            grid_patch = nir_udiv_imm(&b, vid, edge * edge);
            nir_def *local = nir_isub(&b, vid, nir_imul_imm(&b, grid_patch, edge * edge));
            nir_def *y = nir_udiv_imm(&b, local, edge);
            nir_def *x = nir_isub(&b, local, nir_imul_imm(&b, y, edge));
            grid_uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, x, y)), 1.0f / level);
            nir_push_else(&b, NULL);
         }
         nir_def *coord_addr = pvr_gs_addr_add(&b, tess_coord_va, nir_ishl_imm(&b, vid, 4U));
         nir_def *coord3 = nir_load_global_2x32(&b, 3, 32, coord_addr,
                                                .access = ACCESS_NON_WRITEABLE, .align_mul = 16);
         nir_def *uv = nir_channels(&b, coord3, 0x3);
         nir_def *patch_idx = nir_channel(&b, coord3, 2);
         if (level) {
            nir_pop_if(&b, NULL);
            uv = nir_if_phi(&b, grid_uv, uv);
            patch_idx = nir_if_phi(&b, grid_patch, patch_idx);
         }

         nir_def *inst_idx = nir_udiv(&b, patch_idx, nir_umax(&b, prims_per_inst, nir_imm_int(&b, 1U)));
         nir_def *prim_idx = nir_isub(&b, patch_idx, nir_imul(&b, inst_idx, prims_per_inst));
         nir_def *patch_ptr_va = pvr_gs_addr_add(
            &b, patch_buf_va, nir_imul_imm(&b, patch_idx, patch_stride_dw * 4U));
         nir_def *pdesc_addr = pvr_gs_addr_add(
            &b, patch_desc_va,
            nir_imul_imm(&b, patch_idx, (uint32_t)sizeof(struct pvr_volcanic_tess_patch_desc)));

         nir_deref_instr *arr_d = nir_build_deref_var(&b, cs_tes_out_var);
         for (uint32_t d = 0U; d < tes_out->total_dwords; d++) {
            nir_store_deref(&b, nir_build_deref_array_imm(&b, arr_d, d),
                            nir_imm_int(&b, 0U), 1);
         }

         nir_def *tes_args[6] = {
            patch_ptr_va, pdesc_addr, uv,
            nir_iadd(&b, prim_idx, pvr_gs_load_u32(
               &b, params_va, offsetof(struct pvr_volcanic_tess_params, first_patch))),
            inst_idx,
            nir_vec2(&b, first_inst, draw_id),
         };
         nir_inline_function_impl(&b, tes_impl, tes_args, tes_remap);

         nir_def *dst_addr = pvr_gs_addr_add(
            &b, tes_vbo_va, nir_imul_imm(&b, vid, tes_out->total_dwords * 4U));
         /* The post-TES fetch consumes contiguous slots. Export full DMA
          * bursts, without padding the last vertex or overrunning its tail.
          */
         for (uint32_t d = 0; d < tes_out->total_dwords; d += 4) {
            nir_def *values[4];
            const unsigned n = MIN2(4U, tes_out->total_dwords - d);
            for (unsigned c = 0; c < n; c++)
               values[c] = nir_load_deref(&b, nir_build_deref_array_imm(&b, arr_d, d + c));
            nir_store_global_2x32(&b, nir_vec(&b, values, n),
                                  pvr_gs_addr_add_imm(&b, dst_addr, d * 4U),
                                  .write_mask = BITFIELD_MASK(n),
                                  .access = ACCESS_COHERENT, .align_mul = 4);
         }

         nir_store_var(&b, vid_var, nir_iadd(&b, vid, tes_threads), 1);
      }
      nir_pop_loop(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
   b.shader->num_uniforms = tes_nir->num_uniforms;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .robust_buffer_access = tes_robust,
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, pipeline->layout, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
      b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, allocator, mem_ctx,
      &pipeline->graphics.tes_cs_pipeline);
}

static VkResult
pvr_tess_build_pass4_gs_cs(struct pvr_device *device,
                           struct pvr_volcanic_pipeline *pipeline,
                           nir_shader *gs_nir,
                           const struct pvr_gs_slot_table *tes_out,
                           const struct pvr_gs_slot_table *gs_out,
                           uint32_t k_verts,
                           bool point_mode,
                           bool gs_robust,
                           const VkAllocationCallbacks *allocator,
                           void *mem_ctx)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;
   const uint32_t invocations = MAX2(gs_nir->info.gs.invocations, 1U);

   const struct glsl_type *gs_in_arr_t =
      glsl_array_type(glsl_uint_type(), k_verts * tes_out->total_dwords, 4U);
   nir_variable *gs_placeholder =
      nir_variable_create(gs_nir, nir_var_shader_temp, gs_in_arr_t, "tes_gs_in");

   nir_function_impl *gs_impl = nir_shader_get_entrypoint(gs_nir);
   const bool reads_primitive_id =
      pvr_gs_lower_body(gs_impl, gs_placeholder, tes_out, gs_out, pipeline);

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  pco_ctx_nir_options(ctx),
                                                  "pvr_volcanic_tess_p4_gs");
   ralloc_steal(mem_ctx, b.shader);
   b.shader->info.internal = false;
   b.shader->info.api_subgroup_size = gs_nir->info.api_subgroup_size;
   b.shader->info.workgroup_size[0] = PVR_VOLCANIC_TESS_WORKGROUP_SIZE;
   b.shader->info.workgroup_size[1] = 1U;
   b.shader->info.workgroup_size[2] = 1U;

   nir_variable *cs_in_var =
      nir_variable_create(b.shader, nir_var_shader_temp, gs_in_arr_t, "cs_tes_gs_in");

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *params_va = pvr_gs_load_va_preamble(&b, PVR_VOLCANIC_GS_PARAMS_SH_START);

   nir_def *tess_ibo_va =
      pvr_gs_load_u64(&b, params_va, offsetof(struct pvr_volcanic_gs_params, index_buf_va));
   nir_def *tes_vbo_va =
      pvr_gs_load_u64(&b, params_va, offsetof(struct pvr_volcanic_gs_params, tes_vbo_va));
   nir_def *coord_va = NULL, *patches_per_instance = NULL;
   if (reads_primitive_id) {
      coord_va = pvr_gs_load_u64(
         &b, params_va, offsetof(struct pvr_volcanic_gs_params, tess_coord_va));
      patches_per_instance = pvr_gs_load_u32(
         &b, params_va, offsetof(struct pvr_volcanic_gs_params, prim_count));
   }
   nir_def *p_start =
      pvr_gs_load_u32(&b, params_va, offsetof(struct pvr_volcanic_gs_params, first_prim));
   nir_def *slots =
      pvr_gs_load_u32(&b, params_va, offsetof(struct pvr_volcanic_gs_params, slot_count));

   nir_push_if(&b, nir_ult(&b, gid, slots));
   {
      struct hash_table *gs_remap = _mesa_pointer_hash_table_create(mem_ctx);
      _mesa_hash_table_insert(gs_remap, gs_placeholder, cs_in_var);

      nir_def *inv_id = invocations > 1U ? nir_umod_imm(&b, gid, invocations) : nir_imm_int(&b, 0U);
      nir_def *pi = invocations > 1U ? nir_udiv_imm(&b, gid, invocations) : gid;
      nir_def *prim_id = nir_iadd(&b, p_start, pi);
      nir_def *patch_id = nir_imm_int(&b, 0);

      nir_deref_instr *arr_d = nir_build_deref_var(&b, cs_in_var);
      for (uint32_t k = 0U; k < k_verts; k++) {
         nir_def *vid = point_mode
            ? prim_id
            : nir_load_global_2x32(
                 &b, 1, 32,
                 pvr_gs_addr_add(&b, tess_ibo_va,
                                 nir_ishl_imm(&b, nir_iadd_imm(&b, nir_imul_imm(&b, prim_id, k_verts), k), 2U)),
                 .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
         /* After TES, PrimitiveId identifies the patch, not the
          * generated primitive. All its vertices share the same patch
          * index in the tessellator's (u, v, patch, pad) records.
          */
         if (k == 0 && reads_primitive_id) {
            nir_def *addr = pvr_gs_addr_add(&b, coord_va, nir_ishl_imm(&b, vid, 4));
            nir_def *patch = nir_load_global_2x32(
               &b, 1, 32, pvr_gs_addr_add_imm(&b, addr, 8U),
               .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
            nir_def *first_patch = pvr_gs_load_u32(
               &b, params_va, offsetof(struct pvr_volcanic_gs_params, first_patch));
            patch_id = nir_iadd(&b, first_patch, nir_umod(&b, patch, patches_per_instance));
         }
         nir_def *vtx_addr = pvr_gs_addr_add(
            &b, tes_vbo_va, nir_imul_imm(&b, vid, tes_out->total_dwords * 4U));
         for (uint32_t d = 0U; d < tes_out->total_dwords; d++) {
            nir_def *val = nir_load_global_2x32(
               &b, 1, 32, pvr_gs_addr_add_imm(&b, vtx_addr, d * 4U),
               .access = ACCESS_NON_WRITEABLE, .align_mul = 4);
            nir_store_deref(
               &b,
               nir_build_deref_array_imm(&b, arr_d, k * tes_out->total_dwords + d),
               val, 1);
         }
      }

      nir_def *gs_args[] = { patch_id, inv_id, gid, params_va };
      nir_inline_function_impl(&b, gs_impl, gs_args, gs_remap);
   }
   nir_pop_if(&b, NULL);

   nir_index_ssa_defs(b.impl);
   nir_progress(true, b.impl, nir_metadata_none);
   pvr_tess_lower_temp_vars(b.shader);
   b.shader->num_uniforms = gs_nir->num_uniforms;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   pco_data cs_data = {
      .common = {
         .robust_buffer_access = gs_robust,
         .preamble = {
            .start = 0U,
            .count = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
         },
         .shareds = PVR_VOLCANIC_GS_PARAMS_SH_START + 2U,
      },
   };
   return pvr_volcanic_compile_compute_nir_ex(
      device, pipeline->layout, VK_SHADER_STAGE_GEOMETRY_BIT,
      b.shader, cs_data,
      PVR_VOLCANIC_GS_PARAMS_SH_START, 2U, allocator, mem_ctx,
      &pipeline->graphics.gs_cs_pipeline);
}

VkResult
pvr_volcanic_build_tess_shaders(struct pvr_device *device,
                              struct pvr_volcanic_pipeline *pipeline,
                              const VkGraphicsPipelineCreateInfo *info,
                              nir_shader *vs_nir,
                              nir_shader *tcs_nir,
                              nir_shader *tes_nir,
                              nir_shader *gs_nir,
                              nir_shader *fs_nir,
                              bool vs_robust,
                              bool tcs_robust,
                              bool tes_robust,
                              bool gs_robust,
                              const VkAllocationCallbacks *allocator,
                              void *mem_ctx,
                              nir_shader **post_tess_vs_out,
                              pco_data *post_tess_vs_data_out)
{
   pco_ctx *ctx = device->pdevice->pco_ctx;

   const uint32_t tcs_out_cp = tcs_nir->info.tess.tcs_vertices_out
      ? tcs_nir->info.tess.tcs_vertices_out
      : tes_nir->info.tess.tcs_vertices_out;
   if (tcs_out_cp == 0U || tcs_out_cp > 32U) {
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "pvr/volcanic: invalid TCS output control point count %u",
                       tcs_out_cp);
   }

   const enum tess_primitive_mode prim_mode =
      tes_nir->info.tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED
         ? tes_nir->info.tess._primitive_mode
         : tcs_nir->info.tess._primitive_mode;
   uint32_t tess_domain;
   if (prim_mode == TESS_PRIMITIVE_TRIANGLES) {
      tess_domain = 0U;
   } else if (prim_mode == TESS_PRIMITIVE_QUADS) {
      tess_domain = 1U;
   } else if (prim_mode == TESS_PRIMITIVE_ISOLINES) {
      tess_domain = 2U;
   } else {
      return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                       "pvr/volcanic: unsupported tessellation primitive mode %u",
                       prim_mode);
   }

   const enum gl_tess_spacing gl_spacing =
      tes_nir->info.tess.spacing != TESS_SPACING_UNSPECIFIED
         ? tes_nir->info.tess.spacing
         : tcs_nir->info.tess.spacing;
   uint32_t tess_spacing = 0U;
   if (gl_spacing == TESS_SPACING_FRACTIONAL_ODD)
      tess_spacing = 1U;
   else if (gl_spacing == TESS_SPACING_FRACTIONAL_EVEN)
      tess_spacing = 2U;

   const bool ccw = tes_nir->info.tess.ccw || tcs_nir->info.tess.ccw;
   const bool point_mode = tes_nir->info.tess.point_mode || tcs_nir->info.tess.point_mode;

   uint32_t gs_k_verts = point_mode ? 1U : (tess_domain == 2U ? 2U : 3U);
   VkPrimitiveTopology final_topo =
      point_mode ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                 : (tess_domain == 2U ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                      : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   VkPrimitiveTopology gs_out_topo = final_topo;
   if (gs_nir) {
      const uint32_t in_k = pvr_gs_input_prim_verts(gs_nir->info.gs.input_primitive);
      if (in_k != gs_k_verts ||
          !pvr_gs_output_prim_info(gs_nir->info.gs.output_primitive,
                                   &gs_out_topo, &pipeline->graphics.gs_out_verts_per_prim)) {
         return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                          "pvr/volcanic: unsupported TES+GS primitive layout (in=%u out=%u)",
                          gs_nir->info.gs.input_primitive,
                          gs_nir->info.gs.output_primitive);
      }
      final_topo = gs_out_topo;
   }

   nir_shader *final_nir = gs_nir ? gs_nir : tes_nir;

   /* Preprocess TES (IO lowering + tess_coord Z) and TCS/GS IO. */
   pvr_tess_preprocess_stage_io(tcs_nir, false);
   NIR_PASS(_, tcs_nir, nir_lower_vars_to_ssa);
   /* Run only exact passes before interval analysis; nir_opt_algebraic can
    * fold 0.0 * x -> 0.0 under default fast-math flags, breaking NaN/+Inf
    * fail-closed soundness in pvr_tess_max_level().
    */
   bool tcs_progress;
   unsigned tcs_opt_iter = 0U;
   do {
      tcs_progress = false;
      NIR_PASS(tcs_progress, tcs_nir, nir_opt_copy_prop);
      NIR_PASS(tcs_progress, tcs_nir, nir_opt_constant_folding);
      NIR_PASS(tcs_progress, tcs_nir, nir_opt_dce);
   } while (tcs_progress && ++tcs_opt_iter < 8U);
   if (tess_domain == 1 && !tess_spacing && !point_mode && !gs_nir)
      pipeline->graphics.tess_grid_level = pvr_tess_grid_level(tcs_nir);
   pipeline->graphics.tess_max_level = pvr_tess_max_level(tcs_nir, tess_domain);
   pvr_tess_preprocess_stage_io(tes_nir, true);
   NIR_PASS(_, tes_nir, nir_lower_tess_coord_z, tess_domain == 0U);
   if (gs_nir)
      pvr_tess_preprocess_stage_io(gs_nir, true);

   /* Extract XFB metadata after IO lowering and before dead variable removal. */
   if (!final_nir->xfb_info)
      nir_gather_xfb_info_from_intrinsics(final_nir);

   /* Build slot tables across VS -> TCS -> TES [-> GS] -> FS. */
   struct pvr_gs_slot_table vs_to_tcs;
   struct pvr_gs_slot_table tcs_vtx_out;
   struct pvr_gs_slot_table tcs_patch_out;
   struct pvr_gs_slot_table tes_out;
   struct pvr_gs_slot_table gs_out;

   pvr_gs_collect_slots_from_shader_inputs(tcs_nir, &vs_to_tcs, true, false);
   pvr_tess_collect_stage_slots_union(tcs_nir, tes_nir, false, &tcs_vtx_out);
   pvr_tess_collect_stage_slots_union(tcs_nir, tes_nir, true, &tcs_patch_out);

   if (gs_nir) {
      pvr_gs_collect_slots_from_shader_inputs(gs_nir, &tes_out, true, false);
      pvr_gs_collect_slots_from_shader_outputs(gs_nir, &gs_out, false);
      if (fs_nir) {
         nir_foreach_shader_in_variable (var, fs_nir) {
            if (var->data.location == VARYING_SLOT_PRIMITIVE_ID ||
                var->data.location >= VARYING_SLOT_VAR0 ||
                var->data.location == VARYING_SLOT_COL0 ||
                var->data.location == VARYING_SLOT_COL1) {
               const struct glsl_type *ft = var->type;
               unsigned slots = glsl_count_attribute_slots(ft, false);
               enum glsl_base_type bt = glsl_get_base_type(glsl_without_array(ft));
               if (bt != GLSL_TYPE_INT && bt != GLSL_TYPE_UINT)
                  bt = GLSL_TYPE_FLOAT;
               if (slots <= 1U) {
                  uint8_t comps = (uint8_t)CLAMP(var->data.location_frac + glsl_get_components(ft), 1U, 4U);
                  pvr_gs_add_slot(&gs_out, var->data.location, comps, bt, var->data.interpolation);
               } else {
                  for (unsigned s = 0U; s < slots; s++)
                     pvr_gs_add_slot(&gs_out, var->data.location + s, 4U, bt, var->data.interpolation);
               }
            }
         }
         pvr_gs_finalize_slot_table(&gs_out);
      }
      pvr_gs_prune_dead_output_slots(
         &gs_out, fs_nir, gs_nir,
         pvr_volcanic_pre_rast_preserve_outputs(pipeline, fs_nir));
   } else {
      pvr_gs_collect_slots_from_shader_outputs(tes_nir, &tes_out, false);
      if (fs_nir) {
         nir_foreach_shader_in_variable (var, fs_nir) {
            if (var->data.location >= VARYING_SLOT_VAR0 ||
                var->data.location == VARYING_SLOT_COL0 ||
                var->data.location == VARYING_SLOT_COL1) {
               const struct glsl_type *ft = var->type;
               unsigned slots = glsl_count_attribute_slots(ft, false);
               enum glsl_base_type bt = glsl_get_base_type(glsl_without_array(ft));
               if (bt != GLSL_TYPE_INT && bt != GLSL_TYPE_UINT)
                  bt = GLSL_TYPE_FLOAT;
               if (slots <= 1U) {
                  uint8_t comps = (uint8_t)CLAMP(var->data.location_frac + glsl_get_components(ft), 1U, 4U);
                  pvr_gs_add_slot(&tes_out, var->data.location, comps, bt, var->data.interpolation);
               } else {
                  for (unsigned s = 0U; s < slots; s++)
                     pvr_gs_add_slot(&tes_out, var->data.location + s, 4U, bt, var->data.interpolation);
               }
            }
         }
         /* Replay primitives are not patches. Export the same per-instance
          * patch ID that a TES load would see, including the chunk offset.
          * Like an explicit load, this selects the full TES evaluation path.
          */
         if (nir_find_variable_with_location(fs_nir, nir_var_shader_in,
                                             VARYING_SLOT_PRIMITIVE_ID)) {
            pvr_gs_add_slot(&tes_out, VARYING_SLOT_PRIMITIVE_ID, 1,
                            GLSL_TYPE_UINT, INTERP_MODE_FLAT);
            nir_builder b = nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(tes_nir)));
            nir_store_output(&b, nir_load_primitive_id(&b), nir_imm_int(&b, 0),
                             .src_type = nir_type_uint32,
                             .io_semantics.location = VARYING_SLOT_PRIMITIVE_ID,
                             .io_semantics.num_slots = 1);
         }
         pvr_gs_finalize_slot_table(&tes_out);
      }
      pvr_gs_prune_dead_output_slots(
         &tes_out, fs_nir, tes_nir,
         pvr_volcanic_pre_rast_preserve_outputs(pipeline, fs_nir));
   }

   NIR_PASS(_, tcs_nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   NIR_PASS(_, tes_nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   if (gs_nir) {
      NIR_PASS(_, gs_nir, nir_remove_dead_variables,
               nir_var_shader_in | nir_var_shader_out, NULL);
   }

   /* Preprocess VS + unpack PVI vertex attribute formats. */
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
   pvr_tess_preprocess_stage_io(vs_nir, true);
   pco_lower_vertex_inputs(vs_nir, &vs_pvi_data);
   NIR_PASS(_, vs_nir, nir_opt_dce);

   pipeline->graphics.tess_has_gs = gs_nir != NULL;
   pipeline->graphics.tess_eval_vs = !pipeline->graphics.tess_grid_level &&
      tess_domain == 1 && !tess_spacing && !point_mode && !gs_nir &&
      pvr_tess_can_eval_vs(tes_nir);

   /* Build Pass 1 (VS+TCS), Pass 2 (TessGen), Pass 3 (TES), and optional Pass 4 (GS). */
   VkResult res = pvr_tess_build_pass1_cs(
      device, pipeline, vs_nir, tcs_nir, &vs_to_tcs, &tcs_vtx_out, &tcs_patch_out,
      tcs_out_cp, tess_domain, tess_spacing, point_mode, vs_robust, tcs_robust,
      allocator, mem_ctx);
   if (res != VK_SUCCESS)
      return res;

   res = pvr_volcanic_get_tess_gen_pipeline(
      device, tess_domain, &pipeline->graphics.tess_gen_pipeline);
   if (res != VK_SUCCESS)
      return res;

   nir_shader *post_vs = NULL;
   res = pvr_tess_build_pass3(
      device, pipeline, tes_nir, &tcs_vtx_out, &tcs_patch_out, &tes_out,
      tcs_out_cp, tes_robust, allocator, mem_ctx, &post_vs);
   if (res != VK_SUCCESS)
      return res;

   const struct pvr_gs_slot_table *final_out_tbl = gs_nir ? &gs_out : &tes_out;
   if (gs_nir) {
      res = pvr_tess_build_pass4_gs_cs(
         device, pipeline, gs_nir, &tes_out, &gs_out,
         gs_k_verts, point_mode, gs_robust, allocator, mem_ctx);
      if (res != VK_SUCCESS)
         return res;
   }

   const bool has_xfb =
      !gs_nir && final_nir->xfb_info &&
      (final_nir->xfb_info->streams_written & BITFIELD_BIT(0)) &&
      final_nir->xfb_info->output_count > 0U;
   const uint32_t out_va_sh_start = has_xfb ? PVR_VOLCANIC_XFB_SH_COUNT : 0U;
   if (!post_vs)
      post_vs = pvr_gs_build_post_gs_vs(ctx, pipeline, final_out_tbl, final_nir,
                                        mem_ctx, out_va_sh_start);
   if (has_xfb)
      pvr_gs_copy_stream0_xfb_info(post_vs, final_nir);

   pipeline->graphics.is_tess = true;
   pipeline->graphics.tess_domain = (uint8_t)tess_domain;
   pipeline->graphics.tess_spacing = (uint8_t)tess_spacing;
   pipeline->graphics.tess_ccw = ccw;
   pipeline->graphics.tess_point_mode = point_mode;
   pipeline->graphics.tess_tcs_out_cp = (uint8_t)tcs_out_cp;

   uint32_t static_cp = pipeline->graphics.tess_patch_cp_static;
   if (info && info->pTessellationState &&
       info->pTessellationState->patchControlPoints)
      static_cp = info->pTessellationState->patchControlPoints;
   if (!static_cp)
      static_cp = 1U;
   pipeline->graphics.tess_patch_cp_static = (uint8_t)CLAMP(static_cp, 1U, 32U);

   uint32_t domain_origin = pipeline->graphics.tess_domain_origin_static;
   if (info && info->pTessellationState) {
      const VkPipelineTessellationDomainOriginStateCreateInfo *do_info =
         vk_find_struct_const(
            info->pTessellationState->pNext,
            PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO);
      if (do_info)
         domain_origin = do_info->domainOrigin;
   }
   pipeline->graphics.tess_domain_origin_static = (uint8_t)domain_origin;

   pipeline->graphics.tess_vs_out_dwords = vs_to_tcs.total_dwords;
   pipeline->graphics.tess_vtx_out_dwords = tcs_vtx_out.total_dwords;
   pipeline->graphics.tess_patch_out_dwords = tcs_patch_out.total_dwords;
   pipeline->graphics.tess_patch_stride_dw =
      MAX2(tcs_out_cp * tcs_vtx_out.total_dwords + tcs_patch_out.total_dwords, 4U);
   pipeline->graphics.tess_tes_out_dwords = tes_out.total_dwords;

   pipeline->graphics.topology = final_topo;
   pipeline->graphics.vs_gs_out_va_start = out_va_sh_start;
   pipeline->graphics.vs_gs_out_va_count = pipeline->graphics.tess_eval_vs ? 4U : 2U;

   if (gs_nir) {
      const uint32_t invocations = MAX2(gs_nir->info.gs.invocations, 1U);
      pipeline->graphics.gs_input_topology =
         point_mode ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                    : (tess_domain == 2U ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                         : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
      pipeline->graphics.gs_output_topology = gs_out_topo;
      pipeline->graphics.gs_invocations = invocations;
      pipeline->graphics.gs_out_dwords = gs_out.total_dwords;
   } else {
      pipeline->graphics.gs_out_dwords = tes_out.total_dwords;
   }

   memset(post_tess_vs_data_out, 0, sizeof(*post_tess_vs_data_out));
   post_tess_vs_data_out->common.robust_buffer_access = final_nir == gs_nir ? gs_robust : tes_robust;
   post_tess_vs_data_out->common.preamble = (pco_range){
      .start = 0U,
      .count = out_va_sh_start + pipeline->graphics.vs_gs_out_va_count,
   };
   post_tess_vs_data_out->common.shareds = post_tess_vs_data_out->common.preamble.count;
   *post_tess_vs_out = post_vs;
   return VK_SUCCESS;
}
