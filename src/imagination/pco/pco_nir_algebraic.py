# Copyright © 2025 Imagination Technologies Ltd.
# SPDX-License-Identifier: MIT

import argparse
import sys
import math
import struct

def f32(x):
   return struct.unpack('<f', struct.pack('<f', x))[0]

a = 'a'
b = 'b'
c = 'c'

lower_algebraic = []
lower_algebraic_late = []

def lowered_fround_even(src):
   abs_src = ('fabs', src)
   ffloor_temp = ('ffloor', abs_src)
   ffract_temp = ('ffract', abs_src)

   ceil_temp = ('fadd', ffloor_temp, 1.0)
   even_temp = ('fmul', ffloor_temp, 0.5)

   even_ffract_temp = ('ffract', even_temp)

   ishalf_temp = ('feq', ffract_temp, 0.5)
   ffract_temp = ('bcsel', ishalf_temp, even_ffract_temp, ffract_temp)

   lesshalf_temp = ('flt', ffract_temp, 0.5)
   result_temp = ('bcsel', lesshalf_temp, ffloor_temp, ceil_temp)

   res = ('fcopysign_pco', result_temp, src)
   return res

lower_algebraic.append((('fround_even', a), lowered_fround_even(a)))

# Since fceil/ffloor preserve signed-zero, this ftrunc lowering does so too.
lower_ftrunc = [
    (('ftrunc', a) , ('bcsel', ('flt', a, 0.0), ('fceil', a), ('ffloor', a)))
]      

lower_algebraic.extend(lower_ftrunc)

# Vectorizing adjacent memory accesses can split a dword into halfwords
# before rebuilding the original value.
lower_algebraic.append((
   ('ior', ('u2u32', ('u2u16', 'a@32')), ('iand', a, 0xffff0000)),
   a,
))

# Bring the constant byte displacement outside dword alignment. Adjacent
# packed fields then have a common base for load/store vectorization.
displacement = ('iadd', 'c', 'd')
lower_algebraic.append((
   ('iand@32', ('iadd', ('iadd', a, '#c'), ('iadd', b, '#d')), -4),
   ('iadd', ('iand', ('iadd', ('iadd', a, b), ('iand', displacement, 3)), -4),
            ('iand', displacement, -4)),
))

# A word shift only consumes the low five bits of the amount.
lower_algebraic_late.append((
   ('ushr@32', a, ('iadd', b, 'c(is_unsigned_multiple_of_32)')),
   ('ushr', a, b),
))

# Put the selected byte at the sign bit before the arithmetic shift. A
# byte-aligned right shift can select bits 0, 8, 16 or 24. A following shift
# by eight can be merged when the first shift selects a halfword, so it
# never shifts the byte out of the word.
opt_volcanic_packed = []
for offset in (16, 48):
   # Both displacements toggle bit 4. For halfword-aligned b, -b == b mod 32.
   shifted = ('ushr@32', a, ('iadd', 'b(is_unsigned_multiple_of_16)', offset))
   opt_volcanic_packed.extend([
      (('i2f32', ('u2u8', ('ushr', shifted, 8))),
       ('i2f32', ('ishr', ('ishl', a, b), 24))),
      (('i2f32', ('u2u8', shifted)),
       ('i2f32', ('ishr', ('ishl', a, ('iadd', b, 8)), 24))),
   ])

opt_volcanic_packed.append(
   (('i2f32', ('u2u8', ('ushr@32', ('ushr', a, 'b(is_unsigned_multiple_of_16)'), 8))),
    ('i2f32', ('ishr', ('ishl', a, ('iadd', b, 16)), 24))),
)

for byte in range(1, 4):
   aligned = a if byte == 3 else ('ishl', a, 24 - 8 * byte)
   opt_volcanic_packed.append((
      ('i2f32', ('u2u8', ('ushr@32', a, 8 * byte))),
      ('i2f32', ('ishr', aligned, 24)),
   ))

opt_volcanic_packed += [
   (('i2f32', ('u2u8', ('ushr@32', a, 'b(is_unsigned_multiple_of_8)'))),
    ('i2f32', ('ishr', ('ishl', a, ('iadd', 24, ('ineg', b))), 24))),
   # Bytes occupy a full USC register. Expose the signed conversion before
   # scheduling so unpacking can follow a burst load and feed each FMA in turn.
   (('i2f32', ('u2u8', 'a@32')),
    ('i2f32', ('ishr', ('ishl', a, 24), 24))),
]

# Selecting a packed halfword uses only the low five shift-count bits.
# A stride of 272 bits (34 bytes) is equivalent to a stride of 16 here.
opt_volcanic_packed.append((
   ('ushr@32', a, ('imul(is_used_once)', b, 272)),
   ('ushr', a, ('ishl', b, 4)),
))

# The unrolled tile index adds multiples of 32 to the same lane.
opt_volcanic_packed.append((
   ('iand@32', ('iadd', a, 'b(is_unsigned_multiple_of_32)'), 31),
   ('iand', a, 31),
))

# Select the unsigned difference once, rather than selecting each result
# of a multiply-add with the same conditional factor.
opt_volcanic_int = [(
   ('bcsel@32', ('ult', a, b),
    ('imad(is_used_once)', 'c', ('iadd', b, ('ineg', a)), 'd'), 'd'),
   ('imad', 'c', ('usub_sat', b, a), 'd'),
)]

# FMOVC returns the number if one source of an fmin or fmax is a NaN, so remove
# the checks which pco_nir_lower_alu and the shaders add for it. This runs late to
# keep the results of the other optimizations, fmul and fadd fusing in particular,
# the same as with the checks.
opt_volcanic_minmax = [
   (('fcsel_gt@32', a, a, 0.0), ('fmax(preserve_nan_inf_sz)', a, 0.0)),
]

for op in ('fmin', 'fmax'):
   for src in (a, ('fneg', a), ('fabs', a), ('fneg', ('fabs', a))):
      opt_volcanic_minmax.append(
         (('bcsel@32', ('fneu', a, a), b, (op, src, b)), (op + '(preserve_nan_inf)', src, b)))

# Volcanic fsat(NaN) returns +0.0 and FMOVC returns the non-NaN operand, so
# fold surviving NClamp/NMax/NMin NaN-guard selects around fsat and affine
# consumers of fsat. NMax(NMin(a, 1.0), 0.0) lowers to two FMOVCs without a
# predicate compare.
opt_volcanic_minmax.extend([
   (('bcsel@32', ('fneu', a, a), 1.0, ('fsat', a)),
    ('fmax(preserve_nan_inf)', ('fmin(preserve_nan_inf)', a, 1.0), 0.0)),
   (('bcsel@32', ('fneu', a, a), 0.0, ('fsat', a)),
    ('fsat', a)),
   (('bcsel@32', ('fneu', a, a), '#b(const_in_unit)', ('fsat', ('fmax', a, b))),
    ('fsat', ('fmax(preserve_nan_inf)', a, b))),
   (('bcsel@32', ('fneu', a, a), 0.0, ('fmul', ('fsat', a), '#b(const_finite_nonneg)')),
    ('fmul', ('fsat', a), b)),
   (('bcsel@32', ('fneu', a, a), '#b(const_finite_not_negzero)', ('fadd', ('fsat', a), b)),
    ('fadd', ('fsat', a), b)),
   (('bcsel@32', ('fneu', a, a), '#c(const_finite_not_negzero)', ('ffma', ('fsat', a), '#b(const_finite)', c)),
    ('ffma', ('fsat', a), b, c)),
   # fmin(a, 1.0) returns 1.0 on NaN and fmax(a, 0.0) returns +0.0 on NaN, so
   # fold surviving NaN-guard selects around fmul(fmin(a, 1.0), b) and
   # fadd(fmax(a, 0.0), b) with matching finite constants.
   (('bcsel@32', ('fneu', a, a), '#b(const_finite)', ('fmul', ('fmin', a, 1.0), b)),
    ('fmul', ('fmin(preserve_nan_inf_sz)', a, 1.0), b)),
   (('bcsel@32', ('fneu', a, a), '#b(const_finite_not_negzero)', ('fadd', ('fmax', a, 0.0), b)),
    ('fadd', ('fmax(preserve_nan_inf)', a, 0.0), b)),
   # When a NaN-guard select around fsat(a) multiplies by a constant that
   # equals the NaN fallback value at a=1.0, replace fsat(a) with explicit
   # fmax(fmin(a, 1.0), 0.0) so NaN returns 1.0 without a predicate compare.
   # General ffma(fsat(a), #b, #c) cases are handled by
   # fold_volcanic_fsat_nan_guards() in pco_nir.c while preserving fp_math_ctrl.
   (('bcsel@32', ('fneu', a, a), '#b(const_finite_not_negzero)', ('fmul', ('fsat', a), b)),
    ('fmul', ('fmax(preserve_nan_inf)', ('fmin(preserve_nan_inf)', a, 1.0), 0.0), b)),
])

# Fold clamp(a, +0.0, 1.0) into fsat after the NaN checks are removed so
# FADD/FMUL/FMAD producers can absorb .sat directly (or emit one FADD.sat).
# fmax(a, +0.0) returns +0.0 on NaN and -0.0, matching fsat; skip when FP32
# denormals must be preserved since FOP .sat flushes denormals to zero.
opt_volcanic_minmax.append((
   ('fmin@32', ('fmax', a, 0.0), 1.0),
   ('fsat', a),
   '!(info->float_controls_execution_mode & FLOAT_CONTROLS_DENORM_PRESERVE_FP32)',
))

# Non-negative producers (fexp2, fabs, a*a) can never be negative or -0.0, and
# for NaN fmin(NaN, b) returns b >= +0.0 on Volcanic FMOVC, so the outer
# fmax(..., 0.0) is bit-exact redundant for all IEEE-754 float32 inputs.
for nonneg_s, nonneg_r in (
   (('fexp2', a), ('fexp2', a)),
   (('fabs', a), ('fabs', a)),
   (('fmul', a, a), ('fmul', a, a)),
   (('fsat', a), ('fsat', a)),
   (('fmax', a, '#c(const_finite_nonneg)'), ('fmax(preserve_nan_inf)', a, c)),
):
   opt_volcanic_minmax.append((
      ('fmax@32', ('fmin', nonneg_s, '#b(const_finite_nonneg)'), 0.0),
      ('fmin(preserve_nan_inf)', nonneg_r, b),
   ))

opt_volcanic_minmax.extend([
   (('bcsel@32', ('fneu', a, a), 0.0, ('fmin', ('fsat', a), '#b(const_finite_nonneg)')),
    ('fmin(preserve_nan_inf)', ('fsat', a), b)),
   (('ior@32', ('iand', a, b), ('iand', ('inot', a), 'c')),
    ('bitfield_select', a, b, 'c')),
   (('fmax@32', ('fsat', a), 0.0), ('fsat', a)),
   (('fmin@32', ('fsat', a), 1.0), ('fsat', a)),
   # Finite non-zero constant bounds in false arm: NaN makes flt/fge false and
   # selects #b, matching Volcanic FMOVC fmin/fmax(NaN, #b) == #b; non-zero #b
   # avoids signed-zero tie-breaking ambiguity.
   (('bcsel@32', ('flt', a, '#b(const_finite_nonzero)'), a, b),
    ('fmin(preserve_nan_inf)', a, b)),
   (('bcsel@32', ('flt', '#b(const_finite_nonzero)', a), a, b),
    ('fmax(preserve_nan_inf)', a, b)),
   (('bcsel@32', ('fge', a, '#b(const_finite_nonzero)'), a, b),
    ('fmax(preserve_nan_inf)', a, b)),
   (('bcsel@32', ('fge', '#b(const_finite_nonzero)', a), a, b),
    ('fmin(preserve_nan_inf)', a, b)),
])

# Share the workgroup and lane bases across accesses with different constant
# displacements. Run after imad formation to retain the common base.
opt_volcanic_shared_offsets = [
   (('uadd64_32', a, b, ('imad', 'c', '#d', ('imad', 'e', '#f', '#g'))),
    ('uadd64_32', a, b, ('iadd', ('imad', 'e', 'f', ('imul', 'c', 'd')), 'g'))),
]

lower_insert_extract = [
   (('insert_u8', 'a@32', b), ('bitfield_insert', 0, a, ('imul', b, 8), 8)),
   (('insert_u16', 'a@32', b), ('bitfield_insert', 0, a, ('imul', b, 16), 16)),

   (('extract_u8', 'a@32', b), ('ubitfield_extract', a, ('imul', b, 8), 8)),
   (('extract_i8', 'a@32', b), ('ibitfield_extract', a, ('imul', b, 8), 8)),

   (('extract_u16', 'a@32', b), ('ubitfield_extract', a, ('imul', b, 16), 16)),
   (('extract_i16', 'a@32', b), ('ibitfield_extract', a, ('imul', b, 16), 16)),
]

lower_algebraic_late.extend(lower_insert_extract)

# Recombine a block-relative index with its lane offset after imad formation.
# Integer arithmetic wraps at 32 bits, including when the subtraction borrows.
lower_algebraic_late.append((
   ('iadd@32', ('imad(is_used_once)', a, b, ('iadd', 'c', ('ineg', 'd'))), 'd'),
   ('imad', a, b, 'c'),
))

lower_b2b = [
   (('b2b32', a), ('ineg', ('b2i32', a))),
   (('b2b1', a), ('ine', a, 0)),
]

lower_algebraic.extend(lower_b2b)

lower_scmp = [
   # Float comparisons + bool conversions.
   (('b2f32', ('flt', a, b)), ('slt', a, 'b@32'), '!options->lower_scmp'),
   (('b2f32', ('fge', a, b)), ('sge', a, 'b@32'), '!options->lower_scmp'),
   (('b2f32', ('feq', a, b)), ('seq', a, 'b@32'), '!options->lower_scmp'),
   (('b2f32', ('fneu', a, b)), ('sne', a, 'b@32'), '!options->lower_scmp'),

   # Float comparisons + bool conversions via bcsel.
   (('bcsel@32', ('flt', a, b), 1.0, 0.0), ('slt', a, 'b@32'), '!options->lower_scmp'),
   (('bcsel@32', ('fge', a, b), 1.0, 0.0), ('sge', a, 'b@32'), '!options->lower_scmp'),
   (('bcsel@32', ('feq', a, b), 1.0, 0.0), ('seq', a, 'b@32'), '!options->lower_scmp'),
   (('bcsel@32', ('fneu', a, b), 1.0, 0.0), ('sne', a, 'b@32'), '!options->lower_scmp'),
]

lower_algebraic_late.extend(lower_scmp)

# TODO: core-specific info.
params=[]

def run():
    import nir_algebraic  # pylint: disable=import-error
    print('''#include <math.h>
#include "pco_internal.h"
#include "compiler/nir/nir_search_helpers.h"

static bool
const_in_unit(const nir_search_state *state, const nir_alu_instr *instr,
              unsigned src, unsigned num_components, const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; i++) {
      if (!nir_src_is_const(instr->src[src].src))
         return false;
      uint32_t u = nir_src_comp_as_uint(instr->src[src].src, swizzle[i]);
      float f = nir_src_comp_as_float(instr->src[src].src, swizzle[i]);
      if ((u & 0x80000000U) || !(f >= 0.0f && f <= 1.0f))
         return false;
   }
   return true;
}

static bool
const_finite_nonneg(const nir_search_state *state, const nir_alu_instr *instr,
                    unsigned src, unsigned num_components,
                    const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; i++) {
      if (!nir_src_is_const(instr->src[src].src))
         return false;
      uint32_t u = nir_src_comp_as_uint(instr->src[src].src, swizzle[i]);
      uint32_t mag = u & 0x7fffffffU;
      if ((u & 0x80000000U) || (mag != 0U && mag < 0x00800000U) ||
          mag >= 0x7f800000U)
         return false;
   }
   return true;
}

static bool
const_finite_not_negzero(const nir_search_state *state,
                         const nir_alu_instr *instr, unsigned src,
                         unsigned num_components, const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; i++) {
      if (!nir_src_is_const(instr->src[src].src))
         return false;
      uint32_t u = nir_src_comp_as_uint(instr->src[src].src, swizzle[i]);
      uint32_t mag = u & 0x7fffffffU;
      if (u == 0x80000000U || (mag != 0U && mag < 0x00800000U) ||
          mag >= 0x7f800000U)
         return false;
   }
   return true;
}

static bool
const_finite(const nir_search_state *state, const nir_alu_instr *instr,
             unsigned src, unsigned num_components, const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; i++) {
      if (!nir_src_is_const(instr->src[src].src))
         return false;
      uint32_t u = nir_src_comp_as_uint(instr->src[src].src, swizzle[i]);
      uint32_t mag = u & 0x7fffffffU;
      if ((mag != 0U && mag < 0x00800000U) || mag >= 0x7f800000U)
         return false;
   }
   return true;
}

static bool
const_finite_nonzero(const nir_search_state *state, const nir_alu_instr *instr,
                     unsigned src, unsigned num_components,
                     const uint8_t *swizzle)
{
   for (unsigned i = 0; i < num_components; i++) {
      if (!nir_src_is_const(instr->src[src].src))
         return false;
      uint32_t u = nir_src_comp_as_uint(instr->src[src].src, swizzle[i]);
      uint32_t mag = u & 0x7fffffffU;
      if (mag < 0x00800000U || mag >= 0x7f800000U)
         return false;
   }
   return true;
}
''')
    print(nir_algebraic.AlgebraicPass('pco_nir_lower_algebraic', lower_algebraic, params=params).render())
    print(nir_algebraic.AlgebraicPass('pco_nir_opt_volcanic_int', opt_volcanic_int).render())
    print(nir_algebraic.AlgebraicPass('pco_nir_opt_volcanic_minmax', opt_volcanic_minmax).render())
    print(nir_algebraic.AlgebraicPass('pco_nir_opt_volcanic_packed', opt_volcanic_packed).render())
    print(nir_algebraic.AlgebraicPass('pco_nir_opt_volcanic_shared_offsets', opt_volcanic_shared_offsets).render())
    print(nir_algebraic.AlgebraicPass('pco_nir_lower_algebraic_late', lower_algebraic_late, params=params).render())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--import-path', required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.import_path)
    run()

if __name__ == '__main__':
    main()
