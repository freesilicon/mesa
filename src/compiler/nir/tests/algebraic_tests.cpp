/*
 * Copyright © 2018 Intel Corporation
 * Copyright © 2021 Valve Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include "nir_test.h"

namespace {

class algebraic_test_base : public nir_test {
protected:
   algebraic_test_base();

   virtual void run_pass()=0;

   void test_op(nir_op op, nir_def *src0, nir_def *src1, nir_def *src2,
                nir_def *src3, const char *desc);

   void test_2src_op(nir_op op, int64_t src0, int64_t src1);

   void require_one_alu(nir_op op);

   nir_variable *res_var;
};

algebraic_test_base::algebraic_test_base()
   : nir_test::nir_test("nir_opt_algebraic_test")
{
   res_var = nir_local_variable_create(b->impl, glsl_int_type(), "res");
}

void algebraic_test_base::test_op(nir_op op, nir_def *src0, nir_def *src1,
                                     nir_def *src2, nir_def *src3, const char *desc)
{
   nir_def *res_deref = &nir_build_deref_var(b, res_var)->def;

   /* create optimized expression */
   nir_intrinsic_instr *optimized_instr = nir_build_store_deref(
      b, res_deref, nir_build_alu(b, op, src0, src1, src2, src3), 0x1);

   run_pass();
   b->cursor = nir_after_cf_list(&b->impl->body);

   /* create reference expression */
   nir_intrinsic_instr *ref_instr = nir_build_store_deref(
      b, res_deref, nir_build_alu(b, op, src0, src1, src2, src3), 0x1);

   /* test equality */
   nir_opt_constant_folding(b->shader);

   ASSERT_TRUE(nir_src_is_const(ref_instr->src[1]));
   ASSERT_TRUE(nir_src_is_const(optimized_instr->src[1]));

   int32_t ref = nir_src_as_int(ref_instr->src[1]);
   int32_t optimized = nir_src_as_int(optimized_instr->src[1]);

   EXPECT_EQ(ref, optimized) << "Test input: " << desc;

   /* reset shader */
   exec_list_make_empty(&nir_start_block(b->impl)->instr_list);
   b->cursor = nir_after_cf_list(&b->impl->body);
}

void algebraic_test_base::test_2src_op(nir_op op, int64_t src0, int64_t src1)
{
   char desc[128];
   snprintf(desc, sizeof(desc), "%s(%" PRId64 ", %" PRId64 ")", nir_op_infos[op].name, src0, src1);
   test_op(op, nir_imm_int(b, src0), nir_imm_int(b, src1), NULL, NULL, desc);
}

void algebraic_test_base::require_one_alu(nir_op op)
{
   unsigned count = 0;
   nir_foreach_instr(instr, nir_start_block(b->impl)) {
      if (instr->type == nir_instr_type_alu) {
         ASSERT_TRUE(nir_instr_as_alu(instr)->op == op);
         ASSERT_EQ(count, 0);
         count++;
      }
   }
}

class nir_opt_algebraic_test : public algebraic_test_base {
protected:
   virtual void run_pass() {
      nir_opt_algebraic(b->shader);
   }
};

class nir_opt_idiv_const_test : public algebraic_test_base {
protected:
   virtual void run_pass() {
      nir_opt_idiv_const(b->shader, 8);
   }
};

class nir_opt_mqsad_test : public algebraic_test_base {
protected:
   virtual void run_pass() {
      nir_opt_mqsad(b->shader);
   }
};

TEST_F(nir_opt_algebraic_test, umod_pow2_src2)
{
   for (int i = 0; i <= 9; i++)
      test_2src_op(nir_op_umod, i, 4);
   test_2src_op(nir_op_umod, UINT32_MAX, 4);
}

TEST_F(nir_opt_algebraic_test, imod_pow2_src2)
{
   for (int i = -9; i <= 9; i++) {
      test_2src_op(nir_op_imod, i, 4);
      test_2src_op(nir_op_imod, i, -4);
      test_2src_op(nir_op_imod, i, INT32_MIN);
   }
   test_2src_op(nir_op_imod, INT32_MAX, 4);
   test_2src_op(nir_op_imod, INT32_MAX, -4);
   test_2src_op(nir_op_imod, INT32_MIN, 4);
   test_2src_op(nir_op_imod, INT32_MIN, -4);
   test_2src_op(nir_op_imod, INT32_MIN, INT32_MIN);
}

TEST_F(nir_opt_algebraic_test, irem_pow2_src2)
{
   for (int i = -9; i <= 9; i++) {
      test_2src_op(nir_op_irem, i, 4);
      test_2src_op(nir_op_irem, i, -4);
   }
   test_2src_op(nir_op_irem, INT32_MAX, 4);
   test_2src_op(nir_op_irem, INT32_MAX, -4);
   test_2src_op(nir_op_irem, INT32_MIN, 4);
   test_2src_op(nir_op_irem, INT32_MIN, -4);
}

TEST_F(nir_opt_algebraic_test, msad)
{
   options.lower_bitfield_extract = true;
   options.has_bfe = true;
   options.has_msad = true;

   nir_def *src0 = nir_load_var(b, nir_local_variable_create(b->impl, glsl_int_type(), "src0"));
   nir_def *src1 = nir_load_var(b, nir_local_variable_create(b->impl, glsl_int_type(), "src1"));

   /* This mimics the sequence created by vkd3d-proton. */
   nir_def *res = NULL;
   for (unsigned i = 0; i < 4; i++) {
      nir_def *ref = nir_ubitfield_extract(b, src0, nir_imm_int(b, i * 8), nir_imm_int(b, 8));
      nir_def *src = nir_ubitfield_extract(b, src1, nir_imm_int(b, i * 8), nir_imm_int(b, 8));
      nir_def *is_ref_zero = nir_ieq_imm(b, ref, 0);
      nir_def *abs_diff = nir_iabs(b, nir_isub(b, ref, src));
      nir_def *masked_diff = nir_bcsel(b, is_ref_zero, nir_imm_int(b, 0), abs_diff);
      if (res)
         res = nir_iadd(b, res, masked_diff);
      else
         res = masked_diff;
   }

   nir_store_var(b, res_var, res, 0x1);

   while (nir_opt_algebraic(b->shader)) {
      nir_opt_constant_folding(b->shader);
      nir_opt_dce(b->shader);
   }

   require_one_alu(nir_op_msad_4x8);
}

TEST_F(nir_opt_algebraic_test, commutative_match_does_not_leak_fp_math_ctrl)
{
   nir_def *src = nir_load_var(
      b, nir_local_variable_create(b->impl, glsl_float_type(), "src"));
   nir_def *inner = nir_fneg(b, src);
   nir_def_as_alu(inner)->fp_math_ctrl = nir_fp_exact;
   nir_def *outer = nir_fneg(b, inner);
   nir_def *result = nir_fmin(b, outer, inner);
   nir_variable *result_var =
      nir_local_variable_create(b->impl, glsl_float_type(), "result");
   nir_intrinsic_instr *store = nir_build_store_deref(
      b, &nir_build_deref_var(b, result_var)->def, result, 0x1);

   ASSERT_TRUE(nir_opt_algebraic(b->shader));
   nir_alu_instr *optimized = nir_src_as_alu(store->src[1]);
   ASSERT_NE(optimized, nullptr);
   EXPECT_EQ(optimized->op, nir_op_fneg);
   EXPECT_EQ(optimized->fp_math_ctrl & nir_fp_exact, 0);
}

TEST_F(nir_opt_algebraic_test, nan_guarded_fsat)
{
   const struct {
      uint32_t input, expected;
   } cases[] = {
      { 0x00000000, 0 }, { 0x80000000, 0 }, /* signed zeros */
      { 0x00000001, 1 }, { 0x80000001, 0 }, /* subnormals */
      { 0x3f000000, 0x3f000000 }, { 0x40000000, 0x3f800000 }, /* 0.5, 2 */
      { 0x7f800000, 0x3f800000 }, { 0xff800000, 0 }, /* infinities */
      { 0x7fc00001, 0 }, { 0xffc00001, 0 }, /* NaNs */
   };
   nir_intrinsic_instr *stores[ARRAY_SIZE(cases)];
   b->fp_math_ctrl = nir_fp_no_fast_math;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      nir_def *x = nir_imm_int(b, cases[i].input);
      nir_def *sat = nir_fsat(b, x);
      nir_def_as_alu(sat)->fp_math_ctrl &= ~nir_fp_preserve_nan;
      nir_def *zero = nir_imm_float(b, 0.0f);
      nir_def *result = nir_bcsel(b, nir_fneu(b, x, x), zero, sat);
      stores[i] = nir_build_store_deref(b, &nir_build_deref_var(b, res_var)->def,
                                        result, 1);
   }

   ASSERT_TRUE(nir_opt_algebraic_late(b->shader));
   nir_opt_constant_folding(b->shader);
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      ASSERT_TRUE(nir_src_is_const(stores[i]->src[1]));
      EXPECT_EQ(nir_src_as_uint(stores[i]->src[1]), cases[i].expected);
   }
}

TEST_F(nir_opt_algebraic_test, nan_guarded_fsat_guards)
{
   nir_def *x = nir_load_var(b, res_var);
   nir_def *y = nir_load_var(b, res_var);
   nir_def *isnan = nir_fneu(b, x, x);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *shared = nir_fsat(b, x);
   nir_store_var(b, res_var, shared, 1);
   nir_store_var(b, res_var, nir_bcsel(b, isnan, zero, shared), 1);
   nir_store_var(b, res_var, nir_bcsel(b, isnan, zero, nir_fsat(b, y)), 1);
   for (float fallback : {-0.0f, 1.0f}) {
      nir_def *other = nir_imm_float(b, fallback);
      nir_store_var(b, res_var, nir_bcsel(b, isnan, other, nir_fsat(b, x)), 1);
   }
   EXPECT_FALSE(nir_opt_algebraic_late(b->shader));

   nir_def *sat = nir_fsat(b, x);
   nir_def_as_alu(sat)->fp_math_ctrl &= ~nir_fp_preserve_nan;
   nir_def *result = nir_bcsel(b, isnan, zero, sat);
   nir_intrinsic_instr *store = nir_build_store_deref(
      b, &nir_build_deref_var(b, res_var)->def, result, 1);
   ASSERT_TRUE(nir_opt_algebraic_late(b->shader));
   const nir_alu_instr *alu = nir_src_as_alu(store->src[1]);
   ASSERT_NE(alu, nullptr);
   ASSERT_EQ(alu->op, nir_op_fsat);
   EXPECT_EQ(alu->src[0].src.ssa, x);
   EXPECT_TRUE(nir_alu_instr_is_nan_preserve(alu));
}

TEST_F(nir_opt_algebraic_test, nan_guarded_max_zero)
{
   options.has_fused_comp_and_csel = true;
   b->fp_math_ctrl = nir_fp_no_fast_math;
   const uint32_t inputs[] = {
      0x00000000, 0x80000000, /* signed zeros */
      0x00000001, 0x80000001, /* subnormals */
      0x3f800000, 0xbf800000, /* finite */
      0x7f800000, 0xff800000, /* infinities */
      0x7fc00001, 0xffc00001, /* NaNs */
   };
   nir_intrinsic_instr *stores[ARRAY_SIZE(inputs)];
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); i++) {
      nir_def *x = nir_imm_int(b, inputs[i]);
      nir_def *zero = nir_imm_float(b, 0.0f);
      nir_def *max = nir_fmax(b, zero, x);
      nir_def_as_alu(max)->fp_math_ctrl &= ~nir_fp_preserve_nan;
      nir_def *result = nir_bcsel(b, nir_fneu(b, x, x), zero, max);
      stores[i] = nir_build_store_deref(b, &nir_build_deref_var(b, res_var)->def,
                                        result, 1);
   }

   ASSERT_TRUE(nir_opt_algebraic_late(b->shader));
   nir_opt_constant_folding(b->shader);
   for (unsigned i = 0; i < ARRAY_SIZE(inputs); i++) {
      ASSERT_TRUE(nir_src_is_const(stores[i]->src[1]));
      EXPECT_EQ(nir_src_as_uint(stores[i]->src[1]),
                inputs[i] <= 0x7f800000 ? inputs[i] : 0u);
   }
}

TEST_F(nir_opt_algebraic_test, nan_guarded_max_zero_guards)
{
   nir_def *x = nir_load_var(b, res_var);
   nir_def *isnan = nir_fneu(b, x, x);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *neg_zero = nir_imm_float(b, -0.0f);
   nir_def *max = nir_fmax(b, x, zero);
   nir_store_var(b, res_var, nir_bcsel(b, isnan, zero, max), 1);
   EXPECT_FALSE(nir_opt_algebraic_late(b->shader));

   options.has_fused_comp_and_csel = true;
   nir_store_var(b, res_var, max, 1); /* The max is now shared. */
   nir_store_var(b, res_var,
                 nir_bcsel(b, isnan, neg_zero, nir_fmax(b, x, zero)), 1);
   nir_store_var(b, res_var,
                 nir_bcsel(b, isnan, zero, nir_fmax(b, x, neg_zero)), 1);
   EXPECT_FALSE(nir_opt_algebraic_late(b->shader));

   nir_def *result = nir_bcsel(b, isnan, zero, nir_fmax(b, x, zero));
   nir_intrinsic_instr *store = nir_build_store_deref(
      b, &nir_build_deref_var(b, res_var)->def, result, 1);
   ASSERT_TRUE(nir_opt_algebraic_late(b->shader));
   const nir_alu_instr *alu = nir_src_as_alu(store->src[1]);
   ASSERT_NE(alu, nullptr);
   ASSERT_EQ(alu->op, nir_op_fcsel_gt);
   EXPECT_TRUE(nir_alu_instr_is_nan_preserve(alu));
}

TEST_F(nir_opt_mqsad_test, mqsad)
{
   options.lower_bitfield_extract = true;
   options.has_bfe = true;
   options.has_msad = true;
   options.has_shfr32 = true;

   nir_def *ref = nir_load_var(b, nir_local_variable_create(b->impl, glsl_int_type(), "ref"));
   nir_def *src = nir_load_var(b, nir_local_variable_create(b->impl, glsl_ivec_type(2), "src"));
   nir_def *accum = nir_load_var(b, nir_local_variable_create(b->impl, glsl_ivec_type(4), "accum"));

   nir_def *srcx = nir_channel(b, src, 0);
   nir_def *srcy = nir_channel(b, src, 1);

   nir_def *res[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *src1 = srcx;
      switch (i) {
      case 0:
         break;
      case 1:
         src1 = nir_bitfield_select(b, nir_imm_int(b, 0xff000000), nir_ishl_imm(b, srcy, 24),
                                    nir_ushr_imm(b, srcx, 8));
         break;
      case 2:
         src1 = nir_bitfield_select(b, nir_imm_int(b, 0xffff0000), nir_ishl_imm(b, srcy, 16),
                                    nir_extract_u16(b, srcx, nir_imm_int(b, 1)));
         break;
      case 3:
         src1 = nir_bitfield_select(b, nir_imm_int(b, 0xffffff00), nir_ishl_imm(b, srcy, 8),
                                    nir_extract_u8_imm(b, srcx, 3));
         break;
      }

      res[i] = nir_msad_4x8(b, ref, src1, nir_channel(b, accum, i));
   }

   nir_store_var(b, nir_local_variable_create(b->impl, glsl_ivec_type(4), "res"), nir_vec(b, res, 4), 0xf);

   while (nir_opt_algebraic(b->shader)) {
      nir_opt_constant_folding(b->shader);
      nir_opt_dce(b->shader);
   }

   ASSERT_TRUE(nir_opt_mqsad(b->shader));
   nir_opt_copy_prop(b->shader);
   nir_opt_dce(b->shader);

   require_one_alu(nir_op_mqsad_4x8);
}

TEST_F(nir_opt_idiv_const_test, umod)
{
   for (uint32_t d : {16u, 17u, 0u, UINT32_MAX}) {
      for (int i = 0; i <= 40; i++)
         test_2src_op(nir_op_umod, i, d);
      for (int i = 0; i < 20; i++)
         test_2src_op(nir_op_umod, UINT32_MAX - i, d);
   }
}

TEST_F(nir_opt_idiv_const_test, imod)
{
   for (int32_t d : {16, -16, 17, -17, 0, INT32_MIN, INT32_MAX}) {
      for (int i = -40; i <= 40; i++)
         test_2src_op(nir_op_imod, i, d);
      for (int i = 0; i < 20; i++)
         test_2src_op(nir_op_imod, INT32_MIN + i, d);
      for (int i = 0; i < 20; i++)
         test_2src_op(nir_op_imod, INT32_MAX - i, d);
   }
}

TEST_F(nir_opt_idiv_const_test, irem)
{
   for (int32_t d : {16, -16, 17, -17, 0, INT32_MIN, INT32_MAX}) {
      for (int i = -40; i <= 40; i++)
         test_2src_op(nir_op_irem, i, d);
      for (int i = 0; i < 20; i++)
         test_2src_op(nir_op_irem, INT32_MIN + i, d);
      for (int i = 0; i < 20; i++)
         test_2src_op(nir_op_irem, INT32_MAX - i, d);
   }
}

}
