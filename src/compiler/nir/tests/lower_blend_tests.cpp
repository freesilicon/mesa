// SPDX-License-Identifier: MIT

#include "nir_test.h"
#include "util/half_float.h"

extern "C" {
#include "nir_lower_blend.h"
}

class nir_lower_blend_test : public nir_test {
protected:
   nir_lower_blend_test() : nir_test("blend", MESA_SHADER_FRAGMENT) {}
};

TEST_F(nir_lower_blend_test, shared_alpha)
{
   nir_lower_blend_rt rt = {};
   rt.format = PIPE_FORMAT_R16G16B16A16_FLOAT;
   rt.rgb = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
             PIPE_BLENDFACTOR_INV_SRC_ALPHA};
   rt.alpha = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_ZERO};
   rt.colormask = 0xf;
   rt.fp16_inputs = true;
   rt.fp16_products = 0x3;

   /* Identical values, but only the second shader reuses G as alpha.
    * Substitute the inputs after lowering so the distinction survives.
    */
   nir_def *values = nir_imm_vec4(b, 0.053f, 0.1f, 0.25f, 0.1f);
   nir_def *input = nir_load_frag_coord(b);
   const unsigned swizzle[] = {0, 1, 2, 1};
   nir_def *shared = nir_swizzle(b, input, swizzle, 4);
   nir_def *dst = nir_imm_vec4(b, 0.8125f, 0.8125f, 0.8125f, 1.0f);
   nir_intrinsic_instr *pair = nir_use(b, nir_color_blend(b, input, nullptr, dst, &rt, false));
   nir_intrinsic_instr *lone = nir_use(b, nir_color_blend(b, shared, nullptr, dst, &rt, false));
   nir_def_rewrite_uses(input, values);
   ASSERT_TRUE(nir_opt_constant_folding(b->shader));

   auto red = [](nir_intrinsic_instr *use) {
      nir_scalar r = nir_scalar_resolved(use->src[0].ssa, 0);
      return _mesa_float_to_half(nir_scalar_as_float(r));
   };
   EXPECT_EQ(red(pair), 0x39e4);
   EXPECT_EQ(red(lone), 0x39e5);
}
