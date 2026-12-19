// SPDX-License-Identifier: MIT

#include "nir_test.h"
#include "util/half_float.h"

extern "C" {
#include "nir_lower_blend.h"
}

class nir_lower_blend_test : public nir_test {
protected:
   nir_lower_blend_rt rt = {};

   nir_lower_blend_test() : nir_test("blend", MESA_SHADER_FRAGMENT)
   {
      rt.format = PIPE_FORMAT_R16G16B16A16_FLOAT;
      rt.rgb = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_SRC_ALPHA,
                PIPE_BLENDFACTOR_INV_SRC_ALPHA};
      rt.alpha = {PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ZERO, PIPE_BLENDFACTOR_ZERO};
      rt.colormask = 0xf;
      rt.fp16_inputs = true;
      rt.fp16_products = 0x3;
   }

   nir_intrinsic_instr *blend(nir_def *src, nir_def *dst)
   {
      return nir_use(b, nir_color_blend(b, src, nullptr, dst, &rt, false));
   }

   static uint16_t red(nir_intrinsic_instr *use)
   {
      nir_scalar r = nir_scalar_resolved(use->src[0].ssa, 0);
      return _mesa_float_to_half(nir_scalar_as_float(r));
   }
};

TEST_F(nir_lower_blend_test, shared_alpha)
{

   /* Identical values, but only the second shader reuses G as alpha.
    * Substitute the inputs after lowering so the distinction survives.
    */
   nir_def *values = nir_imm_vec4(b, 0.236f, 0.1f, 0.25f, 0.1f);
   nir_def *input = nir_load_frag_coord(b);
   const unsigned swizzle[] = {0, 1, 2, 1};
   nir_def *shared = nir_swizzle(b, input, swizzle, 4);
   nir_def *dst = nir_imm_vec4(b, 0.10198974609375f, 0, 0, 1);
   auto pair = blend(input, dst);
   auto lone = blend(shared, dst);
   nir_def_rewrite_uses(input, values);
   ASSERT_TRUE(nir_opt_constant_folding(b->shader));

   EXPECT_EQ(red(pair), 0x2f62);
   EXPECT_EQ(red(lone), 0x2f63);
}

TEST_F(nir_lower_blend_test, unpaired_range)
{
   rt.colormask = 1;
   rt.fp16_products = 0;
   auto opaque = blend(nir_imm_vec4(b, 0x1p-13f, 0, 0, 1),
                       nir_imm_vec4(b, 1, 0, 0, 0));
   auto hdr = blend(nir_imm_vec4(b, 40000, 0, 0, 0.5f),
                    nir_imm_vec4(b, -40000, 0, 0, 0));
   auto cancel = blend(nir_imm_vec4(b, -16, 0, 0, 2047.0f / 2048),
                       nir_imm_vec4(b, 32768, 0, 0, 0));
   auto extrapolate = blend(nir_imm_vec4(b, 4096, 0, 0, -1),
                            nir_imm_vec4(b, 2047, 0, 0, 0));
   auto wide = blend(nir_imm_vec4(b, 98304, 0, 0, 0.5f),
                     nir_imm_vec4(b, 0, 0, 0, 0));
   ASSERT_TRUE(nir_opt_constant_folding(b->shader));
   EXPECT_EQ(red(opaque), _mesa_float_to_half(0x1p-13f));
   EXPECT_EQ(red(hdr), 0);
   EXPECT_EQ(red(cancel), _mesa_float_to_half(0.0078125f));
   EXPECT_EQ(red(extrapolate), _mesa_float_to_half(-2.0f));
   EXPECT_EQ(red(wide), _mesa_float_to_half(49152.0f));
}
