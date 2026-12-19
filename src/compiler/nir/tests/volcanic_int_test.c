// SPDX-License-Identifier: MIT

#include "compiler/nir/nir_builder.h"
#include "pco_internal.h"

#undef NDEBUG
#include <assert.h>

static void
check_weight(uint32_t distance, uint32_t limit, bool different_fallback)
{
   static const nir_shader_compiler_options options = { 0 };
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options,
                                                  "volcanic_weight");
   nir_def *input = nir_imm_int(&b, distance);
   nir_def *x = nir_load_local_invocation_index(&b);
   nir_def *y = nir_imm_int(&b, limit);
   nir_def *acc = nir_imm_int(&b, 13);
   nir_def *delta = nir_iadd(&b, y, nir_ineg(&b, x));
   nir_def *mad = nir_imad(&b, delta, nir_imm_int(&b, 7), acc);
   nir_def *fallback = different_fallback ? nir_imm_int(&b, 17) : acc;
   nir_def *value = nir_bcsel(&b, nir_ult(&b, x, y), mad, fallback);
   nir_intrinsic_instr *store = nir_store_ssbo(&b, value, nir_imm_int(&b, 0),
                                               nir_imm_int(&b, 0), .write_mask = 1,
                                               .align_mul = 4);

   assert(pco_nir_opt_volcanic_int(b.shader) == !different_fallback);
   nir_opt_copy_prop(b.shader);
   if (!different_fallback) {
      nir_alu_instr *result = nir_def_as_alu(store->src[0].ssa);
      assert(result->op == nir_op_imad);
      assert(nir_def_as_alu(result->src[1].src.ssa)->op == nir_op_usub_sat);
   }
   nir_def_rewrite_uses(x, input);
   while (nir_opt_constant_folding(b.shader) || nir_opt_copy_prop(b.shader))
      continue;
   uint32_t expected = distance < limit ? 13u + 7u * (limit - distance)
                                        : (different_fallback ? 17u : 13u);
   assert(nir_src_is_const(store->src[0]));
   assert(nir_src_as_uint(store->src[0]) == expected);
   ralloc_free(b.shader);
}

int main(void)
{
   glsl_type_singleton_init_or_ref();
   check_weight(3, 11, false);
   check_weight(11, 11, false);
   check_weight(UINT32_MAX, 1, false);
   check_weight(0, UINT32_MAX, false);
   check_weight(0x80000000, 0x80000001, false);
   check_weight(11, 3, true);
   glsl_type_singleton_decref();
   return 0;
}
