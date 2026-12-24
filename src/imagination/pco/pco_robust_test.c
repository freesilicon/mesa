/* SPDX-License-Identifier: MIT */

#include <vulkan/vulkan.h>
#include "compiler/nir/nir_builder.h"
#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"

#undef NDEBUG
#include <assert.h>

static void check_limm_copies(pco_shader *sh)
{
   const uint32_t *words = pco_shader_binary_data(sh);
   unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
   bool saw_limm = false;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && len <= count - i);
      struct pco_volcanic_ctrl ctrl;
      if (!pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) ||
          ctrl.op != PCO_VOLCANIC_CTRL_LIMM)
         continue;

      struct pco_volcanic_int copy;
      assert(i + len < count);
      assert(pco_volcanic_decode_int(words + i + len, count - i - len, &copy, NULL));
      assert(copy.src0.bank == PCO_VOLCANIC_BANK_SLOT && copy.src0.index == ctrl.dst);
      assert(copy.dst0.bank == PCO_VOLCANIC_BANK_TEMP);
      saw_limm = true;
   }
   assert(saw_limm);
}

/* Static channels may use SH independently, even when merged into a 16-byte
 * block load. Neither a variable index nor a channel that would wrap through
 * zero may alias the promoted prefix.
 */
static void test_ubo(pco_ctx *ctx, unsigned offset, bool variable,
                     unsigned promoted, unsigned expected_bounded,
                     unsigned expected_block_dwords, unsigned expected_dma)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "robust_ubo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 3, 32, idx, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *off = variable ? nir_ishl_imm(&b, lid, 2) : nir_imm_int(&b, offset);
   nir_def *v = nir_load_ubo(&b, 4, 32, nir_trim_vector(&b, desc, 2), off,
                             .align_mul = 4, .range = UINT32_MAX);
   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, lid, 4), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, v, out, .write_mask = 0xf, .align_mul = 16);

   pco_binding_data binding = {
      .range = { .count = 4, .stride = 4 },
      .buffer_offset_is_zero = true,
      .ubo_sh_eligible = true,
   };
   pco_data data = { .common.robust_buffer_access = true };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = 1, .bindings = &binding, .used = true, .range = { .count = 4 },
   };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   unsigned total_chans = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic == nir_intrinsic_load_ssbo_bounded_pco) {
            assert(load->def.num_components == 1);
            assert(load->src[1].ssa == load->src[2].ssa);
            assert(!(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE));
            total_chans += 1;
         } else if (load->intrinsic == nir_intrinsic_load_ssbo_block_pco) {
            assert(load->def.num_components >= 2 && load->def.num_components <= 4);
            assert(!(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE));
            total_chans += load->def.num_components;
         }
      }
   }
   assert(total_chans == 4);

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = 16;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   /* Leave only the pool reserve, forcing large offsets through LIMM. */
   data.common.shareds = 512 - PCO_VOLCANIC_CONST_POOL_HEADROOM;
   data.cs.ubo_sh_spans[0] = (pco_ubo_sh_span){
      .sh_start = data.common.shareds - promoted, .dword_count = promoted,
   };
   data.cs.ubo_sh_span_count = promoted != 0;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   unsigned checked_bounded = 0, checked_block_dwords = 0;
   pco_foreach_func_in_shader (func, sh) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_LD_BOUNDED) {
            /* Dword UBOs use the same byte offset for the check and DMA,
             * even after constant rematerialization. Zero-fill must not kill it.
             */
            assert(pco_refs_are_equal(instr->src[3], instr->src[4], true));
            assert(!pco_refs_are_equal(instr->src[3], instr->dest[0], true));
            checked_bounded++;
         } else if (instr->op == PCO_OP_LD_BLOCK) {
            checked_block_dwords += pco_ref_get_imm(instr->src[1]);
         }
      }
   }
   assert(checked_bounded == expected_bounded);
   assert(checked_block_dwords == expected_block_dwords);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   assert(pco_shader_data(sh)->volcanic.dma_loads == expected_dma);
   if (offset)
      check_limm_copies(sh);
   ralloc_free(b.shader);
}

/* Compute shaders coalesce contiguous 16-byte-aligned scalar UBO loads (such as
 * 144-byte-strided light records) into ld.block while keeping misaligned strides
 * and tight >4-slot CSF5 workgroups on scalar bounded loads.
 */
static void test_compute_block_loads(pco_ctx *ctx, unsigned stride,
                                     unsigned wg_size, unsigned expected_blocks,
                                     unsigned expected_bounded)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "cs_block_loads");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *idx = nir_vulkan_resource_index(
      &b, 2, 32, nir_imm_int(&b, 0), .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, 3, 32, idx, .desc_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *base = nir_imul_imm(&b, lid, stride);
   nir_def *comps[4];
   for (unsigned c = 0; c < 4; c++) {
      comps[c] = nir_load_ubo(&b, 1, 32, nir_trim_vector(&b, desc, 2),
                              nir_iadd_imm(&b, base, 0x3a0 + 4 * c),
                              .align_mul = 4, .range = UINT32_MAX);
   }
   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, lid, 4), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, nir_vec(&b, comps, 4), out,
                         .write_mask = 0xf, .align_mul = 16);

   pco_binding_data binding = {
      .range = { .count = 4, .stride = 4 },
      .buffer_offset_is_zero = true,
      .ubo_sh_eligible = true,
   };
   pco_data data = { .common.robust_buffer_access = true };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = 1, .bindings = &binding, .used = true, .range = { .count = 4 },
   };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   unsigned blocks = 0, bounded = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic == nir_intrinsic_load_ssbo_block_pco) {
            assert(load->def.num_components == 4);
            blocks++;
         } else if (load->intrinsic == nir_intrinsic_load_ssbo_bounded_pco) {
            bounded++;
         }
      }
   }
   assert(blocks == expected_blocks);
   assert(bounded == expected_bounded);

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = wg_size;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   data.common.shareds = 4;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);

   const uint32_t *words = pco_shader_binary_data(sh);
   const unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
   unsigned fast_blocks = 0, scalar_dmas = 0;
   for (unsigned pos = 0, len; pos < count; pos += len) {
      struct pco_volcanic_dma dma;
      len = pco_volcanic_packet_len(words + pos, count - pos);
      assert(len);
      if (pco_volcanic_decode_dma(words + pos, len, &dma, NULL) &&
          dma.op == PCO_VOLCANIC_DMA_LD) {
         if (dma.burst_bytes.index == 16)
            fast_blocks++;
         else if (dma.burst_bytes.index == 4)
            scalar_dmas++;
      }
   }
   assert(fast_blocks == expected_blocks);
   assert(scalar_dmas == (expected_blocks ? 4 * expected_blocks : expected_bounded));
   ralloc_free(b.shader);
}

static unsigned count_ifs(const nir_shader *nir)
{
   unsigned ifs = 0;
   nir_foreach_function_impl (impl, nir) {
      foreach_list_typed (nir_cf_node, node, node, &impl->body) {
         if (node->type == nir_cf_node_if)
            ifs++;
      }
   }
   return ifs;
}

static bool shader_has_op(const nir_shader *nir, nir_op op)
{
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == op)
               return true;
         }
      }
   }
   return false;
}

static nir_deref_instr *make_img_deref(nir_builder *b, unsigned binding,
                                       enum glsl_sampler_dim dim, bool is_image)
{
   const struct glsl_type *type =
      is_image ? glsl_image_type(dim, false, GLSL_TYPE_UINT)
               : glsl_sampler_type(dim, false, false, GLSL_TYPE_UINT);
   nir_variable *var = nir_variable_create(b->shader, nir_var_uniform, type, "img");
   var->data.descriptor_set = 0;
   var->data.binding = binding;
   if (is_image)
      var->data.image.format = PIPE_FORMAT_R32_UINT;
   return nir_build_deref_var(b, var);
}

static void test_volcanic_texel_and_null_guards(pco_ctx *ctx, bool buffer)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx),
      buffer ? "robust_texel_buffer" : "null_image");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   enum glsl_sampler_dim dim = buffer ? GLSL_SAMPLER_DIM_BUF : GLSL_SAMPLER_DIM_2D;
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = buffer ? lid : nir_vec2(&b, nir_iand_imm(&b, lid, 3),
                                            nir_ushr_imm(&b, lid, 2));
   nir_def *coord4 = nir_pad_vector_imm_int(&b, coord, 0, 4);

   nir_deref_instr *samp = make_img_deref(&b, 0, dim, false);
   nir_deref_instr *img = make_img_deref(&b, 1, dim, true);

   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2 + !buffer);
   txf->op = nir_texop_txf;
   txf->sampler_dim = dim;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &samp->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (!buffer)
      txf->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_def *ld = nir_image_deref_load(&b, 4, 32, &img->def, coord4,
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                      .image_dim = dim,
                                      .format = PIPE_FORMAT_R32_UINT,
                                      .dest_type = nir_type_uint32);
   nir_def *sum = nir_iadd(&b, &txf->def, ld);
   nir_image_deref_store(&b, &img->def, coord4, nir_imm_int(&b, 0), sum,
                         nir_imm_int(&b, 0),
                         .image_dim = dim,
                         .format = PIPE_FORMAT_R32_UINT,
                         .src_type = nir_type_uint32);
   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, lid, 4), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, sum, out, .write_mask = 0xf, .align_mul = 16);

   pco_binding_data bindings[2] = {
      { .range = { .count = 1, .stride = 1 } },
      { .range = { .count = 1, .stride = 1 } },
   };
   pco_data data = {
      .common = {
         .robust_buffer_access = true,
         .null_descriptor = true,
      },
   };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = 2,
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 2 },
   };

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   /* txf, imageLoad, and imageStore must each be guarded. Whether an image is
    * null is the same for all invocations, so the load and the store share the
    * check. Whether they are out of bounds isn't.
    */
   assert(count_ifs(b.shader) == (buffer ? 3 : 2));
   if (buffer) {
      /* nir_opt_algebraic folds !uge(coord, count) into ult(coord, count). */
      assert(shader_has_op(b.shader, nir_op_ult) ||
             shader_has_op(b.shader, nir_op_uge));
      /* Clamping (umin) must not replace the OOB zero/drop guard. */
      assert(!shader_has_op(b.shader, nir_op_umin));
   } else {
      assert(shader_has_op(b.shader, nir_op_ior));
      assert(shader_has_op(b.shader, nir_op_ieq) ||
             shader_has_op(b.shader, nir_op_ine));
   }

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = 64;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

static void test_volcanic_robust_image_access2(pco_ctx *ctx,
                                               enum glsl_sampler_dim dim,
                                               bool is_array)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx),
      "robust_image_access2");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   const bool buffer = dim == GLSL_SAMPLER_DIM_BUF;
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = nir_vec3(&b, lid, nir_iand_imm(&b, lid, 3),
                             nir_ushr_imm(&b, lid, 2));
   unsigned ncoord = buffer ? 1 :
                     (dim == GLSL_SAMPLER_DIM_1D ? (is_array ? 2 : 1) :
                      (dim == GLSL_SAMPLER_DIM_3D || is_array ? 3 : 2));
   coord = nir_trim_vector(&b, coord, ncoord);
   nir_def *coord4 = nir_pad_vector_imm_int(&b, coord, 0, 4);

   const struct glsl_type *stype =
      glsl_sampler_type(dim, false, is_array, GLSL_TYPE_UINT);
   nir_variable *svar = nir_variable_create(b.shader, nir_var_uniform, stype, "s");
   svar->data.descriptor_set = 0;
   svar->data.binding = 0;
   nir_deref_instr *samp = nir_build_deref_var(&b, svar);

   const struct glsl_type *itype =
      glsl_image_type(dim, is_array, GLSL_TYPE_UINT);
   nir_variable *ivar = nir_variable_create(b.shader, nir_var_uniform, itype, "i");
   ivar->data.descriptor_set = 0;
   ivar->data.binding = 1;
   ivar->data.image.format = PIPE_FORMAT_R32_UINT;
   nir_deref_instr *img = nir_build_deref_var(&b, ivar);

   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2 + !buffer);
   txf->op = nir_texop_txf;
   txf->sampler_dim = dim;
   txf->is_array = is_array;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &samp->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (!buffer)
      txf->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 1));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_def *ld = nir_image_deref_load(&b, 4, 32, &img->def, coord4,
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                      .image_dim = dim,
                                      .image_array = is_array,
                                      .format = PIPE_FORMAT_R32_UINT,
                                      .dest_type = nir_type_uint32);
   nir_def *at = nir_image_deref_atomic(&b, 32, &img->def, coord4,
                                        nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                                        .image_dim = dim,
                                        .image_array = is_array,
                                        .format = PIPE_FORMAT_R32_UINT,
                                        .atomic_op = nir_atomic_op_iadd);
   nir_def *sum = nir_iadd(&b, nir_iadd(&b, &txf->def, ld), at);
   nir_image_deref_store(&b, &img->def, coord4, nir_imm_int(&b, 0), sum,
                         nir_imm_int(&b, 0),
                         .image_dim = dim,
                         .image_array = is_array,
                         .format = PIPE_FORMAT_R32_UINT,
                         .src_type = nir_type_uint32);
   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, lid, 4), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, sum, out, .write_mask = 0xf, .align_mul = 16);

   pco_binding_data bindings[2] = {
      { .range = { .count = 1, .stride = 1 } },
      { .range = { .count = 1, .stride = 1 } },
   };
   pco_data data = {
      .common = {
         .robust_buffer_access = true,
         .robust_image_access2 = true,
         .null_descriptor = true,
      },
   };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = 2,
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 2 },
   };

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   /* txf, imageLoad, imageAtomicAdd, and imageStore are guarded (NIR may
    * merge adjacent guards that share the same img/coord predicate).
    */
   assert(count_ifs(b.shader) >= 3);
   assert(shader_has_op(b.shader, nir_op_ult) ||
          shader_has_op(b.shader, nir_op_uge));
   assert(shader_has_op(b.shader, nir_op_ushr) &&
          shader_has_op(b.shader, nir_op_iand));

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = 64;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

static void count_image_accesses(const nir_shader *nir,
                                 unsigned *samples,
                                 unsigned *bank_loads)
{
   *samples = *bank_loads = 0;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            *samples += intr->intrinsic == nir_intrinsic_smp_pco;
            *bank_loads += intr->intrinsic == nir_intrinsic_load_tex_meta_pco &&
                           nir_intrinsic_component(intr) ==
                              PCO_VOLCANIC_IMAGE_META_BORDER_BANK;
         }
      }
   }
}

/* Samples from the same image share what they need from its descriptor. */
static void test_volcanic_shared_image_desc(pco_ctx *ctx, bool null_descriptor)
{
   /* The last one is on its own, as another image comes before it. */
   static const uint8_t images[] = { 0, 0, 0, 1, 0 };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "shared_image_desc");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < ARRAY_SIZE(images); i++) {
      nir_def *coord = nir_replicate(
         &b, nir_fmul_imm(&b, nir_u2f32(&b, lid), 0.01 * (i + 1)), 2);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = pco_pack_desc(0, images[i]);
      tex->sampler_index = pco_pack_desc(0, 2);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend1, nir_imm_int(&b, 0));
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_backend2, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_fadd(&b, nir_fmul_imm(&b, acc, 0.5), nir_channel(&b, &tex->def, i % 4));
   }
   nir_store_global_2x32(&b, acc,
                         nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0)),
                         .write_mask = 0x1, .align_mul = 4);

   pco_binding_data bindings[3];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      bindings[i] = (pco_binding_data){
         .used = true,
         .is_separate_sampler = i == 2,
         .offset = 64 * i,
         .stride = 64,
         .tex_slot_offset = 1 + 8 * i,
         .tex_slot_stride = 8,
      };
   }
   pco_data data = { .common.null_descriptor = null_descriptor };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = ARRAY_SIZE(bindings),
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 3 },
   };
   data.common.shareds = 3;

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   unsigned samples, bank_loads;
   count_image_accesses(b.shader, &samples, &bank_loads);
   assert(samples == ARRAY_SIZE(images));
   /* The first three are checked together. */
   assert(count_ifs(b.shader) == (null_descriptor ? 3 : 0));
   assert(bank_loads == 2);

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = 64;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

/* Draws load each in-memory image once, including its border color bank. */
static void test_volcanic_batch_image_desc(pco_ctx *ctx, bool null_descriptor)
{
   static const uint8_t images[] = { 0, 0, 1, 0 };
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, pco_ctx_nir_options(ctx), "batch_image_desc");
   b.shader->info.internal = false;

   nir_def *acc = nir_imm_float(&b, 0.0f);
   for (unsigned i = 0; i < ARRAY_SIZE(images); i++) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = pco_pack_desc(0, images[i]);
      tex->sampler_index = pco_pack_desc(0, 2);
      tex->src[0] = nir_tex_src_for_ssa(
         nir_tex_src_coord, nir_imm_vec2(&b, 0.1f * (i + 1), 0.2f * (i + 1)));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend1, nir_imm_int(&b, 0));
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_backend2, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      acc = nir_fadd(&b, acc, nir_channel(&b, &tex->def, i % 4));
   }
   nir_store_output(&b, nir_vec4(&b, acc, acc, acc, acc), nir_imm_int(&b, 0),
                    .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics = { .location = VARYING_SLOT_VAR0, .num_slots = 1 });

   pco_binding_data bindings[3];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      bindings[i] = (pco_binding_data){
         .used = true,
         .is_separate_sampler = i == 2,
         .offset = 64 * i,
         .stride = 64,
         .tex_slot_offset = 1 + 8 * i,
         .tex_slot_stride = 8,
      };
   }
   pco_data data = { .common.null_descriptor = null_descriptor };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = ARRAY_SIZE(bindings),
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 3 },
   };
   data.common.shareds = 3;

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   unsigned samples, bank_loads, wide_loads = 0;
   count_image_accesses(b.shader, &samples, &bank_loads);
   nir_foreach_function_impl (impl, b.shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            wide_loads += intr->intrinsic == nir_intrinsic_load_tex_state_pco &&
                          intr->def.num_components > ROGUE_NUM_TEXSTATE_DWORDS;
         }
      }
   }
   assert(samples == ARRAY_SIZE(images));
   assert(bank_loads == 0);
   assert(wide_loads >= 2);
   /* Same image in a row shares a check. The last sample is on its own. */
   assert(count_ifs(b.shader) == (null_descriptor ? 3 : 0));

   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

/* Two samples from the same image share a null guard only while the code
 * between them stays cheap to recompute in the else branch.
 */
static void test_volcanic_join_guard_cost(pco_ctx *ctx, unsigned chain,
                                          unsigned expected_ifs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "join_guard_cost");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *acc = lid;

   nir_def *samples[2];
   for (unsigned i = 0; i < ARRAY_SIZE(samples); i++) {
      if (i == 1) {
         /* Live-in dependent ALU between the two guards. */
         for (unsigned k = 0; k < chain; k++) {
            acc = nir_iadd(&b, acc, lid);
            acc = nir_ixor(&b, acc, lid);
         }
      }
      nir_def *coord = nir_replicate(
         &b, nir_fmul_imm(&b, nir_u2f32(&b, lid), 0.01 * (i + 1)), 2);
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = pco_pack_desc(0, 0);
      tex->sampler_index = pco_pack_desc(0, 2);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend1, nir_imm_int(&b, 0));
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_backend2, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      samples[i] = nir_channel(&b, &tex->def, i);
   }

   nir_def *sum = nir_fadd(&b, nir_fadd(&b, samples[0], samples[1]),
                            nir_u2f32(&b, acc));
   nir_store_global_2x32(&b, sum,
                         nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0)),
                         .write_mask = 0x1, .align_mul = 4);

   pco_binding_data bindings[3];
   for (unsigned i = 0; i < ARRAY_SIZE(bindings); i++) {
      bindings[i] = (pco_binding_data){
         .used = true,
         .is_separate_sampler = i == 2,
         .offset = 64 * i,
         .stride = 64,
         .tex_slot_offset = 1 + 8 * i,
         .tex_slot_stride = 8,
      };
   }
   pco_data data = { .common.null_descriptor = true };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = ARRAY_SIZE(bindings),
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 3 },
   };
   data.common.shareds = 3;

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   assert(count_ifs(b.shader) == expected_ifs);

   pco_postprocess_nir(ctx, b.shader, &data);
   data.cs.workgroup_size[0] = 64;
   data.cs.workgroup_size[1] = data.cs.workgroup_size[2] = 1;
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   ralloc_free(b.shader);
}

void test_volcanic_robust_ubo(pco_ctx *ctx);

void test_volcanic_robust_ubo(pco_ctx *ctx)
{
   test_ubo(ctx, 0, false, 0, 0, 4, 5);
   test_ubo(ctx, 0, false, 2, 0, 2, 3);
   test_ubo(ctx, 0, false, 3, 1, 0, 1);
   test_ubo(ctx, 0, false, 4, 0, 0, 0);
   test_ubo(ctx, 0, true, 4, 4, 0, 4);
   test_ubo(ctx, UINT32_MAX - 3, false, 4, 4, 0, 4);
   test_ubo(ctx, 1020, false, 4, 1, 3, 5);
   test_compute_block_loads(ctx, 144, 256, 1, 0);
   test_compute_block_loads(ctx, 12, 256, 0, 4);
   test_compute_block_loads(ctx, 144, 1024, 0, 4);
   test_volcanic_texel_and_null_guards(ctx, true);
   test_volcanic_texel_and_null_guards(ctx, false);
   test_volcanic_shared_image_desc(ctx, false);
   test_volcanic_shared_image_desc(ctx, true);
   test_volcanic_batch_image_desc(ctx, false);
   test_volcanic_batch_image_desc(ctx, true);
   test_volcanic_join_guard_cost(ctx, 2, 1);
   test_volcanic_join_guard_cost(ctx, 24, 2);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_1D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_2D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_2D, true);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_3D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_BUF, false);
}
