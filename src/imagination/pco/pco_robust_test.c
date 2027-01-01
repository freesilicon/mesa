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

/* Static channels may use SH independently. Neither a variable index nor a
 * channel that would wrap through zero may alias the promoted prefix.
 */
static void test_ubo(pco_ctx *ctx, unsigned offset, bool variable,
                     unsigned promoted, unsigned expected_dma)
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

   unsigned bounded = 0;
   unsigned bounded_dwords = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_ssbo_bounded_pco &&
             load->intrinsic != nir_intrinsic_load_ssbo_block_pco)
            continue;
         if (load->intrinsic == nir_intrinsic_load_ssbo_bounded_pco) {
            assert(load->def.num_components == 1);
            assert(load->src[1].ssa == load->src[2].ssa);
         } else {
            assert(load->def.num_components >= 2 && load->def.num_components <= 4);
         }
         assert(!(nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE));
         bounded++;
         bounded_dwords += load->def.num_components;
      }
   }
   assert(bounded_dwords == 4);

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
   unsigned checked = 0;
   pco_foreach_func_in_shader (func, sh) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op != PCO_OP_LD_BOUNDED && instr->op != PCO_OP_LD_BLOCK)
            continue;
         if (instr->op == PCO_OP_LD_BOUNDED) {
            /* Dword UBOs use the same byte offset for the check and DMA,
             * even after constant rematerialization. Zero-fill must not kill it.
             */
            assert(pco_refs_are_equal(instr->src[3], instr->src[4], true));
            assert(!pco_refs_are_equal(instr->src[3], instr->dest[0], true));
         }
         checked++;
      }
   }
   assert(checked == expected_dma);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);
   assert(pco_shader_data(sh)->volcanic.dma_loads == expected_dma);
   if (offset)
      check_limm_copies(sh);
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

   /* Non-buffer txf reads the dummy zero-page TPU descriptor and needs no null
    * guard; storage imageLoad and imageStore share one null check. Buffer
    * descriptors still guard txf, imageLoad, and imageStore.
    */
   assert(count_ifs(b.shader) == (buffer ? 3 : 1));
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

   /* Non-buffer txf is lowered branchlessly with bcsel; imageLoad,
    * imageAtomicAdd, and imageStore stay guarded (NIR may merge adjacent
    * guards that share the same img/coord predicate). Buffer txf stays
    * guarded as well.
    */
   assert(count_ifs(b.shader) >= (buffer ? 3 : 2));
   if (!buffer)
      assert(shader_has_op(b.shader, nir_op_bcsel));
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
   /* Sampled image fetches use the zero-page dummy TPU descriptor. */
   assert(count_ifs(b.shader) == 0);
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
   /* Sampled image fetches use the zero-page dummy TPU descriptor. */
   assert(count_ifs(b.shader) == 0);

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
      tex->op = nir_texop_tg4;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_shadow = true;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = pco_pack_desc(0, 0);
      tex->sampler_index = pco_pack_desc(0, 2);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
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

/* Keep null guards for software-emulated shadow compares (tg4/1D) while
 * allowing HW-dref 2D shadow samples to use the dummy zero-page descriptor.
 */
static void test_volcanic_null_shadow_guards(pco_ctx *ctx,
                                             nir_texop op,
                                             enum glsl_sampler_dim dim,
                                             unsigned expected_ifs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "null_shadow_guards");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = dim == GLSL_SAMPLER_DIM_1D
                       ? nir_fmul_imm(&b, nir_u2f32(&b, lid), 0.01)
                       : nir_replicate(&b, nir_fmul_imm(&b, nir_u2f32(&b, lid), 0.01), 2);
   bool has_lod = (op == nir_texop_txl);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4 + has_lod);
   tex->op = op;
   tex->sampler_dim = dim;
   tex->is_shadow = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = coord->num_components;
   tex->texture_index = pco_pack_desc(0, 0);
   tex->sampler_index = pco_pack_desc(0, 1);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend1, nir_imm_int(&b, 0));
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_backend2, nir_imm_int(&b, 0));
   if (has_lod)
      tex->src[4] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&tex->instr, &tex->def, op == nir_texop_tg4 ? 4 : 1, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_global_2x32(&b, nir_channel(&b, &tex->def, 0),
                         nir_vec2(&b, nir_ishl_imm(&b, lid, 2), nir_imm_int(&b, 0)),
                         .write_mask = 0x1, .align_mul = 4);

   pco_binding_data bindings[2] = {
      { .used = true, .offset = 0, .stride = 64, .tex_slot_offset = 1, .tex_slot_stride = 8 },
      { .used = true, .is_separate_sampler = true, .offset = 64, .stride = 64,
        .tex_slot_offset = 9, .tex_slot_stride = 8 },
   };
   pco_data data = { .common.null_descriptor = true };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = ARRAY_SIZE(bindings),
      .bindings = bindings,
      .used = true,
      .in_memory = true,
      .range = { .count = 2 },
   };
   data.common.shareds = 2;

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

static void test_volcanic_robust_txf_branchless(pco_ctx *ctx,
                                                nir_texop op,
                                                enum glsl_sampler_dim dim,
                                                bool null_descriptor,
                                                unsigned expected_ifs)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pco_ctx_nir_options(ctx), "robust_txf_branchless");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;

   const bool buffer = dim == GLSL_SAMPLER_DIM_BUF;
   const bool is_ms = op == nir_texop_txf_ms;
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_def *coord = buffer ? lid
                           : nir_vec2(&b, nir_iand_imm(&b, lid, 7),
                                      nir_ushr_imm(&b, lid, 3));

   nir_deref_instr *samp = make_img_deref(&b, 0, dim, false);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2 + !buffer);
   txf->op = op;
   txf->sampler_dim = dim;
   txf->dest_type = nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &samp->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   if (!buffer) {
      txf->src[2] = nir_tex_src_for_ssa(
         is_ms ? nir_tex_src_ms_index : nir_tex_src_lod,
         nir_iand_imm(&b, lid, 3));
   }
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_def *out = nir_vec2(&b, nir_ishl_imm(&b, lid, 4), nir_imm_int(&b, 0));
   nir_store_global_2x32(&b, &txf->def, out, .write_mask = 0xf, .align_mul = 16);

   pco_binding_data binding = { .range = { .count = 1, .stride = 1 } };
   pco_data data = {
      .common = {
         .robust_buffer_access = true,
         .robust_image_access2 = true,
         .null_descriptor = null_descriptor,
      },
   };
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .binding_count = 1,
      .bindings = &binding,
      .used = true,
      .in_memory = true,
      .range = { .count = 1 },
   };

   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);

   assert(count_ifs(b.shader) == expected_ifs);
   assert(shader_has_op(b.shader, nir_op_ult) ||
          shader_has_op(b.shader, nir_op_uge));
   if (!buffer)
      assert(shader_has_op(b.shader, nir_op_bcsel));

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

static void test_volcanic_slot_neg_and_logical_imm_cache(pco_ctx *ctx)
{
   /* (a) FOP +C / -C slot_const reuse: +FLT_MAX (0x7f7fffff) and
    * -FLT_MAX (0xff7fffff) must share one CTRL.LIMM slot via src_neg.
    */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "slot_neg_reuse");
   b.shader->info.internal = false;
   nir_variable *in_v =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec4_type(), "v");
   in_v->data.location = VARYING_SLOT_VAR0;
   nir_variable *out_c =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "c");
   out_c->data.location = FRAG_RESULT_DATA0;
   nir_def *v = nir_load_var(&b, in_v);
   nir_def *x = nir_channel(&b, v, 0);
   nir_def *y = nir_channel(&b, v, 1);
   nir_def *z = nir_channel(&b, v, 2);
   nir_def *w = nir_channel(&b, v, 3);
   nir_def *r0 = nir_fmin(&b, nir_fmax(&b, x, nir_imm_float(&b, uif(0xff7fffffU))),
                          nir_imm_float(&b, uif(0x7f7fffffU)));
   nir_def *r1 = nir_fmul(&b, r0, nir_imm_float(&b, 0.14285715f));
   nir_def *r2 = nir_fadd(&b, y, nir_imm_float(&b, 0.6666666f));
   nir_def *r3 = nir_fadd(&b, z, nir_imm_float(&b, 0.16666667f));
   nir_def *r4 = nir_fadd(&b, r1, nir_fmax(&b, w, nir_imm_float(&b, uif(0xff7fffffU))));
   nir_store_var(&b, out_c, nir_vec4(&b, r0, r2, r3, r4), 0xf);

   pco_data data = { 0 };
   pco_preprocess_nir(ctx, b.shader, &data);
   pco_lower_nir(ctx, b.shader, &data);
   pco_postprocess_nir(ctx, b.shader, &data);
   pco_shader *sh = pco_trans_nir(ctx, b.shader, &data, b.shader);
   assert(sh);
   pco_process_ir(ctx, sh);
   pco_encode_ir(ctx, sh);
   assert(pco_shader_encode_status(sh) == PCO_ENCODE_STATUS_OK);

   const uint32_t *words = pco_shader_binary_data(sh);
   unsigned count = pco_shader_binary_size(sh) / sizeof(*words);
   unsigned flt_max_limms = 0U;
   for (unsigned i = 0, len; i < count; i += len) {
      len = pco_volcanic_packet_len(words + i, count - i);
      assert(len && len <= count - i);
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_ctrl(words + i, len, &ctrl, NULL) &&
          ctrl.op == PCO_VOLCANIC_CTRL_LIMM &&
          (ctrl.imm == 0x7f7fffffU || ctrl.imm == 0xff7fffffU))
         flt_max_limms++;
   }
   assert(flt_max_limms <= 1U);
   ralloc_free(b.shader);

   /* (b) Repeated PCO_OP_LOGICAL SC-synth immediate (0x000002d0 = 225*4?
    * 0x250 = 0x25*16 <= 3 dw) hits int_sh cache without emitting CTRL.LIMM.
    */
   nir_builder bl = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "logical_imm_cache");
   bl.shader->info.internal = false;
   nir_variable *li =
      nir_variable_create(bl.shader, nir_var_shader_in, glsl_uvec2_type(), "u");
   li->data.location = VARYING_SLOT_VAR0;
   li->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *lo =
      nir_variable_create(bl.shader, nir_var_shader_out, glsl_uvec2_type(), "o");
   lo->data.location = FRAG_RESULT_DATA0;
   nir_def *u = nir_load_var(&bl, li);
   nir_def *a = nir_iand_imm(&bl, nir_channel(&bl, u, 0), 0x00000250U);
   nir_def *c = nir_iand_imm(&bl, nir_channel(&bl, u, 1), 0x00000250U);
   nir_store_var(&bl, lo, nir_vec2(&bl, a, c), 0x3);

   pco_data dl = { 0 };
   pco_preprocess_nir(ctx, bl.shader, &dl);
   pco_lower_nir(ctx, bl.shader, &dl);
   pco_postprocess_nir(ctx, bl.shader, &dl);
   pco_shader *shl = pco_trans_nir(ctx, bl.shader, &dl, bl.shader);
   assert(shl);
   pco_process_ir(ctx, shl);
   pco_encode_ir(ctx, shl);
   assert(pco_shader_encode_status(shl) == PCO_ENCODE_STATUS_OK);

   const uint32_t *wl = pco_shader_binary_data(shl);
   unsigned cl = pco_shader_binary_size(shl) / sizeof(*wl);
   unsigned mask_limms = 0U;
   for (unsigned i = 0, len; i < cl; i += len) {
      len = pco_volcanic_packet_len(wl + i, cl - i);
      assert(len && len <= cl - i);
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_ctrl(wl + i, len, &ctrl, NULL) &&
          ctrl.op == PCO_VOLCANIC_CTRL_LIMM &&
          ctrl.imm == 0x00000250U)
         mask_limms++;
   }
   assert(mask_limms == 0U);
   ralloc_free(bl.shader);

   /* (c) Direct FOP SC-synth (0x3e2aaaab = fmul(sc42, sc63) and
    * 0x3d23d70a = fsub(sc60, sc62)) avoids CTRL.LIMM even after earlier SH
    * operands populate int_sh[0..1].
    */
   nir_builder bf = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "dead_int_sh_sc_synth");
   bf.shader->info.internal = false;
   nir_variable *fi =
      nir_variable_create(bf.shader, nir_var_shader_in, glsl_vec4_type(), "f");
   fi->data.location = VARYING_SLOT_VAR0;
   fi->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *fo =
      nir_variable_create(bf.shader, nir_var_shader_out, glsl_vec4_type(), "o");
   fo->data.location = FRAG_RESULT_DATA0;
   nir_def *fv = nir_load_var(&bf, fi);
   nir_def *u0 = nir_load_preamble(&bf, 1, 32, .base = 0);
   nir_def *u1 = nir_load_preamble(&bf, 1, 32, .base = 1);
   nir_def *sum_u = nir_i2f32(&bf, nir_iadd(&bf, u0, u1));
   nir_def *m0 = nir_fmul(&bf, nir_channel(&bf, fv, 0), nir_imm_float(&bf, uif(0x3e2aaaabU)));
   nir_def *m1 = nir_fmul(&bf, nir_channel(&bf, fv, 1), nir_imm_float(&bf, uif(0x3d23d70aU)));
   nir_def *m2 = nir_fadd(&bf, nir_fadd(&bf, m0, m1), sum_u);
   nir_def *m3 = nir_fmul(&bf, nir_channel(&bf, fv, 2), nir_imm_float(&bf, uif(0x3e2aaaabU)));
   nir_store_var(&bf, fo, nir_vec4(&bf, m0, m1, m2, m3), 0xf);

   pco_data df = { 0 };
   df.common.shareds = 4U;
   pco_preprocess_nir(ctx, bf.shader, &df);
   pco_lower_nir(ctx, bf.shader, &df);
   pco_postprocess_nir(ctx, bf.shader, &df);
   pco_shader *shf = pco_trans_nir(ctx, bf.shader, &df, bf.shader);
   assert(shf);
   pco_process_ir(ctx, shf);
   pco_encode_ir(ctx, shf);
   assert(pco_shader_encode_status(shf) == PCO_ENCODE_STATUS_OK);

   const uint32_t *wf = pco_shader_binary_data(shf);
   unsigned cf = pco_shader_binary_size(shf) / sizeof(*wf);
   unsigned synth_limms = 0U;
   for (unsigned i = 0, len; i < cf; i += len) {
      len = pco_volcanic_packet_len(wf + i, cf - i);
      assert(len && len <= cf - i);
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_ctrl(wf + i, len, &ctrl, NULL) &&
          ctrl.op == PCO_VOLCANIC_CTRL_LIMM &&
          (ctrl.imm == 0x3e2aaaabU || ctrl.imm == 0x3d23d70aU))
         synth_limms++;
   }
   assert(synth_limms == 0U);
   ralloc_free(bf.shader);

   /* (d) XNOR BIT SC-synth (0xff7fffff = ~(-0.0f ^ ...)) avoids CTRL.LIMM
    * and FOP sign-flip reuse hits cached int_sh immediates.
    */
   nir_builder bx = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pco_ctx_nir_options(ctx), "xnor_sc_synth_and_neg");
   bx.shader->info.internal = false;
   nir_variable *xi =
      nir_variable_create(bx.shader, nir_var_shader_in, glsl_vec4_type(), "x");
   xi->data.location = VARYING_SLOT_VAR0;
   xi->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *xo =
      nir_variable_create(bx.shader, nir_var_shader_out, glsl_vec4_type(), "o");
   xo->data.location = FRAG_RESULT_DATA0;
   nir_def *xv = nir_load_var(&bx, xi);
   nir_def *xm0 = nir_fmax(&bx, nir_channel(&bx, xv, 0), nir_imm_float(&bx, uif(0xff7fffffU)));
   nir_def *xm1 = nir_fmul(&bx, nir_channel(&bx, xv, 1), nir_imm_float(&bx, uif(0x3e2aaaabU)));
   nir_def *xm2 = nir_fmul(&bx, nir_channel(&bx, xv, 2), nir_imm_float(&bx, uif(0xbe2aaaabU)));
   nir_store_var(&bx, xo, nir_vec4(&bx, xm0, xm1, xm2, xm0), 0xf);

   pco_data dx = { 0 };
   dx.common.shareds = 4U;
   pco_preprocess_nir(ctx, bx.shader, &dx);
   pco_lower_nir(ctx, bx.shader, &dx);
   pco_postprocess_nir(ctx, bx.shader, &dx);
   pco_shader *shx = pco_trans_nir(ctx, bx.shader, &dx, bx.shader);
   assert(shx);
   pco_process_ir(ctx, shx);
   pco_encode_ir(ctx, shx);
   assert(pco_shader_encode_status(shx) == PCO_ENCODE_STATUS_OK);

   const uint32_t *wx = pco_shader_binary_data(shx);
   unsigned cx = pco_shader_binary_size(shx) / sizeof(*wx);
   unsigned xnor_limms = 0U;
   for (unsigned i = 0, len; i < cx; i += len) {
      len = pco_volcanic_packet_len(wx + i, cx - i);
      assert(len && len <= cx - i);
      struct pco_volcanic_ctrl ctrl;
      if (pco_volcanic_decode_ctrl(wx + i, len, &ctrl, NULL) &&
          ctrl.op == PCO_VOLCANIC_CTRL_LIMM &&
          (ctrl.imm == 0xff7fffffU || ctrl.imm == 0x3e2aaaabU ||
           ctrl.imm == 0xbe2aaaabU))
         xnor_limms++;
   }
   assert(xnor_limms == 0U);
   ralloc_free(bx.shader);
}

void test_volcanic_robust_ubo(pco_ctx *ctx);

void test_volcanic_robust_ubo(pco_ctx *ctx)
{
   test_volcanic_slot_neg_and_logical_imm_cache(ctx);
   test_ubo(ctx, 0, false, 0, 1);
   test_ubo(ctx, 0, false, 2, 1);
   test_ubo(ctx, 0, false, 4, 0);
   test_ubo(ctx, 0, true, 4, 4);
   test_ubo(ctx, UINT32_MAX - 3, false, 4, 4);
   test_ubo(ctx, 1020, false, 4, 2);
   test_volcanic_texel_and_null_guards(ctx, true);
   test_volcanic_texel_and_null_guards(ctx, false);
   test_volcanic_shared_image_desc(ctx, false);
   test_volcanic_shared_image_desc(ctx, true);
   test_volcanic_batch_image_desc(ctx, false);
   test_volcanic_batch_image_desc(ctx, true);
   test_volcanic_join_guard_cost(ctx, 2, 1);
   test_volcanic_join_guard_cost(ctx, 24, 2);
   test_volcanic_null_shadow_guards(ctx, nir_texop_txl, GLSL_SAMPLER_DIM_2D, 0);
   test_volcanic_null_shadow_guards(ctx, nir_texop_tg4, GLSL_SAMPLER_DIM_2D, 1);
   test_volcanic_null_shadow_guards(ctx, nir_texop_txl, GLSL_SAMPLER_DIM_1D, 1);
   test_volcanic_robust_txf_branchless(ctx, nir_texop_txf, GLSL_SAMPLER_DIM_2D, false, 0);
   test_volcanic_robust_txf_branchless(ctx, nir_texop_txf, GLSL_SAMPLER_DIM_2D, true, 0);
   test_volcanic_robust_txf_branchless(ctx, nir_texop_txf_ms, GLSL_SAMPLER_DIM_MS, true, 0);
   test_volcanic_robust_txf_branchless(ctx, nir_texop_txf, GLSL_SAMPLER_DIM_BUF, true, 1);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_1D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_2D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_2D, true);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_3D, false);
   test_volcanic_robust_image_access2(ctx, GLSL_SAMPLER_DIM_BUF, false);
}
