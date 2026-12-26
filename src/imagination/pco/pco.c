/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco.c
 *
 * \brief Main compiler interface.
 */

#include "compiler/glsl_types.h"
#include "hwdef/volcanic_hw_defs.h"
#include "hwdef/volcanic_hw_utils.h"
#include "nir_serialize.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_iface.h"
#include "pvr_limits.h"
#include "util/blob.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/shader_stats.h"

#include <assert.h>
#include <stdbool.h>

_Atomic(_Atomic uint32_t *) g_pco_diag_phase_ptr = NULL;
_Atomic(_Atomic uint32_t *) g_pco_diag_iter_ptr = NULL;
_Atomic(_Atomic uint32_t *) g_pco_diag_substep_ptr = NULL;

void pco_set_compile_diag_ptrs(_Atomic uint32_t *phase_ptr,
                               _Atomic uint32_t *iter_ptr)
{
   atomic_store_explicit(&g_pco_diag_phase_ptr, phase_ptr, memory_order_relaxed);
   atomic_store_explicit(&g_pco_diag_iter_ptr, iter_ptr, memory_order_relaxed);
}

void pco_set_compile_diag_substep_ptr(_Atomic uint32_t *substep_ptr)
{
   atomic_store_explicit(&g_pco_diag_substep_ptr, substep_ptr,
                         memory_order_relaxed);
}

/**
 * \brief PCO compiler context destructor.
 *
 * \param[in,out] ptr PCO compiler context pointer.
 */
static void pco_ctx_destructor(UNUSED void *ptr)
{
   glsl_type_singleton_decref();
}

/**
 * \brief Allocates and sets up a PCO compiler context.
 *
 * \param[in] dev_info Device info.
 * \param[in] dev_runtime_info Device runtime info.
 * \param[in] mem_ctx Ralloc memory allocation context.
 * \return The PCO compiler context, or NULL on failure.
 */
pco_ctx *pco_ctx_create(const struct pvr_device_info *dev_info,
                        const struct pvr_device_runtime_info *dev_runtime_info,
                        void *mem_ctx)
{
   pco_ctx *ctx = rzalloc_size(mem_ctx, sizeof(*ctx));

   ctx->dev_info = dev_info;
   ctx->dev_runtime_info = dev_runtime_info;
   pco_setup_spirv_options(dev_info, dev_runtime_info, &ctx->spirv_options);
   pco_setup_nir_options(dev_info, dev_runtime_info, &ctx->nir_options);

   pco_debug_init();

#ifndef NDEBUG
   /* Ensure NIR debug variables are processed. */
   nir_process_debug_variable();
#endif /* NDEBUG */

   glsl_type_singleton_init_or_ref();
   ralloc_set_destructor(ctx, pco_ctx_destructor);

   return ctx;
}

void pco_get_target_info(const struct pvr_device_info *dev_info,
                         struct pco_target_info *info_out)
{
   assert(dev_info && info_out);

   const bool is_volcanic = dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   const uint32_t max_instances = pvr_get_max_instances_per_task(dev_info);
   const uint32_t subgroup_size =
      is_volcanic ? max_instances : ROGUE_MAX_INSTANCES_PER_TASK;
   const uint32_t max_wg_invocations =
      is_volcanic ? volcanic_get_compute_max_work_group_invocations(dev_info)
                  : rogue_get_compute_max_work_group_size(dev_info);

   *info_out = (struct pco_target_info){
      .arch = dev_info->ident.arch,
      .subgroup_size = subgroup_size,
      .ballot_bit_size = subgroup_size,
      .ballot_components = DIV_ROUND_UP(subgroup_size, 32U),
      .max_instances_per_task = max_instances,
      .num_spus =
         is_volcanic ? PVR_GET_FEATURE_VALUE(dev_info, num_spus, 1U) : 1U,
      .num_clusters = PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 1U),
      .tile_size_x = pvr_get_tile_size_x(dev_info),
      .tile_size_y = pvr_get_tile_size_y(dev_info),
      .mmu_version =
         is_volcanic
            ? PVR_GET_FEATURE_VALUE(dev_info, mmu_version, VOLCANIC_MMU_VERSION)
            : 3U,
      .fbcdc_algorithm =
         PVR_HAS_FEATURE(dev_info, fbcdc_algorithm)
            ? PVR_GET_FEATURE_VALUE(dev_info, fbcdc_algorithm, 0U)
            : 0U,
      .fbcdc_architecture =
         PVR_HAS_FEATURE(dev_info, fbcdc_architecture)
            ? PVR_GET_FEATURE_VALUE(dev_info, fbcdc_architecture, 0U)
            : 0U,
      .uses_volcanic_usc_isa = is_volcanic,
      .binary_encoding_supported = true,
      .supports_bda_40bit_global = is_volcanic,
      .has_brn65104 = PVR_HAS_QUIRK(dev_info, 65104),
      .has_brn69700 = PVR_HAS_QUIRK(dev_info, 69700),
      .has_brn74812 = PVR_HAS_QUIRK(dev_info, 74812),
      .has_brn77899 = PVR_HAS_QUIRK(dev_info, 77899),
      .max_compute_workgroup_invocations = max_wg_invocations,
      .max_compute_workgroup_subgroups =
         DIV_ROUND_UP(max_wg_invocations, subgroup_size),
      .usc_slots = PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 0U),
      .unified_store_depth =
         PVR_GET_FEATURE_VALUE(dev_info, unified_store_depth, 0U),
   };
}

bool pco_arch_supports_binary_encoding(const struct pvr_device_info *dev_info)
{
   return dev_info &&
          (dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE ||
           dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC);
}

const struct spirv_to_nir_options *pco_ctx_spirv_options(const pco_ctx *ctx)
{
   return ctx ? &ctx->spirv_options : pco_spirv_options();
}

const nir_shader_compiler_options *pco_ctx_nir_options(const pco_ctx *ctx)
{
   return ctx ? &ctx->nir_options : pco_nir_options();
}

uint32_t pco_ctx_subgroup_size(const pco_ctx *ctx)
{
   if (!ctx || !ctx->dev_info)
      return ROGUE_MAX_INSTANCES_PER_TASK;

   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      return volcanic_get_max_instances_per_task(ctx->dev_info);

   return ROGUE_MAX_INSTANCES_PER_TASK;
}

void pco_ctx_setup_usclib(pco_ctx *ctx, const void *data, unsigned size)
{
   struct blob_reader blob_reader;
   blob_reader_init(&blob_reader, data, size);
   ctx->usclib = nir_deserialize(ctx, pco_ctx_nir_options(ctx), &blob_reader);
}

/**
 * \brief Updates the device info for a PCO compiler context.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] dev_info Device info.
 */
void pco_ctx_update_dev_info(pco_ctx *ctx,
                             const struct pvr_device_info *dev_info)
{
   ctx->dev_info = dev_info;
   pco_setup_spirv_options(dev_info, ctx->dev_runtime_info, &ctx->spirv_options);
   pco_setup_nir_options(dev_info, ctx->dev_runtime_info, &ctx->nir_options);
}

/**
 * \brief Allocates and sets up a PCO shader from a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in] nir The NIR shader.
 * \return The PCO shader, or NULL on failure.
 */
pco_shader *pco_shader_create(pco_ctx *ctx, nir_shader *nir, void *mem_ctx)
{
   pco_shader *shader = rzalloc_size(mem_ctx, sizeof(*shader));

   shader->ctx = ctx;
   shader->nir = nir;
   shader->stage = nir->info.stage;
   shader->name = ralloc_strdup(shader, nir->info.name);
   shader->is_internal = nir->info.internal;
   shader->is_grouped = false;
   list_inithead(&shader->funcs);

   return shader;
}

/**
 * \brief Sets up a PCO cf node.
 *
 * \param[in,out] cf_node PCO cf node.
 * \param[in] type CF node type.
 */
static inline void init_cf_node(pco_cf_node *cf_node,
                                enum pco_cf_node_type type)
{
   cf_node->type = type;
   cf_node->parent = NULL;
}

/**
 * \brief Allocates and sets up a PCO function.
 *
 * \param[in,out] shader PCO shader.
 * \param[in] type The function type.
 * \param[in] num_params The number of parameters.
 * \return The PCO function, or NULL on failure.
 */
pco_func *pco_func_create(pco_shader *shader,
                          enum pco_func_type type,
                          unsigned num_params)
{
   pco_func *func = rzalloc_size(shader, sizeof(*func));
   pco_func *preamble = pco_preamble(shader);

   /* Add the function to the shader; preamble goes first, then entrypoint.
    * The rest of the functions will get appended.
    */
   if (type == PCO_FUNC_TYPE_PREAMBLE) {
      assert(!preamble);
      list_add(&func->link, &shader->funcs);
   } else if (type == PCO_FUNC_TYPE_ENTRYPOINT) {
      assert(!pco_entrypoint(shader));
      if (!preamble)
         list_add(&func->link, &shader->funcs);
      else
         list_add(&func->link, &preamble->link);
   } else {
      list_addtail(&func->link, &shader->funcs);
   }

   init_cf_node(&func->cf_node, PCO_CF_NODE_TYPE_FUNC);
   func->parent_shader = shader;
   func->type = type;
   func->index = shader->next_func++;

   list_inithead(&func->body);

   func->num_params = num_params;
   if (num_params) {
      func->params =
         rzalloc_array_size(func, sizeof(*func->params), num_params);
   }

   func->vec_infos = _mesa_hash_table_u64_create(func);

   func->enc_offset = ~0U;

   return func;
}

/**
 * \brief Allocates and sets up a PCO block.
 *
 * \param[in,out] func Parent function.
 * \return The PCO block, or NULL on failure.
 */
pco_block *pco_block_create(pco_func *func)
{
   pco_block *block = rzalloc_size(func, sizeof(*block));

   init_cf_node(&block->cf_node, PCO_CF_NODE_TYPE_BLOCK);
   block->parent_func = func;
   list_inithead(&block->instrs);
   block->index = func->next_block++;

   return block;
}

/**
 * \brief Allocates and sets up a PCO if construct.
 *
 * \param[in,out] func Parent function.
 * \return The PCO if construct, or NULL on failure.
 */
pco_if *pco_if_create(pco_func *func)
{
   pco_if *pif = rzalloc_size(func, sizeof(*pif));

   init_cf_node(&pif->cf_node, PCO_CF_NODE_TYPE_IF);
   pif->parent_func = func;
   list_inithead(&pif->prologue);
   list_inithead(&pif->then_body);
   list_inithead(&pif->interlogue);
   list_inithead(&pif->else_body);
   list_inithead(&pif->epilogue);
   pif->index = func->next_if++;

   return pif;
}

/**
 * \brief Allocates and sets up a PCO loop.
 *
 * \param[in,out] func Parent function.
 * \return The PCO loop, or NULL on failure.
 */
pco_loop *pco_loop_create(pco_func *func)
{
   pco_loop *loop = rzalloc_size(func, sizeof(*loop));

   init_cf_node(&loop->cf_node, PCO_CF_NODE_TYPE_LOOP);
   loop->parent_func = func;
   list_inithead(&loop->prologue);
   list_inithead(&loop->body);
   list_inithead(&loop->interlogue);
   list_inithead(&loop->epilogue);
   loop->index = func->next_loop++;

   return loop;
}

/**
 * \brief Allocates and sets up a PCO instruction.
 *
 * \param[in,out] func Parent function.
 * \param[in] num_dests Number of destinations.
 * \param[in] num_srcs Number of sources.
 * \return The PCO instruction, or NULL on failure.
 */
pco_instr *
pco_instr_create(pco_func *func, unsigned num_dests, unsigned num_srcs)
{
   pco_instr *instr;
   unsigned size = sizeof(*instr);
   size += num_dests * sizeof(*instr->dest);
   size += num_srcs * sizeof(*instr->src);

   instr = rzalloc_size(func, size);

   instr->parent_func = func;

   instr->num_dests = num_dests;
   instr->dest = (pco_ref *)(instr + 1);

   instr->num_srcs = num_srcs;
   instr->src = instr->dest + num_dests;

   list_inithead(&instr->phi_srcs);

   instr->index = func->next_instr++;

   return instr;
}

/**
 * \brief Allocates and sets up a PCO instruction group.
 *
 * \param[in,out] func Parent function.
 * \return The PCO instruction group, or NULL on failure.
 */
pco_igrp *pco_igrp_create(pco_func *func)
{
   pco_igrp *igrp = rzalloc_size(func, sizeof(*igrp));

   igrp->parent_func = func;
   igrp->index = func->next_igrp++;

   return igrp;
}

/**
 * \brief Deletes a PCO instruction.
 *
 * \param[in,out] instr PCO instruction.
 */
void pco_instr_delete(pco_instr *instr)
{
   list_del(&instr->link);
   ralloc_free(instr);
}

/**
 * \brief Returns the shader data.
 *
 * \param[in] shader PCO shader.
 */
pco_data *pco_shader_data(pco_shader *shader)
{
   return &shader->data;
}

/**
 * \brief Returns precompilation data for a shader.
 *
 * \param[in] shader PCO shader.
 * \return The precompilation data.
 */
pco_precomp_data pco_get_precomp_data(pco_shader *shader)
{
   assert(pco_shader_binary_size(shader));

   unsigned size_dwords = pco_shader_binary_size(shader) / sizeof(uint32_t);
   assert(size_dwords <= UINT16_MAX);

   return (pco_precomp_data){
      .temps = shader->data.common.temps,
      .vtxins = shader->data.common.vtxins,
      .coeffs = shader->data.common.coeffs,
      .shareds = shader->data.common.shareds,
      .size_dwords = size_dwords,
   };
}

/**
 * \brief Returns statistics for a shader.
 *
 * \param[in] shader PCO shader.
 * \return The shader statistics.
 */
struct pvr_stats pco_get_pvr_stats(pco_shader *shader)
{
   const bool is_volcanic =
      shader->ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC;
   if (!is_volcanic)
      assert(shader->is_grouped);

   unsigned shader_size = pco_shader_binary_size(shader);
   if (shader->encode_status == PCO_ENCODE_STATUS_OK)
      assert(shader_size > 0);

   unsigned loop_count = 0;
   unsigned igrp_count = 0;

   unsigned main_count = 0;
   unsigned bitwise_count = 0;
   unsigned control_count = 0;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_loop_in_func (loop, func) {
         loop_count++;
      }
      if (shader->is_grouped) {
         pco_foreach_igrp_in_func (igrp, func) {
            igrp_count++;
            switch (igrp->hdr.alutype) {
            case PCO_ALUTYPE_MAIN:
               main_count++;
               break;

            case PCO_ALUTYPE_BITWISE:
               bitwise_count++;
               break;

            case PCO_ALUTYPE_CONTROL:
               control_count++;
               break;

            default:
               UNREACHABLE("Invalid pco_alutype");
            }
         }
      } else {
         pco_foreach_instr_in_func (instr, func) {
            igrp_count++;
            switch (instr->op) {
            case PCO_OP_LOGICAL:
            case PCO_OP_SHIFT:
            case PCO_OP_UBFE:
            case PCO_OP_IBFE:
            case PCO_OP_BFI:
            case PCO_OP_COPYSIGN:
            case PCO_OP_CBS:
            case PCO_OP_FTB:
            case PCO_OP_REV:
            case PCO_OP_SHUFFLE:
            case PCO_OP_MOVI32:
               bitwise_count++;
               break;

            case PCO_OP_BR:
            case PCO_OP_BR_NEXT:
            case PCO_OP_BR_SKIP_NEXT:
            case PCO_OP_CNDST:
            case PCO_OP_CNDEF:
            case PCO_OP_CNDSM:
            case PCO_OP_CNDLT:
            case PCO_OP_CNDEND:
            case PCO_OP_MUTEX:
            case PCO_OP_NOP:
            case PCO_OP_WDF:
            case PCO_OP_WOP:
            case PCO_OP_SAVL:
               control_count++;
               break;

            default:
               main_count++;
               break;
            }
         }
      }
   }

   return (struct pvr_stats){
      .isa = PVR_STAT_ROGUE,
      .rogue = (struct rogue_stats) {
         .code_size = shader_size,
         .scratch_size = shader->data.common.scratch,
         .spill_count = shader->data.common.spilled_temps,
         .temp_count = shader->data.common.temps,
         .vtxin_count = shader->data.common.vtxins,
         .loop_count = loop_count,
         .inst_group_count = igrp_count,
         .main_inst_group_count = main_count,
         .bitwise_inst_group_count = bitwise_count,
         .control_inst_group_count = control_count,
      },
   };
}

enum pco_pck_format pco_pipe_to_pck_format(enum pipe_format format,
                                           bool *scale,
                                           bool *roundzero,
                                           bool *split)
{
   enum pco_pck_format pck_format = ~0;
   *scale = false;
   *roundzero = false;
   *split = false;

   switch (format) {
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_R8G8B8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_UNORM:
      pck_format = PCO_PCK_FORMAT_U8888;
      *scale = true;
      break;

   case PIPE_FORMAT_R8_SNORM:
   case PIPE_FORMAT_R8G8_SNORM:
   case PIPE_FORMAT_R8G8B8_SNORM:
   case PIPE_FORMAT_R8G8B8A8_SNORM:
      pck_format = PCO_PCK_FORMAT_S8888;
      *scale = true;
      break;

   case PIPE_FORMAT_R11G11B10_FLOAT:
      pck_format = PCO_PCK_FORMAT_F111110;
      break;

   /* TODO: better way to do the 1x2 component. */
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
      pck_format = PCO_PCK_FORMAT_U1010102;
      *scale = true;
      break;

   /* TODO: better way to do the 1x2 component. */
   case PIPE_FORMAT_R10G10B10A2_SNORM:
   case PIPE_FORMAT_B10G10R10A2_SNORM:
      pck_format = PCO_PCK_FORMAT_S1010102;
      *scale = true;
      break;

   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
      pck_format = PCO_PCK_FORMAT_F16F16;
      *split = true;
      break;

   case PIPE_FORMAT_R16_UNORM:
   case PIPE_FORMAT_R16G16_UNORM:
   case PIPE_FORMAT_R16G16B16_UNORM:
   case PIPE_FORMAT_R16G16B16A16_UNORM:
      pck_format = PCO_PCK_FORMAT_U1616;
      *scale = true;
      *split = true;
      break;

   case PIPE_FORMAT_R16_SNORM:
   case PIPE_FORMAT_R16G16_SNORM:
   case PIPE_FORMAT_R16G16B16_SNORM:
   case PIPE_FORMAT_R16G16B16A16_SNORM:
      pck_format = PCO_PCK_FORMAT_S1616;
      *scale = true;
      *split = true;
      break;

   default:
      break;
   }

   return pck_format;
}

static uint32_t pck_info_store_bits(uint32_t pck_format, unsigned bytes)
{
   if (pck_format != PCO_PCK_FORMAT_U8888 &&
       pck_format != PCO_PCK_FORMAT_F16F16 &&
       pck_format != PCO_PCK_FORMAT_F111110 &&
       pck_format != PVR_PCK_FORMAT_INVALID)
      return 0U;

   switch (bytes) {
   case 1U:
      return PVR_PCK_INFO_STORE_BYTE_BIT;
   case 2U:
      return PVR_PCK_INFO_STORE_DOUBLE_BIT;
   case 4U:
      return PVR_PCK_INFO_STORE_LARGE_BIT;
   case 8U:
      return PVR_PCK_INFO_STORE_LARGE_BIT | PVR_PCK_INFO_STORE_DOUBLE_BIT;
   default:
      return 0U;
   }
}

uint32_t pco_setup_pck_info(enum pipe_format format)
{
   bool scale = false;
   bool roundzero = false;
   bool split = false;
   enum pco_pck_format pck_format =
      pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

   /* Invalidate the format bits, but clear the rest so they can still be set. */
   if (pck_format == ~0)
      pck_format = PVR_PCK_FORMAT_INVALID;

   uint32_t pck_info = pck_format;
   if (split)
      pck_info |= PVR_PCK_INFO_SPLIT_BIT;

   if (scale)
      pck_info |= PVR_PCK_INFO_SCALE_BIT;

   if (roundzero)
      pck_info |= PVR_PCK_INFO_ROUNDZERO_BIT;

   if (util_format_is_unorm(format))
      pck_info |= PVR_PCK_INFO_UNORM_BIT;

   if (format != PIPE_FORMAT_NONE) {
      const uint32_t bytes = util_format_get_blocksize(format);
      pck_info |= (bytes & ((1U << PVR_PCK_INFO_BYTES_LENGTH) - 1U))
                  << PVR_PCK_INFO_BYTES_OFFSET;

      const struct util_format_description *desc = util_format_description(format);
      if (util_format_is_pure_integer(format) && desc->nr_channels > 1U &&
          desc->channel[0].size < 32U) {
         pck_info |= desc->channel[0].size << PVR_PCK_INFO_INT_BITS_OFFSET;
      } else {
         pck_info |= pck_info_store_bits(pck_format, bytes);
      }
   }

   return pck_info;
}
