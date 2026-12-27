/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_H
#define PCO_H

/**
 * \file pco.h
 *
 * \brief Main compiler interface header.
 */

#include "compiler/nir/nir.h"
#include "pvr_device_info.h"
#include "util/u_math.h"

#include <stdatomic.h>

/** Compiler phases exposed for opt-in stall diagnostics (FreePVRStats). */
enum pco_compile_phase {
   PCO_COMPILE_PHASE_NONE = 0,
   PCO_COMPILE_PHASE_SPIRV_TO_NIR,
   PCO_COMPILE_PHASE_NIR_PREPROCESS,
   PCO_COMPILE_PHASE_NIR_OPT,
   PCO_COMPILE_PHASE_NIR_LOWER,
   PCO_COMPILE_PHASE_NIR_LINK,
   PCO_COMPILE_PHASE_NIR_POSTPROCESS,
   PCO_COMPILE_PHASE_TRANS_NIR,
   PCO_COMPILE_PHASE_OPT,
   PCO_COMPILE_PHASE_DCE,
   PCO_COMPILE_PHASE_BOOL,
   PCO_COMPILE_PHASE_CF,
   PCO_COMPILE_PHASE_SCHED,
   PCO_COMPILE_PHASE_RA,
   PCO_COMPILE_PHASE_LEGALIZE,
   PCO_COMPILE_PHASE_ENCODE,
   PCO_COMPILE_PHASE_COUNT,
};

void pco_set_compile_diag_ptrs(_Atomic uint32_t *phase_ptr,
                               _Atomic uint32_t *iter_ptr);
void pco_set_compile_diag_substep_ptr(_Atomic uint32_t *substep_ptr);

/* Defines. */
#define PCO_REG_UNUSED (~0U)
#define PCO_GLOBAL_SHMEM_STRIDE_ALIGN 16U

static inline uint32_t pco_global_shmem_stride(uint32_t shared_size)
{
   return ALIGN_POT(shared_size, PCO_GLOBAL_SHMEM_STRIDE_ALIGN);
}

/* Driver-specific forward-declarations. */
struct pvr_device_runtime_info;

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;
typedef struct _pco_ctx pco_ctx;
typedef struct _pco_data pco_data;

/** Encoding status for a compiled PCO shader. */
enum pco_encode_status {
   /** pco_encode_ir() has not been run on this shader yet. */
   PCO_ENCODE_STATUS_NOT_ENCODED = 0,
   /** Binary encoding succeeded for the target architecture. */
   PCO_ENCODE_STATUS_OK,
   /** Target architecture USC ISA binary encoding is not yet implemented. */
   PCO_ENCODE_STATUS_UNSUPPORTED_ARCH_ISA,
};

/** Target architecture capabilities and Volcanic delta exposed by PCO. */
struct pco_target_info {
   enum pvr_device_arch arch;
   uint32_t subgroup_size;
   uint32_t ballot_bit_size;
   uint32_t ballot_components;
   uint32_t max_instances_per_task;
   uint32_t num_spus;
   uint32_t num_clusters;
   uint32_t tile_size_x;
   uint32_t tile_size_y;
   uint32_t mmu_version;
   uint32_t fbcdc_algorithm;
   uint32_t fbcdc_architecture;
   bool uses_volcanic_usc_isa;
   bool binary_encoding_supported;
   bool supports_bda_40bit_global;
   bool has_brn65104;
   bool has_brn69700;
   bool has_brn74812;
   bool has_brn77899;
   uint32_t max_compute_workgroup_invocations;
   uint32_t max_compute_workgroup_subgroups;
   uint32_t usc_slots;
   uint32_t unified_store_depth;
};

void pco_get_target_info(const struct pvr_device_info *dev_info,
                         struct pco_target_info *info_out);
bool pco_arch_supports_binary_encoding(const struct pvr_device_info *dev_info);

pco_ctx *pco_ctx_create(const struct pvr_device_info *dev_info,
                        const struct pvr_device_runtime_info *dev_runtime_info,
                        void *mem_ctx);
void pco_ctx_setup_usclib(pco_ctx *ctx, const void *data, unsigned size);
void pco_ctx_update_dev_info(pco_ctx *ctx,
                             const struct pvr_device_info *dev_info);
const struct spirv_to_nir_options *pco_spirv_options(void);
const nir_shader_compiler_options *pco_nir_options(void);
const struct spirv_to_nir_options *pco_ctx_spirv_options(const pco_ctx *ctx);
const nir_shader_compiler_options *pco_ctx_nir_options(const pco_ctx *ctx);
uint32_t pco_ctx_subgroup_size(const pco_ctx *ctx);

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data, bool algebraic);
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data);
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer);
bool pco_nir_find_missing_binding(nir_shader *nir,
                                  const pco_data *data,
                                  unsigned *desc_set,
                                  unsigned *binding);
void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
bool pco_lower_vertex_inputs(nir_shader *nir, pco_data *data);
void pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);

pco_shader *
pco_trans_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data, void *mem_ctx);
void pco_process_ir(pco_ctx *ctx, pco_shader *shader);
void pco_encode_ir(pco_ctx *ctx, pco_shader *shader);

pco_data *pco_shader_data(pco_shader *shader);

unsigned pco_shader_binary_size(pco_shader *shader);
const void *pco_shader_binary_data(pco_shader *shader);
enum pco_encode_status pco_shader_encode_status(const pco_shader *shader);

unsigned pco_volcanic_shmem_budget(const pco_ctx *ctx);
unsigned pco_volcanic_alu_const_reserve(nir_shader *nir);
bool pco_volcanic_elide_array_tao(void);
bool pco_volcanic_can_try_cross_block_load_merge(const pco_ctx *ctx,
                                                 nir_shader *nir,
                                                 const pco_data *data);

void pco_validate_shader(pco_shader *shader, const char *when);

void pco_print_shader_stats(pco_shader *shader, FILE *fp);
void pco_print_shader(pco_shader *shader, FILE *fp, const char *when);
void pco_print_binary(pco_shader *shader, FILE *fp, const char *when);

#include "compiler/nir/nir_builder.h"

nir_def *pco_tess_count(nir_builder *b,
                        nir_def *outer,
                        nir_def *inner,
                        nir_def *domain,
                        nir_def *spacing,
                        nir_def *point_mode);

typedef struct _pco_smp_params {
   nir_def *tex_state;
   nir_def *smp_state;

   nir_alu_type dest_type;

   enum glsl_sampler_dim sampler_dim;

   bool nncoords;
   nir_def *coords;
   nir_def *array_index;
   nir_def *dref;

   nir_def *proj;

   nir_def *lod_bias;
   nir_def *lod_replace;
   nir_def *lod_ddx;
   nir_def *lod_ddy;

   nir_def *addr_lo;
   nir_def *addr_hi;

   nir_def *offset;
   nir_def *ms_index;

   nir_def *write_data;
   uint8_t write_bytes;

   bool sample_coeffs;
   bool sample_raw;
   unsigned sample_components;

   bool int_mode;
} pco_smp_params;
nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params);

enum pco_pck_format pco_pipe_to_pck_format(enum pipe_format format,
                                           bool *scale,
                                           bool *roundzero,
                                           bool *split);
uint32_t pco_setup_pck_info(enum pipe_format format);
#endif /* PCO_H */
