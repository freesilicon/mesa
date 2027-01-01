/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ir.c
 *
 * \brief PCO IR-specific functions.
 */

#include "pco.h"
#include "pco_internal.h"
#include "util/u_debug.h"

#include <stdbool.h>
#include <stdio.h>

/**
 * \brief Runs passes on a PCO shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] shader PCO shader.
 */
void pco_process_ir(pco_ctx *ctx, pco_shader *shader)
{
   pco_validate_shader(shader, "before passes");

   pco_diag_set_phase(PCO_COMPILE_PHASE_OPT);
   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt);

   pco_diag_set_phase(PCO_COMPILE_PHASE_DCE);
   bool progress;
   do {
      pco_diag_inc_iter();
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   pco_diag_set_phase(PCO_COMPILE_PHASE_BOOL);
   PCO_PASS(_, shader, pco_bool);
   pco_diag_set_phase(PCO_COMPILE_PHASE_CF);
   PCO_PASS(_, shader, pco_cf);

   pco_diag_set_phase(PCO_COMPILE_PHASE_OPT);
   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      PCO_PASS(_, shader, pco_volcanic_opt_sink_splat_vecs);
   PCO_PASS(_, shader, pco_shrink_vecs);
   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      PCO_PASS(_, shader, pco_volcanic_opt_narrow_pck_prog);
      PCO_PASS(_, shader, pco_volcanic_opt_cse_vecs);
   }

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt_comp_only_vecs);
   PCO_PASS(_, shader, pco_opt);

   pco_diag_set_phase(PCO_COMPILE_PHASE_DCE);
   do {
      pco_diag_inc_iter();
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       debug_get_bool_option("PVR_VOLCANIC_S8888_UNPCK", true)) {
      progress = false;
      PCO_PASS(progress, shader, pco_volcanic_opt_s8888);
      if (progress)
         PCO_PASS(_, shader, pco_dce);
   }

   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC) {
      PCO_PASS(_, shader, pco_volcanic_opt_reuse_consts);
      PCO_PASS(_, shader, pco_volcanic_opt_cse_sh_ops);
   }

   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC &&
       (ctx->dev_info->ident.device_id == 0x71244812 ||
        ctx->dev_info->ident.device_id == 0x70244810)) {
      progress = false;
      PCO_PASS(progress, shader, pco_volcanic_opt_ffrc);
      if (progress)
         PCO_PASS(_, shader, pco_dce);
   }

   /* TODO: schedule after RA instead as e.g. vecs may no longer be the first
    * time a drc result is used.
    */
   pco_diag_set_phase(PCO_COMPILE_PHASE_SCHED);
   PCO_PASS(_, shader, pco_schedule);
   pco_diag_set_phase(PCO_COMPILE_PHASE_LEGALIZE);
   PCO_PASS(_, shader, pco_pre_ra_legalize);
   pco_diag_set_phase(PCO_COMPILE_PHASE_RA);
   PCO_PASS(_, shader, pco_ra);
   if (shader->encode_status != PCO_ENCODE_STATUS_NOT_ENCODED)
      return;
   pco_diag_set_phase(PCO_COMPILE_PHASE_LEGALIZE);
   PCO_PASS(_, shader, pco_post_ra_legalize);
   if (ctx->dev_info->ident.arch == PVR_DEVICE_ARCH_VOLCANIC)
      PCO_PASS(_, shader, pco_volcanic_opt_loops);
   PCO_PASS(_, shader, pco_end);
   if (ctx->dev_info->ident.arch != PVR_DEVICE_ARCH_VOLCANIC)
      PCO_PASS(_, shader, pco_group_instrs);

   pco_validate_shader(shader, "after passes");

   if (pco_should_print_shader(shader))
      pco_print_shader(shader, stdout, "after passes");
}
