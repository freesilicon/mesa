/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_volcanic_csb.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"

void pvr_volcanic_pack_cdm_kernel(
   const struct pvr_volcanic_cdm_kernel_info *info,
   uint32_t *dwords_out)
{
   assert(info->max_instances > 0U &&
          info->max_instances <= VOLCANIC_MAX_INSTANCES_PER_TASK);

   pvr_csb_pack (&dwords_out[0], CDMCTRL_KERNEL0, k0) {
      k0.block_type = info->use_ext_block_type
                         ? VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL_EXT
                         : VOLCANIC_CDMCTRL_BLOCK_TYPE_COMPUTE_KERNEL;
      k0.indirect_present = info->indirect_addr.addr != 0;
      k0.event_object_present = info->event_object_present;
      k0.pds_seq_dep = info->pds_seq_dep;
      k0.wg_mode = info->wg_mode;
      k0.usc_unified_size = info->usc_unified_size;
      k0.pds_temp_size = info->pds_temp_size;
      k0.pds_data_size = info->pds_data_size;
      k0.usc_target = info->usc_target;
   }

   pvr_csb_pack (&dwords_out[1], CDMCTRL_KERNEL1, k1) {
      k1.data_addr = info->pds_data_addr;
      k1.sd_type = info->sd_type;
      k1.usc_common_shared = info->usc_common_shared;
   }

   pvr_csb_pack (&dwords_out[2], CDMCTRL_KERNEL2, k2) {
      k2.code_addr = info->pds_code_addr;
   }

   if (info->indirect_addr.addr) {
      pvr_csb_pack (&dwords_out[3], CDMCTRL_KERNEL6, k6) {
         k6.indirect_addrmsb = info->indirect_addr;
      }
      pvr_csb_pack (&dwords_out[4], CDMCTRL_KERNEL7, k7) {
         k7.indirect_addrlsb = info->indirect_addr;
      }
   } else {
      pvr_csb_pack (&dwords_out[3], CDMCTRL_KERNEL3, k3) {
         k3.workgroup_x = info->workgroup_x;
      }
      pvr_csb_pack (&dwords_out[4], CDMCTRL_KERNEL4, k4) {
         k4.workgroup_y = info->workgroup_y;
      }
      pvr_csb_pack (&dwords_out[5], CDMCTRL_KERNEL5, k5) {
         k5.workgroup_z = info->workgroup_z;
      }
   }

   const unsigned end = pvr_volcanic_cdm_kernel_dwords(info);
   pvr_csb_pack (&dwords_out[end - 2], CDMCTRL_KERNEL8, k8) {
      /* Volcanic CDMCTRL_KERNEL8.max_instances encodes 0 = max (128),
       * 1..127 = 1..127 instances per task.
       */
      k8.max_instances = info->max_instances == VOLCANIC_MAX_INSTANCES_PER_TASK
                            ? 0U
                            : info->max_instances;
      k8.event_type = info->event_type;
      k8.usc_common_size = info->usc_common_size;
   }

   pvr_csb_pack (&dwords_out[end - 1], CDMCTRL_KERNEL9, k9) {
      k9.workgroup_size_x = info->workgroup_size_x - 1U;
      k9.workgroup_size_y = info->workgroup_size_y - 1U;
      k9.workgroup_size_z = info->workgroup_size_z - 1U;
   }
}

void pvr_volcanic_pack_cdm_stream_link(pvr_dev_addr_t target_addr,
                                       uint32_t dwords_out[static 2])
{
   pvr_csb_pack (&dwords_out[0], CDMCTRL_STREAM_LINK0, link0) {
      link0.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_LINK;
      link0.link_addrmsb = target_addr;
   }

   pvr_csb_pack (&dwords_out[1], CDMCTRL_STREAM_LINK1, link1) {
      link1.link_addrlsb = target_addr;
   }
}

uint32_t pvr_volcanic_pack_cdm_terminate(void)
{
   uint32_t word = 0U;

   /* Note: On Volcanic DXT-48-1536, block_type=2 (0x80000000) is STREAM_RETURN
    * (pops from CDM Stack State CR 0x0598) for sub-streams invoked via
    * STREAM_LINK with return. Primary CDM streams terminate via
    * pvr_volcanic_pack_cdm_terminate_kernel() (block_type=3 + BIT(28)).
    */
   pvr_csb_pack (&word, CDMCTRL_STREAM_TERMINATE, term) {
      term.block_type = VOLCANIC_CDMCTRL_BLOCK_TYPE_STREAM_TERMINATE;
   }

   return word;
}

void pvr_volcanic_pack_cdm_usc_flush_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t usc_common_size_chunks,
                                            uint32_t max_instances,
                                            uint32_t dwords_out[static 8])
{
   /* Volcanic CDM USC drain / memory-flush block emitted before a PDS fence on
    * compute barriers, shared-register reloads, and stream termination:
    * block_type=0 (COMPUTE_KERNEL), sd_type=USC (2), usc_common_shared=1,
    * usc_target=ALL, 1x1x1 workgroup. Stalls across all clusters until prior
    * USC compute waves complete before launching the drain/flush USC task.
    */
   const struct pvr_volcanic_cdm_kernel_info info = {
      .use_ext_block_type = false,
      .event_object_present = false,
      .pds_seq_dep = false,
      .wg_mode = 0U,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = pds_data_size_chunks,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = pds_data_offset,
      .pds_code_addr = pds_code_offset,
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_USC,
      .usc_common_shared = true,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = max_instances,
      .event_type = 0U,
      .usc_common_size = usc_common_size_chunks,
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_volcanic_pack_cdm_kernel(&info, dwords_out);
}

void pvr_volcanic_pack_cdm_usc_drain_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t dwords_out[static 8])
{
   pvr_volcanic_pack_cdm_usc_flush_kernel(pds_data_offset,
                                          pds_code_offset,
                                          pds_data_size_chunks,
                                          0U,
                                          1U,
                                          dwords_out);
}

void pvr_volcanic_pack_cdm_fence_kernel_dep(pvr_dev_addr_t pds_data_offset,
                                          pvr_dev_addr_t pds_code_offset,
                                          uint32_t pds_data_size_chunks,
                                          uint32_t sd_type,
                                          bool use_ext_block_type,
                                          bool pds_seq_dep,
                                          uint32_t dwords_out[static 8])
{
   /* Volcanic CDM non-terminating PDS fence block: both CSF4 and CSF5 use
    * block_type=3 (COMPUTE_KERNEL_EXT), while CSF5 sets pds_seq_dep=true and
    * CSF4 leaves pds_seq_dep=false after the preceding USC flush block.
    */
   const struct pvr_volcanic_cdm_kernel_info info = {
      .use_ext_block_type = use_ext_block_type,
      .event_object_present = false,
      .pds_seq_dep = pds_seq_dep,
      .wg_mode = 0U,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = pds_data_size_chunks,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = pds_data_offset,
      .pds_code_addr = pds_code_offset,
      .sd_type = sd_type,
      .usc_common_shared = false,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 1U,
      .event_type = 0U,
      .usc_common_size = 0U,
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_volcanic_pack_cdm_kernel(&info, dwords_out);
}

void pvr_volcanic_pack_cdm_fence_kernel(pvr_dev_addr_t pds_data_offset,
                                       pvr_dev_addr_t pds_code_offset,
                                       uint32_t pds_data_size_chunks,
                                       uint32_t dwords_out[static 8])
{
   pvr_volcanic_pack_cdm_fence_kernel_dep(pds_data_offset,
                                          pds_code_offset,
                                          pds_data_size_chunks,
                                          VOLCANIC_CDMCTRL_SD_TYPE_PDS,
                                          true,
                                          true,
                                          dwords_out);
}

void pvr_volcanic_pack_cdm_terminate_kernel(pvr_dev_addr_t pds_data_offset,
                                            pvr_dev_addr_t pds_code_offset,
                                            uint32_t pds_data_size_chunks,
                                            uint32_t dwords_out[static 8])
{
   /* Volcanic primary CDM stream dealloc-fence-and-terminate block:
    * block_type=3 (COMPUTE_KERNEL_EXT) + event_object_present (BIT(28),
    * terminate) + pds_seq_dep (BIT(27)), sd_type=PDS, usc_common_shared=1,
    * usc_target=ALL, 1x1x1 workgroup, max_instances=1.
    */
   const struct pvr_volcanic_cdm_kernel_info info = {
      .use_ext_block_type = true,
      .event_object_present = true,
      .pds_seq_dep = true,
      .wg_mode = 0U,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = pds_data_size_chunks,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = pds_data_offset,
      .pds_code_addr = pds_code_offset,
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
      .usc_common_shared = true,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 1U,
      .event_type = 0U,
      .usc_common_size = 0U,
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_volcanic_pack_cdm_kernel(&info, dwords_out);
}

/* The rate is one two-bit field on both packet layouts. SELECTIVE does
 * not provide per-sample depth feedback for a sample-shaded fragment.
 */
static enum VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE doutu_rate(bool sample_rate)
{
   return sample_rate ? VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE_FULL
                      : VOLCANIC_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE;
}

uint64_t pvr_volcanic_pack_pds_doutu_src0(pvr_dev_addr_t usc_exec_offset,
                                          uint32_t usc_temps,
                                          bool mode,
                                          bool sample_rate)
{
   const uint32_t temps_2reg = (usc_temps + 1U) >> 1;
   uint64_t word = 0U;

   assert((usc_exec_offset.addr & 3U) == 0U);
   assert(temps_2reg <= 0x7fU);

   pvr_csb_pack (&word, PDSINST_DOUT_FIELDS_DOUTU_SRC0, doutu) {
      doutu.temps = temps_2reg;
      doutu.sample_rate = doutu_rate(sample_rate);
      doutu.mode = mode;
      doutu.exe_addr = PVR_DEV_ADDR(usc_exec_offset.addr & UINT64_C(0xffffffff));
   }

   return word;
}

uint64_t pvr_volcanic_pack_pds_doutu_src0_for_dev(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t usc_exec_offset,
   uint32_t usc_temps,
   bool mode,
   bool sample_rate)
{
   const uint32_t cdm_csf =
      dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
               : 5U;
   if (cdm_csf < 5U) {
      const uint32_t temps_2reg = (usc_temps + 1U) >> 1;
      assert((usc_exec_offset.addr & 3U) == 0U);
      assert(temps_2reg <= 0x7fU);
      /* CSF4 places the rate at [34:33] rather than [32:31]. */
      return (usc_exec_offset.addr & UINT64_C(0xfffffffc)) |
             ((uint64_t)(mode ? 1U : 0U) << 32) |
             ((uint64_t)doutu_rate(sample_rate) << 33) |
             ((uint64_t)temps_2reg << 35);
   }

   return pvr_volcanic_pack_pds_doutu_src0(
      usc_exec_offset, usc_temps, mode, sample_rate);
}

/* Noipa: GCC analyzes the visible definition when pack is inlined/called
 * from the kick loop in pvr_volcanic_emit_sh_dma_pds and miscompiles it
 * (src0 constant-folded to 0 at -O2; correct at -O0, correct when
 * called across TUs, correct standalone). Treat as opaque so callers
 * really reload the out-parameters. repr: pvr_volcanic_csbgen_test. */
#if __has_attribute(noipa)
__attribute__((noipa))
#endif
void
pvr_volcanic_pack_pds_doutd_dma(uint32_t dest_offset_dwords,
                                      uint32_t bsize_dwords,
                                      pvr_dev_addr_t src_addr,
                                      uint32_t dest_store,
                                      bool last,
                                      uint64_t *src0_out,
                                      uint32_t *src1_out)
{
   assert(dest_offset_dwords <= 0x1fffU);
   assert(bsize_dwords <= 0xfffU);

   pvr_csb_pack (src0_out, PDSINST_DOUT_FIELDS_DOUTD_SRC0, src0) {
      src0.sbase = PVR_DEV_ADDR(src_addr.addr & ((UINT64_C(1) << 48) - 1U));
   }

   pvr_csb_pack (src1_out, PDSINST_DOUT_FIELDS_DOUTD_SRC1, src1) {
      src1.last = last;
      src1.dest = dest_store;
      src1.doffset = dest_offset_dwords;
      src1.bsize = bsize_dwords;
   }
}

uint32_t pvr_volcanic_pack_pds_doutw_src1(uint32_t dest_group_4dw,
                                          uint32_t wmask,
                                          uint32_t swizzle,
                                          uint32_t dest_store,
                                          bool last)
{
   uint32_t word = 0U;

   assert(dest_group_4dw <= 0x1fffU);
   assert(wmask <= 0xfU);
   assert(swizzle <= 0xffU);

   pvr_csb_pack (&word, PDSINST_DOUT_FIELDS_DOUTW_SRC1, src1) {
      src1.last = last;
      src1.dest = dest_store;
      src1.doffset = dest_group_4dw;
      src1.swizzle = swizzle;
      src1.wmask = wmask;
   }

   return word;
}

static inline uint32_t pvr_volcanic_pack_pds_inst_dout(uint32_t subop,
                                                       bool cc,
                                                       bool end,
                                                       uint32_t src0_reg64_idx,
                                                       uint32_t src1_reg32_idx)
{
   /* Verified Volcanic DOUT instruction layout:
    *   [31:28] = 0xf
    *   [27]    = cc
    *   [26]    = end
    *   [19:11] = src1 (9-bit 32-bit register/constant index)
    *   [10:3]  = src0 (8-bit 64-bit register/constant index; 0x60+ = temp64)
    *   [2:0]   = sub-opcode (0=DOUTD, 1=DOUTW, 2=DOUTU, 3=DOUTC, 4=DOUTI)
    */
   assert(src0_reg64_idx <= 0xffU);
   assert(src1_reg32_idx <= 0x1ffU);

   return 0xf0000000U | ((uint32_t)cc << 27) | ((uint32_t)end << 26) |
          ((src1_reg32_idx & 0x1ffU) << 11) |
          ((src0_reg64_idx & 0xffU) << 3) | (subop & 0x7U);
}

uint32_t pvr_volcanic_pack_pds_inst_doutd(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx)
{
   return pvr_volcanic_pack_pds_inst_dout(0U,
                                          cc,
                                          end,
                                          src0_reg64_idx,
                                          src1_reg32_idx);
}

uint32_t pvr_volcanic_pack_pds_inst_doutw(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx)
{
   return pvr_volcanic_pack_pds_inst_dout(1U,
                                          cc,
                                          end,
                                          src0_reg64_idx,
                                          src1_reg32_idx);
}

uint32_t pvr_volcanic_pack_pds_inst_doutu(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx)
{
   return pvr_volcanic_pack_pds_inst_dout(2U,
                                          cc,
                                          end,
                                          src0_reg64_idx,
                                          src1_reg32_idx);
}

uint32_t pvr_volcanic_pack_pds_inst_doutc(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx)
{
   return pvr_volcanic_pack_pds_inst_dout(3U,
                                          cc,
                                          end,
                                          src0_reg64_idx,
                                          src1_reg32_idx);
}

uint32_t pvr_volcanic_pack_pds_inst_douti(bool cc,
                                          bool end,
                                          uint32_t src0_reg64_idx,
                                          uint32_t src1_reg32_idx)
{
   return pvr_volcanic_pack_pds_inst_dout(4U,
                                          cc,
                                          end,
                                          src0_reg64_idx,
                                          src1_reg32_idx);
}

uint32_t pvr_volcanic_pack_pds_inst_bra(bool neg,
                                        uint32_t pred,
                                        int32_t rel_offset)
{
   assert(pred <= 0x7U);
   assert(rel_offset >= -16384 && rel_offset <= 16383);

   return 0xd4b00000U | ((uint32_t)neg << 27) | ((pred & 0x7U) << 17) |
          ((uint32_t)rel_offset & 0x7fffU);
}

uint32_t pvr_volcanic_pack_pds_inst_halt(bool cc)
{
   return 0xd2800000U | ((uint32_t)cc << 27);
}

void pvr_volcanic_emit_compute_fence_pds(uint32_t code_out[static 4],
                                         uint32_t data_out[static 4])
{
   /* Pure Volcanic CDM dealloc-fence/terminate PDS program:
    *   code[0]: BRA !IF1, +2 (0xdcb40002) - skip coeff-update pass
    *   code[1]: HALT (0xd2800000)
    *   code[2]: DOUTC end=1, src1=const32[2], src0=const64[0] (0xf4001003)
    *   code[3]: HALT (0xd2800000)
    *   data[0..3]: const64[0]=1, const32[2]=0, pad=0 (1x 16-byte chunk)
    */
   code_out[0] = pvr_volcanic_pack_pds_inst_bra(true, PVR_VOLCANIC_PDS_PRED_IF1, 2);
   code_out[1] = pvr_volcanic_pack_pds_inst_halt(false);
   code_out[2] = pvr_volcanic_pack_pds_inst_doutc(false, true, 0U, 2U);
   code_out[3] = pvr_volcanic_pack_pds_inst_halt(false);

   data_out[0] = 1U;
   data_out[1] = 0U;
   data_out[2] = 0U;
   data_out[3] = 0U;
}

void pvr_volcanic_emit_compute_pds(
   const struct pvr_volcanic_compute_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   /* Constant data segment layout:
    *   data[0..1] (const64[0]): Main Compute USC DOUTU SRC0 (exe_addr + temps)
    *   data[2]    (const32[2]): Shared DOUTU SRC1 (0)
    *   data[3..]  (const32[3..]): WorkGroupID DOUTW SRC1 word(s), aligned
    *              Coeff-Update USC DOUTU SRC0 (const64[2] at data[4..5]),
    *              and LocalID DOUTW SRC1 word (const32[6] at data[6]).
    */
   prog_out->data[0] = (uint32_t)(info->doutu_src0 & 0xffffffffU);
   prog_out->data[1] = (uint32_t)(info->doutu_src0 >> 32);
   prog_out->data[2] = 0U;

   uint32_t next_c32 = 3U;
   uint32_t pc = 0U;

   const bool need_if1 = info->has_workgroup_id || info->has_barrier_counter;
   if (need_if1) {
      /* Volcanic IF1 compute primary PDS:
       *  - 5-dw shipping IF1 PDS (has_coeff_update == false):
       *      code[0]: 0xdcb40002 (BRA !IF1, +(1 + wg_writes))
       *      code[1]: 0xf4001b01 (DOUTW end=1, temp64[0] -> data[3]=0x80000347)
       *      code[2]: 0xf0002301 (DOUTW end=0, temp64[0] -> data[4]=0x80000001)
       *      code[3]: 0xf8001002 (DOUTU cc=1(IF0), end=0, c64[0]=doutu_src0, c32[2]=0)
       *      code[4]: 0xd2800000 (HALT)
       *  - 6-dw 2-stage IF1 PDS (has_coeff_update == true):
       *      code[0]: 0xdcb40003 (BRA !IF1, +(2 + wg_writes))
       *      code[1]: 0xf0001b01 (DOUTW end=0, temp64[0] -> data[3]=0x80000347)
       *      code[2]: 0xf4001012 (DOUTU cc=0, end=1, c64[2]=coeff_doutu_src0, c32[2]=0)
       *      code[3]: 0xf0003301 (DOUTW end=0, temp64[0] -> data[6]=0x80000001)
       *      code[4]: 0xf8001002 (DOUTU cc=1(IF0), end=0, c64[0]=doutu_src0, c32[2]=0)
       *      code[5]: 0xd2800000 (HALT)
       * Opt-in diagnostic hooks:
       *   PVR_VOLCANIC_PDS_IF1_BRA=<hex>:   override code[0] branch word
       *   PVR_VOLCANIC_WGID_DEST=0|1|2|3:   override DOUTW dest field
       *   PVR_VOLCANIC_WGID_1COMP=1:        emit 1-component WGID.x (0x80000001)
       *   PVR_VOLCANIC_WGID_SRC0_TEMP1=1:   use temp64[1] (0x61 -> 0xf0001b09)
       */
      uint32_t wgid_dest = info->wgid_dest;
      uint32_t wgid_src0_reg64 = PVR_VOLCANIC_PDS_REG64_TEMP_BASE;
      uint32_t groups[2] = { 0U, 0U };
      uint32_t wmasks[2] = { 0U, 0U };
      uint32_t swizzles[2] = { 0U, 0U };
      uint32_t wg_writes = 0U;

      if (info->has_workgroup_id) {
         const char *wgid_dest_env = getenv("PVR_VOLCANIC_WGID_DEST");
         if (wgid_dest_env && wgid_dest_env[0] >= '0' &&
             wgid_dest_env[0] <= '3' && wgid_dest_env[1] == '\0') {
            wgid_dest = (uint32_t)(wgid_dest_env[0] - '0');
         }

         uint32_t wgid_base_reg = info->workgroup_id_reg;
         const char *wgid_vi_direct = getenv("PVR_VOLCANIC_WGID_VI_DIRECT");
         if (!info->has_coeff_update && wgid_vi_direct &&
             wgid_vi_direct[0] == '1' && wgid_vi_direct[1] == '\0') {
            wgid_base_reg = 1U; /* non-overlapping vi1..vi3 -> data[3]=0x80000d0e */
         }

         const char *wgid_1comp_env = getenv("PVR_VOLCANIC_WGID_1COMP");
         const uint32_t wgid_num_comps =
            info->wgid_comps ? info->wgid_comps :
            (wgid_1comp_env && wgid_1comp_env[0] == '1' &&
             wgid_1comp_env[1] == '\0')
               ? 1U
               : 3U;

         const char *wgid_temp1_env = getenv("PVR_VOLCANIC_WGID_SRC0_TEMP1");
         if (wgid_temp1_env && wgid_temp1_env[0] == '1' &&
             wgid_temp1_env[1] == '\0') {
            wgid_src0_reg64 = PVR_VOLCANIC_PDS_REG64_TEMP_BASE + 1U;
         }

         /* Split workgroup_id across 4-dword groups if needed. */
         for (uint32_t c = 0U; c < wgid_num_comps; c++) {
            const uint32_t reg = wgid_base_reg + c;
            const uint32_t grp = reg >> 2;
            const uint32_t lane = reg & 3U;
            /* Volcanic CDM preloaded temp64[0] components: X=0, Y=1, Z=3. */
            const uint32_t src_comp = (c == 2U) ? 3U : c;
            uint32_t slot = wg_writes;

            if (wg_writes > 0U && groups[wg_writes - 1U] == grp) {
               slot = wg_writes - 1U;
            } else {
               assert(wg_writes < 2U);
               groups[wg_writes] = grp;
               wg_writes++;
            }

            wmasks[slot] |= 1U << lane;
            swizzles[slot] |= src_comp << (lane * 2U);
         }
      }

      const uint32_t bra_rel =
         (info->has_coeff_update ? 2U : 1U) + wg_writes +
         (info->has_barrier_counter ? 1U : 0U);
      uint32_t bra_word = pvr_volcanic_pack_pds_inst_bra(
         true, PVR_VOLCANIC_PDS_PRED_IF1, (int32_t)bra_rel);
      const char *bra_env = getenv("PVR_VOLCANIC_PDS_IF1_BRA");
      if (bra_env && bra_env[0] != '\0') {
         char *endp = NULL;
         unsigned long parsed = strtoul(bra_env, &endp, 16);
         if (endp && *endp == '\0' && parsed != 0UL && parsed <= 0xffffffffUL)
            bra_word = (uint32_t)parsed;
      }
      prog_out->code[pc++] = bra_word;

      for (uint32_t i = 0U; i < wg_writes; i++) {
         const bool is_last =
            !info->has_barrier_counter && (i + 1U == wg_writes);
         const uint32_t c32_idx = next_c32++;
         prog_out->data[c32_idx] = pvr_volcanic_pack_pds_doutw_src1(
            groups[i],
            wmasks[i],
            swizzles[i],
            wgid_dest,
            is_last);
         prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
            false,
            !info->has_coeff_update && is_last,
            wgid_src0_reg64,
            c32_idx);
      }

      if (info->has_barrier_counter) {
         const uint32_t grp = info->barrier_counter_reg >> 2;
         const uint32_t lane = info->barrier_counter_reg & 3U;
         const uint32_t c32_idx = next_c32++;

         /* Write const[0] lane 2 (data[2] == 0) to CSF4 Common Store (dest=3). */
         prog_out->data[c32_idx] = pvr_volcanic_pack_pds_doutw_src1(
            grp,
            1U << lane,
            2U << (lane * 2U),
            3U,
            true);
         prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
            false,
            !info->has_coeff_update,
            0U,
            c32_idx);
      }

      if (info->has_coeff_update) {
         if (next_c32 & 1U)
            next_c32++;
         const uint32_t coeff_c64_idx = next_c32 >> 1;
         prog_out->data[next_c32++] =
            (uint32_t)(info->coeff_doutu_src0 & 0xffffffffU);
         prog_out->data[next_c32++] = (uint32_t)(info->coeff_doutu_src0 >> 32);
         prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutu(
            false, true, coeff_c64_idx, 2U);
      }
   }

   if (info->has_local_id) {
      const uint32_t grp = info->local_id_reg >> 2;
      const uint32_t lane = info->local_id_reg & 3U;
      const uint32_t c32_idx = next_c32++;

      prog_out->data[c32_idx] = pvr_volcanic_pack_pds_doutw_src1(
         grp,
         1U << lane,
         0U,
         VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE,
         true);
      prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
         false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, c32_idx);
   }

   /* Shipping Volcanic compute primary DOUTU: never fold HALT (end=1) into a
    * predicated DOUTU (cc=1 IF0) when HALT is unpredicated (cc=0); always emit
    * 0xf8001002 (cc=1, end=0) followed by unconditional HALT (0xd2800000).
    */
   prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutu(
      true, false, 0U, 2U);
   prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_halt(false);

   prog_out->code_size_dw = pc;
   prog_out->data_size_dw = (next_c32 + 3U) & ~3U;
   prog_out->temps_used =
      info->has_workgroup_id ? 4U : (info->has_local_id ? 2U : 0U);
}

void pvr_volcanic_emit_fragment_pds(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t usc_exec_offset,
   uint32_t usc_temps,
   bool sample_rate,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   /* Canonical 1-dw Fragment / EOT Primary PDS:
    *   code[0] = 0xF4001002 (DOUTU, end=1, cc=0, src0=c64[0], src1=c32[2])
    *   data[0..1] = DOUTU_SRC0 (mode=0 ALWAYS for 3D; layout depends on cdm_csf)
    *   data[2] = 0 (DOUTU_SRC1)
    *   data[3] = 0 (16-byte chunk pad)
    */
   const uint64_t doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      dev_info, usc_exec_offset, usc_temps, false /* mode=0 */, sample_rate);

   prog_out->code[0] = pvr_volcanic_pack_pds_inst_doutu(false, true, 0U, 2U);
   prog_out->code_size_dw = 1U;

   prog_out->data[0] = (uint32_t)(doutu_src0 & 0xffffffffU);
   prog_out->data[1] = (uint32_t)(doutu_src0 >> 32);
   prog_out->data[2] = 0U;
   prog_out->data[3] = 0U;
   prog_out->data_size_dw = 3U;
   prog_out->temps_used = 0U;
}

void pvr_volcanic_emit_eot_pds(const struct pvr_device_info *dev_info,
                               pvr_dev_addr_t usc_exec_offset,
                               uint32_t usc_temps,
                               struct pvr_volcanic_compute_pds_prog *prog_out)
{
   pvr_volcanic_emit_fragment_pds(dev_info, usc_exec_offset, usc_temps, false, prog_out);
}

void pvr_volcanic_emit_vertex_pds(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   /* Volcanic VDM Vertex-Primary PDS reserves const32[0..3] for HW draw
    * parameters (c0=baseVertex, c1=baseInstance) and maps pds_data_addr
    * (data[0..N-1]) starting at const32[4].
    */
   const uint32_t vdm_const_base = 4U;

   /* 3D Vertex Primary PDS (0-VBO Stage G4-A):
    *   data[0..1] (const64[0]): DOUTU_SRC0 (mode=0 ALWAYS for 3D)
    *   data[2]    (const32[2]): DOUTU_SRC1 (0)
    *   data[3..]  (const32[3..]): optional DOUTW SRC1 words for VertexID / InstanceID
    */
   const uint64_t doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      dev_info, info->usc_exec_offset, info->usc_temps, false /* mode=0 */, false);

   if (info->has_vertex_id && !info->has_instance_id) {
      /* Silicon-proven shipping 2-dw VS-PDS:
       *   data[0] (const32[4]): DOUTW SRC1 (vi -> unified store)
       *   data[1] (const32[5]): DOUTU_SRC1 (0)
       *   data[2..3] (const64[3]): DOUTU_SRC0 (task_lo, task_hi)
       *   code[0]: DOUTW temp64[0] -> const32[4] (0xf0002301 for reg 0)
       *   code[1]: DOUTU cc=1 end=1 const64[3] -> const32[5] (0xfc00281a)
       */
      const uint32_t grp = info->vertex_id_reg >> 2;
      const uint32_t lane = info->vertex_id_reg & 3U;

      prog_out->data[0] = pvr_volcanic_pack_pds_doutw_src1(
         grp,
         1U << lane,
         0U,
         VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE,
         true);
      prog_out->data[1] = 0U;
      prog_out->data[2] = (uint32_t)(doutu_src0 & 0xffffffffU);
      prog_out->data[3] = (uint32_t)(doutu_src0 >> 32);

      prog_out->code[0] = pvr_volcanic_pack_pds_inst_doutw(false,
                                                           false,
                                                           PVR_VOLCANIC_PDS_REG64_TEMP_BASE,
                                                           vdm_const_base + 0U);
      prog_out->code[1] =
         pvr_volcanic_pack_pds_inst_doutu(true,
                                          true,
                                          (vdm_const_base + 2U) >> 1,
                                          vdm_const_base + 1U);

      if (info->vertex_id_reg == 0U) {
         assert(prog_out->code[0] == 0xf0002301U &&
                prog_out->code[1] == 0xfc00281aU);
         assert(prog_out->data[0] == 0x80000001U);
      }

      prog_out->code_size_dw = 2U;
      prog_out->data_size_dw = 4U;
      prog_out->temps_used = 2U;
      return;
   }

   /* General case (has_instance_id or neither): keep 64-bit aligned
    * doutu_src0 in const64[0] and use cc=1 for DOUTU. No SUB32 fetch —
    * VDM preloads VertexID/InstanceID into temp64[0] components directly.
    */
   prog_out->data[0] = (uint32_t)(doutu_src0 & 0xffffffffU);
   prog_out->data[1] = (uint32_t)(doutu_src0 >> 32);
   prog_out->data[2] = 0U;

   uint32_t next_c32 = 3U;
   uint32_t pc = 0U;

   if (info->has_vertex_id) {
      const uint32_t grp = info->vertex_id_reg >> 2;
      const uint32_t lane = info->vertex_id_reg & 3U;
      const uint32_t c32_idx = next_c32++;

      /* VDM preloads VertexID into temp64[0] component 0 -> DEST=UNIFIED_STORE (0). */
      prog_out->data[c32_idx] = pvr_volcanic_pack_pds_doutw_src1(
         grp,
         1U << lane,
         0U,
         VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE,
         !info->has_instance_id);
      prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
         false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, vdm_const_base + c32_idx);
   }

   if (info->has_instance_id) {
      const uint32_t grp = info->instance_id_reg >> 2;
      const uint32_t lane = info->instance_id_reg & 3U;
      const uint32_t c32_idx = next_c32++;

      /* VDM preloads InstanceID into temp64[0] component 1 -> DEST=UNIFIED_STORE (0). */
      prog_out->data[c32_idx] = pvr_volcanic_pack_pds_doutw_src1(
         grp,
         1U << lane,
         1U << (lane * 2U),
         VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE,
         true);
      prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
         false, false, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, vdm_const_base + c32_idx);
   }

   /* Volcanic VDM Vertex-Primary PDS always uses cc=1 DOUTU (never cc=0). */
   prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutu(true,
                                                           true,
                                                           (vdm_const_base + 0U) >> 1,
                                                           vdm_const_base + 2U);

   prog_out->code_size_dw = pc;
   prog_out->data_size_dw = (info->has_vertex_id || info->has_instance_id)
                               ? ((next_c32 + 3U) & ~3U)
                               : 3U;
   prog_out->temps_used = (info->has_vertex_id || info->has_instance_id) ? 2U : 0U;
}

void pvr_volcanic_emit_vertex_pds_vbo(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_vbo_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   const uint64_t doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      dev_info, info->usc_exec_offset, info->usc_temps, false, false);
   const uint32_t doutu_lo = (uint32_t)(doutu_src0 & 0xffffffffU);
   const uint32_t doutu_hi = (uint32_t)(doutu_src0 >> 32);
   const uint32_t lo = (uint32_t)(info->buffer_addr.addr & 0xffffffffU);
   const uint32_t hi = (uint32_t)(info->buffer_addr.addr >> 32);

   /* Copy extent: explicit copy_dwords wins, else the full stride.
    * Clamped to the 1..16 dword window the two-DDMAD sequence supports. */
   uint32_t copy_dwords = info->copy_dwords;
   if (copy_dwords == 0U)
      copy_dwords = DIV_ROUND_UP(info->stride, 4U);
   assert(info->stride >= 4U);
   assert(copy_dwords >= 1U && copy_dwords <= 16U);

   if (copy_dwords <= 8U) {
      /* Single DDMAD: one 0x00400194 + DOUTU tail (0xfc00282a). */
      prog_out->code[0] = 0x00400194U;
      prog_out->code[1] = 0xfc00282aU;
      prog_out->code_size_dw = 2U;
      prog_out->data[0] = info->stride;
      prog_out->data[1] = 0U;
      prog_out->data[2] = lo;
      prog_out->data[3] = hi;
      prog_out->data[4] = 0x80000000U | copy_dwords;
      prog_out->data[5] = 0U;
      prog_out->data[6] = doutu_lo;
      prog_out->data[7] = doutu_hi;
      prog_out->data_size_dw = 8U;
      prog_out->temps_used = 2U;
      assert(prog_out->code[0] == 0x00400194U &&
             prog_out->code[1] == 0xfc00282aU);
      return;
   }

   /* Two DDMADs: first copies 8 dwords from A, second copies the
    * remaining copy_dwords-8 from A+32. */
   prog_out->code[0] = 0x00400194U;
   prog_out->code[1] = 0x00400296U;
   prog_out->code[2] = 0xfc00283aU;
   prog_out->code_size_dw = 3U;
   prog_out->data[0] = info->stride;
   prog_out->data[1] = 0U;
   prog_out->data[2] = lo;
   prog_out->data[3] = hi;
   prog_out->data[4] = 0x00000008U;
   prog_out->data[5] = 0U;
   prog_out->data[6] = lo + 32U;
   prog_out->data[7] = hi + ((lo + 32U) < lo ? 1U : 0U);
   prog_out->data[8] = 0x80010000U | (copy_dwords - 8U);
   prog_out->data[9] = 0U;
   prog_out->data[10] = doutu_lo;
   prog_out->data[11] = doutu_hi;
   prog_out->data[12] = 0U;
   prog_out->data[13] = 0U;
   prog_out->data_size_dw = 14U;
   prog_out->temps_used = 2U;
   assert(prog_out->code[0] == 0x00400194U &&
          prog_out->code[1] == 0x00400296U &&
          prog_out->code[2] == 0xfc00283aU);
}

static uint64_t pvr_volcanic_pack_douti_qw(uint32_t dest_cf_set,
                                           uint32_t src_slot,
                                           uint32_t count_1_to_4,
                                           bool persp,
                                           unsigned shade)
{
   assert(count_1_to_4 >= 1U && count_1_to_4 <= 4U);
   uint64_t qw = 0U;
   qw |= ((uint64_t)(dest_cf_set & 0x1ffU) << 54);
   qw |= (uint64_t)shade << 24;
   qw |= ((uint64_t)((count_1_to_4 - 1U) & 0x3U) << 18);
   if (persp)
      qw |= (UINT64_C(1) << 16);
   const uint32_t off = (src_slot * 2U) & 0xffU;
   qw |= (uint64_t)(off | (off << 8));
   return qw;
}

/* Packet 55 §2.2/§2.4 encoders (temps_used == 2: c32_reg(d)=4+d,
 * c64_reg(q)=2+q). */
static inline uint32_t
pvr_volcanic_encode_ddmad(uint32_t d_stride,
                          uint32_t idx_temp,
                          uint32_t q_addr,
                          uint32_t q_ctrl)
{
   return (((4U + d_stride) & 0x1ffU) << 20) |
          ((idx_temp & 0x1fU) << 15) |
          (((2U + q_addr) & 0xffU) << 7) |
          (((0x12U + q_ctrl) & 0x7fU) << 0);
}

static inline uint32_t
pvr_volcanic_encode_doutu_cc_end(uint32_t d_zero, uint32_t q_doutu)
{
   return 0xfc000002U |
          (((4U + d_zero) & 0x1ffU) << 11) |
          ((((2U + q_doutu) << 3)) & 0x7f8U);
}

void pvr_volcanic_emit_vertex_pds_vbo_multi(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_vertex_vbo_dma *dmas,
   uint32_t dma_count,
   const struct pvr_volcanic_vertex_pds_info *info,
   uint32_t base_vertex,
   uint32_t base_instance,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   const uint64_t doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      dev_info, info->usc_exec_offset, info->usc_temps, false, false);
   const uint32_t doutu_lo = (uint32_t)(doutu_src0 & 0xffffffffU);
   const uint32_t doutu_hi = (uint32_t)(doutu_src0 >> 32);

   assert(dma_count <= 32U);
   const unsigned n = dma_count;
   const bool sysvals = info->has_vertex_id || info->has_instance_id ||
                        info->has_base_vertex || info->has_base_instance || info->has_draw_id;

   /* Packet 55 §2.6 layout: data[0]=0, strides at data[1..N], QWORDs from
    * q_base = DIV_ROUND_UP(1+N, 2). */
   const uint32_t q_base = DIV_ROUND_UP(1U + n, 2U);
   for (uint32_t i = 0U; i < n; i++)
      prog_out->data[1U + i] = dmas[i].stride;

   for (uint32_t i = 0U; i < n; i++) {
      assert(dmas[i].copy_dwords && dmas[i].copy_dwords <= 8);
      const uint32_t q_addr = q_base + 2U * i;
      const uint32_t q_ctrl = q_base + 2U * i + 1U;
      prog_out->data[2U * q_addr + 0U] =
         (uint32_t)(dmas[i].buffer_addr.addr & 0xffffffffU);
      prog_out->data[2U * q_addr + 1U] =
         (uint32_t)(dmas[i].buffer_addr.addr >> 32);
      /* On Volcanic, DDMAD and DOUTW track completion independently: both
       * the final DDMAD and the final DOUTW must set LAST (bit 31) or the
       * geometry DM stalls waiting for the unclosed unit.
       */
      const bool is_last = (i + 1U == n);
      prog_out->data[2U * q_ctrl + 0U] =
         (is_last ? 0x80000000U : 0U) |
         ((dmas[i].dst_vi_offset & 0x1fffU) << 13) |
         (dmas[i].copy_dwords & 0xfffU);
      prog_out->data[2U * q_ctrl + 1U] = 0U;
      prog_out->code[i] = pvr_volcanic_encode_ddmad(
         1U + i, dmas[i].instanced ? 1U : 0U, q_addr, q_ctrl);
   }

   const uint32_t q_doutu = q_base + 2U * n;
   prog_out->data[2U * q_doutu + 0U] = doutu_lo;
   prog_out->data[2U * q_doutu + 1U] = doutu_hi;
   unsigned dw = 2U * (q_doutu + 1U);
   unsigned pc = n;
   if (sysvals) {
      unsigned bases = (4 + dw) / 2;
      prog_out->data[dw++] = base_vertex;
      prog_out->data[dw++] = base_instance;
      unsigned instance_source = PVR_VOLCANIC_PDS_REG64_TEMP_BASE;
      if (info->instance_id && info->has_instance_id) {
         instance_source = (4 + dw) / 2;
         prog_out->data[dw++] = 0;
         prog_out->data[dw++] = info->instance_id;
      }
      unsigned draw_source = 2; /* data[0] is the zero DOUTU control word. */
      if (info->draw_id && info->has_draw_id) {
         draw_source = (4 + dw) / 2;
         prog_out->data[dw++] = info->draw_id;
         prog_out->data[dw++] = 0;
      }
      const struct {
         bool used;
         unsigned vi, source, component;
      } values[] = {
         { info->has_vertex_id, info->vertex_id_reg, PVR_VOLCANIC_PDS_REG64_TEMP_BASE, 0 },
         { info->has_instance_id, info->instance_id_reg, instance_source, 1 },
         { info->has_base_vertex, info->base_vertex_reg, bases, 0 },
         { info->has_base_instance, info->base_instance_reg, bases, 1 },
         { info->has_draw_id, info->draw_id_reg, draw_source, 0 },
      };
      for (unsigned i = 0; i < ARRAY_SIZE(values); i++) {
         if (!values[i].used)
            continue;
         unsigned lane = values[i].vi % 4;
         prog_out->data[dw] = pvr_volcanic_pack_pds_doutw_src1(
            values[i].vi / 4, 1U << lane, values[i].component << (2 * lane),
            VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE, false);
         prog_out->code[pc++] = pvr_volcanic_pack_pds_inst_doutw(
            false, false, values[i].source, 4 + dw++);
      }
      prog_out->data[dw - 1] |= BITFIELD_BIT(31);
   }
   prog_out->code[pc++] = pvr_volcanic_encode_doutu_cc_end(0U, q_doutu);
   prog_out->code_size_dw = pc;
   prog_out->data_size_dw = dw;
   prog_out->temps_used = 2U;
}

static uint64_t pvr_volcanic_pack_prim_id_douti(uint32_t dest_cf)
{
   /* PrimitiveId bypasses the TSP vertex offsets. */
   return pvr_volcanic_pack_douti_qw(dest_cf, 0, 1, false, 0) | BITFIELD_BIT(26);
}

void pvr_volcanic_emit_coeff_pds(
   const struct pvr_volcanic_coeff_pds_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   uint64_t qws[ARRAY_SIZE(prog_out->code)] = { 0 };
   uint32_t num_qws = 0U;
   uint32_t dest_cf = 0U;

   const unsigned gouraud = VOLCANIC_PDSINST_DOUTI_SHADEMODEL_GOURUAD;
   if (info->emit_z)
      qws[num_qws++] = pvr_volcanic_pack_douti_qw(dest_cf++, 1, 1, false, gouraud) |
                       (info->bias_z ? BITFIELD_BIT(27) : 0U);
   if (info->emit_w)
      qws[num_qws++] = pvr_volcanic_pack_douti_qw(dest_cf++, 0, 1, false, gouraud);

   if (info->emit_prim_id)
      qws[num_qws++] = pvr_volcanic_pack_prim_id_douti(dest_cf++);

   unsigned src = 1 + info->emit_z; /* PPP always includes RHW. */
   const unsigned spans[] = { info->smooth, info->flat, info->npc };
   for (unsigned group = 0; group < ARRAY_SIZE(spans); group++) {
      const unsigned shade = group == 1 ? info->flat_vertex : gouraud;
      for (unsigned remaining = spans[group]; remaining;) {
         const unsigned count = MIN2(4, remaining);
         assert(num_qws < ARRAY_SIZE(qws));
         qws[num_qws++] = pvr_volcanic_pack_douti_qw(dest_cf, src, count, group == 0, shade);
         remaining -= count;
         src += count;
         dest_cf += count;
      }
   }
   assert(num_qws);
   qws[num_qws - 1] |= UINT64_C(1) << 63;
   for (uint32_t q = 0U; q < num_qws; q++) {
      prog_out->data[q * 2U + 0U] = (uint32_t)(qws[q] & 0xffffffffU);
      prog_out->data[q * 2U + 1U] = (uint32_t)(qws[q] >> 32);
      prog_out->code[q] =
         pvr_volcanic_pack_pds_inst_douti(false, q + 1U == num_qws, q, q);
   }
   prog_out->code_size_dw = num_qws;
   prog_out->data_size_dw = (num_qws * 2U + 3U) & ~3U;
   prog_out->temps_used = 0U;
}

void pvr_volcanic_emit_coeff_pds_mapped(
   const struct pvr_volcanic_coeff_pds_mapped_info *info,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   uint64_t qws[ARRAY_SIZE(prog_out->code)] = { 0 };
   uint32_t num_qws = 0U;
   uint32_t dest_cf = 0U;
   const unsigned gouraud = VOLCANIC_PDSINST_DOUTI_SHADEMODEL_GOURUAD;

   if (info->emit_z)
      qws[num_qws++] = pvr_volcanic_pack_douti_qw(dest_cf++, 1U, 1U, false, gouraud);
   if (info->emit_w)
      qws[num_qws++] = pvr_volcanic_pack_douti_qw(dest_cf++, 0U, 1U, false, gouraud);

   if (info->emit_prim_id)
      qws[num_qws++] = pvr_volcanic_pack_prim_id_douti(dest_cf);

   for (uint32_t i = 0U; i < info->entry_count; i++) {
      const struct pvr_volcanic_coeff_map_entry *e = &info->entries[i];
      if (!e->count)
         continue;
      const unsigned shade = e->flat ? info->flat_vertex : gouraud;
      uint32_t dst = e->dest_cf_set;
      uint32_t src = e->src_slot;
      uint32_t rem = e->count;
      while (rem > 0U) {
         const uint32_t chunk = MIN2(4U, rem);
         assert(num_qws < ARRAY_SIZE(qws));
         qws[num_qws++] =
            pvr_volcanic_pack_douti_qw(dst, src, chunk, e->persp, shade);
         dst += chunk;
         src += chunk;
         rem -= chunk;
      }
   }

   if (num_qws == 0U)
      return;

   qws[num_qws - 1U] |= UINT64_C(1) << 63;
   for (uint32_t q = 0U; q < num_qws; q++) {
      prog_out->data[q * 2U + 0U] = (uint32_t)(qws[q] & 0xffffffffU);
      prog_out->data[q * 2U + 1U] = (uint32_t)(qws[q] >> 32);
      prog_out->code[q] =
         pvr_volcanic_pack_pds_inst_douti(false, q + 1U == num_qws, q, q);
   }
   prog_out->code_size_dw = num_qws;
   prog_out->data_size_dw = (num_qws * 2U + 3U) & ~3U;
   prog_out->temps_used = 0U;
}

void pvr_volcanic_emit_sh_dma_pds(pvr_dev_addr_t sh_buf_va,
                                 uint32_t total_dwords,
                                 struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   /* Volcanic DOUTD_SRC1.bsize is 12 bits (0..4095 dwords): emit a single
    * DOUTD -> COMMON_STORE kick for any transfer <= 4095 dwords (doffset=0,
    * code[0]=0xf4001000, data_size_dw=4, code_size_dw=1), matching the
    * silicon-proven 12-dword texture PDS shape without multi-kick doffset
    * scaling hazards.
    */
   const uint32_t count = CLAMP(total_dwords, 1U, 4095U);
   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(0U,
                                   count,
                                   sh_buf_va,
                                   VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                   true,
                                   &doutd_src0,
                                   &doutd_src1);

   prog_out->data[0] = (uint32_t)(doutd_src0 & 0xffffffffU);
   prog_out->data[1] = (uint32_t)(doutd_src0 >> 32);
   prog_out->data[2] = doutd_src1;
   prog_out->code[0] = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
   prog_out->code_size_dw = 1U;
   prog_out->data_size_dw = 4U;
   prog_out->temps_used = 1U;
}

void pvr_volcanic_emit_sh_dma_preamble_pds(
   const struct pvr_device_info *dev_info,
   pvr_dev_addr_t sh_buf_va,
   uint32_t total_dwords,
   pvr_dev_addr_t preamble_usc_exec_offset,
   uint32_t preamble_usc_temps,
   bool emit_halt,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   memset(prog_out, 0, sizeof(*prog_out));

   const uint32_t count = CLAMP(total_dwords, 1U, 4095U);
   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(0U,
                                   count,
                                   sh_buf_va,
                                   VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                   true,
                                   &doutd_src0,
                                   &doutd_src1);

   const uint64_t doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
      dev_info, preamble_usc_exec_offset, preamble_usc_temps, false, false);

   prog_out->data[0] = (uint32_t)(doutd_src0 & 0xffffffffU);
   prog_out->data[1] = (uint32_t)(doutd_src0 >> 32);
   prog_out->data[2] = doutd_src1;
   prog_out->data[3] = 0U;
   prog_out->data[4] = (uint32_t)(doutu_src0 & 0xffffffffU);
   prog_out->data[5] = (uint32_t)(doutu_src0 >> 32);
   prog_out->data[6] = 0U;
   prog_out->data[7] = 0U;

   /* Keep DOUTD_SRC1.last=true for the final DMA burst while clearing the PDS
    * instruction end bit so execution continues into the preamble DOUTU.
    */
   prog_out->code[0] = pvr_volcanic_pack_pds_inst_doutd(false, false, 0U, 2U);
   prog_out->code[1] = pvr_volcanic_pack_pds_inst_doutu(false, true, 2U, 6U);
   if (emit_halt) {
      prog_out->code[2] = pvr_volcanic_pack_pds_inst_halt(false);
      prog_out->code_size_dw = 3U;
   } else {
      prog_out->code_size_dw = 2U;
   }
   prog_out->data_size_dw = 8U;
   prog_out->temps_used = 1U;
}

void pvr_volcanic_emit_texture_pds(
   pvr_dev_addr_t descriptor_va,
   struct pvr_volcanic_compute_pds_prog *prog_out)
{
   /* Packet 47 §4: DOUTD -> SH copies the 12-dw FS descriptor
    * (4x64b image + 2x64b sampler) to sh0..sh11. */
   assert((descriptor_va.addr >> 40) == 0U);

   pvr_volcanic_emit_sh_dma_pds(descriptor_va, 12U, prog_out);
   assert(prog_out->code[0] == 0xf4001000U);
   assert(prog_out->data[2] == 0x9000000cU);
}

static uint32_t pvr_volcanic_num_mip_levels_field(uint32_t num_mip_levels)
{
   return (num_mip_levels > 0U) ? (num_mip_levels - 1U) : 0U;
}

void pvr_volcanic_pack_tex_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 4])
{
   assert(info->width > 0U && info->height > 0U);

   pvr_csb_pack (&words_out[0], TEXSTATE_IMAGE_WORD0, w0) {
      w0.width = info->width - 1U;
      w0.height = info->height - 1U;
      w0.texformat = info->texformat;
      w0.textype = info->textype;
      w0.swiz0 = info->has_swizzle ? info->swiz[0] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
      w0.swiz1 = info->has_swizzle ? info->swiz[1] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
      w0.swiz2 = info->has_swizzle ? info->swiz[2] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
      w0.swiz3 = info->has_swizzle ? info->swiz[3] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   }

   pvr_csb_pack (&words_out[1], TEXSTATE_IMAGE_WORD1, w1) {
      w1.alpha_msb = true;
      w1.mipmaps_present = info->mipmaps_present;
      w1.depth = info->depth > 0U ? info->depth - 1U : 0U;
      /* WORD1 bit 47 changes layer/face addressing on mipmapped images.
       * Select sRGB conversion in WORD2 only, as for strided textures.
       */
      w1.srgb_or_aux_flag = false;
      w1.texaddr_top = (uint32_t)((info->texaddr.addr >> 47) & 1U);
      w1.texaddr = PVR_DEV_ADDR(info->texaddr.addr & ((UINT64_C(1) << 45) - 1U));
   }

   pvr_csb_pack (&words_out[2], TEXSTATE_IMAGE_WORD2, w2) {
      w2.csc_coeff_index = info->csc_coeff_index;
      w2.plane2_addr_top = (uint32_t)((info->plane2_addr.addr >> 47) & 1U);
      w2.plane2_addr_low =
         PVR_DEV_ADDR(info->plane2_addr.addr & ((UINT64_C(1) << 45) - 1U));
      w2.num_mip_levels =
         pvr_volcanic_num_mip_levels_field(info->num_mip_levels);
      w2.fmt_flags = info->fmt_flags;
      w2.smpcnt = info->smpcnt;
      w2.twocomp_gamma = info->srgb ? VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R
                                   : VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF;
      w2.baselevel = info->baselevel;
   }

   words_out[3] = pvr_volcanic_pack_tex_image_word3(
      info->fbc_mode, false, info->yuv_chroma_flags, info->plane3_addr);
}

void pvr_volcanic_pack_tex_stride_image_words(
   const struct pvr_volcanic_tex_image_info *info,
   uint64_t words_out[static 4])
{
   assert(info->width > 0U && info->height > 0U);
   assert(info->stride > 0U);

   pvr_csb_pack (&words_out[0], TEXSTATE_IMAGE_WORD0, w0) {
      w0.width = info->width - 1U;
      w0.height = info->height - 1U;
      w0.texformat = info->texformat;
      w0.textype = VOLCANIC_TEXSTATE_TEXTYPE_STRIDE;
      w0.swiz0 = info->has_swizzle ? info->swiz[0] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
      w0.swiz1 = info->has_swizzle ? info->swiz[1] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
      w0.swiz2 = info->has_swizzle ? info->swiz[2] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
      w0.swiz3 = info->has_swizzle ? info->swiz[3] : VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
   }

   pvr_csb_pack (&words_out[1], TEXSTATE_STRIDE_IMAGE_WORD1, w1) {
      w1.alpha_msb = true;
      w1.mipmaps_present = info->mipmaps_present;
      w1.stride = info->stride - 1U;
      w1.texaddr_top = (uint32_t)((info->texaddr.addr >> 47) & 1U);
      w1.texaddr = PVR_DEV_ADDR(info->texaddr.addr & ((UINT64_C(1) << 45) - 1U));
   }

   pvr_csb_pack (&words_out[2], TEXSTATE_IMAGE_WORD2, w2) {
      w2.csc_coeff_index = info->csc_coeff_index;
      w2.plane2_addr_top = (uint32_t)((info->plane2_addr.addr >> 47) & 1U);
      w2.plane2_addr_low =
         PVR_DEV_ADDR(info->plane2_addr.addr & ((UINT64_C(1) << 45) - 1U));
      w2.num_mip_levels =
         pvr_volcanic_num_mip_levels_field(info->num_mip_levels);
      w2.fmt_flags = info->fmt_flags;
      w2.smpcnt = info->smpcnt;
      w2.twocomp_gamma = info->srgb ? VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_R
                                   : VOLCANIC_TEXSTATE_TWOCOMP_GAMMA_OFF;
      w2.baselevel = info->baselevel;
   }

   words_out[3] = pvr_volcanic_pack_tex_image_word3(
      info->fbc_mode, false, info->yuv_chroma_flags, info->plane3_addr);
}

uint64_t pvr_volcanic_pack_tex_image_word3(uint32_t fbc_mode,
                                           bool astc_flag,
                                           uint32_t yuv_chroma_flags,
                                           pvr_dev_addr_t plane3_addr)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, TEXSTATE_IMAGE_WORD3, w3) {
      w3.fbc_mode = fbc_mode;
      w3.astc_flag = astc_flag;
      w3.yuv_chroma_flags = yuv_chroma_flags;
      w3.plane3_addr_top = (uint32_t)((plane3_addr.addr >> 47) & 1U);
      w3.plane3_addr_low =
         PVR_DEV_ADDR(plane3_addr.addr & ((UINT64_C(1) << 45) - 1U));
   }

   return word;
}

uint64_t pvr_volcanic_pack_tex_sampler_point_clamp(bool non_normalized_coords)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, TEXSTATE_SAMPLER_WORD0, sampler) {
      sampler.addrmode_u = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_v = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_w = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.magfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.minfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      sampler.dadjust = VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT;
      sampler.non_normalized_coords = non_normalized_coords;
   }

   return word;
}

uint64_t pvr_volcanic_pack_tex_sampler_word1(uint32_t bordercolor_index)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, TEXSTATE_SAMPLER_WORD1, s1) {
      s1.bordercolor_index = bordercolor_index;
   }

   return word;
}

uint32_t pvr_volcanic_pack_pbe_state_word0(pvr_dev_addr_t surface_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, PBESTATE_STATE_WORD0, state) {
      state.address_low = PVR_DEV_ADDR(surface_addr.addr & UINT64_C(0xffffffff));
   }

   return word;
}

void pvr_volcanic_pack_pbe_state_words(const struct pvr_volcanic_pbe_info *info,
                                       uint32_t state_words_out[static 3])
{
   if (info->emptytile) {
      state_words_out[0] = 0U;
      pvr_csb_pack (&state_words_out[1], PBESTATE_STATE_WORD1, w1) {
         w1.emptytile = true;
      }
      state_words_out[2] = 0U;
      return;
   }

   pvr_csb_pack (&state_words_out[0], PBESTATE_STATE_WORD0, w0) {
      w0.address_low =
         PVR_DEV_ADDR(info->surface_addr.addr & UINT64_C(0xffffffff));
   }

   pvr_csb_pack (&state_words_out[1], PBESTATE_STATE_WORD1, w1) {
      w1.yuv_pack_flags = info->yuv_pack_flags;
      w1.gamma = info->gamma;
      w1.source_pos = info->source_pos;
      w1.norm = info->norm;
      w1.packmode = info->packmode;
      w1.emptytile = false;
      w1.address_top = (uint32_t)((info->surface_addr.addr >> 47) & 1U);
      w1.address_high =
         PVR_DEV_ADDR(info->surface_addr.addr & UINT64_C(0x1fff00000000));
   }

   pvr_csb_pack (&state_words_out[2], PBESTATE_STATE_WORD2, w2) {
      w2.mrt_index = info->mrt_index;
      w2.source_format = info->source_format;
   }
}

void pvr_volcanic_pack_pbe_reg_words(const struct pvr_volcanic_pbe_info *info,
                                     uint64_t reg_words_out[static 3])
{
   if (info->emptytile) {
      reg_words_out[0] = 0U;
      reg_words_out[1] = 0U;
      reg_words_out[2] = 0U;
      return;
   }

   const bool is_linear =
      (info->memlayout == VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE);
   const bool swiz_set =
      (info->swiz_chan0 != 0U || info->swiz_chan1 != 0U ||
       info->swiz_chan2 != 0U || info->swiz_chan3 != 0U);

   pvr_csb_pack (&reg_words_out[0], PBESTATE_REG_WORD0, r0) {
      r0.zslice = info->zslice;
      r0.size_z = is_linear ? 0U : info->size_z_log2;
      r0.size_y = is_linear ? 0U : info->size_y_log2;
      r0.size_x = is_linear ? 0U : info->size_x_log2;
      r0.memlayout = info->memlayout;
      r0.swiz_chan3 = swiz_set ? info->swiz_chan3
                               : VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN3;
      r0.swiz_chan2 = swiz_set ? info->swiz_chan2
                               : VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN2;
      r0.swiz_chan1 = swiz_set ? info->swiz_chan1
                               : VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN1;
      r0.swiz_chan0 = swiz_set ? info->swiz_chan0
                               : VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN0;
      r0.dither = info->dither;
      /* Volcanic PBESTATE REG_WORD0[8] (memlayout_en) must be 1 for linear
       * and twiddled layouts and 0 only for pagetiled layouts.
       */
      r0.memlayout_en =
         (info->memlayout != VOLCANIC_PBESTATE_MEMLAYOUT_PAGETILED);
      r0.gamma = info->gamma_reg;
      r0.fbc_mode = info->fbc_mode;
      r0.rotation = info->rotation;
      r0.downscale = info->downscale;
   }

   pvr_csb_pack (&reg_words_out[1], PBESTATE_REG_WORD1, r1) {
      r1.minclip_x = info->minclip_x;
      r1.maxclip_x = info->maxclip_x;
      r1.minclip_y = info->minclip_y;
      r1.maxclip_y = info->maxclip_y;
   }

   pvr_csb_pack (&reg_words_out[2], PBESTATE_REG_WORD2, r2) {
      r2.linestride = info->linestride > 0U ? info->linestride - 1U : 0U;
   }
}

uint32_t pvr_volcanic_pack_ipf_stream_link(pvr_dev_addr_t next_ctrl_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, IPF_CONTROL_STREAM, ctrl) {
      ctrl.cs_type = VOLCANIC_IPF_CS_TYPE_LINK;
      ctrl.cs_link = next_ctrl_addr;
   }

   return word;
}

uint64_t pvr_volcanic_pack_dce_handle_entry(pvr_dev_addr_t stream_addr,
                                            uint32_t qword_count)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, DCE_HANDLE_ENTRY, entry) {
      entry.qword_count = qword_count;
      entry.stream_addr = stream_addr;
   }

   return word;
}

static uint32_t dce_packet_qwords(const uint64_t *qwords)
{
   switch (qwords[0] >> 56) {
   case VOLCANIC_DCE_OPCODE_PPP_STATE_UPDATE:
   case VOLCANIC_DCE_OPCODE_SAMPLE_MASK_UPDATE:
   case VOLCANIC_DCE_OPCODE_SCISSOR_DBIAS_EMIT:
   case VOLCANIC_DCE_OPCODE_BARRIER:
      return 1U;
   case VOLCANIC_DCE_OPCODE_DEPTH_BIAS_UPDATE:
      return 2U;
   case VOLCANIC_DCE_OPCODE_SHADER_STATE_UPDATE:
      return 3U;
   case VOLCANIC_DCE_OPCODE_SCISSOR_ARRAY:
      return 2U + pvr_csb_unpack(qwords, DCE_SCISSOR_HDR).count_m1;
   case VOLCANIC_DCE_OPCODE_DRAW_COMMAND: {
      const struct VOLCANIC_DCE_DRAW0 draw = pvr_csb_unpack(qwords, DCE_DRAW0);
      return 3U + draw.indirect_count_present + draw.multi_draw_present;
   }
   default:
      UNREACHABLE("Invalid DCE opcode");
   }
}

uint32_t pvr_volcanic_dce_stream_split(const uint64_t *qwords, uint32_t count)
{
   if (likely(count <= PVR_VOLCANIC_DCE_STREAM_MAX_QWORDS))
      return count;

   /* Cut after a draw, so that each draw stays with the state before it. */
   uint32_t split = 0U;
   for (uint32_t pos = 0U; pos < PVR_VOLCANIC_DCE_STREAM_MAX_QWORDS;) {
      const bool is_draw =
         qwords[pos] >> 56 == VOLCANIC_DCE_OPCODE_DRAW_COMMAND;
      pos += dce_packet_qwords(&qwords[pos]);
      if (is_draw && pos <= PVR_VOLCANIC_DCE_STREAM_MAX_QWORDS)
         split = pos;
   }
   assert(split > 0U);

   return split;
}

void pvr_volcanic_pack_dce_resident_desc(pvr_dev_addr_t handle_buf_addr,
                                         pvr_dev_addr_t desc_addr,
                                         uint64_t desc_out[static 2])
{
   pvr_csb_pack (&desc_out[0], DCE_RESIDENT_DESC0, d0) {
      d0.resident_enable = true;
      d0.handle_buf_addr = handle_buf_addr;
   }

   pvr_csb_pack (&desc_out[1], DCE_RESIDENT_DESC1, d1) {
      d1.desc_valid = true;
      d1.desc_addr = desc_addr;
   }
}

uint64_t pvr_volcanic_pack_dce_ppp_state_update(pvr_dev_addr_t ppp_addr,
                                                uint32_t word_count)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, DCE_PPP_STATE_UPDATE, ppp) {
      ppp.word_count = word_count;
      ppp.addr = ppp_addr;
   }

   return word;
}

/* How many vertices of a draw may be in flight, for the vertex size in dwords.
 *
 * Too many of them lock up the geometry job. It behaves as if vertices take
 * space for their outputs early, and then wait for each other when it runs out.
 *
 * Measured on DXT-48-1536, always failing: 128 vertices of 70 dwords or more,
 * 64 of 106 or more, and with long shaders also 128 of 46. Always working: 128
 * of 34, 64 of 86, 32 of 130. Counts which aren't a power of two fail earlier,
 * e.g. 28 of 130. Half of what works leaves some margin, and wasn't slower.
 */
#define VOLCANIC_VS_OUTPUT_DWORDS_IN_FLIGHT 2048U

uint32_t pvr_volcanic_vs_max_vertices_in_flight(uint32_t output_size)
{
   /* The size field has 8 bits, so there are always at least 8 vertices. */
   assert(output_size > 0U && output_size <= UINT8_MAX);

   return MIN2(1U << util_logbase2(VOLCANIC_VS_OUTPUT_DWORDS_IN_FLIGHT / output_size), 128U);
}

void pvr_volcanic_pack_dce_shader_state(
   const struct pvr_volcanic_dce_shader_info *info,
   uint64_t qwords_out[static 3])
{
   pvr_csb_pack (&qwords_out[0], DCE_SHADER_STATE0, s0) {
      const uint32_t clamped_inst = MIN2(info->max_instances, 64U);
      s0.stage = info->stage;
      s0.sync_or_pred_flags = info->sync_or_pred_flags;
      s0.stage_aux_flag = info->stage_aux_flag;
      s0.present = info->present;
      s0.max_instances_m1 = clamped_inst > 0U ? clamped_inst - 1U : 0U;
      s0.prim_id_enable = info->prim_id_enable;
      s0.flatshade_ctrl = info->flatshade_ctrl;
      s0.vertex_output_stride = info->vertex_output_stride;
      s0.output_size = info->output_size;
      const uint32_t clamped_input = MIN2(info->input_size, 32U);
      s0.input_size_m1 = clamped_input > 0U ? clamped_input - 1U : 0U;
      s0.cam_vertex_count = info->cam_vertex_count;
      s0.cam_size = info->cam_size;
   }

   pvr_csb_pack (&qwords_out[1], DCE_SHADER_STATE1, s1) {
      s1.usc_unified_size = info->usc_unified_size;
      s1.usc_common_size = info->usc_common_size;
      s1.local_mem_alloc = info->local_mem_alloc;
      s1.pds_data_size = info->pds_data_size;
      s1.pds_temp_size = info->pds_temp_size;
      s1.pds_code_addr = info->pds_code_addr;
   }

   pvr_csb_pack (&qwords_out[2], DCE_SHADER_STATE2, s2) {
      s2.pds_data_addr = info->pds_data_addr;
   }
}

uint32_t pvr_volcanic_pack_dce_draw(
   const struct pvr_volcanic_dce_draw_info *info,
   uint64_t qwords_out[static 5])
{
   uint32_t count = 3U;

   pvr_csb_pack (&qwords_out[0], DCE_DRAW0, d0) {
      d0.cut_index = info->cut_index;
      d0.cut_index_enable = info->cut_index_enable;
      d0.primitive_topology = info->primitive_topology;
      d0.patch_count_m1 = info->patch_count_m1;
      d0.tess_enable = info->tess_enable;
      d0.gs_enable = info->gs_enable;
      d0.generate_prim_id = info->generate_prim_id;
      d0.degen_cull_enable = info->degen_cull_enable;
      d0.indirect_count_present = info->indirect_count_present;
      d0.multi_draw_present = info->multi_draw_present;
   }

   pvr_csb_pack (&qwords_out[1], DCE_DRAW1, d1) {
      d1.arg_desc_count = info->arg_desc_count;
      d1.arg_desc_addr = info->arg_desc_addr;
   }

   pvr_csb_pack (&qwords_out[2], DCE_DRAW2, d2) {
      d2.split_count = info->split_count;
      d2.draw_data_addr = info->draw_data_addr;
   }

   if (info->indirect_count_present) {
      pvr_csb_pack (&qwords_out[count++], DCE_DRAW3, d3) {
         d3.indirect_count_addr = info->indirect_count_addr;
      }
   }

   if (info->multi_draw_present) {
      pvr_csb_pack (&qwords_out[count++], DCE_DRAW4, d4) {
         d4.draw_stride_dwords = info->draw_stride_bytes >> 2;
         d4.max_draw_count = info->max_draw_count;
      }
   }

   return count;
}

uint64_t pvr_volcanic_dce_non_indexed_arg_desc(void)
{
   return UINT64_C(0x1000000000000000);
}

uint32_t pvr_volcanic_restart_index(uint32_t index_type)
{
   switch (index_type) {
   case VOLCANIC_DCE_INDEX_TYPE_UINT8: return UINT8_MAX;
   case VOLCANIC_DCE_INDEX_TYPE_UINT16: return UINT16_MAX;
   case VOLCANIC_DCE_INDEX_TYPE_UINT32: return UINT32_MAX;
   default: UNREACHABLE("Invalid DCE index type");
   }
}

void pvr_volcanic_dce_indexed_arg_desc(uint64_t desc_out[static 2])
{
   desc_out[0] = UINT64_C(0x0000000000000000);
   desc_out[1] = UINT64_C(0x2000000000000004);
}

void pvr_volcanic_pack_dce_depth_bias(float constant_factor,
                                      float slope_factor,
                                      float clamp,
                                      uint64_t qwords_out[static 2])
{
   pvr_csb_pack (&qwords_out[0], DCE_DEPTH_BIAS0, db0) {
      db0.constant_factor = constant_factor;
   }

   pvr_csb_pack (&qwords_out[1], DCE_DEPTH_BIAS1, db1) {
      db1.clamp = clamp;
      db1.slope_factor = slope_factor;
   }
}

uint64_t pvr_volcanic_pack_dce_sample_mask(uint32_t sample_mask)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, DCE_SAMPLE_MASK, sm) {
      sm.sample_mask = sample_mask;
   }

   return word;
}

uint64_t pvr_volcanic_pack_dce_scissor_hdr(uint32_t count,
                                           uint32_t table_select)
{
   uint64_t word = 0U;
   assert(count > 0U);

   pvr_csb_pack (&word, DCE_SCISSOR_HDR, hdr) {
      hdr.count_m1 = count - 1U;
      hdr.table_select = table_select;
   }

   return word;
}

uint64_t pvr_volcanic_pack_dce_scissor_rect(uint16_t min_x,
                                            uint16_t max_x,
                                            uint16_t min_y,
                                            uint16_t max_y)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, DCE_SCISSOR_RECT, rect) {
      rect.max_y = max_y;
      rect.min_y = min_y;
      rect.max_x = max_x;
      rect.min_x = min_x;
   }

   return word;
}

uint64_t pvr_volcanic_pack_dce_scissor_dbias_emit(uint32_t viewport_count,
                                                  bool dbias_mask_emit,
                                                  bool scissor_emit)
{
   uint64_t word = 0U;
   assert(viewport_count > 0U);

   pvr_csb_pack (&word, DCE_SCISSOR_DBIAS_EMIT, emit) {
      emit.viewport_count_m1 = viewport_count - 1U;
      emit.dbias_mask_emit = dbias_mask_emit;
      emit.scissor_emit = scissor_emit;
   }

   return word;
}

uint64_t pvr_volcanic_pack_dce_barrier(void)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, DCE_BARRIER, barrier) {
      barrier.opcode = VOLCANIC_DCE_OPCODE_BARRIER;
   }

   return word;
}

uint32_t pvr_volcanic_pack_ppp_state(
   const struct pvr_volcanic_ppp_state_info *info,
   uint32_t *dwords_out,
   uint32_t dword_capacity)
{
   uint32_t idx = 0U;
   const bool has_pds_data = info->pds_data_addr.addr != 0U;
   const bool stencil = info->stencil_test_enable;
   const bool two_sided = info->two_sided;
   const uint32_t two_sided_dwords = two_sided ? (stencil ? 2U : 1U) : 0U;
   const uint32_t vp_count =
      CLAMP(info->viewport_count ? info->viewport_count : 1U,
            1U, PVR_VOLCANIC_MAX_VIEWPORTS);
   const uint32_t ppp_dword_count =
      (has_pds_data ? 23U : 22U) + (vp_count - 1U) * VOLCANIC_TA_STATE_VIEWPORT_length -
      (stencil ? 0U : 1U) + two_sided_dwords - (info->omit_stream_out_program ? 2U : 0U);
   assert(dword_capacity >= ppp_dword_count);

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_HEADER, hdr) {
      hdr.pres_ispctl = true;
      hdr.pres_ispctl_fa = true;
      hdr.pres_ispctl_fb = stencil;
      hdr.pres_ispctl_ba = two_sided;
      hdr.pres_ispctl_bb = two_sided && stencil;
      hdr.pres_pds_data_addr = has_pds_data;
      hdr.pres_pds_shader_table_fsr = true;
      hdr.pres_region_clip = true;
      hdr.pres_viewport = true;
      hdr.view_port_count = vp_count - 1U;
      hdr.pres_wclamp = true;
      hdr.pres_outselects = true;
      hdr.pres_varying_word0 = true;
      hdr.pres_varying_word1 = true;
      hdr.pres_varying_word2 = true;
      hdr.pres_ppp_ctrl = true;
      hdr.pres_stream_out_size = true;
      hdr.pres_stream_out_program = !info->omit_stream_out_program;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_ISPCTL, ispctl) {
      ispctl.dce_scissor_active = info->dce_scissor_active;
      ispctl.upass = info->upass;
      ispctl.two_sided = info->two_sided;
      ispctl.bpres = stencil;
      ispctl.dbenable = info->db_enable;
      ispctl.scenable = info->sc_enable;
      ispctl.vistest = info->vis_test;
      ispctl.visreg = info->vis_test ? info->vis_reg : 0U;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_ISPA, ispa) {
      ispa.objtype = info->objtype;
      ispa.passtype = info->passtype;
      ispa.tagwritedisable = info->tag_write_disable;
      ispa.dwritedisable = info->depth_write_disable;
      ispa.dcmpmode = info->depth_cmp_mode;
      ispa.pointlinewidth = info->point_line_width;
      ispa.sref = info->stencil_ref;
   }

   /* Stencil disabled: omit ISPB entirely (scmpmask=swmask=0 would emit
    * 0x0e000000; never emit 0x0e00ffff masks on a stencil-less pass).
    */
   if (stencil) {
      pvr_csb_pack (&dwords_out[idx++], TA_STATE_ISPB, ispb) {
         ispb.scmpmode = info->stencil_front.cmp_mode;
         ispb.sop1 = info->stencil_front.sfail_op;
         ispb.sop2 = info->stencil_front.dpfail_op;
         ispb.sop3 = info->stencil_front.dppass_op;
         ispb.scmpmask = info->stencil_front.compare_mask;
         ispb.swmask = info->stencil_front.write_mask;
      }
   }

   if (two_sided) {
      pvr_csb_pack (&dwords_out[idx++], TA_STATE_ISPA, ispa) {
         ispa.objtype = info->objtype;
         ispa.passtype = info->passtype;
         ispa.tagwritedisable = info->tag_write_disable;
         ispa.dwritedisable = info->depth_write_disable;
         ispa.dcmpmode = info->depth_cmp_mode;
         ispa.pointlinewidth = info->point_line_width;
         ispa.sref = info->stencil_back_ref;
      }

      if (stencil) {
         pvr_csb_pack (&dwords_out[idx++], TA_STATE_ISPB, ispb) {
            ispb.scmpmode = info->stencil_back.cmp_mode;
            ispb.sop1 = info->stencil_back.sfail_op;
            ispb.sop2 = info->stencil_back.dpfail_op;
            ispb.sop3 = info->stencil_back.dppass_op;
            ispb.scmpmask = info->stencil_back.compare_mask;
            ispb.swmask = info->stencil_back.write_mask;
         }
      }
   }

   if (has_pds_data) {
      pvr_csb_pack (&dwords_out[idx++], TA_STATE_PDS_DATA_ADDR, pds_data) {
         pds_data.pds_data_addr = info->pds_data_addr;
      }
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_PDS_SHADER_TABLE_FSR, ps_fsr) {
      ps_fsr.coeff_prog_present = info->coeff_prog_present;
      ps_fsr.fsr_width_log2 = info->fsr_width_log2;
      ps_fsr.fsr_height_log2 = info->fsr_height_log2;
      ps_fsr.fsr_combiner0 = VOLCANIC_TA_FSR_COMBINER_KEEP;
      ps_fsr.fsr_combiner1 = VOLCANIC_TA_FSR_COMBINER_KEEP;
      ps_fsr.shader_table_index = info->shader_table_index;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_REGION_CLIP0, rc0) {
      rc0.mode = VOLCANIC_TA_REGION_CLIP_MODE_OUTSIDE;
      rc0.left = info->region_clip_left;
      rc0.right = info->region_clip_right;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_REGION_CLIP1, rc1) {
      rc1.top = info->region_clip_top;
      rc1.bottom = info->region_clip_bottom;
   }

   /* TA_STATE_VIEWPORT is six consecutive, unmodified float words. */
   STATIC_ASSERT(sizeof(info->viewports[0]) ==
                 VOLCANIC_TA_STATE_VIEWPORT_length * sizeof(*dwords_out));
   if (vp_count == 1U)
      memcpy(&dwords_out[idx], info->viewports, sizeof(info->viewports[0]));
   else
      memcpy(&dwords_out[idx], info->viewports, vp_count * sizeof(info->viewports[0]));
   idx += vp_count * VOLCANIC_TA_STATE_VIEWPORT_length;

   pvr_csb_pack (&dwords_out[idx++], TA_WCLAMP, wclamp) {
      wclamp.val = info->wclamp ? info->wclamp : 0x29e12e13U;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_OUTPUT_SEL, outsel) {
      outsel.vtxsize = info->vtxsize;
      outsel.tsp_unclamped_z_pres = info->unclamped_z_pres;
      outsel.vpt_tgt_pres = info->vpt_tgt_pres;
      outsel.psprite_size_pres = info->psprite_size_pres;
      outsel.render_tgt_pres = info->render_tgt_pres;
      outsel.rhw_pres = info->rhw_pres;
      outsel.clip_cull_planes = info->clip_cull_planes;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_VARYING0, v0) {
      v0.f32_linear = info->f32_linear;
      v0.f32_flat = info->f32_flat;
      v0.f32_npc = info->f32_npc;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_VARYING1, v1) {
      v1.f16_linear = 0U;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_VARYING2, v2) {
      v2.output_clip_planes = info->output_clip_planes;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_PPP_CTRL, ctrl) {
      ctrl.winding_ccw = info->winding_ccw;
      ctrl.pres_prim_id_mode = info->pres_prim_id_mode;
      ctrl.clip_mode = info->clip_mode;
      ctrl.drawclippededges = true;
      ctrl.flatshade_vtx = info->flatshade_vtx;
      ctrl.wclampen = true;
      ctrl.cullmode = info->cullmode;
   }

   pvr_csb_pack (&dwords_out[idx++], TA_STATE_STREAM_OUT0, so0) {
      so0.stream0_ta_output = !info->stream0_ta_output_zero;
   }

   if (!info->omit_stream_out_program) {
      pvr_csb_pack (&dwords_out[idx++], TA_STATE_STREAM_OUT1, so1) {
         so1.sync = false;
      }

      pvr_csb_pack (&dwords_out[idx++], TA_STATE_STREAM_OUT2, so2) {
         so2.pds_data_addr = PVR_DEV_ADDR(0U);
      }
   }

   assert(idx == ppp_dword_count);
   return idx;
}

uint32_t pvr_volcanic_ppp_update(const uint32_t *words,
                                 uint32_t count,
                                 const uint32_t *prev,
                                 uint32_t prev_count,
                                 uint32_t delta[PVR_VOLCANIC_MAX_PPP_DWORDS])
{
   if (prev_count != count || words[0] != prev[0])
      return count;

   if (count <= 1U ||
       memcmp(words + 1U, prev + 1U, (count - 1U) * sizeof(*words)) == 0)
      return 0U;

   /* Emit a partial TA_STATE_HEADER carrying only the sections whose packed
    * words changed. Equal lengths alone don't imply equal layouts, so require
    * matching headers above.
    */
   const struct VOLCANIC_TA_STATE_HEADER hdr =
      pvr_csb_unpack(words, TA_STATE_HEADER);
   struct VOLCANIC_TA_STATE_HEADER dhdr = { 0 };
   uint32_t idx = 1U;
   uint32_t out = 1U;

#define PPP_COPY_WORD(flag, present)                                     \
   if (present) {                                                        \
      if (words[idx] != prev[idx]) {                                     \
         dhdr.flag = true;                                               \
         delta[out++] = words[idx];                                      \
      }                                                                  \
      idx++;                                                             \
   }

   PPP_COPY_WORD(pres_ispctl, hdr.pres_ispctl);
   PPP_COPY_WORD(pres_ispctl_fa, hdr.pres_ispctl_fa);
   PPP_COPY_WORD(pres_ispctl_fb, hdr.pres_ispctl_fb);
   PPP_COPY_WORD(pres_ispctl_ba, hdr.pres_ispctl_ba);
   PPP_COPY_WORD(pres_ispctl_bb, hdr.pres_ispctl_bb);

   /* Keep the PDS shader table and optional PDS data addr paired when either
    * changes.
    */
   assert(hdr.pres_pds_shader_table_fsr);
   const uint32_t pds_len = 1U + hdr.pres_pds_data_addr;
   if (words[idx] != prev[idx] ||
       words[idx + pds_len - 1U] != prev[idx + pds_len - 1U]) {
      dhdr.pres_pds_data_addr = hdr.pres_pds_data_addr;
      dhdr.pres_pds_shader_table_fsr = true;
      memcpy(&delta[out], &words[idx], pds_len * sizeof(*words));
      out += pds_len;
   }
   idx += pds_len;

   if (hdr.pres_region_clip) {
      if (words[idx] != prev[idx] || words[idx + 1U] != prev[idx + 1U]) {
         dhdr.pres_region_clip = true;
         delta[out++] = words[idx];
         delta[out++] = words[idx + 1U];
      }
      idx += 2U;
   }

   if (hdr.pres_viewport) {
      const uint32_t vp_dw =
         (hdr.view_port_count + 1U) * VOLCANIC_TA_STATE_VIEWPORT_length;
      if (memcmp(&words[idx], &prev[idx], vp_dw * sizeof(*words)) != 0) {
         dhdr.pres_viewport = true;
         dhdr.view_port_count = hdr.view_port_count;
         memcpy(&delta[out], &words[idx], vp_dw * sizeof(*words));
         out += vp_dw;
      }
      idx += vp_dw;
   }

   PPP_COPY_WORD(pres_wclamp, hdr.pres_wclamp);
   PPP_COPY_WORD(pres_outselects, hdr.pres_outselects);
   PPP_COPY_WORD(pres_varying_word0, hdr.pres_varying_word0);
   PPP_COPY_WORD(pres_varying_word1, hdr.pres_varying_word1);
   PPP_COPY_WORD(pres_varying_word2, hdr.pres_varying_word2);
   PPP_COPY_WORD(pres_ppp_ctrl, hdr.pres_ppp_ctrl);
   PPP_COPY_WORD(pres_stream_out_size, hdr.pres_stream_out_size);

   if (hdr.pres_stream_out_program) {
      if (words[idx] != prev[idx] || words[idx + 1U] != prev[idx + 1U]) {
         dhdr.pres_stream_out_program = true;
         delta[out++] = words[idx];
         delta[out++] = words[idx + 1U];
      }
      idx += 2U;
   }

#undef PPP_COPY_WORD

   assert(idx == count);
   if (out == 1U)
      return 0U;
   if (out >= count)
      return count;
   VOLCANIC_TA_STATE_HEADER_pack(&delta[0], &dhdr);
   return out;
}

uint32_t pvr_volcanic_pack_ppp_single_viewport_state(
   const struct pvr_volcanic_ppp_single_vp_info *info,
   uint32_t *dwords_out,
   uint32_t dword_capacity)
{
   struct pvr_volcanic_ppp_state_info full = {
      .dce_scissor_active = info->dce_scissor_active,
      .upass = info->upass,
      .two_sided = info->two_sided,
      .db_enable = info->db_enable,
      .sc_enable = info->sc_enable,
      .stencil_test_enable = info->stencil_test_enable,
      .objtype = info->objtype,
      .passtype = info->passtype,
      .tag_write_disable = info->tag_write_disable,
      .depth_write_disable = info->depth_write_disable,
      .depth_cmp_mode = info->depth_cmp_mode,
      .point_line_width = info->point_line_width,
      .stencil_ref = info->stencil_ref,
      .stencil_front = {
         .cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
         .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dppass_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .compare_mask = 0xffU,
         .write_mask = 0xffU,
      },
      .pds_data_addr = info->pds_data_addr,
      .shader_table_index = info->shader_table_index,
      .coeff_prog_present = info->coeff_prog_present,
      .fsr_width_log2 = info->fsr_width_log2,
      .fsr_height_log2 = info->fsr_height_log2,
      .region_clip_left = info->region_clip_left,
      .region_clip_right = info->region_clip_right,
      .region_clip_top = info->region_clip_top,
      .region_clip_bottom = info->region_clip_bottom,
      .viewport_count = 1U,
      .viewports = &info->viewport_a,
      .wclamp = info->wclamp,
      .vtxsize = info->vtxsize,
      .psprite_size_pres = info->psprite_size_pres,
      .rhw_pres = info->rhw_pres,
      .unclamped_z_pres = info->unclamped_z_pres,
      .f32_linear = info->f32_linear,
      .f32_flat = info->f32_flat,
      .f32_npc = info->f32_npc,
      .winding_ccw = info->winding_ccw,
      .pres_prim_id_mode = info->pres_prim_id_mode,
      .clip_mode = info->clip_mode,
      .flatshade_vtx = info->flatshade_vtx,
      .cullmode = info->cullmode,
      .omit_stream_out_program = info->omit_stream_out_program,
      .stream0_ta_output_zero = info->stream0_ta_output_zero,
   };
   return pvr_volcanic_pack_ppp_state(&full, dwords_out, dword_capacity);
}

void pvr_volcanic_pack_ppp_terminate_tiles(uint32_t tile_left,
                                           uint32_t tile_right,
                                           uint32_t tile_bottom,
                                           uint32_t dwords_out[static 3])
{
   pvr_csb_pack (&dwords_out[0], TA_STATE_HEADER, hdr) {
      hdr.pres_terminate = true;
   }

   pvr_csb_pack (&dwords_out[1], TA_STATE_TERMINATE0, term0) {
      term0.clip_right = tile_right;
      term0.clip_bottom = tile_bottom;
   }

   pvr_csb_pack (&dwords_out[2], TA_STATE_TERMINATE1, term1) {
      term1.clip_left = tile_left;
      term1.render_target = 0U;
   }
}

void pvr_volcanic_pack_ppp_terminate(uint32_t width_px,
                                     uint32_t height_px,
                                     uint32_t dwords_out[static 3])
{
   const uint32_t tiles_x = width_px > 0U ? ((width_px + 31U) >> 5) : 1U;
   const uint32_t tiles_y = height_px > 0U ? ((height_px + 31U) >> 5) : 1U;

   pvr_volcanic_pack_ppp_terminate_tiles(0U,
                                         tiles_x - 1U,
                                         tiles_y - 1U,
                                         dwords_out);
}

uint32_t pvr_volcanic_passtype(bool run_fs,
                               bool depth_feedback,
                               bool discard,
                               bool translucent)
{
   if (!run_fs)
      return VOLCANIC_TA_PASSTYPE_OPAQUE;
   if (depth_feedback)
      return VOLCANIC_TA_PASSTYPE_DEPTH_FEEDBACK;
   if (discard)
      return VOLCANIC_TA_PASSTYPE_PUNCH_THROUGH;
   return translucent ? VOLCANIC_TA_PASSTYPE_TRANSLUCENT
                      : VOLCANIC_TA_PASSTYPE_OPAQUE;
}

uint32_t
pvr_volcanic_fs_coeff_common_units(uint32_t fs_usc_coeff_dwords)
{
   if (!fs_usc_coeff_dwords)
      return 0U;

   return DIV_ROUND_UP(DIV_ROUND_UP(fs_usc_coeff_dwords, 3U), 4U);
}

bool
pvr_volcanic_fs_coeff_common_fits(uint32_t fs_usc_coeff_dwords,
                                  bool sample_rate,
                                  uint32_t samples)
{
   if (!sample_rate || samples <= 1U)
      return true;

   return pvr_volcanic_fs_coeff_common_units(fs_usc_coeff_dwords) <= 63U / samples;
}

void pvr_volcanic_pack_pixel_shader_table_entry_ex(
   pvr_dev_addr_t pds_shader_base,
   pvr_dev_addr_t pds_tex_unicode_base,
   pvr_dev_addr_t pds_coeff_blob_base,
   uint32_t pds_data_dwords,
   uint32_t coeff_pds_data_dwords,
   uint32_t usc_unified_bytes,
   uint32_t fs_usc_coeff_dwords,
   bool disable_tri_merge,
   uint64_t entry_out[static 2])
{
   pvr_csb_pack (&entry_out[0], TA_PIXEL_SHADER_TABLE_ENTRY0, e0) {
      e0.pds_tex_unicode_base = pds_tex_unicode_base;
      e0.pds_shader_base = pds_shader_base;
   }

   pvr_csb_pack (&entry_out[1], TA_PIXEL_SHADER_TABLE_ENTRY1, e1) {
      e1.pds_coeff_code_base = pds_coeff_blob_base;
      e1.pds_data_size = (pds_data_dwords + 3U) >> 2;
      e1.pds_coeff_data_size = (coeff_pds_data_dwords + 3U) >> 2;
      e1.usc_common_size = pvr_volcanic_fs_coeff_common_units(fs_usc_coeff_dwords);
      e1.disable_tri_merge = disable_tri_merge;
      e1.prim_pack_en = true;
      e1.usc_unified_size = (usc_unified_bytes + 63U) >> 6;
   }
}

void pvr_volcanic_pack_pixel_shader_table_entry(
   pvr_dev_addr_t pds_shader_base,
   pvr_dev_addr_t pds_tex_unicode_base,
   pvr_dev_addr_t pds_coeff_blob_base,
   uint32_t pds_data_dwords,
   uint32_t coeff_pds_data_dwords,
   uint32_t usc_unified_bytes,
   uint32_t fs_usc_coeff_dwords,
   uint64_t entry_out[static 2])
{
   pvr_volcanic_pack_pixel_shader_table_entry_ex(
      pds_shader_base,
      pds_tex_unicode_base,
      pds_coeff_blob_base,
      pds_data_dwords,
      coeff_pds_data_dwords,
      usc_unified_bytes,
      fs_usc_coeff_dwords,
      false,
      entry_out);
}

void pvr_volcanic_pack_pds_bgnd(uint64_t pds_shader_blob_offset,
                                uint64_t pds_tex_code_offset,
                                uint64_t pds_data_offset,
                                uint32_t usc_unified_bytes,
                                uint32_t pds_temp_dwords,
                                uint32_t pds_data_dwords,
                                uint64_t pds_bgnd_out[static 3])
{
   const uint64_t unified =
      (usc_unified_bytes > 0U) ? (uint64_t)((usc_unified_bytes + 63U) >> 6) : 0ULL;
   const uint64_t temps =
      (pds_temp_dwords > 0U)
         ? ((((uint64_t)pds_temp_dwords + 1ULL) << 16) & UINT64_C(0x1fffffffe0000))
         : 0ULL;
   const uint64_t data =
      (pds_data_dwords > 0U)
         ? ((((uint64_t)pds_data_dwords + 3ULL) << 25) & UINT64_C(0x3fffffff8000000))
         : 0ULL;

   pds_bgnd_out[0] = (pds_shader_blob_offset & ~UINT64_C(0xf)) |
                     ((pds_tex_code_offset & ~UINT64_C(0xf)) << 32);
   pds_bgnd_out[1] = pds_data_offset & ~UINT64_C(0xf);
   pds_bgnd_out[2] = unified | temps | data;
}

uint32_t pvr_volcanic_pack_kmd_compute_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_compute_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity)
{
   uint32_t *stream_ptr = (uint32_t *)stream_out;
   uint32_t *stream_len_ptr = stream_ptr;
   uint32_t stream_len;

   assert(stream_capacity >= 64U);
   memset(stream_out, 0, stream_capacity);

   /* Reserve space for 64-bit KMD_STREAM_HDR. */
   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_TPU_BORDER_COLOUR_TABLE_CDM, v) {
      v.border_colour_table_address = info->border_color_table_addr;
   }
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_CDM);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_CDM_CTRL_STREAM_BASE, v) {
      v.addr = info->cdm_ctrl_stream_base;
   }
   stream_ptr += pvr_cmd_length(CR_CDM_CTRL_STREAM_BASE);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_CDM_CONTEXT_STATE_BASE, v) {
      v.addr = info->cdm_context_state_base;
   }
   stream_ptr += pvr_cmd_length(CR_CDM_CONTEXT_STATE_BASE);

   *stream_ptr++ = info->cdm_resume_pds1;

   if (PVR_HAS_FEATURE(dev_info, compute_morton_capable)) {
      pvr_csb_pack (stream_ptr, CR_CDM_ITEM, v) {
         v.mode = info->force_linear_morton
                     ? VOLCANIC_CR_CDM_ITEM_MODE_FORCE_LINEAR
                     : VOLCANIC_CR_CDM_ITEM_MODE_2D_MORTON;
      }
      stream_ptr += pvr_cmd_length(CR_CDM_ITEM);
   }

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping)) {
      pvr_csb_pack (stream_ptr, CR_COMPUTE_CLUSTER, v) {
         v.mask = info->compute_cluster_mask;
      }
      stream_ptr += pvr_cmd_length(CR_COMPUTE_CLUSTER);
   }

   stream_len = (uint32_t)((uint8_t *)stream_ptr - stream_out);
   assert(stream_len <= stream_capacity);

   pvr_csb_pack ((uint64_t *)stream_len_ptr, KMD_STREAM_HDR, hdr) {
      hdr.length = stream_len;
   }

   return stream_len;
}

uint32_t pvr_volcanic_pack_kmd_geom_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_geom_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity)
{
   uint32_t *stream_ptr = (uint32_t *)stream_out;
   uint32_t *stream_len_ptr = stream_ptr;
   uint32_t stream_len;

   assert(stream_capacity >= 64U);
   memset(stream_out, 0, stream_capacity);

   /* Reserve 64-bit KMD_STREAM_HDR. */
   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   /* Raw 64-bit vdm_ctrl_stream_base: (resident_desc_va & ~7) | (handles << 48). */
   memcpy(stream_ptr, &info->vdm_ctrl_stream_base, sizeof(uint64_t));
   stream_ptr += 2U;

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_TPU_BORDER_COLOUR_TABLE_VDM, v) {
      v.border_colour_table_address = info->border_color_table_addr;
   }
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_VDM);

   *stream_ptr++ = info->ppp_ctrl;
   *stream_ptr++ = info->te_psg;
   *stream_ptr++ = info->vdm_context_resume_task0_size;

   if (PVR_HAS_FEATURE(dev_info, vdm_object_level_lls))
      *stream_ptr++ = info->vdm_context_resume_task3_size;

   pvr_csb_pack (stream_ptr, KMD_STREAM_VIEW_IDX, v) {
      v.idx = info->view_idx;
   }
   stream_ptr += pvr_cmd_length(KMD_STREAM_VIEW_IDX);

   stream_len = (uint32_t)((uint8_t *)stream_ptr - stream_out);
   assert(stream_len <= stream_capacity);

   pvr_csb_pack ((uint64_t *)stream_len_ptr, KMD_STREAM_HDR, hdr) {
      hdr.length = stream_len;
   }

   return stream_len;
}

uint32_t pvr_volcanic_pack_kmd_frag_stream(
   const struct pvr_device_info *dev_info,
   const struct pvr_volcanic_kmd_frag_stream_info *info,
   uint8_t *stream_out,
   uint32_t stream_capacity)
{
   uint32_t *stream_ptr = (uint32_t *)stream_out;
   uint32_t *stream_len_ptr = stream_ptr;
   uint32_t stream_len;

   assert(stream_capacity >= 400U);
   memset(stream_out, 0, stream_capacity);

   /* Reserve 64-bit KMD_STREAM_HDR. */
   stream_ptr += pvr_cmd_length(KMD_STREAM_HDR);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_ISP_SCISSOR_BASE, v) {
      v.addr = info->isp_scissor_base;
   }
   stream_ptr += pvr_cmd_length(CR_ISP_SCISSOR_BASE);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_ISP_DBIAS_BASE, v) {
      v.addr = info->isp_dbias_base;
   }
   stream_ptr += pvr_cmd_length(CR_ISP_DBIAS_BASE);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_ISP_OCLQRY_BASE, v) {
      v.addr = info->isp_oclqry_base;
   }
   stream_ptr += pvr_cmd_length(CR_ISP_OCLQRY_BASE);

   memcpy(stream_ptr, &info->isp_zlsctl, sizeof(uint64_t));
   stream_ptr += 2U;

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_ISP_ZLOAD_BASE, v) {
      v.addr = info->isp_zload_store_base;
   }
   stream_ptr += pvr_cmd_length(CR_ISP_ZLOAD_BASE);

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_ISP_STENCIL_LOAD_BASE, v) {
      v.addr = info->isp_stencil_load_store_base;
   }
   stream_ptr += pvr_cmd_length(CR_ISP_STENCIL_LOAD_BASE);

   if (PVR_HAS_FEATURE(dev_info, requires_fb_cdc_zls_setup)) {
      *stream_ptr++ = 0U;
      *stream_ptr++ = 0U;
   }

   /* pbe_word[8][3] = 192 bytes (48 dwords). */
   memcpy(stream_ptr, info->pbe_word, sizeof(info->pbe_word));
   stream_ptr += 8U * 3U * 2U;

   pvr_csb_pack ((uint64_t *)stream_ptr, CR_TPU_BORDER_COLOUR_TABLE_PDM, v) {
      v.border_colour_table_address = info->border_color_table_addr;
   }
   stream_ptr += pvr_cmd_length(CR_TPU_BORDER_COLOUR_TABLE_PDM);

   /* pds_bgnd[3] + pds_pr_bgnd[3] = 48 bytes (12 dwords). */
   memcpy(stream_ptr, info->pds_bgnd, sizeof(info->pds_bgnd));
   stream_ptr += ARRAY_SIZE(info->pds_bgnd) * 2U;
   memcpy(stream_ptr, info->pds_pr_bgnd, sizeof(info->pds_pr_bgnd));
   stream_ptr += ARRAY_SIZE(info->pds_pr_bgnd) * 2U;

   /* usc_clear_register[8] = 32 bytes (8 dwords). */
   memcpy(stream_ptr, info->usc_clear_register, sizeof(info->usc_clear_register));
   stream_ptr += ARRAY_SIZE(info->usc_clear_register);

   *stream_ptr++ = info->usc_pixel_output_ctrl;
   *stream_ptr++ = info->isp_bgobjdepth;
   *stream_ptr++ = info->isp_bgobjvals;
   *stream_ptr++ = info->isp_aa;

   if (PVR_HAS_FEATURE(dev_info, s7_top_infrastructure))
      *stream_ptr++ = info->isp_xtp_pipe_enable;

   *stream_ptr++ = info->isp_ctl;
   *stream_ptr++ = info->event_pixel_pds_info;

   if (PVR_HAS_FEATURE(dev_info, cluster_grouping))
      *stream_ptr++ = 0U;

   pvr_csb_pack (stream_ptr, KMD_STREAM_VIEW_IDX, v) {
      v.idx = info->view_idx;
   }
   stream_ptr += pvr_cmd_length(KMD_STREAM_VIEW_IDX);

   *stream_ptr++ = info->event_pixel_pds_data;

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support))
      *stream_ptr++ = 0U;

   if (PVR_HAS_FEATURE(dev_info, zls_subtile))
      *stream_ptr++ = 0U;

   *stream_ptr++ = info->zls_stride;
   *stream_ptr++ = info->sls_stride;

   if (PVR_HAS_FEATURE(dev_info, gpu_multicore_support))
      *stream_ptr++ = 0U;

   stream_len = (uint32_t)((uint8_t *)stream_ptr - stream_out);
   assert(stream_len <= stream_capacity);

   pvr_csb_pack ((uint64_t *)stream_len_ptr, KMD_STREAM_HDR, hdr) {
      hdr.length = stream_len;
   }

   /* Carry ZLS_WORD0..2 in a 24 B trailer when ZLS is active so KMD_STREAM_HDR
    * keeps the fixed DRM main stream length (380/392 B) for non-ZLS passes.
    */
   if (info->zls_words[0] || info->zls_words[1] || info->zls_words[2]) {
      assert(stream_len + sizeof(info->zls_words) <= stream_capacity);
      memcpy(stream_out + stream_len, info->zls_words, sizeof(info->zls_words));
      stream_len += (uint32_t)sizeof(info->zls_words);
   }

   return stream_len;
}

uint64_t pvr_volcanic_pack_cr_core_id(uint16_t b,
                                      uint16_t v,
                                      uint16_t n,
                                      uint16_t c)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, CR_CORE_ID, id) {
      id.branch_id = b;
      id.version_id = v;
      id.number_of_scalable_units = n;
      id.config_id = c;
   }

   return word;
}

uint64_t pvr_volcanic_pack_cr_soft_reset(bool garten_en)
{
   uint64_t word = 0U;

   pvr_csb_pack (&word, CR_SOFT_RESET, sr) {
      sr.garten_en = garten_en;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_mmu_cbase_mapping(pvr_dev_addr_t pc_phys_addr)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_MMU_CBASE_MAPPING, reg) {
      reg.addr = pc_phys_addr;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_te_screen(uint32_t xmax_tiles,
                                        uint32_t ymax_tiles)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_TE_SCREEN, reg) {
      reg.xmax = xmax_tiles;
      reg.ymax = ymax_tiles;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_ppp_screen(uint32_t width_px,
                                         uint32_t height_px)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_PPP_SCREEN, reg) {
      reg.pixxmax = width_px;
      reg.pixymax = height_px;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_isp_mtile_size(uint32_t mtile_x,
                                             uint32_t mtile_y)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_ISP_MTILE_SIZE, reg) {
      reg.x = mtile_x;
      reg.y = mtile_y;
   }

   return word;
}

uint32_t pvr_volcanic_calc_tiles_in_flight(uint32_t max_fs_shared_dwords,
                                           uint32_t pout_dwords,
                                           uint32_t samples)
{
   /* Default per-SPU tiles in flight encoded in CR_ISP_CTL[18:16] (must never
    * be 0, which disables all ISP pipes and locks up the 3D DM).
    */
   const uint32_t default_tif = 4U;

   /* Pixel output partition store cap: each tile reserves output registers
    * scaled by CR_USC_PIXEL_OUTPUT_CTRL.width (2, 4, or 8 dwords/pixel) and
    * MSAA sample count. 8 output regs/pixel (pout > 4) exceeds partition
    * capacity at TIF >= 4 and requires <= 2 tiles in flight.
    */
   const uint32_t width_dwords =
      (pout_dwords > 4U) ? 8U : ((pout_dwords > 2U) ? 4U : 2U);
   const uint32_t eff_pout = width_dwords * MAX2(samples, 1U);
   uint32_t pout_tif = default_tif;
   if (eff_pout > 8U)
      pout_tif = 1U;
   else if (eff_pout > 4U)
      pout_tif = 2U;

   /* Fragment shared-register common-store cap: PSTBL_ENTRY1.usc_unified_size
    * allocates shared registers in 64-byte (16-dword) chunks from a ~1024-dword
    * per-USC pool. Reserve 2x headroom for shader-switch fragmentation and
    * pending allocations (budget = 512 dwords = 1024 / 2), keeping
    * sh_dw <= 128 at TIF=4 while scaling high-shared passes down to TIF=1..3.
    */
   uint32_t sh_tif = default_tif;
   if (max_fs_shared_dwords > 0U) {
      const uint32_t sh_dw =
         ALIGN_POT(MIN2(max_fs_shared_dwords, 512U), 16U);
      sh_tif = 512U / sh_dw;
   }

   const uint32_t tif = MIN2(pout_tif, sh_tif);
   return CLAMP(tif, 1U, 7U);
}

uint32_t pvr_volcanic_pack_cr_isp_ctl(uint16_t tiles_in_flight_pipe_ctl,
                                      uint16_t upass_and_mode_ctl)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_ISP_CTL, ctl) {
      ctl.tiles_in_flight_pipe_ctl = tiles_in_flight_pipe_ctl;
      ctl.upass_and_mode_ctl = upass_and_mode_ctl;
   }

   return word;
}

uint32_t pvr_volcanic_pack_pixel_output_ctrl(const struct pvr_device_info *dev_info,
                                             unsigned output_dwords)
{
   uint32_t word;
   pvr_csb_pack (&word, CR_USC_PIXEL_OUTPUT_CTRL, ctrl) {
      /* Width 0 reserves two output registers, 1 reserves four, 2 reserves eight. */
      if (output_dwords > 4U)
         ctrl.width = 2U;
      else if (output_dwords > 2U)
         ctrl.width = 1U;
      else
         ctrl.width = 0U;

      if (dev_info && PVR_HAS_FEATURE(dev_info, usc_pixel_partition_mask)) {
         const unsigned max_partitions =
            PVR_GET_FEATURE_VALUE(dev_info, max_partitions, 16U);
         ctrl.partition_mask = (1U << max_partitions) - 1U;
      }
   }
   return word;
}

uint32_t pvr_volcanic_pack_cr_isp_xtp_pipe_enable(uint32_t pipe_width_mode,
                                                  bool dbias_is_int)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_ISP_XTP_PIPE_ENABLE, reg) {
      reg.pipe_width_mode = pipe_width_mode;
      reg.dbias_is_int = dbias_is_int;
   }

   return word;
}

uint32_t pvr_volcanic_pack_cr_isp_aa(uint32_t mode)
{
   uint32_t word = 0U;

   pvr_csb_pack (&word, CR_ISP_AA, reg) {
      reg.mode = mode;
   }

   return word;
}

void pvr_volcanic_pack_cr_zls_v2(const struct pvr_volcanic_zls_v2_info *info,
                                 uint32_t *zlsctl_out,
                                 uint64_t zls_words_out[static 3])
{
   pvr_csb_pack (zlsctl_out, CR_ISP_ZLSCTL, ctl) {
      ctl.s_resolve_mode = info->s_resolve_mode;
      ctl.s_fbc_or_flush = info->s_fbc_or_flush;
      ctl.z_fbc_or_flush = info->z_fbc_or_flush;
      ctl.z_resolve_mode = info->z_resolve_mode;
      ctl.zformat = info->zformat;
      ctl.sstoreen = info->sstoreen;
      ctl.sloaden = info->sloaden;
      ctl.zstoreen = info->zstoreen;
      ctl.zloaden = info->zloaden;
   }

   pvr_csb_pack (&zls_words_out[0], CR_ZLS_WORD0, w0) {
      w0.size_y_log2 = info->size_y_log2;
      w0.size_x_log2 = info->size_x_log2;
      w0.twiddled = info->twiddled;
      w0.fbcdc_enable = info->fbcdc_enable;
   }

   pvr_csb_pack (&zls_words_out[1], CR_ZLS_WORD1, w1) {
      w1.min_x = info->min_x;
      w1.max_x_m1 = info->max_x > 0U ? info->max_x - 1U : 0U;
      w1.min_y = info->min_y;
      w1.max_y_m1 = info->max_y > 0U ? info->max_y - 1U : 0U;
   }

   pvr_csb_pack (&zls_words_out[2], CR_ZLS_WORD2, w2) {
      w2.stride_m1 = info->stride_pixels > 0U ? info->stride_pixels - 1U : 0U;
   }
}
