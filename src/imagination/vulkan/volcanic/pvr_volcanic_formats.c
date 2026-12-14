/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_formats.h"

#include "hwdef/volcanic_hw_defs.h"
#include "pvr_csb.h"
#include "pvr_macros.h"
#include "util/format/u_formats.h"
#include "util/macros.h"

#define _V PVR_BIND_VERTEX_BUFFER
#define _T PVR_BIND_SAMPLER_VIEW
#define _R PVR_BIND_RENDER_TARGET
#define _Z PVR_BIND_DEPTH_STENCIL
#define _I PVR_BIND_STORAGE_IMAGE

#define FLAGS_V___ (_V)
#define FLAGS__T__ (_T)
#define FLAGS__TR_ (_T | _R)
#define FLAGS__TRI (_T | _R | _I)
#define FLAGS_VT__ (_V | _T)
#define FLAGS_VTR_ (_V | _T | _R)
#define FLAGS_VTRI (_V | _T | _R | _I)
#define FLAGS__T_Z (_T | _Z)

#define FORMAT_PBE(vk, tex_fmt, pbe_fmt, bind_)                            \
   [PIPE_FORMAT_##vk] = {                                     \
      .tex_format = VOLCANIC_TEXSTATE_FORMAT_##tex_fmt,       \
      .depth_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID,   \
      .stencil_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID, \
      .pbe_packmode = pbe_fmt,                                \
      .bind = FLAGS_##bind_,                                  \
   }

#define FORMAT(vk, fmt, bind_) \
   FORMAT_PBE(vk, fmt, VOLCANIC_PBESTATE_PACKMODE_##fmt, bind_)

#define FORMAT_YCBCR(vk, tex_fmt)                             \
   [PIPE_FORMAT_##vk] = {                                     \
      .tex_format = VOLCANIC_TEXSTATE_FORMAT_##tex_fmt,       \
      .depth_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID,   \
      .stencil_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID, \
      .bind = FLAGS__T__,                                     \
   }

#define FORMAT_COMPRESSED(vk, tex_fmt)                        \
   [PIPE_FORMAT_##vk] = {                                     \
      .tex_format = VOLCANIC_TEXSTATE_FORMAT_##tex_fmt,       \
      .depth_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID,   \
      .stencil_tex_format = VOLCANIC_TEXSTATE_FORMAT_INVALID, \
      .bind = FLAGS__T__,                                     \
   }

#define FORMAT_DEPTH_STENCIL(vk, combined_fmt, d_fmt, s_fmt) \
   [PIPE_FORMAT_##vk] = {                                    \
      .tex_format = VOLCANIC_TEXSTATE_FORMAT_##combined_fmt, \
      .depth_tex_format = VOLCANIC_TEXSTATE_FORMAT_##d_fmt,  \
      .stencil_tex_format = VOLCANIC_TEXSTATE_FORMAT_##s_fmt,\
      .bind = FLAGS__T_Z,                                    \
   }

/* clang-format off */
static const struct pvr_format pvr_volcanic_format_table[] = {
   FORMAT(A4R4G4B4_UNORM,      A4R4G4B4,     VTR_),
   FORMAT(B4G4R4A4_UNORM,      A4R4G4B4,     VT__),
   FORMAT(R4G4B4A4_UNORM,      A4R4G4B4,     VT__),
   FORMAT(B5G6R5_UNORM,        R5G6B5,       VTR_),
   FORMAT(B5G5R5A1_UNORM,      A1R5G5B5,     VTR_),
   FORMAT(R8_UNORM,            U8,           VTRI),
   FORMAT(R8_SNORM,            S8,           VTRI),
   FORMAT(R8_UINT,             U8,           VTRI),
   FORMAT(R8_SINT,             S8,           VTRI),
   FORMAT(R8G8_UNORM,          U8U8,         VTRI),
   FORMAT(R8G8_SNORM,          S8S8,         VTRI),
   FORMAT(R8G8_SSCALED,        S8S8,         V___),
   FORMAT(R8G8_UINT,           U8U8,         VTRI),
   FORMAT(R8G8_SINT,           S8S8,         VTRI),
   FORMAT(R8G8B8_UINT,         U8U8U8,       VTR_),
   FORMAT(R8G8B8A8_UNORM,      U8U8U8U8,     VTRI),
   FORMAT(R8G8B8A8_SNORM,      S8S8S8S8,     VTRI),
   FORMAT(R8G8B8A8_UINT,       U8U8U8U8,     VTRI),
   FORMAT(R8G8B8A8_SINT,       S8S8S8S8,     VTRI),
   FORMAT(R8G8B8A8_SRGB,       U8U8U8U8,     _TR_),
   FORMAT(B8G8R8A8_UNORM,      U8U8U8U8,     VTR_),
   FORMAT(B8G8R8A8_SRGB,       U8U8U8U8,     _TR_),
   FORMAT(A8B8G8R8_UNORM,      U8U8U8U8,     VTR_),
   FORMAT(A8B8G8R8_SNORM,      S8S8S8S8,     VTR_),
   FORMAT(A8B8G8R8_UINT,       U8U8U8U8,     VTR_),
   FORMAT(A8B8G8R8_SINT,       S8S8S8S8,     VTR_),
   FORMAT(A8B8G8R8_SRGB,       U8U8U8U8,     _TR_),
   FORMAT(B10G10R10A2_UNORM,   A2R10B10G10,  V___),
   FORMAT(B10G10R10A2_SNORM,   A2R10B10G10,  V___),
   FORMAT(B10G10R10A2_USCALED, A2R10B10G10,  V___),
   FORMAT(B10G10R10A2_SSCALED, A2R10B10G10,  V___),
   FORMAT(R10G10B10A2_UNORM,   A2R10B10G10,  VTRI),
   FORMAT(R10G10B10A2_SNORM,   A2R10B10G10,  V___),
   FORMAT(R10G10B10A2_USCALED, A2R10B10G10,  V___),
   FORMAT(R10G10B10A2_SSCALED, A2R10B10G10,  V___),
   FORMAT_PBE(R10G10B10A2_UINT, A2R10B10G10, VOLCANIC_PBESTATE_PACKMODE_U32, VTRI),
   FORMAT(R16_UNORM,           U16,          VTRI),
   FORMAT(R16_SNORM,           S16,          VTRI),
   FORMAT(R16_UINT,            U16,          VTRI),
   FORMAT(R16_SINT,            S16,          VTRI),
   FORMAT(R16_FLOAT,           F16,          VTRI),
   FORMAT(R16G16_UNORM,        U16U16,       VTRI),
   FORMAT(R16G16_SNORM,        S16S16,       VTRI),
   FORMAT(R16G16_UINT,         U16U16,       VTRI),
   FORMAT(R16G16_SINT,         S16S16,       VTRI),
   FORMAT(R16G16_FLOAT,        F16F16,       VTRI),
   FORMAT(R16G16B16_SNORM,     S16S16S16,    VTR_),
   FORMAT(R16G16B16_UINT,      U16U16U16,    VTR_),
   FORMAT(R16G16B16_SINT,      S16S16S16,    VTR_),
   FORMAT(R16G16B16A16_UNORM,  U16U16U16U16, VTRI),
   FORMAT(R16G16B16A16_SNORM,  S16S16S16S16, VTRI),
   FORMAT(R16G16B16A16_UINT,   U16U16U16U16, VTRI),
   FORMAT(R16G16B16A16_SINT,   S16S16S16S16, VTRI),
   FORMAT(R16G16B16A16_FLOAT,  F16F16F16F16, VTRI),
   FORMAT(R32_UINT,            U32,          VTRI),
   FORMAT(R32_SINT,            S32,          VTRI),
   FORMAT(R32_FLOAT,           F32,          VTRI),
   FORMAT(R32G32_UINT,         U32U32,       VTRI),
   FORMAT(R32G32_SINT,         S32S32,       VTRI),
   FORMAT(R32G32_FLOAT,        F32F32,       VTRI),
   FORMAT(R32G32B32_UINT,      U32U32U32,    VTR_),
   FORMAT(R32G32B32_SINT,      S32S32S32,    VTR_),
   FORMAT(R32G32B32_FLOAT,     F32F32F32,    VTR_),
   FORMAT(R32G32B32A32_UINT,   U32U32U32U32, VTRI),
   FORMAT(R32G32B32A32_SINT,   S32S32S32S32, VTRI),
   FORMAT(R32G32B32A32_FLOAT,  F32F32F32F32, VTRI),
   FORMAT(R11G11B10_FLOAT,     F10F11F11,    VTRI),
   FORMAT_PBE(R9G9B9E5_FLOAT, SE9995, 0, VT__),
   FORMAT_DEPTH_STENCIL(Z16_UNORM, U16, U16, INVALID),
   FORMAT_DEPTH_STENCIL(Z24X8_UNORM, X8U24, X8U24, INVALID),
   FORMAT_DEPTH_STENCIL(Z32_FLOAT, F32, F32, INVALID),
   FORMAT_DEPTH_STENCIL(S8_UINT, U8, INVALID, U8),
   FORMAT_DEPTH_STENCIL(Z24_UNORM_S8_UINT, ST8U24, X8U24, U8X24),
   FORMAT_DEPTH_STENCIL(Z32_FLOAT_S8X24_UINT, X24U8F32, X24X8F32, X24G8X32),
   FORMAT_COMPRESSED(DXT1_RGB,        UBC1),
   FORMAT_COMPRESSED(DXT1_SRGB,       UBC1),
   FORMAT_COMPRESSED(DXT1_RGBA,       UBC1),
   FORMAT_COMPRESSED(DXT1_SRGBA,      UBC1),
   FORMAT_COMPRESSED(DXT3_RGBA,       UBC2),
   FORMAT_COMPRESSED(DXT3_SRGBA,      UBC2),
   FORMAT_COMPRESSED(DXT5_RGBA,       UBC3),
   FORMAT_COMPRESSED(DXT5_SRGBA,      UBC3),
   FORMAT_COMPRESSED(RGTC1_UNORM,     UBC4),
   FORMAT_COMPRESSED(RGTC1_SNORM,     SBC4),
   FORMAT_COMPRESSED(RGTC2_UNORM,     UBC5),
   FORMAT_COMPRESSED(RGTC2_SNORM,     SBC5),
   FORMAT_COMPRESSED(BPTC_RGB_UFLOAT, UBC6),
   FORMAT_COMPRESSED(BPTC_RGB_FLOAT,  SBC6),
   FORMAT_COMPRESSED(BPTC_RGBA_UNORM, UBC7),
   FORMAT_COMPRESSED(BPTC_SRGBA,      UBC7),
   FORMAT_COMPRESSED(ETC2_RGB8, ETC2_RGB),
   FORMAT_COMPRESSED(ETC2_SRGB8, ETC2_RGB),
   FORMAT_COMPRESSED(ETC2_RGB8A1, ETC2_PUNCHTHROUGHA),
   FORMAT_COMPRESSED(ETC2_SRGB8A1, ETC2_PUNCHTHROUGHA),
   FORMAT_COMPRESSED(ETC2_RGBA8, ETC2A_RGBA),
   FORMAT_COMPRESSED(ETC2_SRGBA8, ETC2A_RGBA),
   FORMAT_COMPRESSED(ETC2_R11_UNORM, EAC_R11_UNSIGNED),
   FORMAT_COMPRESSED(ETC2_R11_SNORM, EAC_R11_SIGNED),
   FORMAT_COMPRESSED(ETC2_RG11_UNORM, EAC_RG11_UNSIGNED),
   FORMAT_COMPRESSED(ETC2_RG11_SNORM, EAC_RG11_SIGNED),
   FORMAT_YCBCR(G8_B8R8_420_UNORM, YVU420_2PLANE),
   FORMAT_YCBCR(G8_B8_R8_420_UNORM, YUV420_3PLANE),
};
/* clang-format on */

#undef FORMAT_YCBCR
#undef FORMAT
#undef FORMAT_PBE
#undef FORMAT_DEPTH_STENCIL
#undef FORMAT_COMPRESSED

struct pvr_format_table PVR_PER_ARCH(get_format_table)(void)
{
   return (struct pvr_format_table){
      .formats = pvr_volcanic_format_table,
      .count = ARRAY_SIZE(pvr_volcanic_format_table),
   };
}

uint32_t PVR_PER_ARCH(get_pbe_packmode)(VkFormat format)
{
   enum pipe_format pf = vk_format_to_pipe_format(format);
   assert(pf < ARRAY_SIZE(pvr_volcanic_format_table) &&
          (pvr_volcanic_format_table[pf].bind & PVR_BIND_RENDER_TARGET));
   return pvr_volcanic_format_table[pf].pbe_packmode;
}

uint32_t PVR_PER_ARCH(get_tex_format)(VkFormat vk_format)
{
   const enum pipe_format pformat = vk_format_to_pipe_format(vk_format);

   if (pformat < ARRAY_SIZE(pvr_volcanic_format_table) &&
       pvr_volcanic_format_table[pformat].bind != 0) {
      return pvr_volcanic_format_table[pformat].tex_format;
   }

   return VOLCANIC_TEXSTATE_FORMAT_INVALID;
}

unsigned pvr_volcanic_image_stride_align(VkFormat vk_format)
{
   /* Volcanic linear ZLS (CR_ZLS_WORD2.stride_m1) quantizes row stride up
    * to an 8-pixel multiple in hardware for all depth/stencil formats
    * (D24S8, D32F, D32S8, D16, S8). Align linear depth/stencil widths to
    * 8 pixels so allocation size, rowPitch, TEXSTATE stride, transfers,
    * and ZLS_WORD2 stay consistent without OOB GPU MMU page faults / HWR.
    */
   return vk_format_is_depth_or_stencil(vk_format) ? 8U : 1U;
}

void pvr_volcanic_bgnd_load_pck_info(unsigned bytes,
                                     enum pvr_pbe_accum_format accum_fmt,
                                     unsigned *pck_idx_addr_out,
                                     unsigned *channels_out)
{
   if (bytes == 6U) {
      /* RGB16 targets fetch via U16U16U16 to preserve the 6-byte stride. */
      *pck_idx_addr_out = 57U;
      *channels_out = 2U;
      return;
   }

   switch (accum_fmt) {
   case PVR_PBE_ACCUM_FORMAT_F16:
      *pck_idx_addr_out = 14U; /* PCO_PCK_FMT_F16F16 RN */
      *channels_out = 2U;
      break;
   case PVR_PBE_ACCUM_FORMAT_U16:
   case PVR_PBE_ACCUM_FORMAT_UINT16:
      *pck_idx_addr_out = 57U; /* PCO_PCK_FMT_U1616 scaled */
      *channels_out = 2U;
      break;
   case PVR_PBE_ACCUM_FORMAT_S16:
   case PVR_PBE_ACCUM_FORMAT_SINT16:
      *pck_idx_addr_out = 39U; /* PCO_PCK_FMT_S1616 scaled */
      *channels_out = 2U;
      break;
   case PVR_PBE_ACCUM_FORMAT_S8:
   case PVR_PBE_ACCUM_FORMAT_SINT8:
      *pck_idx_addr_out = 41U; /* PCO_PCK_FMT_S8888 scaled */
      *channels_out = 4U;
      break;
   case PVR_PBE_ACCUM_FORMAT_U8:
   case PVR_PBE_ACCUM_FORMAT_UINT8:
   default:
      *pck_idx_addr_out = 59U; /* PCO_PCK_FMT_U8888 scaled */
      *channels_out = 4U;
      break;
   }
}
