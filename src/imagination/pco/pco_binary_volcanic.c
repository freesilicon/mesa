/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_binary_volcanic.c
 *
 * \brief Clean-room PowerVR Volcanic USC ISA encoder, decoder, and PCO IR
 *        backend emitter for DXT-48-1536 and CXTP-48-1536 targets.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "pvr_iface.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Complete 128-entry Volcanic Special Constant (SC) table (bank 8)
 * Per-row black-box provenance: [V-PROBE:sc_000..sc_127] + [V-HW:hw_sc_rom]
 * ========================================================================= */

const uint32_t pco_volcanic_sc_table[PCO_VOLCANIC_SC_COUNT] = {
   /*   0..  3 [V-PROBE:sc_000..sc_003] [V-HW:hw_sc_rom] */ 0x00000000U, 0x3f800000U, 0x40003c00U, 0x42003800U,
   /*   4..  7 [V-PROBE:sc_004..sc_007] [V-HW:hw_sc_rom] */ 0x34000000U, 0x1c000400U, 0xbc004000U, 0x49004400U,
   /*   8.. 11 [V-PROBE:sc_008..sc_011] [V-HW:hw_sc_rom] */ 0x4c005bf8U, 0x3e004600U, 0xbc004500U, 0x48004d00U,
   /*  12.. 15 [V-PROBE:sc_012..sc_015] [V-HW:hw_sc_rom] */ 0x3c000000U, 0x5c002c00U, 0x80000000U, 0x38003c00U,
   /*  16.. 19 [V-PROBE:sc_016..sc_019] [V-HW:hw_sc_rom] */ 0xc4804900U, 0x30000001U, 0x42485800U, 0x3b461c04U,
   /*  20.. 23 [V-PROBE:sc_020..sc_023] [V-HW:hw_sc_rom] */ 0x10002e66U, 0x3a003266U, 0xb8004700U, 0x389e0100U,
   /*  24.. 27 [V-PROBE:sc_024..sc_027] [V-HW:hw_sc_rom] */ 0x54000102U, 0x28005640U, 0x344a3c00U, 0x8000c248U,
   /*  28.. 31 [V-PROBE:sc_028..sc_031] [V-HW:hw_sc_rom] */ 0x33f83c00U, 0xc0002000U, 0x211f3555U, 0x410021b0U,
   /*  32.. 35 [V-PROBE:sc_032..sc_035] [V-HW:hw_sc_rom] */ 0x02041001U, 0x00000001U, 0x000000ffU, 0x00001000U,
   /*  36.. 39 [V-PROBE:sc_036..sc_039] [V-HW:hw_sc_rom] */ 0xffffffffU, 0x3f13cd3aU, 0x38d1b717U, 0x00000010U,
   /*  40.. 43 [V-PROBE:sc_040..sc_043] [V-HW:hw_sc_rom] */ 0x40000000U, 0xfd400803U, 0x3f000000U, 0x3f3504f3U,
   /*  44.. 47 [V-PROBE:sc_044..sc_047] [V-HW:hw_sc_rom] */ 0x3ed105ecU, 0x00000002U, 0x00000008U, 0x3dcccccdU,
   /*  48.. 51 [V-PROBE:sc_048..sc_051] [V-HW:hw_sc_rom] */ 0x00000018U, 0x3e4ccccdU, 0x00000003U, 0x3a83126fU,
   /*  52.. 55 [V-PROBE:sc_052..sc_055] [V-HW:hw_sc_rom] */ 0x0000ffffU, 0x3b808081U, 0x3f5105ecU, 0x20803c0cU,
   /*  56.. 59 [V-PROBE:sc_056..sc_059] [V-HW:hw_sc_rom] */ 0x3e99999aU, 0x3c008081U, 0xbf800000U, 0x00000007U,
   /*  60.. 63 [V-PROBE:sc_060..sc_063] [V-HW:hw_sc_rom] */ 0x3d4ccccdU, 0x00000004U, 0x3c23d70aU, 0x3eaaaaabU,
   /*  64.. 67 [V-PROBE:sc_064..sc_067] [V-HW:hw_sc_rom] */ 0x3d6147aeU, 0x3ed55555U, 0x414eb852U, 0x3f870a3dU,
   /*  68.. 71 [V-PROBE:sc_068..sc_071] [V-HW:hw_sc_rom] */ 0x3b4d2e1cU, 0x41700000U, 0x3e800000U, 0x41800000U,
   /*  72.. 75 [V-PROBE:sc_072..sc_075] [V-HW:hw_sc_rom] */ 0x42a00000U, 0x501890a0U, 0x3f333333U, 0x48804480U,
   /*  76.. 79 [V-PROBE:sc_076..sc_079] [V-HW:hw_sc_rom] */ 0x3f19999aU, 0x000000c8U, 0x0000001fU, 0x00000006U,
   /*  80.. 83 [V-PROBE:sc_080..sc_083] [V-HW:hw_sc_rom] */ 0x00000005U, 0x3fb8aa3bU, 0x3fb33333U, 0x40400000U,
   /*  84.. 87 [V-PROBE:sc_084..sc_087] [V-HW:hw_sc_rom] */ 0x3ea8f5c3U, 0x3ecccccdU, 0x4019999aU, 0x3e19999aU,
   /*  88.. 91 [V-PROBE:sc_088..sc_091] [V-HW:hw_sc_rom] */ 0x3f72a76fU, 0x3d9e8391U, 0x3d55891aU, 0x3d25aee6U,
   /*  92.. 95 [V-PROBE:sc_092..sc_095] [V-HW:hw_sc_rom] */ 0x3cbc2d0dU, 0x3c37457cU, 0x3bee0683U, 0x3b85da0aU,
   /*  96.. 99 [V-PROBE:sc_096..sc_099] [V-HW:hw_sc_rom] */ 0x3b46fca9U, 0x3b2dd769U, 0x3affffffU, 0x7fffffffU,
   /* 100..103 [V-PROBE:sc_100..sc_103] [V-HW:hw_sc_rom] */ 0x0730601cU, 0x4b80e000U, 0x00000f60U, 0x400ccccdU,
   /* 104..107 [V-PROBE:sc_104..sc_107] [V-HW:hw_sc_rom] */ 0x40a00000U, 0x3fc90fdbU, 0xfe281470U, 0x41000000U,
   /* 108..111 [V-PROBE:sc_108..sc_111] [V-HW:hw_sc_rom] */ 0x40c90fdbU, 0x3aa94f9aU, 0x477fff00U, 0x0000000fU,
   /* 112..115 [V-PROBE:sc_112..sc_115] [V-HW:hw_sc_rom] */ 0x3ccccccdU, 0x3f4ccccdU, 0x49800006U, 0x00010000U,
   /* 116..119 [V-PROBE:sc_116..sc_119] [V-HW:hw_sc_rom] */ 0x40490fdbU, 0x358637bdU, 0x6424067cU, 0x3cbd9b6cU,
   /* 120..123 [V-PROBE:sc_120..sc_123] [V-HW:hw_sc_rom] */ 0x3c9cf09cU, 0x3c460b7dU, 0x3c163b8bU, 0x3bd3097dU,
   /* 124..127 [V-PROBE:sc_124..sc_127] [V-HW:hw_sc_rom] */ 0x3bcfdf10U, 0x3b9dafbeU, 0x3b357a76U, 0x3b09aa38U,
};

int pco_volcanic_sc_lookup(uint32_t val)
{
   for (unsigned i = 0; i < PCO_VOLCANIC_SC_COUNT; ++i) {
      /* Avoid SC115 (0x00010000), which emits a hanging 4-dw BIT38 on HW. */
      if (i == 115U)
         continue;
      if (pco_volcanic_sc_table[i] == val)
         return (int)i;
   }
   return -1;
}

int pco_volcanic_sc_for_low_bit_clear(uint32_t mask)
{
   if (!mask)
      return -1;
   unsigned bits = ffs(mask) - 1;
   if (!bits || mask != (UINT32_MAX << bits))
      return -1;
   return pco_volcanic_sc_lookup(bits);
}

bool pco_volcanic_sc_lookup_u8(uint32_t val, uint16_t *sc_idx_out, uint8_t *elem_out)
{
   if (val > 0xffU)
      return false;
   /* Search byte lane 0 first so callers avoid setting word 3 (src*_elem != 0),
    * keeping INT packets 3 dwords instead of 4 dwords when a .b0 entry exists.
    * Skip SC115 consistently with pco_volcanic_sc_lookup().
    */
   for (unsigned e = 0; e < 4U; ++e) {
      for (unsigned i = 0; i < PCO_VOLCANIC_SC_COUNT; ++i) {
         if (i == 115U)
            continue;
         if (((pco_volcanic_sc_table[i] >> (e * 8U)) & 0xffU) == val) {
            if (sc_idx_out)
               *sc_idx_out = (uint16_t)i;
            if (elem_out)
               *elem_out = (uint8_t)e;
            return true;
         }
      }
   }
   return false;
}

static bool pco_volcanic_sc_lookup_s8_neg_b0(uint32_t val, uint16_t *sc_idx_out)
{
   if (val == 0U || val == 0x80U || val > 0xffU)
      return false;
   const uint32_t neg_b = (256U - val) & 0xffU;
   for (unsigned i = 0U; i < PCO_VOLCANIC_SC_COUNT; ++i) {
      if (i == 115U)
         continue;
      if ((pco_volcanic_sc_table[i] & 0xffU) == neg_b) {
         if (sc_idx_out)
            *sc_idx_out = (uint16_t)i;
         return true;
      }
   }
   return false;
}

bool pco_volcanic_sc_lookup_f16(uint32_t f32_val, uint16_t *sc_idx_out,
                                enum pco_volcanic_fop_fmt *fmt_out)
{
   const uint32_t exp = (f32_val >> 23) & 0xffU, mant = f32_val & 0x7fffffU;
   if (exp < 113U || exp > 142U || (mant & 0x1fffU) != 0U)
      return false;
   const uint16_t h16 = (uint16_t)(((f32_val >> 16) & 0x8000U) |
                                   ((exp - 112U) << 10) | (mant >> 13));
   for (unsigned pass = 0U; pass < 2U; ++pass) {
      for (unsigned i = 0U; i < PCO_VOLCANIC_SC_COUNT; ++i) {
         if (i == 115U)
            continue;
         uint32_t v = pco_volcanic_sc_table[i];
         if ((pass ? (uint16_t)(v >> 16) : (uint16_t)v) == h16) {
            if (sc_idx_out) *sc_idx_out = (uint16_t)i;
            if (fmt_out) *fmt_out = pass ? PCO_VOLCANIC_FOP_FMT_F16_HI : PCO_VOLCANIC_FOP_FMT_F16_LO;
            return true;
         }
      }
   }
   return false;
}

bool pco_volcanic_sc_lookup_fop(uint32_t f32_val, bool allow_neg, bool allow_f16,
                                uint16_t *sc_idx_out, enum pco_volcanic_fop_fmt *fmt_out,
                                bool *neg_out)
{
   uint16_t idx;
   enum pco_volcanic_fop_fmt fmt = PCO_VOLCANIC_FOP_FMT_F32;
   bool neg = false;
   int sc = pco_volcanic_sc_lookup(f32_val);
   const uint32_t exp = (f32_val >> 23) & 0xffU;
   if (sc >= 0) {
      idx = (uint16_t)sc;
   } else if (allow_neg && exp != 0U && exp != 0xffU &&
              (sc = pco_volcanic_sc_lookup(f32_val ^ 0x80000000U)) >= 0) {
      idx = (uint16_t)sc; neg = true;
   } else if (allow_f16 && pco_volcanic_sc_lookup_f16(f32_val, &idx, &fmt)) {
   } else if (allow_f16 && allow_neg &&
              pco_volcanic_sc_lookup_f16(f32_val ^ 0x80000000U, &idx, &fmt)) {
      neg = true;
   } else {
      return false;
   }
   if (sc_idx_out) *sc_idx_out = idx;
   if (fmt_out) *fmt_out = fmt;
   if (neg_out) *neg_out = neg;
   return true;
}

/* =========================================================================
 * Bit scatter/gather helpers
 * ========================================================================= */

struct vbit_pos {
   uint8_t word;
   uint8_t bit;
};

static inline void
vbit_set(uint32_t w[4], unsigned wi, unsigned bit, uint32_t val)
{
   if (val & 1U)
      w[wi] |= (1U << bit);
   else
      w[wi] &= ~(1U << bit);
}

static inline uint32_t
vbit_get(const uint32_t w[4], unsigned wi, unsigned bit)
{
   return (w[wi] >> bit) & 1U;
}

static inline void
vbits_put(uint32_t w[4], const struct vbit_pos *map, unsigned count, uint32_t val)
{
   for (unsigned i = 0; i < count; ++i)
      vbit_set(w, map[i].word, map[i].bit, (val >> i) & 1U);
}

static inline uint32_t
vbits_get(const uint32_t w[4], const struct vbit_pos *map, unsigned count)
{
   uint32_t val = 0;
   for (unsigned i = 0; i < count; ++i)
      val |= vbit_get(w, map[i].word, map[i].bit) << i;
   return val;
}

/* Swapped 2-bit CC encoding used by FOP, INT, BIT, MOV, ITR, SMP, AF32:
 * 0->0x0 (ALWAYS), 1->0x2 (EXEC_MASK), 2->0x1 (!p0), 3->0x3 (p0).
 */
static inline uint32_t cc_encode_swapped(enum pco_volcanic_cc cc)
{
   static const uint8_t tbl[4] = { 0x0, 0x2, 0x1, 0x3 };
   return tbl[cc & 3U];
}

static inline enum pco_volcanic_cc cc_decode_swapped(uint32_t raw)
{
   static const enum pco_volcanic_cc tbl[4] = {
      PCO_VOLCANIC_CC_ALWAYS,
      PCO_VOLCANIC_CC_NOT_P0,
      PCO_VOLCANIC_CC_EXEC_MASK,
      PCO_VOLCANIC_CC_P0,
   };
   return tbl[raw & 3U];
}

/* Standard 2-bit SF encoding: 0->0x2, 1->0x1, 2(NONE)->0x0, 3(ALT)->0x3. */
static inline uint32_t sf_encode_std(enum pco_volcanic_sf sf)
{
   static const uint8_t tbl[4] = { 0x2, 0x1, 0x0, 0x3 };
   return tbl[sf & 3U];
}

static inline enum pco_volcanic_sf sf_decode_std(uint32_t raw)
{
   static const enum pco_volcanic_sf tbl[4] = {
      PCO_VOLCANIC_SF_NONE,
      PCO_VOLCANIC_SF_1,
      PCO_VOLCANIC_SF_0,
      PCO_VOLCANIC_SF_ALT,
   };
   return tbl[raw & 3U];
}

/* FOP 2-bit SF encoding: 0->0x1, 1->0x2, 2(NONE)->0x0, 3(ALT)->0x3. */
static inline uint32_t sf_encode_fop(enum pco_volcanic_sf sf)
{
   static const uint8_t tbl[4] = { 0x1, 0x2, 0x0, 0x3 };
   return tbl[sf & 3U];
}

static inline enum pco_volcanic_sf sf_decode_fop(uint32_t raw)
{
   static const enum pco_volcanic_sf tbl[4] = {
      PCO_VOLCANIC_SF_NONE,
      PCO_VOLCANIC_SF_0,
      PCO_VOLCANIC_SF_1,
      PCO_VOLCANIC_SF_ALT,
   };
   return tbl[raw & 3U];
}

/* =========================================================================
 * Family prefix classification, defaults, and bit-31 EOI framing
 * Provenance: [V-PROBE] VK_KHR_pipeline_binary + [V-HW:hw_csb_render_compute]
 * ========================================================================= */

enum pco_volcanic_family pco_volcanic_classify_w0(uint32_t w0)
{
   uint32_t p7 = w0 & 0x7fU;
   if (p7 & 1U)
      return PCO_VOLCANIC_FAM_FOP;

   if ((p7 & 0x0fU) == 0x00U)
      return PCO_VOLCANIC_FAM_INT;

   if (p7 == 0x3aU)
      return PCO_VOLCANIC_FAM_EMI;
   if (p7 == 0x3eU)
      return PCO_VOLCANIC_FAM_SMP;
   if (p7 == 0x3cU)
      return PCO_VOLCANIC_FAM_TAP;

   switch (p7 & 0x3fU) {
   case 0x18U:
      return PCO_VOLCANIC_FAM_DOT8;
   case 0x38U:
      return PCO_VOLCANIC_FAM_BIT_LUT16;
   case 0x0aU:
      return PCO_VOLCANIC_FAM_MOV;
   case 0x0cU:
      return PCO_VOLCANIC_FAM_ITR;
   case 0x0eU:
      return PCO_VOLCANIC_FAM_DMA;
   case 0x2aU:
      return PCO_VOLCANIC_FAM_PSB_WR;
   case 0x2cU:
      return PCO_VOLCANIC_FAM_PSB_RD;
   case 0x1aU:
      return PCO_VOLCANIC_FAM_AF32;
   case 0x08U:
      return PCO_VOLCANIC_FAM_CTRL_BP;
   case 0x1cU:
      return PCO_VOLCANIC_FAM_CTRL;
   case 0x1eU:
      return PCO_VOLCANIC_FAM_COND;
   case 0x28U:
      return PCO_VOLCANIC_FAM_AP;
   default:
      return PCO_VOLCANIC_FAM_INVALID;
   }
}

unsigned pco_volcanic_family_max_words(enum pco_volcanic_family fam)
{
   switch (fam) {
   case PCO_VOLCANIC_FAM_FOP:
   case PCO_VOLCANIC_FAM_DOT8:
   case PCO_VOLCANIC_FAM_ITR:
   case PCO_VOLCANIC_FAM_PSB_WR:
      return 3U;
   case PCO_VOLCANIC_FAM_INT:
   case PCO_VOLCANIC_FAM_BIT_LUT16:
   case PCO_VOLCANIC_FAM_MOV:
   case PCO_VOLCANIC_FAM_DMA:
   case PCO_VOLCANIC_FAM_SMP:
   case PCO_VOLCANIC_FAM_CTRL_BP:
   case PCO_VOLCANIC_FAM_CTRL:
   case PCO_VOLCANIC_FAM_COND:
      return 4U;
   case PCO_VOLCANIC_FAM_EMI:
   case PCO_VOLCANIC_FAM_PSB_RD:
   case PCO_VOLCANIC_FAM_AF32:
   case PCO_VOLCANIC_FAM_TAP:
   case PCO_VOLCANIC_FAM_AP:
      return 2U;
   default:
      return 0U;
   }
}

void pco_volcanic_family_defaults(enum pco_volcanic_family fam, uint32_t def[4])
{
   def[0] = 0;
   def[1] = 0;
   def[2] = 0;
   def[3] = 0;

   switch (fam) {
   case PCO_VOLCANIC_FAM_FOP:
      def[1] = 0x00400808U;
      def[2] = 0x00000400U;
      break;
   case PCO_VOLCANIC_FAM_DOT8:
      def[1] = 0x04048010U;
      break;
   case PCO_VOLCANIC_FAM_INT:
      def[1] = 0x01902008U;
      def[2] = 0x040c0a98U;
      break;
   case PCO_VOLCANIC_FAM_BIT_LUT16:
      def[1] = 0x25b60800U;
      def[2] = 0x1a008240U;
      def[3] = 0x00000200U;
      break;
   case PCO_VOLCANIC_FAM_MOV:
      def[1] = 0x00000800U;
      def[2] = 0x00400030U;
      break;
   case PCO_VOLCANIC_FAM_ITR:
      def[1] = 0x21000080U;
      def[2] = 0x00002000U;
      break;
   case PCO_VOLCANIC_FAM_EMI:
      def[1] = 0x0000304aU;
      break;
   case PCO_VOLCANIC_FAM_PSB_WR:
      def[1] = 0x00010030U;
      def[2] = 0x00001008U;
      break;
   case PCO_VOLCANIC_FAM_SMP:
      def[1] = 0x42400008U;
      def[2] = 0x000c0100U;
      break;
   case PCO_VOLCANIC_FAM_AF32:
      def[1] = 0x00000200U;
      break;
   case PCO_VOLCANIC_FAM_COND:
      def[1] = 0x00000020U;
      break;
   case PCO_VOLCANIC_FAM_TAP:
      def[1] = 0x00040024U;
      break;
   case PCO_VOLCANIC_FAM_AP:
      def[1] = 0x00000084U;
      break;
   default:
      break;
   }
}

unsigned pco_volcanic_packet_len(const uint32_t *words, unsigned max_avail)
{
   unsigned limit = MIN2(max_avail, PCO_VOLCANIC_MAX_WORDS);
   for (unsigned i = 0; i < limit; ++i) {
      if (words[i] & PCO_VOLCANIC_EOI_BIT)
         return i + 1U;
   }
   return 0U;
}

unsigned pco_volcanic_pack_elide(enum pco_volcanic_family fam,
                                 const uint32_t w[4],
                                 unsigned min_words,
                                 uint32_t out[4])
{
   unsigned max_w = pco_volcanic_family_max_words(fam);
   if (max_w == 0)
      return 0;

   uint32_t def[4];
   pco_volcanic_family_defaults(fam, def);

   unsigned floor_w = MAX2(1U, MIN2(min_words, max_w));
   unsigned len = max_w;
   while (len > floor_w && (w[len - 1] & PCO_VOLCANIC_PAYLOAD_MASK) == def[len - 1])
      len--;

   for (unsigned i = 0; i < len; ++i)
      out[i] = w[i] & PCO_VOLCANIC_PAYLOAD_MASK;

   out[len - 1] |= PCO_VOLCANIC_EOI_BIT;
   return len;
}

bool pco_volcanic_unpack_words(const uint32_t *words,
                               unsigned max_avail,
                               enum pco_volcanic_family *fam_out,
                               uint32_t w_out[4],
                               unsigned *len_out)
{
   if (!words || max_avail == 0)
      return false;

   enum pco_volcanic_family fam = pco_volcanic_classify_w0(words[0]);
   if (fam == PCO_VOLCANIC_FAM_INVALID)
      return false;

   unsigned len = pco_volcanic_packet_len(words, max_avail);
   unsigned max_w = pco_volcanic_family_max_words(fam);
   if (len == 0 || len > max_w)
      return false;

   uint32_t def[4];
   pco_volcanic_family_defaults(fam, def);
   for (unsigned i = 0; i < 4; ++i)
      w_out[i] = (i < len) ? (words[i] & PCO_VOLCANIC_PAYLOAD_MASK) : def[i];

   if (fam_out)
      *fam_out = fam;
   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * Unified linear bank-offset operand slot codecs
 * ========================================================================= */

struct vslot_range {
   enum pco_volcanic_bank bank;
   uint16_t base;
   uint16_t max_idx; /* inclusive */
};

static bool
vslot_encode(const struct vslot_range *ranges,
             unsigned num_ranges,
             struct pco_volcanic_reg reg,
             uint32_t *packed_out)
{
   for (unsigned i = 0; i < num_ranges; ++i) {
      if (ranges[i].bank == reg.bank && reg.index <= ranges[i].max_idx) {
         *packed_out = (uint32_t)ranges[i].base + (uint32_t)reg.index;
         return true;
      }
   }
   return false;
}

static bool
vslot_decode(const struct vslot_range *ranges,
             unsigned num_ranges,
             uint32_t packed,
             struct pco_volcanic_reg *reg_out)
{
   for (unsigned i = 0; i < num_ranges; ++i) {
      if (packed >= ranges[i].base &&
          packed <= (uint32_t)ranges[i].base + (uint32_t)ranges[i].max_idx) {
         reg_out->bank = ranges[i].bank;
         reg_out->index = (uint16_t)(packed - ranges[i].base);
         return true;
      }
   }
   return false;
}

/* =========================================================================
 * 1. ISA_CTRL (0x1c) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW]
 * ========================================================================= */

static const struct vbit_pos ctrl_imm_map[32] = {
   /*  0.. 7 */ {0,16}, {0,14}, {0,13}, {0,15}, {0,17}, {0,18}, {0,28}, {1, 7},
   /*  8..15 */ {1, 9}, {1,12}, {1,11}, {1, 8}, {1, 6}, {1, 5}, {1, 4}, {1, 3},
   /* 16..23 */ {0,30}, {0,29}, {0,26}, {0,19}, {0,21}, {0,24}, {0,23}, {0,22},
   /* 24..31 */ {0,20}, {0,27}, {0,25}, {1, 0}, {1, 2}, {1, 1}, {1,17}, {1,19},
};

unsigned pco_volcanic_encode_ctrl(const struct pco_volcanic_ctrl *in,
                                  uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_CTRL_WGBARRIER ||
       in->bcc > 6 || in->dst > 15 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   uint32_t w[4] = { 0x1cU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->op & 0xfU) << 6;
   w[0] |= ((uint32_t)in->fence_wait & 0x3U) << 10;
   vbit_set(w, 0, 12, (in->bcc >> 1) & 1U);
   vbit_set(w, 1, 10, in->bcc & 1U);
   vbit_set(w, 1, 15, (in->bcc >> 2) & 1U);

   vbits_put(w, ctrl_imm_map, 32, in->imm);

   vbit_set(w, 1, 13, in->link ? 1U : 0U);
   vbit_set(w, 1, 14, in->dst & 1U);
   vbit_set(w, 1, 16, (in->dst >> 1) & 1U);
   vbit_set(w, 1, 18, in->fence_set & 1U);
   w[1] |= (((uint32_t)in->fence_set >> 1) & 0x3U) << 20;
   vbit_set(w, 1, 22, in->phas_end ? 1U : 0U);
   vbit_set(w, 1, 23, in->flag_b ? 1U : 0U);
   w[1] |= ((uint32_t)in->mutex_id & 0xfU) << 24;
   vbit_set(w, 1, 28, in->flag_a ? 1U : 0U);
   vbit_set(w, 1, 29, in->trigger ? 1U : 0U);
   vbit_set(w, 1, 30, in->phase_rate ? 1U : 0U);

   w[2] |= ((uint32_t)in->dst >> 2) & 0x3U;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_CTRL, w, in->min_words, out);
}

bool pco_volcanic_decode_ctrl(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_ctrl *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_CTRL)
      return false;

   uint32_t op = (w[0] >> 6) & 0xfU;
   if (op > 13)
      return false;
   uint32_t bcc = vbit_get(w, 1, 10) | (vbit_get(w, 0, 12) << 1) |
                  (vbit_get(w, 1, 15) << 2);
   if (bcc > 6)
      return false;
   if ((w[2] >> 2) != 0 || w[3] != 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_ctrl_op)op;
   out->fence_wait = (w[0] >> 10) & 0x3U;
   out->fence_set = vbit_get(w, 1, 18) | (((w[1] >> 20) & 0x3U) << 1);
   out->bcc = bcc;
   out->dst = vbit_get(w, 1, 14) | (vbit_get(w, 1, 16) << 1) |
              ((w[2] & 0x3U) << 2);
   out->link = vbit_get(w, 1, 13) != 0;
   out->phas_end = vbit_get(w, 1, 22) != 0;
   out->flag_b = vbit_get(w, 1, 23) != 0;
   out->mutex_id = (w[1] >> 24) & 0xfU;
   out->flag_a = vbit_get(w, 1, 28) != 0;
   out->trigger = vbit_get(w, 1, 29) != 0;
   out->phase_rate = vbit_get(w, 1, 30) != 0;
   out->imm = vbits_get(w, ctrl_imm_map, 32);
   out->min_words = len;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 2. ISA_COND (0x1e) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW]
 * ========================================================================= */

unsigned pco_volcanic_encode_cond(const struct pco_volcanic_cond *in,
                                  uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_COND_CNDLTB || in->p0 > 6 || in->p1 > 6 ||
       in->sf > 5 || in->adj > 2047 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   uint32_t w[4] = { 0x1eU, 0, 0, 0 };
   vbit_set(w, 0, 6, in->cc2 & 1U);
   vbit_set(w, 0, 14, (in->cc2 >> 1) & 1U);

   vbit_set(w, 0, 10, in->op & 1U);
   vbit_set(w, 0, 15, (in->op >> 1) & 1U);
   vbit_set(w, 0, 7, (in->op >> 2) & 1U);

   vbit_set(w, 0, 8, in->sf & 1U);
   w[1] |= (((uint32_t)in->sf >> 1) & 0x3U) << 4;

   vbit_set(w, 0, 9, in->fence_wait & 1U);
   vbit_set(w, 0, 11, (in->fence_wait >> 1) & 1U);

   w[0] |= ((uint32_t)in->p0 & 0x3U) << 12;
   vbit_set(w, 0, 20, (in->p0 >> 2) & 1U);
   vbit_set(w, 0, 16, in->neg0 ? 1U : 0U);
   vbit_set(w, 0, 17, in->neg1 ? 1U : 0U);
   vbit_set(w, 0, 18, in->p1 & 1U);
   w[0] |= (((uint32_t)in->p1 >> 1) & 0x3U) << 22;

   vbit_set(w, 0, 21, in->adj & 1U);
   vbit_set(w, 0, 19, (in->adj >> 1) & 1U);
   w[0] |= (((uint32_t)in->adj >> 2) & 0x1fU) << 24;
   w[1] |= ((uint32_t)in->adj >> 7) & 0xfU;

   w[0] |= ((uint32_t)in->cc & 0x3U) << 29;
   w[1] |= ((uint32_t)in->fence_set & 0x7U) << 6;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_COND, w, in->min_words, out);
}

bool pco_volcanic_decode_cond(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_cond *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_COND)
      return false;

   uint32_t op = vbit_get(w, 0, 10) | (vbit_get(w, 0, 15) << 1) |
                 (vbit_get(w, 0, 7) << 2);
   uint32_t p0 = ((w[0] >> 12) & 0x3U) | (vbit_get(w, 0, 20) << 2);
   uint32_t p1 = vbit_get(w, 0, 18) | (((w[0] >> 22) & 0x3U) << 1);
   uint32_t sf = vbit_get(w, 0, 8) | (((w[1] >> 4) & 0x3U) << 1);
   if (op > 5 || p0 > 6 || p1 > 6 || sf > 5 || (w[1] >> 9) != 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_cond_op)op;
   out->cc = (enum pco_volcanic_cc)((w[0] >> 29) & 0x3U);
   out->cc2 = vbit_get(w, 0, 6) | (vbit_get(w, 0, 14) << 1);
   out->sf = sf;
   out->fence_wait = vbit_get(w, 0, 9) | (vbit_get(w, 0, 11) << 1);
   out->fence_set = (w[1] >> 6) & 0x7U;
   out->p0 = p0;
   out->p1 = p1;
   out->neg0 = vbit_get(w, 0, 16) != 0;
   out->neg1 = vbit_get(w, 0, 17) != 0;
   out->adj = vbit_get(w, 0, 21) | (vbit_get(w, 0, 19) << 1) |
              (((w[0] >> 24) & 0x1fU) << 2) | ((w[1] & 0xfU) << 7);
   out->min_words = len;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 3. ISA_FOP (odd W0) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW:hw_fop_tst]
 * ========================================================================= */

static const struct vslot_range fop_dst0_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x180,  15 },
   { PCO_VOLCANIC_BANK_NONE,     0x1a0,   0 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x1c0,   7 },
};

static const struct vslot_range fop_src_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x300,  15 },
   { PCO_VOLCANIC_BANK_TEMP,     0x400, 255 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x500,   7 },
   { PCO_VOLCANIC_BANK_SC,       0x600, 127 },
};

static const struct vbit_pos fop_dst0_bits[9] = {
   {0,4}, {0,16}, {0,24}, {1,1}, {1,10}, {1,13}, {0,18}, {0,8}, {0,5},
};
static const struct vbit_pos fop_src0_bits[11] = {
   {0,6}, {0,12}, {0,20}, {0,19}, {0,29}, {0,28}, {1,14}, {2,0}, {0,30}, {0,11}, {0,15},
};
static const struct vbit_pos fop_src1_bits[11] = {
   {0,22}, {1,0}, {1,6}, {1,8}, {1,18}, {1,26}, {2,7}, {2,18}, {1,2}, {0,1}, {1,11},
};
static const struct vbit_pos fop_src2_bits[11] = {
   {0,14}, {0,21}, {0,25}, {0,27}, {1,5}, {1,7}, {1,19}, {2,2}, {1,4}, {0,2}, {1,3},
};
static const struct vbit_pos fop_op_bits[4] = { {0,7}, {0,13}, {0,17}, {1,30} };
static const struct vbit_pos fop_cc_bits[2] = { {1,27}, {2,10} };
static const struct vbit_pos fop_sf_bits[2] = { {0,23}, {1,9} };
static const struct vbit_pos fop_fset_bits[3] = { {2,1}, {2,4}, {2,5} };
static const struct vbit_pos fop_fwait_bits[2] = { {1,23}, {1,24} };
static const struct vbit_pos fop_tst_bits[3] = { {1,12}, {1,16}, {1,17} };
static const struct vbit_pos fop_cmp_bits[2] = { {1,21}, {1,29} };
static const struct vbit_pos fop_d0fmt_bits[2] = { {0,3}, {2,8} };
static const struct vbit_pos fop_d1fmt_bits[2] = { {2,9}, {2,12} };
static const struct vbit_pos fop_s0fmt_bits[2] = { {0,9}, {2,17} };
static const struct vbit_pos fop_s1fmt_bits[2] = { {0,10}, {2,16} };
static const struct vbit_pos fop_s2fmt_bits[2] = { {0,26}, {2,15} };

static const uint8_t fop_op_to_raw[12] = {
   0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xa, 0xb, 0x4, 0x5, 0x6, 0x7,
};
static const uint8_t fop_raw_to_op[12] = {
   0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
};
static const uint8_t fop_fmt_swap[4] = { 0x0, 0x2, 0x1, 0x3 };
/* Per-entry [V-PROBE:ftst_0_neq..ftst_7_lt] + [V-HW:hw_fop_tst]:
 *   [0]=0x0 (NEQ, ftst_0_neq), [1]=0x2 (EQ, ftst_1_eq),
 *   [2]=0x1 (FMIN_TEST, ftst_2_fmin), [3]=0x3 (FMAX_TEST, ftst_3_fmax),
 *   [4]=0x4 (GT, ftst_4_gt), [5]=0x6 (GTE, ftst_5_gte),
 *   [6]=0x5 (LTE, ftst_6_lte), [7]=0x7 (LT, ftst_7_lt).
 */
static const uint8_t fop_tst_swap[8] = { 0x0, 0x2, 0x1, 0x3, 0x4, 0x6, 0x5, 0x7 };

unsigned pco_volcanic_encode_fop(const struct pco_volcanic_fop *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op >= ARRAY_SIZE(fop_op_to_raw))
      return 0;

   uint32_t d0, s0, s1, s2;
   if (!vslot_encode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src0, &s0) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src1, &s1) ||
       !vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), in->src2, &s2))
      return 0;

   uint32_t w[4] = { 1U, 0, 0, 0 };
   vbits_put(w, fop_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, fop_sf_bits, 2, sf_encode_fop(in->sf));
   vbits_put(w, fop_fset_bits, 3, in->fence_set);
   vbits_put(w, fop_fwait_bits, 2, in->fence_wait);
   vbits_put(w, fop_op_bits, 4, fop_op_to_raw[in->op]);
   vbits_put(w, fop_tst_bits, 3, fop_tst_swap[in->tst_type & 7U]);
   vbits_put(w, fop_cmp_bits, 2, in->cmp_mode & 3U);

   vbits_put(w, fop_d0fmt_bits, 2, fop_fmt_swap[in->dst0_fmt & 3U]);
   vbits_put(w, fop_d1fmt_bits, 2, in->dst1_fmt & 3U);
   vbits_put(w, fop_s0fmt_bits, 2, fop_fmt_swap[in->src0_fmt & 3U]);
   vbits_put(w, fop_s1fmt_bits, 2, fop_fmt_swap[in->src1_fmt & 3U]);
   vbits_put(w, fop_s2fmt_bits, 2, fop_fmt_swap[in->src2_fmt & 3U]);

   vbit_set(w, 2, 11, in->sat ? 1U : 0U);
   vbit_set(w, 2, 22, in->rtz ? 1U : 0U);

   vbit_set(w, 1, 28, in->src0_abs ? 1U : 0U);
   vbit_set(w, 1, 15, in->src0_neg ? 1U : 0U);
   vbit_set(w, 2, 14, in->src0_flr ? 1U : 0U);

   vbit_set(w, 2, 6, in->src2_abs ? 1U : 0U);
   vbit_set(w, 1, 20, in->src2_neg ? 1U : 0U);
   vbit_set(w, 1, 25, in->src2_flr ? 1U : 0U);

   vbits_put(w, fop_dst0_bits, 9, d0);
   if (in->dst1.bank == PCO_VOLCANIC_BANK_NONE) {
      vbit_set(w, 1, 22, 1U);
   } else if (in->dst1.bank == PCO_VOLCANIC_BANK_INTERNAL && in->dst1.index < 8) {
      vbit_set(w, 1, 22, 0U);
      vbit_set(w, 2, 3, in->dst1.index & 1U);
      w[2] |= (((uint32_t)in->dst1.index >> 1) & 0x3U) << 19;
   } else {
      return 0;
   }

   vbits_put(w, fop_src0_bits, 11, s0);
   vbits_put(w, fop_src1_bits, 11, s1);
   vbits_put(w, fop_src2_bits, 11, s2);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_FOP, w, 1, out);
}

bool pco_volcanic_decode_fop(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_fop *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_FOP)
      return false;

   uint32_t op_raw = vbits_get(w, fop_op_bits, 4);
   if (op_raw >= ARRAY_SIZE(fop_raw_to_op))
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_fop_op)fop_raw_to_op[op_raw];
   out->cc = cc_decode_swapped(vbits_get(w, fop_cc_bits, 2));
   out->sf = sf_decode_fop(vbits_get(w, fop_sf_bits, 2));
   out->fence_set = vbits_get(w, fop_fset_bits, 3);
   out->fence_wait = vbits_get(w, fop_fwait_bits, 2);
   out->tst_type = fop_tst_swap[vbits_get(w, fop_tst_bits, 3) & 7U];
   out->cmp_mode = vbits_get(w, fop_cmp_bits, 2);

   out->dst0_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_d0fmt_bits, 2)];
   out->dst1_fmt = vbits_get(w, fop_d1fmt_bits, 2);
   out->src0_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s0fmt_bits, 2)];
   out->src1_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s1fmt_bits, 2)];
   out->src2_fmt = (enum pco_volcanic_fop_fmt)fop_fmt_swap[vbits_get(w, fop_s2fmt_bits, 2)];
   out->sat = vbit_get(w, 2, 11) != 0;
   out->rtz = vbit_get(w, 2, 22) != 0;

   out->src0_abs = vbit_get(w, 1, 28) != 0;
   out->src0_neg = vbit_get(w, 1, 15) != 0;
   out->src0_flr = vbit_get(w, 2, 14) != 0;
   out->src2_abs = vbit_get(w, 2, 6) != 0;
   out->src2_neg = vbit_get(w, 1, 20) != 0;
   out->src2_flr = vbit_get(w, 1, 25) != 0;

   if (!vslot_decode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges),
                     vbits_get(w, fop_dst0_bits, 9), &out->dst0) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src0_bits, 11), &out->src0) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src1_bits, 11), &out->src1) ||
       !vslot_decode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges),
                     vbits_get(w, fop_src2_bits, 11), &out->src2))
      return false;

   if (vbit_get(w, 1, 22)) {
      out->dst1 = pco_vreg_none();
   } else {
      uint16_t idx = (uint16_t)(vbit_get(w, 2, 3) | (((w[2] >> 19) & 0x3U) << 1));
      out->dst1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
   }

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 4. ISA_AF32 (0x1a) — [V-PROBE:af32_sin..af32_cos_neg] + [V-HW:hw_af32_trig]
 * ========================================================================= */

static const struct vslot_range af32_reg_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x180,  15 },
};

static const struct vbit_pos af32_dst_bits[9] = {
   {0,7}, {0,8}, {0,16}, {0,20}, {0,30}, {1,2}, {1,6}, {0,26}, {0,23},
};
static const struct vbit_pos af32_src_bits[9] = {
   {0,9}, {0,13}, {0,19}, {0,22}, {1,1}, {1,4}, {1,7}, {0,29}, {0,27},
};
static const struct vbit_pos af32_op_bits[4] = { {0,11}, {0,17}, {0,25}, {1,0} };
static const struct vbit_pos af32_cc_bits[2] = { {1,5}, {1,9} };
static const struct vbit_pos af32_sf_bits[2] = { {0,14}, {1,11} };
static const struct vbit_pos af32_fset_bits[3] = { {0,21}, {0,24}, {0,28} };
static const struct vbit_pos af32_fwait_bits[2] = { {0,10}, {0,15} };
static const struct vbit_pos af32_dfmt_bits[2] = { {0,18}, {1,12} };

static const uint8_t af32_op_to_raw[13] = {
   0x0, 0x2, 0x4, 0x6, 0x8, 0xa, 0xc, 0xe, 0x1, 0x3, 0x5, 0x7, 0x9,
};

unsigned pco_volcanic_encode_af32(const struct pco_volcanic_af32 *in,
                                  uint32_t out[4])
{
   /* ISA_AF32 is strictly Desched-Fenced (identical to DMA.LD): only D0
    * (PCO_VOLCANIC_SF_1, raw=0x1) is legal; SF_0 (W0), SF_ALT (W1), and
    * SF_NONE are illegal on Volcanic silicon.
    */
   if ((unsigned)in->op >= ARRAY_SIZE(af32_op_to_raw) ||
       in->sf != PCO_VOLCANIC_SF_1)
      return 0;

   /* BRN73233 ([V-PROBE:af32_sin_abs..af32_cos_neg] [V-HW:hw_af32_trig]):
    * AF32 FSIN/FCOS guard against folding abs/neg modifiers directly onto op.
    */
   if ((in->op == PCO_VOLCANIC_AF32_FSIN || in->op == PCO_VOLCANIC_AF32_FSIN_HP ||
        in->op == PCO_VOLCANIC_AF32_FCOS || in->op == PCO_VOLCANIC_AF32_FCOS_HP) &&
       (in->src_abs || in->src_neg))
      return 0;

   uint32_t d, s;
   if (!vslot_encode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), in->dst, &d) ||
       !vslot_encode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), in->src, &s))
      return 0;

   uint32_t w[4] = { 0x1aU, 0, 0, 0 };
   vbits_put(w, af32_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, af32_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, af32_fset_bits, 3, in->fence_set);
   vbits_put(w, af32_fwait_bits, 2, in->fence_wait);
   vbits_put(w, af32_dfmt_bits, 2, in->dst_fmt & 3U);
   vbit_set(w, 0, 6, in->src_f16 ? 1U : 0U);
   vbit_set(w, 1, 10, (in->src_f16 && in->src_elem_hi) ? 1U : 0U);
   vbit_set(w, 1, 3, in->src_abs ? 1U : 0U);
   vbit_set(w, 1, 8, in->src_neg ? 1U : 0U);
   vbits_put(w, af32_op_bits, 4, af32_op_to_raw[in->op]);
   vbits_put(w, af32_dst_bits, 9, d);
   vbits_put(w, af32_src_bits, 9, s);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_AF32, w, 1, out);
}

bool pco_volcanic_decode_af32(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_af32 *out,
                              unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_AF32)
      return false;

   uint32_t op_raw = vbits_get(w, af32_op_bits, 4);
   int op = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(af32_op_to_raw); ++i) {
      if (af32_op_to_raw[i] == op_raw) {
         op = (int)i;
         break;
      }
   }
   if (op < 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_af32_op)op;
   out->cc = cc_decode_swapped(vbits_get(w, af32_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, af32_sf_bits, 2));
   out->fence_set = vbits_get(w, af32_fset_bits, 3);
   out->fence_wait = vbits_get(w, af32_fwait_bits, 2);
   out->dst_fmt = (enum pco_volcanic_af32_dst_fmt)vbits_get(w, af32_dfmt_bits, 2);
   out->src_f16 = vbit_get(w, 0, 6) != 0;
   out->src_elem_hi = vbit_get(w, 1, 10) != 0;
   out->src_abs = vbit_get(w, 1, 3) != 0;
   out->src_neg = vbit_get(w, 1, 8) != 0;

   if (!vslot_decode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges),
                     vbits_get(w, af32_dst_bits, 9), &out->dst) ||
       !vslot_decode(af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges),
                     vbits_get(w, af32_src_bits, 9), &out->src))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 5. ISA_INT (W0[3:0] = 0x0) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW]
 * ========================================================================= */

static const struct vslot_range int_dst0_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP,     0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,       0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE,     0x3a0,   0 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x3c0,   7 },
};

static const struct vslot_range int_dst1_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT,         0x00, 15 },
   { PCO_VOLCANIC_BANK_INTERNAL,     0x10,  7 },
   { PCO_VOLCANIC_BANK_BIT_PRED_DST, 0x18,  0 },
   { PCO_VOLCANIC_BANK_NONE,         0x1c,  0 },
};

static const struct vslot_range int_src01_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,       0x000, 511 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_SR,       0x300,  63 },
   { PCO_VOLCANIC_BANK_TEMP,     0x400, 255 },
   { PCO_VOLCANIC_BANK_SLOT,     0x500,  15 },
   { PCO_VOLCANIC_BANK_SC,       0x600, 127 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x700,   7 },
};

/* INT.src2 with hi = {w1[2], w1[23]}:
 * hi=0: TEMP(0..127), hi=1: VI(0..127), hi=2: SC(0..127),
 * hi=3: SR(0..63), SLOT(0x40..0x4f), INT(0x60..0x67).
 */
static const struct vslot_range int_src2_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 127 },
   { PCO_VOLCANIC_BANK_VI,       0x080, 127 },
   { PCO_VOLCANIC_BANK_SC,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SR,       0x180,  63 },
   { PCO_VOLCANIC_BANK_SLOT,     0x1c0,  15 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x1e0,   7 },
};

static const struct vslot_range int_src3_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT,     0x00, 15 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x10,  7 },
   { PCO_VOLCANIC_BANK_SC,       0x18,  0 },
};

static const struct vbit_pos int_dst0_bits[10] = {
   {0,19}, {1,9}, {1,21}, {1,27}, {2,6}, {1,14}, {1,11}, {0,9}, {0,4}, {2,3},
};
static const struct vbit_pos int_dst1_bits[5] = {
   {2,28}, {3,0}, {1,24}, {2,4}, {2,11},
};
static const struct vbit_pos int_src0_bits[11] = {
   {0,6}, {0,16}, {0,17}, {1,4}, {1,16}, {0,27}, {2,14}, {2,24}, {0,24}, {0,7}, {0,28},
};
static const struct vbit_pos int_src1_bits[11] = {
   {0,15}, {1,6}, {1,5}, {1,8}, {1,15}, {1,22}, {2,2}, {2,12}, {0,30}, {0,5}, {0,20},
};
static const struct vbit_pos int_src2_bits[9] = {
   {1,10}, {1,29}, {1,25}, {2,10}, {2,5}, {0,22}, {1,19}, {1,2}, {1,23},
};
static const struct vbit_pos int_src3_bits[5] = {
   {2,25}, {3,5}, {3,25}, {2,7}, {2,19},
};
static const struct vbit_pos int_cc_bits[2] = { {2,1}, {2,26} };
static const struct vbit_pos int_sf_bits[2] = { {0,18}, {1,13} };
static const struct vbit_pos int_fset_bits[3] = { {2,22}, {2,23}, {2,30} };
static const struct vbit_pos int_fwait_bits[2] = { {0,29}, {1,7} };
static const struct vbit_pos int_op_bits[4] = { {0,8}, {0,25}, {1,26}, {1,30} };
static const struct vbit_pos int_movc_bits[3] = { {3,3}, {3,17}, {3,18} };
static const struct vbit_pos int_alumode_bits[2] = { {0,12}, {0,21} };
static const struct vbit_pos int_resfmt_bits[3] = { {0,13}, {1,3}, {3,21} };
static const struct vbit_pos int_opfmt_bits[3] = { {0,11}, {1,12}, {2,18} };
static const struct vbit_pos int_submode_bits[2] = { {3,11}, {3,16} };
static const struct vbit_pos int_s0fmt_bits[3] = { {0,10}, {2,8}, {2,9} };
static const struct vbit_pos int_s1fmt_bits[3] = { {0,14}, {0,23}, {2,13} };
static const struct vbit_pos int_s2fmt_bits[3] = { {1,0}, {2,0}, {2,27} };
static const struct vbit_pos int_s3fmt_bits[3] = { {2,16}, {2,17}, {3,8} };
static const struct vbit_pos int_s0elem_bits[2] = { {3,1}, {3,7} };
static const struct vbit_pos int_s1elem_bits[2] = { {3,6}, {3,10} };
static const struct vbit_pos int_s2elem_bits[2] = { {3,12}, {3,15} };

static const uint8_t int_s12fmt_enc[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
static const uint8_t int_s12fmt_dec[8] = { 0, 4, 1, 5, 2, 6, 3, 7 };
static const uint8_t int_s3fmt_enc[6] = { 0, 1, 4, 5, 2, 3 };
static const uint8_t int_s3fmt_dec[6] = { 0, 1, 4, 5, 2, 3 };
static const uint8_t int_movc_enc[5] = { 0x0, 0x4, 0x1, 0x5, 0x2 };

unsigned pco_volcanic_encode_int(const struct pco_volcanic_int *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op > 11 || in->movc > 4 || (unsigned)in->res_fmt > 5 ||
       (unsigned)in->src0_fmt > 7 || (unsigned)in->src1_fmt > 7 ||
       (unsigned)in->src2_fmt > 5 || (unsigned)in->src3_fmt > 5)
      return 0;

   uint32_t d0, d1, s0, s1, s2, s3;
   if (!vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges), in->dst1, &d1) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src0, &s0) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src1, &s1) ||
       !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), in->src2, &s2) ||
       !vslot_encode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges), in->src3, &s3))
      return 0;

   uint32_t w[4] = { 0, 0, 0, 0 }; /* W0[3:0] = 0x0 prefix */
   vbits_put(w, int_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, int_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, int_fset_bits, 3, in->fence_set);
   vbits_put(w, int_fwait_bits, 2, in->fence_wait);
   vbits_put(w, int_op_bits, 4, in->op);
   vbits_put(w, int_movc_bits, 3, int_movc_enc[in->movc]);
   vbits_put(w, int_alumode_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->alu_mode));
   vbits_put(w, int_resfmt_bits, 3, in->res_fmt);
   /* Hardware INT destination/op format ({W0[11], W1[12], W2[18]}),
    * dest_mask (W1[20]), and predicate output enable (W1[18]).
    */
   vbits_put(w, int_opfmt_bits, 3, in->dst_fmt & 7U);
   vbit_set(w, 1, 20, in->dest_mask ? 1U : 0U);
   vbit_set(w, 1, 18, in->pred_out_en ? 1U : 0U);
   vbit_set(w, 3, 13, in->sat ? 1U : 0U);
   vbit_set(w, 2, 15, in->carry_sel ? 1U : 0U);
   vbits_put(w, int_submode_bits, 2, in->sub_mode & 3U);

   vbits_put(w, int_s0fmt_bits, 3, in->src0_fmt);
   vbits_put(w, int_s0elem_bits, 2, in->src0_elem & 3U);
   vbit_set(w, 2, 21, in->src0_neg ? 1U : 0U);
   vbit_set(w, 2, 29, in->src0_abs ? 1U : 0U);

   vbits_put(w, int_s1fmt_bits, 3, int_s12fmt_enc[in->src1_fmt]);
   vbits_put(w, int_s1elem_bits, 2, in->src1_elem & 3U);
   vbit_set(w, 2, 20, in->src1_neg ? 1U : 0U);
   vbit_set(w, 3, 4, in->src1_abs ? 1U : 0U);

   vbits_put(w, int_s2fmt_bits, 3, int_s12fmt_enc[in->src2_fmt]);
   vbits_put(w, int_s2elem_bits, 2, in->src2_elem & 3U);
   vbit_set(w, 3, 2, in->src2_neg ? 1U : 0U);
   vbit_set(w, 3, 9, in->src2_abs ? 1U : 0U);

   vbits_put(w, int_s3fmt_bits, 3, int_s3fmt_enc[in->src3_fmt]);

   vbits_put(w, int_dst0_bits, 10, d0);
   vbits_put(w, int_dst1_bits, 5, d1);
   vbits_put(w, int_src0_bits, 11, s0);
   vbits_put(w, int_src1_bits, 11, s1);
   vbits_put(w, int_src2_bits, 9, s2);
   vbits_put(w, int_src3_bits, 5, s3);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_INT, w, 1, out);
}

bool pco_volcanic_decode_int(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_int *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_INT)
      return false;

   uint32_t op = vbits_get(w, int_op_bits, 4);
   if (op > 11)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_int_op)op;
   out->cc = cc_decode_swapped(vbits_get(w, int_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, int_sf_bits, 2));
   out->fence_set = vbits_get(w, int_fset_bits, 3);
   out->fence_wait = vbits_get(w, int_fwait_bits, 2);
   out->alu_mode = (enum pco_volcanic_int_alu_mode)cc_decode_swapped(
      vbits_get(w, int_alumode_bits, 2));
   out->res_fmt = (enum pco_volcanic_int_res_fmt)vbits_get(w, int_resfmt_bits, 3);
   out->dst_fmt = (enum pco_volcanic_int_fmt)vbits_get(w, int_opfmt_bits, 3);
   out->dest_mask = vbit_get(w, 1, 20) != 0;
   out->pred_out_en = vbit_get(w, 1, 18) != 0;
   out->sat = vbit_get(w, 3, 13) != 0;
   out->carry_sel = vbit_get(w, 2, 15) != 0;
   out->sub_mode = vbits_get(w, int_submode_bits, 2);

   uint32_t m_raw = vbits_get(w, int_movc_bits, 3);
   for (unsigned i = 0; i < ARRAY_SIZE(int_movc_enc); ++i) {
      if (int_movc_enc[i] == m_raw) {
         out->movc = i;
         break;
      }
   }

   out->src0_fmt = (enum pco_volcanic_int_fmt)vbits_get(w, int_s0fmt_bits, 3);
   out->src0_elem = vbits_get(w, int_s0elem_bits, 2);
   out->src0_neg = vbit_get(w, 2, 21) != 0;
   out->src0_abs = vbit_get(w, 2, 29) != 0;

   out->src1_fmt = (enum pco_volcanic_int_fmt)int_s12fmt_dec[vbits_get(w, int_s1fmt_bits, 3)];
   out->src1_elem = vbits_get(w, int_s1elem_bits, 2);
   out->src1_neg = vbit_get(w, 2, 20) != 0;
   out->src1_abs = vbit_get(w, 3, 4) != 0;

   out->src2_fmt = (enum pco_volcanic_int_fmt)int_s12fmt_dec[vbits_get(w, int_s2fmt_bits, 3)];
   out->src2_elem = vbits_get(w, int_s2elem_bits, 2);
   out->src2_neg = vbit_get(w, 3, 2) != 0;
   out->src2_abs = vbit_get(w, 3, 9) != 0;

   uint32_t s3f = vbits_get(w, int_s3fmt_bits, 3);
   if (s3f < ARRAY_SIZE(int_s3fmt_dec))
      out->src3_fmt = (enum pco_volcanic_int_fmt)int_s3fmt_dec[s3f];

   if (!vslot_decode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                     vbits_get(w, int_dst0_bits, 10), &out->dst0) ||
       !vslot_decode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges),
                     vbits_get(w, int_dst1_bits, 5), &out->dst1) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, int_src0_bits, 11), &out->src0) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, int_src1_bits, 11), &out->src1) ||
       !vslot_decode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges),
                     vbits_get(w, int_src2_bits, 9), &out->src2) ||
       !vslot_decode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges),
                     vbits_get(w, int_src3_bits, 5), &out->src3))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 6. ISA_BIT (0x38 16-bit LUT) — [V-PROBE:bit_3in_mux..bit_ibfe] + [V-HW:hw_bit_lut16]
 * ========================================================================= */

static const struct vslot_range bit_src2_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP,     0x000, 255 },
   { PCO_VOLCANIC_BANK_SC,       0x100, 127 },
   { PCO_VOLCANIC_BANK_SLOT,     0x180,  15 },
   { PCO_VOLCANIC_BANK_VI,       0x200, 127 },
   { PCO_VOLCANIC_BANK_INTERNAL, 0x280,   7 },
   { PCO_VOLCANIC_BANK_SR,       0x300,  63 },
};

/* BIT_NO_P0_LUT (0x38) operand/control bitmaps ([V-PROBE:bit_3in_mux]). */
static const struct vbit_pos bit38_dst0_bits[10] = {
   {0,8}, {0,14}, {0,19}, {1,1}, {1,9}, {1,10}, {1,8}, {0,20}, {0,16}, {0,6},
};
static const struct vbit_pos bit38_dst1_bits[5] = {
   {3,5}, {3,12}, {2,27}, {2,28}, {3,9},
};
static const struct vbit_pos bit38_src0_bits[11] = {
   {0,13}, {0,17}, {1,2}, {0,29}, {1,3}, {1,7}, {1,16}, {3,2}, {0,7}, {0,9}, {1,20},
};
static const struct vbit_pos bit38_src1_bits[11] = {
   {0,25}, {1,4}, {1,12}, {1,15}, {2,1}, {2,10}, {3,7}, {3,13}, {1,5}, {0,15}, {1,21},
};
static const struct vbit_pos bit38_src2_bits[10] = {
   {1,22}, {1,19}, {1,25}, {2,20}, {2,16}, {2,8}, {3,10}, {2,0}, {1,17}, {2,12},
};
static const struct vbit_pos bit38_src3_bits[5] = {
   {2,19}, {3,1}, {3,21}, {1,29}, {2,15},
};
static const struct vbit_pos bit38_lut_bits[16] = {
   {3,14}, {0,21}, {1, 0}, {1,23}, {2,17}, {0,26}, {0,27}, {1,26},
   {2,24}, {0,22}, {0,30}, {1,24}, {2,14}, {0,28}, {0,24}, {2, 9},
};
static const struct vbit_pos bit38_cc_bits[2] = { {1,14}, {2,6} };
static const struct vbit_pos bit38_sf_bits[2] = { {0,10}, {0,23} };
static const struct vbit_pos bit38_fset_bits[3] = { {2,7}, {2,11}, {2,13} };
static const struct vbit_pos bit38_fwait_bits[2] = { {0,11}, {0,18} };
static const struct vbit_pos bit38_sft1_bits[4] = { {2,2}, {1,30}, {3,3}, {3,8} };
static const struct vbit_pos bit38_maskm_bits[4] = { {2,22}, {2,30}, {1,6}, {1,28} };
static const struct vbit_pos bit38_sft2_bits[4] = { {3,4}, {3,6}, {3,11}, {2,23} };
static const struct vbit_pos bit38_tst0_bits[3] = { {3,20}, {0,12}, {1,27} };
static const struct vbit_pos bit38_srcsel_bits[2] = { {1,18}, {2,25} };
static const struct vbit_pos bit38_cntop_bits[2] = { {2,29}, {3,16} };
static const struct vbit_pos bit38_shc_bits[3] = { {1,13}, {2,21}, {3,0} };
static const struct vbit_pos bit38_tst1_bits[3] = { {3,15}, {3,17}, {3,18} };
static const uint8_t bit38_shc_swap[8] = { 0, 2, 1, 3, 4, 6, 5, 7 };

unsigned pco_volcanic_encode_bit(const struct pco_volcanic_bit *in,
                                 uint32_t out[4])
{
   uint32_t d0, d1 = 0, s0, s1, s2, s3;
   if (!vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges), in->dst0, &d0) ||
       !vslot_encode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges), in->dst1, &d1) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src0, &s0) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), in->src1, &s1) ||
       !vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), in->src2, &s2) ||
       !vslot_encode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges), in->src3, &s3))
      return 0;

   uint32_t w[4] = { 0x38U, 0, 0, 0 };
   vbits_put(w, bit38_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, bit38_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, bit38_fset_bits, 3, in->fence_set);
   vbits_put(w, bit38_fwait_bits, 2, in->fence_wait);

   vbits_put(w, bit38_sft1_bits, 4, in->sft1_mode & 0xfU);
   vbits_put(w, bit38_maskm_bits, 4, in->mask_mode & 0xfU);
   vbit_set(w, 1, 11, in->mask_en ? 1U : 0U);
   vbits_put(w, bit38_sft2_bits, 4, in->sft2_mode & 0xfU);
   vbits_put(w, bit38_tst0_bits, 3, in->tst_op0 & 0x7U);
   vbits_put(w, bit38_srcsel_bits, 2, in->src_sel & 0x3U);
   vbit_set(w, 2, 18, in->flag60 ? 1U : 0U);
   vbit_set(w, 2, 26, in->cnt_en ? 1U : 0U);
   vbits_put(w, bit38_cntop_bits, 2, in->cnt_op & 0x3U);
   vbits_put(w, bit38_shc_bits, 3, bit38_shc_swap[in->sh_c & 0x7U]);
   vbit_set(w, 2, 3, in->flag78 ? 1U : 0U);
   vbit_set(w, 2, 5, in->flag7c ? 1U : 0U);
   vbits_put(w, bit38_tst1_bits, 3, in->tst_op1 & 0x7U);

   vbits_put(w, bit38_lut_bits, 16, in->lut & 0xffffU);
   vbits_put(w, bit38_dst0_bits, 10, d0);
   vbits_put(w, bit38_dst1_bits, 5, d1);
   vbits_put(w, bit38_src0_bits, 11, s0);
   vbits_put(w, bit38_src1_bits, 11, s1);
   vbits_put(w, bit38_src2_bits, 10, s2);
   vbits_put(w, bit38_src3_bits, 5, s3);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_BIT_LUT16, w, 1, out);
}

bool pco_volcanic_decode_bit(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_bit *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;

   memset(out, 0, sizeof(*out));
   if (fam != PCO_VOLCANIC_FAM_BIT_LUT16)
      return false;

   out->cc = cc_decode_swapped(vbits_get(w, bit38_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, bit38_sf_bits, 2));
   out->fence_set = vbits_get(w, bit38_fset_bits, 3);
   out->fence_wait = vbits_get(w, bit38_fwait_bits, 2);
   out->sft1_mode = vbits_get(w, bit38_sft1_bits, 4);
   out->mask_mode = vbits_get(w, bit38_maskm_bits, 4);
   out->mask_en = vbit_get(w, 1, 11) != 0;
   out->sft2_mode = vbits_get(w, bit38_sft2_bits, 4);
   out->tst_op0 = vbits_get(w, bit38_tst0_bits, 3);
   out->src_sel = vbits_get(w, bit38_srcsel_bits, 2);
   out->flag60 = vbit_get(w, 2, 18) != 0;
   out->cnt_en = vbit_get(w, 2, 26) != 0;
   out->cnt_op = vbits_get(w, bit38_cntop_bits, 2);
   out->sh_c = bit38_shc_swap[vbits_get(w, bit38_shc_bits, 3) & 7U];
   out->flag78 = vbit_get(w, 2, 3) != 0;
   out->flag7c = vbit_get(w, 2, 5) != 0;
   out->tst_op1 = vbits_get(w, bit38_tst1_bits, 3);
   out->lut = vbits_get(w, bit38_lut_bits, 16);

   if (!vslot_decode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                     vbits_get(w, bit38_dst0_bits, 10), &out->dst0) ||
       !vslot_decode(int_dst1_ranges, ARRAY_SIZE(int_dst1_ranges),
                     vbits_get(w, bit38_dst1_bits, 5), &out->dst1) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, bit38_src0_bits, 11), &out->src0) ||
       !vslot_decode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges),
                     vbits_get(w, bit38_src1_bits, 11), &out->src1) ||
       !vslot_decode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges),
                     vbits_get(w, bit38_src2_bits, 10), &out->src2) ||
       !vslot_decode(int_src3_ranges, ARRAY_SIZE(int_src3_ranges),
                     vbits_get(w, bit38_src3_bits, 5), &out->src3))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 7. ISA_MOV (0x0a) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW:hw_pck_conv_fmt]
 * ========================================================================= */

static const struct vslot_range mov_src_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x600,  127 },
   { PCO_VOLCANIC_BANK_SH,   0x800,  511 },
   { PCO_VOLCANIC_BANK_EMC,  0xa00,    0 },
   { PCO_VOLCANIC_BANK_CF,   0xc00,  131 },
};

static const struct vslot_range mov_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x500,  127 },
   { PCO_VOLCANIC_BANK_EMC,  0x580,    0 },
   { PCO_VOLCANIC_BANK_CF,   0x600,  131 },
   { PCO_VOLCANIC_BANK_SLOT, 0x700,   15 },
   { PCO_VOLCANIC_BANK_NONE, 0x780,    0 },
};

static const struct vslot_range mov_bstlen_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x0000, 28671 },
   { PCO_VOLCANIC_BANK_TEMP, 0x7000,   255 },
   { PCO_VOLCANIC_BANK_NONE, 0x7800,     0 },
};

static const struct vslot_range mov_convfmt_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x780,   15 },
};

static const struct vslot_range mov_idxaddr_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200, 255 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
};

static const struct vslot_range mov_idxmod_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200,  63 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
};

static const struct vbit_pos mov_src_bits[12] = {
   {0,18}, {0,22}, {0,21}, {0,25}, {1,7}, {1,18}, {1,26}, {1,28}, {2,0}, {1,19}, {0,7}, {0,13},
};
static const struct vbit_pos mov_dst_bits[11] = {
   {0,9}, {0,10}, {0,23}, {0,24}, {1,15}, {1,24}, {1,27}, {1,29}, {0,14}, {1,5}, {0,30},
};
static const struct vbit_pos mov_bstlen_bits[15] = {
   {0,27}, {0,26}, {0,28}, {1,0}, {1,2}, {1,6}, {1,8}, {1,14}, {1,23}, {1,1}, {1,30}, {0,6}, {0,15}, {0,16}, {0,17},
};
static const struct vbit_pos mov_convfmt_bits[11] = {
   {2,23}, {2,10}, {2,24}, {2,25}, {2,26}, {2,27}, {2,11}, {2,28}, {2,29}, {2,30}, {2,12},
};
static const struct vbit_pos mov_idxaddr_bits[10] = {
   {1,22}, {1,4}, {1,17}, {1,21}, {1,12}, {2,3}, {1,16}, {2,8}, {2,9}, {2,5},
};
static const struct vbit_pos mov_idxmod_bits[10] = {
   {1,11}, {1,25}, {1,20}, {2,16}, {2,17}, {2,18}, {2,19}, {2,20}, {2,21}, {2,22},
};
static const struct vbit_pos mov_cc_bits[2] = { {2,1}, {2,4} };
static const struct vbit_pos mov_sf_bits[3] = { {0,11}, {0,8}, {0,19} };
static const struct vbit_pos mov_fset_bits[3] = { {1,3}, {1,9}, {1,13} };
static const struct vbit_pos mov_fwait_bits[2] = { {0,20}, {0,29} };
static const struct vbit_pos mov_elemsz_bits[2] = { {2,2}, {2,6} };
static const struct vbit_pos mov_mode_bits[2] = { {0,12}, {1,10} };
static const struct vbit_pos mov_tstop_bits[4] = { {2,13}, {2,14}, {3,1}, {3,2} };

unsigned pco_volcanic_encode_mov(const struct pco_volcanic_mov *in,
                                 uint32_t out[4])
{
   if (in->mov_mode > PCO_VOLCANIC_MOV_STMOV || in->elem_size > 2 ||
       in->tst_op > 11 || in->sf > 5)
      return 0;

   uint32_t s, d, bl, cf, ia, im;
   if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), in->src, &s) ||
       !vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), in->dst, &d) ||
       !vslot_encode(mov_bstlen_ranges, ARRAY_SIZE(mov_bstlen_ranges), in->bst_len, &bl) ||
       !vslot_encode(mov_convfmt_ranges, ARRAY_SIZE(mov_convfmt_ranges), in->conv_fmt, &cf) ||
       !vslot_encode(mov_idxaddr_ranges, ARRAY_SIZE(mov_idxaddr_ranges), in->idx_addr, &ia) ||
       !vslot_encode(mov_idxmod_ranges, ARRAY_SIZE(mov_idxmod_ranges), in->idx_mod, &im))
      return 0;

   uint32_t w[4] = { 0x0aU, 0, 0, 0 };
   vbits_put(w, mov_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, mov_sf_bits, 3, (uint32_t)in->sf & 0x7U);
   vbits_put(w, mov_fset_bits, 3, in->fence_set);
   vbits_put(w, mov_fwait_bits, 2, in->fence_wait);
   vbits_put(w, mov_elemsz_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->elem_size));
   vbits_put(w, mov_mode_bits, 2, in->mov_mode);
   vbit_set(w, 2, 7, in->cs_mem_en ? 1U : 0U);
   vbit_set(w, 3, 0, in->pck_dir ? 1U : 0U);
   vbits_put(w, mov_tstop_bits, 4, in->tst_op);

   vbits_put(w, mov_src_bits, 12, s);
   vbits_put(w, mov_dst_bits, 11, d);
   vbits_put(w, mov_bstlen_bits, 15, bl);
   vbits_put(w, mov_convfmt_bits, 11, cf);
   vbits_put(w, mov_idxaddr_bits, 10, ia);
   vbits_put(w, mov_idxmod_bits, 10, im);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_MOV, w, 1, out);
}

bool pco_volcanic_decode_mov(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_mov *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_MOV)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = cc_decode_swapped(vbits_get(w, mov_cc_bits, 2));
   out->sf = (uint8_t)vbits_get(w, mov_sf_bits, 3);
   out->fence_set = vbits_get(w, mov_fset_bits, 3);
   out->fence_wait = vbits_get(w, mov_fwait_bits, 2);
   out->elem_size = (uint8_t)cc_decode_swapped(vbits_get(w, mov_elemsz_bits, 2));
   out->mov_mode = (enum pco_volcanic_mov_mode)vbits_get(w, mov_mode_bits, 2);
   out->cs_mem_en = vbit_get(w, 2, 7) != 0;
   out->pck_dir = vbit_get(w, 3, 0) != 0;
   out->tst_op = vbits_get(w, mov_tstop_bits, 4);

   if (!vslot_decode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges),
                     vbits_get(w, mov_src_bits, 12), &out->src) ||
       !vslot_decode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges),
                     vbits_get(w, mov_dst_bits, 11), &out->dst) ||
       !vslot_decode(mov_bstlen_ranges, ARRAY_SIZE(mov_bstlen_ranges),
                     vbits_get(w, mov_bstlen_bits, 15), &out->bst_len) ||
       !vslot_decode(mov_convfmt_ranges, ARRAY_SIZE(mov_convfmt_ranges),
                     vbits_get(w, mov_convfmt_bits, 11), &out->conv_fmt) ||
       !vslot_decode(mov_idxaddr_ranges, ARRAY_SIZE(mov_idxaddr_ranges),
                     vbits_get(w, mov_idxaddr_bits, 10), &out->idx_addr) ||
       !vslot_decode(mov_idxmod_ranges, ARRAY_SIZE(mov_idxmod_ranges),
                     vbits_get(w, mov_idxmod_bits, 10), &out->idx_mod))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 8. ISA_DMA (0x0e) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW]
 * ========================================================================= */

#define DMA_FENCE_SET_SHIFT 11U

static const struct vslot_range dma_data_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_NONE, 0x780,    0 },
};

static const struct vslot_range dma_idx_ranges[] = {
   { PCO_VOLCANIC_BANK_SLOT, 0x00, 15 },
   { PCO_VOLCANIC_BANK_NONE, 0x10,  0 },
};

static const struct vslot_range dma_addrbase_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,         0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP,       0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,         0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT,       0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE,       0x3a0,   0 },
   { PCO_VOLCANIC_BANK_DMA_GLOBAL, 0x3c0,   0 },
};

static const struct vslot_range dma_addroff_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
   { PCO_VOLCANIC_BANK_NONE, 0x180,   0 },
};

static const struct vslot_range dma_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_CS,   0x000, 1023 },
   { PCO_VOLCANIC_BANK_SH,   0x400,  511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x600,  255 },
   { PCO_VOLCANIC_BANK_VI,   0x700,  127 },
   { PCO_VOLCANIC_BANK_POUT, 0x780,    0 },
   { PCO_VOLCANIC_BANK_NONE, 0x7c0,    0 },
};

static const struct vslot_range dma_stride_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x000, 2047 },
   { PCO_VOLCANIC_BANK_SH,   0x800,  511 },
   { PCO_VOLCANIC_BANK_VI,   0xa00,  127 },
   { PCO_VOLCANIC_BANK_NONE, 0xb00,    0 },
   { PCO_VOLCANIC_BANK_TEMP, 0xc00,  255 },
   { PCO_VOLCANIC_BANK_SLOT, 0xe00,   15 },
};

static const struct vslot_range dma_aux_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_SLOT, 0x200,  15 },
   { PCO_VOLCANIC_BANK_NONE, 0x300,   0 },
};

unsigned pco_volcanic_encode_dma(const struct pco_volcanic_dma *in,
                                 uint32_t out[4])
{
   if (in->op > PCO_VOLCANIC_DMA_IDF || in->atomop > PCO_VOLCANIC_ATOM_XOR ||
       in->sf > 5 || in->persist > 3 || in->fence_wait > 3 || in->fence_set > 7)
      return 0;

   /* Hardware rule: 64-bit BDA base pair in SH must be even-aligned. */
   if (in->addr_base.bank == PCO_VOLCANIC_BANK_SH && (in->addr_base.index & 1U))
      return 0;

   uint32_t data, idx, base, aoff, dst, stride, burst, ecnt, aux;
   if (!vslot_encode(dma_data_ranges, ARRAY_SIZE(dma_data_ranges), in->data, &data) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->index, &idx) ||
       !vslot_encode(dma_addrbase_ranges, ARRAY_SIZE(dma_addrbase_ranges), in->addr_base, &base) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->addr_off, &aoff) ||
       !vslot_encode(dma_dst_ranges, ARRAY_SIZE(dma_dst_ranges), in->dst, &dst) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->stride_src, &stride) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->burst_bytes, &burst) ||
       !vslot_encode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), in->elem_count, &ecnt) ||
       !vslot_encode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), in->aux_state, &aux))
      return 0;

   uint32_t w[4] = { 0x0eU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->cc & 0x3U) << 6;
   w[0] |= ((uint32_t)in->sf & 0x7U) << 8;
   w[0] |= ((uint32_t)in->fence_set & 0x7U) << DMA_FENCE_SET_SHIFT;
   w[0] |= ((uint32_t)in->fence_wait & 0x3U) << 14;
   w[0] |= ((uint32_t)in->op & 0xfU) << 16;
   vbit_set(w, 0, 20, in->op_flag ? 1U : 0U);
   w[0] |= ((uint32_t)in->atomop & 0xfU) << 21;

   /* data: b0..b5 -> w0[30:25], b6..b10 -> w1[4:0] */
   w[0] |= (data & 0x3fU) << 25;
   w[1] |= (data >> 6) & 0x1fU;

   /* index: w1[9:5] */
   w[1] |= (idx & 0x1fU) << 5;
   /* addr_base: w1[19:10] */
   w[1] |= (base & 0x3ffU) << 10;
   /* addr_off (9b): w1[28:20] */
   w[1] |= (aoff & 0x1ffU) << 20;
   /* dst (11b): b0..b1 -> w1[30:29], b2..b10 -> w2[8:0] */
   w[1] |= (dst & 0x3U) << 29;
   w[2] |= (dst >> 2) & 0x1ffU;

   /* elem_count (12b): w2[20:9] */
   w[2] |= (ecnt & 0xfffU) << 9;
   /* burst_bytes (12b): b0..b9 -> w2[30:21], b10..b11 -> w3[1:0] */
   w[2] |= (burst & 0x3ffU) << 21;
   w[3] |= (burst >> 10) & 0x3U;

   /* stride_src (12b): w3[13:2] */
   w[3] |= (stride & 0xfffU) << 2;
   vbit_set(w, 3, 14, in->flag64 ? 1U : 0U);
   vbit_set(w, 3, 15, in->flag65 ? 1U : 0U);
   /* aux_state (10b): w3[25:16] */
   w[3] |= (aux & 0x3ffU) << 16;
   vbit_set(w, 3, 26, in->cache_bypass ? 1U : 0U);
   vbit_set(w, 3, 27, in->cache_coherent ? 1U : 0U);
   w[3] |= ((uint32_t)in->persist & 0x3U) << 28;
   vbit_set(w, 3, 30, in->flag70 ? 1U : 0U);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_DMA, w, 1, out);
}

bool pco_volcanic_decode_dma(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_dma *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_DMA)
      return false;

   uint32_t op = (w[0] >> 16) & 0xfU;
   uint32_t atomop = (w[0] >> 21) & 0xfU;
   if (op > 10 || atomop > 10)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_dma_op)op;
   out->atomop = (enum pco_volcanic_dma_atomop)atomop;
   out->cc = (enum pco_volcanic_cc)((w[0] >> 6) & 0x3U);
   out->sf = (w[0] >> 8) & 0x7U;
   out->fence_set = (w[0] >> DMA_FENCE_SET_SHIFT) & 0x7U;
   out->fence_wait = (w[0] >> 14) & 0x3U;
   out->op_flag = vbit_get(w, 0, 20) != 0;
   out->flag64 = vbit_get(w, 3, 14) != 0;
   out->flag65 = vbit_get(w, 3, 15) != 0;
   out->cache_bypass = vbit_get(w, 3, 26) != 0;
   out->cache_coherent = vbit_get(w, 3, 27) != 0;
   out->persist = (w[3] >> 28) & 0x3U;
   out->flag70 = vbit_get(w, 3, 30) != 0;

   uint32_t data = ((w[0] >> 25) & 0x3fU) | ((w[1] & 0x1fU) << 6);
   uint32_t idx = (w[1] >> 5) & 0x1fU;
   uint32_t base = (w[1] >> 10) & 0x3ffU;
   uint32_t aoff = (w[1] >> 20) & 0x1ffU;
   uint32_t dst = ((w[1] >> 29) & 0x3U) | ((w[2] & 0x1ffU) << 2);
   uint32_t ecnt = (w[2] >> 9) & 0xfffU;
   uint32_t burst = ((w[2] >> 21) & 0x3ffU) | ((w[3] & 0x3U) << 10);
   uint32_t stride = (w[3] >> 2) & 0xfffU;
   uint32_t aux = (w[3] >> 16) & 0x3ffU;

   if (!vslot_decode(dma_data_ranges, ARRAY_SIZE(dma_data_ranges), data, &out->data) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), idx, &out->index) ||
       !vslot_decode(dma_addrbase_ranges, ARRAY_SIZE(dma_addrbase_ranges), base, &out->addr_base) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), aoff, &out->addr_off) ||
       !vslot_decode(dma_dst_ranges, ARRAY_SIZE(dma_dst_ranges), dst, &out->dst) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), stride, &out->stride_src) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), burst, &out->burst_bytes) ||
       !vslot_decode(dma_stride_ranges, ARRAY_SIZE(dma_stride_ranges), ecnt, &out->elem_count) ||
       !vslot_decode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), aux, &out->aux_state))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 9. ISA_EMI (0x3a) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW:hw_csb_render_compute]
 * ========================================================================= */

static const struct vslot_range emi_src0_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_IMM,  0x200, 255 },
   { PCO_VOLCANIC_BANK_SLOT, 0x300,  15 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400, 255 },
   { PCO_VOLCANIC_BANK_NONE, 0x500,   0 },
   { PCO_VOLCANIC_BANK_VI,   0x600, 127 },
};

static const struct vslot_range emi_src1_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_TEMP, 0x200, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x300, 127 },
   { PCO_VOLCANIC_BANK_SLOT, 0x380,  15 },
   { PCO_VOLCANIC_BANK_NONE, 0x3c0,   0 },
};

static const struct vbit_pos emi_src0_bits[11] = {
   {0,7}, {0,8}, {0,9}, {0,19}, {0,28}, {1,7}, {1,9}, {1,11}, {1,0}, {1,1}, {1,2},
};
static const struct vbit_pos emi_src1_bits[10] = {
   {0,12}, {0,13}, {0,15}, {0,26}, {0,29}, {1,4}, {0,30}, {0,27}, {0,14}, {0,18},
};
static const struct vbit_pos emi_dst_bits[9] = {
   {1,15}, {1,16}, {1,14}, {1,17}, {1,18}, {1,19}, {1,20}, {1,12}, {1,13},
};
static const struct vbit_pos emi_op_bits[5] = { {0,22}, {0,24}, {0,25}, {1,3}, {1,5} };
static const struct vbit_pos emi_cc_bits[2] = { {1,6}, {1,10} };
static const struct vbit_pos emi_sf_bits[2] = { {0,10}, {1,21} };
static const struct vbit_pos emi_fset_bits[3] = { {0,21}, {0,20}, {0,23} };
static const struct vbit_pos emi_fwait_bits[2] = { {0,16}, {0,17} };

static const uint8_t emi_op_to_raw[21] = {
   0x00, 0x10, 0x02, 0x12, 0x08, 0x18, 0x0a, 0x1a, 0x01, 0x11, 0x03, 0x13,
   0x09, 0x19, 0x0b, 0x1b, 0x04, 0x14, 0x06, 0x16, 0x0c,
};

unsigned pco_volcanic_encode_emi(const struct pco_volcanic_emi *in,
                                 uint32_t out[4])
{
   if ((unsigned)in->op >= ARRAY_SIZE(emi_op_to_raw))
      return 0;
   /* Volcanic final UVSW emit_endtask MUST use cc == EXEC_MASK (1), respecting
    * inactive lanes and enabling 1-dword elision against default W1 = 0x304a.
    */
   if (in->op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK &&
       in->cc != PCO_VOLCANIC_CC_EXEC_MASK)
      return 0;

   uint32_t s0, s1, d;
   if (!vslot_encode(emi_src0_ranges, ARRAY_SIZE(emi_src0_ranges), in->src0, &s0) ||
       !vslot_encode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), in->src1, &s1) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->dst, &d))
      return 0;

   uint32_t w[4] = { 0x3aU, 0, 0, 0 };
   vbits_put(w, emi_cc_bits, 2, in->cc & 3U);
   vbits_put(w, emi_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, emi_fset_bits, 3, in->fence_set);
   vbits_put(w, emi_fwait_bits, 2, in->fence_wait);
   vbits_put(w, emi_op_bits, 5, emi_op_to_raw[in->op]);
   if ((unsigned)in->op < (unsigned)PCO_VOLCANIC_EMI_ISP_READ_DEPTH)
      w[1] |= ((uint32_t)in->isp_flag & 0x1U) << 8;
   w[1] |= ((uint32_t)in->stream_id & 0x3U) << 22;

   vbits_put(w, emi_src0_bits, 11, s0);
   vbits_put(w, emi_src1_bits, 10, s1);
   vbits_put(w, emi_dst_bits, 9, d);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_EMI, w, 1, out);
}

bool pco_volcanic_decode_emi(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_emi *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_EMI)
      return false;

   uint32_t raw_op = vbits_get(w, emi_op_bits, 5);
   int op = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(emi_op_to_raw); ++i) {
      if (emi_op_to_raw[i] == raw_op) {
         op = (int)i;
         break;
      }
   }
   if (op < 0)
      return false;

   memset(out, 0, sizeof(*out));
   out->op = (enum pco_volcanic_emi_op)op;
   out->cc = (enum pco_volcanic_cc)vbits_get(w, emi_cc_bits, 2);
   out->sf = sf_decode_std(vbits_get(w, emi_sf_bits, 2));
   out->fence_set = vbits_get(w, emi_fset_bits, 3);
   out->fence_wait = vbits_get(w, emi_fwait_bits, 2);
   out->isp_flag =
      (op < (int)PCO_VOLCANIC_EMI_ISP_READ_DEPTH) ? ((w[1] >> 8) & 0x1U) : 0U;
   out->stream_id = (w[1] >> 22) & 0x3U;

   if (!vslot_decode(emi_src0_ranges, ARRAY_SIZE(emi_src0_ranges),
                     vbits_get(w, emi_src0_bits, 11), &out->src0) ||
       !vslot_decode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges),
                     vbits_get(w, emi_src1_bits, 10), &out->src1) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges),
                     vbits_get(w, emi_dst_bits, 9), &out->dst))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 10. ISA_ITR (0x0c) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW:hw_csb_render_compute]
 * ========================================================================= */

static const struct vslot_range itr_cf_ranges[] = {
   { PCO_VOLCANIC_BANK_CF,   0x00, 131 },
   { PCO_VOLCANIC_BANK_NONE, 0xc0,   0 },
};

static const struct vslot_range itr_sh_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_NONE, 0x200,   0 },
};

static const struct vbit_pos itr_cc_bits[2] = { {0,27}, {0,29} };
static const struct vbit_pos itr_sf_bits[2] = { {0,12}, {0,15} };
static const struct vbit_pos itr_fset_bits[3] = { {0,9}, {0,30}, {1,3} };
static const struct vbit_pos itr_fwait_bits[2] = { {0,19}, {0,28} };
static const struct vbit_pos itr_persp_bits[2] = { {0,8}, {0,16} };
static const struct vbit_pos itr_mode_bits[2] = { {1,1}, {1,8} };
static const struct vbit_pos itr_cnt_bits[4] = { {0,6}, {0,10}, {0,11}, {0,23} };
static const struct vbit_pos itr_csrc_bits[8] = {
   {0,20}, {0,18}, {0,21}, {0,24}, {0,26}, {1,2}, {1,6}, {2,18},
};
static const struct vbit_pos itr_cidx_bits[5] = { {2,14}, {2,15}, {2,16}, {2,17}, {1,7} };
static const struct vbit_pos itr_wcf_bits[8] = {
   {1,10}, {1,11}, {1,12}, {1,30}, {2,0}, {2,1}, {2,2}, {2,3},
};
static const struct vbit_pos itr_widx_bits[5] = { {1,25}, {1,26}, {1,27}, {1,28}, {1,29} };
static const struct vbit_pos itr_dst_bits[9] = {
   {0,14}, {0,13}, {0,17}, {0,25}, {1,0}, {1,5}, {1,9}, {1,13}, {1,14},
};

static inline uint32_t itr_cnt_swap(uint32_t v)
{
   /* bit0 <-> bit1 swap: 0,2,1,3,4,6,5,7,... */
   return (v & ~3U) | ((v & 1U) << 1) | ((v >> 1) & 1U);
}

unsigned pco_volcanic_encode_itr(const struct pco_volcanic_itr *in,
                                 uint32_t out[4])
{
   if (in->count == 0 || in->count > 16 || in->itr_mode > 2)
      return 0;

   uint32_t cs, ci, wc, wi, d, sm, fsc;
   if (!vslot_encode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges), in->coeff_src, &cs) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->coeff_idx, &ci) ||
       !vslot_encode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges), in->w_coeff, &wc) ||
       !vslot_encode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges), in->w_idx, &wi) ||
       !vslot_encode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges), in->dst, &d) ||
       !vslot_encode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges), in->sample_mask, &sm) ||
       !vslot_encode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges), in->fsc, &fsc))
      return 0;

   uint32_t w[4] = { 0x0cU, 0, 0, 0 };
   vbits_put(w, itr_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, itr_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, itr_fset_bits, 3, in->fence_set);
   vbits_put(w, itr_fwait_bits, 2, in->fence_wait);
   vbits_put(w, itr_persp_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->persp_mode));
   vbit_set(w, 0, 7, in->sat ? 1U : 0U);
   vbits_put(w, itr_mode_bits, 2, cc_encode_swapped((enum pco_volcanic_cc)in->itr_mode));
   vbit_set(w, 1, 4, in->flag4c ? 1U : 0U);

   uint32_t cnt_val = (in->count == 16) ? 0U : in->count;
   vbits_put(w, itr_cnt_bits, 4, itr_cnt_swap(cnt_val));

   vbits_put(w, itr_csrc_bits, 8, cs);
   vbits_put(w, itr_cidx_bits, 5, ci);
   vbits_put(w, itr_wcf_bits, 8, wc);
   vbits_put(w, itr_widx_bits, 5, wi);
   vbits_put(w, itr_dst_bits, 9, d);
   w[2] |= (sm & 0x3ffU) << 4;
   w[1] |= (fsc & 0x3ffU) << 15;

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_ITR, w, 1, out);
}

bool pco_volcanic_decode_itr(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_itr *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_ITR)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = cc_decode_swapped(vbits_get(w, itr_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, itr_sf_bits, 2));
   out->fence_set = vbits_get(w, itr_fset_bits, 3);
   out->fence_wait = vbits_get(w, itr_fwait_bits, 2);
   out->persp_mode = (uint8_t)cc_decode_swapped(vbits_get(w, itr_persp_bits, 2));
   out->sat = vbit_get(w, 0, 7) != 0;
   out->itr_mode = (uint8_t)cc_decode_swapped(vbits_get(w, itr_mode_bits, 2));
   out->flag4c = vbit_get(w, 1, 4) != 0;

   uint32_t cnt_val = itr_cnt_swap(vbits_get(w, itr_cnt_bits, 4));
   out->count = (cnt_val == 0) ? 16U : (uint8_t)cnt_val;

   if (!vslot_decode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges),
                     vbits_get(w, itr_csrc_bits, 8), &out->coeff_src) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges),
                     vbits_get(w, itr_cidx_bits, 5), &out->coeff_idx) ||
       !vslot_decode(itr_cf_ranges, ARRAY_SIZE(itr_cf_ranges),
                     vbits_get(w, itr_wcf_bits, 8), &out->w_coeff) ||
       !vslot_decode(dma_idx_ranges, ARRAY_SIZE(dma_idx_ranges),
                     vbits_get(w, itr_widx_bits, 5), &out->w_idx) ||
       !vslot_decode(dma_addroff_ranges, ARRAY_SIZE(dma_addroff_ranges),
                     vbits_get(w, itr_dst_bits, 9), &out->dst) ||
       !vslot_decode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges),
                     (w[2] >> 4) & 0x3ffU, &out->sample_mask) ||
       !vslot_decode(itr_sh_ranges, ARRAY_SIZE(itr_sh_ranges),
                     (w[1] >> 15) & 0x3ffU, &out->fsc))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * 10b. ISA_SMP (0x3e, 2..3 dwords) — [V-PROBE:smp_texelfetch_const_lod] + [V-HW:hw_smp_int_lod]
 * ========================================================================= */

static const struct vslot_range smp_base_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 }, /* 0x000..0x1ff (hi=0) */
   { PCO_VOLCANIC_BANK_TEMP, 0x200, 255 }, /* 0x200..0x2ff (hi=1) */
   { PCO_VOLCANIC_BANK_VI,   0x300, 127 }, /* 0x300..0x37f (hi=1) */
   { PCO_VOLCANIC_BANK_SLOT, 0x380,  15 }, /* 0x380..0x38f (hi=1) */
   { PCO_VOLCANIC_BANK_NONE, 0x3c0,   0 }, /* 0x3c0 (hi=1) */
};

static const struct vslot_range smp_temp_vi_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x00, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x00, 127 },
   { PCO_VOLCANIC_BANK_NONE, 0x00,   0 },
};

static const struct vslot_range smp_lod_ranges[] = {
   { PCO_VOLCANIC_BANK_SH,   0x000, 511 },
   { PCO_VOLCANIC_BANK_SLOT, 0x200,  15 },
   { PCO_VOLCANIC_BANK_NONE, 0x300,   0 },
};

static const struct vbit_pos smp_cc_bits[2]    = { {1,28}, {2,8} };
static const struct vbit_pos smp_sf_bits[1]    = { {0,28} };
static const struct vbit_pos smp_fset_bits[3]  = { {1,5}, {1,15}, {1,21} };
static const struct vbit_pos smp_fwait_bits[2] = { {0,12}, {0,21} };
static const struct vbit_pos smp_dmn_bits[2]   = { {1,22}, {1,23} };
static const struct vbit_pos smp_lodm_bits[2]  = { {1,25}, {0,23} };
static const struct vbit_pos smp_chan_bits[2]  = { {0,13}, {0,29} };
static const struct vbit_pos smp_img_bits[10]  = {
   {0,20}, {0,11}, {0,7}, {0,9}, {0,27}, {1,7}, {1,18}, {2,0}, {2,5}, {2,17} };
static const struct vbit_pos smp_smp_bits[10]  = {
   {0,19}, {0,14}, {0,8}, {0,10}, {0,30}, {1,9}, {1,19}, {2,2}, {2,6}, {2,21} };
static const struct vbit_pos smp_coord_bits[8] = {
   {1,2}, {0,16}, {0,18}, {1,1}, {1,16}, {1,29}, {2,11}, {2,29} };
static const struct vbit_pos smp_dst_bits[8]   = {
   {1,0}, {0,22}, {0,26}, {1,4}, {1,17}, {1,26}, {2,10}, {2,22} };
/* W0[25:24] selects the SMP LOD bank: 00=SH[0..255], 01=SLOT[0..15],
 * 10=SH[256..511], 11=NONE. Low bit (range bit 8) lives at W0[25], high bit
 * (range bit 9) at W0[24].
 */
static const struct vbit_pos smp_lod_bits[10]  = {
   {1,10}, {1,8}, {1,11}, {1,6}, {1,12}, {1,13}, {1,20}, {2,3}, {0,25}, {0,24} };
static const struct vbit_pos smp_imgoff_bits[4] = { {2,4}, {2,23}, {2,26}, {2,30} };
static const struct vbit_pos smp_smpoff_bits[3] = { {2,16}, {2,24}, {2,27} };

unsigned pco_volcanic_encode_smp(const struct pco_volcanic_smp *in,
                                 uint32_t out[4])
{
   /* Volcanic ISA_SMP supports 1D/2D/3D (dmn 0..2) and BIAS/REPLACE/GRAD/NORMAL (lodm 0..3). */
   assert(in->dmn <= 3U && in->lodm <= 3U);

   uint32_t im, sm, co, ds, lo;
   if (!vslot_encode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges), in->img_base, &im) ||
       !vslot_encode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges), in->smp_base, &sm) ||
       !vslot_encode(smp_temp_vi_ranges, ARRAY_SIZE(smp_temp_vi_ranges), in->coord, &co) ||
       !vslot_encode(smp_temp_vi_ranges, ARRAY_SIZE(smp_temp_vi_ranges), in->dst, &ds) ||
       !vslot_encode(smp_lod_ranges, ARRAY_SIZE(smp_lod_ranges), in->lod, &lo))
      return 0;

   uint32_t w[4] = { 0x3eU, 0, 0, 0 };
   vbits_put(w, smp_cc_bits, 2, cc_encode_swapped(in->cc));
   vbits_put(w, smp_sf_bits, 1, sf_encode_std(in->sf));
   vbits_put(w, smp_fset_bits, 3, in->fence_set);
   vbits_put(w, smp_fwait_bits, 2, in->fence_wait);
   vbits_put(w, smp_dmn_bits, 2, in->dmn);
   vbits_put(w, smp_lodm_bits, 2, in->lodm);
   vbits_put(w, smp_chan_bits, 2, in->chan);
   w[2] |= ((uint32_t)(in->sb_mode & 7U)) << 18;
   vbit_set(w, 1, 30, in->fcnorm ? 1U : 0U);
   vbit_set(w, 1, 27, in->int_coords ? 1U : 0U);
   vbit_set(w, 2, 25, in->nncoords ? 1U : 0U);
   vbit_set(w, 2, 14, in->proj ? 1U : 0U);
   vbit_set(w, 2, 12, in->pplod ? 1U : 0U);
   vbit_set(w, 2, 15, in->soo ? 1U : 0U);
   vbit_set(w, 2, 28, in->sno ? 1U : 0U);
   vbit_set(w, 2, 1, in->array ? 1U : 0U);
   vbit_set(w, 2, 7, in->dref ? 1U : 0U);
   vbit_set(w, 1, 24, in->cache_bypass ? 1U : 0U);
   vbits_put(w, smp_img_bits, 10, im);
   vbits_put(w, smp_smp_bits, 10, sm);
   vbits_put(w, smp_dst_bits, 8, ds);
   vbits_put(w, smp_coord_bits, 8, co);
   vbits_put(w, smp_lod_bits, 10, lo);
   vbit_set(w, 2, 9, (in->coord.bank == PCO_VOLCANIC_BANK_VI) ? 1U : 0U);
   vbit_set(w, 2, 13, (in->dst.bank == PCO_VOLCANIC_BANK_VI) ? 1U : 0U);
   for (unsigned i = 0; i < 4U; i++)
      vbit_set(w, smp_imgoff_bits[i].word, smp_imgoff_bits[i].bit, in->img_off[i]);
   for (unsigned i = 0; i < 3U; i++)
      vbit_set(w, smp_smpoff_bits[i].word, smp_smpoff_bits[i].bit, in->smp_off[i]);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_SMP, w, 2U, out);
}

bool pco_volcanic_decode_smp(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_smp *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_SMP)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = cc_decode_swapped(vbits_get(w, smp_cc_bits, 2));
   out->sf = sf_decode_std(vbits_get(w, smp_sf_bits, 1));
   out->fence_set = vbits_get(w, smp_fset_bits, 3);
   out->fence_wait = vbits_get(w, smp_fwait_bits, 2);
   out->dmn = (uint8_t)vbits_get(w, smp_dmn_bits, 2);
   out->lodm = (uint8_t)vbits_get(w, smp_lodm_bits, 2);
   out->chan = (uint8_t)vbits_get(w, smp_chan_bits, 2);
   out->sb_mode = (uint8_t)((w[2] >> 18) & 7U);
   out->fcnorm = vbit_get(w, 1, 30) != 0;
   out->int_coords = vbit_get(w, 1, 27) != 0;
   out->wrt = vbit_get(w, 1, 3) != 0;
   out->nncoords = vbit_get(w, 2, 25) != 0;
   out->proj = vbit_get(w, 2, 14) != 0;
   out->pplod = vbit_get(w, 2, 12) != 0;
   out->soo = vbit_get(w, 2, 15) != 0;
   out->sno = vbit_get(w, 2, 28) != 0;
   out->array = vbit_get(w, 2, 1) != 0;
   out->dref = vbit_get(w, 2, 7) != 0;
   out->cache_bypass = vbit_get(w, 1, 24) != 0;
   out->lod_mode = (uint8_t)((w[0] >> 24) & 3U);
   out->lod_high = vbit_get(w, 0, 25) != 0;

   uint32_t im, sm, co, ds, lo;
   im = vbits_get(w, smp_img_bits, 10);
   sm = vbits_get(w, smp_smp_bits, 10);
   co = vbits_get(w, smp_coord_bits, 8);
   ds = vbits_get(w, smp_dst_bits, 8);
   lo = vbits_get(w, smp_lod_bits, 10);

   if (!vslot_decode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges), im, &out->img_base) ||
       !vslot_decode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges), sm, &out->smp_base))
      return false;

   /* Coord/dst bank bits are recorded separately from the slot index. */
   out->coord = (vbit_get(w, 2, 9)) ? pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)co)
                                     : pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)co);
   out->dst = (vbit_get(w, 2, 13)) ? pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)ds)
                                   : pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)ds);
   if (!vslot_decode(smp_lod_ranges, ARRAY_SIZE(smp_lod_ranges), lo, &out->lod))
      return false;

   for (unsigned i = 0; i < 4U; i++)
      out->img_off[i] = (uint8_t)vbit_get(w, smp_imgoff_bits[i].word, smp_imgoff_bits[i].bit);
   for (unsigned i = 0; i < 3U; i++)
      out->smp_off[i] = (uint8_t)vbit_get(w, smp_smpoff_bits[i].word, smp_smpoff_bits[i].bit);

   if (len_out)
      *len_out = len;
   return true;
}

/* =========================================================================
 * 10c. ISA_TAP (0x3c) — [V-PROBE] VK_KHR_pipeline_binary + [V-HW]
 * ========================================================================= */
static const struct vslot_range tap_imgoff_ranges[] = {
   { PCO_VOLCANIC_BANK_IMM,  0x000, 1023 },
   { PCO_VOLCANIC_BANK_TEMP, 0x400,  255 },
   { PCO_VOLCANIC_BANK_NONE, 0x500,    0 },
   { PCO_VOLCANIC_BANK_VI,   0x600,  127 },
};

static const struct vslot_range tap_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
};

static const struct vslot_range tap_coord_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
   { PCO_VOLCANIC_BANK_NONE, 0x180,   0 },
};

static const struct vbit_pos tap_cc_bits[2]     = { {1,18}, {1,19} };
static const struct vbit_pos tap_sf_bits[2]     = { {0,13}, {1,22} };
static const struct vbit_pos tap_fset_bits[3]   = { {0,11}, {0,9}, {0,20} };
static const struct vbit_pos tap_fwait_bits[2]  = { {0,10}, {0,12} };
static const struct vbit_pos tap_dst_bits[9]    = {
   {0,26}, {0,28}, {0,23}, {0,25}, {1,4}, {1,14}, {1,8}, {1,20}, {0,14} };
static const struct vbit_pos tap_img_bits[10]   = {
   {0,8}, {0,7}, {0,18}, {0,24}, {1,1}, {1,10}, {1,16}, {1,9}, {1,23}, {1,17} };
static const struct vbit_pos tap_imgoff_bits[11] = {
   {1,24}, {0,30}, {1,6}, {1,11}, {1,12}, {1,15}, {1,25}, {1,26}, {1,27}, {1,28}, {1,29} };
static const struct vbit_pos tap_coord_bits[9]  = {
   {0,22}, {0,21}, {0,19}, {0,15}, {0,27}, {1,0}, {1,3}, {1,13}, {0,29} };

unsigned pco_volcanic_encode_tap(const struct pco_volcanic_tap *in,
                                 uint32_t out[4])
{
   if (in->sf > PCO_VOLCANIC_SF_NONE || in->fence_wait > 3U || in->fence_set > 7U)
      return 0U;

   uint32_t ds, im, io, co;
   if (!vslot_encode(tap_dst_ranges, ARRAY_SIZE(tap_dst_ranges), in->dst, &ds) ||
       !vslot_encode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges), in->img_base, &im) ||
       !vslot_encode(tap_imgoff_ranges, ARRAY_SIZE(tap_imgoff_ranges), in->img_off, &io) ||
       !vslot_encode(tap_coord_ranges, ARRAY_SIZE(tap_coord_ranges), in->coord, &co))
      return 0U;

   uint32_t w[4] = { 0x3cU, 0U, 0U, 0U };
   vbits_put(w, tap_cc_bits, 2, (uint32_t)in->cc & 3U);
   vbits_put(w, tap_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, tap_fset_bits, 3, in->fence_set);
   vbits_put(w, tap_fwait_bits, 2, in->fence_wait);
   vbit_set(w, 1, 5, in->oob_pred_en ? 1U : 0U);
   vbit_set(w, 0, 17, in->dim_flags & 1U);
   vbit_set(w, 1, 2, (in->dim_flags >> 1) & 1U);
   vbit_set(w, 1, 21, (in->dim_flags >> 2) & 1U);
   vbits_put(w, tap_dst_bits, 9, ds);
   vbits_put(w, tap_img_bits, 10, im);
   vbits_put(w, tap_imgoff_bits, 11, io);
   vbits_put(w, tap_coord_bits, 9, co);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_TAP, w, 1U, out);
}

bool pco_volcanic_decode_tap(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_tap *out,
                             unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_TAP)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)vbits_get(w, tap_cc_bits, 2);
   out->sf = sf_decode_std(vbits_get(w, tap_sf_bits, 2));
   out->fence_set = vbits_get(w, tap_fset_bits, 3);
   out->fence_wait = vbits_get(w, tap_fwait_bits, 2);
   out->oob_pred_en = vbit_get(w, 1, 5) != 0U;
   out->dim_flags = (uint8_t)(vbit_get(w, 0, 17) |
                              (vbit_get(w, 1, 2) << 1) |
                              (vbit_get(w, 1, 21) << 2));

   if (!vslot_decode(tap_dst_ranges, ARRAY_SIZE(tap_dst_ranges),
                     vbits_get(w, tap_dst_bits, 9), &out->dst) ||
       !vslot_decode(smp_base_ranges, ARRAY_SIZE(smp_base_ranges),
                     vbits_get(w, tap_img_bits, 10), &out->img_base) ||
       !vslot_decode(tap_imgoff_ranges, ARRAY_SIZE(tap_imgoff_ranges),
                     vbits_get(w, tap_imgoff_bits, 11), &out->img_off) ||
       !vslot_decode(tap_coord_ranges, ARRAY_SIZE(tap_coord_ranges),
                     vbits_get(w, tap_coord_bits, 9), &out->coord))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}

/* =========================================================================
 * 11. ISA_PSB_WR (0x2a) & ISA_PSB_RD (0x2c) — [V-PROBE] + [V-HW:hw_csb_render_compute]
 * ========================================================================= */

static const struct vbit_pos psbwr_src0_bits[10] = {
   {0,24}, {0,15}, {0,25}, {1,3}, {1,17}, {1,30}, {2,0}, {2,1}, {2,2}, {2,3},
};
static const struct vbit_pos psbwr_src1_bits[10] = {
   {2,4}, {2,5}, {1,22}, {2,6}, {2,7}, {2,8}, {2,9}, {2,10}, {1,4}, {1,5},
};
static const struct vbit_pos psbwr_pout_bits[5] = {
   {0,19}, {0,18}, {1,12}, {1,25}, {1,26},
};
static const struct vbit_pos psbwr_cc_bits[2] = { {0,8}, {1,23} };
static const struct vbit_pos psbwr_sf_bits[2] = { {0,7}, {1,28} };
static const struct vbit_pos psbwr_fset_bits[3] = { {0,12}, {0,11}, {0,22} };
static const struct vbit_pos psbwr_fwait_bits[2] = { {0,10}, {0,16} };
static const struct vbit_pos psbwr_mode_bits[2] = { {0,14}, {1,24} };
static const struct vbit_pos psbwr_fmt0_bits[2] = { {2,11}, {2,12} };
static const struct vbit_pos psbwr_fmt1_bits[2] = { {0,9}, {1,27} };
static const struct vbit_pos psbwr_wmask_bits[2] = { {0,17}, {1,16} };

bool pco_volcanic_psb_wr_is_valid(const struct pco_volcanic_psb_wr *in)
{
   if (!in || in->pout > 31 || in->wr_mode > 3 ||
       in->fmt_src0 > 2 || in->fmt_src1 > 2)
      return false;

   /* 64-bit POUT writes require an even pout register index. */
   if (in->is_64bit && (in->pout & 1U) != 0U)
      return false;

   /* Direct POUTWRITE (wr_mode=1) forbids SLOT, SC, and SH source banks on
    * Volcanic silicon; stage constants or uniforms through a temporary
    * register first.
    */
   if (in->wr_mode == 1U &&
       (in->src0.bank == PCO_VOLCANIC_BANK_SLOT ||
        in->src0.bank == PCO_VOLCANIC_BANK_SC ||
        in->src0.bank == PCO_VOLCANIC_BANK_SH ||
        in->src1.bank == PCO_VOLCANIC_BANK_SLOT ||
        in->src1.bank == PCO_VOLCANIC_BANK_SC ||
        in->src1.bank == PCO_VOLCANIC_BANK_SH))
      return false;

   return true;
}

unsigned pco_volcanic_encode_psb_wr(const struct pco_volcanic_psb_wr *in,
                                    uint32_t out[4])
{
   if (!pco_volcanic_psb_wr_is_valid(in))
      return 0;

   uint32_t s0, s1;
   if (!vslot_encode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), in->src0, &s0) ||
       !vslot_encode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges), in->src1, &s1))
      return 0;

   uint32_t w[4] = { 0x2aU, 0, 0, 0 };
   vbits_put(w, psbwr_cc_bits, 2, in->cc & 3U);
   vbits_put(w, psbwr_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, psbwr_fset_bits, 3, in->fence_set);
   vbits_put(w, psbwr_fwait_bits, 2, in->fence_wait);
   vbits_put(w, psbwr_mode_bits, 2, in->wr_mode & 3U);
   vbit_set(w, 0, 20, in->is_64bit ? 1U : 0U);
   vbit_set(w, 0, 13, in->end_flag ? 1U : 0U);
   vbit_set(w, 1, 29, in->emit_tile_done ? 1U : 0U);
   vbits_put(w, psbwr_fmt0_bits, 2, in->fmt_src0 & 3U);
   vbits_put(w, psbwr_fmt1_bits, 2, in->fmt_src1 & 3U);
   vbits_put(w, psbwr_wmask_bits, 2, in->write_mask & 3U);
   vbits_put(w, psbwr_src0_bits, 10, s0);
   vbits_put(w, psbwr_src1_bits, 10, s1);
   vbits_put(w, psbwr_pout_bits, 5, in->pout);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_PSB_WR, w, 1, out);
}

bool pco_volcanic_decode_psb_wr(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_wr *out,
                                unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_PSB_WR)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)vbits_get(w, psbwr_cc_bits, 2);
   out->sf = sf_decode_std(vbits_get(w, psbwr_sf_bits, 2));
   out->fence_set = vbits_get(w, psbwr_fset_bits, 3);
   out->fence_wait = vbits_get(w, psbwr_fwait_bits, 2);
   out->wr_mode = vbits_get(w, psbwr_mode_bits, 2);
   out->is_64bit = vbit_get(w, 0, 20) != 0;
   out->end_flag = vbit_get(w, 0, 13) != 0;
   out->emit_tile_done = vbit_get(w, 1, 29) != 0;
   out->fmt_src0 = vbits_get(w, psbwr_fmt0_bits, 2);
   out->fmt_src1 = vbits_get(w, psbwr_fmt1_bits, 2);
   out->write_mask = vbits_get(w, psbwr_wmask_bits, 2);
   out->pout = vbits_get(w, psbwr_pout_bits, 5);

   if (!vslot_decode(emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges),
                     vbits_get(w, psbwr_src0_bits, 10), &out->src0) ||
       !vslot_decode(dma_aux_ranges, ARRAY_SIZE(dma_aux_ranges),
                     vbits_get(w, psbwr_src1_bits, 10), &out->src1))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}

bool pco_volcanic_validate_binary(const uint32_t *words,
                                  unsigned num_dwords,
                                  unsigned *fail_dword_out)
{
   if (!words && num_dwords > 0U) {
      if (fail_dword_out)
         *fail_dword_out = 0U;
      return false;
   }

   for (unsigned pos = 0U, len = 0U; pos < num_dwords; pos += len) {
      enum pco_volcanic_family fam;
      uint32_t w[4];
      if (!pco_volcanic_unpack_words(words + pos, num_dwords - pos, &fam, w, &len) ||
          len == 0U || pos + len > num_dwords) {
         if (fail_dword_out)
            *fail_dword_out = pos;
         return false;
      }

      if (fam == PCO_VOLCANIC_FAM_PSB_WR) {
         struct pco_volcanic_psb_wr psb;
         unsigned dlen = 0U;
         if (!pco_volcanic_decode_psb_wr(words + pos, len, &psb, &dlen) ||
             dlen != len || !pco_volcanic_psb_wr_is_valid(&psb)) {
            if (fail_dword_out)
               *fail_dword_out = pos;
            return false;
         }
      } else if (fam == PCO_VOLCANIC_FAM_TAP) {
         struct pco_volcanic_tap tap;
         unsigned dlen = 0U;
         if (!pco_volcanic_decode_tap(words + pos, len, &tap, &dlen) ||
             dlen != len) {
            if (fail_dword_out)
               *fail_dword_out = pos;
            return false;
         }
      }
   }

   return true;
}

uint32_t pco_volcanic_build_bgnd_clear_mrt_usc(
   const struct pco_volcanic_bgnd_clear_rt *rts,
   unsigned rt_count,
   uint32_t *out,
   unsigned out_cap)
{
   if (!rts || rt_count == 0U || !out)
      return 0U;

   unsigned total_words = 0U;
   for (unsigned r = 0U; r < rt_count; ++r) {
      if (rts[r].word_count == 0U || rts[r].word_count > 4U)
         return 0U;
      total_words += rts[r].word_count;
   }

   if (total_words > 32U)
      return 0U;

   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   /* Deduplicate packed clear words into distinct temp registers r0..r(U-1)
    * so all POUTWRITEs can issue back-to-back without stalling D0 between words.
    */
   uint32_t uniq_val[32];
   uint8_t word_reg[32];
   unsigned uniq_count = 0U;
   unsigned word_idx = 0U;
   unsigned non_zero_idx = 0U;

   for (unsigned r = 0U; r < rt_count; ++r) {
      for (unsigned i = 0U; i < rts[r].word_count; ++i) {
         const uint32_t val = rts[r].packed_words[i];
         unsigned reg = uniq_count;
         for (unsigned u = 0U; u < uniq_count; ++u) {
            if (uniq_val[u] == val) {
               reg = u;
               break;
            }
         }
         if (reg == uniq_count) {
            if (uniq_count >= ARRAY_SIZE(uniq_val))
               return 0U;
            uniq_val[uniq_count++] = val;
            if (val != 0U) {
               const uint8_t slot = (uint8_t)(non_zero_idx++ & 3U);
               len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                  .op = PCO_VOLCANIC_CTRL_LIMM,
                  .bcc = 1U,
                  .dst = slot,
                  .imm = val,
                  .min_words = 2U,
               }, w);
               if (len != 2U || len > out_cap - n)
                  return 0U;
               memcpy(&out[n], w, len * sizeof(uint32_t));
               n += len;

               len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_0,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)reg),
                  .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, slot),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
               }, w);
               if (len == 0U || len > out_cap - n)
                  return 0U;
               memcpy(&out[n], w, len * sizeof(uint32_t));
               n += len;
            } else {
               /* Zero words come directly from sc0 without a CTRL.LIMM. */
               len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_0,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)reg),
                  .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
               }, w);
               if (len == 0U || len > out_cap - n)
                  return 0U;
               memcpy(&out[n], w, len * sizeof(uint32_t));
               n += len;
            }
         }
         if (word_idx >= ARRAY_SIZE(word_reg))
            return 0U;
         word_reg[word_idx++] = (uint8_t)reg;
      }
   }

   /* CTRL.OLCHK (0x800101dc) before pixel-output writes. */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_OLCHK,
      .imm = 1U,
   }, w);
   if (len != 1U || w[0] != 0x800101dcU || 1U > out_cap - n)
      return 0U;
   out[n++] = w[0];

   unsigned emitted = 0U;
   for (unsigned r = 0U; r < rt_count; ++r) {
      for (unsigned i = 0U; i < rts[r].word_count; ++i) {
         const bool is_last = (emitted + 1U == total_words);
         /* INT.ADD writes r_reg under Wait-Fence W0 (sf=0); wait for W0 on the
          * first PSB.WR so r0..r(U-1) are ready even for 1-word FS clears.
          * Remaining POUTWRITEs share the already-drained regs without stalling.
          */
         len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 1U,
            .fence_wait = (emitted == 0U) ? 1U : 0U,
            .wr_mode = 1U,
            .end_flag = is_last,
            .fmt_src0 = 2U,
            .fmt_src1 = 1U,
            .write_mask = 2U,
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, word_reg[emitted]),
            .src1 = pco_vreg_none(),
            .pout = rts[r].pout_offset + i,
         }, w);
         if (len == 0U || len > out_cap - n)
            return 0U;
         memcpy(&out[n], w, len * sizeof(uint32_t));
         n += len;

         if (!is_last) {
            /* Drain Desched-Fence D0 before the next PSB.WR sets D0 again. */
            if (2U > out_cap - n)
               return 0U;
            out[n++] = 0x0000029cU;
            out[n++] = 0x80040000U;
         }
         emitted++;
      }
   }

   /* CTRL.END (0x8000031c) */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_END,
   }, w);
   if (len != 1U || w[0] != 0x8000031cU || 1U > out_cap - n)
      return 0U;
   out[n++] = w[0];
   if (!pco_volcanic_validate_binary(out, n, NULL))
      return 0U;

   return n;
}

uint32_t pco_volcanic_build_bgnd_clear_usc(const uint32_t *packed_words,
                                           unsigned word_count,
                                           uint32_t out[static 32])
{
   if (!packed_words || word_count == 0U || word_count > 4U)
      return 0U;

   struct pco_volcanic_bgnd_clear_rt rt = {
      .word_count = word_count,
      .pout_offset = 0U,
   };
   memcpy(rt.packed_words, packed_words, word_count * sizeof(uint32_t));
   return pco_volcanic_build_bgnd_clear_mrt_usc(&rt, 1U, out, 32U);
}


static const struct vslot_range psbrd_dst_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000, 255 },
   { PCO_VOLCANIC_BANK_VI,   0x100, 127 },
};
static const struct vbit_pos psbrd_dst_bits[9] = {
   {0,12}, {0,8}, {0,13}, {0,17}, {0,23}, {0,24}, {0,25}, {0,26}, {0,27},
};
static const struct vbit_pos psbrd_pout_bits[5] = {
   {0,15}, {0,14}, {0,20}, {0,28}, {0,29},
};
static const struct vbit_pos psbrd_sf_bits[2] = { {0,7}, {0,30} };
static const struct vbit_pos psbrd_fset_bits[3] = { {0,11}, {0,9}, {0,18} };
static const struct vbit_pos psbrd_fwait_bits[2] = { {0,16}, {0,19} };

unsigned pco_volcanic_encode_psb_rd(const struct pco_volcanic_psb_rd *in,
                                    uint32_t out[4])
{
   if (in->pout > 31)
      return 0;

   uint32_t d;
   if (!vslot_encode(psbrd_dst_ranges, ARRAY_SIZE(psbrd_dst_ranges), in->dst, &d))
      return 0;

   uint32_t w[4] = { 0x2cU, 0, 0, 0 };
   w[0] |= ((uint32_t)in->cc & 0x3U) << 21;
   vbits_put(w, psbrd_sf_bits, 2, sf_encode_std(in->sf));
   vbits_put(w, psbrd_fset_bits, 3, in->fence_set);
   vbits_put(w, psbrd_fwait_bits, 2, in->fence_wait);
   vbit_set(w, 0, 10, in->is_64bit ? 1U : 0U);
   vbits_put(w, psbrd_dst_bits, 9, d);
   vbits_put(w, psbrd_pout_bits, 5, in->pout);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_PSB_RD, w, 1, out);
}

bool pco_volcanic_decode_psb_rd(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_rd *out,
                                unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_PSB_RD)
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)((w[0] >> 21) & 0x3U);
   out->sf = sf_decode_std(vbits_get(w, psbrd_sf_bits, 2));
   out->fence_set = vbits_get(w, psbrd_fset_bits, 3);
   out->fence_wait = vbits_get(w, psbrd_fwait_bits, 2);
   out->is_64bit = vbit_get(w, 0, 10) != 0;
   out->pout = vbits_get(w, psbrd_pout_bits, 5);

   if (!vslot_decode(psbrd_dst_ranges, ARRAY_SIZE(psbrd_dst_ranges),
                     vbits_get(w, psbrd_dst_bits, 9), &out->dst))
      return false;

   if (len_out)
      *len_out = len;
   return true;
}

/* =========================================================================
 * ISA_AP (0x28): CSF4 atomic local memory / LMATOM_BARRIER — [V-PROBE] [V-HW] (freesilicon/freepvr@61f30eb3, spec/freeusc/VOLCANIC-USC-OPCODES.md)
 * ========================================================================= */

static const struct vbit_pos ap_cc_bits[2] = { {1,7}, {0,30} };
static const struct vbit_pos ap_sf_bits[3] = { {0,16}, {0,13}, {1,24} };
static const struct vbit_pos ap_fset_bits[3] = { {0,20}, {0,19}, {1,6} };
static const struct vbit_pos ap_fwait_bits[2] = { {0,9}, {0,26} };
static const struct vbit_pos ap_dst_bits[9] = {
   {0,24}, {1,11}, {1,19}, {1,20}, {1,21}, {1,22}, {1,23}, {0,18}, {1,2},
};
static const struct vbit_pos ap_lm_bits[10] = {
   {1,3}, {1,4}, {0,25}, {1,8}, {0,15},
   {1,13}, {1,12}, {1,15}, {1,16}, {1,17},
};
static const struct vbit_pos ap_index_bits[9] = {
   {0,8}, {0,17}, {0,22}, {1,1}, {0,28}, {1,10}, {1,14}, {0,6}, {0,10},
};
static const struct vbit_pos ap_param_bits[9] = {
   {0,23}, {1,5}, {1,9}, {1,25}, {1,26}, {1,27}, {1,28}, {0,12}, {0,21},
};
static const struct vbit_pos ap_bm_bits[2] = { {1,18}, {0,11} };
static const struct vbit_pos ap_op_bits[4] = { {0,14}, {0,27}, {0,29}, {1,0} };

static const struct vslot_range ap_reg_ranges[] = {
   { PCO_VOLCANIC_BANK_TEMP, 0x000U, 255U },
   { PCO_VOLCANIC_BANK_VI,   0x100U, 127U },
   { PCO_VOLCANIC_BANK_NONE, 0x180U,   0U },
};

unsigned pco_volcanic_encode_ap(const struct pco_volcanic_ap *in,
                                uint32_t out[4])
{
   static const uint8_t sf_enc[3] = { 4U, 1U, 0U };

   if (in->sf_type > 2U || in->sf_sub > 2U || in->fence_set > 7U ||
       in->fence_wait > 3U || in->lm_off > 1023U || in->op > 14U ||
       in->barrier_mode > 2U)
      return 0U;

   if (in->sf_type == 2U && in->sf_sub != 0U)
      return 0U;

   uint32_t dst_slot, idx_slot, param_slot;
   if (!vslot_encode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges), in->dst, &dst_slot) ||
       !vslot_encode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges), in->lm_index, &idx_slot) ||
       !vslot_encode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges), in->param, &param_slot))
      return 0U;

   uint32_t w[4] = { 0x28U, 0U, 0U, 0U };
   vbits_put(w, ap_cc_bits, 2, (uint32_t)in->cc & 3U);
   vbits_put(w, ap_sf_bits, 3, (sf_enc[in->sf_type] + in->sf_sub) & 7U);
   vbits_put(w, ap_fset_bits, 3, in->fence_set);
   vbits_put(w, ap_fwait_bits, 2, in->fence_wait);
   vbits_put(w, ap_dst_bits, 9, dst_slot);
   vbits_put(w, ap_lm_bits, 10, in->lm_off);
   vbits_put(w, ap_index_bits, 9, idx_slot);
   vbits_put(w, ap_param_bits, 9, param_slot);
   vbits_put(w, ap_bm_bits, 2, in->barrier_mode);
   vbits_put(w, ap_op_bits, 4, in->op);
   vbit_set(w, 0, 7, in->reinit ? 1U : 0U);

   return pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_AP, w, in->min_words, out);
}

bool pco_volcanic_decode_ap(const uint32_t *words,
                            unsigned max_avail,
                            struct pco_volcanic_ap *out,
                            unsigned *len_out)
{
   enum pco_volcanic_family fam;
   uint32_t w[4];
   unsigned len;
   if (!pco_volcanic_unpack_words(words, max_avail, &fam, w, &len))
      return false;
   if (fam != PCO_VOLCANIC_FAM_AP)
      return false;

   uint8_t op = (uint8_t)vbits_get(w, ap_op_bits, 4);
   if (op > 14U)
      return false;

   struct pco_volcanic_reg dst, lm_index, param;
   if (!vslot_decode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges),
                     vbits_get(w, ap_dst_bits, 9), &dst) ||
       !vslot_decode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges),
                     vbits_get(w, ap_index_bits, 9), &lm_index) ||
       !vslot_decode(ap_reg_ranges, ARRAY_SIZE(ap_reg_ranges),
                     vbits_get(w, ap_param_bits, 9), &param))
      return false;

   memset(out, 0, sizeof(*out));
   out->cc = (enum pco_volcanic_cc)(vbits_get(w, ap_cc_bits, 2) & 3U);
   uint32_t sf_raw = vbits_get(w, ap_sf_bits, 3);
   if (sf_raw == 0U) {
      out->sf_type = 2U;
      out->sf_sub = 0U;
   } else if (sf_raw >= 4U) {
      out->sf_type = 0U;
      out->sf_sub = (uint8_t)(sf_raw - 4U);
   } else {
      out->sf_type = 1U;
      out->sf_sub = (uint8_t)(sf_raw - 1U);
   }
   out->fence_set = (uint8_t)vbits_get(w, ap_fset_bits, 3);
   out->fence_wait = (uint8_t)vbits_get(w, ap_fwait_bits, 2);
   out->lm_off = (uint16_t)vbits_get(w, ap_lm_bits, 10);
   out->barrier_mode = (uint8_t)vbits_get(w, ap_bm_bits, 2);
   out->op = op;
   out->reinit = vbit_get(w, 0, 7) != 0U;
   out->dst = dst;
   out->lm_index = lm_index;
   out->param = param;

   if (len_out)
      *len_out = len;
   return true;
}


/* =========================================================================
 * PCO IR -> Volcanic USC Backend Emitter
 * ========================================================================= */

struct vbr_patch {
   uint32_t br_dword;
   const pco_instr *instr;
   enum pco_volcanic_ctrl_op op;
   uint8_t bcc;
   bool link;
   uint8_t fence_wait;
   uint8_t dst;
   enum {
      VBR_TARGET_CF_NODE,
      VBR_TARGET_NEXT_INSTR,
      VBR_TARGET_SKIP_NEXT_INSTR,
   } kind;
};

struct vnode_offset {
   const void *ptr;
   uint32_t dword_offset;
};

struct vfunc_start {
   pco_func *func;
   uint32_t pad_dword; /* start of the alignment padding before the function */
   uint32_t dword;
};

struct vssbo_addr {
   bool valid;
   bool raw_pair;    /* sh_base holds a quad-aligned TEMP pair (no addr_off) */
   uint16_t sh_base; /* even SH pair index (sh0, sh2, ...) or raw TEMP pair */
   uint16_t off_reg; /* TEMP index holding 32-bit byte offset (or raw lo) */
   uint16_t hi_reg;  /* TEMP index holding paired high-32 register (or raw hi) */
};

struct vsh_copy {
   bool valid;
   uint16_t sh_idx; /* SH register index copied into this TEMP */
};

enum vwf_reg_index {
   VWF_TEMP = 0,
   VWF_INTERNAL = VWF_TEMP + 256,
   VWF_SLOT = VWF_INTERNAL + 8,
   VWF_PRED = VWF_SLOT + 16,
   VWF_EMC,
   VWF_SH,
   VWF_VI = VWF_SH + 512,
   VWF_POUT = VWF_VI + 128,
   VWF_CF = VWF_POUT + 32,
   VWF_CS = VWF_CF + 396,
   VWF_REG_COUNT = VWF_CS + 1024,
};

struct vwf_fence {
   BITSET_DECLARE(writes, VWF_REG_COUNT);
   BITSET_DECLARE(reads, VWF_REG_COUNT);
   unsigned count;
   bool dedicated;
};

struct vwf_range {
   struct pco_volcanic_reg reg;
   unsigned count;
};

struct vwf_access {
   struct vwf_range src[8];
   struct vwf_range dst[3];
   bool async_d0;
};

struct vwf_tail {
   const struct vbit_pos *sf_bits;
   enum pco_volcanic_cc cc;
   unsigned offset;
   unsigned len;
   unsigned end;
   uint8_t fence;
   bool dep_ok;
};

/* Index of the execution mask in slot_ctrl_fence, behind sl0..sl15. */
#define VSLOT_EXEC_MASK 16

struct vemit_ctx {
   pco_ctx *pco_ctx;
   pco_shader *shader;
   void *mem_ctx;
   struct util_dynarray dwords;
   struct util_dynarray br_patches;
   struct util_dynarray block_offsets;
   struct util_dynarray instr_offsets;
   struct util_dynarray func_starts;
   /* A zero batch limit selects the legacy one-instruction fence chain. */
   unsigned wf_batch_limit;
   bool wf_tail_enabled;
   bool mov_wf;
   struct vwf_fence wf[2];
   struct vwf_tail wf_tail;
   /* Wait-fence(s) (1=W0, 2=W1) whose prior SLOT reads/writes have not yet
    * been synchronized by a CTRL instruction. Non-CTRL packets wait on fw in
    * the ALU pipe and do not stall CTRL.LIMM, so slot_ctrl_fence forwards the
    * dependency until a CTRL packet waits on that fence. The execution mask
    * is tracked in the same way.
    */
   uint8_t slot_ctrl_fence[VSLOT_EXEC_MASK + 1];
   uint32_t wf_chain_start;
   bool optimize_waits;
   uint8_t wf_current;
   uint8_t wf_stores;
   uint8_t active_wf;
   bool active_wf_is_store;
   bool wf0_from_mov_d0; /* W0 bit armed by graphics D0 PCK/UNPCK */
   uint8_t mov_upck_wf; /* Wait-fence bit armed by compute MOV(PCK/UNPCK) */
   bool uvsw_d0_pending; /* Async graphics UVSW_WRITE or SMP outstanding on D0 */
   bool d0_has_uvsw;
   bool d0_waited_wf1; /* An async D0 op waits for all of the current W1 run. */
   uint8_t d0_inflight_count;
   BITSET_DECLARE(uvsw_d0_reads, VWF_REG_COUNT);
   BITSET_DECLARE(smp_d0_writes, VWF_REG_COUNT);
   uint8_t drc_wait_fence_mask; /* retained for DRC tracking */
   uint8_t next_scratch_slot;  /* sl0..sl3 for LIMM / uniform staging (DXT-48-1536 has 4 SLOT regs) */
   uint8_t slot_alloc_cursor;  /* Rotating graphics SLOT allocator cursor across a block. */
   uint8_t scratch_slot_mask; /* Slots claimed by the current PCO instruction. */
   uint8_t slot_clobber_mask; /* Bitmask of SLOT[0..3] written by emitted ops. */
   uint8_t brlt_slot_mask;    /* Bitmask of SLOT[0..3] held by active CTRL.BRLT loops. */
   unsigned brlt_depth;
   struct vbrlt_loop {
      const pco_loop *loop;
      const pco_block *prologue;
      const pco_block *interlogue;
      const pco_block *epilogue;
      const pco_block *body_head;
      const pco_block *guard_cond_block;
      const pco_block *guard_then_block;
      const pco_instr *prologue_br_instr;
      const pco_instr *idx_copy_instr;
      const pco_instr *idx_inc_instr;
      const pco_instr *br_back_instr;
      pco_ref bound_ref;
      bool bound_is_const;
      uint32_t bound_const;
      bool bound_is_signed;
      uint8_t slot_idx;
      bool prologue_loaded;
   } brlt_stack[2];
   struct vslot_const_entry {
      bool valid;
      uint32_t val;
      uint32_t last_use;
   } slot_const[4];
   uint32_t slot_use_seq;
   bool direct_limm, sc_f16, limm_drain_wf1;
   /* Cached indirect sampler bases staged into SLOT registers (sl0..sl3),
    * if both the slot and its source / SH+SH sum remain unchanged.
    */
   struct {
      bool valid;
      struct pco_volcanic_reg src;
      enum pco_volcanic_cc cc;
      struct {
         bool valid;
         uint16_t sh0;
         uint16_t sh1;
      } sh_sum;
   } smp_slots[4];
   const pco_instr *elided_smp_base_instr;
   struct pco_volcanic_reg elided_smp_base_slot;
   const pco_instr *elided_shift_sh_instr;
   uint16_t elided_shift_sh_idx;
   const pco_instr *elided_instr;
   uint8_t next_scratch_int;   /* i0..i1 for per-lane scratch */
   struct {
      bool valid;
      bool is_imm;
      uint16_t sh_idx;
      uint32_t imm;
      enum pco_volcanic_cc cc;
   } int_sh[2]; /* per-block cached SH or synthesized imm -> i0/i1 staging */
   uint8_t int_sh_lru;
   struct {
      bool valid;
      bool dirty;
      uint16_t temp_idx;
      enum pco_volcanic_cc cc;
   } int_promo[2]; /* single-BB promoted F32 FOP temps (ONLY i0/i1, never i2..i7) */
   bool in_int_promo_flush;
   bool fop_dep_tail_ok;
   pco_instr *cur_pco_instr;
   bool p0_valid; /* per-block cached predicate from s0 <tst_op> SC[0] */
   enum pco_volcanic_cc p0_cc;
   enum pco_tst_type_main p0_tst_type;
   enum pco_tst_op_main p0_tst_op;
   struct pco_volcanic_reg p0_src;
   uint8_t next_scratch_temp;  /* Cycle through four 32-bit scratch TEMPs. */
   bool in_preamble;
   unsigned ra_temps;
   unsigned live_temps;
   uint64_t live_temps_mask[2];
   uint64_t scratch_used_mask[2];
   uint64_t pinned_temps_mask[2];
   uint64_t wgid_pin_mask[2];
   struct {
      bool valid;
      struct pco_volcanic_reg reg;
   } wgid_cache[3]; /* per-block unmodified wgid[0..2] TEMP regs */
   bool wgid_i0_valid; /* INTERNAL[0] holds (128*sr9 + sr56) */
   int8_t wgid_spill_uncached;
   int8_t wgid_spill_coherent;
   int8_t wgid_coeff_default;
   uint16_t scratch_temp_base;
   uint16_t scratch_temp_slots[4];
   uint16_t pinned_scratch_temp; /* Single scratch TEMP pinned live across helper calls. */
   uint16_t even_temp_scratch; /* Quad-aligned TEMP pair, if used. */
   uint8_t func_dma_st_wait_mask; /* Wait-Fence (1=W0, 2=W1) for CTRL.END after DMA.ST */
   bool cached_ld;
   bool ld_coherent;
   bool st_cached;
   bool dma_ld_alt;
   bool dma_ld_batch;
   bool dma_ld_defer_wait;
   bool ld_batch_deferred_active;
   bool batch_xyz;
   unsigned dma_batch_max_bytes;
   bool dot8_fw;
   bool skip_st_idf;
   bool single_slot_idf;
   struct pco_volcanic_dma ld_batch[7];
   unsigned ld_batch_count;
   unsigned ld_batch_tail;
   const pco_instr *paired_tile_add;
   uint16_t mul64_temp_scratch; /* UINT16_MAX until allocated; 8-temp scratch for IMADD64 */
   struct {
      uint32_t imm;
      uint8_t miss_max_dw; /* highest max_dwords proven unsynthesizable (0 = empty) */
      bool is_int;
   } sc_synth_miss[128];
   struct vssbo_addr ssbo_addr[256]; /* per-block tracked SH+off32 SSBO pairs */
   struct vsh_copy temp_from_sh[256]; /* elided mbyp r_hi, sh_hi before ADD64_32 */
   struct {
      bool valid;
      uint32_t val;
   } temp_const[256]; /* per-block compile-time TEMP constants */
   struct {
      bool valid;
      uint16_t sh0;
      uint16_t sh1;
      enum pco_volcanic_cc cc;
   } temp_sh_sum[256]; /* per-block TEMP = sh0 + sh1 sums */
   struct {
      bool valid;
      uint16_t src;
      enum pco_volcanic_cc cc;
   } temp_copy_of[256]; /* per-block unmodified TEMP <- TEMP copy */
   bool temp_u5[256]; /* per-block TEMP known to satisfy bits[31:5] == 0 */
   bool spill_base_folded;
   uint16_t spill_sh_base;
   bool emitted_olchk;
   bool func_has_pout;
   bool func_has_isp_fb;
   bool func_uses_setl;
   bool has_last_psb_wr;
   uint32_t last_psb_wr_dword;
   bool mcu_drained;    /* MEMBARRIER3 drained earlier MCU writes; no stores since. */
   bool mcu_d0_pending; /* MEMBARRIER3 D0 deferred into next CSF5 CTRL.WGBARRIER. */
   bool mcu_idf_deferred; /* DMA.IDF(sh) skipped; next CSF5 WGBARRIER emits MEMBARRIER3. */
   uint8_t limm_min_words;
   bool limm_nop;
   bool ld_block_unguarded;
   bool failed;
};

static inline uint32_t vemit_cur_dword(const struct vemit_ctx *vc)
{
   return util_dynarray_num_elements(&vc->dwords, uint32_t);
}

static inline void vemit_mark_slot_clobber(struct vemit_ctx *vc,
                                           unsigned base,
                                           unsigned count)
{
   if (base >= ARRAY_SIZE(vc->slot_const))
      return;
   const unsigned n = MIN2(count, (unsigned)ARRAY_SIZE(vc->slot_const) - base);
   for (unsigned k = 0U; k < n; ++k) {
      const unsigned idx = base + k;
      vc->slot_const[idx].valid = false;
      vc->slot_clobber_mask |= (uint8_t)(1U << idx);
   }
}

static inline void vemit_invalidate_smp_slot(struct vemit_ctx *vc)
{
   memset(vc->smp_slots, 0, sizeof(vc->smp_slots));
   vc->elided_smp_base_instr = NULL;
}

static inline void vemit_invalidate_temp_copy(struct vemit_ctx *vc,
                                              uint16_t reg)
{
   if (reg < ARRAY_SIZE(vc->temp_copy_of))
      vc->temp_copy_of[reg].valid = false;
   for (unsigned k = 0U; k < ARRAY_SIZE(vc->temp_copy_of); ++k) {
      if (vc->temp_copy_of[k].valid && vc->temp_copy_of[k].src == reg)
         vc->temp_copy_of[k].valid = false;
   }
}

static inline void vemit_invalidate_smp_slot_reg(struct vemit_ctx *vc,
                                                 struct pco_volcanic_reg reg,
                                                 unsigned count)
{
   if (!count || reg.bank == PCO_VOLCANIC_BANK_NONE)
      return;
   if (reg.bank == PCO_VOLCANIC_BANK_SLOT) {
      unsigned base = reg.index;
      if (base < ARRAY_SIZE(vc->smp_slots)) {
         unsigned n = MIN2(count, (unsigned)ARRAY_SIZE(vc->smp_slots) - base);
         for (unsigned k = 0U; k < n; ++k)
            memset(&vc->smp_slots[base + k], 0, sizeof(vc->smp_slots[0]));
      }
      if (vc->elided_smp_base_instr &&
          vc->elided_smp_base_slot.bank == PCO_VOLCANIC_BANK_SLOT &&
          vc->elided_smp_base_slot.index >= base &&
          vc->elided_smp_base_slot.index < base + count)
         vc->elided_smp_base_instr = NULL;
      return;
   }

   for (unsigned s = 0U; s < ARRAY_SIZE(vc->smp_slots); ++s) {
      if (!vc->smp_slots[s].valid)
         continue;
      const struct pco_volcanic_reg src = vc->smp_slots[s].src;
      if (src.bank == reg.bank && src.index >= reg.index &&
          src.index < reg.index + count) {
         vc->smp_slots[s].src = pco_vreg_none();
         if (!vc->smp_slots[s].sh_sum.valid)
            vc->smp_slots[s].valid = false;
      }
   }
}

static inline void vemit_wgid_unpin_temp(struct vemit_ctx *vc, uint16_t idx)
{
   if (idx < 128U)
      vc->wgid_pin_mask[idx >> 6] &= ~(1ULL << (idx & 63U));
}

static inline void vemit_wgid_clear_cache_slot(struct vemit_ctx *vc, unsigned axis)
{
   if (axis >= ARRAY_SIZE(vc->wgid_cache) || !vc->wgid_cache[axis].valid)
      return;
   const struct pco_volcanic_reg reg = vc->wgid_cache[axis].reg;
   vc->wgid_cache[axis].valid = false;
   if (reg.bank == PCO_VOLCANIC_BANK_TEMP) {
      bool still_used = false;
      for (unsigned k = 0U; k < ARRAY_SIZE(vc->wgid_cache); ++k) {
         if (vc->wgid_cache[k].valid &&
             vc->wgid_cache[k].reg.bank == PCO_VOLCANIC_BANK_TEMP &&
             vc->wgid_cache[k].reg.index == reg.index) {
            still_used = true;
            break;
         }
      }
      if (!still_used)
         vemit_wgid_unpin_temp(vc, reg.index);
   }
}

static inline void vemit_invalidate_block_caches(struct vemit_ctx *vc)
{
   vemit_invalidate_smp_slot(vc);
   memset(vc->int_sh, 0, sizeof(vc->int_sh));
   vc->int_sh_lru = 0U;
   memset(vc->temp_sh_sum, 0, sizeof(vc->temp_sh_sum));
   memset(vc->temp_copy_of, 0, sizeof(vc->temp_copy_of));
   memset(vc->temp_u5, 0, sizeof(vc->temp_u5));
   memset(vc->wgid_cache, 0, sizeof(vc->wgid_cache));
   vc->wgid_pin_mask[0] = 0ULL;
   vc->wgid_pin_mask[1] = 0ULL;
   vc->wgid_i0_valid = false;
   vc->elided_shift_sh_instr = NULL;
   vc->p0_valid = false;
}

static inline uint8_t vemit_slot_ctrl_fence_mask(const struct vemit_ctx *vc)
{
   uint8_t mask = 0U;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->slot_ctrl_fence); ++i)
      mask |= vc->slot_ctrl_fence[i];
   return mask;
}

static inline void vemit_clear_slot_ctrl_fence(struct vemit_ctx *vc, uint8_t wait)
{
   if (!wait)
      return;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->slot_ctrl_fence); ++i)
      vc->slot_ctrl_fence[i] &= ~wait;
}

static inline void vemit_mark_slot_ctrl_ranges(struct vemit_ctx *vc,
                                               const struct vwf_range *ranges,
                                               unsigned count, bool write,
                                               uint8_t prod)
{
   for (unsigned j = 0; j < count; ++j) {
      struct vwf_range r = ranges[j];
      if (r.reg.bank == PCO_VOLCANIC_BANK_EMC && r.count && write)
         vc->slot_ctrl_fence[VSLOT_EXEC_MASK] |= prod;
      if (r.reg.bank != PCO_VOLCANIC_BANK_SLOT)
         continue;
      unsigned end = MIN2((unsigned)r.reg.index + r.count, VSLOT_EXEC_MASK);
      for (unsigned idx = r.reg.index; idx < end; ++idx)
         vc->slot_ctrl_fence[idx] |= prod;
   }
}

static void vemit_update_slot_ctrl_fence(struct vemit_ctx *vc,
                                         const struct vwf_access *access,
                                         uint8_t wait, uint8_t prod)
{
   /* If !prod, keep wait bit set until CTRL drains or waits on it. */
   if (!prod)
      return;
   if (wait) {
      for (unsigned i = 0; i < ARRAY_SIZE(vc->slot_ctrl_fence); ++i) {
         if (vc->slot_ctrl_fence[i] & wait)
            vc->slot_ctrl_fence[i] = (vc->slot_ctrl_fence[i] & ~wait) | prod;
      }
   }
   vemit_mark_slot_ctrl_ranges(vc, access->src, ARRAY_SIZE(access->src), false, prod);
   vemit_mark_slot_ctrl_ranges(vc, access->dst, ARRAY_SIZE(access->dst), true, prod);
}

static void vemit_clear_wait(struct vemit_ctx *vc, uint8_t wait)
{
   while (wait & vc->active_wf) {
      unsigned index = ffs(wait & vc->active_wf) - 1;
      uint8_t fence = 1U << index;
      memset(&vc->wf[index], 0, sizeof(vc->wf[index]));
      vc->active_wf &= ~fence;
      vc->wf_stores &= ~fence;
      if (fence == 1U)
         vc->wf0_from_mov_d0 = false;
      else
         vc->d0_waited_wf1 = false;
      if (vc->mov_upck_wf == fence)
         vc->mov_upck_wf = 0U;
      if (vc->wf_tail.fence == fence)
         vc->wf_tail.fence = 0;
   }
   if (!vc->active_wf)
      vc->wf_current = 0;
}

static uint8_t vemit_consume_wait(struct vemit_ctx *vc)
{
   uint8_t w = vc->active_wf;
   if (vc->wf_batch_limit)
      vemit_clear_wait(vc, w);
   else {
      vc->active_wf = 0U;
      vc->wf0_from_mov_d0 = false;
      vc->mov_upck_wf = 0U;
   }
   vc->active_wf_is_store = false;
   return w;
}

static uint8_t vemit_end_wait(struct vemit_ctx *vc, bool merge_store_wait)
{
   uint8_t wait = vemit_consume_wait(vc);
   /* END after DMA.ST requires a wait even when the store was drained
    * earlier. In tail mode an outstanding fence already covers it.
    */
   if (!wait || (!vc->wf_tail_enabled && merge_store_wait))
      wait |= vc->func_dma_st_wait_mask;
   return wait;
}

static bool vemit_append_packet(struct vemit_ctx *vc, const uint32_t w[4], unsigned len)
{
   if (len == 0 || len > 4) {
      vc->failed = true;
      return false;
   }
   for (unsigned i = 0; i < len; ++i)
      util_dynarray_append_typed(&vc->dwords, uint32_t, w[i]);
   return true;
}

static bool vemit_flush_ld_batch_d0(struct vemit_ctx *vc)
{
   if (!vc->ld_batch_deferred_active) {
      vc->ld_batch_count = 0;
      return true;
   }
   vc->ld_batch_deferred_active = false;
   vc->ld_batch_count = 0;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_set = 1U,
   }, w);
   return vemit_append_packet(vc, w, len);
}

static bool vemit_append_words(struct vemit_ctx *vc, const uint32_t w[4], unsigned len)
{
   if (!vemit_flush_ld_batch_d0(vc))
      return false;
   return vemit_append_packet(vc, w, len);
}

static bool vreg_overlap(struct pco_volcanic_reg a, unsigned a_count,
                         struct pco_volcanic_reg b, unsigned b_count)
{
   return a.bank != PCO_VOLCANIC_BANK_NONE && a.bank == b.bank &&
          a.index < b.index + b_count && b.index < a.index + a_count;
}

static unsigned vdma_ld_dwords(const struct pco_volcanic_dma *ld)
{
   return ld->burst_bytes.index ? ld->burst_bytes.index / 4U : 512U;
}

static bool vdma_ld_reads_overlap(const struct pco_volcanic_dma *ld,
                                  struct pco_volcanic_reg dst, unsigned count)
{
   return vreg_overlap(ld->addr_off, 1, dst, count) ||
          vreg_overlap(ld->addr_base, 2, dst, count);
}

static bool vemit_pco_ref_overlaps_reg(pco_ref ref, struct pco_volcanic_reg reg,
                                       unsigned count)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       reg.bank != PCO_VOLCANIC_BANK_TEMP)
      return false;
   unsigned start = pco_ref_get_reg_index(ref);
   unsigned chans = pco_ref_get_chans(ref);
   return start < reg.index + count && reg.index < start + chans;
}

static bool vemit_ld_batch_has_alu_window(const struct vemit_ctx *vc)
{
   pco_instr *cur = vc->cur_pco_instr;
   if (!cur || !cur->parent_block)
      return false;

   unsigned ops = 0;
   for (pco_instr *scan = cur;
        scan && scan->parent_block == cur->parent_block && ops < 4U;
        scan = pco_next_instr(scan)) {
      if (pco_op_info[scan->op].type == PCO_OP_TYPE_PSEUDO ||
          scan->op == PCO_OP_WDF ||
          scan->op == PCO_OP_KEEP_DMA_OFFSET ||
          scan->op == PCO_OP_FLUSH_P0)
         continue;
      if ((pco_instr_has_end(scan) && pco_instr_get_end(scan)) ||
          pco_op_info[scan->op].has_target_cf_node)
         break;
      switch (scan->op) {
      case PCO_OP_LD:
      case PCO_OP_LD_BUFFER:
      case PCO_OP_LD_BOUNDED:
      case PCO_OP_LD_BLOCK:
      case PCO_OP_LD_LOCAL:
      case PCO_OP_LD_WGID:
      case PCO_OP_ST:
      case PCO_OP_ST32:
      case PCO_OP_ST32_BUFFER:
      case PCO_OP_ST32_REGBL:
      case PCO_OP_ST_LOCAL:
      case PCO_OP_ST_TILED:
      case PCO_OP_ATOMIC:
      case PCO_OP_ATOMIC_LOCAL:
      case PCO_OP_UDOT8:
      case PCO_OP_WOP:
      case PCO_OP_BR:
      case PCO_OP_BR_NEXT:
      case PCO_OP_BR_SKIP_NEXT:
      case PCO_OP_CNDST:
      case PCO_OP_CNDEF:
      case PCO_OP_CNDEND:
      case PCO_OP_CNDLT:
      case PCO_OP_CNDSM:
      case PCO_OP_MUTEX:
      case PCO_OP_SMP:
      case PCO_OP_SMP_WRT:
      case PCO_OP_IDF:
      case PCO_OP_NOP:
         return false;
      default:
         break;
      }
      pco_foreach_instr_dest (pdest, scan) {
         for (unsigned i = 0; i < vc->ld_batch_count; ++i) {
            const struct pco_volcanic_dma *ld = &vc->ld_batch[i];
            if (vemit_pco_ref_overlaps_reg(*pdest, ld->dst, vdma_ld_dwords(ld)) ||
                vemit_pco_ref_overlaps_reg(*pdest, ld->addr_off, 1U) ||
                vemit_pco_ref_overlaps_reg(*pdest, ld->addr_base, 2U))
               return false;
         }
      }
      pco_foreach_instr_src (psrc, scan) {
         for (unsigned i = 0; i < vc->ld_batch_count; ++i) {
            const struct pco_volcanic_dma *ld = &vc->ld_batch[i];
            if (vemit_pco_ref_overlaps_reg(*psrc, ld->dst, vdma_ld_dwords(ld)))
               return false;
         }
      }
      if (scan->op == PCO_OP_UNPCK && pco_instr_get_rpt(scan) > 1U)
         ops += pco_instr_get_rpt(scan);
      else
         ops++;
   }
   return ops >= 4U;
}

static bool vemit_batch_alu(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                            struct pco_volcanic_reg dst,
                            const struct pco_volcanic_reg srcs[4])
{
   for (unsigned i = 0; i < vc->ld_batch_count; ++i) {
      const struct pco_volcanic_dma *ld = &vc->ld_batch[i];
      unsigned count = vdma_ld_dwords(ld);
      if (ld->cc != cc || vdma_ld_reads_overlap(ld, dst, 1) ||
          vreg_overlap(ld->dst, count, dst, 1))
         return vemit_flush_ld_batch_d0(vc);
      for (unsigned s = 0; s < 4; ++s) {
         if (vreg_overlap(ld->dst, count, srcs[s], 1))
            return vemit_flush_ld_batch_d0(vc);
      }
   }
   /* First independent ALU packet after a DMA.LD batch: defer FS1 into a
    * later CTRL.NOP FS1 drain only when at least 4 non-pseudo ALU ops fit
    * before the next hazard, avoiding extra NOP packets on tiny gaps.
    */
   if (vc->dma_ld_defer_wait && vc->ld_batch_count &&
       !vc->ld_batch_deferred_active && vemit_ld_batch_has_alu_window(vc)) {
      uint32_t *words = vc->dwords.data;
      words[vc->ld_batch_tail] &= ~(1U << DMA_FENCE_SET_SHIFT);
      vc->ld_batch_deferred_active = true;
   }
   return true;
}

static inline enum pco_volcanic_sf vemit_wf_to_std_sf(uint8_t wf)
{
   return (wf == 2U) ? PCO_VOLCANIC_SF_ALT : PCO_VOLCANIC_SF_0;
}

static inline uint8_t vemit_wf_to_dma_sf(uint8_t wf)
{
   return (wf == 2U) ? 5U : 4U;
}

/* Volcanic hardware requires Wait-Fence (W0/W1) synchronization on ALL written
 * registers including INTERNAL i0..i7 (shipping: 21/21 INT writes to i0..i7
 * arm sf=WF0/WF1 and 42/42 consumers wait via fw!=0).
 */
static inline bool vemit_reg_needs_wf(struct pco_volcanic_reg r)
{
   /* Fence INTERNAL (i0/i1) writes on W0/W1 identically to TEMP/SLOT:
    * 696/696 shipping DXT-48-1536 INT->INTERNAL producers with a dist=1
    * consumer set sf=W0/W1 and wait fw=1/2 (0/696 leave sf=NONE).
    */
   return r.bank != PCO_VOLCANIC_BANK_NONE;
}

static void vemit_wf_legacy(struct vemit_ctx *vc, bool produces_wf,
                            uint8_t *fw_out, uint8_t *prod_wf_out)
{
   uint8_t prev = vc->active_wf;
   *fw_out = prev;
   vc->active_wf_is_store = false;
   if (produces_wf) {
      uint8_t next = (prev == 1U) ? 2U : 1U;
      *prod_wf_out = next;
      vc->active_wf = next;
      vc->mov_upck_wf &= next;
   } else {
      *prod_wf_out = 0U;
      vc->active_wf = 0U;
      vc->mov_upck_wf = 0U;
   }
}

static unsigned vwf_range_index(struct vwf_range *range)
{
   unsigned base, size;
   switch (range->reg.bank) {
   case PCO_VOLCANIC_BANK_TEMP:         base = VWF_TEMP; size = 256; break;
   case PCO_VOLCANIC_BANK_INTERNAL:     base = VWF_INTERNAL; size = 8; break;
   case PCO_VOLCANIC_BANK_SLOT:         base = VWF_SLOT; size = 16; break;
   case PCO_VOLCANIC_BANK_BIT_PRED_DST: base = VWF_PRED; size = 1; break;
   case PCO_VOLCANIC_BANK_EMC:          base = VWF_EMC; size = 1; break;
   case PCO_VOLCANIC_BANK_SH:           base = VWF_SH; size = 512; break;
   case PCO_VOLCANIC_BANK_VI:           base = VWF_VI; size = 128; break;
   case PCO_VOLCANIC_BANK_POUT:         base = VWF_POUT; size = 32; break;
   case PCO_VOLCANIC_BANK_CF:           base = VWF_CF; size = 396; break;
   case PCO_VOLCANIC_BANK_CS:           base = VWF_CS; size = 1024; break;
   default:                            range->count = 0; return 0;
   }
   unsigned index = MIN2(range->reg.index, size);
   range->count = MIN2(range->count, size - index);
   return base + index;
}

static bool vwf_hazard(const struct vwf_fence *fence, struct vwf_range range,
                       bool write)
{
   unsigned index = vwf_range_index(&range);
   for (unsigned i = index; i < index + range.count; i++) {
      if (BITSET_TEST(fence->writes, i) || (write && BITSET_TEST(fence->reads, i)))
         return true;
   }
   return false;
}

static void vwf_mark(BITSET_WORD *bits, struct vwf_range range)
{
   unsigned index = vwf_range_index(&range);
   for (unsigned i = index; i < index + range.count; i++)
      BITSET_SET(bits, i);
}

static uint8_t vemit_wf_hazards(const struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                                 const struct vwf_access *access)
{
   uint8_t wait = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->wf); i++) {
      const struct vwf_fence *fence = &vc->wf[i];
      if (!fence->count)
         continue;
      bool hazard = cc != PCO_VOLCANIC_CC_ALWAYS && BITSET_TEST(fence->writes, VWF_EMC);
      if (cc == PCO_VOLCANIC_CC_NOT_P0 || cc == PCO_VOLCANIC_CC_P0)
         hazard |= BITSET_TEST(fence->writes, VWF_PRED);
      for (unsigned j = 0; !hazard && j < ARRAY_SIZE(access->src); j++)
         hazard = vwf_hazard(fence, access->src[j], false);
      for (unsigned j = 0; !hazard && j < ARRAY_SIZE(access->dst); j++)
         hazard = vwf_hazard(fence, access->dst[j], true);
      if (hazard)
         wait |= 1U << i;
   }
   return wait;
}

static bool vemit_wf_nop(struct vemit_ctx *vc, uint8_t wait)
{
   if (wait == 3U)
      return vemit_wf_nop(vc, 1U) && vemit_wf_nop(vc, 2U);

   vc->shader->data.volcanic.ctrl_nops++;
   uint32_t words[4];
   unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = wait,
   }, words);
   vemit_clear_wait(vc, wait);
   vemit_clear_slot_ctrl_fence(vc, wait);
   vc->wf_tail.fence = 0;
   return vemit_append_words(vc, words, len);
}

/* Keep the last wait on the packet when it doesn't signal a wait fence. */
static bool vemit_wf_split_wait(struct vemit_ctx *vc, uint8_t *wait)
{
   if (*wait == 3U) {
      if (!vemit_wf_nop(vc, 1U))
         return false;
      *wait = 2U;
   }
   return true;
}

static void vemit_clear_d0_state(struct vemit_ctx *vc)
{
   /* The run an async D0 op waited for is done once D0 drains. */
   if (vc->d0_waited_wf1)
      vemit_clear_wait(vc, 2U);
   vc->uvsw_d0_pending = false;
   vc->d0_has_uvsw = false;
   vc->d0_inflight_count = 0U;
   memset(vc->uvsw_d0_reads, 0, sizeof(vc->uvsw_d0_reads));
   memset(vc->smp_d0_writes, 0, sizeof(vc->smp_d0_writes));
}

static bool vemit_uvsw_d0_conflict(const struct vemit_ctx *vc,
                                   const struct vwf_access *access)
{
   if (!vc->uvsw_d0_pending)
      return false;
   for (unsigned j = 0; j < ARRAY_SIZE(access->src); j++) {
      struct vwf_range range = access->src[j];
      unsigned index = vwf_range_index(&range);
      for (unsigned i = index; i < index + range.count; i++) {
         if (BITSET_TEST(vc->smp_d0_writes, i))
            return true;
      }
   }
   for (unsigned j = 0; j < ARRAY_SIZE(access->dst); j++) {
      struct vwf_range range = access->dst[j];
      unsigned index = vwf_range_index(&range);
      for (unsigned i = index; i < index + range.count; i++) {
         if (BITSET_TEST(vc->uvsw_d0_reads, i) ||
             BITSET_TEST(vc->smp_d0_writes, i))
            return true;
      }
   }
   return false;
}

static bool vemit_drain_uvsw_d0(struct vemit_ctx *vc)
{
   if (!vc->uvsw_d0_pending)
      return true;
   vc->shader->data.volcanic.ctrl_nops++;
   uint32_t words[4];
   unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_set = 1U,
   }, words);
   vc->wf_tail.fence = 0;
   if (vc->d0_waited_wf1)
      vemit_clear_slot_ctrl_fence(vc, 2U);
   vemit_clear_d0_state(vc);
   return vemit_append_words(vc, words, len);
}

static void vemit_wf_issue_wait(struct vemit_ctx *vc,
                                const struct vwf_access *access, uint8_t wait)
{
   /* An inline W1 wait on an async D0-queued op (SMP, TAP, or graphics
    * UVSW_WRITE) holds back only that op, not the packets behind it. Those can
    * still run ahead of the W1 run and of everything that run waited for, so
    * leave W1 armed until a later packet waits on it or D0 drains. W0
    * conflicts use a separate CTRL wait, which does hold back later packets.
    */
   if (access->async_d0 && (wait & 2U)) {
      vc->d0_waited_wf1 = true;
      wait &= ~2U;
   }

   vemit_clear_wait(vc, wait);
}

static bool vemit_wf_issue(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                            const struct vwf_access *access, bool produces,
                            bool alu, bool store, uint8_t desched,
                            const struct vbit_pos *tail_bits,
                            uint8_t *wait, uint8_t *prod)
{
   if (vemit_uvsw_d0_conflict(vc, access) && !vemit_drain_uvsw_d0(vc))
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(access->dst); i++) {
      const struct vwf_range *dst = &access->dst[i];
      vemit_invalidate_smp_slot_reg(vc, dst->reg, dst->count);
      if (dst->reg.bank == PCO_VOLCANIC_BANK_SLOT) {
         vemit_mark_slot_clobber(vc, dst->reg.index, dst->count);
      } else if (dst->reg.bank == PCO_VOLCANIC_BANK_INTERNAL) {
         for (unsigned k = 0; k < dst->count; ++k) {
            unsigned idx = dst->reg.index + k;
            if (idx == 0U)
               vc->wgid_i0_valid = false;
            if (idx < ARRAY_SIZE(vc->int_sh))
               vc->int_sh[idx].valid = false;
            if (!vc->in_int_promo_flush && idx < ARRAY_SIZE(vc->int_promo) &&
                !vc->int_promo[idx].dirty)
               vc->int_promo[idx].valid = false;
         }
      } else if (dst->reg.bank == PCO_VOLCANIC_BANK_TEMP) {
         for (unsigned k = 0; k < dst->count; ++k) {
            unsigned idx = dst->reg.index + k;
            if (idx < ARRAY_SIZE(vc->temp_sh_sum))
               vc->temp_sh_sum[idx].valid = false;
            if (idx < ARRAY_SIZE(vc->temp_u5))
               vc->temp_u5[idx] = false;
            vemit_invalidate_temp_copy(vc, (uint16_t)idx);
         }
         for (unsigned a = 0; a < ARRAY_SIZE(vc->wgid_cache); ++a) {
            if (vc->wgid_cache[a].valid &&
                vreg_overlap(dst->reg, dst->count, vc->wgid_cache[a].reg, 1U))
               vemit_wgid_clear_cache_slot(vc, a);
         }
      }
      if (vc->p0_valid &&
          ((dst->reg.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST && dst->count) ||
           vreg_overlap(dst->reg, dst->count, vc->p0_src, 1)))
         vc->p0_valid = false;
   }

   if (!vc->wf_batch_limit) {
      uint8_t legacy_wait;
      vemit_wf_legacy(vc, produces, &legacy_wait, prod);
      if (!*wait)
         *wait = legacy_wait;
      return true;
   }

   *wait |= vemit_wf_hazards(vc, cc, access);
   struct vwf_tail tail = vc->wf_tail;
   vc->wf_tail.fence = 0;
   const bool fop_cc_compat =
      tail.cc == cc ||
      (tail_bits == fop_sf_bits &&
       (tail.cc == PCO_VOLCANIC_CC_EXEC_MASK ||
        tail.cc == PCO_VOLCANIC_CC_P0 ||
        tail.cc == PCO_VOLCANIC_CC_NOT_P0) &&
       (cc == PCO_VOLCANIC_CC_EXEC_MASK ||
        cc == PCO_VOLCANIC_CC_P0 ||
        cc == PCO_VOLCANIC_CC_NOT_P0));
   const bool fop_dep_tail =
      tail_bits == fop_sf_bits && tail.fence &&
      tail.dep_ok && vc->fop_dep_tail_ok &&
      !(vc->d0_waited_wf1 && tail.fence == 2U) &&
      (*wait & ~tail.fence) == 0U;
   const bool tail_sf_fits =
      tail.sf_bits &&
      ((tail.sf_bits == mov_sf_bits &&
        tail.len > MAX3(tail.sf_bits[0].word, tail.sf_bits[1].word, tail.sf_bits[2].word)) ||
       (tail.sf_bits != mov_sf_bits &&
        tail.len > MAX2(tail.sf_bits[0].word, tail.sf_bits[1].word)) ||
       (tail_bits == fop_sf_bits && tail.fence == 1U && tail.len == 1U));
   if (tail_bits && (!*wait || fop_dep_tail) && tail.fence &&
       tail.sf_bits == tail_bits && fop_cc_compat &&
       tail.end == vemit_cur_dword(vc) && tail_sf_fits) {
      /* Move the signal to the end of the in-order pipe run. The earlier
       * packets keep their waits and their accesses stay on this fence.
       * Gate-0 verified dependent same-pipe FOP -> FOP chains (RAW/WAR/WAW,
       * FCOMP -> FMOVC_PRED, EXEC_MASK/P0/NOT_P0) on CXTP and DXT.
       * For a 1-dword SF_0 FOP, word 1 is elided (implicitly 0), so clearing
       * word 0 bit 23 transitions SF_0 -> SF_NONE in place.
       */
      const unsigned n_sf = (tail.sf_bits == mov_sf_bits) ? 3U : 2U;
      for (unsigned i = 0; i < n_sf; i++) {
         if (tail.sf_bits[i].word < tail.len)
            vbit_set((uint32_t *)vc->dwords.data + tail.offset,
                     tail.sf_bits[i].word, tail.sf_bits[i].bit, 0);
      }
      *wait = 0;
      *prod = tail.fence;
   } else if (vc->wf_tail_enabled) {
      if (desched) {
         uint8_t conflict = 1U << (desched - 1U);
         if ((vc->active_wf & conflict) && !vemit_wf_nop(vc, conflict))
            return false;
         *wait = (*wait & ~conflict) | vc->active_wf;
         if (*wait == 3U) {
            if (!vemit_wf_nop(vc, 3U))
               return false;
            *wait = 0;
         }
      }
      /* Do not ping-pong ALU ops across W0/W1 behind an active compute MOV(UPCK)
       * wait fence: batched MOV(UPCK) + dual-fence ALU interleaving produces
       * incorrect results on Volcanic compute silicon.
       */
      if (produces) {
         if (vc->active_wf == 3U) {
            /* Drain the older fence if we only conflict with one, else both. */
            uint8_t drain = (*wait == 3U) ? 3U : (vc->mov_upck_wf ? vc->mov_upck_wf : 1U);
            if (!vemit_wf_nop(vc, drain))
               return false;
            *wait &= ~drain;
         }
         *wait |= vc->active_wf;
      }
      if (*wait == 3U) {
         if (!vemit_wf_nop(vc, 1U))
            return false;
         *wait = 2U;
      }
      *prod = 0;
      if (produces) {
         if (!*wait)
            vc->wf_chain_start = vemit_cur_dword(vc);
         *prod = (*wait == 1 || (!*wait && vc->ld_batch_count)) ? 2 : 1;
      }

      /* A load left at the batch tail still self-waits. Close the batch
       * before sharing its counter with a W0 signal or an inline W0 wait.
       */
      if (!vc->ld_batch_deferred_active && (*prod == 1 || (*wait & 1)))
         if (!vemit_flush_ld_batch_d0(vc))
            return false;
      vemit_wf_issue_wait(vc, access, *wait);
      if (*prod) {
         unsigned index = *prod >> 1;
         assert(!vc->wf[index].count);
         vc->wf[index].count = 1;
         vc->active_wf |= *prod;
      }
   } else {
      *prod = 0;
      if (desched) {
         const uint8_t conflict = 1U << (desched - 1U);
         if (((vc->active_wf | *wait) & conflict) &&
             !vemit_wf_nop(vc, conflict))
            return false;
         *wait &= ~conflict;
      }
      if (!produces && !vemit_wf_split_wait(vc, wait))
         return false;
      if (produces && *wait == 3U) {
         if (!vemit_wf_nop(vc, *wait))
            return false;
         *wait = 0;
      }
      if (produces) {
         if (!alu && !vc->ld_batch_deferred_active)
            if (!vemit_flush_ld_batch_d0(vc))
               return false;
         unsigned current = vc->ld_batch_count ? 1U : vc->wf_current;
         /* A packet may only set a fence it does not wait on. */
         for (unsigned n = 0; n < ARRAY_SIZE(vc->wf); n++) {
            unsigned index = current ^ n;
            struct vwf_fence *fence = &vc->wf[index];
            if (!(*wait & (1U << index)) &&
                (!fence->count || (alu && !fence->dedicated &&
                                   fence->count < vc->wf_batch_limit))) {
               *prod = 1U << index;
               break;
            }
         }
         if (!*prod) {
            *prod = *wait ? *wait : 1U << (current ^ 1U);
            if (!vemit_wf_nop(vc, *prod))
               return false;
            *wait = 0;
         }
         /* The previous load still has fset set. Closing the batch keeps
          * that self-wait ahead of any reuse of counter 0 by W0.
          */
         if (*prod == 1U && !vc->ld_batch_deferred_active)
            if (!vemit_flush_ld_batch_d0(vc))
               return false;
      }
      vemit_wf_issue_wait(vc, access, *wait);
      if (*prod) {
         vc->wf_current = *prod >> 1U;
         struct vwf_fence *fence = &vc->wf[vc->wf_current];
         fence->count++;
         fence->dedicated = !alu;
         vc->active_wf |= *prod;
      }
   }

   if (*prod) {
      assert(!(*wait & *prod));
      if (*prod == 2U)
         vc->d0_waited_wf1 = false;
      struct vwf_fence *fence = &vc->wf[*prod >> 1U];
      for (unsigned i = 0; i < ARRAY_SIZE(access->dst); i++)
         vwf_mark(fence->writes, access->dst[i]);
      for (unsigned i = 0; i < ARRAY_SIZE(access->src); i++)
         vwf_mark(fence->reads, access->src[i]);
      if (cc == PCO_VOLCANIC_CC_P0 || cc == PCO_VOLCANIC_CC_NOT_P0)
         BITSET_SET(fence->reads, VWF_PRED);
      if (cc != PCO_VOLCANIC_CC_ALWAYS)
         BITSET_SET(fence->reads, VWF_EMC);
      if (store)
         vc->wf_stores |= *prod;
   }
   vemit_update_slot_ctrl_fence(vc, access, *wait, *prod);
   return true;
}

static void vemit_wf_set_tail(struct vemit_ctx *vc, const struct vbit_pos *sf_bits,
                               enum pco_volcanic_cc cc, unsigned len,
                               uint8_t prod, bool dep_ok)
{
   bool fits = sf_bits && prod &&
               ((sf_bits == mov_sf_bits &&
                 len > MAX3(sf_bits[0].word, sf_bits[1].word, sf_bits[2].word)) ||
                (sf_bits != mov_sf_bits &&
                 len > MAX2(sf_bits[0].word, sf_bits[1].word)) ||
                (sf_bits == fop_sf_bits && prod == 1U && len == 1U));
   if (fits) {
      unsigned off = vemit_cur_dword(vc);
      vc->wf_tail = (struct vwf_tail){ sf_bits, cc, off, len, off + len, prod,
                                       dep_ok };
   }
}

#define VWF_REG(r) { (r), 1 }
#define VWF_P0 pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0)
#define VWF_EXEC_MASK pco_vreg(PCO_VOLCANIC_BANK_EMC, 0)

static bool vemit_flush_all_int_promo(struct vemit_ctx *vc);

static bool vemit_ctrl(struct vemit_ctx *vc, struct pco_volcanic_ctrl c)
{
   if (c.op != PCO_VOLCANIC_CTRL_LIMM && c.op != PCO_VOLCANIC_CTRL_NOP &&
       c.op != PCO_VOLCANIC_CTRL_OLCHK && !vemit_flush_all_int_promo(vc))
      return false;
   vc->shader->data.volcanic.ctrl_nops += c.op == PCO_VOLCANIC_CTRL_NOP;
   if (c.op == PCO_VOLCANIC_CTRL_LIMM && c.min_words == 0U && vc->limm_min_words)
      c.min_words = vc->limm_min_words;
   if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
      if (c.dst < ARRAY_SIZE(vc->smp_slots))
         vemit_invalidate_smp_slot_reg(vc, pco_vreg(PCO_VOLCANIC_BANK_SLOT, c.dst), 1U);
   } else if (c.op != PCO_VOLCANIC_CTRL_NOP) {
      vemit_invalidate_smp_slot(vc);
   }
   if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
      vemit_mark_slot_clobber(vc, c.dst, 1U);
      if (c.dst < ARRAY_SIZE(vc->slot_const)) {
         vc->slot_const[c.dst].valid = (c.bcc == 1);
         vc->slot_const[c.dst].val = c.imm;
         vc->slot_const[c.dst].last_use = ++vc->slot_use_seq;
      }
      if (vc->p0_valid &&
          vreg_overlap(pco_vreg(PCO_VOLCANIC_BANK_SLOT, c.dst), 1, vc->p0_src, 1))
         vc->p0_valid = false;
   } else if (c.op == PCO_VOLCANIC_CTRL_WOP) {
      vc->p0_valid = false;
   } else if (c.op != PCO_VOLCANIC_CTRL_NOP && c.op != PCO_VOLCANIC_CTRL_OLCHK) {
      memset(vc->slot_const, 0, sizeof(vc->slot_const));
      vemit_invalidate_block_caches(vc);
   }
   if (c.op == PCO_VOLCANIC_CTRL_LIMM) {
      if (vc->uvsw_d0_pending &&
          (BITSET_TEST(vc->uvsw_d0_reads, VWF_SLOT + c.dst) ||
           BITSET_TEST(vc->smp_d0_writes, VWF_SLOT + c.dst)) &&
          !vemit_drain_uvsw_d0(vc))
         return false;
      if (vc->wf_batch_limit) {
         const struct vwf_access access = {
            .dst = { VWF_REG(pco_vreg(PCO_VOLCANIC_BANK_SLOT, c.dst)) },
         };
         uint8_t wait = vemit_wf_hazards(vc, PCO_VOLCANIC_CC_ALWAYS, &access);
         if (c.dst < VSLOT_EXEC_MASK)
            wait |= vc->slot_ctrl_fence[c.dst];
         /* It does nothing if no lane is active. */
         wait |= vc->slot_ctrl_fence[VSLOT_EXEC_MASK];
         if (vc->limm_drain_wf1 && vc->active_wf == 2U)
            wait |= 2U;
         wait |= c.fence_wait;
         if (wait) {
            if (wait == 3U) {
               if (!vemit_wf_nop(vc, 1U))
                  return false;
               wait = 2U;
            }
            c.fence_wait = wait;
            vemit_clear_wait(vc, wait);
         }
      }
   } else if (c.op != PCO_VOLCANIC_CTRL_OLCHK) {
      if (vc->uvsw_d0_pending &&
          !(c.op == PCO_VOLCANIC_CTRL_NOP && (c.fence_set & 1U)) &&
          !vemit_drain_uvsw_d0(vc))
         return false;
      if (!c.fence_wait)
         c.fence_wait = vemit_consume_wait(vc);
      if (c.op == PCO_VOLCANIC_CTRL_BRLT && c.dst < VSLOT_EXEC_MASK)
         c.fence_wait |= vc->slot_ctrl_fence[c.dst];
      if (vc->wf_batch_limit) {
         if (!vemit_wf_split_wait(vc, &c.fence_wait))
            return false;
         vemit_clear_wait(vc, c.fence_wait);
      }
   }
   const bool keep_tail = vc->direct_limm && c.op == PCO_VOLCANIC_CTRL_LIMM &&
                          c.fence_wait == 0U && !vc->limm_nop &&
                          vc->wf_tail.fence && vc->wf_tail.sf_bits == fop_sf_bits &&
                          vc->wf_tail.end == vemit_cur_dword(vc);
   if (!keep_tail)
      vc->wf_tail.fence = 0;
   vemit_clear_slot_ctrl_fence(vc, c.fence_wait);
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_ctrl(&c, w);
   if (!vemit_append_words(vc, w, len))
      return false;
   if (keep_tail)
      vc->wf_tail.end = vemit_cur_dword(vc);
   if (c.op == PCO_VOLCANIC_CTRL_NOP && (c.fence_set & 1U)) {
      if (vc->d0_waited_wf1)
         vemit_clear_slot_ctrl_fence(vc, 2U);
      vemit_clear_d0_state(vc);
   }
   if (c.op == PCO_VOLCANIC_CTRL_END)
      vemit_clear_slot_ctrl_fence(vc, 3U);
   if (c.op == PCO_VOLCANIC_CTRL_LIMM && vc->limm_nop) {
      static const uint32_t nop_w[4] = { 0x8000029cU, 0U, 0U, 0U };
      if (!vemit_append_words(vc, nop_w, 1U))
         return false;
   }
   return true;
}

static bool vemit_ap(struct vemit_ctx *vc, struct pco_volcanic_ap ap)
{
   if (!vemit_flush_all_int_promo(vc))
      return false;
   vemit_invalidate_block_caches(vc);
   memset(vc->slot_const, 0, sizeof(vc->slot_const));
   if (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))
      return false;
   if (!ap.fence_wait)
      ap.fence_wait = vemit_consume_wait(vc);
   if (vc->wf_batch_limit) {
      if (!vemit_wf_split_wait(vc, &ap.fence_wait))
         return false;
      vemit_clear_wait(vc, ap.fence_wait);
   }
   vc->wf_tail.fence = 0;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_ap(&ap, w);
   if (!len)
      return false;
   return vemit_append_words(vc, w, len);
}

static bool vemit_cond(struct vemit_ctx *vc, struct pco_volcanic_cond c)
{
   if (!vemit_flush_all_int_promo(vc))
      return false;
   memset(vc->slot_const, 0, sizeof(vc->slot_const));
   vemit_invalidate_block_caches(vc);
   /* Drain any pending async D0 ops (SMP/TAP/UVSW_WRITE) before an ISA_COND op
    * changes EMC; otherwise a slow D0 writeback can arrive after CNDSM/CNDEND
    * masks the lane off and drop its destination write.
    */
   if (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))
      return false;

   /* All ISA_COND ops (CNDST/CNDEF/CNDSM/CNDLT/CNDLTB/CNDEND) update hardware
    * EMC asynchronously behind Wait-Fence W0/W1 (sf=4/5). Always ping-pong sf
    * against any incoming fw so wait != set and arm active_wf so a following
    * CTRL.BR (including loop-break BR.ALLINST after CNDEND) or block exit
    * waits on the updated EMC before branching.
    */
   const struct vwf_access access = {
      .src = { VWF_REG(c.cc2 & 1 ? VWF_P0 : pco_vreg_none()),
               { VWF_EXEC_MASK, !c.neg0 } },
      .dst = { VWF_REG(VWF_EXEC_MASK) },
   };
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, c.cc, &access, true, false, false, 0, NULL,
                        &c.fence_wait, &prod_wf))
      return false;
   c.sf = vemit_wf_to_dma_sf(prod_wf);
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_cond(&c, w);
   return vemit_append_words(vc, w, len);
}

static enum pco_volcanic_cc vmap_exec_cnd(enum pco_exec_cnd cnd);

static bool vcond_absorbs_wait(const pco_instr *instr)
{
   return instr &&
          (instr->op == PCO_OP_CNDEF || instr->op == PCO_OP_CNDEND) &&
          (!pco_instr_has_exec_cnd(instr) ||
           vmap_exec_cnd(pco_instr_get_exec_cnd(instr)) ==
              PCO_VOLCANIC_CC_ALWAYS);
}

/* Fold a pending slot/EMC wait onto the join packet. ISA_COND can wait one
 * fence; a combined W0+W1 wait drains W0 first and leaves W1 for the join.
 */
static bool vcond_fold_slot_wait(struct vemit_ctx *vc)
{
   uint8_t merged = vc->active_wf | vemit_slot_ctrl_fence_mask(vc);
   if (merged == 3U) {
      if (!vemit_wf_nop(vc, 1U))
         return false;
      merged = 2U;
   }
   vc->active_wf = merged;
   return true;
}

static bool vemit_bit_mov(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg src);
static bool vemit_int(struct vemit_ctx *vc, struct pco_volcanic_int i);

static bool vemit_fop(struct vemit_ctx *vc, struct pco_volcanic_fop f);

/* Hard-ban i2..i7 forever (non-deterministic corruption on both CXTP and DXT
 * even at wg=1, L=1, dist=1). Only INTERNAL i0 and i1 are HW-private.
 */
static inline bool vint_promo_is_temp_live(const uint64_t mask[2],
                                           uint16_t temp_idx)
{
   if (temp_idx < 64U)
      return (mask[0] & (1ULL << temp_idx)) != 0ULL;
   if (temp_idx < 128U)
      return (mask[1] & (1ULL << (temp_idx - 64U))) != 0ULL;
   return true;
}

static inline bool vinstr_refs_temp(const pco_instr *instr, uint16_t temp_idx,
                                    bool check_src, bool check_dst)
{
   if (!instr)
      return false;
   if (check_src) {
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_temp(*psrc)) {
            unsigned c = MAX2(pco_ref_get_chans(*psrc), 1U);
            if (temp_idx >= psrc->val && temp_idx < psrc->val + c)
               return true;
         }
      }
   }
   if (check_dst) {
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_temp(*pdest)) {
            unsigned c = MAX2(pco_ref_get_chans(*pdest), 1U);
            if (temp_idx >= pdest->val && temp_idx < pdest->val + c)
               return true;
         }
      }
   }
   return false;
}

static inline bool vop_is_simple_f32_fop(const pco_instr *instr)
{
   if (!instr)
      return false;
   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
      return !pco_instr_has_f16_srcs(instr) || pco_instr_get_f16_srcs(instr) == 0U;
   case PCO_OP_MIN:
   case PCO_OP_MAX:
      return pco_instr_has_tst_type_main(instr) &&
             pco_instr_get_tst_type_main(instr) == PCO_TST_TYPE_MAIN_F32;
   default:
      return false;
   }
}

static bool vemit_flush_int_promo(struct vemit_ctx *vc, uint16_t idx)
{
   assert(idx < 2U);
   if (!vc->int_promo[idx].valid)
      return true;
   const bool dirty = vc->int_promo[idx].dirty;
   const uint16_t temp_idx = vc->int_promo[idx].temp_idx;
   const enum pco_volcanic_cc cc = vc->int_promo[idx].cc;
   vc->int_promo[idx].valid = false;
   vc->int_promo[idx].dirty = false;
   if (!dirty)
      return true;
   if (vc->in_int_promo_flush)
      return true;
   vc->in_int_promo_flush = true;
   bool ok = vemit_fop(vc, (struct pco_volcanic_fop){
      .op = PCO_VOLCANIC_FOP_FMOV,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, temp_idx),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx),
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
   });
   vc->in_int_promo_flush = false;
   return ok;
}

static bool vemit_flush_all_int_promo(struct vemit_ctx *vc)
{
   if (vc->in_int_promo_flush)
      return true;
   return vemit_flush_int_promo(vc, 0U) && vemit_flush_int_promo(vc, 1U);
}

static bool vemit_int_promo_sync_instr(struct vemit_ctx *vc, pco_instr *instr)
{
   if (vc->in_int_promo_flush)
      return true;
   if (!vc->int_promo[0].valid && !vc->int_promo[1].valid)
      return true;

   const bool is_fop = vop_is_simple_f32_fop(instr);
   for (uint16_t k = 0U; k < 2U; ++k) {
      if (!vc->int_promo[k].valid)
         continue;
      uint16_t r = vc->int_promo[k].temp_idx;
      bool reads = vinstr_refs_temp(instr, r, true, false);
      bool writes = vinstr_refs_temp(instr, r, false, true);
      /* Drop dead promoted temps without emitting a write-back. */
      if (instr->live_temps && !reads &&
          !vint_promo_is_temp_live(instr->live_temps_mask, r)) {
         vc->int_promo[k].valid = false;
         vc->int_promo[k].dirty = false;
         continue;
      }
      if (is_fop)
         continue;
      /* Scope promoted i0/i1 strictly to contiguous pure F32 FOP runs:
       * non-FOP boundaries either drop unconditional overwrites or flush.
       * (On DXT-48-1536, holding dirty promoted i0/i1 across non-FOP ops
       * dropped tile 45 in light_16; flushing here is bit-exact on both.)
       */
      if (writes && !reads) {
         enum pco_volcanic_cc icc =
            pco_instr_has_exec_cnd(instr)
               ? vmap_exec_cnd(pco_instr_get_exec_cnd(instr))
               : PCO_VOLCANIC_CC_ALWAYS;
         if (icc == PCO_VOLCANIC_CC_ALWAYS || icc == vc->int_promo[k].cc) {
            vc->int_promo[k].valid = false;
            vc->int_promo[k].dirty = false;
            continue;
         }
      }
      if (!vemit_flush_int_promo(vc, k))
         return false;
   }
   return true;
}

static bool vint_promo_worth_promoting(pco_instr *cur, uint16_t temp_idx)
{
   if (!cur || !cur->parent_block || temp_idx >= 128U)
      return false;
   if (!vop_is_simple_f32_fop(cur))
      return false;

   unsigned fop_reads = 0U;
   unsigned fop_redefs = 0U;
   bool dead_or_redef = false;
   for (pco_instr *next = pco_next_instr(cur); next; next = pco_next_instr(next)) {
      if (next->parent_block != cur->parent_block)
         break;
      if (!vop_is_simple_f32_fop(next)) {
         if (next->live_temps &&
             !vinstr_refs_temp(next, temp_idx, true, false) &&
             !vint_promo_is_temp_live(next->live_temps_mask, temp_idx))
            dead_or_redef = true;
         break;
      }
      bool r = vinstr_refs_temp(next, temp_idx, true, false);
      bool w = vinstr_refs_temp(next, temp_idx, false, true);
      if (r)
         fop_reads++;
      if (w) {
         if (r)
            fop_redefs++;
         else {
            dead_or_redef = true;
            break;
         }
      }
      if (r && !w) {
         pco_instr *after = pco_next_instr(next);
         if (after && after->parent_block == cur->parent_block &&
             after->live_temps &&
             !vinstr_refs_temp(after, temp_idx, true, false) &&
             !vint_promo_is_temp_live(after->live_temps_mask, temp_idx)) {
            dead_or_redef = true;
            break;
         }
      }
   }
   /* Promote if:
    * 1) in-place FOP accumulator chain within the contiguous F32 FOP run, OR
    * 2) dead-after-FOP intermediate with >=1 FOP read inside the run.
    */
   if (fop_redefs >= 1U && fop_reads >= 2U && (dead_or_redef || fop_redefs >= 4U))
      return true;
   if (fop_reads >= 1U && dead_or_redef)
      return true;
   return false;
}

static inline int vint_promo_find_temp(const struct vemit_ctx *vc,
                                       uint16_t temp_idx)
{
   for (uint16_t k = 0U; k < 2U; ++k) {
      if (vc->int_promo[k].valid && vc->int_promo[k].temp_idx == temp_idx)
         return (int)k;
   }
   return -1;
}

/* Stage a shared register into INTERNAL (i0/i1) via shipping 32-bit
 * INT.IADD iN = sc0 + shM (12x in shipping DXT-48-1536, zero FTZ).
 */
static bool vemit_sh_to_int(struct vemit_ctx *vc,
                            enum pco_volcanic_cc cc,
                            struct pco_volcanic_reg dst_int,
                            struct pco_volcanic_reg sh_src)
{
   if (dst_int.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      assert(dst_int.index < 2U);
      if (!vemit_flush_int_promo(vc, dst_int.index))
         return false;
   }
   struct pco_volcanic_int mv = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst_int,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = sh_src,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   if (!vemit_int(vc, mv))
      return false;
   if (dst_int.bank == PCO_VOLCANIC_BANK_INTERNAL &&
       dst_int.index < ARRAY_SIZE(vc->int_sh) &&
       sh_src.bank == PCO_VOLCANIC_BANK_SH &&
       (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
      vc->int_sh[dst_int.index].valid = true;
      vc->int_sh[dst_int.index].is_imm = false;
      vc->int_sh[dst_int.index].sh_idx = sh_src.index;
      vc->int_sh[dst_int.index].imm = 0U;
      vc->int_sh[dst_int.index].cc = cc;
      vc->int_sh_lru = (uint8_t)dst_int.index;
   }
   return true;
}

static inline struct pco_volcanic_reg
vemit_pick_scratch_int(struct vemit_ctx *vc,
                       struct pco_volcanic_reg avoid0,
                       struct pco_volcanic_reg avoid1)
{
   for (uint16_t pass = 0U; pass < 3U; ++pass) {
      for (uint16_t step = 0U; step < 2U; ++step) {
         uint16_t idx = (pass == 0U) ? step : (uint16_t)((vc->int_sh_lru ^ 1U) ^ step);
         assert(idx < 2U);
         if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
             (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
            continue;
         if (pass == 0U && (vc->int_promo[idx].valid || vc->int_sh[idx].valid))
            continue;
         if (pass == 1U && vc->int_promo[idx].valid)
            continue;
         if (vc->int_promo[idx].valid)
            vemit_flush_int_promo(vc, idx);
         return pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
      }
   }
   if (vc->int_promo[0].valid)
      vemit_flush_int_promo(vc, 0U);
   return pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0U);
}

static bool vconst_pool_sh_val(const struct vemit_ctx *vc,
                               struct pco_volcanic_reg reg,
                               uint32_t *val_out)
{
   if (!vc->shader || vc->shader->stage == MESA_SHADER_COMPUTE ||
       reg.bank != PCO_VOLCANIC_BANK_SH)
      return false;
   const pco_common_data *common = &vc->shader->data.common;
   if (common->const_pool_count == 0U ||
       reg.index < common->const_pool_sh_start ||
       reg.index >= common->const_pool_sh_start + common->const_pool_count)
      return false;
   if (val_out)
      *val_out = common->const_pool[reg.index - common->const_pool_sh_start];
   return true;
}

static bool vemit_find_slot_const(struct vemit_ctx *vc,
                                  uint32_t val,
                                  struct pco_volcanic_reg *out);
static struct pco_volcanic_reg vemit_alloc_slot(struct vemit_ctx *vc);
static bool vemit_limm(struct vemit_ctx *vc, uint32_t value,
                       struct pco_volcanic_reg slot);

static bool vemit_sc_synth_u32_to_reg(struct vemit_ctx *vc,
                                      enum pco_volcanic_cc cc,
                                      struct pco_volcanic_reg dst,
                                      uint32_t imm,
                                      unsigned max_dwords);

static bool vfind_cached_int_imm(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 uint32_t imm,
                                 struct pco_volcanic_reg *out)
{
   if (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;
   for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
      if (vc->int_sh[idx].valid &&
          vc->int_sh[idx].is_imm &&
          vc->int_sh[idx].imm == imm &&
          (vc->int_sh[idx].cc == PCO_VOLCANIC_CC_ALWAYS ||
           vc->int_sh[idx].cc == cc)) {
         vc->int_sh_lru = (uint8_t)idx;
         *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
         return true;
      }
   }
   return false;
}

static bool vint_sh_dead_in_block(const struct vemit_ctx *vc, uint16_t idx)
{
   if (idx >= ARRAY_SIZE(vc->int_sh) || !vc->int_sh[idx].valid ||
       vc->int_promo[idx].valid || !vc->cur_pco_instr ||
       !vc->cur_pco_instr->parent_block)
      return false;

   const bool is_imm = vc->int_sh[idx].is_imm;
   const uint16_t sh_idx = vc->int_sh[idx].sh_idx;
   const uint32_t imm = vc->int_sh[idx].imm;
   const pco_common_data *cm = &vc->shader->data.common;
   const unsigned max_scan = 256U;
   unsigned scanned = 0U;

   for (pco_instr *in = pco_next_instr(vc->cur_pco_instr);
        in && in->parent_block == vc->cur_pco_instr->parent_block;
        in = pco_next_instr(in)) {
      if (++scanned > max_scan)
         return false;
      pco_foreach_instr_src (psrc, in) {
         if (pco_ref_is_hwreg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_SHARED) {
            const unsigned ri = pco_ref_get_reg_index(*psrc);
            if (!is_imm) {
               if (ri == sh_idx)
                  return false;
            } else {
               if (sh_idx != UINT16_MAX && ri == sh_idx)
                  return false;
               if (cm->const_pool_count &&
                   ri >= cm->const_pool_sh_start &&
                   ri < cm->const_pool_sh_start + cm->const_pool_count &&
                   cm->const_pool[ri - cm->const_pool_sh_start] == imm)
                  return false;
            }
         } else if (is_imm && pco_ref_is_imm(*psrc) &&
                    pco_ref_get_imm(*psrc) == imm) {
            return false;
         }
      }
   }
   return true;
}

static bool vimm_reused_in_block(const struct vemit_ctx *vc, uint32_t imm)
{
   if (!vc->cur_pco_instr || !vc->cur_pco_instr->parent_block)
      return true;
   const pco_common_data *cm = &vc->shader->data.common;
   const unsigned max_scan = 256U;
   unsigned scanned = 0U;
   for (pco_instr *in = pco_next_instr(vc->cur_pco_instr);
        in && in->parent_block == vc->cur_pco_instr->parent_block;
        in = pco_next_instr(in)) {
      if (++scanned > max_scan)
         return true;
      pco_foreach_instr_src (psrc, in) {
         if (pco_ref_is_imm(*psrc) && (uint32_t)pco_ref_get_imm(*psrc) == imm)
            return true;
         if (cm->const_pool_count &&
             pco_ref_is_hwreg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_SHARED) {
            const unsigned ri = pco_ref_get_reg_index(*psrc);
            if (ri >= cm->const_pool_sh_start &&
                ri < cm->const_pool_sh_start + cm->const_pool_count &&
                cm->const_pool[ri - cm->const_pool_sh_start] == imm)
               return true;
         }
      }
   }
   return false;
}

static bool vdemote_const_pool_sh(struct vemit_ctx *vc,
                                  enum pco_volcanic_cc cc,
                                  struct pco_volcanic_reg sh_src,
                                  struct pco_volcanic_reg avoid0,
                                  struct pco_volcanic_reg avoid1,
                                  struct pco_volcanic_reg *out)
{
   uint32_t val = 0U;
   if (!vconst_pool_sh_val(vc, sh_src, &val))
      return false;
   if (avoid0.bank == PCO_VOLCANIC_BANK_SLOT && avoid0.index < 4U)
      vc->scratch_slot_mask |= BITFIELD_BIT(avoid0.index);
   if (avoid1.bank == PCO_VOLCANIC_BANK_SLOT && avoid1.index < 4U)
      vc->scratch_slot_mask |= BITFIELD_BIT(avoid1.index);
   if (sh_src.bank == PCO_VOLCANIC_BANK_SH &&
       (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
      for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
         if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
             (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
            continue;
         if (vc->int_sh[idx].valid &&
             ((vc->int_sh[idx].is_imm && vc->int_sh[idx].imm == val) ||
              (!vc->int_sh[idx].is_imm && vc->int_sh[idx].sh_idx == sh_src.index)) &&
             (vc->int_sh[idx].cc == PCO_VOLCANIC_CC_ALWAYS ||
              vc->int_sh[idx].cc == cc)) {
            vc->int_sh_lru = (uint8_t)idx;
            *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
            return true;
         }
      }
   }
   if (vemit_find_slot_const(vc, val, out))
      return true;
   /* Avoid CTRL.LIMM + SLOT clobber when an idle INTERNAL i0/i1 can hold a
    * single-packet SC-synthesized constant (hardware-verified on DXT & CXTP).
    */
   if (!vc->in_int_promo_flush &&
       pco_volcanic_sc_lookup(val) < 0) {
      for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
         if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
             (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
            continue;
         if (vc->int_promo[idx].valid || vc->int_sh[idx].valid)
            continue;
         struct pco_volcanic_reg ireg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
         if (vemit_sc_synth_u32_to_reg(vc, cc, ireg, val, 3U)) {
            if (sh_src.bank == PCO_VOLCANIC_BANK_SH &&
                (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
               vc->int_sh[idx].valid = true;
               vc->int_sh[idx].is_imm = true;
               vc->int_sh[idx].sh_idx = sh_src.index;
               vc->int_sh[idx].imm = val;
               vc->int_sh[idx].cc = cc;
               vc->int_sh_lru = (uint8_t)idx;
            }
            *out = ireg;
            return true;
         }
         break;
      }
      for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
         if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
             (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
            continue;
         if (!vint_sh_dead_in_block(vc, idx))
            continue;
         struct pco_volcanic_reg ireg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
         if (vemit_sc_synth_u32_to_reg(vc, cc, ireg, val, 2U)) {
            if (sh_src.bank == PCO_VOLCANIC_BANK_SH &&
                (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
               vc->int_sh[idx].valid = true;
               vc->int_sh[idx].is_imm = true;
               vc->int_sh[idx].sh_idx = sh_src.index;
               vc->int_sh[idx].imm = val;
               vc->int_sh[idx].cc = cc;
               vc->int_sh_lru = (uint8_t)idx;
            } else {
               vc->int_sh[idx].valid = false;
            }
            *out = ireg;
            return true;
         }
         break;
      }
   }
   *out = vemit_alloc_slot(vc);
   return vemit_limm(vc, val, *out);
}

/* Reuse a cached SH register already staged in INTERNAL i0/i1 within the same
 * basic block and compatible execution mask, or stage into an unconflicting iN
 * (preferring an uncached slot before evicting a cached entry).
 * On draw stages, never stall the ALU pipe staging a const_pool SH through
 * INT.IADD — emit an inline CTRL.LIMM into a SLOT instead.
 */
static bool vemit_stage_sh_to_int(struct vemit_ctx *vc,
                                  enum pco_volcanic_cc cc,
                                  struct pco_volcanic_reg sh_src,
                                  struct pco_volcanic_reg avoid0,
                                  struct pco_volcanic_reg avoid1,
                                  struct pco_volcanic_reg *out)
{
   if (vdemote_const_pool_sh(vc, cc, sh_src, avoid0, avoid1, out))
      return true;

   if (sh_src.bank == PCO_VOLCANIC_BANK_SH &&
       (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
      for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
         if (vc->int_sh[idx].valid &&
             !vc->int_sh[idx].is_imm &&
             vc->int_sh[idx].sh_idx == sh_src.index &&
             (vc->int_sh[idx].cc == PCO_VOLCANIC_CC_ALWAYS ||
              vc->int_sh[idx].cc == cc)) {
            vc->int_sh_lru = (uint8_t)idx;
            *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
            return true;
         }
      }
   }

   struct pco_volcanic_reg tmp = vemit_pick_scratch_int(vc, avoid0, avoid1);
   for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
      assert(idx < 2U);
      if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
          (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
         continue;
      if (!vc->int_sh[idx].valid && !vc->int_promo[idx].valid) {
         tmp = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
         break;
      }
   }
   if (!vemit_sh_to_int(vc, cc, tmp, sh_src))
      return false;
   *out = tmp;
   return true;
}

static inline bool vfop_allows_wf_tail_coalesce(const struct pco_volcanic_fop *f)
{
   if (f->fence_set || f->dst1.bank != PCO_VOLCANIC_BANK_NONE)
      return false;
   switch (f->op) {
   case PCO_VOLCANIC_FOP_FMAD:
   case PCO_VOLCANIC_FOP_FMUL:
   case PCO_VOLCANIC_FOP_FADD:
   case PCO_VOLCANIC_FOP_FMOV:
   case PCO_VOLCANIC_FOP_FMOVC:
   case PCO_VOLCANIC_FOP_FMOVC_PRED:
   case PCO_VOLCANIC_FOP_FFRC:
      return f->dst0.bank == PCO_VOLCANIC_BANK_TEMP ||
             f->dst0.bank == PCO_VOLCANIC_BANK_INTERNAL;
   case PCO_VOLCANIC_FOP_FCOMP:
      return f->dst0.bank == PCO_VOLCANIC_BANK_NONE;
   default:
      return false;
   }
}

static bool vfind_cached_int_sh(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                struct pco_volcanic_reg sh_src,
                                struct pco_volcanic_reg *out)
{
   if (sh_src.bank != PCO_VOLCANIC_BANK_SH ||
       (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK))
      return false;
   for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
      if (vc->int_sh[idx].valid &&
          !vc->int_sh[idx].is_imm &&
          vc->int_sh[idx].sh_idx == sh_src.index &&
          (vc->int_sh[idx].cc == PCO_VOLCANIC_CC_ALWAYS ||
           vc->int_sh[idx].cc == cc)) {
         vc->int_sh_lru = (uint8_t)idx;
         *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
         return true;
      }
   }
   return false;
}

static bool vsh_reused_in_fop_window(const struct vemit_ctx *vc,
                                     struct pco_volcanic_reg sh_src)
{
   if (!vc->cur_pco_instr || !vc->cur_pco_instr->parent_block ||
       sh_src.bank != PCO_VOLCANIC_BANK_SH)
      return false;
   const pco_block *blk = vc->cur_pco_instr->parent_block;
   unsigned steps = 0U;
   uint16_t other_sh[2] = { 0U, 0U };
   unsigned n_other = 0U;
   for (const pco_instr *cur = pco_next_instr((pco_instr *)vc->cur_pco_instr);
        cur && cur->parent_block == blk && steps < 48U;
        cur = pco_next_instr((pco_instr *)cur), ++steps) {
      if (pco_op_info[cur->op].type == PCO_OP_TYPE_PSEUDO)
         continue;
      if (pco_op_info[cur->op].has_target_cf_node ||
          (pco_instr_has_end(cur) && pco_instr_get_end(cur)))
         return false;
      if (cur->op == PCO_OP_FMUL || cur->op == PCO_OP_FADD ||
          cur->op == PCO_OP_FMAD || cur->op == PCO_OP_COMP) {
         bool hit = false;
         bool has_other_sh = false;
         bool has_pool_or_imm = false;
         uint16_t nonpool_seen[3];
         unsigned n_nonpool = 0U;
         pco_foreach_instr_src (ps, cur) {
            if (pco_ref_is_reg(*ps) &&
                pco_ref_get_reg_class(*ps) == PCO_REG_CLASS_SHARED) {
               if (ps->val == sh_src.index)
                  hit = true;
               else
                  has_other_sh = true;
               if (vconst_pool_sh_val(vc, pco_vreg(PCO_VOLCANIC_BANK_SH, ps->val), NULL))
                  has_pool_or_imm = true;
               else if (ps->val != sh_src.index && n_nonpool < 3U)
                  nonpool_seen[n_nonpool++] = ps->val;
            } else if (pco_ref_is_imm(*ps)) {
               uint32_t imm = pco_ref_get_imm(*ps);
               if (!pco_volcanic_sc_lookup_fop(imm, true, vc->sc_f16,
                                               NULL, NULL, NULL)) {
                  has_other_sh = true;
                  has_pool_or_imm = true;
               }
            }
         }
         if (hit && has_other_sh)
            return true;
         /* Track distinct colliding non-pool SHs that would evict our 2-way
          * int_sh[0..1] cache before sh_src is reused.
          */
         if (has_pool_or_imm || n_nonpool >= 2U) {
            for (unsigned k = 0U; k < n_nonpool; ++k) {
               bool found = false;
               for (unsigned j = 0U; j < n_other; ++j) {
                  if (other_sh[j] == nonpool_seen[k]) {
                     found = true;
                     break;
                  }
               }
               if (!found) {
                  if (n_other >= 2U)
                     return false;
                  other_sh[n_other++] = nonpool_seen[k];
               }
            }
         }
      }
   }
   return false;
}

static bool vfop_has_free_int_sh(const struct vemit_ctx *vc,
                                 struct pco_volcanic_reg avoid0,
                                 struct pco_volcanic_reg avoid1)
{
   for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
      if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
          (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
         continue;
      if (!vc->int_promo[idx].valid)
         return true;
   }
   return false;
}

static bool vemit_fop(struct vemit_ctx *vc, struct pco_volcanic_fop f)
{
   assert(f.dst0.bank != PCO_VOLCANIC_BANK_INTERNAL || f.dst0.index < 2U);
   assert(f.dst1.bank != PCO_VOLCANIC_BANK_INTERNAL || f.dst1.index < 2U);
   assert(f.src0.bank != PCO_VOLCANIC_BANK_INTERNAL || f.src0.index < 2U);
   assert(f.src1.bank != PCO_VOLCANIC_BANK_INTERNAL || f.src1.index < 2U);
   assert(f.src2.bank != PCO_VOLCANIC_BANK_INTERNAL || f.src2.index < 2U);

   /* Single-BB i0/i1 F32 FOP substitution (before 2-SH staging so
    * vemit_stage_sh_to_int sees live promoted i0/i1 in avoid0/avoid1).
    */
   int orig_src_temp[3] = { -1, -1, -1 };
   if (!vc->in_int_promo_flush &&
       (vc->int_promo[0].valid || vc->int_promo[1].valid)) {
      struct pco_volcanic_reg *srcs[3] = { &f.src0, &f.src1, &f.src2 };
      const enum pco_volcanic_fop_fmt sfmts[3] = { f.src0_fmt, f.src1_fmt, f.src2_fmt };
      for (unsigned i = 0U; i < 3U; ++i) {
         if (srcs[i]->bank != PCO_VOLCANIC_BANK_TEMP)
            continue;
         int pk = vint_promo_find_temp(vc, srcs[i]->index);
         if (pk < 0)
            continue;
         bool cc_ok = (vc->int_promo[pk].cc == f.cc) ||
                      (vc->int_promo[pk].cc == PCO_VOLCANIC_CC_ALWAYS) ||
                      (vc->int_promo[pk].cc == PCO_VOLCANIC_CC_EXEC_MASK &&
                       (f.cc == PCO_VOLCANIC_CC_P0 || f.cc == PCO_VOLCANIC_CC_NOT_P0));
         if (cc_ok && sfmts[i] == PCO_VOLCANIC_FOP_FMT_F32) {
            orig_src_temp[i] = (int)srcs[i]->index;
            *srcs[i] = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)pk);
         } else {
            if (!vemit_flush_int_promo(vc, (uint16_t)pk))
               return false;
         }
      }
      /* If 2 distinct SH operands need staging and both i0 and i1 are held
       * by substituted sources, flush one back to TEMP first.
       */
      bool two_sh =
         (f.src0.bank == PCO_VOLCANIC_BANK_SH && f.src1.bank == PCO_VOLCANIC_BANK_SH &&
          f.src0.index != f.src1.index) ||
         (f.src2.bank == PCO_VOLCANIC_BANK_SH &&
          ((f.src0.bank == PCO_VOLCANIC_BANK_SH && f.src0.index != f.src2.index) ||
           (f.src1.bank == PCO_VOLCANIC_BANK_SH && f.src1.index != f.src2.index)));
      if (two_sh) {
         uint8_t used_mask = 0U;
         for (unsigned i = 0U; i < 3U; ++i) {
            if (srcs[i]->bank == PCO_VOLCANIC_BANK_INTERNAL && srcs[i]->index < 2U)
               used_mask |= 1U << srcs[i]->index;
         }
         if (used_mask == 3U) {
            for (unsigned i = 0U; i < 3U; ++i) {
               if (orig_src_temp[i] >= 0 &&
                   srcs[i]->bank == PCO_VOLCANIC_BANK_INTERNAL) {
                  uint16_t pk = srcs[i]->index;
                  uint16_t rt = (uint16_t)orig_src_temp[i];
                  if (!vemit_flush_int_promo(vc, pk))
                     return false;
                  for (unsigned j = 0U; j < 3U; ++j) {
                     if (orig_src_temp[j] == (int)rt &&
                         srcs[j]->bank == PCO_VOLCANIC_BANK_INTERNAL &&
                         srcs[j]->index == pk)
                        *srcs[j] = pco_vreg(PCO_VOLCANIC_BANK_TEMP, rt);
                  }
                  break;
               }
            }
         }
      }
   }

   /* Avoid reading >= 2 distinct SH shared registers in one FOP instruction.
    * When a draw const_pool SH collides with a non-pool SH (e.g. UBO/desc),
    * demote the const_pool operand to CTRL.LIMM so the non-pool SH stays direct.
    */
   if (f.src0.bank == PCO_VOLCANIC_BANK_SH &&
       f.src1.bank == PCO_VOLCANIC_BANK_SH &&
       f.src0.index != f.src1.index) {
      struct pco_volcanic_reg tmp;
      if (vfind_cached_int_sh(vc, f.cc, f.src0, &tmp) &&
          !(f.src2.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src2.index == tmp.index)) {
         f.src0 = tmp;
      } else if (vfind_cached_int_sh(vc, f.cc, f.src1, &tmp) &&
                 !(f.src2.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src2.index == tmp.index)) {
         f.src1 = tmp;
      } else if (vconst_pool_sh_val(vc, f.src0, NULL) &&
                 !vconst_pool_sh_val(vc, f.src1, NULL)) {
         if (vfop_has_free_int_sh(vc, f.src0, f.src2) &&
             vsh_reused_in_fop_window(vc, f.src1)) {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src1, f.src0, f.src2, &tmp))
               return false;
            f.src1 = tmp;
         } else {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src0, f.src1, f.src2, &tmp))
               return false;
            f.src0 = tmp;
         }
      } else if (vconst_pool_sh_val(vc, f.src1, NULL) &&
                 !vconst_pool_sh_val(vc, f.src0, NULL) &&
                 vfop_has_free_int_sh(vc, f.src1, f.src2) &&
                 vsh_reused_in_fop_window(vc, f.src0)) {
         if (!vemit_stage_sh_to_int(vc, f.cc, f.src0, f.src1, f.src2, &tmp))
            return false;
         f.src0 = tmp;
      } else {
         if (!vemit_stage_sh_to_int(vc, f.cc, f.src1, f.src0, f.src2, &tmp))
            return false;
         f.src1 = tmp;
      }
   }
   if (f.src2.bank == PCO_VOLCANIC_BANK_SH &&
       ((f.src0.bank == PCO_VOLCANIC_BANK_SH && f.src0.index != f.src2.index) ||
        (f.src1.bank == PCO_VOLCANIC_BANK_SH && f.src1.index != f.src2.index))) {
      struct pco_volcanic_reg tmp;
      if (vfind_cached_int_sh(vc, f.cc, f.src2, &tmp) &&
          !(f.src0.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src0.index == tmp.index) &&
          !(f.src1.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src1.index == tmp.index)) {
         f.src2 = tmp;
      } else if (f.src0.bank == PCO_VOLCANIC_BANK_SH && f.src0.index != f.src2.index &&
                 vfind_cached_int_sh(vc, f.cc, f.src0, &tmp) &&
                 !(f.src1.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src1.index == tmp.index)) {
         f.src0 = tmp;
      } else if (f.src1.bank == PCO_VOLCANIC_BANK_SH && f.src1.index != f.src2.index &&
                 vfind_cached_int_sh(vc, f.cc, f.src1, &tmp) &&
                 !(f.src0.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src0.index == tmp.index)) {
         f.src1 = tmp;
      } else if (vconst_pool_sh_val(vc, f.src0, NULL) &&
                 !vconst_pool_sh_val(vc, f.src2, NULL)) {
         if (vfop_has_free_int_sh(vc, f.src0, f.src1) &&
             vsh_reused_in_fop_window(vc, f.src2)) {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src2, f.src0, f.src1, &tmp))
               return false;
            f.src2 = tmp;
         } else {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src0, f.src1, f.src2, &tmp))
               return false;
            f.src0 = tmp;
         }
      } else if (vconst_pool_sh_val(vc, f.src1, NULL) &&
                 !vconst_pool_sh_val(vc, f.src2, NULL)) {
         if (vfop_has_free_int_sh(vc, f.src0, f.src1) &&
             vsh_reused_in_fop_window(vc, f.src2)) {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src2, f.src0, f.src1, &tmp))
               return false;
            f.src2 = tmp;
         } else {
            if (!vemit_stage_sh_to_int(vc, f.cc, f.src1, f.src0, f.src2, &tmp))
               return false;
            f.src1 = tmp;
         }
      } else if (vconst_pool_sh_val(vc, f.src2, NULL) &&
                 f.src0.bank == PCO_VOLCANIC_BANK_SH && f.src0.index != f.src2.index &&
                 !vconst_pool_sh_val(vc, f.src0, NULL) &&
                 vfop_has_free_int_sh(vc, f.src1, f.src2) &&
                 vsh_reused_in_fop_window(vc, f.src0)) {
         if (!vemit_stage_sh_to_int(vc, f.cc, f.src0, f.src1, f.src2, &tmp))
            return false;
         f.src0 = tmp;
      } else if (vconst_pool_sh_val(vc, f.src2, NULL) &&
                 f.src1.bank == PCO_VOLCANIC_BANK_SH && f.src1.index != f.src2.index &&
                 !vconst_pool_sh_val(vc, f.src1, NULL) &&
                 vfop_has_free_int_sh(vc, f.src0, f.src2) &&
                 vsh_reused_in_fop_window(vc, f.src1)) {
         if (!vemit_stage_sh_to_int(vc, f.cc, f.src1, f.src0, f.src2, &tmp))
            return false;
         f.src1 = tmp;
      } else {
         if (!vemit_stage_sh_to_int(vc, f.cc, f.src2, f.src0, f.src1, &tmp))
            return false;
         f.src2 = tmp;
      }
   }
   /* Compact 3-dword F32 FMUL/FMAD to 2 dwords when swapping (src0, src1)
    * moves a >=64 register index out of src1 (Word 2 bit 7) into src0
    * (Word 1 bit 14). Keep src0_neg on the swapped src0 ((-a)*b == (-b)*a in
    * IEEE-754 F32, and Volcanic FOP canonicalizes NaNs). Never shrink 2 dw to
    * 1 dw so 1-dw FOP tail-fence coalescing is undisturbed.
    */
   if ((f.op == PCO_VOLCANIC_FOP_FMUL || f.op == PCO_VOLCANIC_FOP_FMAD) &&
       f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
       f.src0_fmt != PCO_VOLCANIC_FOP_FMT_F16X2 &&
       f.src1_fmt != PCO_VOLCANIC_FOP_FMT_F16X2 &&
       (f.op == PCO_VOLCANIC_FOP_FMUL || f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32) &&
       !f.src0_abs && !f.src0_flr && f.src1_mod == 0U) {
      struct pco_volcanic_fop probe = f;
      probe.sf = PCO_VOLCANIC_SF_0;
      probe.fence_wait = 0U;
      uint32_t probe_w[4];
      unsigned orig_len = pco_volcanic_encode_fop(&probe, probe_w);
      if (orig_len >= 3U) {
         SWAP(probe.src0, probe.src1);
         SWAP(probe.src0_fmt, probe.src1_fmt);
         unsigned swap_len = pco_volcanic_encode_fop(&probe, probe_w);
         if (swap_len >= 2U && swap_len < orig_len) {
            SWAP(f.src0, f.src1);
            SWAP(f.src0_fmt, f.src1_fmt);
         }
      }
   }
   /* Single-BB i0/i1 F32 FOP destination promotion (ONLY i0/i1, assert < 2U). */
   if (!vc->in_int_promo_flush && f.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
       f.dst1.bank == PCO_VOLCANIC_BANK_NONE) {
      int pk = vint_promo_find_temp(vc, f.dst0.index);
      if (pk >= 0) {
         if (f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
             vc->int_promo[pk].cc == f.cc &&
             (f.cc == PCO_VOLCANIC_CC_EXEC_MASK || f.cc == PCO_VOLCANIC_CC_ALWAYS) &&
             vfop_allows_wf_tail_coalesce(&f)) {
            f.dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)pk);
            vc->int_promo[pk].dirty = true;
         } else {
            if (!vemit_flush_int_promo(vc, (uint16_t)pk))
               return false;
         }
      } else if (vc->wf_tail_enabled &&
                 f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
                 (f.cc == PCO_VOLCANIC_CC_EXEC_MASK || f.cc == PCO_VOLCANIC_CC_ALWAYS) &&
                 vfop_allows_wf_tail_coalesce(&f) &&
                 vint_promo_worth_promoting(vc->cur_pco_instr, f.dst0.index)) {
         /* Pick only a completely idle i0/i1 slot (never evict another
          * promoted temp or a live SH cache entry).
          */
         for (uint16_t k = 0U; k < 2U; ++k) {
            assert(k < 2U);
            if (!vc->int_promo[k].valid && !vc->int_sh[k].valid &&
                !(f.src0.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src0.index == k) &&
                !(f.src1.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src1.index == k) &&
                !(f.src2.bank == PCO_VOLCANIC_BANK_INTERNAL && f.src2.index == k)) {
               vc->int_promo[k].valid = true;
               vc->int_promo[k].dirty = true;
               vc->int_promo[k].temp_idx = f.dst0.index;
               vc->int_promo[k].cc = f.cc;
               f.dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, k);
               break;
            }
         }
      }
   }

   bool prod = vemit_reg_needs_wf(f.dst0) ||
               f.op == PCO_VOLCANIC_FOP_FCOMP ||
               vemit_reg_needs_wf(f.dst1);
   const struct vwf_access access = {
      .src = { VWF_REG(f.src0), VWF_REG(f.src1), VWF_REG(f.src2),
               VWF_REG(f.op == PCO_VOLCANIC_FOP_FMOVC_PRED ? VWF_P0 : pco_vreg_none()) },
      .dst = { VWF_REG(f.dst0), VWF_REG(f.dst1),
               VWF_REG(f.op == PCO_VOLCANIC_FOP_FCOMP ? VWF_P0 : pco_vreg_none()) },
   };
   const struct vbit_pos *tail_bits =
      vc->wf_tail_enabled && vfop_allows_wf_tail_coalesce(&f)
         ? fop_sf_bits : NULL;
   /* Only allow dependent FOP->FOP coalescing on Gate-0-verified full-32-bit
    * formats (F32, F16X2) and FCOMP; keep F16_LO/F16_HI partial writes fenced.
    */
   const bool fop_dep_ok =
      f.op == PCO_VOLCANIC_FOP_FCOMP ||
      f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 ||
      f.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2;
   vc->fop_dep_tail_ok = fop_dep_ok;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, f.cc, &access, prod, true, false, 0, tail_bits,
                        &f.fence_wait, &prod_wf)) {
      vc->fop_dep_tail_ok = false;
      return false;
   }
   vc->fop_dep_tail_ok = false;
   f.sf = prod_wf ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   vc->shader->data.volcanic.fop_waits += f.fence_wait != 0;
   if (vc->wf_tail_enabled && f.fence_wait && f.op == PCO_VOLCANIC_FOP_FMAD &&
       f.src0_fmt != PCO_VOLCANIC_FOP_FMT_F32 &&
       f.src1_fmt != PCO_VOLCANIC_FOP_FMT_F32)
      vc->shader->data.volcanic.tile_fmad_waits++;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_fop(&f, w);
   if (!vc->ld_batch_count || !vc->dma_ld_defer_wait) {
      if (!vemit_flush_ld_batch_d0(vc))
         return false;
   } else {
      const struct pco_volcanic_reg fop_srcs[4] = { f.src0, f.src1, f.src2, pco_vreg_none() };
      if (!vemit_batch_alu(vc, f.cc, f.dst0, fop_srcs) ||
          (f.dst1.bank != PCO_VOLCANIC_BANK_NONE &&
           !vemit_batch_alu(vc, f.cc, f.dst1, fop_srcs)))
         return false;
   }
   vemit_wf_set_tail(vc, tail_bits, f.cc, len, prod_wf, fop_dep_ok);
   return vemit_append_packet(vc, w, len);
}

static bool vemit_drain_desched_conflict(struct vemit_ctx *vc, uint8_t sf);
static bool vemit_try_rename_w0_to_w1(struct vemit_ctx *vc);

/* Prepare a D0-fenced instruction: rename an active W0 ALU chain to W1 before
 * draining async D0 ops whenever !d0_waited_wf1, so the CTRL.NOP D0 drain does
 * not break chain recovery and force a second W0 CTRL.NOP. If W0 cannot be
 * renamed (e.g. a FOP W2->sf0 chained across an async SMP), drain both W0 and
 * D0 in a single CTRL.NOP (fence_wait=1, fence_set=1).
 */
static bool vemit_prepare_desched_d0(struct vemit_ctx *vc,
                                     bool drain_uvsw_d0,
                                     bool can_rename)
{
   if (can_rename && (!drain_uvsw_d0 || !vc->uvsw_d0_pending || !vc->d0_waited_wf1))
      vemit_try_rename_w0_to_w1(vc);
   if (drain_uvsw_d0 && vc->uvsw_d0_pending) {
      if (can_rename && vc->active_wf == 1U && !vc->d0_waited_wf1 &&
          !vc->wf0_from_mov_d0 && vc->wf_batch_limit) {
         vc->shader->data.volcanic.ctrl_nops++;
         uint32_t words[4];
         unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = 1U,
            .fence_set = 1U,
         }, words);
         vemit_clear_wait(vc, 1U);
         vemit_clear_slot_ctrl_fence(vc, 1U);
         vc->wf_tail.fence = 0;
         vemit_clear_d0_state(vc);
         return vemit_append_words(vc, words, len);
      }
      if (!vemit_drain_uvsw_d0(vc))
         return false;
   }
   if (can_rename && vc->active_wf == 1U)
      vemit_try_rename_w0_to_w1(vc);
   return true;
}

static bool vemit_af32(struct vemit_ctx *vc, struct pco_volcanic_af32 a)
{
   /* ISA_AF32 is strictly Desched-Fenced (identical to DMA.LD): only D0
    * (PCO_VOLCANIC_SF_1) is legal, paired with fence_set=1 (self-desched wait
    * on D0) and active_wf=0 (consumer fw=0). When no async D0 op (including
    * UVSW_WRITE) conflicts with AF32's operands, let AF32's own D0 fence_set=1
    * drain it.
    */
   const struct vwf_access access = {
      .src = { VWF_REG(a.src) }, .dst = { VWF_REG(a.dst) },
   };
   const bool drain_d0 = vc->uvsw_d0_pending &&
                         (!vc->wf_batch_limit ||
                          vemit_uvsw_d0_conflict(vc, &access));
   if (!vemit_prepare_desched_d0(vc, drain_d0, !a.fence_wait))
      return false;
   if (!vc->wf_batch_limit && !vemit_drain_desched_conflict(vc, 1U))
      return false;
   const bool had_d0_waited_wf1 = vc->d0_waited_wf1;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, a.cc, &access, false, false, false, 1, NULL,
                        &a.fence_wait, &prod_wf))
      return false;
   a.sf = PCO_VOLCANIC_SF_1;
   a.fence_set = 1U;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_af32(&a, w);
   if (!vemit_append_words(vc, w, len))
      return false;
   if (vc->uvsw_d0_pending) {
      if (had_d0_waited_wf1)
         vemit_clear_slot_ctrl_fence(vc, 2U);
      vemit_clear_d0_state(vc);
   }
   return true;
}

static bool vemit_int(struct vemit_ctx *vc, struct pco_volcanic_int i)
{
   /* Avoid reading >= 2 distinct SH shared registers in one ISA_INT instruction. */
   if (i.src0.bank == PCO_VOLCANIC_BANK_SH &&
       i.src1.bank == PCO_VOLCANIC_BANK_SH &&
       i.src0.index != i.src1.index) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, i.cc, i.src0, i.src1, i.src2, &tmp))
         return false;
      i.src0 = tmp;
   }
   /* Shipping DXT-48-1536 32-bit ISA_INT writing TEMP never reads SH directly
    * in src1 (breaks IMAD/MIN/MAX address math on silicon). Stage SH into
    * INTERNAL via shipping INT.IADD iN = sc0 + shM first.
    */
   if (i.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
       i.src1.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, i.cc, i.src1, i.src0, i.src2, &tmp))
         return false;
      i.src1 = tmp;
   }
   /* Compact 3+ dword 32-bit ISA_INT encodings without changing semantics:
    * - ADD commutes (src0, src1).
    * - MUL (src0 * src2) and MAD (src0 * src2 + src1) commute (src0, src2);
    *   never swap (src0, src1) on MUL/MAD. Respect USC_INT_TEMP_WITH_SRC2_TEMP
    *   so swapping never places a TEMP into src2 alongside another TEMP in
    *   src0 or (for MAD) src1.
    */
   if (i.op == PCO_VOLCANIC_INT_TEST_NONE &&
       i.alu_mode == PCO_VOLCANIC_INT_MODE_ALU &&
       i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
       (i.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
        i.dst_fmt == PCO_VOLCANIC_INT_FMT_S32) &&
       i.src0_fmt == i.src1_fmt &&
       (i.src0_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
        i.src0_fmt == PCO_VOLCANIC_INT_FMT_S32) &&
       i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
       i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel &&
       i.movc == 0U && i.sub_mode == 0U &&
       !i.src0_neg && !i.src1_neg && !i.src0_abs && !i.src1_abs &&
       i.src0_elem == 0U && i.src1_elem == 0U &&
       !(i.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
         i.src0.bank == PCO_VOLCANIC_BANK_SH) &&
       i.src0.bank != PCO_VOLCANIC_BANK_SH &&
       i.src1.bank != PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_int probe = i;
      probe.sf = PCO_VOLCANIC_SF_NONE;
      probe.fence_wait = 0U;
      uint32_t probe_w[4];
      unsigned orig_len = pco_volcanic_encode_int(&probe, probe_w);
      if (orig_len >= 3U) {
         SWAP(probe.src0, probe.src1);
         unsigned swap_len = pco_volcanic_encode_int(&probe, probe_w);
         if (swap_len >= 2U && swap_len < orig_len)
            SWAP(i.src0, i.src1);
      }
   } else if (i.op == PCO_VOLCANIC_INT_TEST_NONE &&
              i.alu_mode == PCO_VOLCANIC_INT_MODE_ALU &&
              (i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL ||
               i.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
              (i.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
               i.dst_fmt == PCO_VOLCANIC_INT_FMT_S32) &&
              i.src0_fmt == i.src2_fmt &&
              (i.src0_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
               i.src0_fmt == PCO_VOLCANIC_INT_FMT_S32) &&
              i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
              i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel &&
              i.movc == 0U && i.sub_mode == 0U &&
              !i.src0_neg && !i.src2_neg && !i.src0_abs && !i.src2_abs &&
              i.src0_elem == 0U && i.src2_elem == 0U &&
              i.src0.bank != PCO_VOLCANIC_BANK_SH &&
              i.src2.bank != PCO_VOLCANIC_BANK_SH &&
              !(i.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                i.src2.bank == PCO_VOLCANIC_BANK_SC) &&
              !(i.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                (i.src2.bank == PCO_VOLCANIC_BANK_TEMP ||
                 i.src1.bank == PCO_VOLCANIC_BANK_TEMP))) {
      struct pco_volcanic_int probe = i;
      probe.sf = PCO_VOLCANIC_SF_NONE;
      probe.fence_wait = 0U;
      uint32_t probe_w[4];
      unsigned orig_len = pco_volcanic_encode_int(&probe, probe_w);
      if (orig_len >= 3U) {
         SWAP(probe.src0, probe.src2);
         unsigned swap_len = pco_volcanic_encode_int(&probe, probe_w);
         if (swap_len >= 2U && swap_len < orig_len)
            SWAP(i.src0, i.src2);
      }
   }
   bool prod = vemit_reg_needs_wf(i.dst0) || i.pred_out_en ||
               i.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST ||
               vemit_reg_needs_wf(i.dst1);
   const struct vwf_access access = {
      .src = { { i.src0, 1 + (i.src0_fmt >= PCO_VOLCANIC_INT_FMT_U64) },
               { i.src1, 1 + (i.src1_fmt >= PCO_VOLCANIC_INT_FMT_U64) },
               { i.src2, 1 + (i.src2_fmt >= PCO_VOLCANIC_INT_FMT_U64) },
               { i.src3, 1 + (i.src3_fmt >= PCO_VOLCANIC_INT_FMT_U64) },
               VWF_REG(i.movc || i.carry_sel ? VWF_P0 : pco_vreg_none()) },
      .dst = { { i.dst0, i.dest_mask ? 1 + (i.dst_fmt >= PCO_VOLCANIC_INT_FMT_U64) : 0 },
               VWF_REG(i.dst1), VWF_REG(i.pred_out_en ? VWF_P0 : pco_vreg_none()) },
   };
   const struct vbit_pos *tail_bits = vc->wf_tail_enabled && !i.fence_set && i.dest_mask &&
      (i.dst0.bank == PCO_VOLCANIC_BANK_TEMP ||
       i.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL) &&
      i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
      !i.pred_out_en && (i.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
                         i.dst_fmt == PCO_VOLCANIC_INT_FMT_S32) ? int_sf_bits : NULL;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, i.cc, &access, prod, true, false, 0, tail_bits,
                        &i.fence_wait, &prod_wf))
      return false;
   i.sf = prod_wf ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_int(&i, w);
   if (i.pred_out_en || i.dst1.bank != PCO_VOLCANIC_BANK_NONE ||
       i.dst_fmt >= PCO_VOLCANIC_INT_FMT_U64 || i.src0_fmt >= PCO_VOLCANIC_INT_FMT_U64 ||
       i.src1_fmt >= PCO_VOLCANIC_INT_FMT_U64 || i.src2_fmt >= PCO_VOLCANIC_INT_FMT_U64 ||
       i.src3_fmt >= PCO_VOLCANIC_INT_FMT_U64) {
      if (!vemit_flush_ld_batch_d0(vc))
         return false;
   } else if (!vemit_batch_alu(vc, i.cc, i.dst0,
                               (struct pco_volcanic_reg[]){ i.src0, i.src1, i.src2, i.src3 })) {
      return false;
   }
   vemit_wf_set_tail(vc, tail_bits, i.cc, len, prod_wf, false);
   return vemit_append_packet(vc, w, len);
}

static bool vemit_alloc_scratch_temp(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg *out);

static bool vemit_bit(struct vemit_ctx *vc, struct pco_volcanic_bit b)
{
   /* Shipping DXT-48-1536 BIT_LUT16 writing TEMP never reads SH directly in
    * src0 (0/3,657 shipping); stage SH sources into INTERNAL via shipping
    * INT.IADD iN = sc0 + shM first.
    */
   if (b.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
       b.src0.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, b.cc, b.src0, b.src1, b.src2, &tmp))
         return false;
      b.src0 = tmp;
   }
   /* Post-LUT shifts (sh_c != 0) must not read INTERNAL in src0. */
   if (b.sh_c != 0U && b.src0.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) ||
          !vemit_bit_mov(vc, b.cc, tmp, b.src0))
         return false;
      b.src0 = tmp;
   }
   if (b.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
       b.src1.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, b.cc, b.src1, b.src0, b.src2, &tmp))
         return false;
      b.src1 = tmp;
   }
   /* Avoid reading >= 2 distinct SH shared registers in one BIT instruction.
    * When a draw const_pool SH collides with a non-pool SH, prefer demoting
    * the const_pool operand to CTRL.LIMM so the non-pool SH stays direct.
    */
   if (b.src0.bank == PCO_VOLCANIC_BANK_SH &&
       b.src1.bank == PCO_VOLCANIC_BANK_SH &&
       b.src0.index != b.src1.index) {
      struct pco_volcanic_reg tmp;
      if (vconst_pool_sh_val(vc, b.src0, NULL) &&
          !vconst_pool_sh_val(vc, b.src1, NULL)) {
         if (!vemit_stage_sh_to_int(vc, b.cc, b.src0, b.src1, b.src2, &tmp))
            return false;
         b.src0 = tmp;
      } else {
         if (!vemit_stage_sh_to_int(vc, b.cc, b.src1, b.src0, b.src2, &tmp))
            return false;
         b.src1 = tmp;
      }
   }
   if (b.src2.bank == PCO_VOLCANIC_BANK_SH &&
       ((b.src0.bank == PCO_VOLCANIC_BANK_SH && b.src0.index != b.src2.index) ||
        (b.src1.bank == PCO_VOLCANIC_BANK_SH && b.src1.index != b.src2.index))) {
      struct pco_volcanic_reg tmp;
      if (vconst_pool_sh_val(vc, b.src2, NULL)) {
         if (!vdemote_const_pool_sh(vc, b.cc, b.src2, b.src0, b.src1, &tmp))
            return false;
      } else {
         tmp = vemit_pick_scratch_int(vc, b.src0, b.src1);
         if (!vemit_bit_mov(vc, b.cc, tmp, b.src2))
            return false;
      }
      b.src2 = tmp;
   }
   /* Compact 2-input BIT_LUT16 encoding:
    *  1) Rewrite NOT (XNOR with 0 -> lut=0x9999, always 4 dwords because
    *     bit38_lut_bits[0] lives in Word 3) as XOR with SC[36] (0xffffffff ->
    *     lut=0x6666, 2-3 dwords).
    *  2) For any 2-input LUT, swap (src0, src1) and permute the truth table
    *     when the swapped order elides trailing word(s) (src0 bits 4..6 live
    *     in Word 1 whereas src1 bits 4..7 spill into Words 2..3).
    */
   if (b.mask_en && b.mask_mode == 0U && b.tst_op0 == 2U && b.src_sel == 3U &&
       b.sft1_mode == 0U && b.sft2_mode == 0U && b.sh_c == 0U && !b.cnt_en &&
       !b.flag60 && !b.flag78 && !b.flag7c && b.tst_op1 == 0U &&
       b.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
       b.src2.bank == PCO_VOLCANIC_BANK_SC && b.src2.index == 0U &&
       b.src3.bank == PCO_VOLCANIC_BANK_SC && b.src3.index == 0U) {
      if (b.lut == 0x9999U) {
         if (b.src1.bank == PCO_VOLCANIC_BANK_SC && b.src1.index == 0U &&
             b.src0.bank != PCO_VOLCANIC_BANK_SC) {
            b.lut = 0x6666U;
            b.src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 36U);
         } else if (b.src0.bank == PCO_VOLCANIC_BANK_SC && b.src0.index == 0U &&
                    b.src1.bank != PCO_VOLCANIC_BANK_SC) {
            b.lut = 0x6666U;
            b.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 36U);
         }
      } else if (b.lut == 0x5555U &&
                 b.src1.bank == PCO_VOLCANIC_BANK_SC && b.src1.index == 0U) {
         /* Rewrite NOT (~src0, lut=0x5555 -> 4 dw due to lut[0] in Word 3) as
          * XOR(src0, SC[36]=0xffffffff, lut=0x6666 -> 2-3 dw after in2 norm).
          */
         b.lut = 0x6666U;
         b.src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 36U);
      } else if (b.lut == 0x3333U &&
                 b.src0.bank == PCO_VOLCANIC_BANK_SC && b.src0.index == 0U) {
         b.lut = 0x6666U;
         b.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 36U);
      }
      if (b.src0.bank != PCO_VOLCANIC_BANK_SH &&
          b.src1.bank != PCO_VOLCANIC_BANK_SH &&
          (b.lut & 0x000fU) * 0x1111U == b.lut) {
         struct pco_volcanic_bit probe = b;
         probe.sf = PCO_VOLCANIC_SF_0;
         probe.fence_wait = 0U;
         uint32_t probe_w[4];
         unsigned orig_len = pco_volcanic_encode_bit(&probe, probe_w);
         SWAP(probe.src0, probe.src1);
         probe.lut = (uint16_t)(((probe.lut & 0x2222U) << 1) |
                                ((probe.lut & 0x4444U) >> 1) |
                                (probe.lut & 0x9999U));
         unsigned swap_len = pco_volcanic_encode_bit(&probe, probe_w);
         if (orig_len && swap_len && swap_len < orig_len) {
            SWAP(b.src0, b.src1);
            b.lut = probe.lut;
         }
      }
   }
   bool prod = vemit_reg_needs_wf(b.dst0) ||
               b.dst1.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST ||
               vemit_reg_needs_wf(b.dst1);
   const struct vwf_access access = {
      .src = { VWF_REG(b.src0), VWF_REG(b.src1), VWF_REG(b.src2), VWF_REG(b.src3),
               VWF_REG(pco_vreg_none()) },
      .dst = { VWF_REG(b.dst0), VWF_REG(b.dst1) },
   };
   /* Restrict BIT_LUT16 wf_tail coalescing to unshifted, unmasked ops:
    * coalescing >=3 shifted/masked BIT_LUT16 ops onto one fence corrupts
    * output on Volcanic compute silicon.
    */
   const struct vbit_pos *tail_bits = vc->wf_tail_enabled && !b.fence_set &&
      (b.dst0.bank == PCO_VOLCANIC_BANK_TEMP ||
       b.dst0.bank == PCO_VOLCANIC_BANK_INTERNAL) &&
      b.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
      b.sh_c == 0U && b.mask_mode == 0U &&
      b.src_sel == 3U && b.sft2_mode == 0U
      ? bit38_sf_bits : NULL;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, b.cc, &access, prod, true, false, 0, tail_bits,
                        &b.fence_wait, &prod_wf))
      return false;
   b.sf = prod_wf ? vemit_wf_to_std_sf(prod_wf) : PCO_VOLCANIC_SF_NONE;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_bit(&b, w);
   if (b.dst1.bank != PCO_VOLCANIC_BANK_NONE ||
       b.dst0.bank == PCO_VOLCANIC_BANK_BIT_PRED_DST) {
      if (!vemit_flush_ld_batch_d0(vc))
         return false;
   } else if (!vemit_batch_alu(vc, b.cc, b.dst0,
                               (struct pco_volcanic_reg[]){ b.src0, b.src1, b.src2, b.src3 })) {
      return false;
   }
   vemit_wf_set_tail(vc, tail_bits, b.cc, len, prod_wf, false);
   return vemit_append_packet(vc, w, len);
}

/* Volcanic Non-ISA restriction (Error 395 / USC_DESCHED_FENCE_SELF_WAIT):
 * A Desched-Fence instruction (sf in {1=D0, 2=D1, 3=D2}, sf_num = sf - 1)
 * MUST NOT wait on its own fence (((fence_wait >> sf_num) & 1) != 0).
 * When active_wf collides with sf_num, drain active_wf via CTRL.NOP fw first
 * so the Desched-Fence instruction emits with fw=0 and zero RAW hazard.
 */
static bool vemit_drain_desched_conflict(struct vemit_ctx *vc, uint8_t sf)
{
   if (sf >= 1U && sf <= 3U && vc->active_wf != 0U) {
      const uint8_t sf_num = sf - 1U;
      if (((vc->active_wf >> sf_num) & 1U) != 0U) {
         struct pco_volcanic_ctrl nop = {
            .op = PCO_VOLCANIC_CTRL_NOP,
         };
         return vemit_ctrl(vc, nop);
      }
   }
   return true;
}

static bool vemit_mov_ex(struct vemit_ctx *vc, struct pco_volcanic_mov m,
                         unsigned src_count_override, unsigned dst_count_override)
{
   bool is_wf = (m.sf == 4U || m.sf == 5U);
   const bool can_rename = !m.fence_wait &&
      (vc->shader->stage != MESA_SHADER_COMPUTE ||
       m.mov_mode == PCO_VOLCANIC_MOV_NORMAL);
   if (!is_wf && m.sf == 1U &&
       !vemit_prepare_desched_d0(vc, true, can_rename))
      return false;
   if (!vc->wf_batch_limit && !is_wf && !vemit_drain_desched_conflict(vc, m.sf))
      return false;
   const unsigned count = m.idx_mod.bank == PCO_VOLCANIC_BANK_IMM ?
      MAX2(m.idx_mod.index, 1) : 256;
   unsigned src_count = src_count_override ? src_count_override : count;
   unsigned dst_count = dst_count_override ? dst_count_override : count;
   if (m.mov_mode == PCO_VOLCANIC_MOV_NORMAL &&
       m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM) {
      if (m.idx_addr.index == 70 || m.idx_addr.index == 78) {
         if (!src_count_override)
            src_count = DIV_ROUND_UP(count, 4);
         if (vreg_overlap(m.src, src_count, m.dst, dst_count))
            return false;
      } else if (!src_count_override && m.idx_addr.index == 6) {
         src_count = DIV_ROUND_UP(count, 2);
      }
   }
   const bool store = m.mov_mode == PCO_VOLCANIC_MOV_STMOV;
   const bool load = m.mov_mode == PCO_VOLCANIC_MOV_LDMOV;
   const struct vwf_access access = {
      .src = { { m.src, load && m.cs_mem_en ? 0 : src_count }, VWF_REG(m.bst_len),
               VWF_REG(m.conv_fmt), VWF_REG(m.idx_addr), VWF_REG(m.idx_mod) },
      .dst = { { m.dst, store && m.cs_mem_en ? 0 : dst_count } },
   };
   const bool is_upck_mov =
      m.mov_mode == PCO_VOLCANIC_MOV_NORMAL &&
      m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
      (m.idx_addr.index == 6U || m.idx_addr.index == 70U ||
       m.idx_addr.index == 78U || m.idx_addr.index == 82U ||
       m.idx_addr.index == 90U || m.idx_addr.index == 93U ||
       m.idx_addr.index == 95U);
   /* Compute MOV(UPCK) packets with sf=0 inside a wf_tail-coalesced run are not
    * ordered under the tail packet's sf4/sf5 fence on Volcanic compute silicon,
    * causing non-deterministic read races in consuming FOP waves. Keep each
    * compute MOV(UPCK) individually fenced.
    */
   const bool mov_tail_ok =
      vc->wf_tail_enabled && is_wf && !store && !load && !is_upck_mov &&
      m.mov_mode == PCO_VOLCANIC_MOV_NORMAL && !m.fence_set &&
      vc->shader->stage == MESA_SHADER_COMPUTE;
   const struct vbit_pos *tail_bits = mov_tail_ok ? mov_sf_bits : NULL;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, m.cc, &access, is_wf, false, store, is_wf ? 0 : m.sf,
                        tail_bits, &m.fence_wait, &prod_wf))
      return false;
   if (is_wf) {
      m.sf = prod_wf ? vemit_wf_to_dma_sf(prod_wf) : 0U;
      if (!store || !vc->wf_batch_limit)
         m.fence_set = 0U;
      if (m.mov_mode == PCO_VOLCANIC_MOV_NORMAL &&
          m.idx_addr.bank == PCO_VOLCANIC_BANK_IMM &&
          (m.idx_addr.index == 6U || m.idx_addr.index == 70U ||
           m.idx_addr.index == 78U || m.idx_addr.index == 82U ||
           m.idx_addr.index == 90U || m.idx_addr.index == 93U ||
           m.idx_addr.index == 95U) && prod_wf &&
          vc->shader->stage == MESA_SHADER_COMPUTE)
         vc->mov_upck_wf = prod_wf;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_mov(&m, w);
   if (m.mov_mode == PCO_VOLCANIC_MOV_NORMAL && vc->dma_ld_defer_wait && vc->ld_batch_count) {
      for (unsigned i = 0; i < vc->ld_batch_count; ++i) {
         const struct pco_volcanic_dma *ld = &vc->ld_batch[i];
         unsigned ld_cnt = vdma_ld_dwords(ld);
         if (ld->cc != m.cc || vdma_ld_reads_overlap(ld, m.dst, dst_count) ||
             vreg_overlap(ld->dst, ld_cnt, m.dst, dst_count) ||
             vreg_overlap(ld->dst, ld_cnt, m.src, src_count)) {
            if (!vemit_flush_ld_batch_d0(vc))
               return false;
            break;
         }
      }
      if (vc->ld_batch_count && !vc->ld_batch_deferred_active &&
          vemit_ld_batch_has_alu_window(vc)) {
         uint32_t *words = vc->dwords.data;
         words[vc->ld_batch_tail] &= ~(1U << DMA_FENCE_SET_SHIFT);
         vc->ld_batch_deferred_active = true;
      }
   } else if (!vemit_flush_ld_batch_d0(vc)) {
      return false;
   }
   if (tail_bits)
      vemit_wf_set_tail(vc, tail_bits, m.cc, len, prod_wf, false);
   return vemit_append_packet(vc, w, len);
}

static bool vemit_mov(struct vemit_ctx *vc, struct pco_volcanic_mov m)
{
   return vemit_mov_ex(vc, m, 0U, 0U);
}

/* Keep the wait on the current tail until a later independent load can
 * take over. The emitted stream therefore always drains at its last load
 * before a hazard, even if independent address ALU follows that load.
 */
static bool vemit_batch_load(struct vemit_ctx *vc, const struct pco_volcanic_dma *ld)
{
   if (vc->ld_batch_count == ARRAY_SIZE(vc->ld_batch) ||
       (ld->burst_bytes.index == 12U && !vc->ld_block_unguarded &&
        !(vc->batch_xyz && vc->dma_ld_batch &&
          vc->shader->stage == MESA_SHADER_COMPUTE))) {
      if (!vemit_flush_ld_batch_d0(vc))
         return false;
   }
   unsigned batch_bytes = ld->burst_bytes.index;
   for (unsigned i = 0; i < vc->ld_batch_count; ++i) {
      const struct pco_volcanic_dma *prev = &vc->ld_batch[i];
      unsigned count = vdma_ld_dwords(ld);
      unsigned prev_count = vdma_ld_dwords(prev);
      batch_bytes += prev->burst_bytes.index;
      if (prev->cc != ld->cc ||
          (vc->dma_batch_max_bytes && batch_bytes > vc->dma_batch_max_bytes) ||
          vreg_overlap(prev->dst, prev_count, ld->dst, count) ||
          vdma_ld_reads_overlap(prev, ld->dst, count) ||
          vdma_ld_reads_overlap(ld, prev->dst, prev_count)) {
         if (!vemit_flush_ld_batch_d0(vc))
            return false;
         break;
      }
   }
   if (vc->ld_batch_count) {
      if (!vc->ld_batch_deferred_active) {
         uint32_t *words = vc->dwords.data;
         words[vc->ld_batch_tail] &= ~(1U << DMA_FENCE_SET_SHIFT);
      }
      vc->ld_batch_deferred_active = false;
      vc->shader->data.volcanic.dma_load_waits--;
      if (vc->ld_batch[vc->ld_batch_count - 1].burst_bytes.index == 12U ||
          ld->burst_bytes.index == 12U)
         vc->shader->data.volcanic.batched_xyz_loads++;
   }
   vc->ld_batch_tail = vemit_cur_dword(vc);
   vc->ld_batch[vc->ld_batch_count++] = *ld;
   return true;
}

static bool vemit_can_batch_load(const struct vemit_ctx *vc,
                                 const struct pco_volcanic_dma *d)
{
   return (vc->dma_ld_batch ||
           ((vc->shader->stage == MESA_SHADER_VERTEX ||
             vc->shader->stage == MESA_SHADER_FRAGMENT) &&
            vc->ld_block_unguarded)) &&
          d->op == PCO_VOLCANIC_DMA_LD &&
      d->sf == 1U && d->fence_set == 1U && d->cc == PCO_VOLCANIC_CC_EXEC_MASK &&
      d->dst.bank == PCO_VOLCANIC_BANK_TEMP && !d->cache_bypass && !d->cache_coherent &&
      d->addr_base.bank == PCO_VOLCANIC_BANK_SH &&
      d->stride_src.bank == PCO_VOLCANIC_BANK_IMM && d->stride_src.index == 1U &&
      d->elem_count.bank == PCO_VOLCANIC_BANK_IMM && d->elem_count.index == 1U &&
      d->burst_bytes.bank == PCO_VOLCANIC_BANK_IMM &&
      (d->burst_bytes.index != 12U ||
       (vc->batch_xyz && d->addr_off.bank == PCO_VOLCANIC_BANK_TEMP)) &&
      d->burst_bytes.index % 4U == 0;
}

static void vemit_bump_dword_offsets(struct vemit_ctx *vc, unsigned after)
{
   util_dynarray_foreach (&vc->block_offsets, struct vnode_offset, e) {
      if (e->dword_offset > after)
         e->dword_offset++;
   }
   util_dynarray_foreach (&vc->instr_offsets, struct vnode_offset, e) {
      if (e->dword_offset > after)
         e->dword_offset++;
   }
   util_dynarray_foreach (&vc->br_patches, struct vbr_patch, p) {
      if (p->br_dword > after)
         p->br_dword++;
   }
   if (vc->wf_tail.fence) {
      if (vc->wf_tail.offset > after)
         vc->wf_tail.offset++;
      if (vc->wf_tail.end > after)
         vc->wf_tail.end++;
   }
   if (vc->wf_chain_start != UINT32_MAX && vc->wf_chain_start > after)
      vc->wf_chain_start++;
   if (vc->has_last_psb_wr && vc->last_psb_wr_dword > after)
      vc->last_psb_wr_dword++;
}

static bool vemit_insert_dword_after(struct vemit_ctx *vc, unsigned pos,
                                     uint32_t word)
{
   unsigned n = vemit_cur_dword(vc);
   if (pos >= n || !util_dynarray_grow(&vc->dwords, uint32_t, 1))
      return false;

   uint32_t *words = vc->dwords.data;
   memmove(&words[pos + 2U], &words[pos + 1U],
           (n - pos - 1U) * sizeof(*words));
   words[pos + 1U] = word;
   vemit_bump_dword_offsets(vc, pos);
   return true;
}

/* 1-dw FOP can signal W0, but the W1 SF bit lives on word 1. Expand those
 * packets before an in-place W0->W1 rewrite.
 */
static bool vemit_expand_1dw_fop_chain(struct vemit_ctx *vc)
{
   uint32_t def[4];
   pco_volcanic_family_defaults(PCO_VOLCANIC_FAM_FOP, def);

   for (unsigned pos = vc->wf_chain_start; pos < vemit_cur_dword(vc);) {
      uint32_t *words = vc->dwords.data;
      unsigned end = vemit_cur_dword(vc);
      unsigned len = pco_volcanic_packet_len(&words[pos], end - pos);
      if (!len)
         return false;
      if (pco_volcanic_classify_w0(words[pos]) == PCO_VOLCANIC_FAM_FOP &&
          len == 1U) {
         words[pos] &= PCO_VOLCANIC_PAYLOAD_MASK;
         if (!vemit_insert_dword_after(vc, pos,
                                       def[1] | PCO_VOLCANIC_EOI_BIT))
            return false;
         pos += 2U;
      } else {
         pos += len;
      }
   }
   return true;
}

/* A tail1 dependency chain can exchange W0 and W1 from its first
 * producer with fw=0. Require the whole chain to be in this block and
 * to contain only packets whose fence fields can be changed in place.
 */
static bool vemit_rename_wf_chain(struct vemit_ctx *vc, bool rewrite)
{
   static const struct vbit_pos cond_sf[] = { {0, 8}, {1, 4}, {1, 5} };
   static const struct vbit_pos cond_fw[] = { {0, 9}, {0, 11} };
   static const struct vbit_pos dma_sf[] = { {0, 8}, {0, 9}, {0, 10} };
   static const struct vbit_pos dma_fw[] = { {0, 14}, {0, 15} };
   uint32_t *words = vc->dwords.data;
   unsigned end = vemit_cur_dword(vc);
   unsigned live = 0;

   for (unsigned pos = vc->wf_chain_start; pos < end;) {
      uint32_t *packet = &words[pos];
      unsigned len = pco_volcanic_packet_len(packet, end - pos);
      if (!len)
         return false;
      enum pco_volcanic_family family = pco_volcanic_classify_w0(*packet);
      const struct vbit_pos *sf, *fw;
      unsigned w0, w1, sf_count = 2;
      bool store = false;
      switch (family) {
      case PCO_VOLCANIC_FAM_FOP:
         sf = fop_sf_bits;
         fw = fop_fwait_bits;
         w0 = sf_encode_fop(PCO_VOLCANIC_SF_0);
         w1 = sf_encode_fop(PCO_VOLCANIC_SF_ALT);
         break;
      case PCO_VOLCANIC_FAM_INT:
         sf = int_sf_bits;
         fw = int_fwait_bits;
         w0 = sf_encode_std(PCO_VOLCANIC_SF_0);
         w1 = sf_encode_std(PCO_VOLCANIC_SF_ALT);
         break;
      case PCO_VOLCANIC_FAM_BIT_LUT16:
         sf = bit38_sf_bits;
         fw = bit38_fwait_bits;
         w0 = sf_encode_std(PCO_VOLCANIC_SF_0);
         w1 = sf_encode_std(PCO_VOLCANIC_SF_ALT);
         break;
      case PCO_VOLCANIC_FAM_COND:
         sf = cond_sf;
         fw = cond_fw;
         sf_count = 3;
         w0 = 4;
         w1 = 5;
         break;
      case PCO_VOLCANIC_FAM_MOV:
         sf = mov_sf_bits;
         fw = mov_fwait_bits;
         sf_count = 3;
         w0 = 4;
         w1 = 5;
         /* Graphics MOV/PCK signals D0, but still waits a W fence. Treat a
          * desched MOV as wait-only so a later D0 op can rename the W chain.
          */
         if (len > MAX2(fw[0].word, fw[1].word)) {
            unsigned mov_sf = vbits_get(packet, sf, sf_count);
            if (mov_sf < 4U) {
               if (vc->shader->stage != MESA_SHADER_COMPUTE &&
                   len > mov_fset_bits[0].word &&
                   (vbits_get(packet, mov_fset_bits, 3) & 3U)) {
                  struct pco_volcanic_mov m;
                  if (len <= 1U || vc->uvsw_d0_pending ||
                      !pco_volcanic_decode_mov(packet, len, &m, NULL) ||
                      m.mov_mode != PCO_VOLCANIC_MOV_NORMAL ||
                      (m.sf != 1U && m.sf != 2U) || m.sf != m.fence_set ||
                      m.idx_addr.bank != PCO_VOLCANIC_BANK_IMM ||
                      m.idx_addr.index == 0U)
                     return false;
                  unsigned wait = vbits_get(packet, fw, 2);
                  if ((wait && wait != live) || live != wait || (mov_sf & wait))
                     return false;
                  if (rewrite) {
                     vbits_put(packet, sf, sf_count, mov_sf ^ 3U);
                     vbits_put(packet, mov_fset_bits, 3, mov_sf ^ 3U);
                     if (wait)
                        vbits_put(packet, fw, 2, wait ^ 3U);
                  }
                  live = mov_sf;
                  pos += len;
                  continue;
               }
               unsigned wait = vbits_get(packet, fw, 2);
               if (wait && wait != live)
                  return false;
               /* After W0<->W1 swap, a desched MOV must not wait its own D fence. */
               if (wait && mov_sf >= 1U && mov_sf <= 2U &&
                   (((wait ^ 3U) >> (mov_sf - 1U)) & 1U))
                  return false;
               if (rewrite && wait)
                  vbits_put(packet, fw, 2, wait ^ 3U);
               live &= ~wait;
               pos += len;
               continue;
            }
         }
         break;
      case PCO_VOLCANIC_FAM_ITR: {
         struct pco_volcanic_itr it;
         if (!pco_volcanic_decode_itr(packet, len, &it, NULL) || it.fence_set)
            return false;
         sf = itr_sf_bits;
         fw = itr_fwait_bits;
         w0 = sf_encode_std(PCO_VOLCANIC_SF_0);
         w1 = sf_encode_std(PCO_VOLCANIC_SF_ALT);
         break;
      }
      case PCO_VOLCANIC_FAM_CTRL: {
         struct pco_volcanic_ctrl c;
         if (!pco_volcanic_decode_ctrl(packet, len, &c, NULL))
            return false;
         /* A pure D0 drain (CTRL.NOP fs=1, fw=0) does not touch W0/W1 and
          * retires any prior async D0 op, so a W0<->W1 chain rename may cross
          * it (only when no active async D0 op after it waits on W1).
          */
         if (c.op == PCO_VOLCANIC_CTRL_NOP && c.fence_wait == 0U &&
             c.fence_set == 1U && c.bcc == 0U && c.imm == 0U &&
             !c.link && !c.phas_end && !c.trigger && !c.phase_rate &&
             !vc->d0_waited_wf1) {
            pos += len;
            continue;
         }
         if (c.fence_set != 0U ||
             (c.op != PCO_VOLCANIC_CTRL_OLCHK && c.op != PCO_VOLCANIC_CTRL_LIMM))
            return false;
         /* LIMM/OLCHK may wait the live W fence. Swap that wait in place so a
          * later D0 op can rename the chain.
          */
         if (c.fence_wait && c.fence_wait != live)
            return false;
         if (rewrite && c.fence_wait)
            packet[0] = (packet[0] & ~(3U << 10)) |
                        ((uint32_t)(c.fence_wait ^ 3U) << 10);
         live &= ~c.fence_wait;
         pos += len;
         continue;
      }
      case PCO_VOLCANIC_FAM_DMA:
         if (((*packet >> 16) & 0xfU) != PCO_VOLCANIC_DMA_ST ||
             ((*packet >> DMA_FENCE_SET_SHIFT) & 7U))
            return false;
         sf = dma_sf;
         fw = dma_fw;
         sf_count = 3;
         w0 = 4;
         w1 = 5;
         store = true;
         break;
      default:
         return false;
      }

      const bool cond_1dw = family == PCO_VOLCANIC_FAM_COND && len == 1U;
      const bool fop_1dw = family == PCO_VOLCANIC_FAM_FOP && len == 1U;
      if (!cond_1dw && !fop_1dw &&
          (len <= MAX4(sf[0].word, sf[1].word, fw[0].word, fw[1].word) ||
           (sf_count == 3 && len <= sf[2].word)))
         return false;

      uint32_t unpacked[4];
      const uint32_t *bits = packet;
      if (fop_1dw) {
         if (!pco_volcanic_unpack_words(packet, len, NULL, unpacked, NULL))
            return false;
         bits = unpacked;
      }
      unsigned signal = cond_1dw ? (4U | vbit_get(packet, 0, 8))
                                 : vbits_get(bits, sf, sf_count);
      unsigned wait = fop_1dw ? 0U : vbits_get(packet, fw, 2);
      if (signal != w0 && signal != w1 && (signal || store))
         return false;
      unsigned next = signal == w0 ? 1 : signal == w1 ? 2 : 0;
      if ((wait && wait != live) || (next && live != wait) || (next & wait))
         return false;

      if (rewrite) {
         if (signal) {
            if (cond_1dw)
               vbit_set(packet, 0, 8, (signal ^ 1U) & 1U);
            else
               vbits_put(packet, sf, sf_count, signal ^ w0 ^ w1);
         }
         if (wait)
            vbits_put(packet, fw, 2, wait ^ 3U);
         if (store)
            vc->func_dma_st_wait_mask = next ^ 3U;
      }
      live = (live & ~wait) | next;
      pos += len;
   }
   return live == 1;
}

static void vemit_recover_wf_chain_start(struct vemit_ctx *vc)
{
   if (vc->active_wf != 1U || !vc->block_offsets.size)
      return;
   if (vc->wf_chain_start != UINT32_MAX &&
       vemit_rename_wf_chain(vc, false))
      return;

   const struct vnode_offset *boff =
      util_dynarray_top_ptr(&vc->block_offsets, struct vnode_offset);
   unsigned end = vemit_cur_dword(vc);
   unsigned found = UINT32_MAX;
   unsigned scan = boff->dword_offset;
   if (vc->wf_chain_start != UINT32_MAX && vc->wf_chain_start > scan)
      scan = vc->wf_chain_start;
   uint32_t *words = vc->dwords.data;
   for (unsigned pos = scan; pos < end;) {
      unsigned len = pco_volcanic_packet_len(&words[pos], end - pos);
      if (!len)
         break;
      uint32_t saved = vc->wf_chain_start;
      vc->wf_chain_start = pos;
      if (vemit_rename_wf_chain(vc, false))
         found = pos;
      vc->wf_chain_start = saved;
      pos += len;
   }
   if (found != UINT32_MAX)
      vc->wf_chain_start = found;
}

static bool vemit_try_rename_w0_to_w1(struct vemit_ctx *vc)
{
   const uint32_t orig_chain_start = vc->wf_chain_start;
   if (vc->wf_tail_enabled && vc->active_wf == 1U)
      vemit_recover_wf_chain_start(vc);
   const bool recovered = vc->wf_chain_start != orig_chain_start;
   if (!vc->wf_tail_enabled || vc->active_wf != 1U || vc->wf_stores ||
       vc->ld_batch_count || (vc->wf0_from_mov_d0 && vc->uvsw_d0_pending) ||
       !vemit_rename_wf_chain(vc, false))
      return false;
   if (!vemit_expand_1dw_fop_chain(vc) || !vemit_rename_wf_chain(vc, true))
      return false;
   vc->wf[1] = vc->wf[0];
   memset(&vc->wf[0], 0, sizeof(vc->wf[0]));
   vc->active_wf = 2U;
   vc->wf0_from_mov_d0 = false;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->slot_ctrl_fence); ++i) {
      if (vc->slot_ctrl_fence[i] & 1U)
         vc->slot_ctrl_fence[i] = recovered ? (vc->slot_ctrl_fence[i] | 2U)
                                            : ((vc->slot_ctrl_fence[i] & ~1U) | 2U);
   }
   vc->wf_tail.fence = 0;
   return true;
}

static bool vemit_dma_ex(struct vemit_ctx *vc, struct pco_volcanic_dma d,
                         unsigned max_burst_dwords)
{
   vc->p0_valid = false;
   const bool batch = vemit_can_batch_load(vc, &d);
   const bool atomic_d0 = d.op == PCO_VOLCANIC_DMA_ATOM32 && d.sf == 1U;
   const bool is_wf = (d.sf == 4U || d.sf == 5U);
   if (!is_wf && d.sf == 1U) {
      const bool can_rename =
         (batch || atomic_d0) && vc->optimize_waits && !d.fence_wait;
      /* Let D0 wait on the producer chain via W1 instead of a W0 CTRL.NOP,
       * or coalesce a pending W0 + async D0 drain into one CTRL.NOP.
       * This only changes the incoming dependency: ATOM32 still self-waits
       * on D0 and never participates in load batching.
       */
      if (!vemit_prepare_desched_d0(vc, true, can_rename))
         return false;
   }
   if (!vc->wf_batch_limit && batch && vc->active_wf == 1U) {
      /* A W0-only wait orders the offset producer without touching D0. */
      uint32_t w[4];
      unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_NOP,
         .fence_wait = vemit_consume_wait(vc),
      }, w);
      if (!vemit_append_packet(vc, w, len))
         return false;
   } else if (!vc->wf_batch_limit && !is_wf && !vemit_drain_desched_conflict(vc, d.sf)) {
      return false;
   }
   const unsigned burst = d.burst_bytes.bank == PCO_VOLCANIC_BANK_IMM && d.burst_bytes.index
      ? DIV_ROUND_UP(d.burst_bytes.index, 4U)
      : (max_burst_dwords ? max_burst_dwords : 512U);
   const unsigned elems = d.elem_count.bank == PCO_VOLCANIC_BANK_IMM
      ? MAX2(d.elem_count.index, 1) : 256;
   const bool store = d.op == PCO_VOLCANIC_DMA_ST;
   const bool atomic = d.op == PCO_VOLCANIC_DMA_ATOM32 || d.op == PCO_VOLCANIC_DMA_ATOM64;
   const struct vwf_access access = {
      .src = { { d.data, burst * elems }, VWF_REG(d.index), { d.addr_base, 2 },
               VWF_REG(d.addr_off), VWF_REG(d.stride_src), VWF_REG(d.burst_bytes),
               VWF_REG(d.elem_count), VWF_REG(d.aux_state) },
      .dst = { { d.dst, atomic ? 1 + (d.op == PCO_VOLCANIC_DMA_ATOM64) : burst * elems } },
   };
   if (vc->wf_batch_limit && !store && vc->wf_stores) {
      if (vc->wf_tail_enabled)
         d.fence_wait |= vc->wf_stores;
      else if (!vemit_wf_nop(vc, vc->wf_stores))
         return false;
   }
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, d.cc, &access, is_wf, false, store, is_wf ? 0 : d.sf,
                        NULL, &d.fence_wait, &prod_wf))
      return false;
   if (is_wf) {
      d.sf = vemit_wf_to_dma_sf(prod_wf);
      d.fence_set = 0U;
      if (store) {
         if (vc->wf_tail_enabled)
            vc->func_dma_st_wait_mask = prod_wf;
         else if (vc->wf_batch_limit)
            vc->func_dma_st_wait_mask |= prod_wf;
         else {
            vc->active_wf_is_store = true;
            vc->func_dma_st_wait_mask = prod_wf;
         }
      }
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_dma(&d, w);
   if (d.op == PCO_VOLCANIC_DMA_LD) {
      vc->shader->data.volcanic.dma_loads++;
      vc->shader->data.volcanic.dma_load_waits += d.fence_set != 0;
   }
   if (!batch)
      return vemit_append_words(vc, w, len);
   if (!vemit_batch_load(vc, &d))
      return false;
   return vemit_append_packet(vc, w, len);
}

static bool vemit_dma(struct vemit_ctx *vc, struct pco_volcanic_dma d)
{
   return vemit_dma_ex(vc, d, 0U);
}

/* MEMBARRIER3 orders and drains earlier MCU accesses. MEMBARRIER2 also drops
 * cached texels, but may do so before the stores it drains have landed. When
 * both are needed, emit MEMBARRIER3 first. MEMBARRIER2 with cache_coherent set
 * works too but takes several times longer on CXTP.
 */
static bool vemit_membarrier(struct vemit_ctx *vc, bool tex_inval)
{
   struct pco_volcanic_dma mbar = {
      .op = tex_inval ? PCO_VOLCANIC_DMA_MEMBARRIER2
                      : PCO_VOLCANIC_DMA_MEMBARRIER3,
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = 1U,
      .fence_set = 1U,
      .cache_bypass = true,
      .cache_coherent = !tex_inval,
      .persist = 2U,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg_none(),
      .addr_off = pco_vreg_none(),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg_none(),
      .burst_bytes = pco_vreg_none(),
      .elem_count = pco_vreg_none(),
      .aux_state = pco_vreg_none(),
   };
   if (!vemit_dma(vc, mbar))
      return false;
   vc->drc_wait_fence_mask &= (uint8_t)~1U;
   return true;
}

static bool vemit_emi(struct vemit_ctx *vc, struct pco_volcanic_emi e)
{
   /* Volcanic ISA_EMI (0x3a) uses Desched-Fence D0 (sf=1):
    * - Intermediate UVSW_WRITE (op=14) uses cc=EXEC_MASK, sf=1, fence_set=0.
    * - Final UVSW_WRITE_EMIT_ENDTASK (op=20) uses cc=EXEC_MASK, sf=1,
    *   fence_set=1, fence_wait=1 (or 3 when folding a sole active W1 wait in
    *   batch mode; 1-dw elided against default W1=0x304a), followed by
    *   CTRL.END fw=0 (0x8000031c).
    */
   const bool is_endtask =
      (e.op == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK);
   const bool graphics = vc->shader->stage != MESA_SHADER_COMPUTE;
   const bool is_isp_feedback =
      ((unsigned)e.op < (unsigned)PCO_VOLCANIC_EMI_ISP_READ_DEPTH);
   if (graphics)
      e.sf = PCO_VOLCANIC_SF_1;
   const bool drain_d0 =
      is_isp_feedback ||
      (graphics && e.op == PCO_VOLCANIC_EMI_UVSW_WRITE && !vc->d0_has_uvsw);
   if (!vemit_prepare_desched_d0(vc, drain_d0,
                                 graphics && !is_endtask && !e.fence_wait))
      return false;
   if (graphics && is_endtask && (vc->active_wf & 2U)) {
      /* In batch mode, when only W1 is active, fold the W1 wait directly into
       * UVSW_WRITE_EMIT_ENDTASK (fence_wait=3) instead of emitting a separate
       * CTRL.NOP fw=2.
       */
      if (vc->wf_batch_limit) {
         if ((vc->active_wf != 2U || (e.fence_wait & 1U)) &&
             !vemit_wf_nop(vc, 2U))
            return false;
      } else if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                    .op = PCO_VOLCANIC_CTRL_NOP,
                 })) {
         return false;
      }
   }
   if (graphics && !is_endtask && !vc->wf_batch_limit &&
       !vemit_drain_desched_conflict(vc, 1U))
      return false;
   const struct vwf_access access = {
      .src = {
         VWF_REG(e.src0),
         VWF_REG(e.src1),
         VWF_REG(is_isp_feedback ? VWF_P0 : pco_vreg_none()),
         VWF_REG(is_isp_feedback ? VWF_EXEC_MASK : pco_vreg_none()),
      },
      .dst = { VWF_REG(e.dst) },
      .async_d0 = graphics && e.op == PCO_VOLCANIC_EMI_UVSW_WRITE,
   };
   if (vc->wf_batch_limit && is_endtask)
      e.fence_wait |= vc->active_wf;
   uint8_t prod_wf;
   const uint8_t emi_desched =
      (graphics && is_endtask) ? 0U : (e.sf == PCO_VOLCANIC_SF_1 ? 1U : 0U);
   if (!vemit_wf_issue(vc, e.cc, &access, false, false, false,
                        emi_desched, NULL,
                        &e.fence_wait, &prod_wf))
      return false;
   if (graphics && is_endtask) {
      e.cc = PCO_VOLCANIC_CC_EXEC_MASK;
      e.fence_set = 1U;
      e.fence_wait |= 1U;
   } else if (graphics) {
      /* ISP feedback must wait on D0 itself. Waiting with a CTRL.NOP behind it
       * can lock up the GPU, depending on where the packets land in memory.
       */
      e.fence_set = e.op != PCO_VOLCANIC_EMI_UVSW_WRITE;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_emi(&e, w);
   if (!vemit_append_words(vc, w, len))
      return false;
   if (e.sf == PCO_VOLCANIC_SF_1 && (e.fence_set & 1U))
      vemit_clear_d0_state(vc);
   /* UVSW_WRITE queues asynchronously on D0; record its TEMP/SLOT source and
    * drain D0 lazily before any WAR overwrite, non-UVSW D0 op, or block exit.
    */
   if (graphics && e.op == PCO_VOLCANIC_EMI_UVSW_WRITE &&
       (e.src1.bank == PCO_VOLCANIC_BANK_TEMP ||
        e.src1.bank == PCO_VOLCANIC_BANK_SLOT ||
        (e.fence_wait & 2U))) {
      if (e.src1.bank == PCO_VOLCANIC_BANK_TEMP ||
          e.src1.bank == PCO_VOLCANIC_BANK_SLOT)
         vwf_mark(vc->uvsw_d0_reads, (struct vwf_range)VWF_REG(e.src1));
      vc->uvsw_d0_pending = true;
      vc->d0_has_uvsw = true;
   }
   return true;
}

static bool vemit_itr(struct vemit_ctx *vc, struct pco_volcanic_itr it)
{
   bool prod = vemit_reg_needs_wf(it.dst);
   struct pco_volcanic_reg coeff = it.coeff_src;
   struct pco_volcanic_reg w_coeff = it.w_coeff;
   coeff.index *= 3U;
   w_coeff.index *= 3U;
   const struct vwf_access access = {
      .src = { VWF_REG(it.coeff_idx), VWF_REG(it.w_idx),
               VWF_REG(it.sample_mask), VWF_REG(it.fsc),
               { coeff, 3U * it.count }, { w_coeff, 3U } },
      .dst = { { it.dst, it.count } },
   };
   const struct vbit_pos *tail_bits = vc->wf_tail_enabled && !it.fence_set &&
      it.dst.bank == PCO_VOLCANIC_BANK_TEMP ? itr_sf_bits : NULL;
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, it.cc, &access, prod, false, false, 0, tail_bits,
                        &it.fence_wait, &prod_wf))
      return false;
   if (prod) {
      it.sf = vemit_wf_to_std_sf(prod_wf);
      it.fence_set = 0U;
   }
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_itr(&it, w);
   vemit_wf_set_tail(vc, tail_bits, it.cc, len, prod_wf, false);
   return vemit_append_words(vc, w, len);
}

static bool vemit_get_even_temp_pair(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg *pair);
static bool vemit_u16_lo(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                         struct pco_volcanic_reg dst,
                         struct pco_volcanic_reg src);
static bool vemit_compare_to_p0(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                enum pco_tst_type_main tst_type,
                                enum pco_tst_op_main tst_op,
                                struct pco_volcanic_reg s0,
                                bool s0_neg,
                                bool s0_abs,
                                struct pco_volcanic_reg s1,
                                bool s1_neg,
                                bool s1_abs);
static bool vemit_cps(struct vemit_ctx *vc,
                      enum pco_volcanic_cc cc,
                      struct pco_volcanic_reg dst,
                      struct pco_volcanic_reg src_t,
                      struct pco_volcanic_reg src_f);

static bool vemit_tap(struct vemit_ctx *vc, struct pco_volcanic_tap t,
                      unsigned coord_chans)
{
   vc->p0_valid = false;
   const unsigned img_count =
      (t.img_base.bank == PCO_VOLCANIC_BANK_SH) ? 4U : 1U;
   const struct vwf_access access = {
      .src = { { t.coord, MAX2(coord_chans, 1U) }, { t.img_base, img_count } },
      .dst = { { t.dst, 2U } },
      .async_d0 = true,
   };
   const bool drain_d0 = vc->uvsw_d0_pending &&
                         (vc->d0_has_uvsw || vc->d0_inflight_count >= 6U ||
                          vemit_uvsw_d0_conflict(vc, &access));
   if (!vemit_prepare_desched_d0(vc, drain_d0, !t.fence_wait)) {
      mesa_loge("pco-volcanic: vemit_tap failed to prepare D0");
      return false;
   }
   if (!vc->wf_batch_limit && !vemit_drain_desched_conflict(vc, 1U)) {
      mesa_loge("pco-volcanic: vemit_tap failed to drain desched conflict");
      return false;
   }
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, t.cc, &access, false, false, false, 1, NULL,
                       &t.fence_wait, &prod_wf)) {
      mesa_loge("pco-volcanic: vemit_tap failed wf_issue");
      return false;
   }
   t.sf = PCO_VOLCANIC_SF_1;
   t.fence_set = 0U;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_tap(&t, w);
   if (!len) {
      mesa_loge("pco-volcanic: pco_volcanic_encode_tap failed (dst=%u:%u img=%u:%u coord=%u:%u dim_flags=%u)",
                (unsigned)t.dst.bank, t.dst.index,
                (unsigned)t.img_base.bank, t.img_base.index,
                (unsigned)t.coord.bank, t.coord.index,
                (unsigned)t.dim_flags);
      return false;
   }
   if (!vemit_append_words(vc, w, len)) {
      mesa_loge("pco-volcanic: vemit_tap failed append_words (len=%u)", len);
      return false;
   }
   for (unsigned j = 0U; j < ARRAY_SIZE(access.src); j++)
      vwf_mark(vc->uvsw_d0_reads, access.src[j]);
   vwf_mark(vc->smp_d0_writes, access.dst[0]);
   vc->uvsw_d0_pending = true;
   vc->d0_inflight_count++;
   return true;
}

static bool vemit_smp(struct vemit_ctx *vc, struct pco_volcanic_smp s,
                      unsigned coord_chans, unsigned dst_chans)
{
   vc->p0_valid = false;
   /* Indirect heap base registers (TEMP/SLOT/VI) hold a single 32-bit base index;
    * direct SH descriptors span 4 contiguous registers.
    */
   const unsigned img_count =
      (s.img_base.bank == PCO_VOLCANIC_BANK_SH) ? 4U : 1U;
   const unsigned smp_count =
      (s.smp_base.bank == PCO_VOLCANIC_BANK_SH) ? 4U : 1U;
   const unsigned total_dst_chans =
      s.wrt ? 0U : MAX2(dst_chans, (unsigned)s.chan + 1U);
   const struct vwf_access access = {
      .src = { { s.coord, MAX2(coord_chans, 1U) }, { s.img_base, img_count },
               { s.smp_base, smp_count }, VWF_REG(s.lod) },
      .dst = { { s.wrt ? pco_vreg_none() : s.dst, total_dst_chans } },
      .async_d0 = true,
   };
   const bool drain_d0 = vc->uvsw_d0_pending &&
                         (vc->d0_has_uvsw || vc->d0_inflight_count >= 6U ||
                          vemit_uvsw_d0_conflict(vc, &access));
   if (!vemit_prepare_desched_d0(vc, drain_d0, !s.fence_wait)) {
      mesa_loge("pco-volcanic: vemit_smp failed to prepare D0");
      return false;
   }
   if (!vc->wf_batch_limit && !vemit_drain_desched_conflict(vc, 1U)) {
      mesa_loge("pco-volcanic: vemit_smp failed to drain desched conflict");
      return false;
   }
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, s.cc, &access, false, false, s.wrt, 1, NULL,
                        &s.fence_wait, &prod_wf)) {
      mesa_loge("pco-volcanic: vemit_smp failed wf_issue");
      return false;
   }
   s.sf = PCO_VOLCANIC_SF_1; /* Desched-Fence D0 (W0[28]=1) */
   s.fence_set = 0U;         /* dfw=0 (W1[5]=1 was self-wait on D0!) */
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_smp(&s, w);
   if (!len) {
      mesa_loge("pco-volcanic: pco_volcanic_encode_smp failed (img=%u:%u smp=%u:%u coord=%u:%u dst=%u:%u lod=%u:%u)",
                (unsigned)s.img_base.bank, s.img_base.index,
                (unsigned)s.smp_base.bank, s.smp_base.index,
                (unsigned)s.coord.bank, s.coord.index,
                (unsigned)s.dst.bank, s.dst.index,
                (unsigned)s.lod.bank, s.lod.index);
      return false;
   }
   if (!vemit_append_words(vc, w, len)) {
      mesa_loge("pco-volcanic: vemit_smp failed append_words (len=%u)", len);
      return false;
   }
   /* Queue SMP asynchronously on D0 so independent texture fetches overlap.
    * Any subsequent consumer of s.dst, overwrite of s.coord/descriptors,
    * conflicting D0 op, control transfer, or block exit drains D0 lazily. */
   for (unsigned j = 0U; j < ARRAY_SIZE(access.src); j++)
      vwf_mark(vc->uvsw_d0_reads, access.src[j]);
   if (!s.wrt)
      vwf_mark(vc->smp_d0_writes, access.dst[0]);
   vc->uvsw_d0_pending = true;
   vc->d0_inflight_count++;
   return true;
}

static bool vemit_psb_rd(struct vemit_ctx *vc, struct pco_volcanic_psb_rd p)
{
   const uint8_t desched = p.sf == PCO_VOLCANIC_SF_1 ? 1U : 0U;
   if (desched) {
      if (!vemit_prepare_desched_d0(vc, true, !p.fence_wait))
         return false;
      if (!vc->wf_batch_limit && !vemit_drain_desched_conflict(vc, 1U))
         return false;
   }
   const struct vwf_access access = {
      .src = { { pco_vreg(PCO_VOLCANIC_BANK_POUT, p.pout), p.is_64bit ? 2 : 1 } },
      .dst = { { p.dst, p.is_64bit ? 2 : 1 } },
   };
   uint8_t prod_wf;
   if (!vemit_wf_issue(vc, p.cc, &access, false, false, false, desched, NULL,
                        &p.fence_wait, &prod_wf))
      return false;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_psb_rd(&p, w);
   if (len == 0U)
      return false;
   return vemit_append_words(vc, w, len);
}

static bool vemit_psb_wr(struct vemit_ctx *vc, struct pco_volcanic_psb_wr p)
{
   const bool mov_d0_handoff = vc->wf0_from_mov_d0 && p.wr_mode == 1U &&
                               p.sf == PCO_VOLCANIC_SF_1 && p.fence_set == 1U;
   if (p.sf == PCO_VOLCANIC_SF_1 &&
       !vemit_prepare_desched_d0(vc, true, !mov_d0_handoff && !p.fence_wait))
      return false;
   const struct vwf_access access = {
      .src = { { p.src0, p.is_64bit ? 2 : 1 }, { p.src1, p.is_64bit ? 2 : 1 } },
      .dst = { { pco_vreg(PCO_VOLCANIC_BANK_POUT, p.pout), p.is_64bit ? 2 : 1 } },
   };
   if (vc->wf_batch_limit && mov_d0_handoff)
      p.fence_wait |= 1U;
   uint8_t prod_wf;
   const uint8_t desched =
      mov_d0_handoff ? 0U : (p.sf == PCO_VOLCANIC_SF_1 ? 1U : 0U);
   if (!vemit_wf_issue(vc, p.cc, &access, false, false, false,
                        desched, NULL,
                        &p.fence_wait, &prod_wf))
      return false;
   uint32_t w[4];
   unsigned len = pco_volcanic_encode_psb_wr(&p, w);
   uint32_t start_dw = vemit_cur_dword(vc);
   if (!vemit_append_words(vc, w, len))
      return false;
   if (p.wr_mode == 1U) {
      vc->has_last_psb_wr = true;
      vc->last_psb_wr_dword = start_dw;
   }
   return true;
}

static bool vemit_find_slot_const(struct vemit_ctx *vc,
                                  uint32_t val,
                                  struct pco_volcanic_reg *out)
{
   if (vc->shader->stage == MESA_SHADER_COMPUTE || !vc->direct_limm)
      return false;
   const unsigned count = vc->func_uses_setl ? 3U : 4U;
   for (unsigned s = 0U; s < count; ++s) {
      if (vc->brlt_slot_mask & BITFIELD_BIT(s))
         continue;
      if (vc->slot_const[s].valid && vc->slot_const[s].val == val) {
         vc->slot_const[s].last_use = ++vc->slot_use_seq;
         vc->scratch_slot_mask |= BITFIELD_BIT(s);
         *out = pco_vreg(PCO_VOLCANIC_BANK_SLOT, s);
         return true;
      }
   }
   return false;
}

static bool vemit_find_slot_const_neg(struct vemit_ctx *vc,
                                      uint32_t val,
                                      struct pco_volcanic_reg *out,
                                      bool *neg_out)
{
   if (vc->shader->stage == MESA_SHADER_COMPUTE || !vc->direct_limm)
      return false;
   if (vemit_find_slot_const(vc, val, out)) {
      if (neg_out)
         *neg_out = false;
      return true;
   }
   if ((val & 0x7f800000U) == 0x7f800000U && (val & 0x007fffffU) != 0U)
      return false;
   if (vemit_find_slot_const(vc, val ^ 0x80000000U, out)) {
      if (neg_out)
         *neg_out = true;
      return true;
   }
   return false;
}

static struct pco_volcanic_reg vemit_alloc_slot(struct vemit_ctx *vc)
{
   /* Volcanic DXT-48-1536 implements only 4 hardware SLOT registers (sl0..sl3).
    * Reserve sl3 whenever cross-lane PCO_OP_SETL/SAVL subgroup election runs.
    * Prefer a slot with no outstanding Wait-Fence read/write, no cached
    * sampler base, and no live literal cache entry; rotate slot_alloc_cursor
    * across the block so evictions spread evenly across sl0..sl3.
    */
   unsigned count = vc->func_uses_setl ? 3U : 4U;
   if (vc->shader->stage != MESA_SHADER_COMPUTE) {
      /* A LIMM does not acquire a read fence until its consumer issues.
       * Reserve each operand while mapping the others, even if that means
       * waiting on a previous instruction instead of taking a free slot.
       */
      const unsigned avail = BITFIELD_MASK(count) & ~vc->brlt_slot_mask;
      assert(avail != 0U);
      if ((vc->scratch_slot_mask & avail) == avail)
         vc->scratch_slot_mask &= vc->brlt_slot_mask;

      unsigned base = vc->slot_alloc_cursor % count;
      unsigned pick = count;
      unsigned pick_rank = 16U;
      uint32_t pick_lru = UINT32_MAX;
      for (unsigned i = 0U; i < count; ++i) {
         unsigned s = (base + i) % count;
         if ((vc->brlt_slot_mask | vc->scratch_slot_mask) & BITFIELD_BIT(s))
            continue;
         bool d0_busy = vc->uvsw_d0_pending &&
                        BITSET_TEST(vc->uvsw_d0_reads, VWF_SLOT + s);
         bool fenced = vc->slot_ctrl_fence[s] != 0U;
         bool is_smp = s < ARRAY_SIZE(vc->smp_slots) && vc->smp_slots[s].valid;
         bool cached = vc->slot_const[s].valid;
         unsigned rank = (d0_busy ? 8U : 0U) | (fenced ? 4U : 0U) |
                         (is_smp ? 2U : 0U) | (cached ? 1U : 0U);
         uint32_t lru = cached ? vc->slot_const[s].last_use : 0U;
         if (rank < pick_rank || (rank == pick_rank && cached && lru < pick_lru)) {
            pick = s;
            pick_rank = rank;
            pick_lru = lru;
            if (rank == 0U)
               break;
         }
      }
      vc->slot_alloc_cursor = (uint8_t)((pick + 1U) % count);
      vc->scratch_slot_mask |= BITFIELD_BIT(pick);
      return pco_vreg(PCO_VOLCANIC_BANK_SLOT, pick);
   }
   uint8_t base = vc->next_scratch_slot++;
   for (unsigned i = 0U; i < count; ++i) {
      unsigned s = (base + i) % count;
      if (!(vc->brlt_slot_mask & BITFIELD_BIT(s)))
         return pco_vreg(PCO_VOLCANIC_BANK_SLOT, s);
   }
   UNREACHABLE("no free SLOT register");
}

static struct pco_volcanic_reg vemit_alloc_int(struct vemit_ctx *vc)
{
   /* Hardware DXT-48-1536 and CXTP-48-1536 preserve ONLY i0..i1. */
   for (uint16_t k = 0U; k < 2U; ++k) {
      uint16_t idx = (uint16_t)((vc->next_scratch_int + k) & 1U);
      assert(idx < 2U);
      if (!vc->int_promo[idx].valid) {
         vc->next_scratch_int = (uint8_t)(idx + 1U);
         return pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
      }
   }
   uint8_t idx = vc->next_scratch_int++ & 1U;
   assert(idx < 2U);
   vemit_flush_int_promo(vc, idx);
   return pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
}

static unsigned vemit_scratch_temp_base(struct vemit_ctx *vc)
{
   if (vc->scratch_temp_base == UINT16_MAX) {
      unsigned temps = vc->live_temps ? vc->live_temps : vc->ra_temps;
      temps = MAX2(temps, vc->shader->data.volcanic.reserved_temps);
      /* A folded DMA address can refer to an offset after its last PCO
       * use. Keep these deferred reads outside the scratch region too.
       */
      if (vc->live_temps) {
         for (unsigned i = 0; i < MIN2(vc->ra_temps, ARRAY_SIZE(vc->ssbo_addr)); i++) {
            if (vc->ssbo_addr[i].valid) {
               temps = MAX2(temps, vc->ssbo_addr[i].off_reg + 1U);
               if (vc->ssbo_addr[i].raw_pair)
                  temps = MAX2(temps, vc->ssbo_addr[i].hi_reg + 1U);
            }
         }
      }
      if (vc->pinned_temps_mask[0])
         temps = MAX2(temps, (unsigned)util_last_bit64(vc->pinned_temps_mask[0]));
      if (vc->pinned_temps_mask[1])
         temps = MAX2(temps, 64U + (unsigned)util_last_bit64(vc->pinned_temps_mask[1]));
      vc->scratch_temp_base = temps;
   }
   return vc->scratch_temp_base;
}

static inline void vemit_mark_temp_busy(uint64_t busy[2], unsigned reg)
{
   if (reg < 128U)
      busy[reg >> 6] |= 1ULL << (reg & 63U);
}

static inline void vemit_mark_vreg_busy(uint64_t busy[2],
                                        struct pco_volcanic_reg reg,
                                        unsigned count)
{
   if (reg.bank != PCO_VOLCANIC_BANK_TEMP)
      return;
   for (unsigned i = 0; i < count; i++)
      vemit_mark_temp_busy(busy, reg.index + i);
}

static void vemit_mark_persistent_busy(struct vemit_ctx *vc, uint64_t busy[2])
{
   unsigned reserved = vc->shader->data.volcanic.reserved_temps;
   for (unsigned i = 0; i < MIN2(reserved, 128U); i++)
      vemit_mark_temp_busy(busy, i);

   unsigned ssbo_lim = MIN2(vc->ra_temps, ARRAY_SIZE(vc->ssbo_addr));
   for (unsigned i = 0; i < ssbo_lim; i++) {
      if (vc->ssbo_addr[i].valid) {
         vemit_mark_temp_busy(busy, i);
         vemit_mark_temp_busy(busy, i + 1U);
         vemit_mark_temp_busy(busy, vc->ssbo_addr[i].off_reg);
         vemit_mark_temp_busy(busy, vc->ssbo_addr[i].hi_reg);
      }
   }

   unsigned track_lim = MIN2(vc->ra_temps, 128U);
   for (unsigned i = 0; i < track_lim; i++) {
      if ((i < ARRAY_SIZE(vc->temp_from_sh) && vc->temp_from_sh[i].valid) ||
          (i < ARRAY_SIZE(vc->temp_const) && vc->temp_const[i].valid))
         vemit_mark_temp_busy(busy, i);
   }

   for (unsigned i = 0; i < vc->ld_batch_count; i++) {
      const struct pco_volcanic_dma *ld = &vc->ld_batch[i];
      vemit_mark_vreg_busy(busy, ld->dst, vdma_ld_dwords(ld));
      vemit_mark_vreg_busy(busy, ld->addr_base, 2U);
      vemit_mark_vreg_busy(busy, ld->addr_off, 1U);
   }

   for (unsigned s = 0U; s < ARRAY_SIZE(vc->smp_slots); ++s) {
      if (vc->smp_slots[s].valid)
         vemit_mark_vreg_busy(busy, vc->smp_slots[s].src, 1U);
   }
   if (vc->uvsw_d0_pending) {
      for (unsigned i = 0; i < track_lim; i++) {
         if (BITSET_TEST(vc->uvsw_d0_reads, VWF_TEMP + i) ||
             BITSET_TEST(vc->smp_d0_writes, VWF_TEMP + i))
            vemit_mark_temp_busy(busy, i);
      }
   }
}

static void vemit_build_scratch_busy_mask(struct vemit_ctx *vc,
                                          uint64_t busy[2])
{
   busy[0] = vc->live_temps_mask[0] | vc->scratch_used_mask[0] |
             vc->pinned_temps_mask[0] | vc->wgid_pin_mask[0];
   busy[1] = vc->live_temps_mask[1] | vc->scratch_used_mask[1] |
             vc->pinned_temps_mask[1] | vc->wgid_pin_mask[1];
   vemit_mark_persistent_busy(vc, busy);
}

/* Scalar staging starts at the first free TEMP. Reserve a quad-aligned pair
 * only for instructions that need one, after any scalars already allocated.
 * When exact per-instruction live TEMP bitmasks are available from RA, reuse a
 * dead quad-aligned register hole below ra_temps before growing the register
 * footprint.
 */
static inline void vemit_bump_temps(struct vemit_ctx *vc, unsigned needed)
{
   if (vc->in_preamble) {
      vc->shader->data.common.preamble_temps =
         MAX2(vc->shader->data.common.preamble_temps, needed);
   } else {
      vc->shader->data.common.temps =
         MAX2(vc->shader->data.common.temps, needed);
   }
}

static bool vemit_get_temp_pair_align(struct vemit_ctx *vc,
                                      unsigned align,
                                      struct pco_volcanic_reg *out)
{
   if (vc->even_temp_scratch == UINT16_MAX ||
       (vc->even_temp_scratch & (align - 1U)) != 0U) {
      if (vc->live_temps) {
         uint64_t busy[2];
         vemit_build_scratch_busy_mask(vc, busy);
         unsigned lim = MIN2(vc->ra_temps, 128U);
         for (unsigned step = 4U; step >= align; step >>= 1U) {
            for (unsigned q = 0; q + 1U < lim; q += step) {
               if (((busy[q >> 6] >> (q & 63U)) & 1ULL) == 0ULL &&
                   ((busy[(q + 1U) >> 6] >> ((q + 1U) & 63U)) & 1ULL) == 0ULL) {
                  vc->even_temp_scratch = (uint16_t)q;
                  vemit_mark_temp_busy(vc->scratch_used_mask, q);
                  vemit_mark_temp_busy(vc->scratch_used_mask, q + 1U);
                  vemit_bump_temps(vc, q + 2U);
                  *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, vc->even_temp_scratch);
                  return true;
               }
            }
         }
      }
      unsigned base = vemit_scratch_temp_base(vc);
      base = ALIGN_POT(base + MIN2(vc->next_scratch_temp, 4U), align);
      if (base + 1U > 255U)
         return false;
      vc->even_temp_scratch = (uint16_t)base;
      vemit_mark_temp_busy(vc->scratch_used_mask, base);
      vemit_mark_temp_busy(vc->scratch_used_mask, base + 1U);
      vemit_bump_temps(vc, base + 2U);
   }
   *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, vc->even_temp_scratch);
   return true;
}

static bool vemit_get_even_temp_pair(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg *out)
{
   return vemit_get_temp_pair_align(vc, 4U, out);
}

static bool vemit_alloc_scratch_temp(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg *out)
{
   unsigned slot = vc->next_scratch_temp & 3U;
   for (unsigned attempt = 0U; attempt < 4U; ++attempt) {
      slot = vc->next_scratch_temp++ & 3U;
      const uint16_t cur = vc->scratch_temp_slots[slot];
      if (cur == UINT16_MAX)
         break;
      const bool pinned =
         cur == vc->pinned_scratch_temp ||
         (cur < 128U &&
          ((vc->pinned_temps_mask[cur >> 6] >> (cur & 63U)) & 1ULL));
      if (!pinned) {
         *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, cur);
         return true;
      }
      if (attempt == 3U)
         return false;
   }
   if (vc->live_temps) {
      uint64_t busy[2];
      vemit_build_scratch_busy_mask(vc, busy);
      unsigned lim = MIN2(vc->ra_temps, 128U);
      for (unsigned t = 0; t < lim; t++) {
         if (((busy[t >> 6] >> (t & 63U)) & 1ULL) == 0ULL) {
            vc->scratch_temp_slots[slot] = (uint16_t)t;
            vemit_mark_temp_busy(vc->scratch_used_mask, t);
            vemit_bump_temps(vc, t + 1U);
            *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, t);
            return true;
         }
      }
   }
   unsigned base = vemit_scratch_temp_base(vc);
   unsigned idx = base + slot;
   if (vc->even_temp_scratch >= base && idx >= vc->even_temp_scratch)
      idx += 2U;
   if (idx > 255U)
      return false;
   vc->scratch_temp_slots[slot] = (uint16_t)idx;
   vemit_mark_temp_busy(vc->scratch_used_mask, idx);
   vemit_bump_temps(vc, idx + 1U);
   *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, idx);
   return true;
}


/* Emit canonical shipping bitwise-exact 32-bit copy (zero FTZ):
 *  - SH -> INTERNAL: shipping INT.IADD iN = sc0 + shM (12x in shipping)
 *  - SH -> TEMP/SLOT/VI: INT.IADD iN = sc0 + shM then shipping BIT_LUT16
 *    (lut=0xcccc, mask_en=0, src_sel=2, tst_op0=2 [W0[12]=1], s0=sc0, s1=iN)
 *  - TEMP/INTERNAL/SR/VI/SC -> TEMP/INTERNAL/SLOT/VI: shipping BIT_LUT16
 *    (690/690 in shipping: lut=0xcccc, mask_en=0, src_sel=2, tst_op0=2,
 *     s0=sc0, s1=src)
 *  - any -> SH: shipping BIT_LUT16 (388/388: lut=0xaaaa, mask_en=1, src_sel=3)
 */
static bool vemit_bit_mov(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg src)
{
   if (dst.bank == PCO_VOLCANIC_BANK_INTERNAL &&
       src.bank == PCO_VOLCANIC_BANK_SH) {
      return vemit_sh_to_int(vc, cc, dst, src);
   }

   if (dst.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_bit mv = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .tst_op0 = 0,
         .src_sel = 3,
         .lut = 0xaaaaU,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = src,
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      return vemit_bit(vc, mv);
   }

   if (src.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, cc, src, dst, pco_vreg_none(), &tmp))
         return false;
      src = tmp;
   }

   /* Place non-SH src in src0 (lut=0xaaaa, mask_en=1, src_sel=3, tst_op0=0):
    * src0 bits 0..6 live in words 0..1 whereas src1 bits 4..7 spill into words
    * 2..3 (+4..8 B). Matches the dst=SH form above and preserves all 32 bits.
    */
   struct pco_volcanic_bit mv = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .tst_op0 = 0,
      .src_sel = 3,
      .lut = 0xaaaaU,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = src,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, mv);
}

static bool vemit_get_mul64_temps(struct vemit_ctx *vc,
                                  struct pco_volcanic_reg t[8])
{
   if (vc->mul64_temp_scratch == UINT16_MAX) {
      unsigned base = ALIGN_POT(vemit_scratch_temp_base(vc) + 4U, 4U) + 2U;
      if (base + 7U > 255U)
         return false;
      vc->mul64_temp_scratch = (uint16_t)base;
      vemit_bump_temps(vc, base + 8U);
   }
   for (unsigned i = 0U; i < 8U; ++i)
      t[i] = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                      (uint16_t)(vc->mul64_temp_scratch + i));
   return true;
}

static bool vemit_u16_lo(struct vemit_ctx *vc,
                         enum pco_volcanic_cc cc,
                         struct pco_volcanic_reg dst,
                         struct pco_volcanic_reg src)
{
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .tst_op0 = 2, /* W0[12]=1: LUT in1 reads src1 */
      .src_sel = 3,
      .lut = 0x8888U, /* replicated 4-nibble AND(src, 0xffff) */
      .sh_c = 0,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = src,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 52), /* 0x0000ffff */
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

static bool vemit_u16_hi(struct vemit_ctx *vc,
                         enum pco_volcanic_cc cc,
                         struct pco_volcanic_reg dst,
                         struct pco_volcanic_reg src)
{
   /* Stage-4 LSR (sh_c=2) shifts LUT output (in0=src1 via mask_mode=4,
    * lut=0xaaaa) right by src0 (SC[39] = 16).
    */
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .sft1_mode = 0,
      .mask_mode = 4,
      .mask_en = true,
      .tst_op0 = 0,
      .src_sel = 3,
      .sft2_mode = 0,
      .lut = 0x0000aaaaU,
      .sh_c = 2, /* LSR */
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 39), /* 16 */
      .src1 = src,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

/* Emit at most one CTRL.OLCHK per fragment shader function.
 * imm bit 0 = PSB overlap check, bit 1 = ISP feedback overlap check.
 */
static bool vemit_ensure_olchk(struct vemit_ctx *vc)
{
   if (vc->shader->stage != MESA_SHADER_FRAGMENT || vc->emitted_olchk)
      return true;
   uint32_t olchk_imm =
      (vc->func_has_pout ? 1U : 0U) | (vc->func_has_isp_fb ? 2U : 0U);
   if (!olchk_imm)
      olchk_imm = 1U;
   if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
          .op = PCO_VOLCANIC_CTRL_OLCHK,
          .imm = olchk_imm,
       }))
      return false;
   vc->emitted_olchk = true;
   return true;
}

/* Stage a 32-bit POUT operand into a TEMP via ISA_PSB_RD.
 * Emits CTRL.OLCHK (if needed), PSB_RD (cc=EXEC_MASK, sf=D0), then
 * CTRL.NOP (fence_set=1, 0x0000029c 0x80040000) to drain D0. */
static bool vemit_pout_read_to(struct vemit_ctx *vc,
                               struct pco_volcanic_reg dst,
                               uint16_t pout_idx)
{
   if (!vemit_ensure_olchk(vc))
      return false;
   struct pco_volcanic_psb_rd rd = {
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .pout = pout_idx,
      .dst = dst,
   };
   if (!vemit_psb_rd(vc, rd))
      return false;
   return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_set = 1U,
   });
}

static bool vemit_stage_pout_read(struct vemit_ctx *vc,
                                  struct pco_volcanic_reg *reg)
{
   struct pco_volcanic_reg tmp;
   if (!vemit_alloc_scratch_temp(vc, &tmp) ||
       !vemit_pout_read_to(vc, tmp, reg->index))
      return false;
   *reg = tmp;
   return true;
}



/* Emit Volcanic FOP.FMOV (op=8): dst0 = [flr/abs/neg]src2, src0=sc0, src1=sc0. */
static bool vemit_fmov_raw(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg src,
                           bool neg,
                           bool abs,
                           bool flr)
{
   struct pco_volcanic_fop f = {
      .op = PCO_VOLCANIC_FOP_FMOV,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = src,
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_neg = neg,
      .src2_abs = abs,
      .src2_flr = flr,
   };
   return vemit_fop(vc, f);
}

static enum pco_volcanic_cc vmap_exec_cnd(enum pco_exec_cnd cnd)
{
   switch (cnd) {
   case PCO_EXEC_CND_EX_ZX:
      return PCO_VOLCANIC_CC_ALWAYS;
   case PCO_EXEC_CND_E1_ZX:
      return PCO_VOLCANIC_CC_EXEC_MASK;
   case PCO_EXEC_CND_E1_Z0:
      return PCO_VOLCANIC_CC_NOT_P0;
   case PCO_EXEC_CND_E1_Z1:
      return PCO_VOLCANIC_CC_P0;
   default:
      return PCO_VOLCANIC_CC_EXEC_MASK;
   }
}

static bool vmap_sr(const struct pvr_device_info *dev_info,
                    mesa_shader_stage stage,
                    unsigned pco_sr,
                    uint16_t *volcanic_sr_out)
{
   switch (pco_sr) {
   case PCO_SR_INST_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_INST_NUM;
      return true;
   case PCO_SR_SLOT_NUM: {
      const uint32_t cdm_csf =
         dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
                  : 5U;
      /* On CSF5+, SR[56] (LOCAL_ADDR_INST_NUM, 0..127) is the hardware
       * per-workgroup local-memory block ID shared identically across all
       * waves in a compute workgroup. Fragment tasks and CSF4 single-slot
       * workgroups use hardware USC slot ID SR[11] (0..63).
       */
      *volcanic_sr_out = (stage != MESA_SHADER_COMPUTE || cdm_csf < 5U)
                            ? PCO_VOLCANIC_SR_SLOT_NUM
                            : PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM;
      return true;
   }
   case PCO_SR_CLUSTER_NUM:
      /* Volcanic SR[9] is the 6-cluster ID (0..5), matching coeff_usc spill. */
      *volcanic_sr_out = PCO_VOLCANIC_SR_LOCAL_MEM_BASE;
      return true;
   case PCO_SR_LOCAL_ADDR_INST_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM;
      return true;
   case PCO_SR_FACE_ORIENT:
      *volcanic_sr_out = PCO_VOLCANIC_SR_FACE_ORIENT;
      return true;
   case PCO_SR_TIMER_80NS:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TIMER_LO;
      return true;
   case PCO_SR_X_P:
   case PCO_SR_TILE_X_P:
      *volcanic_sr_out = PCO_VOLCANIC_SR_PIX_X;
      return true;
   case PCO_SR_X_S:
      *volcanic_sr_out = PCO_VOLCANIC_SR_POS_SAMPLE_X;
      return true;
   case PCO_SR_Y_P:
   case PCO_SR_TILE_Y_P:
      *volcanic_sr_out = PCO_VOLCANIC_SR_PIX_Y;
      return true;
   case PCO_SR_Y_S:
      *volcanic_sr_out = PCO_VOLCANIC_SR_POS_SAMPLE_Y;
      return true;
   case PCO_SR_RENDER_TGT_ID:
      *volcanic_sr_out = PCO_VOLCANIC_SR_RENDER_TGT_ID;
      return true;
   case PCO_SR_SAMP_NUM:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TASK_OFFSET;
      return true;
   case PCO_SR_TILED_LD_COMP0 ... PCO_SR_TILED_LD_COMP3:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TILE_LD0 + (pco_sr - PCO_SR_TILED_LD_COMP0);
      return true;
   case PCO_SR_TILED_LD_COMP4 ... PCO_SR_TILED_LD_COMP7:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TILE_LD4 + (pco_sr - PCO_SR_TILED_LD_COMP4);
      return true;
   case PCO_SR_TILED_ST_COMP0 ... PCO_SR_TILED_ST_COMP3:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TILE_ST0 + (pco_sr - PCO_SR_TILED_ST_COMP0);
      return true;
   case PCO_SR_TILED_ST_COMP4 ... PCO_SR_TILED_ST_COMP7:
      *volcanic_sr_out = PCO_VOLCANIC_SR_TILE_ST4 + (pco_sr - PCO_SR_TILED_ST_COMP4);
      return true;
   default:
      return false;
   }
}

/* Order the load after the previous consumer before reusing its slot. */
static bool vemit_limm(struct vemit_ctx *vc, uint32_t value,
                       struct pco_volcanic_reg slot)
{
   return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_LIMM,
      .bcc = 1,
      .dst = slot.index,
      .imm = value,
      .fence_wait = vc->wf_batch_limit ? 0U : vemit_consume_wait(vc),
   });
}

static bool vshader_uses_const_pool(const struct vemit_ctx *vc)
{
   if (!vc->shader)
      return false;
   switch (vc->shader->stage) {
   case MESA_SHADER_COMPUTE:
      return true;
   case MESA_SHADER_VERTEX:
      return !vc->shader->is_internal &&
             !vc->shader->data.vs.gpl_prolog &&
             !vc->shader->data.volcanic.omit_ctrl_end;
   case MESA_SHADER_FRAGMENT:
      return !vc->shader->is_internal &&
             !vc->shader->data.fs.gpl_epilogue &&
             !vc->shader->data.volcanic.omit_ctrl_end;
   default:
      return false;
   }
}

/* Prefer a hardware constant, then (when allow_pool is true) the stage's
 * shared constant pool (keeping trailing headroom for draw stages), falling
 * back to an inline LIMM on draw stages when the pool or SH headroom is
 * exhausted or the caller unconditionally demotes SH back to CTRL.LIMM.
 */
static bool vemit_const_pool_u32(struct vemit_ctx *vc,
                                 uint32_t val,
                                 bool cap_fast_draw,
                                 struct pco_volcanic_reg *out)
{
   const bool is_compute = vc->shader && vc->shader->stage == MESA_SHADER_COMPUTE;
   if (!vshader_uses_const_pool(vc))
      return false;

   pco_common_data *common = &vc->shader->data.common;
   for (unsigned i = 0U; i < common->const_pool_count; ++i) {
      if (common->const_pool[i] == val) {
         *out = pco_vreg(PCO_VOLCANIC_BANK_SH,
                         (uint16_t)(common->const_pool_sh_start + i));
         return true;
      }
   }

   unsigned sh_start = common->const_pool_sh_start;
   if (common->const_pool_count == 0U) {
      sh_start = common->shareds;
      /* Preserve sh4..sh7 WGID spill BO layout if WorkGroupID is used. */
      if (is_compute &&
          common->sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count > 0U &&
          sh_start < 8U) {
         sh_start = 8U;
      }
   }

   const unsigned sh_limit =
      is_compute ? 512U
                 : ((cap_fast_draw && common->shareds <= 416U)
                       ? 416U
                       : (512U - PCO_VOLCANIC_CONST_POOL_HEADROOM));
   const unsigned sh_idx = sh_start + common->const_pool_count;
   if (common->const_pool_count >= PCO_VOLCANIC_MAX_CONST_POOL ||
       sh_idx < common->shareds ||
       sh_idx >= sh_limit)
      return false;

   if (common->const_pool_count == 0U)
      common->const_pool_sh_start = sh_start;
   const unsigned idx = common->const_pool_count++;
   common->const_pool[idx] = val;
   if (common->shareds <= sh_idx)
      common->shareds = sh_idx + 1U;

   *out = pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)sh_idx);
   return true;
}

static bool vemit_const_u32_ex(struct vemit_ctx *vc,
                               uint32_t val,
                               bool allow_pool,
                               struct pco_volcanic_reg *out)
{
   int sc = pco_volcanic_sc_lookup(val);
   if (sc >= 0) {
      *out = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
      return true;
   }

   const bool is_compute = vc->shader && vc->shader->stage == MESA_SHADER_COMPUTE;
   if (!vshader_uses_const_pool(vc) || (!is_compute && !allow_pool)) {
      if (vemit_find_slot_const(vc, val, out))
         return true;
      *out = vemit_alloc_slot(vc);
      return vemit_limm(vc, val, *out);
   }

   if (vemit_const_pool_u32(vc, val, false, out))
      return true;
   if (is_compute)
      return false;
   if (vemit_find_slot_const(vc, val, out))
      return true;
   *out = vemit_alloc_slot(vc);
   return vemit_limm(vc, val, *out);
}

static bool vemit_const_u32(struct vemit_ctx *vc,
                            uint32_t val,
                            struct pco_volcanic_reg *out)
{
   return vemit_const_u32_ex(vc, val, true, out);
}

static bool vemit_const_u32_slot(struct vemit_ctx *vc,
                                 uint32_t val,
                                 struct pco_volcanic_reg *out)
{
   return vemit_const_u32_ex(vc, val, false, out);
}


/* Compute workgroup-ID bank & fence mode (default: verbatim shipping Volcanic
 * sr9/sr56 + DMA.ST/DMA.LD spill buffer in sh4:sh5 with the stride in sh6,
 * ZERO ISA_MOV instructions):
 *  - unset / "dma_spill" (default): i0=128*sr9+sr56 (sf=W0); rN=sh6*i0[+4*c] (fw=1,sf=W1);
 *                                   DMA.LD rN <- [sh4:sh5+rN] (4B, sf=1 D0, fset=1, fw=2)
 *  - "ldmov_flat":                  Legacy W2[7]=1 LDMOV D0 with TEMP IDX_ADDR=0x00010000|4*c
 *  - "iidxread":                    Legacy W2[7]=0 IIDXREAD rN <- cs[c+#0] (D0 sf=1,fs=1)
 *  - "iidxread_w0":                 Legacy W2[7]=0 IIDXREAD rN <- cs[c+#0] (W0 sf=4,fs=0)
 *  - "ldmov":                       Legacy untagged flat-local LDMOV rN <- [r0+4*c] (W2[7]=1, D0)
 *  - "ldmov_w0":                    Legacy untagged flat-local LDMOV with Wait-Fence W0
 *  - "zero":                        Diagnostic isolation -> SC0 (FOP.FMOV sf=W0)
 *  - "vi":                          Bank 5 (VI) vi1..vi3 -> INT.IADD r0 = vi1 + sc0 (sf=W0)
 *  - "cf":                          Bank 6 (CF) + Wait-Fence W0 (sf=4, fs=0) -> 0xc00ba0ca
 *  - "cf_d0":                       Bank 6 (CF) + Desched-Fence D0 (sf=1, fs=1) -> 0x4003a8ca 0x80000808
 *  - "cs":                          Direct Bank 9 (CS) + Wait-Fence W0 (sf=4, fs=0) -> 0xc00b804a
 */
enum pco_volcanic_wgid_mode {
   PCO_VOLCANIC_WGID_DMA_SPILL = 0,
   PCO_VOLCANIC_WGID_LDMOV_FLAT = 1,
   PCO_VOLCANIC_WGID_IIDXREAD = 2,
   PCO_VOLCANIC_WGID_IIDXREAD_W0 = 3,
   PCO_VOLCANIC_WGID_LDMOV = 4,
   PCO_VOLCANIC_WGID_LDMOV_W0 = 5,
   PCO_VOLCANIC_WGID_ZERO = 6,
   PCO_VOLCANIC_WGID_VI = 7,
   PCO_VOLCANIC_WGID_CF_W0 = 8,
   PCO_VOLCANIC_WGID_CF_D0 = 9,
   PCO_VOLCANIC_WGID_CS_W0 = 10,
};

static enum pco_volcanic_wgid_mode vget_wgid_mode(const struct pvr_device_info *dev_info)
{
   const char *env = getenv("PVR_VOLCANIC_WGID_BANK");
   if (!env || !env[0]) {
      const uint32_t cdm_csf =
         dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U) : 5U;
      return cdm_csf < 5U ? PCO_VOLCANIC_WGID_CS_W0 : PCO_VOLCANIC_WGID_DMA_SPILL;
   }
   if (strcmp(env, "dma_spill") == 0)
      return PCO_VOLCANIC_WGID_DMA_SPILL;
   if (strcmp(env, "ldmov_flat") == 0)
      return PCO_VOLCANIC_WGID_LDMOV_FLAT;
   if (strcmp(env, "iidxread") == 0)
      return PCO_VOLCANIC_WGID_IIDXREAD;
   if (strcmp(env, "iidxread_w0") == 0)
      return PCO_VOLCANIC_WGID_IIDXREAD_W0;
   if (strcmp(env, "ldmov") == 0)
      return PCO_VOLCANIC_WGID_LDMOV;
   if (strcmp(env, "ldmov_w0") == 0)
      return PCO_VOLCANIC_WGID_LDMOV_W0;
   if (strcmp(env, "zero") == 0)
      return PCO_VOLCANIC_WGID_ZERO;
   if (strcmp(env, "vi") == 0)
      return PCO_VOLCANIC_WGID_VI;
   if (strcmp(env, "cf") == 0)
      return PCO_VOLCANIC_WGID_CF_W0;
   if (strcmp(env, "cf_d0") == 0)
      return PCO_VOLCANIC_WGID_CF_D0;
   if (strcmp(env, "cs") == 0)
      return PCO_VOLCANIC_WGID_CS_W0;
   return PCO_VOLCANIC_WGID_DMA_SPILL;
}

static bool vref_const_val(pco_ref ref, uint32_t *val)
{
   if (pco_ref_is_imm(ref)) {
      *val = pco_ref_get_imm(ref);
      return true;
   }
   if (!pco_ref_is_reg(ref))
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   if (cls == PCO_REG_CLASS_CONST)
      return pco_rogue_const_reg_val(ref.val, val);
   if (cls != PCO_REG_CLASS_VOLCANIC_CONST || ref.val >= PCO_VOLCANIC_SC_COUNT)
      return false;
   *val = pco_volcanic_sc_table[ref.val];
   return true;
}

static bool vmap_ref(struct vemit_ctx *vc, pco_ref ref, struct pco_volcanic_reg *out)
{
   if (pco_ref_is_null(ref)) {
      *out = pco_vreg_none();
      return true;
   }

   if (pco_ref_is_imm(ref)) {
      return vemit_const_u32(vc, pco_ref_get_imm(ref), out);
   }

   if (pco_ref_is_pred(ref)) {
      if (ref.val == PCO_PRED_P0) {
         *out = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0);
         return true;
      }
      return false;
   }

   if (!pco_ref_is_reg(ref))
      return false;

   switch (pco_ref_get_reg_class(ref)) {
   case PCO_REG_CLASS_TEMP:
      if (ref.val > 255)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_VTXIN:
      if (ref.val > 127)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SHARED:
      if (ref.val > 511)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_COEFF:
      if (vc->shader->stage == MESA_SHADER_COMPUTE) {
         if (vc->shader->data.cs.multislot_slot_cs &&
             ref.val == PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG) {
            *out = pco_vreg(PCO_VOLCANIC_BANK_CS,
                            PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG);
            return true;
         }
         const enum pco_volcanic_wgid_mode wmode =
            vget_wgid_mode(vc->shader->ctx->dev_info);
         if (wmode == PCO_VOLCANIC_WGID_ZERO) {
            *out = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            return true;
         }
         if (wmode == PCO_VOLCANIC_WGID_VI) {
            /* Compute workgroup_id.xyz is delivered to Unified Store vi1..vi3
             * (leaving vi0 for local_invocation_index).
             */
            if (ref.val + 1U > 127U)
               return false;
            *out = pco_vreg(PCO_VOLCANIC_BANK_VI, (uint16_t)(ref.val + 1U));
            return true;
         }
         if (wmode == PCO_VOLCANIC_WGID_DMA_SPILL ||
             wmode == PCO_VOLCANIC_WGID_LDMOV_FLAT ||
             wmode == PCO_VOLCANIC_WGID_IIDXREAD ||
             wmode == PCO_VOLCANIC_WGID_IIDXREAD_W0 ||
             wmode == PCO_VOLCANIC_WGID_LDMOV ||
             wmode == PCO_VOLCANIC_WGID_LDMOV_W0 ||
             wmode == PCO_VOLCANIC_WGID_CS_W0) {
            if (ref.val > 1023)
               return false;
            *out = pco_vreg(PCO_VOLCANIC_BANK_CS, (uint16_t)ref.val);
            return true;
         }
      }
      if (ref.val > 395U)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SLOT:
      if (ref.val > 15)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SLOT, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_INTERN:
      if (ref.val > 7)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_PIXOUT:
      if (ref.val > 31)
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_POUT, (uint16_t)ref.val);
      return true;

   case PCO_REG_CLASS_SPEC: {
      uint16_t vsr = 0;
      if (!vmap_sr(vc->pco_ctx ? vc->pco_ctx->dev_info : NULL,
                   vc->shader ? vc->shader->stage : MESA_SHADER_COMPUTE,
                   ref.val, &vsr))
         return false;
      *out = pco_vreg(PCO_VOLCANIC_BANK_SR, vsr);
      return true;
   }

   case PCO_REG_CLASS_CONST:
   case PCO_REG_CLASS_VOLCANIC_CONST: {
      uint32_t val = 0;
      if (!vref_const_val(ref, &val))
         return false;
      return vemit_const_u32(vc, val, out);
   }

   default:
      return false;
   }
}

static void vssbo_invalidate_temp(struct vemit_ctx *vc, uint16_t reg);

static bool vwgid_instr_is_axis_load_any_dst(const pco_instr *in,
                                             unsigned axis,
                                             uint16_t *dst_temp_out)
{
   if (!in ||
       (in->op != PCO_OP_MOV && in->op != PCO_OP_MBYP &&
        in->op != PCO_OP_PCK && in->op != PCO_OP_PCK_PROG &&
        in->op != PCO_OP_UNPCK))
      return false;
   if (pco_instr_has_exec_cnd(in) &&
       vmap_exec_cnd(pco_instr_get_exec_cnd(in)) != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;
   if (pco_instr_has_rpt(in) && pco_instr_get_rpt(in) != 1U)
      return false;
   if (pco_instr_has_end(in) && pco_instr_get_end(in))
      return false;
   if (pco_instr_has_olchk(in) && pco_instr_get_olchk(in))
      return false;
   if (!pco_ref_is_temp(in->dest[0]) ||
       pco_ref_get_chans(in->dest[0]) != 1U)
      return false;
   if (!pco_ref_is_hwreg(in->src[0]) ||
       pco_ref_get_reg_class(in->src[0]) != PCO_REG_CLASS_COEFF ||
       pco_ref_get_chans(in->src[0]) != 1U ||
       in->src[0].val != axis)
      return false;
   const uint16_t dst_temp = (uint16_t)in->dest[0].val;
   /* Ensure no other dest or src touches dst_temp. */
   pco_foreach_instr_dest (pd, in) {
      if (pd == &in->dest[0])
         continue;
      if (pco_ref_is_temp(*pd)) {
         unsigned d0 = pd->val;
         unsigned d1 = d0 + MAX2(pco_ref_get_chans(*pd), 1U);
         if (dst_temp >= d0 && dst_temp < d1)
            return false;
      }
   }
   pco_foreach_instr_src (ps, in) {
      if (ps == &in->src[0])
         continue;
      if (pco_ref_is_temp(*ps)) {
         unsigned s0 = ps->val;
         unsigned s1 = s0 + MAX2(pco_ref_get_chans(*ps), 1U);
         if (dst_temp >= s0 && dst_temp < s1)
            return false;
      }
   }
   if (dst_temp_out)
      *dst_temp_out = dst_temp;
   return true;
}

static bool vwgid_instr_is_axis_load(const pco_instr *in,
                                     unsigned axis,
                                     uint16_t dst_temp)
{
   uint16_t got = UINT16_MAX;
   return vwgid_instr_is_axis_load_any_dst(in, axis, &got) && got == dst_temp;
}

static inline bool vwgid_temp_live(const pco_instr *in, uint16_t idx)
{
   if (!in || !in->live_temps || idx >= 128U)
      return true;
   return ((in->live_temps_mask[idx >> 6] >> (idx & 63U)) & 1ULL) != 0ULL;
}

static bool vwgid_instr_touches_temp(const pco_instr *in, uint16_t temp_idx)
{
   pco_foreach_instr_dest (pd, in) {
      if (!pco_ref_is_temp(*pd))
         continue;
      unsigned d0 = pd->val;
      unsigned d1 = d0 + MAX2(pco_ref_get_chans(*pd), 1U);
      if (temp_idx >= d0 && temp_idx < d1)
         return true;
   }
   pco_foreach_instr_src (ps, in) {
      if (!pco_ref_is_temp(*ps))
         continue;
      unsigned s0 = ps->val;
      unsigned s1 = s0 + MAX2(pco_ref_get_chans(*ps), 1U);
      if (temp_idx >= s0 && temp_idx < s1)
         return true;
   }
   return false;
}

static bool vwgid_op_safe_to_scan(const pco_instr *in)
{
   switch (in->op) {
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_FABS:
   case PCO_OP_FNEG:
   case PCO_OP_FADD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_UNPCK:
   case PCO_OP_FCEIL:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FRCP:
   case PCO_OP_FRED:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_FSINC:
   case PCO_OP_FEXP:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FSIGN:
   case PCO_OP_COPYSIGN:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_ISIGN:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_BFI:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_SEXT_BYTE:
   case PCO_OP_ALIGN_DOWN:
   case PCO_OP_UDOT8:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_SCMP:
   case PCO_OP_TSTZ:
   case PCO_OP_PSEL:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_WDF:
      return true;
   default:
      return false;
   }
}

static void vemit_mark_persistent_busy(struct vemit_ctx *vc, uint64_t busy[2]);

static bool vwgid_temp_is_free_for_pin(struct vemit_ctx *vc, uint16_t idx)
{
   if (idx >= vc->ra_temps || idx >= 128U)
      return false;
   uint64_t busy[2] = {
      vc->scratch_used_mask[0] | vc->pinned_temps_mask[0] | vc->wgid_pin_mask[0],
      vc->scratch_used_mask[1] | vc->pinned_temps_mask[1] | vc->wgid_pin_mask[1],
   };
   vemit_mark_persistent_busy(vc, busy);
   if (vc->int_promo[0].valid && vc->int_promo[0].temp_idx < 128U)
      vemit_mark_temp_busy(busy, vc->int_promo[0].temp_idx);
   if (vc->int_promo[1].valid && vc->int_promo[1].temp_idx < 128U)
      vemit_mark_temp_busy(busy, vc->int_promo[1].temp_idx);
   return (busy[idx >> 6] & (1ULL << (idx & 63U))) == 0ULL;
}

static unsigned vwgid_coalesce_chans(struct vemit_ctx *vc,
                                     struct pco_volcanic_reg dst,
                                     unsigned axis)
{
   if (axis >= 2U || dst.bank != PCO_VOLCANIC_BANK_TEMP || vc->brlt_depth ||
       !vc->cur_pco_instr || !vc->cur_pco_instr->parent_block)
      return 1U;
   pco_instr *const cur = vc->cur_pco_instr;
   if (!vwgid_instr_is_axis_load(cur, axis, dst.index))
      return 1U;
   const pco_instr *prev = pco_prev_instr(cur);
   if (prev && prev->parent_block == cur->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return 1U;

   unsigned max_chans = 3U - axis;
   unsigned best = 1U;
   bool can_try[3] = { false, false, false };
   bool dead_borrow[3] = { false, false, false };
   for (unsigned k = 1U; k < max_chans; ++k) {
      uint16_t t = (uint16_t)(dst.index + k);
      if (!vwgid_temp_is_free_for_pin(vc, t) ||
          vc->wgid_cache[axis + k].valid ||
          vwgid_instr_touches_temp(cur, t))
         break;
      can_try[k] = true;
      dead_borrow[k] = !vwgid_temp_live(cur, t);
   }
   if (!can_try[1])
      return 1U;

   pco_block *const block = cur->parent_block;
   unsigned scanned = 0U;
   for (pco_instr *in = pco_next_instr(cur);
        in && in->parent_block == block && scanned < 40U;
        in = pco_next_instr(in), ++scanned) {
      if (!vwgid_op_safe_to_scan(in))
         break;
      const unsigned target_k = best;
      const uint16_t target_t = (uint16_t)(dst.index + target_k);
      uint16_t match_dst = UINT16_MAX;
      if (vwgid_instr_is_axis_load_any_dst(in, axis + target_k, &match_dst)) {
         const pco_instr *after = pco_next_instr(in);
         const bool after_ok = !after || after->parent_block != block ||
                               !vwgid_temp_live(after, target_t);
         if (match_dst == target_t ||
             (dead_borrow[target_k] &&
              !vwgid_instr_touches_temp(in, target_t) &&
              !vwgid_temp_live(in, target_t) &&
              after_ok)) {
            best = target_k + 1U;
            if (best >= max_chans || !can_try[best])
               break;
            continue;
         }
         break;
      }
      for (unsigned k = best; k < max_chans; ++k) {
         if (!can_try[k])
            break;
         const uint16_t tk = (uint16_t)(dst.index + k);
         if (vwgid_instr_touches_temp(in, tk)) {
            for (unsigned j = k; j < max_chans; ++j)
               can_try[j] = false;
            break;
         }
         if (vwgid_temp_live(in, tk))
            dead_borrow[k] = false;
      }
      if (!can_try[best])
         break;
   }
   return best;
}

static bool vemit_wgid_spill_env_uncached(struct vemit_ctx *vc)
{
   if (vc->wgid_spill_uncached < 0) {
      const char *uncached_env = getenv("PVR_VOLCANIC_SPILL_UNCACHED");
      vc->wgid_spill_uncached =
         (uncached_env && uncached_env[0] == '1' && uncached_env[1] == '\0') ? 1 : 0;
   }
   return vc->wgid_spill_uncached != 0;
}

static bool vemit_wgid_spill_env_coherent(struct vemit_ctx *vc)
{
   if (vc->wgid_spill_coherent < 0) {
      vc->wgid_spill_coherent =
         debug_get_bool_option("PVR_VOLCANIC_SPILL_COHERENT", false) ? 1 : 0;
   }
   return vc->wgid_spill_coherent != 0;
}

static bool vemit_wgid_coeff_default_mode(struct vemit_ctx *vc)
{
   if (vc->wgid_coeff_default < 0) {
      const char *writer = getenv("PVR_VOLCANIC_COEFF_USC_MODE");
      vc->wgid_coeff_default =
         (!writer || !writer[0] || strcmp(writer, "dma_spill") == 0) ? 1 : 0;
   }
   return vc->wgid_coeff_default != 0;
}

/* Compute the spill slot and read a scalar axis or the contiguous XYZ row. */
static bool vemit_wgid_spill(struct vemit_ctx *vc,
                            struct pco_volcanic_reg dst,
                            unsigned axis,
                            unsigned chans)
{
   if (axis > 2U || chans == 0U || axis + chans > 3U ||
       dst.bank != PCO_VOLCANIC_BANK_TEMP)
      return false;

   /* Reuse live unmodified wgid[axis] without emitting a spill DMA. */
   if (chans == 1U && vc->wgid_cache[axis].valid) {
      const struct pco_volcanic_reg cached = vc->wgid_cache[axis].reg;
      if (cached.bank == PCO_VOLCANIC_BANK_TEMP && cached.index == dst.index) {
         vemit_wgid_unpin_temp(vc, dst.index);
         return true;
      }
      return vemit_bit_mov(vc, PCO_VOLCANIC_CC_EXEC_MASK, dst, cached);
   }
   if (chans == 3U &&
       vc->wgid_cache[0].valid && vc->wgid_cache[1].valid &&
       vc->wgid_cache[2].valid &&
       vc->wgid_cache[0].reg.bank == PCO_VOLCANIC_BANK_TEMP &&
       vc->wgid_cache[0].reg.index == dst.index &&
       vc->wgid_cache[1].reg.bank == PCO_VOLCANIC_BANK_TEMP &&
       vc->wgid_cache[1].reg.index == dst.index + 1U &&
       vc->wgid_cache[2].reg.bank == PCO_VOLCANIC_BANK_TEMP &&
       vc->wgid_cache[2].reg.index == dst.index + 2U) {
      for (unsigned k = 0U; k < 3U; ++k)
         vemit_wgid_unpin_temp(vc, (uint16_t)(dst.index + k));
      return true;
   }

   unsigned emit_chans = chans;
   if (chans == 1U)
      emit_chans = vwgid_coalesce_chans(vc, dst, axis);

   if (!vc->wgid_i0_valid && !vemit_flush_int_promo(vc, 0U))
      return false;

   uint8_t mul_fw = 0U;
   if (!vc->wgid_i0_valid) {
      if (vc->active_wf != 0U) {
         struct pco_volcanic_ctrl nop = {
            .op = PCO_VOLCANIC_CTRL_NOP,
         };
         if (!vemit_ctrl(vc, nop))
            return false;
      }
      /* The load below waits on D0 anyway. Drain a pending SMP first, as these
       * packets bypass the hazard checks and dst may hold its operands.
       */
      if (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))
         return false;
      static const uint32_t wgid_slot_imad[4] = {
         0x500042f0U, 0x01d0ad0dU, 0x040c0c98U, 0x80000080U,
      };
      if (!vemit_append_words(vc, wgid_slot_imad, 4U))
         return false;
      vc->int_sh[0].valid = false;
      vc->wgid_i0_valid = true;
      mul_fw = 1U; /* wait W0 (i0) */
   } else {
      if (vc->active_wf & 2U) {
         struct pco_volcanic_ctrl nop = {
            .op = PCO_VOLCANIC_CTRL_NOP,
         };
         if (!vemit_ctrl(vc, nop))
            return false;
      }
      if (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))
         return false;
      if (vc->active_wf == 1U) {
         mul_fw = 1U; /* wait W0 directly without CTRL.NOP */
         vemit_clear_wait(vc, 1U);
      }
   }

   struct pco_volcanic_int mul = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT, /* W1 */
      .fence_wait = mul_fw,
      .res_fmt = axis == 0 ? PCO_VOLCANIC_INT_ALU_MUL
                          : PCO_VOLCANIC_INT_ALU_MAD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 6), /* spill stride */
      .src1 = axis == 0 ? pco_vreg(PCO_VOLCANIC_BANK_SC, 0) :
              axis == 1 ? pco_vreg(PCO_VOLCANIC_BANK_SC, 61) : /* 4 */
                          pco_vreg(PCO_VOLCANIC_BANK_SC, 46),  /* 8 */
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .src1_fmt = axis == 0 ? PCO_VOLCANIC_INT_FMT_U8
                           : PCO_VOLCANIC_INT_FMT_S32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_S32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   uint32_t mul_w[4];
   unsigned mul_len = pco_volcanic_encode_int(&mul, mul_w);
   if (!vemit_append_words(vc, mul_w, mul_len))
      return false;

   const bool spill_uncached = vemit_wgid_spill_env_uncached(vc);
   struct pco_volcanic_dma ld = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = 1U, /* Desched-Fence D0 */
      .fence_set = 1U,
      .fence_wait = 2U, /* wait W1 (dst byte offset) */
      .cache_bypass = spill_uncached,
      .cache_coherent = spill_uncached || vemit_wgid_spill_env_coherent(vc),
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4), /* spill BO VA */
      .addr_off = dst,
      .dst = dst,
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, emit_chans * 4U),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   uint32_t ld_w[4];
   unsigned ld_len = pco_volcanic_encode_dma(&ld, ld_w);
   vc->shader->data.volcanic.dma_loads++;
   vc->shader->data.volcanic.dma_load_waits++;
   if (!vemit_append_words(vc, ld_w, ld_len))
      return false;

   vc->wf_tail.fence = 0U;
   vc->wf_chain_start = UINT32_MAX;
   vc->elided_shift_sh_instr = NULL;
   vemit_invalidate_smp_slot_reg(vc, dst, emit_chans);
   if (vc->p0_valid && vreg_overlap(dst, emit_chans, vc->p0_src, 1U))
      vc->p0_valid = false;
   for (unsigned a = 0U; a < ARRAY_SIZE(vc->wgid_cache); ++a) {
      if (vc->wgid_cache[a].valid &&
          vreg_overlap(dst, emit_chans, vc->wgid_cache[a].reg, 1U))
         vemit_wgid_clear_cache_slot(vc, a);
   }
   for (unsigned k = 0U; k < emit_chans; ++k) {
      uint16_t r = (uint16_t)(dst.index + k);
      vssbo_invalidate_temp(vc, r);
      if (r < ARRAY_SIZE(vc->temp_sh_sum))
         vc->temp_sh_sum[r].valid = false;
      vemit_invalidate_temp_copy(vc, r);
      if (r < ARRAY_SIZE(vc->temp_u5))
         vc->temp_u5[r] = false;
      if (r < ARRAY_SIZE(vc->temp_const))
         vc->temp_const[r].valid = false;
      if (axis + k < ARRAY_SIZE(vc->wgid_cache)) {
         vc->wgid_cache[axis + k].valid = true;
         vc->wgid_cache[axis + k].reg = pco_vreg(PCO_VOLCANIC_BANK_TEMP, r);
         if (k >= chans && r < 128U)
            vc->wgid_pin_mask[r >> 6] |= 1ULL << (r & 63U);
      }
   }
   return true;
}

/* Helper to emit an ISA_MOV copy (CS/CF <-> TEMP/SH/VI).
 * Volcanic Two-Fence Scoreboard rules:
 *  - Copying from Common Store (src.bank == CS) or compute CF in "cf" mode:
 *    MUST use Wait-Fence W0 (sf=4, fence_set=0; 1-dw 0xc00b804a for r0=cs0,
 *    0xc00ba0ca for r0=cf0) and mark W0 pending so the first consumer of dst
 *    emits fence_wait=1.
 *  - Other async ISA_MOV ops (e.g. PCK/UNPCK, CF->TEMP in non-compute or
 *    "cf_d0" mode): emit Desched-Fence D0 (sf=1, fence_set=1; 2-dw
 *    0x4003a8ca 0x80000808 for r0=cf0) with consumer fence_wait=0.
 */
static bool vemit_mov_convert_ex(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 struct pco_volcanic_reg dst,
                                 struct pco_volcanic_reg src,
                                 uint16_t conv_fmt_imm,
                                 unsigned count,
                                 unsigned src_count,
                                 unsigned dst_count)
{
   if (src.bank == PCO_VOLCANIC_BANK_CS &&
       vc->shader->stage == MESA_SHADER_COMPUTE &&
       !(vc->shader->data.cs.multislot_slot_cs &&
         src.index == PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG)) {
      const enum pco_volcanic_wgid_mode wmode =
         vget_wgid_mode(vc->shader->ctx->dev_info);
      if (wmode == PCO_VOLCANIC_WGID_DMA_SPILL) {
         /* Verbatim shipping Volcanic compute WorkGroupID spill load (Option B
          * compact 8-SH layout: sh4:sh5 = spill BO VA, sh6 = spill stride,
          * ZERO ISA_MOV, ZERO extra TEMP registers):
          *   1. i0  = 128*sr9 + sr56           (4 dw, sf=W0, fw=0)
          *   2. dst = sh6 * i0 [+ comp*4]      (3 dw, fw=1 W0, sf=W1)
          *   3. DMA.LD dst <- [sh4:sh5 + dst]  (4 dw, 4B, sf=1 D0, fset=1, fw=2 W1)
          * Note: DMA.LD waits on W1 (fw=2) while setting D0 (sf_num=0):
          * ((2 >> 0) & 1) == 0 -> ZERO Error 395; active_wf ends at 0 so the
          * consumer INT.IMUL emits fw=0.
          */
         if (!conv_fmt_imm)
            return vemit_wgid_spill(vc, dst, src.index, 1);

         /* The spill load only supplies one raw WorkGroupID component.
          * Feed it to the normal conversion below. Reuse a TEMP destination
          * only if the load and the conversion write the same lanes.
          */
         if (src_count > 1)
            return false;

         if (src.index < ARRAY_SIZE(vc->wgid_cache) &&
             vc->wgid_cache[src.index].valid) {
            const struct pco_volcanic_reg cached = vc->wgid_cache[src.index].reg;
            vemit_wgid_unpin_temp(vc, cached.index);
            src = cached;
         } else {
            struct pco_volcanic_reg raw = dst;
            if (cc != PCO_VOLCANIC_CC_EXEC_MASK || dst.bank != PCO_VOLCANIC_BANK_TEMP) {
               if (!vemit_alloc_scratch_temp(vc, &raw))
                  return false;
            }
            if (!vemit_wgid_spill(vc, raw, src.index, 1))
               return false;
            src = raw;
         }
      }
      if (wmode == PCO_VOLCANIC_WGID_LDMOV_FLAT) {
         /* Materialize flat-local address (0x00010000 | byte_off) into a
          * dedicated dead scratch TEMP via CTRL.LIMM + bitwise-exact ISA_INT
          * IADD (never FOP.FMOV, which flushes denormals < 0x00800000 to 0),
          * then emit W2[7]=1 LDMOV D0 waiting on r_addr's Wait-Fence
          * (fw=1/2 -> sf=1 D0, fence_set=1, consumer fw=0).
          */
         const uint32_t flat_addr = 0x00010000U | ((uint32_t)src.index * 4U);
         struct pco_volcanic_reg sl = vemit_alloc_slot(vc);
         struct pco_volcanic_ctrl limm = {
            .op = PCO_VOLCANIC_CTRL_LIMM,
            .bcc = 1, /* shipping unconditional CTRL.LIMM (W1[10]=1) */
            .dst = (uint8_t)sl.index,
            .imm = flat_addr,
         };
         struct pco_volcanic_reg r_addr;
         if (!vemit_ctrl(vc, limm) ||
             !vemit_get_even_temp_pair(vc, &r_addr))
            return false;
         struct pco_volcanic_int imov = {
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .dest_mask = true,
            .pred_out_en = false,
            .dst0 = r_addr,
            .dst1 = pco_vreg_none(),
            .src0 = sl,
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         };
         if (!vemit_int(vc, imov))
            return false;
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = cc,
            .sf = 1U,
            .fence_set = 1U,
            .elem_size = 0U,
            .cs_mem_en = true,
            .dst = dst,
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0), /* dummy TEMP[0] */
            .bst_len = r_addr, /* HW IDX_ADDR = TEMP[r_addr] (0x00010000 | byte_off) */
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         return vemit_mov(vc, m);
      }
      if (wmode == PCO_VOLCANIC_WGID_IIDXREAD ||
          wmode == PCO_VOLCANIC_WGID_IIDXREAD_W0) {
         const bool use_d0 = (wmode == PCO_VOLCANIC_WGID_IIDXREAD);
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV, /* mov_mode=1, W2[7]=0 -> IIDXREAD */
            .cc = cc,
            /* Indexed Common Store IIDXREAD (W2[7]=0, Bank 9 CS) defaults to
             * Desched-Fence D0 (sf=1, fence_set=1) with consumer fw=0; opt-in
             * "iidxread_w0" uses Wait-Fence W0 (sf=4, fence_set=0 -> 1-dw elided).
             */
            .sf = use_d0 ? 1U : 4U,
            .fence_set = use_d0 ? 1U : 0U,
            .elem_size = 0U,
            .cs_mem_en = false,
            .dst = dst,
            .src = src,
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0), /* HW IDX_ADDR = #0 */
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm), /* HW IDX_MOD = #0 */
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0), /* HW CONV_FMT = 0 (32b) */
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1), /* HW BST_LEN = 1 */
         };
         return vemit_mov(vc, m);
      }
      if (wmode == PCO_VOLCANIC_WGID_LDMOV ||
          wmode == PCO_VOLCANIC_WGID_LDMOV_W0) {
         const bool use_d0 = (wmode == PCO_VOLCANIC_WGID_LDMOV);
         struct pco_volcanic_mov m = {
            .mov_mode = PCO_VOLCANIC_MOV_LDMOV,
            .cc = cc,
            /* Legacy flat-local LDMOV (W2[7]=1) kept for A/B diagnostics. */
            .sf = use_d0 ? 1U : 4U,
            .fence_set = use_d0 ? 1U : 0U,
            .elem_size = 0U,
            .cs_mem_en = true,
            .dst = dst,
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
            .bst_len = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(src.index * 4U)),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         return vemit_mov(vc, m);
      }
   }

   const bool int_to_float = conv_fmt_imm == 66U || conv_fmt_imm == 67U ||
                             conv_fmt_imm == 70U || conv_fmt_imm == 84U ||
                             conv_fmt_imm == 85U || conv_fmt_imm == 95U;
   const bool use_w0 =
      (int_to_float && vc->mov_wf && src.bank == PCO_VOLCANIC_BANK_TEMP &&
       dst.bank == PCO_VOLCANIC_BANK_TEMP) ||
      (src.bank == PCO_VOLCANIC_BANK_CS) ||
      (src.bank == PCO_VOLCANIC_BANK_CF &&
       vc->shader->stage == MESA_SHADER_COMPUTE &&
       vget_wgid_mode(vc->shader->ctx->dev_info) == PCO_VOLCANIC_WGID_CF_W0);
   /* Graphics conversions prefer D0 when W0 is idle or renameable to W1,
    * and fall back to D1 when W0 cannot be renamed (e.g. a BIT/FOP/INT chain
    * rooted at a prior D0 wait, or a back-to-back MOV D0), avoiding a
    * CTRL.NOP W1 drain while preserving the desched-fence handoff.
    */
   const bool gfx_d_handoff =
      vc->shader->stage != MESA_SHADER_COMPUTE && !use_w0 &&
      conv_fmt_imm != 0U;
   if (gfx_d_handoff && vc->wf_tail_enabled && vc->active_wf == 1U &&
       !vc->wf0_from_mov_d0 &&
       (!vc->uvsw_d0_pending || !vc->d0_waited_wf1))
      vemit_try_rename_w0_to_w1(vc);
   const bool use_d1 =
      (vc->shader->stage == MESA_SHADER_COMPUTE && int_to_float &&
       vc->active_wf == 1U) ||
      (gfx_d_handoff && vc->wf_tail_enabled && vc->active_wf == 1U &&
       (!vc->uvsw_d0_pending || !vc->d0_waited_wf1));
   const uint8_t desched = use_d1 ? 2U : 1U;
   struct pco_volcanic_mov m = {
      .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
      .cc = cc,
      .sf = use_w0 ? 4U : desched,
      .fence_set = use_w0 ? 0U : desched,
      .elem_size = 0,
      .dst = dst,
      .src = src,
      .bst_len = pco_vreg_none(),
      /* 614/614 shipping DXT-48-1536 ISA_MOV keep +0x38 (conv_fmt) = IMM(0)
       * and encode the pack/unpack conversion format in +0x40 (idx_addr).
       */
      .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
      .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, conv_fmt_imm),
      .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, count),
   };
   if (src.bank == PCO_VOLCANIC_BANK_CF) {
      m.elem_size = (uint8_t)(src.index % 3U);
      m.src.index = (uint16_t)(src.index / 3U);
   }
   if (!vemit_mov_ex(vc, m, src_count, dst_count))
      return false;
   if ((vc->shader->stage != MESA_SHADER_COMPUTE || vc->mov_wf) &&
       !use_w0 && conv_fmt_imm != 0U &&
       ((m.sf == 1U && m.fence_set == 1U) ||
        (m.sf == 2U && m.fence_set == 2U))) {
      /* Async PCK/UNPCK wrote dst under D0 (fence 1) or D1 (fence 2); force
       * the next conflicting consumer/overwriter (e.g. ISA_PSB_WR POUTWRITE or
       * compute TAP reusing src temps) to wait on that fence.
       */
      const unsigned idx = m.sf - 1U;
      vc->active_wf |= (uint8_t)(1U << idx);
      if (idx == 0U && vc->shader->stage != MESA_SHADER_COMPUTE)
         vc->wf0_from_mov_d0 = true;
      else if (idx != 0U)
         vc->d0_waited_wf1 = false;
      if (vc->wf_batch_limit) {
         vc->wf[idx].count = 1U;
         vc->wf[idx].dedicated = true;
         vwf_mark(vc->wf[idx].writes,
                  (struct vwf_range){ dst, dst_count ? dst_count : count });
         vwf_mark(vc->wf[idx].reads,
                  (struct vwf_range){ m.src, src_count ? src_count : count });
      }
   }
   return true;
}

static bool vemit_mov_convert(struct vemit_ctx *vc,
                              enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg dst,
                              struct pco_volcanic_reg src,
                              uint16_t conv_fmt_imm,
                              unsigned count)
{
   return vemit_mov_convert_ex(vc, cc, dst, src, conv_fmt_imm, count, 0U, 0U);
}

static bool vemit_mov_simple(struct vemit_ctx *vc,
                             enum pco_volcanic_cc cc,
                             struct pco_volcanic_reg dst,
                             struct pco_volcanic_reg src)
{
   return vemit_mov_convert(vc, cc, dst, src, 0, 1);
}

/* Ensure a source operand is in a bank accepted by the target slot ranges. */
static bool vemit_stage_src(struct vemit_ctx *vc,
                            enum pco_volcanic_cc cc,
                            const struct vslot_range *ranges,
                            unsigned num_ranges,
                            struct pco_volcanic_reg *reg)
{
   uint32_t dummy;
   if (vslot_encode(ranges, num_ranges, *reg, &dummy))
      return true;

   /* Packet 54 §2.3: POUT blend-feedback read -> ISA_PSB_RD into TEMP. */
   if (reg->bank == PCO_VOLCANIC_BANK_POUT) {
      if (!vemit_stage_pout_read(vc, reg))
         return false;
      return vslot_encode(ranges, num_ranges, *reg, &dummy);
   }

   /* CS/CF -> stage via ISA_MOV into a dedicated scratch TEMP. */
   if (reg->bank == PCO_VOLCANIC_BANK_CS || reg->bank == PCO_VOLCANIC_BANK_CF) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) ||
          !vemit_mov_simple(vc, cc, tmp, *reg))
         return false;
      *reg = tmp;
      return vslot_encode(ranges, num_ranges, *reg, &dummy);
   }

   /* Vertex output and pixel-store sources accept SLOT, but not SC.
    * Stage literals there so asynchronous output does not read a scratch
    * TEMP that the next instruction may overwrite.
    */
   if (vc->shader->stage != MESA_SHADER_COMPUTE && reg->bank == PCO_VOLCANIC_BANK_SC &&
       vslot_encode(ranges, num_ranges, pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0), &dummy)) {
      const uint32_t val = pco_volcanic_sc_table[reg->index];
      struct pco_volcanic_reg slot;
      if (!vemit_find_slot_const(vc, val, &slot)) {
         slot = vemit_alloc_slot(vc);
         if (!vemit_limm(vc, val, slot))
            return false;
      }
      *reg = slot;
      return true;
   }

   /* Stage disallowed source bank into INTERNAL scratch via canonical bitwise-exact
    * BIT_LUT16 (0x38, lut=0xaaaa) — never CTRL.LIMM (0/577 shipping compute),
    * never ISA_INT IADD TEMP+SC->INTERNAL (unshipped), and never FOP.FMOV (FTZ).
    */
   struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
   if (vslot_encode(ranges, num_ranges, tmp, &dummy) &&
       vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), *reg, &dummy)) {
      if (!vemit_bit_mov(vc, cc, tmp, *reg))
         return false;
      *reg = tmp;
      return true;
   }

   /* Fallback for operand slots that accept TEMP but not INTERNAL (e.g. AF32). */
   if (vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), *reg, &dummy)) {
      struct pco_volcanic_reg rtmp;
      if (vemit_alloc_scratch_temp(vc, &rtmp) &&
          vslot_encode(ranges, num_ranges, rtmp, &dummy)) {
         if (!vemit_bit_mov(vc, cc, rtmp, *reg))
            return false;
         *reg = rtmp;
         return true;
      }
   }

   return false;
}

/* Stage an operand for 32-bit ISA_INT src0 (never leaves SH in src0, since
 * shipping DXT-48-1536 shaders place SH in src1 of U32 IADD/ICMP or copy SH
 * via IADD(sc0, shN)).
 */
static bool vemit_stage_int32_src0(struct vemit_ctx *vc,
                                   enum pco_volcanic_cc cc,
                                   struct pco_volcanic_reg *reg,
                                   struct pco_volcanic_reg avoid)
{
   if (reg->bank == PCO_VOLCANIC_BANK_SH) {
      return vemit_stage_sh_to_int(vc, cc, *reg, avoid,
                                   pco_vreg_none(), reg);
   }
   return vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), reg);
}

/* Emit Volcanic ISA_INT 32-bit IADD (alu_op=0: dst = src0 + src1, src2=sc0).
 * Keeps SH and SC operands out of src0 when writing TEMP, uses bitwise-exact
 * vemit_bit_mov for SH/non-zero SC (zero FOP.FMOV denormal FTZ on 0x00000080
 * VA high words or small integer offsets), and stages SH src1 into INTERNAL
 * via shipping INT.IADD iN = sc0 + shM when writing TEMP.
 */
/* Compute WorkGroupID spill loads clobber INTERNAL i0 (128*sr9+sr56).
 * Stage any CS/CF operand into a scratch TEMP before populating INTERNAL.
 */
static bool vemit_stage_cs_cf(struct vemit_ctx *vc,
                              enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg *reg)
{
   if (reg->bank != PCO_VOLCANIC_BANK_CS && reg->bank != PCO_VOLCANIC_BANK_CF)
      return true;
   struct pco_volcanic_reg tmp;
   if (!vemit_alloc_scratch_temp(vc, &tmp) || !vemit_mov_simple(vc, cc, tmp, *reg))
      return false;
   *reg = tmp;
   return true;
}

static bool vemit_int_add_mod(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          enum pco_volcanic_int_fmt fmt,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg a,
                          bool a_neg,
                          bool a_abs,
                          struct pco_volcanic_reg b,
                          bool b_neg,
                          bool b_abs,
                          bool sat)
{
   bool a_is_sh_or_sc = (a.bank == PCO_VOLCANIC_BANK_SH ||
                         (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                          a.bank == PCO_VOLCANIC_BANK_SC));
   bool b_is_sh_or_sc = (b.bank == PCO_VOLCANIC_BANK_SH ||
                         (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                          b.bank == PCO_VOLCANIC_BANK_SC));
   if (a_is_sh_or_sc && !b_is_sh_or_sc) {
      struct pco_volcanic_reg tr = a; a = b; b = tr;
      bool tn = a_neg; a_neg = b_neg; b_neg = tn;
      bool ta = a_abs; a_abs = b_abs; b_abs = ta;
   }

   if (dst.bank == PCO_VOLCANIC_BANK_TEMP && a.bank == dst.bank &&
       a.index == dst.index && b.bank == PCO_VOLCANIC_BANK_SC && !b.index &&
       !a_neg && !a_abs && !b_neg && !b_abs &&
       (fmt == PCO_VOLCANIC_INT_FMT_U32 || fmt == PCO_VOLCANIC_INT_FMT_S32))
      return true;

   if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       (a.bank == PCO_VOLCANIC_BANK_SC || a.bank == PCO_VOLCANIC_BANK_SH)) {
      /* Pure SC0 + (SH|SC) -> TEMP with no modifiers lowers to exact copy
       * (1-dw FOP.FMOV for SC0, bitwise-exact BIT_LUT16 for SH/non-zero SC
       * so integer push constants / small SC constants never suffer FTZ).
       */
      if (a.bank == PCO_VOLCANIC_BANK_SC && a.index == 0U && !a_neg && !a_abs &&
          !b_neg && !b_abs &&
          (b.bank == PCO_VOLCANIC_BANK_SH || b.bank == PCO_VOLCANIC_BANK_SC)) {
         if (b.bank == PCO_VOLCANIC_BANK_SC && b.index == 0U)
            return vemit_fmov_raw(vc, cc, dst, b, false, false, false);
         return vemit_bit_mov(vc, cc, dst, b);
      }
      if (b.bank == PCO_VOLCANIC_BANK_SC && b.index == 0U && !b_neg && !b_abs &&
          !a_neg && !a_abs &&
          (a.bank == PCO_VOLCANIC_BANK_SH || a.bank == PCO_VOLCANIC_BANK_SC)) {
         if (a.bank == PCO_VOLCANIC_BANK_SC && a.index == 0U)
            return vemit_fmov_raw(vc, cc, dst, a, false, false, false);
         return vemit_bit_mov(vc, cc, dst, a);
      }
      if (a.bank == PCO_VOLCANIC_BANK_SC) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_bit_mov(vc, cc, tmp, a))
            return false;
         a = tmp;
      }
   }

   if (!vemit_stage_cs_cf(vc, cc, &a) || !vemit_stage_cs_cf(vc, cc, &b))
      return false;

   if (!vemit_stage_int32_src0(vc, cc, &a, b) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &b))
      return false;

   /* Shipping DXT-48-1536 32-bit INT.IADD writing TEMP never reads SH directly
    * (0/30,495 shipping; 68/68 use {TEMP, INTERNAL}). Stage SH into INTERNAL
    * via shipping INT.IADD iN = sc0 + shM first.
    */
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP && b.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, cc, b, a, pco_vreg_none(), &tmp))
         return false;
      b = tmp;
   }

   struct pco_volcanic_int add = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = fmt,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = a,
      .src1 = b,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = fmt,
      .src1_fmt = fmt,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = a_neg,
      .src0_abs = a_abs,
      .src1_neg = b_neg,
      .src1_abs = b_abs,
   };
   add.sat = sat;
   if (sat && a_abs)
      add.src0_fmt = PCO_VOLCANIC_INT_FMT_S32;
   if (sat && b_abs)
      add.src1_fmt = PCO_VOLCANIC_INT_FMT_S32;
   return vemit_int(vc, add);
}

static bool vemit_int_add(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          enum pco_volcanic_int_fmt fmt,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg a,
                          bool a_neg,
                          bool a_abs,
                          struct pco_volcanic_reg b,
                          bool b_neg,
                          bool b_abs)
{
   return vemit_int_add_mod(vc, cc, fmt, dst, a, a_neg, a_abs, b, b_neg, b_abs, false);
}

/* Shipping DXT-48-1536 INT.IADD form (dst0=TEMP, src0=SC(U8).b{elem}, src1=TEMP)
 * avoids CTRL.LIMM and SLOT clobbers for non-SC byte immediates added to a TEMP.
 */
static bool vemit_int_add_u8_sc(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                enum pco_volcanic_int_fmt fmt,
                                struct pco_volcanic_reg dst,
                                struct pco_volcanic_reg sc,
                                enum pco_volcanic_int_fmt sc_fmt,
                                uint8_t sc_elem,
                                struct pco_volcanic_reg temp_src)
{
   assert(dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          sc.bank == PCO_VOLCANIC_BANK_SC &&
          temp_src.bank == PCO_VOLCANIC_BANK_TEMP);
   struct pco_volcanic_int add = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = fmt,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = sc,
      .src1 = temp_src,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = sc_fmt,
      .src0_elem = sc_elem,
      .src1_fmt = fmt,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return vemit_int(vc, add);
}

/* Single-packet Volcanic INT.IADD(src0=SC(U8/S8).b{elem}, src1=SC[0]) loads any
 * non-SC byte constant (-128..255) into a TEMP with zero CTRL.LIMM, zero SLOT
 * clobber, and zero denormal flush.
 */
static bool vemit_int_mov_u8_sc(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                struct pco_volcanic_reg dst,
                                struct pco_volcanic_reg sc,
                                enum pco_volcanic_int_fmt sc_fmt,
                                uint8_t sc_elem)
{
   assert(dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          sc.bank == PCO_VOLCANIC_BANK_SC);
   struct pco_volcanic_int mv = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = sc,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = sc_fmt,
      .src0_elem = sc_elem,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return vemit_int(vc, mv);
}

/* Emit Volcanic ISA_INT 32-bit IMUL (alu_op=1: dst = src0 * src2) or
 * IMAD (alu_op=2: dst = src0 * src2 + src1).
 * Respects int_src2_ranges by swapping commutative multiplicands or staging into src2.
 * When b_u8_elem >= 0, b is a U8 sub-byte special constant (SC[idx].b{elem}, e.g. SC[1].b2 = 128).
 */
static bool vemit_int_mul_or_mad_ext(struct vemit_ctx *vc,
                                     enum pco_volcanic_cc cc,
                                     enum pco_volcanic_int_fmt fmt,
                                     struct pco_volcanic_reg dst,
                                     struct pco_volcanic_reg a,
                                     bool a_neg,
                                     bool a_abs,
                                     struct pco_volcanic_reg b,
                                     bool b_neg,
                                     bool b_abs,
                                     int b_u8_elem,
                                     bool is_mad,
                                     struct pco_volcanic_reg c,
                                     bool c_neg,
                                     bool c_abs)
{
   uint32_t dummy;
   if (!vemit_stage_cs_cf(vc, cc, &a) ||
       !vemit_stage_cs_cf(vc, cc, &b) ||
       (is_mad && !vemit_stage_cs_cf(vc, cc, &c)))
      return false;
   if (is_mad && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       a.bank == PCO_VOLCANIC_BANK_SH && c.bank == PCO_VOLCANIC_BANK_SH &&
       !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), b, &dummy)) {
      /* Three SH operands would need more INTERNAL scratch than we have.
       * Save the addend before staging either multiplicand.
       */
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) || !vemit_bit_mov(vc, cc, tmp, c))
         return false;
      c = tmp;
   }
   /* Keep constants on the src2 port when writing TEMP. */
   bool swap_constant = dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                        a.bank == PCO_VOLCANIC_BANK_SC &&
                        b.bank != PCO_VOLCANIC_BANK_SC;
   if (b_u8_elem < 0 &&
       (swap_constant ||
        !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), b, &dummy))) {
      if (vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), a, &dummy)) {
         struct pco_volcanic_reg tr = a; a = b; b = tr;
         bool tn = a_neg; a_neg = b_neg; b_neg = tn;
         bool ta = a_abs; a_abs = b_abs; b_abs = ta;
      } else if (b.bank == PCO_VOLCANIC_BANK_SH) {
         struct pco_volcanic_reg tmp;
         if (!vemit_stage_sh_to_int(vc, cc, b, a, c, &tmp))
            return false;
         b = tmp;
      } else {
         if (!vemit_stage_src(vc, cc, int_src2_ranges, ARRAY_SIZE(int_src2_ranges), &b))
            return false;
      }
   }
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP && a.bank == PCO_VOLCANIC_BANK_SC) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) || !vemit_bit_mov(vc, cc, tmp, a))
         return false;
      a = tmp;
   }
   if (a.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, cc, a, b, c, &tmp))
         return false;
      a = tmp;
   } else if (!vemit_stage_int32_src0(vc, cc, &a, b)) {
      return false;
   }
   if (is_mad &&
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &c))
      return false;

   /* A staged multiplicand already occupies an INTERNAL. Put it on src2
    * instead of staging a second operand to avoid a TEMP port conflict.
    */
   if (is_mad &&
       a.bank == PCO_VOLCANIC_BANK_INTERNAL && b.bank == PCO_VOLCANIC_BANK_TEMP &&
       c.bank == PCO_VOLCANIC_BANK_TEMP && b_u8_elem < 0) {
      SWAP(a, b);
      SWAP(a_neg, b_neg);
      SWAP(a_abs, b_abs);
   }

   /* Volcanic DXT-48-1536 ISA_INT TEMP read-port constraint: pairing s2=TEMP
    * with s0=TEMP or s1=TEMP conflicts on silicon (USC_INT_TEMP_WITH_SRC2_TEMP).
    * Stage s2 into INTERNAL (i0..i1) via bitwise-exact BIT_LUT16.
    */
   if (b.bank == PCO_VOLCANIC_BANK_TEMP &&
       (a.bank == PCO_VOLCANIC_BANK_TEMP ||
        (is_mad && c.bank == PCO_VOLCANIC_BANK_TEMP))) {
      struct pco_volcanic_reg tmp = vemit_pick_scratch_int(vc, a, c);
      if (!vemit_bit_mov(vc, cc, tmp, b))
         return false;
      b = tmp;
   }

   struct pco_volcanic_int inst = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = is_mad ? PCO_VOLCANIC_INT_ALU_MAD : PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = fmt,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = a,
      .src1 = is_mad ? c : pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = b,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = fmt,
      .src1_fmt = is_mad ? fmt : PCO_VOLCANIC_INT_FMT_U8,
      .src2_fmt = (b_u8_elem >= 0) ? PCO_VOLCANIC_INT_FMT_U8 : fmt,
      .src2_elem = (b_u8_elem >= 0) ? (uint8_t)b_u8_elem : 0U,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = a_neg,
      .src0_abs = a_abs,
      .src1_neg = is_mad ? c_neg : false,
      .src1_abs = is_mad ? c_abs : false,
      .src2_neg = b_neg,
      .src2_abs = b_abs,
   };
   return vemit_int(vc, inst);
}

static bool vemit_int_mul_or_mad(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 enum pco_volcanic_int_fmt fmt,
                                 struct pco_volcanic_reg dst,
                                 struct pco_volcanic_reg a,
                                 bool a_neg,
                                 bool a_abs,
                                 struct pco_volcanic_reg b,
                                 bool b_neg,
                                 bool b_abs,
                                 bool is_mad,
                                 struct pco_volcanic_reg c,
                                 bool c_neg,
                                 bool c_abs)
{
   return vemit_int_mul_or_mad_ext(vc, cc, fmt, dst, a, a_neg, a_abs,
                                   b, b_neg, b_abs, -1,
                                   is_mad, c, c_neg, c_abs);
}

static bool vemit_reg_copy(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg src,
                           bool neg,
                           bool abs,
                           bool flr)
{
   if ((dst.bank == PCO_VOLCANIC_BANK_TEMP ||
        dst.bank == PCO_VOLCANIC_BANK_VI) &&
       src.bank == dst.bank &&
       src.index == dst.index && !neg && !abs && !flr)
      return true;

   /* POUT blend-feedback read via ISA_PSB_RD: read directly into dst when it is
    * an unmodified copy into a valid PSB_RD destination (TEMP or VI), avoiding
    * a scratch TEMP allocation and redundant INT copy + wait-fence stall.
    */
   if (src.bank == PCO_VOLCANIC_BANK_POUT &&
       dst.bank != PCO_VOLCANIC_BANK_POUT) {
      uint32_t dummy;
      if (!neg && !abs && !flr &&
          (cc == PCO_VOLCANIC_CC_EXEC_MASK || cc == PCO_VOLCANIC_CC_ALWAYS) &&
          vslot_encode(psbrd_dst_ranges, ARRAY_SIZE(psbrd_dst_ranges), dst, &dummy))
         return vemit_pout_read_to(vc, dst, src.index);
      if (!vemit_stage_pout_read(vc, &src))
         return false;
   }
   /* Pixel output write -> ISA_PSB_WR direct POUTWRITE. */
   if (dst.bank == PCO_VOLCANIC_BANK_POUT) {
      if (neg || abs || flr || src.bank == PCO_VOLCANIC_BANK_SLOT ||
          src.bank == PCO_VOLCANIC_BANK_SC ||
          src.bank == PCO_VOLCANIC_BANK_SH) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_reg_copy(vc, cc, tmp, src, neg, abs, flr))
            return false;
         src = tmp;
      }
      if (!vemit_stage_src(vc, cc, emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), &src))
         return false;
      /* Volcanic pixel shaders must execute CTRL.OLCHK (0x800101dc) before
       * their first pixel-output write (PSB_WR wr_mode=1), and fence POUTWRITE
       * with Desched-Fence D0 (sf=1, fence_set=1) while waiting on any active
       * producer Wait-Fence.
       */
      if (!vemit_ensure_olchk(vc))
         return false;
      struct pco_volcanic_psb_wr wr = {
         .cc = (cc == PCO_VOLCANIC_CC_EXEC_MASK) ? PCO_VOLCANIC_CC_ALWAYS : cc,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 1U,
         .wr_mode = 1, /* direct POUTWRITE */
         .fmt_src0 = 2,
         .fmt_src1 = 1,
         .write_mask = 2,
         .src0 = src,
         .src1 = pco_vreg_none(),
         .pout = (uint8_t)dst.index,
      };
      return vemit_psb_wr(vc, wr);
   }

   /* A sign change is a bit operation. FMOV would flush a subnormal before
    * the sign change, including when materializing an operand for a compare.
    */
   if ((neg || abs) && !flr && dst.bank != PCO_VOLCANIC_BANK_CS &&
       dst.bank != PCO_VOLCANIC_BANK_CF) {
      struct pco_volcanic_bit sign = {
         .cc = cc,
         .mask_en = true,
         .tst_op0 = 2, /* LUT input 1 is src1. */
         .src_sel = 3,
         .lut = abs ? (neg ? 0xeeeeU : 0x8888U) : 0x6666U,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = src,
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, abs && !neg ? 99U : 14U),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_stage_src(vc, cc, int_src01_ranges,
                           ARRAY_SIZE(int_src01_ranges), &sign.src0))
         return false;
      return vemit_bit(vc, sign);
   }

   /* FMOV with a floor modifier still performs a floating-point operation. */
   if (neg || abs || flr) {
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &src))
         return false;
      return vemit_fmov_raw(vc, cc, dst, src, neg, abs, flr);
   }

   /* Common-store / coeff destination -> ISA_MOV. */
   if (dst.bank == PCO_VOLCANIC_BANK_CS || dst.bank == PCO_VOLCANIC_BANK_CF) {
      if (!vemit_stage_src(vc, cc, mov_src_ranges, ARRAY_SIZE(mov_src_ranges), &src))
         return false;
      return vemit_mov_simple(vc, cc, dst, src);
   }

   /* CS/CF source -> ISA_MOV directly into dst if mov_dst accepts it. */
   if (src.bank == PCO_VOLCANIC_BANK_CS || src.bank == PCO_VOLCANIC_BANK_CF) {
      uint32_t dummy;
      if (vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), dst, &dummy))
         return vemit_mov_simple(vc, cc, dst, src);
   }

   /* Use the graphics FMOV for normal floating-point constants (SC or
    * const_pool SH). Keep exponent-zero integer bit patterns and NaN/Inf on
    * the bitwise-exact path.
    */
   if (vc->shader->stage != MESA_SHADER_COMPUTE &&
       dst.bank == PCO_VOLCANIC_BANK_TEMP && src.bank == PCO_VOLCANIC_BANK_SC) {
      uint32_t exponent = pco_volcanic_sc_table[src.index] & 0x7f800000U;
      if (exponent && exponent != 0x7f800000U)
         return vemit_fmov_raw(vc, cc, dst, src, false, false, false);
   }
   if (vc->shader->stage != MESA_SHADER_COMPUTE &&
       dst.bank == PCO_VOLCANIC_BANK_TEMP && src.bank == PCO_VOLCANIC_BANK_SH) {
      uint32_t pool_val = 0U;
      if (vconst_pool_sh_val(vc, src, &pool_val)) {
         uint32_t exponent = pool_val & 0x7f800000U;
         if (exponent && exponent != 0x7f800000U)
            return vemit_fmov_raw(vc, cc, dst, src, false, false, false);
      }
   }

   /* Unpredicated SC0 -> TEMP can use FOP.FMOV.
    * SH/SC -> TEMP or INTERNAL MUST use bitwise-exact BIT_LUT16 (0x38,
    * lut=0xaaaa): DXT-48-1536 FOP.FMOV flushes IEEE-754 exp=0 denormals
    * (< 0x00800000) to 0x0, and BIT_LUT16 avoids 2-SC-port IADD(SC, SC0).
    */
   if ((dst.bank == PCO_VOLCANIC_BANK_TEMP ||
        dst.bank == PCO_VOLCANIC_BANK_INTERNAL) &&
       (src.bank == PCO_VOLCANIC_BANK_SH || src.bank == PCO_VOLCANIC_BANK_SC)) {
      if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          src.bank == PCO_VOLCANIC_BANK_SC && src.index == 0U &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK))
         return vemit_fmov_raw(vc, cc, dst, src, false, false, false);
      return vemit_bit_mov(vc, cc, dst, src);
   }

   /* Non-TEMP SH copy (e.g. SLOT/INTERNAL) -> ISA_INT IADD with SH in src1. */
   if (src.bank == PCO_VOLCANIC_BANK_SH) {
      return vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                           pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false,
                           src, false, false);
   }
   if (!vemit_stage_int32_src0(vc, cc, &src, pco_vreg_none()))
      return false;

   struct pco_volcanic_int mv = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .pred_out_en = false,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = src,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return vemit_int(vc, mv);
}

/* Floor before the arithmetic FOP. Widen scalar half inputs so the
 * consumer reads the FMOV result with the correct element selection.
 */
static bool vemit_stage_floor(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg *src,
                              enum pco_volcanic_fop_fmt *fmt, bool neg, bool abs)
{
   struct pco_volcanic_reg dst;
   if (!vemit_alloc_scratch_temp(vc, &dst) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), src))
      return false;

   const enum pco_volcanic_fop_fmt result = *fmt == PCO_VOLCANIC_FOP_FMT_F16X2
      ? PCO_VOLCANIC_FOP_FMT_F16X2 : PCO_VOLCANIC_FOP_FMT_F32;
   if (!vemit_fop(vc, (struct pco_volcanic_fop){
      .op = PCO_VOLCANIC_FOP_FMOV, .cc = cc,
      .dst0 = dst, .dst1 = pco_vreg_none(), .dst0_fmt = result,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0), .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0), .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2 = *src, .src2_fmt = *fmt, .src2_neg = neg, .src2_abs = abs, .src2_flr = true,
   }))
      return false;
   *src = dst;
   *fmt = result;
   return true;
}


/* Volcanic DXT-48-1536 has no single flat per-instance scratch SR (sr56 is
 * compute local-memory spill only). Compute the flat instance index in place
 * using only silicon-proven SC U8 multiplies, INT.IADD, and BIT_LUT16 masks
 * (zero CTRL.LIMM, zero SLOT, at most one SR per instruction):
 *   flat_inst_id = (((sr9 & 7) * 64 + sr11) * 128 + sr14) & 0xffff
 * where sr9=cluster (0..5), sr11=slot (0..63), sr14=lane (0..127), strictly
 * bounded to 0..65,535 (fitting within 65,536 * scratch_size).
 * Without add_instance, this is the index of the first instance of the task.
 */
static bool vemit_flat_id(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          struct pco_volcanic_reg dst,
                          bool add_instance)
{
   uint16_t sc64_idx = 0U, sc128_idx = 0U;
   uint8_t sc64_elem = 0U, sc128_elem = 0U;
   if (!pco_volcanic_sc_lookup_u8(64U, &sc64_idx, &sc64_elem) ||
       !pco_volcanic_sc_lookup_u8(128U, &sc128_idx, &sc128_elem))
      return false;

   const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
   struct pco_volcanic_bit mask_cluster = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .tst_op0 = 2, /* W0[12]=1: LUT in1 reads src1 (7) */
      .src_sel = 3,
      .lut = 0x8888U,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_LOCAL_MEM_BASE),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 59), /* 7 */
      .src2 = sc0,
      .src3 = sc0,
   };
   if (!vemit_bit(vc, mask_cluster) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                 dst, false, false,
                                 pco_vreg(PCO_VOLCANIC_BANK_SC, sc64_idx),
                                 false, false, (int)sc64_elem,
                                 false, sc0, false, false) ||
       !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                      dst, false, false,
                      pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_SLOT_NUM),
                      false, false) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                 dst, false, false,
                                 pco_vreg(PCO_VOLCANIC_BANK_SC, sc128_idx),
                                 false, false, (int)sc128_elem,
                                 false, sc0, false, false) ||
       (add_instance &&
        !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                       dst, false, false,
                       pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
                       false, false)) ||
       !vemit_u16_lo(vc, cc, dst, dst))
      return false;
   return true;
}

static bool vemit_flat_inst_id(struct vemit_ctx *vc,
                               enum pco_volcanic_cc cc,
                               struct pco_volcanic_reg dst)
{
   return vemit_flat_id(vc, cc, dst, true);
}

/* Byte offset of the first spill slot of this instance:
 *    first instance of the task * spill size + instance * 4
 * The slots of an instance are 128 * 4 bytes apart, see emit_spill_addr_setup().
 */
static bool vemit_spill_offset(struct vemit_ctx *vc,
                               enum pco_volcanic_cc cc,
                               struct pco_volcanic_reg dst,
                               struct pco_volcanic_reg tmp,
                               struct pco_volcanic_reg spill_size)
{
   const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
   uint16_t sc4_idx = 0U;
   uint8_t sc4_elem = 0U;

   return pco_volcanic_sc_lookup_u8(4U, &sc4_idx, &sc4_elem) &&
          vemit_flat_id(vc, cc, dst, false) &&
          vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                   dst, false, false,
                                   spill_size, false, false, -1,
                                   false, sc0, false, false) &&
          vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, tmp,
                        sc0, false, false,
                        pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_INST_NUM),
                        false, false) &&
          vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                   tmp, false, false,
                                   pco_vreg(PCO_VOLCANIC_BANK_SC, sc4_idx),
                                   false, false, (int)sc4_elem,
                                   true, dst, false, false);
}

static bool vreg_is_local_addr_inst_num(struct pco_volcanic_reg reg)
{
   return reg.bank == PCO_VOLCANIC_BANK_SR &&
          reg.index == PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM;
}

static bool vemit_copy_u32_to_temp(struct vemit_ctx *vc,
                                   enum pco_volcanic_cc cc,
                                   struct pco_volcanic_reg dst,
                                   struct pco_volcanic_reg src,
                                   bool neg,
                                   bool abs)
{
   if (vreg_is_local_addr_inst_num(src) && !neg && !abs)
      return vemit_flat_inst_id(vc, cc, dst);
   if (neg || abs) {
      return vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_S32, dst,
                           pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false,
                           src, neg, abs);
   }
   if (src.bank == PCO_VOLCANIC_BANK_SH || src.bank == PCO_VOLCANIC_BANK_SC)
      return vemit_bit_mov(vc, cc, dst, src);
   return vemit_reg_copy(vc, cc, dst, src, false, false, false);
}

/* [V-HW:hw_pck_conv_fmt] + per-case [V-PROBE:<id>] MOV conv_fmt table. */
static bool vmap_pck_conv_fmt(enum pco_pck_fmt fmt,
                              bool scale,
                              bool rtz,
                              bool is_unpack,
                              uint16_t *conv_out)
{
   switch (fmt) {
   case PCO_PCK_FMT_U8888:
      if (is_unpack)
         *conv_out = scale ? 95 : 90; /* 95:[V-PROBE:conv_unpck_u8888_scale] 90:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 59 : (rtz ? 53 : 54); /* 59:[V-PROBE:conv_pck_u8888_scale] 53,54:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_S8888:
      if (is_unpack)
         *conv_out = scale ? 78 : 70; /* 78:[V-PROBE:conv_unpck_s8888_scale] 70:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 41 : (rtz ? 31 : 32); /* 41:[V-PROBE:conv_pck_s8888_scale] 31,32:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_U1616:
      if (is_unpack)
         *conv_out = scale ? 93 : 82; /* 93:[V-PROBE:conv_unpck_u1616_scale] 82:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 57 : (rtz ? 47 : 48); /* 57:[V-PROBE:conv_pck_u1616_scale] 47,48:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_S1616:
      if (is_unpack)
         *conv_out = scale ? 76 : 64; /* 76:[V-PROBE:conv_unpck_s1616_scale] 64:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 39 : (rtz ? 25 : 26); /* 39:[V-PROBE:conv_pck_s1616_scale] 25,26:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_U32:
      *conv_out = is_unpack ? (rtz ? 85 : 84) : (rtz ? 50 : 49); /* 84:[V-PROBE:conv_unpck_u32] 50:[V-PROBE:conv_pck_u32_rtz] 85,49:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_S32:
      *conv_out = is_unpack ? (rtz ? 67 : 66) : (rtz ? 30 : 29); /* 66:[V-PROBE:conv_unpck_s32] 30:[V-PROBE:conv_pck_s32_rtz] 29:[V-PROBE:smp_texelfetch_dyn_lod] 67:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_U1010102:
      if (is_unpack)
         *conv_out = scale ? 91 : 80; /* 91,80:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 55 : (rtz ? 43 : 44); /* 55,43,44:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_S1010102:
      if (is_unpack)
         *conv_out = scale ? 74 : 62; /* 62:[V-PROBE:gfx_vtx_a2b10g10r10_sscaled] 74:[V-HW:hw_pck_conv_fmt] */
      else
         *conv_out = scale ? 37 : (rtz ? 21 : 22); /* 37,21,22:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_F111110:
      *conv_out = is_unpack ? 5 : (rtz ? 13 : 12); /* 5,13,12:[V-HW:hw_pck_conv_fmt] */
      return true;
   case PCO_PCK_FMT_F16F16:
      *conv_out = is_unpack ? 6 : (rtz ? 15 : 14); /* 6,15,14:[V-HW:hw_pck_conv_fmt] */
      return true;
   default:
      return false;
   }
}

static bool vmap_int_cmp(enum pco_tst_op_main tst_op,
                         enum pco_volcanic_int_op *op_out)
{
   switch (tst_op) {
   case PCO_TST_OP_MAIN_EQUAL:
   case PCO_TST_OP_MAIN_ZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_EQ;
      return true;
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_GT;
      return true;
   case PCO_TST_OP_MAIN_GEQUAL:
   case PCO_TST_OP_MAIN_GEZERO:
      *op_out = PCO_VOLCANIC_INT_TEST_GTE;
      return true;
   case PCO_TST_OP_MAIN_NOTEQUAL:
      *op_out = PCO_VOLCANIC_INT_TEST_NEQ;
      return true;
   case PCO_TST_OP_MAIN_LESS:
      *op_out = PCO_VOLCANIC_INT_TEST_LT;
      return true;
   case PCO_TST_OP_MAIN_LEQUAL:
      *op_out = PCO_VOLCANIC_INT_TEST_LTE;
      return true;
   default:
      return false;
   }
}

static bool vmap_fop_cmp_tst(enum pco_tst_op_main tst_op, uint8_t *tst_out)
{
   /* Verified Volcanic DXT-48-1536 FOP.FCOMP (op=9) tst_type table
    * (src0 OP src2, src1=sc0, passed through fop_tst_swap=[0,2,1,3,4,6,5,7]):
    *   0=NEQ, 1=EQ, 2=FMIN_TEST, 3=FMAX_TEST, 4=GT, 5=GTE, 6=LTE, 7=LT.
    */
   switch (tst_op) {
   case PCO_TST_OP_MAIN_EQUAL:
   case PCO_TST_OP_MAIN_ZERO:
      *tst_out = 1; /* EQ */
      return true;
   case PCO_TST_OP_MAIN_NOTEQUAL:
      *tst_out = 0; /* NEQ */
      return true;
   case PCO_TST_OP_MAIN_LESS:
      *tst_out = 7; /* LT */
      return true;
   case PCO_TST_OP_MAIN_LEQUAL:
      *tst_out = 6; /* LTE */
      return true;
   case PCO_TST_OP_MAIN_GREATER:
   case PCO_TST_OP_MAIN_GZERO:
      *tst_out = 4; /* GT */
      return true;
   case PCO_TST_OP_MAIN_GEQUAL:
   case PCO_TST_OP_MAIN_GEZERO:
      *tst_out = 5; /* GTE */
      return true;
   default:
      return false;
   }
}

static bool vmap_tst_type_int_fmt(enum pco_tst_type_main t,
                                  enum pco_volcanic_int_fmt *fmt_out)
{
   switch (t) {
   case PCO_TST_TYPE_MAIN_U8:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U8;
      return true;
   case PCO_TST_TYPE_MAIN_S8:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S8;
      return true;
   case PCO_TST_TYPE_MAIN_U16:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U16;
      return true;
   case PCO_TST_TYPE_MAIN_S16:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S16;
      return true;
   case PCO_TST_TYPE_MAIN_U32:
      *fmt_out = PCO_VOLCANIC_INT_FMT_U32;
      return true;
   case PCO_TST_TYPE_MAIN_S32:
      *fmt_out = PCO_VOLCANIC_INT_FMT_S32;
      return true;
   default:
      return false;
   }
}

static bool vemit_fcomp_to_p0(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                              enum pco_tst_op_main tst_op,
                              struct pco_volcanic_reg s0, enum pco_volcanic_fop_fmt s0_fmt,
                              bool s0_neg, bool s0_abs,
                              struct pco_volcanic_reg s1, enum pco_volcanic_fop_fmt s1_fmt,
                              bool s1_neg, bool s1_abs)
{
   uint8_t ftst;
   if (!vmap_fop_cmp_tst(tst_op, &ftst) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1))
      return false;
   return vemit_fop(vc, (struct pco_volcanic_fop){
      .op = PCO_VOLCANIC_FOP_FCOMP, .cc = cc, .tst_type = ftst,
      .dst0 = pco_vreg_none(), .dst1 = pco_vreg_none(),
      .src0 = s0, .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0), .src2 = s1,
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src0_fmt = s0_fmt,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src2_fmt = s1_fmt,
      .src0_neg = s0_neg, .src0_abs = s0_abs, .src2_neg = s1_neg, .src2_abs = s1_abs,
   });
}

static bool vemit_compare_to_p0(struct vemit_ctx *vc,
                                enum pco_volcanic_cc cc,
                                enum pco_tst_type_main tst_type,
                                enum pco_tst_op_main tst_op,
                                struct pco_volcanic_reg s0,
                                bool s0_neg,
                                bool s0_abs,
                                struct pco_volcanic_reg s1,
                                bool s1_neg,
                                bool s1_abs)
{
   const bool cacheable =
      (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
      !s0_neg && !s0_abs && !s1_neg && !s1_abs &&
      s1.bank == PCO_VOLCANIC_BANK_SC && s1.index == 0U &&
      (s0.bank == PCO_VOLCANIC_BANK_TEMP ||
       s0.bank == PCO_VOLCANIC_BANK_SH ||
       s0.bank == PCO_VOLCANIC_BANK_SLOT ||
       s0.bank == PCO_VOLCANIC_BANK_INTERNAL ||
       s0.bank == PCO_VOLCANIC_BANK_VI ||
       s0.bank == PCO_VOLCANIC_BANK_CS ||
       s0.bank == PCO_VOLCANIC_BANK_CF);
   if (cacheable && vc->p0_valid &&
       vc->p0_cc == cc &&
       vc->p0_tst_type == tst_type &&
       vc->p0_tst_op == tst_op &&
       vc->p0_src.bank == s0.bank &&
       vc->p0_src.index == s0.index)
      return true;

   const struct pco_volcanic_reg orig_s0 = s0;

   if (tst_type == PCO_TST_TYPE_MAIN_F32) {
      uint8_t ftst;
      if (!vmap_fop_cmp_tst(tst_op, &ftst))
         return false;
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1))
         return false;
      /* Volcanic FOP.FCOMP compares (src0, src2) with src1=sc0. */
      struct pco_volcanic_fop f = {
         .op = PCO_VOLCANIC_FOP_FCOMP,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .tst_type = ftst,
         .dst0 = pco_vreg_none(),
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = s1,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_neg = s0_neg,
         .src0_abs = s0_abs,
         .src2_neg = s1_neg,
         .src2_abs = s1_abs,
      };
      if (!vemit_fop(vc, f))
         return false;
      if (cacheable) {
         vc->p0_valid = true;
         vc->p0_cc = cc;
         vc->p0_tst_type = tst_type;
         vc->p0_tst_op = tst_op;
         vc->p0_src = orig_s0;
      }
      return true;
   }

   enum pco_volcanic_int_fmt ifmt;
   enum pco_volcanic_int_op iop;
   if (!vmap_tst_type_int_fmt(tst_type, &ifmt) || !vmap_int_cmp(tst_op, &iop))
      return false;

   /* Volcanic DXT-48-1536 ICMP (pred_out_en=1) must not read INTERNAL (i0..i1)
    * or SH in src0 (reading i0 immediately after IADD fires a bogus carry on
    * silicon). Stage disallowed banks into dedicated TEMP scratch registers.
    */
   if (s0.bank == PCO_VOLCANIC_BANK_SH || s0.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) ||
          !vemit_reg_copy(vc, cc, tmp, s0, false, false, false))
         return false;
      s0 = tmp;
   } else if (!vemit_stage_int32_src0(vc, cc, &s0, pco_vreg_none())) {
      return false;
   }
   if (s1.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) ||
          !vemit_reg_copy(vc, cc, tmp, s1, false, false, false))
         return false;
      s1 = tmp;
   } else if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1)) {
      return false;
   }

   struct pco_volcanic_int cmp = {
      .op = iop,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = ifmt,
      .dest_mask = false,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = s0,
      .src1 = s1,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = ifmt,
      .src1_fmt = ifmt,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src0_neg = s0_neg,
      .src0_abs = s0_abs,
      .src1_neg = s1_neg,
      .src1_abs = s1_abs,
   };
   if (!vemit_int(vc, cmp))
      return false;
   if (cacheable) {
      vc->p0_valid = true;
      vc->p0_cc = cc;
      vc->p0_tst_type = tst_type;
      vc->p0_tst_op = tst_op;
      vc->p0_src = orig_s0;
   }
   return true;
}

/* Emit p0 ? true_val : false_val into dst. */
static bool vemit_cps(struct vemit_ctx *vc,
                      enum pco_volcanic_cc cc,
                      struct pco_volcanic_reg dst,
                      struct pco_volcanic_reg true_val,
                      struct pco_volcanic_reg false_val)
{
   /* Adjacent channel selects can share one FOP tail fence. Predicated
    * copies instead serialize each channel on a write to the same TEMP.
    * Unlike FMOV, FMOVC_PRED keeps denormals and NaN payloads.
    */
   uint32_t slot;
   const bool native_select =
      vc->wf_tail_enabled &&
      dst.bank == PCO_VOLCANIC_BANK_TEMP &&
      vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), true_val, &slot) &&
      vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), false_val, &slot);
   if (cc == PCO_VOLCANIC_CC_ALWAYS ||
       (cc == PCO_VOLCANIC_CC_EXEC_MASK && !native_select)) {
      bool dst_is_true = (dst.bank == true_val.bank && dst.index == true_val.index);
      bool dst_is_false = (dst.bank == false_val.bank && dst.index == false_val.index);
      if (dst_is_true && dst_is_false)
         return true;
      if (true_val.bank == false_val.bank && true_val.index == false_val.index)
         return vemit_reg_copy(vc, cc, dst, true_val, false, false, false);
      if (dst_is_true)
         return vemit_reg_copy(vc, PCO_VOLCANIC_CC_NOT_P0, dst, false_val,
                               false, false, false);
      if (dst_is_false)
         return vemit_reg_copy(vc, PCO_VOLCANIC_CC_P0, dst, true_val,
                               false, false, false);
      /* When selecting (p0 ? SC_k : 0) into TEMP, zero dst via FOP.FMOV then
       * add SC_k under p0 with TEMP in src0 and SC_k in src1 so neither
       * FOP.FMOV(cc=P0, TEMP) nor IADD(d0=TEMP, s0=SC) is ever emitted.
       */
      if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          false_val.bank == PCO_VOLCANIC_BANK_SC && false_val.index == 0U &&
          true_val.bank == PCO_VOLCANIC_BANK_SC) {
         if (!vemit_fmov_raw(vc, cc, dst, false_val, false, false, false))
            return false;
         return vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                              dst, dst, false, false, true_val, false, false);
      }
      if (!vemit_reg_copy(vc, cc, dst, false_val, false, false, false))
         return false;
      return vemit_reg_copy(vc, PCO_VOLCANIC_CC_P0, dst, true_val,
                            false, false, false);
   }

   /* FMOVC_PRED selects src2 when P0 is set and src0 otherwise. */
   if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &true_val) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &false_val))
      return false;

   struct pco_volcanic_fop f = {
      .op = PCO_VOLCANIC_FOP_FMOVC_PRED,
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = false_val,
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = true_val,
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
   };
   return vemit_fop(vc, f);
}

/* Emit an F32 minimum or maximum as one FMOVC. If one source is a NaN, the
 * result is the other source. If both are zeros of any sign, FMIN_TEST selects
 * src2 and FMAX_TEST selects src0, so pass s1 there. Then max(x, +0.0) never
 * returns -0.0.
 */
static bool vemit_fminmax(struct vemit_ctx *vc, enum pco_volcanic_cc cc, bool is_max,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg s0, enum pco_volcanic_fop_fmt s0_fmt,
                          bool s0_neg, bool s0_abs,
                          struct pco_volcanic_reg s1, enum pco_volcanic_fop_fmt s1_fmt,
                          bool s1_neg, bool s1_abs)
{
   if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1))
      return false;
   struct pco_volcanic_fop f = {
      .op = PCO_VOLCANIC_FOP_FMOVC, .cc = cc,
      .tst_type = is_max ? 3 /* FMAX_TEST */ : 2 /* FMIN_TEST */, .cmp_mode = 1,
      .dst0 = dst, .dst1 = pco_vreg_none(),
      .src0 = s0, .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0), .src2 = s1,
      .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src0_fmt = s0_fmt,
      .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src2_fmt = s1_fmt,
      .src0_neg = s0_neg, .src0_abs = s0_abs, .src2_neg = s1_neg, .src2_abs = s1_abs,
   };
   if (is_max) {
      SWAP(f.src0, f.src2);
      SWAP(f.src0_fmt, f.src2_fmt);
      SWAP(f.src0_neg, f.src2_neg);
      SWAP(f.src0_abs, f.src2_abs);
   }
   return vemit_fop(vc, f);
}

/* Volcanic DMA 64-bit address pairs in TEMP must be quad-aligned (reg % 4 == 0,
 * e.g. r0:r1, r4:r5, r8:r9) on DXT-48-1536 hardware. Copy any non-quad-aligned
 * TEMP pair into our lazily reserved quad-aligned scratch pair via 1-dw FMOV.
 */
static bool vemit_align_dma_addr(struct vemit_ctx *vc,
                                 enum pco_volcanic_cc cc,
                                 struct pco_volcanic_reg *addr)
{
   if (addr->bank == PCO_VOLCANIC_BANK_TEMP && (addr->index & 3U) != 0U) {
      struct pco_volcanic_reg pair;
      if (!vemit_get_even_temp_pair(vc, &pair))
         return false;
      struct pco_volcanic_reg hi = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                            (uint16_t)(addr->index + 1U));
      struct pco_volcanic_reg pair_hi = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                                 (uint16_t)(pair.index + 1U));
      if (!vemit_reg_copy(vc, cc, pair, *addr, false, false, false) ||
          !vemit_reg_copy(vc, cc, pair_hi, hi, false, false, false))
         return false;
      *addr = pair;
   }
   return true;
}


/* Resolve a DMA 64-bit address: if it comes from a folded SH-based SSBO
 * ADD64_32 chain, feed the even SH base pair and 32-bit TEMP offset directly
 * into hardware DMA (addr_base = sh_base, addr_off = r_off), avoiding 64-bit
 * integer address emulation. Otherwise keep addr_off = NONE and quad-align.
 */
static bool vemit_resolve_dma_addr(struct vemit_ctx *vc,
                                   enum pco_volcanic_cc cc,
                                   struct pco_volcanic_reg *addr,
                                   struct pco_volcanic_reg *addr_off)
{
   if (addr->bank == PCO_VOLCANIC_BANK_TEMP &&
       addr->index < ARRAY_SIZE(vc->ssbo_addr) &&
       vc->ssbo_addr[addr->index].valid) {
      if (vc->ssbo_addr[addr->index].raw_pair) {
         *addr_off = pco_vreg_none();
         *addr = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                          vc->ssbo_addr[addr->index].sh_base);
         return true;
      }
      *addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                           vc->ssbo_addr[addr->index].off_reg);
      *addr = pco_vreg(PCO_VOLCANIC_BANK_SH,
                       vc->ssbo_addr[addr->index].sh_base);
      return true;
   }
   *addr_off = pco_vreg_none();
   return vemit_align_dma_addr(vc, cc, addr);
}

static bool vemit_buffer_temp(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                              pco_ref ref, struct pco_volcanic_reg *reg)
{
   if (!vmap_ref(vc, ref, reg))
      return false;
   if (reg->bank == PCO_VOLCANIC_BANK_TEMP)
      return true;
   if (pco_ref_get_chans(ref) != 1)
      return false;
   struct pco_volcanic_reg src = *reg;
   return vemit_alloc_scratch_temp(vc, reg) &&
          vemit_reg_copy(vc, cc, *reg, src, false, false, false);
}

/* A descheduled load waits for itself, so it can use either counter. Leave the
 * one its address waits on alone.
 */
static void vemit_flip_load_fence(const struct vemit_ctx *vc, struct pco_volcanic_dma *ld)
{
   if (vc->active_wf == ld->fence_set) {
      ld->sf = 3U - ld->sf;
      ld->fence_set = 3U - ld->fence_set;
   }
}

static bool vemit_bit_lut2(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           uint16_t lut16,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg s0,
                           struct pco_volcanic_reg s1);

/* Load up to 4 dwords of one 16-byte block with exact partial-tail zeroing.
 *
 * Branchless form: compute avail = (offset < limit) ? min((limit - offset) & ~3,
 * dwords * 4) : 0, zero dst[0..dwords-1], then issue one predicated DMA.LD(avail).
 * Eliminates the per-block CNDST/BR/CNDEND fallback diamond, slot-cache flush,
 * and duplicate DMA.LD. Straight-line spans of >= 2 PCO_OP_LD_BLOCK ops still
 * receive a single shared fast-path guard in vtry_emit_ld_block_guarded_span().
 */
static bool vemit_ld_block(struct vemit_ctx *vc, struct pco_volcanic_dma ld,
                           unsigned dwords, struct pco_volcanic_reg offset,
                           struct pco_volcanic_reg limit,
                           struct pco_volcanic_reg block_limit)
{
   const enum pco_volcanic_cc cc = PCO_VOLCANIC_CC_EXEC_MASK;
   const struct pco_volcanic_reg dst = ld.dst;
   const struct pco_volcanic_reg zero = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
   (void)block_limit;

   /* Compute avail = min(limit - offset, dwords * 4) while offset, limit, and
    * dst are intact. All PCO_OP_LD_BLOCK callers guarantee 4-byte aligned
    * offset and limit = size & -4, so:
    *   - offset < limit  <=> avail is a multiple of 4 in [4, dwords * 4]
    *   - offset >= limit => DMA.LD is predicated off by p0, leaving dst = 0
    * Thus neither fmov.p0 avail=0 nor a trailing cmp avail!=0 is needed.
    */
   struct pco_volcanic_reg avail, max_b;
   bool ok = false;
   const uint16_t prev_pinned = vc->pinned_scratch_temp;
   const uint64_t prev_pinned_mask0 = vc->pinned_temps_mask[0];
   const uint64_t prev_pinned_mask1 = vc->pinned_temps_mask[1];
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP) {
      for (unsigned i = 0; i < dwords; ++i)
         vemit_mark_temp_busy(vc->pinned_temps_mask, dst.index + i);
   }
   if (!vemit_alloc_scratch_temp(vc, &avail)) {
      vc->pinned_temps_mask[0] = prev_pinned_mask0;
      vc->pinned_temps_mask[1] = prev_pinned_mask1;
      return false;
   }
   vc->pinned_scratch_temp = avail.index;
   if (vreg_overlap(avail, 1, dst, dwords))
      goto out;

   if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, avail,
                      limit, false, false, offset, true, false))
      goto out;
   if (dwords == 3U) {
      /* Clamp to 12 without CTRL.LIMM 0xc (avoids SLOT clobber and SH bank
       * conflicts): since limit - offset is 4-byte aligned (and wraps >=
       * 0xfffffffc when offset >= limit), avail < 12 iff avail <= 8 (SC[46]);
       * on P0 write 12 directly as 8 | 4 (SC[46] | SC[61]) in a 2-dw BIT.OR.
       */
      struct pco_volcanic_reg sc_4;
      if (!vemit_const_u32_ex(vc, 8U, true, &max_b) ||
          !vemit_const_u32_ex(vc, 4U, true, &sc_4) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GREATER,
                               avail, false, false, max_b, false, false) ||
          !vemit_bit(vc, (struct pco_volcanic_bit){
             .cc = PCO_VOLCANIC_CC_P0,
             .sf = PCO_VOLCANIC_SF_NONE,
             .mask_en = true,
             .tst_op0 = 2, /* W0[12]=1: LUT in1 reads src1 */
             .src_sel = 3,
             .lut = 0xeeeeU, /* OR(in0, in1) */
             .dst0 = avail,
             .dst1 = pco_vreg_none(),
             .src0 = max_b,
             .src1 = sc_4,
             .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
             .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
          }))
         goto out;
   } else {
      if (!vemit_const_u32_ex(vc, dwords * 4U, true, &max_b) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GEQUAL,
                               avail, false, false, max_b, false, false) ||
          /* Bitwise copy avoids FTZ on subnormal byte counts (8, 16); P0
           * preserves the default CC high bit for 2-dw packing.
           */
          !vemit_bit_mov(vc, PCO_VOLCANIC_CC_P0, avail, max_b))
         goto out;
   }

   /* Inputs are never mutated in place; only save address operands that overlap
    * dst before zeroing dst[0..dwords-1]. When addr_off overlaps a single dst
    * element dst[k], invert the predicate so dst[k] is zeroed only on OOB
    * lanes (P0, 2-dw) while in-bounds DMA.LD (!P0, 4-dw) still reads addr_off
    * intact before overwriting dst[0..dwords-1].
    */
   const bool temp_addr = ld.addr_off.bank == PCO_VOLCANIC_BANK_NONE;
   int inplace_k = -1;
   if (temp_addr && vreg_overlap(ld.addr_base, 2, dst, dwords)) {
      struct pco_volcanic_reg pair;
      if (!vemit_get_even_temp_pair(vc, &pair) ||
          !vemit_reg_copy(vc, cc, pair, ld.addr_base, false, false, false) ||
          !vemit_reg_copy(vc, cc, pco_vreg(pair.bank, pair.index + 1U),
                          pco_vreg(ld.addr_base.bank, ld.addr_base.index + 1U),
                          false, false, false))
         goto out;
      ld.addr_base = pair;
   } else if (!temp_addr && vreg_overlap(ld.addr_off, 1, dst, dwords)) {
      if (ld.addr_off.bank == dst.bank &&
          ld.addr_off.index >= dst.index &&
          ld.addr_off.index < dst.index + dwords &&
          offset.bank == ld.addr_off.bank && offset.index == ld.addr_off.index) {
         inplace_k = (int)(ld.addr_off.index - dst.index);
      } else {
         const struct pco_volcanic_reg src = ld.addr_off;
         if (!vemit_alloc_scratch_temp(vc, &ld.addr_off) ||
             !vemit_reg_copy(vc, cc, ld.addr_off, src, false, false, false))
            goto out;
      }
   }

   /* Gate DMA.LD on offset < limit (or >= when inplace_k >= 0) BEFORE zeroing
    * dst (in case offset/limit overlaps dst). vemit_fmov_raw() leaves hardware
    * p0 intact.
    */
   if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                            inplace_k >= 0 ? PCO_TST_OP_MAIN_GEQUAL
                                           : PCO_TST_OP_MAIN_LESS,
                            offset, false, false, limit, false, false))
      goto out;

   for (unsigned i = 0; i < dwords; ++i) {
      enum pco_volcanic_cc zcc =
         (inplace_k >= 0 && (int)i == inplace_k) ? PCO_VOLCANIC_CC_P0 : cc;
      if (!vemit_fmov_raw(vc, zcc, pco_vreg(dst.bank, dst.index + i), zero,
                          false, false, false))
         goto out;
   }

   ld.dst = dst;
   ld.cc = inplace_k >= 0 ? PCO_VOLCANIC_CC_NOT_P0 : PCO_VOLCANIC_CC_P0;
   ld.burst_bytes = avail;
   if (vc->active_wf == ld.fence_set) {
      ld.sf = 3U - ld.sf;
      ld.fence_set = 3U - ld.fence_set;
   }
   ok = vemit_dma_ex(vc, ld, dwords);

out:
   vc->pinned_temps_mask[0] = prev_pinned_mask0;
   vc->pinned_temps_mask[1] = prev_pinned_mask1;
   vc->pinned_scratch_temp = prev_pinned;
   return ok;
}

static bool vemit_local_mem(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                            pco_ref data, pco_ref addr, unsigned bits, bool load)
{
   /* LDMOV/STMOV never write INTERNAL i0/i1; invalidate only elided lookahead
    * hints and, for direct-emitted LDMOV, the written destination range so
    * cached SH->INTERNAL staging survives across local memory accesses.
    */
   vc->elided_smp_base_instr = NULL;
   vc->elided_shift_sh_instr = NULL;
   const unsigned count = pco_ref_get_chans(data);
   assert(count >= 1 && count <= 4);
   assert(bits == 32 || bits == 16 || bits == 8);

   struct pco_volcanic_reg reg, addr_reg;
   if (!vemit_buffer_temp(vc, cc, addr, &addr_reg))
      return false;
   if (count == 1 && !load) {
      if (!vemit_buffer_temp(vc, cc, data, &reg))
         return false;
   } else if (!vmap_ref(vc, data, &reg)) {
      return false;
   }

   /* The packet is written directly below, so check it against the async D0
    * batch here: a load must not overwrite the operands of a pending SMP, and
    * neither op may read its result early.
    */
   const struct vwf_access access = {
      .src = { { load ? pco_vreg_none() : reg, count }, VWF_REG(addr_reg) },
      .dst = { { load ? reg : pco_vreg_none(), count } },
   };
   if (vemit_uvsw_d0_conflict(vc, &access) && !vemit_drain_uvsw_d0(vc))
      return false;

   if (load) {
      if (vc->p0_valid && vreg_overlap(reg, count, vc->p0_src, 1))
         vc->p0_valid = false;
      vemit_invalidate_smp_slot_reg(vc, reg, count);
      if (reg.bank == PCO_VOLCANIC_BANK_TEMP) {
         for (unsigned k = 0U; k < count; ++k) {
            unsigned idx = reg.index + k;
            if (idx < ARRAY_SIZE(vc->temp_sh_sum))
               vc->temp_sh_sum[idx].valid = false;
            if (idx < ARRAY_SIZE(vc->temp_u5))
               vc->temp_u5[idx] = false;
            vemit_invalidate_temp_copy(vc, (uint16_t)idx);
         }
      } else if (reg.bank == PCO_VOLCANIC_BANK_INTERNAL) {
         for (unsigned k = 0U; k < count; ++k) {
            unsigned idx = reg.index + k;
            if (idx < ARRAY_SIZE(vc->int_sh))
               vc->int_sh[idx].valid = false;
         }
      } else if (reg.bank == PCO_VOLCANIC_BANK_SLOT) {
         vemit_mark_slot_clobber(vc, reg.index, count);
      }
   }

   /* Local loads use D0 (sf=1, fence_set=1) and must never self-wait on W0
    * (fw=1 or fw=3). Under scoreboard wait fences with no pending async D0 op,
    * first try to rename a W0-only active producer chain to W1, then fold a
    * W1-only active wait fence (active_wf == 2U) directly into LDMOV's
    * fence_wait=2 instead of emitting a redundant CTRL.NOP(fw=2).
    * Under scoreboard wait fences, STMOV delegates to vemit_mov() ->
    * vemit_wf_issue() to carry fence_wait and ping-pong W0/W1.
    */
   uint8_t ld_fw = 0U;
   if (load && vc->wf_batch_limit && vc->active_wf == 1U && !vc->uvsw_d0_pending)
      vemit_try_rename_w0_to_w1(vc);
   if (load && vc->wf_batch_limit && vc->active_wf == 2U && !vc->uvsw_d0_pending) {
      ld_fw = 2U;
      vemit_clear_wait(vc, 2U);
      vemit_clear_slot_ctrl_fence(vc, 2U);
      vc->wf_tail.fence = 0;
   }
   if ((load || !vc->wf_batch_limit) && vc->active_wf) {
      if (vc->wf_batch_limit) {
         if (!vemit_wf_nop(vc, vc->active_wf))
            return false;
      } else if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){ .op = PCO_VOLCANIC_CTRL_NOP })) {
         return false;
      }
   }

   const struct pco_volcanic_reg dummy = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
   struct pco_volcanic_mov mov = {
      .mov_mode = load ? PCO_VOLCANIC_MOV_LDMOV : PCO_VOLCANIC_MOV_STMOV,
      .cc = cc,
      .sf = load ? 1U : 4U,
      .fence_set = 1U,
      .fence_wait = ld_fw,
      .cs_mem_en = true,
      .dst = load ? reg : dummy,
      .src = load ? dummy : reg,
      .bst_len = addr_reg,
      .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
      .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, bits == 32 ? 0 : bits == 16 ? 1 : 2),
      .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, count),
   };
   if (vc->wf_batch_limit && !load)
      return vemit_mov(vc, mov);
   uint32_t words[4];
   unsigned len = pco_volcanic_encode_mov(&mov, words);
   if (!vemit_append_words(vc, words, len))
      return false;
   vc->active_wf |= 1U;
   if (load) {
      if (vc->wf_batch_limit) {
         vc->wf[0].count = 1U;
         vwf_mark(vc->wf[0].writes, (struct vwf_range){ reg, count });
         vwf_mark(vc->wf[0].reads, (struct vwf_range){ addr_reg, 1U });
      }
   } else {
      vc->active_wf_is_store = true;
   }
   return true;
}

static unsigned vpck_fmt_chan_count(enum pco_pck_fmt pck_fmt)
{
   switch (pck_fmt) {
   case PCO_PCK_FMT_U8888:
   case PCO_PCK_FMT_S8888:
   case PCO_PCK_FMT_U1010102:
   case PCO_PCK_FMT_S1010102:
      return 4U;
   case PCO_PCK_FMT_U1616:
   case PCO_PCK_FMT_S1616:
   case PCO_PCK_FMT_F16F16:
      return 2U;
   case PCO_PCK_FMT_F111110:
      return 3U;
   default:
      return 1U;
   }
}

static bool vmap_pck_prog_fmt(uint32_t prog_fmt, enum pco_pck_fmt *fmt_out)
{
   switch (prog_fmt) {
   case PCO_PCK_FORMAT_U8888:
      *fmt_out = PCO_PCK_FMT_U8888;
      return true;
   case PCO_PCK_FORMAT_S8888:
      *fmt_out = PCO_PCK_FMT_S8888;
      return true;
   case PCO_PCK_FORMAT_F111110:
      *fmt_out = PCO_PCK_FMT_F111110;
      return true;
   case PCO_PCK_FORMAT_U1010102:
      *fmt_out = PCO_PCK_FMT_U1010102;
      return true;
   case PCO_PCK_FORMAT_S1010102:
      *fmt_out = PCO_PCK_FMT_S1010102;
      return true;
   case PCO_PCK_FORMAT_F16F16:
      *fmt_out = PCO_PCK_FMT_F16F16;
      return true;
   case PCO_PCK_FORMAT_U1616:
      *fmt_out = PCO_PCK_FMT_U1616;
      return true;
   case PCO_PCK_FORMAT_S1616:
      *fmt_out = PCO_PCK_FMT_S1616;
      return true;
   default:
      return false;
   }
}

static bool vresolve_const_u32(const struct vemit_ctx *vc,
                               pco_ref ref,
                               uint32_t *val_out)
{
   if (vref_const_val(ref, val_out))
      return true;
   if (pco_ref_is_reg(ref) &&
       pco_ref_get_reg_class(ref) == PCO_REG_CLASS_TEMP &&
       ref.val < ARRAY_SIZE(vc->temp_const) &&
       vc->temp_const[ref.val].valid) {
      *val_out = vc->temp_const[ref.val].val;
      return true;
   }
   return false;
}

static void vssbo_invalidate_temp(struct vemit_ctx *vc, uint16_t reg)
{
   if (reg < ARRAY_SIZE(vc->ssbo_addr))
      vc->ssbo_addr[reg].valid = false;
   if (reg < ARRAY_SIZE(vc->temp_from_sh))
      vc->temp_from_sh[reg].valid = false;
   if (reg < ARRAY_SIZE(vc->temp_const))
      vc->temp_const[reg].valid = false;
   if (reg > 0U && (reg - 1U) < ARRAY_SIZE(vc->ssbo_addr))
      vc->ssbo_addr[reg - 1U].valid = false;
   for (unsigned i = 0; i < ARRAY_SIZE(vc->ssbo_addr); ++i) {
      if (vc->ssbo_addr[i].valid &&
          (vc->ssbo_addr[i].off_reg == reg || vc->ssbo_addr[i].hi_reg == reg))
         vc->ssbo_addr[i].valid = false;
   }
}

static bool vref_touches_temp(pco_ref ref, uint16_t reg, unsigned min_chans)
{
   if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return false;
   unsigned ref_chans = pco_ref_get_chans(ref);
   unsigned chans = ref_chans > min_chans ? ref_chans : min_chans;
   return reg >= ref.val && reg < ref.val + chans;
}

static unsigned vinstr_dest_chans(const pco_instr *instr, unsigned idx)
{
   unsigned chans = pco_ref_get_chans(instr->dest[idx]);
   if ((instr->op == PCO_OP_LD || instr->op == PCO_OP_LD_BUFFER ||
        instr->op == PCO_OP_LD_BOUNDED || instr->op == PCO_OP_LD_BLOCK) &&
       idx == 0U && pco_ref_is_imm(instr->src[1])) {
      unsigned dwords = pco_ref_get_imm(instr->src[1]);
      if (dwords > chans)
         chans = dwords;
   } else if (pco_instr_has_rpt(instr)) {
      unsigned rpt = pco_instr_get_rpt(instr);
      if (rpt > chans)
         chans = rpt;
   }
   return chans;
}

static const struct list_head *vcf_parent_list(const pco_cf_node *node)
{
   const pco_cf_node *parent = node->parent;
   if (!parent)
      return NULL;
   switch (parent->type) {
   case PCO_CF_NODE_TYPE_FUNC:
      return &pco_cf_node_as_func((pco_cf_node *)parent)->body;
   case PCO_CF_NODE_TYPE_IF: {
      const pco_if *pif = pco_cf_node_as_if((pco_cf_node *)parent);
      switch (node->flag) {
      case PCO_CF_NODE_FLAG_PROLOGUE:
         return &pif->prologue;
      case PCO_CF_NODE_FLAG_IF_THEN:
         return &pif->then_body;
      case PCO_CF_NODE_FLAG_INTERLOGUE:
         return &pif->interlogue;
      case PCO_CF_NODE_FLAG_IF_ELSE:
         return &pif->else_body;
      case PCO_CF_NODE_FLAG_EPILOGUE:
         return &pif->epilogue;
      default:
         return NULL;
      }
   }
   case PCO_CF_NODE_TYPE_LOOP: {
      const pco_loop *loop = pco_cf_node_as_loop((pco_cf_node *)parent);
      switch (node->flag) {
      case PCO_CF_NODE_FLAG_PROLOGUE:
         return &loop->prologue;
      case PCO_CF_NODE_FLAG_BODY:
         return &loop->body;
      case PCO_CF_NODE_FLAG_INTERLOGUE:
         return &loop->interlogue;
      case PCO_CF_NODE_FLAG_EPILOGUE:
         return &loop->epilogue;
      default:
         return NULL;
      }
   }
   default:
      return NULL;
   }
}

static bool vinstr_writes_temp(const pco_instr *cand, uint16_t reg)
{
   for (unsigned d = 0U; d < cand->num_dests; d++) {
      if (vref_touches_temp(cand->dest[d], reg, vinstr_dest_chans(cand, d)))
         return true;
   }
   return false;
}

static bool vlist_writes_temp(const struct list_head *list, uint16_t reg);

static bool vcf_node_writes_temp(const pco_cf_node *node, uint16_t reg)
{
   switch (node->type) {
   case PCO_CF_NODE_TYPE_BLOCK: {
      const pco_block *block = pco_cf_node_as_block((pco_cf_node *)node);
      pco_foreach_instr_in_block (cand, block) {
         if (vinstr_writes_temp(cand, reg))
            return true;
      }
      return false;
   }
   case PCO_CF_NODE_TYPE_IF: {
      const pco_if *pif = pco_cf_node_as_if((pco_cf_node *)node);
      return vlist_writes_temp(&pif->prologue, reg) ||
             vlist_writes_temp(&pif->then_body, reg) ||
             vlist_writes_temp(&pif->interlogue, reg) ||
             vlist_writes_temp(&pif->else_body, reg) ||
             vlist_writes_temp(&pif->epilogue, reg);
   }
   case PCO_CF_NODE_TYPE_LOOP: {
      const pco_loop *loop = pco_cf_node_as_loop((pco_cf_node *)node);
      return vlist_writes_temp(&loop->prologue, reg) ||
             vlist_writes_temp(&loop->body, reg) ||
             vlist_writes_temp(&loop->interlogue, reg) ||
             vlist_writes_temp(&loop->epilogue, reg);
   }
   default:
      return true;
   }
}

static bool vlist_writes_temp(const struct list_head *list, uint16_t reg)
{
   list_for_each_entry (pco_cf_node, child, list, link) {
      if (vcf_node_writes_temp(child, reg))
         return true;
   }
   return false;
}

static bool vblock_rev_find_movi32(const pco_block *block,
                                  const pco_instr *before,
                                  uint16_t reg,
                                  bool *found_write,
                                  uint32_t *imm_out)
{
   const struct list_head *start = before ? before->link.prev : block->instrs.prev;
   for (const struct list_head *cur = start; cur != &block->instrs; cur = cur->prev) {
      const pco_instr *cand = list_entry(cur, pco_instr, link);
      if (!vinstr_writes_temp(cand, reg))
         continue;
      *found_write = true;
      enum pco_volcanic_cc def_cc = PCO_VOLCANIC_CC_EXEC_MASK;
      if (pco_instr_has_exec_cnd(cand))
         def_cc = vmap_exec_cnd(pco_instr_get_exec_cnd(cand));
      return cand->op == PCO_OP_MOVI32 &&
             cand->num_dests == 1U &&
             vinstr_dest_chans(cand, 0U) == 1U &&
             (def_cc == PCO_VOLCANIC_CC_ALWAYS ||
              def_cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
             vref_const_val(cand->src[0], imm_out);
   }
   return false;
}

static bool vlist_rev_find_movi32(const struct list_head *list,
                                 const struct list_head *start,
                                 uint16_t reg,
                                 bool *found_write,
                                 uint32_t *imm_out)
{
   for (const struct list_head *cur = start; cur != list; cur = cur->prev) {
      const pco_cf_node *sib = list_entry(cur, pco_cf_node, link);
      if (sib->type == PCO_CF_NODE_TYPE_BLOCK) {
         if (vblock_rev_find_movi32(pco_cf_node_as_block((pco_cf_node *)sib), NULL,
                                    reg, found_write, imm_out))
            return true;
         if (*found_write)
            return false;
      } else if (vcf_node_writes_temp(sib, reg)) {
         *found_write = true;
         return false;
      }
   }
   return false;
}

static bool vresolve_pck_prog_const_u32(const struct vemit_ctx *vc,
                                        const pco_instr *use,
                                        pco_ref ref,
                                        uint32_t *val_out)
{
   if (vresolve_const_u32(vc, ref, val_out))
      return true;
   if (!pco_ref_is_reg(ref) ||
       pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(ref) != 1U ||
       !use->parent_block || !use->parent_block->parent_func)
      return false;

   const uint16_t reg = ref.val;
   bool found_write = false;
   if (vblock_rev_find_movi32(use->parent_block, use, reg, &found_write, val_out))
      return true;
   if (found_write)
      return false;

   /* Structured-CFG reaching-def walk: walk backwards along dominating
    * siblings/ancestors so disjoint reuses of `reg` elsewhere in the function
    * do not force the dynamic 8-way pck.prog dispatch fallback.
    */
   for (const pco_cf_node *node = &use->parent_block->cf_node;
        node->parent;
        node = node->parent) {
      const struct list_head *head = vcf_parent_list(node);
      if (!head)
         return false;
      if (vlist_rev_find_movi32(head, node->link.prev, reg, &found_write, val_out))
         return true;
      if (found_write)
         return false;

      if (node->parent->type == PCO_CF_NODE_TYPE_IF) {
         const pco_if *pif = pco_cf_node_as_if((pco_cf_node *)node->parent);
         if (node->flag == PCO_CF_NODE_FLAG_EPILOGUE) {
            if (vlist_writes_temp(&pif->then_body, reg) ||
                vlist_writes_temp(&pif->else_body, reg) ||
                vlist_writes_temp(&pif->interlogue, reg))
               return false;
            if (vlist_rev_find_movi32(&pif->prologue, pif->prologue.prev,
                                      reg, &found_write, val_out))
               return true;
            if (found_write)
               return false;
         } else if (node->flag == PCO_CF_NODE_FLAG_IF_ELSE) {
            if (vlist_writes_temp(&pif->interlogue, reg))
               return false;
            if (vlist_rev_find_movi32(&pif->prologue, pif->prologue.prev,
                                      reg, &found_write, val_out))
               return true;
            if (found_write)
               return false;
         } else if (node->flag == PCO_CF_NODE_FLAG_IF_THEN ||
                    node->flag == PCO_CF_NODE_FLAG_INTERLOGUE) {
            if (vlist_rev_find_movi32(&pif->prologue, pif->prologue.prev,
                                      reg, &found_write, val_out))
               return true;
            if (found_write)
               return false;
         }
      } else if (node->parent->type == PCO_CF_NODE_TYPE_LOOP) {
         const pco_loop *loop = pco_cf_node_as_loop((pco_cf_node *)node->parent);
         if (node->flag != PCO_CF_NODE_FLAG_PROLOGUE) {
            /* A definition outside or in the prologue can be clobbered on a
             * subsequent iteration if any part of the loop body writes `reg`.
             */
            if (vlist_writes_temp(&loop->body, reg) ||
                vlist_writes_temp(&loop->interlogue, reg) ||
                vlist_writes_temp(&loop->epilogue, reg))
               return false;
            if (vlist_rev_find_movi32(&loop->prologue, loop->prologue.prev,
                                      reg, &found_write, val_out))
               return true;
            if (found_write)
               return false;
         }
      }
   }
   return false;
}

static unsigned vinstr_src_chans(const pco_instr *instr, unsigned idx)
{
   unsigned chans = pco_ref_get_chans(instr->src[idx]);
   if (((instr->op == PCO_OP_LD || instr->op == PCO_OP_LD_BOUNDED ||
         instr->op == PCO_OP_LD_BLOCK) && idx == 2U) ||
       (instr->op == PCO_OP_ST32 && idx == 3U) ||
       (instr->op == PCO_OP_IDF && idx == 1U)) {
      if (chans < 2U)
         chans = 2U;
   } else if (instr->op == PCO_OP_ATOMIC && idx == 1U) {
      const unsigned min_chans =
         pco_instr_get_atom_op(instr) == PCO_ATOM_OP_CMPXCHG ? 4U : 3U;
      if (chans < min_chans)
         chans = min_chans;
   } else if (instr->op == PCO_OP_ST32 && idx == 0U && pco_ref_is_imm(instr->src[2])) {
      unsigned dwords = pco_ref_get_imm(instr->src[2]);
      if (dwords > chans)
         chans = dwords;
   } else if (pco_instr_has_rpt(instr)) {
      unsigned rpt = pco_instr_get_rpt(instr);
      if (rpt > chans)
         chans = rpt;
   }
   return chans;
}

static void vssbo_invalidate_instr_dests(struct vemit_ctx *vc, const pco_instr *instr)
{
   for (unsigned d = 0; d < instr->num_dests; ++d) {
      pco_ref ref = instr->dest[d];
      if (!pco_ref_is_reg(ref) || pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
         continue;
      unsigned chans = vinstr_dest_chans(instr, d);
      for (unsigned c = 0; c < chans; ++c)
         vssbo_invalidate_temp(vc, (uint16_t)(ref.val + c));
   }
}

enum vssbo_cf_res {
   VSSBO_CF_PASS = 0,
   VSSBO_CF_KILLED = 1,
   VSSBO_CF_READ = 2,
};

static bool
vssbo_is_ancestor_cf(const pco_cf_node *node, const pco_cf_node *cand)
{
   for (const pco_cf_node *p = node->parent; p; p = p->parent) {
      if (p == cand)
         return true;
   }
   return false;
}

static void
vssbo_note_escape(const pco_cf_node **esc_loop, const pco_cf_node *target_loop)
{
   if (!esc_loop || !target_loop)
      return;
   if (!*esc_loop || vssbo_is_ancestor_cf(*esc_loop, target_loop))
      *esc_loop = target_loop;
}

static enum vssbo_cf_res
vssbo_scan_reg_in_cf_list_ex(const struct list_head *list,
                             const pco_cf_node *start_after,
                             const pco_cf_node *allowed_br_target,
                             uint16_t reg,
                             const pco_cf_node **esc_loop,
                             unsigned init_max_fwd_idx,
                             enum pco_volcanic_cc prod_cc)
{
   unsigned max_fwd_idx = init_max_fwd_idx;

   for (const struct list_head *pos = start_after ? start_after->link.next
                                                  : list->next;
        pos != list;
        pos = pos->next) {
      const pco_cf_node *cf = list_entry(pos, pco_cf_node, link);
      if (cf->type == PCO_CF_NODE_TYPE_BLOCK) {
         const pco_block *b = pco_cf_node_as_block((pco_cf_node *)cf);
         if (b->index >= max_fwd_idx)
            max_fwd_idx = 0;
         bool block_no_kill = false;
         pco_foreach_instr_in_block (ni, (pco_block *)b) {
            if (ni->op == PCO_OP_BR_NEXT || ni->op == PCO_OP_BREAK)
               return VSSBO_CF_READ;
            if (ni->op == PCO_OP_BR_SKIP_NEXT)
               block_no_kill = true;
            if (ni->op == PCO_OP_BR) {
               const pco_cf_node *t = ni->target_cf_node;
               const bool ok_loop_br =
                  allowed_br_target && t == allowed_br_target;
               const bool ok_local_fwd =
                  t && t->type == PCO_CF_NODE_TYPE_BLOCK &&
                  t->parent == b->cf_node.parent &&
                  pco_cf_node_as_block((pco_cf_node *)t)->index > b->index;
               const bool ok_loop_exit =
                  t && t->type == PCO_CF_NODE_TYPE_BLOCK &&
                  t->parent && t->parent->type == PCO_CF_NODE_TYPE_LOOP &&
                  t->flag == PCO_CF_NODE_FLAG_EPILOGUE &&
                  vssbo_is_ancestor_cf(&b->cf_node, t->parent) &&
                  pco_cf_node_as_block((pco_cf_node *)t)->index > b->index;
               if (!ok_loop_br && !ok_local_fwd && !ok_loop_exit)
                  return VSSBO_CF_READ;
               if (ok_local_fwd) {
                  unsigned tidx = pco_cf_node_as_block((pco_cf_node *)t)->index;
                  if (tidx > max_fwd_idx)
                     max_fwd_idx = tidx;
               }
               if (ok_loop_exit)
                  vssbo_note_escape(esc_loop, t->parent);
            }
            for (unsigned s = 0; s < ni->num_srcs; ++s) {
               unsigned sc = vinstr_src_chans(ni, s);
               if (vref_touches_temp(ni->src[s], reg, sc))
                  return VSSBO_CF_READ;
            }
            enum pco_volcanic_cc ncc =
               pco_instr_has_exec_cnd(ni)
                  ? vmap_exec_cnd(pco_instr_get_exec_cnd(ni))
                  : PCO_VOLCANIC_CC_EXEC_MASK;
            const bool kills = (prod_cc == PCO_VOLCANIC_CC_ALWAYS)
                                  ? (ncc == PCO_VOLCANIC_CC_ALWAYS)
                                  : (ncc == PCO_VOLCANIC_CC_ALWAYS ||
                                     ncc == PCO_VOLCANIC_CC_EXEC_MASK);
            if (!max_fwd_idx && !block_no_kill && kills) {
               for (unsigned d = 0; d < ni->num_dests; ++d) {
                  unsigned dc = vinstr_dest_chans(ni, d);
                  if (vref_touches_temp(ni->dest[d], reg, dc))
                     return VSSBO_CF_KILLED;
               }
            }
            if (ni->op == PCO_OP_CNDST || ni->op == PCO_OP_CNDSM ||
                ni->op == PCO_OP_CNDLT || ni->op == PCO_OP_CNDEF)
               block_no_kill = true;
         }
      } else if (cf->type == PCO_CF_NODE_TYPE_IF) {
         const pco_if *pif = pco_cf_node_as_if((pco_cf_node *)cf);
         if (vref_touches_temp(pif->cond, reg, 1U))
            return VSSBO_CF_READ;
         const pco_cf_node *esc_pro = NULL, *esc_then = NULL,
                           *esc_inter = NULL, *esc_else = NULL,
                           *esc_epi = NULL;
         enum vssbo_cf_res r_pro =
            vssbo_scan_reg_in_cf_list_ex(&pif->prologue, NULL, NULL, reg,
                                         &esc_pro, 0, prod_cc);
         vssbo_note_escape(esc_loop, esc_pro);
         if (r_pro == VSSBO_CF_READ)
            return VSSBO_CF_READ;
         if (!max_fwd_idx && r_pro == VSSBO_CF_KILLED)
            return VSSBO_CF_KILLED;
         enum vssbo_cf_res r_then =
            vssbo_scan_reg_in_cf_list_ex(&pif->then_body, NULL, NULL, reg,
                                         &esc_then, 0, prod_cc);
         vssbo_note_escape(esc_loop, esc_then);
         if (r_then == VSSBO_CF_READ)
            return VSSBO_CF_READ;
         enum vssbo_cf_res r_inter =
            vssbo_scan_reg_in_cf_list_ex(&pif->interlogue, NULL, NULL, reg,
                                         &esc_inter, 0, prod_cc);
         vssbo_note_escape(esc_loop, esc_inter);
         if (r_inter == VSSBO_CF_READ)
            return VSSBO_CF_READ;
         enum vssbo_cf_res r_else =
            (r_inter == VSSBO_CF_KILLED)
               ? VSSBO_CF_KILLED
               : vssbo_scan_reg_in_cf_list_ex(&pif->else_body, NULL, NULL, reg,
                                              &esc_else, 0, prod_cc);
         vssbo_note_escape(esc_loop, esc_else);
         if (r_else == VSSBO_CF_READ)
            return VSSBO_CF_READ;
         if (!max_fwd_idx && prod_cc != PCO_VOLCANIC_CC_ALWAYS &&
             r_then == VSSBO_CF_KILLED && r_else == VSSBO_CF_KILLED)
            return VSSBO_CF_KILLED;
         enum vssbo_cf_res r_epi =
            vssbo_scan_reg_in_cf_list_ex(&pif->epilogue, NULL, NULL, reg,
                                         &esc_epi, 0, prod_cc);
         vssbo_note_escape(esc_loop, esc_epi);
         if (r_epi == VSSBO_CF_READ)
            return VSSBO_CF_READ;
         if (!max_fwd_idx && r_epi == VSSBO_CF_KILLED)
            return VSSBO_CF_KILLED;
      } else {
         return VSSBO_CF_READ;
      }
   }
   return VSSBO_CF_PASS;
}

static bool vssbo_reg_dead_after_block_cc(const pco_block *blk, uint16_t reg,
                                          enum pco_volcanic_cc prod_cc)
{
   const pco_cf_node *esc_loop = NULL;
   unsigned blk_max_fwd_idx = 0;
   pco_foreach_instr_in_block (ni, (pco_block *)blk) {
      if (ni->op == PCO_OP_BR) {
         const pco_cf_node *t = ni->target_cf_node;
         if (!t || t->type != PCO_CF_NODE_TYPE_BLOCK ||
             pco_cf_node_as_block((pco_cf_node *)t)->index <= blk->index)
            return false;
         if (t->parent && t->parent->type == PCO_CF_NODE_TYPE_LOOP &&
             t->flag == PCO_CF_NODE_FLAG_EPILOGUE &&
             vssbo_is_ancestor_cf(&blk->cf_node, t->parent))
            vssbo_note_escape(&esc_loop, t->parent);
         else if (t->parent != blk->cf_node.parent)
            return false;
         else {
            unsigned tidx = pco_cf_node_as_block((pco_cf_node *)t)->index;
            if (tidx > blk_max_fwd_idx)
               blk_max_fwd_idx = tidx;
         }
      }
   }

   const pco_cf_node *cur = &blk->cf_node;
   while (cur->parent) {
      const unsigned init_fwd = (cur == &blk->cf_node) ? blk_max_fwd_idx : 0;
      const pco_cf_node *parent = cur->parent;
      if (parent->type == PCO_CF_NODE_TYPE_FUNC) {
         const pco_func *fn = pco_cf_node_as_func((pco_cf_node *)parent);
         return vssbo_scan_reg_in_cf_list_ex(&fn->body, cur, NULL, reg, NULL,
                                             init_fwd, prod_cc) != VSSBO_CF_READ;
      } else if (parent->type == PCO_CF_NODE_TYPE_IF) {
         const pco_if *pif = pco_cf_node_as_if((pco_cf_node *)parent);
         enum vssbo_cf_res res = VSSBO_CF_PASS;
         if (cur->flag == PCO_CF_NODE_FLAG_IF_THEN) {
            res = vssbo_scan_reg_in_cf_list_ex(&pif->then_body, cur, NULL, reg,
                                               &esc_loop, init_fwd, prod_cc);
            if (res == VSSBO_CF_READ)
               return false;
            if (res == VSSBO_CF_KILLED && !esc_loop)
               return true;
            if (res != VSSBO_CF_KILLED) {
               if (vssbo_scan_reg_in_cf_list_ex(&pif->interlogue, NULL, NULL,
                                                reg, &esc_loop,
                                                0, prod_cc) == VSSBO_CF_READ)
                  return false;
               res = vssbo_scan_reg_in_cf_list_ex(&pif->epilogue, NULL, NULL,
                                                  reg, &esc_loop, 0, prod_cc);
            }
         } else if (cur->flag == PCO_CF_NODE_FLAG_IF_ELSE) {
            res = vssbo_scan_reg_in_cf_list_ex(&pif->else_body, cur, NULL, reg,
                                               &esc_loop, init_fwd, prod_cc);
            if (res == VSSBO_CF_READ)
               return false;
            if (res == VSSBO_CF_KILLED && !esc_loop)
               return true;
            if (res != VSSBO_CF_KILLED)
               res = vssbo_scan_reg_in_cf_list_ex(&pif->epilogue, NULL, NULL,
                                                  reg, &esc_loop, 0, prod_cc);
         } else if (cur->flag == PCO_CF_NODE_FLAG_EPILOGUE) {
            res = vssbo_scan_reg_in_cf_list_ex(&pif->epilogue, cur, NULL, reg,
                                               &esc_loop, init_fwd, prod_cc);
         } else {
            return false;
         }
         if (res == VSSBO_CF_READ)
            return false;
         if (res == VSSBO_CF_KILLED && !esc_loop)
            return true;
         cur = parent;
      } else if (parent->type == PCO_CF_NODE_TYPE_LOOP) {
         const pco_loop *lp = pco_cf_node_as_loop((pco_cf_node *)parent);
         if (cur->flag != PCO_CF_NODE_FLAG_BODY || list_is_empty(&lp->body))
            return false;
         const pco_cf_node *lp_hdr =
            list_first_entry(&lp->body, pco_cf_node, link);
         /* A rotated loop branches back to the node after its exit test. */
         if (list_is_singular(&lp->interlogue)) {
            struct list_head *latch = (struct list_head *)&lp->interlogue;
            const pco_instr *back =
               pco_last_instr(pco_cf_node_as_block(pco_cf_node_head(latch)));
            if (back && back->op == PCO_OP_BR && back->target_cf_node &&
                back->target_cf_node->parent == parent &&
                back->target_cf_node->flag == PCO_CF_NODE_FLAG_BODY)
               lp_hdr = back->target_cf_node;
         }
         /* Require no read in the remainder of the loop body, the loop
          * interlogue (allowing its backedge branch to lp_hdr), the full loop
          * body (covering backedges and any forward continue bypassing a kill),
          * or the loop epilogue. If the only loop-exit escape targets this
          * loop's epilogue, clear it before checking lp->epilogue.
          */
         if (vssbo_scan_reg_in_cf_list_ex(&lp->body, cur, NULL, reg,
                                          &esc_loop,
                                          init_fwd, prod_cc) == VSSBO_CF_READ)
            return false;
         if (vssbo_scan_reg_in_cf_list_ex(&lp->interlogue, NULL, lp_hdr, reg,
                                          &esc_loop, 0, prod_cc) == VSSBO_CF_READ)
            return false;
         if (vssbo_scan_reg_in_cf_list_ex(&lp->body, NULL, NULL, reg,
                                          &esc_loop, 0, prod_cc) == VSSBO_CF_READ)
            return false;
         if (esc_loop == parent)
            esc_loop = NULL;
         enum vssbo_cf_res r_epi =
            vssbo_scan_reg_in_cf_list_ex(&lp->epilogue, NULL, NULL, reg,
                                         &esc_loop, 0, prod_cc);
         if (r_epi == VSSBO_CF_READ)
            return false;
         if (r_epi == VSSBO_CF_KILLED && !esc_loop)
            return true;
         cur = parent;
      } else {
         return false;
      }
   }
   return true;
}

static bool vssbo_reg_dead_after_block(const pco_block *blk, uint16_t reg)
{
   return vssbo_reg_dead_after_block_cc(blk, reg, PCO_VOLCANIC_CC_EXEC_MASK);
}

/* Verify that a TEMP address pair (d0_idx, d1_idx = d0_idx + 1) produced by an
 * SH-based PCO_OP_ADD64_32 is consumed exclusively by DMA address operands
 * (and/or chained PCO_OP_ADD64_32 offsets within the same block) and is never
 * observed as a general 64-bit integer value.
 */
static bool vssbo_can_fold_add64(const pco_instr *instr,
                                 uint16_t d0_idx,
                                 uint16_t d1_idx,
                                 unsigned depth)
{
   if (depth > 4U || d0_idx == d1_idx || !instr->parent_block)
      return false;

   bool d0_alive = true;
   bool d1_alive = true;
   bool saw_consumer = false;
   bool past_self = false;

   pco_foreach_instr_in_block (next, instr->parent_block) {
      if (!past_self) {
         if (next == instr)
            past_self = true;
         continue;
      }
      if (!d0_alive && !d1_alive)
         break;

      if (next->op == PCO_OP_LD || next->op == PCO_OP_ST32 ||
          next->op == PCO_OP_ST_TILED || next->op == PCO_OP_IDF ||
          next->op == PCO_OP_ATOMIC) {
         unsigned addr_src = (next->op == PCO_OP_LD)       ? 2U :
                             (next->op == PCO_OP_ST32)     ? 3U :
                             (next->op == PCO_OP_ST_TILED) ? 4U : 1U;
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            if (s == addr_src)
               continue;
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
         pco_ref aref = next->src[addr_src];
         if (pco_ref_is_reg(aref) &&
             pco_ref_get_reg_class(aref) == PCO_REG_CLASS_TEMP) {
            if (d1_idx == d0_idx + 1U && aref.val == d0_idx &&
                d0_alive && d1_alive) {
               saw_consumer = true;
            } else {
               unsigned ac = vinstr_src_chans(next, addr_src);
               if ((d0_alive && vref_touches_temp(aref, d0_idx, ac)) ||
                   (d1_alive && vref_touches_temp(aref, d1_idx, ac)))
                  return false;
            }
         }
      } else if (next->op == PCO_OP_ADD64_32) {
         bool chain_match =
            d0_alive && d1_alive &&
            pco_ref_is_null(next->src[3]) &&
            pco_ref_is_reg(next->src[0]) &&
            pco_ref_get_reg_class(next->src[0]) == PCO_REG_CLASS_TEMP &&
            next->src[0].val == d0_idx &&
            pco_ref_is_reg(next->src[1]) &&
            pco_ref_get_reg_class(next->src[1]) == PCO_REG_CLASS_TEMP &&
            next->src[1].val == d1_idx &&
            !vref_touches_temp(next->src[2], d0_idx, 1U) &&
            !vref_touches_temp(next->src[2], d1_idx, 1U) &&
            !next->src[0].neg && !next->src[0].abs &&
            !next->src[2].neg && !next->src[2].abs &&
            pco_ref_is_reg(next->dest[0]) &&
            pco_ref_get_reg_class(next->dest[0]) == PCO_REG_CLASS_TEMP &&
            pco_ref_is_reg(next->dest[1]) &&
            pco_ref_get_reg_class(next->dest[1]) == PCO_REG_CLASS_TEMP &&
            next->dest[1].val == next->dest[0].val + 1U;
         if (chain_match) {
            enum pco_volcanic_cc ncc =
               pco_instr_has_exec_cnd(next)
                  ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
                  : PCO_VOLCANIC_CC_EXEC_MASK;
            bool ok_cc = (ncc == PCO_VOLCANIC_CC_ALWAYS ||
                          ncc == PCO_VOLCANIC_CC_EXEC_MASK);
            bool ok_s2 = pco_ref_is_imm(next->src[2]) ||
                         (pco_ref_is_reg(next->src[2]) &&
                          (pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_TEMP ||
                           pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_SHARED ||
                           pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_SPEC ||
                           pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_CONST ||
                           pco_ref_get_reg_class(next->src[2]) == PCO_REG_CLASS_VOLCANIC_CONST));
            if (!ok_cc || !ok_s2 ||
                !vssbo_can_fold_add64(next, (uint16_t)next->dest[0].val,
                                      (uint16_t)next->dest[1].val, depth + 1U))
               return false;
            saw_consumer = true;
         } else {
            for (unsigned s = 0; s < next->num_srcs; ++s) {
               if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, 1U)) ||
                   (d1_alive && vref_touches_temp(next->src[s], d1_idx, 1U)))
                  return false;
            }
         }
      } else {
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
      }

      for (unsigned d = 0; d < next->num_dests; ++d) {
         unsigned dc = vinstr_dest_chans(next, d);
         if (vref_touches_temp(next->dest[d], d0_idx, dc))
            d0_alive = false;
         if (vref_touches_temp(next->dest[d], d1_idx, dc))
            d1_alive = false;
      }
   }

   if (!saw_consumer)
      return false;

   /* If either half is still live at block exit, verify via structured CF
    * liveness that no reachable subsequent block reads it before overwrite
    * (conservative fail-closed on loops and backward branches).
    */
   if (d0_alive && !vssbo_reg_dead_after_block(instr->parent_block, d0_idx))
      return false;
   if (d1_alive && !vssbo_reg_dead_after_block(instr->parent_block, d1_idx))
      return false;

   return true;
}


static bool vssbo_only_dma_addr_consumers(const pco_instr *instr,
                                          uint16_t d0_idx,
                                          uint16_t d1_idx)
{
   if (d1_idx != d0_idx + 1U || !instr->parent_block)
      return false;

   bool d0_alive = true, d1_alive = true, saw_consumer = false;
   bool past_self = false;
   const pco_instr *last_consumer = NULL;

   pco_foreach_instr_in_block (next, instr->parent_block) {
      if (!past_self) {
         if (next == instr)
            past_self = true;
         continue;
      }
      if (!d0_alive && !d1_alive)
         break;

      if (next->op == PCO_OP_LD || next->op == PCO_OP_ST32 ||
          next->op == PCO_OP_ST_TILED || next->op == PCO_OP_IDF ||
          next->op == PCO_OP_ATOMIC) {
         unsigned addr_src = (next->op == PCO_OP_LD)       ? 2U :
                             (next->op == PCO_OP_ST32)     ? 3U :
                             (next->op == PCO_OP_ST_TILED) ? 4U : 1U;
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            if (s == addr_src)
               continue;
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
         pco_ref aref = next->src[addr_src];
         if (pco_ref_is_reg(aref) &&
             pco_ref_get_reg_class(aref) == PCO_REG_CLASS_TEMP) {
            if (aref.val == d0_idx && d0_alive && d1_alive) {
               saw_consumer = true;
               last_consumer = next;
            } else {
               unsigned ac = vinstr_src_chans(next, addr_src);
               if ((d0_alive && vref_touches_temp(aref, d0_idx, ac)) ||
                   (d1_alive && vref_touches_temp(aref, d1_idx, ac)))
                  return false;
            }
         }
      } else {
         for (unsigned s = 0; s < next->num_srcs; ++s) {
            unsigned sc = vinstr_src_chans(next, s);
            if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
                (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc)))
               return false;
         }
      }

      for (unsigned d = 0; d < next->num_dests; ++d) {
         unsigned dc = vinstr_dest_chans(next, d);
         if (vref_touches_temp(next->dest[d], d0_idx, dc))
            d0_alive = false;
         if (vref_touches_temp(next->dest[d], d1_idx, dc))
            d1_alive = false;
      }
   }

   if (!saw_consumer)
      return false;

   const pco_instr *after = last_consumer ? pco_next_instr((pco_instr *)last_consumer) : NULL;
   if (d0_alive) {
      bool dead = (after && after->live_temps &&
                   !vint_promo_is_temp_live(after->live_temps_mask, d0_idx)) ||
                  vssbo_reg_dead_after_block(instr->parent_block, d0_idx);
      if (!dead)
         return false;
   }
   if (d1_alive) {
      bool dead = (after && after->live_temps &&
                   !vint_promo_is_temp_live(after->live_temps_mask, d1_idx)) ||
                  vssbo_reg_dead_after_block(instr->parent_block, d1_idx);
      if (!dead)
         return false;
   }
   return true;
}

/* Verify that a TEMP offset register `off_reg` stays unmodified until every
 * consumer of a folded ADD64_32 pair (d0_idx, d1_idx) in the same block has
 * executed, so we can reference `off_reg` directly with zero TEMP->TEMP copy.
 */
static bool vssbo_can_defer_off_reg(const pco_instr *instr,
                                    uint16_t d0_idx,
                                    uint16_t d1_idx,
                                    uint16_t off_reg)
{
   if (off_reg == d0_idx)
      return true;
   if (!instr->parent_block)
      return false;

   bool d0_alive = true;
   bool d1_alive = true;
   bool off_alive = true;
   bool past_self = false;

   pco_foreach_instr_in_block (next, instr->parent_block) {
      if (!past_self) {
         if (next == instr)
            past_self = true;
         continue;
      }
      if (!d0_alive && !d1_alive)
         break;

      for (unsigned s = 0; s < next->num_srcs; ++s) {
         unsigned sc = vinstr_src_chans(next, s);
         if ((d0_alive && vref_touches_temp(next->src[s], d0_idx, sc)) ||
             (d1_alive && vref_touches_temp(next->src[s], d1_idx, sc))) {
            if (!off_alive)
               return false;
         }
      }

      for (unsigned d = 0; d < next->num_dests; ++d) {
         unsigned dc = vinstr_dest_chans(next, d);
         if (vref_touches_temp(next->dest[d], off_reg, dc))
            off_alive = false;
         if (vref_touches_temp(next->dest[d], d0_idx, dc))
            d0_alive = false;
         if (vref_touches_temp(next->dest[d], d1_idx, dc))
            d1_alive = false;
      }
   }

   return true;
}

/* Check whether an `mbyp r_hi, sh_hi` (odd sh_hi) immediately precedes a
 * foldable SH-based `add64_32 (d0, d1) = (sh_lo, r_hi) + off` that overwrites
 * r_hi — allowing us to elide the FOP.FMOV entirely (avoiding FTZ on sh_hi).
 */
static bool vreg_dead_after_instr(const pco_instr *after, uint16_t reg);

static bool vssbo_can_elide_sh_mbyp(const pco_instr *instr,
                                    uint16_t dst_temp,
                                    uint16_t src_sh)
{
   if ((src_sh & 1U) == 0U || !instr->parent_block)
      return false;

   const pco_instr *next = NULL;
   bool past_self = false;
   pco_foreach_instr_in_block (it, instr->parent_block) {
      if (!past_self) {
         if (it == instr)
            past_self = true;
         continue;
      }
      next = it;
      break;
   }
   if (!next || next->op != PCO_OP_ADD64_32 || !pco_ref_is_null(next->src[3]))
      return false;

   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != PCO_VOLCANIC_CC_ALWAYS && ncc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;

   if (!pco_ref_is_reg(next->src[0]) ||
       pco_ref_get_reg_class(next->src[0]) != PCO_REG_CLASS_SHARED ||
       next->src[0].val != src_sh - 1U)
      return false;
   if (!pco_ref_is_reg(next->src[1]) ||
       pco_ref_get_reg_class(next->src[1]) != PCO_REG_CLASS_TEMP ||
       next->src[1].val != dst_temp)
      return false;
   if (vref_touches_temp(next->src[2], dst_temp, 1U) ||
       next->src[0].neg || next->src[0].abs ||
       next->src[2].neg || next->src[2].abs)
      return false;
   if (!pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       !pco_ref_is_reg(next->dest[1]) ||
       pco_ref_get_reg_class(next->dest[1]) != PCO_REG_CLASS_TEMP ||
       next->dest[1].val != next->dest[0].val + 1U)
      return false;
   /* Require the ADD64_32 itself to overwrite dst_temp (or dst_temp to be
    * provably dead after it) so dst_temp is never observed after the elided
    * mbyp.
    */
   if (next->dest[0].val != dst_temp && next->dest[1].val != dst_temp &&
       !vreg_dead_after_instr(next, dst_temp))
      return false;

   return vssbo_can_fold_add64(next, (uint16_t)next->dest[0].val,
                               (uint16_t)next->dest[1].val, 0U);
}

/* Prove that TEMP register `reg` is dead immediately after `after` (either
 * overwritten unconditionally before any subsequent read in the same block, or
 * dead across all reachable following CF nodes via vssbo_reg_dead_after_block).
 */
static bool vreg_dead_after_instr_cc(const pco_instr *after,
                                     uint16_t reg,
                                     enum pco_volcanic_cc prod_cc)
{
   if (!after || !after->parent_block)
      return false;

   bool past_after = false;
   pco_foreach_instr_in_block (ni, (pco_block *)after->parent_block) {
      if (!past_after) {
         if (ni == after)
            past_after = true;
         continue;
      }
      if (ni->op == PCO_OP_BR_SKIP_NEXT || ni->op == PCO_OP_BR_NEXT ||
          ni->op == PCO_OP_BREAK || ni->op == PCO_OP_CNDST ||
          ni->op == PCO_OP_CNDSM || ni->op == PCO_OP_CNDLT ||
          ni->op == PCO_OP_CNDEND || ni->op == PCO_OP_CNDEF)
         return false;
      if (ni->op == PCO_OP_BR) {
         const pco_cf_node *t = ni->target_cf_node;
         if (pco_next_instr((pco_instr *)ni) ||
             !t || t->type != PCO_CF_NODE_TYPE_BLOCK ||
             pco_cf_node_as_block((pco_cf_node *)t)->index <=
                after->parent_block->index)
            return false;
      }
      for (unsigned s = 0; s < ni->num_srcs; ++s) {
         unsigned sc = vinstr_src_chans(ni, s);
         if (vref_touches_temp(ni->src[s], reg, sc))
            return false;
      }
      enum pco_volcanic_cc ncc =
         pco_instr_has_exec_cnd(ni)
            ? vmap_exec_cnd(pco_instr_get_exec_cnd(ni))
            : PCO_VOLCANIC_CC_EXEC_MASK;
      /* An ALWAYS producer writes inactive lanes too; only an ALWAYS write
       * unconditionally kills all lanes of such a producer.
       */
      const bool kills = (prod_cc == PCO_VOLCANIC_CC_ALWAYS)
                            ? (ncc == PCO_VOLCANIC_CC_ALWAYS)
                            : (ncc == PCO_VOLCANIC_CC_ALWAYS ||
                               ncc == PCO_VOLCANIC_CC_EXEC_MASK);
      if (kills) {
         for (unsigned d = 0; d < ni->num_dests; ++d) {
            unsigned dc = vinstr_dest_chans(ni, d);
            if (vref_touches_temp(ni->dest[d], reg, dc))
               return true;
         }
      }
   }

   return vssbo_reg_dead_after_block_cc(after->parent_block, reg, prod_cc);
}

static bool vreg_dead_after_instr(const pco_instr *after, uint16_t reg)
{
   return vreg_dead_after_instr_cc(after, reg, PCO_VOLCANIC_CC_EXEC_MASK);
}

/* Check whether `mbyp r_tmp, shM` immediately precedes a PCO_OP_SHIFT reading
 * `r_tmp` exclusively as its shifted value (src[0]) and `r_tmp` is dead after
 * the shift, allowing SHIFT to stage shM directly into INTERNAL without the
 * intermediate BIT_LUT16 TEMP copy.
 */
static bool vshift_split_sc(uint32_t imm, int *sc_a_out, int *sc_b_out)
{
   if (imm == 0U || imm >= 32U || pco_volcanic_sc_lookup(imm) >= 0)
      return false;
   static const uint32_t bases[] = { 24U, 16U, 8U };
   for (unsigned i = 0U; i < ARRAY_SIZE(bases); ++i) {
      if (imm > bases[i]) {
         int a = pco_volcanic_sc_lookup(bases[i]);
         int b = pco_volcanic_sc_lookup(imm - bases[i]);
         if (a >= 0 && b >= 0) {
            if (sc_a_out) *sc_a_out = a;
            if (sc_b_out) *sc_b_out = b;
            return true;
         }
      }
   }
   return false;
}

static bool vshift_can_elide_imm_movi32(const pco_instr *instr,
                                       uint16_t dst_temp,
                                       uint32_t imm,
                                       enum pco_volcanic_cc cc)
{
   if (!instr->parent_block || !vshift_split_sc(imm, NULL, NULL))
      return false;
   if (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;
   const pco_instr *prev = pco_prev_instr((pco_instr *)instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   unsigned steps = 0U;
   for (const pco_instr *cur = pco_next_instr((pco_instr *)instr);
        cur && cur->parent_block == instr->parent_block && steps < 4U;
        cur = pco_next_instr((pco_instr *)cur), ++steps) {
      if (pco_op_info[cur->op].type == PCO_OP_TYPE_PSEUDO)
         continue;
      if (cur->op == PCO_OP_BR_SKIP_NEXT ||
          pco_op_info[cur->op].has_target_cf_node ||
          (pco_instr_has_end(cur) && pco_instr_get_end(cur)))
         return false;
      bool rd = false, wr = false;
      pco_foreach_instr_src (ps, cur) {
         if (vref_touches_temp(*ps, dst_temp, 1U))
            rd = true;
      }
      pco_foreach_instr_dest (pd, cur) {
         if (vref_touches_temp(*pd, dst_temp, 1U))
            wr = true;
      }
      if (!rd && !wr)
         continue;
      if (!rd)
         return false;
      if (cur->op != PCO_OP_SHIFT ||
          (pco_instr_has_rpt(cur) && pco_instr_get_rpt(cur) != 1U))
         return false;
      enum pco_shiftop sop = pco_instr_get_shiftop(cur);
      if (sop != PCO_SHIFTOP_SHR &&
          sop != PCO_SHIFTOP_ASR_TWB && sop != PCO_SHIFTOP_ASR_PWB &&
          sop != PCO_SHIFTOP_ASR_MTB && sop != PCO_SHIFTOP_ASR_FTB)
         return false;
      enum pco_volcanic_cc ncc =
         pco_instr_has_exec_cnd(cur)
            ? vmap_exec_cnd(pco_instr_get_exec_cnd(cur))
            : PCO_VOLCANIC_CC_EXEC_MASK;
      if (ncc != PCO_VOLCANIC_CC_ALWAYS && ncc != PCO_VOLCANIC_CC_EXEC_MASK)
         return false;
      if (cc == PCO_VOLCANIC_CC_EXEC_MASK && ncc == PCO_VOLCANIC_CC_ALWAYS)
         return false;
      if (vref_touches_temp(cur->src[0], dst_temp, 1U) ||
          !pco_ref_is_reg(cur->src[1]) ||
          pco_ref_get_reg_class(cur->src[1]) != PCO_REG_CLASS_TEMP ||
          pco_ref_get_chans(cur->src[1]) != 1U ||
          cur->src[1].val != dst_temp ||
          pco_ref_has_mods_set(cur->src[1]))
         return false;
      bool overwritten =
         (ncc == PCO_VOLCANIC_CC_ALWAYS || ncc == cc) &&
         vref_touches_temp(cur->dest[0], dst_temp, vinstr_dest_chans(cur, 0U));
      return overwritten || vreg_dead_after_instr(cur, dst_temp);
   }
   return false;
}

static bool vshift_can_elide_sh_mbyp(const pco_instr *instr,
                                     uint16_t dst_temp,
                                     enum pco_volcanic_cc cc,
                                     const pco_instr **next_out)
{
   if (!instr->parent_block)
      return false;
   const pco_instr *prev = pco_prev_instr((pco_instr *)instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   const pco_instr *next = pco_next_instr((pco_instr *)instr);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_SHIFT ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U))
      return false;

   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != PCO_VOLCANIC_CC_ALWAYS && ncc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;

   if (!pco_ref_is_reg(next->src[0]) ||
       pco_ref_get_reg_class(next->src[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->src[0]) != 1U ||
       next->src[0].val != dst_temp ||
       pco_ref_has_mods_set(next->src[0]))
      return false;
   if (vref_touches_temp(next->src[1], dst_temp, 1U) ||
       (next->num_srcs > 2U && vref_touches_temp(next->src[2], dst_temp, 1U)))
      return false;

   bool overwritten =
      (ncc == PCO_VOLCANIC_CC_ALWAYS || ncc == cc) &&
      (!pco_instr_has_rpt(next) || pco_instr_get_rpt(next) == 1U) &&
      vref_touches_temp(next->dest[0], dst_temp, vinstr_dest_chans(next, 0U));
   if (!overwritten && !vreg_dead_after_instr(next, dst_temp))
      return false;

   *next_out = next;
   return true;
}

/* Check whether `iadd32 r_tmp, shA, shB` immediately precedes a PCO_OP_SMP
 * using `r_tmp` exclusively as its indirect sampler base (src[3]), and `r_tmp`
 * is dead after that SMP, so the SMP can reuse an already-loaded vc->smp_slot.
 */
static bool vsmp_can_elide_sh_add(const pco_instr *instr,
                                  uint16_t dst_temp,
                                  enum pco_volcanic_cc cc,
                                  const pco_instr **next_out)
{
   if (!instr->parent_block ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
      return false;

   const pco_instr *prev = pco_prev_instr((pco_instr *)instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   const pco_instr *next = pco_next_instr((pco_instr *)instr);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_SMP)
      return false;

   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if ((ncc != PCO_VOLCANIC_CC_ALWAYS && ncc != PCO_VOLCANIC_CC_EXEC_MASK) ||
       (ncc != cc && cc != PCO_VOLCANIC_CC_ALWAYS))
      return false;

   if (next->num_srcs < 5U || !pco_ref_is_reg(next->src[3]) ||
       pco_ref_get_reg_class(next->src[3]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->src[3]) != 1U ||
       next->src[3].val != dst_temp)
      return false;

   /* Require coord to already be in TEMP or VTXIN so SMP never emits staging
    * that could evict vc->elided_smp_base_slot before it is consumed.
    */
   if (!pco_ref_is_reg(next->src[2]) ||
       (pco_ref_get_reg_class(next->src[2]) != PCO_REG_CLASS_TEMP &&
        pco_ref_get_reg_class(next->src[2]) != PCO_REG_CLASS_VTXIN))
      return false;

   /* Do not risk a SLOT collision with a scalar SLOT lod operand. */
   if (!pco_ref_is_null(next->src[4]) && !pco_ref_is_imm(next->src[4]) &&
       (!pco_ref_is_reg(next->src[4]) ||
        pco_ref_get_reg_class(next->src[4]) != PCO_REG_CLASS_SHARED))
      return false;

   for (unsigned s = 0; s < next->num_srcs; ++s) {
      if (s == 3U)
         continue;
      unsigned sc = vinstr_src_chans(next, s);
      if (vref_touches_temp(next->src[s], dst_temp, sc))
         return false;
   }

   bool overwritten =
      (ncc == PCO_VOLCANIC_CC_ALWAYS || ncc == cc) &&
      (!pco_instr_has_rpt(next) || pco_instr_get_rpt(next) == 1U) &&
      vref_touches_temp(next->dest[0], dst_temp, vinstr_dest_chans(next, 0U));
   if (!overwritten && !vreg_dead_after_instr(next, dst_temp))
      return false;

   *next_out = next;
   return true;
}

static bool vmap_atom_op(enum pco_atom_op op, enum pco_volcanic_dma_atomop *out)
{
   switch (op) {
   case PCO_ATOM_OP_ADD:     *out = PCO_VOLCANIC_ATOM_ADD; return true;
   case PCO_ATOM_OP_SUB:     *out = PCO_VOLCANIC_ATOM_SUB; return true;
   case PCO_ATOM_OP_XCHG:    *out = PCO_VOLCANIC_ATOM_XCHG; return true;
   case PCO_ATOM_OP_CMPXCHG: *out = PCO_VOLCANIC_ATOM_CMPXCHG; return true;
   case PCO_ATOM_OP_UMIN:    *out = PCO_VOLCANIC_ATOM_UMIN; return true;
   case PCO_ATOM_OP_IMIN:    *out = PCO_VOLCANIC_ATOM_IMIN; return true;
   case PCO_ATOM_OP_UMAX:    *out = PCO_VOLCANIC_ATOM_UMAX; return true;
   case PCO_ATOM_OP_IMAX:    *out = PCO_VOLCANIC_ATOM_IMAX; return true;
   case PCO_ATOM_OP_AND:     *out = PCO_VOLCANIC_ATOM_AND; return true;
   case PCO_ATOM_OP_OR:      *out = PCO_VOLCANIC_ATOM_OR; return true;
   case PCO_ATOM_OP_XOR:     *out = PCO_VOLCANIC_ATOM_XOR; return true;
   default:                  return false;
   }
}

static bool vmap_ap_atom_op(enum pco_atom_op op, enum pco_volcanic_ap_op *out)
{
   switch (op) {
   case PCO_ATOM_OP_ADD:     *out = PCO_VOLCANIC_AP_ADD; return true;
   case PCO_ATOM_OP_SUB:     *out = PCO_VOLCANIC_AP_SUB; return true;
   case PCO_ATOM_OP_XCHG:    *out = PCO_VOLCANIC_AP_XCHG; return true;
   case PCO_ATOM_OP_CMPXCHG: *out = PCO_VOLCANIC_AP_CMPXCHG; return true;
   case PCO_ATOM_OP_UMIN:    *out = PCO_VOLCANIC_AP_UMIN; return true;
   case PCO_ATOM_OP_IMIN:    *out = PCO_VOLCANIC_AP_IMIN; return true;
   case PCO_ATOM_OP_UMAX:    *out = PCO_VOLCANIC_AP_UMAX; return true;
   case PCO_ATOM_OP_IMAX:    *out = PCO_VOLCANIC_AP_IMAX; return true;
   case PCO_ATOM_OP_AND:     *out = PCO_VOLCANIC_AP_AND; return true;
   case PCO_ATOM_OP_OR:      *out = PCO_VOLCANIC_AP_OR; return true;
   case PCO_ATOM_OP_XOR:     *out = PCO_VOLCANIC_AP_XOR; return true;
   default:                  return false;
   }
}

static bool vemit_ap_atomic(struct vemit_ctx *vc,
                            enum pco_volcanic_cc cc,
                            const pco_instr *instr)
{
   const struct pvr_device_info *dev_info = vc->shader->ctx->dev_info;
   const uint32_t cdm_csf =
      dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
               : 5U;
   /* ISA_AP (0x28/0x68) is CXTP (CSF4) only; invalid on DXT (CSF5+). */
   if (cdm_csf != 4U)
      return false;

   enum pco_volcanic_ap_op aop;
   if (!vmap_ap_atom_op(pco_instr_get_atom_op(instr), &aop))
      return false;

   uint32_t lm_off = pco_ref_get_imm(instr->src[0]);
   if (lm_off > 1023U)
      return false;

   struct pco_volcanic_reg dst = pco_vreg_none();
   if (!pco_instr_get_s(instr)) {
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      if (dst.bank != PCO_VOLCANIC_BANK_TEMP && dst.bank != PCO_VOLCANIC_BANK_VI)
         return false;
   }

   struct pco_volcanic_reg lm_index = pco_vreg_none();
   if (!pco_ref_is_null(instr->src[1])) {
      if (!vemit_buffer_temp(vc, cc, instr->src[1], &lm_index))
         return false;
   }

   struct pco_volcanic_reg param = pco_vreg_none();
   if (aop == PCO_VOLCANIC_AP_CMPXCHG) {
      if (!vmap_ref(vc, instr->src[2], &param))
         return false;
      /* Hardware reads [swap, compare] from consecutive param, param+1 pair. */
      if (param.bank == PCO_VOLCANIC_BANK_TEMP) {
         if (param.index >= 255U)
            return false;
      } else if (param.bank == PCO_VOLCANIC_BANK_VI) {
         if (param.index >= 127U)
            return false;
      } else {
         return false;
      }
   } else if (!vemit_buffer_temp(vc, cc, instr->src[2], &param)) {
      return false;
   }

   uint8_t ap_d_sub = 0U;
   uint8_t ap_fset = 1U;
   uint8_t ap_wf_idx = 0U;

   /* Rename an active W0 ALU chain to W1 so ISA_AP(D0/fset=1) folds the wait
    * inline; ping-pong non-renameable W0/D0 producers to D1/fset=2 (fw=1).
    * When W1/D1 is active, skip the drain so vemit_ap folds fw=2 inline.
    */
   if (vc->wf_batch_limit && vc->active_wf == 1U && !vc->uvsw_d0_pending)
      vemit_try_rename_w0_to_w1(vc);

   if (vc->wf_batch_limit && vc->active_wf == 1U && !vc->uvsw_d0_pending) {
      ap_d_sub = 1U;
      ap_fset = 2U;
      ap_wf_idx = 1U;
   } else if (vc->wf_batch_limit && vc->active_wf == 2U && !vc->uvsw_d0_pending) {
      /* vemit_ap consumes active_wf=2 and encodes fw=2 on ISA_AP(D0/fset=1). */
   } else if (vc->active_wf) {
      if (vc->wf_batch_limit) {
         if (!vemit_wf_nop(vc, vc->active_wf))
            return false;
      } else if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){ .op = PCO_VOLCANIC_CTRL_NOP })) {
         return false;
      }
   }

   struct pco_volcanic_ap ap = {
      .cc = cc,
      .sf_type = 1U, /* D0/D1 */
      .sf_sub = ap_d_sub,
      .fence_set = ap_fset,
      .fence_wait = 0U,
      .lm_off = (uint16_t)lm_off,
      .op = (uint8_t)aop,
      .barrier_mode = 0U,
      .reinit = false,
      .dst = dst,
      .lm_index = lm_index,
      .param = param,
   };
   if (!vemit_ap(vc, ap))
      return false;

   vc->active_wf |= ap_fset;
   if (dst.bank == PCO_VOLCANIC_BANK_NONE)
      vc->active_wf_is_store = true;
   if (vc->wf_batch_limit) {
      vc->wf[ap_wf_idx].count = 1U;
      vc->wf[ap_wf_idx].dedicated = true;
      if (dst.bank == PCO_VOLCANIC_BANK_NONE)
         vc->wf_stores |= ap_fset;
      else
         vwf_mark(vc->wf[ap_wf_idx].writes, (struct vwf_range){ dst, 1U });
      if (lm_index.bank != PCO_VOLCANIC_BANK_NONE)
         vwf_mark(vc->wf[ap_wf_idx].reads, (struct vwf_range){ lm_index, 1U });
      if (param.bank != PCO_VOLCANIC_BANK_NONE)
         vwf_mark(vc->wf[ap_wf_idx].reads, (struct vwf_range){
            param, aop == PCO_VOLCANIC_AP_CMPXCHG ? 2U : 1U });
   }
   return true;
}

static uint16_t vmap_logiop_lut16(enum pco_logiop op)
{
   /* Volcanic BIT_LUT16 (0x38) with mask_en=1 replicates the 4-bit 2-input
    * truth table across all four nibbles.
    */
   switch (op) {
   case PCO_LOGIOP_AND:  return 0x8888U;
   case PCO_LOGIOP_XOR:  return 0x6666U;
   case PCO_LOGIOP_OR:   return 0xeeeeU;
   case PCO_LOGIOP_NAND: return 0x7777U;
   case PCO_LOGIOP_NOR:  return 0x1111U;
   case PCO_LOGIOP_XNOR: return 0x9999U;
   default:              return 0x0000U;
   }
}

static bool vemit_add_byte_to_temp(struct vemit_ctx *vc,
                                  enum pco_volcanic_cc cc,
                                  struct pco_volcanic_reg dst,
                                  unsigned value)
{
   /* Use full-width constants here. The one in SC guarantees progress. */
   while (value) {
      unsigned part = 0;
      unsigned sc = 0;
      for (unsigned i = 0; i < PCO_VOLCANIC_SC_COUNT; ++i) {
         uint32_t candidate = pco_volcanic_sc_table[i];
         if (candidate <= value && candidate > part) {
            part = candidate;
            sc = i;
         }
      }
      assert(part);
      if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                         dst, false, false, pco_vreg(PCO_VOLCANIC_BANK_SC, sc),
                         false, false))
         return false;
      value -= part;
   }
   return true;
}

static bool vemit_synth_u32_to_temp(struct vemit_ctx *vc,
                                    enum pco_volcanic_cc cc,
                                    struct pco_volcanic_reg dst,
                                    uint32_t imm)
{
   if (dst.bank != PCO_VOLCANIC_BANK_TEMP)
      return false;

   /* Promoted UBOs can crowd out the constant pool. Use the first free
    * scratch slot of this instruction and immediately copy to the allocated
    * TEMP. Never wrap onto a slot held by an earlier operand.
    */
   if (vc->shader->stage == MESA_SHADER_COMPUTE &&
       vc->shader->data.cs.ubo_sh_span_count && !vc->next_scratch_slot) {
      struct pco_volcanic_reg slot = vemit_alloc_slot(vc);
      return vemit_limm(vc, imm, slot) &&
             vemit_reg_copy(vc, cc, dst, slot, false, false, false);
   }

   if (!vemit_fmov_raw(vc, cc, dst, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                       false, false, false))
      return false;

   if (imm == 0U)
      return true;

   const int sc16 = pco_volcanic_sc_lookup(16U);
   if (sc16 < 0)
      return false;

   const struct pco_volcanic_reg reg_16 =
      pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc16);

   bool started = false;
   for (int b = 3; b >= 0; --b) {
      uint8_t bv = (uint8_t)((imm >> (b * 8)) & 0xffU);
      if (started) {
         if (!vemit_int_mul_or_mad(vc, cc, PCO_VOLCANIC_INT_FMT_U32,
                                   dst, dst, false, false,
                                   reg_16, false, false,
                                   false, pco_vreg_none(), false, false) ||
             !vemit_int_mul_or_mad(vc, cc, PCO_VOLCANIC_INT_FMT_U32,
                                   dst, dst, false, false,
                                   reg_16, false, false,
                                   false, pco_vreg_none(), false, false))
            return false;
      }
      if (bv != 0U) {
         if (!vemit_add_byte_to_temp(vc, cc, dst, bv))
            return false;
         started = true;
      }
   }
   return true;
}

/* Keep the same pool reserve for implicit operands when a MOVI32 is folded
 * into its only use. Large pools fall back to the regular integer synthesis.
 */
static bool vemit_movi32_const_ex(struct vemit_ctx *vc, uint32_t imm,
                                  bool allow_pool,
                                  struct pco_volcanic_reg *reg)
{
   const pco_common_data *common = &vc->shader->data.common;
   if (pco_volcanic_sc_lookup(imm) >= 0)
      return vemit_const_u32_ex(vc, imm, allow_pool, reg);

   if (vc->shader->stage != MESA_SHADER_COMPUTE)
      return vemit_const_u32_ex(vc, imm, allow_pool, reg);

   for (unsigned i = 0; i < common->const_pool_count; i++) {
      if (common->const_pool[i] == imm)
         return vemit_const_u32(vc, imm, reg);
   }

   if (common->shareds >= 512U - PCO_VOLCANIC_CONST_POOL_HEADROOM ||
       common->const_pool_count >=
          PCO_VOLCANIC_MAX_CONST_POOL - PCO_VOLCANIC_CONST_POOL_HEADROOM)
      return false;

   return vemit_const_u32(vc, imm, reg);
}

static bool vemit_movi32_const(struct vemit_ctx *vc, uint32_t imm,
                               struct pco_volcanic_reg *reg)
{
   return vemit_movi32_const_ex(vc, imm, true, reg);
}

static bool vmap_alu_ref_ex(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                            pco_ref ref, bool allow_pool,
                            struct pco_volcanic_reg *reg)
{
   if (!pco_ref_is_imm(ref))
      return vmap_ref(vc, ref, reg);

   uint32_t imm = pco_ref_get_imm(ref);
   return vemit_movi32_const_ex(vc, imm, allow_pool, reg) ||
          (vemit_alloc_scratch_temp(vc, reg) && vemit_synth_u32_to_temp(vc, cc, *reg, imm));
}

static bool vmap_alu_ref(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                         pco_ref ref, struct pco_volcanic_reg *reg)
{
   return vmap_alu_ref_ex(vc, cc, ref, true, reg);
}

static bool vmap_fop_alu_ref_avoid(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                                   pco_ref ref, bool allow_neg,
                                   struct pco_volcanic_reg avoid0,
                                   struct pco_volcanic_reg avoid1,
                                   struct pco_volcanic_reg *reg,
                                   enum pco_volcanic_fop_fmt *fmt,
                                   bool *neg, bool *abs, bool *flr)
{
   if (!pco_ref_is_imm(ref) || *fmt != PCO_VOLCANIC_FOP_FMT_F32 || *flr)
      return vmap_alu_ref(vc, cc, ref, reg);

   uint32_t val = pco_ref_get_imm(ref);
   if (*abs)
      val &= 0x7fffffffU;
   if (*neg)
      val ^= 0x80000000U;
   *abs = *neg = false;

   uint16_t sc_idx;
   if (pco_volcanic_sc_lookup_fop(val, allow_neg, vc->sc_f16,
                                  &sc_idx, fmt, neg)) {
      *reg = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_idx);
      return true;
   }
   if (allow_neg && vemit_find_slot_const_neg(vc, val, reg, neg))
      return true;
   if (vc->shader->stage != MESA_SHADER_COMPUTE && !vc->in_int_promo_flush &&
       pco_volcanic_sc_lookup(val) < 0) {
      for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
         if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
             (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
            continue;
         if (vc->int_sh[idx].valid && vc->int_sh[idx].is_imm &&
             (vc->int_sh[idx].cc == PCO_VOLCANIC_CC_ALWAYS ||
              vc->int_sh[idx].cc == cc)) {
            if (vc->int_sh[idx].imm == val) {
               vc->int_sh_lru = (uint8_t)idx;
               *reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
               return true;
            }
            if (allow_neg &&
                !((val & 0x7f800000U) == 0x7f800000U && (val & 0x007fffffU) != 0U) &&
                vc->int_sh[idx].imm == (val ^ 0x80000000U)) {
               vc->int_sh_lru = (uint8_t)idx;
               *reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
               *neg = true;
               return true;
            }
         }
      }
      if (!vshader_uses_const_pool(vc) || !vemit_const_pool_u32(vc, val, false, reg)) {
         for (unsigned pass = 0U; pass < 2U; ++pass) {
            for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
               if ((avoid0.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid0.index == idx) ||
                   (avoid1.bank == PCO_VOLCANIC_BANK_INTERNAL && avoid1.index == idx))
                  continue;
               if (pass == 0U) {
                  if (vc->int_promo[idx].valid || vc->int_sh[idx].valid)
                     continue;
               } else if (!vint_sh_dead_in_block(vc, idx)) {
                  continue;
               }
               struct pco_volcanic_reg ireg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
               if (vemit_sc_synth_u32_to_reg(vc, cc, ireg, val, pass == 0U ? 3U : 2U)) {
                  if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
                     vc->int_sh[idx].valid = true;
                     vc->int_sh[idx].is_imm = true;
                     vc->int_sh[idx].sh_idx = UINT16_MAX;
                     vc->int_sh[idx].imm = val;
                     vc->int_sh[idx].cc = cc;
                     vc->int_sh_lru = (uint8_t)idx;
                  } else {
                     vc->int_sh[idx].valid = false;
                  }
                  *reg = ireg;
                  return true;
               }
               pass = 2U;
               break;
            }
         }
      } else {
         return true;
      }
   }
   const bool saved = vc->limm_drain_wf1;
   vc->limm_drain_wf1 = vc->direct_limm && vc->shader->stage == MESA_SHADER_FRAGMENT &&
                        vc->wf_tail_enabled && vc->d0_waited_wf1 &&
                        vc->active_wf == 2U && !vc->wf_tail.fence;
   bool ok = vmap_alu_ref(vc, cc, pco_ref_imm32(val), reg);
   vc->limm_drain_wf1 = saved;
   return ok;
}

static bool vmap_fop_alu_ref(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                             pco_ref ref, bool allow_neg,
                             struct pco_volcanic_reg *reg,
                             enum pco_volcanic_fop_fmt *fmt,
                             bool *neg, bool *abs, bool *flr)
{
   return vmap_fop_alu_ref_avoid(vc, cc, ref, allow_neg,
                                 pco_vreg_none(), pco_vreg_none(),
                                 reg, fmt, neg, abs, flr);
}

static bool vfind_lsl_sc_mask(uint32_t imm, int *sc_base_out, int *sc_sh_out)
{
   static const uint32_t shifts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 24, 31 };
   for (unsigned i = 0U; i < ARRAY_SIZE(shifts); ++i) {
      uint32_t sh = shifts[i];
      if ((imm & ((1U << sh) - 1U)) != 0U)
         continue;
      int sc_s = pco_volcanic_sc_lookup(sh);
      if (sc_s < 0)
         continue;
      int sc_b = pco_volcanic_sc_lookup(imm >> sh);
      if (sc_b < 0) {
         for (unsigned sc_i = 0U; sc_i < PCO_VOLCANIC_SC_COUNT; ++sc_i) {
            if (sc_i == 115U)
               continue;
            if ((pco_volcanic_sc_table[sc_i] << sh) == imm) {
               sc_b = (int)sc_i;
               break;
            }
         }
      }
      if (sc_b >= 0) {
         if (sc_base_out) *sc_base_out = sc_b;
         if (sc_sh_out) *sc_sh_out = sc_s;
         return true;
      }
   }
   return false;
}

static bool vfind_low_mask_sc(uint32_t imm, int *sc_sh_out)
{
   if (imm == 0U || imm == UINT32_MAX || ((imm + 1U) & imm) != 0U)
      return false;
   unsigned w = (unsigned)__builtin_ctz(~imm);
   if (w == 0U || w >= 32U)
      return false;
   int sc_s = pco_volcanic_sc_lookup(w);
   if (sc_s < 0)
      return false;
   if (sc_sh_out)
      *sc_sh_out = sc_s;
   return true;
}

static bool vfind_lsr_sc_mask(uint32_t imm, int *sc_base_out, int *sc_sh_out)
{
   static const uint32_t shifts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 24, 31 };
   for (unsigned i = 0U; i < ARRAY_SIZE(shifts); ++i) {
      uint32_t sh = shifts[i];
      int sc_s = pco_volcanic_sc_lookup(sh);
      if (sc_s < 0)
         continue;
      for (unsigned sc_i = 0U; sc_i < PCO_VOLCANIC_SC_COUNT; ++sc_i) {
         if (sc_i == 115U)
            continue;
         if ((pco_volcanic_sc_table[sc_i] >> sh) == imm) {
            if (sc_base_out) *sc_base_out = (int)sc_i;
            if (sc_sh_out) *sc_sh_out = sc_s;
            return true;
         }
      }
   }
   return false;
}

static bool vemit_sc_synth_u32_to_reg(struct vemit_ctx *vc,
                                      enum pco_volcanic_cc cc,
                                      struct pco_volcanic_reg dst,
                                      uint32_t imm,
                                      unsigned max_dwords)
{
   const bool is_int = (dst.bank == PCO_VOLCANIC_BANK_INTERNAL && dst.index < 2U);
   if (vc->shader->stage == MESA_SHADER_COMPUTE ||
       (dst.bank != PCO_VOLCANIC_BANK_TEMP && !is_int) ||
       max_dwords < 2U)
      return false;

   /* Per-shader negative memoization so repeated unsynthesizable constants
    * do not re-scan the 128x128 SC pairs. Only cache misses when dst is low
    * (<64) or INTERNAL, since high TEMP indices can encode 1 dword longer.
    */
   const bool can_memo = (is_int || dst.index < 64U) && max_dwords <= 4U;
   const unsigned memo_slot = ((imm ^ (imm >> 16) ^ (imm >> 7)) * 2654435761U) &
                              (ARRAY_SIZE(vc->sc_synth_miss) - 1U);
   if (can_memo &&
       vc->sc_synth_miss[memo_slot].imm == imm &&
       vc->sc_synth_miss[memo_slot].is_int == is_int &&
       vc->sc_synth_miss[memo_slot].miss_max_dw >= max_dwords)
      return false;

   enum {
      SYN_NONE = 0,
      SYN_BIT,
      SYN_BIT_ROL,
      SYN_INT_ADD_U8,
      SYN_INT_ADD_U32,
      SYN_INT_SUB_S32,
      SYN_INT_MUL_U32,
      SYN_INT_MUL_U8_S0,
      SYN_INT_MUL_U8_S2,
      SYN_FOP_FMUL,
      SYN_FOP_FADD,
      SYN_FOP_FSUB,
   } best_kind = SYN_NONE;
   unsigned best_len = max_dwords + 1U;
   uint16_t best_a = 0U, best_b = 0U;
   uint8_t best_elem = 0U;
   uint16_t best_lut = 0U;
   bool best_neg = false;
   uint32_t pw[4];

   /* 1) Single-packet 2-input BIT: AND, OR, XOR, ANDNOT, NOR, NAND, XNOR. */
   static const uint16_t bit_luts[7] = {
      0x8888U, 0xeeeeU, 0x6666U, 0x2222U, 0x1111U, 0x7777U, 0x9999U,
   };
   for (unsigned a = 0U; a < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++a) {
      if (a == 115U)
         continue;
      const uint32_t va = pco_volcanic_sc_table[a];
      for (unsigned b = 0U; b < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++b) {
         if (b == 115U)
            continue;
         const uint32_t vb = pco_volcanic_sc_table[b];
         for (unsigned k = 0U; k < ARRAY_SIZE(bit_luts); ++k) {
            uint32_t res = 0U;
            switch (k) {
            case 0: res = va & vb; break;
            case 1: res = va | vb; break;
            case 2: res = va ^ vb; break;
            case 3: res = va & ~vb; break;
            case 4: res = ~(va | vb); break;
            case 5: res = ~(va & vb); break;
            default: res = ~(va ^ vb); break;
            }
            if (res != imm)
               continue;
            struct pco_volcanic_bit probe = {
               .cc = cc, .sf = PCO_VOLCANIC_SF_0,
               .mask_en = true, .tst_op0 = 2, .src_sel = 3,
               .lut = bit_luts[k],
               .dst0 = dst, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            };
            unsigned len = pco_volcanic_encode_bit(&probe, pw);
            if (len && len < best_len) {
               best_kind = SYN_BIT; best_len = len;
               best_a = (uint16_t)a; best_b = (uint16_t)b;
               best_lut = bit_luts[k];
            }
            if (best_len <= 2U)
               break;
         }
      }
   }

   /* 2) Single-packet BIT.ROL(SC[a], SC[b]) (TEMP destinations only). */
   for (unsigned b = 0U; !is_int && b < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++b) {
      if (b == 115U)
         continue;
      const uint32_t sh = pco_volcanic_sc_table[b];
      if (sh == 0U || sh >= 32U)
         continue;
      for (unsigned a = 0U; a < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++a) {
         if (a == 115U)
            continue;
         const uint32_t va = pco_volcanic_sc_table[a];
         if (((va << sh) | (va >> (32U - sh))) != imm)
            continue;
         struct pco_volcanic_bit probe = {
            .cc = cc, .sf = PCO_VOLCANIC_SF_0,
            .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
            .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
            .lut = 0xaaaaU, .sh_c = 6U,
            .dst0 = dst, .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         };
         unsigned len = pco_volcanic_encode_bit(&probe, pw);
         if (len && len < best_len) {
            best_kind = SYN_BIT_ROL; best_len = len;
            best_a = (uint16_t)a; best_b = (uint16_t)b;
         }
      }
   }

   /* 3) Single-packet INT: SC[a]+SC[b], SC[a]-SC[b], SC[a]*SC[b] (direct
    * (SC, SC) encoding hardware-verified EXACT on both DXT-48-1536 and
    * CXTP-48-1536, zero staging TEMP needed).
    */
   for (unsigned a = 0U; a < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++a) {
      if (a == 115U)
         continue;
      const uint32_t va = pco_volcanic_sc_table[a];
      for (unsigned b = 0U; b < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++b) {
         if (b == 115U)
            continue;
         const uint32_t vb = pco_volcanic_sc_table[b];
         if (va + vb == imm || va - vb == imm) {
            const bool is_sub = (va + vb != imm);
            struct pco_volcanic_int probe = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc, .sf = PCO_VOLCANIC_SF_0,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = dst, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src1_neg = is_sub,
            };
            unsigned len = pco_volcanic_encode_int(&probe, pw);
            if (len && len < best_len) {
               best_kind = is_sub ? SYN_INT_SUB_S32 : SYN_INT_ADD_U32;
               best_len = len; best_a = (uint16_t)a; best_b = (uint16_t)b;
            }
         } else if (va * vb == imm) {
            struct pco_volcanic_int probe = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc, .sf = PCO_VOLCANIC_SF_0,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
               .dst0 = dst, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            unsigned len = pco_volcanic_encode_int(&probe, pw);
            if (len && len < best_len) {
               best_kind = SYN_INT_MUL_U32;
               best_len = len; best_a = (uint16_t)a; best_b = (uint16_t)b;
            }
         }
      }
   }

   /* 4) Single-packet INT U8 byte-lane: SC[b] + SC[a].b{e}, SC[a].b{e} * SC[b],
    * and SC[a] * SC[b].b{e} (unlocks 0x250/0x220/0x2d0/0x2e0/0x3ff/0x7000/0x0e00).
    */
   for (unsigned a = 0U; a < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++a) {
      if (a == 115U)
         continue;
      const uint32_t va = pco_volcanic_sc_table[a];
      for (unsigned e = 0U; e < 4U && best_len > 2U; ++e) {
         const uint32_t ub = (va >> (e * 8U)) & 0xffU;
         for (unsigned b = 0U; b < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++b) {
            if (b == 115U)
               continue;
            const uint32_t vb = pco_volcanic_sc_table[b];
            if (vb + ub == imm) {
               struct pco_volcanic_int probe = {
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = cc, .sf = PCO_VOLCANIC_SF_0,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
                  .dst0 = dst, .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src0_elem = (uint8_t)e,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               };
               unsigned len = pco_volcanic_encode_int(&probe, pw);
               if (len && len < best_len) {
                  best_kind = SYN_INT_ADD_U8; best_len = len;
                  best_a = (uint16_t)a; best_b = (uint16_t)b;
                  best_elem = (uint8_t)e;
               }
            } else if (ub * vb == imm) {
               struct pco_volcanic_int p0 = {
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = cc, .sf = PCO_VOLCANIC_SF_0,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
                  .dst0 = dst, .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src0_elem = (uint8_t)e,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
               };
               unsigned len0 = pco_volcanic_encode_int(&p0, pw);
               if (len0 && len0 < best_len) {
                  best_kind = SYN_INT_MUL_U8_S0; best_len = len0;
                  best_a = (uint16_t)a; best_b = (uint16_t)b;
                  best_elem = (uint8_t)e;
               }
               if (best_len > 2U) {
                  struct pco_volcanic_int p2 = p0;
                  p2.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b);
                  p2.src0_fmt = PCO_VOLCANIC_INT_FMT_U32;
                  p2.src0_elem = 0U;
                  p2.src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a);
                  p2.src2_fmt = PCO_VOLCANIC_INT_FMT_U8;
                  p2.src2_elem = (uint8_t)e;
                  unsigned len2 = pco_volcanic_encode_int(&p2, pw);
                  if (len2 && len2 < best_len) {
                     best_kind = SYN_INT_MUL_U8_S2; best_len = len2;
                     best_a = (uint16_t)b; best_b = (uint16_t)a;
                     best_elem = (uint8_t)e;
                  }
               }
            }
         }
      }
   }

   /* 5) Single-packet FOP FMUL/FADD/FSUB for normal IEEE-754 F32 bit patterns. */
   const unsigned imm_exp = (imm >> 23) & 0xffU;
   if (best_len > 2U && imm_exp >= 1U && imm_exp <= 254U) {
      for (unsigned a = 0U; a < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++a) {
         if (a == 115U)
            continue;
         const uint32_t va = pco_volcanic_sc_table[a];
         const unsigned ea = (va >> 23) & 0xffU;
         if (ea == 0U || ea == 0xffU)
            continue;
         float fa;
         memcpy(&fa, &va, sizeof(fa));
         for (unsigned b = 0U; b < PCO_VOLCANIC_SC_COUNT && best_len > 2U; ++b) {
            if (b == 115U)
               continue;
            const uint32_t vb = pco_volcanic_sc_table[b];
            const unsigned eb = (vb >> 23) & 0xffU;
            if (eb == 0U || eb == 0xffU)
               continue;
            float fb;
            memcpy(&fb, &vb, sizeof(fb));
            float fm = fa * fb, fnm = -fm, fadd = fa + fb, fsub = fa - fb;
            uint32_t um, unm, uadd, usub;
            memcpy(&um, &fm, 4); memcpy(&unm, &fnm, 4);
            memcpy(&uadd, &fadd, 4); memcpy(&usub, &fsub, 4);
            struct pco_volcanic_fop probe = {
               .cc = cc, .sf = PCO_VOLCANIC_SF_0,
               .dst0 = dst, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)a),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
               .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            };
            if (um == imm || unm == imm) {
               probe.op = PCO_VOLCANIC_FOP_FMUL;
               probe.src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b);
               probe.src0_neg = (unm == imm && um != imm);
               unsigned len = pco_volcanic_encode_fop(&probe, pw);
               if (len && len < best_len) {
                  best_kind = SYN_FOP_FMUL; best_len = len;
                  best_a = (uint16_t)a; best_b = (uint16_t)b;
                  best_neg = probe.src0_neg;
               }
            } else if (uadd == imm) {
               probe.op = PCO_VOLCANIC_FOP_FADD;
               probe.src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b);
               unsigned len = pco_volcanic_encode_fop(&probe, pw);
               if (len && len < best_len) {
                  best_kind = SYN_FOP_FADD; best_len = len;
                  best_a = (uint16_t)a; best_b = (uint16_t)b;
               }
            } else if (usub == imm) {
               probe.op = PCO_VOLCANIC_FOP_FADD;
               probe.src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)b);
               probe.src2_neg = true;
               unsigned len = pco_volcanic_encode_fop(&probe, pw);
               if (len && len < best_len) {
                  best_kind = SYN_FOP_FSUB; best_len = len;
                  best_a = (uint16_t)a; best_b = (uint16_t)b;
               }
            }
         }
      }
   }

   switch (best_kind) {
   case SYN_BIT:
      return vemit_bit(vc, (struct pco_volcanic_bit){
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true, .tst_op0 = 2, .src_sel = 3,
         .lut = best_lut,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      });
   case SYN_BIT_ROL:
      return vemit_bit(vc, (struct pco_volcanic_bit){
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
         .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
         .lut = 0xaaaaU, .sh_c = 6U,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      });
   case SYN_INT_ADD_U8:
      return vemit_int(vc, (struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src0_elem = best_elem,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      });
   case SYN_INT_ADD_U32:
   case SYN_INT_SUB_S32: {
      const bool is_sub = (best_kind == SYN_INT_SUB_S32);
      return vemit_int(vc, (struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
         .dst_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
         .dest_mask = true,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = is_sub ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src1_neg = is_sub,
      });
   }
   case SYN_INT_MUL_U32:
      return vemit_int(vc, (struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      });
   case SYN_INT_MUL_U8_S0:
      return vemit_int(vc, (struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src0_elem = best_elem,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      });
   case SYN_INT_MUL_U8_S2:
      return vemit_int(vc, (struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32, .dest_mask = true,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_elem = best_elem,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      });
   case SYN_FOP_FMUL:
      return vemit_fop(vc, (struct pco_volcanic_fop){
         .op = PCO_VOLCANIC_FOP_FMUL, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_neg = best_neg,
      });
   case SYN_FOP_FADD:
   case SYN_FOP_FSUB:
      return vemit_fop(vc, (struct pco_volcanic_fop){
         .op = PCO_VOLCANIC_FOP_FADD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = dst, .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_a),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, best_b),
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_neg = (best_kind == SYN_FOP_FSUB),
      });
   default:
      if (can_memo) {
         vc->sc_synth_miss[memo_slot].imm = imm;
         vc->sc_synth_miss[memo_slot].is_int = is_int;
         vc->sc_synth_miss[memo_slot].miss_max_dw = (uint8_t)max_dwords;
      }
      return false;
   }
}

static bool vemit_sc_synth_u32_to_temp(struct vemit_ctx *vc,
                                       enum pco_volcanic_cc cc,
                                       struct pco_volcanic_reg dst,
                                       uint32_t imm,
                                       unsigned max_dwords)
{
   if (dst.bank != PCO_VOLCANIC_BANK_TEMP)
      return false;
   return vemit_sc_synth_u32_to_reg(vc, cc, dst, imm, max_dwords);
}

static bool vemit_bit_lut2(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           uint16_t lut16,
                           struct pco_volcanic_reg dst,
                           struct pco_volcanic_reg s0,
                           struct pco_volcanic_reg s1)
{
   if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1))
      return false;
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP && s0.bank == PCO_VOLCANIC_BANK_SH) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, cc, s0, s1, pco_vreg_none(), &tmp))
         return false;
      s0 = tmp;
   }
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .tst_op0 = 2, /* W0[12]=1: select src1 for LUT in1 */
      .src_sel = 3,
      .lut = lut16,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = s0,
      .src1 = s1,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

static bool vemit_bit_lsr_u32(struct vemit_ctx *vc,
                              enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg dst,
                              struct pco_volcanic_reg val,
                              struct pco_volcanic_reg amt)
{
   if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &val) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &amt))
      return false;
   if (amt.bank != PCO_VOLCANIC_BANK_TEMP && amt.bank != PCO_VOLCANIC_BANK_SC) {
      struct pco_volcanic_reg amt_tmp;
      if (!vemit_alloc_scratch_temp(vc, &amt_tmp) ||
          !vemit_reg_copy(vc, cc, amt_tmp, amt, false, false, false))
         return false;
      amt = amt_tmp;
   }
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .sft1_mode = 0,
      .mask_mode = 4,
      .mask_en = true,
      .tst_op0 = 0,
      .src_sel = 3,
      .sft2_mode = 0,
      .lut = 0x0000aaaaU,
      .sh_c = 2, /* LSR */
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = amt,
      .src1 = val,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

static bool vemit_bit_lsl_u32(struct vemit_ctx *vc,
                              enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg dst,
                              struct pco_volcanic_reg val,
                              struct pco_volcanic_reg amt)
{
   if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &val) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &amt))
      return false;
   if (amt.bank == PCO_VOLCANIC_BANK_SH ||
       amt.bank == PCO_VOLCANIC_BANK_INTERNAL) {
      struct pco_volcanic_reg amt_tmp;
      if (!vemit_alloc_scratch_temp(vc, &amt_tmp) ||
          !vemit_reg_copy(vc, cc, amt_tmp, amt, false, false, false))
         return false;
      amt = amt_tmp;
   }
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = false,
      .tst_op0 = 2,
      .src_sel = 2, /* LSL */
      .sft2_mode = 0,
      .lut = 0x0000ccccU,
      .sh_c = 0,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = amt,
      .src1 = val,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

static bool vemit_bit_asr_s32(struct vemit_ctx *vc,
                              enum pco_volcanic_cc cc,
                              struct pco_volcanic_reg dst,
                              struct pco_volcanic_reg val,
                              struct pco_volcanic_reg amt)
{
   if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &val) ||
       !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &amt))
      return false;
   if (amt.bank != PCO_VOLCANIC_BANK_TEMP && amt.bank != PCO_VOLCANIC_BANK_SC) {
      struct pco_volcanic_reg amt_tmp;
      if (!vemit_alloc_scratch_temp(vc, &amt_tmp) ||
          !vemit_reg_copy(vc, cc, amt_tmp, amt, false, false, false))
         return false;
      amt = amt_tmp;
   }
   struct pco_volcanic_bit b = {
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .sft1_mode = 0,
      .mask_mode = 4,
      .mask_en = true,
      .tst_op0 = 0,
      .src_sel = 3,
      .sft2_mode = 0,
      .lut = 0x0000aaaaU,
      .sh_c = 3, /* ASR */
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = amt,
      .src1 = val,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return vemit_bit(vc, b);
}

/* Lower PCO_PCK_FMT_COV: converts float alpha in [0, 1] into an N-bit
 * coverage mask (N = rasterization_samples, 1..8) using 2x2 pixel-dithered
 * alpha-to-coverage matching Mesa's nir_lower_alpha_to_coverage formula.
 */
static bool vemit_pck_cov(struct vemit_ctx *vc,
                          enum pco_volcanic_cc cc,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg src)
{
   unsigned samples = vc->shader->stage == MESA_SHADER_FRAGMENT
                         ? MAX2(vc->shader->data.fs.rasterization_samples, 1U)
                         : 1U;
   uint32_t full_mask = (samples >= 32U) ? UINT32_MAX : ((1U << samples) - 1U);

   if (src.bank == PCO_VOLCANIC_BANK_SC && src.index == 1U) {
      struct pco_volcanic_reg c_mask;
      return vemit_const_u32(vc, full_mask, &c_mask) &&
             vemit_reg_copy(vc, cc, dst, c_mask, false, false, false);
   }
   if (src.bank == PCO_VOLCANIC_BANK_SC && src.index == 0U)
      return vemit_reg_copy(vc, cc, dst, pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                            false, false, false);

   if (src.bank == PCO_VOLCANIC_BANK_POUT &&
       !vemit_stage_pout_read(vc, &src))
      return false;

   uint32_t dummy;
   if (!vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), src, &dummy)) {
      struct pco_volcanic_reg tmp;
      if (!vemit_alloc_scratch_temp(vc, &tmp) ||
          !vemit_reg_copy(vc, cc, tmp, src, false, false, false))
         return false;
      src = tmp;
   }

   struct pco_volcanic_reg r_m, r_mask, r_tmp;
   if (!vemit_alloc_scratch_temp(vc, &r_m))
      return false;
   if (dst.bank == PCO_VOLCANIC_BANK_TEMP) {
      r_mask = dst;
   } else if (!vemit_alloc_scratch_temp(vc, &r_mask)) {
      return false;
   }
   if (!vemit_alloc_scratch_temp(vc, &r_tmp))
      return false;

   /* sat(alpha) -> round_even(sat(alpha) * 16.0) in 0..16. */
   if (!vemit_fop(vc, (struct pco_volcanic_fop){
          .op = PCO_VOLCANIC_FOP_FMOV,
          .cc = cc,
          .sf = PCO_VOLCANIC_SF_NONE,
          .sat = true,
          .dst0 = r_m,
          .dst1 = pco_vreg_none(),
          .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
          .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
          .src2 = src,
          .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
       }))
      return false;

   if (!vemit_fop(vc, (struct pco_volcanic_fop){
          .op = PCO_VOLCANIC_FOP_FMUL,
          .cc = cc,
          .sf = PCO_VOLCANIC_SF_NONE,
          .dst0 = r_mask,
          .dst1 = pco_vreg_none(),
          .src0 = r_m,
          .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 71), /* 16.0f */
          .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
          .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
          .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
       }))
      return false;

   if (!vemit_mov_convert(vc, cc, r_m, r_mask, 49U /* U32 RNE */, 1U))
      return false;

   /* part_a = ((0xf7540 >> (m & ~3)) & 0xf) * 0x1111 */
   struct pco_volcanic_reg c_not3, c_f7540, c_1111, c_0404, c_0080, c_dup, c_full;
   if (!vemit_const_u32(vc, ~3U, &c_not3) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_m, c_not3) ||
       !vemit_const_u32(vc, 0xf7540U, &c_f7540) ||
       !vemit_bit_lsr_u32(vc, cc, r_tmp, c_f7540, r_tmp) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_tmp,
                       pco_vreg(PCO_VOLCANIC_BANK_SC, 111U)) /* 0xf */ ||
       !vemit_const_u32(vc, 0x1111U, &c_1111) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_mask,
                                 r_tmp, false, false, c_1111, false, false, -1,
                                 false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                 false, false))
      return false;

   /* part_b = (m & 2) * 0x0404; part_c = (m & 1) * 0x0080 */
   if (!vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_m,
                       pco_vreg(PCO_VOLCANIC_BANK_SC, 45U)) /* 2 */ ||
       !vemit_const_u32(vc, 0x0404U, &c_0404) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_tmp,
                                 r_tmp, false, false, c_0404, false, false, -1,
                                 false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                 false, false) ||
       !vemit_bit_lut2(vc, cc, 0xeeeeU, r_mask, r_mask, r_tmp))
      return false;

   if (!vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_m,
                       pco_vreg(PCO_VOLCANIC_BANK_SC, 33U)) /* 1 */ ||
       !vemit_const_u32(vc, 0x0080U, &c_0080) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_tmp,
                                 r_tmp, false, false, c_0080, false, false, -1,
                                 false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                 false, false) ||
       !vemit_bit_lut2(vc, cc, 0xeeeeU, r_mask, r_mask, r_tmp))
      return false;

   /* Rotate 16-bit mask right by rot = (u32(pix_x) & 1) + (u32(pix_y) & 1) in 0..2. */
   struct pco_volcanic_reg sr_x = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_PIX_X);
   struct pco_volcanic_reg sr_y = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_PIX_Y);
   struct pco_volcanic_reg sc_1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33U);
   if (!vemit_reg_copy(vc, cc, r_m, sr_x, false, false, false) ||
       !vemit_mov_convert(vc, cc, r_m, r_m, 50U /* U32 RTZ */, 1U) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_m, r_m, sc_1) ||
       !vemit_reg_copy(vc, cc, r_tmp, sr_y, false, false, false) ||
       !vemit_mov_convert(vc, cc, r_tmp, r_tmp, 50U /* U32 RTZ */, 1U) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_tmp, sc_1) ||
       !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_m, r_m, false, false,
                      r_tmp, false, false) ||
       !vemit_const_u32(vc, 0x00010001U, &c_dup) ||
       !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_mask,
                                 r_mask, false, false, c_dup, false, false, -1,
                                 false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                 false, false) ||
       !vemit_bit_lsr_u32(vc, cc, r_mask, r_mask, r_m) ||
       !vemit_const_u32(vc, full_mask, &c_full) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_mask, r_mask, c_full))
      return false;

   if (r_mask.bank != dst.bank || r_mask.index != dst.index)
      return vemit_reg_copy(vc, cc, dst, r_mask, false, false, false);

   return true;
}

/* Lower PCO_OP_ALPHATST (src[1]=data, src[2]=comparator, src[3]=VkCompareOp)
 * into p0 = (comparator <compare_op> data) for shadow sampler depth compare.
 */
static bool vemit_alphatst(struct vemit_ctx *vc,
                           enum pco_volcanic_cc cc,
                           const pco_instr *instr)
{
   if (instr->dest[0].type != PCO_REF_TYPE_PRED ||
       instr->dest[0].val != PCO_PRED_P0)
      return false;
   if (cc == PCO_VOLCANIC_CC_P0 || cc == PCO_VOLCANIC_CC_NOT_P0)
      return false;

   struct pco_volcanic_reg data, comp, cmp_op;
   if (!vmap_alu_ref(vc, cc, instr->src[1], &data) ||
       !vmap_alu_ref(vc, cc, instr->src[2], &comp) ||
       !vmap_alu_ref(vc, cc, instr->src[3], &cmp_op))
      return false;

   uint32_t const_op = 0U;
   if (vref_const_val(instr->src[3], &const_op)) {
      if (const_op == 0U /* NEVER */) {
         return vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                    PCO_TST_OP_MAIN_NOTEQUAL,
                                    pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                    false, false,
                                    pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                    false, false);
      }
      if (const_op == 7U /* ALWAYS */) {
         return vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                    PCO_TST_OP_MAIN_EQUAL,
                                    pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                    false, false,
                                    pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                    false, false);
      }
      static const enum pco_tst_op_main vk_to_tst[8] = {
         [1] = PCO_TST_OP_MAIN_LESS,
         [2] = PCO_TST_OP_MAIN_EQUAL,
         [3] = PCO_TST_OP_MAIN_LEQUAL,
         [4] = PCO_TST_OP_MAIN_GREATER,
         [5] = PCO_TST_OP_MAIN_NOTEQUAL,
         [6] = PCO_TST_OP_MAIN_GEQUAL,
      };
      if (const_op <= 6U) {
         return vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                                    vk_to_tst[const_op],
                                    comp, false, false,
                                    data, false, false);
      }
      return false;
   }

   if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &comp) ||
       !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &data))
      return false;

   struct pco_volcanic_reg r_mask, r_tmp;
   if (!vemit_alloc_scratch_temp(vc, &r_mask) ||
       !vemit_alloc_scratch_temp(vc, &r_tmp))
      return false;

   const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U);
   const struct pco_volcanic_reg sc1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33U); /* 1 */
   const struct pco_volcanic_reg sc2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 45U); /* 2 */
   const struct pco_volcanic_reg sc4 = pco_vreg(PCO_VOLCANIC_BANK_SC, 61U); /* 4 */
   const struct pco_volcanic_reg sc5 = pco_vreg(PCO_VOLCANIC_BANK_SC, 80U); /* 5 */

   /* Build relation bitmask in r_mask: bit0=LT, bit1=EQ, bit2=GT (0 on NaN). */
   if (!vemit_fmov_raw(vc, cc, r_mask, sc0, false, false, false) ||
       !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                            PCO_TST_OP_MAIN_LESS, comp, false, false,
                            data, false, false) ||
       !vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                      r_mask, r_mask, false, false, sc1, false, false) ||
       !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                            PCO_TST_OP_MAIN_EQUAL, comp, false, false,
                            data, false, false) ||
       !vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                      r_mask, r_mask, false, false, sc2, false, false) ||
       !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                            PCO_TST_OP_MAIN_GREATER, comp, false, false,
                            data, false, false) ||
       !vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                      r_mask, r_mask, false, false, sc4, false, false) ||
       !vemit_bit_lut2(vc, cc, 0x8888U, r_tmp, r_mask, cmp_op))
      return false;

   /* NaN (r_mask == 0) evaluates true iff compare_op is NEQ (5) or ALWAYS (7),
    * i.e. (compare_op & 5) == 5.
    */
   if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                            PCO_TST_OP_MAIN_EQUAL, r_mask, false, false,
                            sc0, false, false) ||
       !vemit_fmov_raw(vc, cc, r_mask, sc0, false, false, false) ||
       !vemit_bit_lut2(vc, PCO_VOLCANIC_CC_P0, 0x8888U, r_mask, sc5, cmp_op) ||
       !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                            PCO_TST_OP_MAIN_EQUAL, r_mask, false, false,
                            sc5, false, false) ||
       !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_NOT_P0, PCO_TST_TYPE_MAIN_U32,
                            PCO_TST_OP_MAIN_NOTEQUAL, r_tmp, false, false,
                            sc0, false, false))
      return false;

   return true;
}

/* Match address additions with a TEMP base and a pooled SH displacement. */
static bool vemit_tile_add_sources(struct vemit_ctx *vc, pco_instr *instr,
                                    struct pco_volcanic_reg *base,
                                    struct pco_volcanic_reg *offset)
{
   if (instr->op != PCO_OP_IADD32 || !pco_instr_has_default_exec(instr) ||
       pco_instr_get_end(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_rpt(instr) != 1 || !pco_ref_is_null(instr->src[2]) ||
       !pco_ref_is_temp(instr->dest[0]) ||
       pco_ref_has_mods_set(instr->src[0]) || pco_ref_has_mods_set(instr->src[1]))
      return false;

   unsigned base_src = !pco_ref_is_temp(instr->src[0]);
   pco_ref displacement = instr->src[base_src ^ 1];
   if (!pco_ref_is_temp(instr->src[base_src]) ||
       !vmap_ref(vc, instr->src[base_src], base))
      return false;
   if (pco_ref_is_imm(displacement)) {
      if (!vemit_movi32_const(vc, pco_ref_get_imm(displacement), offset))
         return false;
   } else if (!vmap_ref(vc, displacement, offset)) {
      return false;
   }
   return offset->bank == PCO_VOLCANIC_BANK_SH;
}

static bool vemit_pco_iadd32(struct vemit_ctx *vc, enum pco_volcanic_cc cc,
                              enum pco_volcanic_int_fmt fmt,
                              struct pco_volcanic_reg dst, pco_instr *instr)
{
   pco_ref a = instr->src[0], b = instr->src[1];
   struct pco_volcanic_reg s0, s1;
   if (vc->paired_tile_add == instr) {
      vc->paired_tile_add = NULL;
      pco_ref base = pco_ref_is_temp(a) ? a : b;
      return vmap_ref(vc, base, &s0) &&
             vemit_int_add(vc, cc, fmt, dst, s0, false, false,
                           pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 1), false, false);
   }

   if (vc->wf_tail_enabled && vc->active_wf == 1 && !vc->ld_batch_count &&
       (vc->shader->data.volcanic.stream_row_pairs ||
        vc->shader->data.volcanic.stream_packed_mma)) {
      pco_instr *next = pco_next_instr(instr);
      pco_instr *load = next ? pco_next_instr(next) : NULL;
      const pco_instr *prev = pco_prev_instr(instr);
      struct pco_volcanic_reg base1, offset1;
      if (load && load->parent_block == instr->parent_block &&
          load->op == PCO_OP_LD_BUFFER && pco_ref_get_imm(load->src[1]) == 8 &&
          pco_ref_is_reg(load->src[2]) &&
          pco_ref_get_reg_class(load->src[2]) == PCO_REG_CLASS_SHARED &&
          load->src[2].val == vc->shader->data.cs.shmem.start &&
          (!prev || prev->op != PCO_OP_BR_SKIP_NEXT) &&
          vemit_tile_add_sources(vc, instr, &s0, &s1) &&
          vemit_tile_add_sources(vc, next, &base1, &offset1) &&
          dst.index != base1.index && next->dest[0].val != s0.index &&
          next->dest[0].val != dst.index) {
         /* Stage both offsets before the independent TEMP adds. The adds
          * share one W1 signal, allowing the D0 batch to wait inline.
          */
         const struct pco_volcanic_reg i0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0);
         const struct pco_volcanic_reg i1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 1);
         if (!vemit_sh_to_int(vc, cc, i0, s1) ||
             !vemit_sh_to_int(vc, cc, i1, offset1) ||
             !vemit_int_add(vc, cc, fmt, dst, s0, false, false, i0, false, false))
            return false;
         vc->paired_tile_add = next;
         return true;
      }
   }

   const bool allow_pool = (dst.bank != PCO_VOLCANIC_BANK_TEMP);
   bool a_neg = a.neg, b_neg = b.neg;
   int neg_sc = -1;
   if (!b.abs && pco_ref_is_imm(b)) {
      const uint32_t imm = pco_ref_get_imm(b);
      if (imm != 0x80000000U && pco_volcanic_sc_lookup(imm) < 0) {
         neg_sc = pco_volcanic_sc_lookup(0U - imm);
         if (neg_sc >= 0)
            b_neg = !b_neg;
      }
   } else if (!a.abs && pco_ref_is_imm(a)) {
      const uint32_t imm = pco_ref_get_imm(a);
      if (imm != 0x80000000U && pco_volcanic_sc_lookup(imm) < 0) {
         neg_sc = pco_volcanic_sc_lookup(0U - imm);
         if (neg_sc >= 0) {
            pco_ref tmp = a; a = b; b = tmp;
            a_neg = a.neg;
            b_neg = !b.neg;
         }
      }
   }
   if (neg_sc < 0 && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       (fmt == PCO_VOLCANIC_INT_FMT_U32 || fmt == PCO_VOLCANIC_INT_FMT_S32)) {
      uint16_t u8_sc = 0U;
      uint8_t u8_el = 0U;
      pco_ref imm_ref = pco_ref_null(), var_ref = pco_ref_null();
      if (pco_ref_is_imm(b) && !b.neg && !b.abs &&
          !pco_ref_is_imm(a) && !a.neg && !a.abs) {
         imm_ref = b;
         var_ref = a;
      } else if (pco_ref_is_imm(a) && !a.neg && !a.abs &&
                 !pco_ref_is_imm(b) && !b.neg && !b.abs) {
         imm_ref = a;
         var_ref = b;
      }
      if (!pco_ref_is_null(imm_ref)) {
         const uint32_t imm = pco_ref_get_imm(imm_ref);
         const bool neg_s8 = (vc->shader->stage != MESA_SHADER_COMPUTE) &&
                             imm >= 0xffffff80U;
         if (pco_volcanic_sc_lookup(imm) < 0 &&
             pco_volcanic_sc_lookup_u8(neg_s8 ? (imm & 0xffU) : imm, &u8_sc, &u8_el) &&
             vmap_ref(vc, var_ref, &s1) &&
             s1.bank == PCO_VOLCANIC_BANK_TEMP) {
            return vemit_int_add_u8_sc(vc, cc, fmt, dst,
                                       pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc),
                                       neg_s8 ? PCO_VOLCANIC_INT_FMT_S8
                                              : PCO_VOLCANIC_INT_FMT_U8,
                                       u8_el, s1);
         }
         int sh_b = -1, sh_a = -1;
         bool is_lsr = false;
         if (vc->shader->stage != MESA_SHADER_COMPUTE &&
             pco_volcanic_sc_lookup(imm) < 0 &&
             vmap_ref(vc, var_ref, &s1) &&
             s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.index != dst.index &&
             (vfind_lsl_sc_mask(imm, &sh_b, &sh_a) ||
              ((is_lsr = true), vfind_lsr_sc_mask(imm, &sh_b, &sh_a)))) {
            struct pco_volcanic_bit sh = is_lsr
               ? (struct pco_volcanic_bit){
                    .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                    .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
                    .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
                    .lut = 0x0000aaaaU, .sh_c = 2U,
                    .dst0 = dst, .dst1 = pco_vreg_none(),
                    .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_a),
                    .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_b),
                    .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                    .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                 }
               : (struct pco_volcanic_bit){
                    .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                    .mask_en = false, .tst_op0 = 2,
                    .src_sel = 2, .sft2_mode = 0,
                    .lut = 0x0000ccccU, .sh_c = 0,
                    .dst0 = dst, .dst1 = pco_vreg_none(),
                    .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_a),
                    .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_b),
                    .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                    .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                 };
            if (!vemit_bit(vc, sh))
               return false;
            return vemit_int_add(vc, cc, fmt, dst, s1, false, false,
                                 dst, false, false);
         }
         struct pco_volcanic_reg cached_slot;
         if (vc->shader->stage != MESA_SHADER_COMPUTE &&
             pco_volcanic_sc_lookup(imm) < 0 &&
             vmap_ref(vc, var_ref, &s1) &&
             s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.index != dst.index &&
             !vemit_find_slot_const(vc, imm, &cached_slot) &&
             vemit_sc_synth_u32_to_temp(vc, cc, dst, imm, 4U)) {
            return vemit_int_add(vc, cc, fmt, dst, s1, false, false,
                                 dst, false, false);
         }
      }
   }

   if (!vmap_alu_ref_ex(vc, cc, a, allow_pool, &s0))
      return false;
   if (neg_sc < 0 &&
       vc->shader->stage != MESA_SHADER_COMPUTE && !allow_pool &&
       dst.bank == PCO_VOLCANIC_BANK_TEMP &&
       pco_ref_is_imm(b) && pco_volcanic_sc_lookup(pco_ref_get_imm(b)) < 0 &&
       s0.bank == PCO_VOLCANIC_BANK_SH && !vconst_pool_sh_val(vc, s0, NULL)) {
      struct pco_volcanic_reg tmp;
      if (!vemit_stage_sh_to_int(vc, cc, s0, pco_vreg_none(),
                                 pco_vreg_none(), &tmp))
         return false;
      s0 = tmp;
   }
   if (neg_sc >= 0) {
      s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)neg_sc);
   } else if (!vmap_alu_ref_ex(vc, cc, b, allow_pool, &s1)) {
      return false;
   }

   const pco_instr *prev = pco_prev_instr(instr);
   const bool after_skip =
      prev && prev->parent_block == instr->parent_block &&
      prev->op == PCO_OP_BR_SKIP_NEXT;
   const bool track_sh_sum =
      !after_skip &&
      (!pco_instr_has_rpt(instr) || pco_instr_get_rpt(instr) == 1U) &&
      dst.bank == PCO_VOLCANIC_BANK_TEMP &&
      dst.index < ARRAY_SIZE(vc->temp_sh_sum) &&
      s0.bank == PCO_VOLCANIC_BANK_SH && s1.bank == PCO_VOLCANIC_BANK_SH &&
      !a.neg && !a.abs && !b.neg && !b.abs &&
      (fmt == PCO_VOLCANIC_INT_FMT_U32 || fmt == PCO_VOLCANIC_INT_FMT_S32) &&
      (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK);

   if (track_sh_sum) {
      const uint16_t sh_lo = MIN2(s0.index, s1.index);
      const uint16_t sh_hi = MAX2(s0.index, s1.index);

      /* 1) Same destination TEMP already holds sh_lo + sh_hi: 0 packets. */
      if (vc->temp_sh_sum[dst.index].valid &&
          vc->temp_sh_sum[dst.index].sh0 == sh_lo &&
          vc->temp_sh_sum[dst.index].sh1 == sh_hi &&
          (vc->temp_sh_sum[dst.index].cc == PCO_VOLCANIC_CC_ALWAYS ||
           vc->temp_sh_sum[dst.index].cc == cc))
         return true;

      /* 2) Dead-after-next-SMP elision when any cached SMP SLOT already holds
       *    sh_lo + sh_hi: skip both the 3-pkt SH+SH add and the SLOT copy.
       */
      if (vc->wf_batch_limit) {
         const pco_instr *next_smp = NULL;
         int hit_slot = -1;
         for (unsigned s = 0U; s < ARRAY_SIZE(vc->smp_slots); ++s) {
            if (vc->smp_slots[s].valid &&
                vc->smp_slots[s].sh_sum.valid &&
                vc->smp_slots[s].sh_sum.sh0 == sh_lo &&
                vc->smp_slots[s].sh_sum.sh1 == sh_hi &&
                (vc->smp_slots[s].cc == PCO_VOLCANIC_CC_ALWAYS ||
                 vc->smp_slots[s].cc == cc)) {
               hit_slot = (int)s;
               break;
            }
         }
         if (hit_slot >= 0 &&
             vsmp_can_elide_sh_add(instr, dst.index, cc, &next_smp)) {
            vc->temp_sh_sum[dst.index].valid = false;
            vc->temp_u5[dst.index] = false;
            vemit_invalidate_temp_copy(vc, dst.index);
            vc->elided_smp_base_instr = next_smp;
            vc->elided_smp_base_slot = pco_vreg(PCO_VOLCANIC_BANK_SLOT, hit_slot);
            return true;
         }
      }

      /* 3) Another live TEMP already holds sh_lo + sh_hi: 1-pkt copy instead
       *    of 3-pkt SH+SH staging+add.
       */
      for (unsigned t = 0; t < ARRAY_SIZE(vc->temp_sh_sum); ++t) {
         if (t == dst.index || !vc->temp_sh_sum[t].valid)
            continue;
         if (vc->temp_sh_sum[t].sh0 == sh_lo &&
             vc->temp_sh_sum[t].sh1 == sh_hi &&
             (vc->temp_sh_sum[t].cc == PCO_VOLCANIC_CC_ALWAYS ||
              vc->temp_sh_sum[t].cc == cc)) {
            if (!vemit_bit_mov(vc, cc, dst, pco_vreg(PCO_VOLCANIC_BANK_TEMP, t)))
               return false;
            vc->temp_sh_sum[dst.index].valid = true;
            vc->temp_sh_sum[dst.index].sh0 = sh_lo;
            vc->temp_sh_sum[dst.index].sh1 = sh_hi;
            vc->temp_sh_sum[dst.index].cc = cc;
            return true;
         }
      }
   }

   if (!vemit_int_add(vc, cc, fmt, dst, s0, a_neg, a.abs, s1, b_neg, b.abs))
      return false;

   if (track_sh_sum) {
      vc->temp_sh_sum[dst.index].valid = true;
      vc->temp_sh_sum[dst.index].sh0 = MIN2(s0.index, s1.index);
      vc->temp_sh_sum[dst.index].sh1 = MAX2(s0.index, s1.index);
      vc->temp_sh_sum[dst.index].cc = cc;
   }
   return true;
}

/* Return true only for register-local ops that issue no memory accesses,
 * atomics, barriers, mutexes, control-flow changes, or external side effects.
 * Any op not listed here conservatively clears vc->mcu_drained.
 */
static bool vop_preserves_mcu_drained(const pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_KEEP_DMA_OFFSET:
   case PCO_OP_WDF:
   case PCO_OP_MOVI32:
   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP2:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_FRED:
   case PCO_OP_FSINC:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_FSIGN:
   case PCO_OP_ISIGN:
   case PCO_OP_UADD_SAT:
   case PCO_OP_WOP:
   case PCO_OP_PSEL:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_IMADD64:
   case PCO_OP_ADD64_32:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
   case PCO_OP_TSTZ:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_COPYSIGN:
   case PCO_OP_LOGICAL:
   case PCO_OP_SEXT_BYTE:
   case PCO_OP_ALIGN_DOWN:
   case PCO_OP_SHIFT:
   case PCO_OP_UBFE:
   case PCO_OP_IBFE:
   case PCO_OP_BFI:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_UDOT8:
      return true;
   case PCO_OP_NOP:
      return !(pco_instr_has_end(instr) && pco_instr_get_end(instr));
   default:
      return false;
   }
}

static uint32_t vemit_cdm_csf(const struct vemit_ctx *vc)
{
   const struct pvr_device_info *dev_info = vc->shader->ctx->dev_info;
   return dev_info ? PVR_GET_FEATURE_VALUE(dev_info,
                                           cdm_control_stream_format,
                                           5U)
                   : 5U;
}

static bool vnext_is_csf5_wgbarrier(const struct vemit_ctx *vc,
                                    pco_instr *instr)
{
   if (vc->shader->stage != MESA_SHADER_COMPUTE || vemit_cdm_csf(vc) < 5U)
      return false;

   pco_instr *next = pco_next_instr(instr);
   if (next && next->parent_block == instr->parent_block &&
       next->op == PCO_OP_NOP &&
       !(pco_instr_has_end(next) && pco_instr_get_end(next)))
      next = pco_next_instr(next);

   return next && next->parent_block == instr->parent_block &&
          next->op == PCO_OP_MUTEX &&
          !(pco_instr_has_end(next) && pco_instr_get_end(next)) &&
          pco_ref_get_imm(next->src[0]) == PCO_MUTEX_ID_BARRIER &&
          pco_instr_get_mutex_op(next) == PCO_MUTEX_OP_RELEASE_WAKEUP;
}

static bool vemit_pco_instr(struct vemit_ctx *vc, pco_instr *instr);

static unsigned vtap_occ_bucket(unsigned temps)
{
   unsigned t = MAX2(temps, 1U);
   unsigned al = ALIGN_POT(t, 8U);
   return 480U / al;
}

static bool vtap_reg_overlaps(struct pco_volcanic_reg a, unsigned ac,
                              struct pco_volcanic_reg b, unsigned bc)
{
   if (a.bank != b.bank || ac == 0U || bc == 0U)
      return false;
   return a.index < b.index + bc && b.index < a.index + ac;
}

static bool vtap_instr_writes_reg(pco_instr *instr,
                                  struct pco_volcanic_reg r)
{
   pco_foreach_instr_dest (pdest, instr) {
      if (!pco_ref_is_reg(*pdest))
         continue;
      enum pco_reg_class cls = pco_ref_get_reg_class(*pdest);
      struct pco_volcanic_reg dr = {
         .bank = (cls == PCO_REG_CLASS_TEMP) ? PCO_VOLCANIC_BANK_TEMP
               : (cls == PCO_REG_CLASS_VTXIN) ? PCO_VOLCANIC_BANK_VI
               : (cls == PCO_REG_CLASS_SHARED) ? PCO_VOLCANIC_BANK_SH
               : (cls == PCO_REG_CLASS_SLOT) ? PCO_VOLCANIC_BANK_SLOT
               : (cls == PCO_REG_CLASS_INTERN) ? PCO_VOLCANIC_BANK_INTERNAL
               : PCO_VOLCANIC_BANK_NONE,
         .index = pdest->val,
      };
      if (dr.bank == PCO_VOLCANIC_BANK_NONE)
         continue;
      unsigned dc = MAX2(pco_ref_get_chans(*pdest), 1U);
      if (vtap_reg_overlaps(dr, dc, r, 1U))
         return true;
   }
   return false;
}

static bool vtap_instr_is_safe_mid(pco_instr *m)
{
   if (!vop_preserves_mcu_drained(m))
      return false;
   /* Exclude ops that depend on an incoming p0 predicate from before the batch
    * or emit multi-instruction control/side effects. PCO_OP_BCSEL computes and
    * consumes p0 internally, so it is safe to leave after the single D0 drain.
    */
   if (pco_instr_has_exec_cnd(m)) {
      enum pco_volcanic_cc mcc = vmap_exec_cnd(pco_instr_get_exec_cnd(m));
      if (mcc != PCO_VOLCANIC_CC_ALWAYS && mcc != PCO_VOLCANIC_CC_EXEC_MASK)
         return false;
   }
   if (m->op == PCO_OP_PSEL || m->op == PCO_OP_PSEL_TRIG)
      return false;
   pco_foreach_instr_src (psrc, m) {
      if (pco_ref_is_pred(*psrc))
         return false;
   }
   return true;
}

static bool vtap_is_plain_reg_copy(const pco_instr *m,
                                   struct pco_volcanic_reg dst,
                                   struct pco_volcanic_reg *src_out)
{
   if (m->op != PCO_OP_MBYP && m->op != PCO_OP_MOV)
      return false;
   if (pco_instr_has_rpt(m) && pco_instr_get_rpt(m) > 1U)
      return false;
   if (m->num_dests != 1U || m->num_srcs < 1U)
      return false;
   if (!pco_ref_is_reg(m->dest[0]) || !pco_ref_is_reg(m->src[0]))
      return false;
   if (pco_ref_has_mods_set(m->src[0]) || pco_ref_has_mods_set(m->dest[0]))
      return false;
   if (pco_instr_has_exec_cnd(m)) {
      enum pco_volcanic_cc mcc = vmap_exec_cnd(pco_instr_get_exec_cnd(m));
      if (mcc != PCO_VOLCANIC_CC_ALWAYS && mcc != PCO_VOLCANIC_CC_EXEC_MASK)
         return false;
   }
   if (pco_ref_get_reg_class(m->dest[0]) !=
          (dst.bank == PCO_VOLCANIC_BANK_TEMP ? PCO_REG_CLASS_TEMP : PCO_REG_CLASS_VTXIN) ||
       m->dest[0].val != dst.index ||
       MAX2(pco_ref_get_chans(m->dest[0]), 1U) != 1U)
      return false;

   enum pco_reg_class scls = pco_ref_get_reg_class(m->src[0]);
   if (scls != PCO_REG_CLASS_TEMP && scls != PCO_REG_CLASS_VTXIN)
      return false;
   src_out->bank = (scls == PCO_REG_CLASS_TEMP) ? PCO_VOLCANIC_BANK_TEMP
                                                : PCO_VOLCANIC_BANK_VI;
   src_out->index = m->src[0].val;
   return true;
}

struct vtap_batch_item {
   pco_instr *instr;
   struct pco_volcanic_reg img;
   struct pco_volcanic_reg coord;
   struct pco_volcanic_reg data_reg;
   struct pco_volcanic_reg src_orig[3];
   struct pco_volcanic_reg tap_coord;
   struct pco_volcanic_reg tap_addr;
   unsigned tap_coord_count;
   unsigned write_bytes;
   unsigned data_dwords;
   uint8_t dim_flags;
   bool needs_coord_copy;
};

static bool vparse_compute_smp_wrt(struct vemit_ctx *vc, pco_instr *instr,
                                   struct vtap_batch_item *out)
{
   enum pco_volcanic_cc cc = PCO_VOLCANIC_CC_EXEC_MASK;
   if (pco_instr_has_exec_cnd(instr))
      cc = vmap_exec_cnd(pco_instr_get_exec_cnd(instr));
   if (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;
   if (pco_instr_has_end(instr) && pco_instr_get_end(instr))
      return false;

   const enum pco_dim dim = pco_instr_get_dim(instr);
   const bool is_array = pco_instr_get_array(instr);
   unsigned base_coords = 0U;
   switch (dim) {
   case PCO_DIM_1D:
      base_coords = 1U;
      break;
   case PCO_DIM_2D:
      base_coords = 2U;
      break;
   case PCO_DIM_3D:
      base_coords = 3U;
      break;
   default:
      return false;
   }
   if (dim == PCO_DIM_3D && is_array)
      return false;

   struct pco_volcanic_reg img, coord;
   if (!vmap_ref(vc, instr->src[1], &img) ||
       !vmap_ref(vc, instr->src[2], &coord))
      return false;
   /* Only direct immutable SH descriptors are batched. */
   if (img.bank != PCO_VOLCANIC_BANK_SH ||
       (coord.bank != PCO_VOLCANIC_BANK_TEMP &&
        coord.bank != PCO_VOLCANIC_BANK_VI))
      return false;

   unsigned raw_chans = 4U;
   if (instr->num_srcs > 5 && pco_ref_is_imm(instr->src[5]))
      raw_chans = pco_ref_get_imm(instr->src[5]);
   unsigned write_bytes =
      (raw_chans & 0x80U) ? (raw_chans & 0x7fU) : (raw_chans * 4U);
   if (write_bytes != 1U && write_bytes != 2U && write_bytes != 4U &&
       write_bytes != 8U && write_bytes != 16U)
      return false;

   unsigned tap_coord_count = base_coords + (is_array ? 1U : 0U);
   unsigned data_off = base_coords;
   if (pco_instr_get_proj(instr))
      data_off++;
   if (is_array)
      data_off++;
   if (pco_instr_get_pplod(instr))
      data_off++;
   if (pco_instr_get_tao(instr))
      data_off += 2U;
   if (pco_instr_get_soo(instr) || pco_instr_get_sno(instr))
      data_off++;

   *out = (struct vtap_batch_item){
      .instr = instr,
      .img = img,
      .coord = coord,
      .data_reg = pco_vreg(coord.bank, (uint16_t)(coord.index + data_off)),
      .tap_coord_count = tap_coord_count,
      .write_bytes = write_bytes,
      .data_dwords = DIV_ROUND_UP(write_bytes, 4U),
      .dim_flags = (uint8_t)(((dim == PCO_DIM_1D) ? 4U : 0U) | 2U |
                             ((dim == PCO_DIM_3D || is_array) ? 1U : 0U)),
   };
   return true;
}

static bool vtap_resolve_coord_sources(pco_instr *first,
                                       struct vtap_batch_item *item)
{
   for (unsigned c = 0U; c < item->tap_coord_count; c++) {
      struct pco_volcanic_reg creg =
         pco_vreg(item->coord.bank, (uint16_t)(item->coord.index + c));
      pco_instr *last_writer = NULL;
      for (pco_instr *m = first; m && m != item->instr; m = pco_next_instr(m)) {
         if (m->op == PCO_OP_SMP_WRT)
            continue;
         if (vtap_instr_writes_reg(m, creg))
            last_writer = m;
      }
      if (!last_writer) {
         item->src_orig[c] = creg;
         continue;
      }
      struct pco_volcanic_reg orig;
      if (!vtap_is_plain_reg_copy(last_writer, creg, &orig))
         return false;
      /* Ensure orig is never written anywhere in [first, item->instr). */
      for (pco_instr *m = first; m && m != item->instr; m = pco_next_instr(m)) {
         if (m->op == PCO_OP_SMP_WRT)
            continue;
         if (vtap_instr_writes_reg(m, orig))
            return false;
      }
      item->src_orig[c] = orig;
   }

   bool contiguous = true;
   for (unsigned c = 1U; c < item->tap_coord_count; c++) {
      if (item->src_orig[c].bank != item->src_orig[0].bank ||
          item->src_orig[c].index != item->src_orig[0].index + c) {
         contiguous = false;
         break;
      }
   }
   item->needs_coord_copy = !contiguous;
   item->tap_coord = item->src_orig[0];
   return true;
}

static bool vtap_is_free_range(const uint64_t busy[2], unsigned base,
                               unsigned count)
{
   if (base + count > 128U)
      return false;
   for (unsigned i = 0U; i < count; i++) {
      unsigned r = base + i;
      if ((busy[r >> 6] >> (r & 63U)) & 1ULL)
         return false;
   }
   return true;
}

static void vtap_mark_range_busy(uint64_t busy[2], unsigned base,
                                 unsigned count)
{
   for (unsigned i = 0U; i < count; i++)
      vemit_mark_temp_busy(busy, base + i);
}

static bool vtap_alloc_temp_range(const uint64_t busy_in[2], unsigned align,
                                  unsigned count, unsigned max_temp_excl,
                                  unsigned *out)
{
   for (unsigned r = 0U; r + count <= max_temp_excl; r += align) {
      if (vtap_is_free_range(busy_in, r, count)) {
         *out = r;
         return true;
      }
   }
   return false;
}

static bool vtry_emit_compute_tap_batch(struct vemit_ctx *vc,
                                        pco_instr *first,
                                        pco_instr **skip_to_out,
                                        bool *fatal_out)
{
   *fatal_out = false;
   if (vc->shader->stage != MESA_SHADER_COMPUTE)
      return false;
   if (!vc->skip_st_idf && vc->shader->data.cs.global_shmem)
      return false;
   if (vc->mcu_d0_pending || vc->mcu_idf_deferred)
      return false;
   const pco_instr *prev = pco_prev_instr(first);
   if (prev && prev->parent_block == first->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   enum { MAX_TAP_BATCH = 4 };
   struct vtap_batch_item items[MAX_TAP_BATCH];
   unsigned count = 0U;
   if (!vparse_compute_smp_wrt(vc, first, &items[0]))
      return false;
   if (!vtap_resolve_coord_sources(first, &items[0]))
      return false;
   count = 1U;

   pco_block *blk = first->parent_block;
   pco_instr *scan = pco_next_instr(first);
   while (scan && scan->parent_block == blk && count < MAX_TAP_BATCH) {
      if (scan->op == PCO_OP_SMP_WRT) {
         struct vtap_batch_item cand;
         if (!vparse_compute_smp_wrt(vc, scan, &cand))
            break;
         /* Require identical SH descriptor base so no cross-image aliasing. */
         if (cand.img.bank != items[0].img.bank ||
             cand.img.index != items[0].img.index)
            break;
         if (!vtap_resolve_coord_sources(first, &cand))
            break;
         items[count++] = cand;
         scan = pco_next_instr(scan);
         continue;
      }
      if (!vtap_instr_is_safe_mid(scan))
         break;
      scan = pco_next_instr(scan);
   }

   if (count < 2U)
      return false;

   const unsigned cur_temps = vc->shader->data.common.temps;
   const unsigned vtxins = vc->shader->data.common.vtxins;
   const unsigned occ_t = vtap_occ_bucket(cur_temps);
   const unsigned occ_tv = vtap_occ_bucket(cur_temps + vtxins);
   unsigned max_temp_excl = MIN2(128U, ALIGN_POT(MAX2(cur_temps, 1U), 8U));
   while (max_temp_excl > cur_temps &&
          (vtap_occ_bucket(max_temp_excl) < occ_t ||
           vtap_occ_bucket(max_temp_excl + vtxins) < occ_tv)) {
      max_temp_excl--;
   }

   uint64_t base_busy[2] = { vc->scratch_used_mask[0] | vc->pinned_temps_mask[0],
                             vc->scratch_used_mask[1] | vc->pinned_temps_mask[1] };
   vemit_mark_persistent_busy(vc, base_busy);

   /* Shrink batch size from count down to 2 until all temporaries fit without
    * raising register count past the current occupancy bucket ceiling.
    */
   unsigned chosen = 0U;
   unsigned oob_tmp_idx = UINT16_MAX;
   unsigned max_alloc = 0U;
   for (unsigned n = count; n >= 2U; n--) {
      uint64_t busy[2] = { base_busy[0], base_busy[1] };

      /* Union live_temps_mask + all touched TEMP regs over [first, items[n-1]]. */
      pco_instr *end_i = items[n - 1U].instr;
      for (pco_instr *m = first; m; m = pco_next_instr(m)) {
         if (m->live_temps) {
            busy[0] |= m->live_temps_mask[0];
            busy[1] |= m->live_temps_mask[1];
         } else {
            for (unsigned i = 0U; i < MIN2(vc->ra_temps, 128U); i++)
               vemit_mark_temp_busy(busy, i);
         }
         pco_foreach_instr_dest (pdest, m) {
            if (pco_ref_is_temp(*pdest)) {
               unsigned c = MAX2(pco_ref_get_chans(*pdest), 1U);
               for (unsigned k = 0U; k < c; k++)
                  vemit_mark_temp_busy(busy, pdest->val + k);
            }
         }
         pco_foreach_instr_src (psrc, m) {
            if (pco_ref_is_temp(*psrc)) {
               unsigned c = MAX2(pco_ref_get_chans(*psrc), 1U);
               for (unsigned k = 0U; k < c; k++)
                  vemit_mark_temp_busy(busy, psrc->val + k);
            }
         }
         if (m == end_i)
            break;
      }

      for (unsigned k = 0U; k < n; k++) {
         vemit_mark_vreg_busy(busy, items[k].data_reg, items[k].data_dwords);
         vemit_mark_vreg_busy(busy, items[k].coord, items[k].tap_coord_count);
         for (unsigned c = 0U; c < items[k].tap_coord_count; c++)
            vemit_mark_vreg_busy(busy, items[k].src_orig[c], 1U);
      }

      bool alloc_ok = true;
      unsigned cur_max = 0U;
      for (unsigned k = 0U; k < n; k++) {
         unsigned pair = 0U;
         if (!vtap_alloc_temp_range(busy, 4U, 2U, max_temp_excl, &pair) &&
             !vtap_alloc_temp_range(busy, 2U, 2U, max_temp_excl, &pair)) {
            alloc_ok = false;
            break;
         }
         items[k].tap_addr = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)pair);
         vtap_mark_range_busy(busy, pair, 2U);
         cur_max = MAX2(cur_max, pair + 2U);
      }
      if (!alloc_ok)
         continue;

      unsigned oob_idx = 0U;
      if (!vtap_alloc_temp_range(busy, 1U, 1U, max_temp_excl, &oob_idx))
         continue;
      vtap_mark_range_busy(busy, oob_idx, 1U);
      cur_max = MAX2(cur_max, oob_idx + 1U);

      for (unsigned k = 0U; k < n; k++) {
         if (!items[k].needs_coord_copy)
            continue;
         unsigned cbase = 0U;
         if (!vtap_alloc_temp_range(busy, 1U, items[k].tap_coord_count,
                                    max_temp_excl, &cbase)) {
            alloc_ok = false;
            break;
         }
         items[k].tap_coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)cbase);
         vtap_mark_range_busy(busy, cbase, items[k].tap_coord_count);
         cur_max = MAX2(cur_max, cbase + items[k].tap_coord_count);
      }
      if (!alloc_ok)
         continue;

      chosen = n;
      oob_tmp_idx = oob_idx;
      max_alloc = cur_max;
      break;
   }

   if (chosen < 2U)
      return false;

   /* Reset per-instruction scratch state matching vemit_pco_instr(). */
   vc->live_temps = first->live_temps;
   vc->live_temps_mask[0] = first->live_temps_mask[0];
   vc->live_temps_mask[1] = first->live_temps_mask[1];
   vc->scratch_used_mask[0] = 0ULL;
   vc->scratch_used_mask[1] = 0ULL;
   vc->scratch_temp_base = UINT16_MAX;
   vc->scratch_temp_slots[0] = UINT16_MAX;
   vc->scratch_temp_slots[1] = UINT16_MAX;
   vc->scratch_temp_slots[2] = UINT16_MAX;
   vc->scratch_temp_slots[3] = UINT16_MAX;
   vc->even_temp_scratch = UINT16_MAX;
   vc->mul64_temp_scratch = UINT16_MAX;
   vc->next_scratch_slot = 0U;
   vc->scratch_slot_mask = 0U;
   vc->next_scratch_int = 0U;
   vc->next_scratch_temp = 0U;

   vc->shader->data.common.temps = MAX2(cur_temps, max_alloc);

   uint64_t saved_pin[2] = { vc->pinned_temps_mask[0], vc->pinned_temps_mask[1] };
   for (unsigned k = 0U; k < chosen; k++) {
      vtap_mark_range_busy(vc->pinned_temps_mask, items[k].tap_addr.index, 2U);
      if (items[k].needs_coord_copy)
         vtap_mark_range_busy(vc->pinned_temps_mask, items[k].tap_coord.index,
                              items[k].tap_coord_count);
   }
   vtap_mark_range_busy(vc->pinned_temps_mask, oob_tmp_idx, 1U);

   /* Record instruction offset for first. */
   struct vnode_offset ioff = { .ptr = first, .dword_offset = vemit_cur_dword(vc) };
   util_dynarray_append(&vc->instr_offsets, ioff);

   /* Ensure strictly fewer than 6 async D0 ops in flight. */
   if (vc->uvsw_d0_pending &&
       (vc->d0_has_uvsw || vc->d0_inflight_count + chosen >= 6U) &&
       !vemit_drain_uvsw_d0(vc)) {
      vc->pinned_temps_mask[0] = saved_pin[0];
      vc->pinned_temps_mask[1] = saved_pin[1];
      *fatal_out = true;
      return false;
   }

   bool ok = true;
   /* Stage any non-contiguous coordinate tuples before issuing TAPs. */
   for (unsigned k = 0U; ok && k < chosen; k++) {
      if (!items[k].needs_coord_copy)
         continue;
      for (unsigned c = 0U; ok && c < items[k].tap_coord_count; c++) {
         struct pco_volcanic_reg dst =
            pco_vreg(items[k].tap_coord.bank,
                     (uint16_t)(items[k].tap_coord.index + c));
         ok = vemit_bit_mov(vc, PCO_VOLCANIC_CC_EXEC_MASK, dst,
                            items[k].src_orig[c]);
      }
   }

   /* Issue all TAP lookups back-to-back on D0. Per-TAP OOB status is read from
    * hardware result bit 49 (bit 17 of tap_hi, mask 0x00020000) after the
    * single D0 drain because p0 is updated asynchronously when D0 retires.
    */
   for (unsigned k = 0U; ok && k < chosen; k++) {
      struct pco_volcanic_tap tap = {
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .oob_pred_en = false,
         .dim_flags = items[k].dim_flags,
         .dst = items[k].tap_addr,
         .img_base = items[k].img,
         .img_off = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
         .coord = items[k].tap_coord,
      };
      ok = vemit_tap(vc, tap, items[k].tap_coord_count);
   }

   /* Wait D0 once for the entire batch. */
   if (ok)
      ok = vemit_drain_uvsw_d0(vc);

   /* Release temporary coordinate copy pins now that D0 has retired. */
   vc->pinned_temps_mask[0] = saved_pin[0];
   vc->pinned_temps_mask[1] = saved_pin[1];
   for (unsigned k = 0U; k < chosen; k++)
      vtap_mark_range_busy(vc->pinned_temps_mask, items[k].tap_addr.index, 2U);
   vtap_mark_range_busy(vc->pinned_temps_mask, oob_tmp_idx, 1U);

   const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U);
   const struct pco_volcanic_reg sc_two = pco_vreg(PCO_VOLCANIC_BANK_SC, 45U);
   const struct pco_volcanic_reg oob_tmp =
      pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)oob_tmp_idx);

   for (unsigned k = 0U; ok && k < chosen; k++) {
      struct pco_volcanic_reg tap_hi =
         pco_vreg(items[k].tap_addr.bank,
                  (uint16_t)(items[k].tap_addr.index + 1U));

      /* Seed p0 = 1 (skip) across all lanes so EM=0 lanes stay masked off. */
      ok = vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_ALWAYS,
                               PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_EQUAL,
                               sc0, false, false, sc0, false, false) &&
           vemit_u16_hi(vc, PCO_VOLCANIC_CC_EXEC_MASK, oob_tmp, tap_hi) &&
           vemit_bit_lut2(vc, PCO_VOLCANIC_CC_EXEC_MASK, 0x8888U,
                          oob_tmp, oob_tmp, sc_two) &&
           vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                               PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_NOTEQUAL,
                               oob_tmp, false, false, sc0, false, false) &&
           vemit_u16_lo(vc, PCO_VOLCANIC_CC_ALWAYS, tap_hi, tap_hi);
      if (!ok)
         break;

      const bool write_through =
         pco_instr_get_mcu_cache_mode_st(items[k].instr) ==
         PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH;
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_NOT_P0,
         .sf = 4U,
         .fence_set = 0U,
         .cache_bypass = write_through || !vc->st_cached,
         .cache_coherent = write_through || vc->ld_coherent || !vc->st_cached,
         .data = items[k].data_reg,
         .index = pco_vreg_none(),
         .addr_base = items[k].tap_addr,
         .addr_off = pco_vreg_none(),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, items[k].write_bytes),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .aux_state = pco_vreg_none(),
      };
      ok = vemit_dma(vc, st);
      if (!ok)
         break;
      vc->mcu_drained = false;

      /* Drop tap_addr[k] from pinned mask as soon as its DMA.ST is emitted. */
      if (k + 1U < chosen) {
         vc->pinned_temps_mask[0] = saved_pin[0];
         vc->pinned_temps_mask[1] = saved_pin[1];
         for (unsigned j = k + 1U; j < chosen; j++)
            vtap_mark_range_busy(vc->pinned_temps_mask,
                                 items[j].tap_addr.index, 2U);
         vtap_mark_range_busy(vc->pinned_temps_mask, oob_tmp_idx, 1U);

         for (pco_instr *m = pco_next_instr(items[k].instr);
              m && m != items[k + 1U].instr; m = pco_next_instr(m)) {
            if (!vemit_pco_instr(vc, m)) {
               ok = false;
               break;
            }
         }
         if (ok) {
            struct vnode_offset koff = {
               .ptr = items[k + 1U].instr,
               .dword_offset = vemit_cur_dword(vc),
            };
            util_dynarray_append(&vc->instr_offsets, koff);
         }
      }
   }

   vc->pinned_temps_mask[0] = saved_pin[0];
   vc->pinned_temps_mask[1] = saved_pin[1];

   if (!ok) {
      *fatal_out = true;
      return false;
   }

   *skip_to_out = items[chosen - 1U].instr;
   return true;
}

static bool vemit_pco_instr(struct vemit_ctx *vc, pco_instr *instr)
{
   if (!vemit_int_promo_sync_instr(vc, instr))
      return false;
   vc->cur_pco_instr = instr;
   const bool was_mcu_drained = vc->mcu_drained;
   vc->mcu_drained = was_mcu_drained && vop_preserves_mcu_drained(instr);
   if (vc->mcu_idf_deferred && instr->op != PCO_OP_NOP && instr->op != PCO_OP_MUTEX)
      vc->mcu_idf_deferred = false;
   if (vc->mcu_d0_pending && instr->op != PCO_OP_NOP &&
       instr->op != PCO_OP_MUTEX) {
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_NOP, .fence_wait = 1U,
          }))
         return false;
      vc->mcu_d0_pending = false;
   }
   vc->live_temps = instr->live_temps;
   vc->live_temps_mask[0] = instr->live_temps_mask[0];
   vc->live_temps_mask[1] = instr->live_temps_mask[1];
   if (vc->live_temps) {
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_temp(*pdest)) {
            unsigned c = MAX2(pco_ref_get_chans(*pdest), 1U);
            for (unsigned k = 0; k < c; k++)
               vemit_mark_temp_busy(vc->live_temps_mask, pdest->val + k);
         }
      }
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_temp(*psrc)) {
            unsigned c = MAX2(pco_ref_get_chans(*psrc), 1U);
            for (unsigned k = 0; k < c; k++)
               vemit_mark_temp_busy(vc->live_temps_mask, psrc->val + k);
         }
      }
   }
   vc->scratch_used_mask[0] = 0;
   vc->scratch_used_mask[1] = 0;
   vc->scratch_temp_base = UINT16_MAX;
   vc->scratch_temp_slots[0] = UINT16_MAX;
   vc->scratch_temp_slots[1] = UINT16_MAX;
   vc->scratch_temp_slots[2] = UINT16_MAX;
   vc->scratch_temp_slots[3] = UINT16_MAX;
   vc->even_temp_scratch = UINT16_MAX;
   vc->mul64_temp_scratch = UINT16_MAX;
   vc->next_scratch_slot = 0;
   vc->scratch_slot_mask = 0;
   vc->next_scratch_int = 0;
   vc->next_scratch_temp = 0;
   if (vc->elided_smp_base_instr && vc->elided_smp_base_instr != instr)
      vc->elided_smp_base_instr = NULL;
   if (vc->elided_shift_sh_instr && vc->elided_shift_sh_instr != instr)
      vc->elided_shift_sh_instr = NULL;
   if (vc->elided_instr == instr) {
      vc->elided_instr = NULL;
      return true;
   }
   if (vc->elided_instr && pco_op_info[instr->op].type != PCO_OP_TYPE_PSEUDO)
      vc->elided_instr = NULL;

   struct vnode_offset ioff = { .ptr = instr, .dword_offset = vemit_cur_dword(vc) };
   util_dynarray_append(&vc->instr_offsets, ioff);

   enum pco_volcanic_cc cc = PCO_VOLCANIC_CC_EXEC_MASK;
   if (pco_instr_has_exec_cnd(instr))
      cc = vmap_exec_cnd(pco_instr_get_exec_cnd(instr));

   bool has_end = pco_instr_has_end(instr) && pco_instr_get_end(instr);
   unsigned rpt = pco_instr_has_rpt(instr) ? pco_instr_get_rpt(instr) : 1U;

   if (vc->shader->stage == MESA_SHADER_FRAGMENT &&
       pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr) &&
       !vemit_ensure_olchk(vc))
      return false;

   switch (instr->op) {
   case PCO_OP_KEEP_DMA_OFFSET:
      return true;

   case PCO_OP_WDF: {
      /* Wait-Fence producers (DMA.ST, DMA.IDF, ITR) already record their live
       * Wait-Fence in vc->active_wf; the next consumer or end-of-block CTRL.NOP
       * drains it automatically, while Desched-Fence producers (DMA.LD,
       * DMA.ATOM32) self-synchronize with active_wf == 0.
       */
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      return true;
   }

   case PCO_OP_NOP: {
      if (has_end) {
         uint8_t end_fw = vemit_end_wait(vc, vc->wf_batch_limit);
         if (vc->mcu_d0_pending) {
            end_fw |= 1U;
            vc->mcu_d0_pending = false;
         }
         return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_END,
            .fence_wait = end_fw & 0x3U,
         });
      }
      if (vc->mcu_d0_pending || vc->mcu_idf_deferred)
         return true;
      /* An explicit IDF drain already orders the stores at this barrier. */
      const pco_instr *prev = pco_prev_instr(instr);
      const pco_instr *next = pco_next_instr(instr);
      if (next && next->parent_block == instr->parent_block &&
          next->op == PCO_OP_MUTEX &&
          !(pco_instr_has_end(next) && pco_instr_get_end(next)) &&
          pco_ref_get_imm(next->src[0]) == PCO_MUTEX_ID_BARRIER &&
          pco_instr_get_mutex_op(next) == PCO_MUTEX_OP_RELEASE_WAKEUP &&
          (vemit_cdm_csf(vc) < 5U ||
           (!vc->active_wf && prev && prev->parent_block == instr->parent_block &&
            prev->op == PCO_OP_IDF)))
         return true;
      return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
         .op = PCO_VOLCANIC_CTRL_NOP,
      });
   }

   case PCO_OP_MOVI32: {
      struct pco_volcanic_reg dst;
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      uint32_t imm = pco_ref_get_imm(instr->src[0]);
      if (rpt == 1U && !has_end &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          dst.index < ARRAY_SIZE(vc->temp_const) &&
          vc->shader->stage != MESA_SHADER_COMPUTE &&
          vshift_can_elide_imm_movi32(instr, dst.index, imm, cc)) {
         vssbo_invalidate_instr_dests(vc, instr);
         vc->temp_const[dst.index].valid = true;
         vc->temp_const[dst.index].val = imm;
         return true;
      }
      /* Materialize non-SC byte constants 0..255 into TEMP via a single-packet
       * INT.IADD(src0=SC[u8].b{elem}, src1=SC[0]) with zero CTRL.LIMM and zero
       * SLOT clobber on both compute and graphics stages.
       */
      uint16_t u8_sc_idx = 0U;
      uint8_t u8_sc_elem = 0U;
      const bool movi_neg_s8 = (vc->shader->stage != MESA_SHADER_COMPUTE) &&
                               imm >= 0xffffff80U;
      bool use_u8_sc = (dst.bank == PCO_VOLCANIC_BANK_TEMP) &&
                       pco_volcanic_sc_lookup(imm) < 0 &&
                       pco_volcanic_sc_lookup_u8(movi_neg_s8 ? (imm & 0xffU) : imm,
                                                 &u8_sc_idx, &u8_sc_elem);
      uint16_t fmov_sc_idx = 0U;
      enum pco_volcanic_fop_fmt fmov_sc_fmt = PCO_VOLCANIC_FOP_FMT_F32;
      bool fmov_sc_neg = false;
      bool use_fmov_sc = !use_u8_sc && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                         pco_volcanic_sc_lookup(imm) < 0 &&
                         pco_volcanic_sc_lookup_fop(imm, true, vc->sc_f16,
                                                    &fmov_sc_idx, &fmov_sc_fmt, &fmov_sc_neg);
      /* Single-packet BIT materializations on graphics (avoids CTRL.LIMM +
       * SLOT + BIT:lutcccc): ~SC, SC<<SC, SC>>SC. For compute, keep const_pool
       * SH preference unless pool is unavailable (handled by fallback below).
       */
      int not_sc_idx = -1;
      int sh_base_sc = -1, sh_amt_sc = -1;
      bool sh_is_lsr = false;
      if (!use_u8_sc && !use_fmov_sc &&
          vc->shader->stage != MESA_SHADER_COMPUTE &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          pco_volcanic_sc_lookup(imm) < 0) {
         not_sc_idx = pco_volcanic_sc_lookup(~imm);
         if (not_sc_idx < 0) {
            if (vfind_lsl_sc_mask(imm, &sh_base_sc, &sh_amt_sc))
               sh_is_lsr = false;
            else if (vfind_lsr_sc_mask(imm, &sh_base_sc, &sh_amt_sc))
               sh_is_lsr = true;
         }
      }
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg d = pco_vreg(dst.bank, (uint16_t)(dst.index + r));
         if (use_u8_sc) {
            if (!vemit_int_mov_u8_sc(vc, cc, d,
                                     pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc_idx),
                                     movi_neg_s8 ? PCO_VOLCANIC_INT_FMT_S8
                                                 : PCO_VOLCANIC_INT_FMT_U8,
                                     u8_sc_elem))
               return false;
            continue;
         }
         if (use_fmov_sc) {
            struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            if (!vemit_fop(vc, (struct pco_volcanic_fop){
                   .op = PCO_VOLCANIC_FOP_FMOV, .cc = cc, .dst0 = d, .dst1 = pco_vreg_none(),
                   .src0 = sc0, .src1 = sc0, .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, fmov_sc_idx),
                   .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
                   .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32, .src2_fmt = fmov_sc_fmt,
                   .src2_neg = fmov_sc_neg,
                }))
               return false;
            continue;
         }
         if (not_sc_idx >= 0) {
            struct pco_volcanic_bit b = {
               .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
               .mask_en = true, .tst_op0 = 2, .src_sel = 3,
               .lut = 0x5555U,
               .dst0 = d, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)not_sc_idx),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            };
            if (!vemit_bit(vc, b))
               return false;
            continue;
         }
         if (sh_base_sc >= 0) {
            struct pco_volcanic_bit b = sh_is_lsr
               ? (struct pco_volcanic_bit){
                    .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                    .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
                    .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
                    .lut = 0x0000aaaaU, .sh_c = 2U,
                    .dst0 = d, .dst1 = pco_vreg_none(),
                    .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_amt_sc),
                    .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_base_sc),
                    .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                    .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                 }
               : (struct pco_volcanic_bit){
                    .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                    .mask_en = false, .tst_op0 = 2,
                    .src_sel = 2, .sft2_mode = 0,
                    .lut = 0x0000ccccU, .sh_c = 0,
                    .dst0 = d, .dst1 = pco_vreg_none(),
                    .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_amt_sc),
                    .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sh_base_sc),
                    .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                    .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                 };
            if (!vemit_bit(vc, b))
               return false;
            continue;
         }
         struct pco_volcanic_reg val_reg;
         /* Try single-packet SC-only materialization (2-3 dw vs 4-dw
          * CTRL.LIMM + BIT.MOV) on graphics TEMP destinations, without
          * displacing a 2-dw slot_const cache hit.
          */
         if (vc->shader->stage != MESA_SHADER_COMPUTE &&
             d.bank == PCO_VOLCANIC_BANK_TEMP &&
             pco_volcanic_sc_lookup(imm) < 0 &&
             !vemit_find_slot_const(vc, imm, &val_reg) &&
             vemit_sc_synth_u32_to_temp(vc, cc, d, imm, 4U))
            continue;
         /* Preserve the SH pool reserve for implicit operands. */
         if (vemit_movi32_const(vc, imm, &val_reg)) {
            if (!vemit_reg_copy(vc, cc, d, val_reg, false, false, false))
               return false;
         } else if (d.bank == PCO_VOLCANIC_BANK_TEMP) {
            if (!vemit_synth_u32_to_temp(vc, cc, d, imm))
               return false;
         } else {
            struct pco_volcanic_reg tmp;
            if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                !vemit_synth_u32_to_temp(vc, cc, tmp, imm) ||
                !vemit_reg_copy(vc, cc, d, tmp, false, false, false))
               return false;
         }
      }
      if (!has_end && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         vssbo_invalidate_instr_dests(vc, instr);
         for (unsigned r = 0; r < rpt; ++r) {
            if (dst.index + r < ARRAY_SIZE(vc->temp_const)) {
               vc->temp_const[dst.index + r].valid = true;
               vc->temp_const[dst.index + r].val = imm;
            }
         }
         return true;
      }
      break;
   }

   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MOVS1: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      bool neg = instr->src[0].neg;
      bool abs = instr->src[0].abs;
      bool flr = instr->src[0].flr;
      if (rpt == 1U && !neg && !abs && !flr && !has_end &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          src.bank == PCO_VOLCANIC_BANK_SH &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          dst.index < ARRAY_SIZE(vc->temp_from_sh) &&
          !(vc->shader->stage == MESA_SHADER_COMPUTE &&
            vc->shader->data.cs.global_shmem &&
            src.index == vc->shader->data.cs.shmem.start + 1U) &&
          vssbo_can_elide_sh_mbyp(instr, dst.index, src.index)) {
         vssbo_invalidate_instr_dests(vc, instr);
         vc->temp_from_sh[dst.index] = (struct vsh_copy){
            .valid = true,
            .sh_idx = src.index,
         };
         return true;
      }
      const pco_instr *next_shift = NULL;
      if (rpt == 1U && !neg && !abs && !flr && !has_end &&
          (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          src.bank == PCO_VOLCANIC_BANK_SH &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          vshift_can_elide_sh_mbyp(instr, dst.index, cc, &next_shift)) {
         vssbo_invalidate_instr_dests(vc, instr);
         if (dst.index < ARRAY_SIZE(vc->temp_sh_sum))
            vc->temp_sh_sum[dst.index].valid = false;
         if (dst.index < ARRAY_SIZE(vc->temp_u5))
            vc->temp_u5[dst.index] = false;
         vemit_invalidate_temp_copy(vc, dst.index);
         vc->elided_shift_sh_instr = next_shift;
         vc->elided_shift_sh_idx = src.index;
         return true;
      }
      const pco_instr *prev_m = pco_prev_instr(instr);
      const bool after_skip_m =
         prev_m && prev_m->parent_block == instr->parent_block &&
         prev_m->op == PCO_OP_BR_SKIP_NEXT;
      const bool track_temp_copy =
         !after_skip_m && rpt == 1U && !neg && !abs && !flr && !has_end &&
         (!pco_instr_has_olchk(instr) || !pco_instr_get_olchk(instr)) &&
         dst.bank == PCO_VOLCANIC_BANK_TEMP &&
         src.bank == PCO_VOLCANIC_BANK_TEMP &&
         dst.index != src.index &&
         dst.index < ARRAY_SIZE(vc->temp_copy_of) &&
         src.index < ARRAY_SIZE(vc->temp_copy_of) &&
         (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK);
      if (track_temp_copy &&
          vc->temp_copy_of[dst.index].valid &&
          vc->temp_copy_of[dst.index].src == src.index &&
          (vc->temp_copy_of[dst.index].cc == PCO_VOLCANIC_CC_ALWAYS ||
           vc->temp_copy_of[dst.index].cc == cc))
         return true;
      const bool src_is_u5 =
         rpt == 1U && !neg && !abs && !flr && !has_end &&
         dst.bank == PCO_VOLCANIC_BANK_TEMP &&
         dst.index < ARRAY_SIZE(vc->temp_u5) &&
         src.bank == PCO_VOLCANIC_BANK_TEMP &&
         src.index < ARRAY_SIZE(vc->temp_u5) &&
         (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
         vc->temp_u5[src.index];
      uint32_t copied_const = 0U;
      const bool has_copied_const =
         rpt == 1U && !neg && !abs && !flr && !has_end &&
         dst.bank == PCO_VOLCANIC_BANK_TEMP &&
         (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
         vresolve_const_u32(vc, instr->src[0], &copied_const);
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg d = pco_vreg(dst.bank, (uint16_t)(dst.index + r));
         struct pco_volcanic_reg s =
            (src.bank == PCO_VOLCANIC_BANK_SC || src.bank == PCO_VOLCANIC_BANK_SLOT)
               ? src
               : pco_vreg(src.bank, (uint16_t)(src.index + r));
         if (!vemit_reg_copy(vc, cc, d, s, neg, abs, flr))
            return false;
      }
      if (src_is_u5)
         vc->temp_u5[dst.index] = true;
      if (track_temp_copy) {
         vc->temp_copy_of[dst.index].valid = true;
         vc->temp_copy_of[dst.index].src = src.index;
         vc->temp_copy_of[dst.index].cc = cc;
      }
      if (has_copied_const && dst.index < ARRAY_SIZE(vc->temp_const)) {
         vssbo_invalidate_instr_dests(vc, instr);
         vc->temp_const[dst.index].valid = true;
         vc->temp_const[dst.index].val = copied_const;
         return true;
      }
      if (rpt == 1U && !neg && !abs && !flr && !has_end &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          src.bank == PCO_VOLCANIC_BANK_SH &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          dst.index < ARRAY_SIZE(vc->temp_from_sh)) {
         vssbo_invalidate_instr_dests(vc, instr);
         vc->temp_from_sh[dst.index] = (struct vsh_copy){
            .valid = true,
            .sh_idx = src.index,
         };
         return true;
      }
      break;
   }

   case PCO_OP_MBYP2: {
      struct pco_volcanic_reg dst[2], src[2];
      for (unsigned k = 0; k < 2; ++k) {
         if (!vmap_ref(vc, instr->dest[k], &dst[k]) ||
             !vmap_ref(vc, instr->src[k], &src[k]))
            return false;
      }
      if (!vreg_overlap(dst[0], 1, src[1], 1)) {
         for (unsigned k = 0; k < 2; ++k) {
            if (!vemit_reg_copy(vc, cc, dst[k], src[k], instr->src[k].neg,
                                instr->src[k].abs, instr->src[k].flr))
               return false;
         }
      } else if (!vreg_overlap(dst[1], 1, src[0], 1)) {
         for (int k = 1; k >= 0; --k) {
            if (!vemit_reg_copy(vc, cc, dst[k], src[k], instr->src[k].neg,
                                instr->src[k].abs, instr->src[k].flr))
               return false;
         }
      } else {
         struct pco_volcanic_reg scratch;
         if (!vemit_alloc_scratch_temp(vc, &scratch) ||
             !vemit_reg_copy(vc, cc, scratch, src[1], instr->src[1].neg,
                             instr->src[1].abs, instr->src[1].flr) ||
             !vemit_reg_copy(vc, cc, dst[0], src[0], instr->src[0].neg,
                             instr->src[0].abs, instr->src[0].flr) ||
             !vemit_reg_copy(vc, cc, dst[1], scratch, false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL: {
      const bool mul = instr->op == PCO_OP_PACK_HALF_MUL;
      const unsigned stride = mul ? 2 : 1;
      struct pco_volcanic_reg dst, src[4];
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      bool overlap[2] = { false, false };
      for (unsigned i = 0; i < 2 * stride; ++i) {
         if (!vmap_ref(vc, instr->src[i], &src[i]) ||
             !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &src[i]))
            return false;
         overlap[i / stride] |= vreg_overlap(dst, 1, src[i], 1);
      }

      struct pco_volcanic_reg packed = dst;
      uint32_t slot;
      if ((!vslot_encode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges), dst, &slot) ||
           (overlap[0] && overlap[1])) &&
          !vemit_alloc_scratch_temp(vc, &packed))
         return false;

      /* The destination may reuse a dying source. Convert that half first,
       * before the other partial write changes the source's float bits.
       */
      unsigned first = vreg_overlap(dst, 1, packed, 1) && overlap[1];
      struct pco_volcanic_fop f = {
         .op = mul ? PCO_VOLCANIC_FOP_FMUL : PCO_VOLCANIC_FOP_FMOV,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .fence_wait = 0U,
         .dst0 = packed,
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .rtz = pco_instr_get_roundzero(instr),
      };
      for (unsigned i = 0; i < 2; ++i) {
         unsigned half = first ^ i;
         if (mul) {
            f.src0 = src[2 * half];
            f.src1 = src[2 * half + 1];
         } else {
            f.src2 = src[half];
         }
         f.dst0_fmt = half ? PCO_VOLCANIC_FOP_FMT_F16_HI : PCO_VOLCANIC_FOP_FMT_F16_LO;
         f.fence_wait = 0U;
         if (!vemit_fop(vc, f))
            return false;
      }
      if (!vreg_overlap(dst, 1, packed, 1) &&
          !vemit_reg_copy(vc, cc, dst, packed, false, false, false))
         return false;
      break;
   }

   case PCO_OP_PCK:
   case PCO_OP_UNPCK: {
      bool is_unpack = (instr->op == PCO_OP_UNPCK);
      enum pco_pck_fmt pck_fmt = pco_instr_get_pck_fmt(instr);
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;

      /* Native 1-instruction Volcanic ISA_FOP.FMOV for scalar F16<->F32 casts. */
      if (pck_fmt == PCO_PCK_FMT_F16F16 &&
          pco_ref_get_chans(instr->dest[0]) == 1U &&
          pco_ref_get_chans(instr->src[0]) == 1U) {
         uint32_t dummy;
         if (!vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), src, &dummy)) {
            struct pco_volcanic_reg tmp;
            if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                !vemit_reg_copy(vc, cc, tmp, src, false, false, false))
               return false;
            src = tmp;
         }
         struct pco_volcanic_reg fop_dst = dst;
         bool stage_dst = !vslot_encode(fop_dst0_ranges,
                                        ARRAY_SIZE(fop_dst0_ranges), dst, &dummy);
         if (stage_dst && !vemit_alloc_scratch_temp(vc, &fop_dst))
            return false;

         struct pco_volcanic_fop f = {
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = fop_dst,
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = src,
            .dst0_fmt = is_unpack ? PCO_VOLCANIC_FOP_FMT_F32
                                  : PCO_VOLCANIC_FOP_FMT_F16_LO,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = !is_unpack ? PCO_VOLCANIC_FOP_FMT_F32 :
               instr->src[0].elem == PCO_ELEM_E1 ? PCO_VOLCANIC_FOP_FMT_F16_HI
                                                : PCO_VOLCANIC_FOP_FMT_F16_LO,
            .rtz = !is_unpack && pco_instr_get_roundzero(instr),
         };
         if (!vemit_fop(vc, f))
            return false;
         if (stage_dst && !vemit_reg_copy(vc, cc, dst, fop_dst, false, false, false))
            return false;
         break;
      }

      if (!is_unpack && pck_fmt == PCO_PCK_FMT_COV) {
         if (!vemit_pck_cov(vc, cc, dst, src))
            return false;
         break;
      }

      uint16_t conv_fmt = 0;
      if (!vmap_pck_conv_fmt(pck_fmt,
                             pco_instr_get_scale(instr),
                             pco_instr_get_roundzero(instr),
                             is_unpack,
                             &conv_fmt)) {
         mesa_loge("pco-volcanic: unsupported %s pck_fmt=%u scale=%u rtz=%u",
                   is_unpack ? "unpck" : "pck",
                   (unsigned)pck_fmt,
                   pco_instr_get_scale(instr),
                   pco_instr_get_roundzero(instr));
         return false;
      }
      if (src.bank == PCO_VOLCANIC_BANK_POUT &&
          !vemit_stage_pout_read(vc, &src))
         return false;
      uint32_t dummy;
      if (conv_fmt == 0) {
         if (!vemit_reg_copy(vc, cc, dst, src, false, false, false))
            return false;
         break;
      }
      if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), src, &dummy)) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_reg_copy(vc, cc, tmp, src, false, false, false))
            return false;
         src = tmp;
      }
      struct pco_volcanic_reg mov_dst = dst;
      bool stage_dst = !vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges),
                                     dst, &dummy);
      if (stage_dst) {
         if (is_unpack || pco_ref_get_chans(instr->dest[0]) != 1U ||
             !vemit_alloc_scratch_temp(vc, &mov_dst)) {
            mesa_loge("pco-volcanic: %s invalid dst bank=%u idx=%u chans=%u",
                      is_unpack ? "unpck" : "pck",
                      (unsigned)dst.bank, dst.index,
                      pco_ref_get_chans(instr->dest[0]));
            return false;
         }
      }
      unsigned count = vpck_fmt_chan_count(pck_fmt);
      const unsigned data_chans = is_unpack ? pco_ref_get_chans(instr->dest[0])
                                            : pco_ref_get_chans(instr->src[0]);
      if (is_unpack && pco_instr_has_rpt(instr) && rpt > 0U && rpt < count)
         count = (uint16_t)rpt;
      if (data_chans < count)
         count = data_chans;
      if (is_unpack && pck_fmt == PCO_PCK_FMT_S8888 && rpt == 4 &&
          pco_ref_get_chans(instr->dest[0]) == 4) {
         count = 4;
         conv_fmt = pco_instr_get_scale(instr) ? 78 : 70;
      } else if (is_unpack && pck_fmt == PCO_PCK_FMT_F16F16) {
         count = pco_ref_get_chans(instr->dest[0]);
      }
      unsigned src_count = is_unpack ? pco_ref_get_chans(instr->src[0]) : count;
      unsigned dst_count = is_unpack ? count : 1U;
      if (!vemit_mov_convert_ex(vc, cc, mov_dst, src, conv_fmt, count,
                                src_count, dst_count))
         return false;
      if (stage_dst &&
          !vemit_reg_copy(vc, cc, dst, mov_dst, false, false, false))
         return false;
      break;
   }

   case PCO_OP_PCK_PROG: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      const bool scale = pco_instr_get_scale(instr);
      const bool rtz = pco_instr_get_roundzero(instr);
      const unsigned src_chans = pco_ref_get_chans(instr->src[0]);
      const unsigned dst_chans = pco_ref_get_chans(instr->dest[0]);

      if (!vslot_encode(mov_src_ranges, ARRAY_SIZE(mov_src_ranges), src, &(uint32_t){ 0 })) {
         if (src_chans > 1U) {
            mesa_loge("pco-volcanic: pck.prog multi-chans src invalid bank=%u idx=%u",
                      (unsigned)src.bank, src.index);
            return false;
         }
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_reg_copy(vc, cc, tmp, src, false, false, false))
            return false;
         src = tmp;
      }

      struct pco_volcanic_reg mov_dst = dst;
      bool stage_dst =
         !vslot_encode(mov_dst_ranges, ARRAY_SIZE(mov_dst_ranges), dst, &(uint32_t){ 0 });
      if (stage_dst && !vemit_alloc_scratch_temp(vc, &mov_dst))
         return false;

      uint32_t const_fmt = 0U;
      if (vresolve_pck_prog_const_u32(vc, instr, instr->src[1], &const_fmt)) {
         if (const_fmt == PVR_PCK_FORMAT_INVALID) {
            unsigned copy_chans = MIN2(src_chans, dst_chans);
            for (unsigned c = 0U; c < copy_chans; c++) {
               struct pco_volcanic_reg d =
                  pco_vreg(dst.bank, (uint16_t)(dst.index + c));
               struct pco_volcanic_reg s =
                  pco_vreg(src.bank, (uint16_t)(src.index + c));
               if (!vemit_reg_copy(vc, cc, d, s, false, false, false))
                  return false;
            }
            break;
         }
         enum pco_pck_fmt pck_fmt;
         uint16_t conv_fmt = 0U;
         if (!vmap_pck_prog_fmt(const_fmt, &pck_fmt) ||
             !vmap_pck_conv_fmt(pck_fmt, scale, rtz, false, &conv_fmt)) {
            mesa_loge("pco-volcanic: unsupported pck.prog format %u", const_fmt);
            return false;
         }
         const unsigned count = MIN2(vpck_fmt_chan_count(pck_fmt), src_chans);
         if (!vemit_mov_convert_ex(vc, cc, mov_dst, src, conv_fmt, count,
                                   count, 1U))
            return false;
         if (stage_dst &&
             !vemit_reg_copy(vc, cc, dst, mov_dst, false, false, false))
            return false;
         break;
      }

      /* Dynamic format dispatch across all 8 PCO_PCK_FORMAT_* values. */
      if (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK) {
         mesa_loge("pco-volcanic: predicated dynamic pck.prog unsupported");
         return false;
      }
      struct pco_volcanic_reg fmt_reg;
      if (!vmap_ref(vc, instr->src[1], &fmt_reg))
         return false;
      if (vreg_overlap(src, src_chans, mov_dst, 1U) ||
          vreg_overlap(fmt_reg, 1U, mov_dst, 1U)) {
         stage_dst = true;
         if (!vemit_alloc_scratch_temp(vc, &mov_dst))
            return false;
      }
      if (!vemit_stage_src(vc, cc, int_src01_ranges,
                           ARRAY_SIZE(int_src01_ranges), &fmt_reg))
         return false;
      if (!vemit_reg_copy(vc, cc, mov_dst, src, false, false, false))
         return false;

      static const enum pco_pck_format prog_fmts[] = {
         PCO_PCK_FORMAT_U8888,
         PCO_PCK_FORMAT_S8888,
         PCO_PCK_FORMAT_F111110,
         PCO_PCK_FORMAT_U1010102,
         PCO_PCK_FORMAT_S1010102,
         PCO_PCK_FORMAT_F16F16,
         PCO_PCK_FORMAT_U1616,
         PCO_PCK_FORMAT_S1616,
      };
      for (unsigned fi = 0U; fi < ARRAY_SIZE(prog_fmts); fi++) {
         enum pco_pck_fmt pck_fmt;
         uint16_t conv_fmt = 0U;
         if (!vmap_pck_prog_fmt(prog_fmts[fi], &pck_fmt) ||
             !vmap_pck_conv_fmt(pck_fmt, scale, rtz, false, &conv_fmt))
            return false;
         const unsigned count = MIN2(vpck_fmt_chan_count(pck_fmt), src_chans);
         struct pco_volcanic_reg imm_reg;
         if (!vemit_const_u32(vc, (uint32_t)prog_fmts[fi], &imm_reg))
            return false;
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_EQUAL, fmt_reg, false, false,
                                  imm_reg, false, false))
            return false;
         if (!vemit_mov_convert_ex(vc, PCO_VOLCANIC_CC_P0, mov_dst, src,
                                   conv_fmt, count, count, 1U))
            return false;
      }
      if (stage_dst &&
          !vemit_reg_copy(vc, cc, dst, mov_dst, false, false, false))
         return false;
      break;
   }

   case PCO_OP_FNEG:
   case PCO_OP_FABS: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      bool neg = (instr->op == PCO_OP_FNEG) ^ instr->src[0].neg;
      bool abs = (instr->op == PCO_OP_FABS) || instr->src[0].abs;
      bool flr = instr->src[0].flr;
      if (!vemit_reg_copy(vc, cc, dst, src, neg, abs, flr))
         return false;
      break;
   }

   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD: {
      bool packed = instr->op == PCO_OP_PACKED_FADD ||
                    instr->op == PCO_OP_PACKED_FMUL ||
                    instr->op == PCO_OP_PACKED_FMAD;
      bool half_add = instr->op == PCO_OP_FADD_HALF;
      enum pco_volcanic_fop_op fop =
         instr->op == PCO_OP_FADD || instr->op == PCO_OP_PACKED_FADD || half_add
            ? PCO_VOLCANIC_FOP_FADD :
         instr->op == PCO_OP_FMUL || instr->op == PCO_OP_PACKED_FMUL
            ? PCO_VOLCANIC_FOP_FMUL : PCO_VOLCANIC_FOP_FMAD;
      struct pco_volcanic_reg dst, s0, s1, s2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      const enum pco_volcanic_fop_fmt formats[] = {
         PCO_VOLCANIC_FOP_FMT_F32, PCO_VOLCANIC_FOP_FMT_F16_LO,
         PCO_VOLCANIC_FOP_FMT_F16_HI, PCO_VOLCANIC_FOP_FMT_F16X2,
      };
      unsigned f16_srcs = packed || half_add || instr->op == PCO_OP_FMAD
         ? pco_instr_get_f16_srcs(instr) : 0;
      enum pco_volcanic_fop_fmt fmt0 = formats[f16_srcs & 3U];
      enum pco_volcanic_fop_fmt fmt1 = formats[(f16_srcs >> 2) & 3U];
      enum pco_volcanic_fop_fmt fmt2 = formats[(f16_srcs >> 4) & 3U];
      bool s0_neg = instr->src[0].neg, s0_abs = instr->src[0].abs, s0_flr = instr->src[0].flr;
      bool s1_neg = instr->src[1].neg, s1_abs = instr->src[1].abs, s1_flr = instr->src[1].flr;
      bool s2_neg = false, s2_abs = false, s2_flr = false;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_fop_alu_ref(vc, cc, instr->src[0], true, &s0, &fmt0,
                            &s0_neg, &s0_abs, &s0_flr))
         return false;

      if (fop == PCO_VOLCANIC_FOP_FADD) {
         fmt2 = fmt1;
         fmt1 = PCO_VOLCANIC_FOP_FMT_F32;
         s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
         s2_neg = s1_neg; s2_abs = s1_abs; s2_flr = s1_flr;
         if (!vmap_fop_alu_ref_avoid(vc, cc, instr->src[1], true, s0,
                                     pco_vreg_none(), &s2, &fmt2,
                                     &s2_neg, &s2_abs, &s2_flr))
            return false;
         /* Belt-and-suspenders: fadd(flr(x), -0.0) lowers to a single FOP.FMOV.flr. */
         if (!packed && !half_add && !pco_instr_get_sat(instr) &&
             s0_flr && !s2_neg && !s2_abs && !s2_flr &&
             fmt0 == PCO_VOLCANIC_FOP_FMT_F32 &&
             s2.bank == PCO_VOLCANIC_BANK_SC && s2.index == 14U) {
            if (!vemit_reg_copy(vc, cc, dst, s0, s0_neg, s0_abs, true))
               return false;
            break;
         }
      } else {
         const bool s1_can_flip_s0 = !packed && !s0_abs && !s0_flr &&
                                     fmt0 != PCO_VOLCANIC_FOP_FMT_F16X2 &&
                                     fmt1 != PCO_VOLCANIC_FOP_FMT_F16X2;
         if (!vmap_fop_alu_ref_avoid(vc, cc, instr->src[1], s1_can_flip_s0, s0,
                                     pco_vreg_none(), &s1, &fmt1,
                                     &s1_neg, &s1_abs, &s1_flr))
            return false;
         if (fop == PCO_VOLCANIC_FOP_FMAD) {
            s2_neg = instr->src[2].neg; s2_abs = instr->src[2].abs; s2_flr = instr->src[2].flr;
            if (!vmap_fop_alu_ref_avoid(vc, cc, instr->src[2], true, s0, s1,
                                        &s2, &fmt2,
                                        &s2_neg, &s2_abs, &s2_flr))
               return false;
         }
         /* Commute FMUL/FMAD (s0, s1) when s1 carries .abs so it uses native
          * hardware src0_abs instead of staging through a 4-dw BIT mask.
          */
         if (s1_abs && !s1_flr && s1_can_flip_s0) {
            SWAP(s0, s1);
            SWAP(fmt0, fmt1);
            s0_abs = true;
            s0_neg = (s0_neg != s1_neg);
            s1_abs = false;
            s1_neg = false;
         } else if (s1_neg && !s1_abs && !s1_flr && s1_can_flip_s0) {
            s0_neg = !s0_neg;
            s1_neg = false;
         }
         if (s1_flr) {
            if (!vemit_stage_floor(vc, cc, &s1, &fmt1, s1_neg, s1_abs))
               return false;
         } else if (s1_neg || s1_abs) {
            struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
            if (!vemit_reg_copy(vc, cc, tmp, s1, s1_neg, s1_abs, false))
               return false;
            s1 = tmp;
         }
      }
      if (s2_flr) {
         if (!vemit_stage_floor(vc, cc, &s2, &fmt2, s2_neg, s2_abs))
            return false;
         s2_neg = s2_abs = false;
      }
      if (s0_flr) {
         struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, tmp, s0, s0_neg, s0_abs, true))
            return false;
         s0 = tmp;
         s0_neg = false;
         s0_abs = false;
      }
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s1) ||
          !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s2))
         return false;

      /* Verified on DXT-48-1536 (CSF5) and CXTP-48-1536 (CSF4): with dst0_fmt=F32, src0_fmt=F16X2,
       * src1_fmt=F16X2, src2_fmt=F32 (f16_srcs=0x0f), FOP.FMAD computes
       * f32_rn_ftz(src0.lo * src1.lo + f32_rn_ftz(src0.hi * src1.hi + src2))
       * with canonical qNaN 0x7fc00000. src0_neg negates only .lo, whereas
       * src0_abs applies to both lanes; src2_neg/src2_abs/sat apply normally.
       */
      struct pco_volcanic_fop f = {
         .op = fop,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .dst0_fmt = packed ? PCO_VOLCANIC_FOP_FMT_F16X2 : PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = fmt0,
         .src1_fmt = fmt1,
         .src2_fmt = fmt2,
         .rtz = packed && pco_instr_get_roundzero(instr),
         .sat = !packed && !half_add && pco_instr_get_sat(instr),
         .src0_neg = s0_neg,
         .src0_abs = s0_abs,
         .src0_flr = false,
         .src2_neg = s2_neg,
         .src2_abs = s2_abs,
         .src2_flr = false,
      };
      if (!vemit_fop(vc, f))
         return false;
      break;
   }

   case PCO_OP_QUAD_SWAP_X:
   case PCO_OP_QUAD_SWAP_Y:
   case PCO_OP_FDSX:
   case PCO_OP_FDSXF:
   case PCO_OP_FDSY:
   case PCO_OP_FDSYF: {
      if (instr->dest[0].bits != PCO_BITS_32 || instr->src[0].bits != PCO_BITS_32)
         return false;
      struct pco_volcanic_reg dst, s0;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;
      /* Materialize source modifiers or any non-{TEMP,VI,SH,SC} source (including
       * INTERNAL, SLOT, and SR) into a TEMP so hardware quad-derivative exchange
       * never consumes an INTERNAL/SLOT register even after generic staging.
       */
      if (instr->src[0].neg || instr->src[0].abs ||
          (s0.bank != PCO_VOLCANIC_BANK_TEMP &&
           s0.bank != PCO_VOLCANIC_BANK_VI &&
           s0.bank != PCO_VOLCANIC_BANK_SH &&
           s0.bank != PCO_VOLCANIC_BANK_SC)) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_reg_copy(vc, cc, tmp, s0, instr->src[0].neg,
                             instr->src[0].abs, false))
            return false;
         s0 = tmp;
      }
      if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &s0))
         return false;
      if (s0.bank == PCO_VOLCANIC_BANK_INTERNAL ||
          s0.bank == PCO_VOLCANIC_BANK_SLOT)
         return false;
      /* Volcanic ISA_FOP op 3/4 compute fine X/Y quad derivatives from src0
       * (op 5/6 are quad-swap X/Y). Fine precision satisfies both coarse and
       * fine SPIR-V/GLSL derivative requirements.
       */
      const enum pco_volcanic_fop_op fop =
         instr->op == PCO_OP_QUAD_SWAP_X ? PCO_VOLCANIC_FOP_QUAD_SWAP_X :
         instr->op == PCO_OP_QUAD_SWAP_Y ? PCO_VOLCANIC_FOP_QUAD_SWAP_Y :
         (instr->op == PCO_OP_FDSX || instr->op == PCO_OP_FDSXF)
            ? PCO_VOLCANIC_FOP_FDSX_FINE
            : PCO_VOLCANIC_FOP_FDSY_FINE;
      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      struct pco_volcanic_fop f = {
         .op = fop,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = sc0,
         .src2 = sc0,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      if (!vemit_fop(vc, f))
         return false;
      break;
   }

   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FCEIL: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &src))
         return false;

      if (instr->op == PCO_OP_FFRC) {
         if (instr->dest[0].bits != PCO_BITS_32 || instr->src[0].bits != PCO_BITS_32)
            return false;
         if (instr->src[0].neg || instr->src[0].abs || instr->src[0].flr) {
            struct pco_volcanic_reg tmp;
            if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                !vemit_reg_copy(vc, cc, tmp, src, instr->src[0].neg,
                                instr->src[0].abs, instr->src[0].flr))
               return false;
            src = tmp;
         }
         if (!vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &src))
            return false;
         const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
         struct pco_volcanic_fop f = {
            .op = PCO_VOLCANIC_FOP_FFRC,
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = dst,
            .dst1 = pco_vreg_none(),
            .src0 = src,
            .src1 = sc0,
            .src2 = sc0,
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         };
         if (!vemit_fop(vc, f))
            return false;
      } else if (instr->op == PCO_OP_FFLR) {
         if (!vemit_reg_copy(vc, cc, dst, src, instr->src[0].neg,
                             instr->src[0].abs, true))
            return false;
      } else {
         /* ceil(x) = -floor(-x). Keep the sign changes separate from
          * FMOV.src2_flr so the modifier order is unambiguous.
          */
         struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, tmp, src, !instr->src[0].neg,
                             instr->src[0].abs, false) ||
             !vemit_reg_copy(vc, cc, tmp, tmp, false, false, true) ||
             !vemit_reg_copy(vc, cc, dst, tmp, true, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FEXP:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS: {
      const bool is_trig = (instr->op == PCO_OP_FSIN || instr->op == PCO_OP_FCOS);
      enum pco_volcanic_af32_op aop =
         instr->op == PCO_OP_FRCP ? PCO_VOLCANIC_AF32_FRCP :
         instr->op == PCO_OP_FRSQ ? PCO_VOLCANIC_AF32_FRSQ :
         instr->op == PCO_OP_FSQRT ? PCO_VOLCANIC_AF32_FSQRT :
         instr->op == PCO_OP_FEXP ? PCO_VOLCANIC_AF32_FEXP :
         instr->op == PCO_OP_FSIN ? PCO_VOLCANIC_AF32_FSIN :
         instr->op == PCO_OP_FCOS ? PCO_VOLCANIC_AF32_FCOS :
                                    PCO_VOLCANIC_AF32_FLOG;
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &src))
         return false;
      bool src_abs = instr->src[0].abs;
      bool src_neg = instr->src[0].neg;
      /* Hardware BRN73233 ([V-PROBE:af32_sin_abs..af32_cos_neg] [V-HW:hw_af32_trig]):
       * AF32 FSIN/FCOS guard against folding abs/neg modifiers directly.
       */
      if (is_trig && (src_abs || src_neg)) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_reg_copy(vc, cc, tmp, src, src_neg, src_abs, false))
            return false;
         src = tmp;
         src_abs = false;
         src_neg = false;
      }
      /* Stage SH directly into scratch TEMP via 1-pkt FOP.FMOV (folding any
       * abs/neg) instead of 2-pkt INT+BIT bitwise copy when FP32 denormal
       * preservation is not requested.
       */
      if (src.bank == PCO_VOLCANIC_BANK_SH &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          (!vc->shader->nir ||
           !(vc->shader->nir->info.float_controls_execution_mode &
             FLOAT_CONTROLS_DENORM_PRESERVE_FP32))) {
         struct pco_volcanic_reg tmp;
         if (!vemit_alloc_scratch_temp(vc, &tmp) ||
             !vemit_fmov_raw(vc, cc, tmp, src, src_neg, src_abs, false))
            return false;
         src = tmp;
         src_abs = false;
         src_neg = false;
      }
      if (!vemit_stage_src(vc, cc, af32_reg_ranges, ARRAY_SIZE(af32_reg_ranges), &src))
         return false;
      struct pco_volcanic_af32 a = {
         .op = aop,
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .dst = dst,
         .src = src,
         .dst_fmt = PCO_VOLCANIC_AF32_DST_F32,
         .src_abs = src_abs,
         .src_neg = src_neg,
      };
      if (!vemit_af32(vc, a))
         return false;
      break;
   }

   case PCO_OP_FRED: {
      /* Volcanic trig lowering for Rogue's 4-op trans_trig sequence:
       *   fred(PART_A) -> fred(PART_B) -> fsinc -> psel_trig
       * PART_A forwards src[0] if dest[1] is present; PART_B computes exact
       * sin(x) (SIN) or cos(x) (COS) via range reduction to [-pi/2, pi/2] +
       * degree-9 Horner odd polynomial (< 3.5e-6 error) into dest[0].
       */
      if (pco_instr_get_fred_part(instr) == PCO_FRED_PART_A) {
         struct pco_volcanic_reg d1, s0;
         if (!vmap_ref(vc, instr->dest[1], &d1) ||
             !vmap_ref(vc, instr->src[0], &s0))
            return false;
         if (d1.bank != PCO_VOLCANIC_BANK_NONE) {
            if (!vemit_reg_copy(vc, cc, d1, s0,
                                instr->src[0].neg, instr->src[0].abs, false))
               return false;
         }
         break;
      }

      struct pco_volcanic_reg d0, s0;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;
      if (d0.bank == PCO_VOLCANIC_BANK_NONE)
         break;

      struct pco_volcanic_reg t[8];
      if (!vemit_get_mul64_temps(vc, t))
         return false;
      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      const struct pco_volcanic_reg sc_half = pco_vreg(PCO_VOLCANIC_BANK_SC, 42);
      const struct pco_volcanic_reg sc_one = pco_vreg(PCO_VOLCANIC_BANK_SC, 1);

      /* t[0] = x (plus pi/2 for COS). */
      if (!vemit_fmov_raw(vc, cc, t[0], s0,
                          instr->src[0].neg, instr->src[0].abs, false))
         return false;
      if (pco_instr_get_fred_type(instr) == PCO_FRED_TYPE_COS) {
         struct pco_volcanic_reg c_pi2;
         if (!vemit_const_u32(vc, 0x3fc90fdbU, &c_pi2)) /* +pi/2 */
            return false;
         struct pco_volcanic_fop f_shift = {
            .op = PCO_VOLCANIC_FOP_FADD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = t[0], .dst1 = pco_vreg_none(),
            .src0 = t[0], .src1 = sc0, .src2 = c_pi2,
            .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
            .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         };
         if (!vemit_fop(vc, f_shift))
            return false;
      }

      /* k = floor(x * (1/(2*pi)) + 0.5f) in t[1]; r = x - k * (2*pi) in t[1]. */
      struct pco_volcanic_reg c_inv2pi, c_neg2pi;
      if (!vemit_const_u32(vc, 0x3e22f983U, &c_inv2pi)) /* 1/(2*pi) */
         return false;
      struct pco_volcanic_fop f_kpre = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[1], .dst1 = pco_vreg_none(),
         .src0 = t[0], .src1 = c_inv2pi, .src2 = sc_half,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      struct pco_volcanic_fop f_kflr = {
         .op = PCO_VOLCANIC_FOP_FADD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[1], .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = sc0, .src2 = sc0,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_flr = true,
      };
      if (!vemit_fop(vc, f_kpre) || !vemit_fop(vc, f_kflr))
         return false;
      if (!vemit_const_u32(vc, 0xc0c90fdbU, &c_neg2pi)) /* -2*pi */
         return false;
      struct pco_volcanic_fop f_red = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[1], .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = c_neg2pi, .src2 = t[0],
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      if (!vemit_fop(vc, f_red))
         return false;

      /* Fold r in [-pi, pi] into y in [-pi/2, pi/2]:
       *   if (r > +pi/2) y = +pi - r;
       *   if (r < -pi/2) y = -pi - r;
       */
      struct pco_volcanic_reg c_pi2, c_pi;
      if (!vemit_const_u32(vc, 0x3fc90fdbU, &c_pi2) ||
          !vemit_const_u32(vc, 0x40490fdbU, &c_pi))
         return false;
      struct pco_volcanic_fop f_hi_fold = {
         .op = PCO_VOLCANIC_FOP_FADD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[2], .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = sc0, .src2 = c_pi,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_neg = true,
      };
      if (!vemit_fop(vc, f_hi_fold) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                               PCO_TST_OP_MAIN_GREATER, t[1], false, false,
                               c_pi2, false, false) ||
          !vemit_cps(vc, cc, t[1], t[2], t[1]))
         return false;

      struct pco_volcanic_reg c_npi2, c_npi;
      if (!vemit_const_u32(vc, 0xbfc90fdbU, &c_npi2) ||
          !vemit_const_u32(vc, 0xc0490fdbU, &c_npi))
         return false;
      struct pco_volcanic_fop f_lo_fold = {
         .op = PCO_VOLCANIC_FOP_FADD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[2], .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = sc0, .src2 = c_npi,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_neg = true,
      };
      if (!vemit_fop(vc, f_lo_fold) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                               PCO_TST_OP_MAIN_LESS, t[1], false, false,
                               c_npi2, false, false) ||
          !vemit_cps(vc, cc, t[1], t[2], t[1]))
         return false;

      /* Degree-9 Horner sin(y) = y * (1 + y^2*(-1/6 + y^2*(1/120 + y^2*(-1/5040 + y^2*(1/362880))))). */
      struct pco_volcanic_fop f_y2 = {
         .op = PCO_VOLCANIC_FOP_FMUL, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[2], .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = t[1], .src2 = sc0,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      if (!vemit_fop(vc, f_y2))
         return false;

      struct pco_volcanic_reg c9, c7;
      if (!vemit_const_u32(vc, 0x3638ef1dU, &c9) || /* +1/362880 */
          !vemit_const_u32(vc, 0xb9500d01U, &c7))   /* -1/5040 */
         return false;
      struct pco_volcanic_fop f_h1 = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[3], .dst1 = pco_vreg_none(),
         .src0 = t[2], .src1 = c9, .src2 = c7,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      if (!vemit_fop(vc, f_h1))
         return false;

      struct pco_volcanic_reg c5, c3;
      if (!vemit_const_u32(vc, 0x3c088889U, &c5) || /* +1/120 */
          !vemit_const_u32(vc, 0xbe2aaaabU, &c3))   /* -1/6 */
         return false;
      struct pco_volcanic_fop f_h2 = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[3], .dst1 = pco_vreg_none(),
         .src0 = t[3], .src1 = t[2], .src2 = c5,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      struct pco_volcanic_fop f_h3 = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[3], .dst1 = pco_vreg_none(),
         .src0 = t[3], .src1 = t[2], .src2 = c3,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      struct pco_volcanic_fop f_h4 = {
         .op = PCO_VOLCANIC_FOP_FMAD, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = t[3], .dst1 = pco_vreg_none(),
         .src0 = t[3], .src1 = t[2], .src2 = sc_one,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      struct pco_volcanic_fop f_out = {
         .op = PCO_VOLCANIC_FOP_FMUL, .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
         .dst0 = d0, .dst1 = pco_vreg_none(),
         .src0 = t[1], .src1 = t[3], .src2 = sc0,
         .dst0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src0_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src1_fmt = PCO_VOLCANIC_FOP_FMT_F32,
         .src2_fmt = PCO_VOLCANIC_FOP_FMT_F32,
      };
      if (!vemit_fop(vc, f_h2) || !vemit_fop(vc, f_h3) ||
          !vemit_fop(vc, f_h4) || !vemit_fop(vc, f_out))
         return false;
      break;
   }

   case PCO_OP_FSINC:
   case PCO_OP_PSEL_TRIG: {
      /* fsinc has 2 dests (val, p0) and 1 src (src[0]);
       * psel_trig has 1 dest (val) and 3 srcs (p0, trig_val, fred_val).
       */
      struct pco_volcanic_reg dst, src;
      const pco_ref src_ref =
         (instr->op == PCO_OP_FSINC) ? instr->src[0] : instr->src[1];
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, src_ref, &src))
         return false;
      if (!vemit_reg_copy(vc, cc, dst, src, false, false, false))
         return false;
      break;
   }

   case PCO_OP_FSIGN: {
      struct pco_volcanic_reg dst, s0;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;
      struct pco_volcanic_reg t[8];
      if (!vemit_get_mul64_temps(vc, t))
         return false;
      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      const struct pco_volcanic_reg sc_p1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1);
      const struct pco_volcanic_reg sc_m1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 58);
      if (!vemit_fmov_raw(vc, cc, t[0], s0,
                          instr->src[0].neg, instr->src[0].abs, false) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                               PCO_TST_OP_MAIN_GREATER, t[0], false, false,
                               sc0, false, false) ||
          !vemit_cps(vc, cc, t[1], sc_p1, sc0) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_F32,
                               PCO_TST_OP_MAIN_LESS, t[0], false, false,
                               sc0, false, false) ||
          !vemit_cps(vc, cc, dst, sc_m1, t[1]))
         return false;
      break;
   }

   case PCO_OP_ISIGN: {
      struct pco_volcanic_reg dst, s0;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;
      struct pco_volcanic_reg t[8];
      if (!vemit_get_mul64_temps(vc, t))
         return false;
      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      const struct pco_volcanic_reg sc_p1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 33);
      const struct pco_volcanic_reg sc_m1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 36);
      if (!vemit_copy_u32_to_temp(vc, cc, t[0], s0,
                                  instr->src[0].neg, instr->src[0].abs) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_S32,
                               PCO_TST_OP_MAIN_GREATER, t[0], false, false,
                               sc0, false, false) ||
          !vemit_cps(vc, cc, t[1], sc_p1, sc0) ||
          !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_S32,
                               PCO_TST_OP_MAIN_LESS, t[0], false, false,
                               sc0, false, false) ||
          !vemit_cps(vc, cc, dst, sc_m1, t[1]))
         return false;
      break;
   }

   case PCO_OP_UADD_SAT: {
      struct pco_volcanic_reg d0, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      if (instr->src[0].neg && vc->shader->stage == MESA_SHADER_COMPUTE) {
         if (!vemit_int_add_mod(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d0,
                                s0, true, instr->src[0].abs, s1, false, false, true))
            return false;
         break;
      }
      struct pco_volcanic_reg t[8];
      if (!vemit_get_mul64_temps(vc, t) ||
          !vemit_copy_u32_to_temp(vc, cc, t[0], s0, false, false) ||
          !vemit_copy_u32_to_temp(vc, cc, t[1], s1, false, false) ||
          !vemit_copy_u32_to_temp(vc, cc, t[3], s2, false, false))
         return false;
      if (instr->src[0].neg) {
         if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_S32, t[2],
                            t[1], false, false, t[0], true, false) ||
             !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, t[1], false, false,
                                  t[0], false, false))
            return false;
      } else {
         if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[2],
                            t[0], false, false, t[1], false, false) ||
             !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, t[2], false, false,
                                  t[0], false, false))
            return false;
      }
      if (!vemit_cps(vc, cc, d0, t[3], t[2]))
         return false;
      break;
   }

   case PCO_OP_WOP: {
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_WOP,
          }))
         return false;
      break;
   }

   case PCO_OP_PSEL: {
      struct pco_volcanic_reg dst, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_alu_ref(vc, cc, instr->src[1], &s1) ||
          !vmap_alu_ref(vc, cc, instr->src[2], &s2))
         return false;
      if (!vemit_cps(vc, cc, dst, s1, s2))
         return false;
      break;
   }

   case PCO_OP_UADD_CARRY: {
      /* dest[0] = src0 + src1, dest[1] = carry/borrow (0 or 1). */
      struct pco_volcanic_reg d0, d1, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->dest[1], &d1) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;
      if (d0.bank == PCO_VOLCANIC_BANK_NONE &&
          d1.bank == PCO_VOLCANIC_BANK_NONE)
         break;
      if (d0.bank != PCO_VOLCANIC_BANK_NONE &&
          d1.bank != PCO_VOLCANIC_BANK_NONE &&
          d0.bank == d1.bank && d0.index == d1.index) {
         mesa_loge("pco-volcanic: uadd_carry dests alias (%u:%u)",
                   d0.bank, d0.index);
         return false;
      }
      bool is_sub = instr->src[0].neg && !instr->src[1].neg;
      struct pco_volcanic_reg lo_tmp = d0;
      bool need_copy = false;
      if ((d0.bank != PCO_VOLCANIC_BANK_NONE || !is_sub) &&
          (d0.bank != PCO_VOLCANIC_BANK_TEMP ||
           (d0.bank == s0.bank && d0.index == s0.index) ||
           (d0.bank == s1.bank && d0.index == s1.index))) {
         if (!vemit_get_even_temp_pair(vc, &lo_tmp))
            return false;
         need_copy = true;
      }
      /* For usub_with_borrow_out, compute p0 = (s1 < s0) BEFORE writing lo_tmp
       * so vemit_compare_to_p0's scratch staging cannot clobber lo_tmp; the
       * subsequent vemit_int_add does not modify p0 (pred_out_en=false).
       */
      if (d1.bank != PCO_VOLCANIC_BANK_NONE && is_sub) {
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, s1, false, false,
                                  s0, false, false))
            return false;
      }
      if ((d0.bank != PCO_VOLCANIC_BANK_NONE || !is_sub) &&
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, lo_tmp,
                         s0, instr->src[0].neg, instr->src[0].abs,
                         s1, instr->src[1].neg, instr->src[1].abs))
         return false;
      if (d1.bank != PCO_VOLCANIC_BANK_NONE) {
         if (!is_sub) {
            /* uadd_with_carry_out: s0 + s1 carries iff lo_tmp < s0 unsigned.
             * lo_tmp is guaranteed TEMP (even_temp_scratch+0 if need_copy), so
             * vemit_compare_to_p0 will not stage src0 or clobber lo_tmp.
             */
            if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                     PCO_TST_OP_MAIN_LESS, lo_tmp, false, false,
                                     s0, false, false))
               return false;
         }
         if (!vemit_cps(vc, cc, d1, pco_vreg(PCO_VOLCANIC_BANK_SC, 33), /* 1 */
                        pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
            return false;
      }
      if (need_copy && d0.bank != PCO_VOLCANIC_BANK_NONE) {
         if (!vemit_reg_copy(vc, cc, d0, lo_tmp, false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32: {
      /* Carry-in via src[2/3] not needed for standard 32-bit compute ops. */
      unsigned cin_idx = (instr->op == PCO_OP_IMADD32) ? 3U : 2U;
      if (!pco_ref_is_null(instr->src[cin_idx]))
         return false;

      bool is_signed = pco_instr_get_s(instr);
      enum pco_volcanic_int_fmt fmt =
         is_signed ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32;
      struct pco_volcanic_reg dst, s0, s1, s2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      if (instr->op == PCO_OP_IADD32) {
         if (!vemit_pco_iadd32(vc, cc, fmt, dst, instr))
            return false;
         break;
      }
      const bool allow_pool = (dst.bank != PCO_VOLCANIC_BANK_TEMP);
      if (instr->op == PCO_OP_IMADD32 &&
          !vmap_alu_ref_ex(vc, cc, instr->src[2], allow_pool, &s2))
         return false;

      /* If either multiplicand is a non-SC32 immediate hitting a U8 SC sub-byte
       * (e.g. 128 -> SC[1].b2), feed it directly into src2 (U8, elem) without
       * emitting CTRL.LIMM, while keeping at most 1 active SC port.
       */
      int b_u8_elem = -1;
      bool s0_neg = instr->src[0].neg, s0_abs = instr->src[0].abs;
      bool s1_neg = instr->src[1].neg, s1_abs = instr->src[1].abs;
      bool is_mad = (instr->op == PCO_OP_IMADD32);
      bool c_is_sc = is_mad && (s2.bank == PCO_VOLCANIC_BANK_SC);
      if (!c_is_sc) {
         for (unsigned mi = 0; mi < 2U && b_u8_elem < 0; ++mi) {
            pco_ref mref = instr->src[mi];
            uint32_t mval = 0U;
            if (vref_const_val(mref, &mval) && pco_volcanic_sc_lookup(mval) < 0) {
               uint16_t sc_i = 0U;
               uint8_t sc_e = 0U;
               if (pco_volcanic_sc_lookup_u8(mval, &sc_i, &sc_e)) {
                  struct pco_volcanic_reg other;
                  if (mi == 0U && vmap_alu_ref_ex(vc, cc, instr->src[1], allow_pool, &other) &&
                      other.bank != PCO_VOLCANIC_BANK_SC) {
                     s0 = other; s0_neg = instr->src[1].neg; s0_abs = instr->src[1].abs;
                     s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_i);
                     s1_neg = instr->src[0].neg; s1_abs = instr->src[0].abs;
                     b_u8_elem = (int)sc_e;
                  } else if (mi == 1U && vmap_alu_ref_ex(vc, cc, instr->src[0], allow_pool, &other) &&
                             other.bank != PCO_VOLCANIC_BANK_SC) {
                     s0 = other; s0_neg = instr->src[0].neg; s0_abs = instr->src[0].abs;
                     s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, sc_i);
                     s1_neg = instr->src[1].neg; s1_abs = instr->src[1].abs;
                     b_u8_elem = (int)sc_e;
                  }
               }
            }
         }
      }
      if (b_u8_elem < 0) {
         if (!vmap_alu_ref_ex(vc, cc, instr->src[0], allow_pool, &s0) ||
             !vmap_alu_ref_ex(vc, cc, instr->src[1], allow_pool, &s1))
            return false;
      }

      if (!vemit_int_mul_or_mad_ext(vc, cc, fmt, dst,
                                    s0, s0_neg, s0_abs,
                                    s1, s1_neg, s1_abs, b_u8_elem,
                                    is_mad,
                                    s2,
                                    is_mad ? instr->src[2].neg : false,
                                    is_mad ? instr->src[2].abs : false))
         return false;
      break;
   }

   case PCO_OP_IMADD64: {
      /* (dest0_lo, dest1_hi) = src0 * src1 + (src2_lo, src3_hi) [+ carry-in]. */
      if (!pco_ref_is_null(instr->src[4]))
         return false;

      bool is_signed = pco_instr_get_s(instr);
      enum pco_volcanic_int_fmt fmt =
         is_signed ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32;
      struct pco_volcanic_reg d0, d1, s0, s1, s2, s3;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->dest[1], &d1) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2) ||
          !vmap_ref(vc, instr->src[3], &s3))
         return false;

      /* Materialize any elided temp_from_sh before reading operands. */
      struct pco_volcanic_reg *srcs[4] = { &s0, &s1, &s2, &s3 };
      for (unsigned si = 0U; si < 4U; ++si) {
         if (srcs[si]->bank == PCO_VOLCANIC_BANK_TEMP &&
             srcs[si]->index < ARRAY_SIZE(vc->temp_from_sh) &&
             vc->temp_from_sh[srcs[si]->index].valid) {
            *srcs[si] = pco_vreg(PCO_VOLCANIC_BANK_SH,
                                 vc->temp_from_sh[srcs[si]->index].sh_idx);
         }
      }

      if (d0.bank == PCO_VOLCANIC_BANK_NONE && d1.bank == PCO_VOLCANIC_BANK_NONE)
         break;

      /* Folded RA register spill base. pco_ra gives it as
       * (r0, r1) = SH[spill_info] + LOCAL_ADDR_INST_NUM * SH[spill_info + 2].
       * Compute the offset into r0, with r1 as scratch, and latch spill_sh_base.
       */
      const pco_common_data *common = &vc->shader->data.common;
      const unsigned spill_base = vc->shader->data.volcanic.reserved_temps;
      if (common->spilled_temps > 0U &&
          common->spill_info.count >= 3U &&
          d0.bank == PCO_VOLCANIC_BANK_TEMP && d0.index == spill_base + 0U &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP && d1.index == spill_base + 1U &&
          s2.bank == PCO_VOLCANIC_BANK_SH &&
          s2.index == common->spill_info.start) {
         struct pco_volcanic_reg sh_stride = pco_vreg_none();
         if (vreg_is_local_addr_inst_num(s1) &&
             s0.bank == PCO_VOLCANIC_BANK_SH &&
             s0.index == common->spill_info.start + 2U) {
            sh_stride = s0;
         } else if (vreg_is_local_addr_inst_num(s0) &&
                    s1.bank == PCO_VOLCANIC_BANK_SH &&
                    s1.index == common->spill_info.start + 2U) {
            sh_stride = s1;
         }
         /* Only this computes the offset for the layout pco_ra uses. The generic
          * code below would let instances overwrite each other's slots.
          */
         if (sh_stride.bank != PCO_VOLCANIC_BANK_SH ||
             common->spilled_temps * sizeof(uint32_t) > UINT16_MAX ||
             (s2.index & 1U) != 0U ||
             s3.bank != PCO_VOLCANIC_BANK_SH ||
             s3.index != common->spill_info.start + 1U ||
             instr->src[0].neg || instr->src[0].abs ||
             instr->src[1].neg || instr->src[1].abs ||
             instr->src[2].neg || instr->src[2].abs ||
             (cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK) ||
             !vemit_spill_offset(vc, cc, d0, d1, sh_stride))
            return false;
         vssbo_invalidate_instr_dests(vc, instr);
         vc->spill_base_folded = true;
         vc->spill_sh_base = s2.index;
         return true;
      }

      /* Folded RA per-access spill address:
       * (r2, r3) = slot * 4 + (r0, r1) -> keep byte offset in r2 over spill_sh_base.
       */
      if (vc->spill_base_folded &&
          d0.bank == PCO_VOLCANIC_BANK_TEMP && d0.index == spill_base + 2U &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP && d1.index == spill_base + 3U &&
          s2.bank == PCO_VOLCANIC_BANK_TEMP && s2.index == spill_base + 0U &&
          s3.bank == PCO_VOLCANIC_BANK_TEMP && s3.index == spill_base + 1U &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[1].neg && !instr->src[1].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d0,
                                       s0, false, false, s1, false, false, -1,
                                       true, s2, false, false))
            return false;
         vssbo_invalidate_instr_dests(vc, instr);
         vc->ssbo_addr[d0.index] = (struct vssbo_addr){
            .valid = true,
            .sh_base = vc->spill_sh_base,
            .off_reg = d0.index,
            .hi_reg = d1.index,
         };
         return true;
      }

      /* Scratch/SSBO SH-base DMA fold: when (s2, s3) is an even-aligned SH
       * 64-bit base pair and (d0, d1) feeds only DMA/ADD64_32 address operands,
       * compute the 32-bit byte offset d0 = s0 * s1 directly and let hardware
       * DMA perform (sh_base + off32) natively.
       */
      uint32_t stride;
      const bool instance0 = vreg_is_local_addr_inst_num(s0);
      struct pco_volcanic_reg factor = instance0 ? s1 : s0;
      const bool scratch_stride = common->scratch_info.count >= 3 && common->scratch &&
         factor.bank == PCO_VOLCANIC_BANK_SH && factor.index == common->scratch_info.start + 2;
      const bool bounded_product = (instance0 || vreg_is_local_addr_inst_num(s1)) &&
         ((scratch_stride && common->scratch <= UINT16_MAX) ||
          (vref_const_val(instr->src[instance0 ? 1 : 0], &stride) && stride <= UINT16_MAX));
      if (bounded_product && d0.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP &&
          d0.index != d1.index &&
          d0.index < ARRAY_SIZE(vc->ssbo_addr) &&
          s2.bank == PCO_VOLCANIC_BANK_SH && (s2.index & 1U) == 0U &&
          s3.bank == PCO_VOLCANIC_BANK_SH && s3.index == s2.index + 1U &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[1].neg && !instr->src[1].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          vssbo_can_fold_add64(instr, d0.index, d1.index, 0U)) {
         struct pco_volcanic_reg m0 = s0;
         struct pco_volcanic_reg m1 = s1;
         if (vreg_is_local_addr_inst_num(m1) &&
             !(m0.bank == PCO_VOLCANIC_BANK_TEMP && m0.index == d0.index)) {
            if (!vemit_flat_inst_id(vc, cc, d0))
               return false;
            m1 = d0;
         } else if (vreg_is_local_addr_inst_num(m0) &&
                    !(m1.bank == PCO_VOLCANIC_BANK_TEMP && m1.index == d0.index)) {
            if (!vemit_flat_inst_id(vc, cc, d0))
               return false;
            m0 = d0;
         } else if (vreg_is_local_addr_inst_num(m0) ||
                    vreg_is_local_addr_inst_num(m1)) {
            goto imadd64_unfolded;
         }
         if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d0,
                                       m0, false, false, m1, false, false, -1,
                                       false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                       false, false))
            return false;
         vssbo_invalidate_instr_dests(vc, instr);
         vc->ssbo_addr[d0.index] = (struct vssbo_addr){
            .valid = true,
            .sh_base = s2.index,
            .off_reg = d0.index,
            .hi_reg = d1.index,
         };
         return true;
      }

imadd64_unfolded:
      /* Low-32-only fast path (e.g. nir_op_umul_16x16). */
      if (d1.bank == PCO_VOLCANIC_BANK_NONE &&
          !vreg_is_local_addr_inst_num(s0) &&
          !vreg_is_local_addr_inst_num(s1)) {
         bool has_add = !(s2.bank == PCO_VOLCANIC_BANK_SC && s2.index == 0U &&
                          !instr->src[2].neg && !instr->src[2].abs);
         if (!vemit_int_mul_or_mad_ext(vc, cc, fmt, d0,
                                       s0, instr->src[0].neg, instr->src[0].abs,
                                       s1, instr->src[1].neg, instr->src[1].abs,
                                       -1, has_add, s2,
                                       instr->src[2].neg, instr->src[2].abs))
            return false;
         break;
      }

      /* Exact 32x32->64-bit schoolbook multiply + 64-bit accumulate using
       * 8 dedicated scratch TEMP registers (disjoint from PCO temps).
       */
      struct pco_volcanic_reg t[8];
      if (!vemit_get_mul64_temps(vc, t))
         return false;

      if (!vemit_copy_u32_to_temp(vc, cc, t[0], s0,
                                  instr->src[0].neg, instr->src[0].abs) ||
          !vemit_copy_u32_to_temp(vc, cc, t[1], s1,
                                  instr->src[1].neg, instr->src[1].abs))
         return false;

      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      /* Split a = (t3<<16)|t2, b = (t5<<16)|t4. */
      if (!vemit_u16_lo(vc, cc, t[2], t[0]) ||
          !vemit_u16_hi(vc, cc, t[3], t[0]) ||
          !vemit_u16_lo(vc, cc, t[4], t[1]) ||
          !vemit_u16_hi(vc, cc, t[5], t[1]))
         return false;

      /* Partial products: t6=p00, t7=p01, t2=p10, t3=p11. */
      if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[6],
                                    t[2], false, false, t[4], false, false, -1,
                                    false, sc0, false, false) ||
          !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[7],
                                    t[2], false, false, t[5], false, false, -1,
                                    false, sc0, false, false) ||
          !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[2],
                                    t[3], false, false, t[4], false, false, -1,
                                    false, sc0, false, false) ||
          !vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                                    t[3], false, false, t[5], false, false, -1,
                                    false, sc0, false, false))
         return false;

      /* mid = (p00 >> 16) + (p01 & 0xffff) + (p10 & 0xffff) in t4 (<= 0x2fffd). */
      if (!vemit_u16_hi(vc, cc, t[4], t[6]) ||
          !vemit_u16_lo(vc, cc, t[5], t[7]) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[4],
                         t[4], false, false, t[5], false, false) ||
          !vemit_u16_lo(vc, cc, t[5], t[2]) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[4],
                         t[4], false, false, t[5], false, false))
         return false;

      /* prod_hi = p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16) in t3. */
      if (!vemit_u16_hi(vc, cc, t[5], t[7]) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                         t[3], false, false, t[5], false, false) ||
          !vemit_u16_hi(vc, cc, t[5], t[2]) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                         t[3], false, false, t[5], false, false) ||
          !vemit_u16_hi(vc, cc, t[5], t[4]) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                         t[3], false, false, t[5], false, false))
         return false;

      /* Signed high-word fixup: prod_hi -= (a<0 ? b : 0) + (b<0 ? a : 0). */
      if (is_signed) {
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_S32,
                                  PCO_TST_OP_MAIN_LESS, t[0], false, false,
                                  sc0, false, false) ||
             !vemit_cps(vc, cc, t[4], t[1], sc0) ||
             !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_S32, t[3],
                            t[3], false, false, t[4], true, false) ||
             !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_S32,
                                  PCO_TST_OP_MAIN_LESS, t[1], false, false,
                                  sc0, false, false) ||
             !vemit_cps(vc, cc, t[4], t[0], sc0) ||
             !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_S32, t[3],
                            t[3], false, false, t[4], true, false))
            return false;
      }

      const bool need_add =
         !(s2.bank == PCO_VOLCANIC_BANK_SC && s2.index == 0U &&
           !instr->src[2].neg && !instr->src[2].abs &&
           s3.bank == PCO_VOLCANIC_BANK_SC && s3.index == 0U);
      if (!need_add) {
         if (d0.bank != PCO_VOLCANIC_BANK_NONE) {
            if (!vemit_int_mul_or_mad_ext(vc, cc, fmt, d0,
                                          t[0], false, false,
                                          t[1], false, false, -1,
                                          false, sc0, false, false))
               return false;
         }
         if (!vemit_reg_copy(vc, cc, d1, t[3], false, false, false))
            return false;
      } else {
         /* t6 = prod_lo = a * b; t7 = prod_lo + s2; t2 = carry; t3 += s3 + carry. */
         if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[6],
                                       t[0], false, false, t[1], false, false, -1,
                                       false, sc0, false, false) ||
             !vemit_copy_u32_to_temp(vc, cc, t[4], s2,
                                     instr->src[2].neg, instr->src[2].abs) ||
             !vemit_copy_u32_to_temp(vc, cc, t[5], s3, false, false) ||
             !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[7],
                            t[6], false, false, t[4], false, false) ||
             !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, t[7], false, false,
                                  t[6], false, false) ||
             !vemit_cps(vc, cc, t[2], pco_vreg(PCO_VOLCANIC_BANK_SC, 33), sc0) ||
             !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                            t[3], false, false, t[5], false, false) ||
             !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, t[3],
                            t[3], false, false, t[2], false, false))
            return false;
         if (d0.bank != PCO_VOLCANIC_BANK_NONE &&
             !vemit_reg_copy(vc, cc, d0, t[7], false, false, false))
            return false;
         if (!vemit_reg_copy(vc, cc, d1, t[3], false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_ADD64_32: {
      /* (dest0, dest1) = (src0_lo, src1_hi) + src2_32
       * Fast path (SSBO DMA folding): when (src0_lo, src1_hi) is an even SH
       * descriptor base pair (or a previously folded SH-based SSBO pair) and
       * (dest0, dest1) is consumed exclusively by DMA address operands (and/or
       * chained ADD64_32 offsets), keep only the 32-bit byte offset in dest0
       * and feed (addr_base = sh_base, addr_off = dest0) directly to hardware
       * DMA — letting the DMA unit perform the 64+32 address addition natively.
       *
       * General fallback: lower via native 64-bit Volcanic ISA_INT U64 IADD
       * (dst0 quad-aligned % 4 == 0, s0=SH, s1=i0 via 1-dw FMOV, s2=TEMP) or
       * 32-bit carry emulation.
       */
      if (!pco_ref_is_null(instr->src[3]))
         return false;

      struct pco_volcanic_reg d0, d1, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &d0) ||
          !vmap_ref(vc, instr->dest[1], &d1) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_alu_ref(vc, cc, instr->src[2], &s2))
         return false;
      if (d0.bank != PCO_VOLCANIC_BANK_NONE &&
          d1.bank != PCO_VOLCANIC_BANK_NONE &&
          d0.bank == d1.bank && d0.index == d1.index) {
         mesa_loge("pco-volcanic: add64_32 dests alias (%u:%u)",
                   d0.bank, d0.index);
         return false;
      }

      if (d0.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.index == d0.index + 1U &&
          (s2.bank == PCO_VOLCANIC_BANK_TEMP || s2.bank == PCO_VOLCANIC_BANK_SH ||
           s2.bank == PCO_VOLCANIC_BANK_SC || s2.bank == PCO_VOLCANIC_BANK_SLOT ||
           s2.bank == PCO_VOLCANIC_BANK_SR) &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          vssbo_can_fold_add64(instr, d0.index, d1.index, 0U)) {
         bool s1_is_sh_hi =
            (s1.bank == PCO_VOLCANIC_BANK_SH && s1.index == s0.index + 1U) ||
            (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.index < ARRAY_SIZE(vc->temp_from_sh) &&
             vc->temp_from_sh[s1.index].valid &&
             vc->temp_from_sh[s1.index].sh_idx == s0.index + 1U);
         bool is_global_shmem_base =
            vc->shader->stage == MESA_SHADER_COMPUTE &&
            vc->shader->data.cs.global_shmem &&
            s0.index == vc->shader->data.cs.shmem.start;
         if (!is_global_shmem_base &&
             s0.bank == PCO_VOLCANIC_BANK_SH && (s0.index & 1U) == 0U && s1_is_sh_hi) {
            uint16_t off_idx = d0.index;
            if (s2.bank == PCO_VOLCANIC_BANK_TEMP &&
                vssbo_can_defer_off_reg(instr, d0.index, d1.index, s2.index)) {
               off_idx = s2.index;
            } else if (!(s2.bank == PCO_VOLCANIC_BANK_TEMP && s2.index == d0.index)) {
               if (s2.bank == PCO_VOLCANIC_BANK_SH || s2.bank == PCO_VOLCANIC_BANK_SC ||
                   s2.bank == PCO_VOLCANIC_BANK_SR) {
                  if (!vemit_bit_mov(vc, cc, d0, s2))
                     return false;
               } else if (!vemit_reg_copy(vc, cc, d0, s2, false, false, false)) {
                  return false;
               }
            }
            vssbo_invalidate_instr_dests(vc, instr);
            if (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
                s1.index < ARRAY_SIZE(vc->temp_from_sh))
               vc->temp_from_sh[s1.index].valid = false;
            vc->ssbo_addr[d0.index] = (struct vssbo_addr){
               .valid = true,
               .sh_base = s0.index,
               .off_reg = off_idx,
               .hi_reg = d1.index,
            };
            return true;
         }
         if (s0.bank == PCO_VOLCANIC_BANK_TEMP &&
             s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             s0.index < ARRAY_SIZE(vc->ssbo_addr) &&
             vc->ssbo_addr[s0.index].valid &&
             s1.index == vc->ssbo_addr[s0.index].hi_reg) {
            uint16_t sh_base = vc->ssbo_addr[s0.index].sh_base;
            struct pco_volcanic_reg off_in =
               pco_vreg(PCO_VOLCANIC_BANK_TEMP, vc->ssbo_addr[s0.index].off_reg);
            if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d0,
                               off_in, false, false, s2, false, false))
               return false;
            vssbo_invalidate_instr_dests(vc, instr);
            if (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
                s1.index < ARRAY_SIZE(vc->temp_from_sh))
               vc->temp_from_sh[s1.index].valid = false;
            vc->ssbo_addr[d0.index] = (struct vssbo_addr){
               .valid = true,
               .sh_base = sh_base,
               .off_reg = d0.index,
               .hi_reg = d1.index,
            };
            return true;
         }
      }

      /* Never leave an elided mbyp r_hi, sh_hi unmaterialized on fallback.
       * Fall through directly to the bitwise-exact 32+32 carry path below
       * (avoiding FOP.FMOV denormal FTZ on <8 MiB byte offsets and odd SH
       * pairs in U64 ISA_INT). */
      if (s0.bank == PCO_VOLCANIC_BANK_TEMP &&
          s0.index < ARRAY_SIZE(vc->temp_from_sh) &&
          vc->temp_from_sh[s0.index].valid) {
         s0 = pco_vreg(PCO_VOLCANIC_BANK_SH, vc->temp_from_sh[s0.index].sh_idx);
      }
      if (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
          s1.index < ARRAY_SIZE(vc->temp_from_sh) &&
          vc->temp_from_sh[s1.index].valid) {
         s1 = pco_vreg(PCO_VOLCANIC_BANK_SH, vc->temp_from_sh[s1.index].sh_idx);
      }

      /* Adding constant 0 never produces a carry; emit direct copies without
       * dead unsigned-wrap ICMP and predicated hi32 increment.
       */
      if (s2.bank == PCO_VOLCANIC_BANK_SC && s2.index == 0U &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[2].neg && !instr->src[2].abs) {
         const bool d0_aliases_s1 =
            d0.bank != PCO_VOLCANIC_BANK_NONE &&
            d0.bank == s1.bank && d0.index == s1.index;
         const bool d1_aliases_s0 =
            d1.bank != PCO_VOLCANIC_BANK_NONE &&
            d1.bank == s0.bank && d1.index == s0.index;
         if (!(d0_aliases_s1 && d1_aliases_s0)) {
            struct pco_volcanic_reg dsts[2] = { d0, d1 };
            struct pco_volcanic_reg srcs[2] = { s0, s1 };
            unsigned order[2] = { d0_aliases_s1 ? 1U : 0U, d0_aliases_s1 ? 0U : 1U };
            for (unsigned k = 0U; k < 2U; ++k) {
               struct pco_volcanic_reg dst = dsts[order[k]];
               struct pco_volcanic_reg src = srcs[order[k]];
               if (dst.bank == PCO_VOLCANIC_BANK_NONE ||
                   (dst.bank == src.bank && dst.index == src.index))
                  continue;
               if (src.bank == PCO_VOLCANIC_BANK_SH ||
                   src.bank == PCO_VOLCANIC_BANK_SC ||
                   src.bank == PCO_VOLCANIC_BANK_SR) {
                  if (!vemit_bit_mov(vc, cc, dst, src))
                     return false;
               } else if (!vemit_reg_copy(vc, cc, dst, src, false, false, false)) {
                  return false;
               }
            }
            break;
         }
      }

      bool one_sh_one_temp =
         (s0.bank == PCO_VOLCANIC_BANK_SH && s2.bank == PCO_VOLCANIC_BANK_TEMP) ||
         (s0.bank == PCO_VOLCANIC_BANK_TEMP && s2.bank == PCO_VOLCANIC_BANK_SH);

      if (d0.bank == PCO_VOLCANIC_BANK_TEMP &&
          d1.bank == PCO_VOLCANIC_BANK_TEMP &&
          vc->shader->stage == MESA_SHADER_COMPUTE && one_sh_one_temp &&
          (s1.bank == PCO_VOLCANIC_BANK_TEMP || s1.bank == PCO_VOLCANIC_BANK_SH ||
           s1.bank == PCO_VOLCANIC_BANK_SC) &&
          !instr->src[0].neg && !instr->src[0].abs &&
          !instr->src[2].neg && !instr->src[2].abs &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         struct pco_volcanic_reg sh_lo =
            (s0.bank == PCO_VOLCANIC_BANK_SH) ? s0 : s2;
         struct pco_volcanic_reg tmp_off =
            (s0.bank == PCO_VOLCANIC_BANK_TEMP) ? s0 : s2;

         bool d0_quad_pair = ((d0.index & 3U) == 0U) && (d1.index == d0.index + 1U);
         bool dst_aliases_src =
            (tmp_off.index == d0.index || tmp_off.index == d1.index) ||
            (s1.bank == PCO_VOLCANIC_BANK_TEMP &&
             (s1.index == d0.index || s1.index == d1.index));
         bool direct_dst = d0_quad_pair && !dst_aliases_src;

         struct pco_volcanic_reg dst_pair = pco_vreg_none();
         struct pco_volcanic_reg r_hi = s1;
         uint32_t dummy;
         bool can_u64 = true;

         if (direct_dst) {
            dst_pair = d0;
            if (r_hi.bank != PCO_VOLCANIC_BANK_TEMP) {
               if (!vemit_get_even_temp_pair(vc, &r_hi) ||
                   !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), r_hi, &dummy))
                  can_u64 = false;
               else if (!vemit_bit_mov(vc, cc, r_hi, s1))
                  return false;
            } else if (!vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), r_hi, &dummy)) {
               can_u64 = false;
            }
         } else {
            if (r_hi.bank == PCO_VOLCANIC_BANK_TEMP &&
                !vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), r_hi, &dummy)) {
               can_u64 = false;
            } else if (!vemit_get_even_temp_pair(vc, &dst_pair)) {
               can_u64 = false;
            } else if (r_hi.bank != PCO_VOLCANIC_BANK_TEMP) {
               bool d1_free = (tmp_off.index != d1.index);
               bool d0_free = (tmp_off.index != d0.index);
               struct pco_volcanic_reg cand = d1_free ? d1 : d0;
               if ((d1_free || d0_free) &&
                   vslot_encode(int_src2_ranges, ARRAY_SIZE(int_src2_ranges), cand, &dummy)) {
                  r_hi = cand;
                  if (!vemit_bit_mov(vc, cc, r_hi, s1))
                     return false;
               } else {
                  can_u64 = false;
               }
            }
         }

         if (can_u64) {
            /* Stage 32-bit byte offset into i0 via bitwise-exact BIT_LUT16
             * (never FOP.FMOV, which flushes denormals < 0x00800000 to 0).
             */
            if (!vemit_bit_mov(vc, cc,
                               pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
                               tmp_off))
               return false;

            struct pco_volcanic_int add64 = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .sf = PCO_VOLCANIC_SF_NONE,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U64,
               .dest_mask = true,
               .pred_out_en = false,
               .dst0 = dst_pair,
               .dst1 = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0),
               .src0 = sh_lo, /* lo32/off32 in SH, U64 */
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0), /* TEMP staged via BIT_LUT16, U32 */
               .src2 = r_hi,  /* hi32 in TEMP, U8 */
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U64,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
            };
            if (!vemit_int(vc, add64))
               return false;

            if (!direct_dst) {
               if (d0.index < ARRAY_SIZE(vc->ssbo_addr) &&
                   dst_pair.bank == PCO_VOLCANIC_BANK_TEMP &&
                   dst_pair.index < 127U &&
                   (dst_pair.index & 3U) == 0U &&
                   dst_pair.index != d0.index && dst_pair.index != d1.index &&
                   dst_pair.index + 1U != d0.index &&
                   dst_pair.index + 1U != d1.index &&
                   vssbo_only_dma_addr_consumers(instr, d0.index, d1.index) &&
                   vssbo_can_defer_off_reg(instr, d0.index, d1.index, dst_pair.index) &&
                   vssbo_can_defer_off_reg(instr, d0.index, d1.index,
                                           (uint16_t)(dst_pair.index + 1U))) {
                  vssbo_invalidate_instr_dests(vc, instr);
                  vc->ssbo_addr[d0.index] = (struct vssbo_addr){
                     .valid = true,
                     .raw_pair = true,
                     .sh_base = dst_pair.index,
                     .off_reg = dst_pair.index,
                     .hi_reg = (uint16_t)(dst_pair.index + 1U),
                  };
                  return true;
               }
               struct pco_volcanic_reg dst_hi =
                  pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(dst_pair.index + 1U));
               if (!vemit_reg_copy(vc, cc, d0, dst_pair, false, false, false) ||
                   !vemit_reg_copy(vc, cc, d1, dst_hi, false, false, false))
                  return false;
            }
            break;
         }
      }

      bool d0_direct = (d0.bank == PCO_VOLCANIC_BANK_TEMP) &&
                       !(d0.bank == s0.bank && d0.index == s0.index) &&
                       !(d0.bank == s1.bank && d0.index == s1.index) &&
                       !(d0.bank == d1.bank && d0.index == d1.index);
      struct pco_volcanic_reg lo_tmp;
      if (d0_direct) {
         lo_tmp = d0;
      } else {
         if (!vemit_get_even_temp_pair(vc, &lo_tmp))
            return false;
      }
      if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, lo_tmp,
                         s0, instr->src[0].neg, instr->src[0].abs,
                         s2, instr->src[2].neg, instr->src[2].abs))
         return false;

      if (d1.bank != PCO_VOLCANIC_BANK_NONE) {
         /* carry = (lo_tmp < s0) unsigned; lo_tmp is guaranteed TEMP. */
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_LESS, lo_tmp, false, false,
                                  s0, false, false))
            return false;
         if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
            if (d1.bank != s1.bank || d1.index != s1.index) {
               if (s1.bank == PCO_VOLCANIC_BANK_SH || s1.bank == PCO_VOLCANIC_BANK_SC) {
                  if (!vemit_bit_mov(vc, cc, d1, s1))
                     return false;
               } else if (!vemit_reg_copy(vc, cc, d1, s1, false, false, false)) {
                  return false;
               }
            }
            if (!vemit_int_add(vc, PCO_VOLCANIC_CC_P0, PCO_VOLCANIC_INT_FMT_U32,
                               d1, d1, false, false,
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 33), false, false))
               return false;
         } else {
            struct pco_volcanic_reg pair;
            if (!vemit_get_even_temp_pair(vc, &pair))
               return false;
            struct pco_volcanic_reg carry = pco_vreg(PCO_VOLCANIC_BANK_TEMP,
                                                     (uint16_t)(pair.index + 1U));
            if (!vemit_cps(vc, cc, carry, pco_vreg(PCO_VOLCANIC_BANK_SC, 33), /* 1 */
                           pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
               return false;
            if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, d1,
                               s1, false, false, carry, false, false))
               return false;
         }
      }
      if (d0.bank != PCO_VOLCANIC_BANK_NONE &&
          (d0.bank != lo_tmp.bank || d0.index != lo_tmp.index)) {
         if (!vemit_reg_copy(vc, cc, d0, lo_tmp, false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_MIN:
   case PCO_OP_MAX: {
      enum pco_tst_type_main t = pco_instr_get_tst_type_main(instr);
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      if (t == PCO_TST_TYPE_MAIN_F32) {
         enum pco_volcanic_fop_fmt s0_fmt = PCO_VOLCANIC_FOP_FMT_F32;
         enum pco_volcanic_fop_fmt s1_fmt = PCO_VOLCANIC_FOP_FMT_F32;
         bool s0_neg = instr->src[0].neg, s0_abs = instr->src[0].abs, s0_flr = false;
         bool s1_neg = instr->src[1].neg, s1_abs = instr->src[1].abs, s1_flr = false;
         if (!vmap_fop_alu_ref(vc, cc, instr->src[0], true, &s0, &s0_fmt, &s0_neg, &s0_abs, &s0_flr) ||
             !vmap_fop_alu_ref(vc, cc, instr->src[1], true, &s1, &s1_fmt, &s1_neg, &s1_abs, &s1_flr) ||
             !vemit_fminmax(vc, cc, instr->op == PCO_OP_MAX, dst, s0, s0_fmt, s0_neg, s0_abs,
                            s1, s1_fmt, s1_neg, s1_abs))
            return false;
         break;
      }

      /* Volcanic DXT-48-1536 INT.MINMAX (alu_mode=2, res_fmt=MOV_TEST)
       * does not select the min/max operand on silicon and returns src0
       * unconditionally (breaking e.g. count_experts write_tiles). Lower
       * integer MIN/MAX via verified ICMP -> p0 + predicated select.
       */
      if (!vmap_alu_ref(vc, cc, instr->src[0], &s0) ||
          !vmap_alu_ref(vc, cc, instr->src[1], &s1))
         return false;

      enum pco_tst_op_main cmp =
         instr->op == PCO_OP_MIN ? PCO_TST_OP_MAIN_LESS : PCO_TST_OP_MAIN_GREATER;
      bool s0_mod = instr->src[0].neg || instr->src[0].abs;
      bool s1_mod = instr->src[1].neg || instr->src[1].abs;
      enum pco_volcanic_int_fmt ifmt;
      if (!vmap_tst_type_int_fmt(t, &ifmt))
         return false;
      if (!vemit_stage_cs_cf(vc, cc, &s0) ||
          !vemit_stage_cs_cf(vc, cc, &s1))
         return false;
      struct pco_volcanic_reg zero = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      if (s0_mod) {
         struct pco_volcanic_reg s0_tmp;
         if (!vemit_alloc_scratch_temp(vc, &s0_tmp) ||
             !vemit_int_add(vc, cc, ifmt, s0_tmp, s0, instr->src[0].neg,
                            instr->src[0].abs, zero, false, false))
            return false;
         s0 = s0_tmp;
      }
      if (s1_mod) {
         struct pco_volcanic_reg s1_tmp;
         if (!vemit_alloc_scratch_temp(vc, &s1_tmp) ||
             !vemit_int_add(vc, cc, ifmt, s1_tmp, s1, instr->src[1].neg,
                            instr->src[1].abs, zero, false, false))
            return false;
         s1 = s1_tmp;
      }
      if (!vemit_compare_to_p0(vc, cc, t, cmp, s0, false, false,
                               s1, false, false))
         return false;
      if (!vemit_cps(vc, cc, dst, s0, s1))
         return false;
      break;
   }

   case PCO_OP_BCMP:
   case PCO_OP_SCMP: {
      enum pco_tst_type_main t = instr->op == PCO_OP_SCMP
         ? PCO_TST_TYPE_MAIN_F32 : pco_instr_get_tst_type_main(instr);
      enum pco_tst_op_main op = pco_instr_get_tst_op_main(instr);
      struct pco_volcanic_reg s0, s1;
      enum pco_volcanic_fop_fmt s0_fmt = PCO_VOLCANIC_FOP_FMT_F32, s1_fmt = PCO_VOLCANIC_FOP_FMT_F32;
      bool s0_neg = instr->src[0].neg, s0_abs = instr->src[0].abs, s0_flr = false;
      bool s1_neg = instr->src[1].neg, s1_abs = instr->src[1].abs, s1_flr = false;
      if (t == PCO_TST_TYPE_MAIN_F32) {
         if (!vmap_fop_alu_ref(vc, cc, instr->src[0], true, &s0, &s0_fmt, &s0_neg, &s0_abs, &s0_flr) ||
             !vmap_fop_alu_ref(vc, cc, instr->src[1], true, &s1, &s1_fmt, &s1_neg, &s1_abs, &s1_flr) ||
             !vemit_fcomp_to_p0(vc, cc, op, s0, s0_fmt, s0_neg, s0_abs, s1, s1_fmt, s1_neg, s1_abs))
            return false;
      } else if (!vmap_alu_ref(vc, cc, instr->src[0], &s0) ||
                 !vmap_alu_ref(vc, cc, instr->src[1], &s1) ||
                 !vemit_compare_to_p0(vc, cc, t, op, s0, s0_neg, s0_abs, s1, s1_neg, s1_abs)) {
         return false;
      }
      if (pco_ref_is_pred(instr->dest[0])) {
         assert(instr->op == PCO_OP_BCMP && instr->dest[0].val == PCO_PRED_P0);
         break;
      }

      struct pco_volcanic_reg dst;
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      struct pco_volcanic_reg tval =
         instr->op == PCO_OP_SCMP ? pco_vreg(PCO_VOLCANIC_BANK_SC, 1)  /* 1.0f */
                                  : pco_vreg(PCO_VOLCANIC_BANK_SC, 36); /* ~0u */
      if (!vemit_cps(vc, cc, dst, tval, pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
         return false;
      break;
   }

   case PCO_OP_TSTZ: {
      /* dest[0] = (src[0] == 0 ? ~0u : 0), dest[1] = p0 */
      enum pco_tst_type_main t = pco_instr_get_tst_type_main(instr);
      struct pco_volcanic_reg dst0, s0;
      if (!vmap_ref(vc, instr->dest[0], &dst0) || !vmap_ref(vc, instr->src[0], &s0))
         return false;
      if (!vemit_compare_to_p0(vc, cc, t, PCO_TST_OP_MAIN_EQUAL, s0, false, false,
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
         return false;
      if (dst0.bank != PCO_VOLCANIC_BANK_NONE) {
         if (!vemit_cps(vc, cc, dst0, pco_vreg(PCO_VOLCANIC_BANK_SC, 36),
                        pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
            return false;
      }
      break;
   }

   case PCO_OP_BCSEL:
   case PCO_OP_CSEL: {
      /* BCSEL: src0 == 0 ? src2 : src1  |  CSEL: tst(src0, 0) ? src1 : src2 */
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;

      if (instr->op == PCO_OP_BCSEL) {
         if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_NOTEQUAL, s0, false, false,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
            return false;
      } else {
         if (!vemit_compare_to_p0(vc, cc, pco_instr_get_tst_type_main(instr),
                                  pco_instr_get_tst_op_main(instr), s0, false, false,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
            return false;
      }
      if (instr->src[1].neg || instr->src[1].abs) {
         struct pco_volcanic_reg t = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, t, s1, instr->src[1].neg, instr->src[1].abs, false))
            return false;
         s1 = t;
      }
      if (instr->src[2].neg || instr->src[2].abs) {
         struct pco_volcanic_reg t = vemit_alloc_int(vc);
         if (!vemit_reg_copy(vc, cc, t, s2, instr->src[2].neg, instr->src[2].abs, false))
            return false;
         s2 = t;
      }
      if (!vemit_cps(vc, cc, dst, s1, s2))
         return false;
      break;
   }

   case PCO_OP_COPYSIGN: {
      /* dst = (src0 & 0x7fffffff) | (src1 & 0x80000000) via shipping BIT_LUT16
       * (in2 ? in1 : in0 with in2 = SC[14] = 0x80000000, lut16 = 0xcaca).
       */
      struct pco_volcanic_reg dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1))
         return false;
      struct pco_volcanic_bit b = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .tst_op0 = 2, /* W0[12]=1: select src1 for LUT in1 */
         .src_sel = 3,
         .lut = 0xcacaU,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 14), /* 0x80000000 */
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_LOGICAL: {
      /* src[1] op src[3] with optional masks (must be null for simple logical). */
      if (!pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]))
         return false;
      struct pco_volcanic_reg dst, s0, s1;
      enum pco_logiop op = pco_instr_get_logiop(instr);
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      struct pco_volcanic_reg bit_dst = dst;
      uint32_t dummy;
      bool stage_dst = !vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                                     dst, &dummy);
      if (stage_dst && !vemit_alloc_scratch_temp(vc, &bit_dst))
         return false;
      uint16_t lut = vmap_logiop_lut16(op);
      pco_ref src_a = instr->src[1];
      pco_ref src_b = instr->src[3];
      int inv_sc = -1;
      if (lut != 0U &&
          !pco_ref_has_mods_set(src_a) &&
          !pco_ref_has_mods_set(src_b)) {
         if (pco_ref_is_imm(src_b)) {
            uint32_t imm = pco_ref_get_imm(src_b);
            if (pco_volcanic_sc_lookup(imm) < 0)
               inv_sc = pco_volcanic_sc_lookup(~imm);
         } else if (pco_ref_is_imm(src_a)) {
            uint32_t imm = pco_ref_get_imm(src_a);
            if (pco_volcanic_sc_lookup(imm) < 0) {
               inv_sc = pco_volcanic_sc_lookup(~imm);
               if (inv_sc >= 0) {
                  src_a = instr->src[3];
                  src_b = instr->src[1];
               }
            }
         }
      }
      if (inv_sc >= 0) {
         /* Invert s1 in the 4-bit truth table: index = (s1 << 1) | s0. */
         lut = (uint16_t)(((lut & 0x3333U) << 2) | ((lut & 0xccccU) >> 2));
      }
      int lsl_base_sc = -1, lsl_sh_sc = -1;
      int not_lsl_base_sc = -1, not_lsl_sh_sc = -1;
      int low_mask_sc = -1;
      if (inv_sc < 0 && op == PCO_LOGIOP_AND &&
          !pco_ref_has_mods_set(src_a) &&
          !pco_ref_has_mods_set(src_b)) {
         if (pco_ref_is_imm(src_b) &&
             pco_volcanic_sc_lookup(pco_ref_get_imm(src_b)) < 0) {
            uint32_t imm = pco_ref_get_imm(src_b);
            if (!vfind_lsl_sc_mask(imm, &lsl_base_sc, &lsl_sh_sc) &&
                !vfind_lsl_sc_mask(~imm, &not_lsl_base_sc, &not_lsl_sh_sc))
               vfind_low_mask_sc(imm, &low_mask_sc);
         } else if (pco_ref_is_imm(src_a) &&
                    pco_volcanic_sc_lookup(pco_ref_get_imm(src_a)) < 0) {
            uint32_t imm = pco_ref_get_imm(src_a);
            if (vfind_lsl_sc_mask(imm, &lsl_base_sc, &lsl_sh_sc) ||
                vfind_lsl_sc_mask(~imm, &not_lsl_base_sc, &not_lsl_sh_sc) ||
                vfind_low_mask_sc(imm, &low_mask_sc)) {
               src_a = instr->src[3];
               src_b = instr->src[1];
            }
         }
      }
      if (lsl_base_sc >= 0 || not_lsl_base_sc >= 0 || low_mask_sc >= 0) {
         const bool is_andnot = (not_lsl_base_sc >= 0 || low_mask_sc >= 0);
         const int p1_sc = (not_lsl_base_sc >= 0) ? not_lsl_base_sc
                         : (low_mask_sc >= 0) ? 36 : lsl_base_sc;
         const int p2_sc = (not_lsl_base_sc >= 0) ? not_lsl_sh_sc
                         : (low_mask_sc >= 0) ? low_mask_sc : lsl_sh_sc;
         const bool lsl_allow_pool = (bit_dst.bank != PCO_VOLCANIC_BANK_TEMP);
         if (!vmap_alu_ref_ex(vc, cc, src_a, lsl_allow_pool, &s0) ||
             !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0))
            return false;
         struct pco_volcanic_bit b = {
            .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
            .mask_en = true, .tst_op0 = 2,
            .src_sel = 2, .sft2_mode = 8,
            .lut = is_andnot ? 0x2222U : 0x8888U,
            .dst0 = bit_dst, .dst1 = pco_vreg_none(),
            .src0 = s0,
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)p1_sc),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)p2_sc),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         };
         if (!vemit_bit(vc, b))
            return false;
         if (stage_dst && !vemit_reg_copy(vc, cc, dst, bit_dst, false, false, false))
            return false;
         break;
      }
      const bool allow_pool = (bit_dst.bank != PCO_VOLCANIC_BANK_TEMP);
      if (!vmap_alu_ref_ex(vc, cc, src_a, allow_pool, &s0))
         return false;
      /* When writing TEMP and s1 is an immediate lowered straight to SLOT,
       * stage a non-pool SH s0 into INTERNAL before emitting CTRL.LIMM so the
       * INT.IADD runs ahead of the LIMM wait-fence drain (matching the prior
       * vemit_bit() demotion order).
       */
      if (inv_sc < 0 &&
          vc->shader->stage != MESA_SHADER_COMPUTE && !allow_pool &&
          bit_dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          pco_ref_is_imm(src_b) &&
          pco_volcanic_sc_lookup(pco_ref_get_imm(src_b)) < 0 &&
          s0.bank == PCO_VOLCANIC_BANK_SH &&
          !vconst_pool_sh_val(vc, s0, NULL)) {
         struct pco_volcanic_reg tmp;
         if (!vemit_stage_sh_to_int(vc, cc, s0, pco_vreg_none(),
                                    pco_vreg_none(), &tmp))
            return false;
         s0 = tmp;
      }
      if (inv_sc >= 0) {
         s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)inv_sc);
      } else if (vc->shader->stage != MESA_SHADER_COMPUTE && !allow_pool &&
                 bit_dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                 pco_ref_is_imm(src_b) &&
                 pco_volcanic_sc_lookup(pco_ref_get_imm(src_b)) < 0 &&
                 !vfind_cached_int_imm(vc, cc, (uint32_t)pco_ref_get_imm(src_b), &s1) &&
                 !vemit_find_slot_const(vc, (uint32_t)pco_ref_get_imm(src_b), &s1)) {
         const uint32_t imm = (uint32_t)pco_ref_get_imm(src_b);
         bool synth_ok = false;
         if (!vc->in_int_promo_flush) {
            for (unsigned pass = 0U; pass < 2U && !synth_ok; ++pass) {
               for (uint16_t idx = 0U; idx < ARRAY_SIZE(vc->int_sh); ++idx) {
                  if (s0.bank == PCO_VOLCANIC_BANK_INTERNAL && s0.index == idx)
                     continue;
                  if (pass == 0U) {
                     if (vc->int_promo[idx].valid || vc->int_sh[idx].valid)
                        continue;
                  } else if (!vint_sh_dead_in_block(vc, idx) ||
                             vimm_reused_in_block(vc, imm)) {
                     continue;
                  }
                  struct pco_volcanic_reg ireg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, idx);
                  if (vemit_sc_synth_u32_to_reg(vc, cc, ireg, imm, pass == 0U ? 3U : 2U)) {
                     if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
                        vc->int_sh[idx].valid = true;
                        vc->int_sh[idx].is_imm = true;
                        vc->int_sh[idx].sh_idx = UINT16_MAX;
                        vc->int_sh[idx].imm = imm;
                        vc->int_sh[idx].cc = cc;
                        vc->int_sh_lru = (uint8_t)idx;
                     } else {
                        vc->int_sh[idx].valid = false;
                     }
                     s1 = ireg;
                     synth_ok = true;
                     break;
                  }
                  pass = 2U;
                  break;
               }
            }
         }
         if (!synth_ok && !vmap_alu_ref_ex(vc, cc, src_b, allow_pool, &s1))
            return false;
      } else if (!vmap_alu_ref_ex(vc, cc, src_b, allow_pool, &s1)) {
         return false;
      }
      if (!vemit_bit_lut2(vc, cc, lut, bit_dst, s0, s1))
         return false;
      if (stage_dst && !vemit_reg_copy(vc, cc, dst, bit_dst, false, false, false))
         return false;
      if (op == PCO_LOGIOP_AND &&
          rpt == 1U &&
          !pco_ref_has_mods_set(instr->src[1]) &&
          !pco_ref_has_mods_set(instr->src[3]) &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          dst.index < ARRAY_SIZE(vc->temp_u5) &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         uint32_t c0 = 0U, c1 = 0U;
         bool u5 = (vresolve_const_u32(vc, instr->src[1], &c0) && c0 < 32U) ||
                   (vresolve_const_u32(vc, instr->src[3], &c1) && c1 < 32U) ||
                   (s0.bank == PCO_VOLCANIC_BANK_SC &&
                    s0.index < PCO_VOLCANIC_SC_COUNT &&
                    pco_volcanic_sc_table[s0.index] < 32U) ||
                   (s1.bank == PCO_VOLCANIC_BANK_SC &&
                    s1.index < PCO_VOLCANIC_SC_COUNT &&
                    pco_volcanic_sc_table[s1.index] < 32U);
         if (u5)
            vc->temp_u5[dst.index] = true;
      }
      break;
   }

   case PCO_OP_SEXT_BYTE: {
      const struct pco_volcanic_reg zero = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      struct pco_volcanic_int mov = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = cc,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .dest_mask = true,
         .dst1 = pco_vreg_none(),
         .src1 = zero,
         .src2 = zero,
         .src3 = zero,
         .src0_fmt = PCO_VOLCANIC_INT_FMT_S8,
         .src0_elem = pco_ref_get_imm(instr->src[1]),
      };
      if (!vmap_ref(vc, instr->dest[0], &mov.dst0) ||
          !vmap_ref(vc, instr->src[0], &mov.src0) ||
          !vemit_stage_int32_src0(vc, cc, &mov.src0, pco_vreg_none()))
         return false;
      if (mov.dst0.bank == PCO_VOLCANIC_BANK_TEMP && mov.src0.bank == PCO_VOLCANIC_BANK_SC) {
         struct pco_volcanic_reg tmp = vemit_alloc_int(vc);
         if (!vemit_bit_mov(vc, cc, tmp, mov.src0))
            return false;
         mov.src0 = tmp;
      }
      if (!vemit_int(vc, mov))
         return false;
      break;
   }

   case PCO_OP_ALIGN_DOWN: {
      /* AND the offset with SC(-1) shifted left by the alignment's log2. */
      struct pco_volcanic_bit b = {
         .cc = cc,
         .mask_en = true,
         .tst_op0 = 2,
         .src_sel = 2,
         .sft2_mode = 8,
         .lut = 0x8888U,
         .dst1 = pco_vreg_none(),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vmap_ref(vc, instr->dest[0], &b.dst0) ||
          !vmap_ref(vc, instr->src[0], &b.src0) ||
          !vemit_const_u32(vc, UINT32_MAX, &b.src1) ||
          !vmap_ref(vc, instr->src[1], &b.src2) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &b.src0) ||
          !vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_SHIFT: {
      enum pco_shiftop sop = pco_instr_get_shiftop(instr);
      struct pco_volcanic_reg orig_dst, dst, s0, s1;
      if (!vmap_ref(vc, instr->dest[0], &orig_dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;
      if (vc->elided_shift_sh_instr == instr) {
         vc->elided_shift_sh_instr = NULL;
         s0 = pco_vreg(PCO_VOLCANIC_BANK_SH, vc->elided_shift_sh_idx);
      }
      dst = orig_dst;
      uint32_t dst_dummy;
      bool stage_dst = !vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                                     orig_dst, &dst_dummy);
      if (stage_dst && !vemit_alloc_scratch_temp(vc, &dst))
         return false;

      /* Constant power-of-2 LSL -> exact ISA_INT IMUL (x * (1 << shift)). */
      int bit_lsl_sc = -1;
      if (sop == PCO_SHIFTOP_LSL) {
         uint32_t shift_imm = 0;
         bool is_const = vref_const_val(instr->src[1], &shift_imm);
         /* When shift_imm is already in SC and (1 << shift_imm) is not
          * (e.g. 8, 15, 16, 24), use the 1-pkt BIT left shift instead of
          * staging CTRL.LIMM (1 << shift) + INT.IMUL. Also prefer 2-dw
          * BIT.LSL over 3-dw U8 INT.IMUL when s0 is not SH/INTERNAL.
          */
         if (is_const && shift_imm < 32U && s0.bank != PCO_VOLCANIC_BANK_SC) {
            const int sc_sh = pco_volcanic_sc_lookup(shift_imm);
            if (sc_sh >= 0) {
               const uint32_t mul_val = 1U << shift_imm;
               if (pco_volcanic_sc_lookup(mul_val) < 0 &&
                   (!pco_volcanic_sc_lookup_u8(mul_val, NULL, NULL) ||
                    (s0.bank != PCO_VOLCANIC_BANK_SH &&
                     s0.bank != PCO_VOLCANIC_BANK_INTERNAL)))
                  bit_lsl_sc = sc_sh;
            }
         }
         if (is_const && shift_imm < 32U && bit_lsl_sc < 0) {
            const uint32_t mul_val = 1U << shift_imm;
            int sc_a = -1, sc_b = -1;
            if (vc->shader->stage != MESA_SHADER_COMPUTE &&
                s0.bank != PCO_VOLCANIC_BANK_SC &&
                pco_volcanic_sc_lookup(mul_val) < 0 &&
                !pco_volcanic_sc_lookup_u8(mul_val, NULL, NULL) &&
                vshift_split_sc(shift_imm, &sc_a, &sc_b)) {
               if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0))
                  return false;
               struct pco_volcanic_bit b1 = {
                  .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                  .mask_en = false, .tst_op0 = 2,
                  .src_sel = 2, .sft2_mode = 0,
                  .lut = 0x0000ccccU, .sh_c = 0,
                  .dst0 = dst, .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_a),
                  .src1 = s0,
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               };
               struct pco_volcanic_bit b2 = b1;
               b2.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_b);
               b2.src1 = dst;
               if (!vemit_bit(vc, b1) || !vemit_bit(vc, b2))
                  return false;
               if (stage_dst && !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
                  return false;
               break;
            }
            struct pco_volcanic_reg mul_c;
            int mul_u8_elem = -1;
            int sc32 = pco_volcanic_sc_lookup(mul_val);
            if (sc32 >= 0) {
               mul_c = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc32);
            } else {
               uint16_t u8_sc = 0U;
               uint8_t u8_el = 0U;
               if (s0.bank != PCO_VOLCANIC_BANK_SC &&
                   pco_volcanic_sc_lookup_u8(mul_val, &u8_sc, &u8_el)) {
                  mul_c = pco_vreg(PCO_VOLCANIC_BANK_SC, u8_sc);
                  mul_u8_elem = (int)u8_el;
               } else if (!vemit_movi32_const_ex(vc, mul_val,
                                                 dst.bank != PCO_VOLCANIC_BANK_TEMP,
                                                 &mul_c)) {
                  return false;
               }
            }
            if (!vemit_int_mul_or_mad_ext(vc, cc, PCO_VOLCANIC_INT_FMT_U32, dst,
                                          s0, false, false,
                                          mul_c, false, false, mul_u8_elem,
                                          false, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                          false, false))
               return false;
            if (stage_dst && !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
               return false;
            break;
         }
      }

      if (vc->shader->stage != MESA_SHADER_COMPUTE &&
          sop == PCO_SHIFTOP_SHR && rpt == 1U && !has_end &&
          orig_dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) &&
          instr->parent_block) {
         uint32_t shift_imm = 0U;
         const pco_instr *prev = pco_prev_instr((pco_instr *)instr);
         const pco_instr *next = pco_next_instr((pco_instr *)instr);
         while (next && next->parent_block == instr->parent_block &&
                pco_op_info[next->op].type == PCO_OP_TYPE_PSEUDO)
            next = pco_next_instr((pco_instr *)next);
         if ((!prev || prev->parent_block != instr->parent_block ||
              prev->op != PCO_OP_BR_SKIP_NEXT) &&
             next && next->parent_block == instr->parent_block &&
             next->op == PCO_OP_LOGICAL &&
             pco_instr_get_logiop(next) == PCO_LOGIOP_AND &&
             (!pco_instr_has_rpt(next) || pco_instr_get_rpt(next) == 1U) &&
             (!pco_instr_has_end(next) || !pco_instr_get_end(next)) &&
             pco_ref_is_null(next->src[0]) && pco_ref_is_null(next->src[2]) &&
             !pco_ref_has_mods_set(next->src[1]) && !pco_ref_has_mods_set(next->src[3]) &&
             vresolve_const_u32(vc, instr->src[1], &shift_imm) &&
             shift_imm > 0U && shift_imm < 32U) {
            enum pco_volcanic_cc ncc =
               pco_instr_has_exec_cnd(next)
                  ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
                  : PCO_VOLCANIC_CC_EXEC_MASK;
            bool var_is_s1 = pco_ref_is_reg(next->src[1]) &&
                             pco_ref_get_reg_class(next->src[1]) == PCO_REG_CLASS_TEMP &&
                             pco_ref_get_chans(next->src[1]) == 1U &&
                             next->src[1].val == orig_dst.index &&
                             pco_ref_is_imm(next->src[3]);
            bool var_is_s3 = pco_ref_is_reg(next->src[3]) &&
                             pco_ref_get_reg_class(next->src[3]) == PCO_REG_CLASS_TEMP &&
                             pco_ref_get_chans(next->src[3]) == 1U &&
                             next->src[3].val == orig_dst.index &&
                             pco_ref_is_imm(next->src[1]);
            struct pco_volcanic_reg dst2;
            if (ncc == cc &&
                (var_is_s1 || var_is_s3) &&
                vmap_ref(vc, next->dest[0], &dst2) &&
                dst2.bank == PCO_VOLCANIC_BANK_TEMP &&
                (dst2.index == orig_dst.index ||
                 vreg_dead_after_instr_cc(next, orig_dst.index, cc))) {
               uint32_t mask = pco_ref_get_imm(var_is_s1 ? next->src[3] : next->src[1]);
               if (mask > 0U && mask < UINT32_MAX && ((mask + 1U) & mask) == 0U &&
                   pco_volcanic_sc_lookup(mask) < 0 &&
                   !vfind_low_mask_sc(mask, NULL)) {
                  unsigned w = (unsigned)__builtin_ctz(~mask);
                  int sc_a = -1, sc_b = -1;
                  if (shift_imm + w >= 32U) {
                     /* Mask is redundant after shift right by shift_imm. */
                     int sc_k = pco_volcanic_sc_lookup(shift_imm);
                     if (sc_k >= 0 || vshift_split_sc(shift_imm, &sc_a, &sc_b)) {
                        if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0))
                           return false;
                        struct pco_volcanic_bit b1 = {
                           .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                           .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
                           .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
                           .lut = 0x0000aaaaU, .sh_c = 2U,
                           .dst0 = dst2, .dst1 = pco_vreg_none(),
                           .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)(sc_k >= 0 ? sc_k : sc_a)),
                           .src1 = s0,
                           .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                           .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                        };
                        if (!vemit_bit(vc, b1))
                           return false;
                        if (sc_k < 0) {
                           struct pco_volcanic_bit b2 = b1;
                           b2.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_b);
                           b2.src1 = dst2;
                           if (!vemit_bit(vc, b2))
                              return false;
                        }
                        vssbo_invalidate_instr_dests(vc, next);
                        vc->elided_instr = next;
                        break;
                     }
                  } else {
                     unsigned top = 32U - (shift_imm + w);
                     unsigned rsh = 32U - w;
                     int sc_top = pco_volcanic_sc_lookup(top);
                     if (sc_top >= 0 && vshift_split_sc(rsh, &sc_a, &sc_b)) {
                        if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0))
                           return false;
                        struct pco_volcanic_bit b_lsl = {
                           .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                           .mask_en = false, .tst_op0 = 2,
                           .src_sel = 2, .sft2_mode = 0,
                           .lut = 0x0000ccccU, .sh_c = 0,
                           .dst0 = dst2, .dst1 = pco_vreg_none(),
                           .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_top),
                           .src1 = s0,
                           .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                           .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                        };
                        struct pco_volcanic_bit b_lsr1 = {
                           .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
                           .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
                           .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
                           .lut = 0x0000aaaaU, .sh_c = 2U,
                           .dst0 = dst2, .dst1 = pco_vreg_none(),
                           .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_a),
                           .src1 = dst2,
                           .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                           .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                        };
                        struct pco_volcanic_bit b_lsr2 = b_lsr1;
                        b_lsr2.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_b);
                        if (!vemit_bit(vc, b_lsl) || !vemit_bit(vc, b_lsr1) || !vemit_bit(vc, b_lsr2))
                           return false;
                        if (w <= 5U && dst2.index < ARRAY_SIZE(vc->temp_u5))
                           vc->temp_u5[dst2.index] = true;
                        vssbo_invalidate_instr_dests(vc, next);
                        vc->elided_instr = next;
                        break;
                     }
                  }
               }
            }
         }
      }

      if (vc->shader->stage != MESA_SHADER_COMPUTE &&
          (sop == PCO_SHIFTOP_SHR ||
           sop == PCO_SHIFTOP_ASR_TWB || sop == PCO_SHIFTOP_ASR_PWB ||
           sop == PCO_SHIFTOP_ASR_MTB || sop == PCO_SHIFTOP_ASR_FTB)) {
         uint32_t shift_imm = 0U;
         int sc_a = -1, sc_b = -1;
         if (vresolve_const_u32(vc, instr->src[1], &shift_imm) &&
             vshift_split_sc(shift_imm, &sc_a, &sc_b)) {
            uint8_t split_sh_c = (sop == PCO_SHIFTOP_SHR) ? 2U : 3U;
            if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0))
               return false;
            struct pco_volcanic_bit b1 = {
               .cc = cc, .sf = PCO_VOLCANIC_SF_NONE,
               .sft1_mode = 0, .mask_mode = 4, .mask_en = true,
               .tst_op0 = 0, .src_sel = 3, .sft2_mode = 0,
               .lut = 0x0000aaaaU, .sh_c = split_sh_c,
               .dst0 = dst, .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_a),
               .src1 = s0,
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            };
            struct pco_volcanic_bit b2 = b1;
            b2.src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_b);
            b2.src1 = dst;
            if (!vemit_bit(vc, b1) || !vemit_bit(vc, b2))
               return false;
            if (stage_dst && !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
               return false;
            break;
         }
      }

      if (bit_lsl_sc >= 0)
         s1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)bit_lsl_sc);
      else if (!vmap_ref(vc, instr->src[1], &s1))
         return false;

      /* Standalone unsigned val >> 24 (U8 .b3) or val >> 16 (U16 .h1): when
       * BIT_LUT16 LSR would take 4 dwords (TEMP >= 64 or VI >= 64), emit a
       * single 4-dw ISA_INT lane extract directly. Keep 2-3 dw BIT_LUT16 LSR
       * for lower registers.
       */
      if (sop == PCO_SHIFTOP_SHR && rpt == 1U && !stage_dst &&
          dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          ((s0.bank == PCO_VOLCANIC_BANK_TEMP && s0.index >= 64U) ||
           (s0.bank == PCO_VOLCANIC_BANK_VI && s0.index >= 64U))) {
         uint32_t shift_imm = 0U;
         if (vresolve_const_u32(vc, instr->src[1], &shift_imm) &&
             (shift_imm == 16U || shift_imm == 24U)) {
            const struct pco_volcanic_reg zero =
               pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            struct pco_volcanic_int mov = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = s0,
               .src1 = zero,
               .src2 = zero,
               .src3 = zero,
               .src0_fmt = shift_imm == 16U ? PCO_VOLCANIC_INT_FMT_U16
                                            : PCO_VOLCANIC_INT_FMT_U8,
               .src0_elem = shift_imm == 16U ? 1U : 3U,
            };
            if (!vemit_int(vc, mov))
               return false;
            break;
         }
      }

      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1))
         return false;

      /* Hardware Volcanic BIT_LUT16 (0x38) 4-stage pipeline:
       *  - Pre-LUT in0: mask_en=1, mask_mode=0 (src0)
       *  - Pre-LUT in1: src_sel={0:SHFL, 1:REV, 2:LSL, 3:BYPASS},
       *                 val=src[tst_op0>>1], amt=src[sft2_mode>>2]
       *  - Post-LUT shift: sh_c={0:BYPASS, 1:LSL, 2:LSR, 3:ASR, 6:ROL},
       *                    amt=src[sft1_mode>>2]
       */
      if (sop == PCO_SHIFTOP_LSL) {
         /* Dynamic LSL: 2-dw shipping form (s0=amt, s1=val, tst_op0=2, sft2=0,
          * src_sel=2 LSL, mask_en=0, lut16=0xcccc, sh_c=0). Avoid INTERNAL in
          * src0 when staging SH shift amounts.
          */
         if (s1.bank == PCO_VOLCANIC_BANK_SH ||
             s1.bank == PCO_VOLCANIC_BANK_INTERNAL) {
            struct pco_volcanic_reg amt_tmp;
            if (!vemit_alloc_scratch_temp(vc, &amt_tmp) ||
                !vemit_reg_copy(vc, cc, amt_tmp, s1, false, false, false))
               return false;
            s1 = amt_tmp;
         }
         struct pco_volcanic_bit b = {
            .cc = cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .mask_en = false,
            .tst_op0 = 2,
            .src_sel = 2,
            .sft2_mode = 0,
            .lut = 0x0000ccccU,
            .sh_c = 0,
            .dst0 = dst,
            .dst1 = pco_vreg_none(),
            .src0 = s1,
            .src1 = s0,
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         };
         if (!vemit_bit(vc, b))
            return false;
         if (stage_dst && !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
            return false;
         break;
      }

      uint8_t post_sh_c = 0;
      switch (sop) {
      case PCO_SHIFTOP_SHR: post_sh_c = 2; break; /* LSR */
      case PCO_SHIFTOP_ASR_TWB:
      case PCO_SHIFTOP_ASR_PWB:
      case PCO_SHIFTOP_ASR_MTB:
      case PCO_SHIFTOP_ASR_FTB: post_sh_c = 3; break; /* ASR */
      case PCO_SHIFTOP_ROL: post_sh_c = 6; break; /* ROL */
      default:
         return false;
      }

      /* mask_mode=4 routes BIT.src1 (value) through LUT input 0.
       * sft1_mode=0 takes the post-LUT shift amount from BIT.src0.
       * Note: Volcanic hardware sh_c=2/3 (LSR/ASR) interprets amt[13:8] as an
       * optional bitfield extraction width when non-zero, AND post-LUT shifts
       * (sh_c != 0) must read src0 from TEMP or SC (never INTERNAL i0). Mask
       * dynamic LSR/ASR shift amounts with SC[78] (0x1f) into a dedicated
       * scratch TEMP above the live registers.
       */
      if ((post_sh_c == 2U || post_sh_c == 3U) &&
          !(s1.bank == PCO_VOLCANIC_BANK_SC && s1.index < PCO_VOLCANIC_SC_COUNT &&
            pco_volcanic_sc_table[s1.index] < 32U) &&
          !(s1.bank == PCO_VOLCANIC_BANK_TEMP &&
            s1.index < ARRAY_SIZE(vc->temp_u5) && vc->temp_u5[s1.index])) {
         uint32_t shift_imm = 0U;
         struct pco_volcanic_reg amt_src = s1;
         if (vresolve_const_u32(vc, instr->src[1], &shift_imm) && shift_imm < 32U) {
            if (amt_src.bank != PCO_VOLCANIC_BANK_TEMP) {
               struct pco_volcanic_reg amt_masked;
               if (!vemit_alloc_scratch_temp(vc, &amt_masked) ||
                   !vemit_reg_copy(vc, cc, amt_masked, amt_src, false, false, false))
                  return false;
               s1 = amt_masked;
            }
         } else {
            struct pco_volcanic_reg amt_masked;
            if (!vemit_alloc_scratch_temp(vc, &amt_masked))
               return false;
            if (amt_src.bank == PCO_VOLCANIC_BANK_SH) {
               struct pco_volcanic_reg sh_tmp;
               if (!vemit_stage_sh_to_int(vc, cc, amt_src, s0,
                                          pco_vreg_none(), &sh_tmp))
                  return false;
               amt_src = sh_tmp;
            }
            struct pco_volcanic_bit mask_amt = {
               .cc = cc,
               .sf = PCO_VOLCANIC_SF_NONE,
               .mask_en = true,
               .tst_op0 = 2,
               .src_sel = 3,
               .lut = 0x8888U,
               .dst0 = amt_masked,
               .dst1 = pco_vreg_none(),
               .src0 = amt_src,
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 78), /* 0x0000001f */
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            };
            if (!vemit_bit(vc, mask_amt))
               return false;
            s1 = amt_masked;
         }
      } else if (s1.bank == PCO_VOLCANIC_BANK_SH ||
                 s1.bank == PCO_VOLCANIC_BANK_INTERNAL) {
         struct pco_volcanic_reg amt_tmp;
         if (!vemit_alloc_scratch_temp(vc, &amt_tmp) ||
             !vemit_reg_copy(vc, cc, amt_tmp, s1, false, false, false))
            return false;
         s1 = amt_tmp;
      }

      struct pco_volcanic_bit b = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .sft1_mode = 0,
         .mask_mode = 4,
         .mask_en = true,
         .tst_op0 = 0,
         .src_sel = 3,
         .sft2_mode = 0,
         .lut = 0x0000aaaaU,
         .sh_c = post_sh_c,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s1,
         .src1 = s0,
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      if (stage_dst && !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
         return false;
      if (post_sh_c == 2U && rpt == 1U && orig_dst.bank == PCO_VOLCANIC_BANK_TEMP &&
          orig_dst.index < ARRAY_SIZE(vc->temp_u5) &&
          (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK)) {
         uint32_t shift_imm = 0U;
         bool u5 = (s1.bank == PCO_VOLCANIC_BANK_SC &&
                    s1.index < PCO_VOLCANIC_SC_COUNT &&
                    pco_volcanic_sc_table[s1.index] >= 27U &&
                    pco_volcanic_sc_table[s1.index] < 32U) ||
                   (vresolve_const_u32(vc, instr->src[1], &shift_imm) &&
                    shift_imm >= 27U && shift_imm < 32U);
         if (u5)
            vc->temp_u5[orig_dst.index] = true;
      }
      break;
   }

   case PCO_OP_UBFE: {
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;

      uint32_t off = 0U, width = 0U;
      if (vresolve_const_u32(vc, instr->src[1], &off) &&
          vresolve_const_u32(vc, instr->src[2], &width)) {
         if (width == 0U || off >= 32U) {
            if (!vemit_reg_copy(vc, cc, dst, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                false, false, false))
               return false;
            if (rpt == 1U && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                dst.index < ARRAY_SIZE(vc->temp_u5) &&
                (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK))
               vc->temp_u5[dst.index] = true;
            break;
         }
         const uint32_t mask = (width >= 32U) ? UINT32_MAX : ((1U << width) - 1U);
         const bool mask_redundant = (off + width >= 32U);
         const bool ubfe_u8_mid = ((off == 8U || off == 16U) && width == 8U);
         const bool ubfe_u8_hi = (off == 24U && width >= 8U);
         const bool ubfe_u16_hi = (off == 16U && width >= 16U);
         if (dst.bank == PCO_VOLCANIC_BANK_TEMP &&
             (s0.bank == PCO_VOLCANIC_BANK_TEMP ||
              s0.bank == PCO_VOLCANIC_BANK_INTERNAL ||
              s0.bank == PCO_VOLCANIC_BANK_VI ||
              s0.bank == PCO_VOLCANIC_BANK_SLOT) &&
             (ubfe_u8_mid ||
              ((ubfe_u8_hi || ubfe_u16_hi) &&
               (s0.bank != PCO_VOLCANIC_BANK_TEMP || s0.index >= 64U)))) {
            const struct pco_volcanic_reg zero =
               pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            struct pco_volcanic_int mov = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = s0,
               .src1 = zero,
               .src2 = zero,
               .src3 = zero,
               .src0_fmt = ubfe_u16_hi ? PCO_VOLCANIC_INT_FMT_U16
                                       : PCO_VOLCANIC_INT_FMT_U8,
               .src0_elem = ubfe_u16_hi ? 1U : (uint8_t)(off / 8U),
            };
            if (!vemit_int(vc, mov))
               return false;
            break;
         }
         /* Fused single-packet BIT_LUT16 mask-shift for constant UBFE with
          * off > 0 && off + width < 32: ((s0 & (mask << off)) >> off).
          */
         if (off > 0U && !mask_redundant &&
             dst.bank == PCO_VOLCANIC_BANK_TEMP &&
             (s0.bank == PCO_VOLCANIC_BANK_TEMP ||
              s0.bank == PCO_VOLCANIC_BANK_SC)) {
            int sc_off = pco_volcanic_sc_lookup(off);
            if (sc_off >= 0) {
               const uint32_t pre_mask = mask << off;
               const uint32_t inv_pre_mask = ~pre_mask;
               struct pco_volcanic_reg mask_reg = pco_vreg_none();
               uint16_t lut = 0x8888U;
               int sc_m = pco_volcanic_sc_lookup(pre_mask);
               int sc_i = pco_volcanic_sc_lookup(inv_pre_mask);
               if (sc_m >= 0) {
                  mask_reg = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_m);
                  lut = 0x8888U;
               } else if (sc_i >= 0) {
                  mask_reg = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_i);
                  lut = 0x2222U;
               } else {
                  const pco_common_data *cm = &vc->shader->data.common;
                  for (unsigned i = 0U; i < ARRAY_SIZE(vc->int_sh); ++i) {
                     if (!vc->int_sh[i].valid)
                        continue;
                     if (vc->int_sh[i].cc != PCO_VOLCANIC_CC_ALWAYS &&
                         vc->int_sh[i].cc != cc)
                        continue;
                     uint32_t iv = 0U;
                     uint16_t si = vc->int_sh[i].sh_idx;
                     bool have_iv = vc->int_sh[i].is_imm
                        ? ((iv = vc->int_sh[i].imm), true)
                        : (cm->const_pool_count &&
                           si >= cm->const_pool_sh_start &&
                           si < cm->const_pool_sh_start + cm->const_pool_count &&
                           ((iv = cm->const_pool[si - cm->const_pool_sh_start]), true));
                     if (!have_iv)
                        continue;
                     if (iv == pre_mask) {
                        mask_reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)i);
                        lut = 0x8888U;
                        break;
                     }
                     if (iv == inv_pre_mask) {
                        mask_reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)i);
                        lut = 0x2222U;
                        break;
                     }
                  }
                  if (mask_reg.bank == PCO_VOLCANIC_BANK_NONE) {
                     for (unsigned k = 0U; k < cm->const_pool_count; ++k) {
                        if (cm->const_pool[k] == pre_mask ||
                            cm->const_pool[k] == inv_pre_mask) {
                           struct pco_volcanic_reg sh_r =
                              pco_vreg(PCO_VOLCANIC_BANK_SH,
                                       (uint16_t)(cm->const_pool_sh_start + k));
                           if (!vemit_flush_all_int_promo(vc) ||
                               !vemit_stage_sh_to_int(vc, cc, sh_r, s0,
                                                      pco_vreg_none(), &mask_reg))
                              return false;
                           lut = (cm->const_pool[k] == pre_mask) ? 0x8888U : 0x2222U;
                           break;
                        }
                     }
                  }
               }
               if (mask_reg.bank != PCO_VOLCANIC_BANK_NONE &&
                   vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges),
                                mask_reg, &(uint32_t){ 0 })) {
                  if (!vemit_bit(vc, (struct pco_volcanic_bit){
                     .cc = cc,
                     .sf = PCO_VOLCANIC_SF_NONE,
                     .sft1_mode = 0,
                     .mask_mode = 4,
                     .mask_en = true,
                     .tst_op0 = 4, /* LUT in1 = src2 */
                     .src_sel = 3,
                     .sft2_mode = 0,
                     .lut = lut,
                     .sh_c = 2, /* LSR */
                     .dst0 = dst,
                     .dst1 = pco_vreg_none(),
                     .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_off),
                     .src1 = s0,
                     .src2 = mask_reg,
                     .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                  }))
                     return false;
                  if (width <= 5U && rpt == 1U &&
                      dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                      dst.index < ARRAY_SIZE(vc->temp_u5) &&
                      (cc == PCO_VOLCANIC_CC_ALWAYS ||
                       cc == PCO_VOLCANIC_CC_EXEC_MASK))
                     vc->temp_u5[dst.index] = true;
                  break;
               }
            }
         }
         struct pco_volcanic_reg val = s0;
         if (off > 0U) {
            struct pco_volcanic_reg c_off;
            if (!vemit_const_u32_ex(vc, off, dst.bank != PCO_VOLCANIC_BANK_TEMP, &c_off) ||
                !vemit_bit_lsr_u32(vc, cc, dst, val, c_off))
               return false;
            val = dst;
         }
         if (!mask_redundant && mask != UINT32_MAX) {
            struct pco_volcanic_reg c_mask;
            if (!vemit_const_u32_ex(vc, mask, dst.bank != PCO_VOLCANIC_BANK_TEMP, &c_mask) ||
                !vemit_bit_lut2(vc, cc, 0x8888U, dst, val, c_mask))
               return false;
         } else if (off == 0U) {
            if (!vemit_reg_copy(vc, cc, dst, val, false, false, false))
               return false;
         }
         if (width <= 5U && rpt == 1U && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
             dst.index < ARRAY_SIZE(vc->temp_u5) &&
             (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK))
            vc->temp_u5[dst.index] = true;
         break;
      }

      /* Dynamic UBFE: (val >> (off & 31)) & (~0u >> ((32 - width) & 31)).
       * Callers from NIR guard width == 0 via bcsel.
       */
      if (!vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      struct pco_volcanic_reg r_amt, r_sh, c_32;
      struct pco_volcanic_reg sc_1f = pco_vreg(PCO_VOLCANIC_BANK_SC, 78);
      if (!vemit_alloc_scratch_temp(vc, &r_amt) ||
          !vemit_alloc_scratch_temp(vc, &r_sh) ||
          !vemit_const_u32(vc, 32U, &c_32) ||
          !vemit_bit_lut2(vc, cc, 0x8888U, r_amt, s1, sc_1f) ||
          !vemit_bit_lsr_u32(vc, cc, r_sh, s0, r_amt) ||
          !vemit_reg_copy(vc, cc, r_amt, c_32, false, false, false) ||
          !vemit_stage_src(vc, cc, int_src01_ranges,
                           ARRAY_SIZE(int_src01_ranges), &s2) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r_amt, r_amt,
                         false, false, s2, true, false) ||
          !vemit_bit_lut2(vc, cc, 0x8888U, r_amt, r_amt, sc_1f) ||
          !vemit_bit_lsr_u32(vc, cc, r_amt,
                             pco_vreg(PCO_VOLCANIC_BANK_SC, 36), r_amt) ||
          !vemit_bit_lut2(vc, cc, 0x8888U, dst, r_sh, r_amt))
         return false;
      break;
   }

   case PCO_OP_IBFE: {
      struct pco_volcanic_reg orig_dst, dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &orig_dst) ||
          !vmap_ref(vc, instr->src[0], &s0))
         return false;

      dst = orig_dst;
      uint32_t dst_dummy;
      bool stage_dst = !vslot_encode(int_dst0_ranges, ARRAY_SIZE(int_dst0_ranges),
                                     orig_dst, &dst_dummy);

      uint32_t off = 0U, width = 0U;
      if (vresolve_const_u32(vc, instr->src[1], &off) &&
          vresolve_const_u32(vc, instr->src[2], &width)) {
         if (width == 0U || off >= 32U) {
            if (!vemit_reg_copy(vc, cc, orig_dst, pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                false, false, false))
               return false;
            break;
         }
         const uint32_t eff_width = MIN2(width, 32U - off);
         const uint32_t lsl_amt = 32U - off - eff_width;
         const uint32_t asr_amt = 32U - eff_width;
         if (lsl_amt == 0U && asr_amt == 0U) {
            if (!vemit_reg_copy(vc, cc, orig_dst, s0, false, false, false))
               return false;
            break;
         }
         if (stage_dst && !vemit_alloc_scratch_temp(vc, &dst))
            return false;
         const bool ibfe_s8 = (eff_width == 8U && (off % 8U) == 0U);
         const bool ibfe_s16 = (eff_width == 16U && (off == 0U || off == 16U));
         if ((ibfe_s8 || ibfe_s16) &&
             dst.bank == PCO_VOLCANIC_BANK_TEMP &&
             (s0.bank == PCO_VOLCANIC_BANK_TEMP ||
              s0.bank == PCO_VOLCANIC_BANK_INTERNAL ||
              s0.bank == PCO_VOLCANIC_BANK_VI ||
              s0.bank == PCO_VOLCANIC_BANK_SLOT) &&
             (lsl_amt > 0U ||
              s0.bank != PCO_VOLCANIC_BANK_TEMP || s0.index >= 64U)) {
            const struct pco_volcanic_reg zero =
               pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            struct pco_volcanic_int mov = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
               .dest_mask = true,
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = s0,
               .src1 = zero,
               .src2 = zero,
               .src3 = zero,
               .src0_fmt = ibfe_s8 ? PCO_VOLCANIC_INT_FMT_S8
                                   : PCO_VOLCANIC_INT_FMT_S16,
               .src0_elem = ibfe_s8 ? (uint8_t)(off / 8U)
                                    : (uint8_t)(off / 16U),
            };
            if (!vemit_int(vc, mov))
               return false;
            if (stage_dst &&
                !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
               return false;
            break;
         }
         struct pco_volcanic_reg val = s0;
         if (lsl_amt > 0U) {
            struct pco_volcanic_reg c_lsl;
            if (!vemit_const_u32_ex(vc, lsl_amt, dst.bank != PCO_VOLCANIC_BANK_TEMP, &c_lsl) ||
                !vemit_bit_lsl_u32(vc, cc, dst, val, c_lsl))
               return false;
            val = dst;
         }
         if (asr_amt > 0U) {
            struct pco_volcanic_reg c_asr;
            if (!vemit_const_u32_ex(vc, asr_amt, dst.bank != PCO_VOLCANIC_BANK_TEMP, &c_asr) ||
                !vemit_bit_asr_s32(vc, cc, dst, val, c_asr))
               return false;
         }
         if (stage_dst &&
             !vemit_reg_copy(vc, cc, orig_dst, dst, false, false, false))
            return false;
         break;
      }

      /* Branchless, predicate-free dynamic IBFE (safe under any cc and when
       * dst aliases s0/s1/s2; keeps at most 3 live scratch temps in the
       * 4-slot scratch ring):
       *   width == 0 || off >= 32  -> 0
       *   width >= 32 || off + width >= 32 -> (int32_t)val >> off
       *   else -> (int32_t)(val << (32 - off - width)) >> (32 - width)
       */
      if (!vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      struct pco_volcanic_reg r0, r1, r2, c_32;
      struct pco_volcanic_reg sc_0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      struct pco_volcanic_reg sc_5 = pco_vreg(PCO_VOLCANIC_BANK_SC, 80);
      struct pco_volcanic_reg sc_1f = pco_vreg(PCO_VOLCANIC_BANK_SC, 78);
      if (!vemit_alloc_scratch_temp(vc, &r0) ||
          !vemit_alloc_scratch_temp(vc, &r1) ||
          !vemit_alloc_scratch_temp(vc, &r2) ||
          !vemit_const_u32_slot(vc, 32U, &c_32))
         return false;

      /* r2 = w_ge32 = ((width >> 5) | -(width >> 5)) >> 31 (0 or ~0) */
      if (!vemit_bit_lsr_u32(vc, cc, r2, s2, sc_5) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r1,
                         sc_0, false, false, r2, true, false) ||
          !vemit_bit_lut2(vc, cc, 0xeeeeU, r2, r2, r1) ||
          !vemit_bit_asr_s32(vc, cc, r2, r2, sc_1f))
         return false;

      /* r1 = off_m = off & 31
       * r0 = d = (32 - (off_m + width)) & ~w_ge32
       * r2 = d_neg = (int32_t)d >> 31
       * r0 = lsl_amt = (d & ~d_neg) & 31
       * r1 = asr_amt = (off_m + lsl_amt) & 31
       */
      if (!vemit_bit_lut2(vc, cc, 0x8888U, r1, s1, sc_1f) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r0,
                         r1, false, false, s2, false, false) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r0,
                         r0, true, false, c_32, false, false) ||
          !vemit_bit_lut2(vc, cc, 0x2222U, r0, r0, r2) ||
          !vemit_bit_asr_s32(vc, cc, r2, r0, sc_1f) ||
          !vemit_bit_lut2(vc, cc, 0x2222U, r0, r0, r2) ||
          !vemit_bit_lut2(vc, cc, 0x8888U, r0, r0, sc_1f) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r1,
                         r1, false, false, r0, false, false) ||
          !vemit_bit_lut2(vc, cc, 0x8888U, r1, r1, sc_1f))
         return false;

      /* r0 = (int32_t)(val << lsl_amt) >> asr_amt (r2 avoids dst==amt). */
      if (!vemit_bit_lsl_u32(vc, cc, r2, s0, r0) ||
          !vemit_bit_asr_s32(vc, cc, r0, r2, r1))
         return false;

      /* r1 = off_ge32 = ((off >> 5) | -(off >> 5)) >> 31; clear if off >= 32. */
      if (!vemit_bit_lsr_u32(vc, cc, r1, s1, sc_5) ||
          !vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r2,
                         sc_0, false, false, r1, true, false) ||
          !vemit_bit_lut2(vc, cc, 0xeeeeU, r1, r1, r2) ||
          !vemit_bit_asr_s32(vc, cc, r1, r1, sc_1f) ||
          !vemit_bit_lut2(vc, cc, 0x2222U, r0, r0, r1))
         return false;

      /* r1 = w_nz = (width | -width) >> 31; clear if width == 0. */
      if (!vemit_int_add(vc, cc, PCO_VOLCANIC_INT_FMT_U32, r2,
                         sc_0, false, false, s2, true, false) ||
          !vemit_bit_lut2(vc, cc, 0xeeeeU, r1, s2, r2) ||
          !vemit_bit_asr_s32(vc, cc, r1, r1, sc_1f))
         return false;

      struct pco_volcanic_reg bit_dst = stage_dst ? r0 : orig_dst;
      if (!vemit_bit_lut2(vc, cc, 0x8888U, bit_dst, r0, r1))
         return false;
      if (stage_dst &&
          !vemit_reg_copy(vc, cc, orig_dst, bit_dst, false, false, false))
         return false;
      break;
   }

   case PCO_OP_BFI: {
      struct pco_volcanic_reg dst, s0, s1, s2;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &s0) ||
          !vmap_ref(vc, instr->src[1], &s1) ||
          !vmap_ref(vc, instr->src[2], &s2))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s0) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &s1) ||
          !vemit_stage_src(vc, cc, bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), &s2))
         return false;
      struct pco_volcanic_bit b = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .tst_op0 = 2,
         .src_sel = 3,
         .lut = 0xd8d8U,
         .dst0 = dst,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      if (!vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_MERGE_HALVES: {
      /* Select the lower half of src1 and upper half of src2, then rotate
       * the result by 16 so the two selected halves trade places.
       */
      struct pco_volcanic_bit b = {
         .cc = cc,
         .mask_en = true,
         .tst_op0 = 2,
         .src_sel = 3,
         .lut = 0xd8d8U,
         .sh_c = 6,
         .sft1_mode = 12,
         .dst1 = pco_vreg_none(),
      };
      struct pco_volcanic_reg amount;
      if (!vmap_ref(vc, instr->dest[0], &b.dst0) ||
          !vemit_const_u32_ex(vc, 0xffffU, b.dst0.bank != PCO_VOLCANIC_BANK_TEMP, &b.src0) ||
          !vmap_ref(vc, instr->src[1], &b.src1) ||
          !vmap_ref(vc, instr->src[0], &b.src2) ||
          !vemit_const_u32(vc, 16, &amount) ||
          !vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &b.src1) ||
          !vemit_stage_src(vc, cc, bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), &b.src2))
         return false;
      if (b.dst0.bank == PCO_VOLCANIC_BANK_TEMP && b.src1.bank == PCO_VOLCANIC_BANK_SH) {
         struct pco_volcanic_reg src = vemit_pick_scratch_int(vc, b.src2, pco_vreg_none());
         if (!vemit_sh_to_int(vc, cc, src, b.src1))
            return false;
         b.src1 = src;
      }
      b.src3 = vemit_pick_scratch_int(vc, b.src1, b.src2);
      if (!vemit_reg_copy(vc, cc, b.src3, amount, false, false, false) ||
          !vemit_bit(vc, b))
         return false;
      break;
   }

   case PCO_OP_LD_WGID: {
      struct pco_volcanic_reg dst, src;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[0], &src))
         return false;

      if (vget_wgid_mode(vc->shader->ctx->dev_info) == PCO_VOLCANIC_WGID_DMA_SPILL &&
          vemit_wgid_coeff_default_mode(vc) &&
          !vemit_wgid_spill_env_uncached(vc)) {
         /* The default coefficient shader writes vi0..vi2 at offsets 0/4/8.
          * Use the cached coherent 12B D0 load already used for buffer reads.
          */
         if (!vemit_wgid_spill(vc, dst, 0, 3))
            return false;
      } else {
         for (unsigned axis = 0; axis < 3; ++axis) {
            struct pco_volcanic_reg component = src;
            if (component.bank != PCO_VOLCANIC_BANK_SC)
               component.index += axis;
            if (!vemit_reg_copy(vc, cc, pco_vreg(dst.bank, dst.index + axis),
                                component, false, false, false))
               return false;
         }
      }
      break;
   }

   case PCO_OP_UDOT8: {
      struct pco_volcanic_reg dst, src;
      struct vwf_access access = { 0 };
      uint32_t d, s[3];
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vslot_encode(fop_dst0_ranges, ARRAY_SIZE(fop_dst0_ranges), dst, &d))
         return false;

      int shared_index = -1;
      for (unsigned i = 0; i < ARRAY_SIZE(s); i++) {
         if (!vmap_ref(vc, instr->src[i], &src) ||
             !vemit_stage_src(vc, cc, fop_src_ranges, ARRAY_SIZE(fop_src_ranges), &src))
            return false;
         /* A packet can read only one distinct shared register. */
         if (src.bank == PCO_VOLCANIC_BANK_SH) {
            if (shared_index < 0)
               shared_index = src.index;
            else if (shared_index != src.index) {
               struct pco_volcanic_reg tmp;
               if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                   !vemit_bit_mov(vc, cc, tmp, src))
                  return false;
               src = tmp;
            }
         }
         if (!vslot_encode(fop_src_ranges, ARRAY_SIZE(fop_src_ranges), src, &s[i]))
            return false;
         access.src[i] = (struct vwf_range)VWF_REG(src);
      }

      /* The two-word encoding has no inline wait and always sets W0.
       * With the wait word enabled, alternate W0/W1 like the other ALUs.
       */
      if (!vc->dot8_fw && vc->active_wf &&
          !vemit_ctrl(vc, (struct pco_volcanic_ctrl){ .op = PCO_VOLCANIC_CTRL_NOP }))
         return false;
      if (!vc->dot8_fw && vc->wf_batch_limit)
         if (!vemit_flush_ld_batch_d0(vc))
            return false;
      access.dst[0] = (struct vwf_range)VWF_REG(dst);
      uint8_t fw = 0, prod_wf;
      if (!vemit_wf_issue(vc, cc, &access, true, true, false, 0, NULL, &fw, &prod_wf))
         return false;
      const uint32_t sf = prod_wf == 2U ? BITFIELD_BIT(23) | BITFIELD_BIT(25)
                                       : BITFIELD_BIT(25);
      uint32_t words[4] = {
         0x18U | BITFIELD_BIT(6) | ((uint32_t)cc << 9) |
            (d << 11) | sf | ((s[0] & 31U) << 26),
         (s[0] >> 5) | (s[1] << 6) | (s[2] << 17),
         fw,
      };
      uint32_t packet[4];
      unsigned len = pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_DOT8, words,
                                             vc->dot8_fw ? 3U : 2U, packet);
      if (!vemit_append_words(vc, packet, len))
         return false;
      break;
   }

   case PCO_OP_LD_LOCAL:
      if (!vemit_local_mem(vc, cc, instr->dest[0], instr->src[0],
                           pco_ref_get_imm(instr->src[1]), true))
         return false;
      break;

   case PCO_OP_ST_LOCAL:
      return vemit_local_mem(vc, cc, instr->src[0], instr->src[1],
                             pco_ref_get_imm(instr->src[2]), false);

   case PCO_OP_ATOMIC_LOCAL:
      if (!vemit_ap_atomic(vc, cc, instr))
         return false;
      break;

   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BLOCK:
   case PCO_OP_LD: {
      /* dest[0] = ld(drc=src[0], burst_dwords=src[1], addr64=src[2]) */
      struct pco_volcanic_reg dst, addr, addr_off;
      if (!vmap_ref(vc, instr->dest[0], &dst) || !vmap_ref(vc, instr->src[2], &addr))
         return false;
      const bool bounded = instr->op == PCO_OP_LD_BOUNDED;
      const bool block = instr->op == PCO_OP_LD_BLOCK;
      const bool direct = instr->op == PCO_OP_LD_BUFFER ||
                          ((bounded || block) && addr.bank == PCO_VOLCANIC_BANK_SH);
      if (direct) {
         if (!vemit_buffer_temp(vc, cc, instr->src[3], &addr_off))
            return false;
      } else if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off)) {
         return false;
      }
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      unsigned dwords = pco_ref_get_imm(instr->src[1]);
      unsigned bytes = dwords * 4U;
      if (bytes == 0 || bytes > 2048U)
         return false;
      if (bounded && !vc->ld_block_unguarded) {
         struct pco_volcanic_reg offset, limit;
         const bool inplace_d1 = dwords == 1U && addr_off.bank == dst.bank &&
                                 addr_off.index == dst.index;
         if (cc != PCO_VOLCANIC_CC_EXEC_MASK ||
             !vmap_ref(vc, instr->src[4], &offset) ||
             !vmap_ref(vc, instr->src[5], &limit) ||
             !vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                                  inplace_d1 ? PCO_TST_OP_MAIN_GEQUAL
                                             : PCO_TST_OP_MAIN_LESS,
                                  offset, false, false, limit, false, false))
            return false;

         /* RA may reuse the address register for the load result. If a dword
          * replaces its own offset, only zero the lanes which don't load. The
          * others still need the offset. Invert the compare above so the zero
          * FOP.FMOV uses cc=P0 (2-dw) instead of cc=!P0 (3-dw); DMA.LD stays
          * 4-dw under !P0. Otherwise preserve any overlapping inputs before
          * zeroing the destination.
          */
         enum pco_volcanic_cc zero_cc = cc;
         if (inplace_d1) {
            zero_cc = PCO_VOLCANIC_CC_P0;
         } else if (addr_off.bank == dst.bank && addr_off.index >= dst.index &&
                    addr_off.index < dst.index + dwords) {
            struct pco_volcanic_reg saved;
            if (!vemit_alloc_scratch_temp(vc, &saved) ||
                !vemit_reg_copy(vc, cc, saved, addr_off, false, false, false))
               return false;
            addr_off = saved;
         }
         if (addr.bank == dst.bank && addr.index < dst.index + dwords &&
             dst.index < addr.index + 2U) {
            struct pco_volcanic_reg saved;
            if (!vemit_get_even_temp_pair(vc, &saved) ||
                !vemit_reg_copy(vc, cc, saved, addr, false, false, false) ||
                !vemit_reg_copy(vc, cc, pco_vreg(saved.bank, saved.index + 1U),
                                pco_vreg(addr.bank, addr.index + 1U),
                                false, false, false))
               return false;
            addr = saved;
         }
         for (unsigned i = 0; i < dwords; ++i) {
            if (!vemit_fmov_raw(vc, zero_cc, pco_vreg(dst.bank, dst.index + i),
                                pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                false, false, false))
               return false;
         }
         /* DMA only writes in-bounds lanes. Its inline wait orders the
          * zero-fill before the load, and there is no write after the load.
          */
         cc = inplace_d1 ? PCO_VOLCANIC_CC_NOT_P0 : PCO_VOLCANIC_CC_P0;
      }
      const bool bypass =
         pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_BYPASS;
      const bool cached_xyz =
         bytes == 12U && drc == 0U && cc == PCO_VOLCANIC_CC_EXEC_MASK &&
         addr.bank == PCO_VOLCANIC_BANK_SH &&
         addr_off.bank == PCO_VOLCANIC_BANK_TEMP && !bypass && vc->cached_ld;
      if (cached_xyz && vc->wf_tail_enabled) {
         if (!vwf_hazard(&vc->wf[1], (struct vwf_range)VWF_REG(addr_off), false)) {
            /* Keep W1-to-D0 isolation: never let the W1 republish mov defer
             * an open D0 load batch, and drain if one was already deferred.
             */
            if (vc->ld_batch_deferred_active && !vemit_flush_ld_batch_d0(vc))
               return false;
            const bool saved_defer = vc->dma_ld_defer_wait;
            vc->dma_ld_defer_wait = false;
            unsigned tries = 0U;
            do {
               if (tries++ >= 4U) {
                  vc->dma_ld_defer_wait = saved_defer;
                  mesa_loge("pco-volcanic: cached_xyz failed to reach active_wf=2 (tail mode, addr_off=%u.%u)",
                            addr_off.bank, addr_off.index);
                  return false;
               }
               if (!vemit_bit_mov(vc, cc, addr_off, addr_off)) {
                  vc->dma_ld_defer_wait = saved_defer;
                  return false;
               }
            } while (vc->active_wf != 2U);
            vc->dma_ld_defer_wait = saved_defer;
         }
      } else if (cached_xyz && vc->wf_batch_limit) {
         if (!vwf_hazard(&vc->wf[1], (struct vwf_range)VWF_REG(addr_off), false)) {
            if (vc->ld_batch_deferred_active && !vemit_flush_ld_batch_d0(vc))
               return false;
            const bool saved_defer = vc->dma_ld_defer_wait;
            vc->dma_ld_defer_wait = false;
            const bool ok_w1 = (!vc->active_wf || vemit_wf_nop(vc, vc->active_wf)) &&
                               vemit_bit_mov(vc, cc, addr_off, addr_off) &&
                               vemit_bit_mov(vc, cc, addr_off, addr_off);
            vc->dma_ld_defer_wait = saved_defer;
            if (!ok_w1)
               return false;
         }
      } else if (cached_xyz) {
         /* Cached SH+TEMP xyz bursts use the W1-to-D0 form on DXT. Leave
          * an existing W1 producer in place or republish the exact offset
          * through the normal W0/W1 dependency chain.
          */
         if (vc->active_wf != 2U && vc->ld_batch_deferred_active &&
             !vemit_flush_ld_batch_d0(vc))
            return false;
         const bool saved_defer = vc->dma_ld_defer_wait;
         vc->dma_ld_defer_wait = false;
         unsigned tries = 0U;
         while (vc->active_wf != 2U) {
            if (tries++ >= 4U) {
               vc->dma_ld_defer_wait = saved_defer;
               mesa_loge("pco-volcanic: cached_xyz failed to reach active_wf=2 (legacy mode, addr_off=%u.%u)",
                         addr_off.bank, addr_off.index);
               return false;
            }
            if (!vemit_bit_mov(vc, cc, addr_off, addr_off)) {
               vc->dma_ld_defer_wait = saved_defer;
               return false;
            }
         }
         vc->dma_ld_defer_wait = saved_defer;
      }
      const bool gfx_bypass = vc->shader->stage != MESA_SHADER_COMPUTE && bypass;
      struct pco_volcanic_dma ld = {
         .op = PCO_VOLCANIC_DMA_LD,
         .cc = cc,
         /* Volcanic hardware forbids Wait-Fence (sf=4/5) on DMA.LD: emit
          * Desched-Fence (sf=1/2, fence_set=1<<drc) with consumer fw=0.
          */
         .sf = (uint8_t)(1U + (drc & 1U)),
         .fence_set = (uint8_t)(1U << (drc & 1U)),
         .cache_bypass = gfx_bypass ||
            (vc->shader->stage == MESA_SHADER_COMPUTE && (bypass || !vc->cached_ld)),
         .cache_coherent = bypass ||
            (vc->shader->stage == MESA_SHADER_COMPUTE && vc->ld_coherent),
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = dst,
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(bytes == 2048U ? 0U : bytes)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (block) {
         if (vc->ld_block_unguarded) {
            /* Caller guarded this span with max_off < block_limit on a
             * P0_TRUE branch; all lanes here are strictly in-bounds.
             */
            if (!vemit_can_batch_load(vc, &ld))
               vemit_flip_load_fence(vc, &ld);
            if (!vemit_dma(vc, ld))
               return false;
            vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
            break;
         }
         struct pco_volcanic_reg offset = addr_off, limit, block_limit;
         if (cc != PCO_VOLCANIC_CC_EXEC_MASK || dwords > 4U ||
             (!direct && !vemit_buffer_temp(vc, cc, instr->src[3], &offset)) ||
             !vmap_ref(vc, instr->src[4], &limit) ||
             !vmap_ref(vc, instr->src[5], &block_limit) ||
             !vemit_ld_block(vc, ld, dwords, offset, limit, block_limit))
            return false;
         vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
         break;
      }
      const bool shared = vc->shader->stage == MESA_SHADER_COMPUTE &&
                          vc->shader->data.cs.global_shmem &&
                          addr.bank == PCO_VOLCANIC_BANK_SH &&
                          addr.index == vc->shader->data.cs.shmem.start;
      bool single_tile = false;
      if (vc->wf_tail_enabled && shared && dwords == 8 && !vc->ld_batch_count &&
          vc->shader->data.volcanic.stream_packed_mma) {
         pco_instr *next = pco_next_instr(instr);
         while (next && next->parent_block == instr->parent_block &&
                (next->op == PCO_OP_WDF || next->op == PCO_OP_KEEP_DMA_OFFSET))
            next = pco_next_instr(next);
         /* An immediately consumed row has no later load to batch.
          * D1 can wait inline on the W0 address producer.
          */
         single_tile = next && next->parent_block == instr->parent_block &&
                       (next->op == PCO_OP_PACKED_FMAD || next->op == PCO_OP_MBYP);
      }
      if (!cached_xyz &&
          ((bounded && !vc->ld_block_unguarded) || single_tile ||
           ((shared || vc->wf_tail_enabled) && !vemit_can_batch_load(vc, &ld)) || vc->dma_ld_alt) &&
          vc->active_wf == ld.fence_set) {
         /* The descheduled load self-synchronizes, so D0/D1 can be chosen
          * independently of the PCO DRC. Wait on the other fence inline.
          */
         ld.sf = 3U - ld.sf;
         ld.fence_set = 3U - ld.fence_set;
      }
      if (!vemit_dma(vc, ld))
         return false;
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      break;
   }

   case PCO_OP_ST32_BUFFER:
   case PCO_OP_ST32: {
      /* st32(data=src[0], drc=src[1], burst_dwords=src[2], addr64=src[3], cov=src[4]) */
      if (instr->op == PCO_OP_ST32 && !pco_ref_is_null(instr->src[4]))
         return false;
      struct pco_volcanic_reg data, addr, addr_off;
      if (!vmap_ref(vc, instr->src[3], &addr))
         return false;
      if (instr->op == PCO_OP_ST32_BUFFER) {
         if (!vemit_buffer_temp(vc, cc, instr->src[0], &data) ||
             !vemit_buffer_temp(vc, cc, instr->src[4], &addr_off))
            return false;
      } else if (!vmap_ref(vc, instr->src[0], &data) ||
                 !vemit_resolve_dma_addr(vc, cc, &addr, &addr_off)) {
         return false;
      }
      unsigned drc = pco_ref_get_drc(instr->src[1]);
      unsigned dwords = pco_ref_get_imm(instr->src[2]);
      unsigned bytes = dwords * 4U;
      if (bytes == 0 || bytes > 2048U)
         return false;
      /* A single slot reads its private scratch through the same MCU. */
      const bool local = pco_instr_get_workgroup_local(instr) && vc->cached_ld;
      const bool compute = vc->shader->stage == MESA_SHADER_COMPUTE;
      /* Coherent/volatile stores and captured vertex outputs bypass/write through MCU. */
      const bool write_through =
         pco_instr_get_mcu_cache_mode_st(instr) == PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH;
      const bool gfx_write_through = !compute && write_through;
      const bool write_through_dma =
         gfx_write_through || (compute && !local && write_through);
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = cc,
         /* Volcanic SF=4/5 sets Wait-Fence 0/1; fence_set is desched-wait (0). */
         .sf = (uint8_t)(4U + (drc & 1U)),
         .fence_set = 0U,
         .cache_bypass = write_through_dma || (compute && !(local || vc->st_cached)),
         .cache_coherent = write_through_dma || (compute && (vc->ld_coherent || !vc->st_cached)),
         .data = data,
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(bytes == 2048U ? 0U : bytes)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, st))
         return false;
      /* Volcanic DXT-48-1536 DMA.ST shaders terminate with CTRL.END waiting on
       * the store's Wait-Fence (tracked inside vemit_dma -> func_dma_st_wait_mask).
       */
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      if (gfx_write_through || (!vc->skip_st_idf && compute && vc->shader->data.cs.global_shmem)) {
         /* The store wait fence releases its USC sources. Drain MCU writes
          * with IDF and a D0 wait. A TEMP address is only defined for active
          * lanes that executed the store.
          */
         struct pco_volcanic_dma idf = {
            .op = PCO_VOLCANIC_DMA_IDF,
            .cc = gfx_write_through ? cc : PCO_VOLCANIC_CC_ALWAYS,
            .sf = 1U,
            .fence_set = 1U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = gfx_write_through ? addr :
               pco_vreg(PCO_VOLCANIC_BANK_SH, vc->shader->data.cs.shmem.start),
            .addr_off = pco_vreg_none(),
            .dst = pco_vreg_none(),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         if (!vemit_dma(vc, idf))
            return false;
         struct pco_volcanic_ctrl idf_wait = {
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = 1U,
         };
         if (!vemit_ctrl(vc, idf_wait))
            return false;
         vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      }
      break;
   }

   case PCO_OP_ST_TILED: {
      /* st.tiled(data=src[0], dsize=src[1], drc=src[2], chans=src[3],
       *          addr_data=src[4], cov=src[5])
       */
      if (pco_ref_get_imm(instr->src[1]) != PCO_DSIZE_32BIT)
         return false;
      struct pco_volcanic_reg data, addr, addr_off, cov;
      if (!vmap_ref(vc, instr->src[0], &data) ||
          !vmap_ref(vc, instr->src[4], &addr) ||
          !vmap_ref(vc, instr->src[5], &cov) ||
          !vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[2]);
      unsigned chans = pco_ref_get_imm(instr->src[3]);
      unsigned bytes = chans * 4U;
      if (bytes == 0 || bytes > 2048U)
         return false;
      if (cc != PCO_VOLCANIC_CC_EXEC_MASK && cc != PCO_VOLCANIC_CC_ALWAYS &&
          cc != PCO_VOLCANIC_CC_P0)
         return false;
      if (!vemit_compare_to_p0(vc, cc, PCO_TST_TYPE_MAIN_U32,
                               PCO_TST_OP_MAIN_NOTEQUAL, cov, false, false,
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                               false, false))
         return false;
      const bool write_through =
         pco_instr_get_mcu_cache_mode_st(instr) ==
         PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH;
      const enum pco_volcanic_cc st_cc = PCO_VOLCANIC_CC_P0;
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = st_cc,
         .sf = (uint8_t)(4U + (drc & 1U)),
         .fence_set = 0U,
         .cache_bypass = write_through,
         .cache_coherent = write_through,
         .data = data,
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                                 (uint16_t)(bytes == 2048U ? 0U : bytes)),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, st))
         return false;
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      if (write_through) {
         struct pco_volcanic_dma idf = {
            .op = PCO_VOLCANIC_DMA_IDF,
            .cc = st_cc,
            .sf = 1U,
            .fence_set = 1U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = addr,
            .addr_off = pco_vreg_none(),
            .dst = pco_vreg_none(),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            .aux_state = pco_vreg_none(),
         };
         if (!vemit_dma(vc, idf) ||
             !vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                .op = PCO_VOLCANIC_CTRL_NOP,
                .fence_wait = 1U,
             }))
            return false;
         vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      }
      break;
   }

   case PCO_OP_ATOMIC: {
      /* dest[0] = atomic(drc=src[0], addr_data=src[1] -> [addr_lo, addr_hi, data]) */
      struct pco_volcanic_reg dst, addr_data, addr_off;
      enum pco_volcanic_dma_atomop aop;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &addr_data) ||
          !vmap_atom_op(pco_instr_get_atom_op(instr), &aop))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      struct pco_volcanic_reg data =
         pco_vreg(addr_data.bank, (uint16_t)(addr_data.index + 2U));
      struct pco_volcanic_reg addr = addr_data;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      const struct pvr_device_info *dev_info = vc->shader->ctx->dev_info;
      const uint32_t cdm_csf =
         dev_info ? PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U)
                  : 5U;
      uint16_t bytes = (aop == PCO_VOLCANIC_ATOM_CMPXCHG) ? 8U : 4U;
      struct pco_volcanic_dma at = {
         .op = PCO_VOLCANIC_DMA_ATOM32,
         .atomop = aop,
         .cc = cc,
         /* Volcanic hardware forbids Wait-Fence (sf=4/5) on DMA.ATOM32: emit
          * Desched-Fence (sf=1/2, fence_set=1<<drc) with consumer fw=0.
          */
         .sf = (uint8_t)(1U + (drc & 1U)),
         .fence_set = (uint8_t)(1U << (drc & 1U)),
         /* On CSF5, coherent alone still loses updates when workgroups
          * contend on one word. Bypass for both SSBO and global atomics,
          * including operations whose return value is unused.
          */
         .cache_bypass = cdm_csf <= 5U ||
                         pco_instr_get_mcu_cache_mode_ld(instr) == PCO_MCU_CACHE_MODE_LD_BYPASS,
         .cache_coherent = true,
         .data = data,
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = dst,
         .stride_src = pco_vreg_none(),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, bytes),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, at))
         return false;
      vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
      break;
   }

   case PCO_OP_IDF: {
      if (pco_ref_is_null(instr->src[1])) {
         /* A barrier alongside flat-local shared memory can also order
          * external accesses, independent of a backing shared-memory BO.
          */
         const bool tex_inval = pco_instr_get_tex_inval(instr);
         if (!vemit_membarrier(vc, tex_inval))
            return false;
         if (!tex_inval && !vc->active_wf && vnext_is_csf5_wgbarrier(vc, instr)) {
            vc->mcu_drained = true;
            vc->mcu_d0_pending = true;
            return true;
         }
         if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                .op = PCO_VOLCANIC_CTRL_NOP, .fence_wait = 1U,
             }))
            return false;
         /* MEMBARRIER2 drops cached texels without guaranteeing earlier stores
          * have landed, so only MEMBARRIER3 sets mcu_drained. MEMBARRIER2 does
          * not issue stores, so it preserves an already-drained state.
          */
         vc->mcu_drained = tex_inval ? was_mcu_drained : true;
         return true;
      }
      if (pco_instr_get_workgroup_local(instr) && !vc->single_slot_idf) {
         /* Single-slot barriers only need to drain an outstanding store
          * Wait-Fence. An intervening instruction or the originating block's
          * exit already drains older writes.
          */
         if ((vc->wf_batch_limit ? vc->wf_stores != 0 : vc->active_wf_is_store) &&
             !vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                .op = PCO_VOLCANIC_CTRL_NOP,
             }))
            return false;
         break;
      }
      if (vc->shader->stage == MESA_SHADER_COMPUTE &&
          vc->shader->data.cs.global_shmem &&
          vnext_is_csf5_wgbarrier(vc, instr)) {
         /* The immediately following CSF5 workgroup barrier emits
          * DMA.MEMBARRIER3 (draining earlier MCU writes) and WGBARRIER(fw=1).
          */
         unsigned drc = pco_ref_get_drc(instr->src[0]);
         vc->drc_wait_fence_mask &= (uint8_t)~(1U << (drc & 1U));
         vc->mcu_drained = was_mcu_drained;
         vc->mcu_idf_deferred = true;
         return true;
      }
      struct pco_volcanic_reg addr, addr_off;
      if (!vmap_ref(vc, instr->src[1], &addr))
         return false;
      if (!vemit_resolve_dma_addr(vc, cc, &addr, &addr_off))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      uint8_t idf_fset = (uint8_t)(1U << (drc & 1U));
      struct pco_volcanic_dma idf = {
         .op = PCO_VOLCANIC_DMA_IDF,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         /* Volcanic DMA.IDF (op=8) uses Desched-Fence (sf=1/2, fence_set=1<<drc),
          * stride=1/burst=1, and W3[27:26]=0b11 (bypass+coherent), followed by
          * CTRL.NOP draining that fence.
          */
         .sf = (uint8_t)(1U + (drc & 1U)),
         .fence_set = idf_fset,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = addr,
         .addr_off = addr_off,
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, idf))
         return false;
      struct pco_volcanic_ctrl idf_wait = {
         .op = PCO_VOLCANIC_CTRL_NOP,
         .fence_wait = idf_fset,
      };
      if (!vemit_ctrl(vc, idf_wait))
         return false;
      vc->drc_wait_fence_mask &= (uint8_t)~idf_fset;
      break;
   }

   case PCO_OP_MUTEX: {
      unsigned mid = pco_ref_get_imm(instr->src[0]);
      enum pco_mutex_op mop = pco_instr_get_mutex_op(instr);
      /* Native Volcanic workgroup barrier lowered from nir_intrinsic_barrier:
       * flush spilled global_shmem stores via DMA.MEMBARRIER3 (op=3, cc=ALWAYS,
       * D0 sf=1/fset=1, W3[27:26]=11, all reg operands NONE), then emit 1-dword
       * hardware CTRL.WGBARRIER draining D0 (fw=1 -> 0x8000075c) or any active
       * Wait-Fence.
       */
      if (mid == PCO_MUTEX_ID_BARRIER && mop == PCO_MUTEX_OP_RELEASE_WAKEUP) {
         const uint32_t cdm_csf = vemit_cdm_csf(vc);
         uint8_t wgb_fw = vc->mcu_d0_pending ? 1U : 0U;
         vc->mcu_d0_pending = false;
         vc->mcu_idf_deferred = false;
         if (vc->shader->stage == MESA_SHADER_COMPUTE &&
             vc->shader->data.cs.global_shmem &&
             cdm_csf >= 5U && !was_mcu_drained) {
            if (!vemit_membarrier(vc, false))
               return false;
            wgb_fw = 1U;
         }
         if (cdm_csf < 5U) {
            struct pco_volcanic_ap ap_bar = {
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf_type = 2U,
               .sf_sub = 0U,
               .fence_set = 0U,
               .fence_wait = wgb_fw,
               .lm_off = PCO_VOLCANIC_CSF4_BARRIER_CS_REG,
               .op = 3U,
               .barrier_mode = 2U,
               .reinit = true,
            };
            if (!vemit_ap(vc, ap_bar))
               return false;
         } else {
            struct pco_volcanic_ctrl wgbar = {
               .op = PCO_VOLCANIC_CTRL_WGBARRIER,
               .bcc = 0U,
               .fence_wait = wgb_fw,
            };
            if (!vemit_ctrl(vc, wgbar))
               return false;
         }
         break;
      }
      if (vc->mcu_d0_pending) {
         if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                .op = PCO_VOLCANIC_CTRL_NOP, .fence_wait = 1U,
             }))
            return false;
         vc->mcu_d0_pending = false;
      }
      struct pco_volcanic_ctrl mtx = {
         .op = PCO_VOLCANIC_CTRL_MUTEX,
         .bcc = 1,
         .mutex_id = (uint8_t)(mid & 0xfU),
         .flag_a = (mop == PCO_MUTEX_OP_LOCK),
         .flag_b = (mop == PCO_MUTEX_OP_RELEASE_SLEEP ||
                    mop == PCO_MUTEX_OP_RELEASE_WAKEUP),
      };
      if (!vemit_ctrl(vc, mtx))
         return false;
      break;
   }

   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDSM:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDEND: {
      memset(vc->temp_copy_of, 0, sizeof(vc->temp_copy_of));
      /* Rogue PCO's pco_emc_ref() emits `cndst always emc, pco_zero, 1` to
       * initialize its explicit EMC temp register. Volcanic uses a hardware
       * execution-mask counter initialized to 0 automatically; emitting a
       * redundant 0x8000101e CNDST ALWAYS before a predicated CNDST leaves two
       * CNDSTs paired with one CNDEND.
       */
      if (instr->op == PCO_OP_CNDST &&
          pco_instr_has_cnd(instr) &&
          pco_instr_get_cnd(instr) == PCO_CND_ALWAYS &&
          pco_ref_is_reg(instr->src[0]) &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_CONST)
         break;

      enum pco_volcanic_cond_op cop =
         instr->op == PCO_OP_CNDST ? PCO_VOLCANIC_COND_CNDST :
         instr->op == PCO_OP_CNDEF ? PCO_VOLCANIC_COND_CNDEF :
         instr->op == PCO_OP_CNDSM ? PCO_VOLCANIC_COND_CNDSM :
         instr->op == PCO_OP_CNDLT ? PCO_VOLCANIC_COND_CNDLT :
                                     PCO_VOLCANIC_COND_CNDEND;
      uint8_t cond_p0 = 0U;
      uint16_t cond_adj = 0U;
      if (cop == PCO_VOLCANIC_COND_CNDSM) {
         /* Volcanic CNDSM (op=2) encodes its 11-bit target EMC value
          * (loop_nestings + 1 for continue, + 2 for break) in `adj` with
          * `p0 = 0`. Emitting `adj = 0` is hardware RESET_EP (a no-op),
          * causing infinite loops on break/continue. Resolve the constant
          * from src[1] (imm, CONST reg, or preceding movi32/mov in block)
          * and fail closed if unresolved.
          */
         uint32_t val = 0U;
         pco_ref s1 = instr->src[1];
         bool found = vref_const_val(s1, &val);
         if (!found && pco_ref_is_reg(s1) && instr->parent_block) {
            const enum pco_reg_class cls = pco_ref_get_reg_class(s1);
            const unsigned idx = s1.val;
            for (struct list_head *n = instr->link.prev;
                 n != &instr->parent_block->instrs;
                 n = n->prev) {
               const pco_instr *prev = list_entry(n, pco_instr, link);
               bool writes_s1 = false;
               for (unsigned d = 0; d < prev->num_dests; ++d) {
                  if (pco_ref_is_reg(prev->dest[d]) &&
                      pco_ref_get_reg_class(prev->dest[d]) == cls &&
                      prev->dest[d].val == idx) {
                     writes_s1 = true;
                     break;
                  }
               }
               if (!writes_s1)
                  continue;
               if (prev->op == PCO_OP_MOVI32 || prev->op == PCO_OP_MOV ||
                   prev->op == PCO_OP_MBYP)
                  found = vref_const_val(prev->src[0], &val);
               break;
            }
         }
         if (!found || val == 0U || val > 2047U)
            return false;
         cond_adj = (uint16_t)val;
      } else {
         uint16_t emc_adj = pco_ref_is_imm(instr->src[1])
                               ? (uint16_t)pco_ref_get_imm(instr->src[1])
                               : 0U;
         if (emc_adj > 6U)
            return false;
         cond_p0 = (uint8_t)emc_adj;
      }
      /* Volcanic ISA_COND cc2 ({W0[14], W0[6]}) encodes both predicate select
       * and polarity: 0=ALWAYS, 1=P0_TRUE (p0), 2=NEVER, 3=P0_FALSE (!p0).
       * W0[16] (neg0) is INIT_EMC (reset EMC=0 before op) and MUST ONLY be set
       * once at function entry via standalone INITEMC (0x8001001e); setting it
       * on nested/loop CNDST wipes EMC and resurrects inactive/broken-out lanes.
       */
      bool neg0 = false;
      uint8_t cc2 = 0;
      if (pco_instr_has_cnd(instr)) {
         switch (pco_instr_get_cnd(instr)) {
         case PCO_CND_ALWAYS:   cc2 = 0; break;
         case PCO_CND_P0_TRUE:  cc2 = 1; break;
         case PCO_CND_NEVER:    cc2 = 2; break;
         case PCO_CND_P0_FALSE: cc2 = 3; break;
         default:               return false;
         }
      }
      /* Tail1 can consume the predecessor fence on the join packet,
       * including a DMA.ST wait-fence. Keep the D0 pack handoff and the
       * legacy sequences explicit.
       */
      if ((cop == PCO_VOLCANIC_COND_CNDEND || cop == PCO_VOLCANIC_COND_CNDEF) &&
          cc == PCO_VOLCANIC_CC_ALWAYS && vc->optimize_waits &&
          !vc->wf0_from_mov_d0) {
         if (!vcond_fold_slot_wait(vc))
            return false;
      } else if ((cop == PCO_VOLCANIC_COND_CNDEND ||
                  cop == PCO_VOLCANIC_COND_CNDEF) &&
                 vc->active_wf &&
                 (cc != PCO_VOLCANIC_CC_ALWAYS || !vc->optimize_waits ||
                  vc->wf0_from_mov_d0)) {
         if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
                .op = PCO_VOLCANIC_CTRL_NOP,
             }))
            return false;
      }
      struct pco_volcanic_cond c = {
         .op = cop,
         .cc = cc,
         .cc2 = cc2,
         .sf = 4, /* hardware default */
         .p0 = cond_p0,
         .p1 = 0,
         .neg0 = neg0,
         .adj = cond_adj,
      };
      if (!vemit_cond(vc, c))
         return false;
      break;
   }

   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT: {
      memset(vc->temp_copy_of, 0, sizeof(vc->temp_copy_of));
      enum pco_volcanic_ctrl_op br_op = PCO_VOLCANIC_CTRL_BR;
      uint8_t br_dst = 0;
      uint8_t bcc = 0;
      if (vc->brlt_depth &&
          instr == vc->brlt_stack[vc->brlt_depth - 1U].br_back_instr) {
         br_op = PCO_VOLCANIC_CTRL_BRLT;
         br_dst = vc->brlt_stack[vc->brlt_depth - 1U].slot_idx;
         bcc = 1; /* ANYPET (hardware-verified on CXTP CSF4 + DXT CSF5) */
      } else if (pco_instr_has_branch_cnd(instr)) {
         switch (pco_instr_get_branch_cnd(instr)) {
         case PCO_BRANCH_CND_ALLINST:
            bcc = 2;
            break;
         case PCO_BRANCH_CND_ANYINST:
            bcc = 1;
            break;
         case PCO_BRANCH_CND_EXEC_COND:
            if (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK) {
               bcc = 0;
            } else {
               /* Volcanic CTRL.BRLT (op=2) is a counted SLOT-register loop
                * branch (--sl[dst] != 0 && ANYPET), not a p0 branch; loops
                * lower to CTRL.BR (op=0, bcc=1 ANYPET) before epilogue CNDEND.
                */
               return false;
            }
            break;
         default:
            return false;
         }
      }
      bool link = pco_instr_has_link(instr) && pco_instr_get_link(instr);
      uint8_t fw = vemit_consume_wait(vc);
      if (br_op == PCO_VOLCANIC_CTRL_BRLT && br_dst < VSLOT_EXEC_MASK)
         fw |= vc->slot_ctrl_fence[br_dst];
      if (vc->wf_batch_limit && !vemit_wf_split_wait(vc, &fw))
         return false;
      struct vbr_patch patch = {
         .br_dword = vemit_cur_dword(vc),
         .instr = instr,
         .op = br_op,
         .bcc = bcc,
         .dst = br_dst,
         .link = link,
         .fence_wait = fw,
         .kind = instr->op == PCO_OP_BR           ? VBR_TARGET_CF_NODE :
                 instr->op == PCO_OP_BR_NEXT      ? VBR_TARGET_NEXT_INSTR :
                                                    VBR_TARGET_SKIP_NEXT_INSTR,
      };
      util_dynarray_append(&vc->br_patches, patch);
      /* Reserve 2 dwords so any signed 30-bit relative offset patches in-place. */
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = br_op,
             .bcc = bcc,
             .dst = br_dst,
             .link = link,
             .fence_wait = fw,
             .imm = 0,
             .min_words = 2,
          }))
         return false;
      break;
   }

   case PCO_OP_UVSW_WRITE:
   case PCO_OP_UVSW_EMIT:
   case PCO_OP_UVSW_ENDTASK:
   case PCO_OP_UVSW_EMIT_ENDTASK:
   case PCO_OP_UVSW_WRITE_EMIT_ENDTASK: {
      enum pco_volcanic_emi_op eop =
         instr->op == PCO_OP_UVSW_WRITE              ? PCO_VOLCANIC_EMI_UVSW_WRITE :
         instr->op == PCO_OP_UVSW_EMIT               ? PCO_VOLCANIC_EMI_UVSW_EMIT :
         instr->op == PCO_OP_UVSW_ENDTASK            ? PCO_VOLCANIC_EMI_UVSW_ENDTASK :
         instr->op == PCO_OP_UVSW_EMIT_ENDTASK       ? PCO_VOLCANIC_EMI_UVSW_EMIT_ENDTASK :
                                                       PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK;
      bool has_write = (instr->op == PCO_OP_UVSW_WRITE ||
                        instr->op == PCO_OP_UVSW_WRITE_EMIT_ENDTASK);
      struct pco_volcanic_reg val = pco_vreg_none();
      uint16_t slot = 0;
      if (has_write) {
         if (!vmap_ref(vc, instr->src[0], &val))
            return false;
         slot = (uint16_t)pco_ref_get_imm(instr->src[1]);
      }
      if (eop == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK &&
          cc != PCO_VOLCANIC_CC_ALWAYS && cc != PCO_VOLCANIC_CC_EXEC_MASK)
         return false;
      enum pco_volcanic_cc emi_cc =
         (eop == PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK)
            ? PCO_VOLCANIC_CC_EXEC_MASK
            : ((cc == PCO_VOLCANIC_CC_ALWAYS) ? PCO_VOLCANIC_CC_EXEC_MASK : cc);
      for (unsigned r = 0; r < rpt; ++r) {
         struct pco_volcanic_reg v =
            has_write && val.bank != PCO_VOLCANIC_BANK_SC && val.bank != PCO_VOLCANIC_BANK_SLOT
               ? pco_vreg(val.bank, (uint16_t)(val.index + r))
               : val;
         if (has_write &&
             !vemit_stage_src(vc, emi_cc, emi_src1_ranges, ARRAY_SIZE(emi_src1_ranges), &v))
            return false;
         struct pco_volcanic_emi e = {
            .op = eop,
            .cc = emi_cc,
            .sf = PCO_VOLCANIC_SF_NONE,
            .src0 = has_write ? pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)(slot + r))
                              : pco_vreg_none(),
            .src1 = v,
            .dst = pco_vreg_none(),
         };
         if (!vemit_emi(vc, e))
            return false;
      }
      break;
   }

   case PCO_OP_FITR:
   case PCO_OP_FITRP: {
      bool persp = (instr->op == PCO_OP_FITRP);
      struct pco_volcanic_reg dst, csrc, wcf = pco_vreg_none();
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &csrc))
         return false;
      if (persp && !vmap_ref(vc, instr->src[2], &wcf))
         return false;
      if (csrc.bank != PCO_VOLCANIC_BANK_CF ||
          (persp && wcf.bank != PCO_VOLCANIC_BANK_CF))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      unsigned cnt = pco_ref_get_imm(instr->src[persp ? 3 : 2]);
      struct pco_volcanic_itr it = {
         .cc = cc,
         .sf = (drc & 1U) ? PCO_VOLCANIC_SF_1 : PCO_VOLCANIC_SF_0,
         .fence_set = 0U,
         .persp_mode = persp ? 1 : 0,
         .sat = pco_instr_get_sat(instr),
         .itr_mode = (uint8_t)pco_instr_get_itr_mode(instr),
         .count = (uint8_t)cnt,
         .coeff_src = pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)(csrc.index / 3U)),
         .coeff_idx = pco_vreg_none(),
         .w_coeff = persp ? pco_vreg(PCO_VOLCANIC_BANK_CF, (uint16_t)(wcf.index / 3U))
                          : pco_vreg(PCO_VOLCANIC_BANK_CF, 0U),
         .w_idx = pco_vreg_none(),
         .dst = dst,
         .sample_mask = pco_vreg_none(),
         .fsc = pco_vreg_none(),
      };
      if (!vemit_itr(vc, it))
         return false;
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      break;
   }

   case PCO_OP_SMP_WRT: {
      const enum pco_dim dim = pco_instr_get_dim(instr);
      const bool is_array = pco_instr_get_array(instr);
      unsigned base_coords = 0U;
      switch (dim) {
      case PCO_DIM_1D:
         base_coords = 1U;
         break;
      case PCO_DIM_2D:
         base_coords = 2U;
         break;
      case PCO_DIM_3D:
         base_coords = 3U;
         break;
      default:
         mesa_loge("pco-volcanic: unsupported smp.wrt dim %u", (unsigned)dim);
         return false;
      }
      if (dim == PCO_DIM_3D && is_array) {
         mesa_loge("pco-volcanic: unsupported arrayed 3D smp.wrt");
         return false;
      }

      struct pco_volcanic_reg img, coord;
      if (!vmap_ref(vc, instr->src[1], &img) ||
          !vmap_ref(vc, instr->src[2], &coord)) {
         mesa_loge("pco-volcanic: smp.wrt vmap_ref failed (src1.type=%u src2.type=%u)",
                   (unsigned)instr->src[1].type, (unsigned)instr->src[2].type);
         return false;
      }
      if ((img.bank != PCO_VOLCANIC_BANK_SH &&
           img.bank != PCO_VOLCANIC_BANK_TEMP &&
           img.bank != PCO_VOLCANIC_BANK_VI &&
           img.bank != PCO_VOLCANIC_BANK_SLOT) ||
          (coord.bank != PCO_VOLCANIC_BANK_TEMP &&
           coord.bank != PCO_VOLCANIC_BANK_VI)) {
         mesa_loge("pco-volcanic: invalid smp.wrt operand bank (img=%u:%u coord=%u:%u)",
                   (unsigned)img.bank, img.index,
                   (unsigned)coord.bank, coord.index);
         return false;
      }

      unsigned raw_chans = 4U;
      if (instr->num_srcs > 5 && pco_ref_is_imm(instr->src[5]))
         raw_chans = pco_ref_get_imm(instr->src[5]);
      unsigned write_bytes =
         (raw_chans & 0x80U) ? (raw_chans & 0x7fU) : (raw_chans * 4U);
      if (write_bytes != 1U && write_bytes != 2U && write_bytes != 4U &&
          write_bytes != 8U && write_bytes != 16U) {
         mesa_loge("pco-volcanic: invalid smp.wrt byte width %u", write_bytes);
         return false;
      }

      unsigned tap_coord_count = base_coords + (is_array ? 1U : 0U);
      unsigned data_off = base_coords;
      if (pco_instr_get_proj(instr))
         data_off++;
      if (is_array)
         data_off++;
      if (pco_instr_get_pplod(instr))
         data_off++;
      if (pco_instr_get_tao(instr))
         data_off += 2U;
      if (pco_instr_get_soo(instr) || pco_instr_get_sno(instr))
         data_off++;

      struct pco_volcanic_reg tap_addr;
      /* TAP and DMA.ST accept unaligned TEMP pairs on 0x70244810/0x71244812. */
      if (!vemit_get_temp_pair_align(vc, 1U, &tap_addr)) {
         mesa_loge("pco-volcanic: smp.wrt failed to allocate temp pair");
         return false;
      }

      /* Seed p0 = 1 (OOB/skip) across all lanes so EM=0 helper/branch-disabled
       * lanes stay predicated off when DMA.ST executes under !p0.
       */
      struct pco_volcanic_reg cond_tmp = pco_vreg_none();
      const struct pco_volcanic_reg sc0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
      const struct pco_volcanic_reg sc_true = pco_vreg(PCO_VOLCANIC_BANK_SC, 36);
      enum pco_volcanic_cc tap_cc = PCO_VOLCANIC_CC_EXEC_MASK;
      if (cc == PCO_VOLCANIC_CC_P0) {
         if (!vemit_alloc_scratch_temp(vc, &cond_tmp) ||
             !vemit_cps(vc, PCO_VOLCANIC_CC_ALWAYS, cond_tmp, sc_true, sc0) ||
             !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_ALWAYS,
                                  PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_EQUAL,
                                  sc0, false, false, sc0, false, false)) {
            mesa_loge("pco-volcanic: smp.wrt failed P0 predicate setup");
            return false;
         }
      } else if (cc == PCO_VOLCANIC_CC_NOT_P0) {
         tap_cc = PCO_VOLCANIC_CC_NOT_P0;
      } else {
         if (!vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_ALWAYS,
                                  PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_EQUAL,
                                  sc0, false, false, sc0, false, false)) {
            mesa_loge("pco-volcanic: smp.wrt failed p0 seed");
            return false;
         }
      }

      const uint8_t dim_flags =
         (uint8_t)(((dim == PCO_DIM_1D) ? 4U : 0U) | 2U |
                   ((dim == PCO_DIM_3D || is_array) ? 1U : 0U));
      struct pco_volcanic_tap tap = {
         .cc = tap_cc,
         .sf = PCO_VOLCANIC_SF_1,
         .oob_pred_en = true,
         .dim_flags = dim_flags,
         .dst = tap_addr,
         .img_base = img,
         .img_off = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
         .coord = coord,
      };
      if (!vemit_tap(vc, tap, tap_coord_count))
         return false;
      if (cc == PCO_VOLCANIC_CC_P0 &&
          !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_NOT_P0,
                               PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_EQUAL,
                               cond_tmp, false, false, sc0, false, false)) {
         mesa_loge("pco-volcanic: smp.wrt failed P0 predicate restore");
         return false;
      }

      /* TAP writes 48-bit VA + hardware status bits [63:48]; mask upper 16 bits. */
      struct pco_volcanic_reg tap_hi =
         pco_vreg(tap_addr.bank, (uint16_t)(tap_addr.index + 1U));
      if (!vemit_u16_lo(vc, PCO_VOLCANIC_CC_ALWAYS, tap_hi, tap_hi)) {
         mesa_loge("pco-volcanic: smp.wrt failed u16_lo mask");
         return false;
      }

      const bool compute = vc->shader->stage == MESA_SHADER_COMPUTE;
      const bool write_through =
         pco_instr_get_mcu_cache_mode_st(instr) == PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH;
      const bool gfx_write_through = !compute && write_through;
      struct pco_volcanic_dma st = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_NOT_P0,
         .sf = 4U,
         .fence_set = 0U,
         .cache_bypass = write_through || (compute && !vc->st_cached),
         .cache_coherent = write_through || (compute && (vc->ld_coherent || !vc->st_cached)),
         .data = pco_vreg(coord.bank, (uint16_t)(coord.index + data_off)),
         .index = pco_vreg_none(),
         .addr_base = tap_addr,
         .addr_off = pco_vreg_none(),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, write_bytes),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
         .aux_state = pco_vreg_none(),
      };
      if (!vemit_dma(vc, st)) {
         mesa_loge("pco-volcanic: smp.wrt failed DMA.ST");
         return false;
      }
      if (gfx_write_through ||
          (!vc->skip_st_idf && compute && vc->shader->data.cs.global_shmem)) {
         struct pco_volcanic_dma idf = {
            .op = PCO_VOLCANIC_DMA_IDF,
            .cc = gfx_write_through ? PCO_VOLCANIC_CC_NOT_P0 : PCO_VOLCANIC_CC_ALWAYS,
            .sf = 1U,
            .fence_set = 1U,
            .cache_bypass = true,
            .cache_coherent = true,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = gfx_write_through
                            ? tap_addr
                            : pco_vreg(PCO_VOLCANIC_BANK_SH,
                                       vc->shader->data.cs.shmem.start),
            .addr_off = pco_vreg_none(),
            .dst = pco_vreg_none(),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
            .aux_state = pco_vreg_none(),
         };
         if (!vemit_dma(vc, idf)) {
            mesa_loge("pco-volcanic: smp.wrt failed DMA.IDF");
            return false;
         }
         struct pco_volcanic_ctrl idf_wait = {
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = 1U,
         };
         if (!vemit_ctrl(vc, idf_wait)) {
            mesa_loge("pco-volcanic: smp.wrt failed IDF wait");
            return false;
         }
      }
      break;
   }

   case PCO_OP_SMP: {
      /* Volcanic ISA_SMP: supports 1D (0), 2D (1), and 3D/Cube (2) with
       * BIAS (0), REPLACE (1), GRAD (2), and NORMAL (3) LOD modes.
       */
      uint8_t dmn = 1U;
      switch (pco_instr_get_dim(instr)) {
      case PCO_DIM_1D:
         dmn = 0U;
         break;
      case PCO_DIM_2D:
         dmn = 1U;
         break;
      case PCO_DIM_3D:
         dmn = 2U;
         break;
      default:
         mesa_loge("pco-volcanic: unsupported SMP dim %u",
                   (unsigned)pco_instr_get_dim(instr));
         return false;
      }

      uint8_t sb_mode = 3U;
      switch (pco_instr_get_sb_mode(instr)) {
      case PCO_SB_MODE_NONE:
         sb_mode = 3U;
         break;
      case PCO_SB_MODE_RAWDATA:
         sb_mode = 4U;
         break;
      case PCO_SB_MODE_COEFFS:
         sb_mode = 1U;
         break;
      default:
         mesa_loge("pco-volcanic: unsupported SMP sb_mode %u",
                   (unsigned)pco_instr_get_sb_mode(instr));
         return false;
      }

      const enum pco_lod_mode pco_lod = pco_instr_get_lod_mode(instr);
      const bool int_coords = pco_instr_get_integer(instr);
      const bool nncoords = pco_instr_get_nncoords(instr);
      const bool proj = pco_instr_get_proj(instr);
      const bool fcnorm = pco_instr_get_fcnorm(instr);
      bool pplod = pco_instr_get_pplod(instr);
      uint8_t lodm = 3U;
      struct pco_volcanic_reg lod_reg = pco_vreg_none();

      switch (pco_lod) {
      case PCO_LOD_MODE_NORMAL:
         if (!pco_ref_is_null(instr->src[4])) {
            mesa_loge("pco-volcanic: SMP NORMAL unexpectedly has src[4]");
            return false;
         }
         lodm = 3U;
         pplod = false;
         break;
      case PCO_LOD_MODE_GRADIENTS:
         if (!pco_ref_is_null(instr->src[4])) {
            mesa_loge("pco-volcanic: SMP GRADIENTS unexpectedly has src[4]");
            return false;
         }
         lodm = 2U;
         pplod = false;
         break;
      case PCO_LOD_MODE_REPLACE:
      case PCO_LOD_MODE_BIAS:
         lodm = (pco_lod == PCO_LOD_MODE_REPLACE) ? 1U : 0U;
         if (pplod) {
            lod_reg = pco_vreg_none();
         } else if (!pco_ref_is_null(instr->src[4])) {
            /* smp_lod_ranges allows only SH or SLOT (not SC); back scalar
             * immediate LOD with one const_pool SH entry (capped at 416 on
             * fast draws) and fall back to SLOT when unavailable.
             */
            if (pco_ref_is_imm(instr->src[4])) {
               uint32_t lod_val = pco_ref_get_imm(instr->src[4]);
               if (!vemit_const_pool_u32(vc, lod_val, true, &lod_reg) &&
                   !vemit_find_slot_const(vc, lod_val, &lod_reg)) {
                  lod_reg = vemit_alloc_slot(vc);
                  if (!vemit_limm(vc, lod_val, lod_reg)) {
                     mesa_loge("pco-volcanic: SMP failed to stage scalar imm lod");
                     return false;
                  }
               }
            } else if (!vmap_ref(vc, instr->src[4], &lod_reg)) {
               mesa_loge("pco-volcanic: SMP vmap_ref failed for src[4] lod (type=%u)",
                         (unsigned)instr->src[4].type);
               return false;
            }
            if (lod_reg.bank != PCO_VOLCANIC_BANK_SH &&
                lod_reg.bank != PCO_VOLCANIC_BANK_SLOT) {
               mesa_loge("pco-volcanic: SMP scalar lod requires SH or SLOT bank (got %u:%u)",
                         (unsigned)lod_reg.bank, lod_reg.index);
               return false;
            }
         } else {
            mesa_loge("pco-volcanic: SMP REPLACE/BIAS missing pplod or scalar lod");
            return false;
         }
         break;
      default:
         mesa_loge("pco-volcanic: unsupported SMP lod_mode %u", pco_lod);
         return false;
      }

      /* BRN74247 ([V-PROBE:smp_texelfetch_dyn_lod] [V-HW:hw_smp_int_lod]):
       * integer texelFetch with dynamic REPLACE LOD requires num_mip_levels
       * bounds guard; float nncoords is BRN74247-free.
       */
      if (lodm == 1U && int_coords) {
         mesa_loge("pco-volcanic: BRN74247: int_coords REPLACE SMP requires guard");
         return false;
      }

      uint8_t chan = 3U;
      if (instr->num_srcs > 5 && pco_ref_is_imm(instr->src[5])) {
         const unsigned chans = pco_ref_get_imm(instr->src[5]);
         if (chans >= 1U && chans <= 4U)
            chan = (uint8_t)(chans - 1U);
      }

      struct pco_volcanic_reg dst, img, smpb, coord;
      if (!vmap_ref(vc, instr->dest[0], &dst) ||
          !vmap_ref(vc, instr->src[1], &img) ||
          !vmap_ref(vc, instr->src[3], &smpb) ||
          !vmap_ref(vc, instr->src[2], &coord)) {
         mesa_loge("pco-volcanic: SMP vmap_ref failed (dst.type=%u img.type=%u smp.type=%u coord.type=%u)",
                   (unsigned)instr->dest[0].type,
                   (unsigned)instr->src[1].type,
                   (unsigned)instr->src[3].type,
                   (unsigned)instr->src[2].type);
         return false;
      }
      const unsigned coord_chans = pco_ref_get_chans(instr->src[2]);
      if (coord.bank != PCO_VOLCANIC_BANK_TEMP &&
          coord.bank != PCO_VOLCANIC_BANK_VI &&
          coord_chans == 1U) {
         struct pco_volcanic_reg coord_tmp;
         if (!vemit_alloc_scratch_temp(vc, &coord_tmp) ||
             !vemit_reg_copy(vc, cc, coord_tmp, coord, false, false, false)) {
            mesa_loge("pco-volcanic: SMP failed to stage scalar coord (bank=%u:%u)",
                      (unsigned)coord.bank, coord.index);
            return false;
         }
         coord = coord_tmp;
      }
      if ((img.bank != PCO_VOLCANIC_BANK_SH &&
           img.bank != PCO_VOLCANIC_BANK_TEMP &&
           img.bank != PCO_VOLCANIC_BANK_VI &&
           img.bank != PCO_VOLCANIC_BANK_SLOT) ||
          (smpb.bank != PCO_VOLCANIC_BANK_SH &&
           smpb.bank != PCO_VOLCANIC_BANK_TEMP &&
           smpb.bank != PCO_VOLCANIC_BANK_VI &&
           smpb.bank != PCO_VOLCANIC_BANK_SLOT) ||
          (coord.bank != PCO_VOLCANIC_BANK_TEMP && coord.bank != PCO_VOLCANIC_BANK_VI) ||
          (dst.bank != PCO_VOLCANIC_BANK_TEMP && dst.bank != PCO_VOLCANIC_BANK_VI)) {
         mesa_loge("pco-volcanic: invalid SMP operand bank (img=%u:%u smp=%u:%u coord=%u:%u dst=%u:%u)",
                   (unsigned)img.bank, img.index,
                   (unsigned)smpb.bank, smpb.index,
                   (unsigned)coord.bank, coord.index,
                   (unsigned)dst.bank, dst.index);
         return false;
      }
      /* A built-in sampler has four in-register descriptor words followed
       * by the heap index consumed by Volcanic's indirect texture fetch.
       */
      const pco_common_data *common = &vc->shader->data.common;
      if (smpb.bank == PCO_VOLCANIC_BANK_SH) {
         if (common->point_sampler.count && smpb.index == common->point_sampler.start)
            smpb.index += common->point_sampler.count;
         else if (common->ia_sampler.count && smpb.index == common->ia_sampler.start)
            smpb.index += common->ia_sampler.count;
      } else if (vc->elided_smp_base_instr == instr) {
         smpb = vc->elided_smp_base_slot;
         vc->elided_smp_base_instr = NULL;
      } else if (smpb.bank == PCO_VOLCANIC_BANK_TEMP ||
                 smpb.bank == PCO_VOLCANIC_BANK_VI) {
         /* Stage dynamic indirect sampler bases into a scalar SLOT register
          * so divergent/nonuniform waterfall iterations execute uniformly.
          * Reuse the cached SLOT across same-block EXEC_MASK/ALWAYS SMPs (or
          * matching SH+SH sums) without re-staging.
          */
         const bool uniform_cc =
            cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK;
         const bool has_sh_sum =
            smpb.bank == PCO_VOLCANIC_BANK_TEMP &&
            smpb.index < ARRAY_SIZE(vc->temp_sh_sum) &&
            vc->temp_sh_sum[smpb.index].valid;
         int cached_slot = -1;
         if (uniform_cc && vc->wf_batch_limit) {
            for (unsigned s = 0U; s < ARRAY_SIZE(vc->smp_slots); ++s) {
               if (!vc->smp_slots[s].valid)
                  continue;
               if (vc->smp_slots[s].cc != PCO_VOLCANIC_CC_ALWAYS &&
                   vc->smp_slots[s].cc != cc)
                  continue;
               struct pco_volcanic_reg sreg = pco_vreg(PCO_VOLCANIC_BANK_SLOT, s);
               if (vreg_overlap(sreg, 1, lod_reg, 1))
                  continue;
               bool sh_sum_match =
                  has_sh_sum && vc->smp_slots[s].sh_sum.valid &&
                  vc->temp_sh_sum[smpb.index].sh0 == vc->smp_slots[s].sh_sum.sh0 &&
                  vc->temp_sh_sum[smpb.index].sh1 == vc->smp_slots[s].sh_sum.sh1;
               if (vreg_overlap(vc->smp_slots[s].src, 1, smpb, 1) || sh_sum_match) {
                  cached_slot = (int)s;
                  break;
               }
            }
         }
         const bool in_slot = cached_slot >= 0;
         struct pco_volcanic_reg smpb_slot =
            in_slot ? pco_vreg(PCO_VOLCANIC_BANK_SLOT, cached_slot)
                    : vemit_alloc_slot(vc);
         unsigned slot_tries = 0U;
         while (lod_reg.bank == PCO_VOLCANIC_BANK_SLOT &&
                smpb_slot.index == lod_reg.index) {
            if (slot_tries++ >= 8U) {
               mesa_loge("pco-volcanic: SMP failed to allocate non-aliasing SLOT register");
               return false;
            }
            smpb_slot = vemit_alloc_slot(vc);
         }
         if (!in_slot && !vemit_bit_mov(vc, cc, smpb_slot, smpb)) {
            mesa_loge("pco-volcanic: SMP failed to stage indirect sampler into SLOT");
            return false;
         }
         if (uniform_cc && !in_slot &&
             smpb_slot.index < ARRAY_SIZE(vc->smp_slots)) {
            vc->smp_slots[smpb_slot.index].valid = true;
            vc->smp_slots[smpb_slot.index].src = smpb;
            vc->smp_slots[smpb_slot.index].cc = cc;
            if (has_sh_sum) {
               vc->smp_slots[smpb_slot.index].sh_sum.valid = true;
               vc->smp_slots[smpb_slot.index].sh_sum.sh0 = vc->temp_sh_sum[smpb.index].sh0;
               vc->smp_slots[smpb_slot.index].sh_sum.sh1 = vc->temp_sh_sum[smpb.index].sh1;
            } else {
               vc->smp_slots[smpb_slot.index].sh_sum.valid = false;
            }
         }
         smpb = smpb_slot;
      }
      struct pco_volcanic_smp s = {
         .cc = cc,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_wait = 0U,
         .fence_set = 2U,
         .dmn = dmn,
         .lodm = lodm,
         .chan = chan,
         .sb_mode = sb_mode,
         .fcnorm = fcnorm,
         .int_coords = int_coords,
         .nncoords = nncoords,
         .proj = proj,
         .pplod = pplod,
         .wrt = false,
         .array = pco_instr_get_array(instr),
         .dref = pco_instr_get_dref(instr),
         .soo = pco_instr_get_soo(instr),
         .sno = pco_instr_get_sno(instr),
         .cache_bypass = pco_instr_get_mcu_cache_mode_ld(instr) ==
                         PCO_MCU_CACHE_MODE_LD_BYPASS,
         .img_base = img,
         .smp_base = smpb,
         .coord = coord,
         .dst = dst,
         .lod = lod_reg,
      };
      if (!vemit_smp(vc, s, coord_chans, pco_ref_get_chans(instr->dest[0])))
         return false;
      unsigned drc = pco_ref_get_drc(instr->src[0]);
      vc->drc_wait_fence_mask |= (uint8_t)(1U << (drc & 1U));
      break;
   }

   case PCO_OP_ALPHATST: {
      if (!vemit_alphatst(vc, cc, instr))
         return false;
      break;
   }

   case PCO_OP_SAVMSK: {
      /* Volcanic valid/input coverage masks map to special registers sr48 (VM)
       * and sr49 (ICM) via regular MOV. Other savmsk modes remain fail-closed.
       */
      enum pco_savmsk_mode mode = pco_instr_get_savmsk_mode(instr);
      uint16_t sr_idx;
      switch (mode) {
      case PCO_SAVMSK_MODE_VM:
         sr_idx = PCO_VOLCANIC_SR_VALID_MASK;
         break;
      case PCO_SAVMSK_MODE_ICM:
         sr_idx = PCO_VOLCANIC_SR_INPUT_COV_MASK;
         break;
      default:
         mesa_loge("pco-volcanic: unsupported PCO op 'savmsk' mode %u (failing closed)",
                   (unsigned)mode);
         return false;
      }
      if (instr->num_dests > 1 && !pco_ref_is_null(instr->dest[1])) {
         mesa_loge("pco-volcanic: unsupported dual-dest PCO op 'savmsk' (failing closed)");
         return false;
      }
      if (!pco_ref_is_null(instr->dest[0])) {
         struct pco_volcanic_reg d0;
         if (!vmap_ref(vc, instr->dest[0], &d0) ||
             !vemit_reg_copy(vc, cc, d0,
                             pco_vreg(PCO_VOLCANIC_BANK_SR, sr_idx),
                             false, false, false))
            return false;
      }
      break;
   }

   case PCO_OP_DEPTHF:
   case PCO_OP_ALPHAF: {
      /* Volcanic ISP feedback (ISA_EMI):
       * - DEPTHF -> op 6 (depth feedback + implicit p0 keep/discard)
       * - ALPHAF -> op 4 (alpha-test/discard feedback + implicit p0 keep/discard)
       * Hardware requires CTRL.OLCHK with ISP bit (imm=2, or imm=3 combined
       * with PSB when the fragment shader also accesses POUT) before ISP
       * feedback, tests p0 implicitly with cc=ALWAYS, and inverts p0 when
       * isp_flag=1. When the PCO op is unconditional, set p0=1 first.
       */
      enum pco_exec_cnd ec = pco_instr_get_exec_cnd(instr);
      uint8_t isp_flag = 0U;
      if (ec == PCO_EXEC_CND_E1_Z0) {
         isp_flag = 1U;
      } else if (ec != PCO_EXEC_CND_E1_Z1) {
         if (!vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                                  PCO_TST_TYPE_MAIN_U32,
                                  PCO_TST_OP_MAIN_EQUAL,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                  false, false,
                                  pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                                  false, false))
            return false;
      }

      struct pco_volcanic_reg depth_reg = pco_vreg_none();
      enum pco_volcanic_emi_op emi_op = PCO_VOLCANIC_EMI_ISP_FEEDBACK_ATST;
      if (instr->op == PCO_OP_DEPTHF) {
         emi_op = PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH;
         if (!vmap_ref(vc, instr->src[1], &depth_reg))
            return false;
         if (instr->src[1].neg || instr->src[1].abs || instr->src[1].flr) {
            struct pco_volcanic_reg tmp;
            if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                !vemit_reg_copy(vc, PCO_VOLCANIC_CC_EXEC_MASK, tmp, depth_reg,
                                instr->src[1].neg, instr->src[1].abs,
                                instr->src[1].flr))
               return false;
            depth_reg = tmp;
         }
         if (depth_reg.bank != PCO_VOLCANIC_BANK_TEMP) {
            struct pco_volcanic_reg tmp;
            if (!vemit_alloc_scratch_temp(vc, &tmp) ||
                !vemit_bit_mov(vc, PCO_VOLCANIC_CC_EXEC_MASK, tmp, depth_reg))
               return false;
            depth_reg = tmp;
         }
      }

      if (!vemit_ensure_olchk(vc))
         return false;

      if (!vemit_emi(vc, (struct pco_volcanic_emi){
             .op = emi_op,
             .cc = PCO_VOLCANIC_CC_ALWAYS,
             .sf = PCO_VOLCANIC_SF_1,
             .fence_set = 0U,
             .isp_flag = isp_flag,
             .src0 = pco_vreg_none(),
             .src1 = depth_reg,
             .dst = pco_vreg_none(),
          }))
         return false;
      break;
   }

   case PCO_OP_EMITPIX: {
      /* Volcanic EOT PBE writeout: CTRL.WOP (0x8000021c) followed by
       * ISA_PSB_WR wr_mode=3 (EMITPIX.FREEP, src0=sh0, pout0, cc=ALWAYS,
       * sf=D0 (PCO_VOLCANIC_SF_1), fence_set=1, end_flag=1), followed by
       * CTRL.END fw=0 (0x8000031c).
       */
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_WOP,
          }))
         return false;

      if (!vemit_drain_desched_conflict(vc, 1U))
         return false;

      struct pco_volcanic_reg state_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0);
      if (instr->num_srcs > 0 && !pco_ref_is_null(instr->src[0])) {
         struct pco_volcanic_reg s0;
         if (vmap_ref(vc, instr->src[0], &s0) &&
             (s0.bank == PCO_VOLCANIC_BANK_SH ||
              s0.bank == PCO_VOLCANIC_BANK_TEMP ||
              s0.bank == PCO_VOLCANIC_BANK_SLOT)) {
            state_base = s0;
         }
      }

      struct pco_volcanic_psb_wr wr = {
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 1,
         .wr_mode = 3, /* EMITPIX.FREEP */
         .end_flag = true,
         .fmt_src0 = 2,
         .fmt_src1 = 2,
         .write_mask = 1,
         .src0 = state_base,
         .src1 = pco_vreg_none(),
         .pout = 0,
      };
      if (!vemit_psb_wr(vc, wr))
         return false;
      break;
   }

   case PCO_OP_SETL: {
      /* Volcanic cross-lane subgroup election (first_invocation): write active
       * lane value into dedicated hardware SLOT register sl3 via BIT_LUT16.
       */
      struct pco_volcanic_reg src;
      if (!vmap_ref(vc, instr->src[0], &src))
         return false;
      if (!vemit_stage_src(vc, cc, int_src01_ranges, ARRAY_SIZE(int_src01_ranges), &src))
         return false;
      if (!vemit_bit_mov(vc, cc, pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3), src))
         return false;
      break;
   }

   case PCO_OP_SAVL: {
      struct pco_volcanic_reg dst;
      if (!vmap_ref(vc, instr->dest[0], &dst))
         return false;
      if (!vemit_reg_copy(vc, cc, dst, pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3),
                          false, false, false))
         return false;
      break;
   }

   case PCO_OP_FLUSH_P0:
      /* Volcanic predicates require no separate pipeline flush instruction. */
      break;

   default:
      /* Fail closed on any op outside the verified Volcanic subset
       * (e.g. [OPEN] BIT cnt_op CBS/FTB, SMP control flag permutations,
       * ISPFEEDBACK sub-op matrix, etc.).
       */
      mesa_loge("pco-volcanic: unsupported PCO op '%s' (failing closed)",
                pco_op_info[instr->op].str);
      return false;
   }

   vssbo_invalidate_instr_dests(vc, instr);

   if (has_end) {
      uint8_t end_fw = vemit_end_wait(vc, true);
      if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
             .op = PCO_VOLCANIC_CTRL_END,
             .fence_wait = end_fw & 0x3U,
          }))
         return false;
   }

   return true;
}


static bool vfind_offset(const struct util_dynarray *arr,
                         const void *ptr,
                         uint32_t *out)
{
   util_dynarray_foreach (arr, struct vnode_offset, e) {
      if (e->ptr == ptr) {
         *out = e->dword_offset;
         return true;
      }
   }
   return false;
}

static bool vpatch_branches(struct vemit_ctx *vc)
{
   uint32_t *buf = (uint32_t *)vc->dwords.data;
   unsigned num_dwords = vemit_cur_dword(vc);

   util_dynarray_foreach (&vc->br_patches, struct vbr_patch, p) {
      uint32_t target_dword = 0;
      if (p->kind == VBR_TARGET_CF_NODE) {
         const pco_cf_node *target = p->instr->target_cf_node;
         if (!target)
            return false;
         const pco_block *tb = NULL;
         if (target->type == PCO_CF_NODE_TYPE_BLOCK) {
            tb = pco_cf_node_as_block(target);
         } else if (target->type == PCO_CF_NODE_TYPE_FUNC) {
            tb = pco_func_first_block(pco_cf_node_as_func(target));
         } else {
            return false;
         }
         if (!tb || !vfind_offset(&vc->block_offsets, tb, &target_dword))
            return false;
      } else {
         pco_instr *next = pco_next_instr((pco_instr *)p->instr);
         if (p->kind == VBR_TARGET_SKIP_NEXT_INSTR && next)
            next = pco_next_instr(next);
         if (next) {
            if (!vfind_offset(&vc->instr_offsets, next, &target_dword))
               return false;
         } else {
            target_dword = num_dwords;
         }
      }

      int32_t rel = (int32_t)target_dword - (int32_t)p->br_dword;
      if (rel < -(1 << 29) || rel >= (1 << 29))
         return false;

      uint32_t w[4];
      unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
         .op = p->op,
         .bcc = p->bcc,
         .dst = p->dst,
         .link = p->link,
         .fence_wait = p->fence_wait,
         .imm = (uint32_t)rel & 0x3fffffffU,
         .min_words = 2,
      }, w);
      if (len != 2 || p->br_dword + 2U > num_dwords)
         return false;

      buf[p->br_dword] = w[0];
      buf[p->br_dword + 1U] = w[1];
   }

   return true;
}

/* Shorten an emitted FOP packet without changing what it computes: drop
 * trailing words that already hold the family default, then commute the
 * multiply or add operands if that lets another word go. SH operands stay in
 * their slot.
 */
static unsigned vcompact_fop(uint32_t words[4], unsigned len)
{
   uint32_t w[4], alt[4];
   if (!pco_volcanic_unpack_words(words, len, NULL, w, NULL))
      return 0;
   const unsigned best = pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_FOP, w, 1, words);
   struct pco_volcanic_fop f;
   if (best <= 1U || !pco_volcanic_decode_fop(words, best, &f, NULL))
      return best;

   if (f.op == PCO_VOLCANIC_FOP_FMUL || f.op == PCO_VOLCANIC_FOP_FMAD) {
      /* src1 has no modifiers. src0_neg negates the product either way. */
      if (f.src0_abs || f.src0_flr || f.dst0_fmt != PCO_VOLCANIC_FOP_FMT_F32 ||
          f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          (f.op == PCO_VOLCANIC_FOP_FMAD && f.src2_fmt != PCO_VOLCANIC_FOP_FMT_F32) ||
          f.src0.bank == PCO_VOLCANIC_BANK_SH || f.src1.bank == PCO_VOLCANIC_BANK_SH)
         return best;
      SWAP(f.src0, f.src1);
      SWAP(f.src0_fmt, f.src1_fmt);
   } else if (f.op == PCO_VOLCANIC_FOP_FADD) {
      if (f.dst0_fmt != PCO_VOLCANIC_FOP_FMT_F32 ||
          f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src0.bank == PCO_VOLCANIC_BANK_SH || f.src2.bank == PCO_VOLCANIC_BANK_SH)
         return best;
      SWAP(f.src0, f.src2);
      SWAP(f.src0_fmt, f.src2_fmt);
      SWAP(f.src0_neg, f.src2_neg);
      SWAP(f.src0_abs, f.src2_abs);
      SWAP(f.src0_flr, f.src2_flr);
   } else if (f.op == PCO_VOLCANIC_FOP_FCOMP) {
      if (f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src0.bank == PCO_VOLCANIC_BANK_SH || f.src2.bank == PCO_VOLCANIC_BANK_SH)
         return best;
      /* FCOMP tst_type: 0=NEQ, 1=EQ, 4=GT, 5=GTE, 6=LTE, 7=LT. */
      switch (f.tst_type) {
      case 0U: case 1U: break;
      case 4U: f.tst_type = 7U; break;
      case 7U: f.tst_type = 4U; break;
      case 5U: f.tst_type = 6U; break;
      case 6U: f.tst_type = 5U; break;
      default: return best;
      }
      SWAP(f.src0, f.src2);
      SWAP(f.src0_fmt, f.src2_fmt);
      SWAP(f.src0_neg, f.src2_neg);
      SWAP(f.src0_abs, f.src2_abs);
      SWAP(f.src0_flr, f.src2_flr);
   } else if (f.op == PCO_VOLCANIC_FOP_FMOVC &&
              (f.tst_type == 2U || f.tst_type == 3U) && f.cmp_mode == 1U) {
      /* Preserve signed-zero tie-breaking (FMIN picks src2, FMAX picks src0):
       * only swap when at least one operand is a finite non-zero SC.
       */
      if (f.dst0_fmt != PCO_VOLCANIC_FOP_FMT_F32 ||
          f.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src2_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 ||
          f.src0.bank == PCO_VOLCANIC_BANK_SH || f.src2.bank == PCO_VOLCANIC_BANK_SH)
         return best;
      bool has_nz_sc = false;
      const struct pco_volcanic_reg sc_ops[2] = { f.src0, f.src2 };
      const enum pco_volcanic_fop_fmt sc_fmts[2] = { f.src0_fmt, f.src2_fmt };
      const bool sc_flr[2] = { f.src0_flr, f.src2_flr };
      for (unsigned k = 0U; k < 2U; ++k) {
         if (!sc_flr[k] &&
             sc_ops[k].bank == PCO_VOLCANIC_BANK_SC &&
             sc_fmts[k] == PCO_VOLCANIC_FOP_FMT_F32) {
            uint32_t u = pco_volcanic_sc_table[sc_ops[k].index];
            uint32_t mag = u & 0x7fffffffU;
            if (mag >= 0x00800000U && mag < 0x7f800000U)
               has_nz_sc = true;
         }
      }
      if (!has_nz_sc)
         return best;
      SWAP(f.src0, f.src2);
      SWAP(f.src0_fmt, f.src2_fmt);
      SWAP(f.src0_neg, f.src2_neg);
      SWAP(f.src0_abs, f.src2_abs);
      SWAP(f.src0_flr, f.src2_flr);
   } else {
      return best;
   }

   const unsigned alt_len = pco_volcanic_encode_fop(&f, alt);
   if (!alt_len || alt_len >= best)
      return best;
   memcpy(words, alt, alt_len * sizeof(*words));
   return alt_len;
}

static bool vcompact_int_try_s8_neg(struct pco_volcanic_reg *reg,
                                    enum pco_volcanic_int_fmt *fmt,
                                    uint8_t *elem, bool *neg, bool abs_flag)
{
   if (reg->bank != PCO_VOLCANIC_BANK_SC ||
       (*fmt != PCO_VOLCANIC_INT_FMT_U8 && *fmt != PCO_VOLCANIC_INT_FMT_S8) ||
       *elem == 0U || *neg || abs_flag)
      return false;
   uint32_t val = (pco_volcanic_sc_table[reg->index] >> (*elem * 8U)) & 0xffU;
   if (*fmt == PCO_VOLCANIC_INT_FMT_U8 && val > 127U)
      return false;
   uint16_t neg_sc = 0U;
   if (!pco_volcanic_sc_lookup_s8_neg_b0(val, &neg_sc))
      return false;
   *reg = pco_vreg(PCO_VOLCANIC_BANK_SC, neg_sc);
   *fmt = PCO_VOLCANIC_INT_FMT_S8;
   *elem = 0U;
   *neg = true;
   return true;
}

static unsigned vcompact_int(uint32_t words[4], unsigned len)
{
   uint32_t w[4], alt[4];
   if (!pco_volcanic_unpack_words(words, len, NULL, w, NULL))
      return 0;
   unsigned best = pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_INT, w, 1, words);
   struct pco_volcanic_int i;
   if (best <= 1U || !pco_volcanic_decode_int(words, best, &i, NULL))
      return best;
   if (i.alu_mode != PCO_VOLCANIC_INT_MODE_ALU || i.movc != 0U || i.sub_mode != 0U)
      return best;

   /* In 32-bit wrapping MUL/MAD (dst1 == NONE, !sat, !pred_out_en, !carry_sel),
    * low 32 bits are identical for S32 vs U32 formats when !abs && !neg;
    * U32 clears int_s2fmt_bits[1] (Word 2 bit 0), enabling 3->2 dw elision
    * both directly and after (src0, src2) swaps. On ADD, src2 is unused so
    * normalizing src2_fmt to U8 clears non-default Word 2 format bits.
    */
   if (best >= 3U && i.op == PCO_VOLCANIC_INT_TEST_NONE &&
       i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
       i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel &&
       !i.src2_abs && !i.src2_neg) {
      struct pco_volcanic_int u32 = i;
      bool fmt_changed = false;
      if ((i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL ||
           i.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
          (i.dst_fmt == PCO_VOLCANIC_INT_FMT_U32 ||
           i.dst_fmt == PCO_VOLCANIC_INT_FMT_S32)) {
         if (u32.src2_fmt == PCO_VOLCANIC_INT_FMT_S32) {
            u32.src2_fmt = PCO_VOLCANIC_INT_FMT_U32;
            fmt_changed = true;
         }
         if (u32.dst_fmt == PCO_VOLCANIC_INT_FMT_S32) {
            u32.dst_fmt = PCO_VOLCANIC_INT_FMT_U32;
            fmt_changed = true;
         }
         if (u32.src0_fmt == PCO_VOLCANIC_INT_FMT_S32 && !u32.src0_abs && !u32.src0_neg) {
            u32.src0_fmt = PCO_VOLCANIC_INT_FMT_U32;
            fmt_changed = true;
         }
         if (u32.src1_fmt == PCO_VOLCANIC_INT_FMT_S32 && !u32.src1_abs && !u32.src1_neg) {
            u32.src1_fmt = PCO_VOLCANIC_INT_FMT_U32;
            fmt_changed = true;
         }
      } else if (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
                 i.src2.bank == PCO_VOLCANIC_BANK_SC && i.src2.index == 0U &&
                 i.src2_fmt != PCO_VOLCANIC_INT_FMT_U8) {
         u32.src2_fmt = PCO_VOLCANIC_INT_FMT_U8;
         fmt_changed = true;
      }
      if (fmt_changed) {
         const unsigned u32_len = pco_volcanic_encode_int(&u32, alt);
         if (u32_len && u32_len < best) {
            memcpy(words, alt, u32_len * sizeof(*words));
            best = u32_len;
            i = u32;
         } else if (u32_len == best) {
            i = u32;
         }
      }
   }

   /* Rewrite U8 and negative/positive S8 SC byte-lane 1..3 constants to negated
    * S8 byte-lane 0 SC when available: src0_neg/src1_neg live in Word 2
    * (eliminating Word 3).
    */
   if (best == 4U && i.op == PCO_VOLCANIC_INT_TEST_NONE &&
       (i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD ||
        i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL ||
        i.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
       i.dst_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
       i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
       i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel) {
      struct pco_volcanic_int s8 = i;
      bool s8_changed = false;
      if (vcompact_int_try_s8_neg(&s8.src0, &s8.src0_fmt, &s8.src0_elem,
                                  &s8.src0_neg, s8.src0_abs))
         s8_changed = true;
      if ((s8.res_fmt == PCO_VOLCANIC_INT_ALU_ADD ||
           s8.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
          vcompact_int_try_s8_neg(&s8.src1, &s8.src1_fmt, &s8.src1_elem,
                                  &s8.src1_neg, s8.src1_abs))
         s8_changed = true;
      if (s8_changed) {
         const unsigned s8_len = pco_volcanic_encode_int(&s8, alt);
         if (s8_len && s8_len < best) {
            memcpy(words, alt, s8_len * sizeof(*words));
            best = s8_len;
            i = s8;
         }
      }
      if (best == 4U &&
          (i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL ||
           i.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
          i.src0.bank != PCO_VOLCANIC_BANK_SH &&
          i.src2.bank != PCO_VOLCANIC_BANK_SH &&
          !(i.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
            i.src2.bank == PCO_VOLCANIC_BANK_SC) &&
          !(i.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
            (i.src2.bank == PCO_VOLCANIC_BANK_TEMP ||
             i.src1.bank == PCO_VOLCANIC_BANK_TEMP))) {
         struct pco_volcanic_int sw = i;
         if (vcompact_int_try_s8_neg(&sw.src2, &sw.src2_fmt, &sw.src2_elem,
                                     &sw.src2_neg, sw.src2_abs)) {
            SWAP(sw.src0, sw.src2);
            SWAP(sw.src0_fmt, sw.src2_fmt);
            SWAP(sw.src0_neg, sw.src2_neg);
            SWAP(sw.src0_abs, sw.src2_abs);
            SWAP(sw.src0_elem, sw.src2_elem);
            const unsigned sw_len = pco_volcanic_encode_int(&sw, alt);
            if (sw_len && sw_len < best) {
               memcpy(words, alt, sw_len * sizeof(*words));
               return sw_len;
            }
         }
      }
   }

   if (i.op == PCO_VOLCANIC_INT_TEST_NONE &&
       i.res_fmt == PCO_VOLCANIC_INT_ALU_ADD &&
       i.dst_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
       i.src0_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
       i.src1_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
       i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
       i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel &&
       i.src0.bank != PCO_VOLCANIC_BANK_SH &&
       i.src1.bank != PCO_VOLCANIC_BANK_SH) {
      SWAP(i.src0, i.src1);
      SWAP(i.src0_fmt, i.src1_fmt);
      SWAP(i.src0_neg, i.src1_neg);
      SWAP(i.src0_abs, i.src1_abs);
      SWAP(i.src0_elem, i.src1_elem);
   } else if (i.op == PCO_VOLCANIC_INT_TEST_NONE &&
              (i.res_fmt == PCO_VOLCANIC_INT_ALU_MUL ||
               i.res_fmt == PCO_VOLCANIC_INT_ALU_MAD) &&
              i.dst_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.src0_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.src2_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
              i.dest_mask && !i.pred_out_en && !i.sat && !i.carry_sel &&
              i.src0.bank != PCO_VOLCANIC_BANK_SH &&
              i.src2.bank != PCO_VOLCANIC_BANK_SH &&
              !(i.dst0.bank == PCO_VOLCANIC_BANK_TEMP &&
                i.src2.bank == PCO_VOLCANIC_BANK_SC) &&
              !(i.src0.bank == PCO_VOLCANIC_BANK_TEMP &&
                (i.src2.bank == PCO_VOLCANIC_BANK_TEMP ||
                 i.src1.bank == PCO_VOLCANIC_BANK_TEMP))) {
      SWAP(i.src0, i.src2);
      SWAP(i.src0_fmt, i.src2_fmt);
      SWAP(i.src0_neg, i.src2_neg);
      SWAP(i.src0_abs, i.src2_abs);
      SWAP(i.src0_elem, i.src2_elem);
   } else if (i.res_fmt == PCO_VOLCANIC_INT_ALU_MOV_TEST &&
              i.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
              !i.dest_mask && i.pred_out_en &&
              i.dst_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.src0_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.src1_fmt <= PCO_VOLCANIC_INT_FMT_S32 &&
              i.src0.bank != PCO_VOLCANIC_BANK_SH &&
              i.src1.bank != PCO_VOLCANIC_BANK_SH) {
      switch (i.op) {
      case PCO_VOLCANIC_INT_TEST_EQ:
      case PCO_VOLCANIC_INT_TEST_NEQ:
         break;
      case PCO_VOLCANIC_INT_TEST_GT: i.op = PCO_VOLCANIC_INT_TEST_LT; break;
      case PCO_VOLCANIC_INT_TEST_LT: i.op = PCO_VOLCANIC_INT_TEST_GT; break;
      case PCO_VOLCANIC_INT_TEST_GTE: i.op = PCO_VOLCANIC_INT_TEST_LTE; break;
      case PCO_VOLCANIC_INT_TEST_LTE: i.op = PCO_VOLCANIC_INT_TEST_GTE; break;
      default: return best;
      }
      SWAP(i.src0, i.src1);
      SWAP(i.src0_fmt, i.src1_fmt);
      SWAP(i.src0_neg, i.src1_neg);
      SWAP(i.src0_abs, i.src1_abs);
      SWAP(i.src0_elem, i.src1_elem);
   } else {
      return best;
   }

   const unsigned alt_len = pco_volcanic_encode_int(&i, alt);
   if (!alt_len || alt_len >= best)
      return best;
   memcpy(words, alt, alt_len * sizeof(*words));
   return alt_len;
}

static uint16_t vcompact_bit_norm_lut(uint16_t lut, bool s2_zero)
{
   /* When src2 == SC[0] (all zeros), in2 is always 0 so LUT nibbles 1 (bits
    * 4..7, in2=1, in3=0) and 3 (bits 12..15, in2=1, in3=1) are never indexed.
    * Never touch nibbles 0 or 2 (in2=0, in3=0/1) because bit 3 of the 4-bit
    * LUT index is driven by the hardware mask/predicate path (not src3).
    * Align don't-care bits {4, 7, 12, 15} with BIT_LUT16 defaults:
    *   def[1]=0x25b60800 -> bit 7=1;
    *   def[2]=0x1a008240 -> bits 4,12=0, bit 15=1.
    */
   if (s2_zero)
      lut = (uint16_t)((lut & ~0x1010U) | 0x8080U);
   return lut;
}

static unsigned vcompact_bit(uint32_t words[4], unsigned len)
{
   uint32_t w[4], alt[4];
   if (!pco_volcanic_unpack_words(words, len, NULL, w, NULL))
      return 0;
   unsigned best = pco_volcanic_pack_elide(PCO_VOLCANIC_FAM_BIT_LUT16, w, 1, words);
   struct pco_volcanic_bit b;
   if (best <= 1U || !pco_volcanic_decode_bit(words, best, &b, NULL))
      return best;
   if (!(b.mask_en && b.mask_mode == 0U && b.tst_op0 == 2U && b.src_sel == 3U &&
         b.sft1_mode == 0U && b.sft2_mode == 0U && b.sh_c == 0U && !b.cnt_en &&
         !b.flag60 && !b.flag78 && !b.flag7c && b.tst_op1 == 0U &&
         b.dst1.bank == PCO_VOLCANIC_BANK_NONE &&
         b.src3.bank == PCO_VOLCANIC_BANK_SC && b.src3.index == 0U))
      return best;

   const bool s2_zero =
      b.src2.bank == PCO_VOLCANIC_BANK_SC && b.src2.index == 0U;

   /* First try normalizing unindexed in2=1 don't-care LUT bits in place. */
   if (s2_zero) {
      struct pco_volcanic_bit norm = b;
      norm.lut = vcompact_bit_norm_lut(b.lut, true);
      if (norm.lut != b.lut) {
         const unsigned norm_len = pco_volcanic_encode_bit(&norm, alt);
         if (norm_len && norm_len < best) {
            memcpy(words, alt, norm_len * sizeof(*words));
            best = norm_len;
         }
      }
   }

   if (best <= 1U ||
       b.src0.bank == PCO_VOLCANIC_BANK_SH ||
       b.src1.bank == PCO_VOLCANIC_BANK_SH)
      return best;

   /* Swapping (in0, in1) permutes bits 1 and 2 inside every 4-bit nibble,
    * preserving in2 (src2) and in3. Normalize in2=1 don't-care bits after swap.
    */
   SWAP(b.src0, b.src1);
   b.lut = (uint16_t)(((b.lut & 0x2222U) << 1) |
                      ((b.lut & 0x4444U) >> 1) |
                      (b.lut & 0x9999U));
   b.lut = vcompact_bit_norm_lut(b.lut, s2_zero);
   const unsigned alt_len = pco_volcanic_encode_bit(&b, alt);
   if (!alt_len || alt_len >= best)
      return best;
   memcpy(words, alt, alt_len * sizeof(*words));
   return alt_len;
}

static unsigned vcompact_elide_only(enum pco_volcanic_family fam,
                                    uint32_t words[4], unsigned len)
{
   uint32_t w[4];
   if (!pco_volcanic_unpack_words(words, len, NULL, w, NULL))
      return 0;
   return pco_volcanic_pack_elide(fam, w, 1, words);
}

struct vcompact_pkt {
   uint32_t old_dword;
   uint32_t target; /* old dword of the branch target, or UINT32_MAX */
   uint32_t w[4];
   uint8_t len;
   bool func_start;
   bool can_relax;
};

/* Assign new dword offsets, keeping every function 16B-aligned. */
static unsigned vcompact_layout(const struct vcompact_pkt *pkts, unsigned count,
                                uint32_t *new_dword)
{
   unsigned pos = 0;
   for (unsigned i = 0; i < count; ++i) {
      if (pkts[i].func_start)
         pos = align(pos, 4);
      new_dword[pkts[i].old_dword] = pos;
      pos += pkts[i].len;
   }
   return pos;
}

/* Compact the finished stream. Fence placement patches packets in place while
 * emitting, which needs some words that end up holding only defaults, and
 * branches reserve two words until their offset is known. Nothing depends on
 * packet sizes any more here, so drop those words and relocate the branches.
 */
static bool vcompact_binary(struct vemit_ctx *vc)
{
   const uint32_t *old = vc->dwords.data;
   const unsigned num_old = vemit_cur_dword(vc);
   if (!num_old)
      return true;

   /* Disable one-word CTRL.BR shortening: shifting downstream packets on DXT
    * (CSF5) regressed real-game fragment shaders (e.g. doom_81e5fa29 +6.0..7.1%,
    * w3_da53153c +1.6..1.7%, 8/8 paired ABBA). Keep FOP default-word drops and
    * operand swaps, which preserve those wins without shifting branch targets.
    */
   const bool short_branches = false;
   struct vcompact_pkt *pkts = ralloc_array(vc->mem_ctx, struct vcompact_pkt, num_old);
   uint32_t *new_dword = ralloc_array(vc->mem_ctx, uint32_t, num_old + 1U);
   if (!pkts || !new_dword)
      return false;
   memset(new_dword, 0xff, (num_old + 1U) * sizeof(*new_dword));

   const unsigned num_funcs =
      util_dynarray_num_elements(&vc->func_starts, struct vfunc_start);
   const struct vfunc_start *funcs = vc->func_starts.data;
   unsigned count = 0;
   for (unsigned fi = 0; fi < num_funcs; ++fi) {
      const unsigned begin = funcs[fi].dword;
      const unsigned end = fi + 1U < num_funcs ? funcs[fi + 1U].pad_dword : num_old;
      for (unsigned pos = begin, len; pos < end; pos += len) {
         len = pco_volcanic_packet_len(&old[pos], end - pos);
         if (!len)
            return false;
         struct vcompact_pkt *pkt = &pkts[count++];
         *pkt = (struct vcompact_pkt){
            .old_dword = pos,
            .target = UINT32_MAX,
            .len = len,
            .func_start = pos == begin,
         };
         memcpy(pkt->w, &old[pos], len * sizeof(*old));

         const enum pco_volcanic_family fam = pco_volcanic_classify_w0(old[pos]);
         struct pco_volcanic_ctrl c;
         if (fam == PCO_VOLCANIC_FAM_FOP) {
            pkt->len = vcompact_fop(pkt->w, len);
            if (!pkt->len)
               return false;
         } else if (fam == PCO_VOLCANIC_FAM_INT) {
            pkt->len = vcompact_int(pkt->w, len);
            if (!pkt->len)
               return false;
         } else if (fam == PCO_VOLCANIC_FAM_BIT_LUT16) {
            pkt->len = vcompact_bit(pkt->w, len);
            if (!pkt->len)
               return false;
         } else if (fam == PCO_VOLCANIC_FAM_MOV ||
                    fam == PCO_VOLCANIC_FAM_ITR ||
                    fam == PCO_VOLCANIC_FAM_DMA) {
            /* Re-elide trailing default words after in-place fence patching. */
            pkt->len = vcompact_elide_only(fam, pkt->w, len);
            if (!pkt->len)
               return false;
         } else if (fam == PCO_VOLCANIC_FAM_CTRL) {
            if (!pco_volcanic_decode_ctrl(&old[pos], len, &c, NULL))
               return false;
            if (c.op == PCO_VOLCANIC_CTRL_BR || c.op == PCO_VOLCANIC_CTRL_BRLT) {
               pkt->target = pos + (uint32_t)util_sign_extend(c.imm, 30);
               /* Offsets inside a function only ever shrink. */
               pkt->can_relax = short_branches && pkt->target >= begin &&
                                pkt->target <= end;
            }
         }
      }
   }

   unsigned num_new;
   bool progress;
   do {
      progress = false;
      num_new = vcompact_layout(pkts, count, new_dword);
      new_dword[num_old] = num_new;
      for (unsigned i = 0; i < count; ++i) {
         struct vcompact_pkt *pkt = &pkts[i];
         if (pkt->target == UINT32_MAX)
            continue;
         struct pco_volcanic_ctrl c;
         if (pkt->target > num_old || new_dword[pkt->target] == UINT32_MAX ||
             !pco_volcanic_decode_ctrl(&old[pkt->old_dword], num_old - pkt->old_dword,
                                       &c, NULL))
            return false;
         const uint32_t rel = new_dword[pkt->target] - new_dword[pkt->old_dword];
         if (pkt->can_relax && pkt->len > 1U &&
             c.op == PCO_VOLCANIC_CTRL_BR && c.bcc == 2U &&
             (int32_t)rel > 0 && (rel - 1U) <= 127U) {
            /* Dropping this branch's own second word moves the target closer. */
            c.imm = rel - 1U;
            c.min_words = 1U;
            if (pco_volcanic_encode_ctrl(&c, pkt->w) == 1U) {
               pkt->len = 1U;
               progress = true;
               continue;
            }
         }
         c.imm = rel & 0x3fffffffU;
         c.min_words = pkt->len;
         if (pco_volcanic_encode_ctrl(&c, pkt->w) != pkt->len)
            return false;
      }
   } while (progress);

   uint32_t *out = ralloc_array(vc->mem_ctx, uint32_t, num_new);
   if (!out)
      return false;
   unsigned pos = 0;
   for (unsigned i = 0; i < count; ++i) {
      const unsigned dst = new_dword[pkts[i].old_dword];
      if (pos < dst) {
         uint32_t pad[4];
         const unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_NOP,
            .min_words = (uint8_t)(dst - pos),
         }, pad);
         if (len != dst - pos)
            return false;
         memcpy(&out[pos], pad, len * sizeof(*out));
      }
      memcpy(&out[dst], pkts[i].w, pkts[i].len * sizeof(*out));
      pos = dst + pkts[i].len;
   }
   assert(pos == num_new && num_new <= num_old);

   for (unsigned fi = 0; fi < num_funcs; ++fi) {
      pco_func *func = funcs[fi].func;
      func->enc_offset = new_dword[funcs[fi].dword] * sizeof(uint32_t);
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         vc->shader->data.common.preamble_offset = func->enc_offset;
      else if (func->type == PCO_FUNC_TYPE_ENTRYPOINT)
         vc->shader->data.common.entry_offset = func->enc_offset;
   }
   memcpy(vc->dwords.data, out, num_new * sizeof(*out));
   vc->dwords.size = num_new * sizeof(*out);
   return true;
}

static bool vemit_chain_block_wait(struct vemit_ctx *vc, pco_block *block)
{
   pco_instr *last = pco_last_instr(block);
   pco_block *following = pco_next_block(block);
   pco_instr *next = following ? pco_first_instr(following) : NULL;
   if (!last || !next)
      return false;

   /* END can wait for the final CNDEND directly. Every store has already
    * been drained in its block or by the branch that leaves it.
    */
   if (last->op == PCO_OP_CNDEND && next->op == PCO_OP_NOP &&
       pco_instr_get_end(next))
      return true;

   /* A W1 wait on a plain integer compare still sets W0, as it would after
    * a drain. CNDST sees the same predicate fence. A branch into the compare
    * already waited on its originating block's fence, so W1 is idle there.
    */
   if (vc->active_wf != 2U || vc->active_wf_is_store ||
       next->op != PCO_OP_BCMP || !pco_ref_is_pred(next->dest[0]) ||
       !pco_instr_has_default_exec(next) ||
       pco_ref_has_mods_set(next->src[0]) || pco_ref_has_mods_set(next->src[1]) ||
       !pco_ref_is_reg(next->src[0]) || !pco_ref_is_reg(next->src[1]))
      return false;

   const enum pco_tst_type_main type = pco_instr_get_tst_type_main(next);
   enum pco_volcanic_int_op test;
   if (!vmap_int_cmp(pco_instr_get_tst_op_main(next), &test))
      return false;

   /* Only the previously used W1-wait compare forms. */
   const enum pco_reg_class lhs = pco_ref_get_reg_class(next->src[0]);
   const enum pco_reg_class rhs = pco_ref_get_reg_class(next->src[1]);
   if (rhs == PCO_REG_CLASS_TEMP) {
      if (lhs == PCO_REG_CLASS_VTXIN)
         return test == PCO_VOLCANIC_INT_TEST_LT &&
                (type == PCO_TST_TYPE_MAIN_U32 || type == PCO_TST_TYPE_MAIN_S32);
      if (lhs == PCO_REG_CLASS_TEMP)
         return type == PCO_TST_TYPE_MAIN_U32 &&
                (test == PCO_VOLCANIC_INT_TEST_LT || test == PCO_VOLCANIC_INT_TEST_GTE);
   }
   uint32_t value;
   return lhs == PCO_REG_CLASS_TEMP &&
          type == PCO_TST_TYPE_MAIN_S32 &&
          (test == PCO_VOLCANIC_INT_TEST_EQ || test == PCO_VOLCANIC_INT_TEST_NEQ) &&
          vref_const_val(next->src[1], &value) &&
          pco_volcanic_sc_lookup(value) >= 0;
}


static bool vblock_is_branch_target(const struct util_dynarray *targets,
                                    const pco_block *block)
{
   util_dynarray_foreach (targets, const pco_block *, tb) {
      if (*tb == block)
         return true;
   }
   return false;
}

static void vadd_branch_target(struct util_dynarray *targets,
                               const pco_block *block)
{
   if (!block)
      return;
   if (!vblock_is_branch_target(targets, block))
      util_dynarray_append(targets, block);
   if (list_is_empty(&block->instrs)) {
      const pco_block *next = pco_next_block_nonempty((pco_block *)block);
      if (next && !vblock_is_branch_target(targets, next))
         util_dynarray_append(targets, next);
   }
}

static void vcollect_branch_targets(const pco_shader *shader,
                                    struct util_dynarray *targets)
{
   pco_foreach_func_in_shader (func, (pco_shader *)shader) {
      if (func->type != PCO_FUNC_TYPE_ENTRYPOINT)
         vadd_branch_target(targets, pco_func_first_block(func));
      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block (instr, block) {
            if (instr->op == PCO_OP_BR && instr->target_cf_node) {
               const pco_cf_node *target = instr->target_cf_node;
               if (target->type == PCO_CF_NODE_TYPE_BLOCK)
                  vadd_branch_target(targets, pco_cf_node_as_block(target));
               else if (target->type == PCO_CF_NODE_TYPE_FUNC)
                  vadd_branch_target(targets,
                                     pco_func_first_block(pco_cf_node_as_func(target)));
            } else if (instr->op == PCO_OP_BR_NEXT ||
                       instr->op == PCO_OP_BR_SKIP_NEXT) {
               pco_instr *next = pco_next_instr(instr);
               if (instr->op == PCO_OP_BR_SKIP_NEXT && next)
                  next = pco_next_instr(next);
               if (next)
                  vadd_branch_target(targets, next->parent_block);
               else
                  vadd_branch_target(targets, pco_next_block(block));
            }
         }
      }
   }
}

bool pco_volcanic_wf_tail_enabled(void)
{
   const char *mode = getenv("PVR_VOLCANIC_WF_MODE");
   return !mode || strcmp(mode, "tail") == 0;
}

bool pco_volcanic_direct_limm_enabled(void)
{
   const char *e = getenv("PVR_VOLCANIC_DIRECT_LIMM");
   return !e || strcmp(e, "0") != 0;
}

bool pco_volcanic_sc_f16_enabled(void)
{
   const char *e = getenv("PVR_VOLCANIC_SC_F16");
   return !e || strcmp(e, "0") != 0;
}


static bool vbrlt_same_reg(pco_ref a, pco_ref b)
{
   return pco_ref_is_reg(a) && pco_ref_is_reg(b) &&
          pco_ref_get_reg_class(a) == pco_ref_get_reg_class(b) &&
          a.val == b.val && pco_ref_get_chans(a) == 1U &&
          pco_ref_get_chans(b) == 1U;
}

static bool vbrlt_instr_writes_reg(const pco_instr *instr, pco_ref reg)
{
   if (!pco_ref_is_reg(reg))
      return false;
   const enum pco_reg_class cls = pco_ref_get_reg_class(reg);
   const unsigned idx = reg.val;
   for (unsigned d = 0; d < instr->num_dests; ++d) {
      pco_ref dr = instr->dest[d];
      if (!pco_ref_is_reg(dr) || pco_ref_get_reg_class(dr) != cls)
         continue;
      unsigned chans = MAX2(1U, pco_ref_get_chans(dr));
      if (idx >= dr.val && idx < dr.val + chans)
         return true;
   }
   return false;
}

static bool vbrlt_instr_reads_reg(const pco_instr *instr, pco_ref reg)
{
   if (!pco_ref_is_reg(reg))
      return false;
   const enum pco_reg_class cls = pco_ref_get_reg_class(reg);
   const unsigned idx = reg.val;
   for (unsigned k = 0; k < instr->num_srcs; ++k) {
      pco_ref sr = instr->src[k];
      if (!pco_ref_is_reg(sr) || pco_ref_get_reg_class(sr) != cls)
         continue;
      unsigned chans = MAX2(1U, pco_ref_get_chans(sr));
      if (idx >= sr.val && idx < sr.val + chans)
         return true;
   }
   return false;
}

static bool vbrlt_cf_list_writes_reg(const struct list_head *nodes, pco_ref reg)
{
   list_for_each_entry (pco_cf_node, n, (struct list_head *)nodes, link) {
      switch (n->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *b = pco_cf_node_as_block(n);
         pco_foreach_instr_in_block (instr, b) {
            if (vbrlt_instr_writes_reg(instr, reg))
               return true;
         }
         break;
      }
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(n);
         if (vbrlt_cf_list_writes_reg(&pif->prologue, reg) ||
             vbrlt_cf_list_writes_reg(&pif->then_body, reg) ||
             vbrlt_cf_list_writes_reg(&pif->interlogue, reg) ||
             vbrlt_cf_list_writes_reg(&pif->else_body, reg) ||
             vbrlt_cf_list_writes_reg(&pif->epilogue, reg))
            return true;
         break;
      }
      case PCO_CF_NODE_TYPE_LOOP: {
         pco_loop *lp = pco_cf_node_as_loop(n);
         if (vbrlt_cf_list_writes_reg(&lp->prologue, reg) ||
             vbrlt_cf_list_writes_reg(&lp->body, reg) ||
             vbrlt_cf_list_writes_reg(&lp->interlogue, reg) ||
             vbrlt_cf_list_writes_reg(&lp->epilogue, reg))
            return true;
         break;
      }
      default:
         return true;
      }
   }
   return false;
}

static bool vbrlt_cf_list_safe(const struct list_head *nodes, bool *has_continue)
{
   list_for_each_entry (pco_cf_node, n, (struct list_head *)nodes, link) {
      switch (n->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *b = pco_cf_node_as_block(n);
         pco_foreach_instr_in_block (instr, b) {
            if (instr->op == PCO_OP_MUTEX ||
                instr->op == PCO_OP_SETL ||
                instr->op == PCO_OP_SAVL ||
                instr->op == PCO_OP_VOTE ||
                instr->op == PCO_OP_CONTINUE) {
               if (instr->op == PCO_OP_CONTINUE)
                  *has_continue = true;
               return false;
            }
            for (unsigned d = 0; d < instr->num_dests; ++d) {
               if (pco_ref_is_reg(instr->dest[d]) &&
                   pco_ref_get_reg_class(instr->dest[d]) == PCO_REG_CLASS_SLOT)
                  return false;
            }
         }
         break;
      }
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(n);
         if (!vbrlt_cf_list_safe(&pif->prologue, has_continue) ||
             !vbrlt_cf_list_safe(&pif->then_body, has_continue) ||
             !vbrlt_cf_list_safe(&pif->interlogue, has_continue) ||
             !vbrlt_cf_list_safe(&pif->else_body, has_continue) ||
             !vbrlt_cf_list_safe(&pif->epilogue, has_continue))
            return false;
         break;
      }
      case PCO_CF_NODE_TYPE_LOOP: {
         pco_loop *lp = pco_cf_node_as_loop(n);
         bool inner_cont = false;
         if (!vbrlt_cf_list_safe(&lp->prologue, &inner_cont) ||
             !vbrlt_cf_list_safe(&lp->body, &inner_cont) ||
             !vbrlt_cf_list_safe(&lp->interlogue, &inner_cont) ||
             !vbrlt_cf_list_safe(&lp->epilogue, &inner_cont))
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

static bool vbrlt_op_is_pure_uniform(enum pco_op op)
{
   switch (op) {
   case PCO_OP_MBYP:
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_BCSEL:
      return true;
   default:
      return false;
   }
}

static bool vbrlt_ref_is_uniform_in_block(const pco_block *b,
                                          const pco_instr *before,
                                          pco_ref ref,
                                          unsigned depth)
{
   if (pco_ref_is_null(ref) || pco_ref_is_imm(ref))
      return true;
   if (!pco_ref_is_reg(ref))
      return false;
   enum pco_reg_class cls = pco_ref_get_reg_class(ref);
   if (cls == PCO_REG_CLASS_SHARED || cls == PCO_REG_CLASS_CONST ||
       cls == PCO_REG_CLASS_VOLCANIC_CONST)
      return true;
   if (cls != PCO_REG_CLASS_TEMP || depth == 0U || pco_ref_get_chans(ref) != 1U)
      return false;
   for (struct list_head *n = before ? before->link.prev : b->instrs.prev;
        n != &b->instrs; n = n->prev) {
      const pco_instr *def = list_entry(n, pco_instr, link);
      if (!vbrlt_instr_writes_reg(def, ref))
         continue;
      if (!vbrlt_op_is_pure_uniform(def->op) || def->num_dests != 1U)
         return false;
      for (unsigned k = 0; k < def->num_srcs; ++k) {
         if (!vbrlt_ref_is_uniform_in_block(b, def, def->src[k], depth - 1U))
            return false;
      }
      return true;
   }
   return false;
}

static bool vbrlt_is_const_zero(pco_ref ref)
{
   uint32_t v = 0U;
   return vref_const_val(ref, &v) && v == 0U;
}

static bool vbrlt_is_const_one(pco_ref ref)
{
   uint32_t v = 0U;
   return vref_const_val(ref, &v) && v == 1U;
}

static bool vbrlt_reg_dead_from(const pco_block *start_block,
                                pco_ref reg,
                                unsigned budget)
{
   const pco_block *b = start_block;
   while (b && budget--) {
      pco_foreach_instr_in_block (in, (pco_block *)b) {
         if (vbrlt_instr_reads_reg(in, reg))
            return false;
         if (vbrlt_instr_writes_reg(in, reg))
            return true;
         if (in->op == PCO_OP_BR)
            return false;
      }
      b = pco_next_block_nonempty((pco_block *)b);
      if (!b)
         return true;
      if (b->cf_node.parent &&
          (b->cf_node.parent->type == PCO_CF_NODE_TYPE_LOOP ||
           b->cf_node.parent->type == PCO_CF_NODE_TYPE_IF))
         return false;
   }
   return false;
}

static pco_cf_node *vbrlt_cf_sibling_next(pco_cf_node *n)
{
   if (!n || !n->parent)
      return NULL;
   struct list_head *h = pco_parent_cf_node_head(n);
   if (n->link.next == h)
      return NULL;
   return list_entry(n->link.next, pco_cf_node, link);
}

static pco_cf_node *vbrlt_cf_sibling_prev(pco_cf_node *n)
{
   if (!n || !n->parent)
      return NULL;
   struct list_head *h = pco_parent_cf_node_head(n);
   if (n->link.prev == h)
      return NULL;
   return list_entry(n->link.prev, pco_cf_node, link);
}

static bool vbrlt_instr_kills_reg(const pco_instr *in, pco_ref reg)
{
   if (!vbrlt_instr_writes_reg(in, reg))
      return false;
   if (pco_instr_has_cnd(in) && pco_instr_get_cnd(in) != PCO_CND_ALWAYS)
      return false;
   if (pco_instr_has_exec_cnd(in)) {
      enum pco_exec_cnd ec = pco_instr_get_exec_cnd(in);
      if (ec != PCO_EXEC_CND_E1_ZX && ec != PCO_EXEC_CND_EX_ZX)
         return false;
   }
   return true;
}

static bool vbrlt_reg_dead_in_list(const struct list_head *nodes,
                                   const pco_cf_node *stop_at,
                                   pco_ref reg,
                                   unsigned depth,
                                   bool *killed_out)
{
   *killed_out = false;
   if (depth == 0U)
      return false;
   list_for_each_entry (pco_cf_node, cur, (struct list_head *)nodes, link) {
      if (stop_at && cur == stop_at)
         return true;
      if (cur->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *b = pco_cf_node_as_block(cur);
         pco_foreach_instr_in_block (in, b) {
            if (vbrlt_instr_reads_reg(in, reg))
               return false;
            if (vbrlt_instr_kills_reg(in, reg)) {
               *killed_out = true;
               return true;
            }
            if (in->op == PCO_OP_BR)
               return false;
         }
      } else if (cur->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(cur);
         bool k = false;
         if (!list_is_empty(&pif->prologue)) {
            list_for_each_entry (pco_cf_node, pn, &pif->prologue, link) {
               if (pn->type != PCO_CF_NODE_TYPE_BLOCK)
                  return false;
               pco_block *pb = pco_cf_node_as_block(pn);
               pco_foreach_instr_in_block (in, pb) {
                  if (vbrlt_instr_reads_reg(in, reg))
                     return false;
                  if (vbrlt_instr_kills_reg(in, reg)) {
                     *killed_out = true;
                     return true;
                  }
               }
            }
         }
         if (!list_is_empty(&pif->then_body) && !list_is_empty(&pif->else_body)) {
            bool th_k = false, el_k = false;
            if (!vbrlt_reg_dead_in_list(&pif->then_body, NULL, reg, depth - 1U, &th_k) ||
                !vbrlt_reg_dead_in_list(&pif->else_body, NULL, reg, depth - 1U, &el_k))
               return false;
            if (th_k && el_k) {
               *killed_out = true;
               return true;
            }
         } else {
            return false;
         }
         (void)k;
      } else {
         return false;
      }
   }
   return true;
}

static bool vbrlt_reg_dead_after_cf(const pco_cf_node *node, pco_ref reg,
                                    unsigned depth)
{
   if (depth == 0U || !node)
      return false;
   for (pco_cf_node *next = vbrlt_cf_sibling_next((pco_cf_node *)node); next;
        next = vbrlt_cf_sibling_next(next)) {
      if (next->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *b = pco_cf_node_as_block(next);
         pco_foreach_instr_in_block (in, b) {
            if (vbrlt_instr_reads_reg(in, reg))
               return false;
            if (vbrlt_instr_kills_reg(in, reg))
               return true;
            if (in->op == PCO_OP_BR)
               return false;
         }
      } else if (next->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(next);
         if (!list_is_empty(&pif->prologue)) {
            list_for_each_entry (pco_cf_node, pn, &pif->prologue, link) {
               if (pn->type != PCO_CF_NODE_TYPE_BLOCK)
                  return false;
               pco_block *pb = pco_cf_node_as_block(pn);
               pco_foreach_instr_in_block (in, pb) {
                  if (vbrlt_instr_reads_reg(in, reg))
                     return false;
                  if (vbrlt_instr_kills_reg(in, reg))
                     return true;
               }
            }
         }
         if (!list_is_empty(&pif->then_body) && !list_is_empty(&pif->else_body)) {
            bool th_k = false, el_k = false;
            if (!vbrlt_reg_dead_in_list(&pif->then_body, NULL, reg, depth - 1U, &th_k) ||
                !vbrlt_reg_dead_in_list(&pif->else_body, NULL, reg, depth - 1U, &el_k))
               return false;
            if (th_k && el_k)
               return true;
         } else {
            return false;
         }
      } else {
         return false;
      }
   }
   if (!node->parent)
      return true;
   if (node->parent->type == PCO_CF_NODE_TYPE_FUNC &&
       pco_cf_node_as_func((pco_cf_node *)node->parent)->type ==
          PCO_FUNC_TYPE_ENTRYPOINT)
      return true;
   if (node->parent->type == PCO_CF_NODE_TYPE_IF &&
       (node->flag == PCO_CF_NODE_FLAG_IF_THEN ||
        node->flag == PCO_CF_NODE_FLAG_IF_ELSE))
      return vbrlt_reg_dead_after_cf(node->parent, reg, depth - 1U);
   if (node->parent->type == PCO_CF_NODE_TYPE_LOOP &&
       node->flag == PCO_CF_NODE_FLAG_BODY) {
      const pco_loop *pl = pco_cf_node_as_loop((pco_cf_node *)node->parent);
      bool bk = false, ek = false;
      bool p_ok = true;
      list_for_each_entry (pco_cf_node, pn, (struct list_head *)&pl->prologue, link) {
         if (pn->type != PCO_CF_NODE_TYPE_BLOCK) {
            p_ok = false;
            break;
         }
         pco_foreach_instr_in_block (in, pco_cf_node_as_block(pn)) {
            if (vbrlt_instr_reads_reg(in, reg)) {
               p_ok = false;
               break;
            }
         }
         if (!p_ok)
            break;
      }
      bool e_ok = vbrlt_reg_dead_in_list(&pl->epilogue, NULL, reg, depth - 1U, &ek);
      bool b_ok = vbrlt_reg_dead_in_list(&pl->body, node, reg, depth - 1U, &bk);
      bool i_ok = list_length(&pl->interlogue) == 1U &&
                  pco_cf_node_head((struct list_head *)&pl->interlogue)->type == PCO_CF_NODE_TYPE_BLOCK;
      if (i_ok) {
         const pco_block *iblk =
            pco_cf_node_as_block(pco_cf_node_head((struct list_head *)&pl->interlogue));
         const pco_instr *ib = list_length(&iblk->instrs) == 1U ? pco_first_instr((pco_block *)iblk) : NULL;
         i_ok = ib && ib->op == PCO_OP_BR && !vbrlt_instr_reads_reg(ib, reg);
      }
      if (p_ok && i_ok && e_ok && b_ok)
         return vbrlt_reg_dead_after_cf(node->parent, reg, depth - 1U);
   }
   return false;
}

static bool vbrlt_count_inc_in_list(const struct list_head *nodes,
                                    pco_ref idx_reg,
                                    unsigned *count,
                                    const pco_instr **inc_out,
                                    bool top_level)
{
   list_for_each_entry (pco_cf_node, n, (struct list_head *)nodes, link) {
      switch (n->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *b = pco_cf_node_as_block(n);
         pco_foreach_instr_in_block (in, b) {
            if (!vbrlt_instr_writes_reg(in, idx_reg))
               continue;
            if (!top_level)
               return false;
            if (in->op != PCO_OP_IADD32 || !pco_ref_is_null(in->src[2]))
               return false;
            bool ok = (vbrlt_same_reg(in->src[0], idx_reg) && vbrlt_is_const_one(in->src[1])) ||
                      (vbrlt_same_reg(in->src[1], idx_reg) && vbrlt_is_const_one(in->src[0]));
            if (!ok)
               return false;
            (*count)++;
            *inc_out = in;
         }
         break;
      }
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(n);
         if (!vbrlt_count_inc_in_list(&pif->prologue, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&pif->then_body, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&pif->interlogue, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&pif->else_body, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&pif->epilogue, idx_reg, count, inc_out, false))
            return false;
         break;
      }
      case PCO_CF_NODE_TYPE_LOOP: {
         pco_loop *lp = pco_cf_node_as_loop(n);
         if (!vbrlt_count_inc_in_list(&lp->prologue, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&lp->body, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&lp->interlogue, idx_reg, count, inc_out, false) ||
             !vbrlt_count_inc_in_list(&lp->epilogue, idx_reg, count, inc_out, false))
            return false;
         break;
      }
      default:
         return false;
      }
   }
   return true;
}

static unsigned vbrlt_count_reads_in_list(const struct list_head *nodes,
                                          pco_ref reg,
                                          const pco_instr *skip0,
                                          const pco_instr *skip1,
                                          const pco_instr *skip2)
{
   unsigned r = 0U;
   list_for_each_entry (pco_cf_node, n, (struct list_head *)nodes, link) {
      switch (n->type) {
      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *b = pco_cf_node_as_block(n);
         pco_foreach_instr_in_block (in, b) {
            if (in == skip0 || in == skip1 || in == skip2)
               continue;
            if (vbrlt_instr_reads_reg(in, reg))
               r++;
         }
         break;
      }
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(n);
         r += vbrlt_count_reads_in_list(&pif->prologue, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&pif->then_body, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&pif->interlogue, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&pif->else_body, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&pif->epilogue, reg, skip0, skip1, skip2);
         break;
      }
      case PCO_CF_NODE_TYPE_LOOP: {
         pco_loop *lp = pco_cf_node_as_loop(n);
         r += vbrlt_count_reads_in_list(&lp->prologue, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&lp->body, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&lp->interlogue, reg, skip0, skip1, skip2);
         r += vbrlt_count_reads_in_list(&lp->epilogue, reg, skip0, skip1, skip2);
         break;
      }
      default:
         return 1U;
      }
   }
   return r;
}

static bool vbrlt_try_begin_loop(struct vemit_ctx *vc, pco_block *prologue)
{
   if (vc->brlt_depth >= ARRAY_SIZE(vc->brlt_stack))
      return false;
   if (prologue->cf_node.flag != PCO_CF_NODE_FLAG_PROLOGUE ||
       !prologue->cf_node.parent ||
       prologue->cf_node.parent->type != PCO_CF_NODE_TYPE_LOOP)
      return false;

   /* Reserve sl3 if SETL/SAVL runs, and keep at least 2 free scratch slots. */
   const unsigned max_slots = vc->func_uses_setl ? 3U : 4U;
   unsigned free_slots = 0U;
   int pick_slot = -1;
   for (unsigned s = 0U; s < max_slots; ++s) {
      if (!(vc->brlt_slot_mask & BITFIELD_BIT(s))) {
         if (pick_slot < 0)
            pick_slot = (int)s;
         free_slots++;
      }
   }
   if (pick_slot < 0 || free_slots < 2U)
      return false;

   pco_loop *loop = pco_cf_node_as_loop(prologue->cf_node.parent);
   if (list_is_empty(&loop->prologue) || list_is_empty(&loop->body) ||
       list_is_empty(&loop->interlogue) || list_is_empty(&loop->epilogue))
      return false;
   if (list_length(&loop->prologue) != 1U ||
       list_length(&loop->interlogue) != 1U ||
       list_length(&loop->epilogue) != 1U)
      return false;

   pco_block *interlogue = pco_cf_node_as_block(pco_cf_node_head(&loop->interlogue));
   pco_block *epilogue = pco_cf_node_as_block(pco_cf_node_head(&loop->epilogue));

   const pco_instr *pro_cnd = NULL;
   const pco_instr *pro_br = NULL;
   pco_foreach_instr_in_block (in, prologue) {
      if (in->op == PCO_OP_CNDST && pco_instr_has_cnd(in) &&
          pco_instr_get_cnd(in) == PCO_CND_ALWAYS &&
          pco_ref_is_reg(in->src[0]) &&
          pco_ref_get_reg_class(in->src[0]) == PCO_REG_CLASS_CONST)
         continue;
      if (in->op == PCO_OP_CNDST && !pro_cnd &&
          pco_ref_is_imm(in->src[1]) && pco_ref_get_imm(in->src[1]) == 2U &&
          pco_instr_has_cnd(in) && pco_instr_get_cnd(in) == PCO_CND_ALWAYS) {
         pro_cnd = in;
      } else if (in->op == PCO_OP_BR && pro_cnd && !pro_br &&
                 pco_instr_has_branch_cnd(in) &&
                 pco_instr_get_branch_cnd(in) == PCO_BRANCH_CND_ALLINST &&
                 in->target_cf_node == &epilogue->cf_node) {
         pro_br = in;
      } else {
         return false;
      }
   }
   if (!pro_cnd || !pro_br)
      return false;

   pco_cf_node *bhead_node = pco_cf_node_head(&loop->body);
   if (bhead_node->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *body_head = pco_cf_node_as_block(bhead_node);
   if (list_length(&interlogue->instrs) != 1U)
      return false;
   const pco_instr *br_back = pco_first_instr(interlogue);
   if (!br_back || br_back->op != PCO_OP_BR ||
       !pco_instr_has_branch_cnd(br_back) ||
       pco_instr_get_branch_cnd(br_back) != PCO_BRANCH_CND_ANYINST ||
       br_back->target_cf_node != &body_head->cf_node)
      return false;

   bool has_continue = false;
   if (!vbrlt_cf_list_safe(&loop->body, &has_continue) || has_continue)
      return false;

   pco_cf_node *guard_node = vbrlt_cf_sibling_next(bhead_node);
   if (!guard_node || guard_node->type != PCO_CF_NODE_TYPE_IF)
      return false;
   pco_if *guard_if = pco_cf_node_as_if(guard_node);
   if (!list_is_empty(&guard_if->else_body) ||
       list_length(&guard_if->prologue) != 1U ||
       list_length(&guard_if->then_body) != 1U)
      return false;

   pco_block *g_cond = pco_cf_node_as_block(pco_cf_node_head(&guard_if->prologue));
   pco_block *g_then = pco_cf_node_as_block(pco_cf_node_head(&guard_if->then_body));
   if (list_length(&g_cond->instrs) != 1U)
      return false;
   const pco_instr *bcmp = pco_first_instr(g_cond);
   if (!bcmp || bcmp->op != PCO_OP_BCMP || !pco_ref_is_pred(bcmp->dest[0]))
      return false;

   enum pco_tst_type_main ttype = pco_instr_get_tst_type_main(bcmp);
   enum pco_tst_op_main top = pco_instr_get_tst_op_main(bcmp);
   if (ttype != PCO_TST_TYPE_MAIN_S32 && ttype != PCO_TST_TYPE_MAIN_U32)
      return false;
   bool is_signed = (ttype == PCO_TST_TYPE_MAIN_S32);

   const pco_instr *g_cndsm = NULL;
   const pco_instr *g_br = NULL;
   pco_foreach_instr_in_block (in, g_then) {
      if (in->op == PCO_OP_CNDSM && !g_cndsm) {
         uint32_t adj = 0U;
         if (!vref_const_val(in->src[1], &adj) || adj != 2U)
            return false;
         g_cndsm = in;
      } else if (in->op == PCO_OP_BR && g_cndsm && !g_br &&
                 pco_instr_has_branch_cnd(in) &&
                 pco_instr_get_branch_cnd(in) == PCO_BRANCH_CND_ALLINST &&
                 in->target_cf_node == &epilogue->cf_node) {
         g_br = in;
      } else {
         return false;
      }
   }
   if (!g_cndsm || !g_br || !pco_instr_has_cnd(g_cndsm))
      return false;
   enum pco_cnd cndsm_cnd = pco_instr_get_cnd(g_cndsm);
   bool is_lt_break = (top == PCO_TST_OP_MAIN_LESS && cndsm_cnd == PCO_CND_P0_FALSE) ||
                      (top == PCO_TST_OP_MAIN_GEQUAL && cndsm_cnd == PCO_CND_P0_TRUE);
   if (!is_lt_break)
      return false;

   pco_ref cmp_idx = bcmp->src[0];
   pco_ref bound_ref = bcmp->src[1];
   if (!pco_ref_is_reg(cmp_idx) || pco_ref_get_reg_class(cmp_idx) != PCO_REG_CLASS_TEMP)
      return false;

   pco_ref idx_reg = cmp_idx;
   const pco_instr *idx_copy = NULL;
   for (struct list_head *n = body_head->instrs.prev;
        n != &body_head->instrs; n = n->prev) {
      const pco_instr *in = list_entry(n, pco_instr, link);
      if (!vbrlt_instr_writes_reg(in, cmp_idx))
         continue;
      if ((in->op == PCO_OP_MBYP || in->op == PCO_OP_MOV) &&
          pco_ref_is_reg(in->src[0]) &&
          pco_ref_get_reg_class(in->src[0]) == PCO_REG_CLASS_TEMP &&
          pco_ref_get_chans(in->src[0]) == 1U) {
         idx_reg = in->src[0];
         idx_copy = in;
         break;
      }
      return false;
   }

   /* Promoting top-tested (body_head; if (i >= n) break; rest) to bottom-tested
    * CTRL.BRLT skips body_head's final exhausted execution (and all executions
    * when n <= 0). Require every body_head op to be pure and every destination
    * to be a scalar temp proven dead on all loop exits.
    */
   pco_foreach_instr_in_block (in, body_head) {
      if (!vbrlt_op_is_pure_uniform(in->op))
         return false;
      for (unsigned d = 0; d < in->num_dests; ++d) {
         pco_ref dr = in->dest[d];
         if (pco_ref_is_null(dr))
            continue;
         if (!pco_ref_is_reg(dr) ||
             pco_ref_get_reg_class(dr) != PCO_REG_CLASS_TEMP ||
             pco_ref_get_chans(dr) != 1U ||
             !vbrlt_reg_dead_after_cf(&loop->cf_node, dr, 4U))
            return false;
      }
   }

   pco_cf_node *prev_node = vbrlt_cf_sibling_prev(&loop->cf_node);
   if (!prev_node || prev_node->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;
   pco_block *prev_b = pco_cf_node_as_block(prev_node);

   bool init_zero = false;
   for (struct list_head *n = prev_b->instrs.prev;
        n != &prev_b->instrs; n = n->prev) {
      const pco_instr *in = list_entry(n, pco_instr, link);
      if (!vbrlt_instr_writes_reg(in, idx_reg))
         continue;
      if ((in->op == PCO_OP_MBYP || in->op == PCO_OP_MOV || in->op == PCO_OP_MOVI32) &&
          vbrlt_is_const_zero(in->src[0]))
         init_zero = true;
      break;
   }
   if (!init_zero)
      return false;

   if (vbrlt_cf_list_writes_reg(&loop->body, bound_ref))
      return false;
   bool bound_is_const = false;
   uint32_t bound_const = 0U;
   if (vref_const_val(bound_ref, &bound_const)) {
      bound_is_const = true;
   } else {
      bool unif = vbrlt_ref_is_uniform_in_block(prev_b, NULL, bound_ref, 4U);
      for (int od = (int)vc->brlt_depth - 1; !unif && od >= 0; --od) {
         const pco_loop *ol = vc->brlt_stack[od].loop;
         if (vbrlt_cf_list_writes_reg(&ol->body, bound_ref))
            break;
         pco_cf_node *oprev = vbrlt_cf_sibling_prev((pco_cf_node *)&ol->cf_node);
         if (!oprev || oprev->type != PCO_CF_NODE_TYPE_BLOCK)
            break;
         unif = vbrlt_ref_is_uniform_in_block(pco_cf_node_as_block(oprev),
                                              NULL, bound_ref, 4U);
      }
      if (!unif)
         return false;
   }

   unsigned inc_cnt = 0U;
   const pco_instr *idx_inc = NULL;
   if (!vbrlt_count_inc_in_list(&loop->body, idx_reg, &inc_cnt, &idx_inc, true) ||
       inc_cnt != 1U || !idx_inc)
      return false;

   const pco_instr *skip_copy = NULL;
   if (idx_copy) {
      pco_cf_node *after_g = vbrlt_cf_sibling_next(guard_node);
      pco_block *after_b = (after_g && after_g->type == PCO_CF_NODE_TYPE_BLOCK)
                              ? pco_cf_node_as_block(after_g) : NULL;
      bool no_body_read = true;
      for (const pco_instr *in = pco_next_instr((pco_instr *)idx_copy); in;
           in = pco_next_instr((pco_instr *)in)) {
         if (vbrlt_instr_reads_reg(in, cmp_idx)) {
            no_body_read = false;
            break;
         }
         if (vbrlt_instr_writes_reg(in, cmp_idx))
            break;
      }
      if (no_body_read &&
          after_b && vbrlt_reg_dead_from(after_b, cmp_idx, 16U) &&
          vbrlt_reg_dead_after_cf(&loop->cf_node, cmp_idx, 4U))
         skip_copy = idx_copy;
   }

   const pco_instr *skip_inc = NULL;
   if (vbrlt_count_reads_in_list(&loop->body, idx_reg, bcmp, skip_copy, idx_inc) == 0U &&
       vbrlt_reg_dead_after_cf(&loop->cf_node, idx_reg, 4U))
      skip_inc = idx_inc;

   unsigned d = vc->brlt_depth++;
   vc->brlt_slot_mask |= BITFIELD_BIT((unsigned)pick_slot);
   vc->brlt_stack[d].loop = loop;
   vc->brlt_stack[d].prologue = prologue;
   vc->brlt_stack[d].interlogue = interlogue;
   vc->brlt_stack[d].epilogue = epilogue;
   vc->brlt_stack[d].body_head = body_head;
   vc->brlt_stack[d].guard_cond_block = g_cond;
   vc->brlt_stack[d].guard_then_block = g_then;
   vc->brlt_stack[d].prologue_br_instr = pro_br;
   vc->brlt_stack[d].idx_copy_instr = skip_copy;
   vc->brlt_stack[d].idx_inc_instr = skip_inc;
   vc->brlt_stack[d].br_back_instr = br_back;
   vc->brlt_stack[d].bound_ref = bound_ref;
   vc->brlt_stack[d].bound_is_const = bound_is_const;
   vc->brlt_stack[d].bound_const = bound_const;
   vc->brlt_stack[d].bound_is_signed = is_signed;
   vc->brlt_stack[d].slot_idx = (uint8_t)pick_slot;
   vc->brlt_stack[d].prologue_loaded = false;
   return true;
}

static bool vloop_instr_is_plain(const pco_instr *in)
{
   return (!pco_instr_has_exec_cnd(in) || pco_instr_has_default_exec(in)) &&
          (!pco_instr_has_rpt(in) || pco_instr_get_rpt(in) == 1U) &&
          (!pco_instr_has_atom(in) || !pco_instr_get_atom(in)) &&
          (!pco_instr_has_end(in) || !pco_instr_get_end(in)) &&
          (!pco_instr_has_olchk(in) || !pco_instr_get_olchk(in));
}

#define VOLCANIC_LOOP_MAX_BODY 32U
#define VOLCANIC_LOOP_TAIL_MAX 4U

/* Whether a block is cheap and harmless to run without any active lanes. */
static bool vloop_block_is_short_alu(pco_block *block)
{
   if (list_length(&block->instrs) > VOLCANIC_LOOP_TAIL_MAX)
      return false;

   pco_foreach_instr_in_block (in, block) {
      if (!vloop_instr_is_plain(in) || !vbrlt_op_is_pure_uniform(in->op))
         return false;
      for (unsigned d = 0U; d < in->num_dests; ++d) {
         if (!pco_ref_is_reg(in->dest[d]) ||
             pco_ref_get_reg_class(in->dest[d]) != PCO_REG_CLASS_TEMP)
            return false;
      }
   }
   return true;
}

static bool vloop_is_branch(const pco_instr *in, enum pco_branch_cnd cnd,
                            const pco_cf_node *target)
{
   return in && in->op == PCO_OP_BR && pco_instr_get_branch_cnd(in) == cnd &&
          in->target_cf_node == target;
}

static pco_instr *vloop_clone_instr(const pco_instr *in)
{
   pco_instr *copy =
      pco_instr_create(in->parent_func, in->num_dests, in->num_srcs);
   copy->op = in->op;
   memcpy(copy->dest, in->dest, in->num_dests * sizeof(*in->dest));
   memcpy(copy->src, in->src, in->num_srcs * sizeof(*in->src));
   memcpy(copy->mod, in->mod, sizeof(in->mod));
   copy->live_temps = in->live_temps;
   memcpy(copy->live_temps_mask, in->live_temps_mask,
          sizeof(in->live_temps_mask));
   return copy;
}

/* The last break in a loop branches to the exit once no lanes are left. If only
 * a few ALU ops follow, fall through them instead: the loop's own branch exits
 * too in that case, and every other iteration saves a branch.
 */
static bool vloop_drop_tail_branch(pco_loop *loop)
{
   const pco_cf_node *latch = pco_cf_node_head(&loop->interlogue);
   const pco_cf_node *exit = pco_cf_node_head(&loop->epilogue);
   pco_cf_node *tail = pco_cf_node_tail(&loop->body);
   if (tail->type != PCO_CF_NODE_TYPE_BLOCK || tail->link.prev == &loop->body ||
       !vloop_block_is_short_alu(pco_cf_node_as_block(tail)))
      return false;

   pco_cf_node *prev = list_entry(tail->link.prev, pco_cf_node, link);
   if (prev->type != PCO_CF_NODE_TYPE_IF)
      return false;

   /* Skip the exit test. CTRL.BRLT and vloop_rotate() need its branch. */
   pco_cf_node *head = pco_cf_node_head(&loop->body);
   if (prev == head || prev->link.prev == &head->link)
      return false;

   pco_if *pif = pco_cf_node_as_if(prev);
   struct list_head *list = pif->pred_exec ? &pif->then_body : &pif->epilogue;
   if (!list_is_singular(list) ||
       pco_cf_node_head(list)->type != PCO_CF_NODE_TYPE_BLOCK)
      return false;

   pco_instr *br = pco_last_instr(pco_cf_node_as_block(pco_cf_node_head(list)));
   if (!vloop_is_branch(br, PCO_BRANCH_CND_ALLINST, exit) &&
       !vloop_is_branch(br, PCO_BRANCH_CND_ALLINST, latch))
      return false;

   pco_instr_delete(br);
   return true;
}

/* Repeat the exit test of a short loop at its end:
 *
 *    while (1) { if (!c) break; body; }  ->  if (c) do { body; } while (c);
 *
 * Each iteration then takes a single branch, instead of one for the test and
 * one back to the start.
 */
static bool vloop_rotate(pco_loop *loop)
{
   pco_block *latch =
      pco_cf_node_as_block(pco_cf_node_head(&loop->interlogue));
   const pco_cf_node *exit = pco_cf_node_head(&loop->epilogue);
   pco_cf_node *head = pco_cf_node_head(&loop->body);
   if (head->type != PCO_CF_NODE_TYPE_BLOCK ||
       !list_is_empty(&pco_cf_node_as_block(head)->instrs) ||
       list_is_singular(&loop->body))
      return false;

   pco_cf_node *guard_node = list_entry(head->link.next, pco_cf_node, link);
   if (guard_node->type != PCO_CF_NODE_TYPE_IF ||
       guard_node->link.next == &loop->body)
      return false;

   pco_cf_node *entry = list_entry(guard_node->link.next, pco_cf_node, link);
   pco_if *guard = pco_cf_node_as_if(guard_node);
   if (entry->type != PCO_CF_NODE_TYPE_BLOCK || !guard->pred_exec ||
       !list_is_singular(&guard->prologue) ||
       !list_is_singular(&guard->then_body) ||
       !list_is_empty(&guard->else_body))
      return false;

   pco_block *blocks[] = {
      pco_cf_node_as_block(pco_cf_node_head(&guard->prologue)),
      pco_cf_node_as_block(pco_cf_node_head(&guard->then_body)),
   };
   pco_foreach_instr_in_block (in, blocks[0]) {
      if (in->op != PCO_OP_BCMP && in->op != PCO_OP_TSTZ)
         return false;
   }

   pco_instr *exit_br = pco_last_instr(blocks[1]);
   if (!vloop_is_branch(exit_br, PCO_BRANCH_CND_ALLINST, exit))
      return false;

   pco_instr *back = pco_last_instr(latch);
   for (unsigned i = 0U; i < ARRAY_SIZE(blocks); ++i) {
      pco_foreach_instr_in_block (in, blocks[i]) {
         if (in == exit_br)
            break;
         pco_instr *copy = vloop_clone_instr(in);
         copy->parent_block = latch;
         list_addtail(&copy->link, &back->link);
      }
   }
   back->target_cf_node = entry;
   return true;
}

/* Combine the last break of a rotated loop with its exit test:
 *
 *    if (hit) break; i++; if (!(i < n)) { idx = -1; break; }
 *
 * This updates the execution mask twice per iteration. Collect both conditions
 * in P0 instead, and write the constants after the loop. They are for the lanes
 * which fail the exit test there: lanes which broke passed it last, and didn't
 * change its sources since.
 */
static bool vloop_merge_break(pco_loop *loop, pco_block *latch)
{
   pco_cf_node *tail_node = pco_cf_node_tail(&loop->body);
   if (tail_node->type != PCO_CF_NODE_TYPE_BLOCK ||
       tail_node->link.prev == &loop->body)
      return false;
   pco_block *tail = pco_cf_node_as_block(tail_node);
   pco_cf_node *prev = list_entry(tail_node->link.prev, pco_cf_node, link);
   if (prev->type != PCO_CF_NODE_TYPE_IF || !vloop_block_is_short_alu(tail))
      return false;

   /* Many other ops use P0 internally. */
   pco_foreach_instr_in_block (in, tail) {
      if (in->op != PCO_OP_IADD32 && in->op != PCO_OP_MBYP &&
          in->op != PCO_OP_MOV && in->op != PCO_OP_MOVI32)
         return false;
   }

   pco_if *pif = pco_cf_node_as_if(prev);
   if (!pif->pred_exec || !list_is_singular(&pif->prologue) ||
       !list_is_singular(&pif->then_body) || !list_is_empty(&pif->else_body))
      return false;
   pco_block *then = pco_cf_node_as_block(pco_cf_node_head(&pif->then_body));
   pco_instr *brk = pco_first_instr(then);
   if (list_length(&then->instrs) != 1U || brk->op != PCO_OP_CNDSM ||
       pco_instr_get_cnd(brk) != PCO_CND_P0_TRUE)
      return false;

   /* Exit test, constants for the lanes failing it, CNDSM, BR. */
   pco_instr *cmp = pco_first_instr(latch);
   const pco_instr *back = pco_last_instr(latch);
   if (!cmp || cmp->op != PCO_OP_BCMP || !vloop_instr_is_plain(cmp) ||
       !pco_ref_is_pred(cmp->dest[0]) || cmp->dest[0].val != PCO_PRED_P0 ||
       list_length(&latch->instrs) < 3U)
      return false;
   pco_instr *exit_brk = pco_prev_instr(pco_last_instr(latch));
   if (exit_brk->op != PCO_OP_CNDSM ||
       pco_instr_get_cnd(exit_brk) != PCO_CND_P0_FALSE ||
       !pco_refs_are_equal(exit_brk->src[0], brk->src[0], true) ||
       !pco_refs_are_equal(exit_brk->src[1], brk->src[1], true))
      return false;

   if (pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_S32 &&
       pco_instr_get_tst_type_main(cmp) != PCO_TST_TYPE_MAIN_U32)
      return false;
   enum pco_tst_op_main inverse;
   switch (pco_instr_get_tst_op_main(cmp)) {
   case PCO_TST_OP_MAIN_LESS:
      inverse = PCO_TST_OP_MAIN_GEQUAL;
      break;
   case PCO_TST_OP_MAIN_GEQUAL:
      inverse = PCO_TST_OP_MAIN_LESS;
      break;
   case PCO_TST_OP_MAIN_EQUAL:
      inverse = PCO_TST_OP_MAIN_NOTEQUAL;
      break;
   case PCO_TST_OP_MAIN_NOTEQUAL:
      inverse = PCO_TST_OP_MAIN_EQUAL;
      break;
   default:
      return false;
   }

   unsigned num_movs = 0U;
   for (pco_instr *in = pco_next_instr(cmp); in != exit_brk;
        in = pco_next_instr(in), ++num_movs) {
      uint32_t val;
      if ((in->op != PCO_OP_MBYP && in->op != PCO_OP_MOV &&
           in->op != PCO_OP_MOVI32) ||
          pco_instr_get_exec_cnd(in) != PCO_EXEC_CND_E1_Z0 ||
          pco_instr_get_rpt(in) != 1U || !pco_ref_is_temp(in->dest[0]) ||
          pco_ref_has_mods_set(in->src[0]) || !vref_const_val(in->src[0], &val))
         return false;
   }

   for (unsigned s = 0U; s < cmp->num_srcs; ++s) {
      uint32_t val;
      const pco_ref src = cmp->src[s];
      if (pco_ref_has_mods_set(src))
         return false;
      if (vref_const_val(src, &val) ||
          (pco_ref_is_reg(src) &&
           pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED))
         continue;
      if (!pco_ref_is_temp(src))
         return false;
      /* Only the tail may change it, in the lanes which don't break. */
      for (pco_block *block = pco_cf_node_as_block(back->target_cf_node);
           block != tail; block = pco_next_block(block)) {
         pco_foreach_instr_in_block (in, block) {
            for (unsigned d = 0U; d < in->num_dests; ++d) {
               const pco_ref dest = in->dest[d];
               if (pco_ref_is_idx_reg(dest) ||
                   (pco_ref_is_temp(dest) &&
                    dest.val < src.val + pco_ref_get_chans(src) &&
                    src.val < dest.val + pco_ref_get_chans(dest)))
                  return false;
            }
         }
      }
   }

   if (num_movs) {
      pco_block *exit =
         pco_cf_node_as_block(pco_cf_node_head(&loop->epilogue));
      pco_instr *end = pco_last_instr(exit);
      if (!end || end->op != PCO_OP_CNDEND)
         return false;
      pco_instr *copy = vloop_clone_instr(cmp);
      copy->parent_block = exit;
      list_addtail(&copy->link, &exit->instrs);
      for (pco_instr *in = pco_next_instr(cmp), *next; in != exit_brk; in = next) {
         next = pco_next_instr(in);
         list_del(&in->link);
         in->parent_block = exit;
         list_addtail(&in->link, &exit->instrs);
      }
   }

   pco_foreach_instr_in_block (in, tail)
      pco_instr_set_exec_cnd(in, PCO_EXEC_CND_E1_Z0);
   pco_instr_set_exec_cnd(cmp, PCO_EXEC_CND_E1_Z0);
   pco_instr_set_tst_op_main(cmp, inverse);
   pco_instr_set_cnd(exit_brk, PCO_CND_P0_TRUE);
   pco_instr_delete(brk);
   return true;
}

static bool vloop_opt(pco_loop *loop, bool counted)
{
   if (!list_is_singular(&loop->interlogue) ||
       !list_is_singular(&loop->epilogue) || list_is_empty(&loop->body))
      return false;

   /* Without a continue, the latch is only the branch back. */
   pco_block *latch =
      pco_cf_node_as_block(pco_cf_node_head(&loop->interlogue));
   if (list_length(&latch->instrs) != 1U ||
       !vloop_is_branch(pco_first_instr(latch), PCO_BRANCH_CND_ANYINST,
                        pco_cf_node_head(&loop->body)))
      return false;

   /* The branches don't matter next to a large body. */
   unsigned num_instrs = 0U;
   for (pco_block *block = pco_next_block(
           pco_cf_node_as_block(pco_cf_node_head(&loop->prologue)));
        block != latch; block = pco_next_block(block)) {
      if (block->cf_node.parent->type == PCO_CF_NODE_TYPE_LOOP &&
          block->cf_node.parent != &loop->cf_node)
         return false;
      num_instrs += list_length(&block->instrs);
   }
   if (num_instrs > VOLCANIC_LOOP_MAX_BODY)
      return false;

   bool progress = vloop_drop_tail_branch(loop);
   if (!counted && vloop_rotate(loop)) {
      vloop_merge_break(loop, latch);
      progress = true;
   }
   return progress;
}

/**
 * \brief Removes redundant branches from short lowered Volcanic loops.
 *
 * Runs after RA, so this doesn't change the register allocation.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_volcanic_opt_loops(pco_shader *shader)
{
   if (shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (!pco_func_first_loop(func))
         continue;

      /* CTRL.BRLT already drops the exit test of uniform counted loops. Match
       * them the way the encoder will.
       */
      struct vemit_ctx *vc = rzalloc(NULL, struct vemit_ctx);
      struct util_dynarray counted;
      util_dynarray_init(&counted, vc);
      pco_foreach_block_in_func (block, func) {
         if (vbrlt_try_begin_loop(vc, block))
            util_dynarray_append(&counted,
                                 vc->brlt_stack[vc->brlt_depth - 1U].loop);
         if (vc->brlt_depth &&
             block == vc->brlt_stack[vc->brlt_depth - 1U].interlogue) {
            vc->brlt_depth--;
            vc->brlt_slot_mask &=
               ~BITFIELD_BIT(vc->brlt_stack[vc->brlt_depth].slot_idx);
         }
      }

      pco_foreach_loop_in_func (loop, func) {
         bool is_counted = false;
         util_dynarray_foreach (&counted, const pco_loop *, it)
            is_counted |= *it == loop;
         progress |= vloop_opt(loop, is_counted);
      }
      ralloc_free(vc);
   }

   if (progress)
      pco_index(shader, true);
   return progress;
}

static bool vbrlt_emit_prologue_load(struct vemit_ctx *vc)
{
   assert(vc->brlt_depth > 0U);
   struct vbrlt_loop *st = &vc->brlt_stack[vc->brlt_depth - 1U];
   if (st->prologue_loaded)
      return true;
   st->prologue_loaded = true;

   const struct pco_volcanic_reg sl =
      pco_vreg(PCO_VOLCANIC_BANK_SLOT, st->slot_idx);
   const enum pco_volcanic_int_fmt ifmt =
      st->bound_is_signed ? PCO_VOLCANIC_INT_FMT_S32 : PCO_VOLCANIC_INT_FMT_U32;

   if (st->bound_is_const) {
      bool zero_trips = st->bound_is_signed ? ((int32_t)st->bound_const <= 0)
                                            : (st->bound_const == 0U);
      if (zero_trips) {
         uint8_t fw = vemit_consume_wait(vc);
         if (vc->wf_batch_limit && !vemit_wf_split_wait(vc, &fw))
            return false;
         struct vbr_patch patch = {
            .br_dword = vemit_cur_dword(vc),
            .instr = st->prologue_br_instr,
            .op = PCO_VOLCANIC_CTRL_BR,
            .bcc = 0,
            .fence_wait = fw,
            .kind = VBR_TARGET_CF_NODE,
         };
         util_dynarray_append(&vc->br_patches, patch);
         return vemit_ctrl(vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_BR,
            .bcc = 0,
            .fence_wait = fw,
            .imm = 0,
            .min_words = 2,
         });
      }
      return vemit_limm(vc, st->bound_const - 1U, sl);
   }

   struct pco_volcanic_reg bound_reg;
   if (!vmap_ref(vc, st->bound_ref, &bound_reg))
      return false;

   const enum pco_tst_type_main ttype =
      st->bound_is_signed ? PCO_TST_TYPE_MAIN_S32 : PCO_TST_TYPE_MAIN_U32;
   const enum pco_tst_op_main top =
      st->bound_is_signed ? PCO_TST_OP_MAIN_GZERO : PCO_TST_OP_MAIN_NOTEQUAL;

   if (!vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK, ttype, top,
                            bound_reg, false, false,
                            pco_vreg(PCO_VOLCANIC_BANK_SC, 0), false, false))
      return false;

   if (!vemit_cond(vc, (struct pco_volcanic_cond){
          .op = PCO_VOLCANIC_COND_CNDSM,
          .cc = PCO_VOLCANIC_CC_ALWAYS,
          .cc2 = 3, /* P0_FALSE: mask off when !(bound > 0) / !(bound != 0) */
          .sf = 4,
          .p0 = 0,
          .p1 = 0,
          .neg0 = false,
          .adj = 2,
       }))
      return false;

   uint8_t fw = vemit_consume_wait(vc);
   if (vc->wf_batch_limit && !vemit_wf_split_wait(vc, &fw))
      return false;
   struct vbr_patch patch = {
      .br_dword = vemit_cur_dword(vc),
      .instr = st->prologue_br_instr,
      .op = PCO_VOLCANIC_CTRL_BR,
      .bcc = 2, /* ALLINST */
      .fence_wait = fw,
      .kind = VBR_TARGET_CF_NODE,
   };
   util_dynarray_append(&vc->br_patches, patch);
   if (!vemit_ctrl(vc, (struct pco_volcanic_ctrl){
          .op = PCO_VOLCANIC_CTRL_BR,
          .bcc = 2,
          .fence_wait = fw,
          .imm = 0,
          .min_words = 2,
       }))
      return false;

   int sc_neg1 = pco_volcanic_sc_lookup(0xffffffffU);
   assert(sc_neg1 >= 0);
   return vemit_int_add(vc, PCO_VOLCANIC_CC_ALWAYS, ifmt,
                        sl, bound_reg, false, false,
                        pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_neg1),
                        false, false);
}

static bool vreg_overlaps_ref(const pco_instr *instr, pco_ref target,
                              unsigned target_chans);

/* Resolve a compile-time offset decomposition (optional TEMP/SHARED base +
 * uint32 constant add) by scanning backwards within the current basic block
 * across MOVI32 / MOV / MBYP / simple carry-free IADD32 definitions.
 * When `has_base` is true and `def` is a TEMP base, verifies `base` is not
 * overwritten between `def` and `before`.
 */
static bool vresolve_block_offset(const pco_block *block,
                                  const pco_instr *span_first,
                                  const pco_instr *before,
                                  pco_ref ref,
                                  bool allow_in_place_def,
                                  bool *has_base,
                                  pco_ref *base_out,
                                  uint32_t *const_out,
                                  const pco_instr **def_out)
{
   *has_base = false;
   *base_out = pco_ref_null();
   *const_out = 0U;
   if (def_out)
      *def_out = NULL;
   const pco_instr *const orig_before = before;
   uint32_t accum = 0U;

   for (unsigned depth = 0U; depth < 8U; ++depth) {
      uint32_t c = 0U;
      if (vref_const_val(ref, &c)) {
         if ((uint64_t)accum + c > UINT32_MAX)
            return false;
         *const_out = accum + c;
         return true;
      }
      if (!block || !before || !pco_ref_is_reg(ref))
         return false;
      const enum pco_reg_class cls = pco_ref_get_reg_class(ref);
      if (cls != PCO_REG_CLASS_TEMP) {
         if (cls == PCO_REG_CLASS_SHARED && !pco_ref_has_mods_set(ref)) {
            *has_base = true;
            *base_out = ref;
            *const_out = accum;
            return true;
         }
         return false;
      }
      const pco_instr *def = NULL;
      for (struct list_head *n = before->link.prev;
           n != &block->instrs;
           n = n->prev) {
         const pco_instr *prev = list_entry(n, pco_instr, link);
         if (vreg_overlaps_ref(prev, ref, 1U)) {
            def = prev;
            break;
         }
      }
      if (!def) {
         if (depth == 0U && !pco_ref_has_mods_set(ref)) {
            *has_base = true;
            *base_out = ref;
            *const_out = accum;
            return true;
         }
         return false;
      }
      if (pco_instr_has_exec_cnd(def)) {
         const enum pco_volcanic_cc def_cc =
            vmap_exec_cnd(pco_instr_get_exec_cnd(def));
         if (def_cc != PCO_VOLCANIC_CC_EXEC_MASK &&
             def_cc != PCO_VOLCANIC_CC_ALWAYS) {
            if (depth == 0U && !pco_ref_has_mods_set(ref)) {
               *has_base = true;
               *base_out = ref;
               *const_out = accum;
               return true;
            }
            return false;
         }
      }
      if (def->op == PCO_OP_MOVI32 || def->op == PCO_OP_MOV ||
          def->op == PCO_OP_MBYP) {
         if (pco_ref_has_mods_set(def->src[0]))
            return false;
         ref = def->src[0];
         before = def;
         continue;
      }
      if (def->op == PCO_OP_IADD32 &&
          pco_ref_is_null(def->src[2]) &&
          !pco_ref_has_mods_set(def->src[0]) &&
          !pco_ref_has_mods_set(def->src[1])) {
         uint32_t imm = 0U;
         pco_ref b = pco_ref_null();
         if (vref_const_val(def->src[1], &imm)) {
            b = def->src[0];
         } else if (vref_const_val(def->src[0], &imm)) {
            b = def->src[1];
         } else {
            return false;
         }
         if (!pco_ref_is_reg(b))
            return false;
         const enum pco_reg_class bcls = pco_ref_get_reg_class(b);
         if (bcls != PCO_REG_CLASS_TEMP && bcls != PCO_REG_CLASS_SHARED)
            return false;
         if ((uint64_t)accum + imm > UINT32_MAX)
            return false;
         if (bcls == PCO_REG_CLASS_TEMP) {
            bool def_in_span = false;
            if (allow_in_place_def && span_first && span_first != orig_before) {
               for (struct list_head *m = span_first->link.next;
                    m != &block->instrs;
                    m = m->next) {
                  const pco_instr *mi = list_entry(m, pco_instr, link);
                  if (mi == orig_before)
                     break;
                  if (mi == def) {
                     def_in_span = true;
                     break;
                  }
               }
            }
            if (vreg_overlaps_ref(def, b, 1U) && !def_in_span) {
               if (depth == 0U && !pco_ref_has_mods_set(ref)) {
                  *has_base = true;
                  *base_out = ref;
                  *const_out = accum;
                  return true;
               }
               return false;
            }
            for (struct list_head *n = orig_before->link.prev;
                 n != &def->link;
                 n = n->prev) {
               const pco_instr *mid = list_entry(n, pco_instr, link);
               if (vreg_overlaps_ref(mid, b, 1U))
                  return false;
            }
         }
         *has_base = true;
         *base_out = b;
         *const_out = accum + imm;
         if (def_out)
            *def_out = def;
         return true;
      }
      if (depth == 0U && !pco_ref_has_mods_set(ref)) {
         *has_base = true;
         *base_out = ref;
         *const_out = accum;
         return true;
      }
      return false;
   }
   return false;
}

static bool vreg_scalar_equal(pco_ref a, pco_ref b)
{
   return pco_ref_is_reg(a) && pco_ref_is_reg(b) &&
          pco_ref_get_reg_class(a) == pco_ref_get_reg_class(b) &&
          a.val == b.val;
}

static bool vreg_overlaps_ref(const pco_instr *instr, pco_ref target,
                              unsigned target_chans)
{
   if (!pco_ref_is_reg(target))
      return false;
   const enum pco_reg_class tcls = pco_ref_get_reg_class(target);
   const unsigned t0 = target.val;
   const unsigned t1 = t0 + target_chans;
   pco_foreach_instr_dest (pdest, instr) {
      if (!pco_ref_is_reg(*pdest) || pco_ref_get_reg_class(*pdest) != tcls)
         continue;
      const unsigned d0 = pdest->val;
      const unsigned d1 = d0 + MAX2(pco_ref_get_chans(*pdest), 1U);
      if (d0 < t1 && t0 < d1)
         return true;
   }
   return false;
}

static bool vresolve_and_mask_sh(const pco_block *block,
                                 const pco_instr *before,
                                 pco_ref ref,
                                 uint32_t expected_mask,
                                 pco_ref *sh_out)
{
   if (!block || !before || !pco_ref_is_reg(ref))
      return false;
   if (pco_ref_get_reg_class(ref) != PCO_REG_CLASS_TEMP)
      return false;
   const pco_instr *def = NULL;
   for (struct list_head *n = before->link.prev;
        n != &block->instrs;
        n = n->prev) {
      const pco_instr *prev = list_entry(n, pco_instr, link);
      if (vreg_overlaps_ref(prev, ref, 1U)) {
         def = prev;
         break;
      }
   }
   if (!def || def->op != PCO_OP_LOGICAL ||
       pco_instr_get_logiop(def) != PCO_LOGIOP_AND ||
       (pco_instr_has_exec_cnd(def) &&
        vmap_exec_cnd(pco_instr_get_exec_cnd(def)) != PCO_VOLCANIC_CC_EXEC_MASK) ||
       !vreg_scalar_equal(def->dest[0], ref) ||
       !pco_ref_is_null(def->src[0]) || !pco_ref_is_null(def->src[2]) ||
       pco_ref_has_mods_set(def->src[1]) || pco_ref_has_mods_set(def->src[3]))
      return false;
   pco_ref sh = pco_ref_null();
   uint32_t mask = 0U;
   if (pco_ref_is_hwreg(def->src[1]) &&
       pco_ref_get_reg_class(def->src[1]) == PCO_REG_CLASS_SHARED &&
       vref_const_val(def->src[3], &mask)) {
      sh = def->src[1];
   } else if (pco_ref_is_hwreg(def->src[3]) &&
              pco_ref_get_reg_class(def->src[3]) == PCO_REG_CLASS_SHARED &&
              vref_const_val(def->src[1], &mask)) {
      sh = def->src[3];
   } else {
      return false;
   }
   if (mask != expected_mask)
      return false;
   *sh_out = sh;
   return true;
}

static bool vld_block_is_eligible(const pco_instr *instr)
{
   if (instr->op != PCO_OP_LD_BLOCK && instr->op != PCO_OP_LD_BOUNDED)
      return false;
   if (pco_instr_has_exec_cnd(instr) &&
       vmap_exec_cnd(pco_instr_get_exec_cnd(instr)) != PCO_VOLCANIC_CC_EXEC_MASK)
      return false;
   if (!pco_ref_is_imm(instr->src[1]))
      return false;
   const unsigned dwords = pco_ref_get_imm(instr->src[1]);
   if (dwords == 0U || dwords > 4U)
      return false;
   /* Require a direct SHARED 64-bit buffer base pair and scalar limit/blim. */
   if (!pco_ref_is_hwreg(instr->src[2]) ||
       pco_ref_get_reg_class(instr->src[2]) != PCO_REG_CLASS_SHARED)
      return false;
   if (instr->op == PCO_OP_LD_BOUNDED) {
      if (dwords != 1U)
         return false;
      if (!vreg_scalar_equal(instr->src[3], instr->src[4]))
         return false;
      if (!pco_ref_is_reg(instr->src[5]))
         return false;
      const enum pco_reg_class lcls = pco_ref_get_reg_class(instr->src[5]);
      return lcls == PCO_REG_CLASS_TEMP || lcls == PCO_REG_CLASS_SHARED;
   }
   if (!pco_ref_is_reg(instr->src[4]) || !pco_ref_is_reg(instr->src[5]))
      return false;
   const enum pco_reg_class lcls = pco_ref_get_reg_class(instr->src[4]);
   const enum pco_reg_class bcls = pco_ref_get_reg_class(instr->src[5]);
   if ((lcls != PCO_REG_CLASS_TEMP && lcls != PCO_REG_CLASS_SHARED) ||
       (bcls != PCO_REG_CLASS_TEMP && bcls != PCO_REG_CLASS_SHARED))
      return false;
   return true;
}

static bool vld_block_key_match(const pco_instr *a, const pco_instr *b)
{
   return vreg_scalar_equal(a->src[2], b->src[2]) &&
          vreg_scalar_equal(a->src[4], b->src[4]) &&
          vreg_scalar_equal(a->src[5], b->src[5]);
}

/* Fail-closed allowlist of pure per-lane ops safe to duplicate into a
 * mutually-exclusive CNDST(P0_TRUE) fast-path / CNDEF slow-path diamond.
 */
static bool vld_block_span_op_safe(const pco_instr *in, bool *pred_live)
{
   if (pco_instr_has_exec_cnd(in)) {
      const enum pco_volcanic_cc cc = vmap_exec_cnd(pco_instr_get_exec_cnd(in));
      if (cc != PCO_VOLCANIC_CC_EXEC_MASK && cc != PCO_VOLCANIC_CC_ALWAYS)
         return false;
   }
   pco_foreach_instr_dest (pdest, in) {
      if (pco_ref_is_null(*pdest))
         continue;
      if (pco_ref_is_pred(*pdest))
         continue;
      if (!pco_ref_is_reg(*pdest))
         return false;
      const enum pco_reg_class cls = pco_ref_get_reg_class(*pdest);
      if (cls != PCO_REG_CLASS_TEMP && cls != PCO_REG_CLASS_INTERN)
         return false;
   }
   /* Reject reads of pre-span predicates (only allow if written inside span). */
   pco_foreach_instr_src (psrc, in) {
      if (pco_ref_is_pred(*psrc) && !*pred_live)
         return false;
   }
   switch (in->op) {
   case PCO_OP_MOV:
   case PCO_OP_MOVI32:
   case PCO_OP_MOVS1:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_FABS:
   case PCO_OP_FNEG:
   case PCO_OP_FADD:
   case PCO_OP_FADD_HALF:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_PACKED_FADD:
   case PCO_OP_PACKED_FMUL:
   case PCO_OP_PACKED_FMAD:
   case PCO_OP_PACK_HALF:
   case PCO_OP_PACK_HALF_MUL:
   case PCO_OP_MERGE_HALVES:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_UNPCK:
   case PCO_OP_FCEIL:
   case PCO_OP_FFLR:
   case PCO_OP_FFRC:
   case PCO_OP_FRCP:
   case PCO_OP_FRED:
   case PCO_OP_FRSQ:
   case PCO_OP_FSQRT:
   case PCO_OP_FSIN:
   case PCO_OP_FCOS:
   case PCO_OP_FSINC:
   case PCO_OP_FEXP:
   case PCO_OP_FLOG:
   case PCO_OP_FLOGCN:
   case PCO_OP_FSIGN:
   case PCO_OP_COPYSIGN:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_ISIGN:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_BFI:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_SEXT_BYTE:
   case PCO_OP_ALIGN_DOWN:
   case PCO_OP_UDOT8:
   case PCO_OP_BCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_SCMP:
   case PCO_OP_TSTZ:
   case PCO_OP_PSEL:
   case PCO_OP_PSEL_TRIG:
   case PCO_OP_WDF:
   case PCO_OP_KEEP_DMA_OFFSET:
   case PCO_OP_LD_BOUNDED:
   case PCO_OP_LD_BUFFER:
   case PCO_OP_LD_BLOCK:
      break;
   default:
      return false;
   }
   pco_foreach_instr_dest (pdest, in) {
      if (pco_ref_is_pred(*pdest))
         *pred_live = true;
   }
   return true;
}

/* Guard a pure straight-line span of >= 2 PCO_OP_LD_BLOCK ops sharing the
 * exact same (base_sh, limit, block_limit) and either:
 *   - constant offsets off_i -> check (block_limit > max_off), OR
 *   - same dynamic base + constant c_i -> overflow-free check
 *     (block_limit > max_c && base < block_limit - max_c),
 * with a single CNDST(P0_TRUE) -> BR -> fast -> CNDEF -> BR -> slow -> CNDEND
 * diamond.
 *
 * Strictly preserves robustBufferAccess / robustBufferAccess2:
 *   - Constant case: off_i <= max_off < block_limit implies off_i < block_limit.
 *   - Dynamic case: block_limit > max_c && base < block_limit - max_c implies
 *     base + c_i <= base + max_c < block_limit <= UINT32_MAX (zero overflow).
 *   - Failing lanes run the exact original per-access vemit_ld_block() path.
 */

static bool vtry_emit_xnor_logical(struct vemit_ctx *vc, pco_instr *instr,
                                   pco_instr **skip_to, bool *fatal)
{
   *fatal = false;
   if (vc->elided_instr == instr || vc->elided_shift_sh_instr == instr ||
       instr->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) ||
       pco_ref_has_mods_set(instr->src[1]) ||
       pco_ref_has_mods_set(instr->src[3]) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       !pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1U)
      return false;

   enum pco_logiop op1 = pco_instr_get_logiop(instr);
   uint32_t not_const;
   if (op1 == PCO_LOGIOP_XNOR)
      not_const = 0U;
   else if (op1 == PCO_LOGIOP_XOR)
      not_const = UINT32_MAX;
   else
      return false;

   uint32_t cval = 0U;
   pco_ref xnor_src;
   if (vref_const_val(instr->src[3], &cval) && cval == not_const)
      xnor_src = instr->src[1];
   else if (vref_const_val(instr->src[1], &cval) && cval == not_const)
      xnor_src = instr->src[3];
   else
      return false;

   if (pco_ref_is_imm(xnor_src) &&
       pco_volcanic_sc_lookup(pco_ref_get_imm(xnor_src)) < 0)
      return false;

   const pco_instr *prev = pco_prev_instr(instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   pco_instr *next = pco_next_instr(instr);
   while (next && next->parent_block == instr->parent_block &&
          pco_op_info[next->op].type == PCO_OP_TYPE_PSEUDO)
      next = pco_next_instr(next);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(next->src[0]) || !pco_ref_is_null(next->src[2]) ||
       pco_ref_has_mods_set(next->src[1]) ||
       pco_ref_has_mods_set(next->src[3]) ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U) ||
       (pco_instr_has_end(next) && pco_instr_get_end(next)) ||
       (pco_instr_has_atom(next) && pco_instr_get_atom(next)) ||
       (pco_instr_has_olchk(next) && pco_instr_get_olchk(next)) ||
       !pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->dest[0]) != 1U)
      return false;

   enum pco_volcanic_cc cc =
      pco_instr_has_exec_cnd(instr)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(instr))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != cc)
      return false;

   uint16_t lut = vmap_logiop_lut16(pco_instr_get_logiop(next));
   if (!lut)
      return false;

   unsigned tmp_idx = pco_ref_get_reg_index(instr->dest[0]);
   unsigned dst2_idx = pco_ref_get_reg_index(next->dest[0]);
   bool match_s1 = pco_ref_is_reg(next->src[1]) &&
                   pco_ref_get_reg_class(next->src[1]) == PCO_REG_CLASS_TEMP &&
                   pco_ref_get_chans(next->src[1]) == 1U &&
                   pco_ref_get_reg_index(next->src[1]) == tmp_idx;
   bool match_s3 = pco_ref_is_reg(next->src[3]) &&
                   pco_ref_get_reg_class(next->src[3]) == PCO_REG_CLASS_TEMP &&
                   pco_ref_get_chans(next->src[3]) == 1U &&
                   pco_ref_get_reg_index(next->src[3]) == tmp_idx;
   if (match_s1 == match_s3)
      return false;

   if (dst2_idx != tmp_idx && !vreg_dead_after_instr_cc(next, (uint16_t)tmp_idx, cc))
      return false;

   pco_ref other_ref = match_s1 ? next->src[3] : next->src[1];
   if (pco_ref_is_imm(other_ref) &&
       pco_volcanic_sc_lookup(pco_ref_get_imm(other_ref)) < 0)
      return false;

   struct pco_volcanic_reg dst2, s0, s1;
   if (!vmap_ref(vc, next->dest[0], &dst2) ||
       !vmap_alu_ref_ex(vc, ncc, other_ref, false, &s0) ||
       !vmap_alu_ref_ex(vc, ncc, xnor_src, false, &s1)) {
      *fatal = true;
      return false;
   }

   /* Invert s1 in the 4-bit truth table: index = (s1 << 1) | s0. */
   lut = (uint16_t)(((lut & 0x3333U) << 2) | ((lut & 0xccccU) >> 2));
   if (!vemit_bit_lut2(vc, ncc, lut, dst2, s0, s1)) {
      *fatal = true;
      return false;
   }
   *skip_to = next;
   return true;
}

/* Fuse consecutive PCO_OP_LOGICAL + PCO_OP_LOGICAL into a single 3-input
 * BIT_LUT16 packet (matching silicon-proven PCO_OP_BFI encoding) when the
 * intermediate temp is dead after the second op and no extra staging or
 * 4-dw LUT-bit-0 encoding is required.
 */
static bool vtry_emit_logical_logical_bit(struct vemit_ctx *vc, pco_instr *instr,
                                          pco_instr **skip_to, bool *fatal)
{
   *fatal = false;
   if (vc->shader->stage == MESA_SHADER_COMPUTE ||
       vc->elided_instr == instr || vc->elided_shift_sh_instr == instr ||
       instr->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) ||
       pco_ref_has_mods_set(instr->src[1]) || pco_ref_has_mods_set(instr->src[3]) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       !pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1U)
      return false;

   const pco_instr *prev = pco_prev_instr(instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   pco_instr *next = pco_next_instr(instr);
   while (next && next->parent_block == instr->parent_block &&
          pco_op_info[next->op].type == PCO_OP_TYPE_PSEUDO)
      next = pco_next_instr(next);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(next->src[0]) || !pco_ref_is_null(next->src[2]) ||
       pco_ref_has_mods_set(next->src[1]) || pco_ref_has_mods_set(next->src[3]) ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U) ||
       (pco_instr_has_end(next) && pco_instr_get_end(next)) ||
       (pco_instr_has_atom(next) && pco_instr_get_atom(next)) ||
       (pco_instr_has_olchk(next) && pco_instr_get_olchk(next)) ||
       !pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->dest[0]) != 1U)
      return false;

   enum pco_volcanic_cc cc =
      pco_instr_has_exec_cnd(instr)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(instr))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != cc)
      return false;

   const enum pco_logiop op1 = pco_instr_get_logiop(instr);
   const enum pco_logiop op2 = pco_instr_get_logiop(next);
   const uint16_t lut1 = vmap_logiop_lut16(op1);
   const uint16_t lut2 = vmap_logiop_lut16(op2);
   if (!lut1 || !lut2)
      return false;

   const unsigned tmp_idx = pco_ref_get_reg_index(instr->dest[0]);
   const unsigned dst2_idx = pco_ref_get_reg_index(next->dest[0]);
   const bool match_s1 = pco_refs_are_equal(next->src[1], instr->dest[0], true);
   const bool match_s3 = pco_refs_are_equal(next->src[3], instr->dest[0], true);
   if (match_s1 == match_s3)
      return false;
   if (dst2_idx != tmp_idx && !vreg_dead_after_instr_cc(next, (uint16_t)tmp_idx, cc))
      return false;

   const pco_ref refs[3] = {
      instr->src[1],
      instr->src[3],
      match_s1 ? next->src[3] : next->src[1],
   };
   struct pco_volcanic_reg regs[3];
   bool inv[3] = { false, false, false };
   bool has_u5_const[3] = { false, false, false };

   for (unsigned k = 0U; k < 3U; ++k) {
      uint32_t imm = 0U;
      if (pco_ref_is_imm(refs[k])) {
         imm = pco_ref_get_imm(refs[k]);
         int sc = pco_volcanic_sc_lookup(imm);
         if (sc >= 0) {
            regs[k] = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
         } else if ((sc = pco_volcanic_sc_lookup(~imm)) >= 0) {
            regs[k] = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
            inv[k] = true;
         } else {
            return false;
         }
         has_u5_const[k] = (imm < 32U);
      } else if (vresolve_const_u32(vc, refs[k], &imm) &&
                 pco_volcanic_sc_lookup(imm) >= 0) {
         regs[k] = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)pco_volcanic_sc_lookup(imm));
         has_u5_const[k] = (imm < 32U);
      } else if (pco_ref_is_reg(refs[k]) && vmap_ref(vc, refs[k], &regs[k])) {
         if (regs[k].bank == PCO_VOLCANIC_BANK_SH)
            return false;
         if (regs[k].bank == PCO_VOLCANIC_BANK_SC &&
             regs[k].index < PCO_VOLCANIC_SC_COUNT &&
             pco_volcanic_sc_table[regs[k].index] < 32U)
            has_u5_const[k] = true;
      } else {
         return false;
      }
   }

   struct pco_volcanic_reg dst2;
   if (!vmap_ref(vc, next->dest[0], &dst2))
      return false;

   /* Build 3-input LUT16: index = (in2 << 2) | (in1 << 1) | in0, replicated
    * across in3=0/1 (identical to PCO_OP_BFI).
    */
   const uint8_t nib1 = (uint8_t)(lut1 & 0xfU);
   const uint8_t nib2 = (uint8_t)(lut2 & 0xfU);
   uint16_t base_lut = 0U;
   for (unsigned idx = 0U; idx < 8U; ++idx) {
      unsigned b0 = ((idx >> 0) & 1U) ^ (inv[0] ? 1U : 0U);
      unsigned b1 = ((idx >> 1) & 1U) ^ (inv[1] ? 1U : 0U);
      unsigned b2 = ((idx >> 2) & 1U) ^ (inv[2] ? 1U : 0U);
      unsigned t = (nib1 >> ((b1 << 1) | b0)) & 1U;
      unsigned o = (nib2 >> ((b2 << 1) | t)) & 1U;
      if (o)
         base_lut |= (uint16_t)((1U << idx) | (1U << (idx + 8U)));
   }
   if (base_lut & 1U)
      return false;

   /* Pick the shortest legal (src0, src1, src2) permutation (<= 3 dwords). */
   static const uint8_t perms[6][3] = {
      { 0, 1, 2 }, { 1, 0, 2 }, { 0, 2, 1 },
      { 2, 0, 1 }, { 1, 2, 0 }, { 2, 1, 0 },
   };
   struct pco_volcanic_bit best_b = { 0 };
   unsigned best_len = 4U;
   for (unsigned pi = 0U; pi < 6U; ++pi) {
      const struct pco_volcanic_reg s0 = regs[perms[pi][0]];
      const struct pco_volcanic_reg s1 = regs[perms[pi][1]];
      const struct pco_volcanic_reg s2 = regs[perms[pi][2]];
      uint32_t dummy;
      if (!vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), s0, &dummy) ||
          !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), s1, &dummy) ||
          !vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), s2, &dummy))
         continue;
      uint16_t plut = 0U;
      for (unsigned h = 0U; h < 8U; ++h) {
         unsigned orig_idx = (((h >> 0) & 1U) << perms[pi][0]) |
                             (((h >> 1) & 1U) << perms[pi][1]) |
                             (((h >> 2) & 1U) << perms[pi][2]);
         if ((base_lut >> orig_idx) & 1U)
            plut |= (uint16_t)((1U << h) | (1U << (h + 8U)));
      }
      struct pco_volcanic_bit cand = {
         .cc = ncc,
         .sf = PCO_VOLCANIC_SF_NONE,
         .mask_en = true,
         .mask_mode = 0,
         .tst_op0 = 2,
         .src_sel = 3,
         .lut = plut,
         .dst0 = dst2,
         .dst1 = pco_vreg_none(),
         .src0 = s0,
         .src1 = s1,
         .src2 = s2,
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      uint32_t pw[4];
      unsigned plen = pco_volcanic_encode_bit(&cand, pw);
      if (plen && plen < best_len) {
         best_len = plen;
         best_b = cand;
      }
   }
   if (best_len >= 4U)
      return false;

   if (!vemit_flush_all_int_promo(vc)) {
      *fatal = true;
      return false;
   }
   vc->cur_pco_instr = instr;
   if (!vemit_bit(vc, best_b)) {
      *fatal = true;
      return false;
   }
   vssbo_invalidate_instr_dests(vc, instr);
   vssbo_invalidate_instr_dests(vc, next);
   if (op2 == PCO_LOGIOP_AND &&
       dst2.bank == PCO_VOLCANIC_BANK_TEMP &&
       dst2.index < ARRAY_SIZE(vc->temp_u5) &&
       (ncc == PCO_VOLCANIC_CC_ALWAYS || ncc == PCO_VOLCANIC_CC_EXEC_MASK) &&
       (has_u5_const[2] || (op1 == PCO_LOGIOP_AND && (has_u5_const[0] || has_u5_const[1]))))
      vc->temp_u5[dst2.index] = true;
   *skip_to = next;
   return true;
}

static bool vtry_emit_shr_and_bit(struct vemit_ctx *vc, pco_instr *instr,
                                  pco_instr **skip_to, bool *fatal)
{
   *fatal = false;
   if (vc->elided_instr == instr || vc->elided_shift_sh_instr == instr ||
       instr->op != PCO_OP_SHIFT || pco_instr_get_shiftop(instr) != PCO_SHIFTOP_SHR ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       pco_ref_has_mods_set(instr->src[0]) || pco_ref_has_mods_set(instr->src[1]) ||
       !pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1U)
      return false;
   const pco_instr *prev = pco_prev_instr(instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;
   pco_instr *next = pco_next_instr(instr);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_LOGICAL || pco_instr_get_logiop(next) != PCO_LOGIOP_AND ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U) ||
       (pco_instr_has_end(next) && pco_instr_get_end(next)) ||
       (pco_instr_has_atom(next) && pco_instr_get_atom(next)) ||
       pco_instr_get_exec_cnd(next) != pco_instr_get_exec_cnd(instr) ||
       !pco_ref_is_null(next->src[0]) || !pco_ref_is_null(next->src[2]) ||
       pco_ref_has_mods_set(next->src[1]) || pco_ref_has_mods_set(next->src[3]) ||
       !pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->dest[0]) != 1U)
      return false;
   enum pco_volcanic_cc cc = vmap_exec_cnd(pco_instr_get_exec_cnd(instr));
   /* Only fuse when shift dest is dead after next (equal to next dest, or
    * provably overwritten before any read without crossing control-flow
    * narrowing or multi-channel reads).
    */
   if (!pco_refs_are_equal(instr->dest[0], next->dest[0], true)) {
      if (pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP)
         return false;
      unsigned t_idx = pco_ref_get_reg_index(instr->dest[0]);
      if (!vreg_dead_after_instr_cc(next, (uint16_t)t_idx, cc))
         return false;
   }
   pco_ref mask_ref;
   if (pco_refs_are_equal(next->src[1], instr->dest[0], true) &&
       !pco_refs_are_equal(next->src[3], instr->dest[0], true))
      mask_ref = next->src[3];
   else if (pco_refs_are_equal(next->src[3], instr->dest[0], true) &&
            !pco_refs_are_equal(next->src[1], instr->dest[0], true))
      mask_ref = next->src[1];
   else
      return false;

   uint32_t sh_imm = 0U, mask_imm = 0U;
   if (!vresolve_const_u32(vc, instr->src[1], &sh_imm) || sh_imm == 0U || sh_imm >= 32U ||
       !vresolve_const_u32(vc, mask_ref, &mask_imm))
      return false;
   /* Check (val >> sh) & mask == (val & (mask << sh)) >> sh:
    * require no masked-in high bits lost, always true for unsigned LSR.
    */
   /* Redundant mask after unsigned SHR: (val >> sh) & mask == val >> sh when
    * mask covers all surviving low (32 - sh) bits (e.g. (val >> 16) & 0xffff,
    * (val >> 24) & 0xff). Prefer a 2-3 dw plain BIT_LUT16 LSR (no src2 mask)
    * when possible, or a single 4-dw ISA_INT U16 .h1 / U8 .b3 extract for
    * non-BIT banks / high registers.
    */
   const uint32_t top_mask = UINT32_MAX >> sh_imm;
   if ((mask_imm & top_mask) == top_mask) {
      struct pco_volcanic_reg dst, val;
      if (pco_ref_is_reg(instr->src[0]) &&
          vmap_ref(vc, next->dest[0], &dst) &&
          vmap_ref(vc, instr->src[0], &val)) {
         int sc_sh = pco_volcanic_sc_lookup(sh_imm);
         if (sc_sh >= 0 &&
             ((val.bank == PCO_VOLCANIC_BANK_TEMP && val.index < 64U) ||
              val.bank == PCO_VOLCANIC_BANK_SC)) {
            if (!vemit_flush_all_int_promo(vc)) {
               *fatal = true;
               return false;
            }
            vc->cur_pco_instr = instr;
            if (!vemit_bit(vc, (struct pco_volcanic_bit){
               .cc = cc,
               .sf = PCO_VOLCANIC_SF_NONE,
               .sft1_mode = 0,
               .mask_mode = 4,
               .mask_en = true,
               .tst_op0 = 0,
               .src_sel = 3,
               .sft2_mode = 0,
               .lut = 0x0000aaaaU,
               .sh_c = 2, /* LSR */
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_sh),
               .src1 = val,
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            })) {
               *fatal = true;
               return false;
            }
            vssbo_invalidate_instr_dests(vc, instr);
            vssbo_invalidate_instr_dests(vc, next);
            if (sh_imm >= 27U && dst.bank == PCO_VOLCANIC_BANK_TEMP &&
                dst.index < ARRAY_SIZE(vc->temp_u5) &&
                (cc == PCO_VOLCANIC_CC_ALWAYS || cc == PCO_VOLCANIC_CC_EXEC_MASK))
               vc->temp_u5[dst.index] = true;
            *skip_to = next;
            return true;
         }
         if ((sh_imm == 16U || sh_imm == 24U) &&
             (val.bank == PCO_VOLCANIC_BANK_TEMP ||
              val.bank == PCO_VOLCANIC_BANK_INTERNAL ||
              val.bank == PCO_VOLCANIC_BANK_VI ||
              val.bank == PCO_VOLCANIC_BANK_SLOT)) {
            if (!vemit_flush_all_int_promo(vc)) {
               *fatal = true;
               return false;
            }
            vc->cur_pco_instr = instr;
            const struct pco_volcanic_reg zero =
               pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            struct pco_volcanic_int mov = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = val,
               .src1 = zero,
               .src2 = zero,
               .src3 = zero,
               .src0_fmt = sh_imm == 16U ? PCO_VOLCANIC_INT_FMT_U16
                                         : PCO_VOLCANIC_INT_FMT_U8,
               .src0_elem = sh_imm == 16U ? 1U : 3U,
            };
            if (!vemit_int(vc, mov)) {
               *fatal = true;
               return false;
            }
            vssbo_invalidate_instr_dests(vc, instr);
            vssbo_invalidate_instr_dests(vc, next);
            *skip_to = next;
            return true;
         }
      }
   }
   uint32_t pre_mask = mask_imm << sh_imm;
   uint32_t inv_pre_mask = ~pre_mask;
   struct pco_volcanic_reg mask_reg = pco_vreg_none();
   uint16_t lut = 0x8888U;
   int sc_m = pco_volcanic_sc_lookup(pre_mask);
   int sc_i = pco_volcanic_sc_lookup(inv_pre_mask);
   if (sc_m >= 0) {
      mask_reg = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_m);
      lut = 0x8888U;
   } else if (sc_i >= 0) {
      mask_reg = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_i);
      lut = 0x2222U;
   } else {
      for (unsigned i = 0; i < ARRAY_SIZE(vc->int_sh); ++i) {
         if (!vc->int_sh[i].valid)
            continue;
         uint32_t iv = 0U;
         const pco_common_data *cm = &vc->shader->data.common; uint16_t si = vc->int_sh[i].sh_idx; if ((vc->int_sh[i].cc == PCO_VOLCANIC_CC_ALWAYS || vc->int_sh[i].cc == cc) && (vc->int_sh[i].is_imm ? ((iv = vc->int_sh[i].imm), true) : (cm->const_pool_count && si >= cm->const_pool_sh_start && si < cm->const_pool_sh_start + cm->const_pool_count && ((iv = cm->const_pool[si - cm->const_pool_sh_start]), true)))) {
            if (iv == pre_mask) {
               mask_reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)i);
               lut = 0x8888U;
               break;
            }
            if (iv == inv_pre_mask) {
               mask_reg = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, (uint16_t)i);
               lut = 0x2222U;
               break;
            }
         }
      }
   }
   if (mask_reg.bank == PCO_VOLCANIC_BANK_NONE) {
      const pco_common_data *cm = &vc->shader->data.common;
      for (unsigned k = 0; k < cm->const_pool_count; ++k) {
         if (cm->const_pool[k] == pre_mask || cm->const_pool[k] == inv_pre_mask) {
            struct pco_volcanic_reg sh_r = pco_vreg(PCO_VOLCANIC_BANK_SH, (uint16_t)(cm->const_pool_sh_start + k));
            int sc_sh_t = pco_volcanic_sc_lookup(sh_imm);
            if (sc_sh_t < 0)
               return false;
            struct pco_volcanic_reg val_t;
            if (!pco_ref_is_reg(instr->src[0]) || !vmap_ref(vc, instr->src[0], &val_t))
               return false;
            if (val_t.bank != PCO_VOLCANIC_BANK_TEMP && val_t.bank != PCO_VOLCANIC_BANK_SC)
               return false;
            if (!vemit_flush_all_int_promo(vc) || !vemit_stage_sh_to_int(vc, cc, sh_r, val_t, pco_vreg_none(), &mask_reg))
               return false;
            lut = (cm->const_pool[k] == pre_mask) ? 0x8888U : 0x2222U;
            break;
         }
      }
   }
   if (mask_reg.bank == PCO_VOLCANIC_BANK_NONE) {
      /* Fuse byte-aligned extracts ((val >> 8|16) & 0xff) into a single
       * ISA_INT U8 lane extract, replacing two serial BIT_LUT16 ops (4-6 dw)
       * with one 4-dw INT op.
       */
      if ((sh_imm == 8U || sh_imm == 16U) && mask_imm == 0xffU) {
         struct pco_volcanic_reg dst, val;
         if (pco_ref_is_reg(instr->src[0]) &&
             vmap_ref(vc, next->dest[0], &dst) &&
             vmap_ref(vc, instr->src[0], &val) &&
             (val.bank == PCO_VOLCANIC_BANK_TEMP ||
              val.bank == PCO_VOLCANIC_BANK_INTERNAL ||
              val.bank == PCO_VOLCANIC_BANK_VI ||
              val.bank == PCO_VOLCANIC_BANK_SLOT)) {
            if (!vemit_flush_all_int_promo(vc)) {
               *fatal = true;
               return false;
            }
            vc->cur_pco_instr = instr;
            const struct pco_volcanic_reg zero =
               pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
            struct pco_volcanic_int mov = {
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = cc,
               .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = dst,
               .dst1 = pco_vreg_none(),
               .src0 = val,
               .src1 = zero,
               .src2 = zero,
               .src3 = zero,
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U8,
               .src0_elem = (uint8_t)(sh_imm / 8U),
            };
            if (!vemit_int(vc, mov)) {
               *fatal = true;
               return false;
            }
            vssbo_invalidate_instr_dests(vc, instr);
            vssbo_invalidate_instr_dests(vc, next);
            *skip_to = next;
            return true;
         }
      }
      return false;
   }
   if (!vc->cur_pco_instr)
      vc->cur_pco_instr = instr;
   int sc_sh = pco_volcanic_sc_lookup(sh_imm);
   if (sc_sh < 0)
      return false;

   
   struct pco_volcanic_reg dst, val;
   if (!pco_ref_is_reg(instr->src[0]) ||
       !vmap_ref(vc, next->dest[0], &dst) || !vmap_ref(vc, instr->src[0], &val))
      return false;
   if (val.bank != PCO_VOLCANIC_BANK_TEMP && val.bank != PCO_VOLCANIC_BANK_SC)
      return false;
   if (!vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), mask_reg, &(uint32_t){ 0 })) return false;
   if (!vemit_flush_all_int_promo(vc)) { *fatal = true; return false; }
   vc->cur_pco_instr = instr;
   if (!vemit_bit(vc, (struct pco_volcanic_bit){
      .cc = cc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .sft1_mode = 0,
      .mask_mode = 4,
      .mask_en = true,
      .tst_op0 = 4, /* LUT in1 = src2 */
      .src_sel = 3,
      .sft2_mode = 0,
      .lut = lut,
      .sh_c = 2, /* LSR */
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_sh),
      .src1 = val,
      .src2 = mask_reg,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   })) {
      *fatal = true;
      return false;
   }
   vssbo_invalidate_instr_dests(vc, instr);
   vssbo_invalidate_instr_dests(vc, next);
   *skip_to = next;
   return true;
}

/* Fuse PCO_OP_SHIFT(LSL) + PCO_OP_LOGICAL(OR/AND/XOR) into one BIT_LUT16
 * packet using pre-LUT LSL (src_sel=2, tst_op0=2, sft2_mode=8):
 *   dst = other op (val << amt)
 * Matches the silicon-proven PCO_OP_ALIGN_DOWN encoding without extra temps.
 */
static bool vtry_emit_shl_logiop_bit(struct vemit_ctx *vc, pco_instr *instr,
                                     pco_instr **skip_to, bool *fatal)
{
   *fatal = false;
   if (vc->elided_instr == instr || vc->elided_shift_sh_instr == instr ||
       instr->op != PCO_OP_SHIFT || pco_instr_get_shiftop(instr) != PCO_SHIFTOP_LSL ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       pco_ref_has_mods_set(instr->src[0]) || pco_ref_has_mods_set(instr->src[1]) ||
       !pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1U)
      return false;

   const pco_instr *prev = pco_prev_instr(instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   pco_instr *next = pco_next_instr(instr);
   while (next && next->parent_block == instr->parent_block &&
          pco_op_info[next->op].type == PCO_OP_TYPE_PSEUDO)
      next = pco_next_instr(next);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(next->src[0]) || !pco_ref_is_null(next->src[2]) ||
       pco_ref_has_mods_set(next->src[1]) || pco_ref_has_mods_set(next->src[3]) ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U) ||
       (pco_instr_has_end(next) && pco_instr_get_end(next)) ||
       (pco_instr_has_atom(next) && pco_instr_get_atom(next)) ||
       (pco_instr_has_olchk(next) && pco_instr_get_olchk(next)) ||
       !pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->dest[0]) != 1U)
      return false;

   enum pco_logiop lop = pco_instr_get_logiop(next);
   if (lop != PCO_LOGIOP_OR && lop != PCO_LOGIOP_AND && lop != PCO_LOGIOP_XOR)
      return false;

   enum pco_volcanic_cc cc =
      pco_instr_has_exec_cnd(instr)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(instr))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != cc)
      return false;

   unsigned tmp_idx = pco_ref_get_reg_index(instr->dest[0]);
   unsigned dst2_idx = pco_ref_get_reg_index(next->dest[0]);
   bool match_s1 = pco_refs_are_equal(next->src[1], instr->dest[0], true);
   bool match_s3 = pco_refs_are_equal(next->src[3], instr->dest[0], true);
   if (match_s1 == match_s3)
      return false;
   if (dst2_idx != tmp_idx && !vreg_dead_after_instr_cc(next, (uint16_t)tmp_idx, cc))
      return false;

   pco_ref other_ref = match_s1 ? next->src[3] : next->src[1];
   pco_ref val_ref = instr->src[0];
   pco_ref amt_ref = instr->src[1];

   /* Resolve amt without emitting LIMM or scratch temps. */
   struct pco_volcanic_reg amt;
   uint32_t amt_imm = 0U;
   if (vresolve_const_u32(vc, amt_ref, &amt_imm)) {
      if (amt_imm >= 32U)
         return false;
      int sc_amt = pco_volcanic_sc_lookup(amt_imm);
      if (sc_amt < 0)
         return false;
      amt = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_amt);
   } else {
      if (!pco_ref_is_reg(amt_ref) || !vmap_ref(vc, amt_ref, &amt))
         return false;
      if (amt.bank != PCO_VOLCANIC_BANK_TEMP &&
          amt.bank != PCO_VOLCANIC_BANK_VI &&
          amt.bank != PCO_VOLCANIC_BANK_SLOT &&
          amt.bank != PCO_VOLCANIC_BANK_SC)
         return false;
   }
   if (!vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), amt, &(uint32_t){ 0 }))
      return false;

   /* Resolve other (src0) and val (src1) without LIMM or scratch temps. */
   struct pco_volcanic_reg other, val, dst2;
   uint32_t imm = 0U;
   if (pco_ref_is_imm(other_ref)) {
      int sc_o = pco_volcanic_sc_lookup(pco_ref_get_imm(other_ref));
      if (sc_o < 0)
         return false;
      other = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_o);
   } else if (vresolve_const_u32(vc, other_ref, &imm) &&
              pco_volcanic_sc_lookup(imm) >= 0) {
      other = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)pco_volcanic_sc_lookup(imm));
   } else if (!pco_ref_is_reg(other_ref) || !vmap_ref(vc, other_ref, &other)) {
      return false;
   }

   if (pco_ref_is_imm(val_ref)) {
      int sc_v = pco_volcanic_sc_lookup(pco_ref_get_imm(val_ref));
      if (sc_v < 0)
         return false;
      val = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_v);
   } else if (vresolve_const_u32(vc, val_ref, &imm) &&
              pco_volcanic_sc_lookup(imm) >= 0) {
      val = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)pco_volcanic_sc_lookup(imm));
   } else if (!pco_ref_is_reg(val_ref) || !vmap_ref(vc, val_ref, &val)) {
      return false;
   }

   if (!vmap_ref(vc, next->dest[0], &dst2) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), other, &(uint32_t){ 0 }) ||
       !vslot_encode(int_src01_ranges, ARRAY_SIZE(int_src01_ranges), val, &(uint32_t){ 0 }))
      return false;
   /* Avoid staging two SH operands or SH into pre-LUT shifted src1. */
   if (val.bank == PCO_VOLCANIC_BANK_SH)
      return false;

   if (!vemit_flush_all_int_promo(vc)) {
      *fatal = true;
      return false;
   }
   vc->cur_pco_instr = instr;
   if (!vemit_bit(vc, (struct pco_volcanic_bit){
      .cc = ncc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .mask_en = true,
      .mask_mode = 0,
      .tst_op0 = 2,
      .src_sel = 2, /* Pre-LUT LSL */
      .sft2_mode = 8, /* amt = src2 */
      .sh_c = 0,
      .lut = vmap_logiop_lut16(lop),
      .dst0 = dst2,
      .dst1 = pco_vreg_none(),
      .src0 = other,
      .src1 = val,
      .src2 = amt,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   })) {
      *fatal = true;
      return false;
   }
   vssbo_invalidate_instr_dests(vc, instr);
   vssbo_invalidate_instr_dests(vc, next);
   *skip_to = next;
   return true;
}

/* Fuse PCO_OP_LOGICAL(AND/OR/XOR) + PCO_OP_SHIFT(LSL/SHR/ASR) into one
 * BIT_LUT16 packet using post-LUT shift (mask_mode=4, tst_op0=4, src_sel=3,
 * sh_c={1:LSL, 2:LSR, 3:ASR}):
 *   dst = (val op other) <<|>> sc_sh
 */
static bool vtry_emit_logiop_shift_bit(struct vemit_ctx *vc, pco_instr *instr,
                                       pco_instr **skip_to, bool *fatal)
{
   *fatal = false;
   if (vc->elided_instr == instr || vc->elided_shift_sh_instr == instr ||
       instr->op != PCO_OP_LOGICAL ||
       !pco_ref_is_null(instr->src[0]) || !pco_ref_is_null(instr->src[2]) ||
       pco_ref_has_mods_set(instr->src[1]) || pco_ref_has_mods_set(instr->src[3]) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1U) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       !pco_ref_is_reg(instr->dest[0]) ||
       pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(instr->dest[0]) != 1U)
      return false;

   enum pco_logiop lop = pco_instr_get_logiop(instr);
   if (lop != PCO_LOGIOP_AND && lop != PCO_LOGIOP_OR && lop != PCO_LOGIOP_XOR)
      return false;

   const pco_instr *prev = pco_prev_instr(instr);
   if (prev && prev->parent_block == instr->parent_block &&
       prev->op == PCO_OP_BR_SKIP_NEXT)
      return false;

   pco_instr *next = pco_next_instr(instr);
   while (next && next->parent_block == instr->parent_block &&
          pco_op_info[next->op].type == PCO_OP_TYPE_PSEUDO)
      next = pco_next_instr(next);
   if (!next || next->parent_block != instr->parent_block ||
       next->op != PCO_OP_SHIFT ||
       (pco_instr_has_rpt(next) && pco_instr_get_rpt(next) != 1U) ||
       (pco_instr_has_end(next) && pco_instr_get_end(next)) ||
       (pco_instr_has_atom(next) && pco_instr_get_atom(next)) ||
       (pco_instr_has_olchk(next) && pco_instr_get_olchk(next)) ||
       pco_ref_has_mods_set(next->src[0]) || pco_ref_has_mods_set(next->src[1]) ||
       !pco_ref_is_reg(next->dest[0]) ||
       pco_ref_get_reg_class(next->dest[0]) != PCO_REG_CLASS_TEMP ||
       pco_ref_get_chans(next->dest[0]) != 1U)
      return false;

   uint8_t post_sh_c = 0U;
   switch (pco_instr_get_shiftop(next)) {
   case PCO_SHIFTOP_LSL: post_sh_c = 1U; break;
   case PCO_SHIFTOP_SHR: post_sh_c = 2U; break;
   case PCO_SHIFTOP_ASR_TWB:
   case PCO_SHIFTOP_ASR_PWB:
   case PCO_SHIFTOP_ASR_MTB:
   case PCO_SHIFTOP_ASR_FTB: post_sh_c = 3U; break;
   default:
      return false;
   }

   enum pco_volcanic_cc cc =
      pco_instr_has_exec_cnd(instr)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(instr))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   enum pco_volcanic_cc ncc =
      pco_instr_has_exec_cnd(next)
         ? vmap_exec_cnd(pco_instr_get_exec_cnd(next))
         : PCO_VOLCANIC_CC_EXEC_MASK;
   if (ncc != cc)
      return false;

   if (!pco_refs_are_equal(next->src[0], instr->dest[0], true))
      return false;
   unsigned tmp_idx = pco_ref_get_reg_index(instr->dest[0]);
   unsigned dst2_idx = pco_ref_get_reg_index(next->dest[0]);
   if (dst2_idx != tmp_idx && !vreg_dead_after_instr_cc(next, (uint16_t)tmp_idx, cc))
      return false;

   uint32_t sh_imm = 0U;
   if (!vresolve_const_u32(vc, next->src[1], &sh_imm) || sh_imm == 0U || sh_imm >= 32U)
      return false;
   int sc_sh = pco_volcanic_sc_lookup(sh_imm);
   if (sc_sh < 0)
      return false;

   /* Resolve the two logical inputs into (val -> src1, other -> src2). */
   pco_ref r0 = instr->src[1], r1 = instr->src[3];
   uint16_t lut = vmap_logiop_lut16(lop);
   struct pco_volcanic_reg v0, v1, dst2;
   bool v0_ok = false, v1_ok = false;
   uint32_t imm = 0U;
   bool invert_s2 = false;

   if (pco_ref_is_imm(r0)) {
      imm = pco_ref_get_imm(r0);
      int sc = pco_volcanic_sc_lookup(imm);
      if (sc >= 0) {
         v0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
         v0_ok = true;
      } else if (lop == PCO_LOGIOP_AND && (sc = pco_volcanic_sc_lookup(~imm)) >= 0) {
         v0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
         v0_ok = true;
         invert_s2 = true;
      }
   } else if (vresolve_const_u32(vc, r0, &imm) && pco_volcanic_sc_lookup(imm) >= 0) {
      v0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)pco_volcanic_sc_lookup(imm));
      v0_ok = true;
   } else if (pco_ref_is_reg(r0) && vmap_ref(vc, r0, &v0)) {
      v0_ok = true;
   }

   bool invert_r1 = false;
   if (pco_ref_is_imm(r1)) {
      imm = pco_ref_get_imm(r1);
      int sc = pco_volcanic_sc_lookup(imm);
      if (sc >= 0) {
         v1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
         v1_ok = true;
      } else if (lop == PCO_LOGIOP_AND && !invert_s2 &&
                 (sc = pco_volcanic_sc_lookup(~imm)) >= 0) {
         v1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc);
         v1_ok = true;
         invert_r1 = true;
      }
   } else if (vresolve_const_u32(vc, r1, &imm) && pco_volcanic_sc_lookup(imm) >= 0) {
      v1 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)pco_volcanic_sc_lookup(imm));
      v1_ok = true;
   } else if (pco_ref_is_reg(r1) && vmap_ref(vc, r1, &v1)) {
      v1_ok = true;
   }

   if (!v0_ok || !v1_ok || !vmap_ref(vc, next->dest[0], &dst2))
      return false;

   struct pco_volcanic_reg val, other;
   if (invert_s2) {
      val = v1; other = v0; lut = 0x2222U;
   } else if (invert_r1) {
      val = v0; other = v1; lut = 0x2222U;
   } else if ((v0.bank == PCO_VOLCANIC_BANK_TEMP || v0.bank == PCO_VOLCANIC_BANK_SC) &&
              vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), v1, &(uint32_t){ 0 })) {
      val = v0; other = v1;
   } else if ((v1.bank == PCO_VOLCANIC_BANK_TEMP || v1.bank == PCO_VOLCANIC_BANK_SC) &&
              vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), v0, &(uint32_t){ 0 })) {
      val = v1; other = v0;
   } else {
      return false;
   }

   if ((val.bank != PCO_VOLCANIC_BANK_TEMP && val.bank != PCO_VOLCANIC_BANK_SC) ||
       !vslot_encode(bit_src2_ranges, ARRAY_SIZE(bit_src2_ranges), other, &(uint32_t){ 0 }))
      return false;

   if (!vemit_flush_all_int_promo(vc)) {
      *fatal = true;
      return false;
   }
   vc->cur_pco_instr = instr;
   if (!vemit_bit(vc, (struct pco_volcanic_bit){
      .cc = ncc,
      .sf = PCO_VOLCANIC_SF_NONE,
      .sft1_mode = 0,
      .mask_mode = 4,
      .mask_en = true,
      .tst_op0 = 4, /* LUT in1 = src2 */
      .src_sel = 3,
      .sft2_mode = 0,
      .lut = lut,
      .sh_c = post_sh_c,
      .dst0 = dst2,
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, (uint16_t)sc_sh),
      .src1 = val,
      .src2 = other,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   })) {
      *fatal = true;
      return false;
   }
   vssbo_invalidate_instr_dests(vc, instr);
   vssbo_invalidate_instr_dests(vc, next);
   if (post_sh_c == 2U && sh_imm >= 27U &&
       dst2.bank == PCO_VOLCANIC_BANK_TEMP &&
       dst2.index < ARRAY_SIZE(vc->temp_u5) &&
       (ncc == PCO_VOLCANIC_CC_ALWAYS || ncc == PCO_VOLCANIC_CC_EXEC_MASK))
      vc->temp_u5[dst2.index] = true;
   *skip_to = next;
   return true;
}

static bool vbrlt_is_tracked_instr(const struct vemit_ctx *vc,
                                   const pco_instr *instr)
{
   for (unsigned d = 0U; d < vc->brlt_depth; ++d) {
      const struct vbrlt_loop *st = &vc->brlt_stack[d];
      if (instr == st->prologue_br_instr ||
          instr == st->idx_copy_instr ||
          instr == st->idx_inc_instr ||
          instr == st->br_back_instr)
         return true;
   }
   return false;
}

static bool vtry_emit_ld_block_guarded_span(struct vemit_ctx *vc,
                                            pco_block *block,
                                            pco_instr *first,
                                            pco_instr **skip_to,
                                            bool *fatal)
{
   *fatal = false;
   if (vc->ld_block_unguarded || !vld_block_is_eligible(first))
      return false;
   if (vc->brlt_depth) {
      for (unsigned d = 0U; d < vc->brlt_depth; ++d) {
         const struct vbrlt_loop *st = &vc->brlt_stack[d];
         if (block == st->guard_cond_block || block == st->guard_then_block)
            return false;
      }
      if (vbrlt_is_tracked_instr(vc, first))
         return false;
   }

   enum { MAX_LD_BLOCK_BASES = 8 };
   bool has_base = false;
   pco_ref bases[MAX_LD_BLOCK_BASES];
   bool base_clobbered[MAX_LD_BLOCK_BASES] = { false };
   unsigned num_bases = 0U;
   pco_ref first_base = pco_ref_null();
   uint32_t max_off = 0U;
   if (!vresolve_block_offset(block, first, first, first->src[3], false,
                              &has_base, &first_base, &max_off, NULL))
      return false;
   if (first->op == PCO_OP_LD_BOUNDED && (max_off & 3U) != 0U)
      return false;
   if (has_base) {
      bases[0] = first_base;
      base_clobbered[0] = vreg_overlaps_ref(first, first_base, 1U);
      num_bases = 1U;
   }

   pco_instr *last_ld = first;
   unsigned ld_count = 1U;
   unsigned last_ld_count = 1U;
   unsigned block_count = (first->op == PCO_OP_LD_BLOCK) ? 1U : 0U;
   unsigned span_len = 1U;
   unsigned last_ld_span_len = 1U;
   uint32_t last_ld_max_off = max_off;
   pco_ref first_limit = (first->op == PCO_OP_LD_BLOCK) ? first->src[4] : first->src[5];
   pco_ref first_blim = (first->op == PCO_OP_LD_BLOCK) ? first->src[5] : pco_ref_null();
   pco_ref span_sh_sz = pco_ref_null();
   bool have_sh_sz = false;
   bool span_has_block = (first->op == PCO_OP_LD_BLOCK);
   if (span_has_block) {
      pco_ref sh_l = pco_ref_null(), sh_b = pco_ref_null();
      if (vresolve_and_mask_sh(block, first, first_limit, ~3U, &sh_l) &&
          vresolve_and_mask_sh(block, first, first_blim, ~15U, &sh_b) &&
          vreg_scalar_equal(sh_l, sh_b)) {
         span_sh_sz = sh_b;
         have_sh_sz = true;
      }
   } else {
      pco_ref sh_l = pco_ref_null();
      if (vresolve_and_mask_sh(block, first, first_limit, ~3U, &sh_l)) {
         span_sh_sz = sh_l;
         have_sh_sz = true;
      }
   }
   pco_ref check_reg = span_has_block ? first_blim : first_limit;
   bool pred_live = false;
   const bool clobber_first_key =
      vreg_overlaps_ref(first, first_limit, 1U) ||
      (span_has_block && vreg_overlaps_ref(first, first_blim, 1U));
   if (clobber_first_key)
      return false;

   for (pco_instr *cur = pco_next_instr(first);
        cur && cur->parent_block == block && span_len < 256U;
        cur = pco_next_instr(cur), span_len++) {
      if (vbrlt_is_tracked_instr(vc, cur) ||
          !vld_block_span_op_safe(cur, &pred_live))
         break;
      if (cur->op == PCO_OP_LD_BLOCK || cur->op == PCO_OP_LD_BOUNDED) {
         bool cur_has_base = false;
         pco_ref cur_base = pco_ref_null();
         uint32_t off_i = 0U;
         const pco_instr *cur_def = NULL;
         if (!vld_block_is_eligible(cur) ||
             !vreg_scalar_equal(first->src[2], cur->src[2]))
            break;
         bool cur_matched_key = false;
         bool promoted_block = false;
         if (cur->op == PCO_OP_LD_BLOCK) {
            if (span_has_block) {
               cur_matched_key = vreg_scalar_equal(first_limit, cur->src[4]) &&
                                 vreg_scalar_equal(first_blim, cur->src[5]);
            } else if (have_sh_sz && vreg_scalar_equal(first_limit, cur->src[4])) {
               pco_ref sh_b = pco_ref_null();
               if (vresolve_and_mask_sh(block, first, cur->src[5], ~15U, &sh_b) &&
                   vreg_scalar_equal(sh_b, span_sh_sz) &&
                   !vreg_overlaps_ref(first, cur->src[5], 1U)) {
                  cur_matched_key = true;
                  promoted_block = true;
               }
            }
         } else if (have_sh_sz) {
            /* PCO_OP_LD_BOUNDED sharing immutable sh_sz with ld.block ops:
             * (sh_sz & ~16) <= (sh_sz & ~3), so the block guard strictly
             * implies a 4-byte-aligned 1-dword bounded load is in bounds.
             */
            cur_matched_key = vreg_scalar_equal(first_limit, cur->src[5]);
         }
         if (!cur_matched_key ||
             !vresolve_block_offset(block, first, cur, cur->src[3], true,
                                    &cur_has_base, &cur_base, &off_i,
                                    &cur_def))
            break;
         if (cur->op == PCO_OP_LD_BOUNDED && (off_i & 3U) != 0U)
            break;
         if (cur_has_base != has_base)
            break;
         if (has_base) {
            unsigned bidx = num_bases;
            for (unsigned k = 0U; k < num_bases; ++k) {
               if (vreg_scalar_equal(bases[k], cur_base)) {
                  bidx = k;
                  break;
               }
            }
            if (bidx < num_bases) {
               if (base_clobbered[bidx]) {
                  /* If this base was only overwritten by cur_def itself
                   * (in-place `iadd32 base, base, imm`), verify nothing in
                   * [first .. cur_def) touched it.
                   */
                  bool ok_in_place = cur_def && cur_def != first &&
                                     vreg_overlaps_ref(cur_def, cur_base, 1U);
                  if (ok_in_place) {
                     bool saw_def = false;
                     for (pco_instr *m = first; m && m != cur;
                          m = pco_next_instr(m)) {
                        if (m == cur_def) {
                           saw_def = true;
                           break;
                        }
                        if (vreg_overlaps_ref(m, cur_base, 1U)) {
                           ok_in_place = false;
                           break;
                        }
                     }
                     if (!saw_def)
                        ok_in_place = false;
                  }
                  if (!ok_in_place)
                     break;
               }
            } else {
               /* Distinct dynamic base: prove it is live and unmodified from
                * entry to `first` through `stop` (cur_def if inside the span,
                * else cur), so reading it in the pre-span guard is exact.
                */
               if (num_bases >= MAX_LD_BLOCK_BASES)
                  break;
               if (pco_ref_get_reg_class(cur_base) == PCO_REG_CLASS_TEMP) {
                  bool base_intact = true;
                  for (pco_instr *m = first; m && m != cur;
                       m = pco_next_instr(m)) {
                     if (m == cur_def)
                        break;
                     if (vreg_overlaps_ref(m, cur_base, 1U)) {
                        base_intact = false;
                        break;
                     }
                  }
                  if (!base_intact)
                     break;
               }
               bases[bidx] = cur_base;
               base_clobbered[bidx] = false;
               num_bases++;
               /* If cur_def is in-place inside [first .. cur), mark clobbered
                * after accepting cur.
                */
               if (cur_def && pco_ref_get_reg_class(cur_base) == PCO_REG_CLASS_TEMP &&
                   vreg_overlaps_ref(cur_def, cur_base, 1U)) {
                  for (pco_instr *m = first; m && m != cur;
                       m = pco_next_instr(m)) {
                     if (m == cur_def) {
                        base_clobbered[bidx] = true;
                        break;
                     }
                  }
               }
            }
         }
         /* cur itself may overwrite limit/block_limit/base as its output:
          * both the fast DMA.LD and the slow vemit_ld_block read all inputs
          * before writing dst. Accept cur as last_ld and stop the span.
          */
         if (promoted_block) {
            /* Verify nothing in [first .. cur) clobbered cur->src[5]. */
            bool blim_intact = true;
            for (pco_instr *m = first; m && m != cur; m = pco_next_instr(m)) {
               if (vreg_overlaps_ref(m, cur->src[5], 1U)) {
                  blim_intact = false;
                  break;
               }
            }
            if (!blim_intact)
               break;
            span_has_block = true;
            first_blim = cur->src[5];
            check_reg = first_blim;
         }
         const bool clobbers_key =
            vreg_overlaps_ref(cur, first->src[2], 2U) ||
            vreg_overlaps_ref(cur, first_limit, 1U) ||
            (span_has_block && vreg_overlaps_ref(cur, first_blim, 1U));
         if (off_i > max_off)
            max_off = off_i;
         ld_count++;
         if (cur->op == PCO_OP_LD_BLOCK)
            block_count++;
         if (cur->op == PCO_OP_LD_BLOCK || (have_sh_sz && span_has_block)) {
            last_ld = cur;
            last_ld_span_len = span_len + 1U;
            last_ld_count = ld_count;
            last_ld_max_off = max_off;
         }
         if (clobbers_key)
            break;
         if (has_base) {
            for (unsigned k = 0U; k < num_bases; ++k) {
               if (vreg_overlaps_ref(cur, bases[k], 1U))
                  base_clobbered[k] = true;
            }
         }
         continue;
      }
      if (vreg_overlaps_ref(cur, first->src[2], 2U) ||
          vreg_overlaps_ref(cur, first_limit, 1U) ||
          (span_has_block && vreg_overlaps_ref(cur, first_blim, 1U)))
         break;
      if (has_base) {
         for (unsigned k = 0U; k < num_bases; ++k) {
            if (vreg_overlaps_ref(cur, bases[k], 1U))
               base_clobbered[k] = true;
         }
      }
   }

   if (block_count < 2U)
      return false;
   max_off = last_ld_max_off;
   /* Only duplicate a fast/slow diamond when the span is dense enough that
    * fast-path DMA savings outweigh duplicating intervening ALU ops and the
    * CNDST/CNDEF/CNDEND barriers (measured +5.9 KB bloat on 468365d4).
    */
   if (last_ld_span_len - last_ld_count > (last_ld_count >= 3U ? 4U : 2U))
      return false;
   /* Two loads sharing the exact same dynamic offset gain little from a
    * fast/slow diamond once CNDEF resets SLOT caches; require >= 3 or a
    * non-zero constant offset delta.
    */
   if (has_base && num_bases == 1U && max_off == 0U && last_ld_count < 3U)
      return false;

   /* Use immutable sh_sz directly when available (avoids tracking/protecting
    * temp copies of sh_sz & ~4 / sh_sz & ~16 across the span).
    *   - For ld.block: (sh_sz & ~15) > max_off  <=> sh_sz >= (max_off & ~15) + 16
    *   - For ld.bounded: (sh_sz & ~3) > max_off <=> sh_sz >= (max_off & ~3) + 4
    * For dynamic bases, compute eff_blim = (sh_sz & ~15) or just use the
    * existing check_reg (blim/limit) if live.
    */
   /* First check if a dynamic span later broke use_sh_const_cand. */
   if (has_base && clobber_first_key)
      return false;
   const bool use_sh_const = !has_base && have_sh_sz;
   const uint32_t sh_align = span_has_block ? 16U : 4U;
   uint32_t sh_max_end = 0U;
   if (use_sh_const) {
      const uint32_t aligned = max_off & ~(sh_align - 1U);
      if (aligned > UINT32_MAX - sh_align)
         return false;
      sh_max_end = aligned + sh_align;
   }
   if (!use_sh_const && have_sh_sz) {
      /* For dynamic spans with sh_sz, require original check_reg to be usable
       * (defined before `first` and matching span_has_block). Dynamic-base
       * LD_BOUNDED span-head promotion adds a serial bmax compare+mov and
       * delays the leading DMA.LD past CNDST/BR (measured +0.58% CXTP /
       * +1.21% DXT regression on light_16).
       */
      if (pco_ref_is_null(check_reg) || (span_has_block && first->op != PCO_OP_LD_BLOCK))
         return false;
   }

   /* Populate live_temps_mask from `first` before any scratch allocation. */
   vc->live_temps = first->live_temps;
   vc->live_temps_mask[0] = first->live_temps_mask[0];
   vc->live_temps_mask[1] = first->live_temps_mask[1];
   if (vc->live_temps) {
      if (!use_sh_const && pco_ref_is_temp(check_reg))
         vemit_mark_temp_busy(vc->live_temps_mask, check_reg.val);
      for (unsigned k = 0U; k < num_bases; ++k) {
         if (pco_ref_is_temp(bases[k]))
            vemit_mark_temp_busy(vc->live_temps_mask, bases[k].val);
      }
   }

   struct pco_volcanic_reg blim_reg, max_reg;
   if (!vemit_flush_all_int_promo(vc)) {
      *fatal = true;
      return false;
   }
   if (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc)) {
      *fatal = true;
      return false;
   }
   if (!vmap_ref(vc, use_sh_const ? span_sh_sz : check_reg, &blim_reg)) {
      *fatal = true;
      return false;
   }
   if (use_sh_const) {
      if (!vemit_const_u32_ex(vc, sh_max_end, false, &max_reg) ||
          !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                               PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GEQUAL,
                               blim_reg, false, false,
                               max_reg, false, false)) {
         *fatal = true;
         return false;
      }
   } else if (!has_base) {
      if (!vemit_const_u32_ex(vc, max_off, false, &max_reg) ||
          !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                               PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GREATER,
                               blim_reg, false, false,
                               max_reg, false, false)) {
         *fatal = true;
         return false;
      }
   } else {
      struct pco_volcanic_reg base_regs[MAX_LD_BLOCK_BASES];
      for (unsigned k = 0U; k < num_bases; ++k) {
         if (!vmap_ref(vc, bases[k], &base_regs[k])) {
            *fatal = true;
            return false;
         }
      }
      struct pco_volcanic_reg cmp_base = base_regs[0];
      struct pco_volcanic_reg bmax = pco_vreg_none();
      struct pco_volcanic_reg rem = pco_vreg_none();
      /* Allocate any needed scratch temps and validate non-overlap BEFORE
       * emitting guard instructions.
       */
      if (num_bases > 1U) {
         if (!vemit_alloc_scratch_temp(vc, &bmax)) {
            *fatal = true;
            return false;
         }
         if (vreg_overlap(bmax, 1, blim_reg, 1))
            return false;
         for (unsigned k = 0U; k < num_bases; ++k) {
            if (vreg_overlap(bmax, 1, base_regs[k], 1))
               return false;
         }
      }
      if (max_off != 0U) {
         if (!vemit_alloc_scratch_temp(vc, &rem)) {
            *fatal = true;
            return false;
         }
         if (vreg_overlap(rem, 1, blim_reg, 1))
            return false;
         if (num_bases > 1U) {
            if (vreg_overlap(rem, 1, bmax, 1))
               return false;
         } else if (vreg_overlap(rem, 1, base_regs[0], 1)) {
            return false;
         }
      }
      if (num_bases > 1U) {
         if (!vemit_bit_mov(vc, PCO_VOLCANIC_CC_EXEC_MASK, bmax, base_regs[0])) {
            *fatal = true;
            return false;
         }
         for (unsigned k = 1U; k < num_bases; ++k) {
            if (!vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                                     PCO_TST_TYPE_MAIN_U32,
                                     PCO_TST_OP_MAIN_GREATER,
                                     base_regs[k], false, false,
                                     bmax, false, false) ||
                !vemit_bit_mov(vc, PCO_VOLCANIC_CC_P0, bmax, base_regs[k])) {
               *fatal = true;
               return false;
            }
         }
         cmp_base = bmax;
      }
      if (max_off == 0U) {
         if (!vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                                  PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GREATER,
                                  blim_reg, false, false,
                                  cmp_base, false, false)) {
            *fatal = true;
            return false;
         }
      } else {
         /* Overflow-free check: rem = (blim > max_off) ? (blim - max_off) : 0;
          * p0 = (rem > cmp_base). When blim <= max_off, 0 > cmp_base is false.
          */
         const struct pco_volcanic_reg zero = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
         if (!vemit_const_u32_ex(vc, max_off, false, &max_reg) ||
             !vemit_int_add(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                            PCO_VOLCANIC_INT_FMT_U32, rem,
                            blim_reg, false, false, max_reg, true, false) ||
             !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                                  PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_LEQUAL,
                                  blim_reg, false, false,
                                  max_reg, false, false) ||
             !vemit_fmov_raw(vc, PCO_VOLCANIC_CC_P0, rem, zero,
                             false, false, false) ||
             !vemit_compare_to_p0(vc, PCO_VOLCANIC_CC_EXEC_MASK,
                                  PCO_TST_TYPE_MAIN_U32, PCO_TST_OP_MAIN_GREATER,
                                  rem, false, false,
                                  cmp_base, false, false)) {
            *fatal = true;
            return false;
         }
      }
   }

   /* Preserve non-clobbered slot_const entries across the closed
    * CNDST -> BR -> fast_path -> CNDEF -> BR -> slow_path -> CNDEND diamond.
    */
   struct vslot_const_entry saved_slot_const[ARRAY_SIZE(vc->slot_const)];
   memcpy(saved_slot_const, vc->slot_const, sizeof(saved_slot_const));
   const uint8_t saved_slot_clobber_mask = vc->slot_clobber_mask;
   vc->slot_clobber_mask = 0U;

   /* CNDST(P0_TRUE): keep lanes where all span accesses are strictly in-bounds. */
   if (!vemit_cond(vc, (struct pco_volcanic_cond){
          .op = PCO_VOLCANIC_COND_CNDST,
          .cc = PCO_VOLCANIC_CC_ALWAYS,
          .cc2 = 1, /* P0_TRUE */
          .sf = 4,
          .p0 = 1,
       })) {
      *fatal = true;
      return false;
   }
   struct pco_volcanic_ctrl br_fast = {
      .op = PCO_VOLCANIC_CTRL_BR,
      .bcc = 2, /* ALLINST: skip fast path if no lane passed */
      .fence_wait = vemit_consume_wait(vc),
      .min_words = 2,
   };
   if (!vemit_wf_split_wait(vc, &br_fast.fence_wait)) {
      *fatal = true;
      return false;
   }
   const unsigned br_fast_dw = vemit_cur_dword(vc);
   if (!vemit_ctrl(vc, br_fast)) {
      *fatal = true;
      return false;
   }
   memcpy(vc->slot_const, saved_slot_const, sizeof(vc->slot_const));

   const uint8_t saved_drc_mask = vc->drc_wait_fence_mask;
   if (!vemit_flush_ld_batch_d0(vc)) {
      *fatal = true;
      return false;
   }

   /* Fast path: emit every instruction in [first .. last_ld] with unguarded
    * plain DMA.LD for all matched PCO_OP_LD_BLOCK ops.
    */
   vc->ld_block_unguarded = true;
   for (pco_instr *cur = first; ; cur = pco_next_instr(cur)) {
      if (!vemit_pco_instr(vc, cur)) {
         vc->ld_block_unguarded = false;
         *fatal = true;
         return false;
      }
      if (cur == last_ld)
         break;
   }
   vc->ld_block_unguarded = false;

   if (!vemit_flush_all_int_promo(vc) ||
       !vemit_flush_ld_batch_d0(vc) ||
       (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))) {
      *fatal = true;
      return false;
   }
   if (vc->optimize_waits && !vc->wf0_from_mov_d0) {
      if (!vcond_fold_slot_wait(vc)) {
         *fatal = true;
         return false;
      }
   } else {
      const uint8_t wait = vc->active_wf | vemit_slot_ctrl_fence_mask(vc);
      if (wait && !vemit_wf_nop(vc, wait)) {
         *fatal = true;
         return false;
      }
   }
   uint32_t w[4];
   br_fast.imm = vemit_cur_dword(vc) - br_fast_dw;
   if (pco_volcanic_encode_ctrl(&br_fast, w) != 2U) {
      *fatal = true;
      return false;
   }
   memcpy((uint32_t *)vc->dwords.data + br_fast_dw, w, 2U * sizeof(*w));
   vc->wf_tail.fence = 0;
   vc->wf_chain_start = UINT32_MAX;
   vc->ld_batch_count = 0U;

   /* Switch to slow-path lanes. */
   if (!vemit_cond(vc, (struct pco_volcanic_cond){
          .op = PCO_VOLCANIC_COND_CNDEF,
          .cc = PCO_VOLCANIC_CC_ALWAYS,
          .cc2 = 0,
          .sf = 4,
          .p0 = 1,
       })) {
      *fatal = true;
      return false;
   }
   struct pco_volcanic_ctrl br_slow = {
      .op = PCO_VOLCANIC_CTRL_BR,
      .bcc = 2, /* ALLINST: skip entire slow path when all lanes in bounds */
      .fence_wait = vemit_consume_wait(vc),
      .min_words = 2,
   };
   if (!vemit_wf_split_wait(vc, &br_slow.fence_wait)) {
      *fatal = true;
      return false;
   }
   const unsigned br_slow_dw = vemit_cur_dword(vc);
   if (!vemit_ctrl(vc, br_slow)) {
      *fatal = true;
      return false;
   }
   const uint8_t fast_clobber = vc->slot_clobber_mask;
   for (unsigned s = 0U; s < ARRAY_SIZE(vc->slot_const); ++s) {
      if (saved_slot_const[s].valid && !(fast_clobber & (1U << s)))
         vc->slot_const[s] = saved_slot_const[s];
   }

   /* Slow path: exact per-access bounds checks and partial-block zero fill. */
   vc->drc_wait_fence_mask = saved_drc_mask;
   for (pco_instr *cur = first; ; cur = pco_next_instr(cur)) {
      if (!vemit_pco_instr(vc, cur)) {
         *fatal = true;
         return false;
      }
      if (cur == last_ld)
         break;
   }

   if (!vemit_flush_all_int_promo(vc) ||
       !vemit_flush_ld_batch_d0(vc) ||
       (vc->uvsw_d0_pending && !vemit_drain_uvsw_d0(vc))) {
      *fatal = true;
      return false;
   }
   if (vc->optimize_waits && !vc->wf0_from_mov_d0) {
      if (!vcond_fold_slot_wait(vc)) {
         *fatal = true;
         return false;
      }
   } else {
      const uint8_t wait = vc->active_wf | vemit_slot_ctrl_fence_mask(vc);
      if (wait && !vemit_wf_nop(vc, wait)) {
         *fatal = true;
         return false;
      }
   }
   br_slow.imm = vemit_cur_dword(vc) - br_slow_dw;
   if (pco_volcanic_encode_ctrl(&br_slow, w) != 2U) {
      *fatal = true;
      return false;
   }
   memcpy((uint32_t *)vc->dwords.data + br_slow_dw, w, 2U * sizeof(*w));
   vc->wf_tail.fence = 0;
   vc->wf_chain_start = UINT32_MAX;
   vc->ld_batch_count = 0U;

   if (!vemit_cond(vc, (struct pco_volcanic_cond){
          .op = PCO_VOLCANIC_COND_CNDEND,
          .cc = PCO_VOLCANIC_CC_ALWAYS,
          .cc2 = 0,
          .sf = 4,
          .p0 = 1,
       })) {
      *fatal = true;
      return false;
   }
   const uint8_t diamond_clobber = vc->slot_clobber_mask;
   for (unsigned s = 0U; s < ARRAY_SIZE(vc->slot_const); ++s) {
      if (saved_slot_const[s].valid && !(diamond_clobber & (1U << s)))
         vc->slot_const[s] = saved_slot_const[s];
   }
   vc->slot_clobber_mask = saved_slot_clobber_mask | diamond_clobber;
   *skip_to = last_ld;
   return true;
}

bool pco_encode_volcanic_shader(pco_ctx *ctx, pco_shader *shader)
{
   assert(!shader->is_grouped);

   void *mem_ctx = ralloc_context(NULL);
   const bool compute = shader->stage == MESA_SHADER_COMPUTE;
   struct vemit_ctx vc = {
      .pco_ctx = ctx,
      .shader = shader,
      .mem_ctx = mem_ctx,
      .ra_temps = shader->data.common.temps,
      .scratch_temp_base = UINT16_MAX,
      .scratch_temp_slots = { UINT16_MAX, UINT16_MAX, UINT16_MAX, UINT16_MAX },
      .pinned_scratch_temp = UINT16_MAX,
      .even_temp_scratch = UINT16_MAX,
      .wgid_spill_uncached = -1,
      .wgid_spill_coherent = -1,
      .wgid_coeff_default = -1,
      .direct_limm = pco_volcanic_direct_limm_enabled(),
      .sc_f16 = pco_volcanic_sc_f16_enabled(),
      .cached_ld = compute && debug_get_bool_option("PVR_VOLCANIC_CACHED_LD", true),
      .ld_coherent = debug_get_bool_option("PVR_VOLCANIC_LD_COHERENT", false),
      .st_cached = debug_get_bool_option("PVR_VOLCANIC_ST_CACHED", true),
      .dma_ld_alt = compute && debug_get_bool_option("PVR_VOLCANIC_DMA_LD_ALT", false),
      .dma_ld_batch = compute && debug_get_bool_option("PVR_VOLCANIC_DMA_LD_BATCH", true),
      .dma_ld_defer_wait = compute,
      .batch_xyz = debug_get_bool_option("PVR_VOLCANIC_BATCH_XYZ", true),
      .dma_batch_max_bytes = (unsigned)debug_get_num_option("PVR_VOLCANIC_DMA_BATCH_MAX_BYTES", 0),
      .dot8_fw = debug_get_bool_option("PVR_VOLCANIC_DOT8_FW", true),
      .single_slot_idf = debug_get_bool_option("PVR_VOLCANIC_SINGLE_SLOT_IDF", false),
      .skip_st_idf = debug_get_bool_option("PVR_VOLCANIC_SKIP_ST_IDF", true),
      .mul64_temp_scratch = UINT16_MAX,
   };
   const char *wf_mode = getenv("PVR_VOLCANIC_WF_MODE");
   const char *limm_mw = getenv("PVR_VOLCANIC_LIMM_MIN_WORDS");
   if (limm_mw && limm_mw[0] >= '1' && limm_mw[0] <= '3' && limm_mw[1] == '\0')
      vc.limm_min_words = (uint8_t)(limm_mw[0] - '0');
   const char *limm_nop = getenv("PVR_VOLCANIC_LIMM_NOP");
   vc.limm_nop = limm_nop && limm_nop[0] == '1' && limm_nop[1] == '\0';
   vc.wf_tail_enabled = pco_volcanic_wf_tail_enabled();
   /* The three former multi modes now all use the silicon counter limit. */
   vc.wf_batch_limit = vc.wf_tail_enabled ||
      (wf_mode && (!strcmp(wf_mode, "multi1") || !strcmp(wf_mode, "multi3") ||
                   !strcmp(wf_mode, "multi7")));
   /* The dot-tree opt-out selects the Round 16 instruction schedule. */
   const uint32_t dev_id = ctx->dev_info->ident.device_id;
   vc.optimize_waits = vc.wf_tail_enabled &&
                       (dev_id == 0x71244812 || dev_id == 0x70244810) &&
                       pco_volcanic_dot_tree_width() != 0;
   /* Graphics conversions hand off through D0. Wait fences there cost frame
    * time in draw-heavy workloads.
    */
   vc.mov_wf = compute && debug_get_bool_option("PVR_VOLCANIC_MOV_WF", true);
   shader->data.volcanic.uses_wait_scoreboard = vc.wf_batch_limit != 0;
   util_dynarray_init(&vc.dwords, mem_ctx);
   util_dynarray_init(&vc.br_patches, mem_ctx);
   util_dynarray_init(&vc.block_offsets, mem_ctx);
   util_dynarray_init(&vc.instr_offsets, mem_ctx);
   util_dynarray_init(&vc.func_starts, mem_ctx);
   struct util_dynarray br_targets;
   util_dynarray_init(&br_targets, mem_ctx);
   vcollect_branch_targets(shader, &br_targets);

   bool ok = true;
   pco_foreach_func_in_shader (func, shader) {
      vc.in_preamble = (func->type == PCO_FUNC_TYPE_PREAMBLE);
      vc.ra_temps = vc.in_preamble ? func->temps : shader->data.common.temps;
      vc.live_temps = 0U;
      memset(vc.live_temps_mask, 0, sizeof(vc.live_temps_mask));
      memset(vc.scratch_used_mask, 0, sizeof(vc.scratch_used_mask));
      vc.next_scratch_temp = 0U;
      vc.scratch_temp_base = UINT16_MAX;
      for (unsigned s = 0U; s < ARRAY_SIZE(vc.scratch_temp_slots); ++s)
         vc.scratch_temp_slots[s] = UINT16_MAX;
      vc.even_temp_scratch = UINT16_MAX;
      vc.mul64_temp_scratch = UINT16_MAX;
      vc.func_dma_st_wait_mask = 0;
      vc.drc_wait_fence_mask = 0;
      vc.wf_chain_start = UINT32_MAX;
      memset(vc.slot_ctrl_fence, 0, sizeof(vc.slot_ctrl_fence));
      vc.wf0_from_mov_d0 = false;
      vemit_clear_d0_state(&vc);
      vc.emitted_olchk =
         (func->type == PCO_FUNC_TYPE_ENTRYPOINT) &&
         shader->data.volcanic.olchk_pre_emitted;
      vc.func_has_pout =
         (func->type == PCO_FUNC_TYPE_ENTRYPOINT) &&
         shader->stage == MESA_SHADER_FRAGMENT &&
         shader->data.fs.gpl_defer_epilogue;
      vc.func_has_isp_fb = false;
      vc.has_last_psb_wr = false;
      vc.last_psb_wr_dword = 0;
      vc.mcu_drained = false;
      vc.mcu_d0_pending = false;
      vc.mcu_idf_deferred = false;
      vc.spill_base_folded = false;
      vc.spill_sh_base = 0U;

      /* Align subsequent functions to 16B (4 dwords) via CTRL.NOP. */
      const uint32_t pad_dword = vemit_cur_dword(&vc);
      unsigned rem = vemit_cur_dword(&vc) & 3U;
      if (rem != 0) {
         unsigned pad = 4U - rem;
         ok = vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_NOP,
            .min_words = (uint8_t)pad,
         });
         if (!ok)
            break;
      }

      unsigned byte_off = vemit_cur_dword(&vc) * sizeof(uint32_t);
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         shader->data.common.preamble_offset = byte_off;
      else if (func->type == PCO_FUNC_TYPE_ENTRYPOINT)
         shader->data.common.entry_offset = byte_off;
      func->enc_offset = byte_off;
      const struct vfunc_start start = { func, pad_dword, vemit_cur_dword(&vc) };
      util_dynarray_append(&vc.func_starts, start);

      /* If this function uses any execution-mask control flow, emit a single
       * standalone Volcanic INITEMC (0x8001001e: CNDST ALWAYS p0=0 W0[16]=1)
       * once at function entry (strictly outside all loops/branches).
       */
      bool func_uses_cond = false;
      vc.func_uses_setl = (func->parent_shader->stage == MESA_SHADER_COMPUTE);
      pco_foreach_block_in_func (block, func) {
         pco_foreach_instr_in_block (instr, block) {
            if (instr->op == PCO_OP_CNDST || instr->op == PCO_OP_CNDEF ||
                instr->op == PCO_OP_CNDSM || instr->op == PCO_OP_CNDLT ||
                instr->op == PCO_OP_CNDEND || instr->op == PCO_OP_LD_BLOCK) {
               func_uses_cond = true;
            }
            if (instr->op == PCO_OP_SETL || instr->op == PCO_OP_SAVL) {
               vc.func_uses_setl = true;
            }
            if (instr->op == PCO_OP_DEPTHF || instr->op == PCO_OP_ALPHAF) {
               vc.func_has_isp_fb = true;
            }
            if (!vc.func_has_pout) {
               pco_foreach_instr_dest (pdest, instr) {
                  if (pco_ref_is_hwreg(*pdest) &&
                      pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_PIXOUT)
                     vc.func_has_pout = true;
               }
               pco_foreach_instr_src (psrc, instr) {
                  if (pco_ref_is_hwreg(*psrc) &&
                      pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT)
                     vc.func_has_pout = true;
               }
            }
            if (func_uses_cond && vc.func_has_pout && vc.func_has_isp_fb &&
                vc.func_uses_setl)
               break;
         }
         if (func_uses_cond && vc.func_has_pout && vc.func_has_isp_fb &&
             vc.func_uses_setl)
            break;
      }
      if (func_uses_cond) {
         ok = vemit_cond(&vc, (struct pco_volcanic_cond){
            .op = PCO_VOLCANIC_COND_CNDST,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .cc2 = 0,
            .sf = 4,
            .p0 = 0,
            .p1 = 0,
            .neg0 = true,
            .adj = 0,
         });
         if (!ok)
            break;
         pco_block *first_block = pco_func_first_block(func);
         if (vc.wf_batch_limit &&
             (!first_block || vblock_is_branch_target(&br_targets, first_block)) &&
             !vemit_wf_nop(&vc, vc.active_wf)) {
            ok = false;
            break;
         }
      }

      pco_foreach_block_in_func (block, func) {
         vc.ld_batch_count = 0;
         vc.mcu_drained = false;
         vc.mcu_d0_pending = false;
         vc.mcu_idf_deferred = false;
         /* A branch can enter here. Keep any fallthrough wait on this
          * block's first consumer and start a new tail at the target.
          */
         vc.wf_tail.fence = 0;
         vc.mov_upck_wf = 0;
         if (vblock_is_branch_target(&br_targets, block))
            vc.wf_chain_start = UINT32_MAX;
         memset(vc.ssbo_addr, 0, sizeof(vc.ssbo_addr));
         memset(vc.temp_from_sh, 0, sizeof(vc.temp_from_sh));
         memset(vc.temp_const, 0, sizeof(vc.temp_const));
         memset(vc.slot_const, 0, sizeof(vc.slot_const));
         vc.slot_alloc_cursor = 0U;
         struct vnode_offset boff = {
            .ptr = block,
            .dword_offset = vemit_cur_dword(&vc),
         };
         util_dynarray_append(&vc.block_offsets, boff);
         vemit_invalidate_block_caches(&vc);

         if (!vc.brlt_depth ||
             (block != vc.brlt_stack[vc.brlt_depth - 1U].guard_cond_block &&
              block != vc.brlt_stack[vc.brlt_depth - 1U].guard_then_block)) {
            if (block->cf_node.flag == PCO_CF_NODE_FLAG_PROLOGUE &&
                block->cf_node.parent &&
                block->cf_node.parent->type == PCO_CF_NODE_TYPE_LOOP)
               vbrlt_try_begin_loop(&vc, block);
         }

         const bool brlt_skip_block =
            vc.brlt_depth &&
            (block == vc.brlt_stack[vc.brlt_depth - 1U].guard_cond_block ||
             block == vc.brlt_stack[vc.brlt_depth - 1U].guard_then_block);

         pco_foreach_instr_in_block (instr, block) {
            if (brlt_skip_block)
               continue;
            if (vc.brlt_depth) {
               const struct vbrlt_loop *st = &vc.brlt_stack[vc.brlt_depth - 1U];
               if (instr == st->idx_copy_instr || instr == st->idx_inc_instr)
                  continue;
            }
            pco_instr *skip_to = NULL;
            bool tap_fatal = false;
            if (instr->op == PCO_OP_SMP_WRT) {
               if (!vemit_flush_all_int_promo(&vc)) {
                  ok = false;
                  break;
               }
               if (vtry_emit_compute_tap_batch(&vc, instr, &skip_to, &tap_fatal)) {
                  if (skip_to)
                     instr = skip_to;
                  continue;
               }
               if (tap_fatal) {
                  ok = false;
                  break;
               }
            }
            if (instr->op == PCO_OP_LOGICAL && vc.elided_instr != instr) {
               bool xl_fatal = false;
               if (vtry_emit_xnor_logical(&vc, instr, &skip_to, &xl_fatal) ||
                   (!xl_fatal && vtry_emit_logical_logical_bit(&vc, instr, &skip_to, &xl_fatal)) ||
                   (!xl_fatal && vtry_emit_logiop_shift_bit(&vc, instr, &skip_to, &xl_fatal))) {
                  if (skip_to)
                     instr = skip_to;
                  continue;
               }
               if (xl_fatal) {
                  ok = false;
                  break;
               }
            }
            if (instr->op == PCO_OP_SHIFT && vc.elided_instr != instr &&
                vc.elided_shift_sh_instr != instr) {
               bool sh_fatal = false;
               if (vtry_emit_shr_and_bit(&vc, instr, &skip_to, &sh_fatal) ||
                   (!sh_fatal && vtry_emit_shl_logiop_bit(&vc, instr, &skip_to, &sh_fatal))) {
                  if (skip_to)
                     instr = skip_to;
                  continue;
               }
               if (sh_fatal) {
                  ok = false;
                  break;
               }
            }
            if (instr->op == PCO_OP_LD_BLOCK || instr->op == PCO_OP_LD_BOUNDED) {
               bool ld_fatal = false;
               if (vtry_emit_ld_block_guarded_span(&vc, block, instr, &skip_to,
                                                   &ld_fatal)) {
                  if (skip_to)
                     instr = skip_to;
                  continue;
               }
               if (ld_fatal) {
                  ok = false;
                  break;
               }
            }
            if (!vemit_pco_instr(&vc, instr)) {
               mesa_loge("pco-volcanic: failed to encode PCO op '%s' (idx=%u stage=%d)",
                         pco_op_info[instr->op].str,
                         instr->index,
                         shader->stage);
               ok = false;
               break;
            }
            /* The taken edge skips this instruction and its drain. */
            const pco_instr *prev = pco_prev_instr(instr);
            if (vc.brlt_depth &&
                block == vc.brlt_stack[vc.brlt_depth - 1U].prologue &&
                instr == vc.brlt_stack[vc.brlt_depth - 1U].prologue_br_instr) {
               if (!vbrlt_emit_prologue_load(&vc)) {
                  ok = false;
                  break;
               }
            }
            if (vc.brlt_depth &&
                instr == vc.brlt_stack[vc.brlt_depth - 1U].br_back_instr) {
               vc.brlt_depth--;
               vc.brlt_slot_mask &= ~BITFIELD_BIT(vc.brlt_stack[vc.brlt_depth].slot_idx);
            }
            if (prev && (vc.wf_tail_enabled || prev->parent_block == block) &&
                prev->op == PCO_OP_BR_SKIP_NEXT) {
               memset(vc.slot_const, 0, sizeof(vc.slot_const));
               vemit_invalidate_block_caches(&vc);
               if (vc.active_wf && !vemit_wf_nop(&vc, vc.active_wf)) {
                  ok = false;
                  break;
               }
            }
         }
         if (!ok)
            break;

         /* Flush any live single-BB promoted i0/i1 values before leaving the block. */
         if (!vemit_flush_all_int_promo(&vc) ||
             !vemit_flush_ld_batch_d0(&vc)) {
            ok = false;
            break;
         }
         vc.cur_pco_instr = NULL;

         /* Drain any pending async UVSW_WRITE reads before leaving the block. */
         if (vc.uvsw_d0_pending && !vemit_drain_uvsw_d0(&vc)) {
            ok = false;
            break;
         }

         /* Branch packets drain their predecessor. Any non-branch basic-block
          * transition into a branch target must drain vc.active_wf unless a
          * CNDEF/CNDEND join packet consumes the single-bit fence directly.
          * Single-predecessor fallthrough blocks inherit active wait-fences.
          */
         pco_block *following = pco_next_block_nonempty(block);
         uint8_t bwait = vc.active_wf;
         if (following)
            bwait |= vemit_slot_ctrl_fence_mask(&vc);
         if (bwait) {
            bool skip_drain = false;
            if (vc.wf_batch_limit) {
               if (following && !vblock_is_branch_target(&br_targets, following)) {
                  skip_drain = true;
               } else if (following && vc.optimize_waits &&
                          !vc.wf0_from_mov_d0 &&
                          vcond_absorbs_wait(pco_first_instr(following))) {
                  /* CNDEF/CNDEND wait the incoming fence, including a
                   * DMA.ST wait and a leftover slot/EMC fence after DMA.LD.
                   * When active_wf is only W0 and the leftover fence is W1,
                   * try renaming W0->W1 so the join absorbs both without a
                   * CTRL.NOP(W0).
                   */
                  if (bwait == 3U && vc.active_wf == 1U &&
                      vemit_slot_ctrl_fence_mask(&vc) == 2U &&
                      vemit_try_rename_w0_to_w1(&vc))
                     bwait = vc.active_wf | vemit_slot_ctrl_fence_mask(&vc);
                  if (bwait == 3U && !vemit_wf_nop(&vc, 1U)) {
                     ok = false;
                     break;
                  }
                  vc.active_wf = (bwait == 3U) ? 2U : bwait;
                  skip_drain = true;
               }
            } else if (vemit_chain_block_wait(&vc, block)) {
               skip_drain = true;
            }
            if (!skip_drain && !vemit_wf_nop(&vc, bwait)) {
               ok = false;
               break;
            }
         }
      }
      if (!ok)
         break;

      if (func->type == PCO_FUNC_TYPE_ENTRYPOINT)
         shader->data.volcanic.olchk_was_emitted = vc.emitted_olchk;

      if (shader->data.volcanic.omit_ctrl_end &&
          func->type == PCO_FUNC_TYPE_ENTRYPOINT) {
         uint8_t end_fw = vemit_end_wait(&vc, vc.wf_batch_limit);
         if (end_fw != 0U) {
            ok = vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
               .op = PCO_VOLCANIC_CTRL_NOP,
               .fence_wait = end_fw & 0x3U,
            });
            if (!ok)
               break;
         }
         continue;
      }

      /* Mark the final direct POUTWRITE (ISA_PSB_WR wr_mode=1) in a fragment
       * shader with end_flag=1 (W0[13]=1) before CTRL.END.
       */
      if (shader->stage == MESA_SHADER_FRAGMENT && vc.has_last_psb_wr) {
         uint32_t *dw_buf = (uint32_t *)vc.dwords.data;
         dw_buf[vc.last_psb_wr_dword] |= (1U << 13);
      }

      /* Ensure every function terminates with CTRL.END (0x8000031c + wait). */
      unsigned n = vemit_cur_dword(&vc);
      bool has_term = false;
      if (n > 0) {
         struct pco_volcanic_ctrl last_c;
         /* Check if the final single-dword packet is CTRL.END. */
         if (pco_volcanic_decode_ctrl((const uint32_t *)vc.dwords.data + (n - 1U),
                                      1U, &last_c, NULL) &&
             last_c.op == PCO_VOLCANIC_CTRL_END) {
            has_term = true;
         }
      }
      if (!has_term) {
         uint8_t end_fw = vemit_end_wait(&vc, vc.wf_batch_limit);
         ok = vemit_ctrl(&vc, (struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_END,
            .fence_wait = end_fw & 0x3U,
         });
         if (!ok)
            break;
      }
   }

   assert(vc.brlt_depth == 0U && vc.brlt_slot_mask == 0U);
   if (ok && !vc.failed) {
      ok = vpatch_branches(&vc);
      if (!ok)
         mesa_loge("pco-volcanic: vpatch_branches failed (stage=%d)", shader->stage);
   }

   if (ok && !vc.failed) {
      ok = vcompact_binary(&vc);
      if (!ok)
         mesa_loge("pco-volcanic: vcompact_binary failed (stage=%d)", shader->stage);
   }

   if (ok && !vc.failed && vc.dwords.size > 0) {
      unsigned fail_dw = 0U;
      if (!pco_volcanic_validate_binary((const uint32_t *)vc.dwords.data,
                                        vemit_cur_dword(&vc), &fail_dw)) {
         mesa_loge("pco-volcanic: invalid Volcanic encoding at dw %u (stage=%d)",
                   fail_dw, shader->stage);
         ok = false;
      }
   }

   if (ok && !vc.failed && vc.dwords.size > 0) {
      assert(!vc.int_promo[0].dirty && !vc.int_promo[1].dirty);
      void *dst = util_dynarray_grow_bytes(&shader->binary, 1, vc.dwords.size);
      memcpy(dst, vc.dwords.data, vc.dwords.size);
   } else {
      ok = false;
   }

   ralloc_free(mem_ctx);
   return ok;
}
