/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_VOLCANIC_ISA_H
#define PCO_VOLCANIC_ISA_H

/**
 * \file pco_volcanic_isa.h
 *
 * \brief Clean-room PowerVR Volcanic USC ISA definitions, encoders, and
 *        decoders for DXT-48-1536 and CXTP-48-1536 targets.
 *
 * Volcanic USC uses 1..4 little-endian 32-bit dwords per single-family
 * instruction with bit 31 as End-Of-Instruction (EOI), trailing default-word
 * elision, 16 canonical register banks, inline scoreboard fences
 * (fence_wait / fence_set / SF), and 128-wide hardware SLOT registers.
 */

#include <stdbool.h>
#include <stdint.h>

#define PCO_VOLCANIC_EOI_BIT (0x80000000U)
#define PCO_VOLCANIC_PAYLOAD_MASK (0x7fffffffU)
#define PCO_VOLCANIC_MAX_WORDS (4U)
#define PCO_VOLCANIC_SC_COUNT (128U)
#define PCO_VOLCANIC_CSF4_BARRIER_CS_REG (3U)
#define PCO_VOLCANIC_CSF4_MULTISLOT_SLOT_CS_REG (4U)

/** Volcanic USC instruction family (W0[6:0] prefix tree).
 *  [V-PROBE] Clean-room prefix tree verified via VK_KHR_pipeline_binary captures.
 */
enum pco_volcanic_family {
   PCO_VOLCANIC_FAM_FOP = 0,
   PCO_VOLCANIC_FAM_DOT8 = 1,
   PCO_VOLCANIC_FAM_INT = 2,
   PCO_VOLCANIC_FAM_BIT_LUT16 = 3, /* [V-PROBE:bit_3in_mux] [V-HW:hw_bit_lut16] Prefix W0[5:0]=0x38 */
   PCO_VOLCANIC_FAM_MOV = 4,
   PCO_VOLCANIC_FAM_ITR = 5,
   PCO_VOLCANIC_FAM_DMA = 6,
   PCO_VOLCANIC_FAM_EMI = 7,
   PCO_VOLCANIC_FAM_PSB_WR = 8,
   PCO_VOLCANIC_FAM_PSB_RD = 9,
   PCO_VOLCANIC_FAM_SMP = 10,
   PCO_VOLCANIC_FAM_AF32 = 11,
   PCO_VOLCANIC_FAM_CTRL_BP = 12, /* Prefix W0[5:0]=0x08 */
   PCO_VOLCANIC_FAM_CTRL = 13,    /* Prefix W0[5:0]=0x1c */
   PCO_VOLCANIC_FAM_COND = 14,
   PCO_VOLCANIC_FAM_TAP = 15,
   PCO_VOLCANIC_FAM_AP = 16,
   PCO_VOLCANIC_FAM_INVALID = 20,
};

/** Canonical Volcanic USC register banks (0..15). */
enum pco_volcanic_bank {
   PCO_VOLCANIC_BANK_NONE = 0,
   PCO_VOLCANIC_BANK_INTERNAL = 1,     /* i0..i7 */
   PCO_VOLCANIC_BANK_SLOT = 2,         /* sl0..sl15 (cross-lane uniform) */
   PCO_VOLCANIC_BANK_POUT = 3,         /* pout0..pout31 */
   PCO_VOLCANIC_BANK_TEMP = 4,         /* r0..r255 */
   PCO_VOLCANIC_BANK_VI = 5,           /* vi0..vi127 */
   PCO_VOLCANIC_BANK_CF = 6,           /* cf0..cf131 (/3 in ITR/MOV) */
   PCO_VOLCANIC_BANK_SH = 7,           /* sh0..sh511 */
   PCO_VOLCANIC_BANK_SC = 8,           /* sc0..sc127 */
   PCO_VOLCANIC_BANK_CS = 9,           /* cs0..cs1023 (common store/local) */
   PCO_VOLCANIC_BANK_SR = 10,          /* sr0..sr60 (61 = UNDEF) */
   PCO_VOLCANIC_BANK_EMC = 11,         /* execution mask counter */
   PCO_VOLCANIC_BANK_IMM = 12,         /* inline immediate */
   PCO_VOLCANIC_BANK_BIT_PRED_DST = 13,/* p0 predicate destination */
   PCO_VOLCANIC_BANK_DMA_GLOBAL = 14,  /* zero/unbased DMA sentinel */
   PCO_VOLCANIC_BANK_INDEXED = 15,
};

/** Volcanic register or inline immediate operand. */
struct pco_volcanic_reg {
   enum pco_volcanic_bank bank;
   uint16_t index;
};

static inline struct pco_volcanic_reg
pco_vreg(enum pco_volcanic_bank bank, uint16_t index)
{
   return (struct pco_volcanic_reg){ .bank = bank, .index = index };
}

static inline struct pco_volcanic_reg pco_vreg_none(void)
{
   return pco_vreg(PCO_VOLCANIC_BANK_NONE, 0);
}

/** Universal 2-bit execution condition code (CC). */
enum pco_volcanic_cc {
   PCO_VOLCANIC_CC_ALWAYS = 0,
   PCO_VOLCANIC_CC_EXEC_MASK = 1,
   PCO_VOLCANIC_CC_NOT_P0 = 2,
   PCO_VOLCANIC_CC_P0 = 3,
};

/** Universal sub-fence flag (SF, lossless 2-bit bijection). */
enum pco_volcanic_sf {
   PCO_VOLCANIC_SF_0 = 0,
   PCO_VOLCANIC_SF_1 = 1,
   PCO_VOLCANIC_SF_NONE = 2,
   PCO_VOLCANIC_SF_ALT = 3,
};

/** Verified Volcanic special register indices (SR bank 10). */
enum pco_volcanic_sr {
   PCO_VOLCANIC_SR_WG_ID_X = 0,
   PCO_VOLCANIC_SR_WG_ID_Y = 1,
   PCO_VOLCANIC_SR_WG_ID_Z = 2,
   PCO_VOLCANIC_SR_WG_ID_W = 3,
   PCO_VOLCANIC_SR_GEOM_HEAP = 5,
   PCO_VOLCANIC_SR_VS_FIXED = 7,
   PCO_VOLCANIC_SR_FACE_ORIENT = 8,
   PCO_VOLCANIC_SR_LOCAL_MEM_BASE = 9,
   PCO_VOLCANIC_SR_SLOT_NUM = 11,
   PCO_VOLCANIC_SR_INST_NUM = 14, /* 0..127 on 128-wide Volcanic */
   PCO_VOLCANIC_SR_TASK_OFFSET = 16,
   PCO_VOLCANIC_SR_TILE_LD0 = 17,
   PCO_VOLCANIC_SR_TILE_ST0 = 21,
   /* Verified on Volcanic CSF4 (CXTP-48-1536) silicon; matches libusc.so. */
   PCO_VOLCANIC_SR_POS_PIXEL_X = 27,
   PCO_VOLCANIC_SR_POS_SAMPLE_X = 28,
   PCO_VOLCANIC_SR_POS_PIXEL_Y = 29,
   PCO_VOLCANIC_SR_POS_SAMPLE_Y = 30,
   PCO_VOLCANIC_SR_PIX_X = 33,
   PCO_VOLCANIC_SR_CENTROID_X = 34,
   PCO_VOLCANIC_SR_PIX_Y = 35,
   PCO_VOLCANIC_SR_CENTROID_Y = 36,
   PCO_VOLCANIC_SR_RENDER_TGT_ID = 37,
   PCO_VOLCANIC_SR_TILE_LD4 = 38,
   PCO_VOLCANIC_SR_TILE_ST4 = 42,
   PCO_VOLCANIC_SR_TIMER_LO = 46,
   PCO_VOLCANIC_SR_TIMER_HI = 47,
   PCO_VOLCANIC_SR_VALID_MASK = 48,
   PCO_VOLCANIC_SR_INPUT_COV_MASK = 49,
   PCO_VOLCANIC_SR_OUTPUT_COV_MASK = 50,
   PCO_VOLCANIC_SR_COV_MASK0 = 54,
   PCO_VOLCANIC_SR_COV_MASK1 = 55,
   PCO_VOLCANIC_SR_LOCAL_ADDR_INST_NUM = 56,
   PCO_VOLCANIC_SR_CLUSTER_NUM = 58,
   PCO_VOLCANIC_SR_UNDEF = 61,
};

/* ---- ISA_CTRL (0x1c) ---- */

enum pco_volcanic_ctrl_op {
   PCO_VOLCANIC_CTRL_BR = 0,
   PCO_VOLCANIC_CTRL_BA = 1,
   PCO_VOLCANIC_CTRL_BRLT = 2,
   PCO_VOLCANIC_CTRL_LAPC = 3,
   PCO_VOLCANIC_CTRL_SAVL = 4,
   PCO_VOLCANIC_CTRL_BREAKPOINT = 5,
   PCO_VOLCANIC_CTRL_LIMM = 6,
   PCO_VOLCANIC_CTRL_OLCHK = 7,
   PCO_VOLCANIC_CTRL_WOP = 8,
   PCO_VOLCANIC_CTRL_MUTEX = 9,
   PCO_VOLCANIC_CTRL_NOP = 10,
   PCO_VOLCANIC_CTRL_PHAS = 11,
   PCO_VOLCANIC_CTRL_END = 12,
   PCO_VOLCANIC_CTRL_WGBARRIER = 13,
};

struct pco_volcanic_ctrl {
   enum pco_volcanic_ctrl_op op;
   uint8_t fence_wait; /* 0..3 */
   uint8_t fence_set;  /* 0..7 */
   uint8_t bcc;        /* 0..6 (4 = LIMM sentinel) */
   uint8_t dst;        /* SLOT sl0..sl15 */
   bool link;
   bool phas_end;
   bool flag_b;
   uint8_t mutex_id;   /* 0..15 */
   bool flag_a;        /* mutex lock/release */
   bool trigger;
   bool phase_rate;
   uint32_t imm;       /* 32-bit LIMM or signed/unsigned 30-bit dword offset */
   uint8_t min_words;  /* 1..4 (0 = auto-elide) */
};

/* ---- ISA_COND (0x1e) ---- */

enum pco_volcanic_cond_op {
   PCO_VOLCANIC_COND_CNDST = 0,
   PCO_VOLCANIC_COND_CNDEF = 1,
   PCO_VOLCANIC_COND_CNDSM = 2,
   PCO_VOLCANIC_COND_CNDLT = 3,
   PCO_VOLCANIC_COND_CNDEND = 4,
   PCO_VOLCANIC_COND_CNDLTB = 5,
};

struct pco_volcanic_cond {
   enum pco_volcanic_cond_op op;
   enum pco_volcanic_cc cc;
   uint8_t cc2;        /* 0..3 */
   uint8_t sf;         /* 0..5 (4 = default) */
   uint8_t fence_wait; /* 0..3 */
   uint8_t fence_set;  /* 0..7 */
   uint8_t p0;         /* 0..6 */
   uint8_t p1;         /* 0..6 */
   bool neg0;
   bool neg1;
   uint16_t adj;       /* 0..2047 */
   uint8_t min_words;  /* 0..4 */
};

/* ---- ISA_FOP (odd W0) ---- */

enum pco_volcanic_fop_op {
   PCO_VOLCANIC_FOP_FMAD = 0,
   PCO_VOLCANIC_FOP_FMUL = 1,
   PCO_VOLCANIC_FOP_FADD = 2,
   PCO_VOLCANIC_FOP_FDSX_FINE = 3,
   PCO_VOLCANIC_FOP_FDSY_FINE = 4,
   PCO_VOLCANIC_FOP_QUAD_SWAP_X = 5,
   PCO_VOLCANIC_FOP_QUAD_SWAP_Y = 6,
   PCO_VOLCANIC_FOP_FMOVC_PRED = 7,
   PCO_VOLCANIC_FOP_FMOV = 8,
   PCO_VOLCANIC_FOP_FCOMP = 9,
   PCO_VOLCANIC_FOP_FMOVC = 10,
   PCO_VOLCANIC_FOP_FFRC = 11,
};

enum pco_volcanic_fop_fmt {
   PCO_VOLCANIC_FOP_FMT_F16_LO = 0,
   PCO_VOLCANIC_FOP_FMT_F16_HI = 1,
   PCO_VOLCANIC_FOP_FMT_F32 = 2,
   PCO_VOLCANIC_FOP_FMT_F16X2 = 3,
};

struct pco_volcanic_fop {
   enum pco_volcanic_fop_op op;
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t tst_type; /* 0..7 */
   uint8_t cmp_mode; /* 0..3 */
   struct pco_volcanic_reg dst0;
   struct pco_volcanic_reg dst1; /* INTERNAL 0..7 or NONE */
   struct pco_volcanic_reg src0;
   struct pco_volcanic_reg src1;
   struct pco_volcanic_reg src2;
   enum pco_volcanic_fop_fmt dst0_fmt;
   enum pco_volcanic_fop_fmt src0_fmt;
   enum pco_volcanic_fop_fmt src1_fmt;
   enum pco_volcanic_fop_fmt src2_fmt;
   uint8_t dst1_fmt;
   bool sat;
   bool rtz;
   bool src0_neg, src0_abs, src0_flr;
   uint8_t src1_mod;
   bool src2_neg, src2_abs, src2_flr;
};

/* ---- ISA_AF32 (0x1a) ---- */

enum pco_volcanic_af32_op {
   PCO_VOLCANIC_AF32_FRCP = 0,
   PCO_VOLCANIC_AF32_FRSQ = 1,
   PCO_VOLCANIC_AF32_FSQRT = 2,
   PCO_VOLCANIC_AF32_FLOG = 3,
   PCO_VOLCANIC_AF32_FEXP = 5,
   PCO_VOLCANIC_AF32_FSIN = 8,
   PCO_VOLCANIC_AF32_FSIN_HP = 9,
   PCO_VOLCANIC_AF32_FCOS = 10,
   PCO_VOLCANIC_AF32_FCOS_HP = 11,
   PCO_VOLCANIC_AF32_FATAN = 12,
};

enum pco_volcanic_af32_dst_fmt {
   PCO_VOLCANIC_AF32_DST_F32 = 0,    /* {W0[18]=0, W1[12]=0}: full 32-bit F32 write */
   PCO_VOLCANIC_AF32_DST_F16 = 1,    /* {W0[18]=1, W1[12]=0}: F16 (dst != src) */
   PCO_VOLCANIC_AF32_DST_F16_LO = 2, /* {W0[18]=0, W1[12]=1}: F16 low half, preserves [31:16] */
   PCO_VOLCANIC_AF32_DST_F16_HI = 3, /* {W0[18]=1, W1[12]=1}: F16 high half, preserves [15:0] */
};

struct pco_volcanic_af32 {
   enum pco_volcanic_af32_op op;
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   struct pco_volcanic_reg dst;
   struct pco_volcanic_reg src;
   enum pco_volcanic_af32_dst_fmt dst_fmt;
   bool src_f16;
   bool src_elem_hi;
   bool src_abs;
   bool src_neg;
};

/* ---- ISA_INT (W0[3:0]=0x0) ---- */

/** Secondary INT test/minmax opcode ({W0[8], W0[25], W1[26], W1[30]}).
 *  Must be 0 (NONE) for all pure ALU ops (IMUL/IADD/IMAD/IMOV).
 *  For 2-src ICMP (src0 cmp src1): EQ=3, GT=4, GTE=5, NEQ=6, LT=7, LTE=8.
 */
enum pco_volcanic_int_op {
   PCO_VOLCANIC_INT_IMOV = 0,
   PCO_VOLCANIC_INT_TEST_NONE = 0,
   PCO_VOLCANIC_INT_IADD = 1,
   PCO_VOLCANIC_INT_IMUL = 2,
   PCO_VOLCANIC_INT_IMAD_OR_LT = 3,
   PCO_VOLCANIC_INT_TEST_EQ = 3,
   PCO_VOLCANIC_INT_EQ_OR_MAX = 4,
   PCO_VOLCANIC_INT_TEST_GT = 4,
   PCO_VOLCANIC_INT_IMAD_ALT_OR_NEQ = 5,
   PCO_VOLCANIC_INT_TEST_GTE = 5,
   PCO_VOLCANIC_INT_GTE = 6,
   PCO_VOLCANIC_INT_TEST_NEQ = 6,
   PCO_VOLCANIC_INT_IMAD64_OR_GT_OR_MIN = 7,
   PCO_VOLCANIC_INT_TEST_LT = 7,
   PCO_VOLCANIC_INT_LTE = 8,
   PCO_VOLCANIC_INT_TEST_LTE = 8,
   PCO_VOLCANIC_INT_MOV_OR_TIMER = 11,
};

enum pco_volcanic_int_alu_mode {
   PCO_VOLCANIC_INT_MODE_ALU = 0,
   PCO_VOLCANIC_INT_MODE_CMP = 1,
   PCO_VOLCANIC_INT_MODE_MINMAX = 2,
   PCO_VOLCANIC_INT_MODE_SPECIAL = 3,
};

enum pco_volcanic_int_fmt {
   PCO_VOLCANIC_INT_FMT_U8 = 0,
   PCO_VOLCANIC_INT_FMT_S8 = 1,
   PCO_VOLCANIC_INT_FMT_U16 = 2,
   PCO_VOLCANIC_INT_FMT_S16 = 3,
   PCO_VOLCANIC_INT_FMT_U32 = 4,
   PCO_VOLCANIC_INT_FMT_S32 = 5,
   PCO_VOLCANIC_INT_FMT_U64 = 6,
   PCO_VOLCANIC_INT_FMT_S64 = 7,
};

/** Primary INT ALU operation ({W0[13], W1[3], W3[21]}).
 *  Hardware MAD datapath computes src0 * src2 + src1.
 */
enum pco_volcanic_int_res_fmt {
   PCO_VOLCANIC_INT_ALU_ADD = 0,      /* src0 + src1 */
   PCO_VOLCANIC_INT_ALU_MUL = 1,      /* src0 * src2 */
   PCO_VOLCANIC_INT_ALU_MAD = 2,      /* src0 * src2 + src1 */
   PCO_VOLCANIC_INT_ALU_MOV_TEST = 3, /* src0 / ICMP */
   PCO_VOLCANIC_INT_RES_8 = 0,
   PCO_VOLCANIC_INT_RES_16 = 1,
   PCO_VOLCANIC_INT_RES_32 = 2,
   PCO_VOLCANIC_INT_RES_64 = 3,
   PCO_VOLCANIC_INT_RES_F16_TO_U8 = 4,
   PCO_VOLCANIC_INT_RES_UNORM8_TO_F16 = 5,
};

struct pco_volcanic_int {
   enum pco_volcanic_int_op op;       /* test/minmax sub-op (0 for pure ALU) */
   enum pco_volcanic_int_alu_mode alu_mode;
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t movc;
   enum pco_volcanic_int_res_fmt res_fmt; /* primary ALU op: 0=ADD,1=MUL,2=MAD,3=MOV/TEST */
   enum pco_volcanic_int_fmt dst_fmt;     /* {W0[11], W1[12], W2[18]}: U8..S64 */
   bool dest_mask;                        /* W1[20]: 1 for ALU dst0 write, 0 for pure ICMP */
   bool pred_out_en;                      /* W1[18]: 1 for ICMP writing p0 */
   bool sat;
   bool carry_sel;
   uint8_t sub_mode;
   struct pco_volcanic_reg dst0;
   struct pco_volcanic_reg dst1;
   struct pco_volcanic_reg src0;
   struct pco_volcanic_reg src1;
   struct pco_volcanic_reg src2;
   struct pco_volcanic_reg src3;
   enum pco_volcanic_int_fmt src0_fmt, src1_fmt, src2_fmt, src3_fmt;
   uint8_t src0_elem, src1_elem, src2_elem;
   bool src0_neg, src0_abs;
   bool src1_neg, src1_abs;
   bool src2_neg, src2_abs;
};

/* ---- ISA_BIT (0x38 16-bit LUT) [V-PROBE:bit_3in_mux] [V-HW:hw_bit_lut16] ---- */

struct pco_volcanic_bit {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t sft1_mode; /* +0x48 (0..15) */
   uint8_t mask_mode; /* +0x4c (0..15) */
   bool mask_en;      /* +0x50 */
   uint8_t sft2_mode; /* +0x54 (0..15) */
   uint8_t tst_op0;   /* +0x58 (0..7) */
   uint8_t src_sel;   /* +0x5c (0..3) */
   bool flag60;
   uint32_t lut;      /* 32-bit LUT for 0x06 (duplicate 16b LUT for p0-indep) */
   bool cnt_en;
   uint8_t cnt_op;
   uint8_t sh_c;      /* 0..7 (2=UBFE, 5=IBFE, 6=ROL) */
   bool flag78;
   bool flag7c;
   uint8_t tst_op1;
   struct pco_volcanic_reg dst0;
   struct pco_volcanic_reg dst1; /* NONE for 0x06 */
   struct pco_volcanic_reg src0;
   struct pco_volcanic_reg src1;
   struct pco_volcanic_reg src2;
   struct pco_volcanic_reg src3;
};

/* ---- ISA_MOV (0x0a) ---- */

enum pco_volcanic_mov_mode {
   PCO_VOLCANIC_MOV_NORMAL = 0,
   PCO_VOLCANIC_MOV_LDMOV = 1,
   PCO_VOLCANIC_MOV_STMOV = 2,
};

struct pco_volcanic_mov {
   enum pco_volcanic_mov_mode mov_mode;
   enum pco_volcanic_cc cc;
   uint8_t sf;        /* 0..5 (0=NONE, 1..3=DESCHED, 4..5=WAIT) */
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t elem_size; /* 0..2 */
   bool cs_mem_en;    /* W2[7]: indexed Common Store memory enable (LDMOV/STMOV) */
   bool pck_dir;
   uint8_t tst_op;    /* 0..11 */
   struct pco_volcanic_reg dst;      /* 11-bit slot (+0x20: CS/TEMP/VI/EMC/CF/SLOT/NONE) */
   struct pco_volcanic_reg src;      /* 12-bit slot (+0x18: CS/TEMP/VI/SH/EMC/CF) */
   struct pco_volcanic_reg bst_len;  /* 15-bit slot (+0x30: IMM/TEMP/NONE) */
   struct pco_volcanic_reg conv_fmt; /* 11-bit slot (+0x40: IMM/SH/TEMP/VI/SLOT) */
   struct pco_volcanic_reg idx_addr; /* 10-bit slot (+0x48: SH/IMM/SLOT) */
   struct pco_volcanic_reg idx_mod;  /* 10-bit slot (+0x50: SH/IMM/SLOT) */
};

/* ---- ISA_DMA (0x0e) ---- */

enum pco_volcanic_dma_op {
   PCO_VOLCANIC_DMA_MEMBARRIER0 = 0,
   PCO_VOLCANIC_DMA_MEMBARRIER1 = 1,
   PCO_VOLCANIC_DMA_MEMBARRIER2 = 2,
   PCO_VOLCANIC_DMA_MEMBARRIER3 = 3,
   PCO_VOLCANIC_DMA_ST = 4,
   PCO_VOLCANIC_DMA_LD = 5,
   PCO_VOLCANIC_DMA_ATOM32 = 6,
   PCO_VOLCANIC_DMA_ATOM64 = 7,
   PCO_VOLCANIC_DMA_IDF = 8,
};

enum pco_volcanic_dma_atomop {
   PCO_VOLCANIC_ATOM_ADD = 0,
   PCO_VOLCANIC_ATOM_SUB = 1,
   PCO_VOLCANIC_ATOM_XCHG = 2,
   PCO_VOLCANIC_ATOM_CMPXCHG = 3,
   PCO_VOLCANIC_ATOM_UMIN = 4,
   PCO_VOLCANIC_ATOM_IMIN = 5,
   PCO_VOLCANIC_ATOM_UMAX = 6,
   PCO_VOLCANIC_ATOM_IMAX = 7,
   PCO_VOLCANIC_ATOM_AND = 8,
   PCO_VOLCANIC_ATOM_OR = 9,
   PCO_VOLCANIC_ATOM_XOR = 10,
};

struct pco_volcanic_dma {
   enum pco_volcanic_dma_op op;
   enum pco_volcanic_dma_atomop atomop;
   enum pco_volcanic_cc cc;
   uint8_t sf; /* 3-bit W0[10:8]: 0 = SF_NONE, 1..5 = sub-fence */
   uint8_t fence_wait;
   uint8_t fence_set;
   bool op_flag;
   bool flag64;
   bool flag65;
   bool flag70;
   bool cache_bypass;
   bool cache_coherent;
   uint8_t persist; /* 0..3 */
   struct pco_volcanic_reg data;       /* 11b: store/atomic data */
   struct pco_volcanic_reg index;      /* 5b: SLOT or NONE */
   struct pco_volcanic_reg addr_base;  /* 10b: 64-bit BDA base pair (SH even) */
   struct pco_volcanic_reg addr_off;   /* 9b: dynamic byte offset or NONE */
   struct pco_volcanic_reg dst;        /* 11b: load/atomic result or NONE */
   struct pco_volcanic_reg stride_src; /* 12b: 2D byte stride (0=2048B) */
   struct pco_volcanic_reg burst_bytes;/* 12b: op54 (IMM 4/8/16, 0=2048) */
   struct pco_volcanic_reg elem_count; /* 12b: element count (IMM 1 for 1D) */
   struct pco_volcanic_reg aux_state;  /* 10b: op68 (NONE) */
};

/* ---- ISA_EMI (0x3a) ---- */

enum pco_volcanic_emi_op {
   PCO_VOLCANIC_EMI_ISP_FEEDBACK_CFB = 2,
   PCO_VOLCANIC_EMI_ISP_FEEDBACK_ATST = 4,
   PCO_VOLCANIC_EMI_ISP_FEEDBACK_DEPTH = 6,
   PCO_VOLCANIC_EMI_ISP_READ_DEPTH = 12,
   PCO_VOLCANIC_EMI_ISP_READ_STENCIL = 13,
   PCO_VOLCANIC_EMI_UVSW_WRITE = 14,
   PCO_VOLCANIC_EMI_UVSW_EMIT = 15,
   PCO_VOLCANIC_EMI_UVSW_ENDTASK = 16,
   PCO_VOLCANIC_EMI_UVSW_EMIT_ENDTASK = 17,
   PCO_VOLCANIC_EMI_UVSW_CUT = 18,
   PCO_VOLCANIC_EMI_UVSW_EMIT_CUT = 19,
   PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK = 20,
};

struct pco_volcanic_emi {
   enum pco_volcanic_emi_op op;
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t stream_id;
   uint8_t isp_flag;             /* 1-bit predicate polarity for op < 12 */
   struct pco_volcanic_reg src0; /* UVSW output slot (IMM 0..255) or NONE */
   struct pco_volcanic_reg src1; /* value (UVSW data or ISP feedback depth) */
   struct pco_volcanic_reg dst;  /* ISPREAD dest or NONE */
};

/* ---- ISA_ITR (0x0c) ---- */

struct pco_volcanic_itr {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t persp_mode; /* 0 = linear, 1..3 = perspective */
   bool sat;
   uint8_t itr_mode;   /* 0=PIXEL, 1=SAMPLE, 2=CENTROID */
   bool flag4c;
   uint8_t count;      /* 1..16 (16 encodes as 0) */
   struct pco_volcanic_reg coeff_src;   /* CF (divided by 3) */
   struct pco_volcanic_reg coeff_idx;   /* SLOT or NONE */
   struct pco_volcanic_reg w_coeff;     /* CF (divided by 3) or NONE */
   struct pco_volcanic_reg w_idx;       /* SLOT or NONE */
   struct pco_volcanic_reg dst;         /* TEMP/VI/NONE */
   struct pco_volcanic_reg sample_mask; /* SH or NONE */
   struct pco_volcanic_reg fsc;         /* SH or NONE */
};

/* ---- ISA_SMP (0x3e, always 3 dwords) ---- */

struct pco_volcanic_smp {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t dmn;  /* W1[23:22]: 0=1D, 1=2D, 2=3D */
   uint8_t lodm; /* {W0[23], W1[25]}: 0=BIAS, 1=REPLACE, 2=GRAD, 3=NORMAL */
   uint8_t chan; /* 0..3 = channels - 1, 3 for RGBA */
   uint8_t sb_mode; /* W2[20:18]: 1=COEFFS, 3=NONE, 4=RAWDATA */
   bool fcnorm;  /* W1[30]: true for float-normalized sample, false for raw integer */
   bool int_coords;   /* W1[27]: true for integer texel coordinates (texelFetch) */
   bool nncoords;     /* W2[25]: true for non-normalized float coordinates */
   bool proj;         /* W2[14]: true for projective coordinate divide (u/q, v/q) */
   bool pplod;        /* W2[12]: true for per-pixel LOD appended after (u, v) */
   bool wrt;          /* W1[3]: true for image write (smp.wrt) */
   bool array;        /* W2[1]: true for arrayed texture lookup */
   bool dref;         /* W2[7]: compare depth before filtering */
   bool soo;          /* W2[15]: true for sample offset (texelFetchOffset / tg4Offset) */
   bool sno;          /* W2[28]: true for MSAA sample index appended to coord */
   bool cache_bypass; /* W1[24]: read past the texture cache */
   struct pco_volcanic_reg img_base; /* SH (4..512 aligned conceptually) */
   struct pco_volcanic_reg smp_base; /* SH */
   struct pco_volcanic_reg coord;    /* TEMP/VI */
   struct pco_volcanic_reg dst;      /* TEMP/VI */
   struct pco_volcanic_reg lod;      /* SH (0..511), SLOT (0..15), or NONE (0x300) */
   uint8_t lod_mode;                 /* decoded W0[25:24]: 0=SH[0..255], 1=SLOT, 2=SH[256..511], 3=NONE */
   bool lod_high;                    /* decoded W0[25] */
   uint8_t img_off[4];
   uint8_t smp_off[3];
};

/* ---- ISA_TAP (0x3c, GetTexelAddress, 1..2 dwords) ---- */

struct pco_volcanic_tap {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   bool oob_pred_en;
   uint8_t dim_flags; /* {w1[21], w1[2], w0[17]}: 2=2D, 3=2D-Array/3D, 6=1D, 7=1D-Array */
   struct pco_volcanic_reg dst;
   struct pco_volcanic_reg img_base;
   struct pco_volcanic_reg img_off;
   struct pco_volcanic_reg coord;
};

/* ---- ISA_PSB_WR (0x2a) & ISA_PSB_RD (0x2c) ---- */

struct pco_volcanic_psb_wr {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   uint8_t wr_mode;    /* 0 = blended, 1 = direct POUTWRITE, 3 = EMITPIX.FREEP */
   bool is_64bit;
   bool end_flag;
   bool emit_tile_done; /* W1[29]: EMITPIX tile done */
   uint8_t fmt_src0;
   uint8_t fmt_src1;
   uint8_t write_mask;
   struct pco_volcanic_reg src0;
   struct pco_volcanic_reg src1;
   uint8_t pout;       /* 0..31 */
};

struct pco_volcanic_psb_rd {
   enum pco_volcanic_cc cc;
   enum pco_volcanic_sf sf;
   uint8_t fence_wait;
   uint8_t fence_set;
   bool is_64bit;
   struct pco_volcanic_reg dst;
   uint8_t pout;       /* 0..31 */
};

/* ---- ISA_AP (0x28): CSF4 atomic local memory / workgroup barrier ---- */

enum pco_volcanic_ap_op {
   PCO_VOLCANIC_AP_ADD = 0,
   PCO_VOLCANIC_AP_SUB = 1,
   PCO_VOLCANIC_AP_XCHG = 2,
   PCO_VOLCANIC_AP_INC = 3,
   PCO_VOLCANIC_AP_DEC = 4,
   PCO_VOLCANIC_AP_CMPXCHG = 5,
   PCO_VOLCANIC_AP_UMIN = 6,
   PCO_VOLCANIC_AP_IMIN = 7,
   PCO_VOLCANIC_AP_UMAX = 8,
   PCO_VOLCANIC_AP_IMAX = 9,
   PCO_VOLCANIC_AP_AND = 10,
   PCO_VOLCANIC_AP_OR = 11,
   PCO_VOLCANIC_AP_XOR = 12,
};

struct pco_volcanic_ap {
   enum pco_volcanic_cc cc;          /* 0=ALWAYS, 1=EXEC_MASK, 2=!p0, 3=p0 */
   uint8_t fence_wait;               /* 0..3 */
   uint8_t fence_set;                /* 0..7 */
   uint8_t sf_type;                  /* 0=W, 1=D, 2=NONE */
   uint8_t sf_sub;                   /* 0..2 */
   uint16_t lm_off;                  /* Common Store dword offset 0..1023 */
   uint8_t op;                       /* 0..14 (enum pco_volcanic_ap_op) */
   uint8_t barrier_mode;             /* 0 = atomic, 2 = WORKGROUP */
   bool reinit;                      /* true = re-arm counter after barrier */
   uint8_t min_words;                /* 0..2 */
   struct pco_volcanic_reg dst;      /* TEMP(0..255), VI(0..127), NONE */
   struct pco_volcanic_reg lm_index; /* TEMP(0..255), VI(0..127), NONE */
   struct pco_volcanic_reg param;    /* TEMP(0..255), VI(0..127), NONE */
};

/* ---- Core Tables & Framing API ---- */

extern const uint32_t pco_volcanic_sc_table[PCO_VOLCANIC_SC_COUNT];

int pco_volcanic_sc_lookup(uint32_t val);
int pco_volcanic_sc_for_low_bit_clear(uint32_t mask);
bool pco_volcanic_sc_lookup_u8(uint32_t val, uint16_t *sc_idx_out, uint8_t *elem_out);
bool pco_volcanic_sc_lookup_f16(uint32_t f32_val, uint16_t *sc_idx_out,
                                enum pco_volcanic_fop_fmt *fmt_out);
bool pco_volcanic_sc_lookup_fop(uint32_t f32_val, bool allow_neg, bool allow_f16,
                                uint16_t *sc_idx_out, enum pco_volcanic_fop_fmt *fmt_out,
                                bool *neg_out);
enum pco_volcanic_family pco_volcanic_classify_w0(uint32_t w0);
unsigned pco_volcanic_family_max_words(enum pco_volcanic_family fam);
void pco_volcanic_family_defaults(enum pco_volcanic_family fam, uint32_t def[4]);

unsigned pco_volcanic_packet_len(const uint32_t *words, unsigned max_avail);
unsigned pco_volcanic_pack_elide(enum pco_volcanic_family fam,
                                 const uint32_t w[4],
                                 unsigned min_words,
                                 uint32_t out[4]);
bool pco_volcanic_unpack_words(const uint32_t *words,
                               unsigned max_avail,
                               enum pco_volcanic_family *fam_out,
                               uint32_t w_out[4],
                               unsigned *len_out);

/* ---- Family Encoders & Decoders ---- */

unsigned pco_volcanic_encode_ctrl(const struct pco_volcanic_ctrl *in,
                                  uint32_t out[4]);
bool pco_volcanic_decode_ctrl(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_ctrl *out,
                              unsigned *len_out);

unsigned pco_volcanic_encode_cond(const struct pco_volcanic_cond *in,
                                  uint32_t out[4]);
bool pco_volcanic_decode_cond(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_cond *out,
                              unsigned *len_out);

unsigned pco_volcanic_encode_fop(const struct pco_volcanic_fop *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_fop(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_fop *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_af32(const struct pco_volcanic_af32 *in,
                                  uint32_t out[4]);
bool pco_volcanic_decode_af32(const uint32_t *words,
                              unsigned max_avail,
                              struct pco_volcanic_af32 *out,
                              unsigned *len_out);

unsigned pco_volcanic_encode_int(const struct pco_volcanic_int *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_int(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_int *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_bit(const struct pco_volcanic_bit *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_bit(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_bit *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_mov(const struct pco_volcanic_mov *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_mov(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_mov *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_dma(const struct pco_volcanic_dma *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_dma(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_dma *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_emi(const struct pco_volcanic_emi *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_emi(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_emi *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_itr(const struct pco_volcanic_itr *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_itr(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_itr *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_smp(const struct pco_volcanic_smp *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_smp(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_smp *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_tap(const struct pco_volcanic_tap *in,
                                 uint32_t out[4]);
bool pco_volcanic_decode_tap(const uint32_t *words,
                             unsigned max_avail,
                             struct pco_volcanic_tap *out,
                             unsigned *len_out);

unsigned pco_volcanic_encode_psb_wr(const struct pco_volcanic_psb_wr *in,
                                    uint32_t out[4]);
bool pco_volcanic_decode_psb_wr(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_wr *out,
                                unsigned *len_out);
bool pco_volcanic_psb_wr_is_valid(const struct pco_volcanic_psb_wr *in);
bool pco_volcanic_validate_binary(const uint32_t *words,
                                  unsigned num_dwords,
                                  unsigned *fail_dword_out);
struct pco_volcanic_bgnd_clear_rt {
   uint32_t packed_words[4];
   unsigned word_count;
   unsigned pout_offset;
};

uint32_t pco_volcanic_build_bgnd_clear_mrt_usc(
   const struct pco_volcanic_bgnd_clear_rt *rts,
   unsigned rt_count,
   uint32_t *out,
   unsigned out_cap);

uint32_t pco_volcanic_build_bgnd_clear_usc(const uint32_t *packed_words,
                                           unsigned word_count,
                                           uint32_t out[static 32]);

unsigned pco_volcanic_encode_psb_rd(const struct pco_volcanic_psb_rd *in,
                                    uint32_t out[4]);
bool pco_volcanic_decode_psb_rd(const uint32_t *words,
                                unsigned max_avail,
                                struct pco_volcanic_psb_rd *out,
                                unsigned *len_out);

unsigned pco_volcanic_encode_ap(const struct pco_volcanic_ap *in,
                                uint32_t out[4]);
bool pco_volcanic_decode_ap(const uint32_t *words,
                            unsigned max_avail,
                            struct pco_volcanic_ap *out,
                            unsigned *len_out);

#endif /* PCO_VOLCANIC_ISA_H */
