/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pvr_volcanic_coopmat_test.c
 *
 * \brief Tests for the Volcanic cooperative matrix lowering.
 *
 * The lowered NIR is executed for every lane of a workgroup by a small
 * lockstep interpreter, and its results are compared with a plain triple loop.
 * The interpreter rejects accesses that conflict with those of another lane and
 * that no barrier orders: loads after stores, stores after loads and stores
 * after stores. A second set of tests checks the generated Volcanic code.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "pco.h"
#include "pco_internal.h"
#include "pco_volcanic_isa.h"
#include "pvr_device_info.h"
#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/u_math.h"

#define DXT_BVNC PVR_BVNC_PACK(71, 2, 2448, 1212)
#define CXTP_BVNC PVR_BVNC_PACK(70, 3, 2448, 1042)

static char test_name[128];

#define set_test_name(...) snprintf(test_name, sizeof(test_name), __VA_ARGS__)

#define check(cond, ...)                                                      \
   do {                                                                       \
      if (!(cond)) {                                                          \
         fprintf(stderr, "FAIL: %s: %s:%d: ", test_name, __FILE__, __LINE__); \
         fprintf(stderr, __VA_ARGS__);                                        \
         fprintf(stderr, "\n");                                               \
         abort();                                                             \
      }                                                                       \
   } while (0)

/*
 * NIR interpreter.
 */

#define MEM_SIZE (1U << 20)
#define SHARED_SIZE (1U << 16)
/* Where drivers place spilled shared memory. */
#define SHARED_GLOBAL_BASE (1U << 19)
#define MAX_LANES 256U

struct interp_mem {
   uint8_t data[MEM_SIZE];
};

/* The lanes that have accessed each byte. Entries hold the number of barriers
 * executed before the access and an ACCESS_* value, and expire at the next
 * barrier.
 */
#define ACCESS_NONE 0U
#define ACCESS_LANE(lane) ((lane) + 1U)
#define ACCESS_SEVERAL 0xffffU

struct interp_accesses {
   uint32_t writer[MEM_SIZE];
   uint32_t reader[MEM_SIZE];
};

struct interp_space {
   const char *name;
   struct interp_mem *mem;
   struct interp_accesses *accesses;
   uint32_t size;
};

struct interp {
   unsigned num_lanes;
   unsigned subgroup_size;
   struct interp_space global;
   struct interp_space shared;
   nir_const_value *vals; /* [def index][lane][component] */
   nir_block *prev_block[MAX_LANES];
   unsigned barriers;
};

/* Lanes that have skipped the rest of the innermost loop's iteration. */
struct interp_loop {
   bool continued[MAX_LANES];
};

static nir_const_value *interp_val(struct interp *in, const nir_def *def,
                                   unsigned lane)
{
   return &in->vals[(def->index * in->num_lanes + lane) *
                    NIR_MAX_VEC_COMPONENTS];
}

static uint32_t interp_u32(struct interp *in, nir_src src, unsigned lane,
                           unsigned comp)
{
   return interp_val(in, src.ssa, lane)[comp].u32;
}

static void interp_alu(struct interp *in, nir_alu_instr *alu, unsigned lane)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
   nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
   unsigned bit_size = 0;

   if (!nir_alu_type_get_type_size(info->output_type))
      bit_size = alu->def.bit_size;

   for (unsigned s = 0; s < info->num_inputs; ++s) {
      const nir_const_value *val = interp_val(in, alu->src[s].src.ssa, lane);
      for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, s); ++c)
         src[s][c] = val[alu->src[s].swizzle[c]];
      if (!bit_size && !nir_alu_type_get_type_size(info->input_types[s]))
         bit_size = nir_src_bit_size(alu->src[s].src);
      srcs[s] = src[s];
   }

   nir_eval_const_opcode(alu->op, interp_val(in, &alu->def, lane), NULL,
                         alu->def.num_components, bit_size ? bit_size : 32,
                         srcs, 0);
}

static uint32_t interp_access_get(const struct interp *in, uint32_t entry)
{
   return entry >> 16 == in->barriers ? entry & 0xffffU : ACCESS_NONE;
}

static uint32_t interp_access_entry(const struct interp *in, uint32_t access)
{
   return in->barriers << 16 | access;
}

/* Fails if a lane other than the calling one has made the recorded access. */
static void interp_check_order(const struct interp *in,
                               const struct interp_space *space, uint32_t entry,
                               unsigned lane, uint32_t at, const char *hazard)
{
   const uint32_t access = interp_access_get(in, entry);
   check(access == ACCESS_NONE || access == ACCESS_LANE(lane),
         "%s hazard at %s 0x%x: no barrier between lane %u and %s", hazard,
         space->name, at, lane,
         access == ACCESS_SEVERAL ? "several others" : "another");
}

static void interp_mem_access(struct interp *in, struct interp_space *space,
                              uint32_t addr, unsigned lane, nir_const_value *val,
                              unsigned bit_size, unsigned mask, bool store)
{
   const unsigned bytes = bit_size / 8;
   uint8_t *data = space->mem->data;

   u_foreach_bit (c, mask) {
      const uint32_t at = addr + c * bytes;
      check(at < space->size && space->size - at >= bytes,
            "address 0x%x out of bounds", at);
      check(at % bytes == 0, "misaligned %u-bit access at 0x%x", bit_size, at);
      for (unsigned i = at; i < at + bytes; ++i) {
         uint32_t *writer = &space->accesses->writer[i];
         uint32_t *reader = &space->accesses->reader[i];

         if (store) {
            interp_check_order(in, space, *reader, lane, i, "write-after-read");
            interp_check_order(in, space, *writer, lane, i, "write-after-write");
            data[i] = val[c].u64 >> ((i - at) * 8);
            *writer = interp_access_entry(in, ACCESS_LANE(lane));
         } else {
            const uint32_t prev = interp_access_get(in, *reader);
            const bool only_reader =
               prev == ACCESS_NONE || prev == ACCESS_LANE(lane);
            interp_check_order(in, space, *writer, lane, i, "read-after-write");
            *reader = interp_access_entry(
               in, only_reader ? ACCESS_LANE(lane) : ACCESS_SEVERAL);
         }
      }
      if (!store) {
         uint64_t v = 0;
         memcpy(&v, &data[at], bytes);
         val[c].u64 = v;
      }
   }
}

static void interp_intrinsic(struct interp *in, nir_intrinsic_instr *intr,
                             unsigned lane)
{
   nir_const_value *dst =
      nir_intrinsic_infos[intr->intrinsic].has_dest
         ? interp_val(in, &intr->def, lane)
         : NULL;
   const unsigned comps = intr->num_components;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_local_invocation_index:
      dst->u32 = lane;
      break;
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_instance_num_pco:
      dst->u32 = lane % in->subgroup_size;
      break;
   case nir_intrinsic_load_subgroup_id:
      dst->u32 = lane / in->subgroup_size;
      break;
   case nir_intrinsic_load_shared_base_ptr:
      dst[0].u32 = SHARED_GLOBAL_BASE;
      dst[1].u32 = 0;
      break;
   case nir_intrinsic_load_cluster_num_pco:
   case nir_intrinsic_load_slot_num_pco:
      dst->u32 = 0;
      break;
   case nir_intrinsic_load_global_2x32:
      check(!interp_u32(in, intr->src[0], lane, 1), "bad address");
      interp_mem_access(in, &in->global,
                        interp_u32(in, intr->src[0], lane, 0), lane, dst,
                        intr->def.bit_size, BITFIELD_MASK(comps), false);
      break;
   case nir_intrinsic_store_global_2x32:
      check(!interp_u32(in, intr->src[1], lane, 1), "bad address");
      interp_mem_access(in, &in->global,
                        interp_u32(in, intr->src[1], lane, 0), lane,
                        interp_val(in, intr->src[0].ssa, lane),
                        nir_src_bit_size(intr->src[0]),
                        nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_load_shared:
      interp_mem_access(in, &in->shared,
                        interp_u32(in, intr->src[0], lane, 0) +
                           nir_intrinsic_base(intr),
                        lane, dst, intr->def.bit_size, BITFIELD_MASK(comps),
                        false);
      break;
   case nir_intrinsic_store_shared:
      interp_mem_access(in, &in->shared,
                        interp_u32(in, intr->src[1], lane, 0) +
                           nir_intrinsic_base(intr),
                        lane, interp_val(in, intr->src[0].ssa, lane),
                        nir_src_bit_size(intr->src[0]),
                        nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_barrier:
   case nir_intrinsic_mutex_pco:
      /* Every lane arrives before any of them leaves, see interp_block. */
      if (lane == 0)
         in->barriers++;
      break;
   default:
      check(false, "unhandled intrinsic %s",
            nir_intrinsic_infos[intr->intrinsic].name);
   }
}

/* Phis read their sources in parallel, and may depend on each other. */
static void interp_phis(struct interp *in, nir_block *block, const bool *active)
{
   static nir_const_value vals[256][NIR_MAX_VEC_COMPONENTS];

   for (unsigned lane = 0; lane < in->num_lanes; ++lane) {
      if (!active[lane])
         continue;

      unsigned count = 0;
      nir_foreach_phi (phi, block) {
         nir_phi_src *src =
            nir_phi_get_src_from_block(phi, in->prev_block[lane]);
         check(count < ARRAY_SIZE(vals), "too many phis");
         memcpy(vals[count++], interp_val(in, src->src.ssa, lane),
                sizeof(vals[0]));
      }
      count = 0;
      nir_foreach_phi (phi, block)
         memcpy(interp_val(in, &phi->def, lane), vals[count++], sizeof(vals[0]));
   }
}

static bool interp_is_barrier(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_barrier || op == nir_intrinsic_mutex_pco;
}

static void interp_block(struct interp *in, nir_block *block, bool *active,
                         struct interp_loop *loop)
{
   interp_phis(in, block, active);

   nir_foreach_instr (instr, block) {
      const bool is_barrier = interp_is_barrier(instr);

      for (unsigned lane = 0; lane < in->num_lanes; ++lane) {
         check(!is_barrier || active[lane], "lane %u misses a barrier", lane);
         if (!active[lane])
            continue;

         switch (instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            memcpy(interp_val(in, &lc->def, lane), lc->value,
                   lc->def.num_components * sizeof(nir_const_value));
            break;
         }
         case nir_instr_type_undef:
            break;
         case nir_instr_type_alu:
            interp_alu(in, nir_instr_as_alu(instr), lane);
            break;
         case nir_instr_type_intrinsic:
            interp_intrinsic(in, nir_instr_as_intrinsic(instr), lane);
            break;
         case nir_instr_type_phi:
            break;
         case nir_instr_type_jump: {
            const nir_jump_type type = nir_instr_as_jump(instr)->type;
            check(loop && (type == nir_jump_break || type == nir_jump_continue),
                  "unhandled jump %u", type);
            /* Lanes that break stay inactive until after the loop. */
            loop->continued[lane] = type == nir_jump_continue;
            in->prev_block[lane] = block;
            active[lane] = false;
            break;
         }
         default:
            check(false, "unhandled instruction type %u", instr->type);
         }
      }
   }

   for (unsigned lane = 0; lane < in->num_lanes; ++lane) {
      if (active[lane])
         in->prev_block[lane] = block;
   }
}

static bool interp_any_lane(const struct interp *in, const bool *active)
{
   return memchr(active, true, in->num_lanes) != NULL;
}

/* Clears the lanes that jump out of the list from the active ones. */
static void interp_cf_list(struct interp *in, struct exec_list *list,
                           bool *active, struct interp_loop *loop)
{
   foreach_list_typed (nir_cf_node, node, node, list) {
      if (!interp_any_lane(in, active))
         return;

      if (node->type == nir_cf_node_block) {
         interp_block(in, nir_cf_node_as_block(node), active, loop);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool then_active[MAX_LANES] = { false };
         bool else_active[MAX_LANES] = { false };
         for (unsigned lane = 0; lane < in->num_lanes; ++lane) {
            if (!active[lane])
               continue;
            const bool cond = interp_val(in, nif->condition.ssa, lane)->b;
            then_active[lane] = cond;
            else_active[lane] = !cond;
         }
         interp_cf_list(in, &nif->then_list, then_active, loop);
         interp_cf_list(in, &nif->else_list, else_active, loop);
         for (unsigned lane = 0; lane < in->num_lanes; ++lane)
            active[lane] = then_active[lane] || else_active[lane];
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *nloop = nir_cf_node_as_loop(node);
         check(!nir_loop_has_continue_construct(nloop),
               "unhandled continue construct");

         struct interp_loop inner = { 0 };
         bool body_active[MAX_LANES];
         memcpy(body_active, active, sizeof(body_active));
         while (interp_any_lane(in, body_active)) {
            interp_cf_list(in, &nloop->body, body_active, &inner);
            for (unsigned lane = 0; lane < in->num_lanes; ++lane) {
               body_active[lane] |= inner.continued[lane];
               inner.continued[lane] = false;
            }
         }
      } else {
         check(false, "unhandled control flow");
      }
   }
}

/* Returns the number of barriers executed. */
static unsigned interp_run(nir_shader *nir, unsigned subgroup_size,
                           struct interp_mem *global)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool active[MAX_LANES];
   struct interp in = {
      .num_lanes = nir_static_workgroup_size(nir),
      .subgroup_size = subgroup_size,
      .global = {
         .name = "global",
         .mem = global,
         .accesses = calloc(1, sizeof(struct interp_accesses)),
         .size = MEM_SIZE,
      },
      .shared = {
         .name = "shared",
         .mem = malloc(sizeof(struct interp_mem)),
         .accesses = calloc(1, sizeof(struct interp_accesses)),
         .size = SHARED_SIZE,
      },
   };

   check(in.num_lanes <= MAX_LANES, "too many lanes");
   memset(active, true, sizeof(active));
   /* Poison, to catch assumptions about the contents of shared memory. */
   memset(in.shared.mem->data, 0xa5, SHARED_SIZE);
   memset(&global->data[SHARED_GLOBAL_BASE], 0xa5,
          MEM_SIZE - SHARED_GLOBAL_BASE);

   nir_index_ssa_defs(impl);
   in.vals = calloc((size_t)impl->ssa_alloc * in.num_lanes *
                       NIR_MAX_VEC_COMPONENTS,
                    sizeof(nir_const_value));
   interp_cf_list(&in, &impl->body, active, NULL);

   free(in.vals);
   free(in.shared.accesses);
   free(in.shared.mem);
   free(in.global.accesses);
   return in.barriers;
}

/*
 * Matrices in memory.
 */

struct mat {
   enum glsl_base_type type;
   enum glsl_cmat_use use;
   unsigned rows, cols;
   bool col_major;
   uint32_t addr; /* Of the first subgroup's matrix. */
   uint32_t stride; /* In bytes. */
   const struct glsl_type *pointee; /* What the shader's pointer points to. */
};

/* Distance between the matrices of consecutive subgroups. */
#define SUBGROUP_STRIDE 0x8000U

static unsigned mat_comp_bytes(const struct mat *m)
{
   return glsl_base_type_bit_size(m->type) / 8;
}

static uint32_t mat_comp_addr(const struct mat *m, unsigned sg, unsigned row,
                              unsigned col)
{
   const unsigned major = m->col_major ? col : row;
   const unsigned minor = m->col_major ? row : col;
   return m->addr + sg * SUBGROUP_STRIDE + major * m->stride +
          minor * mat_comp_bytes(m);
}

static uint32_t mat_get(const struct interp_mem *mem, const struct mat *m,
                        unsigned sg, unsigned row, unsigned col)
{
   uint32_t v = 0;
   memcpy(&v, &mem->data[mat_comp_addr(m, sg, row, col)], mat_comp_bytes(m));
   return v;
}

static void mat_set(struct interp_mem *mem, const struct mat *m, unsigned sg,
                    unsigned row, unsigned col, uint32_t v)
{
   memcpy(&mem->data[mat_comp_addr(m, sg, row, col)], &v, mat_comp_bytes(m));
}

static struct mat make_mat(enum glsl_base_type type, enum glsl_cmat_use use,
                           unsigned rows, unsigned cols, bool col_major,
                           uint32_t addr)
{
   struct mat m = {
      .type = type,
      .use = use,
      .rows = rows,
      .cols = cols,
      .col_major = col_major,
      .addr = addr,
      .pointee = glsl_scalar_type(type),
   };
   /* Leave a gap between lines. */
   m.stride = (col_major ? rows : cols) * mat_comp_bytes(&m) + 16;
   return m;
}

/*
 * Shader construction.
 */

static nir_builder make_builder(pco_ctx *ctx, unsigned wg_size,
                                unsigned subgroup_size)
{
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                     pco_ctx_nir_options(ctx),
                                     "volcanic_coopmat");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_size;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.api_subgroup_size = subgroup_size;
   b.shader->info.min_subgroup_size = subgroup_size;
   b.shader->info.max_subgroup_size = subgroup_size;
   b.shader->info.cs.has_cooperative_matrix = true;
   return b;
}

static nir_deref_instr *mat_var(nir_builder *b, enum glsl_base_type type,
                                enum glsl_cmat_use use, unsigned rows,
                                unsigned cols)
{
   const struct glsl_cmat_description desc = {
      .element_type = type,
      .scope = SCOPE_SUBGROUP,
      .rows = rows,
      .cols = cols,
      .use = use,
   };
   return nir_build_deref_var(
      b, nir_local_variable_create(b->impl, glsl_cmat_type(&desc), "mat"));
}

static nir_def *mat_ptr_offset(nir_builder *b, const struct mat *m,
                               nir_def *offset)
{
   nir_def *sg = nir_load_subgroup_id(b);
   nir_def *base =
      nir_iadd_imm(b, nir_imul_imm(b, sg, SUBGROUP_STRIDE), m->addr);
   nir_def *addr = nir_vec2(b, nir_iadd(b, base, offset), nir_imm_int(b, 0));
   return &nir_build_deref_cast(b, addr, nir_var_mem_global, m->pointee, 0)->def;
}

static nir_def *mat_ptr(nir_builder *b, const struct mat *m)
{
   return mat_ptr_offset(b, m, nir_imm_int(b, 0));
}

static nir_def *mat_stride(nir_builder *b, const struct mat *m)
{
   const unsigned pointee_bytes = glsl_get_bit_size(m->pointee) / 8 *
                                  glsl_get_vector_elements(m->pointee);
   assert(m->stride % pointee_bytes == 0);
   return nir_imm_int(b, m->stride / pointee_bytes);
}

static enum glsl_matrix_layout mat_glsl_layout(const struct mat *m)
{
   return m->col_major ? GLSL_MATRIX_LAYOUT_COLUMN_MAJOR
                       : GLSL_MATRIX_LAYOUT_ROW_MAJOR;
}

static nir_deref_instr *build_load_offset(nir_builder *b, const struct mat *m,
                                          nir_def *offset)
{
   nir_deref_instr *var = mat_var(b, m->type, m->use, m->rows, m->cols);
   nir_cmat_load(b, &var->def, mat_ptr_offset(b, m, offset), mat_stride(b, m),
                 .matrix_layout = mat_glsl_layout(m));
   return var;
}

static nir_deref_instr *build_load(nir_builder *b, const struct mat *m)
{
   return build_load_offset(b, m, nir_imm_int(b, 0));
}

static void build_store(nir_builder *b, const struct mat *m, nir_deref_instr *var)
{
   nir_cmat_store(b, mat_ptr(b, m), &var->def, mat_stride(b, m),
                  .matrix_layout = mat_glsl_layout(m));
}

static unsigned type_signed_mask(enum glsl_base_type type)
{
   return type == GLSL_TYPE_INT8 ? NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                                      NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED
                                 : 0;
}

/* Lowers the shader far enough for the interpreter, either with nothing but
 * the pass under test or with everything that runs before the translation.
 */
static void lower_for_interp(pco_ctx *ctx, nir_shader *nir,
                             unsigned subgroup_size, bool full)
{
   nir_validate_shader(nir, "before lowering");

   if (full) {
      pco_data data = { 0 };
      pco_preprocess_nir(ctx, nir, &data);
      nir_validate_shader(nir, "after pco_preprocess_nir");
      pco_lower_nir(ctx, nir, &data);
      nir_validate_shader(nir, "after pco_lower_nir");
      return;
   }

   bool progress = false;
   NIR_PASS(progress, nir, pco_nir_lower_volcanic_cmat, subgroup_size);
   check(progress, "no progress");
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_2x32bit_global);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
}

/*
 * C + A[0] * B[0] + A[1] * B[1] + ..., with different operands for every
 * multiply.
 */

struct muladd_types {
   const char *name;
   enum glsl_base_type type; /* Of A and B. */
   enum glsl_base_type acc; /* Of C and the result. */
};

/* The driver doesn't advertise FP16 accumulators, but llama.cpp's flash
 * attention uses them all the same.
 */
static const struct muladd_types muladd_types[] = {
   { "f16", GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT },
   { "f16 acc16", GLSL_TYPE_FLOAT16, GLSL_TYPE_FLOAT16 },
   { "s8", GLSL_TYPE_INT8, GLSL_TYPE_INT },
   { "u8", GLSL_TYPE_UINT8, GLSL_TYPE_UINT },
};

struct muladd {
   enum glsl_base_type type;
   struct mat a, b, c, r; /* A and B are the first of MAX_MULTIPLIES each. */
};

#define MAX_MULTIPLIES 3U
#define A_STEP 0x1400U
#define B_STEP 0x600U

/* How the shader goes through the multiplies. */
enum chain {
   CHAIN_STRAIGHT, /* One after the other. */
   CHAIN_LOOP, /* In a loop whose trip count is only known at run time. */
   NUM_CHAINS,
};

/* Where the loop finds its trip count. */
#define TRIP_COUNT_ADDR 0x100U

enum fill {
   FILL_RANDOM,
   FILL_MIN, /* Most negative (or all ones, if unsigned) operands. */
   FILL_MIXED, /* Extremes with alternating signs. */
   NUM_FILLS,
};

static uint32_t rand_u32(void)
{
   static uint64_t state = 0x853c49e6748fea9bULL;
   state = state * 6364136223846793005ULL + 0xda3e39cb94b95bdbULL;
   return state >> 32;
}

static struct muladd make_muladd(const struct muladd_types *types, unsigned m,
                                 unsigned k, unsigned col_major_mask)
{
   const enum glsl_base_type type = types->type;
   const enum glsl_base_type acc = types->acc;
   const struct muladd mm = {
      .type = type,
      .a = make_mat(type, GLSL_CMAT_USE_A, m, k, col_major_mask & 1, 0x20000),
      .b = make_mat(type, GLSL_CMAT_USE_B, k, 16, col_major_mask & 2, 0x24000),
      .c = make_mat(acc, GLSL_CMAT_USE_ACCUMULATOR, m, 16, col_major_mask & 4,
                    0x26000),
      .r = make_mat(acc, GLSL_CMAT_USE_ACCUMULATOR, m, 16, col_major_mask & 8,
                    0x40000),
   };
   assert(mm.a.stride * (mm.a.col_major ? k : m) <= A_STEP);
   assert(mm.b.stride * (mm.b.col_major ? 16 : k) <= B_STEP);
   return mm;
}

/* One of the A or B matrices. */
static struct mat mat_at(struct mat mat, unsigned i)
{
   mat.addr += i * (mat.use == GLSL_CMAT_USE_B ? B_STEP : A_STEP);
   return mat;
}

/* acc += A[i] * B[i] */
static void build_multiply(nir_builder *b, const struct muladd *mm, nir_def *i,
                           nir_deref_instr *acc)
{
   nir_deref_instr *mat_a =
      build_load_offset(b, &mm->a, nir_imul_imm(b, i, A_STEP));
   nir_deref_instr *mat_b =
      build_load_offset(b, &mm->b, nir_imul_imm(b, i, B_STEP));
   nir_deref_instr *res =
      mat_var(b, mm->r.type, mm->r.use, mm->r.rows, mm->r.cols);
   nir_cmat_muladd(b, &res->def, &mat_a->def, &mat_b->def, &acc->def,
                   .cmat_signed_mask = type_signed_mask(mm->type));
   nir_cmat_copy(b, &acc->def, &res->def);
}

static nir_shader *build_muladd(pco_ctx *ctx, const struct muladd *mm,
                                unsigned wg_size, unsigned subgroup_size,
                                unsigned count, enum chain chain)
{
   nir_builder b = make_builder(ctx, wg_size, subgroup_size);
   nir_deref_instr *acc = build_load(&b, &mm->c);

   assert(count <= MAX_MULTIPLIES);
   if (chain == CHAIN_LOOP) {
      nir_def *trips_addr = nir_imm_ivec2(&b, TRIP_COUNT_ADDR, 0);
      nir_def *trips = nir_load_deref(
         &b, nir_build_deref_cast(&b, trips_addr, nir_var_mem_global,
                                  glsl_uint_type(), 0));
      nir_variable *i_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "i");
      nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);

      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *i = nir_load_var(&b, i_var);
         nir_break_if(&b, nir_uge(&b, i, trips));
         /* Re-emit the derefs of the accumulator in the block of their use. */
         build_multiply(&b, mm, i, nir_build_deref_var(&b, acc->var));
         nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1), 1);
      }
      nir_pop_loop(&b, loop);
      acc = nir_build_deref_var(&b, acc->var);
   } else {
      for (unsigned i = 0; i < count; ++i)
         build_multiply(&b, mm, nir_imm_int(&b, i), acc);
   }

   build_store(&b, &mm->r, acc);
   return b.shader;
}

static uint32_t fill_operand(enum glsl_base_type type, enum fill fill,
                             unsigned i)
{
   switch (type) {
   case GLSL_TYPE_FLOAT16: {
      /* Small multiples of 1/4, so that sums are exact in any order. */
      float f = ((int)(rand_u32() % 129) - 64) / 4.0f;
      if (fill == FILL_MIN)
         f = -16.0f;
      else if (fill == FILL_MIXED)
         f = i & 1 ? -16.0f : 15.75f;
      return _mesa_float_to_half(f);
   }
   case GLSL_TYPE_INT8:
      return fill == FILL_MIN     ? 0x80
             : fill == FILL_MIXED ? (i & 1 ? 0x80 : 0x7f)
                                  : rand_u32() & 0xff;
   default:
      return fill == FILL_MIN     ? 0xff
             : fill == FILL_MIXED ? (i & 1 ? 0xff : 0)
                                  : rand_u32() & 0xff;
   }
}

static uint32_t ref_muladd(const struct interp_mem *mem, const struct muladd *mm,
                           unsigned sg, unsigned row, unsigned col,
                           unsigned count)
{
   const bool acc_f16 = mm->c.type == GLSL_TYPE_FLOAT16;
   uint32_t acc = mat_get(mem, &mm->c, sg, row, col);
   for (unsigned i = 0; i < count; ++i) {
      if (acc_f16)
         acc = fui(_mesa_half_to_float(acc));
      const struct mat mat_a = mat_at(mm->a, i);
      const struct mat mat_b = mat_at(mm->b, i);
      for (unsigned k = 0; k < mat_a.cols; ++k) {
         const uint32_t a = mat_get(mem, &mat_a, sg, row, k);
         const uint32_t b = mat_get(mem, &mat_b, sg, k, col);
         if (mm->type == GLSL_TYPE_FLOAT16) {
            acc = fui(uif(acc) + _mesa_half_to_float(a) * _mesa_half_to_float(b));
         } else if (mm->type == GLSL_TYPE_INT8) {
            acc += (uint32_t)((int8_t)a * (int8_t)b);
         } else {
            acc += a * b;
         }
      }
      /* Every multiply rounds its result, but not the sums leading to it. */
      if (acc_f16)
         acc = _mesa_float_to_half(uif(acc));
   }
   return acc;
}

static void fill_muladd(struct interp_mem *mem, const struct muladd *mm,
                        unsigned num_subgroups, unsigned count, enum fill fill)
{
   memset(mem, 0, sizeof(*mem));
   memset(mem->data, 0xc3, SHARED_GLOBAL_BASE);
   memcpy(&mem->data[TRIP_COUNT_ADDR], &count, sizeof(count));

   for (unsigned sg = 0; sg < num_subgroups; ++sg) {
      for (unsigned i = 0; i < count; ++i) {
         const struct mat mat_a = mat_at(mm->a, i);
         const struct mat mat_b = mat_at(mm->b, i);
         for (unsigned r = 0; r < mat_a.rows; ++r) {
            for (unsigned c = 0; c < mat_a.cols; ++c) {
               mat_set(mem, &mat_a, sg, r, c,
                       fill_operand(mm->type, fill, r + c));
            }
         }
         for (unsigned r = 0; r < mat_b.rows; ++r) {
            for (unsigned c = 0; c < mat_b.cols; ++c) {
               mat_set(mem, &mat_b, sg, r, c,
                       fill_operand(mm->type, fill, r * c));
            }
         }
      }
      for (unsigned r = 0; r < mm->c.rows; ++r) {
         for (unsigned c = 0; c < mm->c.cols; ++c) {
            /* Integer accumulators wrap. */
            uint32_t v = rand_u32();
            if (mm->type == GLSL_TYPE_FLOAT16) {
               const float f = (int)(v % 1024) - 512;
               v = mm->c.type == GLSL_TYPE_FLOAT16 ? _mesa_float_to_half(f)
                                                   : fui(f);
            }
            mat_set(mem, &mm->c, sg, r, c, v);
         }
      }
   }
}

static void run_muladd(pco_ctx *ctx, const struct muladd *mm, unsigned wg_size,
                       unsigned subgroup_size, unsigned count, enum chain chain,
                       bool full)
{
   struct interp_mem *mem = malloc(sizeof(*mem));
   struct interp_mem *expected = malloc(sizeof(*expected));
   const unsigned num_subgroups = wg_size / subgroup_size;

   nir_shader *nir =
      build_muladd(ctx, mm, wg_size, subgroup_size, count, chain);
   lower_for_interp(ctx, nir, subgroup_size, full);

   for (enum fill fill = 0; fill < NUM_FILLS; ++fill) {
      fill_muladd(mem, mm, num_subgroups, count, fill);
      memcpy(expected, mem, sizeof(*mem));
      for (unsigned sg = 0; sg < num_subgroups; ++sg) {
         for (unsigned r = 0; r < mm->r.rows; ++r) {
            for (unsigned c = 0; c < mm->r.cols; ++c) {
               mat_set(expected, &mm->r, sg, r, c,
                       ref_muladd(mem, mm, sg, r, c, count));
            }
         }
      }

      const unsigned barriers = interp_run(nir, subgroup_size, mem);
      /* One before the first staging load, one after the last. */
      check(barriers == 2 * count, "%u barriers for %u multiplies", barriers,
            count);

      const unsigned lane_comps = mm->r.rows * mm->r.cols / subgroup_size;
      for (unsigned sg = 0; sg < num_subgroups; ++sg) {
         for (unsigned r = 0; r < mm->r.rows; ++r) {
            for (unsigned c = 0; c < mm->r.cols; ++c) {
               const uint32_t got = mat_get(mem, &mm->r, sg, r, c);
               const uint32_t want = mat_get(expected, &mm->r, sg, r, c);
               check(got == want,
                     "fill %u subgroup %u lane %u [%u][%u]: got 0x%08x, "
                     "expected 0x%08x",
                     fill, sg, (r * mm->r.cols + c) / lane_comps, r, c, got,
                     want);
            }
         }
      }
      /* Neither the inputs nor the padding may have changed. */
      check(!memcmp(mem->data, expected->data, SHARED_GLOBAL_BASE),
            "stray stores");
   }

   ralloc_free(nir);
   free(expected);
   free(mem);
}

static const char *type_name(enum glsl_base_type type)
{
   return type == GLSL_TYPE_FLOAT16 ? "f16"
          : type == GLSL_TYPE_INT8  ? "s8"
                                    : "u8";
}

static void test_muladd_config(pco_ctx *dxt, pco_ctx *cxtp,
                               const struct muladd_types *types, unsigned m,
                               unsigned k)
{
   /* Every combination of row- and column-major operands. */
   for (unsigned layouts = 0; layouts < 16; ++layouts) {
      const struct muladd mm = make_muladd(types, m, k, layouts);
      set_test_name("muladd %s %ux16x%u layouts 0x%x", types->name, m, k,
                    layouts);
      run_muladd(dxt, &mm, 128, 128, 1, CHAIN_STRAIGHT, false);
      /* The driver splits subword stores into atomics, which the interpreter
       * doesn't implement.
       */
      if (mm.r.type == GLSL_TYPE_FLOAT16 && mm.r.col_major)
         continue;
      run_muladd(dxt, &mm, 128, 128, 1, CHAIN_STRAIGHT, true);
      run_muladd(cxtp, &mm, 128, 128, 1, CHAIN_STRAIGHT, true);
   }

   struct muladd mm = make_muladd(types, m, k, 0);
   set_test_name("muladd %s %ux16x%u", types->name, m, k);
   /* Several subgroups per workgroup must not share a staging area. */
   run_muladd(dxt, &mm, 256, 128, 1, CHAIN_STRAIGHT, false);
   run_muladd(dxt, &mm, 256, 128, 1, CHAIN_STRAIGHT, true);
   /* VkPipelineShaderStageRequiredSubgroupSizeCreateInfo. */
   run_muladd(dxt, &mm, 128, 64, 1, CHAIN_STRAIGHT, false);
   run_muladd(dxt, &mm, 128, 32, 1, CHAIN_STRAIGHT, false);
   run_muladd(dxt, &mm, 64, 64, 1, CHAIN_STRAIGHT, true);
   run_muladd(dxt, &mm, 32, 32, 1, CHAIN_STRAIGHT, true);

   /* The next multiply reuses the staging area for other operands. */
   for (enum chain chain = 0; chain < NUM_CHAINS; ++chain) {
      set_test_name("muladd %s %ux16x%u %s", types->name, m, k,
                    chain == CHAIN_LOOP ? "loop" : "chain");
      run_muladd(dxt, &mm, 128, 128, MAX_MULTIPLIES, chain, false);
      run_muladd(dxt, &mm, 128, 128, MAX_MULTIPLIES, chain, true);
      run_muladd(dxt, &mm, 256, 128, MAX_MULTIPLIES, chain, true);
      run_muladd(cxtp, &mm, 128, 128, MAX_MULTIPLIES, chain, true);
   }

   /* The stride is in units of the pointed-to type. */
   set_test_name("muladd %s %ux16x%u uvec4 pointers", types->name, m, k);
   mm.a.pointee = glsl_uvec4_type();
   mm.b.pointee = glsl_uvec4_type();
   mm.c.pointee = glsl_uint_type();
   mm.r.pointee = glsl_uvec4_type();
   run_muladd(dxt, &mm, 128, 128, 1, CHAIN_STRAIGHT, false);
}

static void test_muladd(pco_ctx *dxt, pco_ctx *cxtp)
{
   for (unsigned t = 0; t < ARRAY_SIZE(muladd_types); ++t) {
      for (unsigned m = 16; m <= 64; m *= 4) {
         for (unsigned k = 16; k <= 32; k *= 2)
            test_muladd_config(dxt, cxtp, &muladd_types[t], m, k);
      }
   }
   printf("  A * B + C matches the reference\n");
}

/*
 * Everything but multiplies.
 */

static void test_elementwise(pco_ctx *ctx, unsigned rows, unsigned subgroup_size,
                             bool full)
{
   set_test_name("elementwise %ux16 subgroup %u%s", rows,
                 subgroup_size, full ? " full" : "");

   const struct mat src = make_mat(GLSL_TYPE_INT, GLSL_CMAT_USE_ACCUMULATOR,
                                   rows, 16, false, 0x20000);
   const struct mat dst = make_mat(GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR,
                                   rows, 16, true, 0x40000);
   const struct mat ins = make_mat(GLSL_TYPE_INT, GLSL_CMAT_USE_ACCUMULATOR,
                                   rows, 16, false, 0x42000);
   nir_builder b = make_builder(ctx, subgroup_size, subgroup_size);

   /* float(-(src + 5) * 3) */
   nir_deref_instr *x = build_load(&b, &src);
   nir_deref_instr *five = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_construct(&b, &five->def, nir_imm_int(&b, 5));
   nir_deref_instr *sum = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_binary_op(&b, &sum->def, &x->def, &five->def, .alu_op = nir_op_iadd);
   nir_deref_instr *neg = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_unary_op(&b, &neg->def, &sum->def, .alu_op = nir_op_ineg);
   nir_deref_instr *mul = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_scalar_op(&b, &mul->def, &neg->def, nir_imm_int(&b, 3),
                      .alu_op = nir_op_imul);
   nir_deref_instr *copy = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_copy(&b, &copy->def, &mul->def);
   nir_deref_instr *cvt = mat_var(&b, dst.type, dst.use, rows, 16);
   nir_cmat_convert(&b, &cvt->def, &copy->def,
                    .cmat_signed_mask = NIR_CMAT_A_SIGNED);
   build_store(&b, &dst, cvt);

   /* Each lane changes one of its components, src[i] = src[i] + length. */
   nir_def *len =
      nir_cmat_length(&b, .cmat_desc = *glsl_get_cmat_description(x->type));
   nir_def *idx = nir_umod(&b, nir_load_subgroup_invocation(&b), len);
   nir_def *val = nir_cmat_extract(&b, 32, &x->def, idx);
   nir_deref_instr *res = mat_var(&b, src.type, src.use, rows, 16);
   nir_cmat_insert(&b, &res->def, nir_iadd(&b, val, len), &x->def, idx);
   build_store(&b, &ins, res);

   nir_shader *nir = b.shader;
   lower_for_interp(ctx, nir, subgroup_size, full);

   struct interp_mem *mem = calloc(1, sizeof(*mem));
   for (unsigned r = 0; r < rows; ++r) {
      for (unsigned c = 0; c < 16; ++c)
         mat_set(mem, &src, 0, r, c, (int)(rand_u32() % 20001) - 10000);
   }
   check(interp_run(nir, subgroup_size, mem) == 0, "unexpected barrier");

   const unsigned expect_len = rows * 16 / subgroup_size;
   unsigned changed = 0;
   for (unsigned r = 0; r < rows; ++r) {
      for (unsigned c = 0; c < 16; ++c) {
         const int32_t v = mat_get(mem, &src, 0, r, c);
         check(uif(mat_get(mem, &dst, 0, r, c)) == (float)(-(v + 5) * 3),
               "wrong component [%u][%u]", r, c);
         const uint32_t delta = mat_get(mem, &ins, 0, r, c) - (uint32_t)v;
         check(delta == 0 || delta == expect_len, "wrong insert [%u][%u]", r, c);
         changed += delta != 0;
      }
   }
   check(changed == subgroup_size, "%u components inserted", changed);

   free(mem);
   ralloc_free(nir);
}

/* Subword components, and changes of component type. */
static void test_subword(pco_ctx *ctx, enum glsl_base_type type, unsigned rows,
                         enum glsl_cmat_use use, bool full)
{
   set_test_name("subword %s %ux16 use %u%s", type_name(type),
                 rows, use, full ? " full" : "");

   const enum glsl_base_type wide =
      type == GLSL_TYPE_FLOAT16 ? GLSL_TYPE_FLOAT : GLSL_TYPE_INT;
   const struct mat src = make_mat(type, use, rows, 16, false, 0x20000);
   const struct mat dst = make_mat(wide, use, rows, 16, false, 0x40000);
   nir_builder b = make_builder(ctx, 128, 128);

   nir_deref_instr *x = build_load(&b, &src);
   nir_def *len =
      nir_cmat_length(&b, .cmat_desc = *glsl_get_cmat_description(x->type));
   nir_def *idx = nir_umod(&b, nir_load_subgroup_invocation(&b), len);
   nir_def *val =
      nir_cmat_extract(&b, glsl_base_type_bit_size(type), &x->def, idx);
   nir_deref_instr *res = mat_var(&b, type, use, rows, 16);
   nir_cmat_insert(&b, &res->def,
                   type == GLSL_TYPE_FLOAT16 ? nir_fneg(&b, val)
                                             : nir_ineg(&b, val),
                   &x->def, idx);
   nir_deref_instr *cvt = mat_var(&b, wide, use, rows, 16);
   nir_cmat_convert(&b, &cvt->def, &res->def,
                    .cmat_signed_mask = type == GLSL_TYPE_FLOAT16
                                           ? 0
                                           : NIR_CMAT_A_SIGNED |
                                                NIR_CMAT_RESULT_SIGNED);
   build_store(&b, &dst, cvt);

   nir_shader *nir = b.shader;
   lower_for_interp(ctx, nir, 128, full);

   struct interp_mem *mem = calloc(1, sizeof(*mem));
   for (unsigned r = 0; r < rows; ++r) {
      for (unsigned c = 0; c < 16; ++c) {
         mat_set(mem, &src, 0, r, c,
                 type == GLSL_TYPE_FLOAT16
                    ? _mesa_float_to_half(1 + (int)(rand_u32() % 100))
                    : 1 + rand_u32() % 100);
      }
   }
   check(interp_run(nir, 128, mem) == 0, "unexpected barrier");

   unsigned negated = 0;
   for (unsigned r = 0; r < rows; ++r) {
      for (unsigned c = 0; c < 16; ++c) {
         const uint32_t s = mat_get(mem, &src, 0, r, c);
         const uint32_t d = mat_get(mem, &dst, 0, r, c);
         const float want =
            type == GLSL_TYPE_FLOAT16 ? _mesa_half_to_float(s) : (int8_t)s;
         const float got = type == GLSL_TYPE_FLOAT16 ? uif(d) : (int32_t)d;
         check(got == want || got == -want, "wrong component [%u][%u]", r, c);
         negated += got == -want;
      }
   }
   check(negated == 128, "%u components inserted", negated);

   free(mem);
   ralloc_free(nir);
}

static void test_transpose(pco_ctx *ctx, enum glsl_base_type type,
                           enum glsl_cmat_use src_use, enum glsl_cmat_use dst_use,
                           unsigned subgroup_size, unsigned count, bool full)
{
   set_test_name("transpose type %u use %u -> %u subgroup %u x%u%s", type,
                 src_use, dst_use, subgroup_size, count, full ? " full" : "");
   /* Only an odd number of transposes is one. */
   assert(count % 2 == 1 && (count == 1 || src_use == dst_use));

   const struct mat src = make_mat(type, src_use, 16, 16, false, 0x20000);
   /* Store along the lines of the destination. */
   const struct mat dst = make_mat(type, dst_use, 16, 16,
                                   dst_use == GLSL_CMAT_USE_B, 0x40000);
   nir_builder b = make_builder(ctx, subgroup_size, subgroup_size);
   nir_deref_instr *x = build_load(&b, &src);
   for (unsigned i = 0; i < count; ++i) {
      nir_deref_instr *res = mat_var(&b, type, dst_use, 16, 16);
      nir_cmat_transpose(&b, &res->def, &x->def);
      x = res;
   }
   build_store(&b, &dst, x);

   nir_shader *nir = b.shader;
   lower_for_interp(ctx, nir, subgroup_size, full);

   struct interp_mem *mem = calloc(1, sizeof(*mem));
   for (unsigned r = 0; r < 16; ++r) {
      for (unsigned c = 0; c < 16; ++c)
         mat_set(mem, &src, 0, r, c, rand_u32());
   }
   const bool moves =
      (src_use == GLSL_CMAT_USE_B) == (dst_use == GLSL_CMAT_USE_B);
   check(interp_run(nir, subgroup_size, mem) == (moves ? 2 * count : 0),
         "wrong barrier count");
   for (unsigned r = 0; r < 16; ++r) {
      for (unsigned c = 0; c < 16; ++c) {
         check(mat_get(mem, &dst, 0, c, r) == mat_get(mem, &src, 0, r, c),
               "wrong component [%u][%u]", r, c);
      }
   }

   free(mem);
   ralloc_free(nir);
}

static void test_other_ops(pco_ctx *dxt)
{
   for (unsigned full = 0; full < 2; ++full) {
      for (unsigned rows = 16; rows <= 64; rows *= 4) {
         for (unsigned sg = 32; sg <= 128; sg *= 2)
            test_elementwise(dxt, rows, sg, full);
         test_subword(dxt, GLSL_TYPE_FLOAT16, rows, GLSL_CMAT_USE_A, full);
         test_subword(dxt, GLSL_TYPE_INT8, rows, GLSL_CMAT_USE_A, full);
         test_subword(dxt, GLSL_TYPE_FLOAT16, 16, GLSL_CMAT_USE_B, full);
         test_subword(dxt, GLSL_TYPE_INT8, 16, GLSL_CMAT_USE_B, full);
      }

      for (unsigned sg = 32; sg <= 128; sg *= 2) {
         /* Later transposes reuse the staging area of the first. */
         for (unsigned count = 1; count <= 3; count += 2) {
            test_transpose(dxt, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR,
                           GLSL_CMAT_USE_ACCUMULATOR, sg, count, full);
         }
      }
   }
   /* The driver splits some of these stores into atomics, which the interpreter
    * doesn't implement.
    */
   for (unsigned sg = 32; sg <= 128; sg *= 2) {
      test_transpose(dxt, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, sg,
                     1, false);
      test_transpose(dxt, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_B, GLSL_CMAT_USE_A, sg,
                     1, false);
      test_transpose(dxt, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A, GLSL_CMAT_USE_A, sg,
                     3, false);
      test_transpose(dxt, GLSL_TYPE_INT8, GLSL_CMAT_USE_A, GLSL_CMAT_USE_A, sg,
                     3, false);
      test_transpose(dxt, GLSL_TYPE_INT8, GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, sg,
                     1, false);
   }
   printf("  other operations match the reference\n");
}

/*
 * Volcanic code.
 */

struct code_stats {
   unsigned packets;
   unsigned temps;
   unsigned spilled_temps;
   unsigned dot8;
   unsigned fmad;
   unsigned fmad_dot2;
};

/* Removes the barrier that follows the last staging load of a shader with a
 * single multiply.
 */
static void remove_last_barrier(nir_shader *nir)
{
   nir_foreach_block_reverse (block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr_reverse (instr, block) {
         if (interp_is_barrier(instr)) {
            nir_instr_remove(instr);
            return;
         }
      }
   }
   check(false, "no barrier to remove");
}

static struct code_stats compile(pco_ctx *ctx, nir_shader *nir,
                                 bool last_barrier)
{
   void *mem_ctx = ralloc_context(NULL);
   pco_data data = { 0 };

   pco_preprocess_nir(ctx, nir, &data);
   if (!last_barrier)
      remove_last_barrier(nir);
   pco_lower_nir(ctx, nir, &data);
   pco_postprocess_nir(ctx, nir, &data);
   nir_validate_shader(nir, "after pco_postprocess_nir");

   /* Stand in for the driver's register assignment. */
   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
      data.common.sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] =
         (pco_range){ .start = 0, .count = 1 };
      data.common.vtxins = 1;
   }
   if (data.cs.global_shmem) {
      data.cs.shmem = (pco_range){ .start = 8, .count = 2 };
      data.common.shareds = 10;
   } else {
      const unsigned dwords = DIV_ROUND_UP(nir->info.shared_size, 4U);
      data.cs.shmem = (pco_range){ .start = 0, .count = dwords };
      data.common.coeffs = dwords;
   }
   for (unsigned i = 0; i < 3; ++i)
      data.cs.workgroup_size[i] = nir->info.workgroup_size[i];

   pco_shader *shader = pco_trans_nir(ctx, nir, &data, mem_ctx);
   check(shader, "translation failed");
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   check(pco_shader_encode_status(shader) == PCO_ENCODE_STATUS_OK,
         "encoding failed");

   struct code_stats stats = {
      .temps = shader->data.common.temps,
      .spilled_temps = shader->data.common.spilled_temps,
   };
   const uint32_t *words = pco_shader_binary_data(shader);
   const unsigned count = pco_shader_binary_size(shader) / sizeof(*words);
   for (unsigned i = 0, len; i < count; i += len) {
      struct pco_volcanic_fop fop;

      len = pco_volcanic_packet_len(words + i, count - i);
      check(len && len <= count - i, "bad packet at %u", i);
      stats.packets++;

      if (pco_volcanic_classify_w0(words[i]) == PCO_VOLCANIC_FAM_DOT8) {
         stats.dot8++;
      } else if (pco_volcanic_decode_fop(words + i, len, &fop, NULL) &&
                 fop.op == PCO_VOLCANIC_FOP_FMAD) {
         stats.fmad++;
         stats.fmad_dot2 += fop.dst0_fmt == PCO_VOLCANIC_FOP_FMT_F32 &&
                            fop.src0_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                            fop.src1_fmt == PCO_VOLCANIC_FOP_FMT_F16X2 &&
                            fop.src2_fmt == PCO_VOLCANIC_FOP_FMT_F32;
      }
   }

   ralloc_free(mem_ctx);
   return stats;
}

/* Compiles the same shader without packed dot products, everything else being
 * equal: neither FOP.FMAD with F16X2 operands nor DOT8.
 */
static struct code_stats compile_scalar(pco_ctx *ctx, nir_shader *nir)
{
   nir_shader_compiler_options options = *nir->options;
   options.has_udot_4x8 = false;
   options.has_sdot_4x8 = false;
   nir->options = &options;

   setenv("PVR_VOLCANIC_FMAD_DOT2", "0", 1);
   const struct code_stats stats = compile(ctx, nir, true);
   unsetenv("PVR_VOLCANIC_FMAD_DOT2");
   return stats;
}

/* The shaders to check the code of, and the most registers each may take: the
 * more it takes, the fewer workgroups run at a time.
 */
static const struct {
   const char *name;
   enum chain chain;
   unsigned multiplies; /* In the code. */
   unsigned max_temps;
} code_variants[] = {
   { "once", CHAIN_STRAIGHT, 1, 72 },
   { "chain", CHAIN_STRAIGHT, MAX_MULTIPLIES, 96 },
   { "loop", CHAIN_LOOP, 1, 72 },
};

static void test_code_config(pco_ctx *ctx, const char *core,
                             const struct muladd_types *types, unsigned m,
                             unsigned k)
{
   const enum glsl_base_type type = types->type;
   set_test_name("code %-4s %s %ux16x%u", core, types->name, m, k);
   /* Everything contiguous in memory: A and C by row, B by column. */
   const struct muladd mm = make_muladd(types, m, k, 0x2);
   /* The bias of signed operands only pays off with DOT8, so compare them with
    * unsigned scalar code, too.
    */
   static const struct muladd_types u8 = { "u8", GLSL_TYPE_UINT8,
                                           GLSL_TYPE_UINT };
   const struct muladd ref =
      make_muladd(type == GLSL_TYPE_INT8 ? &u8 : types, m, k, 0x2);
   const struct code_stats scalar = compile_scalar(
      ctx, build_muladd(ctx, &ref, 128, 128, 1, CHAIN_STRAIGHT));
   check(!scalar.dot8 && !scalar.fmad_dot2, "scalar code isn't scalar");

   /* K products for each of the lane's result components. */
   const unsigned comps = m * 16 / 128;
   const unsigned macs = comps * k;
   const unsigned want_dot2 = type == GLSL_TYPE_FLOAT16 ? macs / 2 : 0;
   /* Signed operands add the byte sums of a row and each column. */
   const unsigned want_dot8 = type == GLSL_TYPE_FLOAT16 ? 0
                              : type == GLSL_TYPE_INT8
                                 ? macs / 4 + (1 + comps) * k / 4
                                 : macs / 4;

   printf("  %-29s %3u dot2 %3u DOT8, packets/temps:", test_name, want_dot2,
          want_dot8);
   for (unsigned v = 0; v < ARRAY_SIZE(code_variants); ++v) {
      const char *name = code_variants[v].name;
      const enum chain chain = code_variants[v].chain;
      const unsigned n = code_variants[v].multiplies;
      const struct code_stats code =
         compile(ctx, build_muladd(ctx, &mm, 128, 128, n, chain), true);

      check(code.fmad_dot2 == n * want_dot2 && code.fmad == n * want_dot2,
            "%s: %u dot2 of %u FMADs, expected %u", name, code.fmad_dot2,
            code.fmad, n * want_dot2);
      check(code.dot8 == n * want_dot8, "%s: %u DOT8s, expected %u", name,
            code.dot8, n * want_dot8);
      check(!code.spilled_temps && code.temps <= code_variants[v].max_temps,
            "%s: %u temps, %u spilled", name, code.temps, code.spilled_temps);
      printf(" %s %4u/%2u", name, code.packets, code.temps);

      if (n == 1) {
         /* The loads have already waited for their data. */
         const struct code_stats unordered = compile(
            ctx, build_muladd(ctx, &mm, 128, 128, n, chain), false);
         check(code.packets == unordered.packets,
               "%s: %u packets, %u without a barrier after the loads", name,
               code.packets, unordered.packets);
      }
      if (n == 1 && chain == CHAIN_STRAIGHT) {
         check(code.packets < scalar.packets, "%u packets, scalar takes %u",
               code.packets, scalar.packets);
      }
   }
   printf(", scalar %u\n", scalar.packets);

   /* Other layouts and several subgroups must at least compile. */
   const struct muladd swapped = make_muladd(types, m, k, 0xd);
   compile(ctx, build_muladd(ctx, &swapped, 128, 128, 2, CHAIN_STRAIGHT), true);
   compile(ctx, build_muladd(ctx, &mm, 256, 128, 1, CHAIN_STRAIGHT), true);
   compile(ctx, build_muladd(ctx, &swapped, 256, 128, 1, CHAIN_STRAIGHT), true);
}

static void test_code(pco_ctx *ctx, const char *core)
{
   for (unsigned t = 0; t < ARRAY_SIZE(muladd_types); ++t) {
      for (unsigned m = 16; m <= 64; m *= 4) {
         for (unsigned k = 16; k <= 32; k *= 2)
            test_code_config(ctx, core, &muladd_types[t], m, k);
      }
   }
}

int main(void)
{
   struct pvr_device_info dxt_info = { 0 };
   struct pvr_device_info cxtp_info = { 0 };
   const struct pvr_device_runtime_info runtime_info = {
      .cdm_max_local_mem_size_regs = 4096U,
   };

   glsl_type_singleton_init_or_ref();
   check(!pvr_device_info_init(&dxt_info, DXT_BVNC), "DXT device info");
   check(!pvr_device_info_init(&cxtp_info, CXTP_BVNC), "CXTP device info");
   pco_ctx *dxt = pco_ctx_create(&dxt_info, &runtime_info, NULL);
   pco_ctx *cxtp = pco_ctx_create(&cxtp_info, &runtime_info, NULL);

   test_muladd(dxt, cxtp);
   test_other_ops(dxt);
   test_code(dxt, "DXT");
   test_code(cxtp, "CXTP");

   ralloc_free(cxtp);
   ralloc_free(dxt);
   glsl_type_singleton_decref();
   printf("PASS: pvr_volcanic_coopmat\n");
   return 0;
}
