/*
 * Copyright © 2025 Imagination Technologies Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __pvr_address_type
#define __pvr_address_type uint64_t
#define __pvr_get_address(addr) addr
#define __pvr_make_address(addr) addr
#endif /* __pvr_address_type */

#include "csbgen/rogue/texstate.h"
#include "csbgen/volcanic/texstate.h"
#include "libcl.h"
#include "util/u_math.h"


uint
usclib_tex_state_levels(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.num_mip_levels;
}

uint
usclib_tex_state_samples(uint4 tex_state)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct);

   return 1 << texstate_image_struct.smpcnt;
}

uint2
usclib_tex_state_address(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   uint64_t addr = texstate_image_struct.texaddr;

   return (uint2)(addr & 0xffffffff, addr >> 32);
}

uint
usclib_tex_state_array_max(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.depth;
}

uint3
usclib_tex_state_size(uint4 tex_state, uint num_comps, enum glsl_sampler_dim dim, bool is_array, bool is_image, uint lod)
{
   uint32_t texstate_image_word0[] = {tex_state.x, tex_state.y};
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD0 texstate_image_struct0;
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct1;

   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(texstate_image_word0, &texstate_image_struct0);
   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct1);

   lod += texstate_image_struct1.baselevel;

   uint3 size_comps = (uint3)(texstate_image_struct0.width + 1,
                              texstate_image_struct0.height + 1,
                              texstate_image_struct1.depth + 1);

   if (is_array)
      --num_comps;

   for (unsigned u = 0; u < num_comps; ++u)
      size_comps[u] = MAX2(size_comps[u] >> lod, 1);

   if (is_array) {
      if (dim == GLSL_SAMPLER_DIM_1D)
         size_comps.y = size_comps.z;
      else if (dim == GLSL_SAMPLER_DIM_CUBE && is_image)
         size_comps.z /= 6;
   }

   return size_comps;
}

uint
usclib_tex_state_base_level(uint4 tex_state)
{
   uint32_t texstate_image_word1[] = {tex_state.z, tex_state.w};
   struct ROGUE_TEXSTATE_IMAGE_WORD1 texstate_image_struct;

   ROGUE_TEXSTATE_IMAGE_WORD1_unpack(texstate_image_word1, &texstate_image_struct);

   return texstate_image_struct.baselevel;
}

bool
usclib_smp_state_mipfilter(uint4 smp_state)
{
   uint32_t texstate_sampler_word0[] = {smp_state.x, smp_state.y};
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 texstate_sampler_struct;

   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(texstate_sampler_word0, &texstate_sampler_struct);

   return texstate_sampler_struct.mipfilter;
}

float
usclib_tex_lod_dval_post_clamp_resource_to_view_space(uint4 tex_state, uint4 smp_state, float lod_dval_post_clamp)
{
   lod_dval_post_clamp -= (float)usclib_tex_state_base_level(tex_state);
   if (!usclib_smp_state_mipfilter(smp_state))
      lod_dval_post_clamp = floor(lod_dval_post_clamp + 0.5f);

   return MAX2(lod_dval_post_clamp, 0.0f);
}

uint32_t
usclib_twiddle2d(uint2 coords, uint2 size)
{
   /* Round the dimensions up to be a power of two. */
   size.x = util_next_power_of_two(size.x);
   size.y = util_next_power_of_two(size.y);

   /* Shift the coords right by the number of common bits.
    * The coords with the smaller dimension will end up as zero.
    */
   uint common_bits = nir_ufind_msb(MIN2(size.x, size.y));
   uint32_t remaining = ((coords.x >> common_bits) | (coords.y >> common_bits));

   /* Interleave the common parts of the coords. */
   uint32_t common_mask = (1u << common_bits) - 1u;
   uint32_t common = nir_interleave(coords.y & common_mask, coords.x & common_mask);

   /* Insert the remaining parts of the coords above the common interleaved
    * parts.
    */
   return nir_bitfield_insert(common, remaining, common_bits * 2u, 32u - common_bits);
}

uint32_t
usclib_volcanic_image_offset2d(uint2 coords, uint2 size, uint4 tex_state)
{
   uint32_t word0[] = { tex_state.x, tex_state.y };
   uint32_t word1[] = { tex_state.z, tex_state.w };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 image;
   struct VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1 linear;
   VOLCANIC_TEXSTATE_IMAGE_WORD0_unpack(word0, &image);
   VOLCANIC_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(word1, &linear);

   if (image.textype == VOLCANIC_TEXSTATE_TEXTYPE_STRIDE)
      return coords.y * (linear.stride + 1u) + coords.x;

   size.x = util_next_power_of_two(size.x);
   size.y = util_next_power_of_two(size.y);

   uint common_bits = nir_ufind_msb(MIN2(size.x, size.y));
   uint32_t remaining = ((coords.x >> common_bits) | (coords.y >> common_bits));

   /* Volcanic has no Rogue SHUFFLE encoding. Spread the low bits of each
    * coordinate into even positions, then merge in TPU order (X first).
    * At most 14 bits per axis are needed for a 16384-wide image.
    */
   uint2 bits = coords & ((1u << common_bits) - 1u);
   bits = (bits | (bits << 8)) & 0x00ff00ffu;
   bits = (bits | (bits << 4)) & 0x0f0f0f0fu;
   bits = (bits | (bits << 2)) & 0x33333333u;
   bits = (bits | (bits << 1)) & 0x55555555u;
   return bits.x | (bits.y << 1) | (remaining << (2u * common_bits));
}

/* TODO: this can probably be optimized with nir_interleave. */
uint32_t
usclib_twiddle3d(uint3 coords, uint3 size)
{
   uint32_t width = nir_umax(size.x, 4);
   width = util_next_power_of_two(width);

   uint32_t height = nir_umax(size.y, 4);
   height = util_next_power_of_two(height);

   uint32_t depth = nir_umax(size.z, 4);
   depth = util_next_power_of_two(depth);

   /* Get to the inner 4x4 cube. */
   width /= 4;
   height /= 4;
   depth /= 4;

   uint32_t cx = coords.x / 4;
   uint32_t cy = coords.y / 4;
   uint32_t cz = coords.z / 4;
   uint32_t shift = 0;
   uint32_t cubeoffset = 0;
   uint32_t i = 0;

   while (width > 1 || height > 1 || depth > 1) {
      uint32_t b1, b2, b3;

      if (height > 1) {
         b2 = ((cy & (1 << i)) >> i);
         cubeoffset |= (b2 << shift);
         shift++;
         height >>= 1;
      }

      if (width > 1) {
         b1 = ((cx & (1 << i)) >> i);
         cubeoffset |= (b1 << shift);
         shift++;
         width >>= 1;
      }

      if (depth > 1) {
         b3 = ((cz & (1 << i)) >> i);
         cubeoffset |= (b3 << shift);
         shift++;
         depth >>= 1;
      }

      ++i;
    }

    cubeoffset *= 4 * 4 * 4;

    /* Get to slice. */
    cubeoffset += 4 * 4 * (coords.z % 4);

    /* Twiddle within slice. */
    uint32_t r = (coords.y & 1) | ((coords.x & 1) << 1) | (((coords.y & 2) >> 1) << 2) | (((coords.x & 2) >> 1) << 3);

    return cubeoffset + r;
}

/*
 * Volcanic texture/sampler state unpack helpers backed by verified
 * src/imagination/csbgen/volcanic/texstate.xml (IMAGE_WORD0/1/2, SAMPLER_WORD0).
 */

uint
usclib_volcanic_tex_state_levels(uint2 tex_word2)
{
   uint32_t word2[] = { tex_word2.x, tex_word2.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 image_struct2;

   VOLCANIC_TEXSTATE_IMAGE_WORD2_unpack(word2, &image_struct2);

   return image_struct2.num_mip_levels;
}

uint
usclib_volcanic_tex_state_samples(uint2 tex_word2)
{
   uint32_t word2[] = { tex_word2.x, tex_word2.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 image_struct2;

   VOLCANIC_TEXSTATE_IMAGE_WORD2_unpack(word2, &image_struct2);

   return 1u << image_struct2.smpcnt;
}

uint2
usclib_volcanic_tex_state_address(uint2 tex_word1)
{
   uint32_t word1[] = { tex_word1.x, tex_word1.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 image_struct1;

   VOLCANIC_TEXSTATE_IMAGE_WORD1_unpack(word1, &image_struct1);

   uint64_t addr = image_struct1.texaddr | ((uint64_t)image_struct1.texaddr_top << 47);

   return (uint2)(addr & 0xffffffff, addr >> 32);
}

uint
usclib_volcanic_tex_state_array_max(uint2 tex_word1)
{
   uint32_t word1[] = { tex_word1.x, tex_word1.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 image_struct1;

   VOLCANIC_TEXSTATE_IMAGE_WORD1_unpack(word1, &image_struct1);

   return image_struct1.depth;
}

uint
usclib_volcanic_tex_state_base_level(uint2 tex_word2)
{
   uint32_t word2[] = { tex_word2.x, tex_word2.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 image_struct2;

   VOLCANIC_TEXSTATE_IMAGE_WORD2_unpack(word2, &image_struct2);

   return image_struct2.baselevel;
}

uint3
usclib_volcanic_tex_state_size(uint2 tex_word0,
                               uint2 tex_word1,
                               uint2 tex_word2,
                               uint num_comps,
                               enum glsl_sampler_dim dim,
                               bool is_array,
                               bool is_image,
                               uint lod)
{
   uint32_t word0[] = { tex_word0.x, tex_word0.y };
   uint32_t word1[] = { tex_word1.x, tex_word1.y };
   uint32_t word2[] = { tex_word2.x, tex_word2.y };
   struct VOLCANIC_TEXSTATE_IMAGE_WORD0 image_struct0;
   struct VOLCANIC_TEXSTATE_IMAGE_WORD1 image_struct1;
   struct VOLCANIC_TEXSTATE_IMAGE_WORD2 image_struct2;

   VOLCANIC_TEXSTATE_IMAGE_WORD0_unpack(word0, &image_struct0);
   VOLCANIC_TEXSTATE_IMAGE_WORD1_unpack(word1, &image_struct1);
   VOLCANIC_TEXSTATE_IMAGE_WORD2_unpack(word2, &image_struct2);

   lod += image_struct2.baselevel;

   uint3 size_comps = (uint3)(image_struct0.width + 1,
                              image_struct0.height + 1,
                              image_struct1.depth + 1);

   if (is_array)
      --num_comps;

   for (unsigned u = 0; u < num_comps; ++u)
      size_comps[u] = MAX2(size_comps[u] >> lod, 1);

   if (is_array) {
      if (dim == GLSL_SAMPLER_DIM_1D)
         size_comps.y = size_comps.z;
      else if (dim == GLSL_SAMPLER_DIM_CUBE && is_image)
         size_comps.z /= 6;
   }

   return size_comps;
}

bool
usclib_volcanic_smp_state_mipfilter(uint2 smp_word0)
{
   uint32_t word0[] = { smp_word0.x, smp_word0.y };
   struct VOLCANIC_TEXSTATE_SAMPLER_WORD0 sampler_struct0;

   VOLCANIC_TEXSTATE_SAMPLER_WORD0_unpack(word0, &sampler_struct0);

   return sampler_struct0.mipfilter;
}
