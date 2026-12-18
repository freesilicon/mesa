/* SPDX-License-Identifier: MIT */

#ifndef PVR_VOLCANIC_TESS_GRID_H
#define PVR_VOLCANIC_TESS_GRID_H

#include "pvr_volcanic_private.h"

/* For equal-spaced filled quads only. Never infer a regular grid from the
 * counts alone: different outer factors can have the same sum. Leave culling
 * and rounding to pass 1, and send nonintegral levels to the generator.
 */
static inline unsigned
pvr_tess_regular_level(const struct pvr_volcanic_tess_patch_desc *desc)
{
   const float f = uif(desc->outer[0]);
   if (!(f >= 2 && f <= 64) || (unsigned)f != f)
      return 0;
   const unsigned n = f;
   if (desc->vtx_count != (n + 1) * (n + 1) || desc->idx_count != 6 * n * n)
      return 0;
   for (unsigned i = 1; i < 4; i++) {
      if (desc->outer[i] != desc->outer[0])
         return 0;
   }
   return desc->inner[0] == desc->outer[0] && desc->inner[1] == desc->outer[0] ? n : 0;
}

/* Try short repeating blocks only. A miss just uses the full sequence. */
static inline unsigned
pvr_tess_regular_period(const uint8_t *levels, unsigned count)
{
   assert(count);
   for (unsigned n = 1; n <= 8 && n <= count / 2; n++) {
      if (count % n == 0 && !memcmp(levels, levels + n, count - n))
         return n;
   }
   return count;
}

struct pvr_tess_grid {
   uint16_t *indices;
   unsigned level;
   unsigned base;
   bool swap;
};

/* Traverse four rows at a time to keep adjacent cells in the post-transform
 * cache. Each cell has one triangle with two left vertices and one with two
 * right vertices, regardless of its diagonal. Keep each triple intact and
 * never reorder across patches. GS and XFB do not use this path.
 */
static inline void
pvr_tess_triangle(const struct pvr_tess_grid *grid, unsigned a, unsigned b, unsigned c)
{
   const unsigned n = grid->level, edge = n + 1;
   const unsigned x = MIN3(a % edge, b % edge, c % edge);
   const unsigned y = MIN3(a, b, c) / edge;
   const unsigned row = y & ~3u;
   const unsigned cell = row * n + x * MIN2(4U, n - row) + (y - row);
   const unsigned side = a % edge + b % edge + c % edge - 3 * x - 1;
   assert(cell < n * n && side < 2);
   uint16_t *out = grid->indices + cell * 6 + side * 3;
   out[0] = grid->base + a;
   out[1] = grid->base + (grid->swap ? c : b);
   out[2] = grid->base + (grid->swap ? b : c);
}

/* Row-major vertex numbers, but preserve tess_quad_gen's ring diagonals and
 * provoking vertices. For equal factors stitch_transition advances both edges
 * together; stitch_regular rotates the same triangles on subsequent rings.
 */
static inline void
pvr_tess_regular_strips(uint16_t *out, unsigned n, unsigned base, bool swap)
{
   const struct pvr_tess_grid grid = { out, n, base, swap };
   const int edge = n + 1;
   const int step[] = { -edge, 1, edge, -1 };
   assert(n >= 2 && n <= 64 && base + edge * edge <= 65536);
   int origin = 0;
   for (int m = n; m >= 2; m -= 2, origin += edge + 1) {
      const bool outer = m == (int)n;
      int a = origin + m * edge;
      for (unsigned e = 0; e < 4; e++) {
         const int d = step[e];
         int b = a + d + step[(e + 1) % 4];
         pvr_tess_triangle(&grid, a, a + d, b);
         a += d;
         for (int i = 0; i < m - 2; i++, a += d, b += d) {
            if (i < (m - 1) / 2) {
               if (outer)
                  pvr_tess_triangle(&grid, b, a, b + d);
               else
                  pvr_tess_triangle(&grid, a, b + d, b);
               if (outer && 2 * i == m - 3)
                  pvr_tess_triangle(&grid, b + d, a, a + d);
               else
                  pvr_tess_triangle(&grid, a, a + d, b + d);
            } else {
               if (outer)
                  pvr_tess_triangle(&grid, a, a + d, b);
               else
                  pvr_tess_triangle(&grid, b, a, a + d);
               pvr_tess_triangle(&grid, b, a + d, b + d);
            }
         }
         pvr_tess_triangle(&grid, a, a + d, b);
         a += d;
      }
   }
   if (n & 1) {
      pvr_tess_triangle(&grid, origin + edge, origin + 1, origin + edge + 1);
      pvr_tess_triangle(&grid, origin + edge, origin, origin + 1);
   }
}

/* Match place_point_1d, including mirrored 16.16 rounding and the midpoint. */
static inline float
pvr_tess_regular_coord(unsigned i, unsigned n)
{
   const unsigned step = (65536 + n / 2) / n;
   const unsigned x = 2 * i == n ? 32768 : 2 * i < n ? i * step : 65536 - (n - i) * step;
   return x * (1.0f / 65536.0f);
}

#endif
