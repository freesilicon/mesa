/*
 * Copyright © 2026 Freesilicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Full-screen/sub-rect vertex shader for GPU 3D blits and FBCDC image copies.
 * Generates a 4-vertex triangle strip from gl_VertexIndex (no vertex buffer).
 */
#version 450

layout(push_constant) uniform PC {
   vec4 dst_ndc; /* xy = origin, zw = extent in NDC */
   vec4 src_uv;  /* xy = origin, zw = extent in UV or texel coords */
} pc;

layout(location = 0) out vec2 vUv;

void main()
{
   float cx = float(gl_VertexIndex & 1);
   float cy = float((gl_VertexIndex >> 1) & 1);

   gl_Position = vec4(pc.dst_ndc.x + cx * pc.dst_ndc.z,
                      pc.dst_ndc.y + cy * pc.dst_ndc.w,
                      0.0, 1.0);
   vUv = vec2(pc.src_uv.x + cx * pc.src_uv.z,
              pc.src_uv.y + cy * pc.src_uv.w);
}
