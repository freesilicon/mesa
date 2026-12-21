/*
 * Copyright © 2026 Freesilicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Fragment shader for GPU FBCDC image-to-image copies using texelFetch at
 * integer pixel coordinates with an optional R/B channel swap.
 */
#version 450

layout(set = 0, binding = 0) uniform sampler2D srcTex;

layout(push_constant) uniform PC {
   vec4 dst_ndc;
   vec4 src_uv;
   int off_x;
   int off_y;
   uint swiz_mode; /* 1: swap R/B (BGRA <-> RGBA) */
} pc;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

void main()
{
   ivec2 coord = ivec2(gl_FragCoord.xy) + ivec2(pc.off_x, pc.off_y);
   vec4 c = texelFetch(srcTex, coord, 0);
   outColor = (pc.swiz_mode == 1u) ? c.bgra : c;
}
