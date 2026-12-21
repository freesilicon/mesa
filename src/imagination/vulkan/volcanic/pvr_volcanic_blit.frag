/*
 * Copyright © 2026 Freesilicon Contributors
 * SPDX-License-Identifier: MIT
 *
 * Pass-through sampling fragment shader for GPU 3D blits.
 */
#version 450

layout(set = 0, binding = 0) uniform sampler2D texSrc;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

void main()
{
   outColor = texture(texSrc, vUv);
}
