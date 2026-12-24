/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#version 450

layout(binding = 13) uniform sampler2D tex;
layout(location = 0) out vec4 color;

void main()
{
   color = texture(tex, gl_FragCoord.xy);
}
