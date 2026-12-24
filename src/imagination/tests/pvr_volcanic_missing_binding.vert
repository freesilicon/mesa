/*
 * Copyright © 2026 FreeSilicon Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#version 450

layout(binding = 12, std140) uniform Positions {
   vec4 pos[3];
};

void main()
{
   gl_Position = pos[gl_VertexIndex];
}
