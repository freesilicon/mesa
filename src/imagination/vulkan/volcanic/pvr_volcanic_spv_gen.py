#!/usr/bin/env python3
# Copyright © 2026 Freesilicon Contributors
# SPDX-License-Identifier: MIT
#
# Combine one or more compiled SPIR-V binaries into a single C header exposing
# 4-byte-aligned `static const uint32_t <name>[<count>]` arrays (suitable for
# direct use as VkShaderModuleCreateInfo.pCode).

import argparse
import os
import struct


SPIRV_MAGIC = 0x07230203


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", help="Output C header path")
    parser.add_argument(
        "--shader",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "SPV_PATH"),
        help="C array symbol name and compiled .spv input file",
    )
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = args.output + ".tmp"

    try:
        with open(tmp_path, "w", encoding="utf-8") as out:
            out.write("/*\n")
            out.write(" * Generated at build time from GLSL 450 sources.\n")
            out.write(" * Do not edit.\n")
            out.write(" */\n\n")
            out.write("#pragma once\n\n")
            out.write("#include <stdint.h>\n")

            for name, spv_path in args.shader:
                with open(spv_path, "rb") as f:
                    data = f.read()
                if len(data) < 20 or (len(data) % 4) != 0:
                    raise ValueError(
                        f"{spv_path}: invalid SPIR-V byte length {len(data)}"
                    )
                words = struct.unpack(f"<{len(data) // 4}I", data)
                if words[0] != SPIRV_MAGIC:
                    raise ValueError(
                        f"{spv_path}: bad SPIR-V magic 0x{words[0]:08x}"
                    )

                out.write(f"\nstatic const uint32_t {name}[{len(words)}] = {{\n")
                for i in range(0, len(words), 10):
                    chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 10])
                    out.write(f"   {chunk},\n")
                out.write("};\n")

        os.replace(tmp_path, args.output)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


if __name__ == "__main__":
    main()
