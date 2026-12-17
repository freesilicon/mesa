/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include "pco.h"
#include "usclib/pco_usclib.h"

nir_def *
pco_tess_count(nir_builder *b,
               nir_def *outer,
               nir_def *inner,
               nir_def *domain,
               nir_def *spacing,
               nir_def *point_mode)
{
   return usclib_tess_count(b, outer, inner, domain, spacing, point_mode);
}
