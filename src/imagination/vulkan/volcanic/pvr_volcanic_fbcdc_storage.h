/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VOLCANIC_FBCDC_STORAGE_H
#define PVR_VOLCANIC_FBCDC_STORAGE_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

struct pvr_image;
struct pvr_volcanic_cmd_buffer;

/* What a command buffer knows about the storage shadow of an image. Without an
 * entry, only the compressed image is up to date. That is also the state in
 * which every command buffer leaves the image.
 */
struct pvr_volcanic_fbcdc_shadow_state {
   uint32_t id;
   bool valid; /* The shadow is up to date. */
   bool dirty; /* The shadow is newer than the compressed image. */
};

/* Before dispatches and draws: synchronize the images they may use. */
void pvr_volcanic_fbcdc_storage_dispatch(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_fbcdc_storage_draw(struct pvr_volcanic_cmd_buffer *cmd);

/* Before anything else that uses the compressed image. */
void pvr_volcanic_fbcdc_storage_access(struct pvr_volcanic_cmd_buffer *cmd,
                                       const struct pvr_image *image,
                                       bool write);
void pvr_volcanic_fbcdc_storage_begin_rendering(
   struct pvr_volcanic_cmd_buffer *cmd,
   const VkRenderingInfo *info);

/* Make all compressed images up to date. */
void pvr_volcanic_fbcdc_storage_flush(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_fbcdc_storage_end(struct pvr_volcanic_cmd_buffer *cmd);

void pvr_volcanic_fbcdc_storage_barrier(struct pvr_volcanic_cmd_buffer *cmd,
                                        const VkDependencyInfo *info);
void pvr_volcanic_fbcdc_storage_submit(struct pvr_volcanic_cmd_buffer *cmd);

#endif /* PVR_VOLCANIC_FBCDC_STORAGE_H */
