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

#include "pvr_image.h"
#include "util/u_atomic.h"

struct pvr_device;
struct pvr_queue;
struct pvr_volcanic_cmd_buffer;
struct vk_command_buffer;
struct vk_queue_submit;

/* Added to PVR_FBCDC_STORAGE_REF() for a sampled descriptor that refers to the
 * shadow, because the image has moved there.
 */
#define PVR_VOLCANIC_FBCDC_REF_SHADOW (UINT32_C(1) << 31)

/* Number of recorded copies after which to decide whether an image moves. */
#define PVR_VOLCANIC_FBCDC_MOVE_COPIES 16U
/* Images that have to move back this often stay compressed. */
#define PVR_VOLCANIC_FBCDC_MAX_EXPORTS 4U

/* Per-sub-command flags describing a recorded FBCDC shadow copy. */
#define PVR_FBCDC_COPY_UAB_ONLY         BITFIELD_BIT(0)
#define PVR_FBCDC_COPY_MOVED_RECOMPRESS BITFIELD_BIT(1)
#define PVR_FBCDC_COPY_MOVED_DIRTY      BITFIELD_BIT(2)
#define PVR_FBCDC_COPY_MOVED_COMMIT     BITFIELD_BIT(3)

/* What a command buffer knows about the storage shadow of an image. Without an
 * entry, only the compressed image is up to date, or only the shadow if the
 * image has moved. That is also the state in which every command buffer leaves
 * the image.
 */
struct pvr_volcanic_fbcdc_shadow_state {
   uint32_t id;
   bool valid; /* The shadow is up to date. */
   bool dirty; /* The shadow is newer than the compressed image. */
   bool moved; /* The contents stay in the shadow. */
   bool moved_written; /* A moved image was written earlier in this command buffer. */
};

/* Command buffers inserted into a submission, see
 * pvr_volcanic_fbcdc_storage_begin_moves().
 */
struct pvr_volcanic_fbcdc_moves {
   bool active;
   uint32_t gen;
   VkCommandPool pool;
   struct vk_command_buffer **command_buffers;
   struct vk_command_buffer **app_command_buffers;
   uint32_t app_command_buffer_count;
};

/* Before dispatches and draws: synchronize the images they may use. */
void pvr_volcanic_fbcdc_storage_dispatch(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_fbcdc_storage_draw(struct pvr_volcanic_cmd_buffer *cmd);

/* Before anything else that uses an image. Returns the image to use instead. */
struct pvr_image *
pvr_volcanic_fbcdc_storage_access(struct pvr_volcanic_cmd_buffer *cmd,
                                  struct pvr_image *image,
                                  bool write);
/* Returns the view to render to instead. */
const struct pvr_image_view *
pvr_volcanic_fbcdc_storage_attachment(struct pvr_volcanic_cmd_buffer *cmd,
                                      const struct pvr_image_view *view);
void pvr_volcanic_fbcdc_storage_free_views(struct pvr_device *device,
                                           struct pvr_image *image);
/* Whether new sampled descriptors should refer to the shadow. */
static inline bool
pvr_volcanic_fbcdc_storage_has_moved(const struct pvr_image *image)
{
   /* Images without a storage_id can never have a storage shadow. */
   if (likely(!image->fbcdc.storage_id))
      return false;
   return __atomic_load_n(&image->fbcdc.home_since, __ATOMIC_ACQUIRE) &&
          __atomic_load_n(&image->fbcdc.home_until, __ATOMIC_ACQUIRE) ==
             UINT32_MAX;
}

/* Whether command buffers of a generation keep the contents in the shadow. */
static inline bool
pvr_volcanic_fbcdc_storage_image_is_moved(const struct pvr_image *image,
                                          uint32_t gen)
{
   const uint32_t since =
      __atomic_load_n(&image->fbcdc.home_since, __ATOMIC_ACQUIRE);

   return since && gen >= since &&
          gen < __atomic_load_n(&image->fbcdc.home_until, __ATOMIC_ACQUIRE);
}
struct pvr_image *pvr_volcanic_fbcdc_storage_begin_rendering(
   struct pvr_volcanic_cmd_buffer *cmd,
   const VkRenderingInfo *info);
struct pvr_image *pvr_volcanic_fbcdc_storage_begin_render_pass(
   struct pvr_volcanic_cmd_buffer *cmd,
   VkSubpassContents contents);

/* Make all compressed images up to date. */
/* Returns true if any non-moved dirty FBCDC storage shadow matches one of the
 * supplied render attachments.
 */
bool
pvr_volcanic_fbcdc_storage_has_dirty_attachment(
   const struct pvr_volcanic_cmd_buffer *cmd,
   const struct pvr_image_view *const *color_views,
   uint32_t color_count,
   const struct pvr_image_view *ds_view);
void pvr_volcanic_fbcdc_storage_flush(struct pvr_volcanic_cmd_buffer *cmd);
void pvr_volcanic_fbcdc_storage_end(struct pvr_volcanic_cmd_buffer *cmd);

void pvr_volcanic_fbcdc_storage_barrier(struct pvr_volcanic_cmd_buffer *cmd,
                                        const VkDependencyInfo *info);
void pvr_volcanic_fbcdc_storage_submit(struct pvr_volcanic_cmd_buffer *cmd);

bool pvr_volcanic_fbcdc_storage_needs_moves(
   const struct pvr_device *device,
   const struct vk_queue_submit *submit);
VkResult pvr_volcanic_fbcdc_storage_begin_moves(
   struct pvr_queue *queue,
   struct vk_queue_submit *submit,
   struct pvr_volcanic_fbcdc_moves *moves);
void pvr_volcanic_fbcdc_storage_end_moves(
   struct pvr_queue *queue,
   struct vk_queue_submit *submit,
   struct pvr_volcanic_fbcdc_moves *moves,
   bool submitted);

#endif /* PVR_VOLCANIC_FBCDC_STORAGE_H */
