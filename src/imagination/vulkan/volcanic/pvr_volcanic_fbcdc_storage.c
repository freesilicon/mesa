/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

/* Storage access to FBCDC images.
 *
 * Shaders can't write compressed tiles, and a tile that is stored raw isn't laid
 * out like any uncompressed surface either. Storage descriptors of such an image
 * therefore point to an uncompressed shadow, and everything else uses the
 * compressed image.
 *
 * Copies between the two are recorded right before the command that needs them,
 * not at barriers. An application that keeps its images in GENERAL uses the same
 * barrier before storage and sampled access, or a global one, so barriers don't
 * tell which copy is needed next. Whether a dependency is there doesn't matter:
 * every copy waits for all earlier work, and all later work waits for it.
 *
 * The compressed image is up to date at the end of each command buffer. No state
 * has to be passed on to others, which may be recorded in a different order than
 * they are submitted in. Memory that is reused within a command buffer is the
 * exception that barriers are needed for, see handle_overlap().
 *
 * That only pays off for images that are rendered to more often than they are
 * copied. Others spend more time on copies than compression saves, for example
 * the textures of a simulation that dispatches keep storing to and sampling, and
 * that only have COLOR_ATTACHMENT usage because the application always asks for
 * it. Such an image moves to its shadow for good: command buffers that begin after
 * that render to the shadow, sample it, and leave the contents there. The
 * compressed image is then only updated for descriptors that were written before.
 *
 * Command buffers from before and after that can be submitted in any order. The
 * contents are where the last one left them, and submitting one that expects them
 * elsewhere inserts a command buffer to copy them. Descriptors and command buffers
 * are normally only used for a frame or so, and then it's one copy per image.
 *
 * If storage descriptors can be updated after bind, any image may turn out to be
 * used. The copies are then recorded for all of them, and submitting skips those
 * of images that still have no storage descriptor.
 */

#include "pvr_volcanic_fbcdc_storage.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "pvr_buffer.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_image.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_draw_attr.h"
#include "pvr_volcanic_fbcdc.h"
#include "pvr_entrypoints.h"
#include "pvr_queue.h"
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_queue.h"

/* Command buffer state that recording a copy changes. */
struct shadow_sync {
   bool active;

   struct pvr_volcanic_sub_cmd *deferred_sub;
   bool in_render_pass;
   bool in_dynamic_rendering;
   uint32_t dyn_view_mask;
   uint32_t dyn_color_store_mask;
   bool dyn_depth_store;
   bool dyn_stencil_store;
   const struct pvr_volcanic_sub_cmd *render_sub_cmd;
   const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
   uint32_t resolve_mask;
   const struct pvr_image_view *ds_view;
   uint32_t prof_origin;

   struct pvr_query_pool *occlusion_pool;
   bool xfb_active;

   bool geom_wait_frag;
   bool geom_hazard_check;
   uint8_t wait_lanes;
   uint32_t da_wait_reasons;
   uint64_t da_wait_src_stage;
   uint64_t da_wait_dst_stage;
   uint64_t da_wait_src_access;
   uint64_t da_wait_dst_access;
};

struct pvr_volcanic_fbcdc_shadow_view {
   struct list_head link;
   struct pvr_image_view view;
};

static struct pvr_volcanic_fbcdc_table *
storage_table(const struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_fbcdc_table *table = cmd->device->volcanic.fbcdc_table;

   /* Never goes away again, and is there before the first image can be used. */
   return table && p_atomic_read(&table->storage_images) &&
                !cmd->syncing_fbcdc_shadows && cmd->status == VK_SUCCESS
             ? table
             : NULL;
}

static struct pvr_volcanic_fbcdc_shadow_state *
find_state(const struct pvr_volcanic_cmd_buffer *cmd, uint32_t id)
{
   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      if (state->id == id)
         return state;
   }
   return NULL;
}

/* Whether command buffers of a generation keep the contents in the shadow. */
static bool is_moved(const struct pvr_image *image, uint32_t gen)
{
   return pvr_volcanic_fbcdc_storage_image_is_moved(image, gen);
}

/* To rule out most images that never moved without looking them up. */
static uint64_t moved_id_bit(uint32_t id)
{
   return BITFIELD64_BIT(id % 64U);
}

/* The generation of the table is written last. Command buffers that have it see
 * the image moved, and those that already exist don't.
 */
static void move_image(struct pvr_volcanic_fbcdc_table *table,
                       struct pvr_image *image)
{
   simple_mtx_assert_locked(&table->storage_mtx);
   assert(!image->fbcdc.home_since && image->fbcdc.storage_shadow);

   const uint32_t gen = table->storage_home_gen + 1U;
   table->storage_moved_ids |= moved_id_bit(image->fbcdc.storage_id);
   image->fbcdc.moved_compressed_valid = false;
   __atomic_store_n(&image->fbcdc.home_until, UINT32_MAX, __ATOMIC_RELAXED);
   __atomic_store_n(&image->fbcdc.home_since, gen, __ATOMIC_RELEASE);
   __atomic_store_n(&table->storage_home_gen, gen, __ATOMIC_RELEASE);
}

/* Go back to the compressed image, and stay there. */
static void move_image_back(struct pvr_volcanic_fbcdc_table *table,
                            struct pvr_image *image)
{
   simple_mtx_assert_locked(&table->storage_mtx);

   if (!pvr_volcanic_fbcdc_storage_has_moved(image) ||
       image->fbcdc.storage_aliased)
      return;

   const uint32_t gen = table->storage_home_gen + 1U;
   __atomic_store_n(&image->fbcdc.home_until, gen, __ATOMIC_RELEASE);
   __atomic_store_n(&table->storage_home_gen, gen, __ATOMIC_RELEASE);
}

/* Each copy costs at least as much time as compression can save in one render, so
 * only images that are rendered to more often than they are copied are worth it.
 */
static void count_copy(struct pvr_volcanic_fbcdc_table *table,
                       struct pvr_image *image)
{
   if (!image->fbcdc.storage_used || image->fbcdc.home_since ||
       ++image->fbcdc.storage_copies < PVR_VOLCANIC_FBCDC_MOVE_COPIES)
      return;

   if (image->fbcdc.storage_renders <= image->fbcdc.storage_copies &&
       !image->fbcdc.storage_aliased && !table->has_storage_uab_layout &&
       !table->storage_unknown_images &&
       !(image->vk.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
      move_image(table, image);
   image->fbcdc.storage_copies = 0U;
   image->fbcdc.storage_renders = 0U;
}

static struct pvr_volcanic_fbcdc_shadow_state *
get_state(struct pvr_volcanic_cmd_buffer *cmd, const struct pvr_image *image)
{
   const uint32_t id = image->fbcdc.storage_id;
   struct pvr_volcanic_fbcdc_shadow_state *state = find_state(cmd, id);
   if (state)
      return state;

   state = util_dynarray_grow(&cmd->fbcdc_shadows,
                              struct pvr_volcanic_fbcdc_shadow_state,
                              1);
   if (!state) {
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   const bool moved = is_moved(image, cmd->fbcdc_home_gen);
   *state = (struct pvr_volcanic_fbcdc_shadow_state){
      .id = id,
      .valid = moved,
      .dirty = moved,
      .moved = moved,
      .moved_written = false,
   };
   return state;
}

static void set_dirty(struct pvr_volcanic_cmd_buffer *cmd,
                      struct pvr_volcanic_fbcdc_shadow_state *state,
                      bool dirty)
{
   /* Only those that have to be flushed at the end. */
   if (!state->moved) {
      cmd->dirty_fbcdc_shadows += dirty;
      cmd->dirty_fbcdc_shadows -= state->dirty;
   }
   state->dirty = dirty;
}

static void mark_moved_written(struct pvr_volcanic_cmd_buffer *cmd,
                               const struct pvr_image *image)
{
   struct pvr_volcanic_fbcdc_shadow_state *state = get_state(cmd, image);
   if (!state)
      return;

   assert(state->moved);
   state->moved_written = true;
   set_dirty(cmd, state, true);
}

static bool
can_defer_empty_render_sub(const struct pvr_volcanic_cmd_buffer *cmd,
                           const struct pvr_volcanic_sub_cmd *sub)
{
   if (!sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return false;

   const bool csb_empty =
      sub->control_stream.stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED
         ? sub->control_stream.deferred_cs_mem.size == 0U
         : pvr_csb_is_empty(&sub->control_stream);
   return sub->draw_count == 0U && sub->indirect_draws.size == 0U &&
          !sub->next_view && sub->query_ops.size == 0U &&
          sub->pre_timestamp_ops.size == 0U &&
          sub->post_timestamp_ops.size == 0U &&
          sub->tess_resets.size == 0U && !sub->has_mid_rp_barrier &&
          !sub->has_xfb_writes && !sub->has_fused_fbcdc_recompress &&
          !sub->gs_pre_compute_sub_cmd && !cmd->xfb.active &&
          !cmd->draw.occlusion_pool && csb_empty;
}

/* End the current job, or interrupt the render. The next draw resumes it. */
static void begin_sync(struct pvr_volcanic_cmd_buffer *cmd,
                       struct shadow_sync *sync)
{
   if (sync->active)
      return;

   struct pvr_volcanic_sub_cmd *deferred_sub = NULL;
   if (cmd->in_render_pass && cmd->current_sub_cmd &&
       cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      if (can_defer_empty_render_sub(cmd, cmd->current_sub_cmd)) {
         /* No draw or side effect has been emitted yet: place the copy
          * sub-commands before this untouched render sub-command instead of
          * forcing a wasted CLEAR+STORE+LOAD split.
          */
         deferred_sub = cmd->current_sub_cmd;
         list_delinit(&deferred_sub->link);
         cmd->current_sub_cmd = NULL;
      } else {
         pvr_volcanic_split_render(cmd);
      }
   } else {
      pvr_volcanic_cmd_buffer_end_sub_cmd(cmd);
   }

   *sync = (struct shadow_sync){
      .active = true,
      .deferred_sub = deferred_sub,
      .in_render_pass = cmd->in_render_pass,
      .in_dynamic_rendering = cmd->in_dynamic_rendering,
      .dyn_view_mask = cmd->dyn_view_mask,
      .dyn_color_store_mask = cmd->dyn_color_store_mask,
      .dyn_depth_store = cmd->dyn_depth_store,
      .dyn_stencil_store = cmd->dyn_stencil_store,
      .render_sub_cmd = cmd->render_sub_cmd,
      .resolve_mask = cmd->resolve_mask,
      .ds_view = cmd->ds_view,
      .prof_origin = cmd->prof_origin,
      .occlusion_pool = cmd->draw.occlusion_pool,
      .xfb_active = cmd->xfb.active,
      .geom_wait_frag = cmd->geom_wait_frag_pending,
      .geom_hazard_check = cmd->geom_hazard_check_pending,
      .wait_lanes = cmd->wait_lanes_pending,
      .da_wait_reasons = cmd->da_wait_reasons_pending,
      .da_wait_src_stage = cmd->da_wait_src_stage_pending,
      .da_wait_dst_stage = cmd->da_wait_dst_stage_pending,
      .da_wait_src_access = cmd->da_wait_src_access_pending,
      .da_wait_dst_access = cmd->da_wait_dst_access_pending,
   };
   typed_memcpy(sync->color_views, cmd->color_views, ARRAY_SIZE(sync->color_views));

   cmd->syncing_fbcdc_shadows = true;
   cmd->has_fbcdc_shadow_copies = true;
   cmd->draw.occlusion_pool = NULL;
   cmd->xfb.active = false;
   cmd->prof_origin = PVR_KICK_ORIGIN_CI;
   /* The copies' geometry reads nothing, their fragments wait for everything. */
   cmd->geom_wait_frag_pending = false;
   cmd->geom_hazard_check_pending = false;
   cmd->wait_lanes_pending = PVR_VOLCANIC_LANE_ALL;
   cmd->wait_gfx_geom_safe_pending = false;
}

static void end_sync(struct pvr_volcanic_cmd_buffer *cmd,
                     const struct shadow_sync *sync)
{
   if (!sync->active)
      return;

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd);

   cmd->in_render_pass = sync->in_render_pass;
   cmd->in_dynamic_rendering = sync->in_dynamic_rendering;
   cmd->dyn_view_mask = sync->dyn_view_mask;
   cmd->dyn_color_store_mask = sync->dyn_color_store_mask;
   cmd->dyn_depth_store = sync->dyn_depth_store;
   cmd->dyn_stencil_store = sync->dyn_stencil_store;
   cmd->render_sub_cmd = sync->render_sub_cmd;
   cmd->resolve_mask = sync->resolve_mask;
   cmd->ds_view = sync->ds_view;
   cmd->prof_origin = sync->prof_origin;
   cmd->draw.occlusion_pool = sync->occlusion_pool;
   cmd->xfb.active = sync->xfb_active;
   typed_memcpy(cmd->color_views, sync->color_views, ARRAY_SIZE(sync->color_views));

   /* Compute has to wait for the copies' fragments, and so do pre-rasterization
    * stages that read memory. Other fragments run after them anyway.
    */
   const bool can_check_draws =
      cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
      !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
   if (sync->deferred_sub) {
      struct pvr_volcanic_sub_cmd *sub = sync->deferred_sub;
      list_addtail(&sub->link, &cmd->sub_cmds);
      cmd->current_sub_cmd = sub;
      sub->wait_lanes |= PVR_VOLCANIC_LANE_COMPUTE;
      sub->wait_gfx_geom_safe = false;
      sub->geom_wait_frag |= !can_check_draws;
      sub->check_geom_hazard |= can_check_draws;
      cmd->wait_lanes_pending = sync->wait_lanes;
      cmd->wait_gfx_geom_safe_pending = false;
      cmd->geom_wait_frag_pending = sync->geom_wait_frag;
      cmd->geom_hazard_check_pending = sync->geom_hazard_check;
   } else {
      cmd->wait_lanes_pending = sync->wait_lanes | PVR_VOLCANIC_LANE_COMPUTE;
      cmd->wait_gfx_geom_safe_pending = false;
      cmd->geom_wait_frag_pending = sync->geom_wait_frag || !can_check_draws;
      cmd->geom_hazard_check_pending = sync->geom_hazard_check || can_check_draws;
   }
   cmd->da_wait_reasons_pending = sync->da_wait_reasons;
   cmd->da_wait_src_stage_pending = sync->da_wait_src_stage;
   cmd->da_wait_dst_stage_pending = sync->da_wait_dst_stage;
   cmd->da_wait_src_access_pending = sync->da_wait_src_access;
   cmd->da_wait_dst_access_pending = sync->da_wait_dst_access;
   cmd->syncing_fbcdc_shadows = false;
}

static void copy_image_flags(struct pvr_volcanic_cmd_buffer *cmd,
                             struct shadow_sync *sync,
                             struct pvr_image *image,
                             bool to_shadow,
                             uint8_t flags)
{
   struct pvr_image *shadow = image->fbcdc.storage_shadow;
   const VkImageSubresourceLayers color = {
      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
      .layerCount = 1U,
   };
   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = color,
      .dstSubresource = color,
      .extent = image->vk.extent,
   };

   begin_sync(cmd, sync);

   const struct list_head *last = cmd->sub_cmds.prev;
   if (!pvr_volcanic_try_gpu_fbcdc_i2i(cmd,
                                       to_shadow ? image : shadow,
                                       to_shadow ? shadow : image,
                                       &region) &&
       cmd->status == VK_SUCCESS)
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   for (struct list_head *link = last->next; link != &cmd->sub_cmds;
        link = link->next) {
      struct pvr_volcanic_sub_cmd *sub =
         list_entry(link, struct pvr_volcanic_sub_cmd, link);
      sub->fbcdc_storage_id = image->fbcdc.storage_id;
      sub->fbcdc_storage_flags =
         flags | (link->next == &cmd->sub_cmds ? PVR_FBCDC_COPY_MOVED_COMMIT : 0U);
   }

   if (unlikely(cmd->device->volcanic.draw_attr)) {
      pvr_volcanic_draw_attr_record_fbcdc_shadow(
         cmd->device->volcanic.draw_attr,
         to_shadow ? PVR_DA_FBCDC_SHADOW_DECOMPRESS
                   : PVR_DA_FBCDC_SHADOW_RECOMPRESS);
   }
}

static void copy_image(struct pvr_volcanic_cmd_buffer *cmd,
                       struct shadow_sync *sync,
                       struct pvr_image *image,
                       bool to_shadow)
{
   copy_image_flags(cmd, sync, image, to_shadow, 0U);
}

static void flush_state(struct pvr_volcanic_cmd_buffer *cmd,
                        struct shadow_sync *sync,
                        struct pvr_volcanic_fbcdc_shadow_state *state)
{
   if (!state->dirty || state->moved)
      return;

   struct pvr_image *image =
      pvr_volcanic_fbcdc_storage_image_locked(cmd->device, state->id);
   if (image) {
      copy_image(cmd, sync, image, false);
      count_copy(cmd->device->volcanic.fbcdc_table, image);
   }
   set_dirty(cmd, state, false);
}

/* Update the compressed image for a descriptor from before the image moved. */
static void sync_moved(struct pvr_volcanic_cmd_buffer *cmd,
                       struct shadow_sync *sync,
                       struct pvr_image *image,
                       bool uab_only)
{
   struct pvr_volcanic_fbcdc_shadow_state *state = get_state(cmd, image);
   if (!state || !state->dirty)
      return;

   assert(state->moved);
   const uint8_t flags =
      PVR_FBCDC_COPY_MOVED_RECOMPRESS |
      (state->moved_written ? PVR_FBCDC_COPY_MOVED_DIRTY : 0U) |
      (uab_only ? PVR_FBCDC_COPY_UAB_ONLY : 0U);
   copy_image_flags(cmd, sync, image, false, flags);
   if (!uab_only)
      set_dirty(cmd, state, false);
}

static void flush_all(struct pvr_volcanic_cmd_buffer *cmd,
                      struct shadow_sync *sync)
{
   if (!cmd->dirty_fbcdc_shadows)
      return;

   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      flush_state(cmd, sync, state);
   }
}

/* Conditional flush for sampled-image UAB sets when no sampled UAB descriptor
 * has referred to a storage-capable FBCDC image yet. Leaves state->dirty set
 * and avoids count_copy() so the copy can be skipped at submit time unless a
 * late vkUpdateDescriptorSets poisoned storage_unknown_images after recording.
 */
static void flush_all_uab_only(struct pvr_volcanic_cmd_buffer *cmd,
                               struct shadow_sync *sync)
{
   if (!cmd->dirty_fbcdc_shadows)
      return;

   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      if (!state->dirty || state->moved)
         continue;
      struct pvr_image *image =
         pvr_volcanic_fbcdc_storage_image_locked(cmd->device, state->id);
      if (image)
         copy_image_flags(cmd, sync, image, false, PVR_FBCDC_COPY_UAB_ONLY);
   }
}

bool
pvr_volcanic_fbcdc_storage_has_dirty_attachment(
   const struct pvr_volcanic_cmd_buffer *cmd,
   const struct pvr_image_view *const *color_views,
   uint32_t color_count,
   const struct pvr_image_view *ds_view)
{
   if (!cmd->dirty_fbcdc_shadows)
      return false;

   for (uint32_t i = 0U; i < color_count; i++) {
      if (!color_views[i])
         continue;
      const struct pvr_image *img = pvr_image_view_get_image(color_views[i]);
      const uint32_t id = img->fbcdc.shadow_of
                             ? img->fbcdc.shadow_of->fbcdc.storage_id
                             : img->fbcdc.storage_id;
      if (!id)
         continue;
      const struct pvr_volcanic_fbcdc_shadow_state *state = find_state(cmd, id);
      if (state && state->dirty && !state->moved)
         return true;
   }
   if (ds_view) {
      const struct pvr_image *img = pvr_image_view_get_image(ds_view);
      const uint32_t id = img->fbcdc.shadow_of
                             ? img->fbcdc.shadow_of->fbcdc.storage_id
                             : img->fbcdc.storage_id;
      if (id) {
         const struct pvr_volcanic_fbcdc_shadow_state *state = find_state(cmd, id);
         if (state && state->dirty && !state->moved)
            return true;
      }
   }
   return false;
}

void pvr_volcanic_fbcdc_storage_flush(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !cmd->dirty_fbcdc_shadows)
      return;

   struct shadow_sync sync = { 0 };
   simple_mtx_lock(&table->storage_mtx);
   flush_all(cmd, &sync);
   end_sync(cmd, &sync);
   simple_mtx_unlock(&table->storage_mtx);
}

/* The dependency of whatever uses the images next is on the shader write, not on
 * these copies. Compute waits after end_sync(), other fragments run after them
 * anyway, and EndCommandBuffer() makes later geometry wait as well.
 */
void pvr_volcanic_fbcdc_storage_end(struct pvr_volcanic_cmd_buffer *cmd)
{
   pvr_volcanic_fbcdc_storage_flush(cmd);
}

/* Shaders can't use the attachments of the current render through descriptors.
 * One that is still in a set isn't used, and its shadow must not overwrite what
 * the render stores. Copies replace the attachments until end_sync().
 */
static bool is_attachment(const struct pvr_volcanic_cmd_buffer *cmd,
                          const struct shadow_sync *sync,
                          const struct pvr_image *image)
{
   const struct pvr_image_view *const *color_views =
      sync->active ? sync->color_views : cmd->color_views;

   if (!(sync->active ? sync->in_render_pass : cmd->in_render_pass))
      return false;

   for (uint32_t i = 0U; i < ARRAY_SIZE(cmd->color_views); i++) {
      if (!color_views[i])
         continue;
      const struct pvr_image *att = pvr_image_view_get_image(color_views[i]);
      if (att == image || att->fbcdc.shadow_of == image)
         return true;
   }
   return false;
}

/* Make the shadow up to date for storage accesses. */
static bool sync_storage(struct pvr_volcanic_cmd_buffer *cmd,
                         struct shadow_sync *sync,
                         struct pvr_image *image,
                         bool may_write)
{
   if (is_moved(image, cmd->fbcdc_home_gen)) {
      if (may_write)
         mark_moved_written(cmd, image);
      return cmd->status == VK_SUCCESS;
   }

   struct pvr_volcanic_fbcdc_shadow_state *state = get_state(cmd, image);
   if (!state)
      return false;
   if (!state->valid) {
      assert(!state->dirty);
      copy_image(cmd, sync, image, true);
      count_copy(cmd->device->volcanic.fbcdc_table, image);
      state->valid = true;
   }
   if (may_write)
      set_dirty(cmd, state, true);
   return true;
}

/* Make what a sampled descriptor refers to up to date. */
static bool sync_sampled(struct pvr_volcanic_cmd_buffer *cmd,
                         struct pvr_volcanic_fbcdc_table *table,
                         struct shadow_sync *sync,
                         uint32_t ref)
{
   const uint32_t id = (ref & ~PVR_VOLCANIC_FBCDC_REF_SHADOW) >> 1;

   if (table->storage_moved_ids & moved_id_bit(id)) {
      struct pvr_image *image =
         pvr_volcanic_fbcdc_storage_image_locked(cmd->device, id);
      if (!image || is_attachment(cmd, sync, image))
         return true;
      if (is_moved(image, cmd->fbcdc_home_gen)) {
         if (!(ref & PVR_VOLCANIC_FBCDC_REF_SHADOW))
            sync_moved(cmd, sync, image, false);
         return cmd->status == VK_SUCCESS;
      }
      if (ref & PVR_VOLCANIC_FBCDC_REF_SHADOW)
         return sync_storage(cmd, sync, image, false);
   }

   struct pvr_volcanic_fbcdc_shadow_state *state = find_state(cmd, id);
   if (state)
      flush_state(cmd, sync, state);
   return true;
}

/* Untracked descriptors of images that have ever moved can refer to either of the
 * two. Since that needs a copy for every draw after a write, move them back. Other
 * resources in the same memory may own it, unless this command buffer uses the
 * image.
 */
static bool sync_unknown_moved(struct pvr_volcanic_cmd_buffer *cmd,
                               struct pvr_volcanic_fbcdc_table *table,
                               struct shadow_sync *sync,
                               bool uab_only)
{
   list_for_each_entry (struct pvr_image,
                        image,
                        &table->storage_image_list,
                        fbcdc.storage_link) {
      if (!image->fbcdc.home_since || is_attachment(cmd, sync, image))
         continue;
      if (is_moved(image, cmd->fbcdc_home_gen)) {
         if (!image->fbcdc.storage_aliased ||
             find_state(cmd, image->fbcdc.storage_id))
            sync_moved(cmd, sync, image, uab_only);
      } else if (!uab_only && p_atomic_read(&table->storage_unknown_shadows) &&
                 !sync_storage(cmd, sync, image, false)) {
         return false;
      }
      if (!uab_only)
         move_image_back(table, image);
   }
   return cmd->status == VK_SUCCESS;
}

struct storage_binding_usage {
   uint64_t used[PVR_MAX_DESCRIPTOR_SETS];
   uint64_t writable[PVR_MAX_DESCRIPTOR_SETS];
   bool unknown;
};

static uint32_t
storage_slot(const struct pvr_descriptor_set_layout_binding *binding,
             uint32_t elem)
{
   return binding->fbcdc_slot_offset + elem;
}

/* Map a tracked storage slot back to its Vulkan binding. Fail closed if the
 * slot is missing from the layout.
 */
static bool
storage_slot_binding(const struct pvr_descriptor_set *set,
                     uint32_t slot,
                     uint32_t *binding_out)
{
   if (!set || !set->layout)
      return false;

   for (uint32_t b = 0U; b < set->layout->binding_count; b++) {
      const struct pvr_descriptor_set_layout_binding *lb =
         &set->layout->bindings[b];
      if (lb->offset == ~0U || lb->fbcdc_slot_offset == ~0U ||
          lb->descriptor_count == 0U)
         continue;
      if (lb->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
          !(lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
            (lb->mutable_types_mask &
             BITFIELD_BIT(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))))
         continue;
      const uint32_t base = storage_slot(lb, 0U);
      if (slot >= base && slot - base < lb->descriptor_count) {
         *binding_out = b;
         return true;
      }
   }
   return false;
}

static bool
storage_ref_usage(const struct storage_binding_usage *usage,
                  const struct pvr_descriptor_set *set,
                  uint32_t set_index,
                  uint32_t slot,
                  bool *may_write_out)
{
   if (!usage || usage->unknown) {
      *may_write_out = true;
      return true;
   }

   uint32_t binding = 0U;
   if (!storage_slot_binding(set, slot, &binding) ||
       binding >= PVR_VOLCANIC_STORAGE_BINDING_BITS) {
      *may_write_out = true;
      return true;
   }

   if (!(usage->used[set_index] & BITFIELD64_BIT(binding)))
      return false;

   *may_write_out =
      (usage->writable[set_index] & BITFIELD64_BIT(binding)) != 0U;
   return true;
}

static void sync_sets(struct pvr_volcanic_cmd_buffer *cmd,
                      struct pvr_volcanic_fbcdc_table *table,
                      const struct pvr_descriptor_set *const *sets,
                      uint32_t used_mask,
                      const struct storage_binding_usage *usage)
{
   uint32_t ref_mask = 0U;
   bool unknown_images = false;
   bool unknown_storage = false;

   u_foreach_bit (s, used_mask) {
      if (!sets[s])
         continue;
      if (sets[s]->fbcdc_storage_refs_used)
         ref_mask |= BITFIELD_BIT(s);
      unknown_images |= sets[s]->layout->has_sampled_image_update_after_bind ||
                        sets[s]->has_unknown_fbcdc_refs;
      unknown_storage |= sets[s]->layout->has_storage_image_update_after_bind ||
                         sets[s]->has_unknown_fbcdc_refs;
   }
   unknown_images |= unknown_storage;
   if (unknown_storage && !p_atomic_read(&table->storage_unknown_images))
      p_atomic_set(&table->storage_unknown_images, true);
   const bool sampled_uab_only =
      unknown_images && !unknown_storage &&
      !p_atomic_read(&table->storage_unknown_images);
   unknown_images &= cmd->dirty_fbcdc_shadows != 0U ||
                     p_atomic_read(&table->storage_home_gen) != 0U;
   if (!ref_mask && !unknown_images && !unknown_storage)
      return;

   struct shadow_sync sync = { 0 };
   simple_mtx_lock(&table->storage_mtx);
   if (unknown_images) {
      if (sampled_uab_only)
         flush_all_uab_only(cmd, &sync);
      else
         flush_all(cmd, &sync);
      if (!sync_unknown_moved(cmd, table, &sync, sampled_uab_only))
         goto out;
   }

   /* Flush first, in case one image is used both ways. */
   for (uint32_t storage = 0U; storage < 2U; storage++) {
      u_foreach_bit (s, ref_mask) {
         const struct pvr_descriptor_set *set = sets[s];
         const uint32_t total_used = set->fbcdc_storage_refs_used;
         const uint32_t storage_used = set->fbcdc_storage_refs_storage_used;
         uint32_t remaining = storage ? storage_used : (total_used - storage_used);
         if (!remaining || !set->fbcdc_storage_ref_count)
            continue;
         const uint32_t start = MIN2(set->fbcdc_storage_ref_first,
                                     set->fbcdc_storage_ref_count);
         const uint32_t last = set->fbcdc_storage_ref_last;
         for (uint32_t i = start;
              i <= last && i < set->fbcdc_storage_ref_count && remaining;
              i++) {
            const uint32_t ref = set->fbcdc_storage_refs[i];
            if (!ref || (ref & 1U) != storage)
               continue;
            remaining--;

            if (!storage) {
               if (!sync_sampled(cmd, table, &sync, ref))
                  goto out;
               continue;
            }

            bool may_write = true;
            if (!storage_ref_usage(usage, set, s, i, &may_write))
               continue;

            struct pvr_image *image =
               pvr_volcanic_fbcdc_storage_image_locked(cmd->device, ref >> 1);
            if (!image || is_attachment(cmd, &sync, image))
               continue;
            if (!sync_storage(cmd, &sync, image, may_write))
               goto out;
         }
      }
   }

   /* Last, since flushing a sampled image above would forget that these writes
    * can still come.
    */
   if (unknown_storage) {
      list_for_each_entry (struct pvr_image,
                           image,
                           &table->storage_image_list,
                           fbcdc.storage_link) {
         if (is_attachment(cmd, &sync, image))
            continue;
         const VkResult result =
            pvr_volcanic_fbcdc_ensure_storage_shadow_locked(cmd->device, image);
         if (result != VK_SUCCESS) {
            cmd->status = vk_error(cmd->device, result);
            goto out;
         }
         if (!sync_storage(cmd, &sync, image, true))
            goto out;
      }
   }

out:
   end_sync(cmd, &sync);
   simple_mtx_unlock(&table->storage_mtx);
}

void pvr_volcanic_fbcdc_storage_dispatch(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !cmd->compute_pipeline)
      return;

   struct storage_binding_usage usage = {
      .unknown = cmd->compute_pipeline->compute.storage_image_unknown,
   };
   memcpy(usage.used, cmd->compute_pipeline->compute.storage_image_used,
          sizeof(usage.used));
   memcpy(usage.writable,
          cmd->compute_pipeline->compute.storage_image_writable,
          sizeof(usage.writable));

   sync_sets(cmd,
             table,
             cmd->compute_desc_sets,
             cmd->compute_pipeline->compute.desc_set_used_mask,
             &usage);
}

void pvr_volcanic_fbcdc_storage_draw(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   const struct pvr_volcanic_pipeline *pipeline = cmd->draw.gfx_pipeline;
   if (!table || !pipeline)
      return;

   const struct pvr_volcanic_pipeline *const lowered[] = {
      pipeline->graphics.gs_cs_pipeline,
      pipeline->graphics.tcs_cs_pipeline,
      pipeline->graphics.tes_cs_pipeline,
   };
   uint32_t used_mask = 0U;
   struct storage_binding_usage usage = {
      .unknown = pipeline->graphics.storage_image_unknown,
   };
   memcpy(usage.used, pipeline->graphics.storage_image_used,
          sizeof(usage.used));
   memcpy(usage.writable, pipeline->graphics.storage_image_writable,
          sizeof(usage.writable));

   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (pipeline->graphics.vs_desc_set_used[s] ||
          pipeline->graphics.fs_desc_set_used[s])
         used_mask |= BITFIELD_BIT(s);
   }
   for (uint32_t i = 0U; i < ARRAY_SIZE(lowered); i++) {
      if (!lowered[i])
         continue;
      used_mask |= lowered[i]->compute.desc_set_used_mask;
      usage.unknown |= lowered[i]->compute.storage_image_unknown;
      for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         usage.used[s] |= lowered[i]->compute.storage_image_used[s];
         usage.writable[s] |= lowered[i]->compute.storage_image_writable[s];
      }
   }

   sync_sets(cmd, table, cmd->draw.gfx_desc_sets, used_mask, &usage);
}

struct pvr_image *
pvr_volcanic_fbcdc_storage_access(struct pvr_volcanic_cmd_buffer *cmd,
                                  struct pvr_image *image,
                                  bool write)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !image)
      return image;

   struct pvr_image *shadow = image;
   if (image->fbcdc.shadow_of)
      image = image->fbcdc.shadow_of;
   else if (!image->fbcdc.storage_id)
      return image;

   struct pvr_volcanic_fbcdc_shadow_state *state =
      find_state(cmd, image->fbcdc.storage_id);
   if (is_moved(image, cmd->fbcdc_home_gen)) {
      if (write)
         mark_moved_written(cmd, image);
      return image->fbcdc.storage_shadow;
   }

   /* Only what has moved is replaced, for the whole command buffer. */
   assert(shadow == image);
   if (!state)
      return image;

   if (state->dirty) {
      struct shadow_sync sync = { 0 };
      simple_mtx_lock(&table->storage_mtx);
      flush_state(cmd, &sync, state);
      end_sync(cmd, &sync);
      simple_mtx_unlock(&table->storage_mtx);
   }
   if (write)
      state->valid = false;
   return image;
}

/* Something overwrites the whole image without reading it. */
static void discard_shadow(struct pvr_volcanic_cmd_buffer *cmd,
                           const struct pvr_image *image)
{
   if (!image || !image->fbcdc.storage_id)
      return;

   struct pvr_volcanic_fbcdc_shadow_state *state =
      find_state(cmd, image->fbcdc.storage_id);
   if (state)
      set_dirty(cmd, state, false);
}

/* Create a view of the shadow that is like a view of the image. The storage state
 * of the latter only lacks the address. Views of the shadow live as long as the
 * image, because command buffers use them.
 */
static const struct pvr_image_view *
get_shadow_view(struct pvr_volcanic_cmd_buffer *cmd,
                struct pvr_image *image,
                const struct pvr_image_view *view)
{
   struct pvr_device *device = cmd->device;
   struct pvr_image *shadow = image->fbcdc.storage_shadow;

   simple_mtx_assert_locked(&device->volcanic.fbcdc_table->storage_mtx);

   list_for_each_entry (struct pvr_volcanic_fbcdc_shadow_view,
                        entry,
                        &image->fbcdc.storage_views,
                        link) {
      const struct vk_image_view *vk = &entry->view.vk;
      if (vk->view_type == view->vk.view_type &&
          vk->format == view->vk.format &&
          vk->view_format == view->vk.view_format &&
          vk->aspects == view->vk.aspects &&
          !memcmp(&vk->swizzle, &view->vk.swizzle, sizeof(vk->swizzle)))
         return &entry->view;
   }

   struct pvr_volcanic_fbcdc_shadow_view *entry =
      vk_alloc(&device->vk.alloc, sizeof(*entry), 8U,
               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!entry) {
      cmd->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return view;
   }

   entry->view = *view;
   vk_object_base_init(&device->vk, &entry->view.vk.base,
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   entry->view.vk.image = &shadow->vk;
   struct pvr_image_descriptor state =
      view->image_state[PVR_TEXTURE_STATE_STORAGE];
   state.words[1] |= shadow->dev_addr.addr;
   for (uint32_t i = 0U; i < ARRAY_SIZE(entry->view.image_state); i++)
      entry->view.image_state[i] = state;
   list_addtail(&entry->link, &image->fbcdc.storage_views);
   return &entry->view;
}

/* For an image that is about to be destroyed. */
void pvr_volcanic_fbcdc_storage_free_views(struct pvr_device *device,
                                           struct pvr_image *image)
{
   list_for_each_entry_safe (struct pvr_volcanic_fbcdc_shadow_view,
                             entry,
                             &image->fbcdc.storage_views,
                             link) {
      list_del(&entry->link);
      vk_object_base_finish(&entry->view.vk.base);
      vk_free(&device->vk.alloc, entry);
   }
}

const struct pvr_image_view *
pvr_volcanic_fbcdc_storage_attachment(struct pvr_volcanic_cmd_buffer *cmd,
                                      const struct pvr_image_view *view)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !view)
      return view;

   struct pvr_image *image = container_of(view->vk.image, struct pvr_image, vk);
   if (!image->fbcdc.storage_id)
      return view;

   simple_mtx_lock(&table->storage_mtx);
   if (is_moved(image, cmd->fbcdc_home_gen)) {
      mark_moved_written(cmd, image);
      view = get_shadow_view(cmd, image, view);
   } else if (image->fbcdc.storage_used)
      image->fbcdc.storage_renders++;
   simple_mtx_unlock(&table->storage_mtx);
   return view;
}

/* Whether a render leaves nothing of what was in a color attachment before. */
static bool is_overwritten(const struct pvr_image_view *view,
                           VkRect2D area,
                           VkAttachmentLoadOp load_op,
                           VkAttachmentStoreOp store_op)
{
   return (load_op == VK_ATTACHMENT_LOAD_OP_CLEAR ||
           load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE) &&
          (store_op == VK_ATTACHMENT_STORE_OP_STORE ||
           store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE) &&
          area.offset.x <= 0 && area.offset.y <= 0 &&
          (int64_t)area.offset.x + area.extent.width >= view->vk.extent.width &&
          (int64_t)area.offset.y + area.extent.height >= view->vk.extent.height;
}

static bool
try_prepare_fused_recompress_locked(struct pvr_volcanic_cmd_buffer *cmd,
                                    struct pvr_volcanic_fbcdc_table *table,
                                    struct pvr_image *img,
                                    const struct pvr_image_view *view,
                                    VkRect2D render_area)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) ||
       table->has_storage_uab_layout ||
       !img || !view || !img->fbcdc.storage_id || !img->fbcdc.storage_used ||
       !img->fbcdc.storage_shadow ||
       is_moved(img, cmd->fbcdc_home_gen))
      return false;

   struct pvr_volcanic_fbcdc_shadow_state *state =
      find_state(cmd, img->fbcdc.storage_id);
   if (!state || !state->dirty || state->moved)
      return false;

   if (img->vk.image_type != VK_IMAGE_TYPE_2D ||
       img->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       img->vk.mip_levels != 1U || img->vk.array_layers != 1U ||
       img->vk.extent.depth != 1U ||
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
       view->vk.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
       view->vk.base_mip_level != 0U || view->vk.level_count != 1U ||
       view->vk.base_array_layer != 0U || view->vk.layer_count != 1U ||
       view->vk.extent.width != img->vk.extent.width ||
       view->vk.extent.height != img->vk.extent.height ||
       render_area.offset.x != 0 || render_area.offset.y != 0 ||
       render_area.extent.width != img->vk.extent.width ||
       render_area.extent.height != img->vk.extent.height ||
       vk_format_is_srgb(view->vk.format))
      return false;

   return pvr_volcanic_can_gpu_fbcdc_i2i_color_in_pass(
      cmd->device, img->fbcdc.storage_shadow, img, view->vk.format);
}

static struct pvr_image *
flush_for_render_pass(struct pvr_volcanic_cmd_buffer *cmd,
                      struct pvr_volcanic_fbcdc_table *table,
                      struct pvr_image *candidate_img,
                      const struct pvr_image_view *candidate_view,
                      VkRect2D render_area)
{
   if (!cmd->dirty_fbcdc_shadows)
      return NULL;

   simple_mtx_lock(&table->storage_mtx);
   struct pvr_image *fused =
      candidate_img &&
      try_prepare_fused_recompress_locked(cmd, table, candidate_img,
                                          candidate_view, render_area)
         ? candidate_img
         : NULL;

   /* Do not eagerly flush unrelated dirty shadows here: render passes that
    * never sample them avoid a wasted recompress+decompress round-trip. Any
    * render pass that does sample one flushes it lazily in sync_sets() (with
    * empty-subcmd pre-insertion on draw 0), and its own attachments are flushed
    * right after this call.
    */
   if (fused) {
      if (cmd->status == VK_SUCCESS) {
         struct pvr_volcanic_fbcdc_shadow_state *state =
            find_state(cmd, fused->fbcdc.storage_id);
         assert(state && state->dirty && !state->moved);
         set_dirty(cmd, state, false);
         state->valid = false;
         count_copy(table, fused);
         cmd->has_fbcdc_shadow_copies = true;
         cmd->wait_lanes_pending |= PVR_VOLCANIC_LANE_ALL;
         cmd->wait_gfx_geom_safe_pending = false;
         if (unlikely(cmd->device->volcanic.draw_attr)) {
            pvr_volcanic_draw_attr_record_fbcdc_shadow(
               cmd->device->volcanic.draw_attr,
               PVR_DA_FBCDC_SHADOW_RECOMPRESS);
         }
      } else {
         fused = NULL;
      }
   }
   simple_mtx_unlock(&table->storage_mtx);
   return fused;
}

struct pvr_image *pvr_volcanic_fbcdc_storage_begin_rendering(
   struct pvr_volcanic_cmd_buffer *cmd,
   const VkRenderingInfo *info)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table)
      return NULL;

   const uint32_t count = info->pColorAttachments ? info->colorAttachmentCount : 0U;
   for (uint32_t i = 0U;
        i < count && !(info->flags & VK_RENDERING_RESUMING_BIT);
        i++) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      const struct pvr_image_view *view =
         pvr_image_view_from_handle(att->imageView);
      if (view &&
          is_overwritten(view, info->renderArea, att->loadOp, att->storeOp)) {
         discard_shadow(cmd, pvr_image_view_get_image(view));
      }
   }

   struct pvr_image *candidate_img = NULL;
   const struct pvr_image_view *candidate_view = NULL;
   const bool has_ds =
      (info->pDepthAttachment &&
       info->pDepthAttachment->imageView != VK_NULL_HANDLE) ||
      (info->pStencilAttachment &&
       info->pStencilAttachment->imageView != VK_NULL_HANDLE);
   if (!(info->flags & (VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT |
                        VK_RENDERING_RESUMING_BIT |
                        VK_RENDERING_SUSPENDING_BIT)) &&
       info->viewMask == 0U && info->layerCount == 1U &&
       count == 1U && !has_ds) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[0];
      if (att->imageView != VK_NULL_HANDLE &&
          att->resolveMode == VK_RESOLVE_MODE_NONE &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
          att->storeOp == VK_ATTACHMENT_STORE_OP_STORE) {
         candidate_view = pvr_image_view_from_handle(att->imageView);
         if (candidate_view) {
            candidate_img =
               container_of(candidate_view->vk.image, struct pvr_image, vk);
         }
      }
   }

   /* Whatever the render samples would otherwise have to interrupt it. */
   struct pvr_image *fused =
      flush_for_render_pass(cmd, table, candidate_img, candidate_view,
                            info->renderArea);

   for (uint32_t i = 0U; i < count; i++) {
      const struct pvr_image_view *view =
         pvr_image_view_from_handle(info->pColorAttachments[i].imageView);
      if (view) {
         pvr_volcanic_fbcdc_storage_access(
            cmd, container_of(view->vk.image, struct pvr_image, vk), true);
      }
   }
   return fused;
}

/* With the attachments known, and before begin_subpass() accesses them. */
struct pvr_image *pvr_volcanic_fbcdc_storage_begin_render_pass(
   struct pvr_volcanic_cmd_buffer *cmd,
   VkSubpassContents contents)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table)
      return NULL;

   /* Attachments that later subpasses use first are loaded then. */
   const struct pvr_volcanic_render_pass *pass = cmd->render_pass;
   const struct pvr_volcanic_subpass *sp = &pass->subpasses[0];
   for (uint32_t i = 0U; i < sp->color_attachment_count; i++) {
      const uint32_t index = sp->color_attachments[i];
      if (index == VK_ATTACHMENT_UNUSED || !cmd->attachments[index].view)
         continue;
      const struct pvr_image_view *view = cmd->attachments[index].view;
      if (is_overwritten(view, cmd->render_area, pass->attachments[index].load_op,
                         pass->attachments[index].store_op))
         discard_shadow(cmd, pvr_image_view_get_image(view));
   }

   struct pvr_image *candidate_img = NULL;
   const struct pvr_image_view *candidate_view = NULL;
   const struct pvr_volcanic_framebuffer *fb = cmd->draw.framebuffer;
   if (contents == VK_SUBPASS_CONTENTS_INLINE &&
       pass->subpass_count == 1U &&
       sp->color_attachment_count == 1U &&
       sp->color_attachments[0] != VK_ATTACHMENT_UNUSED &&
       sp->resolve_attachments[0] == VK_ATTACHMENT_UNUSED &&
       sp->depth_stencil_attachment == VK_ATTACHMENT_UNUSED &&
       sp->input_attachment_count == 0U &&
       sp->view_mask == 0U &&
       fb && fb->layers == 1U) {
      const uint32_t index = sp->color_attachments[0];
      const struct pvr_volcanic_render_pass_attachment *att =
         &pass->attachments[index];
      const struct pvr_image_view *view = cmd->attachments[index].view;
      if (view &&
          att->samples == VK_SAMPLE_COUNT_1_BIT &&
          att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD &&
          att->store_op == VK_ATTACHMENT_STORE_OP_STORE) {
         struct pvr_image *img =
            container_of(view->vk.image, struct pvr_image, vk);
         if (fb->width == img->vk.extent.width &&
             fb->height == img->vk.extent.height) {
            candidate_img = img;
            candidate_view = view;
         }
      }
   }

   struct pvr_image *fused =
      flush_for_render_pass(cmd, table, candidate_img, candidate_view,
                            cmd->render_area);

   for (uint32_t i = 0U; i < pass->attachment_count; i++) {
      const struct pvr_image_view *view = cmd->attachments[i].view;
      if (view) {
         pvr_volcanic_fbcdc_storage_access(
            cmd, container_of(view->vk.image, struct pvr_image, vk), true);
      }
      cmd->attachments[i].view =
         pvr_volcanic_fbcdc_storage_attachment(cmd, view);
   }
   return fused;
}

/* A barrier can be where other resources in the same memory take over. Images
 * whose shadow is dirty have to be written before that, not at the end of the
 * command buffer. Those that have moved must not be written anymore.
 */
static void handle_overlap(struct pvr_volcanic_cmd_buffer *cmd,
                           struct pvr_volcanic_fbcdc_table *table,
                           struct shadow_sync *sync,
                           const struct pvr_winsys_vma *vma,
                           uint64_t size)
{
   if (!vma || !vma->bo)
      return;

   list_for_each_entry (struct pvr_image,
                        image,
                        &table->storage_image_list,
                        fbcdc.storage_link) {
      if (!image->fbcdc.storage_shadow || image->vma == vma ||
          image->vma->bo != vma->bo ||
          image->vma->bo_offset >= vma->bo_offset + size ||
          vma->bo_offset >= image->vma->bo_offset + image->total_size)
         continue;

      image->fbcdc.storage_aliased = true;
      struct pvr_volcanic_fbcdc_shadow_state *state =
         find_state(cmd, image->fbcdc.storage_id);
      if (state)
         flush_state(cmd, sync, state);
   }
}

void pvr_volcanic_fbcdc_storage_barrier(struct pvr_volcanic_cmd_buffer *cmd,
                                        const VkDependencyInfo *info)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !info ||
       (!info->imageMemoryBarrierCount &&
        (!info->bufferMemoryBarrierCount ||
         (!cmd->dirty_fbcdc_shadows &&
          !p_atomic_read(&table->storage_home_gen)))))
      return;

   struct shadow_sync sync = { 0 };
   simple_mtx_lock(&table->storage_mtx);
   for (uint32_t i = 0U; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      const struct pvr_image *image = pvr_image_from_handle(b->image);
      if (b->oldLayout != VK_IMAGE_LAYOUT_UNDEFINED ||
          b->newLayout == VK_IMAGE_LAYOUT_UNDEFINED || !image)
         continue;

      if (image->fbcdc.storage_id) {
         /* Without contents to preserve, any shadow will do. */
         struct pvr_volcanic_fbcdc_shadow_state *state = get_state(cmd, image);
         if (!state)
            break;
         if (state->moved) {
            state->moved_written = true;
            set_dirty(cmd, state, true);
         } else {
            set_dirty(cmd, state, false);
         }
         state->valid = true;
      }
      handle_overlap(cmd, table, &sync, image->vma, image->total_size);
   }
   for (uint32_t i = 0U; i < info->bufferMemoryBarrierCount; i++) {
      const struct pvr_buffer *buffer =
         pvr_buffer_from_handle(info->pBufferMemoryBarriers[i].buffer);
      if (buffer)
         handle_overlap(cmd, table, &sync, buffer->vma, buffer->vk.size);
   }
   end_sync(cmd, &sync);
   simple_mtx_unlock(&table->storage_mtx);
}

void pvr_volcanic_fbcdc_storage_submit(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (!cmd->has_fbcdc_shadow_copies && !cmd->fbcdc_shadows.size)
      return;

   struct pvr_volcanic_fbcdc_table *table = cmd->device->volcanic.fbcdc_table;
   if (!table)
      return;

   simple_mtx_lock(&table->storage_mtx);
   if (cmd->has_fbcdc_shadow_copies) {
      const bool unknown_images = p_atomic_read(&table->storage_unknown_images);
      uint32_t copy_id = 0U;
      bool copy_skip = false;
      struct pvr_image *copy_image = NULL;
      list_for_each_entry (struct pvr_volcanic_sub_cmd,
                           sub,
                           &cmd->sub_cmds,
                           link) {
         if (!sub->fbcdc_storage_id)
            continue;
         if (!copy_id) {
            copy_id = sub->fbcdc_storage_id;
            copy_image =
               pvr_volcanic_fbcdc_storage_image_locked(cmd->device, copy_id);
            copy_skip = !copy_image || !copy_image->fbcdc.storage_used;
            if (!copy_skip &&
                (sub->fbcdc_storage_flags & PVR_FBCDC_COPY_UAB_ONLY) &&
                !unknown_images) {
               copy_skip = true;
            }
            if (!copy_skip &&
                (sub->fbcdc_storage_flags & PVR_FBCDC_COPY_MOVED_RECOMPRESS) &&
                !(sub->fbcdc_storage_flags & PVR_FBCDC_COPY_MOVED_DIRTY) &&
                copy_image->fbcdc.moved_compressed_valid) {
               copy_skip = true;
            }
         }
         sub->fbcdc_storage_skip = copy_skip;
         if (sub->fbcdc_storage_flags & PVR_FBCDC_COPY_MOVED_COMMIT) {
            if (!copy_skip && copy_image &&
                (sub->fbcdc_storage_flags & PVR_FBCDC_COPY_MOVED_RECOMPRESS)) {
               copy_image->fbcdc.moved_compressed_valid = true;
            }
            copy_id = 0U;
            copy_skip = false;
            copy_image = NULL;
         }
      }
   }

   /* Any moved image left dirty after the last sync_moved() has a stale
    * compressed backing when this command buffer finishes.
    */
   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      if (!state->moved || !state->dirty)
         continue;
      struct pvr_image *image =
         pvr_volcanic_fbcdc_storage_image_locked(cmd->device, state->id);
      if (image)
         image->fbcdc.moved_compressed_valid = false;
   }
   simple_mtx_unlock(&table->storage_mtx);
}

static struct pvr_volcanic_cmd_buffer *
to_cmd_buffer(struct vk_command_buffer *vk)
{
   return container_of(vk, struct pvr_volcanic_cmd_buffer, vk);
}

/* Without a lock, this only tells whether to take storage_submit_mtx. */
bool pvr_volcanic_fbcdc_storage_needs_moves(
   const struct pvr_device *device,
   const struct vk_queue_submit *submit)
{
   const struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   if (!table || !p_atomic_read(&table->storage_home_gen))
      return false;

   const uint32_t gen = p_atomic_read(&table->storage_submitted_gen);
   for (uint32_t i = 0U; i < submit->command_buffer_count; i++) {
      if (to_cmd_buffer(submit->command_buffers[i])->fbcdc_home_gen != gen)
         return true;
   }
   return false;
}

static bool any_moves(struct pvr_volcanic_fbcdc_table *table,
                      uint32_t from,
                      uint32_t to)
{
   if (from == to)
      return false;

   list_for_each_entry (struct pvr_image,
                        image,
                        &table->storage_image_list,
                        fbcdc.storage_link) {
      if (is_moved(image, from) != is_moved(image, to))
         return true;
   }
   return false;
}

static VkResult record_moves(struct pvr_volcanic_cmd_buffer *cmd,
                             struct pvr_volcanic_fbcdc_table *table,
                             uint32_t from,
                             uint32_t to)
{
   VkCommandBuffer handle = pvr_volcanic_cmd_buffer_to_handle(cmd);
   VkResult result = PVR_PER_ARCH(BeginCommandBuffer)(
      handle,
      &(VkCommandBufferBeginInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      });
   if (result != VK_SUCCESS)
      return result;

   struct shadow_sync sync = { 0 };
   list_for_each_entry (struct pvr_image,
                        image,
                        &table->storage_image_list,
                        fbcdc.storage_link) {
      const bool to_shadow = is_moved(image, to);
      if (is_moved(image, from) == to_shadow ||
          (!to_shadow && image->fbcdc.storage_aliased))
         continue;
      copy_image(cmd, &sync, image, to_shadow);
      image->fbcdc.moved_compressed_valid = true;
      if (!to_shadow &&
          ++image->fbcdc.storage_exports >= PVR_VOLCANIC_FBCDC_MAX_EXPORTS)
         move_image_back(table, image);
   }
   end_sync(cmd, &sync);

   result = PVR_PER_ARCH(EndCommandBuffer)(handle);
   /* The application doesn't know about these copies. */
   cmd->wait_lanes_pending = PVR_VOLCANIC_LANE_ALL;
   cmd->wait_gfx_geom_safe_pending = false;
   cmd->geom_wait_frag_pending = true;
   return result;
}

/* Before each command buffer that expects the contents of images elsewhere than
 * where the one before leaves them, insert one that copies them. What they use
 * is kept alive by the submission, so they can be freed right after it.
 */
VkResult pvr_volcanic_fbcdc_storage_begin_moves(
   struct pvr_queue *queue,
   struct vk_queue_submit *submit,
   struct pvr_volcanic_fbcdc_moves *moves)
{
   struct pvr_device *device = queue->device;
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;
   const VkDevice device_h = pvr_device_to_handle(device);
   const uint32_t app_count = submit->command_buffer_count;
   VkCommandBuffer *handles = NULL;
   VkResult result = VK_SUCCESS;

   simple_mtx_assert_locked(&table->storage_submit_mtx);
   assert(!moves->active && app_count > 0U);

   simple_mtx_lock(&table->storage_mtx);
   uint32_t gen = table->storage_submitted_gen;
   uint32_t count = 0U;
   for (uint32_t i = 0U; i < app_count; i++) {
      const uint32_t next = to_cmd_buffer(submit->command_buffers[i])->fbcdc_home_gen;
      count += any_moves(table, gen, next);
      gen = next;
   }
   simple_mtx_unlock(&table->storage_mtx);

   *moves = (struct pvr_volcanic_fbcdc_moves){ .active = true, .gen = gen };
   if (count == 0U)
      return VK_SUCCESS;

   moves->command_buffers = vk_alloc(&device->vk.alloc,
                                     (app_count + count) *
                                        sizeof(*moves->command_buffers),
                                     8U,
                                     VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   handles = vk_alloc(&device->vk.alloc, count * sizeof(*handles), 8U,
                      VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
   if (!moves->command_buffers || !handles) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto out;
   }

   result = vk_common_CreateCommandPool(
      device_h,
      &(VkCommandPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = queue->vk.queue_family_index,
      },
      NULL, &moves->pool);
   if (result != VK_SUCCESS)
      goto out;
   result = PVR_PER_ARCH(AllocateCommandBuffers)(
      device_h,
      &(VkCommandBufferAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = moves->pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = count,
      },
      handles);
   if (result != VK_SUCCESS)
      goto out;

   uint32_t inserted = 0U;
   simple_mtx_lock(&table->storage_mtx);
   gen = table->storage_submitted_gen;
   for (uint32_t i = 0U; i < app_count && result == VK_SUCCESS; i++) {
      const uint32_t next = to_cmd_buffer(submit->command_buffers[i])->fbcdc_home_gen;
      /* Destroying unused images on another thread can only make this fewer. */
      if (inserted < count && any_moves(table, gen, next)) {
         struct pvr_volcanic_cmd_buffer *cmd =
            pvr_volcanic_cmd_buffer_from_handle(handles[inserted]);
         result = record_moves(cmd, table, gen, next);
         moves->command_buffers[i + inserted++] = &cmd->vk;
      }
      moves->command_buffers[i + inserted] = submit->command_buffers[i];
      gen = next;
   }
   simple_mtx_unlock(&table->storage_mtx);
   if (result != VK_SUCCESS)
      goto out;

   moves->app_command_buffers = submit->command_buffers;
   moves->app_command_buffer_count = app_count;
   submit->command_buffers = moves->command_buffers;
   submit->command_buffer_count = app_count + inserted;

out:
   vk_free(&device->vk.alloc, handles);
   return result;
}

void pvr_volcanic_fbcdc_storage_end_moves(
   struct pvr_queue *queue,
   struct vk_queue_submit *submit,
   struct pvr_volcanic_fbcdc_moves *moves,
   bool submitted)
{
   struct pvr_device *device = queue->device;
   struct pvr_volcanic_fbcdc_table *table = device->volcanic.fbcdc_table;

   if (!moves->active)
      return;

   simple_mtx_assert_locked(&table->storage_submit_mtx);
   if (moves->app_command_buffers) {
      submit->command_buffers = moves->app_command_buffers;
      submit->command_buffer_count = moves->app_command_buffer_count;
   }
   if (moves->pool != VK_NULL_HANDLE) {
      vk_common_DestroyCommandPool(pvr_device_to_handle(device), moves->pool,
                                   NULL);
   }
   vk_free(&device->vk.alloc, moves->command_buffers);
   if (submitted)
      p_atomic_set(&table->storage_submitted_gen, moves->gen);
   moves->active = false;
}
