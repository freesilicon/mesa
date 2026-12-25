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
 * exception that barriers are needed for, see flush_overlap().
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
#include "pvr_volcanic_private.h"
#include "pvr_winsys.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "vk_log.h"

/* Command buffer state that recording a copy changes. */
struct shadow_sync {
   bool active;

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
find_state(struct pvr_volcanic_cmd_buffer *cmd, uint32_t id)
{
   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      if (state->id == id)
         return state;
   }
   return NULL;
}

static struct pvr_volcanic_fbcdc_shadow_state *
get_state(struct pvr_volcanic_cmd_buffer *cmd, uint32_t id)
{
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
   *state = (struct pvr_volcanic_fbcdc_shadow_state){ .id = id };
   return state;
}

static void set_dirty(struct pvr_volcanic_cmd_buffer *cmd,
                      struct pvr_volcanic_fbcdc_shadow_state *state,
                      bool dirty)
{
   cmd->dirty_fbcdc_shadows += dirty;
   cmd->dirty_fbcdc_shadows -= state->dirty;
   state->dirty = dirty;
}

/* End the current job, or interrupt the render. The next draw resumes it. */
static void begin_sync(struct pvr_volcanic_cmd_buffer *cmd,
                       struct shadow_sync *sync)
{
   if (sync->active)
      return;

   if (cmd->in_render_pass && cmd->current_sub_cmd &&
       cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
      pvr_volcanic_split_render(cmd);
   else
      pvr_volcanic_cmd_buffer_end_sub_cmd(cmd);

   *sync = (struct shadow_sync){
      .active = true,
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
   cmd->wait_lanes_pending = sync->wait_lanes | PVR_VOLCANIC_LANE_COMPUTE;
   cmd->geom_wait_frag_pending = sync->geom_wait_frag || !can_check_draws;
   cmd->geom_hazard_check_pending = sync->geom_hazard_check || can_check_draws;
   cmd->da_wait_reasons_pending = sync->da_wait_reasons;
   cmd->da_wait_src_stage_pending = sync->da_wait_src_stage;
   cmd->da_wait_dst_stage_pending = sync->da_wait_dst_stage;
   cmd->da_wait_src_access_pending = sync->da_wait_src_access;
   cmd->da_wait_dst_access_pending = sync->da_wait_dst_access;
   cmd->syncing_fbcdc_shadows = false;
}

static void copy_image(struct pvr_volcanic_cmd_buffer *cmd,
                       struct shadow_sync *sync,
                       struct pvr_image *image,
                       bool to_shadow)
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
      list_entry(link, struct pvr_volcanic_sub_cmd, link)->fbcdc_storage_id =
         image->fbcdc.storage_id;
   }

   if (unlikely(cmd->device->volcanic.draw_attr)) {
      pvr_volcanic_draw_attr_record_fbcdc_shadow(
         cmd->device->volcanic.draw_attr,
         to_shadow ? PVR_DA_FBCDC_SHADOW_DECOMPRESS
                   : PVR_DA_FBCDC_SHADOW_RECOMPRESS);
   }
}

static void flush_state(struct pvr_volcanic_cmd_buffer *cmd,
                        struct shadow_sync *sync,
                        struct pvr_volcanic_fbcdc_shadow_state *state)
{
   if (!state->dirty)
      return;

   struct pvr_image *image =
      pvr_volcanic_fbcdc_storage_image_locked(cmd->device, state->id);
   if (image)
      copy_image(cmd, sync, image, false);
   set_dirty(cmd, state, false);
}

static void flush_all(struct pvr_volcanic_cmd_buffer *cmd,
                      struct shadow_sync *sync)
{
   if (!cmd->dirty_fbcdc_shadows)
      return;

   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state)
      flush_state(cmd, sync, state);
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

void pvr_volcanic_fbcdc_storage_end(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (!cmd->dirty_fbcdc_shadows)
      return;

   pvr_volcanic_fbcdc_storage_flush(cmd);
   /* The dependency of whatever uses the image next is on the shader write, not
    * on this copy.
    */
   cmd->wait_lanes_pending = PVR_VOLCANIC_LANE_ALL;
   cmd->geom_wait_frag_pending = true;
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
      if (color_views[i] && pvr_image_view_get_image(color_views[i]) == image)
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
   struct pvr_volcanic_fbcdc_shadow_state *state =
      get_state(cmd, image->fbcdc.storage_id);
   if (!state)
      return false;
   if (!state->valid) {
      assert(!state->dirty);
      copy_image(cmd, sync, image, true);
      state->valid = true;
   }
   if (may_write)
      set_dirty(cmd, state, true);
   return true;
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
   return (binding->offset / (uint32_t)sizeof(struct pvr_image_descriptor)) +
          elem;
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
      if (lb->offset == ~0U || lb->descriptor_count == 0U)
         continue;
      if (lb->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
          !(lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT &&
            (lb->mutable_types_mask &
             BITFIELD_BIT(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))))
         continue;
      const uint32_t base = storage_slot(lb, 0U);
      if (slot >= base && slot < base + lb->descriptor_count) {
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
   unknown_images &= cmd->dirty_fbcdc_shadows != 0U;
   if (!ref_mask && !unknown_images && !unknown_storage)
      return;

   struct shadow_sync sync = { 0 };
   simple_mtx_lock(&table->storage_mtx);
   if (unknown_images)
      flush_all(cmd, &sync);

   /* Flush first, in case one image is used both ways. */
   for (uint32_t storage = 0U; storage < 2U; storage++) {
      u_foreach_bit (s, ref_mask) {
         for (uint32_t i = 0U; i < sets[s]->fbcdc_storage_ref_count; i++) {
            const uint32_t ref = sets[s]->fbcdc_storage_refs[i];
            if (!ref || (ref & 1U) != storage)
               continue;

            if (!storage) {
               struct pvr_volcanic_fbcdc_shadow_state *state =
                  find_state(cmd, ref >> 1);
               if (state)
                  flush_state(cmd, &sync, state);
               continue;
            }

            bool may_write = true;
            if (!storage_ref_usage(usage, sets[s], s, i, &may_write))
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

void pvr_volcanic_fbcdc_storage_access(struct pvr_volcanic_cmd_buffer *cmd,
                                       const struct pvr_image *image,
                                       bool write)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !image || !image->fbcdc.storage_id)
      return;

   struct pvr_volcanic_fbcdc_shadow_state *state =
      find_state(cmd, image->fbcdc.storage_id);
   if (!state)
      return;

   if (state->dirty) {
      struct shadow_sync sync = { 0 };
      simple_mtx_lock(&table->storage_mtx);
      flush_state(cmd, &sync, state);
      end_sync(cmd, &sync);
      simple_mtx_unlock(&table->storage_mtx);
   }
   if (write)
      state->valid = false;
}

void pvr_volcanic_fbcdc_storage_begin_rendering(
   struct pvr_volcanic_cmd_buffer *cmd,
   const VkRenderingInfo *info)
{
   if (!storage_table(cmd))
      return;

   /* Whatever the render samples would otherwise have to interrupt it. */
   pvr_volcanic_fbcdc_storage_flush(cmd);

   if (!info->pColorAttachments)
      return;
   for (uint32_t i = 0U; i < info->colorAttachmentCount; i++) {
      const struct pvr_image_view *view =
         pvr_image_view_from_handle(info->pColorAttachments[i].imageView);
      if (view) {
         pvr_volcanic_fbcdc_storage_access(cmd,
                                           pvr_image_view_get_image(view),
                                           true);
      }
   }
}

/* A barrier can be where other resources in the same memory take over. Images
 * whose shadow is dirty have to be written before that, not at the end of the
 * command buffer.
 */
static void flush_overlap(struct pvr_volcanic_cmd_buffer *cmd,
                          struct shadow_sync *sync,
                          const struct pvr_winsys_vma *vma,
                          uint64_t size)
{
   if (!vma || !vma->bo || !cmd->dirty_fbcdc_shadows)
      return;

   util_dynarray_foreach (&cmd->fbcdc_shadows,
                          struct pvr_volcanic_fbcdc_shadow_state,
                          state) {
      if (!state->dirty)
         continue;
      const struct pvr_image *image =
         pvr_volcanic_fbcdc_storage_image_locked(cmd->device, state->id);
      if (image && image->vma != vma && image->vma->bo == vma->bo &&
          image->vma->bo_offset < vma->bo_offset + size &&
          vma->bo_offset < image->vma->bo_offset + image->total_size)
         flush_state(cmd, sync, state);
   }
}

void pvr_volcanic_fbcdc_storage_barrier(struct pvr_volcanic_cmd_buffer *cmd,
                                        const VkDependencyInfo *info)
{
   struct pvr_volcanic_fbcdc_table *table = storage_table(cmd);
   if (!table || !info ||
       (!info->imageMemoryBarrierCount &&
        (!info->bufferMemoryBarrierCount || !cmd->dirty_fbcdc_shadows)))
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
         struct pvr_volcanic_fbcdc_shadow_state *state =
            get_state(cmd, image->fbcdc.storage_id);
         if (!state)
            break;
         set_dirty(cmd, state, false);
         state->valid = true;
      }
      flush_overlap(cmd, &sync, image->vma, image->total_size);
   }
   for (uint32_t i = 0U; i < info->bufferMemoryBarrierCount; i++) {
      const struct pvr_buffer *buffer =
         pvr_buffer_from_handle(info->pBufferMemoryBarriers[i].buffer);
      if (buffer)
         flush_overlap(cmd, &sync, buffer->vma, buffer->vk.size);
   }
   end_sync(cmd, &sync);
   simple_mtx_unlock(&table->storage_mtx);
}

void pvr_volcanic_fbcdc_storage_submit(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (!cmd->has_fbcdc_shadow_copies)
      return;

   struct pvr_volcanic_fbcdc_table *table = cmd->device->volcanic.fbcdc_table;
   simple_mtx_lock(&table->storage_mtx);
   list_for_each_entry (struct pvr_volcanic_sub_cmd, sub, &cmd->sub_cmds, link) {
      if (sub->fbcdc_storage_id) {
         const struct pvr_image *image =
            pvr_volcanic_fbcdc_storage_image_locked(cmd->device,
                                                    sub->fbcdc_storage_id);
         sub->fbcdc_storage_skip = !image || !image->fbcdc.storage_used;
      }
   }
   simple_mtx_unlock(&table->storage_mtx);
}
