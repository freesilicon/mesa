/*
 * Copyright © 2026 Omamobile Contributors
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "hwdef/pvr_hw_utils.h"
#include "hwdef/rogue_hw_defs.h"
#include "hwdef/volcanic_hw_utils.h"
#include "pco/pco.h"
#include "pco/pco_volcanic_isa.h"
#include "pds/pvr_pds.h"
#include "pvr_bo.h"
#include "pvr_buffer.h"
#include "pvr_csb.h"
#include "pvr_debug.h"
#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_iface.h"
#include "pvr_image.h"
#include "pvr_formats.h"
#include "pvr_rt_dataset.h"
#include "util/u_atomic.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_query.h"
#include "pvr_queue.h"
#include "pvr_volcanic_csb.h"
#include "pvr_volcanic_diag_telemetry.h"
#include "pvr_volcanic_draw_attr.h"
#include "pvr_volcanic_fbcdc_storage.h"
#include "pvr_volcanic_private.h"
#include "pvr_volcanic_shader_layout.h"
#include "pvr_volcanic_tess_grid.h"
#include "util/bitscan.h"
#include "util/format/format_utils.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"
#include "util/u_overflow.h"
#include "vk_alloc.h"
#include "vk_command_buffer.h"
#include "vk_command_pool.h"
#include "vk_common_entrypoints.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_log.h"
#include "vk_synchronization.h"

bool
pvr_volcanic_rt_dataset_is_idle(struct pvr_rt_dataset *rt_dataset)
{
   if (!rt_dataset || !rt_dataset->volcanic_slot_sync_init)
      return true;

   mtx_lock(&rt_dataset->volcanic_slot_mtx);
   bool idle = true;
   for (uint32_t i = 0U; i < ARRAY_SIZE(rt_dataset->rt_datas); i++) {
      if (rt_dataset->rt_datas[i].slot_busy) {
         idle = false;
         break;
      }
      if (rt_dataset->rt_datas[i].inflight_sync_fd >= 0) {
         const int poll_ret =
            pvr_sync_fd_poll_ready(rt_dataset->rt_datas[i].inflight_sync_fd);
         if (poll_ret > 0) {
            close(rt_dataset->rt_datas[i].inflight_sync_fd);
            rt_dataset->rt_datas[i].inflight_sync_fd = -1;
         } else {
            idle = false;
            break;
         }
      } else if (rt_dataset->rt_datas[i].inflight_seq > 0ULL) {
         const int poll_ret = pvr_volcanic_queue_seq_poll_ready(
            rt_dataset->device,
            rt_dataset->rt_datas[i].inflight_queue_idx,
            rt_dataset->rt_datas[i].inflight_seq);
         if (poll_ret > 0) {
            rt_dataset->rt_datas[i].inflight_queue_idx = UINT32_MAX;
            rt_dataset->rt_datas[i].inflight_seq = 0ULL;
         } else {
            idle = false;
            break;
         }
      }
   }
   mtx_unlock(&rt_dataset->volcanic_slot_mtx);
   return idle;
}

static inline uint32_t pvr_volcanic_ptr_hash(const void *ptr)
{
   uintptr_t v = (uintptr_t)ptr;
   v ^= v >> 17;
   v *= UINT64_C(0x9e3779b97f4a7c15);
   v ^= v >> 15;
   return (uint32_t)v;
}

void pvr_volcanic_rt_cache_promote_mru_locked(struct pvr_device *device,
                                              uint32_t idx)
{
   struct pvr_volcanic_rt_cache_entry *cache =
      &device->volcanic_rt_cache.entries[0];
   const uint32_t count = device->volcanic_rt_cache.count;
   if (idx + 1U < count) {
      const struct pvr_volcanic_rt_cache_entry hit = cache[idx];
      memmove(&cache[idx],
              &cache[idx + 1U],
              (count - 1U - idx) * sizeof(cache[0]));
      cache[count - 1U] = hit;
   }
}

VkResult pvr_volcanic_rt_cache_get(struct pvr_device *device,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t samples,
                                   uint32_t layers,
                                   struct pvr_rt_dataset **rt_dataset_out)
{
   struct pvr_volcanic_rt_cache_entry *cache =
      &device->volcanic_rt_cache.entries[0];
   struct pvr_rt_dataset *rt = NULL;
   struct pvr_rt_dataset *evicted = NULL;

   *rt_dataset_out = NULL;
   width = MAX2(width, 1U);
   height = MAX2(height, 1U);
   samples = MAX2(samples, 1U);
   layers = MAX2(layers, 1U);

   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      if (cache[i].width == width && cache[i].height == height &&
          cache[i].samples == samples && cache[i].layers == layers) {
         rt = cache[i].rt_dataset;
         p_atomic_inc(&rt->ref_count);
         pvr_volcanic_rt_cache_promote_mru_locked(device, i);
         break;
      }
   }
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   if (rt) {
      *rt_dataset_out = rt;
      return VK_SUCCESS;
   }

   VkResult res = pvr_volcanic_render_target_dataset_create(device,
                                                            width,
                                                            height,
                                                            samples,
                                                            layers,
                                                            &rt);
   if (res != VK_SUCCESS)
      return res;

   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   /* Re-check under lock (another thread may have inserted). */
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      if (cache[i].width == width && cache[i].height == height &&
          cache[i].samples == samples && cache[i].layers == layers) {
         struct pvr_rt_dataset *existing = cache[i].rt_dataset;
         p_atomic_inc(&existing->ref_count);
         simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
         pvr_volcanic_render_target_dataset_destroy(rt);
         *rt_dataset_out = existing;
         return VK_SUCCESS;
      }
   }
   bool can_insert = device->volcanic_rt_cache.count < PVR_VOLCANIC_RT_CACHE_MAX;
   /* Each dataset pins at least 1 MiB of local free-list backing. Reuse
    * cache-only slots early, but allow a larger live or in-flight set.
    */
   if (device->volcanic_rt_cache.count >= PVR_VOLCANIC_RT_CACHE_REUSE_LIMIT &&
       !p_atomic_read(&device->volcanic_unquiesced_loss) &&
       !device->ws->compute_teardown_unquiesced) {
      for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
         if (can_insert && p_atomic_read(&cache[i].rt_dataset->ref_count) != 1)
            continue;
         if (pvr_volcanic_rt_dataset_is_idle(cache[i].rt_dataset)) {
            evicted = cache[i].rt_dataset;
            if (i + 1U < device->volcanic_rt_cache.count) {
               memmove(&cache[i],
                       &cache[i + 1U],
                       (device->volcanic_rt_cache.count - 1U - i) *
                          sizeof(cache[0]));
            }
            device->volcanic_rt_cache.count--;
            can_insert = true;
            break;
         }
      }
   }
   if (can_insert) {
      uint32_t idx = device->volcanic_rt_cache.count++;
      cache[idx].rt_dataset = rt;
      p_atomic_inc(&rt->ref_count);
      cache[idx].width = width;
      cache[idx].height = height;
      cache[idx].samples = samples;
      cache[idx].layers = layers;
   }
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
   if (evicted)
      pvr_volcanic_render_target_dataset_destroy(evicted);
   *rt_dataset_out = rt;
   return VK_SUCCESS;
}

void pvr_volcanic_rt_cache_fini(struct pvr_device *device, bool unquiesced)
{
   simple_mtx_lock(&device->volcanic_rt_cache.mtx);
   for (uint32_t i = 0U; i < device->volcanic_rt_cache.count; i++) {
      struct pvr_rt_dataset *rt_dataset =
         device->volcanic_rt_cache.entries[i].rt_dataset;
      if (unquiesced)
         pvr_volcanic_render_target_dataset_destroy_unquiesced_host(rt_dataset);
      else
         pvr_volcanic_render_target_dataset_destroy(rt_dataset);
   }
   if (unquiesced) {
      pvr_volcanic_render_target_dataset_destroy_unquiesced_host(
         device->volcanic_rt_cache.last_dump);
   } else {
      pvr_volcanic_render_target_dataset_destroy(
         device->volcanic_rt_cache.last_dump);
   }
   device->volcanic_rt_cache.last_dump = NULL;
   device->volcanic_rt_cache.count = 0U;
   simple_mtx_unlock(&device->volcanic_rt_cache.mtx);
}

static bool pvr_volcanic_csb_buffer_extend(struct pvr_csb *csb)
{
   const uint32_t stream_link_space =
      PVR_DW_TO_BYTES(pvr_cmd_length(CDMCTRL_STREAM_LINK0) +
                      pvr_cmd_length(CDMCTRL_STREAM_LINK1));
   const uint32_t stream_reserved_space =
      stream_link_space + VOLCANIC_CDMCTRL_GUARD_SIZE_DEFAULT;
   const uint32_t cache_line_size =
      pvr_get_slc_cache_line_size(&csb->device->pdevice->dev_info);
   /* Keep short streams small. Amortize links once a compute stream grows. */
   const uint32_t bo_size =
      csb->pvr_bo
         ? 16U * 1024U
         : PVR_CMD_BUFFER_CSB_BO_SIZE;
   size_t current_state_update_size = 0;
   struct pvr_bo *pvr_bo = NULL;
   VkResult result;

   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE);
   if (csb->recycle_bo_list && bo_size == PVR_CMD_BUFFER_CSB_BO_SIZE &&
       !list_is_empty(csb->recycle_bo_list)) {
      pvr_bo = list_first_entry(csb->recycle_bo_list, struct pvr_bo, link);
      list_del(&pvr_bo->link);
   } else if (bo_size == PVR_CMD_BUFFER_CSB_BO_SIZE) {
      result = pvr_bo_alloc_cached(&csb->device->suballoc_csb,
                                   bo_size,
                                   cache_line_size,
                                   &pvr_bo);
      if (result != VK_SUCCESS) {
         vk_error(csb->device, result);
         csb->status = result;
         return false;
      }
   } else {
      result = pvr_bo_alloc(csb->device,
                            csb->device->heaps.general_heap,
                            bo_size,
                            cache_line_size,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                            &pvr_bo);
      if (result != VK_SUCCESS) {
         vk_error(csb->device, result);
         csb->status = result;
         return false;
      }
   }

   if (csb->pvr_bo) {
      void *new_buffer = pvr_bo->bo->map;

      if (csb->relocation_mark && csb->next >= csb->relocation_mark) {
         current_state_update_size =
            (uint8_t *)csb->next - (uint8_t *)csb->relocation_mark;
         memcpy(new_buffer, csb->relocation_mark, current_state_update_size);
         csb->next = csb->relocation_mark;
      }

#if MESA_DEBUG
      if (csb->relocation_mark_status == PVR_CSB_RELOCATION_MARK_SET)
         csb->relocation_mark_status = PVR_CSB_RELOCATION_MARK_SET_AND_CONSUMED;
#endif

      csb->end = (uint8_t *)csb->end + stream_link_space;
      assert((uint8_t *)csb->next + stream_link_space <= (uint8_t *)csb->end);

      uint32_t link_dwords[2];
      pvr_volcanic_pack_cdm_stream_link(pvr_bo->vma->dev_addr, link_dwords);
      memcpy(csb->next, link_dwords, sizeof(link_dwords));
      csb->next = (uint8_t *)csb->next + sizeof(link_dwords);
   }

   csb->pvr_bo = pvr_bo;
   csb->start = pvr_bo->bo->map;
   csb->end = (uint8_t *)csb->start + pvr_bo->bo->size - stream_reserved_space;
   csb->next = (uint8_t *)csb->start + current_state_update_size;

   list_addtail(&pvr_bo->link, &csb->pvr_bo_list);

   return true;
}

void *PVR_PER_ARCH(csb_alloc_dwords)(struct pvr_csb *csb, uint32_t num_dwords)
{
   const uint32_t required_space = PVR_DW_TO_BYTES(num_dwords);
   void *p;

   if (csb->status != VK_SUCCESS)
      return NULL;

   if (csb->stream_type == PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED) {
      /* Start with room for a few dozen draws instead of reallocating and
       * copying the stream after the first few packets. This is only a hint:
       * on failure grow_bytes still tries the actual request below.
       */
      const unsigned initial_size = 2048U;
      if (unlikely(!csb->deferred_cs_mem.capacity) && required_space < initial_size) {
         UNUSED void *reserved =
            util_dynarray_ensure_cap(&csb->deferred_cs_mem, initial_size);
      }

      p = util_dynarray_grow_bytes(&csb->deferred_cs_mem, 1, required_space);
      if (!p)
         csb->status = vk_error(csb->device, VK_ERROR_OUT_OF_HOST_MEMORY);

      return p;
   }

   if ((uint8_t *)csb->next + required_space > (uint8_t *)csb->end) {
      if (!pvr_volcanic_csb_buffer_extend(csb))
         return NULL;
   }

   p = csb->next;
   csb->next = (uint8_t *)csb->next + required_space;
   assert(csb->next <= csb->end);

   return p;
}

VkResult PVR_PER_ARCH(csb_copy)(struct pvr_csb *csb_dst,
                                struct pvr_csb *csb_src)
{
   const uint32_t size = csb_src->deferred_cs_mem.size;
   void *dst;

   if (size == 0U)
      return VK_SUCCESS;

   dst = PVR_PER_ARCH(csb_alloc_dwords)(csb_dst, size / sizeof(uint32_t));
   if (!dst)
      return csb_dst->status;

   memcpy(dst, csb_src->deferred_cs_mem.data, size);
   return VK_SUCCESS;
}

void PVR_PER_ARCH(csb_emit_link)(struct pvr_csb *csb,
                                 pvr_dev_addr_t addr,
                                 bool ret)
{
   assert(csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE && !ret);

   pvr_csb_set_relocation_mark(csb);

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK0, link) {
      link.link_addrmsb = addr;
   }

   pvr_csb_emit (csb, CDMCTRL_STREAM_LINK1, link) {
      link.link_addrlsb = addr;
   }

   pvr_csb_clear_relocation_mark(csb);
}

VkResult PVR_PER_ARCH(csb_emit_return)(struct pvr_csb *csb)
{
   /* Volcanic DCE links secondary streams via the resident Handle Buffer; no
    * inline return opcode is emitted inside component streams.
    */
   return pvr_csb_get_status(csb);
}

static void pvr_volcanic_pack_usc_drain(const struct pvr_device *device,
                                        uint32_t *dwords)
{
   const struct pvr_pds_upload *drain = &device->nop_program.pds;
   if (device->nop_program.consts) {
      pvr_volcanic_pack_cdm_usc_flush_kernel(
         PVR_DEV_ADDR(drain->data_offset),
         PVR_DEV_ADDR(drain->code_offset),
         DIV_ROUND_UP(drain->data_size, 4U),
         1U,
         volcanic_get_max_instances_per_task(&device->pdevice->dev_info),
         dwords);
   } else {
      pvr_volcanic_pack_cdm_usc_drain_kernel(PVR_DEV_ADDR(drain->data_offset),
                                             PVR_DEV_ADDR(drain->code_offset),
                                             DIV_ROUND_UP(drain->data_size, 4U),
                                             dwords);
   }
}

static VkResult pvr_volcanic_terminate_compute(struct pvr_csb *csb,
                                               bool already_fenced)
{
   const struct pvr_pds_upload *fence =
      &csb->device->pds_compute_fence_program;
   const uint32_t cdm_csf = PVR_GET_FEATURE_VALUE(&csb->device->pdevice->dev_info,
                                                  cdm_control_stream_format,
                                                  5U);
   const struct pvr_pds_upload *usc_drain = &csb->device->nop_program.pds;
   const bool emit_usc_drain = !already_fenced && usc_drain->pvr_bo;

   if (cdm_csf < 5U) {
      const uint32_t term_dw = (emit_usc_drain ? 8U : 0U) + 1U;
      pvr_csb_set_relocation_mark(csb);
      uint32_t *dwords = pvr_arch_csb_alloc_dwords(csb, term_dw);
      if (dwords) {
         uint32_t *p = dwords;
         if (emit_usc_drain) {
            pvr_volcanic_pack_usc_drain(csb->device, p);
            p += 8U;
         }
         *p = pvr_volcanic_pack_cdm_terminate();
      }
      pvr_csb_clear_relocation_mark(csb);
      return pvr_csb_get_status(csb);
   }

   /* On Volcanic DXT-48-1536 (CSF >= 5), block_type=2 (0x80000000) is STREAM_RETURN
    * (pops from CDM Stack State CR 0x0598), NOT STREAM_TERMINATE. Primary
    * CDM streams emit a non-terminating PDS fence block (block_type=3,
    * event_object_present=0, usc_common_shared=0) immediately followed by
    * an 8-dword COMPUTE_KERNEL_EXT (block_type=3) + BIT(28)
    * dealloc-fence-and-terminate block.
    */
   assert(fence->pvr_bo != NULL);

   const pvr_dev_addr_t fence_data = PVR_DEV_ADDR(fence->data_offset);
   const pvr_dev_addr_t fence_code = PVR_DEV_ADDR(fence->code_offset);
   const uint32_t fence_data_chunks = DIV_ROUND_UP(fence->data_size, 4U);
   const enum pvr_volcanic_cdm_bisect_mode bisect =
      csb->device->volcanic.cdm_bisect;
   const bool append_8000 =
      (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000 ||
       bisect == PVR_VOLCANIC_CDM_BISECT_FULL_8000);
   const uint32_t term_dw =
      8U * (1U + !already_fenced + emit_usc_drain) + append_8000;

   pvr_csb_set_relocation_mark(csb);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(csb, term_dw);
   if (dwords) {
      uint32_t *p = dwords;
      if (emit_usc_drain) {
         pvr_volcanic_pack_usc_drain(csb->device, p);
         p += 8U;
      }
      if (!already_fenced) {
         pvr_volcanic_pack_cdm_fence_kernel(fence_data,
                                            fence_code,
                                            fence_data_chunks,
                                            p);
         p += 8U;
      }
      pvr_volcanic_pack_cdm_terminate_kernel(fence_data,
                                             fence_code,
                                             fence_data_chunks,
                                             p);
      p += 8U;
      if (append_8000)
         *p = pvr_volcanic_pack_cdm_terminate();
   }
   pvr_csb_clear_relocation_mark(csb);
   return pvr_csb_get_status(csb);
}

VkResult PVR_PER_ARCH(csb_emit_terminate)(struct pvr_csb *csb)
{
   if (csb->stream_type == PVR_CMD_STREAM_TYPE_COMPUTE)
      return pvr_volcanic_terminate_compute(csb, false);

   /* Graphics DCE terminate is emitted via DCE_PPP_STATE_UPDATE(word_count=3)
    * referencing a 3-dword PPP terminate packet in end_sub_cmd.
    */
   uint64_t *qw = pvr_arch_csb_alloc_dwords(csb, 2U);
   if (qw)
      *qw = pvr_volcanic_pack_dce_barrier();

   return pvr_csb_get_status(csb);
}

static struct pvr_volcanic_cmd_draw_caches *
pvr_volcanic_cmd_ensure_caches(struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   if (likely(cmd_buffer->caches))
      return cmd_buffer->caches;
   if (!cmd_buffer->vk.pool)
      return NULL;
   cmd_buffer->caches = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                                  sizeof(*cmd_buffer->caches),
                                  8U,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   return cmd_buffer->caches;
}

static void
pvr_volcanic_cmd_record_compute_bo(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   struct pvr_bo *bo)
{
   if (!bo)
      return;

   struct pvr_volcanic_cmd_draw_caches *caches =
      (likely(cmd_buffer->cache_gen != 0U)) ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
                                            : NULL;
   if (likely(caches)) {
      const uint32_t bucket =
         pvr_volcanic_ptr_hash(bo) & (PVR_VOLCANIC_RECORDED_BO_CACHE_BUCKETS - 1U);
      if ((caches->recorded_bo_cache[bucket * 2U].valid_gen == cmd_buffer->cache_gen &&
           caches->recorded_bo_cache[bucket * 2U].bo == bo) ||
          (caches->recorded_bo_cache[bucket * 2U + 1U].valid_gen == cmd_buffer->cache_gen &&
           caches->recorded_bo_cache[bucket * 2U + 1U].bo == bo))
         return;

      uint32_t cslot = bucket * 2U;
      if (caches->recorded_bo_cache[cslot].valid_gen == cmd_buffer->cache_gen) {
         cslot = caches->recorded_bo_cache[bucket * 2U + 1U].valid_gen != cmd_buffer->cache_gen
                    ? (bucket * 2U + 1U)
                    : (bucket * 2U + (caches->recorded_bo_cache_next++ & 1U));
      }
      const bool evicted =
         caches->recorded_bo_cache[cslot].valid_gen == cmd_buffer->cache_gen;
      caches->recorded_bo_cache[cslot].bo = bo;
      caches->recorded_bo_cache[cslot].valid_gen = cmd_buffer->cache_gen;
      if (likely(!evicted)) {
         if (unlikely(cmd_buffer->compute_pipeline_bos.capacity == 0U)) {
            if (!util_dynarray_ensure_cap(&cmd_buffer->compute_pipeline_bos,
                                          16U * sizeof(struct pvr_bo *))) {
               caches->recorded_bo_cache[cslot].valid_gen = 0U;
               cmd_buffer->status =
                  vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
               return;
            }
         }
         struct pvr_bo **slot =
            util_dynarray_grow(&cmd_buffer->compute_pipeline_bos,
                               struct pvr_bo *,
                               1U);
         if (!slot) {
            caches->recorded_bo_cache[cslot].valid_gen = 0U;
            cmd_buffer->status =
               vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
            return;
         }
         *slot = bo;
         return;
      }
   }

   util_dynarray_foreach (&cmd_buffer->compute_pipeline_bos,
                          struct pvr_bo *,
                          entry) {
      if (*entry == bo)
         return;
   }

   struct pvr_bo **slot =
      util_dynarray_grow(&cmd_buffer->compute_pipeline_bos,
                         struct pvr_bo *,
                         1U);
   if (!slot) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   *slot = bo;
}

static pvr_dev_addr_t
pvr_volcanic_alloc_arena_aligned(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                 struct pvr_volcanic_upload_chunk *chunk,
                                 struct pvr_suballocator *allocator,
                                 uint32_t default_chunk_size,
                                 size_t size,
                                 uint32_t alignment,
                                 void **map_out)
{
   const uint32_t align = MAX2(alignment, 16U);
   assert(util_is_power_of_two_nonzero(align));
   const uint64_t req_size = MAX2((uint64_t)size, UINT64_C(1));
   if (req_size > (uint64_t)UINT32_MAX - (uint64_t)align) {
      cmd_buffer->status = vk_error(cmd_buffer->device,
                                    VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return PVR_DEV_ADDR_INVALID;
   }
   const uint64_t aligned_size64 = ALIGN_POT(req_size, (uint64_t)align);
   const uint32_t aligned_size = (uint32_t)aligned_size64;

   uint64_t aligned_offset =
      chunk->bo ? ALIGN_POT((uint64_t)chunk->next_offset, (uint64_t)align) : 0ULL;
   if (chunk->bo && aligned_offset <= chunk->bo->size &&
       aligned_size64 <= (uint64_t)chunk->bo->size - aligned_offset &&
       aligned_offset + aligned_size64 <= UINT32_MAX) {
      chunk->next_offset = (uint32_t)(aligned_offset + aligned_size64);
      if (map_out) {
         *map_out = (uint8_t *)pvr_bo_suballoc_get_map_addr(chunk->bo) +
                    aligned_offset;
      }
      return PVR_DEV_ADDR_OFFSET(chunk->bo->dev_addr, aligned_offset);
   }

   /* Retain every chunk until reset, including those no longer current.
    * The new allocation always becomes the current chunk, sized to hold
    * the request, so the chunk state describes the most recent upload.
    */
   struct pvr_suballoc_bo *bo;
   const uint32_t chunk_size = MAX2(default_chunk_size, aligned_size);
   VkResult result = pvr_bo_suballoc(allocator, chunk_size, align, false, &bo);
   if (result != VK_SUCCESS) {
      cmd_buffer->status = result;
      return PVR_DEV_ADDR_INVALID;
   }

   if (chunk->bo)
      chunk->bo->used_size = chunk->next_offset;
   list_addtail(&bo->link, &cmd_buffer->suballoc_bo_list);
   *chunk = (struct pvr_volcanic_upload_chunk){
      .bo = bo,
      .next_offset = aligned_size,
   };
   bo->used_size = aligned_size;

   if (map_out)
      *map_out = pvr_bo_suballoc_get_map_addr(bo);
   return bo->dev_addr;
}

static void *
pvr_volcanic_alloc_upload_aligned(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  struct pvr_volcanic_upload_chunk *chunk,
                                  struct pvr_suballocator *allocator,
                                  size_t size,
                                  uint32_t alignment,
                                  pvr_dev_addr_t *addr)
{
   void *map = NULL;
   /* An expansion lives for a single render pass rather than an entire
    * command buffer. Pack small passes into the same backing BO.
    *
    * A chunk is a reservation: every live recorded command buffer holds
    * one chunk per heap it uploads to until it is reset, so a flat 64 KiB
    * reservation charges 64 KiB of heap address space per command buffer
    * per heap. A few hundred live buffers exhaust a small heap window
    * (256 buffers x 64 KiB = 16 MiB) and recording starts failing with
    * VK_ERROR_OUT_OF_DEVICE_MEMORY even though only a few KiB per buffer
    * are actually uploaded. Size the reservation to the request instead,
    * rounded up to a page: small uploads pack by the KiB and large ones
    * keep the old granularity.
    */
   uint32_t chunk_size = 4096U;
   if (!cmd_buffer->expand_queue) {
      const uint64_t want =
         ALIGN_POT((uint64_t)MAX2(size, (size_t)4096U), (uint64_t)4096U);
      chunk_size = (uint32_t)MIN2(want, (uint64_t)65536U);
   }
   *addr = pvr_volcanic_alloc_arena_aligned(cmd_buffer, chunk, allocator,
                                            chunk_size, size, alignment, &map);
   return map;
}

static VkResult
pvr_volcanic_alloc_tess_gpu(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                            uint64_t size,
                            uint64_t *va_out)
{
   const pvr_dev_addr_t addr = pvr_volcanic_alloc_arena_aligned(
      cmd_buffer,
      &cmd_buffer->tess_gpu_upload,
      &cmd_buffer->device->suballoc_tess_gpu,
      PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE,
      (size_t)MAX2(size, 64ULL),
      64U,
      NULL);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;
   *va_out = addr.addr;
   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_alloc_tess_uncached(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                 uint64_t size,
                                 uint64_t *va_out,
                                 void **map_out)
{
   void *map = NULL;
   const pvr_dev_addr_t addr = pvr_volcanic_alloc_arena_aligned(
      cmd_buffer,
      &cmd_buffer->general_uncached_upload,
      &cmd_buffer->device->suballoc_general_uncached,
      65536U,
      (size_t)MAX2(size, 64ULL),
      64U,
      &map);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;
   *va_out = addr.addr;
   if (map_out)
      *map_out = map;
   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_alloc_gs_scratch(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              uint64_t size,
                              uint64_t *va_out,
                              void **map_out)
{
   void *map = NULL;
   const pvr_dev_addr_t addr = pvr_volcanic_alloc_arena_aligned(
      cmd_buffer,
      &cmd_buffer->gs_scratch_upload,
      &cmd_buffer->device->suballoc_gs_scratch,
      PVR_VOLCANIC_GS_SCRATCH_SUBALLOCATOR_SIZE,
      (size_t)MAX2(size, 64ULL),
      64U,
      &map);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;
   *va_out = addr.addr;
   if (map_out)
      *map_out = map;
   return VK_SUCCESS;
}

static bool
pvr_volcanic_tex_state_index(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                             const struct pvr_winsys_heap *heap,
                             pvr_dev_addr_t addr,
                             uint32_t extra_slots,
                             uint32_t *index_out)
{
   if (!heap || addr.addr < heap->base_addr.addr) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const uint64_t off = addr.addr - heap->base_addr.addr;
   if (off >= heap->size || (off & 0xfULL) != 0ULL ||
       (off >> 4) > (uint64_t)UINT32_MAX - extra_slots) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   *index_out = (uint32_t)(off >> 4);
   return true;
}

static void *
pvr_volcanic_cmd_upload_in_heap(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                struct pvr_winsys_heap *heap,
                                size_t size,
                                uint32_t alignment,
                                const void *init_data,
                                pvr_dev_addr_t *addr_out)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_volcanic_upload_chunk *chunk;
   struct pvr_suballocator *allocator;

   if (!heap) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }

   if (heap == device->heaps.texture_state_heap) {
      chunk = &cmd_buffer->tex_state_upload;
      allocator = &device->suballoc_texture_state;
   } else if (heap == device->heaps.vdm_dce_heap) {
      chunk = &cmd_buffer->vdm_dce_upload;
      allocator = &device->suballoc_vdm_dce;
   } else if (heap == device->heaps.general_heap) {
      chunk = &cmd_buffer->shared_regs_upload;
      allocator = &device->suballoc_general;
   } else {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return NULL;
   }

   const size_t alloc_size =
      (heap == device->heaps.texture_state_heap) ? MAX2(size, 64U) : size;
   void *map = pvr_volcanic_alloc_upload_aligned(cmd_buffer,
                                                 chunk,
                                                 allocator,
                                                 alloc_size,
                                                 alignment,
                                                 addr_out);
   if (!map)
      return NULL;

   if (init_data && size > 0U) {
      memcpy(map, init_data, size);
      if (size < alloc_size)
         memset((uint8_t *)map + size, 0, alloc_size - size);
   } else {
      memset(map, 0, alloc_size);
   }

   return map;
}

static bool
pvr_volcanic_upload_tex_state_cached(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     const void *data,
                                     uint32_t size,
                                     uint32_t extra_slots,
                                     uint32_t *index_out)
{
   assert(size == 16U || size == 32U || size == 48U);
   struct pvr_winsys_heap *heap = cmd_buffer->device->heaps.texture_state_heap;
   if (!heap) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   uint64_t words[6] = { 0 };
   memcpy(words, data, size);

   struct pvr_volcanic_cmd_draw_caches *caches =
      pvr_volcanic_cmd_ensure_caches(cmd_buffer);
   struct pvr_volcanic_tex_state_cache_entry *slot = NULL;
   if (caches &&
       pvr_volcanic_tex_state_cache_lookup(caches->tex_state_cache,
                                           &caches->tex_state_cache_next,
                                           cmd_buffer->cache_gen,
                                           words, size, &slot)) {
      *index_out = slot->base_idx;
      return true;
   }

   pvr_dev_addr_t tex_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload_in_heap(cmd_buffer,
                                        heap,
                                        size,
                                        128U,
                                        words,
                                        &tex_addr))
      return false;

   uint32_t idx = 0U;
   if (!pvr_volcanic_tex_state_index(cmd_buffer, heap, tex_addr, extra_slots,
                                     &idx))
      return false;

   if (slot && cmd_buffer->cache_gen != 0U) {
      memcpy(slot->words, words, size);
      slot->valid_gen = cmd_buffer->cache_gen;
      slot->size = size;
      slot->base_idx = idx;
   }
   *index_out = idx;
   return true;
}

static void *
pvr_volcanic_cmd_upload(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                        size_t size,
                        uint32_t alignment,
                        const void *init_data,
                        pvr_dev_addr_t *addr_out)
{
   return pvr_volcanic_cmd_upload_in_heap(cmd_buffer,
                                          cmd_buffer->device->heaps.general_heap,
                                          size,
                                          alignment,
                                          init_data,
                                          addr_out);
}

static bool
pvr_volcanic_cmd_upload_pds(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                            const uint32_t *data,
                            uint32_t data_size_dwords,
                            const uint32_t *code,
                            uint32_t code_size_dwords,
                            uint32_t *data_offset_out,
                            uint32_t *code_offset_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!device->heaps.pds_heap || !device->suballoc_pds.heap) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const size_t data_size = PVR_DW_TO_BYTES(data_size_dwords);
   const size_t code_size = PVR_DW_TO_BYTES(code_size_dwords);
   const size_t data_aligned_size = ALIGN_POT(data_size, 16U);
   const size_t code_aligned_size = ALIGN_POT(code_size, 16U);
   const size_t code_rel = code ? data_aligned_size : 0U;
   const size_t total_size =
      code ? (code_rel + code_aligned_size) : data_aligned_size;

   assert(code || data);
   assert(!code || code_size_dwords != 0U);
   assert(!data || data_size_dwords != 0U);

   pvr_dev_addr_t base_addr = PVR_DEV_ADDR_INVALID;
   void *map = pvr_volcanic_alloc_upload_aligned(cmd_buffer,
                                                 &cmd_buffer->shared_pds_upload,
                                                 &device->suballoc_pds,
                                                 total_size,
                                                 16U,
                                                 &base_addr);
   if (!map)
      return false;

   if (data) {
      memcpy(map, data, data_size);
      if (data_size < data_aligned_size)
         memset((uint8_t *)map + data_size, 0, data_aligned_size - data_size);
      if (data_offset_out) {
         *data_offset_out =
            (uint32_t)(base_addr.addr - device->heaps.pds_heap->base_addr.addr);
      }
   } else {
      if (data_aligned_size > 0U)
         memset(map, 0, data_aligned_size);
      if (data_offset_out)
         *data_offset_out = 0U;
   }

   if (code) {
      memcpy((uint8_t *)map + code_rel, code, code_size);
      if (code_size < code_aligned_size)
         memset((uint8_t *)map + code_rel + code_size, 0,
                code_aligned_size - code_size);
      if (code_offset_out) {
         *code_offset_out =
            (uint32_t)((base_addr.addr + code_rel) -
                       device->heaps.pds_heap->base_addr.addr);
      }
   } else if (code_offset_out) {
      *code_offset_out = 0U;
   }

   return true;
}

static bool
pvr_volcanic_cmd_upload_usc(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                            const void *code,
                            size_t code_size,
                            pvr_dev_addr_t *addr_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (!device->heaps.usc_heap || !device->suballoc_usc.heap) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }

   const uint32_t cache_line =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   /* Over-allocate by one max instruction length for USC prefetch safety. */
   const size_t total_size = code_size + ROGUE_MAX_INSTR_BYTES;
   void *map = pvr_volcanic_alloc_upload_aligned(cmd_buffer,
                                                 &cmd_buffer->usc_upload,
                                                 &device->suballoc_usc,
                                                 total_size,
                                                 cache_line,
                                                 addr_out);
   if (!map)
      return false;

   memcpy(map, code, code_size);
   memset((uint8_t *)map + code_size, 0, ROGUE_MAX_INSTR_BYTES);
   return true;
}

static bool
pvr_volcanic_cmd_get_cached_usc(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                const uint32_t *words,
                                uint32_t dwords,
                                pvr_dev_addr_t *addr_out)
{
   struct pvr_device *device = cmd_buffer->device;
   if (dwords == 0U || dwords > PVR_VOLCANIC_USC_PROG_CACHE_MAX_DW ||
       !device->heaps.usc_heap)
      return pvr_volcanic_cmd_upload_usc(
         cmd_buffer, words, dwords * sizeof(uint32_t), addr_out);

   const uint64_t h = pvr_volcanic_usc_prog_cache_hash(words, dwords);

   simple_mtx_lock(&device->volcanic.usc_prog_cache_mtx);
   bool hit = false;
   struct pvr_volcanic_usc_prog_cache_entry *slot =
      pvr_volcanic_usc_prog_cache_probe(device->volcanic.usc_prog_cache,
                                        h,
                                        words,
                                        dwords,
                                        &hit);
   if (hit) {
      *addr_out = slot->dev_addr;
      simple_mtx_unlock(&device->volcanic.usc_prog_cache_mtx);
      return true;
   }
   simple_mtx_unlock(&device->volcanic.usc_prog_cache_mtx);

   if (!slot) {
      return pvr_volcanic_cmd_upload_usc(
         cmd_buffer, words, dwords * sizeof(uint32_t), addr_out);
   }

   const uint32_t cache_line =
      pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
   const size_t code_bytes = (size_t)dwords * sizeof(uint32_t);
   const size_t padded_bytes = code_bytes + ROGUE_MAX_INSTR_BYTES;
   struct pvr_suballoc_bo *bo = NULL;
   if (pvr_bo_suballoc(&device->suballoc_usc, padded_bytes, cache_line, false,
                       &bo) != VK_SUCCESS) {
      return pvr_volcanic_cmd_upload_usc(
         cmd_buffer, words, dwords * sizeof(uint32_t), addr_out);
   }
   void *map = pvr_bo_suballoc_get_map_addr(bo);
   memcpy(map, words, code_bytes);
   memset((uint8_t *)map + code_bytes, 0, ROGUE_MAX_INSTR_BYTES);

   simple_mtx_lock(&device->volcanic.usc_prog_cache_mtx);
   slot = pvr_volcanic_usc_prog_cache_probe(device->volcanic.usc_prog_cache,
                                            h,
                                            words,
                                            dwords,
                                            &hit);
   if (hit) {
      *addr_out = slot->dev_addr;
      simple_mtx_unlock(&device->volcanic.usc_prog_cache_mtx);
      pvr_bo_suballoc_free(bo);
      return true;
   }
   if (slot) {
      slot->valid = true;
      slot->hash = h;
      slot->dwords = dwords;
      memcpy(slot->words, words, code_bytes);
      slot->bo = bo;
      slot->dev_addr = bo->dev_addr;
      *addr_out = bo->dev_addr;
      simple_mtx_unlock(&device->volcanic.usc_prog_cache_mtx);
      return true;
   }
   simple_mtx_unlock(&device->volcanic.usc_prog_cache_mtx);
   pvr_bo_suballoc_free(bo);
   return pvr_volcanic_cmd_upload_usc(
      cmd_buffer, words, dwords * sizeof(uint32_t), addr_out);
}

static void pvr_volcanic_push_set_reset(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_push_set *push_set,
   bool release_resources)
{
   if (push_set->set) {
      if (push_set->set->layout) {
         vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                        &push_set->set->layout->vk);
         push_set->set->layout = NULL;
      }
      push_set->set->size = 0U;
      push_set->set->mapping = NULL;
      if (release_resources) {
         vk_free(&cmd_buffer->device->vk.alloc, push_set->set->storage_pck_info);
         push_set->set->storage_pck_info = NULL;
         push_set->set->storage_pck_info_count = 0U;
         vk_free(&cmd_buffer->device->vk.alloc,
                 push_set->set->storage_image_sizes);
         push_set->set->storage_image_sizes = NULL;
         push_set->set->storage_image_size_count = 0U;
         vk_free(&cmd_buffer->device->vk.alloc,
                 push_set->set->sampled_image_addrs);
         push_set->set->sampled_image_addrs = NULL;
         vk_free(&cmd_buffer->device->vk.alloc,
                 push_set->set->sampled_image_sizes);
         push_set->set->sampled_image_sizes = NULL;
         push_set->set->sampled_image_count = 0U;
         vk_free(&cmd_buffer->device->vk.alloc,
                 push_set->set->fbcdc_storage_refs);
         vk_free(&cmd_buffer->vk.pool->alloc, push_set->set);
         push_set->set = NULL;
      }
   }
   push_set->bound = false;
   push_set->bound_set = 0U;
   push_set->snapshot = NULL;
   if (release_resources && push_set->storage) {
      vk_free(&cmd_buffer->vk.pool->alloc, push_set->storage);
      push_set->storage = NULL;
      push_set->storage_cap = 0U;
   }
}

static void
pvr_volcanic_free_push_set_snapshots(struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   util_dynarray_foreach (&cmd_buffer->push_set_snapshots,
                          struct pvr_descriptor_set *,
                          snapshot) {
      vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                     &(*snapshot)->layout->vk);
      vk_free(&cmd_buffer->vk.pool->alloc, *snapshot);
   }
   util_dynarray_fini(&cmd_buffer->push_set_snapshots);
}

#define PVR_VOLCANIC_DEFERRED_CS_SCRATCH_CAP (64U * 1024U)

static inline void
pvr_volcanic_recycle_deferred_cs_mem(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                     struct util_dynarray *words)
{
   if (!words->data || !words->capacity) {
      *words = UTIL_DYNARRAY_INIT;
      return;
   }
   if (words->capacity <= PVR_VOLCANIC_DEFERRED_CS_SCRATCH_CAP &&
       (!cmd_buffer->deferred_cs_scratch.data ||
        words->capacity > cmd_buffer->deferred_cs_scratch.capacity)) {
      util_dynarray_fini(&cmd_buffer->deferred_cs_scratch);
      cmd_buffer->deferred_cs_scratch = *words;
      cmd_buffer->deferred_cs_scratch.size = 0U;
      *words = UTIL_DYNARRAY_INIT;
      return;
   }
   util_dynarray_fini(words);
}

static void pvr_volcanic_release_shared_scratch(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_shared_scratch *shared,
   struct pvr_volcanic_shared_scratch *scratch,
   bool release_resources)
{
   if (!scratch->bo)
      return;

   /* Don't keep a buffer that is too small for others just for this one. */
   if (!release_resources &&
       pvr_volcanic_shared_scratch_is_current(cmd_buffer->device, shared,
                                              scratch->bo))
      return;

   pvr_bo_free(cmd_buffer->device, scratch->bo);
   *scratch = (struct pvr_volcanic_shared_scratch){ 0 };
}

static void pvr_volcanic_free_slot_bos(struct pvr_device *device,
                                       struct util_dynarray *slot_bos)
{
   util_dynarray_foreach (slot_bos, struct pvr_volcanic_slot_bo, slot_bo)
      pvr_bo_free(device, slot_bo->bo);
   util_dynarray_fini(slot_bos);
}

static void pvr_volcanic_cmd_buffer_reset_state_ex(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   bool release_resources)
{
   list_for_each_entry_safe (struct pvr_volcanic_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      if (sub_cmd->control_stream.stream_type != PVR_CMD_STREAM_TYPE_INVALID) {
         if (!release_resources &&
             sub_cmd->control_stream.stream_type ==
                PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED)
            pvr_volcanic_recycle_deferred_cs_mem(
               cmd_buffer, &sub_cmd->control_stream.deferred_cs_mem);
         pvr_csb_finish(&sub_cmd->control_stream);
      }
      util_dynarray_foreach(&sub_cmd->transfer_ops, struct pvr_volcanic_transfer_op, op) {
         if (op->kind == PVR_VOLCANIC_TRANSFER_OP_UPDATE_BUFFER)
            vk_free(&cmd_buffer->vk.pool->alloc, op->update_data);
      }
      util_dynarray_fini(&sub_cmd->transfer_ops);
      util_dynarray_fini(&sub_cmd->shmem_patches);
      util_dynarray_fini(&sub_cmd->indirect_draws);
      util_dynarray_fini(&sub_cmd->query_ops);
      util_dynarray_fini(&sub_cmd->pre_timestamp_ops);
      util_dynarray_fini(&sub_cmd->post_timestamp_ops);
      util_dynarray_fini(&sub_cmd->tess_resets);
      util_dynarray_fini(&sub_cmd->gs_compact_ops);
      util_dynarray_fini(&sub_cmd->tess_batch_ops);
      util_dynarray_fini(&sub_cmd->written_imported_bos);
      if (sub_cmd->wait_events)
         vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd->wait_events);
      if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
         pvr_volcanic_render_target_dataset_destroy(sub_cmd->rt_dataset);
      list_del(&sub_cmd->link);
      if (release_resources)
         vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
      else
         list_add(&sub_cmd->link, &cmd_buffer->free_sub_cmds);
   }

   if (release_resources) {
      util_dynarray_fini(&cmd_buffer->deferred_cs_scratch);
      list_for_each_entry_safe (struct pvr_volcanic_sub_cmd,
                                sub_cmd,
                                &cmd_buffer->free_sub_cmds,
                                link) {
         list_del(&sub_cmd->link);
         vk_free(&cmd_buffer->vk.pool->alloc, sub_cmd);
      }
   }

   list_for_each_entry_safe (struct pvr_bo, pvr_bo, &cmd_buffer->bo_list, link) {
      list_del(&pvr_bo->link);
      pvr_bo_free(cmd_buffer->device, pvr_bo);
   }

   struct pvr_volcanic_upload_chunk *const upload_chunks[] = {
      &cmd_buffer->shared_regs_upload,
      &cmd_buffer->shared_pds_upload,
      &cmd_buffer->usc_upload,
      &cmd_buffer->pds_indirect_upload,
      &cmd_buffer->general_uncached_upload,
      &cmd_buffer->tess_gpu_upload,
      &cmd_buffer->gs_scratch_upload,
      &cmd_buffer->tex_state_upload,
      &cmd_buffer->vdm_dce_upload,
   };

   if (release_resources) {
      list_for_each_entry_safe (struct pvr_bo, pvr_bo,
                                &cmd_buffer->free_csb_bos, link) {
         list_del(&pvr_bo->link);
         pvr_bo_free(cmd_buffer->device, pvr_bo);
      }
      list_for_each_entry_safe (struct pvr_suballoc_bo,
                                suballoc_bo,
                                &cmd_buffer->suballoc_bo_list,
                                link) {
         list_del(&suballoc_bo->link);
         pvr_bo_suballoc_free(suballoc_bo);
      }
      for (unsigned k = 0U; k < ARRAY_SIZE(upload_chunks); k++)
         *upload_chunks[k] = (struct pvr_volcanic_upload_chunk){ 0 };
   } else {
      if (cmd_buffer->deferred_cs_scratch.capacity >
          PVR_VOLCANIC_DEFERRED_CS_SCRATCH_CAP)
         util_dynarray_fini(&cmd_buffer->deferred_cs_scratch);
      else
         cmd_buffer->deferred_cs_scratch.size = 0U;
      uint32_t recycled_count = 0U;
      list_for_each_entry_safe (struct pvr_bo, pvr_bo,
                                &cmd_buffer->free_csb_bos, link) {
         if (recycled_count < 16U) {
            recycled_count++;
            continue;
         }
         list_del(&pvr_bo->link);
         pvr_bo_free_or_cache(cmd_buffer->device, pvr_bo);
      }
      uint64_t keep_bloom = 0ULL;
      struct pvr_suballoc_bo *kept_bos[ARRAY_SIZE(upload_chunks)];
      uint32_t kept_count = 0U;
      for (unsigned k = 0U; k < ARRAY_SIZE(upload_chunks); k++) {
         const uint32_t keep_cap =
            (upload_chunks[k] == &cmd_buffer->tess_gpu_upload)
               ? PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE
               : (upload_chunks[k] == &cmd_buffer->gs_scratch_upload)
                    ? PVR_VOLCANIC_GS_SCRATCH_SUBALLOCATOR_SIZE
                    : 65536U;
         if (upload_chunks[k]->bo && upload_chunks[k]->bo->size > keep_cap)
            upload_chunks[k]->bo = NULL;
         if (upload_chunks[k]->bo) {
            struct pvr_suballoc_bo *kbo = upload_chunks[k]->bo;
            kept_bos[kept_count++] = kbo;
            keep_bloom |=
               1ULL << ((((uintptr_t)kbo >> 6) ^ ((uintptr_t)kbo >> 12)) & 63U);
         }
         upload_chunks[k]->next_offset = 0U;
      }
      list_for_each_entry_safe (struct pvr_suballoc_bo,
                                suballoc_bo,
                                &cmd_buffer->suballoc_bo_list,
                                link) {
         bool keep = false;
         const uint64_t bit =
            1ULL << ((((uintptr_t)suballoc_bo >> 6) ^ ((uintptr_t)suballoc_bo >> 12)) & 63U);
         if (keep_bloom & bit) {
            for (uint32_t k = 0U; k < kept_count; k++) {
               if (kept_bos[k] == suballoc_bo) {
                  keep = true;
                  break;
               }
            }
         }
         if (!keep) {
            list_del(&suballoc_bo->link);
            pvr_bo_suballoc_free(suballoc_bo);
         }
      }
   }

   const uint32_t dirty = cmd_buffer->reset_dirty_flags;
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_SHARED_LOAD_OFFSETS))
      memset(cmd_buffer->shared_load_code_offsets,
             0,
             sizeof(cmd_buffer->shared_load_code_offsets));
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_GFX_LOAD_OFFSETS))
      memset(cmd_buffer->gfx_load_code_offsets,
             0,
             sizeof(cmd_buffer->gfx_load_code_offsets));
   cmd_buffer->last_eot.usc_dwords = 0U;
   cmd_buffer->last_indexed_draw_addr = PVR_DEV_ADDR_INVALID;
   cmd_buffer->last_recorded_gfx_pipeline = NULL;
   if (cmd_buffer->attachments) {
      vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->attachments);
      cmd_buffer->attachments = NULL;
   }
   cmd_buffer->render_sub_cmd = NULL;
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_COLOR_VIEWS))
      memset(cmd_buffer->color_views, 0, sizeof(cmd_buffer->color_views));
   cmd_buffer->ds_view = NULL;
   cmd_buffer->current_sub_cmd = NULL;
   cmd_buffer->compute_pipeline = NULL;
   cmd_buffer->prof_origin = 0U;
   cmd_buffer->draw.gfx_pipeline = NULL;
   cmd_buffer->draw.occlusion_pool = NULL;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->draw.framebuffer = NULL;
   cmd_buffer->in_render_pass = false;
   cmd_buffer->in_dynamic_rendering = false;
   cmd_buffer->dyn_color_store_mask = 0U;
   cmd_buffer->dyn_depth_store = false;
   cmd_buffer->dyn_stencil_store = false;
   memset(&cmd_buffer->dyn_defer, 0, sizeof(cmd_buffer->dyn_defer));
   cmd_buffer->dyn_defer_block = 0U;
   cmd_buffer->geom_wait_frag_pending = false;
   cmd_buffer->geom_hazard_check_pending = false;
   /* Track local fragment writes cleanly; prior command buffers may still have
    * in-flight fragment writes until an unconditional geom wait drains them,
    * so defer prior-CB range checks to vkQueueSubmit via the queue table.
    */
   cmd_buffer->pending_frag_write_unknown = false;
   cmd_buffer->prior_cb_frag_write_pending = true;
   cmd_buffer->pending_frag_write_count = 0U;
   cmd_buffer->wait_lanes_pending = 0U;
   cmd_buffer->wait_gfx_geom_safe_pending = false;
   if (release_resources)
      util_dynarray_fini(&cmd_buffer->fbcdc_shadows);
   else
      util_dynarray_clear(&cmd_buffer->fbcdc_shadows);
   cmd_buffer->dirty_fbcdc_shadows = 0U;
   cmd_buffer->syncing_fbcdc_shadows = false;
   cmd_buffer->has_fbcdc_shadow_copies = false;
   cmd_buffer->fbcdc_home_gen = 0U;
   cmd_buffer->da_wait_reasons_pending = 0U;
   cmd_buffer->da_wait_src_stage_pending = 0ULL;
   cmd_buffer->da_wait_dst_stage_pending = 0ULL;
   cmd_buffer->da_wait_src_access_pending = 0ULL;
   cmd_buffer->da_wait_dst_access_pending = 0ULL;
   memset(cmd_buffer->compute_desc_sets,
          0,
          sizeof(cmd_buffer->compute_desc_sets));
   memset(cmd_buffer->draw.gfx_desc_sets, 0, sizeof(cmd_buffer->draw.gfx_desc_sets));
   pvr_volcanic_push_set_reset(cmd_buffer, &cmd_buffer->push_set_gfx, release_resources);
   pvr_volcanic_push_set_reset(cmd_buffer, &cmd_buffer->push_set_compute, release_resources);
   pvr_volcanic_free_push_set_snapshots(cmd_buffer);
   memset(&cmd_buffer->xfb, 0, sizeof(cmd_buffer->xfb));
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_XFB_QUERY))
      memset(&cmd_buffer->xfb_query, 0, sizeof(cmd_buffer->xfb_query));
   util_dynarray_fini(&cmd_buffer->xfb_counter_writes);
   util_dynarray_fini(&cmd_buffer->xfb_query_writes);
   if (release_resources) {
      util_dynarray_fini(&cmd_buffer->compute_pipeline_bos);
      util_dynarray_fini(&cmd_buffer->submit_cached_bos);
      util_dynarray_fini(&cmd_buffer->submit_cached_rts);
   } else {
      util_dynarray_clear(&cmd_buffer->compute_pipeline_bos);
      util_dynarray_clear(&cmd_buffer->submit_cached_bos);
      util_dynarray_clear(&cmd_buffer->submit_cached_rts);
   }
   cmd_buffer->submit_bo_cache_valid = false;
   cmd_buffer->submit_bo_cache_has_gpu_work = false;
   cmd_buffer->draw.index_buffer = NULL;
   cmd_buffer->draw.index_buffer_va = PVR_DEV_ADDR_INVALID;
   cmd_buffer->draw.index_buffer_size = 0U;
   cmd_buffer->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_VERTEX_BINDINGS)) {
      memset(cmd_buffer->draw.vertex_bindings,
             0,
             sizeof(cmd_buffer->draw.vertex_bindings));
   }
   cmd_buffer->draw.vertex_bindings_mask = 0U;
   cmd_buffer->draw.vertex_bindings_gen = 0U;
   cmd_buffer->draw.push_constants_size = 0U;
   cmd_buffer->draw.vs_push_const_gen = 0U;
   cmd_buffer->draw.fs_push_const_gen = 0U;
   cmd_buffer->draw.vs_pc_stale_mask = 0ULL;
   cmd_buffer->draw.fs_pc_stale_mask = 0ULL;
   cmd_buffer->push_const_gen_next = 0U;
   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++)
      cmd_buffer->draw.dyn_offset_gen[s]++;
   pvr_volcanic_release_shared_scratch(
      cmd_buffer,
      &cmd_buffer->device->volcanic.shared_private,
      &cmd_buffer->scratch,
      release_resources);
   pvr_volcanic_release_shared_scratch(
      cmd_buffer,
      &cmd_buffer->device->volcanic.shared_spill,
      &cmd_buffer->spill,
      release_resources);
   util_dynarray_foreach (&cmd_buffer->outgrown_scratch_bos,
                          struct pvr_bo *,
                          entry)
      pvr_bo_free(cmd_buffer->device, *entry);
   util_dynarray_fini(&cmd_buffer->outgrown_scratch_bos);
   if (release_resources) {
      pvr_volcanic_free_slot_bos(cmd_buffer->device,
                                 &cmd_buffer->fs_sg_shmem_bos);
      pvr_volcanic_free_slot_bos(cmd_buffer->device,
                                 &cmd_buffer->vs_sg_shmem_bos);
   }
   if (release_resources || (dirty & PVR_VOLCANIC_RESET_TESS_GRID)) {
      memset(&cmd_buffer->tess_grid, 0, sizeof(cmd_buffer->tess_grid));
      memset(cmd_buffer->tess_grid_vbos, 0, sizeof(cmd_buffer->tess_grid_vbos));
   }
   cmd_buffer->reset_dirty_flags = 0U;
   if (release_resources || cmd_buffer->cache_gen == 0U ||
       cmd_buffer->cache_gen == UINT32_MAX) {
      struct pvr_volcanic_cmd_draw_caches *caches = cmd_buffer->caches;
      if (caches) {
         caches->vs_push.valid_gen = 0U;
         caches->fs_push.valid_gen = 0U;
         caches->last_fs_desc_tmpl = NULL;
         caches->last_vs_desc_tmpl = NULL;
         caches->last_cs_sh_tmpl = NULL;
         memset(caches->bgnd_load_pds_cache, 0,
                sizeof(caches->bgnd_load_pds_cache));
         memset(caches->tex_state_cache, 0, sizeof(caches->tex_state_cache));
         memset(&caches->combined_cache, 0, sizeof(caches->combined_cache));
         for (uint32_t i = 0U; i < PVR_VOLCANIC_STAGE_SH_CACHE_SIZE; i++) {
            caches->fs_sh_cache[i].valid_gen = 0U;
            caches->vs_sh_cache[i].valid_gen = 0U;
            caches->fs_sh_cache[i].tmpl_static_gen = 0ULL;
            caches->vs_sh_cache[i].tmpl_static_gen = 0ULL;
            if (release_resources) {
               vk_free(&cmd_buffer->vk.pool->alloc, caches->fs_sh_cache[i].words);
               vk_free(&cmd_buffer->vk.pool->alloc, caches->vs_sh_cache[i].words);
               caches->fs_sh_cache[i].words = NULL;
               caches->vs_sh_cache[i].words = NULL;
               caches->fs_sh_cache[i].words_cap = 0U;
               caches->vs_sh_cache[i].words_cap = 0U;
            }
         }
         for (uint32_t i = 0U; i < PVR_VOLCANIC_STAGE_TMPL_CACHE_SIZE; i++) {
            caches->fs_desc_tmpl[i].valid_gen = 0U;
            caches->vs_desc_tmpl[i].valid_gen = 0U;
            caches->fs_desc_tmpl[i].static_gen = 0ULL;
            caches->vs_desc_tmpl[i].static_gen = 0ULL;
            if (release_resources) {
               vk_free(&cmd_buffer->vk.pool->alloc, caches->fs_desc_tmpl[i].words);
               vk_free(&cmd_buffer->vk.pool->alloc, caches->vs_desc_tmpl[i].words);
               vk_free(&cmd_buffer->vk.pool->alloc, caches->fs_desc_tmpl[i].dyn_patches);
               vk_free(&cmd_buffer->vk.pool->alloc, caches->vs_desc_tmpl[i].dyn_patches);
               caches->fs_desc_tmpl[i].words = NULL;
               caches->vs_desc_tmpl[i].words = NULL;
               caches->fs_desc_tmpl[i].words_cap = 0U;
               caches->vs_desc_tmpl[i].words_cap = 0U;
               caches->fs_desc_tmpl[i].dyn_patches = NULL;
               caches->vs_desc_tmpl[i].dyn_patches = NULL;
               caches->fs_desc_tmpl[i].dyn_patches_cap = 0U;
               caches->vs_desc_tmpl[i].dyn_patches_cap = 0U;
            }
         }
         for (uint32_t i = 0U; i < PVR_VOLCANIC_CS_SH_TMPL_CACHE_SIZE; i++) {
            caches->cs_sh_tmpl[i].valid_gen = 0U;
            if (release_resources) {
               vk_free(&cmd_buffer->vk.pool->alloc, caches->cs_sh_tmpl[i].extra);
               caches->cs_sh_tmpl[i].extra = NULL;
               caches->cs_sh_tmpl[i].extra_cap = 0U;
            }
         }
         for (uint32_t i = 0U; i < PVR_VOLCANIC_VBO_PDS_CACHE_SIZE; i++)
            caches->vbo_pds_cache[i].valid_gen = 0U;
         caches->last_vbo_pds.valid_gen = 0U;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_PS_ENTRY_CACHE_SIZE; i++)
            caches->ps_entry_cache[i].valid_gen = 0U;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_DRAW_DATA_CACHE_SIZE; i++)
            caches->indexed_draw_cache[i].valid_gen = 0U;
         caches->last_non_indexed_draw_valid_gen = 0U;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_RECORDED_BO_CACHE_SIZE; i++)
            caches->recorded_bo_cache[i].valid_gen = 0U;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_RECORDED_PIPE_CACHE_SIZE; i++)
            caches->recorded_pipe_cache[i].valid_gen = 0U;
         if (release_resources) {
            vk_free(&cmd_buffer->vk.pool->alloc, caches);
            cmd_buffer->caches = NULL;
         }
      }
      cmd_buffer->cache_gen = 1U;
   } else {
      cmd_buffer->cache_gen++;
   }
   if (cmd_buffer->caches) {
      cmd_buffer->caches->fs_sh_cache_next = 0U;
      cmd_buffer->caches->vs_sh_cache_next = 0U;
      cmd_buffer->caches->fs_desc_tmpl_next = 0U;
      cmd_buffer->caches->vs_desc_tmpl_next = 0U;
      cmd_buffer->caches->vbo_pds_cache_next = 0U;
      cmd_buffer->caches->ps_entry_cache_next = 0U;
      cmd_buffer->caches->indexed_draw_cache_next = 0U;
      cmd_buffer->caches->cs_sh_tmpl_next = 0U;
      cmd_buffer->caches->tex_state_cache_next = 0U;
      cmd_buffer->caches->combined_cache.next = 0U;
      cmd_buffer->caches->bgnd_load_pds_cache_next = 0U;
      cmd_buffer->caches->recorded_bo_cache_next = 0U;
      cmd_buffer->caches->recorded_pipe_cache_next = 0U;
   }
   cmd_buffer->desc_tmpl_gen_next = 0U;
   cmd_buffer->status = VK_SUCCESS;
}

void pvr_volcanic_cmd_buffer_reset_state(
   struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   pvr_volcanic_cmd_buffer_reset_state_ex(cmd_buffer, true);
}

static void pvr_volcanic_cmd_buffer_reset(struct vk_command_buffer *vk_cmd_buf,
                                          VkCommandBufferResetFlags flags)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd_buffer->vk);
   pvr_volcanic_cmd_buffer_reset_state_ex(
      cmd_buffer,
      (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) != 0U);
}

static void pvr_volcanic_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buf)
{
   struct pvr_volcanic_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buf, struct pvr_volcanic_cmd_buffer, vk);

   pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);
   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static const struct vk_command_buffer_ops pvr_volcanic_cmd_buffer_ops = {
   .reset = pvr_volcanic_cmd_buffer_reset,
   .destroy = pvr_volcanic_cmd_buffer_destroy,
};

static void pvr_volcanic_setup_render_pass_pbe_isp(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   struct pvr_rt_dataset *rt_dataset,
   const struct pvr_image_view * const color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS],
   uint32_t width,
   uint32_t height,
   const struct pvr_volcanic_mrt_layout *precomputed_mrt);

static VkImageAspectFlags pvr_volcanic_setup_sub_cmd_zls(
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_image_view *ds_view);

static void pvr_volcanic_finalize_sub_cmd_zls(
   const struct pvr_device *device,
   struct pvr_volcanic_sub_cmd *sub_cmd);

static void pvr_volcanic_pack_clear_color(
   VkFormat format,
   VkClearColorValue value,
   uint32_t packed[static PVR_CLEAR_COLOR_ARRAY_SIZE]);

#define PVR_VOLCANIC_MAX_WRITTEN_IMPORTED_BOS 64U

static void
pvr_volcanic_record_written_imported_bo(struct pvr_volcanic_sub_cmd *sub,
                                        struct pvr_winsys_bo *bo)
{
   if (sub->imp_sync_fallback || !bo)
      return;

   util_dynarray_foreach(&sub->written_imported_bos,
                         struct pvr_winsys_bo *,
                         entry) {
      if (*entry == bo)
         return;
   }

   if (util_dynarray_num_elements(&sub->written_imported_bos,
                                  struct pvr_winsys_bo *) >=
       PVR_VOLCANIC_MAX_WRITTEN_IMPORTED_BOS) {
      sub->imp_sync_fallback = true;
      return;
   }

   struct pvr_winsys_bo **slot =
      util_dynarray_grow(&sub->written_imported_bos, struct pvr_winsys_bo *, 1);
   if (!slot) {
      sub->imp_sync_fallback = true;
      return;
   }
   *slot = bo;
}

static void
pvr_volcanic_copy_written_imported_bos(struct pvr_volcanic_sub_cmd *dst,
                                       const struct pvr_volcanic_sub_cmd *src)
{
   if (src->imp_sync_fallback) {
      dst->imp_sync_fallback = true;
      return;
   }
   util_dynarray_foreach(&src->written_imported_bos,
                         struct pvr_winsys_bo *,
                         entry) {
      pvr_volcanic_record_written_imported_bo(dst, *entry);
   }
}

void pvr_volcanic_mark_bo_write(struct pvr_volcanic_sub_cmd *sub,
                                const struct pvr_winsys_vma *vma)
{
   if (sub && vma && vma->bo) {
      if (vma->bo->is_imported) {
         sub->writes_external_bo = true;
         sub->writes_imported_bo = true;
         pvr_volcanic_record_written_imported_bo(sub, vma->bo);
      } else if (vma->bo->is_exported) {
         sub->writes_external_bo = true;
      }
   }
}

static void
pvr_volcanic_sub_cmd_note_written_image(struct pvr_volcanic_sub_cmd *sub,
                                        uint64_t start,
                                        uint64_t end)
{
   if (!sub || sub->type != PVR_SUB_CMD_TYPE_COMPUTE)
      return;
   sub->has_storage_image_write = true;
   if (sub->written_images_overflow || !start) {
      sub->written_images_overflow = true;
      return;
   }
   if (end <= start)
      end = start + 1U;
   for (uint8_t i = 0U; i < sub->written_image_count; i++) {
      if (sub->written_image_addrs[i] == start) {
         if (end > sub->written_image_ends[i])
            sub->written_image_ends[i] = end;
         return;
      }
   }
   if (sub->written_image_count < ARRAY_SIZE(sub->written_image_addrs)) {
      const uint8_t idx = sub->written_image_count++;
      sub->written_image_addrs[idx] = start;
      sub->written_image_ends[idx] = end;
   } else {
      sub->written_images_overflow = true;
   }
}

static bool
pvr_volcanic_sub_cmd_may_write_image(const struct pvr_volcanic_sub_cmd *sub,
                                     const struct pvr_image *img)
{
   if (!sub->has_storage_image_write)
      return false;
   if (sub->written_images_overflow || !img || !img->dev_addr.addr)
      return true;
   /* Shaders write to the storage shadow instead of a compressed image. */
   const struct pvr_image *shadow =
      __atomic_load_n(&img->fbcdc.storage_shadow, __ATOMIC_ACQUIRE);
   if (shadow && pvr_volcanic_sub_cmd_may_write_image(sub, shadow))
      return true;
   const uint64_t b0 =
      img->dev_addr.addr & (((UINT64_C(1) << 45) - 1U) | (UINT64_C(1) << 47));
   const uint64_t b1 = b0 + (img->total_size ? img->total_size : 1U);
   for (uint8_t i = 0U; i < sub->written_image_count; i++) {
      const uint64_t a0 = sub->written_image_addrs[i];
      const uint64_t a1 = sub->written_image_ends[i];
      if (a0 < b1 && b0 < a1)
         return true;
   }
   return false;
}

static void mark_image_copy_dst(struct pvr_volcanic_sub_cmd *sub,
                                const struct pvr_image *image)
{
   pvr_volcanic_mark_bo_write(sub, image->vma);
   if (sub && sub->type == PVR_SUB_CMD_TYPE_COMPUTE) {
      if (image->vk.usage & (VK_IMAGE_USAGE_STORAGE_BIT |
                             VK_IMAGE_USAGE_SAMPLED_BIT))
         sub->copied_to_shader_image = true;
      if (image->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
         const uint64_t base =
            image->dev_addr.addr &
            (((UINT64_C(1) << 45) - 1U) | (UINT64_C(1) << 47));
         pvr_volcanic_sub_cmd_note_written_image(
            sub, base, base + (image->total_size ? image->total_size : 1U));
      }
   }
}

static void pvr_volcanic_sub_cmd_mark_external_write(
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_image_view *view)
{
   const struct pvr_image *image = view ? pvr_image_view_get_image(view) : NULL;
   if (image)
      pvr_volcanic_mark_bo_write(sub, image->vma);
}

static inline void pvr_volcanic_extend_bbox_fields(bool *has,
                                                    uint16_t *min_x,
                                                    uint16_t *min_y,
                                                    uint16_t *max_x,
                                                    uint16_t *max_y,
                                                    uint16_t x0,
                                                    uint16_t y0,
                                                    uint16_t x1,
                                                    uint16_t y1)
{
   if (x1 <= x0 || y1 <= y0)
      return;

   if (!*has) {
      *has = true;
      *min_x = x0;
      *min_y = y0;
      *max_x = x1;
      *max_y = y1;
   } else {
      *min_x = MIN2(*min_x, x0);
      *min_y = MIN2(*min_y, y0);
      *max_x = MAX2(*max_x, x1);
      *max_y = MAX2(*max_y, y1);
   }
}

static inline void pvr_volcanic_sub_cmd_extend_bbox(
   struct pvr_volcanic_sub_cmd *sub_cmd,
   uint16_t min_x,
   uint16_t min_y,
   uint16_t max_x,
   uint16_t max_y)
{
   pvr_volcanic_extend_bbox_fields(&sub_cmd->has_active_draw_bbox,
                                   &sub_cmd->draw_bbox_min_x,
                                   &sub_cmd->draw_bbox_min_y,
                                   &sub_cmd->draw_bbox_max_x,
                                   &sub_cmd->draw_bbox_max_y,
                                   min_x, min_y, max_x, max_y);
}

static bool pvr_volcanic_clamp_rect_to_bounds(const VkRect2D rect,
                                              const VkRect2D *area,
                                              uint32_t fb_w,
                                              uint32_t fb_h,
                                              uint16_t *x0_out,
                                              uint16_t *y0_out,
                                              uint16_t *x1_out,
                                              uint16_t *y1_out)
{
   const int64_t fb_lim_x = (int64_t)fb_w;
   const int64_t fb_lim_y = (int64_t)fb_h;
   const int64_t rx0 = area ? MAX2((int64_t)rect.offset.x, (int64_t)area->offset.x)
                            : (int64_t)rect.offset.x;
   const int64_t ry0 = area ? MAX2((int64_t)rect.offset.y, (int64_t)area->offset.y)
                            : (int64_t)rect.offset.y;
   int64_t rx1 = (int64_t)rect.offset.x + (int64_t)rect.extent.width;
   int64_t ry1 = (int64_t)rect.offset.y + (int64_t)rect.extent.height;
   if (area) {
      rx1 = MIN2(rx1, (int64_t)area->offset.x + (int64_t)area->extent.width);
      ry1 = MIN2(ry1, (int64_t)area->offset.y + (int64_t)area->extent.height);
   }

   const uint16_t min_x = (uint16_t)CLAMP(rx0, 0, fb_lim_x);
   const uint16_t min_y = (uint16_t)CLAMP(ry0, 0, fb_lim_y);
   const uint16_t max_x = (uint16_t)CLAMP(MAX2((int64_t)min_x, rx1),
                                          (int64_t)min_x, fb_lim_x);
   const uint16_t max_y = (uint16_t)CLAMP(MAX2((int64_t)min_y, ry1),
                                          (int64_t)min_y, fb_lim_y);
   *x0_out = min_x;
   *y0_out = min_y;
   *x1_out = max_x;
   *y1_out = max_y;
   return max_x > min_x && max_y > min_y;
}

static void pvr_volcanic_compute_region_clip_tiles(
   const struct pvr_device *device,
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool has_bbox,
   uint16_t min_x,
   uint16_t min_y,
   uint16_t max_x,
   uint16_t max_y,
   uint32_t fb_w,
   uint32_t fb_h,
   uint32_t *left_out,
   uint32_t *right_out,
   uint32_t *top_out,
   uint32_t *bottom_out)
{
   const uint32_t full_r =
      MIN2(((MAX2(fb_w, 1U) + 31U) >> 5) - 1U, VOLCANIC_TA_REGION_CLIP_MAX);
   const uint32_t full_b =
      MIN2(((MAX2(fb_h, 1U) + 31U) >> 5) - 1U, VOLCANIC_TA_REGION_CLIP_MAX);

   *left_out = 0U;
   *right_out = full_r;
   *top_out = 0U;
   *bottom_out = full_b;

   uint32_t tile_x = 0U, tile_y = 0U;
   volcanic_get_tile_size_xy(&device->pdevice->dev_info, &tile_x, &tile_y);
   if (!device->volcanic.region_clip ||
       device->volcanic.g4a2_bisect ||
       sub_cmd->layers > 1U ||
       sub_cmd->has_resolve_attachment ||
       !has_bbox || max_x <= min_x || max_y <= min_y ||
       tile_x != 32U || tile_y != 32U) {
      return;
   }

   const uint32_t t_left = MIN2((uint32_t)min_x >> 5, full_r);
   const uint32_t t_right = MIN2(((uint32_t)max_x - 1U) >> 5, full_r);
   const uint32_t t_top = MIN2((uint32_t)min_y >> 5, full_b);
   const uint32_t t_bottom = MIN2(((uint32_t)max_y - 1U) >> 5, full_b);
   if (t_left <= t_right && t_top <= t_bottom) {
      *left_out = t_left;
      *right_out = t_right;
      *top_out = t_top;
      *bottom_out = t_bottom;
   }
}

static void pvr_volcanic_try_clip_load_tiles(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   uint32_t fb_w,
   uint32_t fb_h,
   uint32_t *term_left_out,
   uint32_t *term_right_out,
   uint32_t *term_bottom_out)
{
   const uint32_t full_r = ((fb_w + 31U) >> 5) - 1U;
   const uint32_t full_b = ((fb_h + 31U) >> 5) - 1U;

   *term_left_out = 0U;
   *term_right_out = full_r;
   *term_bottom_out = full_b;

   uint32_t tile_x = 0U, tile_y = 0U;
   volcanic_get_tile_size_xy(&cmd_buffer->device->pdevice->dev_info,
                             &tile_x, &tile_y);
   if (!cmd_buffer->device->volcanic.load_tile_clip ||
       cmd_buffer->device->volcanic.g4a2_bisect ||
       tile_x != 32U || tile_y != 32U ||
       sub_cmd->samples > VK_SAMPLE_COUNT_1_BIT ||
       sub_cmd->layers > 1U ||
       sub_cmd->has_resolve_attachment ||
       sub_cmd->color_clear_mask != 0U ||
       sub_cmd->depth_clear ||
       sub_cmd->stencil_clear ||
       sub_cmd->load_tile_clip_uncertain ||
       !sub_cmd->has_active_draw_bbox ||
       sub_cmd->draw_bbox_max_x <= sub_cmd->draw_bbox_min_x ||
       sub_cmd->draw_bbox_max_y <= sub_cmd->draw_bbox_min_y) {
      return;
   }

   const uint32_t align_x = MAX2(32U, (uint32_t)sub_cmd->load_tile_clip_align_x);
   const uint32_t align_y = MAX2(32U, (uint32_t)sub_cmd->load_tile_clip_align_y);
   if (!util_is_power_of_two_nonzero(align_x) ||
       !util_is_power_of_two_nonzero(align_y))
      return;

   const uint32_t aligned_min_x =
      (uint32_t)sub_cmd->draw_bbox_min_x & ~(align_x - 1U);
   const uint32_t aligned_max_x_excl =
      MIN2(ALIGN_POT((uint32_t)sub_cmd->draw_bbox_max_x, align_x), fb_w);
   const uint32_t aligned_min_y =
      (uint32_t)sub_cmd->draw_bbox_min_y & ~(align_y - 1U);
   const uint32_t aligned_max_y_excl =
      MIN2(ALIGN_POT((uint32_t)sub_cmd->draw_bbox_max_y, align_y), fb_h);

   const uint32_t t_left = MIN2(aligned_min_x >> 5, full_r);
   const uint32_t t_right =
      MIN2((MAX2(aligned_max_x_excl, 1U) - 1U) >> 5, full_r);
   const uint32_t t_top = MIN2(aligned_min_y >> 5, full_b);
   const uint32_t t_bottom =
      MIN2((MAX2(aligned_max_y_excl, 1U) - 1U) >> 5, full_b);
   if (t_left > t_right || t_top > t_bottom)
      return;

   const uint32_t px_min_x = t_left * 32U;
   const uint32_t px_max_x = MIN2(t_right * 32U + 31U, fb_w - 1U);
   const uint32_t px_min_y = t_top * 32U;
   const uint32_t px_max_y = MIN2(t_bottom * 32U + 31U, fb_h - 1U);

   bool update_pbe[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { false };
   uint32_t nx0[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0U };
   uint32_t nx1[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0U };
   uint32_t ny0[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0U };
   uint32_t ny1[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0U };
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if ((sub_cmd->color_store_mask & BITFIELD_BIT(i)) == 0U)
         continue;
      const struct VOLCANIC_PBESTATE_STATE_WORD1 psw1 =
         pvr_csb_unpack(&sub_cmd->pbe_state_words[i][1], PBESTATE_STATE_WORD1);
      if (psw1.emptytile)
         continue;
      const struct VOLCANIC_PBESTATE_REG_WORD1 prw1 =
         pvr_csb_unpack(&sub_cmd->pbe_reg_words[i][1], PBESTATE_REG_WORD1);
      nx0[i] = MAX2(prw1.minclip_x, px_min_x);
      nx1[i] = (t_right == full_r) ? prw1.maxclip_x
                                   : MIN2(prw1.maxclip_x, px_max_x);
      ny0[i] = MAX2(prw1.minclip_y, px_min_y);
      ny1[i] = (t_bottom == full_b) ? prw1.maxclip_y
                                    : MIN2(prw1.maxclip_y, px_max_y);
      if (nx0[i] > nx1[i] || ny0[i] > ny1[i])
         return;
      update_pbe[i] = true;
   }

   bool update_zls = false;
   uint32_t zx0 = 0U, zx1 = 0U, zy0 = 0U, zy1 = 0U;
   if (sub_cmd->isp_zlsctl != 0ULL) {
      const struct VOLCANIC_CR_ZLS_WORD1 zw1 =
         pvr_csb_unpack(&sub_cmd->zls_words[1], CR_ZLS_WORD1);
      zx0 = MAX2(zw1.min_x, px_min_x);
      zx1 = (t_right == full_r) ? zw1.max_x_m1 : MIN2(zw1.max_x_m1, px_max_x);
      zy0 = MAX2(zw1.min_y, px_min_y);
      zy1 = (t_bottom == full_b) ? zw1.max_y_m1 : MIN2(zw1.max_y_m1, px_max_y);
      if (zx0 > zx1 || zy0 > zy1)
         return;
      update_zls = true;
   }

   bool update_pr_zls = false;
   uint32_t pzx0 = 0U, pzx1 = 0U, pzy0 = 0U, pzy1 = 0U;
   if (sub_cmd->pr_isp_zlsctl != 0ULL) {
      const struct VOLCANIC_CR_ZLS_WORD1 pzw1 =
         pvr_csb_unpack(&sub_cmd->pr_zls_words[1], CR_ZLS_WORD1);
      pzx0 = MAX2(pzw1.min_x, px_min_x);
      pzx1 = (t_right == full_r) ? pzw1.max_x_m1 : MIN2(pzw1.max_x_m1, px_max_x);
      pzy0 = MAX2(pzw1.min_y, px_min_y);
      pzy1 = (t_bottom == full_b) ? pzw1.max_y_m1 : MIN2(pzw1.max_y_m1, px_max_y);
      if (pzx0 > pzx1 || pzy0 > pzy1)
         return;
      update_pr_zls = true;
   }

   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (!update_pbe[i])
         continue;
      pvr_csb_pack (&sub_cmd->pbe_reg_words[i][1], PBESTATE_REG_WORD1, r1) {
         r1.minclip_x = nx0[i];
         r1.maxclip_x = nx1[i];
         r1.minclip_y = ny0[i];
         r1.maxclip_y = ny1[i];
      }
   }
   if (update_zls) {
      pvr_csb_pack (&sub_cmd->zls_words[1], CR_ZLS_WORD1, w1) {
         w1.min_x = zx0;
         w1.max_x_m1 = zx1;
         w1.min_y = zy0;
         w1.max_y_m1 = zy1;
      }
   }
   if (update_pr_zls) {
      pvr_csb_pack (&sub_cmd->pr_zls_words[1], CR_ZLS_WORD1, w1) {
         w1.min_x = pzx0;
         w1.max_x_m1 = pzx1;
         w1.min_y = pzy0;
         w1.max_y_m1 = pzy1;
      }
   }

   *term_left_out = t_left;
   *term_right_out = t_right;
   *term_bottom_out = t_bottom;
}

static void
pvr_volcanic_emit_bgnd_clear_shader(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                    struct pvr_volcanic_sub_cmd *sub_cmd,
                                    const struct pvr_volcanic_mrt_layout *mrt,
                                    uint32_t active_clear_mask)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pco_volcanic_bgnd_clear_rt clear_rts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
   unsigned clear_count = 0U;
   uint32_t total_clear_words = 0U;

   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (!(active_clear_mask & BITFIELD_BIT(i)))
         continue;
      const VkFormat fmt = sub_cmd->color_formats[i];
      clear_rts[clear_count].pout_offset = mrt->rts[i].pout_or_tb;
      clear_rts[clear_count].word_count =
         DIV_ROUND_UP(pvr_get_pbe_accum_format_size_in_bytes(fmt), 4U);
      total_clear_words += clear_rts[clear_count].word_count;
      pvr_volcanic_pack_clear_color(fmt,
                                    sub_cmd->clear_values[i].color,
                                    clear_rts[clear_count].packed_words);
      clear_count++;
   }

   memset(sub_cmd->usc_clear_register, 0, sizeof(sub_cmd->usc_clear_register));
   memset(sub_cmd->pds_bgnd, 0, sizeof(sub_cmd->pds_bgnd));
   memset(sub_cmd->bgnd_pds_blob, 0, sizeof(sub_cmd->bgnd_pds_blob));
   sub_cmd->hw_color_clear_active = false;
   sub_cmd->bgnd_usc_dwords = pco_volcanic_build_bgnd_clear_mrt_usc(
      clear_rts, clear_count, sub_cmd->bgnd_usc_words,
      ARRAY_SIZE(sub_cmd->bgnd_usc_words));
   if (sub_cmd->bgnd_usc_dwords == 0U) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   pvr_dev_addr_t bgnd_usc_addr = PVR_DEV_ADDR_INVALID;
   if (pvr_volcanic_cmd_get_cached_usc(cmd_buffer,
                                       sub_cmd->bgnd_usc_words,
                                       sub_cmd->bgnd_usc_dwords,
                                       &bgnd_usc_addr)) {
      const pvr_dev_addr_t bgnd_exec_off = PVR_DEV_ADDR(
         bgnd_usc_addr.addr - device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                     bgnd_exec_off,
                                     MAX2(2U, total_clear_words),
                                     false,
                                     &bgnd_pds);
      assert(bgnd_pds.data_size_dw == 3U && bgnd_pds.code_size_dw == 1U &&
             bgnd_pds.code[0] == 0xf4001002U);

      /* Hardware CR_PDS_BGND0_BASE.shader_addr expects a contiguous 36B
       * (9-dword) combined Fragment-Primary PDS blob: fixed 32B data
       * segment (dw[0..2] = DOUTU data, dw[3..7] = 0) + code at +0x20.
       */
      uint32_t bgnd_blob[9] = { 0 };
      bgnd_blob[0] = bgnd_pds.data[0];
      bgnd_blob[1] = bgnd_pds.data[1];
      bgnd_blob[2] = bgnd_pds.data[2];
      bgnd_blob[8] = bgnd_pds.code[0];
      memcpy(sub_cmd->bgnd_pds_blob, bgnd_blob, sizeof(bgnd_blob));

      uint32_t bgnd_data_offset = 0U;
      if (pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                      bgnd_blob,
                                      ARRAY_SIZE(bgnd_blob),
                                      NULL,
                                      0U,
                                      &bgnd_data_offset,
                                      NULL)) {
         pvr_volcanic_pack_pds_bgnd(
            bgnd_data_offset, /* shader_addr [31:4]: combined 36B blob */
            0ULL,             /* texunicode_addr [63:36]: unused */
            0ULL,             /* texturedata_addr: unused */
            0U,               /* usc_shared_bytes: 0 (inline LIMM) */
            0U,               /* tex_pds_temps: 0 */
            0U,               /* tex_pds_data_dw: 0 (skip tex PDS) */
            sub_cmd->pds_bgnd);
      }
   }
}

static bool graphics_has_draws_or_clears(const struct pvr_volcanic_sub_cmd *sub)
{
   return sub->draw_count || sub->indirect_draws.size || sub->color_clear_mask ||
          sub->depth_clear || sub->stencil_clear;
}

static void
pvr_volcanic_clear_pending_frag_writes(struct pvr_volcanic_cmd_buffer *cmd);
static void
pvr_volcanic_record_pass_frag_writes(struct pvr_volcanic_cmd_buffer *cmd,
                                     struct pvr_volcanic_sub_cmd *sub);

static void
pvr_volcanic_flush_gs_compact_batch(struct pvr_volcanic_cmd_buffer *cmd,
                                    struct pvr_volcanic_sub_cmd *gs_sub);

static void
pvr_volcanic_flush_tess_batch(struct pvr_volcanic_cmd_buffer *cmd,
                              struct pvr_volcanic_sub_cmd *comp_sub);

static bool
pvr_volcanic_timestamp_ops_spec_safe(const struct util_dynarray *ops)
{
   util_dynarray_foreach (ops, const struct pvr_volcanic_query_op, op) {
      if (op->kind != PVR_VOLCANIC_QUERY_OP_WRITE_TIMESTAMP)
         return false;
   }
   return true;
}

static inline bool
pvr_volcanic_stencil_face_idempotent_replace(const VkStencilOpState *st,
                                             uint8_t *wmask_out,
                                             uint8_t *rmask_out)
{
   *wmask_out = 0U;
   *rmask_out = (st->compareOp != VK_COMPARE_OP_ALWAYS &&
                 st->compareOp != VK_COMPARE_OP_NEVER)
                   ? (uint8_t)st->compareMask
                   : 0U;
   if (st->writeMask == 0U ||
       (st->failOp == VK_STENCIL_OP_KEEP &&
        st->passOp == VK_STENCIL_OP_KEEP &&
        st->depthFailOp == VK_STENCIL_OP_KEEP))
      return true;
   if (st->failOp == VK_STENCIL_OP_KEEP &&
       st->depthFailOp == VK_STENCIL_OP_KEEP &&
       st->passOp == VK_STENCIL_OP_REPLACE &&
       (st->compareOp == VK_COMPARE_OP_ALWAYS ||
        (st->compareMask & st->writeMask) == 0U)) {
      *wmask_out = (uint8_t)st->writeMask;
      return true;
   }
   return false;
}

static bool
pvr_volcanic_sub_cmd_spec_meta_ok(const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return sub_cmd &&
          !sub_cmd->simultaneous_use && !sub_cmd->has_xfb_writes &&
          !sub_cmd->has_mem_write && !sub_cmd->has_storage_image_write &&
          !sub_cmd->has_mid_rp_barrier && !sub_cmd->writes_external_bo &&
          !sub_cmd->writes_imported_bo &&
          sub_cmd->query_ops.size == 0U &&
          pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->pre_timestamp_ops) &&
          pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->post_timestamp_ops) &&
          sub_cmd->vis_test_base.addr == 0ULL;
}

static inline void
pvr_volcanic_sub_cmd_force_geom_wait_frag(struct pvr_volcanic_sub_cmd *sub)
{
   sub->geom_wait_frag = true;
   sub->geom_wait_frag_defer_to_queue = false;
   if (sub->gs_pre_compute_sub_cmd) {
      sub->gs_pre_compute_sub_cmd->geom_wait_frag = true;
      sub->gs_pre_compute_sub_cmd->geom_wait_frag_defer_to_queue = false;
   }
}

/* The command buffer state a graphics job updates when its render ends. A
 * deferred CmdEndRendering() applies it early, finish_sub_cmd() again.
 */
static void note_graphics_pass_end(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   /* A graphics pass with no kick can't consume a pending geometry wait. */
   if (!graphics_has_draws_or_clears(sub_cmd) &&
       sub_cmd->geom_wait_frag && !sub_cmd->geom_wait_frag_defer_to_queue)
      cmd_buffer->geom_wait_frag_pending = true;
   if (sub_cmd->check_geom_hazard && sub_cmd->has_app_indirect_draw)
      pvr_volcanic_sub_cmd_force_geom_wait_frag(sub_cmd);
   if (sub_cmd->gs_pre_compute_sub_cmd) {
      struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
      if (!(gs_sub->geom_wait_frag && !gs_sub->geom_wait_frag_defer_to_queue)) {
         if (sub_cmd->geom_wait_frag && !sub_cmd->geom_wait_frag_defer_to_queue) {
            gs_sub->geom_wait_frag = true;
            gs_sub->geom_wait_frag_defer_to_queue = false;
         } else if (sub_cmd->geom_wait_frag &&
                    sub_cmd->geom_wait_frag_defer_to_queue) {
            gs_sub->geom_wait_frag = true;
            gs_sub->geom_wait_frag_defer_to_queue = true;
            gs_sub->vs_read_unknown = sub_cmd->vs_read_unknown;
            gs_sub->vs_read_count = sub_cmd->vs_read_count;
            if (sub_cmd->vs_read_count > 0U) {
               assert(sub_cmd->vs_read_count <= ARRAY_SIZE(gs_sub->vs_read_addrs));
               memcpy(gs_sub->vs_read_addrs, sub_cmd->vs_read_addrs,
                      sub_cmd->vs_read_count * sizeof(gs_sub->vs_read_addrs[0]));
               memcpy(gs_sub->vs_read_ends, sub_cmd->vs_read_ends,
                      sub_cmd->vs_read_count * sizeof(gs_sub->vs_read_ends[0]));
            }
         } else {
            gs_sub->geom_wait_frag = false;
            gs_sub->geom_wait_frag_defer_to_queue = false;
         }
      }
   }
   /* The barrier covers all later passes. One that didn't unconditionally
    * wait (including a queue-deferred cross-CB check) leaves the check to
    * the next pass.
    */
   if (sub_cmd->check_geom_hazard &&
       (!sub_cmd->geom_wait_frag || sub_cmd->geom_wait_frag_defer_to_queue))
      cmd_buffer->geom_hazard_check_pending = true;
   if (graphics_has_draws_or_clears(sub_cmd))
      pvr_volcanic_record_pass_frag_writes(cmd_buffer, sub_cmd);
}

static bool
pvr_volcanic_sub_cmd_can_emit_spec_pass_abort(
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool *mixed_out);

static void
pvr_volcanic_emit_spec_tess_pass_abort(struct pvr_volcanic_cmd_buffer *cmd,
                                       struct pvr_volcanic_sub_cmd *sub_cmd,
                                       struct pvr_volcanic_sub_cmd *gs_sub);

static void
finish_gs_pre_compute_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              struct pvr_volcanic_sub_cmd *sub_cmd,
                              bool emit_pass_abort)
{
   struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
   if (!gs_sub || pvr_csb_is_empty(&gs_sub->control_stream) ||
       gs_sub->cdm_terminated)
      return;

   if (emit_pass_abort && cmd_buffer->status == VK_SUCCESS)
      pvr_volcanic_emit_spec_tess_pass_abort(cmd_buffer, sub_cmd, gs_sub);
   const bool legacy = cmd_buffer->device->volcanic.cdm_fence_mode ==
                       PVR_VOLCANIC_CDM_FENCE_LEGACY;
   if (legacy && gs_sub->barrier_pending)
      pvr_volcanic_emit_cdm_fence(cmd_buffer, gs_sub);
   if (cmd_buffer->status == VK_SUCCESS) {
      const bool reuse_fence = legacy && gs_sub->last_was_fence &&
         cmd_buffer->device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
         !cmd_buffer->device->volcanic.keep_pds_fence;
      VkResult tres =
         pvr_volcanic_terminate_compute(&gs_sub->control_stream, reuse_fence);
      if (tres != VK_SUCCESS)
         cmd_buffer->status = tres;
      else
         gs_sub->cdm_terminated = true;
   }
}

static VkResult finish_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                               struct pvr_volcanic_sub_cmd *sub_cmd)
{
   VkResult result = VK_SUCCESS;

   if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
      note_graphics_pass_end(cmd_buffer, sub_cmd);

   if (sub_cmd->gs_pre_compute_sub_cmd &&
       !pvr_csb_is_empty(&sub_cmd->gs_pre_compute_sub_cmd->control_stream) &&
       !sub_cmd->gs_pre_compute_sub_cmd->cdm_terminated) {
      struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
      if (gs_sub->tess_batch_ops.size > 0U && cmd_buffer->status == VK_SUCCESS)
         pvr_volcanic_flush_tess_batch(cmd_buffer, gs_sub);
      util_dynarray_clear(&gs_sub->tess_batch_ops);
      if (gs_sub->gs_compact_ops.size > 0U && cmd_buffer->status == VK_SUCCESS)
         pvr_volcanic_flush_gs_compact_batch(cmd_buffer, gs_sub);
      util_dynarray_clear(&gs_sub->gs_compact_ops);
   }
   const bool can_spec_finalize =
      sub_cmd->spec_tess_hw_ind && sub_cmd->indirect_draws.size &&
      pvr_volcanic_sub_cmd_spec_meta_ok(sub_cmd);
   if (sub_cmd->indirect_draws.size && !can_spec_finalize) {
      /* Finalize after inserting draws at their recorded stream offsets. */
      finish_gs_pre_compute_sub_cmd(cmd_buffer, sub_cmd, false);
      if (sub_cmd->control_stream.status != VK_SUCCESS)
         cmd_buffer->status = sub_cmd->control_stream.status;
      return cmd_buffer->status;
   }

   /* Opt-in G4-A.2 IPP-stall bisect overrides (strictly NO-OP when unset). */
   {
      const char *g4a2_bisect = pvr_volcanic_g4a2_bisect(cmd_buffer->device);
      if (g4a2_bisect && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          sub_cmd->draw_count > 0U) {
         if (strcmp(g4a2_bisect, "no_bgnd") == 0)
            memset(sub_cmd->pds_bgnd, 0, sizeof(sub_cmd->pds_bgnd));
         else if (strcmp(g4a2_bisect, "tif_1") == 0 ||
                  strcmp(g4a2_bisect, "so0_zero_tif1") == 0)
            sub_cmd->isp_ctl =
               pvr_volcanic_pack_cr_isp_ctl(0x0001U, 0x7540U);
         else if (strcmp(g4a2_bisect, "tif_7") == 0)
            sub_cmd->isp_ctl =
               pvr_volcanic_pack_cr_isp_ctl(0x0007U, 0x7540U);
      }
   }

   if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_volcanic_finalize_sub_cmd_zls(cmd_buffer->device, sub_cmd);
      /* Hardware clear registers do not initialize omitted POUT registers when
       * a draw writes only a subset of cleared on-chip color attachments.
       * Fall back to the BGND clear shader so every cleared POUT is populated.
       */
      if (sub_cmd->hw_color_clear_active && sub_cmd->needs_bgnd_color_clear) {
         struct pvr_volcanic_mrt_layout mrt;
         pvr_volcanic_alloc_mrt_layout(&cmd_buffer->device->pdevice->dev_info,
                                       sub_cmd->color_formats,
                                       PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS,
                                       &mrt);
         uint32_t active_clear_mask = 0U;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
            if (sub_cmd->color_formats[i] != VK_FORMAT_UNDEFINED &&
                (sub_cmd->color_clear_mask & BITFIELD_BIT(i)))
               active_clear_mask |= BITFIELD_BIT(i);
         }
         if (active_clear_mask != 0U && mrt.num_tile_buffers == 0U)
            pvr_volcanic_emit_bgnd_clear_shader(cmd_buffer, sub_cmd, &mrt,
                                                active_clear_mask);
      }
   }

   if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       !pvr_csb_is_empty(&sub_cmd->control_stream) &&
       !sub_cmd->cdm_terminated) {
      const bool legacy = cmd_buffer->device->volcanic.cdm_fence_mode ==
                          PVR_VOLCANIC_CDM_FENCE_LEGACY;
      /* The full termination sequence also satisfies a deferred barrier. */
      if (legacy && sub_cmd->barrier_pending)
         pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);

      result = cmd_buffer->status;
      if (result == VK_SUCCESS) {
         /* Reuse an explicit trailing barrier's DOUTC fence. */
         const bool reuse_fence = legacy && sub_cmd->last_was_fence &&
            cmd_buffer->device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
            !cmd_buffer->device->volcanic.keep_pds_fence;
         result = pvr_volcanic_terminate_compute(&sub_cmd->control_stream, reuse_fence);
         if (result != VK_SUCCESS)
            cmd_buffer->status = result;
         else
            sub_cmd->cdm_terminated = true;
      }
   } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
              (sub_cmd->control_stream.deferred_cs_mem.size ||
               sub_cmd->color_clear_mask != 0U || sub_cmd->depth_clear ||
               sub_cmd->stencil_clear)) {
      const uint32_t fb_w = MAX2(sub_cmd->fb_width, 1U);
      const uint32_t fb_h = MAX2(sub_cmd->fb_height, 1U);
      if (sub_cmd->indirect_draws.size)
         sub_cmd->indirect_cs_end = sub_cmd->control_stream.deferred_cs_mem.size;
      uint32_t term_left = 0U, term_right = 0U, term_bottom = 0U;
      pvr_volcanic_try_clip_load_tiles(cmd_buffer, sub_cmd, fb_w, fb_h,
                                       &term_left, &term_right, &term_bottom);

      uint32_t term_ppp[3] = { 0 };
      pvr_volcanic_pack_ppp_terminate_tiles(term_left,
                                            term_right,
                                            term_bottom,
                                            term_ppp);

      pvr_dev_addr_t term_addr = PVR_DEV_ADDR_INVALID;
      if (pvr_volcanic_cmd_upload(cmd_buffer,
                                  sizeof(term_ppp),
                                  16U,
                                  term_ppp,
                                  &term_addr)) {
         /* Opt-in: PVR_VOLCANIC_G4A2_BISECT=dce_barrier_term emits a
          * DCE_BARRIER QWORD immediately before PPP_TERMINATE. */
         {
            const char *term_bisect = pvr_volcanic_g4a2_bisect(cmd_buffer->device);
            if (term_bisect && strcmp(term_bisect, "dce_barrier_term") == 0) {
               uint64_t *bw =
                  pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
               if (bw) {
                  *bw = pvr_volcanic_pack_dce_barrier();
               }
            }
         }
         uint64_t *qw = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 2U);
         if (qw) {
            *qw = pvr_volcanic_pack_dce_ppp_state_update(term_addr, 3U);
         }
      }

      /* Populate Volcanic DCE Handle Buffer (Buffer A) + 16-byte Resident
       * Descriptor (Buffer C) & State Block (Buffer B) in general_heap (full
       * 40-bit VAs), while DCE_HANDLE_ENTRY[31:0] encodes the 8-byte-aligned
       * component stream offset relative to vdm_dce_heap (0xEB_0000_0000).
       */
      struct pvr_winsys_heap *dce_heap = cmd_buffer->device->heaps.vdm_dce_heap;
      struct util_dynarray *words = &sub_cmd->control_stream.deferred_cs_mem;
      if (sub_cmd->control_stream.status != VK_SUCCESS)
         cmd_buffer->status = sub_cmd->control_stream.status;
      if (cmd_buffer->status != VK_SUCCESS)
         return cmd_buffer->status;
      if (!dce_heap) {
         cmd_buffer->status =
            vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return cmd_buffer->status;
      }
      assert(words->size && words->size % sizeof(uint64_t) == 0);
      pvr_dev_addr_t stream_addr = PVR_DEV_ADDR_INVALID;
      void *stream_map = pvr_volcanic_cmd_upload_in_heap(
         cmd_buffer, dce_heap, words->size, 128U, words->data, &stream_addr);
      if (!stream_map)
         return cmd_buffer->status;
      if (stream_addr.addr < dce_heap->base_addr.addr ||
          stream_addr.addr - dce_heap->base_addr.addr >= dce_heap->size ||
          (((stream_addr.addr - dce_heap->base_addr.addr) + 7ULL) >> 3) >
             UINT64_C(0xffffffff)) {
         cmd_buffer->status =
            vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return cmd_buffer->status;
      }
      const uint64_t stream_off = stream_addr.addr - dce_heap->base_addr.addr;
      const uint32_t qword_count = words->size / sizeof(uint64_t);
      sub_cmd->control_stream.start = stream_map;
      sub_cmd->control_stream.next = (uint8_t *)stream_map + words->size;
      /* Each draw commits a viewport scissor and depth-bias/sample mask.
       * Clear-only passes do not bind these tables, so skip the uncached
       * allocation when draw_count == 0.
       */
      if (sub_cmd->draw_count > 0U) {
         const uint32_t sc_entries = MAX2(sub_cmd->scissor_emit_count, 1U);
         const size_t size =
            ALIGN_POT(MAX2((size_t)256, (size_t)sc_entries * 16), 128);
         const size_t live_bytes = (size_t)sc_entries * 16U;
         pvr_dev_addr_t tables_addr = PVR_DEV_ADDR_INVALID;
         void *tables_map = pvr_volcanic_alloc_upload_aligned(
            cmd_buffer,
            &cmd_buffer->general_uncached_upload,
            &cmd_buffer->device->suballoc_general_uncached,
            2 * size,
            128U,
            &tables_addr);
         if (!tables_map)
            return cmd_buffer->status;
         if (live_bytes < size) {
            memset(tables_map, 0, live_bytes);
            memset((uint8_t *)tables_map + size, 0, live_bytes);
         } else {
            memset(tables_map, 0, 2 * size);
         }
         sub_cmd->scissor_base = tables_addr;
         sub_cmd->dbias_base = PVR_DEV_ADDR_OFFSET(sub_cmd->scissor_base, size);
      } else {
         sub_cmd->scissor_base = PVR_DEV_ADDR_INVALID;
         sub_cmd->dbias_base = PVR_DEV_ADDR_INVALID;
      }
      const uint64_t *qwords = words->data;
      uint32_t handle_count = 0U;
      for (uint32_t pos = 0U; pos < qword_count; handle_count++)
         pos += pvr_volcanic_dce_stream_split(&qwords[pos], qword_count - pos);

      /* Coalesce the DCE blocks into one upload, 128 B with up to 8 handles:
       *   +0x00            : handle entry table, padded to 64 B
       *   +table_bytes     : resident descriptor (+0x00) and state block (+0x20)
       *   +table_bytes+64  : optional 1-entry PPP_TERMINATE abort handle table
       */
      const uint32_t table_bytes =
         ALIGN_POT(handle_count * (uint32_t)sizeof(uint64_t), 64U);
      bool mixed_pass_abort = false;
      const bool need_dce_abort =
         pvr_volcanic_sub_cmd_can_emit_spec_pass_abort(sub_cmd,
                                                       &mixed_pass_abort) &&
         mixed_pass_abort && qword_count >= 1U;
      pvr_dev_addr_t dce_meta_addr = PVR_DEV_ADDR_INVALID;
      uint8_t *dce_meta_map = need_dce_abort
         ? pvr_volcanic_alloc_upload_aligned(
              cmd_buffer,
              &cmd_buffer->general_uncached_upload,
              &cmd_buffer->device->suballoc_general_uncached,
              table_bytes + 128U,
              64U,
              &dce_meta_addr)
         : pvr_volcanic_cmd_upload(
              cmd_buffer, table_bytes + 64U, 16U, NULL, &dce_meta_addr);
      if (dce_meta_map) {
         const pvr_dev_addr_t handle_addr = dce_meta_addr;
         const pvr_dev_addr_t rdesc_addr =
            PVR_DEV_ADDR_OFFSET(dce_meta_addr, table_bytes);
         const pvr_dev_addr_t state_va =
            PVR_DEV_ADDR_OFFSET(rdesc_addr, 0x20U);
         uint64_t *handles = (uint64_t *)dce_meta_map;
         uint32_t pos = 0U;
         for (uint32_t i = 0U; i < handle_count; i++) {
            const uint32_t count =
               pvr_volcanic_dce_stream_split(&qwords[pos], qword_count - pos);
            handles[i] = pvr_volcanic_pack_dce_handle_entry(
               PVR_DEV_ADDR(stream_off + pos * sizeof(uint64_t)), count);
            pos += count;
         }
         memset(&handles[handle_count], 0,
                table_bytes - handle_count * sizeof(*handles));
         sub_cmd->dce_handle_count = handle_count;
         uint64_t rdesc[8] = { 0 };
         pvr_volcanic_pack_dce_resident_desc(handle_addr, state_va, rdesc);
         rdesc[5] = (uint64_t)handle_count;
         memcpy(dce_meta_map + table_bytes, rdesc, sizeof(rdesc));
         if (need_dce_abort) {
            uint64_t *abort_handles =
               (uint64_t *)(dce_meta_map + table_bytes + 64U);
            abort_handles[0] = pvr_volcanic_pack_dce_handle_entry(
               PVR_DEV_ADDR(stream_off +
                            (uint64_t)(qword_count - 1U) * sizeof(uint64_t)),
               1U);
            memset(&abort_handles[1], 0, 64U - sizeof(*abort_handles));
            sub_cmd->dce_abort_handle_addr =
               PVR_DEV_ADDR_OFFSET(rdesc_addr, 64U);
         } else {
            sub_cmd->dce_abort_handle_addr = PVR_DEV_ADDR_INVALID;
         }
         sub_cmd->dce_handle_addr = handle_addr;
         sub_cmd->dce_handle_map = dce_meta_map;
         sub_cmd->dce_resident_desc_addr = rdesc_addr;
         sub_cmd->dce_resident_desc_map = dce_meta_map + table_bytes;
      } else {
         result = cmd_buffer->status;
      }
      if (sub_cmd->indirect_draws.size == 0U)
         pvr_volcanic_recycle_deferred_cs_mem(cmd_buffer, words);
   }

   finish_gs_pre_compute_sub_cmd(cmd_buffer, sub_cmd, true);

   return result;
}

static VkResult
end_sub_cmd_now(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   bool had_fused_fbcdc_recompress = false;
   cmd->current_sub_cmd = NULL;
   for (; sub; sub = sub->next_view) {
      had_fused_fbcdc_recompress |= sub->has_fused_fbcdc_recompress;
      VkResult result = finish_sub_cmd(cmd, sub);
      if (result != VK_SUCCESS)
         return result;
   }
   if (had_fused_fbcdc_recompress) {
      const bool can_check_draws =
         cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
         !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
      cmd->wait_lanes_pending |= PVR_VOLCANIC_LANE_COMPUTE;
      cmd->geom_wait_frag_pending |= !can_check_draws;
      cmd->geom_hazard_check_pending |= can_check_draws;
   }
   return VK_SUCCESS;
}

/* Close the job of a dynamic render whose CmdEndRendering() was deferred,
 * under the render state CmdEndRendering() would have closed it with. Any
 * command that may observe the job, or that is not a CmdBeginRendering()
 * continuing it or a barrier the render absorbs, comes here first.
 */
static VkResult
flush_deferred_render(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_dyn_render_defer *defer = &cmd->dyn_defer;
   const struct pvr_image_view *color_views[ARRAY_SIZE(cmd->color_views)];
   const bool in_render_pass = cmd->in_render_pass;
   const bool in_dynamic_rendering = cmd->in_dynamic_rendering;
   const uint32_t view_mask = cmd->dyn_view_mask;
   const uint32_t color_store_mask = cmd->dyn_color_store_mask;
   const bool depth_store = cmd->dyn_depth_store;
   const bool stencil_store = cmd->dyn_stencil_store;
   const struct pvr_image_view *ds_view = cmd->ds_view;

   assert(defer->pending && cmd->current_sub_cmd == defer->sub);
   const bool is_legacy_rp = defer->is_legacy_rp;
   defer->pending = false;
   defer->eligible = false;
   defer->is_legacy_rp = false;
   typed_memcpy(color_views, cmd->color_views, ARRAY_SIZE(color_views));
   typed_memcpy(cmd->color_views, defer->color_views, ARRAY_SIZE(color_views));
   cmd->in_render_pass = true;
   cmd->in_dynamic_rendering = !is_legacy_rp;
   cmd->dyn_view_mask = 0U;
   cmd->dyn_color_store_mask = defer->color_store_mask;
   cmd->dyn_depth_store = defer->depth_store;
   cmd->dyn_stencil_store = defer->stencil_store;
   cmd->ds_view = defer->ds_view;
   if (unlikely(cmd->device->volcanic.draw_attr) && cmd->current_sub_cmd &&
       cmd->current_sub_cmd->da_kick_reason == PVR_DA_KR_NONE)
      cmd->current_sub_cmd->da_kick_reason = PVR_DA_KR_RP_END;

   const VkResult result = end_sub_cmd_now(cmd);

   typed_memcpy(cmd->color_views, color_views, ARRAY_SIZE(color_views));
   cmd->in_render_pass = in_render_pass;
   cmd->in_dynamic_rendering = in_dynamic_rendering;
   cmd->dyn_view_mask = view_mask;
   cmd->dyn_color_store_mask = color_store_mask;
   cmd->dyn_depth_store = depth_store;
   cmd->dyn_stencil_store = stencil_store;
   cmd->ds_view = ds_view;
   return result;
}

void pvr_volcanic_flush_deferred_render(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (unlikely(cmd->dyn_defer.pending))
      flush_deferred_render(cmd);
}

VkResult
pvr_volcanic_cmd_buffer_end_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (unlikely(cmd->dyn_defer.pending))
      return flush_deferred_render(cmd);
   return end_sub_cmd_now(cmd);
}

/* ISPCTL.VISREG is 14 bits wide, but high indices alias other counters
 * on DXT. Use the verified low 4096 slots and rebase larger pools.
 */
#define PVR_VOLCANIC_VISREG_MASK BITFIELD_MASK(12)

static pvr_dev_addr_t
pvr_volcanic_vis_base(const struct pvr_volcanic_draw_state *draw)
{
   const uint32_t first = draw->occlusion_query & ~PVR_VOLCANIC_VISREG_MASK;
   return PVR_DEV_ADDR_OFFSET(draw->occlusion_pool->result_buffer->dev_addr,
                              first * draw->occlusion_pool->result_elem_stride);
}

static struct pvr_volcanic_sub_cmd *
alloc_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer, enum pvr_sub_cmd_type type)
{
   struct pvr_volcanic_sub_cmd *sub_cmd;

   const size_t zero_bytes =
      offsetof(struct pvr_volcanic_sub_cmd, eot_usc_words);

   if (!list_is_empty(&cmd_buffer->free_sub_cmds)) {
      sub_cmd = list_first_entry(&cmd_buffer->free_sub_cmds,
                                 struct pvr_volcanic_sub_cmd,
                                 link);
      list_del(&sub_cmd->link);
      memset(sub_cmd, 0, zero_bytes);
   } else {
      sub_cmd = vk_alloc(&cmd_buffer->vk.pool->alloc,
                         sizeof(*sub_cmd),
                         8,
                         VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!sub_cmd) {
         cmd_buffer->status =
            vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      memset(sub_cmd, 0, zero_bytes);
   }

   sub_cmd->type = type;
   sub_cmd->simultaneous_use =
      (cmd_buffer->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0U;
   sub_cmd->transfer_ops = UTIL_DYNARRAY_INIT;
   sub_cmd->shmem_patches = UTIL_DYNARRAY_INIT;
   sub_cmd->indirect_draws = UTIL_DYNARRAY_INIT;
   sub_cmd->query_ops = UTIL_DYNARRAY_INIT;
   sub_cmd->pre_timestamp_ops = UTIL_DYNARRAY_INIT;
   sub_cmd->post_timestamp_ops = UTIL_DYNARRAY_INIT;
   sub_cmd->tess_resets = UTIL_DYNARRAY_INIT;
   sub_cmd->tess_batch_ops = UTIL_DYNARRAY_INIT;
   sub_cmd->written_imported_bos = UTIL_DYNARRAY_INIT;
   sub_cmd->wait_lanes = cmd_buffer->wait_lanes_pending;
   sub_cmd->wait_gfx_geom_safe = cmd_buffer->wait_gfx_geom_safe_pending;
   cmd_buffer->wait_lanes_pending = 0U;
   cmd_buffer->wait_gfx_geom_safe_pending = false;
   if (unlikely(cmd_buffer->device->volcanic.draw_attr)) {
      sub_cmd->da_sub_id =
         pvr_volcanic_draw_attr_next_sub_id(cmd_buffer->device->volcanic.draw_attr);
      sub_cmd->da_wait_reasons = cmd_buffer->da_wait_reasons_pending;
      sub_cmd->da_wait_src_stage = cmd_buffer->da_wait_src_stage_pending;
      sub_cmd->da_wait_dst_stage = cmd_buffer->da_wait_dst_stage_pending;
      sub_cmd->da_wait_src_access = cmd_buffer->da_wait_src_access_pending;
      sub_cmd->da_wait_dst_access = cmd_buffer->da_wait_dst_access_pending;
      cmd_buffer->da_wait_reasons_pending = 0U;
      cmd_buffer->da_wait_src_stage_pending = 0ULL;
      cmd_buffer->da_wait_dst_stage_pending = 0ULL;
      cmd_buffer->da_wait_src_access_pending = 0ULL;
      cmd_buffer->da_wait_dst_access_pending = 0ULL;
   }
   if (type != PVR_SUB_CMD_TYPE_GRAPHICS &&
       cmd_buffer->geom_hazard_check_pending) {
      cmd_buffer->geom_wait_frag_pending = true;
      cmd_buffer->geom_hazard_check_pending = false;
      cmd_buffer->wait_gfx_geom_safe_pending = false;
      pvr_volcanic_clear_pending_frag_writes(cmd_buffer);
   }
   if (type == PVR_SUB_CMD_TYPE_COMPUTE) {
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_COMPUTE,
                   &sub_cmd->control_stream);
      if (cmd_buffer->device->volcanic.recycle_csb_bos)
         sub_cmd->control_stream.recycle_bo_list = &cmd_buffer->free_csb_bos;
   } else if (type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      sub_cmd->geom_wait_frag = cmd_buffer->geom_wait_frag_pending;
      sub_cmd->check_geom_hazard = cmd_buffer->geom_hazard_check_pending;
      if (cmd_buffer->draw.occlusion_pool)
         sub_cmd->vis_test_base = pvr_volcanic_vis_base(&cmd_buffer->draw);
      cmd_buffer->geom_wait_frag_pending = false;
      cmd_buffer->geom_hazard_check_pending = false;
      pvr_csb_init(cmd_buffer->device,
                   PVR_CMD_STREAM_TYPE_GRAPHICS_DEFERRED,
                   &sub_cmd->control_stream);
      if (cmd_buffer->deferred_cs_scratch.data) {
         sub_cmd->control_stream.deferred_cs_mem =
            cmd_buffer->deferred_cs_scratch;
         sub_cmd->control_stream.deferred_cs_mem.size = 0U;
         cmd_buffer->deferred_cs_scratch = UTIL_DYNARRAY_INIT;
      }
   }

   list_addtail(&sub_cmd->link, &cmd_buffer->sub_cmds);
   return sub_cmd;
}

struct pvr_volcanic_sub_cmd *
pvr_volcanic_cmd_buffer_start_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                      enum pvr_sub_cmd_type type)
{
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   /* With a copy release pending, whatever gets here needs a new job.
    * Dispatches that may join the current one don't, see defer_copy_release().
    */
   if (type != PVR_SUB_CMD_TYPE_EVENT && cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == type &&
       !cmd_buffer->current_sub_cmd->copy_release_pending)
      return cmd_buffer->current_sub_cmd;

   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   cmd_buffer->current_sub_cmd = alloc_sub_cmd(cmd_buffer, type);
   return cmd_buffer->current_sub_cmd;
}

static void
pvr_volcanic_consume_compute_wait_lanes(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                        struct pvr_volcanic_sub_cmd *sub_cmd)
{
   /* Later graphics may still have to wait for this very job. */
   if (unlikely(cmd_buffer->device->volcanic.draw_attr) &&
       (cmd_buffer->wait_lanes_pending & PVR_VOLCANIC_LANE_COMPUTE)) {
      sub_cmd->da_wait_reasons |= cmd_buffer->da_wait_reasons_pending;
      sub_cmd->da_wait_src_stage |= cmd_buffer->da_wait_src_stage_pending;
      sub_cmd->da_wait_dst_stage |= cmd_buffer->da_wait_dst_stage_pending;
      sub_cmd->da_wait_src_access |= cmd_buffer->da_wait_src_access_pending;
      sub_cmd->da_wait_dst_access |= cmd_buffer->da_wait_dst_access_pending;
      if (!(cmd_buffer->wait_lanes_pending & PVR_VOLCANIC_LANE_GFX)) {
         cmd_buffer->da_wait_reasons_pending = 0U;
         cmd_buffer->da_wait_src_stage_pending = 0ULL;
         cmd_buffer->da_wait_dst_stage_pending = 0ULL;
         cmd_buffer->da_wait_src_access_pending = 0ULL;
         cmd_buffer->da_wait_dst_access_pending = 0ULL;
      }
   }
   sub_cmd->wait_lanes |=
      cmd_buffer->wait_lanes_pending & PVR_VOLCANIC_LANE_COMPUTE;
   cmd_buffer->wait_lanes_pending &= ~PVR_VOLCANIC_LANE_COMPUTE;
}

/* Multiview framebuffers have one layer. Record a separate single-layer
 * render for each active bit so even background clears, loads and stores
 * without geometry skip the holes in a sparse mask. The ordinary submit
 * list owns the jobs; next_view only groups them while recording.
 */
static struct pvr_volcanic_sub_cmd *
start_render_views(struct pvr_volcanic_cmd_buffer *cmd)
{
   uint32_t mask = cmd->in_dynamic_rendering
                      ? cmd->dyn_view_mask
                      : cmd->render_pass->subpasses[cmd->subpass_idx].view_mask;
   struct pvr_volcanic_sub_cmd *sub =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_GRAPHICS);
   cmd->render_sub_cmd = sub;
   if (!sub || !mask)
      return sub;

   sub->view_index = u_bit_scan(&mask);
   while (mask) {
      sub->next_view = alloc_sub_cmd(cmd, PVR_SUB_CMD_TYPE_GRAPHICS);
      sub = sub->next_view;
      if (!sub)
         return NULL;
      sub->view_index = u_bit_scan(&mask);
   }
   return cmd->current_sub_cmd;
}

VkResult PVR_PER_ARCH(AllocateCommandBuffers)(
   VkDevice _device,
   const VkCommandBufferAllocateInfo *pAllocateInfo,
   VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(vk_command_pool, pool, pAllocateInfo->commandPool);
   VkResult result = VK_SUCCESS;
   uint32_t i;

   for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      struct pvr_volcanic_cmd_buffer *cmd_buffer;

      cmd_buffer = vk_zalloc(&pool->alloc,
                             sizeof(*cmd_buffer),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!cmd_buffer) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_free;
      }

      result = vk_command_buffer_init_with_params(&cmd_buffer->vk,
         &(struct vk_command_buffer_init_params){
            .pool = pool,
            .ops = &pvr_volcanic_cmd_buffer_ops,
            .level = pAllocateInfo->level,
            .needs_cmd_queue = pAllocateInfo->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
         });
      if (result != VK_SUCCESS) {
         vk_free(&pool->alloc, cmd_buffer);
         goto err_free;
      }

      cmd_buffer->device = device;
      cmd_buffer->status = VK_SUCCESS;
      list_inithead(&cmd_buffer->sub_cmds);
      list_inithead(&cmd_buffer->free_sub_cmds);
      list_inithead(&cmd_buffer->bo_list);
      list_inithead(&cmd_buffer->suballoc_bo_list);
      list_inithead(&cmd_buffer->free_csb_bos);
      cmd_buffer->compute_pipeline_bos = UTIL_DYNARRAY_INIT;
      cmd_buffer->outgrown_scratch_bos = UTIL_DYNARRAY_INIT;
      cmd_buffer->push_set_snapshots = UTIL_DYNARRAY_INIT;
      cmd_buffer->deferred_cs_scratch = UTIL_DYNARRAY_INIT;
      cmd_buffer->fs_sg_shmem_bos = UTIL_DYNARRAY_INIT;
      cmd_buffer->vs_sg_shmem_bos = UTIL_DYNARRAY_INIT;
      cmd_buffer->fbcdc_shadows = UTIL_DYNARRAY_INIT;
      pvr_volcanic_cmd_buffer_reset_state(cmd_buffer);

      pCommandBuffers[i] = pvr_volcanic_cmd_buffer_to_handle(cmd_buffer);
   }

   return VK_SUCCESS;

err_free:
   while (i--) {
      VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, pCommandBuffers[i]);
      pvr_volcanic_cmd_buffer_destroy(&cmd_buffer->vk);
      pCommandBuffers[i] = VK_NULL_HANDLE;
   }

   return result;
}

VkResult PVR_PER_ARCH(BeginCommandBuffer)(
   VkCommandBuffer commandBuffer,
   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   vk_command_buffer_begin(&cmd_buffer->vk, pBeginInfo);
   cmd_buffer->usage_flags = pBeginInfo->flags;
   if (cmd_buffer->device->volcanic.fbcdc_table) {
      cmd_buffer->fbcdc_home_gen = __atomic_load_n(
         &cmd_buffer->device->volcanic.fbcdc_table->storage_home_gen,
         __ATOMIC_ACQUIRE);
   }

   return VK_SUCCESS;
}

VkResult PVR_PER_ARCH(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   pvr_volcanic_fbcdc_storage_end(cmd_buffer);
   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
   /* Fail closed across command buffer boundaries. */
   if (cmd_buffer->geom_hazard_check_pending) {
      cmd_buffer->geom_wait_frag_pending = true;
      cmd_buffer->geom_hazard_check_pending = false;
      pvr_volcanic_clear_pending_frag_writes(cmd_buffer);
   }

   if (cmd_buffer->status != VK_SUCCESS)
      vk_command_buffer_set_error(&cmd_buffer->vk, cmd_buffer->status);
   else
      pvr_volcanic_cmd_buffer_build_submit_bo_cache(cmd_buffer);
   return vk_command_buffer_end(&cmd_buffer->vk);
}

void PVR_PER_ARCH(CmdBindPipeline)(VkCommandBuffer commandBuffer,
                                   VkPipelineBindPoint pipelineBindPoint,
                                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd_buffer->compute_pipeline = pipeline;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      cmd_buffer->draw.gfx_pipeline = pipeline;
}

void PVR_PER_ARCH(CmdBindDescriptorSets2KHR)(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const bool bind_compute =
      (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U;
   const bool bind_gfx =
      (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0U ||
      !bind_compute;

   unsigned dyn_off = 0U;
   for (uint32_t i = 0U; i < pBindDescriptorSetsInfo->descriptorSetCount; i++) {
      uint32_t set_idx = pBindDescriptorSetsInfo->firstSet + i;
      if (set_idx >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      VK_FROM_HANDLE(pvr_descriptor_set,
                     set,
                     pBindDescriptorSetsInfo->pDescriptorSets[i]);
      if (bind_compute)
         cmd_buffer->compute_desc_sets[set_idx] = set;
      if (bind_gfx)
         cmd_buffer->draw.gfx_desc_sets[set_idx] = set;
      if (set && set->layout && set->layout->dynamic_buffer_count) {
         unsigned count = set->layout->dynamic_buffer_count;
         assert(count <= PVR_MAX_DYNAMIC_BUFFERS);
         assert(dyn_off + count <= pBindDescriptorSetsInfo->dynamicOffsetCount);
         const uint32_t *offsets = pBindDescriptorSetsInfo->pDynamicOffsets + dyn_off;
         if (bind_compute)
            memcpy(cmd_buffer->compute_dynamic_offsets[set_idx], offsets,
                   count * sizeof(*offsets));
         if (bind_gfx) {
            if (memcmp(cmd_buffer->draw.gfx_dynamic_offsets[set_idx], offsets,
                       count * sizeof(*offsets)) != 0) {
               memcpy(cmd_buffer->draw.gfx_dynamic_offsets[set_idx], offsets,
                      count * sizeof(*offsets));
               cmd_buffer->draw.dyn_offset_gen[set_idx]++;
            }
         }
         dyn_off += count;
      }
   }
}

static size_t
pvr_volcanic_push_storage_new_cap(size_t needed)
{
   const size_t target = MAX2(needed, (size_t)16U);
   const size_t max_pot = (SIZE_MAX >> 1) + 1U;
   if (target > max_pot)
      return needed;

   return (size_t)util_next_power_of_two64((uint64_t)target);
}

static struct pvr_descriptor_set *pvr_volcanic_push_set_prepare(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_push_set *push_set,
   const struct pvr_descriptor_set **desc_sets,
   const struct vk_pipeline_layout *pipe_layout,
   uint32_t set_idx)
{
   if (!pipe_layout || set_idx >= PVR_MAX_DESCRIPTOR_SETS ||
       set_idx >= pipe_layout->set_count || !pipe_layout->set_layouts[set_idx])
      return NULL;

   struct pvr_descriptor_set_layout *set_layout =
      vk_to_pvr_descriptor_set_layout(pipe_layout->set_layouts[set_idx]);

   if (!push_set->set) {
      push_set->set = vk_zalloc(&cmd_buffer->vk.pool->alloc,
                                sizeof(*push_set->set),
                                8U,
                                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!push_set->set) {
         cmd_buffer->status = vk_error(cmd_buffer->device,
                                       VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      push_set->set->track_fbcdc_storage = true;
   }

   if (push_set->bound && push_set->bound_set != set_idx &&
       desc_sets[push_set->bound_set] == push_set->set) {
      desc_sets[push_set->bound_set] = NULL;
   }

   const bool reinit =
      push_set->set->layout != set_layout || desc_sets[set_idx] != push_set->set;
   if (reinit) {
      /* Keep both CPU shadows so regular writes and templates populate the
       * same texture slots as a pool-backed descriptor set.
       */
      size_t size;
      if (util_add_overflow(size_t,
                            (size_t)set_layout->size,
                            (size_t)set_layout->tex_state_size,
                            &size)) {
         cmd_buffer->status = vk_error(cmd_buffer->device,
                                       VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
      if (size > push_set->storage_cap) {
         const size_t new_cap = pvr_volcanic_push_storage_new_cap(size);
         uint8_t *new_storage = vk_realloc(&cmd_buffer->vk.pool->alloc,
                                           push_set->storage,
                                           new_cap,
                                           8U,
                                           VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!new_storage) {
            cmd_buffer->status = vk_error(cmd_buffer->device,
                                          VK_ERROR_OUT_OF_HOST_MEMORY);
            return NULL;
         }
         push_set->storage = new_storage;
         push_set->storage_cap = new_cap;
         memset(push_set->storage, 0, new_cap);
      } else if (size > 0U) {
         memset(push_set->storage, 0, size);
      }

      if (push_set->set->layout != set_layout) {
         vk_descriptor_set_layout_ref(&set_layout->vk);
         if (push_set->set->layout) {
            vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                           &push_set->set->layout->vk);
         }
         push_set->set->layout = set_layout;
      }
      push_set->set->size = set_layout->size;
      push_set->set->mapping = set_layout->size > 0U ? push_set->storage : NULL;
      push_set->set->tex_state_size = set_layout->tex_state_size;
      push_set->set->tex_state_mapping =
         set_layout->tex_state_size ? push_set->storage + set_layout->size : NULL;
      for (uint32_t i = 0U; i < push_set->set->storage_pck_info_count; i++)
         push_set->set->storage_pck_info[i] = PVR_PCK_FORMAT_INVALID;
      for (uint32_t i = 0U; i < push_set->set->storage_image_size_count; i++)
         push_set->set->storage_image_sizes[i] = 0U;
      for (uint32_t i = 0U; i < push_set->set->sampled_image_count; i++) {
         if (push_set->set->sampled_image_addrs)
            push_set->set->sampled_image_addrs[i] = 0U;
         if (push_set->set->sampled_image_sizes)
            push_set->set->sampled_image_sizes[i] = 0U;
      }
      if (push_set->set->fbcdc_storage_refs_used) {
         memset(push_set->set->fbcdc_storage_refs,
                0,
                push_set->set->fbcdc_storage_ref_count * sizeof(uint32_t));
         push_set->set->fbcdc_storage_refs_used = 0U;
      }
      PVR_PER_ARCH(descriptor_set_write_immutable_samplers)(set_layout,
                                                            push_set->set);
   }

   /* Both direct and template pushes invalidate the uploaded snapshot and
    * any cached stage template that references it, even on a partial push.
    */
   push_set->snapshot = NULL;
   push_set->set->update_gen++;
   push_set->set->dev_addr = PVR_DEV_ADDR_INVALID;
   push_set->set->tex_state_base_idx = 0U;
   desc_sets[set_idx] = push_set->set;
   push_set->bound = true;
   push_set->bound_set = set_idx;
   return push_set->set;
}

/* Indexed accesses need a GPU address, not a copy in shared registers.
 * Snapshot lazily on first use after each push. Earlier draws and dispatches
 * keep their own immutable bytes in the command buffer upload arenas.
 */
static bool pvr_volcanic_upload_push_set(struct pvr_volcanic_cmd_buffer *cmd,
                                         struct pvr_descriptor_set *set)
{
   if (set->dev_addr.addr)
      return true;

   if (set->tex_state_size) {
      struct pvr_winsys_heap *heap = cmd->device->heaps.texture_state_heap;
      pvr_dev_addr_t addr;
      /* Texture state indices count 16-byte slots, including the base. */
      assert(set->tex_state_size % 16U == 0U);
      const uint32_t extra_slots = set->tex_state_size / 16U - 1U;
      if (!pvr_volcanic_cmd_upload_in_heap(cmd, heap, set->tex_state_size, 128U,
                                           set->tex_state_mapping, &addr) ||
          !pvr_volcanic_tex_state_index(cmd, heap, addr, extra_slots,
                                        &set->tex_state_base_idx))
         return false;
   }

   return !set->size ||
          pvr_volcanic_cmd_upload_in_heap(cmd, cmd->device->heaps.general_heap,
                                         set->size, 64U, set->mapping,
                                         &set->dev_addr) != NULL;
}

/* A deferred draw reads its descriptors at submit time, but the push set is
 * rewritten in place by the next push. Copy its CPU state. The replay runs in
 * a scratch command buffer that cannot recognize or upload push sets, so
 * resolve the GPU copy now, while the recorded command buffer owns it.
 */
static const struct pvr_descriptor_set *
pvr_volcanic_push_set_snapshot(struct pvr_volcanic_cmd_buffer *cmd,
                               struct pvr_volcanic_push_set *push_set)
{
   if (push_set->snapshot)
      return push_set->snapshot;

   struct pvr_descriptor_set *set = push_set->set;
   if (!pvr_volcanic_upload_push_set(cmd, set))
      return NULL;

   const size_t shadow_size = (size_t)set->size + set->tex_state_size;
   const size_t sizes_size =
      set->storage_image_size_count * sizeof(*set->storage_image_sizes);
   const size_t sampled_size =
      set->sampled_image_count * sizeof(*set->sampled_image_sizes);
   const size_t pck_size =
      set->storage_pck_info_count * sizeof(*set->storage_pck_info);
   const size_t sizes_offset = ALIGN_POT(sizeof(*set), 8U);
   const size_t sampled_offset = sizes_offset + sizes_size;
   const size_t shadow_offset = sampled_offset + sampled_size * 2U;
   const size_t pck_offset = shadow_offset + ALIGN_POT(shadow_size, 8U);

   uint8_t *mem = vk_alloc(&cmd->vk.pool->alloc,
                           pck_offset + pck_size,
                           8U,
                           VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   struct pvr_descriptor_set **slot =
      mem ? util_dynarray_grow(&cmd->push_set_snapshots,
                               struct pvr_descriptor_set *, 1)
          : NULL;
   if (!slot) {
      vk_free(&cmd->vk.pool->alloc, mem);
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }

   struct pvr_descriptor_set *copy = (struct pvr_descriptor_set *)mem;
   *copy = *set;
   /* Shadows are synchronized while recording, not by the replay. */
   copy->fbcdc_storage_refs = NULL;
   copy->fbcdc_storage_ref_count = 0U;
   copy->fbcdc_storage_refs_used = 0U;
   if (set->mapping) {
      copy->mapping = mem + shadow_offset;
      memcpy(copy->mapping, set->mapping, set->size);
   }
   if (set->tex_state_mapping) {
      copy->tex_state_mapping = mem + shadow_offset + set->size;
      memcpy(copy->tex_state_mapping, set->tex_state_mapping,
             set->tex_state_size);
   }
   if (sizes_size) {
      copy->storage_image_sizes = (uint64_t *)(mem + sizes_offset);
      memcpy(copy->storage_image_sizes, set->storage_image_sizes, sizes_size);
   }
   if (sampled_size) {
      copy->sampled_image_addrs = (uint64_t *)(mem + sampled_offset);
      copy->sampled_image_sizes =
         (uint64_t *)(mem + sampled_offset + sampled_size);
      memcpy(copy->sampled_image_addrs, set->sampled_image_addrs, sampled_size);
      memcpy(copy->sampled_image_sizes, set->sampled_image_sizes, sampled_size);
   }
   if (pck_size) {
      copy->storage_pck_info = (uint32_t *)(mem + pck_offset);
      memcpy(copy->storage_pck_info, set->storage_pck_info, pck_size);
   }
   vk_descriptor_set_layout_ref(&copy->layout->vk);

   *slot = copy;
   push_set->snapshot = copy;
   return copy;
}

void PVR_PER_ARCH(CmdPushDescriptorSet2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, pipe_layout, pPushDescriptorSetInfo->layout);

   const bool push_compute =
      (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) != 0U;
   const bool push_gfx =
      (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) != 0U ||
      !push_compute;

   if (push_compute) {
      struct pvr_descriptor_set *set = pvr_volcanic_push_set_prepare(
         cmd_buffer, &cmd_buffer->push_set_compute, cmd_buffer->compute_desc_sets,
         pipe_layout, pPushDescriptorSetInfo->set);
      if (set) {
         for (uint32_t i = 0U; i < pPushDescriptorSetInfo->descriptorWriteCount; i++) {
            pvr_volcanic_write_descriptor_set(
               cmd_buffer->device, set, &pPushDescriptorSetInfo->pDescriptorWrites[i]);
         }
      }
   }

   if (push_gfx) {
      struct pvr_descriptor_set *set = pvr_volcanic_push_set_prepare(
         cmd_buffer, &cmd_buffer->push_set_gfx, cmd_buffer->draw.gfx_desc_sets,
         pipe_layout, pPushDescriptorSetInfo->set);
      if (set) {
         for (uint32_t i = 0U; i < pPushDescriptorSetInfo->descriptorWriteCount; i++) {
            pvr_volcanic_write_descriptor_set(
               cmd_buffer->device, set, &pPushDescriptorSetInfo->pDescriptorWrites[i]);
         }
      }
   }
}

void PVR_PER_ARCH(CmdPushDescriptorSetWithTemplate2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(vk_pipeline_layout, pipe_layout, pPushDescriptorSetInfo->layout);
   VK_FROM_HANDLE(vk_descriptor_update_template,
                  templ,
                  pPushDescriptorSetInfo->descriptorUpdateTemplate);
   if (!templ)
      return;

   const bool is_compute = (templ->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE);
   struct pvr_descriptor_set *set = pvr_volcanic_push_set_prepare(
      cmd_buffer,
      is_compute ? &cmd_buffer->push_set_compute : &cmd_buffer->push_set_gfx,
      is_compute ? cmd_buffer->compute_desc_sets : cmd_buffer->draw.gfx_desc_sets,
      pipe_layout,
      pPushDescriptorSetInfo->set);
   if (set) {
      pvr_volcanic_update_descriptor_set_with_template(
         cmd_buffer->device, set, templ, pPushDescriptorSetInfo->pData);
   }
}

void PVR_PER_ARCH(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   const uint32_t offset = pPushConstantsInfo->offset;
   const uint32_t size = pPushConstantsInfo->size;
   if (offset <= sizeof(cmd_buffer->draw.push_constants) &&
       size <= sizeof(cmd_buffer->draw.push_constants) - offset) {
      if (size == 0U || !pPushConstantsInfo->pValues)
         return;

      const VkShaderStageFlags stages = pPushConstantsInfo->stageFlags;
      const VkShaderStageFlags vs_stages =
         VK_SHADER_STAGE_VERTEX_BIT |
         VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
         VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
         VK_SHADER_STAGE_GEOMETRY_BIT;
      const VkShaderStageFlags known_gfx_stages =
         vs_stages | VK_SHADER_STAGE_FRAGMENT_BIT;
      /* Fail closed on 0, ALL, ALL_GRAPHICS, or any unrecognized stage bit. */
      const bool has_unknown_or_all =
         stages == 0U ||
         (stages & ~(known_gfx_stages | VK_SHADER_STAGE_COMPUTE_BIT)) != 0U;
      const bool bump_vs = has_unknown_or_all || (stages & vs_stages) != 0U;
      const bool bump_fs =
         has_unknown_or_all || (stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0U;

      static_assert(sizeof(cmd_buffer->draw.push_constants) <= 256U,
                    "push-constant stale dword mask requires <= 256 bytes");
      const uint32_t first_dw = offset / 4U;
      const uint32_t last_dw = (offset + size - 1U) / 4U;
      const uint32_t dw_count = last_dw - first_dw + 1U;
      const uint64_t dw_mask =
         dw_count >= 64U ? ~0ULL : (((1ULL << dw_count) - 1ULL) << first_dw);

      const bool within_valid =
         offset + size <= cmd_buffer->draw.push_constants_size;
      const bool changed =
         !within_valid ||
         memcmp(cmd_buffer->draw.push_constants + offset,
                pPushConstantsInfo->pValues,
                size) != 0;
      if (changed) {
         memcpy(cmd_buffer->draw.push_constants + offset,
                pPushConstantsInfo->pValues,
                size);
         cmd_buffer->draw.push_constants_size =
            MAX2(cmd_buffer->draw.push_constants_size, offset + size);
         const uint32_t next_gen = ++cmd_buffer->push_const_gen_next;
         if (bump_vs) {
            cmd_buffer->draw.vs_push_const_gen = next_gen;
            cmd_buffer->draw.vs_pc_stale_mask &= ~dw_mask;
         } else {
            cmd_buffer->draw.vs_pc_stale_mask |= dw_mask;
         }
         if (bump_fs) {
            cmd_buffer->draw.fs_push_const_gen = next_gen;
            cmd_buffer->draw.fs_pc_stale_mask &= ~dw_mask;
         } else {
            cmd_buffer->draw.fs_pc_stale_mask |= dw_mask;
         }
      } else {
         /* Bytes match push_constants[], but catch up any stage whose range
          * overlaps dwords written more recently by another stage.
          */
         const bool catch_vs =
            bump_vs && (cmd_buffer->draw.vs_pc_stale_mask & dw_mask) != 0ULL;
         const bool catch_fs =
            bump_fs && (cmd_buffer->draw.fs_pc_stale_mask & dw_mask) != 0ULL;
         if (catch_vs || catch_fs) {
            const uint32_t next_gen = ++cmd_buffer->push_const_gen_next;
            if (catch_vs) {
               cmd_buffer->draw.vs_push_const_gen = next_gen;
               cmd_buffer->draw.vs_pc_stale_mask &= ~dw_mask;
            }
            if (catch_fs) {
               cmd_buffer->draw.fs_push_const_gen = next_gen;
               cmd_buffer->draw.fs_pc_stale_mask &= ~dw_mask;
            }
         }
      }
   }
}

void PVR_PER_ARCH(CmdBindVertexBuffers2)(VkCommandBuffer commandBuffer,
                                         uint32_t firstBinding,
                                         uint32_t bindingCount,
                                         const VkBuffer *pBuffers,
                                         const VkDeviceSize *pOffsets,
                                         const VkDeviceSize *pSizes,
                                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (!cmd_buffer)
      return;

   if (bindingCount > 0U)
      cmd_buffer->reset_dirty_flags |= PVR_VOLCANIC_RESET_VERTEX_BINDINGS;

   bool any_changed = false;
   for (uint32_t i = 0U; i < bindingCount; i++) {
      uint32_t slot = firstBinding + i;
      if (slot >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
         continue;

      struct pvr_volcanic_vertex_binding_state *dst =
         &cmd_buffer->draw.vertex_bindings[slot];
      VkBuffer buffer_handle = pBuffers ? pBuffers[i] : VK_NULL_HANDLE;
      if (buffer_handle == VK_NULL_HANDLE) {
         const uint32_t new_stride = pStrides ? (uint32_t)pStrides[i] : dst->stride;
         if (dst->valid || dst->dev_addr.addr != PVR_DEV_ADDR_INVALID.addr ||
             dst->size != 0U || dst->stride != new_stride ||
             (cmd_buffer->draw.vertex_bindings_mask & (1U << slot))) {
            any_changed = true;
            dst->valid = false;
            dst->dev_addr = PVR_DEV_ADDR_INVALID;
            dst->size = 0U;
            dst->stride = new_stride;
            cmd_buffer->draw.vertex_bindings_mask &= ~(1U << slot);
         }
         continue;
      }

      VK_FROM_HANDLE(pvr_buffer, buffer, buffer_handle);
      if (!buffer) {
         const uint32_t new_stride = pStrides ? (uint32_t)pStrides[i] : dst->stride;
         if (dst->valid || dst->dev_addr.addr != PVR_DEV_ADDR_INVALID.addr ||
             dst->size != 0U || dst->stride != new_stride ||
             (cmd_buffer->draw.vertex_bindings_mask & (1U << slot))) {
            any_changed = true;
            dst->valid = false;
            dst->dev_addr = PVR_DEV_ADDR_INVALID;
            dst->size = 0U;
            dst->stride = new_stride;
            cmd_buffer->draw.vertex_bindings_mask &= ~(1U << slot);
         }
         continue;
      }

      VkDeviceSize offset = pOffsets ? pOffsets[i] : 0U;
      const pvr_dev_addr_t new_addr = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset);
      const VkDeviceSize new_size =
         vk_buffer_range(&buffer->vk, offset, pSizes ? pSizes[i] : VK_WHOLE_SIZE);
      const uint32_t new_stride = pStrides ? (uint32_t)pStrides[i] : dst->stride;
      if (!dst->valid || dst->dev_addr.addr != new_addr.addr ||
          dst->size != new_size || dst->stride != new_stride ||
          !(cmd_buffer->draw.vertex_bindings_mask & (1U << slot))) {
         any_changed = true;
         dst->dev_addr = new_addr;
         dst->size = new_size;
         dst->stride = new_stride;
         dst->valid = true;
         cmd_buffer->draw.vertex_bindings_mask |= (1U << slot);
      }
   }
   if (any_changed) {
      uint32_t next_gen = ++cmd_buffer->vertex_bindings_gen_next;
      if (unlikely(next_gen == 0U)) {
         if (cmd_buffer->caches)
            cmd_buffer->caches->last_vbo_pds.valid_gen = 0U;
         next_gen = ++cmd_buffer->vertex_bindings_gen_next;
      }
      cmd_buffer->draw.vertex_bindings_gen = next_gen;
   }
}

void PVR_PER_ARCH(CmdBindIndexBuffer2)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer,
                                       VkDeviceSize offset,
                                       VkDeviceSize size,
                                       VkIndexType indexType)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, buffer, _buffer);

   switch (indexType) {
   case VK_INDEX_TYPE_UINT32:
      cmd_buffer->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
      break;
   case VK_INDEX_TYPE_UINT8_KHR:
      cmd_buffer->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT8;
      break;
   case VK_INDEX_TYPE_UINT16:
   default:
      cmd_buffer->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
      break;
   }

   cmd_buffer->draw.index_buffer = buffer;
   cmd_buffer->draw.index_buffer_offset = offset;
   if (!buffer) {
      /* VK_KHR_maintenance6 allows binding VK_NULL_HANDLE as the index buffer;
       * point at the zero page with size 0 so hardware never dereferences VA 0. */
      if (cmd_buffer->device && cmd_buffer->device->null_state.zero_bo &&
          cmd_buffer->device->null_state.zero_bo->vma) {
         cmd_buffer->draw.index_buffer_va =
            cmd_buffer->device->null_state.zero_bo->vma->dev_addr;
      } else {
         cmd_buffer->draw.index_buffer_va = PVR_DEV_ADDR_INVALID;
      }
      cmd_buffer->draw.index_buffer_size = 0U;
      return;
   }

   cmd_buffer->draw.index_buffer_va = PVR_DEV_ADDR_OFFSET(buffer->dev_addr, offset);
   cmd_buffer->draw.index_buffer_size =
      vk_buffer_range(&buffer->vk, offset, size);
}

static bool pvr_volcanic_can_fuse_dispatch_fence(const struct pvr_device *device)
{
   return device->volcanic.cdm_bisect == PVR_VOLCANIC_CDM_BISECT_FULL &&
          !device->volcanic.keep_pds_fence &&
          device->pds_compute_fence_program.pvr_bo &&
          device->nop_program.pds.pvr_bo;
}

/* Without an intervening VkMemoryBarrier or pending copy dependency, stall a
 * shared-register reload on prior USC waves directly via SD_TYPE_USC instead of
 * emitting a standalone drain + PDS fence.
 */
static bool can_wait_on_usc(const struct pvr_device *device,
                            const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return device->volcanic.cdm_fence_mode == PVR_VOLCANIC_CDM_FENCE_LEGACY &&
          sub_cmd->dispatch_count > 0U && !sub_cmd->last_was_fence &&
          !sub_cmd->barrier_pending && device->nop_program.consts &&
          !(sub_cmd->copy_to_copy_barrier && sub_cmd->has_transfer_dispatch);
}

static void pvr_volcanic_emit_cdm_fence_with_dependency(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool wait_on_usc)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_pds_upload *fence = &device->pds_compute_fence_program;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_COMPUTE ||
       sub_cmd->dispatch_count == 0U || sub_cmd->last_was_fence ||
       !fence->pvr_bo)
      return;

   /* Tier 1 moves the wait on prior USC waves to the DOUTC kick. */
   const uint32_t cdm_csf = PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                                                  cdm_control_stream_format,
                                                  5U);
   const bool emit_usc_drain = !wait_on_usc && device->nop_program.pds.pvr_bo;
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *p = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                           emit_usc_drain ? 16U : 8U);
   if (p) {
      if (emit_usc_drain) {
         pvr_volcanic_pack_usc_drain(device, p);
         p += 8U;
      }
      pvr_volcanic_pack_cdm_fence_kernel_dep(
         PVR_DEV_ADDR(fence->data_offset),
         PVR_DEV_ADDR(fence->code_offset),
         DIV_ROUND_UP(fence->data_size, 4U),
         wait_on_usc ? VOLCANIC_CDMCTRL_SD_TYPE_USC : VOLCANIC_CDMCTRL_SD_TYPE_PDS,
         true,
         cdm_csf >= 5U,
         p);
      sub_cmd->last_was_fence = true;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   sub_cmd->barrier_pending = false;
   sub_cmd->global_shmem_active_stride = 0U;
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

void pvr_volcanic_emit_cdm_fence(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd)
{
   pvr_volcanic_emit_cdm_fence_with_dependency(cmd_buffer, sub_cmd, false);
}

/* A visibility-base change, like a local read barrier, can split a render
 * before its final store. Preserve written attachments even when their final
 * storeOp is DONT_CARE, without forcing stores or external-write marks on
 * untouched DONT_CARE attachments.
 */
static void store_render_view(struct pvr_volcanic_cmd_buffer *cmd,
                              struct pvr_volcanic_sub_cmd *sub)
{
   bool pbe_dirty = false;
   const bool has_draws = sub->draw_count != 0U || sub->indirect_draws.size != 0U;

   for (uint32_t i = 0; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (cmd->color_views[i] && !(sub->color_store_mask & BITFIELD_BIT(i)) &&
          (has_draws || (sub->color_clear_mask & BITFIELD_BIT(i)))) {
         sub->color_store_mask |= BITFIELD_BIT(i);
         pvr_volcanic_sub_cmd_mark_external_write(sub, cmd->color_views[i]);
         pbe_dirty = true;
      }
   }
   if (pbe_dirty) {
      pvr_volcanic_setup_render_pass_pbe_isp(cmd, sub, sub->rt_dataset,
                                             cmd->color_views, sub->fb_width,
                                             sub->fb_height, NULL);
   }
   const bool maybe_indirect = sub->indirect_draws.size != 0U;
   const bool need_depth_store =
      sub->has_depth_buffer && !sub->depth_store &&
      (sub->depth_clear || sub->any_draw_writes_depth || maybe_indirect);
   const bool need_stencil_store =
      sub->has_stencil_buffer && !sub->stencil_store &&
      (sub->stencil_clear || sub->any_draw_writes_stencil || maybe_indirect);
   if (cmd->ds_view && (need_depth_store || need_stencil_store)) {
      if (need_depth_store) {
         sub->depth_store = true;
         sub->depth_dont_care = false;
      }
      if (need_stencil_store) {
         sub->stencil_store = true;
         sub->stencil_dont_care = false;
      }
      pvr_volcanic_sub_cmd_mark_external_write(sub, cmd->ds_view);
      pvr_volcanic_setup_sub_cmd_zls(sub, cmd->ds_view);
   }
}

void pvr_volcanic_split_render(struct pvr_volcanic_cmd_buffer *cmd)
{
   for (struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd; sub;
        sub = sub->next_view) {
      if (unlikely(cmd->device->volcanic.draw_attr) &&
          sub->da_kick_reason == PVR_DA_KR_NONE)
         sub->da_kick_reason = PVR_DA_KR_DYN_BARRIER_SPLIT;
      store_render_view(cmd, sub);
   }
   cmd->geom_wait_frag_pending = true;
   pvr_volcanic_cmd_buffer_end_sub_cmd(cmd);
}

/* Whether geom_hazard_check_pending may be used instead of always waiting.
 * Secondary and simultaneous use command buffers fail closed.
 */
static bool
can_check_geom_hazard(const struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   return cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
          !(cmd_buffer->usage_flags &
            VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
}

static bool
pvr_volcanic_pipeline_pre_rast_has_mem_access(
   const struct pvr_volcanic_pipeline *pipe)
{
   /* Uniform buffers are fine: dependencies that make them visible always wait,
    * see pvr_volcanic_access_allows_geom_hazard_check().
    */
   return !pipe || pipe->graphics.vs_writes_memory ||
          pipe->graphics.vs_reads_global_mem ||
          pipe->graphics.has_xfb ||
          pipe->graphics.gs_xfb_streams_written != 0U;
}

#define PVR_VOLCANIC_VS_NON_UBO_UNKNOWN BITFIELD64_BIT(63)
#define PVR_VOLCANIC_MAX_VS_DESC_ELEMS 64U

enum pvr_volcanic_draw_geom_wait {
   PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE = 0,
   PVR_VOLCANIC_DRAW_GEOM_WAIT_DEFER_TO_QUEUE,
   PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE,
};

static void
pvr_volcanic_clear_pending_frag_writes(struct pvr_volcanic_cmd_buffer *cmd)
{
   cmd->pending_frag_write_unknown = false;
   cmd->prior_cb_frag_write_pending = false;
   cmd->pending_frag_write_count = 0U;
}

static void
pvr_volcanic_note_frag_image_ranges(
   bool *unknown,
   uint8_t *count,
   uint64_t addrs[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   uint64_t ends[PVR_VOLCANIC_MAX_PENDING_FRAG_WRITES],
   const struct pvr_image *image)
{
   if (!image)
      return;
   if (!image->vma || !image->vma->bo || !image->dev_addr.addr ||
       !image->total_size) {
      *unknown = true;
      return;
   }
   if (image->vma->bo->is_imported || image->vma->bo->is_exported) {
      *unknown = true;
      return;
   }
   pvr_volcanic_frag_range_add(unknown, count, addrs, ends,
                               image->dev_addr.addr, image->total_size);
   if (image->fbcdc.bound) {
      const uint64_t enc_size =
         (uint64_t)image->fbcdc.header_size + image->fbcdc.data_bytes;
      pvr_volcanic_frag_range_add(unknown, count, addrs, ends,
                                  image->fbcdc.encoded_addr.addr, enc_size);
      if (image->fbcdc.split_ds) {
         const uint64_t st_size =
            (uint64_t)image->fbcdc.stencil.header_size +
            image->fbcdc.stencil.data_bytes;
         pvr_volcanic_frag_range_add(unknown, count, addrs, ends,
                                     image->fbcdc.stencil.encoded_addr.addr,
                                     st_size);
      }
   }
   if (image->has_bptc_shadow && image->bptc_shadow_bo &&
       image->bptc_shadow_bo->vma && image->bptc_shadow_plane.size) {
      pvr_volcanic_frag_range_add(unknown, count, addrs, ends,
                                  image->bptc_shadow_bo->vma->dev_addr.addr,
                                  image->bptc_shadow_plane.size);
   }
   const struct pvr_image *shadow =
      __atomic_load_n(&image->fbcdc.storage_shadow, __ATOMIC_ACQUIRE);
   if (shadow && shadow != image)
      pvr_volcanic_note_frag_image_ranges(unknown, count, addrs, ends, shadow);
}

static void
pvr_volcanic_record_pass_frag_writes(struct pvr_volcanic_cmd_buffer *cmd,
                                     struct pvr_volcanic_sub_cmd *sub)
{
   const bool sub_unknown =
      sub->has_mem_write || sub->has_storage_image_write ||
      sub->writes_external_bo || sub->writes_imported_bo ||
      sub->vis_test_base.addr != 0ULL;

   if (!sub->frag_writes_recorded) {
      sub->frag_writes_recorded = true;
      sub->frag_writes_unknown = sub_unknown;
      sub->frag_writes_count = 0U;
      if (!sub->frag_writes_unknown) {
         for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
            if (cmd->color_views[i]) {
               pvr_volcanic_note_frag_image_ranges(
                  &sub->frag_writes_unknown, &sub->frag_writes_count,
                  sub->frag_writes_addrs, sub->frag_writes_ends,
                  pvr_image_view_get_image(cmd->color_views[i]));
            }
         }
         if (cmd->ds_view) {
            pvr_volcanic_note_frag_image_ranges(
               &sub->frag_writes_unknown, &sub->frag_writes_count,
               sub->frag_writes_addrs, sub->frag_writes_ends,
               pvr_image_view_get_image(cmd->ds_view));
         }
      }
   } else if (sub_unknown) {
      /* Indirect expansion replays a copied sub_cmd whose attachments were
       * recorded on the source CB; only fail-closed if expansion added a hazard.
       */
      sub->frag_writes_unknown = true;
   }

   if (sub->geom_wait_frag && !sub->geom_wait_frag_defer_to_queue)
      pvr_volcanic_clear_pending_frag_writes(cmd);
   if (sub->frag_writes_unknown) {
      cmd->pending_frag_write_unknown = true;
      return;
   }
   for (uint8_t i = 0U; i < sub->frag_writes_count; i++) {
      pvr_volcanic_frag_range_add_bounds(
         &cmd->pending_frag_write_unknown, &cmd->pending_frag_write_count,
         cmd->pending_frag_write_addrs, cmd->pending_frag_write_ends,
         sub->frag_writes_addrs[i], sub->frag_writes_ends[i]);
   }
}

static bool
pvr_volcanic_range_hits_pending_frag(const struct pvr_volcanic_cmd_buffer *cmd,
                                     uint64_t start,
                                     uint64_t size)
{
   if (cmd->pending_frag_write_unknown)
      return true;
   if (!start || !size)
      return false;
   start = pvr_volcanic_frag_addr_bits(start);
   if (size > UINT64_MAX - start)
      return true;
   const uint64_t end = start + size;
   for (uint8_t i = 0U; i < cmd->pending_frag_write_count; i++) {
      if (start < cmd->pending_frag_write_ends[i] &&
          cmd->pending_frag_write_addrs[i] < end)
         return true;
   }
   return false;
}

static bool
pvr_volcanic_sampled_slot_range(const struct pvr_descriptor_set *set,
                                const struct pvr_descriptor_set_layout_binding *binding,
                                uint32_t elem,
                                uint64_t *addr_out,
                                uint64_t *size_out)
{
   if (!set->layout || !set->sampled_image_addrs || !set->sampled_image_sizes ||
       elem >= PVR_VOLCANIC_MAX_VS_DESC_ELEMS)
      return false;
   const uint32_t b = (uint32_t)(binding - set->layout->bindings);
   const uint32_t slot = b * PVR_VOLCANIC_MAX_VS_DESC_ELEMS + elem;
   if (slot >= set->sampled_image_count)
      return false;
   *addr_out = set->sampled_image_addrs[slot];
   *size_out = set->sampled_image_sizes[slot];
   return true;
}

static enum pvr_volcanic_draw_geom_wait
pvr_volcanic_vs_desc_elem_check(
   const struct pvr_volcanic_cmd_buffer *cmd,
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem)
{
   VkDescriptorType type = binding->type;
   if (type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
      if (!set->mutable_types)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      const uint32_t slot = binding->mutable_slot_offset + elem;
      if (slot >= set->mutable_slot_count || !set->mutable_types[slot])
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      type = (VkDescriptorType)(set->mutable_types[slot] - 1U);
   }

   uint64_t addr = 0U;
   uint64_t size = 0U;
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      if (!set->mapping || binding->offset == ~0U ||
          binding->stride < sizeof(struct pvr_buffer_descriptor))
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      struct pvr_buffer_descriptor desc;
      memcpy(&desc,
             (const uint8_t *)set->mapping + binding->offset +
                (size_t)elem * binding->stride,
             sizeof(desc));
      if (!desc.addr)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;
      if (!desc.size)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      addr = desc.addr;
      size = desc.size;
      break;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: {
      if (!pvr_volcanic_sampled_slot_range(set, binding, elem, &addr, &size))
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      if (!addr && !size)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;
      if (!addr || !size)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      break;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   default:
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   }

   if (pvr_volcanic_range_hits_pending_frag(cmd, addr, size))
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   if (!cmd->prior_cb_frag_write_pending)
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;

   pvr_volcanic_frag_range_add(&sub->vs_read_unknown, &sub->vs_read_count,
                               sub->vs_read_addrs, sub->vs_read_ends,
                               addr, size);
   if (sub->vs_read_unknown)
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   return PVR_VOLCANIC_DRAW_GEOM_WAIT_DEFER_TO_QUEUE;
}

static enum pvr_volcanic_draw_geom_wait
pvr_volcanic_vs_non_ubo_check_pending_frag(
   const struct pvr_volcanic_cmd_buffer *cmd,
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_volcanic_pipeline *pipe)
{
   if (!pipe || !pipe->graphics.vs_uses_non_ubo_desc)
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;
   if (cmd->pending_frag_write_unknown)
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;

   bool any_mask = false;
   bool defer = false;
   for (unsigned s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      const uint64_t mask = pipe->graphics.vs_non_ubo_bindings[s];
      if (!mask)
         continue;
      any_mask = true;
      if (mask & PVR_VOLCANIC_VS_NON_UBO_UNKNOWN)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      const struct pvr_descriptor_set *set = cmd->draw.gfx_desc_sets[s];
      if (!set || !set->layout || set->layout->has_update_after_bind ||
          set->layout->has_variable_descriptor_count ||
          set->layout->has_mutable_descriptor)
         return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
      u_foreach_bit64 (b, mask) {
         if (b >= set->layout->binding_count)
            return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
         const struct pvr_descriptor_set_layout_binding *binding =
            &set->layout->bindings[b];
         if (binding->flags &
             (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
              VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
              VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT))
            return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
         uint32_t count = binding->descriptor_count;
         if (!count || count > PVR_VOLCANIC_MAX_VS_DESC_ELEMS)
            return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
         for (uint32_t e = 0U; e < count; e++) {
            const enum pvr_volcanic_draw_geom_wait elem_wait =
               pvr_volcanic_vs_desc_elem_check(cmd, sub, set, binding, e);
            if (elem_wait == PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE)
               return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
            if (elem_wait == PVR_VOLCANIC_DRAW_GEOM_WAIT_DEFER_TO_QUEUE)
               defer = true;
         }
      }
   }
   /* Flag without recorded bindings: fail closed. */
   if (!any_mask)
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   return defer ? PVR_VOLCANIC_DRAW_GEOM_WAIT_DEFER_TO_QUEUE
                : PVR_VOLCANIC_DRAW_GEOM_WAIT_NONE;
}

static enum pvr_volcanic_draw_geom_wait
pvr_volcanic_draw_geom_wait_kind(
   const struct pvr_volcanic_cmd_buffer *cmd,
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_volcanic_pipeline *pipe,
   bool hw_indirect)
{
   if (hw_indirect || pvr_volcanic_pipeline_pre_rast_has_mem_access(pipe))
      return PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE;
   return pvr_volcanic_vs_non_ubo_check_pending_frag(cmd, sub, pipe);
}

static void
pvr_volcanic_sub_cmd_check_draw_geom_hazard(
   const struct pvr_volcanic_cmd_buffer *cmd,
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_volcanic_pipeline *pipe,
   bool app_hw_indirect)
{
   if (!sub || !sub->check_geom_hazard ||
       (sub->geom_wait_frag && !sub->geom_wait_frag_defer_to_queue))
      return;
   const enum pvr_volcanic_draw_geom_wait wait_kind =
      pvr_volcanic_draw_geom_wait_kind(cmd, sub, pipe, app_hw_indirect);
   if (wait_kind == PVR_VOLCANIC_DRAW_GEOM_WAIT_FORCE) {
      pvr_volcanic_sub_cmd_force_geom_wait_frag(sub);
   } else if (wait_kind == PVR_VOLCANIC_DRAW_GEOM_WAIT_DEFER_TO_QUEUE) {
      sub->geom_wait_frag = true;
      sub->geom_wait_frag_defer_to_queue = true;
   }
}

static bool
images_alias(const struct pvr_image *a, const struct pvr_image *b)
{
   if (a == b)
      return true;
   if (!a || !b || !a->vma || !b->vma || !a->vma->bo || !b->vma->bo ||
       a->vma->bo != b->vma->bo)
      return false;
   const uint64_t a0 = a->vma->bo_offset;
   const uint64_t b0 = b->vma->bo_offset;
   if (!a->total_size || !b->total_size)
      return false;
   if (a->total_size > UINT64_MAX - a0 || b->total_size > UINT64_MAX - b0)
      return true;
   const uint64_t a1 = a0 + a->total_size;
   const uint64_t b1 = b0 + b->total_size;
   return a0 < b1 && b0 < a1;
}

static bool
view_overlaps_image_barrier(const struct pvr_image_view *view,
                            const struct pvr_image *img,
                            const VkImageSubresourceRange *range)
{
   if (!view || !img)
      return false;
   const struct pvr_image *att = pvr_image_view_get_image(view);
   if (!att)
      return false;
   if (att->fbcdc.shadow_of)
      att = att->fbcdc.shadow_of;
   if (att != img)
      return images_alias(att, img);
   if (!(range->aspectMask & view->vk.aspects))
      return false;
   const uint64_t v_mip0 = view->vk.base_mip_level;
   const uint64_t v_mip1 = v_mip0 + view->vk.level_count;
   const uint64_t r_mip0 = range->baseMipLevel;
   const uint64_t r_mip1 = range->levelCount == VK_REMAINING_MIP_LEVELS
                              ? UINT64_MAX
                              : (r_mip0 + range->levelCount);
   if (v_mip0 >= r_mip1 || r_mip0 >= v_mip1)
      return false;
   const uint64_t v_lay0 = view->vk.base_array_layer;
   const uint64_t v_lay1 = v_lay0 + view->vk.layer_count;
   const uint64_t r_lay0 = range->baseArrayLayer;
   const uint64_t r_lay1 = range->layerCount == VK_REMAINING_ARRAY_LAYERS
                              ? UINT64_MAX
                              : (r_lay0 + range->layerCount);
   return v_lay0 < r_lay1 && r_lay0 < v_lay1;
}

static bool
ds_layout_is_read_only(VkImageLayout layout, VkImageAspectFlags aspects)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
      return !(aspects & VK_IMAGE_ASPECT_STENCIL_BIT);
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
      return !(aspects & VK_IMAGE_ASPECT_DEPTH_BIT);
   default:
      return false;
   }
}

static bool
ds_layout_is_compatible(VkImageLayout layout, VkImageAspectFlags aspects)
{
   if (ds_layout_is_read_only(layout, aspects))
      return true;
   switch (layout) {
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_GENERAL:
      return true;
   default:
      return false;
   }
}

static bool
ds_barrier_aspects_written(const struct pvr_volcanic_cmd_buffer *cmd,
                           VkImageAspectFlags aspects)
{
   const bool check_depth = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0U;
   const bool check_stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0U;

   for (const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd; sub;
        sub = sub->next_view) {
      if (sub->indirect_draws.size != 0U)
         return true;
      if (check_depth && (sub->depth_clear || sub->any_draw_writes_depth))
         return true;
      if (check_stencil && (sub->stencil_clear || sub->any_draw_writes_stencil))
         return true;
   }
   return false;
}

#define PVR_VOLCANIC_ATT_SRC_STAGES \
   (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)

#define PVR_VOLCANIC_GFX_SHADER_SRC_STAGES \
   (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)

#define PVR_VOLCANIC_ATT_WRITE_ACCESS \
   (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | \
    VK_ACCESS_2_MEMORY_WRITE_BIT)

#define PVR_VOLCANIC_SHADER_WRITE_ACCESS \
   (VK_ACCESS_2_SHADER_WRITE_BIT | \
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | \
    VK_ACCESS_2_MEMORY_WRITE_BIT | \
    VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | \
    VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT)

#define PVR_VOLCANIC_NON_ATT_READ_ACCESS \
   (VK_ACCESS_2_SHADER_READ_BIT | \
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | \
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | \
    VK_ACCESS_2_TRANSFER_READ_BIT | \
    VK_ACCESS_2_UNIFORM_READ_BIT | \
    VK_ACCESS_2_INDEX_READ_BIT | \
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | \
    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | \
    VK_ACCESS_2_MEMORY_READ_BIT)

#define PVR_VOLCANIC_STORAGE_OR_MEMORY_WRITE_ACCESS \
   (VK_ACCESS_2_SHADER_WRITE_BIT | \
    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | \
    VK_ACCESS_2_MEMORY_WRITE_BIT)

static bool
stage_access_needs_render_split(VkPipelineStageFlags2 src_stages,
                                VkAccessFlags2 src_access,
                                VkPipelineStageFlags2 dst_stages,
                                VkAccessFlags2 dst_access,
                                bool is_memory_barrier)
{
   if (src_stages == VK_PIPELINE_STAGE_2_NONE ||
       src_stages == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT ||
       dst_stages == VK_PIPELINE_STAGE_2_NONE ||
       dst_stages == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT ||
       src_access == VK_ACCESS_2_NONE ||
       dst_access == VK_ACCESS_2_NONE)
      return false;

   const VkPipelineStageFlags2 src_exp = vk_expand_src_stage_flags2(src_stages);
   const VkAccessFlags2 non_att_dst =
      dst_access & (PVR_VOLCANIC_NON_ATT_READ_ACCESS |
                    PVR_VOLCANIC_STORAGE_OR_MEMORY_WRITE_ACCESS);
   if (!non_att_dst)
      return false;

   if (is_memory_barrier &&
       (src_exp & PVR_VOLCANIC_ATT_SRC_STAGES) &&
       (src_access & PVR_VOLCANIC_ATT_WRITE_ACCESS))
      return true;

   if (!(src_exp & PVR_VOLCANIC_GFX_SHADER_SRC_STAGES) ||
       !(src_access & PVR_VOLCANIC_SHADER_WRITE_ACCESS))
      return false;

   /* TA completes pre-rasterization shader work before 3D begins. */
   if (!(src_exp & (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)) &&
       pvr_volcanic_stages_are_frag_only(dst_stages))
      return false;

   const VkPipelineStageFlags2 dst_exp = vk_expand_dst_stage_flags2(dst_stages);
   const VkPipelineStageFlags2 external_only =
      VK_PIPELINE_STAGE_2_HOST_BIT |
      VK_PIPELINE_STAGE_2_TRANSFER_BIT |
      VK_PIPELINE_STAGE_2_COPY_BIT |
      VK_PIPELINE_STAGE_2_BLIT_BIT |
      VK_PIPELINE_STAGE_2_RESOLVE_BIT |
      VK_PIPELINE_STAGE_2_CLEAR_BIT;
   return (dst_exp & ~external_only) != 0ULL;
}

static bool
dynamic_barrier_needs_split(const struct pvr_volcanic_cmd_buffer *cmd,
                            const VkDependencyInfo *info)
{
   if (!info)
      return false;

   for (uint32_t i = 0U; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (stage_access_needs_render_split(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          true))
         return true;
   }

   for (uint32_t i = 0U; i < info->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (stage_access_needs_render_split(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          false))
         return true;
   }

   for (uint32_t i = 0U; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(pvr_image, img, b->image);
      bool hits_color = false;
      bool hits_ds = false;
      bool ds_exact = false;
      if (img) {
         for (uint32_t c = 0U; c < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; c++) {
            if (view_overlaps_image_barrier(cmd->color_views[c], img,
                                            &b->subresourceRange)) {
               hits_color = true;
               break;
            }
         }
         if (view_overlaps_image_barrier(cmd->ds_view, img,
                                         &b->subresourceRange)) {
            hits_ds = true;
            ds_exact = pvr_image_view_get_image(cmd->ds_view) == img;
         }
      }
      if (hits_color || hits_ds) {
         const VkImageAspectFlags ds_aspects =
            hits_ds ? (b->subresourceRange.aspectMask & cmd->ds_view->vk.aspects)
                    : 0U;
         const bool ds_only_unwritten =
            !hits_color && hits_ds && ds_exact &&
            !ds_barrier_aspects_written(cmd, ds_aspects) &&
            !(b->srcAccessMask & PVR_VOLCANIC_SHADER_WRITE_ACCESS) &&
            !(b->dstAccessMask & PVR_VOLCANIC_STORAGE_OR_MEMORY_WRITE_ACCESS);
         if (b->oldLayout != b->newLayout) {
            if (ds_only_unwritten &&
                ds_layout_is_compatible(b->oldLayout, ds_aspects) &&
                ds_layout_is_read_only(b->newLayout, ds_aspects))
               continue;
            return true;
         }
         if (b->srcStageMask != VK_PIPELINE_STAGE_2_NONE &&
             b->srcStageMask != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT &&
             b->dstStageMask != VK_PIPELINE_STAGE_2_NONE &&
             b->dstStageMask != VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT &&
             (b->srcAccessMask & (PVR_VOLCANIC_ATT_WRITE_ACCESS |
                                  PVR_VOLCANIC_SHADER_WRITE_ACCESS)) &&
             (b->dstAccessMask & (PVR_VOLCANIC_NON_ATT_READ_ACCESS |
                                  PVR_VOLCANIC_STORAGE_OR_MEMORY_WRITE_ACCESS))) {
            if (ds_only_unwritten)
               continue;
            return true;
         }
         continue;
      }
      if (stage_access_needs_render_split(b->srcStageMask, b->srcAccessMask,
                                          b->dstStageMask, b->dstAccessMask,
                                          false))
         return true;
   }

   return false;
}

/* On CSF5, the in-stream CDM fence does not guarantee TPU/storage texel
 * coherency after a CDM copy into a sampled or storage image. End the copy
 * kick at a COPY -> COMPUTE_SHADER dependency. Include global barriers and
 * aggregate stage masks: the consuming descriptors need not be known at
 * record time.
 */
static bool storage_copy_needs_split(const struct pvr_device *device,
                                     const struct pvr_volcanic_sub_cmd *sub,
                                     const VkDependencyInfo *info)
{
   if (!sub->copied_to_shader_image || !info ||
       PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                             cdm_control_stream_format, 5U) != 5U)
      return false;

   const VkPipelineStageFlags2 src = vk_collect_dependency_info_src_stages(info);
   const VkPipelineStageFlags2 dst = vk_collect_dependency_info_dst_stages(info);
   return (vk_expand_src_stage_flags2(src) & VK_PIPELINE_STAGE_2_COPY_BIT) &&
          (vk_expand_dst_stage_flags2(dst) & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
}

static bool compute_write_needs_split(VkPipelineStageFlags2 src_stages,
                                      VkAccessFlags2 src_access,
                                      VkPipelineStageFlags2 dst_stages,
                                      VkAccessFlags2 dst_access,
                                      VkPipelineStageFlags2 consumers)
{
   if (!(src_access & (VK_ACCESS_2_SHADER_WRITE_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                       VK_ACCESS_2_MEMORY_WRITE_BIT)) ||
       !(vk_expand_src_stage_flags2(src_stages) & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT))
      return false;

   const VkPipelineStageFlags2 reads = vk_expand_dst_stage_flags2(dst_stages) & consumers;
   if ((reads & VK_PIPELINE_STAGE_2_COPY_BIT) &&
       (dst_access & (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT)))
      return true;

   return (reads & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) &&
          (dst_access & (VK_ACCESS_2_SHADER_READ_BIT |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                         VK_ACCESS_2_MEMORY_READ_BIT));
}

/* On CSF5 the in-stream fence can leave buffer copies reading stale data
 * or later dispatches loading or sampling stale texels. Keep buffer-only
 * shader dependencies in-stream. A global barrier can cover either case;
 * match both scopes on the same barrier, not across the dependency info.
 */
static bool compute_release_needs_split(const struct pvr_device *device,
                                        const struct pvr_volcanic_sub_cmd *sub,
                                        const VkDependencyInfo *info)
{
   if (!sub->has_compute_dispatch || !info ||
       PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                             cdm_control_stream_format, 5U) != 5U)
      return false;

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      if (compute_write_needs_split(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    VK_PIPELINE_STAGE_2_COPY_BIT))
         return true;
   }
   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(pvr_image, image, b->image);
      const VkPipelineStageFlags2 consumers =
         VK_PIPELINE_STAGE_2_COPY_BIT |
         (pvr_volcanic_sub_cmd_may_write_image(sub, image)
             ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
             : 0ULL);
      if (compute_write_needs_split(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    consumers))
         return true;
   }
   for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      const VkPipelineStageFlags2 consumers =
         VK_PIPELINE_STAGE_2_COPY_BIT |
         (sub->has_storage_image_write
             ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
             : 0ULL);
      if (compute_write_needs_split(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask,
                                    consumers))
         return true;
   }
   return false;
}

/* Whether the pipeline can read or write memory through the texture unit,
 * going by the types of all descriptors in the sets it uses.
 */
static bool compute_uses_texels(const struct pvr_volcanic_pipeline *pipeline,
                                const struct pvr_descriptor_set *const *sets)
{
   if (!pipeline)
      return false;

   u_foreach_bit(s, pipeline->compute.desc_set_used_mask) {
      if (!sets[s])
         continue;
      const struct pvr_descriptor_set_layout *layout = sets[s]->layout;
      for (unsigned b = 0; b < layout->binding_count; b++) {
         switch (layout->bindings[b].type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
            break;
         default:
            return true;
         }
      }
   }
   return false;
}

/* A barrier such as ALL_COMMANDS -> ALL_COMMANDS needs a new job for a copy,
 * but a dispatch that only uses buffers can follow in the same job, behind the
 * in-stream fence. Which one follows isn't known yet, so leave the job open
 * and let the next command decide: anything but such a dispatch ends the job.
 *
 * The in-stream fence doesn't make cached texels coherent. Only defer if the
 * job hasn't cached any, and contains no copies, which could have written to
 * memory that is read as texels next. The debug fence modes don't all flush
 * the shader writes, so they never defer.
 */
static bool defer_copy_release(const struct pvr_device *device,
                               struct pvr_volcanic_sub_cmd *sub)
{
   if (sub->uses_texels || sub->has_transfer_dispatch ||
       device->volcanic.cdm_fence_mode != PVR_VOLCANIC_CDM_FENCE_LEGACY ||
       !device->nop_program.pds.pvr_bo ||
       !device->pds_compute_fence_program.pvr_bo)
      return false;

   sub->copy_release_pending = true;
   return true;
}

/* PVR_VOLCANIC_GEOM_DEP_* of all barriers. */
static uint8_t dependency_info_geom_dep(const VkDependencyInfo *info)
{
   if (!info || (!info->memoryBarrierCount && !info->bufferMemoryBarrierCount &&
                 !info->imageMemoryBarrierCount))
      return PVR_VOLCANIC_GEOM_DEP_WAIT;

   uint8_t deps = 0U;
   for (uint32_t i = 0U; i < info->memoryBarrierCount; i++) {
      deps |= pvr_volcanic_geom_dependency(info->pMemoryBarriers[i].srcStageMask,
                                           info->pMemoryBarriers[i].dstStageMask,
                                           info->pMemoryBarriers[i].dstAccessMask);
   }
   for (uint32_t i = 0U; i < info->bufferMemoryBarrierCount; i++) {
      deps |= pvr_volcanic_geom_dependency(
         info->pBufferMemoryBarriers[i].srcStageMask,
         info->pBufferMemoryBarriers[i].dstStageMask,
         info->pBufferMemoryBarriers[i].dstAccessMask);
   }
   for (uint32_t i = 0U; i < info->imageMemoryBarrierCount; i++) {
      deps |= pvr_volcanic_geom_dependency(
         info->pImageMemoryBarriers[i].srcStageMask,
         info->pImageMemoryBarriers[i].dstStageMask,
         info->pImageMemoryBarriers[i].dstAccessMask);
   }
   return deps;
}

static uint8_t dependency_info_lanes(const VkDependencyInfo *info)
{
   if (!info || (!info->memoryBarrierCount && !info->bufferMemoryBarrierCount &&
                 !info->imageMemoryBarrierCount))
      return PVR_VOLCANIC_LANE_ALL;

   uint8_t lanes = 0U;
   for (uint32_t i = 0U; i < info->memoryBarrierCount; i++) {
      lanes |= pvr_volcanic_dependency_lanes(info->pMemoryBarriers[i].srcStageMask,
                                             info->pMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0U; i < info->bufferMemoryBarrierCount; i++) {
      lanes |= pvr_volcanic_dependency_lanes(
         info->pBufferMemoryBarriers[i].srcStageMask,
         info->pBufferMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0U; i < info->imageMemoryBarrierCount; i++) {
      lanes |= pvr_volcanic_dependency_lanes(
         info->pImageMemoryBarriers[i].srcStageMask,
         info->pImageMemoryBarriers[i].dstStageMask);
   }
   return lanes;
}

static bool
deferred_render_scope_ok(VkPipelineStageFlags2 src_stages,
                         VkAccessFlags2 src_access,
                         VkPipelineStageFlags2 dst_stages,
                         VkAccessFlags2 dst_access)
{
   return pvr_volcanic_deferred_render_scope_ok(src_stages, src_access,
                                                dst_stages, dst_access);
}

/* Whether a barrier between a deferred CmdEndRendering() and a
 * CmdBeginRendering() continuing the same job is honored inside the render:
 * it only orders fragment stage accesses of the render's own attachments,
 * without layout or ownership changes. Anything else closes the job first.
 */
static bool
deferred_render_absorbs_barrier(struct pvr_volcanic_cmd_buffer *cmd,
                                const VkDependencyInfo *info)
{
   struct pvr_volcanic_dyn_render_defer *defer = &cmd->dyn_defer;
   struct pvr_volcanic_dyn_render_desc next_desc = defer->desc;

   if (!info || info->pNext || info->bufferMemoryBarrierCount ||
       (info->dependencyFlags &
        ~(VK_DEPENDENCY_BY_REGION_BIT | VK_DEPENDENCY_VIEW_LOCAL_BIT)) ||
       (!info->memoryBarrierCount && !info->imageMemoryBarrierCount))
      return false;

   for (uint32_t i = 0U; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      if (b->pNext ||
          !deferred_render_scope_ok(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask))
         return false;
   }

   for (uint32_t i = 0U; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      VK_FROM_HANDLE(pvr_image, img, b->image);
      if (b->pNext || !img ||
          !deferred_render_scope_ok(b->srcStageMask, b->srcAccessMask,
                                    b->dstStageMask, b->dstAccessMask) ||
          b->oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
          b->oldLayout == VK_IMAGE_LAYOUT_PREINITIALIZED ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
         return false;

      const bool layout_change = b->oldLayout != b->newLayout;
      bool matched = false;
      if (defer->ds_view &&
          pvr_image_view_get_image(defer->ds_view) == img &&
          view_overlaps_image_barrier(defer->ds_view, img,
                                      &b->subresourceRange)) {
         matched = true;
         if (layout_change) {
            if (!pvr_volcanic_ds_att_layout_is_compatible(b->oldLayout) ||
                !pvr_volcanic_ds_att_layout_is_compatible(b->newLayout))
               return false;
            const VkImageAspectFlags mask = b->subresourceRange.aspectMask;
            if ((mask & VK_IMAGE_ASPECT_DEPTH_BIT) && next_desc.depth.image) {
               if (next_desc.depth.layout != b->oldLayout)
                  return false;
               next_desc.depth.layout = b->newLayout;
            }
            if ((mask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
                next_desc.stencil.image) {
               if (next_desc.stencil.layout != b->oldLayout)
                  return false;
               next_desc.stencil.layout = b->newLayout;
            }
         }
      }
      for (uint32_t c = 0U; c < ARRAY_SIZE(defer->color_views); c++) {
         const struct pvr_image_view *view = defer->color_views[c];
         if (!view || pvr_image_view_get_image(view) != img ||
             !view_overlaps_image_barrier(view, img, &b->subresourceRange))
            continue;
         matched = true;
         if (layout_change) {
            if (!pvr_volcanic_color_layout_is_compatible(b->oldLayout) ||
                !pvr_volcanic_color_layout_is_compatible(b->newLayout) ||
                next_desc.color[c].layout != b->oldLayout)
               return false;
            next_desc.color[c].layout = b->newLayout;
         }
      }
      if (!matched)
         return false;
   }

   defer->desc = next_desc;
   return true;
}

void PVR_PER_ARCH(CmdPipelineBarrier2)(
   VkCommandBuffer commandBuffer,
   const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   const struct pvr_device *device = cmd_buffer->device;
   const enum pvr_volcanic_cdm_fence_mode mode = device->volcanic.cdm_fence_mode;

   /* An absorbed barrier is recorded like one inside the render. */
   if (unlikely(cmd_buffer->dyn_defer.pending) &&
       !deferred_render_absorbs_barrier(cmd_buffer, pDependencyInfo))
      pvr_volcanic_flush_deferred_render(cmd_buffer);

   /* This may end the current sub-command. */
   pvr_volcanic_fbcdc_storage_barrier(cmd_buffer, pDependencyInfo);
   struct pvr_volcanic_sub_cmd *sub_cmd = cmd_buffer->current_sub_cmd;

   /* An open compute job only gets the dependency if it gets more dispatches.
    * More draws can follow in an open render either way.
    */
   const uint8_t wait_lanes = dependency_info_lanes(pDependencyInfo);
   if (unlikely(device->volcanic.draw_attr) && wait_lanes != 0U) {
      uint64_t da_src_st = 0ULL, da_dst_st = 0ULL;
      uint64_t da_src_ac = 0ULL, da_dst_ac = 0ULL;
      if (pDependencyInfo) {
         for (uint32_t i = 0U; i < pDependencyInfo->memoryBarrierCount; i++) {
            const VkMemoryBarrier2 *b = &pDependencyInfo->pMemoryBarriers[i];
            da_src_st |= b->srcStageMask;
            da_dst_st |= b->dstStageMask;
            da_src_ac |= b->srcAccessMask;
            da_dst_ac |= b->dstAccessMask;
         }
         for (uint32_t i = 0U; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
            const VkBufferMemoryBarrier2 *b = &pDependencyInfo->pBufferMemoryBarriers[i];
            da_src_st |= b->srcStageMask;
            da_dst_st |= b->dstStageMask;
            da_src_ac |= b->srcAccessMask;
            da_dst_ac |= b->dstAccessMask;
         }
         for (uint32_t i = 0U; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
            const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
            da_src_st |= b->srcStageMask;
            da_dst_st |= b->dstStageMask;
            da_src_ac |= b->srcAccessMask;
            da_dst_ac |= b->dstAccessMask;
         }
      }
      cmd_buffer->da_wait_reasons_pending |= PVR_DA_BLK_PIPE_BARRIER;
      cmd_buffer->da_wait_src_stage_pending |= da_src_st;
      cmd_buffer->da_wait_dst_stage_pending |= da_dst_st;
      cmd_buffer->da_wait_src_access_pending |= da_src_ac;
      cmd_buffer->da_wait_dst_access_pending |= da_dst_ac;
      if (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
         sub_cmd->da_wait_reasons |= PVR_DA_BLK_PIPE_BARRIER;
         sub_cmd->da_wait_src_stage |= da_src_st;
         sub_cmd->da_wait_dst_stage |= da_dst_st;
         sub_cmd->da_wait_src_access |= da_src_ac;
         sub_cmd->da_wait_dst_access |= da_dst_ac;
      }
   }

   if (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE && pDependencyInfo) {
      /* Remember the dependency until the next copy into an image, even
       * if another dispatch consumes the in-stream fence first.
       */
      if (sub_cmd->dispatch_count && !sub_cmd->copy_to_copy_barrier &&
          PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                                cdm_control_stream_format, 5U) == 5U) {
         const VkPipelineStageFlags2 src =
            vk_collect_dependency_info_src_stages(pDependencyInfo);
         const VkPipelineStageFlags2 dst =
            vk_collect_dependency_info_dst_stages(pDependencyInfo);
         sub_cmd->copy_to_copy_barrier =
            (vk_expand_src_stage_flags2(src) & VK_PIPELINE_STAGE_2_COPY_BIT) &&
            (vk_expand_dst_stage_flags2(dst) & VK_PIPELINE_STAGE_2_COPY_BIT);
      }

      /* Storage descriptors can change after recording. Track explicit CDM
       * releases by the barrier resource rather than snapshotting descriptors.
       */
      const VkAccessFlags2 writes = VK_ACCESS_2_SHADER_WRITE_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_MEMORY_WRITE_BIT;
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *b = &pDependencyInfo->pImageMemoryBarriers[i];
         if (b->srcAccessMask & writes) {
            VK_FROM_HANDLE(pvr_image, image, b->image);
            pvr_volcanic_mark_bo_write(sub_cmd, image->vma);
         }
      }
      for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
         const VkBufferMemoryBarrier2 *b = &pDependencyInfo->pBufferMemoryBarriers[i];
         if (b->srcAccessMask & writes) {
            VK_FROM_HANDLE(pvr_buffer, buffer, b->buffer);
            pvr_volcanic_mark_bo_write(sub_cmd, buffer->vma);
         }
      }
   }

   /* An open compute or transfer sub-command can take more work that depends on
    * this barrier, without starting a new one. So can the compute job for the
    * geometry and tessellation shaders of an open render.
    */
   bool can_narrow_cb =
      (!sub_cmd || sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) &&
      can_check_geom_hazard(cmd_buffer);
   for (struct pvr_volcanic_sub_cmd *sub = sub_cmd; sub; sub = sub->next_view)
      can_narrow_cb &= !sub->gs_pre_compute_sub_cmd;
   const bool geom_check_pending =
      cmd_buffer->geom_hazard_check_pending ||
      (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
       sub_cmd->check_geom_hazard);
   const uint8_t geom_dep = dependency_info_geom_dep(pDependencyInfo);
   const bool narrow_geom_hazard = geom_dep & PVR_VOLCANIC_GEOM_DEP_CHECK;
   const bool geom_needs_frag =
      (geom_dep & PVR_VOLCANIC_GEOM_DEP_WAIT) ||
      (narrow_geom_hazard && !can_narrow_cb) ||
      ((geom_dep & PVR_VOLCANIC_GEOM_DEP_CHAIN) && geom_check_pending);
   const bool gfx_geom_safe = !geom_needs_frag;
   const bool cur_sub_gfx_geom_safe =
      gfx_geom_safe &&
      (!narrow_geom_hazard || (sub_cmd && sub_cmd->draw_count == 0U));
   pvr_volcanic_add_wait_lanes(&cmd_buffer->wait_lanes_pending,
                               &cmd_buffer->wait_gfx_geom_safe_pending,
                               wait_lanes,
                               gfx_geom_safe);
   if (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      pvr_volcanic_add_wait_lanes(&sub_cmd->wait_lanes,
                                  &sub_cmd->wait_gfx_geom_safe,
                                  wait_lanes,
                                  cur_sub_gfx_geom_safe);
   }
   if (narrow_geom_hazard && !geom_needs_frag) {
      if (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
          sub_cmd->draw_count == 0U)
         sub_cmd->check_geom_hazard = true;
      else
         cmd_buffer->geom_hazard_check_pending = true;
   }
   if (geom_needs_frag) {
      if (sub_cmd && sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
         for (struct pvr_volcanic_sub_cmd *sub = sub_cmd; sub; sub = sub->next_view) {
            if (sub->gs_pre_compute_sub_cmd)
               pvr_volcanic_sub_cmd_force_geom_wait_frag(sub->gs_pre_compute_sub_cmd);
         }
         if (sub_cmd->draw_count == 0U)
            pvr_volcanic_sub_cmd_force_geom_wait_frag(sub_cmd);
         else
            cmd_buffer->geom_wait_frag_pending = true;
      } else {
         cmd_buffer->geom_wait_frag_pending = true;
      }
   }

   if (sub_cmd) {
      const bool had_gfx_work =
         sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS &&
         graphics_has_draws_or_clears(sub_cmd);
      if (!sub_cmd->has_api_barrier)
         sub_cmd->barrier_dispatch_count = sub_cmd->dispatch_count;
      for (struct pvr_volcanic_sub_cmd *sub = sub_cmd; sub; sub = sub->next_view) {
         sub->uses_barrier = true;
         sub->has_api_barrier = true;
      }
      if (cmd_buffer->in_dynamic_rendering && had_gfx_work) {
         /* A load-op clear is a write even before the first draw. Only split
          * when the barrier can observe an active attachment or shader write.
          */
         if (dynamic_barrier_needs_split(cmd_buffer, pDependencyInfo))
            pvr_volcanic_split_render(cmd_buffer);
      } else if (device->volcanic.split_barrier_subcmd ||
                 (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
                  (device->volcanic.split_compute_barrier_subcmd ||
                   storage_copy_needs_split(device, sub_cmd, pDependencyInfo) ||
                   (compute_release_needs_split(device, sub_cmd, pDependencyInfo) &&
                    !defer_copy_release(device, sub_cmd))))) {
         if (unlikely(device->volcanic.draw_attr) &&
          sub_cmd->da_kick_reason == PVR_DA_KR_NONE)
         sub_cmd->da_kick_reason = PVR_DA_KR_BARRIER_SPLIT;
      pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);
      } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
                 (mode >= PVR_VOLCANIC_CDM_FENCE_TIER2A ||
                  (mode == PVR_VOLCANIC_CDM_FENCE_LEGACY &&
                   pvr_volcanic_can_fuse_dispatch_fence(device)))) {
         /* The next shared load can consume this dependency. Otherwise
          * materialize the standalone fence before the next dispatch or end.
          */
         sub_cmd->barrier_pending = sub_cmd->dispatch_count > 0U &&
                                    !sub_cmd->last_was_fence;
      } else if (sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE) {
         pvr_volcanic_emit_cdm_fence_with_dependency(
            cmd_buffer, sub_cmd, mode == PVR_VOLCANIC_CDM_FENCE_TIER1);
      } else if (had_gfx_work) {
         for (struct pvr_volcanic_sub_cmd *sub = sub_cmd; sub; sub = sub->next_view)
            sub->has_mid_rp_barrier = true;
      }
   }
}

void PVR_PER_ARCH(CmdSetEvent2)(VkCommandBuffer commandBuffer,
                                VkEvent _event,
                                const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);

   (void)pDependencyInfo;
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!event)
      return;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->event_type = PVR_EVENT_TYPE_SET;
   sub_cmd->event = event;
   cmd_buffer->current_sub_cmd = NULL;
}

void PVR_PER_ARCH(CmdResetEvent2)(VkCommandBuffer commandBuffer,
                                  VkEvent _event,
                                  VkPipelineStageFlags2 stageMask)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_event, event, _event);

   (void)stageMask;
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!event)
      return;

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->event_type = PVR_EVENT_TYPE_RESET;
   sub_cmd->event = event;
   cmd_buffer->current_sub_cmd = NULL;
}

void PVR_PER_ARCH(CmdWaitEvents2)(VkCommandBuffer commandBuffer,
                                  uint32_t eventCount,
                                  const VkEvent *pEvents,
                                  const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (eventCount == 0U || !pEvents)
      return;

   for (uint32_t i = 0U; pDependencyInfos && i < eventCount; i++)
      pvr_volcanic_fbcdc_storage_barrier(cmd_buffer, &pDependencyInfos[i]);

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_EVENT);
   if (!sub_cmd)
      return;

   sub_cmd->wait_events = vk_alloc(&cmd_buffer->vk.pool->alloc,
                                   eventCount * sizeof(*sub_cmd->wait_events),
                                   8,
                                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!sub_cmd->wait_events) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      cmd_buffer->current_sub_cmd = NULL;
      return;
   }

   for (uint32_t i = 0U; i < eventCount; i++)
      sub_cmd->wait_events[i] = pvr_event_from_handle(pEvents[i]);

   sub_cmd->event_type = PVR_EVENT_TYPE_WAIT;
   sub_cmd->wait_event_count = eventCount;
   cmd_buffer->current_sub_cmd = NULL;
}

static void *
pvr_volcanic_alloc_upload(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                          struct pvr_volcanic_upload_chunk *chunk,
                          struct pvr_suballocator *allocator,
                          uint32_t size,
                          pvr_dev_addr_t *addr)
{
   return pvr_volcanic_alloc_upload_aligned(cmd_buffer,
                                            chunk,
                                            allocator,
                                            size,
                                            16U,
                                            addr);
}

static uint32_t *
pvr_volcanic_alloc_shared_regs(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              uint32_t count,
                              pvr_dev_addr_t *addr)
{
   return pvr_volcanic_alloc_upload(cmd_buffer,
                                    &cmd_buffer->shared_regs_upload,
                                    &cmd_buffer->device->suballoc_general,
                                    count * sizeof(uint32_t),
                                    addr);
}

static void pvr_volcanic_clear_shared_gap(uint32_t *image,
                                         uint32_t *initialized,
                                         uint32_t start,
                                         uint32_t count)
{
   /* Establish the prefix through this write, even for overlapping ranges. */
   if (*initialized < start)
      memset(image + *initialized, 0, (start - *initialized) * sizeof(*image));
   *initialized = MAX2(*initialized, start + count);
}

/* The offset of a task in the buffer is its slot times the stride which was
 * compiled into its shader. Tasks of different shaders can run at the same time,
 * so only shaders with the same stride can share a buffer. Otherwise tasks in
 * different slots get overlapping parts of it.
 */
static bool
pvr_volcanic_write_slot_bo(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                           struct util_dynarray *slot_bos,
                           uint32_t *sh_buf,
                           unsigned total_sh_dw,
                           unsigned shmem_bytes,
                           pco_range range)
{
   struct pvr_device *device = cmd_buffer->device;
   if (range.count >= 2U && shmem_bytes > 0U &&
       range.start + 2U <= total_sh_dw) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const uint32_t num_clusters =
         MAX2(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 6U), 6U);
      const uint32_t stride = pco_global_shmem_stride(shmem_bytes);
      struct pvr_bo *bo = NULL;
      util_dynarray_foreach (slot_bos, struct pvr_volcanic_slot_bo, slot_bo) {
         if (slot_bo->stride == stride) {
            bo = slot_bo->bo;
            break;
         }
      }
      if (!bo) {
         const size_t req_bytes =
            ALIGN_POT((size_t)num_clusters * 128ULL * stride, 4096ULL);
         /* Jobs in flight may have the memory. Indirect draws are expanded
          * with the locks held which submitting takes, so only recording can
          * wait for them.
          */
         VkResult sres =
            cmd_buffer->expand_queue
               ? pvr_volcanic_scratch_bo_alloc(device, req_bytes, &bo)
               : pvr_volcanic_scratch_bo_alloc_wait(device, req_bytes, &bo);
         if (sres != VK_SUCCESS) {
            cmd_buffer->status =
               vk_errorf(device,
                         sres,
                         "no memory for %zu bytes of shader scratch space",
                         req_bytes);
            return false;
         }
         struct pvr_volcanic_slot_bo *slot_bo =
            util_dynarray_grow(slot_bos, struct pvr_volcanic_slot_bo, 1);
         if (!slot_bo) {
            pvr_bo_free(device, bo);
            cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            return false;
         }
         *slot_bo = (struct pvr_volcanic_slot_bo){
            .bo = bo,
            .stride = stride,
         };
      }
      const uint64_t sva = bo->vma->dev_addr.addr;
      sh_buf[range.start + 0U] = (uint32_t)(sva & 0xffffffffULL);
      sh_buf[range.start + 1U] = (uint32_t)(sva >> 32);
   }
   return true;
}

static bool
pvr_volcanic_write_instance_bo(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                               struct pvr_volcanic_shared_scratch *shared,
                               struct pvr_volcanic_shared_scratch *scratch,
                               uint32_t *sh_buf,
                               unsigned total_sh_dw,
                               unsigned stride_bytes,
                               pco_range range)
{
   struct pvr_device *device = cmd_buffer->device;
   if (range.count >= 3U && stride_bytes > 0U &&
       range.start + 3U <= total_sh_dw) {
      /* Shaders which use the same buffer can run at the same time. Give them
       * all the stride it was allocated for, not their own size. Otherwise
       * instances of different shaders get overlapping parts of the buffer.
       */
      if (!scratch->bo || scratch->stride < stride_bytes) {
         struct util_dynarray *outgrown = &cmd_buffer->outgrown_scratch_bos;
         if (scratch->bo) {
            struct pvr_bo **entry =
               util_dynarray_grow(outgrown, struct pvr_bo *, 1U);
            if (!entry) {
               cmd_buffer->status =
                  vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               return false;
            }
            *entry = scratch->bo;
            *scratch = (struct pvr_volcanic_shared_scratch){ 0 };
         }
         VkResult sres = pvr_volcanic_shared_scratch_get(device, shared,
                                                         stride_bytes, scratch);
         if (sres != VK_SUCCESS) {
            cmd_buffer->status =
               vk_errorf(device,
                         sres,
                         "no memory for shader scratch space of %u bytes per "
                         "instance",
                         stride_bytes);
            return false;
         }
      }
      const uint64_t sva = scratch->bo->vma->dev_addr.addr;
      sh_buf[range.start + 0U] = (uint32_t)(sva & 0xffffffffULL);
      sh_buf[range.start + 1U] = (uint32_t)(sva >> 32);
      sh_buf[range.start + 2U] = scratch->stride;
   }
   return true;
}

static bool
pvr_volcanic_write_static_sampler(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  uint32_t *image,
                                  unsigned image_size_dw,
                                  pco_range range,
                                  bool input_attachment)
{
   if (!range.count)
      return true;

   const unsigned index_dw = range.start + range.count;
   if (index_dw >= image_size_dw || range.count != PVR_SAMPLER_DESCRIPTOR_SIZE) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }

   uint64_t words[2];
   pvr_csb_pack (&words[0], TEXSTATE_SAMPLER_WORD0, sampler) {
      sampler.addrmode_u = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_v = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.addrmode_w = VOLCANIC_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      sampler.minfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.magfilter = VOLCANIC_TEXSTATE_FILTER_POINT;
      sampler.dadjust = VOLCANIC_TEXSTATE_DADJUST_ZERO_UINT;
      sampler.anisoctl = VOLCANIC_TEXSTATE_ANISOCTL_DISABLED;
      sampler.maxlod = input_attachment ? 0 :
         BITFIELD_MASK(VOLCANIC_TEXSTATE_CLAMP_INTEGER_BITS +
                       VOLCANIC_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      sampler.non_normalized_coords = input_attachment;
   }
   words[1] = pvr_volcanic_pack_tex_sampler_word1(0);
   uint32_t sampler_idx = 0U;
   if (!pvr_volcanic_upload_tex_state_cached(cmd_buffer, words, sizeof(words),
                                             0U, &sampler_idx))
      return false;

   memcpy(image + range.start, words, sizeof(words));
   image[index_dw] = sampler_idx;
   return true;
}

static bool upload_texel_buffer(struct pvr_volcanic_cmd_buffer *cmd,
                                const struct pvr_image_descriptor *desc,
                                uint32_t *shared)
{
   /* A single-level STRIDE image has zero WORD2 and WORD3. */
   const uint64_t words[4] = { desc->words[0], desc->words[1] };
   uint32_t index = 0;
   if ((words[0] || words[1]) &&
       !pvr_volcanic_upload_tex_state_cached(cmd, words, sizeof(words), 0U, &index))
      return false;

   pvr_volcanic_pack_texel_buffer_shared(shared, desc, index);
   return true;
}

static bool pvr_volcanic_upload_gather_sampler(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const uint8_t *sampler_src,
   bool write_gather,
   uint32_t *gather_dst)
{
   if (!write_gather)
      return true;
   uint32_t gather_idx = 0U;
   const uint8_t *gather_src =
      sampler_src + offsetof(struct pvr_sampler_descriptor, gather_words);
   if (!pvr_volcanic_upload_tex_state_cached(cmd_buffer, gather_src, 16U,
                                             0U, &gather_idx))
      return false;
   *gather_dst = gather_idx;
   return true;
}

static bool pvr_volcanic_upload_static_desc(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_descriptor_set *set,
   const struct pvr_descriptor_set_layout_binding *binding,
   uint32_t elem,
   size_t set_bytes,
   uint32_t total_sh_dw,
   uint32_t dst_dw,
   uint32_t *sh_buf,
   bool check_words_fit,
   bool compact_sampler_sh)
{
   if (!set || !set->mapping || binding->offset == ~0U)
      return true;

   STATIC_ASSERT(PCO_SAMPLER_META_COMPARE_OP == 0);
   const uint32_t smp_meta_dw =
      compact_sampler_sh ? PCO_VOLCANIC_SAMPLER_SH_META_COUNT
                         : PCO_SAMPLER_META_COUNT;

   const size_t src_off = binding->offset + (size_t)elem * binding->stride;
   if (src_off + binding->stride > set_bytes)
      return true;

   const bool words_fit = !check_words_fit || dst_dw < total_sh_dw;
   const uint8_t *shader_src = (const uint8_t *)set->mapping + src_off;
   const uint8_t *src = shader_src;
   struct pvr_image_descriptor chain;
   if (binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
      /* Static (including push) sets upload TPU state from the shader
       * mapping. Undo the DMA mip bias there, not in shared registers.
       */
      memcpy(&chain, shader_src, sizeof(chain));
      chain.words[1] -= chain.meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET];
      chain.meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET] = 0;
      /* WORD2.hi carries the byte pitch only in the shader copy. */
      chain.meta[PCO_VOLCANIC_IMAGE_META_LAYER_SIZE] = 0;
      src = (const uint8_t *)&chain;
   } else if (binding->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
      /* WORD3.lo carries the border bank only in the shader copy. */
      memcpy(&chain, shader_src, sizeof(chain));
      chain.meta[PCO_VOLCANIC_IMAGE_META_BORDER_BANK] = 0;
      src = (const uint8_t *)&chain;
   }

   switch (binding->type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      if (words_fit && dst_dw + 8U <= total_sh_dw &&
          !upload_texel_buffer(cmd_buffer,
                               (const struct pvr_image_descriptor *)src,
                               sh_buf + dst_dw))
         return false;
      break;

   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      /* Read the mapped descriptor once. Different sets often reference the
       * same image and sampler, including the separate gather state.
       */
      struct pvr_combined_image_sampler_descriptor desc;
      memcpy(&desc, src, sizeof(desc));
      struct pvr_combined_image_sampler_descriptor tpu_desc = desc;
      if (!tpu_desc.image.words[1] && cmd_buffer->device->null_state.zero_bo)
         tpu_desc.image = cmd_buffer->device->null_state.null_image;
      STATIC_ASSERT(offsetof(struct pvr_combined_image_sampler_descriptor,
                             sampler.meta) == 48U);
      const bool gather = words_fit && dst_dw + 12U + smp_meta_dw < total_sh_dw;
      struct pvr_volcanic_combined_cache_entry *entry = NULL;
      uint32_t img_idx, gather_idx = 0U;
      if (gather && cmd_buffer->caches &&
          pvr_volcanic_combined_cache_lookup(&cmd_buffer->caches->combined_cache,
                                             cmd_buffer->cache_gen, &tpu_desc, &entry)) {
         img_idx = entry->image_idx;
         gather_idx = entry->gather_idx;
      } else {
         if (!pvr_volcanic_upload_tex_state_cached(cmd_buffer, &tpu_desc, 48U, 2U,
                                                   &img_idx) ||
             !pvr_volcanic_upload_gather_sampler(cmd_buffer,
                                                 (const uint8_t *)&tpu_desc.sampler,
                                                 gather, &gather_idx))
            return false;

         /* Publish only complete pairs, never a partial SH range. */
         if (entry) {
            entry->desc = tpu_desc;
            entry->image_idx = img_idx;
            entry->gather_idx = gather_idx;
            entry->valid_gen = cmd_buffer->cache_gen;
         }
      }

      if (words_fit && dst_dw + 12U <= total_sh_dw) {
         sh_buf[dst_dw] = img_idx;
         memcpy(sh_buf + dst_dw + 1U, &desc.image, 24U);
         sh_buf[dst_dw + 8U] = img_idx + 2U;
         memcpy(sh_buf + dst_dw + 9U, desc.sampler.words, 8U);
         if (dst_dw + 12U + smp_meta_dw <= total_sh_dw)
            memcpy(sh_buf + dst_dw + 12U, desc.sampler.meta,
                   smp_meta_dw * sizeof(uint32_t));
         if (gather)
            sh_buf[dst_dw + 12U + smp_meta_dw] = gather_idx;
      }
      break;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      uint32_t img_idx = 0U;
      const bool sampled = binding->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
      const void *tpu_src = src;
      if (binding->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
          !((const struct pvr_image_descriptor *)src)->words[1] &&
          cmd_buffer->device->null_state.zero_bo) {
         tpu_src = &cmd_buffer->device->null_state.null_image;
      }
      if (!pvr_volcanic_upload_tex_state_cached(cmd_buffer, tpu_src, 32U, 0U,
                                                &img_idx))
         return false;
      if (words_fit && dst_dw + 8U <= total_sh_dw) {
         sh_buf[dst_dw + 0U] = img_idx;
         memcpy(sh_buf + dst_dw + 1U, shader_src, sampled ? 28U : 24U);
         if (binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             set->layout->in_memory) {
            /* These sets only have it in the descriptor. */
            sh_buf[dst_dw + ROGUE_NUM_TEXSTATE_DWORDS + PCO_IMAGE_META_PCK_INFO] =
               ((const struct pvr_image_descriptor *)shader_src)
                  ->meta[PCO_IMAGE_META_PCK_INFO];
         } else if (binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    set->storage_pck_info) {
            const uint32_t slot =
               (binding->offset / (uint32_t)sizeof(struct pvr_image_descriptor)) +
               elem;
            if (slot < set->storage_pck_info_count) {
               sh_buf[dst_dw + ROGUE_NUM_TEXSTATE_DWORDS +
                      PCO_IMAGE_META_PCK_INFO] = set->storage_pck_info[slot];
            }
         }
      }
      break;
   }

   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      /* Ordinary sets already own their banked heap slots. Push sets need
       * the same immutable snapshot as an indexed access.
       */
      struct pvr_descriptor_set *push = set == cmd_buffer->push_set_gfx.set
         ? cmd_buffer->push_set_gfx.set : cmd_buffer->push_set_compute.set;
      if (set == push && !pvr_volcanic_upload_push_set(cmd_buffer, push))
         return false;
      const uint32_t smp_idx = set->tex_state_base_idx +
         (binding->tex_state_offset + elem * binding->tex_state_stride) / 16U;
      if (words_fit && dst_dw + 4U <= total_sh_dw) {
         sh_buf[dst_dw + 0U] = smp_idx;
         memcpy(sh_buf + dst_dw + 1U, src, 8U);
         if (dst_dw + 4U + smp_meta_dw <= total_sh_dw) {
            memcpy(sh_buf + dst_dw + 4U,
                   src + ROGUE_NUM_TEXSTATE_SAMPLER_WORDS * sizeof(uint64_t),
                   smp_meta_dw * sizeof(uint32_t));
         }
         if (dst_dw + 4U + smp_meta_dw < total_sh_dw)
            sh_buf[dst_dw + 4U + smp_meta_dw] =
               smp_idx + PCO_VOLCANIC_SAMPLER_BANK_COUNT;
      }
      break;
   }

   default:
      break;
   }

   return true;
}

struct pvr_doutd_burst {
   uint32_t sh_off;
   uint32_t dwords;
   pvr_dev_addr_t addr;
};

static inline bool
pvr_volcanic_append_doutd_burst(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                struct pvr_doutd_burst *bursts,
                                uint32_t max_bursts,
                                uint32_t *chunk_idx,
                                uint32_t sh_off,
                                uint32_t dwords,
                                pvr_dev_addr_t addr)
{
   if (unlikely(*chunk_idx >= max_bursts)) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }
   bursts[(*chunk_idx)++] = (struct pvr_doutd_burst){
      .sh_off = sh_off,
      .dwords = dwords,
      .addr = addr,
   };
   return true;
}

static void pvr_volcanic_pack_doutd_bursts(const struct pvr_doutd_burst *bursts,
                                           uint32_t count,
                                           uint32_t *data,
                                           uint32_t *code)
{
   for (uint32_t b = 0; b < count; b++) {
      const bool last = b + 1 == count;
      uint64_t src0;
      uint32_t src1;
      pvr_volcanic_pack_pds_doutd_dma(bursts[b].sh_off,
                                      bursts[b].dwords,
                                      bursts[b].addr,
                                      VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                      last, &src0, &src1);
      data[4 * b] = (uint32_t)src0;
      data[4 * b + 1] = src0 >> 32;
      data[4 * b + 2] = src1;
      data[4 * b + 3] = 0;
      code[b] = pvr_volcanic_pack_pds_inst_doutd(false, last, 2 * b, 4 * b + 2);
   }
}

/* Dynamic offsets are unsigned and can exceed the signed DMA offset range.
 * Rebase in 64 bits, leaving the shader offset relative to the unchanged
 * descriptor range.
 */
static struct pvr_buffer_descriptor
pvr_volcanic_dynamic_buffer(const struct pvr_descriptor_set *set,
                            uint32_t idx,
                            const uint32_t *dyn_offsets)
{
   struct pvr_buffer_descriptor desc = set->dynamic_buffers[idx];
   if (desc.size)
      desc.addr += dyn_offsets[idx];
   return desc;
}

static bool pvr_volcanic_ensure_cache_words(const VkAllocationCallbacks *alloc,
                                            uint32_t **words_io,
                                            uint32_t *cap_io,
                                            uint32_t needed_dw);

struct pvr_volcanic_cs_sh_tmpl_key {
   const struct pvr_volcanic_pipeline *pipe;
   const struct pvr_descriptor_set *sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t set_gens[PVR_MAX_DESCRIPTOR_SETS];
   const uint8_t *push_consts;
   const uint32_t *dyn_offsets;
   uint64_t gs_params_va;
   uint64_t indirect_addr;
   uint64_t wgid_spill_va;
   uint64_t scratch_addr;
   uint64_t spill_addr;
   uint32_t sh_dwords;
   uint32_t doutd_chunk_limit;
   uint32_t wgid_spill_stride;
   uint32_t scratch_stride;
   uint32_t spill_stride;
   uint32_t num_wgs[3];
   uint16_t push_consts_dw;
   uint16_t dyn_offsets_count;
   uint8_t used_mask;
   uint8_t dyn_offset_set_mask;
   bool use_gfx_sets;
};

struct pvr_volcanic_cs_wi_rec {
   uint64_t addrs[8];
   uint64_t ends[8];
   uint8_t count;
   bool has_write;
   bool overflow;
};

static inline void
pvr_volcanic_cs_wi_note(struct pvr_volcanic_cs_wi_rec *wi,
                        uint64_t start,
                        uint64_t end)
{
   wi->has_write = true;
   if (wi->overflow || !start) {
      wi->overflow = true;
      return;
   }
   if (end <= start)
      end = start + 1U;
   for (uint8_t i = 0U; i < wi->count; i++) {
      if (wi->addrs[i] == start) {
         if (end > wi->ends[i])
            wi->ends[i] = end;
         return;
      }
   }
   if (wi->count < ARRAY_SIZE(wi->addrs)) {
      const uint8_t idx = wi->count++;
      wi->addrs[idx] = start;
      wi->ends[idx] = end;
   } else {
      wi->overflow = true;
   }
}

static inline bool
pvr_volcanic_cs_scratch_key_get(const struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                bool scratch_active,
                                uint32_t scratch_size,
                                bool spill_active,
                                uint32_t spill_size,
                                struct pvr_volcanic_cs_sh_tmpl_key *key)
{
   key->scratch_addr = 0ULL;
   key->scratch_stride = 0U;
   key->spill_addr = 0ULL;
   key->spill_stride = 0U;
   bool ready = true;
   if (scratch_active) {
      if (cmd_buffer->scratch.bo && cmd_buffer->scratch.stride >= scratch_size) {
         key->scratch_addr = cmd_buffer->scratch.bo->vma->dev_addr.addr;
         key->scratch_stride = cmd_buffer->scratch.stride;
      } else {
         ready = false;
      }
   }
   if (spill_active) {
      if (cmd_buffer->spill.bo && cmd_buffer->spill.stride >= spill_size) {
         key->spill_addr = cmd_buffer->spill.bo->vma->dev_addr.addr;
         key->spill_stride = cmd_buffer->spill.stride;
      } else {
         ready = false;
      }
   }
   return ready;
}

static inline bool
pvr_volcanic_cs_sh_tmpl_matches(const struct pvr_volcanic_cs_sh_tmpl *cand,
                                const struct pvr_volcanic_cs_sh_tmpl_key *key,
                                uint32_t cache_gen)
{
   const uint8_t gfx_flag =
      key->use_gfx_sets ? PVR_VOLCANIC_CS_SH_TMPL_USE_GFX_SETS : 0U;
   if (cand->valid_gen != cache_gen ||
       cand->pipe != key->pipe ||
       cand->used_mask != key->used_mask ||
       cand->dyn_offset_set_mask != key->dyn_offset_set_mask ||
       cand->sh_dwords != key->sh_dwords ||
       cand->doutd_chunk_limit != key->doutd_chunk_limit ||
       cand->wgid_spill_va != key->wgid_spill_va ||
       cand->wgid_spill_stride != key->wgid_spill_stride ||
       cand->gs_params_va != key->gs_params_va ||
       cand->indirect_addr != key->indirect_addr ||
       cand->scratch_addr != key->scratch_addr ||
       cand->scratch_stride != key->scratch_stride ||
       cand->spill_addr != key->spill_addr ||
       cand->spill_stride != key->spill_stride ||
       cand->num_wgs[0] != key->num_wgs[0] ||
       cand->num_wgs[1] != key->num_wgs[1] ||
       cand->num_wgs[2] != key->num_wgs[2] ||
       cand->push_consts_dw != key->push_consts_dw ||
       cand->dyn_offsets_count != key->dyn_offsets_count ||
       (cand->flags & PVR_VOLCANIC_CS_SH_TMPL_USE_GFX_SETS) != gfx_flag)
      return false;

   uint32_t mask = key->used_mask;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      if (cand->sets[s] != key->sets[s] ||
          cand->set_gens[s] != key->set_gens[s])
         return false;
   }
   if (key->push_consts_dw &&
       memcmp(cand->extra, key->push_consts,
              (size_t)key->push_consts_dw * sizeof(uint32_t)) != 0)
      return false;
   if (key->dyn_offsets_count &&
       memcmp(cand->extra + key->push_consts_dw, key->dyn_offsets,
              (size_t)key->dyn_offsets_count * sizeof(uint32_t)) != 0)
      return false;
   return true;
}

static inline uint32_t
pvr_volcanic_cs_sh_tmpl_bucket(const struct pvr_volcanic_cs_sh_tmpl_key *key)
{
   uint64_t h = (uint64_t)(uintptr_t)key->pipe;
   h ^= (uint64_t)key->sh_dwords << 1;
   h ^= (uint64_t)key->used_mask << 24;
   h ^= (uint64_t)key->doutd_chunk_limit << 32;
   h ^= key->use_gfx_sets ? UINT64_C(0x1000000000000) : 0ULL;
   h *= UINT64_C(0x9e3779b97f4a7c15);

   uint32_t mask = key->used_mask;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      h ^= (uint64_t)(uintptr_t)key->sets[s] + (uint64_t)s;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
      h ^= (uint64_t)key->set_gens[s];
      h *= UINT64_C(0x94d049bb133111eb);
   }
   if (key->num_wgs[0] || key->num_wgs[1] || key->num_wgs[2]) {
      h ^= (uint64_t)key->num_wgs[0] | ((uint64_t)key->num_wgs[1] << 32);
      h *= UINT64_C(0x9e3779b97f4a7c15);
      h ^= (uint64_t)key->num_wgs[2];
      h *= UINT64_C(0xbf58476d1ce4e5b9);
   }
   if (key->indirect_addr) {
      h ^= key->indirect_addr;
      h *= UINT64_C(0x94d049bb133111eb);
   }
   if (key->gs_params_va) {
      h ^= key->gs_params_va;
      h *= UINT64_C(0x9e3779b97f4a7c15);
   }
   if (key->wgid_spill_va || key->wgid_spill_stride) {
      h ^= key->wgid_spill_va;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
      h ^= (uint64_t)key->wgid_spill_stride;
      h *= UINT64_C(0x94d049bb133111eb);
   }
   if (unlikely(key->scratch_addr || key->scratch_stride ||
                key->spill_addr || key->spill_stride)) {
      h ^= key->scratch_addr;
      h *= UINT64_C(0x9e3779b97f4a7c15);
      h ^= key->spill_addr;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
      h ^= (uint64_t)key->scratch_stride | ((uint64_t)key->spill_stride << 32);
      h *= UINT64_C(0x94d049bb133111eb);
   }
   for (uint32_t i = 0U; i < key->push_consts_dw; i++) {
      uint32_t w;
      memcpy(&w, key->push_consts + (size_t)i * sizeof(uint32_t), sizeof(w));
      h ^= (uint64_t)w;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
   }
   for (uint32_t i = 0U; i < key->dyn_offsets_count; i++) {
      h ^= (uint64_t)key->dyn_offsets[i];
      h *= UINT64_C(0x94d049bb133111eb);
   }
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   return (uint32_t)(h ^ (h >> 31)) &
          (PVR_VOLCANIC_CS_SH_TMPL_CACHE_BUCKETS - 1U);
}

static VkResult pvr_volcanic_emit_compute_shared_load(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t groupCountX,
   uint32_t groupCountY,
   uint32_t groupCountZ,
   bool use_gfx_sets,
   uint64_t gs_params_va,
   pvr_dev_addr_t indirect_addr,
   bool *emitted_shared_load)
{
   struct pvr_device *device = cmd_buffer->device;
   const enum pvr_volcanic_cdm_fence_mode mode = device->volcanic.cdm_fence_mode;
   const bool prior_global_shmem = sub_cmd->uses_global_shmem;
   *emitted_shared_load = false;
   /* Up to 32 DOUTD bursts cover SH base, preloaded UBO spans, and const pool. */
   uint32_t code_buf[PVR_VOLCANIC_MAX_DOUTD_BURSTS + 1U];
   uint32_t data_buf[PVR_VOLCANIC_MAX_DOUTD_BURSTS * 4U];

   const bool need_spill_sh =
      pipeline->compute.has_workgroup_id &&
      device->compute_local_mem_spill_bo != NULL;
   const bool need_push_consts =
      pipeline->compute.push_consts_range.count > 0U;
   const bool need_num_wgs =
      pipeline->compute.num_workgroups_range.count > 0U;
   const uint32_t global_shmem_bytes =
      pipeline->compute.global_shmem
         ? (pipeline->compute.global_shmem_size ? pipeline->compute.global_shmem_size
                                                : pipeline->compute.shared_size)
         : 0U;
   const bool need_global_shmem =
      pipeline->compute.global_shmem && global_shmem_bytes > 0U;
   const bool need_const_pool = pipeline->compute.const_pool_count > 0U;
   const bool need_ubo_spans = pipeline->compute.ubo_sh_span_count > 0U;
   const bool need_gs_params = pipeline->compute.gs_params_sh_count == 2U;

   const bool need_reg_spill =
      pipeline->compute.spill_info.count > 0U &&
      pipeline->compute.spill_size > 0U;

   if (pipeline->compute.desc_set_used_mask == 0U && !need_spill_sh &&
       !need_push_consts && !need_num_wgs && !need_global_shmem &&
       !need_const_pool && !need_ubo_spans && !need_gs_params &&
       !pipeline->compute.point_sampler.count &&
       !pipeline->compute.scratch_info.count && !need_reg_spill)
      return VK_SUCCESS;

   const struct pvr_descriptor_set *const *desc_sets =
      use_gfx_sets ? cmd_buffer->draw.gfx_desc_sets : cmd_buffer->compute_desc_sets;
   const uint32_t (*dyn_offsets)[PVR_MAX_DYNAMIC_BUFFERS] =
      use_gfx_sets ? cmd_buffer->draw.gfx_dynamic_offsets
                   : cmd_buffer->compute_dynamic_offsets;

   uint32_t bound_sets = 0U;
   u_foreach_bit(s, pipeline->compute.desc_set_used_mask) {
      if (desc_sets[s])
         bound_sets |= BITFIELD_BIT(s);
   }

   if (bound_sets == 0U && !need_spill_sh && !need_push_consts &&
       !need_num_wgs && !need_global_shmem && !need_const_pool && !need_ubo_spans &&
       !need_gs_params && !pipeline->compute.point_sampler.count &&
       !pipeline->compute.scratch_info.count && !need_reg_spill) {
      if (mode <= PVR_VOLCANIC_CDM_FENCE_TIER1) {
         pvr_volcanic_emit_cdm_fence_with_dependency(
            cmd_buffer, sub_cmd, mode == PVR_VOLCANIC_CDM_FENCE_TIER1);
      }
      return cmd_buffer->status;
   }

   uint32_t base_sh_dwords =
      pipeline->compute.usc_base_shareds ?: pipeline->compute.usc_shareds;
   if (need_spill_sh)
      base_sh_dwords = MAX2(base_sh_dwords, 8U);
   if (need_gs_params) {
      base_sh_dwords = MAX2(base_sh_dwords,
                            pipeline->compute.gs_params_sh_start +
                               pipeline->compute.gs_params_sh_count);
   }
   uint32_t sh_dwords = MAX2(pipeline->compute.usc_shareds, base_sh_dwords);
   for (uint32_t i = 0U; i < pipeline->compute.ubo_sh_span_count; i++) {
      const pco_ubo_sh_span *sp = &pipeline->compute.ubo_sh_spans[i];
      sh_dwords = MAX2(sh_dwords, (uint32_t)sp->sh_start + sp->dword_count);
   }
   if (need_const_pool) {
      sh_dwords = MAX2(sh_dwords,
                       pipeline->compute.const_pool_sh_start +
                          pipeline->compute.const_pool_count);
   }
   if (sh_dwords == 0U || sh_dwords > 512U) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return cmd_buffer->status;
   }

   const uint32_t sh_start = pipeline->compute.global_shmem_sh_start;
   uint32_t cur_global_shmem_stride = 0U;
   size_t shmem_total = 0U;
   if (need_global_shmem) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const uint32_t num_clusters =
         MAX2(PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 6U), 6U);
      cur_global_shmem_stride = pco_global_shmem_stride(global_shmem_bytes);
      const uint32_t concurrent_wgs = num_clusters * 128U;
      shmem_total = (size_t)concurrent_wgs * cur_global_shmem_stride;
   }

   const uint32_t doutd_chunk_limit =
      device->volcanic.single_doutd ? sh_dwords : 64U;
   const uint32_t pc_copy_dw =
      need_push_consts
         ? MIN2(pipeline->compute.push_consts_range.count,
                (uint32_t)(sizeof(cmd_buffer->draw.push_constants) /
                           sizeof(uint32_t)))
         : 0U;
   const bool scratch_active =
      pipeline->compute.scratch_info.count >= 3U &&
      pipeline->compute.scratch_size > 0U &&
      pipeline->compute.scratch_info.start + 3U <= sh_dwords;
   const bool spill_active =
      pipeline->compute.spill_info.count >= 3U &&
      pipeline->compute.spill_size > 0U &&
      pipeline->compute.spill_info.start + 3U <= sh_dwords;

   uint32_t dyn_offsets_flat[PVR_MAX_DESCRIPTOR_SETS * PVR_MAX_DYNAMIC_BUFFERS];
   struct pvr_volcanic_cs_sh_tmpl_key tmpl_key = { 0 };
   struct pvr_volcanic_cmd_draw_caches *caches =
      likely(cmd_buffer->cache_gen != 0U &&
             !PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))
         ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
         : NULL;
   bool cache_key_ok = caches != NULL;
   uint32_t tmpl_bucket = 0U;

   pvr_dev_addr_t sh_addr = PVR_DEV_ADDR(0);
   uint32_t *sh_img = NULL;
   uint32_t chunk_idx = 0U;
   uint32_t data_size_dw = 0U;
   uint32_t code_size_dw = 0U;
   uint32_t *code_offset = NULL;
   uint32_t data_offset = 0U;
   const uint32_t *pds_data_ptr = NULL;

   if (likely(cache_key_ok)) {
      const struct pvr_descriptor_set *push = use_gfx_sets
         ? cmd_buffer->push_set_gfx.set : cmd_buffer->push_set_compute.set;
      tmpl_key.pipe = pipeline;
      tmpl_key.used_mask = (uint8_t)bound_sets;
      tmpl_key.use_gfx_sets = use_gfx_sets;
      tmpl_key.sh_dwords = sh_dwords;
      tmpl_key.doutd_chunk_limit = doutd_chunk_limit;
      tmpl_key.gs_params_va = need_gs_params ? gs_params_va : 0ULL;
      tmpl_key.indirect_addr = need_num_wgs ? indirect_addr.addr : 0ULL;
      if (need_spill_sh) {
         tmpl_key.wgid_spill_va =
            device->compute_local_mem_spill_bo->vma->dev_addr.addr;
         tmpl_key.wgid_spill_stride = device->volcanic.wgid_spill_stride;
      }
      if (need_num_wgs) {
         tmpl_key.num_wgs[0] = groupCountX;
         tmpl_key.num_wgs[1] = groupCountY;
         tmpl_key.num_wgs[2] = groupCountZ;
      }
      if (need_push_consts &&
          pipeline->compute.push_consts_range.start + pc_copy_dw <= sh_dwords) {
         tmpl_key.push_consts_dw = (uint16_t)pc_copy_dw;
         tmpl_key.push_consts = cmd_buffer->draw.push_constants;
      }

      uint32_t dyn_count = 0U;
      u_foreach_bit(s, bound_sets) {
         const struct pvr_descriptor_set *set = desc_sets[s];
         tmpl_key.sets[s] = set;
         tmpl_key.set_gens[s] = set->update_gen;
         if (set == push && !set->dev_addr.addr)
            cache_key_ok = false;

         const pco_range dyn = pipeline->compute.dynamic_desc_set_ranges[s];
         uint32_t need_n = (dyn.count && dyn.start + dyn.count <= sh_dwords)
                              ? (dyn.count / 4U)
                              : 0U;
         if (set->layout && set->layout->dynamic_buffer_count > 0U &&
             need_ubo_spans) {
            for (uint32_t i = 0U; i < pipeline->compute.ubo_sh_span_count; i++) {
               const pco_ubo_sh_span *sp = &pipeline->compute.ubo_sh_spans[i];
               if (sp->set == s && sp->binding < set->layout->binding_count &&
                   set->layout->bindings[sp->binding].dynamic_buffer_idx != ~0U) {
                  const uint32_t idx =
                     set->layout->bindings[sp->binding].dynamic_buffer_idx;
                  need_n = MAX2(need_n, idx + 1U);
               }
            }
         }
         if (need_n > PVR_MAX_DYNAMIC_BUFFERS) {
            cache_key_ok = false;
            need_n = 0U;
         }
         if (need_n > 0U) {
            tmpl_key.dyn_offset_set_mask |= BITFIELD_BIT(s);
            memcpy(dyn_offsets_flat + dyn_count,
                   dyn_offsets[s],
                   need_n * sizeof(uint32_t));
            dyn_count += need_n;
         }
      }
      for (uint32_t i = 0U; i < pipeline->compute.ubo_sh_span_count; i++) {
         const pco_ubo_sh_span *sp = &pipeline->compute.ubo_sh_spans[i];
         if (sp->set < PVR_MAX_DESCRIPTOR_SETS && desc_sets[sp->set] &&
             !(bound_sets & BITFIELD_BIT(sp->set))) {
            cache_key_ok = false;
            break;
         }
      }
      tmpl_key.dyn_offsets_count = (uint16_t)dyn_count;
      tmpl_key.dyn_offsets = dyn_offsets_flat;

      const bool scratch_ready =
         likely(!scratch_active && !spill_active) ||
         pvr_volcanic_cs_scratch_key_get(cmd_buffer,
                                         scratch_active,
                                         pipeline->compute.scratch_size,
                                         spill_active,
                                         pipeline->compute.spill_size,
                                         &tmpl_key);
      if (cache_key_ok && scratch_ready) {
         struct pvr_volcanic_cs_sh_tmpl *hit = NULL;
         struct pvr_volcanic_cs_sh_tmpl *mru = caches->last_cs_sh_tmpl;
         if (mru && pvr_volcanic_cs_sh_tmpl_matches(mru, &tmpl_key,
                                                    cmd_buffer->cache_gen)) {
            hit = mru;
         } else {
            tmpl_bucket = pvr_volcanic_cs_sh_tmpl_bucket(&tmpl_key);
            const uint32_t base_slot =
               tmpl_bucket * PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS;
            for (uint32_t w = 0U; w < PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS; w++) {
               struct pvr_volcanic_cs_sh_tmpl *cand =
                  &caches->cs_sh_tmpl[base_slot + w];
               if (cand != mru &&
                   pvr_volcanic_cs_sh_tmpl_matches(cand, &tmpl_key,
                                                   cmd_buffer->cache_gen)) {
                  hit = cand;
                  caches->last_cs_sh_tmpl = cand;
                  break;
               }
            }
         }
         if (hit && hit->chunk_idx > 0U &&
             hit->chunk_idx <= ARRAY_SIZE(cmd_buffer->shared_load_code_offsets) &&
             cmd_buffer->shared_load_code_offsets[hit->chunk_idx - 1U] != 0U) {
            if (need_global_shmem) {
               sub_cmd->uses_global_shmem = true;
               sub_cmd->global_shmem_size =
                  MAX2(sub_cmd->global_shmem_size, shmem_total);
            }
            if (hit->flags & PVR_VOLCANIC_CS_SH_TMPL_HAS_STORAGE_IMAGE_WRITE)
               sub_cmd->has_storage_image_write = true;
            if (hit->flags & PVR_VOLCANIC_CS_SH_TMPL_WRITTEN_IMAGES_OVERFLOW)
               sub_cmd->written_images_overflow = true;
            for (uint8_t i = 0U; i < hit->written_image_count; i++) {
               pvr_volcanic_sub_cmd_note_written_image(
                  sub_cmd,
                  hit->written_image_addrs[i],
                  hit->written_image_ends[i]);
            }
            sh_addr = PVR_DEV_ADDR(hit->sh_addr);
            sh_img = hit->sh_img;
            chunk_idx = hit->chunk_idx;
            data_size_dw = chunk_idx * 4U;
            code_size_dw = chunk_idx + 1U;
            code_offset = &cmd_buffer->shared_load_code_offsets[chunk_idx - 1U];
            data_offset = hit->data_offset;
            pds_data_ptr = hit->pds_data_ptr;
            goto emit_cdm_kernel;
         }
      }
   }

   sh_img = pvr_volcanic_alloc_shared_regs(cmd_buffer, sh_dwords, &sh_addr);
   if (!sh_img)
      return cmd_buffer->status;
   uint32_t initialized = 0;

   if (need_spill_sh) {
      pvr_volcanic_clear_shared_gap(sh_img, &initialized, 4U, 4U);
      const uint64_t spill_va =
         device->compute_local_mem_spill_bo->vma->dev_addr.addr;
      sh_img[4] = (uint32_t)(spill_va & 0xffffffffULL);
      sh_img[5] = (uint32_t)(spill_va >> 32);
      sh_img[6] = device->volcanic.wgid_spill_stride;
      sh_img[7] = 0x00000000U;
   }

   if (need_gs_params) {
      const uint32_t gs_st = pipeline->compute.gs_params_sh_start;
      if (gs_st + 2U <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, gs_st, 2U);
         sh_img[gs_st + 0U] = (uint32_t)(gs_params_va & 0xffffffffULL);
         sh_img[gs_st + 1U] = (uint32_t)(gs_params_va >> 32);
      }
   }

   if (need_global_shmem) {
      /* All Volcanic global_shmem shaders index resident workgroup slots
       * within SR[9] * 128 + slot (using SR[56] on CSF5+, SR[11] on CSF4
       * single-slot, and Wave 0's cs[3] slot broadcast on CSF4 multi-slot).
       * Bind a pooled per-submission backing BO at vkQueueSubmit time so
       * independent queues and concurrent submissions never alias or block.
       */
      sub_cmd->uses_global_shmem = true;
      sub_cmd->global_shmem_size = MAX2(sub_cmd->global_shmem_size, shmem_total);

      if (sh_start + 2U <= sh_dwords)
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, sh_start, 2U);
   }

   if (need_num_wgs) {
      const pco_range nwg_range = pipeline->compute.num_workgroups_range;
      if (nwg_range.start + 3U <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, nwg_range.start, 3U);
         sh_img[nwg_range.start + 0U] = groupCountX;
         sh_img[nwg_range.start + 1U] = groupCountY;
         sh_img[nwg_range.start + 2U] = groupCountZ;
      }
   }

   if (need_push_consts) {
      const pco_range pc_range = pipeline->compute.push_consts_range;
      if (pc_range.start + pc_copy_dw <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, pc_range.start, pc_copy_dw);
         memcpy(&sh_img[pc_range.start],
                cmd_buffer->draw.push_constants,
                pc_copy_dw * sizeof(uint32_t));
      }
   }

   struct pvr_volcanic_cs_wi_rec wi = { 0 };
   bool direct_has_storage_image_write = false;
   bool direct_written_images_overflow = false;
   u_foreach_bit(s, bound_sets) {
      const struct pvr_descriptor_set *set = desc_sets[s];
      const pco_range range = pipeline->compute.desc_set_ranges[s];
      const bool range_fits = range.count > 0U && range.start <= sh_dwords &&
                              range.count <= sh_dwords - range.start;
      if ((pipeline->compute.desc_set_in_memory_mask & BITFIELD_BIT(s)) &&
          range.count >= 3U && range.start <= sh_dwords &&
          range.count <= sh_dwords - range.start) {
         struct pvr_descriptor_set *push = use_gfx_sets
            ? cmd_buffer->push_set_gfx.set : cmd_buffer->push_set_compute.set;
         if (set == push && !pvr_volcanic_upload_push_set(cmd_buffer, push))
            return cmd_buffer->status;
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, range.start, range.count);
         const uint64_t set_va = set->dev_addr.addr;
         sh_img[range.start + 0U] = (uint32_t)(set_va & 0xffffffffULL);
         sh_img[range.start + 1U] = (uint32_t)(set_va >> 32);
         sh_img[range.start + 2U] = set->tex_state_base_idx;
         if (range.count > 3U)
            sh_img[range.start + 3U] = 0U;
         /* In-memory, UAB, and mutable descriptors can change after recording.
          * Mark storage image writes fail-closed for CSF5 release splitting.
          */
         for (unsigned b = 0; b < set->layout->binding_count; ++b) {
            const VkDescriptorType dtype = set->layout->bindings[b].type;
            if (dtype == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                dtype == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
               sub_cmd->has_storage_image_write = true;
               sub_cmd->written_images_overflow = true;
               direct_has_storage_image_write = true;
               direct_written_images_overflow = true;
               break;
            }
         }
      } else if (set->mapping && range_fits) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, range.start, range.count);
         memcpy(&sh_img[range.start],
                set->mapping,
                range.count * sizeof(uint32_t));
         /* Inline uniform blocks are already in the copied bytes. Upload
          * hardware tex/sampler state to the texture state heap and expose
          * storage-image pack metadata in shared registers.
          */
         const bool dynamic_desc_set =
            set->layout->has_update_after_bind ||
            set->layout->has_mutable_descriptor;
         for (unsigned b = 0; b < set->layout->binding_count; ++b) {
            const struct pvr_descriptor_set_layout_binding *binding = &set->layout->bindings[b];
            if (binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                binding->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
               if (dynamic_desc_set || binding->offset == ~0U) {
                  sub_cmd->has_storage_image_write = true;
                  sub_cmd->written_images_overflow = true;
                  direct_has_storage_image_write = true;
                  direct_written_images_overflow = true;
               }
            }
            for (unsigned e = 0; e < binding->descriptor_count; ++e) {
               if (binding->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                   !dynamic_desc_set && binding->offset != ~0U) {
                  const size_t range_bytes =
                     (size_t)range.count * sizeof(uint32_t);
                  const size_t elem_off = (size_t)e * binding->stride;
                  if (binding->offset <= range_bytes &&
                      elem_off <= range_bytes - binding->offset &&
                      sizeof(struct pvr_image_descriptor) <=
                         range_bytes - binding->offset - elem_off) {
                     const size_t src_off = binding->offset + elem_off;
                     struct pvr_image_descriptor desc;
                     memcpy(&desc, (const uint8_t *)set->mapping + src_off,
                            sizeof(desc));
                     desc.words[1] -= desc.meta[PVR_VOLCANIC_STORAGE_MIP_OFFSET];
                     const struct VOLCANIC_TEXSTATE_IMAGE_WORD1 w1 =
                        pvr_csb_unpack(&desc.words[1], TEXSTATE_IMAGE_WORD1);
                     const uint64_t addr =
                        w1.texaddr.addr | ((uint64_t)w1.texaddr_top << 47);
                     const uint32_t slot =
                        (binding->offset /
                         (uint32_t)sizeof(struct pvr_image_descriptor)) +
                        e;
                     const uint64_t img_size =
                        (set->storage_image_sizes &&
                         slot < set->storage_image_size_count)
                           ? set->storage_image_sizes[slot]
                           : 0U;
                     if (addr && img_size && img_size <= UINT64_MAX - addr) {
                        pvr_volcanic_sub_cmd_note_written_image(sub_cmd, addr,
                                                                addr + img_size);
                        pvr_volcanic_cs_wi_note(&wi, addr, addr + img_size);
                     } else {
                        sub_cmd->has_storage_image_write = true;
                        sub_cmd->written_images_overflow = true;
                        direct_has_storage_image_write = true;
                        direct_written_images_overflow = true;
                     }
                  } else {
                     sub_cmd->has_storage_image_write = true;
                     sub_cmd->written_images_overflow = true;
                     direct_has_storage_image_write = true;
                     direct_written_images_overflow = true;
                  }
               }
               if (!pvr_volcanic_upload_static_desc(cmd_buffer,
                                                    set,
                                                    binding,
                                                    e,
                                                    range.count * sizeof(uint32_t),
                                                    sh_dwords,
                                                    range.start +
                                                       (binding->offset +
                                                        e * binding->stride) /
                                                          sizeof(uint32_t),
                                                    sh_img,
                                                    false,
                                                    false))
                  return cmd_buffer->status;
            }
         }
      } else {
         for (unsigned b = 0; b < set->layout->binding_count; ++b) {
            const VkDescriptorType dtype = set->layout->bindings[b].type;
            if (dtype == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                dtype == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
               sub_cmd->has_storage_image_write = true;
               sub_cmd->written_images_overflow = true;
               direct_has_storage_image_write = true;
               direct_written_images_overflow = true;
               break;
            }
         }
      }

      const pco_range dyn = pipeline->compute.dynamic_desc_set_ranges[s];
      if (dyn.count && dyn.start + dyn.count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, dyn.start, dyn.count);
         for (unsigned i = 0; i < dyn.count / 4; i++) {
            const struct pvr_buffer_descriptor desc =
               pvr_volcanic_dynamic_buffer(set, i, dyn_offsets[s]);
            memcpy(sh_img + dyn.start + 4 * i, &desc, sizeof(desc));
         }
      }
   }

   if (need_const_pool) {
      const uint32_t cp_start = pipeline->compute.const_pool_sh_start;
      const uint32_t cp_count = pipeline->compute.const_pool_count;
      if (cp_start + cp_count <= sh_dwords) {
         pvr_volcanic_clear_shared_gap(sh_img, &initialized, cp_start, cp_count);
         memcpy(&sh_img[cp_start],
                pipeline->compute.const_pool,
                cp_count * sizeof(uint32_t));
      }
   }
   pvr_volcanic_clear_shared_gap(sh_img, &initialized, sh_dwords, 0);
   if (!pvr_volcanic_write_instance_bo(cmd_buffer,
                                       &device->volcanic.shared_private,
                                       &cmd_buffer->scratch,
                                       sh_img, sh_dwords,
                                       pipeline->compute.scratch_size,
                                       pipeline->compute.scratch_info) ||
       !pvr_volcanic_write_instance_bo(cmd_buffer,
                                       &device->volcanic.shared_spill,
                                       &cmd_buffer->spill,
                                       sh_img, sh_dwords,
                                       pipeline->compute.spill_size,
                                       pipeline->compute.spill_info) ||
       !pvr_volcanic_write_static_sampler(cmd_buffer, sh_img, sh_dwords,
                                          pipeline->compute.point_sampler, false))
      return cmd_buffer->status;

   /* Chunk PDS DOUTD bursts to <= 64 dwords per transfer by default, plus
    * direct UBO-to-SH DMA bursts and any constant pool tail.
    */
   struct pvr_doutd_burst bursts[PVR_VOLCANIC_MAX_DOUTD_BURSTS];

   STATIC_ASSERT(ARRAY_SIZE(bursts) <=
                 ARRAY_SIZE(cmd_buffer->shared_load_code_offsets));

   if (!need_ubo_spans && !need_const_pool)
      base_sh_dwords = sh_dwords;
   /* NumWorkgroups must see the same execution-time values as CDM. Split
    * the upload around those registers instead of issuing overlapping DMAs.
    */
   const uint32_t indirect_start = (indirect_addr.addr && need_num_wgs)
                                      ? pipeline->compute.num_workgroups_range.start
                                      : base_sh_dwords;
   assert(indirect_start <= base_sh_dwords);
   for (uint32_t off = 0; off < base_sh_dwords;) {
      const uint32_t end = off < indirect_start ? indirect_start : base_sh_dwords;
      uint32_t chunk_dw = MIN2(doutd_chunk_limit, end - off);
      pvr_dev_addr_t addr = PVR_DEV_ADDR_OFFSET(sh_addr, off * sizeof(uint32_t));
      if (off == indirect_start) {
         assert(off + 3 <= base_sh_dwords);
         chunk_dw = 3;
         addr = indirect_addr;
      }
      if (!pvr_volcanic_append_doutd_burst(cmd_buffer, bursts, ARRAY_SIZE(bursts),
                                            &chunk_idx, off, chunk_dw, addr))
         return cmd_buffer->status;
      off += chunk_dw;
   }

   for (uint32_t i = 0U; i < pipeline->compute.ubo_sh_span_count; i++) {
      const pco_ubo_sh_span *sp = &pipeline->compute.ubo_sh_spans[i];
      const struct pvr_descriptor_set *set =
         (sp->set < PVR_MAX_DESCRIPTOR_SETS) ? desc_sets[sp->set] : NULL;
      struct pvr_buffer_descriptor desc = { 0 };
      if (set && set->layout && sp->binding < set->layout->binding_count) {
         const struct pvr_descriptor_set_layout_binding *lb =
            &set->layout->bindings[sp->binding];
         if (lb->dynamic_buffer_idx != ~0U) {
            desc = pvr_volcanic_dynamic_buffer(set, lb->dynamic_buffer_idx,
                                               dyn_offsets[sp->set]);
         } else if (set->mapping && lb->offset != ~0U) {
            memcpy(&desc, (const uint8_t *)set->mapping + lb->offset, sizeof(desc));
         }
      }
      const uint32_t valid_dw = pvr_volcanic_ubo_dma_dwords(sp, desc.addr, desc.size);
      const pvr_dev_addr_t ubo_va =
         PVR_DEV_ADDR(desc.addr + sp->ubo_dword_offset * sizeof(uint32_t));
      if (valid_dw > 0U &&
          !pvr_volcanic_append_doutd_burst(
             cmd_buffer, bursts, ARRAY_SIZE(bursts), &chunk_idx, sp->sh_start,
             valid_dw, ubo_va)) {
         return cmd_buffer->status;
      }
      if (valid_dw < sp->dword_count) {
         const uint32_t rem_dw = sp->dword_count - valid_dw;
         const uint32_t rem_sh = sp->sh_start + valid_dw;
         memset(&sh_img[rem_sh], 0, rem_dw * sizeof(uint32_t));
         if (!pvr_volcanic_append_doutd_burst(
                cmd_buffer, bursts, ARRAY_SIZE(bursts), &chunk_idx, rem_sh,
                rem_dw,
                PVR_DEV_ADDR_OFFSET(sh_addr, rem_sh * sizeof(uint32_t)))) {
            return cmd_buffer->status;
         }
      }
   }

   if (need_const_pool) {
      const uint32_t cp_start = pipeline->compute.const_pool_sh_start;
      const uint32_t cp_end =
         cp_start + pipeline->compute.const_pool_count;
      const uint32_t emit_start = MAX2(cp_start, base_sh_dwords);
      for (uint32_t off = emit_start; off < cp_end; off += doutd_chunk_limit) {
         const uint32_t chunk_dw = MIN2(doutd_chunk_limit, cp_end - off);
         if (!pvr_volcanic_append_doutd_burst(
                cmd_buffer, bursts, ARRAY_SIZE(bursts), &chunk_idx, off,
                chunk_dw,
                PVR_DEV_ADDR_OFFSET(sh_addr, off * sizeof(uint32_t)))) {
            return cmd_buffer->status;
         }
      }
   }

   assert(chunk_idx > 0U && chunk_idx <= ARRAY_SIZE(cmd_buffer->shared_load_code_offsets));
   STATIC_ASSERT(ARRAY_SIZE(device->volcanic.cs_sh_load_pds) ==
                 PVR_VOLCANIC_MAX_DOUTD_BURSTS);
   pvr_volcanic_pack_doutd_bursts(bursts, chunk_idx, data_buf, code_buf);
   code_buf[chunk_idx] = pvr_volcanic_pack_pds_inst_halt(false);

   data_size_dw = chunk_idx * 4U;
   code_size_dw = chunk_idx + 1U;
   /* The code depends only on the burst count. Addresses, lengths and
    * destination offsets are all in the per-dispatch data segment.
    */
   code_offset = &cmd_buffer->shared_load_code_offsets[chunk_idx - 1U];

   if (!*code_offset) {
      const uint32_t cache_idx = chunk_idx - 1U;
      const uint32_t cache_bit = BITFIELD_BIT(cache_idx);
      uint32_t ready =
         __atomic_load_n(&device->volcanic.cs_sh_load_pds_ready,
                         __ATOMIC_ACQUIRE);
      if (!(ready & cache_bit)) {
         simple_mtx_lock(&device->volcanic.cs_sh_load_pds_mtx);
         ready = device->volcanic.cs_sh_load_pds_ready;
         if (!(ready & cache_bit)) {
            struct pvr_pds_upload code_upload;
            VkResult result = pvr_gpu_upload_pds(device,
                                                 NULL,
                                                 0U,
                                                 0U,
                                                 code_buf,
                                                 code_size_dw,
                                                 16U,
                                                 16U,
                                                 &code_upload);
            if (result != VK_SUCCESS) {
               simple_mtx_unlock(&device->volcanic.cs_sh_load_pds_mtx);
               cmd_buffer->status = result;
               return result;
            }
            device->volcanic.cs_sh_load_pds[cache_idx] = code_upload;
            __atomic_store_n(&device->volcanic.cs_sh_load_pds_ready,
                             ready | cache_bit,
                             __ATOMIC_RELEASE);
         }
         simple_mtx_unlock(&device->volcanic.cs_sh_load_pds_mtx);
      }
      *code_offset = device->volcanic.cs_sh_load_pds[cache_idx].code_offset;
      cmd_buffer->reset_dirty_flags |= PVR_VOLCANIC_RESET_SHARED_LOAD_OFFSETS;
   }

   {
      pvr_dev_addr_t data_addr;
      const uint32_t size = data_size_dw * sizeof(uint32_t);
      void *data = pvr_volcanic_alloc_upload(cmd_buffer,
                                            &cmd_buffer->shared_pds_upload,
                                            &device->suballoc_pds,
                                            size,
                                            &data_addr);
      if (!data)
         return cmd_buffer->status;
      memcpy(data, data_buf, size);
      pds_data_ptr = data;
      data_offset = data_addr.addr - device->heaps.pds_heap->base_addr.addr;
   }

   if (likely(cache_key_ok)) {
      bool insert_ok = true;
      if (unlikely(scratch_active || spill_active)) {
         insert_ok = pvr_volcanic_cs_scratch_key_get(
            cmd_buffer,
            scratch_active,
            pipeline->compute.scratch_size,
            spill_active,
            pipeline->compute.spill_size,
            &tmpl_key);
         if (insert_ok)
            tmpl_bucket = pvr_volcanic_cs_sh_tmpl_bucket(&tmpl_key);
      }
      if (insert_ok) {
         const uint32_t base_slot =
            tmpl_bucket * PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS;
         uint32_t slot =
            base_slot +
            (caches->cs_sh_tmpl_next++ &
             (PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS - 1U));
         for (uint32_t w = 0U; w < PVR_VOLCANIC_CS_SH_TMPL_CACHE_WAYS; w++) {
            if (caches->cs_sh_tmpl[base_slot + w].valid_gen !=
                cmd_buffer->cache_gen) {
               slot = base_slot + w;
               break;
            }
         }
         struct pvr_volcanic_cs_sh_tmpl *dst = &caches->cs_sh_tmpl[slot];
         dst->valid_gen = 0U;
         const uint32_t extra_dw =
            (uint32_t)tmpl_key.push_consts_dw +
            (uint32_t)tmpl_key.dyn_offsets_count;
         if (!extra_dw ||
             pvr_volcanic_ensure_cache_words(&cmd_buffer->vk.pool->alloc,
                                             &dst->extra,
                                             &dst->extra_cap,
                                             extra_dw)) {
            if (tmpl_key.push_consts_dw) {
               memcpy(dst->extra,
                      tmpl_key.push_consts,
                      (size_t)tmpl_key.push_consts_dw * sizeof(uint32_t));
            }
            if (tmpl_key.dyn_offsets_count) {
               memcpy(dst->extra + tmpl_key.push_consts_dw,
                      tmpl_key.dyn_offsets,
                      (size_t)tmpl_key.dyn_offsets_count * sizeof(uint32_t));
            }
            dst->sh_addr = sh_addr.addr;
            dst->gs_params_va = tmpl_key.gs_params_va;
            dst->indirect_addr = tmpl_key.indirect_addr;
            dst->wgid_spill_va = tmpl_key.wgid_spill_va;
            dst->scratch_addr = tmpl_key.scratch_addr;
            dst->spill_addr = tmpl_key.spill_addr;
            dst->written_image_count = wi.count;
            if (wi.count) {
               memcpy(dst->written_image_addrs, wi.addrs,
                      (size_t)wi.count * sizeof(uint64_t));
               memcpy(dst->written_image_ends, wi.ends,
                      (size_t)wi.count * sizeof(uint64_t));
            }
            dst->pipe = pipeline;
            dst->sh_img = sh_img;
            dst->pds_data_ptr = pds_data_ptr;
            memcpy(dst->sets, tmpl_key.sets, sizeof(dst->sets));
            memcpy(dst->set_gens, tmpl_key.set_gens, sizeof(dst->set_gens));
            dst->data_offset = data_offset;
            dst->sh_dwords = sh_dwords;
            dst->chunk_idx = chunk_idx;
            dst->doutd_chunk_limit = doutd_chunk_limit;
            dst->wgid_spill_stride = tmpl_key.wgid_spill_stride;
            dst->scratch_stride = tmpl_key.scratch_stride;
            dst->spill_stride = tmpl_key.spill_stride;
            memcpy(dst->num_wgs, tmpl_key.num_wgs, sizeof(dst->num_wgs));
            dst->push_consts_dw = tmpl_key.push_consts_dw;
            dst->dyn_offsets_count = tmpl_key.dyn_offsets_count;
            dst->used_mask = tmpl_key.used_mask;
            dst->dyn_offset_set_mask = tmpl_key.dyn_offset_set_mask;
            uint8_t flags = 0U;
            if (tmpl_key.use_gfx_sets)
               flags |= PVR_VOLCANIC_CS_SH_TMPL_USE_GFX_SETS;
            if (direct_has_storage_image_write)
               flags |= PVR_VOLCANIC_CS_SH_TMPL_HAS_STORAGE_IMAGE_WRITE;
            if (direct_written_images_overflow || wi.overflow)
               flags |= PVR_VOLCANIC_CS_SH_TMPL_WRITTEN_IMAGES_OVERFLOW;
            dst->flags = flags;
            dst->valid_gen = cmd_buffer->cache_gen;
            caches->last_cs_sh_tmpl = dst;
         }
      }
   }

emit_cdm_kernel:;

   const bool prior_dispatch = sub_cmd->dispatch_count > 0U &&
                               !sub_cmd->last_was_fence;
   const bool global_shmem_conflict =
      need_global_shmem && prior_global_shmem && prior_dispatch &&
      !(sub_cmd->cdm_batch_independent &&
        cur_global_shmem_stride != 0U &&
        sub_cmd->global_shmem_active_stride == cur_global_shmem_stride);
   bool emit_usc_drain = false;
   bool pds_seq_dep = false;
   uint32_t sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   switch (mode) {
   case PVR_VOLCANIC_CDM_FENCE_LEGACY:
      if (sub_cmd->cdm_batch_independent && !global_shmem_conflict) {
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
         break;
      }
      if (can_wait_on_usc(device, sub_cmd) && !global_shmem_conflict) {
         const bool can_elide_usc_wait =
            !sub_cmd->has_transfer_dispatch &&
            !pipeline->compute.scratch_info.count &&
            !need_reg_spill;
         sd_type = can_elide_usc_wait ? VOLCANIC_CDMCTRL_SD_TYPE_NONE
                                      : VOLCANIC_CDMCTRL_SD_TYPE_USC;
         break;
      }
      emit_usc_drain = prior_dispatch && pvr_volcanic_can_fuse_dispatch_fence(device);
      pds_seq_dep = emit_usc_drain;
      if (!emit_usc_drain)
         pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER1:
      pvr_volcanic_emit_cdm_fence_with_dependency(cmd_buffer, sub_cmd, true);
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER2A:
      if (prior_dispatch) {
         emit_usc_drain = true;
         pds_seq_dep = true;
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS;
      }
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ:
      pds_seq_dep = true;
      FALLTHROUGH;
   case PVR_VOLCANIC_CDM_FENCE_TIER2B:
   case PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS:
      if (prior_dispatch)
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_USC;
      break;
   case PVR_VOLCANIC_CDM_FENCE_TIER3:
   case PVR_VOLCANIC_CDM_FENCE_TIER3_PDS:
      if (prior_dispatch &&
          (sub_cmd->barrier_pending || (need_global_shmem && prior_global_shmem)))
         sd_type = VOLCANIC_CDMCTRL_SD_TYPE_USC;
      break;
   }
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      fprintf(stderr,
              "[pvr-volcanic] shared-load PDS: sets=%u shareds=%u "
              "pds_data_off=0x%" PRIx32 "(%udw) pds_code_off=0x%" PRIx32
              "(%udw) pds_seq_dep=%u wgid_spill_stride=%u\n",
              util_bitcount(bound_sets),
              pipeline->compute.usc_shareds,
              data_offset,
              data_size_dw,
              *code_offset,
              code_size_dw,
              pds_seq_dep,
              need_spill_sh ? sh_img[6] : 0U);
      fprintf(stderr, "[pvr-volcanic]   sh_code:");
      for (uint32_t i = 0U; i < code_size_dw; i++)
         fprintf(stderr, " %08x", code_buf[i]);
      fprintf(stderr, "\n[pvr-volcanic]   sh_data:");
      for (uint32_t i = 0U; i < data_size_dw; i++)
         fprintf(stderr, " %08x", data_buf[i]);
      fprintf(stderr, "\n");
   }

   struct pvr_volcanic_cdm_kernel_info sh_info = {
      .use_ext_block_type = false,
      .pds_seq_dep = pds_seq_dep,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = DIV_ROUND_UP(data_size_dw, 4U),
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = PVR_DEV_ADDR(data_offset),
      .pds_code_addr = PVR_DEV_ADDR(*code_offset),
      .sd_type = sd_type,
      .usc_common_shared = true,
      .workgroup_x = 0U,
      .workgroup_y = 0U,
      .workgroup_z = 0U,
      .max_instances = 1U,
      .event_type = 0U,
      .usc_common_size = DIV_ROUND_UP(sh_dwords, 16U),
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                                emit_usc_drain ? 16U : 8U);
   if (dwords) {
      /* Keep the drain and its waiting DOUTD adjacent across CSB chunks. */
      if (emit_usc_drain) {
         pvr_volcanic_pack_usc_drain(device, dwords);
         dwords += 8U;
      }
      pvr_volcanic_pack_cdm_kernel(&sh_info, dwords);
      if (need_global_shmem && sh_start + 2U <= sh_dwords) {
         struct pvr_volcanic_shmem_patch *patch =
            util_dynarray_grow(&sub_cmd->shmem_patches,
                               struct pvr_volcanic_shmem_patch,
                               1U);
         if (!patch) {
            cmd_buffer->status =
               vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         } else {
            *patch = (struct pvr_volcanic_shmem_patch){
               .sh_img = sh_img,
               .sh_start = sh_start,
               .sh_dwords = sh_dwords,
               .doutd_chunk_limit = doutd_chunk_limit,
               .orig_sh_addr = sh_addr.addr,
               .pds_data_ptr = pds_data_ptr,
               .burst_count = chunk_idx,
               .csb_bo = sub_cmd->control_stream.pvr_bo,
               .csb_kernel_dword_off =
                  (uint32_t)(dwords -
                             (uint32_t *)sub_cmd->control_stream.pvr_bo->bo->map),
               .sd_type = sd_type,
               .usc_common_shared = sh_info.usc_common_shared,
            };
         }
      }
      *emitted_shared_load = true;
      sub_cmd->num_shared_regs = MAX2(sub_cmd->num_shared_regs, sh_dwords);
      sub_cmd->last_was_fence = false;
      sub_cmd->barrier_pending = false;
      if (emit_usc_drain)
         sub_cmd->global_shmem_active_stride = 0U;
      if (need_global_shmem)
         sub_cmd->global_shmem_active_stride = cur_global_shmem_stride;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

   return cmd_buffer->status;
}

static bool pvr_volcanic_prof_enabled(const struct pvr_device *device)
{
   return unlikely((device->queues && device->queues[0].kick_prof) ||
                   device->volcanic.draw_attr);
}

/* Note what a dispatch is for in the kick profiler's log. */
static void pvr_volcanic_prof_dispatch(struct pvr_volcanic_sub_cmd *sub_cmd,
                                       enum pvr_kick_origin origin,
                                       uint32_t hash)
{
   sub_cmd->prof_origins |= origin;
   if (hash == 0U)
      return;
   if (sub_cmd->prof_geom_hash[0] == 0U)
      sub_cmd->prof_geom_hash[0] = hash;
   sub_cmd->prof_geom_hash[1] = hash;
}

static void pvr_volcanic_emit_dispatch(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t groupCountX,
   uint32_t groupCountY,
   uint32_t groupCountZ,
   bool use_gfx_sets,
   uint64_t gs_params_va,
   pvr_dev_addr_t indirect_addr)
{
   const struct pvr_device_info *dev_info =
      &cmd_buffer->device->pdevice->dev_info;
   const enum pvr_volcanic_cdm_bisect_mode bisect =
      cmd_buffer->device->volcanic.cdm_bisect;
   uint32_t *dwords;

   const bool has_real_pds =
      pipeline && pipeline->binary_encoded &&
      pipeline->compute.pds_primary.pvr_bo != NULL;

   if (has_real_pds) {
      pvr_volcanic_cmd_record_compute_bo(
         cmd_buffer, pipeline->compute.pds_primary.pvr_bo->bo);
      if (pipeline->compute.shader_bo) {
         pvr_volcanic_cmd_record_compute_bo(cmd_buffer,
                                            pipeline->compute.shader_bo->bo);
      }
      if (cmd_buffer->status != VK_SUCCESS)
         return;
   }

   bool emitted_shared_load = false;
   if (has_real_pds) {
      if (pvr_volcanic_emit_compute_shared_load(cmd_buffer,
                                                sub_cmd,
                                                pipeline,
                                                groupCountX,
                                                groupCountY,
                                                groupCountZ,
                                                use_gfx_sets,
                                                gs_params_va,
                                                indirect_addr,
                                                &emitted_shared_load) != VK_SUCCESS) {
         return;
      }
   }

   if (sub_cmd->barrier_pending)
      pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
   if (cmd_buffer->status != VK_SUCCESS ||
       bisect == PVR_VOLCANIC_CDM_BISECT_SHLOAD_ONLY)
      return;

   const uint32_t min_vtxins = cmd_buffer->device->volcanic.min_vtxins;
   uint32_t unified_dwords =
      (bisect == PVR_VOLCANIC_CDM_BISECT_NOP_PDS)
         ? 0U
         : (pipeline ? MAX2(pipeline->compute.usc_vtxins, 1U) : 1U);
   if (bisect != PVR_VOLCANIC_CDM_BISECT_NOP_PDS && min_vtxins > unified_dwords)
      unified_dwords = min_vtxins;
   const uint32_t local_mem_bytes =
      (pipeline && (pipeline->compute.local_shmem || !pipeline->compute.global_shmem))
         ? pipeline->compute.shared_size
         : 0U;
   const uint32_t wg_x = pipeline ? pipeline->compute.workgroup_size[0] : 1U;
   const uint32_t wg_y = pipeline ? pipeline->compute.workgroup_size[1] : 1U;
   const uint32_t wg_z = pipeline ? pipeline->compute.workgroup_size[2] : 1U;
   const uint32_t wg_invocations = wg_x * wg_y * wg_z;
   const uint32_t cdm_csf =
      PVR_GET_FEATURE_VALUE(dev_info, cdm_control_stream_format, 5U);
   const uint32_t wg_mode = pvr_volcanic_compute_wg_mode(
      cdm_csf,
      wg_invocations,
      pipeline && pipeline->compute.uses_barriers,
      pipeline && pipeline->compute.global_shmem,
      pipeline ? pipeline->compute.shared_size : 0U);

   const enum pvr_volcanic_cdm_fence_mode mode =
      cmd_buffer->device->volcanic.cdm_fence_mode;
   const bool wait_on_load = emitted_shared_load && mode >= PVR_VOLCANIC_CDM_FENCE_TIER2A;
   uint32_t sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE;
   if (wait_on_load) {
      const bool wait_on_pds = mode == PVR_VOLCANIC_CDM_FENCE_TIER2B_PDS ||
                               mode == PVR_VOLCANIC_CDM_FENCE_TIER2B_SEQ ||
                               mode == PVR_VOLCANIC_CDM_FENCE_TIER3_PDS;
      sd_type = wait_on_pds ? VOLCANIC_CDMCTRL_SD_TYPE_PDS : VOLCANIC_CDMCTRL_SD_TYPE_USC;
   }
   const uint32_t max_instances =
      pipeline ? pipeline->compute.max_instances
               : volcanic_get_max_instances_per_task(dev_info);
   const uint32_t local_mem_offset =
      (pipeline && local_mem_bytes > 0U)
         ? ALIGN_POT(pipeline->compute.usc_coeffs * 4U, 16U)
         : 0U;
   uint32_t usc_common_size = pvr_volcanic_compute_usc_common_size(
      local_mem_offset + local_mem_bytes,
      pipeline && (pipeline->compute.has_workgroup_id ||
                   pipeline->compute.uses_barriers ||
                   pipeline->compute.usc_coeffs > 0U));
   /* CSF4 hasn't been measured. */
   if (cdm_csf >= 5U && pipeline && pipeline->compute.uses_barriers) {
      usc_common_size =
         MAX2(usc_common_size,
              pvr_volcanic_compute_barrier_common_size(
                 wg_invocations,
                 max_instances,
                 pipeline->compute.usc_temps,
                 unified_dwords));
   }
   struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = false,
      .indirect_addr = indirect_addr,
      .pds_seq_dep = wait_on_load && cdm_csf >= 5U,
      .wg_mode = wg_mode,
      .usc_unified_size = (unified_dwords + 1U) >> 1,
      /* Volcanic CDMCTRL_KERNEL0.pds_temp_size is encoded in 4-dword (16-byte)
       * units (same chunk granularity as pds_data_size).
       */
      .pds_temp_size = has_real_pds
                          ? DIV_ROUND_UP(pipeline->compute.pds_primary_temps, 4U)
                          : 0U,
      .pds_data_size =
         has_real_pds
            ? DIV_ROUND_UP(pipeline->compute.pds_primary_data_size_dw, 4U)
            : 1U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.data_offset)
                      : PVR_DEV_ADDR(0x100U),
      .pds_code_addr =
         has_real_pds ? PVR_DEV_ADDR(pipeline->compute.pds_primary.code_offset)
                      : PVR_DEV_ADDR(0x200U),
      .sd_type = sd_type,
      .usc_common_shared = false,
      .workgroup_x = groupCountX - 1U,
      .workgroup_y = groupCountY - 1U,
      .workgroup_z = groupCountZ - 1U,
      .max_instances = max_instances,
      .event_type = has_real_pds ? 2U : 0U,
      .usc_common_size = usc_common_size,
      /* Flatten 2D/3D compute workgroups to 1D (wg_invocations, 1, 1) so
       * Volcanic CDM loads linear LocalInvocationIndex (0..wg_invocations-1)
       * into vi0, matching Mesa PCO's 3D LocalInvocationID derivation from vi0.
       */
      .workgroup_size_x = wg_invocations,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream,
                                       pvr_volcanic_cdm_kernel_dwords(&kinfo));
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&kinfo, dwords);
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr, "[pvr-volcanic] dispatch pds_code_off=0x%" PRIx64
                         " groups=%ux%ux%u\n",
                 kinfo.pds_code_addr.addr, groupCountX, groupCountY, groupCountZ);
      }
      if (pvr_volcanic_prof_enabled(cmd_buffer->device)) {
         const struct pvr_volcanic_pipeline *gfx = cmd_buffer->draw.gfx_pipeline;
         uint32_t origin = cmd_buffer->prof_origin;
         uint32_t hash = pipeline ? pipeline->compute.prof_hash : 0U;
         /* Only tessellation/geometry pre-passes have parameters. Those that
          * run the application's shaders also use its graphics descriptors.
          */
         if (gs_params_va) {
            origin = PVR_KICK_ORIGIN_GS_PRE;
            hash = use_gfx_sets && gfx ? gfx->graphics.prof_geom_hash : 0U;
         }
         pvr_volcanic_prof_dispatch(sub_cmd,
                                    origin ? origin : PVR_KICK_ORIGIN_APP,
                                    hash);
      }
      sub_cmd->dispatch_count++;
      sub_cmd->has_compute_dispatch = true;
      if (indirect_addr.addr != 0ULL)
         sub_cmd->has_indirect_dispatch = true;
      pvr_volcanic_consume_compute_wait_lanes(cmd_buffer, sub_cmd);
      sub_cmd->uses_texels |= compute_uses_texels(
         pipeline, use_gfx_sets ? cmd_buffer->draw.gfx_desc_sets
                                : cmd_buffer->compute_desc_sets);
      if (pipeline && pipeline->compute.uses_barriers) {
         sub_cmd->uses_barrier = true;
         if (unlikely(cmd_buffer->device->volcanic.draw_attr))
            sub_cmd->da_has_shader_barrier = true;
      }
      sub_cmd->last_was_fence = false;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

static void pvr_volcanic_emit_compute_dispatch(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   const struct pvr_volcanic_pipeline *pipeline,
   uint32_t x, uint32_t y, uint32_t z,
   bool use_gfx_sets, uint64_t gs_params_va)
{
   pvr_volcanic_emit_dispatch(cmd_buffer, sub_cmd, pipeline, x, y, z,
                              use_gfx_sets, gs_params_va, PVR_DEV_ADDR(0));
}

void PVR_PER_ARCH(CmdDispatchBase)(VkCommandBuffer commandBuffer,
                                   uint32_t baseGroupX,
                                   uint32_t baseGroupY,
                                   uint32_t baseGroupZ,
                                   uint32_t groupCountX,
                                   uint32_t groupCountY,
                                   uint32_t groupCountZ)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   struct pvr_volcanic_sub_cmd *sub_cmd;
   uint32_t *dwords;

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   (void)baseGroupX;
   (void)baseGroupY;
   (void)baseGroupZ;

   if (groupCountX == 0U || groupCountY == 0U || groupCountZ == 0U)
      return;

   pvr_volcanic_fbcdc_storage_dispatch(cmd_buffer);

   /* Join a job with a pending copy release if this only uses buffers. */
   sub_cmd = cmd_buffer->current_sub_cmd;
   if (!sub_cmd || !sub_cmd->copy_release_pending ||
       compute_uses_texels(cmd_buffer->compute_pipeline,
                           cmd_buffer->compute_desc_sets)) {
      sub_cmd = pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                                      PVR_SUB_CMD_TYPE_COMPUTE);
   }
   if (!sub_cmd)
      return;

   const enum pvr_volcanic_cdm_bisect_mode bisect =
      cmd_buffer->device->volcanic.cdm_bisect;

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_ONLY ||
       bisect == PVR_VOLCANIC_CDM_BISECT_TERM_8000) {
      if (!sub_cmd->cdm_terminated) {
         VkResult term_res =
            pvr_arch_csb_emit_terminate(&sub_cmd->control_stream);
         if (term_res != VK_SUCCESS)
            cmd_buffer->status = term_res;
         else
            sub_cmd->cdm_terminated = true;
      }
      return;
   }

   if (bisect == PVR_VOLCANIC_CDM_BISECT_TERM_FW) {
      if (!sub_cmd->cdm_terminated) {
         const struct pvr_pds_upload *fence =
            &cmd_buffer->device->pds_compute_fence_program;
         const struct pvr_volcanic_cdm_kernel_info fw_term = {
            .use_ext_block_type = true,
            .event_object_present = true,
            .pds_seq_dep = false,
            .wg_mode = 0U,
            .usc_unified_size = 0U,
            .pds_temp_size = 0U,
            .pds_data_size = DIV_ROUND_UP(fence->data_size, 4U),
            .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
            .pds_data_addr = PVR_DEV_ADDR(fence->data_offset),
            .pds_code_addr = PVR_DEV_ADDR(fence->code_offset),
            .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_PDS,
            .usc_common_shared = true,
            .workgroup_x = 0U,
            .workgroup_y = 0U,
            .workgroup_z = 0U,
            .max_instances = 1U,
            .event_type = 0U,
            .usc_common_size = 0U,
            .workgroup_size_x = 1U,
            .workgroup_size_y = 1U,
            .workgroup_size_z = 1U,
         };
         pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
         dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
         if (dwords) {
            pvr_volcanic_pack_cdm_kernel(&fw_term, dwords);
            sub_cmd->cdm_terminated = true;
         } else {
            cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
         }
         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
      }
      return;
   }

   pvr_volcanic_emit_compute_dispatch(cmd_buffer, sub_cmd,
                                      cmd_buffer->compute_pipeline,
                                      groupCountX, groupCountY, groupCountZ,
                                      false, 0ULL);
}

void PVR_PER_ARCH(CmdDispatchIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer buffer,
                                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, args, buffer);

   pvr_volcanic_flush_deferred_render(cmd);
   pvr_volcanic_fbcdc_storage_dispatch(cmd);

   /* CDM can fetch arguments before a USC/PDS fence takes effect. Make a
    * producer barrier a job boundary before fetching the indirect grid.
    */
   if (cmd->current_sub_cmd && cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       cmd->current_sub_cmd->uses_barrier &&
       pvr_volcanic_cmd_buffer_end_sub_cmd(cmd) != VK_SUCCESS)
      return;

   struct pvr_volcanic_sub_cmd *sub =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_COMPUTE);
   if (sub) {
      sub->has_indirect_dispatch = true;
      pvr_volcanic_emit_dispatch(cmd, sub, cmd->compute_pipeline, 1, 1, 1,
                                 false, 0, PVR_DEV_ADDR_OFFSET(args->dev_addr, offset));
   }
}

static unsigned pvr_volcanic_build_wgid_tid_prefix(uint32_t *out,
                                                   uint16_t count_sh_idx,
                                                   bool use_cs_wgid,
                                                   bool load_3d_wgid)
{
   unsigned off = 0U;
   if (use_cs_wgid) {
      /* CSF4 delivers WorkGroupID directly to Common Store cs0..cs2.
       * Load the required components under Wait-Fences ending on W1 (sf=5).
       */
      if (load_3d_wgid) {
         struct pco_volcanic_mov ld_cs1 = {
            .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 5U,
            .fence_set = 0U,
            .fence_wait = 0U,
            .elem_size = 0U,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
            .src = pco_vreg(PCO_VOLCANIC_BANK_CS, 1),
            .bst_len = pco_vreg_none(),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         off += pco_volcanic_encode_mov(&ld_cs1, out + off);

         struct pco_volcanic_mov ld_cs2 = {
            .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 4U,
            .fence_set = 0U,
            .fence_wait = 2U,
            .elem_size = 0U,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
            .src = pco_vreg(PCO_VOLCANIC_BANK_CS, 2),
            .bst_len = pco_vreg_none(),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         };
         off += pco_volcanic_encode_mov(&ld_cs2, out + off);
      }

      struct pco_volcanic_mov ld_cs0 = {
         .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 5U,
         .fence_set = 0U,
         .fence_wait = load_3d_wgid ? 1U : 0U,
         .elem_size = 0U,
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .src = pco_vreg(PCO_VOLCANIC_BANK_CS, 0),
         .bst_len = pco_vreg_none(),
         .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
         .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      };
      off += pco_volcanic_encode_mov(&ld_cs0, out + off);
   } else {
      /* 1. i0 = 128*sr9 + sr56 (sf=W0, fw=0) */
      static const uint32_t wgid_slot_imad[4] = {
         0x500042f0U, 0x01d0ad0dU, 0x040c0c98U, 0x80000080U,
      };
      memcpy(out + off, wgid_slot_imad, sizeof(wgid_slot_imad));
      off += 4U;

      /* 2. r0 = sh6 * i0 (fw=1 W0, sf=W1) */
      struct pco_volcanic_int mul_slot = {
         .op = PCO_VOLCANIC_INT_TEST_NONE,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_ALT,
         .fence_wait = 1U,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .dest_mask = true,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SH, 6),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
         .src2_fmt = PCO_VOLCANIC_INT_FMT_S32,
         .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
      };
      off += pco_volcanic_encode_int(&mul_slot, out + off);

      /* 3. Drain W1 before D0 DMA.LD (prevents Error 395), then load wg_id. */
      struct pco_volcanic_ctrl nop_w1 = {
         .op = PCO_VOLCANIC_CTRL_NOP,
         .fence_wait = 2U,
      };
      off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

      /* 3b. DMA.LD r0[..r2] <- [sh4:sh5 + r0] (4B/12B, sf=D0, fset=1, fw=0) */
      struct pco_volcanic_dma ld_wg = {
         .op = PCO_VOLCANIC_DMA_LD,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = 1U,
         .fence_set = 1U,
         .fence_wait = 0U,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg_none(),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 4),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                                 load_3d_wgid ? 12U : 4U),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      off += pco_volcanic_encode_dma(&ld_wg, out + off);
   }

   /* 4. r0 = r0 * SC[1].b2(128) + vi0 (fw=2 W1 for cs0 / 0 after D0, sf=W0) */
   struct pco_volcanic_int gid_mad = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = use_cs_wgid ? 2U : 0U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MAD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_elem = 2U, /* SC[1].b2 = 128 */
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&gid_mad, out + off);

   /* 5. ICMP.LT p0 = (r0 < sh[count_sh_idx]) (fw=1 W0, sf=W1) */
   struct pco_volcanic_int cmp = {
      .op = PCO_VOLCANIC_INT_TEST_LT,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = false,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, count_sh_idx),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&cmp, out + off);
   return off;
}

static unsigned pvr_volcanic_encode_scale_elem_bytes(uint32_t *out,
                                                     uint16_t dst_temp,
                                                     uint16_t src_temp,
                                                     uint32_t elem_bytes)
{
   /* dst = src * elem_bytes under p0 (fw=2 W1, sf=W0). SC[61]=4, SC[39]=16. */
   const bool use_mul = elem_bytes == 4U || elem_bytes == 16U;
   const uint16_t scale_sc = elem_bytes == 16U ? 39U : 61U;
   struct pco_volcanic_int calc_off = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = use_mul ? PCO_VOLCANIC_INT_ALU_MUL : PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, dst_temp),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, src_temp),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = use_mul ? pco_vreg(PCO_VOLCANIC_BANK_SC, scale_sc)
                      : pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = use_mul ? PCO_VOLCANIC_INT_FMT_U8 : PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = use_mul ? PCO_VOLCANIC_INT_FMT_U32 : PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return pco_volcanic_encode_int(&calc_off, out);
}

static unsigned pvr_volcanic_encode_sh_to_i0(uint32_t *out,
                                             uint16_t sh_idx,
                                             uint8_t fence_wait)
{
   struct pco_volcanic_int sh_to_i0 = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = fence_wait,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, sh_idx),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return pco_volcanic_encode_int(&sh_to_i0, out);
}

static unsigned pvr_volcanic_encode_mad_i0(uint32_t *out,
                                           uint16_t dst_temp,
                                           uint16_t mul_temp,
                                           uint16_t add_temp)
{
   /* dst = mul_temp * i0 + add_temp under p0 (fw=2 W1 for i0, sf=W0).
    * Staging SH into INTERNAL0 avoids both SH on src2 and TEMP+TEMP port clash.
    */
   struct pco_volcanic_int mad = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MAD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, dst_temp),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, mul_temp),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, add_temp),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   return pco_volcanic_encode_int(&mad, out);
}

static unsigned pvr_volcanic_build_linear_copy_usc(uint32_t elem_bytes,
                                                   bool use_cs_wgid,
                                                   uint32_t out[static 48])
{
   /* SH layout (10 dw), sh3 is only used by the burst copy:
    *   sh0:sh1 = src_va, sh2 = elem_count, sh4:sh5 = spill_va,
    *   sh6 = wgid_spill_stride, sh8:sh9 = dst_va.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, false);
   off += pvr_volcanic_encode_scale_elem_bytes(out + off, 1U, 0U, elem_bytes);

   /* Drain W0 before D0 DMA.LD (prevents Error 395). */
   struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w0, out + off);

   /* DMA.LD r2[..r5] <- [sh0:sh1 + r1] (D0, fset=1, fw=0, cached, cc=P0) */
   struct pco_volcanic_dma ld = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = false,
      .cache_coherent = false,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&ld, out + off);

   /* DMA.ST [sh8:sh9 + r1] <- r2[..r5] (W0, fset=0, fw=0, bypass+coh, cc=P0) */
   struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 4U,
      .fence_set = 0U,
      .fence_wait = 0U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 48U);
   return off;
}

/* Copies 128 bytes per instance between addresses which are multiples of 4. The
 * last burst ends at the end of the copy and overlaps the one before, so that
 * the size only has to be a multiple of 4 too.
 */
#define PVR_VOLCANIC_COPY_BURST_BYTES 128U

static unsigned pvr_volcanic_build_burst_copy_usc(bool use_cs_wgid,
                                                  uint32_t out[static 48])
{
   /* SH layout (10 dw):
    *   sh0:sh1 = src_va, sh2 = burst_count, sh3 = offset of the last burst,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride, sh8:sh9 = dst_va.
    * Temps: r0 = burst index, r1 = byte_off, r2..r33 = data.
    *
    * An instruction must not wait for the fence it signals, so each waits for
    * W0 and signals W1, or the other way round.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, false);

   /* r1 = r0 * SC[1].b2(128) (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int scale = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_elem = 2U,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&scale, out + off);

   /* p0 = r1 < sh3 (fw=1 W0, sf=W1) */
   struct pco_volcanic_int cmp = {
      .op = PCO_VOLCANIC_INT_TEST_LT,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 3),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&cmp, out + off);

   /* if (!p0) r1 = sh3 (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int clamp = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_NOT_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 3),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&clamp, out + off);

   /* p0 = r0 < sh2 (fw=1 W0, sf=W1) */
   cmp.src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
   cmp.src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 2);
   off += pco_volcanic_encode_int(&cmp, out + off);

   /* Drain W1 before D0 DMA.LD (prevents Error 395). */
   const struct pco_volcanic_ctrl nop_w1 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   /* DMA.LD r2..r33 <- [sh0:sh1 + r1] (D0, fset=1, fw=0, cached, cc=P0) */
   struct pco_volcanic_dma dma = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = false,
      .cache_coherent = false,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                              PVR_VOLCANIC_COPY_BURST_BYTES),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&dma, out + off);

   /* DMA.ST [sh8:sh9 + r1] <- r2..r33 (W0, fset=0, fw=0, bypass+coh, cc=P0) */
   dma.op = PCO_VOLCANIC_DMA_ST;
   dma.sf = 4U;
   dma.fence_set = 0U;
   dma.cache_bypass = true;
   dma.cache_coherent = true;
   dma.data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2);
   dma.addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8);
   dma.dst = pco_vreg_none();
   off += pco_volcanic_encode_dma(&dma, out + off);

   const struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 48U);
   return off;
}

static unsigned pvr_volcanic_build_strided_copy_usc(uint32_t elem_bytes,
                                                    bool use_cs_wgid,
                                                    uint32_t out[static 80])
{
   /* SH layout (12 dw):
    *   sh0:sh1 = src_va, sh2 = row_elems, sh3 = src_row_pitch,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride, sh7 = src_slice_pitch,
    *   sh8:sh9 = dst_va, sh10 = dst_row_pitch, sh11 = dst_slice_pitch.
    * Temps: r0 = x_bytes, r1 = y, r2 = z, r3 = byte_off, r4[..r7] = data.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, true);
   off += pvr_volcanic_encode_scale_elem_bytes(out + off, 0U, 0U, elem_bytes);

   /* r3 = r1 * sh3 + r0; r3 = r2 * sh7 + r3 */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 3U, 1U);
   off += pvr_volcanic_encode_mad_i0(out + off, 3U, 1U, 0U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 7U, 1U);
   off += pvr_volcanic_encode_mad_i0(out + off, 3U, 2U, 3U);

   /* Drain W0 before D0 DMA.LD (prevents Error 395). */
   struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w0, out + off);

   /* DMA.LD r4[..r7] <- [sh0:sh1 + r3] (D0, fset=1, fw=0, cached, cc=P0) */
   struct pco_volcanic_dma ld = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = false,
      .cache_coherent = false,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&ld, out + off);

   /* r3 = r1 * sh10 + r0; r3 = r2 * sh11 + r3 (active_wf == 0 after D0) */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 10U, 0U);
   off += pvr_volcanic_encode_mad_i0(out + off, 3U, 1U, 0U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 11U, 1U);
   off += pvr_volcanic_encode_mad_i0(out + off, 3U, 2U, 3U);

   /* DMA.ST [sh8:sh9 + r3] <- r4[..r7] (W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
   struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elem_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 80U);
   return off;
}

static unsigned pvr_volcanic_build_strided_burst_copy_usc(
   bool use_cs_wgid,
   uint32_t out[static 128])
{
   /* SH layout (13 dw):
    *   sh0:sh1 = src_va, sh2 = burst_count, sh3 = src_row_pitch,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride, sh7 = src_slice_pitch,
    *   sh8:sh9 = dst_va, sh10 = dst_row_pitch, sh11 = dst_slice_pitch,
    *   sh12 = offset of the last burst in each row (row_bytes - 128).
    * Temps: r0 = x_idx then byte_off, r1 = y, r2 = z, r3 = x_bytes,
    *        r4..r35 = 128B data.
    *
    * Each instruction waits for W0 and signals W1, or the other way round.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, true);

   /* r3 = r0 * SC[1].b2(128) (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int scale = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_elem = 2U,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&scale, out + off);

   /* p0 = r3 < sh12 (fw=1 W0, sf=W1) */
   struct pco_volcanic_int cmp = {
      .op = PCO_VOLCANIC_INT_TEST_LT,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 12),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&cmp, out + off);

   /* if (!p0) r3 = sh12 (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int clamp = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_NOT_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 3),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 12),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&clamp, out + off);

   /* p0 = r0 < sh2 (fw=1 W0, sf=W1) */
   cmp.src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
   cmp.src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 2);
   off += pco_volcanic_encode_int(&cmp, out + off);

   /* Drain W1 so p0 is ready and r0 can be reused as byte_off. */
   const struct pco_volcanic_ctrl nop_w1 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   /* r0 = r1 * sh3 + r3; r0 = r2 * sh7 + r0 */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 3U, 0U);
   off += pvr_volcanic_encode_mad_i0(out + off, 0U, 1U, 3U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 7U, 1U);
   off += pvr_volcanic_encode_mad_i0(out + off, 0U, 2U, 0U);

   /* Drain W0 before D0 DMA.LD (prevents Error 395). */
   const struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w0, out + off);

   /* DMA.LD r4..r35 <- [sh0:sh1 + r0] (D0, fset=1, fw=0, cached, cc=P0) */
   struct pco_volcanic_dma dma = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = false,
      .cache_coherent = false,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                              PVR_VOLCANIC_COPY_BURST_BYTES),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&dma, out + off);

   /* r0 = r1 * sh10 + r3; r0 = r2 * sh11 + r0 (active_wf == 0 after D0) */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 10U, 0U);
   off += pvr_volcanic_encode_mad_i0(out + off, 0U, 1U, 3U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 11U, 1U);
   off += pvr_volcanic_encode_mad_i0(out + off, 0U, 2U, 0U);

   /* DMA.ST [sh8:sh9 + r0] <- r4..r35 (W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
   dma.op = PCO_VOLCANIC_DMA_ST;
   dma.sf = 5U;
   dma.fence_set = 0U;
   dma.fence_wait = 1U;
   dma.cache_bypass = true;
   dma.cache_coherent = true;
   dma.data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4);
   dma.addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8);
   dma.dst = pco_vreg_none();
   off += pco_volcanic_encode_dma(&dma, out + off);

   const struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 128U);
   return off;
}

static unsigned pvr_volcanic_build_fill_buffer_128b_usc(bool use_cs_wgid,
                                                        uint32_t out[static 192])
{
   /* SH layout (8 dw):
    *   sh0:sh1 = dst_va, sh2 = fill_data, sh3 = burst_count,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride,
    *   sh7 = offset of the last burst (size - 128).
    * Temps: r0 = burst index, r1 = byte_off, r2..r33 = 32x fill_data.
    *
    * The last burst ends at the end of the fill and overlaps the previous
    * burst so any 4-byte-aligned size >= 128B is covered cleanly.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 3U, use_cs_wgid, false);

   /* r1 = r0 * SC[1].b2(128) (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int scale = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_elem = 2U,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&scale, out + off);

   /* p0 = r1 < sh7 (fw=1 W0, sf=W1) */
   struct pco_volcanic_int cmp = {
      .op = PCO_VOLCANIC_INT_TEST_LT,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .pred_out_en = true,
      .dst0 = pco_vreg_none(),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 7),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&cmp, out + off);

   /* if (!p0) r1 = sh7 (fw=2 W1, sf=W0) */
   const struct pco_volcanic_int clamp = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_NOT_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 7),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&clamp, out + off);

   /* p0 = r0 < sh3 (fw=1 W0, sf=W1) */
   cmp.src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
   cmp.src1 = pco_vreg(PCO_VOLCANIC_BANK_SH, 3);
   off += pco_volcanic_encode_int(&cmp, out + off);

   const struct pco_volcanic_ctrl nop_w1 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   /* Zero-FTZ SH -> TEMP: INT.IADD i0 = sc0 + sh2 (W1), then replicate -> r2..r33. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 2U, 0U);
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   for (unsigned k = 0U; k < PVR_VOLCANIC_COPY_BURST_BYTES / 4U; k++) {
      const bool last = (k + 1U == PVR_VOLCANIC_COPY_BURST_BYTES / 4U);
      const struct pco_volcanic_bit copy_val = {
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = last ? PCO_VOLCANIC_SF_0 : PCO_VOLCANIC_SF_NONE,
         .fence_wait = 0U,
         .mask_en = false,
         .tst_op0 = 2U,
         .src_sel = 2U,
         .sft2_mode = 0U,
         .lut = 0xccccU,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, (uint16_t)(2U + k)),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      off += pco_volcanic_encode_bit(&copy_val, out + off);
   }

   /* DMA.ST [sh0:sh1 + r1] <- r2..r33 (128B, W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
   const struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                              PVR_VOLCANIC_COPY_BURST_BYTES),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   const struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 192U);
   return off;
}

static unsigned pvr_volcanic_build_fill_buffer_usc(bool use_cs_wgid,
                                                   uint32_t out[static 48])
{
   /* SH layout (8 dw):
    *   sh0:sh1 = dst_va, sh2 = fill_data, sh3 = dword_count,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 3U, use_cs_wgid, false);
   off += pvr_volcanic_encode_scale_elem_bytes(out + off, 1U, 0U, 4U);

   /* Zero-FTZ SH -> TEMP: INT.IADD i0 = sc0 + sh2, BIT_LUT16 -> r2. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 2U, 1U);

   struct pco_volcanic_bit copy_val = {
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .mask_en = false,
      .tst_op0 = 2U,
      .src_sel = 2U,
      .sft2_mode = 0U,
      .lut = 0xccccU,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   off += pco_volcanic_encode_bit(&copy_val, out + off);

   /* DMA.ST [sh0:sh1 + r1] <- r2 (4B, W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
   struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 48U);
   return off;
}

static unsigned pvr_volcanic_build_occlusion_copy_usc(uint32_t value_bytes,
                                                     bool with_avail,
                                                     bool use_cs_wgid,
                                                     uint32_t out[static 80])
{
   /* SH layout (12 dw):
    *   sh0:sh1 = src_va (8B ISP counters), sh2 = query_count, sh3 = dst_stride,
    *   sh4:sh5 = spill_va, sh6 = wgid_spill_stride, sh7 = avail_val (1U),
    *   sh8:sh9 = dst_va, sh10:sh11 = avail_va (dst_va + value_bytes).
    * Temps: r0 = gid, r1 = byte_off, r2[..r3] = count, r4[..r5] = {1, 0}.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, false);

   /* r1 = r0 * 4 (fw=2 W1 for p0, sf=W0), then r1 += i0(=r1) => gid * 8. */
   off += pvr_volcanic_encode_scale_elem_bytes(out + off, 1U, 0U, 4U);
   struct pco_volcanic_int r1_to_i0 = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_ALT,
      .fence_wait = 1U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&r1_to_i0, out + off);

   struct pco_volcanic_int src_off = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&src_off, out + off);

   /* Drain W0 before D0 DMA.LD (prevents Error 395). */
   struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w0, out + off);

   /* DMA.LD r2[..r3] <- [sh0:sh1 + r1] (D0, fset=1, fw=0, bypass+coh, cc=P0) */
   struct pco_volcanic_dma ld = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)value_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&ld, out + off);

   /* r1 = r0 * sh3 (dst_stride) via INTERNAL0. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 3U, 0U);
   struct pco_volcanic_int dst_off = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&dst_off, out + off);

   /* DMA.ST [sh8:sh9 + r1] <- r2[..r3] (W1, fset=0, fw=1 W0, bypass+coh, cc=P0) */
   struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)value_bytes),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   if (with_avail) {
      /* Drain W1 (st) before sh_to_i0 sets W1 (hardware rule: wait != set). */
      struct pco_volcanic_ctrl nop_w1 = {
         .op = PCO_VOLCANIC_CTRL_NOP,
         .fence_wait = 2U,
      };
      off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

      /* Load sh7 (1U) -> i0 -> r4, and r5 = 0 for 64-bit. */
      off += pvr_volcanic_encode_sh_to_i0(out + off, 7U, 0U);
      struct pco_volcanic_bit copy_one = {
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = PCO_VOLCANIC_SF_0,
         .fence_wait = 2U,
         .mask_en = false,
         .tst_op0 = 2U,
         .src_sel = 2U,
         .sft2_mode = 0U,
         .lut = 0xccccU,
         .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      };
      off += pco_volcanic_encode_bit(&copy_one, out + off);
      if (value_bytes == 8U) {
         struct pco_volcanic_bit zero_hi = {
            .cc = PCO_VOLCANIC_CC_P0,
            .sf = PCO_VOLCANIC_SF_0,
            .fence_wait = 0U,
            .mask_en = false,
            .tst_op0 = 2U,
            .src_sel = 2U,
            .sft2_mode = 0U,
            .lut = 0x0000U,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 5),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         };
         off += pco_volcanic_encode_bit(&zero_hi, out + off);
      }

      /* DMA.ST [sh10:sh11 + r1] <- r4[..r5] (W1, fw=1 W0, bypass+coh, cc=P0) */
      struct pco_volcanic_dma st_avail = {
         .op = PCO_VOLCANIC_DMA_ST,
         .cc = PCO_VOLCANIC_CC_P0,
         .sf = 5U,
         .fence_set = 0U,
         .fence_wait = 1U,
         .cache_bypass = true,
         .cache_coherent = true,
         .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4),
         .index = pco_vreg_none(),
         .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 10),
         .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
         .dst = pco_vreg_none(),
         .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)value_bytes),
         .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
         .aux_state = pco_vreg_none(),
      };
      off += pco_volcanic_encode_dma(&st_avail, out + off);
   }

   struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 80U);
   return off;
}

static unsigned pvr_volcanic_encode_copy_i0(uint32_t *out, uint16_t dst_temp)
{
   struct pco_volcanic_bit copy_i0 = {
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .mask_en = false,
      .tst_op0 = 2U,
      .src_sel = 2U,
      .sft2_mode = 0U,
      .lut = 0xccccU,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, dst_temp),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   };
   return pco_volcanic_encode_bit(&copy_i0, out);
}

static unsigned
pvr_volcanic_build_pack_indexed_indirect_usc(bool use_cs_wgid,
                                             uint32_t out[static 128])
{
   /* SH layout (14 dw, 1 common block):
    *   sh0:sh1 = src_va (5-dw VkDrawIndexedIndirectCommand array),
    *   sh2     = draw_count (N, 1..65536),
    *   sh3     = src_stride (bytes, >= 20, 4B-aligned),
    *   sh4:sh5 = spill_va,
    *   sh6     = wgid_spill_stride,
    *   sh7     = ibo_type (VOLCANIC_DCE_INDEX_TYPE_*),
    *   sh8:sh9 = dst_va (9-dw packed record array),
    *   sh10    = ibo_va_lo,
    *   sh11    = ibo_va_hi,
    *   sh12    = ibo_size (uint32_t),
    *   sh13    = 36U (dst stride bytes).
    * Temps (12): r0 = gid, r1 = byte_off,
    *             r2..r5 = {ibo_va_lo, ibo_va_hi, ibo_size, ibo_type},
    *             r6..r10 = {d0, d1, d2, d3, d4}.
    */
   unsigned off =
      pvr_volcanic_build_wgid_tid_prefix(out, 2U, use_cs_wgid, false);

   /* Drain W1 from prefix cmp before sh_to_i0 sets W1 (wait != set). */
   struct pco_volcanic_ctrl nop_w1 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w1, out + off);

   /* r1 = r0 * sh3 (src_stride) via INTERNAL0. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 3U, 0U);
   struct pco_volcanic_int mul_i0 = {
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 2U,
      .res_fmt = PCO_VOLCANIC_INT_ALU_MUL,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_INTERNAL, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U8,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
   };
   off += pco_volcanic_encode_int(&mul_i0, out + off);

   /* Drain W0 before D0 DMA.LD (prevents Error 395). */
   struct pco_volcanic_ctrl nop_w0 = {
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 1U,
   };
   off += pco_volcanic_encode_ctrl(&nop_w0, out + off);

   /* DMA.LD r6[..r10] <- [sh0:sh1 + r1] (20B, D0, fset=1, fw=0, bypass+coh). */
   struct pco_volcanic_dma ld = {
      .op = PCO_VOLCANIC_DMA_LD,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 1U,
      .fence_set = 1U,
      .fence_wait = 0U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg_none(),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 6),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 20U),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&ld, out + off);

   /* Populate header r2..r5 = {ibo_va_lo, ibo_va_hi, ibo_size, ibo_type}. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 10U, 0U);
   off += pvr_volcanic_encode_copy_i0(out + off, 2U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 11U, 1U);
   off += pvr_volcanic_encode_copy_i0(out + off, 3U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 12U, 1U);
   off += pvr_volcanic_encode_copy_i0(out + off, 4U);
   off += pvr_volcanic_encode_sh_to_i0(out + off, 7U, 1U);
   off += pvr_volcanic_encode_copy_i0(out + off, 5U);

   /* r1 = r0 * sh13 (36B dst stride) via INTERNAL0. */
   off += pvr_volcanic_encode_sh_to_i0(out + off, 13U, 1U);
   off += pco_volcanic_encode_int(&mul_i0, out + off);

   /* DMA.ST [sh8:sh9 + r1] <- r2[..r10] (36B, W1, fset=0, fw=1, bypass+coh). */
   struct pco_volcanic_dma st = {
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = PCO_VOLCANIC_CC_P0,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = true,
      .cache_coherent = true,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 8),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 36U),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
      .aux_state = pco_vreg_none(),
   };
   off += pco_volcanic_encode_dma(&st, out + off);

   struct pco_volcanic_ctrl end = {
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = 2U,
   };
   off += pco_volcanic_encode_ctrl(&end, out + off);
   assert(off <= 128U);
   return off;
}

VkResult pvr_volcanic_init_transfer_programs(struct pvr_device *device)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const uint32_t cdm_csf = PVR_GET_FEATURE_VALUE(dev_info,
                                                  cdm_control_stream_format,
                                                  5U);
   const bool use_cs_wgid = cdm_csf < 5U;
   const uint32_t cache_line_size = pvr_get_slc_cache_line_size(dev_info);

   static const struct {
      enum pvr_volcanic_transfer_prog_kind kind;
      uint32_t elem_bytes;
      bool is_3d;
      bool is_fill;
      bool is_occ;
      bool with_avail;
      bool is_pack_idx_ind;
      uint32_t usc_temps;
   } specs[PVR_VOLCANIC_XFER_PROG_COUNT] = {
      { PVR_VOLCANIC_XFER_PROG_COPY_1D_1B, 1U, false, false, false, false, false, 4U },
      { PVR_VOLCANIC_XFER_PROG_COPY_1D_4B, 4U, false, false, false, false, false, 4U },
      { PVR_VOLCANIC_XFER_PROG_COPY_1D_16B, 16U, false, false, false, false, false, 6U },
      { PVR_VOLCANIC_XFER_PROG_COPY_1D_128B, PVR_VOLCANIC_COPY_BURST_BYTES, false, false, false, false, false, 34U },
      { PVR_VOLCANIC_XFER_PROG_COPY_3D_1B, 1U, true, false, false, false, false, 6U },
      { PVR_VOLCANIC_XFER_PROG_COPY_3D_4B, 4U, true, false, false, false, false, 6U },
      { PVR_VOLCANIC_XFER_PROG_COPY_3D_16B, 16U, true, false, false, false, false, 8U },
      { PVR_VOLCANIC_XFER_PROG_COPY_3D_128B, PVR_VOLCANIC_COPY_BURST_BYTES, true, false, false, false, false, 36U },
      { PVR_VOLCANIC_XFER_PROG_FILL_1D_4B, 4U, false, true, false, false, false, 4U },
      { PVR_VOLCANIC_XFER_PROG_FILL_1D_128B, PVR_VOLCANIC_COPY_BURST_BYTES, false, true, false, false, false, 34U },
      { PVR_VOLCANIC_XFER_PROG_COPY_OCC_32, 4U, false, false, true, false, false, 4U },
      { PVR_VOLCANIC_XFER_PROG_COPY_OCC_64, 8U, false, false, true, false, false, 4U },
      { PVR_VOLCANIC_XFER_PROG_COPY_OCC_32_AVAIL, 4U, false, false, true, true, false, 6U },
      { PVR_VOLCANIC_XFER_PROG_COPY_OCC_64_AVAIL, 8U, false, false, true, true, false, 6U },
      { PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND, 0U, false, false, false, false, true, 12U },
   };

   for (unsigned i = 0U; i < ARRAY_SIZE(specs); i++) {
      uint32_t usc[192];
      unsigned usc_words = 0U;
      if (specs[i].is_pack_idx_ind) {
         usc_words = pvr_volcanic_build_pack_indexed_indirect_usc(use_cs_wgid,
                                                                  usc);
      } else if (specs[i].is_occ) {
         usc_words = pvr_volcanic_build_occlusion_copy_usc(specs[i].elem_bytes,
                                                           specs[i].with_avail,
                                                           use_cs_wgid,
                                                           usc);
      } else if (specs[i].is_fill) {
         usc_words =
            specs[i].elem_bytes == PVR_VOLCANIC_COPY_BURST_BYTES
               ? pvr_volcanic_build_fill_buffer_128b_usc(use_cs_wgid, usc)
               : pvr_volcanic_build_fill_buffer_usc(use_cs_wgid, usc);
      } else if (specs[i].is_3d) {
         if (specs[i].elem_bytes == PVR_VOLCANIC_COPY_BURST_BYTES) {
            usc_words = pvr_volcanic_build_strided_burst_copy_usc(use_cs_wgid,
                                                                  usc);
         } else {
            usc_words = pvr_volcanic_build_strided_copy_usc(specs[i].elem_bytes,
                                                            use_cs_wgid,
                                                            usc);
         }
      } else if (specs[i].elem_bytes == PVR_VOLCANIC_COPY_BURST_BYTES) {
         usc_words = pvr_volcanic_build_burst_copy_usc(use_cs_wgid, usc);
      } else {
         usc_words = pvr_volcanic_build_linear_copy_usc(specs[i].elem_bytes,
                                                        use_cs_wgid,
                                                        usc);
      }

      struct pvr_volcanic_transfer_prog *prog =
         &device->volcanic.xfer_progs[specs[i].kind];
      VkResult result = pvr_gpu_upload_usc(device,
                                           usc,
                                           usc_words * sizeof(uint32_t),
                                           cache_line_size,
                                           &prog->usc_bo);
      if (result != VK_SUCCESS)
         return result;

      struct pvr_volcanic_compute_pds_info pds_info = {
         .has_local_id = true,
         .local_id_reg = 0U,
         .has_workgroup_id = true,
         .workgroup_id_reg = 0U,
         .wgid_comps = 3U,
         .wgid_dest = (cdm_csf < 5U) ? 3U
                                     : VOLCANIC_PDSINST_DOUTD_DEST_UNIFIED_STORE,
      };
      struct pvr_suballoc_bo *coeff = NULL;
      if (!specs[i].is_3d && device->usc_compute_wgid_x_coeff_bo) {
         coeff = device->usc_compute_wgid_x_coeff_bo;
         pds_info.wgid_comps = 1U;
      } else {
         coeff = device->usc_compute_wgid_coeff_bo;
      }
      if (coeff) {
         pds_info.has_coeff_update = true;
         pvr_dev_addr_t coeff_exec = PVR_DEV_ADDR(
            coeff->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
         pds_info.coeff_doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
            dev_info, coeff_exec, 2U, false, false);
      }

      pvr_dev_addr_t usc_exec = PVR_DEV_ADDR(
         prog->usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
      pds_info.doutu_src0 = pvr_volcanic_pack_pds_doutu_src0_for_dev(
         dev_info, usc_exec, specs[i].usc_temps, false, false);

      struct pvr_volcanic_compute_pds_prog pds_prog = { 0 };
      pvr_volcanic_emit_compute_pds(&pds_info, &pds_prog);

      result = pvr_gpu_upload_pds(device,
                                  pds_prog.data,
                                  pds_prog.data_size_dw,
                                  16U,
                                  pds_prog.code,
                                  pds_prog.code_size_dw,
                                  16U,
                                  16U,
                                  &prog->pds_primary);
      if (result != VK_SUCCESS)
         return result;

      prog->pds_data_size_dw = pds_prog.data_size_dw;
      prog->pds_temps = pds_prog.temps_used;
      prog->usc_temps = specs[i].usc_temps;
   }

   return VK_SUCCESS;
}

bool
pvr_volcanic_gpu_transfer_enabled(const struct pvr_device *device)
{
   if (device->volcanic.cpu_transfer)
      return false;
   const bool use_cs_wgid =
      PVR_GET_FEATURE_VALUE(&device->pdevice->dev_info,
                            cdm_control_stream_format,
                            5U) < 5U;
   if (!use_cs_wgid &&
       (!device->compute_local_mem_spill_bo ||
        !device->usc_compute_wgid_coeff_bo))
      return false;
   return device->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_COPY_1D_4B].usc_bo !=
          NULL;
}

static bool pvr_volcanic_ranges_overlap(uint64_t a_start,
                                        uint64_t a_len,
                                        uint64_t b_start,
                                        uint64_t b_len)
{
   if (a_len == 0U || b_len == 0U)
      return false;
   const uint64_t a_end = a_start + a_len;
   const uint64_t b_end = b_start + b_len;
   if (a_end < a_start || b_end < b_start)
      return true;
   return a_start < b_end && b_start < a_end;
}

static uint32_t
pvr_volcanic_xfer_prog_prof_hash(enum pvr_volcanic_transfer_prog_kind prog_kind)
{
   switch (prog_kind) {
   case PVR_VOLCANIC_XFER_PROG_COPY_1D_1B:
      return PVR_KICK_HASH_COPY_1D_1B;
   case PVR_VOLCANIC_XFER_PROG_COPY_1D_4B:
      return PVR_KICK_HASH_COPY_1D_4B;
   case PVR_VOLCANIC_XFER_PROG_COPY_1D_16B:
      return PVR_KICK_HASH_COPY_1D_16B;
   case PVR_VOLCANIC_XFER_PROG_COPY_1D_128B:
      return PVR_KICK_HASH_COPY_1D_128B;
   case PVR_VOLCANIC_XFER_PROG_COPY_3D_1B:
      return PVR_KICK_HASH_COPY_3D_1B;
   case PVR_VOLCANIC_XFER_PROG_COPY_3D_4B:
      return PVR_KICK_HASH_COPY_3D_4B;
   case PVR_VOLCANIC_XFER_PROG_COPY_3D_16B:
      return PVR_KICK_HASH_COPY_3D_16B;
   case PVR_VOLCANIC_XFER_PROG_COPY_3D_128B:
      return PVR_KICK_HASH_COPY_3D_128B;
   case PVR_VOLCANIC_XFER_PROG_FILL_1D_4B:
   case PVR_VOLCANIC_XFER_PROG_FILL_1D_128B:
      return PVR_KICK_HASH_FILL_1D_4B;
   case PVR_VOLCANIC_XFER_PROG_COPY_OCC_32:
      return PVR_KICK_HASH_COPY_OCC_32;
   case PVR_VOLCANIC_XFER_PROG_COPY_OCC_64:
      return PVR_KICK_HASH_COPY_OCC_64;
   case PVR_VOLCANIC_XFER_PROG_COPY_OCC_32_AVAIL:
      return PVR_KICK_HASH_COPY_OCC_32_AVAIL;
   case PVR_VOLCANIC_XFER_PROG_COPY_OCC_64_AVAIL:
      return PVR_KICK_HASH_COPY_OCC_64_AVAIL;
   case PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND:
      return PVR_KICK_HASH_PACK_IDX_IND;
   default:
      return 0U;
   }
}

static VkResult pvr_volcanic_emit_cached_transfer_dispatch_sub(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   enum pvr_volcanic_transfer_prog_kind prog_kind,
   const uint32_t *sh_img,
   uint32_t sh_dwords,
   uint32_t group_count_x,
   uint32_t group_count_y,
   uint32_t group_count_z)
{
   struct pvr_device *device = cmd_buffer->device;
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const struct pvr_volcanic_transfer_prog *prog =
      &device->volcanic.xfer_progs[prog_kind];

   /* Prior dispatches in this CDM stream must finish before their shared regs are
    * overwritten. Copies which don't depend on each other need no more than that.
    */
   const bool wait_on_usc = can_wait_on_usc(device, sub_cmd);
   if (!wait_on_usc)
      pvr_volcanic_emit_cdm_fence(cmd_buffer, sub_cmd);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   /* 1. Upload shared registers via single DOUTD kick. */
   pvr_dev_addr_t sh_addr;
   uint32_t *upload = pvr_volcanic_alloc_shared_regs(cmd_buffer, sh_dwords, &sh_addr);
   if (!upload)
      return cmd_buffer->status;
   memcpy(upload, sh_img, sh_dwords * sizeof(*upload));

   uint32_t sh_code[2] = { 0 };
   uint32_t sh_data[4] = { 0 };
   uint64_t doutd_src0 = 0U;
   uint32_t doutd_src1 = 0U;
   pvr_volcanic_pack_pds_doutd_dma(0U,
                                   sh_dwords,
                                   sh_addr,
                                   VOLCANIC_PDSINST_DOUTD_DEST_COMMON_STORE,
                                   true,
                                   &doutd_src0,
                                   &doutd_src1);
   sh_data[0] = (uint32_t)(doutd_src0 & 0xffffffffU);
   sh_data[1] = (uint32_t)(doutd_src0 >> 32);
   sh_data[2] = doutd_src1;
   sh_code[0] = pvr_volcanic_pack_pds_inst_doutd(false, true, 0U, 2U);
   sh_code[1] = pvr_volcanic_pack_pds_inst_halt(false);

   uint32_t sh_data_offset = 0U;
   uint32_t sh_code_offset = 0U;
   if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                    sh_data,
                                    4U,
                                    sh_code,
                                    2U,
                                    &sh_data_offset,
                                    &sh_code_offset))
      return cmd_buffer->status;

   struct pvr_volcanic_cdm_kernel_info sh_info = {
      .use_ext_block_type = false,
      .pds_seq_dep = false,
      .usc_unified_size = 0U,
      .pds_temp_size = 0U,
      .pds_data_size = 1U,
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ALL,
      .pds_data_addr = PVR_DEV_ADDR(sh_data_offset),
      .pds_code_addr = PVR_DEV_ADDR(sh_code_offset),
      .sd_type = wait_on_usc ? VOLCANIC_CDMCTRL_SD_TYPE_USC
                             : VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = true,
      .max_instances = 1U,
      .usc_common_size = DIV_ROUND_UP(sh_dwords, 16U),
      .workgroup_size_x = 1U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint32_t *dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&sh_info, dwords);
      sub_cmd->num_shared_regs = MAX2(sub_cmd->num_shared_regs, sh_dwords);
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
   if (cmd_buffer->status != VK_SUCCESS)
      return cmd_buffer->status;

   /* 2. Emit primary kernel kick referencing the device-cached USC + PDS. */
   const struct pvr_volcanic_cdm_kernel_info kinfo = {
      .use_ext_block_type = false,
      .pds_seq_dep = false,
      .wg_mode = 1U,
      .usc_unified_size = 2U, /* vtxins >= 4 for 3-dw WorkGroupID DOUTW */
      .pds_temp_size = DIV_ROUND_UP(prog->pds_temps, 4U),
      .pds_data_size = DIV_ROUND_UP(prog->pds_data_size_dw, 4U),
      .usc_target = VOLCANIC_CDMCTRL_USC_TARGET_ANY,
      .pds_data_addr = PVR_DEV_ADDR(prog->pds_primary.data_offset),
      .pds_code_addr = PVR_DEV_ADDR(prog->pds_primary.code_offset),
      .sd_type = VOLCANIC_CDMCTRL_SD_TYPE_NONE,
      .usc_common_shared = false,
      .workgroup_x = group_count_x - 1U,
      .workgroup_y = group_count_y - 1U,
      .workgroup_z = group_count_z - 1U,
      .max_instances = volcanic_get_max_instances_per_task(dev_info),
      .event_type = 2U,
      .usc_common_size = 1U,
      .workgroup_size_x = 128U,
      .workgroup_size_y = 1U,
      .workgroup_size_z = 1U,
   };

   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   dwords = pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, 8U);
   if (dwords) {
      pvr_volcanic_pack_cdm_kernel(&kinfo, dwords);
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] transfer dispatch prog=%u pds_code_off=0x%" PRIx64
                 " groups=%ux%ux%u temps=%u\n",
                 (unsigned)prog_kind,
                 kinfo.pds_code_addr.addr,
                 group_count_x,
                 group_count_y,
                 group_count_z,
                 prog->usc_temps);
      }
      if (pvr_volcanic_prof_enabled(device)) {
         uint32_t origin = cmd_buffer->prof_origin;
         if (prog_kind == PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND)
            origin = PVR_KICK_ORIGIN_OTHER;
         pvr_volcanic_prof_dispatch(sub_cmd,
                                    origin ? origin : PVR_KICK_ORIGIN_BUF,
                                    pvr_volcanic_xfer_prog_prof_hash(prog_kind));
      }
      sub_cmd->dispatch_count++;
      if (sub_cmd == cmd_buffer->current_sub_cmd)
         pvr_volcanic_consume_compute_wait_lanes(cmd_buffer, sub_cmd);
      if (prog_kind != PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND) {
         sub_cmd->has_transfer_dispatch = true;
         if (prog_kind == PVR_VOLCANIC_XFER_PROG_COPY_OCC_32 ||
             prog_kind == PVR_VOLCANIC_XFER_PROG_COPY_OCC_64 ||
             prog_kind == PVR_VOLCANIC_XFER_PROG_COPY_OCC_32_AVAIL ||
             prog_kind == PVR_VOLCANIC_XFER_PROG_COPY_OCC_64_AVAIL ||
             cmd_buffer->syncing_fbcdc_shadows)
            sub_cmd->has_internal_transfer_dispatch = true;
      }
      sub_cmd->last_was_fence = false;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

   return cmd_buffer->status;
}

static VkResult pvr_volcanic_emit_cached_transfer_dispatch(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   enum pvr_volcanic_transfer_prog_kind prog_kind,
   const uint32_t *sh_img,
   uint32_t sh_dwords,
   uint32_t group_count_x,
   uint32_t group_count_y,
   uint32_t group_count_z)
{
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_COMPUTE);
   if (!sub_cmd)
      return cmd_buffer->status;
   return pvr_volcanic_emit_cached_transfer_dispatch_sub(cmd_buffer,
                                                         sub_cmd,
                                                         prog_kind,
                                                         sh_img,
                                                         sh_dwords,
                                                         group_count_x,
                                                         group_count_y,
                                                         group_count_z);
}

static VkResult pvr_volcanic_emit_gpu_linear_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va,
   uint64_t dst_va,
   uint64_t size)
{
   if (size == 0U || src_va == dst_va)
      return VK_SUCCESS;

   struct pvr_device *device = cmd_buffer->device;
   const uint64_t spill_va = device->compute_local_mem_spill_bo
      ? device->compute_local_mem_spill_bo->vma->dev_addr.addr
      : 0ULL;

   enum pvr_volcanic_transfer_prog_kind prog_kind;
   uint32_t elem_bytes;
   if (((src_va | dst_va | size) & 3ULL) == 0ULL &&
       size >= PVR_VOLCANIC_COPY_BURST_BYTES) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_1D_128B;
      elem_bytes = PVR_VOLCANIC_COPY_BURST_BYTES;
   } else if (((src_va | dst_va | size) & 15ULL) == 0ULL) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_1D_16B;
      elem_bytes = 16U;
   } else if (((src_va | dst_va | size) & 3ULL) == 0ULL) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_1D_4B;
      elem_bytes = 4U;
   } else {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_1D_1B;
      elem_bytes = 1U;
   }

   const uint64_t max_bytes = (uint64_t)65535U * 128U * elem_bytes;
   uint64_t byte_cursor = 0U;

   while (byte_cursor < size) {
      const uint64_t remaining = size - byte_cursor;
      uint64_t chunk_bytes = MIN2(remaining, max_bytes);
      /* Leave at least one whole element for the next dispatch. */
      if (remaining > chunk_bytes && remaining - chunk_bytes < elem_bytes)
         chunk_bytes -= elem_bytes;
      const uint32_t chunk_elems =
         (uint32_t)DIV_ROUND_UP(chunk_bytes, elem_bytes);
      const uint64_t c_src = src_va + byte_cursor;
      const uint64_t c_dst = dst_va + byte_cursor;
      const uint32_t sh_img[10] = {
         (uint32_t)(c_src & 0xffffffffULL),
         (uint32_t)(c_src >> 32),
         chunk_elems,
         (uint32_t)(chunk_bytes - elem_bytes),
         (uint32_t)(spill_va & 0xffffffffULL),
         (uint32_t)(spill_va >> 32),
         device->volcanic.wgid_spill_stride,
         0U,
         (uint32_t)(c_dst & 0xffffffffULL),
         (uint32_t)(c_dst >> 32),
      };

      const uint32_t groups = DIV_ROUND_UP(chunk_elems, 128U);
      VkResult res = pvr_volcanic_emit_cached_transfer_dispatch(
         cmd_buffer, prog_kind, sh_img, ARRAY_SIZE(sh_img), groups, 1U, 1U);
      if (res != VK_SUCCESS)
         return res;

      byte_cursor += chunk_bytes;
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_emit_gpu_occlusion_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va,
   uint64_t dst_va,
   uint32_t query_count,
   VkDeviceSize dst_stride,
   bool is_64bit,
   bool with_avail)
{
   if (query_count == 0U)
      return VK_SUCCESS;

   struct pvr_device *device = cmd_buffer->device;
   const uint32_t value_bytes = is_64bit ? 8U : 4U;
   const uint64_t spill_va = device->compute_local_mem_spill_bo
      ? device->compute_local_mem_spill_bo->vma->dev_addr.addr
      : 0ULL;
   enum pvr_volcanic_transfer_prog_kind prog_kind;
   if (is_64bit) {
      prog_kind = with_avail ? PVR_VOLCANIC_XFER_PROG_COPY_OCC_64_AVAIL
                             : PVR_VOLCANIC_XFER_PROG_COPY_OCC_64;
   } else {
      prog_kind = with_avail ? PVR_VOLCANIC_XFER_PROG_COPY_OCC_32_AVAIL
                             : PVR_VOLCANIC_XFER_PROG_COPY_OCC_32;
   }

   const uint32_t max_elems = 65535U * 128U;
   uint32_t remaining = query_count;
   uint32_t query_cursor = 0U;

   while (remaining > 0U) {
      const uint32_t chunk = MIN2(remaining, max_elems);
      const uint64_t c_src = src_va + (uint64_t)query_cursor * sizeof(uint64_t);
      const uint64_t c_dst = dst_va + (uint64_t)query_cursor * dst_stride;
      const uint64_t c_avail = c_dst + value_bytes;
      const uint32_t sh_img[12] = {
         (uint32_t)(c_src & 0xffffffffULL),
         (uint32_t)(c_src >> 32),
         chunk,
         (uint32_t)dst_stride,
         (uint32_t)(spill_va & 0xffffffffULL),
         (uint32_t)(spill_va >> 32),
         device->volcanic.wgid_spill_stride,
         1U,
         (uint32_t)(c_dst & 0xffffffffULL),
         (uint32_t)(c_dst >> 32),
         (uint32_t)(c_avail & 0xffffffffULL),
         (uint32_t)(c_avail >> 32),
      };

      const uint32_t groups = DIV_ROUND_UP(chunk, 128U);
      VkResult res = pvr_volcanic_emit_cached_transfer_dispatch(
         cmd_buffer, prog_kind, sh_img, ARRAY_SIZE(sh_img), groups, 1U, 1U);
      if (res != VK_SUCCESS)
         return res;

      remaining -= chunk;
      query_cursor += chunk;
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_run_internal_transfer_sub(
   struct pvr_device *device,
   struct pvr_queue *queue_opt,
   bool is_fill,
   uint64_t src_va,
   uint64_t dst_va,
   uint64_t size,
   uint32_t fill_data)
{
   if (size == 0U)
      return VK_SUCCESS;

   if (!pvr_volcanic_gpu_transfer_enabled(device))
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   struct pvr_volcanic_sub_cmd sub = {
      .type = PVR_SUB_CMD_TYPE_COMPUTE,
      .has_internal_transfer_dispatch = true,
      .transfer_ops = UTIL_DYNARRAY_INIT,
      .shmem_patches = UTIL_DYNARRAY_INIT,
      .indirect_draws = UTIL_DYNARRAY_INIT,
      .query_ops = UTIL_DYNARRAY_INIT,
      .pre_timestamp_ops = UTIL_DYNARRAY_INIT,
      .post_timestamp_ops = UTIL_DYNARRAY_INIT,
      .tess_resets = UTIL_DYNARRAY_INIT,
      .tess_batch_ops = UTIL_DYNARRAY_INIT,
   };
   pvr_csb_init(device, PVR_CMD_STREAM_TYPE_COMPUTE, &sub.control_stream);

   struct pvr_volcanic_cmd_buffer helper = {
      .device = device,
      .current_sub_cmd = &sub,
      .status = VK_SUCCESS,
   };
   list_inithead(&helper.bo_list);
   list_inithead(&helper.suballoc_bo_list);
   list_inithead(&helper.free_csb_bos);
   list_inithead(&helper.sub_cmds);
   list_inithead(&helper.free_sub_cmds);

   VkResult res = is_fill
      ? pvr_volcanic_emit_gpu_fill_buffer(&helper, dst_va, size, fill_data)
      : pvr_volcanic_emit_gpu_linear_copy(&helper, src_va, dst_va, size);
   if (res == VK_SUCCESS)
      res = helper.status;
   if (res == VK_SUCCESS)
      res = pvr_volcanic_terminate_compute(&sub.control_stream, false);
   if (res == VK_SUCCESS)
      res = pvr_volcanic_run_internal_compute(device, queue_opt, &sub);

   const bool unquiesced =
      device->ws->compute_teardown_unquiesced ||
      p_atomic_read(&device->volcanic_unquiesced_loss) ||
      vk_device_is_lost_no_report(&device->vk);

   if (res == VK_SUCCESS || !unquiesced) {
      list_for_each_entry_safe (struct pvr_suballoc_bo, suballoc_bo,
                                &helper.suballoc_bo_list, link) {
         list_del(&suballoc_bo->link);
         pvr_bo_suballoc_free(suballoc_bo);
      }
      list_for_each_entry_safe (struct pvr_bo, bo, &helper.bo_list, link) {
         list_del(&bo->link);
         pvr_bo_free(device, bo);
      }
      list_for_each_entry_safe (struct pvr_bo, bo, &helper.free_csb_bos, link) {
         list_del(&bo->link);
         pvr_bo_free(device, bo);
      }
   } else {
      simple_mtx_lock(&device->rs_mtx);
      list_splicetail(&helper.bo_list, &device->volcanic_deferred_bos);
      list_splicetail(&helper.free_csb_bos, &device->volcanic_deferred_bos);
      list_splicetail(&helper.suballoc_bo_list,
                      &device->volcanic_deferred_suballoc_bos);
      simple_mtx_unlock(&device->rs_mtx);
   }

   pvr_csb_finish(&sub.control_stream);
   return res;
}

VkResult pvr_volcanic_gpu_copy_range(struct pvr_device *device,
                                     struct pvr_queue *queue_opt,
                                     uint64_t src_va,
                                     uint64_t dst_va,
                                     uint64_t size)
{
   return pvr_volcanic_run_internal_transfer_sub(
      device, queue_opt, false, src_va, dst_va, size, 0U);
}

VkResult pvr_volcanic_gpu_fill_range(struct pvr_device *device,
                                     struct pvr_queue *queue_opt,
                                     uint64_t dst_va,
                                     uint64_t size,
                                     uint32_t data)
{
   assert((dst_va & 3ULL) == 0ULL && (size & 3ULL) == 0ULL);
   return pvr_volcanic_run_internal_transfer_sub(
      device, queue_opt, true, 0ULL, dst_va, size, data);
}

VkResult pvr_volcanic_bo_cpu_view_map(struct pvr_device *device,
                                      struct pvr_queue *queue_opt,
                                      struct pvr_winsys_bo *bo,
                                      uint64_t dev_addr,
                                      uint64_t bo_offset,
                                      uint64_t size,
                                      bool write,
                                      bool preserve_existing,
                                      struct pvr_volcanic_bo_cpu_view *view)
{
   const bool read = !write || preserve_existing;
   *view = (struct pvr_volcanic_bo_cpu_view){
      .dev_addr = dev_addr,
      .size = size,
      .read = read,
      .write = write,
   };

   if (size == 0U)
      return VK_SUCCESS;

   if (bo->cpu_accessible) {
      const struct pvr_winsys_ops *ops = bo->ws->ops;
      VkResult result = ops->buffer_map(bo, NULL);
      if (result != VK_SUCCESS)
         return result;

      if (ops->buffer_cpu_sync) {
         result = ops->buffer_cpu_sync(bo, true, read, write);
         if (result != VK_SUCCESS) {
            ops->buffer_unmap(bo, false);
            return result;
         }
      }

      view->bo = bo;
      view->data = (uint8_t *)bo->map + bo_offset;
      return VK_SUCCESS;
   }

   if (!pvr_volcanic_gpu_transfer_enabled(device))
      return vk_error(device, VK_ERROR_MEMORY_MAP_FAILED);

   struct pvr_bo *staging = NULL;
   VkResult result = pvr_bo_alloc(device,
                                  device->heaps.general_heap,
                                  size,
                                  16U,
                                  PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                                  &staging);
   if (result != VK_SUCCESS)
      return result;

   if (!write || preserve_existing) {
      result = pvr_volcanic_gpu_copy_range(device,
                                           queue_opt,
                                           dev_addr,
                                           staging->vma->dev_addr.addr,
                                           size);
      if (result != VK_SUCCESS) {
         pvr_bo_free(device, staging);
         return result;
      }
   }

   view->staging_bo = staging;
   view->data = staging->bo->map;
   return VK_SUCCESS;
}

VkResult pvr_volcanic_bo_cpu_view_unmap(struct pvr_device *device,
                                        struct pvr_queue *queue_opt,
                                        struct pvr_volcanic_bo_cpu_view *view,
                                        bool *accepted_out)
{
   if (view->bo) {
      const struct pvr_winsys_ops *ops = view->bo->ws->ops;
#if defined(__aarch64__)
      if (view->write)
         __asm__ volatile("dsb ish" ::: "memory");
#endif
      VkResult sync = VK_SUCCESS;
      if (ops->buffer_cpu_sync)
         sync = ops->buffer_cpu_sync(view->bo, false, view->read, view->write);
      VkResult result = ops->buffer_unmap(view->bo, false);
      view->bo = NULL;
      view->data = NULL;
      VkResult ret = sync != VK_SUCCESS ? sync : result;
      if (ret == VK_SUCCESS && view->write && view->size > 0U && accepted_out)
         *accepted_out = true;
      return ret;
   }

   if (view->staging_bo) {
      VkResult result = VK_SUCCESS;
      if (view->write && view->size > 0U) {
#if defined(__aarch64__)
         __asm__ volatile("dsb ish" ::: "memory");
#endif
         result = pvr_volcanic_gpu_copy_range(device,
                                              queue_opt,
                                              view->staging_bo->vma->dev_addr.addr,
                                              view->dev_addr,
                                              view->size);
         if (result == VK_SUCCESS && accepted_out)
            *accepted_out = true;
      }
      pvr_bo_free(device, view->staging_bo);
      view->staging_bo = NULL;
      view->data = NULL;
      return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_volcanic_emit_gpu_strided_copy(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t src_va,
   uint64_t src_row_pitch,
   uint64_t src_slice_pitch,
   uint64_t dst_va,
   uint64_t dst_row_pitch,
   uint64_t dst_slice_pitch,
   uint64_t row_bytes,
   uint32_t rows,
   uint32_t slices)
{
   if (row_bytes == 0U || rows == 0U || slices == 0U)
      return VK_SUCCESS;

   /* Collapse contiguous layouts into a single 1D copy dispatch. */
   if (rows == 1U && slices == 1U) {
      return pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                               src_va,
                                               dst_va,
                                               row_bytes);
   }
   if (src_row_pitch == row_bytes && dst_row_pitch == row_bytes) {
      const uint64_t slice_bytes = row_bytes * (uint64_t)rows;
      if (slices == 1U) {
         return pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                                  src_va,
                                                  dst_va,
                                                  slice_bytes);
      }
      if (src_slice_pitch == slice_bytes && dst_slice_pitch == slice_bytes) {
         return pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                                  src_va,
                                                  dst_va,
                                                  slice_bytes * (uint64_t)slices);
      }
   }

   struct pvr_device *device = cmd_buffer->device;
   const uint64_t spill_va = device->compute_local_mem_spill_bo
      ? device->compute_local_mem_spill_bo->vma->dev_addr.addr
      : 0ULL;

   const uint64_t pitch_bits =
      (rows > 1U ? (src_row_pitch | dst_row_pitch) : 0ULL) |
      (slices > 1U ? (src_slice_pitch | dst_slice_pitch) : 0ULL);
   const uint64_t align_bits = src_va | dst_va | row_bytes | pitch_bits;

   enum pvr_volcanic_transfer_prog_kind prog_kind;
   uint32_t elem_bytes;
   if ((align_bits & 3ULL) == 0ULL &&
       row_bytes >= PVR_VOLCANIC_COPY_BURST_BYTES) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_3D_128B;
      elem_bytes = PVR_VOLCANIC_COPY_BURST_BYTES;
   } else if ((align_bits & 15ULL) == 0ULL) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_3D_16B;
      elem_bytes = 16U;
   } else if ((align_bits & 3ULL) == 0ULL) {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_3D_4B;
      elem_bytes = 4U;
   } else {
      prog_kind = PVR_VOLCANIC_XFER_PROG_COPY_3D_1B;
      elem_bytes = 1U;
   }

   const uint64_t max_x_bytes = (uint64_t)65535U * 128U * elem_bytes;
   const uint64_t max_row_pitch = MAX2(src_row_pitch, dst_row_pitch);
   const uint64_t max_slice_pitch = MAX2(src_slice_pitch, dst_slice_pitch);
   const bool is_burst = prog_kind == PVR_VOLCANIC_XFER_PROG_COPY_3D_128B;
   const uint32_t sh_dwords = is_burst ? 13U : 12U;

   for (uint64_t x_byte_off = 0U; x_byte_off < row_bytes;) {
      const uint64_t remaining = row_bytes - x_byte_off;
      uint64_t x_bytes = MIN2(remaining, max_x_bytes);
      /* Leave at least one whole element/burst for the next dispatch. */
      if (remaining > x_bytes && remaining - x_bytes < elem_bytes)
         x_bytes -= elem_bytes;
      const uint32_t x_elems = (uint32_t)DIV_ROUND_UP(x_bytes, elem_bytes);
      const uint32_t gx = DIV_ROUND_UP(x_elems, 128U);

      /* Cap rows per dispatch so 32-bit USC byte offsets never overflow. */
      uint32_t max_y = 65535U;
      if (max_row_pitch > 0U) {
         if (x_bytes > UINT32_MAX || max_row_pitch > UINT32_MAX - x_bytes) {
            max_y = 1U;
         } else {
            uint64_t fit = 1U + (UINT32_MAX - x_bytes) / max_row_pitch;
            max_y = (uint32_t)MIN2((uint64_t)max_y, fit);
         }
      }

      for (uint32_t y0 = 0U; y0 < rows;) {
         const uint32_t y_cnt = MIN2(rows - y0, max_y);
         const uint64_t y_span = (uint64_t)(y_cnt - 1U) * max_row_pitch + x_bytes;

         uint32_t max_z = 65535U;
         if (max_slice_pitch > 0U) {
            if (y_span > UINT32_MAX || max_slice_pitch > UINT32_MAX - y_span) {
               max_z = 1U;
            } else {
               uint64_t fit = 1U + (UINT32_MAX - y_span) / max_slice_pitch;
               max_z = (uint32_t)MIN2((uint64_t)max_z, fit);
            }
         }

         for (uint32_t z0 = 0U; z0 < slices;) {
            const uint32_t z_cnt = MIN2(slices - z0, max_z);
            const uint64_t c_src = src_va + (uint64_t)z0 * src_slice_pitch +
                                   (uint64_t)y0 * src_row_pitch + x_byte_off;
            const uint64_t c_dst = dst_va + (uint64_t)z0 * dst_slice_pitch +
                                   (uint64_t)y0 * dst_row_pitch + x_byte_off;
            const uint32_t sh_img[13] = {
               (uint32_t)(c_src & 0xffffffffULL),
               (uint32_t)(c_src >> 32),
               x_elems,
               y_cnt > 1U ? (uint32_t)src_row_pitch : 0U,
               (uint32_t)(spill_va & 0xffffffffULL),
               (uint32_t)(spill_va >> 32),
               device->volcanic.wgid_spill_stride,
               z_cnt > 1U ? (uint32_t)src_slice_pitch : 0U,
               (uint32_t)(c_dst & 0xffffffffULL),
               (uint32_t)(c_dst >> 32),
               y_cnt > 1U ? (uint32_t)dst_row_pitch : 0U,
               z_cnt > 1U ? (uint32_t)dst_slice_pitch : 0U,
               is_burst ? (uint32_t)(x_bytes - elem_bytes) : 0U,
            };

            VkResult res = pvr_volcanic_emit_cached_transfer_dispatch(
               cmd_buffer, prog_kind, sh_img, sh_dwords, gx, y_cnt, z_cnt);
            if (res != VK_SUCCESS)
               return res;

            z0 += z_cnt;
         }
         y0 += y_cnt;
      }
      x_byte_off += x_bytes;
   }

   return VK_SUCCESS;
}

struct pvr_volcanic_linear_image_info {
   uint64_t base_va;
   uint64_t base_bo_offset;
   VkExtent3D extent;
   uint32_t layers;
   unsigned bw;
   unsigned bh;
   unsigned bytes;
   uint64_t row_pitch;
   uint64_t depth_pitch;
   uint64_t layer_pitch;
   uint64_t sample_pitch;
};

static bool pvr_volcanic_range_fits(uint64_t offset, uint64_t len, uint64_t size)
{
   return offset <= size && len <= size - offset;
}

static bool pvr_volcanic_linear_image_surface(
   const struct pvr_image *image,
   const VkImageSubresourceLayers *sub,
   struct pvr_volcanic_linear_image_info *info)
{
   if (!image || !sub || image->memlayout != PVR_MEMLAYOUT_LINEAR ||
       !image->vma || !image->vma->bo ||
       image->dev_addr.addr == PVR_DEV_ADDR_INVALID.addr ||
       image->vma->bo_offset > image->vma->bo->size)
      return false;

   const bool packed_ds =
      image->vk.aspects ==
      (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
   const bool whole_ds = packed_ds && sub->aspectMask == image->vk.aspects;
   if (packed_ds && !whole_ds)
      return false;

   if (sub->mipLevel >= image->vk.mip_levels ||
       sub->mipLevel >= ARRAY_SIZE(image->planes[0].mip_levels) ||
       !(sub->aspectMask & image->vk.aspects) ||
       (!whole_ds && !util_is_power_of_two_nonzero(sub->aspectMask)))
      return false;

   const uint32_t layers =
      sub->baseArrayLayer < image->vk.array_layers
         ? MIN2(sub->layerCount, image->vk.array_layers - sub->baseArrayLayer)
         : 0U;
   if (layers == 0U)
      return false;

   const struct pvr_image_plane *plane =
      pvr_plane_from_aspect_const(image, sub->aspectMask);
   const unsigned plane_idx = (unsigned)(plane - image->planes);
   const VkFormat fmt = vk_format_get_plane_format(image->vk.format, plane_idx);
   if (vk_format_to_pipe_format(fmt) == PIPE_FORMAT_NONE)
      return false;

   const unsigned bw = vk_format_get_blockwidth(fmt);
   const unsigned bh = vk_format_get_blockheight(fmt);
   const unsigned bytes = vk_format_get_blocksize(fmt);
   if (!bw || !bh || !bytes)
      return false;

   VkExtent3D extent = vk_image_mip_level_extent(&image->vk, sub->mipLevel);
   extent.width =
      DIV_ROUND_UP((uint64_t)vk_format_get_plane_width(image->vk.format,
                                                       plane_idx,
                                                       extent.width),
                   bw);
   extent.height =
      DIV_ROUND_UP((uint64_t)vk_format_get_plane_height(image->vk.format,
                                                        plane_idx,
                                                        extent.height),
                   bh);

   const VkImageSubresource resource = {
      sub->aspectMask,
      sub->mipLevel,
      sub->baseArrayLayer,
   };
   VkSubresourceLayout layout;
   pvr_get_image_subresource_layout(image, &resource, &layout);

   const uint64_t map_size =
      MIN2(image->vma->bo->size - image->vma->bo_offset, image->total_size);
   const uint64_t sample_pitch = layout.size / image->vk.samples;
   if (!pvr_volcanic_range_fits(layout.offset, layout.size, map_size) ||
       !layout.arrayPitch || layout.size > layout.arrayPitch ||
       layers - 1U > (map_size - layout.offset - layout.size) / layout.arrayPitch ||
       (uint64_t)extent.width * bytes > layout.rowPitch || !layout.rowPitch ||
       extent.height > layout.depthPitch / layout.rowPitch ||
       !layout.depthPitch || extent.depth > sample_pitch / layout.depthPitch)
      return false;

   info->base_va = image->dev_addr.addr + layout.offset;
   info->base_bo_offset = image->vma->bo_offset + layout.offset;
   info->extent = extent;
   info->layers = layers;
   info->bw = bw;
   info->bh = bh;
   info->bytes = bytes;
   info->row_pitch = layout.rowPitch;
   info->depth_pitch = layout.depthPitch;
   info->layer_pitch = layout.arrayPitch;
   info->sample_pitch = sample_pitch;
   return true;
}

static bool pvr_volcanic_linear_image_origin(
   const struct pvr_volcanic_linear_image_info *info,
   VkOffset3D offset,
   VkExtent3D extent,
   VkOffset3D *origin)
{
   if (offset.x < 0 || offset.y < 0 || offset.z < 0 ||
       (uint32_t)offset.x % info->bw != 0U ||
       (uint32_t)offset.y % info->bh != 0U)
      return false;
   *origin = (VkOffset3D){
      offset.x / (int32_t)info->bw,
      offset.y / (int32_t)info->bh,
      offset.z,
   };
   return pvr_volcanic_range_fits((uint64_t)origin->x, extent.width, info->extent.width) &&
          pvr_volcanic_range_fits((uint64_t)origin->y, extent.height, info->extent.height) &&
          pvr_volcanic_range_fits((uint64_t)origin->z, extent.depth, info->extent.depth);
}

void PVR_PER_ARCH(CmdCopyBuffer2)(VkCommandBuffer commandBuffer,
                                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pCopyBufferInfo || pCopyBufferInfo->regionCount == 0U)
      return;

   VK_FROM_HANDLE(pvr_buffer, src_buf, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, pCopyBufferInfo->dstBuffer);
   struct pvr_device *device = cmd_buffer->device;

   if (!src_buf || !dst_buf)
      return;
   if (!pvr_volcanic_gpu_transfer_enabled(device) || !src_buf->vma ||
       !src_buf->vma->bo || !dst_buf->vma || !dst_buf->vma->bo) {
      pvr_volcanic_record_copy_buffer(cmd_buffer, pCopyBufferInfo);
      return;
   }

   for (uint32_t r = 0U; r < pCopyBufferInfo->regionCount; r++) {
      const VkBufferCopy2 *reg = &pCopyBufferInfo->pRegions[r];
      if (reg->size == 0U)
         continue;

      const bool overlap =
         src_buf->vma->bo == dst_buf->vma->bo &&
         pvr_volcanic_ranges_overlap(src_buf->vma->bo_offset + reg->srcOffset,
                                     reg->size,
                                     dst_buf->vma->bo_offset + reg->dstOffset,
                                     reg->size);
      if (overlap) {
         pvr_volcanic_record_copy_buffer_region(cmd_buffer,
                                                pCopyBufferInfo->srcBuffer,
                                                pCopyBufferInfo->dstBuffer,
                                                reg);
         continue;
      }

      if (pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                            src_buf->dev_addr.addr + reg->srcOffset,
                                            dst_buf->dev_addr.addr + reg->dstOffset,
                                            reg->size) != VK_SUCCESS)
         return;
      pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst_buf->vma);
   }
}

VkResult pvr_volcanic_emit_gpu_fill_buffer(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint64_t dst_base_va,
   uint64_t fill_size,
   uint32_t data)
{
   struct pvr_device *device = cmd_buffer->device;
   const VkDeviceSize eff_size = fill_size & ~(VkDeviceSize)3U;
   if (eff_size == 0U)
      return VK_SUCCESS;

   const uint64_t spill_va = device->compute_local_mem_spill_bo
      ? device->compute_local_mem_spill_bo->vma->dev_addr.addr
      : 0ULL;

   if (eff_size >= PVR_VOLCANIC_COPY_BURST_BYTES) {
      const uint64_t max_bytes =
         (uint64_t)65535U * 128U * PVR_VOLCANIC_COPY_BURST_BYTES;
      uint64_t byte_cursor = 0U;

      while (byte_cursor < eff_size) {
         const uint64_t remaining = eff_size - byte_cursor;
         uint64_t chunk_bytes = MIN2(remaining, max_bytes);
         /* Leave at least one whole burst for the next dispatch. */
         if (remaining > chunk_bytes &&
             remaining - chunk_bytes < PVR_VOLCANIC_COPY_BURST_BYTES)
            chunk_bytes -= PVR_VOLCANIC_COPY_BURST_BYTES;
         const uint32_t chunk_bursts =
            (uint32_t)DIV_ROUND_UP(chunk_bytes, PVR_VOLCANIC_COPY_BURST_BYTES);
         const uint64_t dst_va = dst_base_va + byte_cursor;
         const uint32_t sh_img[8] = {
            (uint32_t)(dst_va & 0xffffffffULL),
            (uint32_t)(dst_va >> 32),
            data,
            chunk_bursts,
            (uint32_t)(spill_va & 0xffffffffULL),
            (uint32_t)(spill_va >> 32),
            device->volcanic.wgid_spill_stride,
            (uint32_t)(chunk_bytes - PVR_VOLCANIC_COPY_BURST_BYTES),
         };

         const uint32_t groups = DIV_ROUND_UP(chunk_bursts, 128U);
         VkResult res = pvr_volcanic_emit_cached_transfer_dispatch(
            cmd_buffer,
            PVR_VOLCANIC_XFER_PROG_FILL_1D_128B,
            sh_img,
            ARRAY_SIZE(sh_img),
            groups,
            1U,
            1U);
         if (res != VK_SUCCESS)
            return res;

         byte_cursor += chunk_bytes;
      }
      return VK_SUCCESS;
   }

   const uint64_t max_dwords_per_dispatch = (uint64_t)65535U * 128U;
   uint64_t remaining = eff_size / 4U;
   uint64_t byte_cursor = 0U;

   while (remaining > 0U) {
      const uint32_t chunk_dwords =
         (uint32_t)MIN2(remaining, max_dwords_per_dispatch);
      const uint64_t dst_va = dst_base_va + byte_cursor;
      const uint32_t sh_img[8] = {
         (uint32_t)(dst_va & 0xffffffffULL),
         (uint32_t)(dst_va >> 32),
         data,
         chunk_dwords,
         (uint32_t)(spill_va & 0xffffffffULL),
         (uint32_t)(spill_va >> 32),
         device->volcanic.wgid_spill_stride,
         0U,
      };

      const uint32_t groups = DIV_ROUND_UP(chunk_dwords, 128U);
      VkResult res = pvr_volcanic_emit_cached_transfer_dispatch(
         cmd_buffer,
         PVR_VOLCANIC_XFER_PROG_FILL_1D_4B,
         sh_img,
         ARRAY_SIZE(sh_img),
         groups,
         1U,
         1U);
      if (res != VK_SUCCESS)
         return res;

      remaining -= chunk_dwords;
      byte_cursor += (uint64_t)chunk_dwords * 4U;
   }
   return VK_SUCCESS;
}

void PVR_PER_ARCH(CmdFillBuffer)(VkCommandBuffer commandBuffer,
                                 VkBuffer _dstBuffer,
                                 VkDeviceSize dstOffset,
                                 VkDeviceSize size,
                                 uint32_t data)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, _dstBuffer);
   struct pvr_device *device = cmd_buffer->device;

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!dst_buf)
      return;
   if (!pvr_volcanic_gpu_transfer_enabled(device) || !dst_buf->vma ||
       !dst_buf->vma->bo) {
      pvr_volcanic_record_fill_buffer(cmd_buffer, _dstBuffer, dstOffset, size, data);
      return;
   }

   const VkDeviceSize eff_size =
      vk_buffer_range(&dst_buf->vk, dstOffset, size) & ~(VkDeviceSize)3U;
   pvr_volcanic_emit_gpu_fill_buffer(cmd_buffer,
                                     dst_buf->dev_addr.addr + dstOffset,
                                     eff_size,
                                     data);
   if (eff_size)
      pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst_buf->vma);
}

void PVR_PER_ARCH(CmdUpdateBuffer)(VkCommandBuffer commandBuffer,
                                   VkBuffer dstBuffer,
                                   VkDeviceSize dstOffset,
                                   VkDeviceSize dataSize,
                                   const void *pData)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_buffer, dst_buf, dstBuffer);
   struct pvr_device *device = cmd_buffer->device;

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!dst_buf || !pData || dataSize == 0U)
      return;
   if (!pvr_volcanic_gpu_transfer_enabled(device) || !dst_buf->vma ||
       !dst_buf->vma->bo || dataSize > 65536U ||
       !pvr_volcanic_range_fits(dstOffset, dataSize, dst_buf->vk.size)) {
      pvr_volcanic_record_update_buffer(cmd_buffer,
                                        dstBuffer,
                                        dstOffset,
                                        dataSize,
                                        pData);
      return;
   }

   pvr_dev_addr_t src_addr;
   void *upload = pvr_volcanic_alloc_upload(cmd_buffer,
                                            &cmd_buffer->shared_regs_upload,
                                            &device->suballoc_general,
                                            (uint32_t)dataSize,
                                            &src_addr);
   if (!upload)
      return;
   memcpy(upload, pData, (size_t)dataSize);

   pvr_volcanic_emit_gpu_linear_copy(cmd_buffer,
                                     src_addr.addr,
                                     dst_buf->dev_addr.addr + dstOffset,
                                     dataSize);
   pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst_buf->vma);
}

/* On CSF5 an in-stream CDM fence can leave a subregion copy mixed with
 * stale upload data, including when a second upload overwrites the first.
 * Split at the dependent command, not at each barrier or for each region.
 */
static VkResult begin_image_copy(struct pvr_volcanic_cmd_buffer *cmd_buffer)
{
   const struct pvr_volcanic_sub_cmd *sub = cmd_buffer->current_sub_cmd;

   if (sub && sub->type == PVR_SUB_CMD_TYPE_COMPUTE && sub->copy_to_copy_barrier)
      return pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer);

   return VK_SUCCESS;
}

static bool copy_buffer_to_3d_image(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                    struct pvr_buffer *buf,
                                    struct pvr_image *img,
                                    const VkBufferImageCopy2 *region,
                                    uint64_t *rej_mask)
{
   const enum pvr_volcanic_gpu_3d_b2i mode = cmd_buffer->device->volcanic.gpu_3d_b2i;

   if (mode == PVR_VOLCANIC_GPU_3D_B2I_OFF) {
      if (rej_mask)
         *rej_mask |= PVR_DIAG_B2I_REJ_3DTWIDDLED;
      return false;
   }

   const bool pace = mode == PVR_VOLCANIC_GPU_3D_B2I_PACE;
   const struct pvr_volcanic_sub_cmd *prev = cmd_buffer->current_sub_cmd;

   /* The CPU can only wait between kicks. */
   if (pace && prev && prev->type == PVR_SUB_CMD_TYPE_COMPUTE &&
       pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS)
      return false;

   if (!pvr_volcanic_try_gpu_twiddle3d_b2i(cmd_buffer, buf, img, region, rej_mask))
      return false;

   struct pvr_volcanic_sub_cmd *sub = cmd_buffer->current_sub_cmd;
   if (sub) {
      sub->wait_idle_before = pace;
      sub->wait_idle_after = mode == PVR_VOLCANIC_GPU_3D_B2I_SYNC;
   }
   return true;
}

static void pvr_volcanic_cmd_copy_buffer_image(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   VkBuffer bufferHandle,
   VkImage imageHandle,
   uint32_t regionCount,
   const VkBufferImageCopy2 *pRegions,
   bool to_image)
{
   if (regionCount == 0U || !pRegions)
      return;

   VK_FROM_HANDLE(pvr_buffer, buf, bufferHandle);
   VK_FROM_HANDLE(pvr_image, img, imageHandle);

   img = pvr_volcanic_fbcdc_storage_access(cmd_buffer, img, to_image);
   imageHandle = pvr_image_to_handle(img);
   if (to_image && begin_image_copy(cmd_buffer) != VK_SUCCESS)
      return;

   struct pvr_device *device = cmd_buffer->device;

   const bool gpu_xfer_en = pvr_volcanic_gpu_transfer_enabled(device);
   const bool gpu_base_ok =
      gpu_xfer_en && buf && img && buf->vma &&
      buf->vma->bo && img->vma && img->vma->bo &&
      !(to_image && img->has_bptc_shadow) &&
      img->vk.samples == VK_SAMPLE_COUNT_1_BIT &&
      buf->vma->bo_offset <= buf->vma->bo->size;
   const bool gpu_ok = gpu_base_ok && !img->fbcdc.bound &&
                       img->memlayout == PVR_MEMLAYOUT_LINEAR;

   const uint64_t buf_size =
      gpu_ok ? MIN2(buf->vma->bo->size - buf->vma->bo_offset, buf->vk.size)
             : 0ULL;
   const bool track_b2i_rej = to_image && PVR_DIAG_ENABLED();

   for (uint32_t i = 0U; i < regionCount; i++) {
      const VkBufferImageCopy2 *r = &pRegions[i];
      bool handled = false;
      uint64_t b2i_rej = 0U;
      uint64_t *rej_ptr = track_b2i_rej ? &b2i_rej : NULL;

      if (gpu_base_ok && img->fbcdc.bound) {
         handled = to_image
                      ? pvr_volcanic_try_gpu_fbcdc_b2i(cmd_buffer, buf, img, r)
                      : pvr_volcanic_try_gpu_fbcdc_i2b(cmd_buffer, buf, img, r);
         if (!handled && track_b2i_rej)
            b2i_rej |= PVR_DIAG_B2I_REJ_PATH_FBCDC;
      } else if (to_image && img && img->has_bptc_shadow && gpu_xfer_en) {
         handled = pvr_volcanic_try_gpu_bptc_b2i(cmd_buffer, buf, img, r, rej_ptr);
      } else if (gpu_base_ok &&
                 img->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         handled = pvr_volcanic_try_gpu_d32s8_b2i(cmd_buffer, buf, img, r, to_image, rej_ptr);
      } else if (gpu_base_ok && img->memlayout == PVR_MEMLAYOUT_TWIDDLED) {
         handled = pvr_volcanic_try_gpu_twiddle_b2i(cmd_buffer, buf, img, r, to_image, rej_ptr);
      } else if (to_image && gpu_base_ok && img->memlayout == PVR_MEMLAYOUT_3DTWIDDLED) {
         handled = copy_buffer_to_3d_image(cmd_buffer, buf, img, r, rej_ptr);
      } else if (track_b2i_rej) {
         if (!gpu_xfer_en)
            b2i_rej |= PVR_DIAG_B2I_REJ_GPU_DISABLED;
         else if (!gpu_base_ok)
            b2i_rej |= PVR_DIAG_B2I_REJ_NO_BO_OR_MSAA;
         else if (img->memlayout == PVR_MEMLAYOUT_3DTWIDDLED)
            b2i_rej |= PVR_DIAG_B2I_REJ_3DTWIDDLED;
         else if (!gpu_ok)
            b2i_rej |= PVR_DIAG_B2I_REJ_OTHER;
      }

      if (!handled && gpu_ok) {
         struct pvr_volcanic_linear_image_info isurf;
         if (pvr_volcanic_linear_image_surface(img, &r->imageSubresource, &isurf)) {
            const VkExtent3D extent = {
               DIV_ROUND_UP((uint64_t)r->imageExtent.width, isurf.bw),
               DIV_ROUND_UP((uint64_t)r->imageExtent.height, isurf.bh),
               r->imageExtent.depth,
            };
            VkOffset3D origin;
            const uint32_t b_width =
               r->bufferRowLength
                  ? DIV_ROUND_UP((uint64_t)r->bufferRowLength, isurf.bw)
                  : extent.width;
            const uint32_t b_height =
               r->bufferImageHeight
                  ? DIV_ROUND_UP((uint64_t)r->bufferImageHeight, isurf.bh)
                  : extent.height;
            const bool aspect_pow2 =
               util_is_power_of_two_nonzero(r->imageSubresource.aspectMask);
            const VkFormat buf_fmt =
               aspect_pow2
                  ? vk_format_get_aspect_format(img->vk.format,
                                                r->imageSubresource.aspectMask)
                  : VK_FORMAT_UNDEFINED;
            const unsigned buf_bytes =
               buf_fmt != VK_FORMAT_UNDEFINED ? vk_format_get_blocksize(buf_fmt)
                                              : 0U;
            const uint64_t buf_row_pitch = (uint64_t)b_width * buf_bytes;
            uint64_t buf_depth_pitch = 0U;
            uint64_t buf_layer_pitch = 0U;
            const bool dims_ok =
               extent.width > 0U && extent.height > 0U && extent.depth > 0U &&
               pvr_volcanic_linear_image_origin(&isurf,
                                                r->imageOffset,
                                                extent,
                                                &origin) &&
               aspect_pow2 &&
               !(vk_format_has_depth(img->vk.format) &&
                 vk_format_has_stencil(img->vk.format)) &&
               buf_bytes == isurf.bytes &&
               b_width >= extent.width && b_height >= extent.height &&
               !__builtin_mul_overflow(buf_row_pitch, b_height, &buf_depth_pitch) &&
               !__builtin_mul_overflow(buf_depth_pitch, extent.depth, &buf_layer_pitch);

            if (dims_ok) {
               const uint64_t row_bytes = (uint64_t)extent.width * isurf.bytes;
               const uint64_t last_row_end =
                  (uint64_t)(extent.height - 1U) * buf_row_pitch + row_bytes;
               const uint64_t last_layer_end =
                  (uint64_t)(extent.depth - 1U) * buf_depth_pitch + last_row_end;
               const bool buf_fits =
                  pvr_volcanic_range_fits(r->bufferOffset, last_layer_end, buf_size) &&
                  isurf.layers - 1U <=
                     (buf_size - r->bufferOffset - last_layer_end) / buf_layer_pitch;

               if (buf_fits) {
                  const uint64_t img_off_in_sub =
                     (uint64_t)origin.z * isurf.depth_pitch +
                     (uint64_t)origin.y * isurf.row_pitch +
                     (uint64_t)origin.x * isurf.bytes;
                  const uint64_t img_span =
                     (uint64_t)(isurf.layers - 1U) * isurf.layer_pitch +
                     (uint64_t)(extent.depth - 1U) * isurf.depth_pitch +
                     (uint64_t)(extent.height - 1U) * isurf.row_pitch + row_bytes;
                  const uint64_t buf_span =
                     (uint64_t)(isurf.layers - 1U) * buf_layer_pitch +
                     last_layer_end;
                  const bool overlap =
                     buf->vma->bo == img->vma->bo &&
                     pvr_volcanic_ranges_overlap(
                        buf->vma->bo_offset + r->bufferOffset,
                        buf_span,
                        isurf.base_bo_offset + img_off_in_sub,
                        img_span);

                  if (!overlap) {
                     const uint64_t buf_base_va =
                        buf->dev_addr.addr + r->bufferOffset;
                     const uint64_t img_base_va = isurf.base_va + img_off_in_sub;
                     VkResult res = VK_SUCCESS;
                     if (extent.depth == 1U) {
                        res = pvr_volcanic_emit_gpu_strided_copy(
                           cmd_buffer,
                           to_image ? buf_base_va : img_base_va,
                           to_image ? buf_row_pitch : isurf.row_pitch,
                           to_image ? buf_layer_pitch : isurf.layer_pitch,
                           to_image ? img_base_va : buf_base_va,
                           to_image ? isurf.row_pitch : buf_row_pitch,
                           to_image ? isurf.layer_pitch : buf_layer_pitch,
                           row_bytes,
                           extent.height,
                           isurf.layers);
                     } else {
                        for (uint32_t layer = 0U;
                             layer < isurf.layers && res == VK_SUCCESS;
                             layer++) {
                           const uint64_t b_va =
                              buf_base_va + (uint64_t)layer * buf_layer_pitch;
                           const uint64_t i_va =
                              img_base_va + (uint64_t)layer * isurf.layer_pitch;
                           res = pvr_volcanic_emit_gpu_strided_copy(
                              cmd_buffer,
                              to_image ? b_va : i_va,
                              to_image ? buf_row_pitch : isurf.row_pitch,
                              to_image ? buf_depth_pitch : isurf.depth_pitch,
                              to_image ? i_va : b_va,
                              to_image ? isurf.row_pitch : buf_row_pitch,
                              to_image ? isurf.depth_pitch : buf_depth_pitch,
                              row_bytes,
                              extent.height,
                              extent.depth);
                        }
                     }
                     if (res != VK_SUCCESS)
                        return;
                     handled = true;
                  } else if (track_b2i_rej) {
                     b2i_rej |= PVR_DIAG_B2I_REJ_LIN_OVERLAP;
                  }
               } else if (track_b2i_rej) {
                  b2i_rej |= PVR_DIAG_B2I_REJ_LIN_BUF_FITS;
               }
            } else if (track_b2i_rej) {
               b2i_rej |= PVR_DIAG_B2I_REJ_LIN_DIMS;
            }
         } else if (track_b2i_rej) {
            b2i_rej |= PVR_DIAG_B2I_REJ_LIN_SURFACE;
         }
      }

      if (handled) {
         /* Linear and twiddle copies use CDM. GPU render paths already
          * track the attachment store; CPU fallbacks complete inline.
          */
         if (to_image)
            mark_image_copy_dst(cmd_buffer->current_sub_cmd, img);
         else
            pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, buf->vma);

         if (cmd_buffer->current_sub_cmd &&
             cmd_buffer->current_sub_cmd->wait_idle_after &&
             pvr_volcanic_cmd_buffer_end_sub_cmd(cmd_buffer) != VK_SUCCESS)
            return;
      } else {
         if (to_image) {
            if (track_b2i_rej)
               PVR_DIAG_B2I_REJ_ADD(b2i_rej ? b2i_rej : PVR_DIAG_B2I_REJ_OTHER);
            pvr_volcanic_record_copy_buffer_to_image_region(cmd_buffer,
                                                            bufferHandle,
                                                            imageHandle,
                                                            r);
         } else {
            pvr_volcanic_record_copy_image_to_buffer_region(cmd_buffer,
                                                            imageHandle,
                                                            bufferHandle,
                                                            r);
         }
      }
   }
}

void PVR_PER_ARCH(CmdCopyBufferToImage2)(
   VkCommandBuffer commandBuffer,
   const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pCopyBufferToImageInfo)
      return;
   cmd_buffer->prof_origin = PVR_KICK_ORIGIN_B2I;
   pvr_volcanic_cmd_copy_buffer_image(cmd_buffer,
                                      pCopyBufferToImageInfo->srcBuffer,
                                      pCopyBufferToImageInfo->dstImage,
                                      pCopyBufferToImageInfo->regionCount,
                                      pCopyBufferToImageInfo->pRegions,
                                      true);
   cmd_buffer->prof_origin = 0U;
}

void PVR_PER_ARCH(CmdCopyImageToBuffer2)(
   VkCommandBuffer commandBuffer,
   const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pCopyImageToBufferInfo)
      return;
   cmd_buffer->prof_origin = PVR_KICK_ORIGIN_I2B;
   pvr_volcanic_cmd_copy_buffer_image(cmd_buffer,
                                      pCopyImageToBufferInfo->dstBuffer,
                                      pCopyImageToBufferInfo->srcImage,
                                      pCopyImageToBufferInfo->regionCount,
                                      pCopyImageToBufferInfo->pRegions,
                                      false);
   cmd_buffer->prof_origin = 0U;
}

void PVR_PER_ARCH(CmdCopyImage2)(VkCommandBuffer commandBuffer,
                                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pCopyImageInfo || pCopyImageInfo->regionCount == 0U)
      return;

   VK_FROM_HANDLE(pvr_image, src_img, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(pvr_image, dst_img, pCopyImageInfo->dstImage);
   struct pvr_device *device = cmd_buffer->device;

   src_img = pvr_volcanic_fbcdc_storage_access(cmd_buffer, src_img, false);
   dst_img = pvr_volcanic_fbcdc_storage_access(cmd_buffer, dst_img, true);
   if (begin_image_copy(cmd_buffer) != VK_SUCCESS)
      return;
   cmd_buffer->prof_origin = PVR_KICK_ORIGIN_CI;

   const bool gpu_img_ok =
      pvr_volcanic_gpu_transfer_enabled(device) && src_img && dst_img &&
      src_img->vma && src_img->vma->bo && dst_img->vma && dst_img->vma->bo &&
      src_img->vk.samples == dst_img->vk.samples;
   const bool gpu_base_ok = gpu_img_ok && !dst_img->has_bptc_shadow;
   const bool gpu_ok =
      gpu_base_ok &&
      !src_img->fbcdc.bound && !dst_img->fbcdc.bound &&
      src_img->memlayout == PVR_MEMLAYOUT_LINEAR &&
      dst_img->memlayout == PVR_MEMLAYOUT_LINEAR;

   for (uint32_t i = 0U; i < pCopyImageInfo->regionCount; i++) {
      const VkImageCopy2 *r = &pCopyImageInfo->pRegions[i];
      bool handled = false;

      if (gpu_img_ok && dst_img->has_bptc_shadow) {
         handled = pvr_volcanic_try_gpu_bptc_i2i(cmd_buffer, src_img, dst_img, r);
      } else if (gpu_base_ok &&
                 (src_img->fbcdc.bound || dst_img->fbcdc.bound)) {
         handled = pvr_volcanic_try_gpu_fbcdc_i2i(cmd_buffer, src_img, dst_img, r);
      } else if (gpu_base_ok &&
                 (src_img->memlayout == PVR_MEMLAYOUT_TWIDDLED ||
                  dst_img->memlayout == PVR_MEMLAYOUT_TWIDDLED)) {
         handled = pvr_volcanic_try_gpu_twiddle_i2i(cmd_buffer, src_img, dst_img, r);
      }

      if (!handled && gpu_ok) {
         struct pvr_volcanic_linear_image_info s, d;
         if (pvr_volcanic_linear_image_surface(src_img, &r->srcSubresource, &s) &&
             pvr_volcanic_linear_image_surface(dst_img, &r->dstSubresource, &d) &&
             s.bytes == d.bytes && s.bw == d.bw && s.bh == d.bh) {
            const VkExtent3D extent = {
               DIV_ROUND_UP((uint64_t)r->extent.width, s.bw),
               DIV_ROUND_UP((uint64_t)r->extent.height, s.bh),
               1U,
            };
            const bool src_3d = src_img->vk.image_type == VK_IMAGE_TYPE_3D;
            const bool dst_3d = dst_img->vk.image_type == VK_IMAGE_TYPE_3D;
            const uint32_t slices =
               (src_3d || dst_3d) ? r->extent.depth : MIN2(s.layers, d.layers);
            VkOffset3D so, doff;

            if (extent.width > 0U && extent.height > 0U && slices > 0U &&
                pvr_volcanic_linear_image_origin(&s, r->srcOffset, extent, &so) &&
                pvr_volcanic_linear_image_origin(&d, r->dstOffset, extent, &doff) &&
                slices <= (src_3d ? s.extent.depth - (uint32_t)so.z : s.layers) &&
                slices <= (dst_3d ? d.extent.depth - (uint32_t)doff.z : d.layers)) {
               const uint64_t row_bytes = (uint64_t)extent.width * s.bytes;
               const uint64_t src_slice_pitch = src_3d ? s.depth_pitch : s.layer_pitch;
               const uint64_t dst_slice_pitch = dst_3d ? d.depth_pitch : d.layer_pitch;
               const uint64_t src_off =
                  (uint64_t)so.z * s.depth_pitch +
                  (uint64_t)so.y * s.row_pitch + (uint64_t)so.x * s.bytes;
               const uint64_t dst_off =
                  (uint64_t)doff.z * d.depth_pitch +
                  (uint64_t)doff.y * d.row_pitch + (uint64_t)doff.x * d.bytes;
               const uint64_t src_span =
                  (uint64_t)(src_img->vk.samples - 1U) * s.sample_pitch +
                  (uint64_t)(slices - 1U) * src_slice_pitch +
                  (uint64_t)(extent.height - 1U) * s.row_pitch + row_bytes;
               const uint64_t dst_span =
                  (uint64_t)(dst_img->vk.samples - 1U) * d.sample_pitch +
                  (uint64_t)(slices - 1U) * dst_slice_pitch +
                  (uint64_t)(extent.height - 1U) * d.row_pitch + row_bytes;
               const bool overlap =
                  src_img->vma->bo == dst_img->vma->bo &&
                  pvr_volcanic_ranges_overlap(s.base_bo_offset + src_off,
                                              src_span,
                                              d.base_bo_offset + dst_off,
                                              dst_span);

               if (!overlap) {
                  for (unsigned sample = 0U; sample < src_img->vk.samples; sample++) {
                     if (pvr_volcanic_emit_gpu_strided_copy(
                            cmd_buffer,
                            s.base_va + (uint64_t)sample * s.sample_pitch + src_off,
                            s.row_pitch,
                            src_slice_pitch,
                            d.base_va + (uint64_t)sample * d.sample_pitch + dst_off,
                            d.row_pitch,
                            dst_slice_pitch,
                            row_bytes,
                            extent.height,
                            slices) != VK_SUCCESS)
                        return;
                  }
                  handled = true;
               }
            }
         }
      }

      if (handled) {
         mark_image_copy_dst(cmd_buffer->current_sub_cmd, dst_img);
      } else {
         pvr_volcanic_record_copy_image_region(cmd_buffer,
                                               pCopyImageInfo->srcImage,
                                               pCopyImageInfo->dstImage,
                                               r);
      }
   }
   cmd_buffer->prof_origin = 0U;
}

static uint32_t pvr_volcanic_dce_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_POINT_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_STRIP;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_FAN;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_PATCH_LIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   default:
      return VOLCANIC_DCE_PRIM_TOPOLOGY_TRIANGLE_LIST;
   }
}

static uint32_t pvr_volcanic_ta_cullmode(VkCullModeFlags cull_mode)
{
   /* When TA_STATE_PPP_CTRL.winding_ccw selects the front-face winding
    * (0 = CW, 1 = CCW), HW cullmode 1 culls front faces and 2 culls back faces.
    */
   if (cull_mode == VK_CULL_MODE_FRONT_BIT)
      return VOLCANIC_TA_CULLMODE_CULL_CW;
   if (cull_mode == VK_CULL_MODE_BACK_BIT)
      return VOLCANIC_TA_CULLMODE_CULL_CCW;
   return VOLCANIC_TA_CULLMODE_NO_CULLING;
}

static bool pvr_volcanic_is_polygon_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return false;
   default:
      return true;
   }
}

static VkStencilOpState pvr_volcanic_resolve_stencil_face(
   const VkStencilOpState *pipe_st,
   const struct vk_stencil_test_face_state *dyn_st,
   bool dyn_op,
   bool dyn_cmp_mask,
   bool dyn_write_mask,
   bool dyn_ref)
{
   VkStencilOpState out = *pipe_st;
   if (dyn_op) {
      out.failOp = (VkStencilOp)dyn_st->op.fail;
      out.passOp = (VkStencilOp)dyn_st->op.pass;
      out.depthFailOp = (VkStencilOp)dyn_st->op.depth_fail;
      out.compareOp = (VkCompareOp)dyn_st->op.compare;
   }
   if (dyn_cmp_mask)
      out.compareMask = dyn_st->compare_mask;
   if (dyn_write_mask)
      out.writeMask = dyn_st->write_mask;
   if (dyn_ref)
      out.reference = dyn_st->reference;
   return out;
}

static struct pvr_volcanic_ppp_stencil_info
pvr_volcanic_pack_stencil_info(const VkStencilOpState *st);

static enum VOLCANIC_TA_OBJTYPE pvr_volcanic_ta_objtype(
   VkPrimitiveTopology topology,
   VkPolygonMode polygon_mode)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return VOLCANIC_TA_OBJTYPE_SPRITE_01UV;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return VOLCANIC_TA_OBJTYPE_LINE;
   default:
      if (polygon_mode == VK_POLYGON_MODE_LINE)
         return VOLCANIC_TA_OBJTYPE_LINE_FILLED_TRIANGLE;
      if (polygon_mode == VK_POLYGON_MODE_POINT)
         return VOLCANIC_TA_OBJTYPE_POINT_FILLED_TRIANGLE;
      return VOLCANIC_TA_OBJTYPE_TRIANGLE;
   }
}

static uint32_t pvr_volcanic_ta_stencilop(VkStencilOp op)
{
   switch (op) {
   case VK_STENCIL_OP_ZERO:
      return VOLCANIC_TA_ISPB_STENCILOP_ZERO;
   case VK_STENCIL_OP_REPLACE:
      return VOLCANIC_TA_ISPB_STENCILOP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return VOLCANIC_TA_ISPB_STENCILOP_INCREMENT_SATURATE;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return VOLCANIC_TA_ISPB_STENCILOP_DECREMENT_SATURATE;
   case VK_STENCIL_OP_INVERT:
      return VOLCANIC_TA_ISPB_STENCILOP_INVERT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return VOLCANIC_TA_ISPB_STENCILOP_INCREMENT;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return VOLCANIC_TA_ISPB_STENCILOP_DECREMENT;
   case VK_STENCIL_OP_KEEP:
   default:
      return VOLCANIC_TA_ISPB_STENCILOP_KEEP;
   }
}

static struct pvr_volcanic_ppp_stencil_info
pvr_volcanic_pack_stencil_info(const VkStencilOpState *st)
{
   return (struct pvr_volcanic_ppp_stencil_info){
      .cmp_mode = (uint32_t)st->compareOp,
      .sfail_op = pvr_volcanic_ta_stencilop(st->failOp),
      .dpfail_op = pvr_volcanic_ta_stencilop(st->depthFailOp),
      .dppass_op = pvr_volcanic_ta_stencilop(st->passOp),
      .compare_mask = (uint8_t)st->compareMask,
      .write_mask = (uint8_t)st->writeMask,
   };
}

static inline bool pvr_volcanic_pipe_is_dyn(
   const struct pvr_volcanic_pipeline *pipe,
   enum mesa_vk_dynamic_graphics_state state)
{
   return !pipe || BITSET_TEST(pipe->graphics.dynamic_states, state);
}

static inline bool
pvr_volcanic_usc_append(uint32_t *out,
                        uint32_t out_cap,
                        uint32_t *n,
                        const uint32_t *words,
                        uint32_t len)
{
   if (len == 0U || *n > out_cap || len > out_cap - *n)
      return false;

   memcpy(&out[*n], words, len * sizeof(uint32_t));
   *n += len;
   return true;
}

/* Layer arithmetic uses W0, with a wait before reusing the stride slot or
 * consuming a result. Keep sl0..2 for EMITPIX and use only the four temps
 * already allocated for layered and tile-buffer stores.
 */
static bool emit_layer_wait(uint32_t *out, uint32_t cap, uint32_t *n)
{
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP, .fence_wait = 1U,
   }, w);
   return pvr_volcanic_usc_append(out, cap, n, w, len);
}

static bool emit_layer_op(uint32_t *out, uint32_t cap, uint32_t *n,
                          enum pco_volcanic_int_res_fmt op,
                          struct pco_volcanic_reg dst,
                          struct pco_volcanic_reg a,
                          struct pco_volcanic_reg b,
                          struct pco_volcanic_reg c)
{
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
      .op = PCO_VOLCANIC_INT_TEST_NONE,
      .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_0,
      .res_fmt = op,
      .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .dest_mask = true,
      .dst0 = dst,
      .dst1 = pco_vreg_none(),
      .src0 = a,
      .src1 = b,
      .src2 = c,
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
   }, w);
   return pvr_volcanic_usc_append(out, cap, n, w, len) &&
          emit_layer_wait(out, cap, n);
}

static bool emit_layer_imm(uint32_t *out, uint32_t cap, uint32_t *n, uint32_t value)
{
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_LIMM, .bcc = 1U, .dst = 3U,
      .imm = value, .min_words = 2U,
   }, w);
   return len == 2U && pvr_volcanic_usc_append(out, cap, n, w, len);
}

/* SMP reads the 2DMS sample index from the lookup word that follows the
 * coordinates. The program must run at the full sample rate.
 */
static bool emit_sample_lookup(uint32_t *out, uint32_t cap, uint32_t *n,
                               struct pco_volcanic_reg dst)
{
   return emit_layer_imm(out, cap, n, 1U << ROGUE_SMP_LOOKUP_MS_NUM_START) &&
          emit_layer_op(out, cap, n, PCO_VOLCANIC_INT_ALU_MUL, dst,
                        pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_TASK_OFFSET),
                        pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
                        pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3));
}

static bool eot_layer_shr16(uint32_t *out, uint32_t *n, struct pco_volcanic_reg r)
{
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_bit(&(struct pco_volcanic_bit){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_0,
      .mask_mode = 4, .mask_en = true, .src_sel = 3,
      .lut = 0xaaaa, .sh_c = 2, /* LSR */
      .dst0 = r, .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 39), /* 16 */
      .src1 = r,
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
   }, w);
   return pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, n, w, len) &&
          emit_layer_wait(out, PVR_VOLCANIC_EOT_USC_MAX_DW, n);
}

struct pvr_volcanic_eot_rt {
   const uint32_t *state_words;
   uint64_t layer_stride;
   uint32_t pout_offset;
   bool in_tile_buffer;
   uint8_t tile_buffer_idx;
   uint8_t dwords;
   uint64_t tile_buffer_addr;
};

static uint32_t pvr_volcanic_build_eot_usc_path_a(
   const struct pvr_device *device,
   const struct pvr_volcanic_eot_rt *rts,
   uint32_t rt_count,
   uint32_t tile_buffer_regs,
   uint32_t samples,
   uint32_t *temps_out,
   uint32_t out[static PVR_VOLCANIC_EOT_USC_MAX_DW])
{
   assert(rt_count >= 1U && rt_count <= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;
   /* Opt-in: PVR_VOLCANIC_G4A2_BISECT=eot_end_fw0 emits CTRL.END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_shipping emits the shipping-exact
    * EMITPIX.FREEP triple (end_flag=1, emit_tile_done=0) plus END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_shipping_fmt2 emits the shipping-exact
    * fmt/wmask variant (fmt_src0=2, fmt_src1=2, write_mask=1) plus END fw=0.
    * PVR_VOLCANIC_G4A2_BISECT=eot_no_wop skips CTRL.WOP before
    * EMITPIX.FREEP (reference single-emit EOT omits WOP on emit 0),
    * keeping default EMITPIX.FREEP and END fw=1.
    * PVR_VOLCANIC_G4A2_BISECT=eot_no_wop_shipping skips CTRL.WOP,
    * emits shipping EMITPIX.FREEP, and END fw=0.
    */
   const char *eot_bisect = pvr_volcanic_g4a2_bisect(device);
   const bool eot_end_fw0 =
      eot_bisect && strcmp(eot_bisect, "eot_end_fw0") == 0;
   const bool eot_shipping =
      eot_bisect && strcmp(eot_bisect, "eot_shipping") == 0;
   const bool eot_shipping_fmt2 =
      eot_bisect && strcmp(eot_bisect, "eot_shipping_fmt2") == 0;
   const bool eot_no_wop =
      eot_bisect && strcmp(eot_bisect, "eot_no_wop") == 0;
   const bool eot_no_wop_shipping =
      eot_bisect && strcmp(eot_bisect, "eot_no_wop_shipping") == 0;

   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   bool any_tile_buffer = false;
   bool any_layer_stride = false;
   for (uint32_t rt = 0U; rt < rt_count; rt++) {
      if (rts[rt].in_tile_buffer)
         any_tile_buffer = true;
      if (rts[rt].layer_stride > 0U)
         any_layer_stride = true;
   }
   if (temps_out)
      *temps_out = (any_tile_buffer || any_layer_stride) ? 4U : 0U;

   int loaded_tb = -1;

   for (uint32_t rt = 0U; rt < rt_count; rt++) {
      const uint32_t *state_words = rts[rt].state_words;
      const uint64_t layer_stride = rts[rt].layer_stride;
      const bool is_last = (rt + 1U == rt_count);

      if (rts[rt].in_tile_buffer &&
          (int)rts[rt].tile_buffer_idx != loaded_tb) {
         loaded_tb = (int)rts[rt].tile_buffer_idx;
         const uint64_t tb_addr = rts[rt].tile_buffer_addr;
         if (tb_addr == 0ULL)
            return 0U;

         if (!eot_no_wop && !eot_no_wop_shipping) {
            len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
               .op = PCO_VOLCANIC_CTRL_WOP,
            }, w);
            if (len != 1U || w[0] != 0x8000021cU ||
                !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
               return 0U;
         }

         /* Volcanic DXT-48-1536 only has sl0..sl3. Stage the 64-bit tile-buffer
          * VA into quad-aligned r0:r1 via sl0..sl1 and sr17 (TILE_LD0) into r2.
          */
         const uint32_t tb_lo = (uint32_t)(tb_addr & 0xffffffffULL);
         const uint32_t tb_hi = (uint32_t)(tb_addr >> 32);
         const uint32_t tb_limms[2][2] = {
            { 0U, tb_lo },
            { 1U, tb_hi },
         };
         for (unsigned i = 0U; i < ARRAY_SIZE(tb_limms); i++) {
            len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
               .op = PCO_VOLCANIC_CTRL_LIMM,
               .bcc = 1U,
               .dst = (uint8_t)tb_limms[i][0],
               .imm = tb_limms[i][1],
               .min_words = 2U,
            }, w);
            if (len != 2U ||
                !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
               return 0U;
         }

         for (uint8_t s = 0U; s < 2U; s++) {
            len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
               .op = PCO_VOLCANIC_INT_TEST_NONE,
               .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
               .cc = PCO_VOLCANIC_CC_ALWAYS,
               .sf = PCO_VOLCANIC_SF_0,
               .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
               .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .dest_mask = true,
               .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, s),
               .dst1 = pco_vreg_none(),
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, s),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
               .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
               .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
               .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
               .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
            }, w);
            if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
               return 0U;
         }

         len = pco_volcanic_encode_bit(&(struct pco_volcanic_bit){
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_0,
            .mask_en = false,
            .tst_op0 = 2U,
            .src_sel = 2U,
            .lut = 0xccccU,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2U),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_TILE_LD0),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
         }, w);
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;

         /* Drain W0 so r0:r1 and r2 are settled before DMA.LD. */
         len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_NOP,
            .fence_wait = 1U,
         }, w);
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;

         /* On Volcanic 32x32 tiles, a single EOT task drains the full tile
          * across 512-dword (2048B) slabs via 2D DMA.LD elem_count + stride_src=0
          * (2048B), loading o0..o(out_regs-1) into POUT without per-burst index regs.
          * Bound out_regs to the registers actually consumed in this tile buffer.
          */
         uint32_t tb_regs = 0U;
         for (uint32_t k = rt; k < rt_count; k++) {
            if (rts[k].in_tile_buffer &&
                rts[k].tile_buffer_idx == rts[rt].tile_buffer_idx) {
               tb_regs = MAX2(tb_regs,
                              rts[k].pout_offset + MAX2((uint32_t)rts[k].dwords, 1U));
            }
         }
         if (tb_regs == 0U)
            tb_regs = tile_buffer_regs;
         const uint32_t out_regs =
            (tb_regs > 4U) ? 8U : ((tb_regs > 2U) ? 4U : 2U);
         const uint32_t tile_x = PVR_GET_FEATURE_VALUE(dev_info, tile_size_x, 32U);
         const uint32_t tile_y = PVR_GET_FEATURE_VALUE(dev_info, tile_size_y, 32U);
         uint32_t data_size = tile_x * tile_y * out_regs;
         if (samples > 1U)
            data_size *= samples;

         const uint32_t burst_dw = MIN2(data_size, 512U);
         const uint32_t bytes = burst_dw * 4U;
         const uint32_t elems = DIV_ROUND_UP(data_size, 512U);
         if (elems == 0U || elems > 2047U)
            return 0U;

         len = pco_volcanic_encode_dma(&(struct pco_volcanic_dma){
            .op = PCO_VOLCANIC_DMA_LD,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = 1U,
            .fence_set = 1U,
            .fence_wait = 0U,
            .cache_bypass = false,
            .cache_coherent = false,
            .data = pco_vreg_none(),
            .index = pco_vreg_none(),
            .addr_base = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_POUT, 0U),
            .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
            .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM,
                                    (uint16_t)(bytes == 2048U ? 0U : bytes)),
            .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, (uint16_t)elems),
            .aux_state = pco_vreg_none(),
         }, w);
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;

         /* Drain DMA.LD D0 fence before EMITPIX. */
         static const uint32_t d0_nop[2] = { 0x0000029cU, 0x80040000U };
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, d0_nop, 2U))
            return 0U;
      }

      if (layer_stride > 0U) {
         const uint32_t stride_lo = (uint32_t)(layer_stride & 0xffffffffU);
         const uint32_t stride_hi = (uint32_t)(layer_stride >> 32);
         const uint32_t base_hi13 = state_words[1] & 0x1fffU;
         const uint32_t flags_hi = state_words[1] & ~0x1fffU;
         const uint32_t limms[4][2] = {
            { 0U, state_words[0] },
            { 1U, base_hi13 },
            { 2U, state_words[2] },
            { 3U, stride_lo },
         };
         for (unsigned i = 0U; i < ARRAY_SIZE(limms); i++) {
            len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
               .op = PCO_VOLCANIC_CTRL_LIMM,
               .bcc = 1U,
               .dst = (uint8_t)limms[i][0],
               .imm = limms[i][1],
               .min_words = 2U,
            }, w);
            if (len != 2U ||
                !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
               return 0U;
         }

         const struct pco_volcanic_reg layer =
            pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_RENDER_TGT_ID);
         const struct pco_volcanic_reg zero = pco_vreg(PCO_VOLCANIC_BANK_SC, 0);
         const struct pco_volcanic_reg hi = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 1);
         const struct pco_volcanic_reg imm = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3);
         const struct pco_volcanic_reg off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0);
         const struct pco_volcanic_reg carry = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1);
         const uint32_t cap = PVR_VOLCANIC_EOT_USC_MAX_DW;
         if (!emit_layer_op(out, cap, &n, PCO_VOLCANIC_INT_ALU_MUL, off, layer, zero, imm))
            return 0U;

         /* Split the low stride at bit 16 when the product can overflow.
          * Both partial products including the carry fit in 32 bits for
          * the 256 framebuffer layers supported by the driver.
          */
         if (stride_lo > UINT32_MAX / 255U) {
            if (!emit_layer_imm(out, cap, &n, stride_lo & 0xffffU) ||
                !emit_layer_op(out, cap, &n, PCO_VOLCANIC_INT_ALU_MUL, carry, layer, zero, imm) ||
                !eot_layer_shr16(out, &n, carry) ||
                !emit_layer_imm(out, cap, &n, stride_lo >> 16) ||
                !emit_layer_op(out, cap, &n, PCO_VOLCANIC_INT_ALU_MAD, carry, layer, carry, imm) ||
                !eot_layer_shr16(out, &n, carry) ||
                !emit_layer_op(out, cap, &n, PCO_VOLCANIC_INT_ALU_ADD, hi, hi, carry, zero))
               return 0U;
         }
         if (stride_hi &&
             (!emit_layer_imm(out, cap, &n, stride_hi) ||
              !emit_layer_op(out, cap, &n, PCO_VOLCANIC_INT_ALU_MAD, hi, layer, hi, imm)))
            return 0U;

         /* Native IADD takes low, offset and explicit high in src0..2.
          * The U8 encoding on src2 selects the high word, not a byte.
          */
         len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_ALT,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .dest_mask = true,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
            .dst1 = pco_vreg(PCO_VOLCANIC_BANK_BIT_PRED_DST, 0U),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
            .src1 = off,
            .src2 = hi,
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U64,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         }, w);
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;

         if (!emit_layer_imm(out, cap, &n, flags_hi))
            return 0U;

         /* Re-merge upper PBESTATE_STATE_WORD1 flags into sl1: sl1 += sl3, fw=W1, sf=W0. */
         len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
            .op = PCO_VOLCANIC_INT_TEST_NONE,
            .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
            .cc = PCO_VOLCANIC_CC_ALWAYS,
            .sf = PCO_VOLCANIC_SF_0,
            .fence_wait = 2U,
            .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
            .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .dest_mask = true,
            .dst0 = hi,
            .dst1 = pco_vreg_none(),
            .src0 = hi,
            .src1 = imm,
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
            .src2_fmt = PCO_VOLCANIC_INT_FMT_U8,
            .src3_fmt = PCO_VOLCANIC_INT_FMT_U8,
         }, w);
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;
      } else {
         /* Inline CTRL.LIMM sl0..sl2 <- PBE STATE_WORD0..2 (3 consecutive SLOT regs;
          * 2-dw CTRL.LIMM requires bcc=1 / W1[10]=1 on Volcanic silicon).
          */
         for (uint8_t s = 0U; s < 3U; s++) {
            len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
               .op = PCO_VOLCANIC_CTRL_LIMM,
               .bcc = 1U,
               .dst = s,
               .imm = state_words[s],
               .min_words = 2U,
            }, w);
            if (len != 2U ||
                !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
               return 0U;
         }
      }

      /* CTRL.WOP (0x8000021c): wait on output partition before every PBE emit
       * so prior EMITPIX reads complete before emitting or freeing the
       * pixel-output partition. Opt-in eot_no_wop and eot_no_wop_shipping
       * skip it for diagnostic bisection.
       */
      if (!eot_no_wop && !eot_no_wop_shipping) {
         len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
            .op = PCO_VOLCANIC_CTRL_WOP,
         }, w);
         if (len != 1U || w[0] != 0x8000021cU ||
             !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
            return 0U;
      }

      /* Intermediate MRT emits keep the pixel-output partition alive (wr_mode=2)
       * while still setting W1[29] (emit_tile_done) so PBE commits FBCDC tile
       * state for RT[0..N-2]; only the final emit issues EMITPIX.FREEP (wr_mode=3).
       */
      const bool shipping_end =
         eot_shipping || eot_shipping_fmt2 || eot_no_wop_shipping;
      len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_wait = layer_stride > 0U ? 1U : 0U,
         .fence_set = 1U,
         .wr_mode = is_last ? 3U : 2U,
         .end_flag = is_last && shipping_end,
         .emit_tile_done = !shipping_end,
         .fmt_src0 = eot_shipping_fmt2 ? 2U : 0U,
         .fmt_src1 = eot_shipping_fmt2 ? 2U : 0U,
         .write_mask = eot_shipping_fmt2 ? 1U : 0U,
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
         .src1 = pco_vreg_none(),
         .pout = 0U,
      }, w);
      if (len != 3U)
         return 0U;
      if (rt_count == 1U && layer_stride == 0U) {
         assert(w[0] == (eot_shipping_fmt2 ? 0x000270aaU
                                           : shipping_end ? 0x000070aaU : 0x000050aaU) &&
                w[1] == (eot_shipping_fmt2 ? 0x09000030U
                                           : shipping_end ? 0x01000030U : 0x21000030U) &&
                w[2] == (eot_shipping_fmt2 ? 0x8000100eU : 0x8000000eU));
      }
      if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
         return 0U;

      if (!is_last) {
         /* Drain EMITPIX D0 fence before overwriting sl0..sl2 or POUT. */
         static const uint32_t d0_nop[2] = { 0x0000029cU, 0x80040000U };
         if (!pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, d0_nop, 2U))
            return 0U;
      }
   }

   /* CTRL.END fw=1 (0x8000071c): wait EMITPIX.FREEP's D0 fence.
    * Opt-in PVR_VOLCANIC_G4A2_BISECT=eot_end_fw0, eot_shipping,
    * eot_shipping_fmt2, and eot_no_wop_shipping emit fw=0 (0x8000031c).
    */
   len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_END,
      .fence_wait = (eot_end_fw0 || eot_shipping ||
                     eot_shipping_fmt2 || eot_no_wop_shipping) ? 0U : 1U,
   }, w);
   if (len != 1U ||
       w[0] != ((eot_end_fw0 || eot_shipping ||
                 eot_shipping_fmt2 || eot_no_wop_shipping) ? 0x8000031cU : 0x8000071cU) ||
       !pvr_volcanic_usc_append(out, PVR_VOLCANIC_EOT_USC_MAX_DW, &n, w, len))
      return 0U;
   if (!pco_volcanic_validate_binary(out, n, NULL))
      return 0U;

   return n;
}

static uint32_t
pvr_volcanic_build_eot_cache_key(const struct pvr_volcanic_eot_rt *rts,
                                 uint32_t rt_count,
                                 uint32_t tile_buffer_regs,
                                 uint32_t samples,
                                 uint32_t key_words[static PVR_VOLCANIC_EOT_USC_KEY_WORDS],
                                 uint64_t *hash_out)
{
   bool any_tile_buffer = false;
   for (uint32_t rt = 0U; rt < rt_count; rt++) {
      if (rts[rt].in_tile_buffer) {
         any_tile_buffer = true;
         break;
      }
   }

   key_words[0] = rt_count;
   key_words[1] = any_tile_buffer ? tile_buffer_regs : 0U;
   key_words[2] = any_tile_buffer ? samples : 0U;
   key_words[3] = any_tile_buffer ? 1U : 0U;

   for (uint32_t rt = 0U; rt < rt_count; rt++) {
      uint32_t *dst = &key_words[4U + rt * 9U];
      const struct pvr_volcanic_eot_rt *r = &rts[rt];
      dst[0] = r->state_words[0];
      dst[1] = r->state_words[1];
      dst[2] = r->state_words[2];
      dst[3] = (uint32_t)(r->layer_stride & 0xffffffffULL);
      dst[4] = (uint32_t)(r->layer_stride >> 32);
      if (r->in_tile_buffer) {
         dst[5] = 1U |
                  ((uint32_t)r->tile_buffer_idx << 8) |
                  ((uint32_t)r->dwords << 16);
         dst[6] = r->pout_offset;
         dst[7] = (uint32_t)(r->tile_buffer_addr & 0xffffffffULL);
         dst[8] = (uint32_t)(r->tile_buffer_addr >> 32);
      } else {
         dst[5] = 0U;
         dst[6] = 0U;
         dst[7] = 0U;
         dst[8] = 0U;
      }
   }

   const uint32_t key_len = 4U + rt_count * 9U;
   uint64_t h = (uint64_t)key_len * UINT64_C(0x9e3779b97f4a7c15);
   for (uint32_t i = 0U; i < key_len; i++)
      h = (h ^ (uint64_t)key_words[i]) * UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 31;
   *hash_out = h;
   return key_len;
}

static __attribute__((noinline)) bool
pvr_volcanic_setup_eot(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                       struct pvr_volcanic_sub_cmd *sub_cmd,
                       const struct pvr_volcanic_eot_rt *rts,
                       uint32_t rt_count,
                       uint32_t tile_buffer_regs)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_volcanic_eot_cache *l1_cache = &cmd_buffer->last_eot;
   struct pvr_winsys_heap *usc_heap = device->heaps.usc_heap;
   struct pvr_winsys_heap *pds_heap = device->heaps.pds_heap;

   const bool env_cacheable =
      device->volcanic.cache_env_opts && !device->volcanic.g4a2_bisect;
   /* Lock-free L1 fast path for back-to-back single on-chip non-layered RTs. */
   const bool l1_cacheable =
      env_cacheable && rt_count == 1U && !rts[0].in_tile_buffer &&
      !rts[0].layer_stride;
   if (l1_cacheable && l1_cache->usc_dwords &&
       memcmp(l1_cache->state_words, rts[0].state_words,
              sizeof(l1_cache->state_words)) == 0) {
      sub_cmd->eot_usc_dwords = l1_cache->usc_dwords;
      memcpy(sub_cmd->eot_usc_words, l1_cache->usc_words,
             PVR_DW_TO_BYTES(l1_cache->usc_dwords));
      sub_cmd->eot_pds_data_offset = l1_cache->pds_data_offset;
      return true;
   }

   if (!cmd_buffer->eot_cache && env_cacheable)
      cmd_buffer->eot_cache = pvr_volcanic_eot_usc_cache_get(device);
   struct pvr_volcanic_eot_usc_cache *dev_cache = cmd_buffer->eot_cache;
   const bool dev_cacheable =
      env_cacheable && dev_cache && usc_heap && pds_heap &&
      device->suballoc_usc.heap && device->suballoc_pds.heap &&
      rt_count >= 1U && rt_count <= PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS;

   uint32_t key_words[PVR_VOLCANIC_EOT_USC_KEY_WORDS];
   uint32_t key_len = 0U;
   uint64_t h = 0U;
   if (dev_cacheable) {
      key_len = pvr_volcanic_build_eot_cache_key(
         rts, rt_count, tile_buffer_regs, sub_cmd->samples, key_words, &h);
      simple_mtx_lock(&dev_cache->mtx);
      const uint32_t count = dev_cache->count;
      for (uint32_t i = 0U; i < count; i++) {
         const struct pvr_volcanic_eot_usc_cache_entry *e =
            &dev_cache->entries[i];
         if (e->valid && e->hash == h && e->key_len == key_len &&
             memcmp(e->key_words, key_words, key_len * sizeof(uint32_t)) == 0) {
            const uint32_t *src_words =
               e->usc_words_heap ? e->usc_words_heap : e->usc_words_inline;
            sub_cmd->eot_usc_dwords = e->usc_dwords;
            memcpy(sub_cmd->eot_usc_words, src_words,
                   PVR_DW_TO_BYTES(e->usc_dwords));
            sub_cmd->eot_pds_data_offset = e->pds_data_offset;
            simple_mtx_unlock(&dev_cache->mtx);
            if (l1_cacheable &&
                sub_cmd->eot_usc_dwords <= ARRAY_SIZE(l1_cache->usc_words)) {
               memcpy(l1_cache->state_words, rts[0].state_words,
                      sizeof(l1_cache->state_words));
               memcpy(l1_cache->usc_words, sub_cmd->eot_usc_words,
                      PVR_DW_TO_BYTES(sub_cmd->eot_usc_dwords));
               l1_cache->pds_data_offset = sub_cmd->eot_pds_data_offset;
               l1_cache->usc_dwords = sub_cmd->eot_usc_dwords;
            }
            return true;
         }
      }
      simple_mtx_unlock(&dev_cache->mtx);
   }

   uint32_t temps = 0U;
   sub_cmd->eot_usc_dwords = pvr_volcanic_build_eot_usc_path_a(
      device, rts, rt_count, tile_buffer_regs, sub_cmd->samples, &temps,
      sub_cmd->eot_usc_words);
   if (!sub_cmd->eot_usc_dwords) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }

   if (dev_cacheable &&
       sub_cmd->eot_usc_dwords <= PVR_VOLCANIC_EOT_USC_MAX_DW) {
      const uint32_t cache_line =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
      const size_t code_bytes = PVR_DW_TO_BYTES(sub_cmd->eot_usc_dwords);
      const size_t padded_bytes = code_bytes + ROGUE_MAX_INSTR_BYTES;
      uint32_t *words_heap = NULL;
      if (sub_cmd->eot_usc_dwords > PVR_VOLCANIC_EOT_USC_INLINE_DW) {
         words_heap = vk_alloc(&device->vk.alloc, code_bytes, 4U,
                               VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      }
      const bool words_ok =
         sub_cmd->eot_usc_dwords <= PVR_VOLCANIC_EOT_USC_INLINE_DW ||
         words_heap != NULL;
      struct pvr_suballoc_bo *usc_bo = NULL;
      struct pvr_bo *new_pds_slab = NULL;
      if (words_ok &&
          pvr_bo_suballoc(&device->suballoc_usc, padded_bytes, cache_line,
                          false, &usc_bo) == VK_SUCCESS &&
          usc_bo->dev_addr.addr >= usc_heap->base_addr.addr) {
         void *usc_map = pvr_bo_suballoc_get_map_addr(usc_bo);
         memcpy(usc_map, sub_cmd->eot_usc_words, code_bytes);
         memset((uint8_t *)usc_map + code_bytes, 0, ROGUE_MAX_INSTR_BYTES);

         const pvr_dev_addr_t exec_off =
            PVR_DEV_ADDR(usc_bo->dev_addr.addr - usc_heap->base_addr.addr);
         struct pvr_volcanic_compute_pds_prog pds = { 0 };
         pvr_volcanic_emit_eot_pds(&device->pdevice->dev_info, exec_off, temps,
                                   &pds);
         assert(pds.code_size_dw == 0U && pds.data_size_dw > 0U);
         const size_t data_bytes = PVR_DW_TO_BYTES(pds.data_size_dw);
         const size_t data_aligned = ALIGN_POT(data_bytes, 16U);

         /* Dedicated single-page PDS slab avoids pinning 128 KiB slabs inside
          * the shared suballoc_pds bump allocator.
          */
         bool have_slab = false;
         simple_mtx_lock(&dev_cache->mtx);
         have_slab = dev_cache->pds_slab != NULL;
         simple_mtx_unlock(&dev_cache->mtx);
         if (!have_slab && data_aligned <= PVR_VOLCANIC_EOT_PDS_SLOT_BYTES) {
            const size_t slab_bytes =
               PVR_VOLCANIC_EOT_USC_CACHE_SIZE *
               PVR_VOLCANIC_EOT_PDS_SLOT_BYTES;
            if (pvr_bo_alloc(device, pds_heap, slab_bytes, 16U,
                             PVR_BO_ALLOC_FLAG_CPU_MAPPED,
                             &new_pds_slab) == VK_SUCCESS) {
               if (new_pds_slab->vma->dev_addr.addr < pds_heap->base_addr.addr ||
                   new_pds_slab->vma->dev_addr.addr - pds_heap->base_addr.addr >
                      pds_heap->size - slab_bytes ||
                   new_pds_slab->vma->dev_addr.addr - pds_heap->base_addr.addr >
                      UINT32_MAX - slab_bytes) {
                  pvr_bo_free(device, new_pds_slab);
                  new_pds_slab = NULL;
               }
            }
         }

         if (data_aligned <= PVR_VOLCANIC_EOT_PDS_SLOT_BYTES &&
             (have_slab || new_pds_slab)) {
            simple_mtx_lock(&dev_cache->mtx);
            if (!dev_cache->pds_slab && new_pds_slab) {
               dev_cache->pds_slab = new_pds_slab;
               new_pds_slab = NULL;
            }
            const uint32_t count = dev_cache->count;
            for (uint32_t i = 0U; i < count; i++) {
               const struct pvr_volcanic_eot_usc_cache_entry *e =
                  &dev_cache->entries[i];
               if (e->valid && e->hash == h && e->key_len == key_len &&
                   memcmp(e->key_words, key_words,
                          key_len * sizeof(uint32_t)) == 0) {
                  sub_cmd->eot_pds_data_offset = e->pds_data_offset;
                  simple_mtx_unlock(&dev_cache->mtx);
                  if (new_pds_slab)
                     pvr_bo_free(device, new_pds_slab);
                  pvr_bo_suballoc_free(usc_bo);
                  vk_free(&device->vk.alloc, words_heap);
                  if (l1_cacheable &&
                      sub_cmd->eot_usc_dwords <=
                         ARRAY_SIZE(l1_cache->usc_words)) {
                     memcpy(l1_cache->state_words, rts[0].state_words,
                            sizeof(l1_cache->state_words));
                     memcpy(l1_cache->usc_words, sub_cmd->eot_usc_words,
                            code_bytes);
                     l1_cache->pds_data_offset = sub_cmd->eot_pds_data_offset;
                     l1_cache->usc_dwords = sub_cmd->eot_usc_dwords;
                  }
                  return true;
               }
            }
            if (dev_cache->pds_slab &&
                count < PVR_VOLCANIC_EOT_USC_CACHE_SIZE) {
               const size_t slot_off =
                  (size_t)count * PVR_VOLCANIC_EOT_PDS_SLOT_BYTES;
               uint8_t *pds_map =
                  (uint8_t *)dev_cache->pds_slab->bo->map + slot_off;
               memcpy(pds_map, pds.data, data_bytes);
               if (data_bytes < PVR_VOLCANIC_EOT_PDS_SLOT_BYTES)
                  memset(pds_map + data_bytes, 0,
                         PVR_VOLCANIC_EOT_PDS_SLOT_BYTES - data_bytes);
               const uint32_t pds_data_offset = (uint32_t)(
                  (dev_cache->pds_slab->vma->dev_addr.addr + slot_off) -
                  pds_heap->base_addr.addr);

               struct pvr_volcanic_eot_usc_cache_entry *e =
                  &dev_cache->entries[count];
               e->valid = true;
               e->hash = h;
               e->key_len = key_len;
               memcpy(e->key_words, key_words, key_len * sizeof(uint32_t));
               e->usc_bo = usc_bo;
               e->usc_dev_addr = usc_bo->dev_addr;
               e->pds_data_offset = pds_data_offset;
               e->usc_dwords = sub_cmd->eot_usc_dwords;
               if (words_heap) {
                  memcpy(words_heap, sub_cmd->eot_usc_words, code_bytes);
                  e->usc_words_heap = words_heap;
               } else {
                  memcpy(e->usc_words_inline, sub_cmd->eot_usc_words,
                         code_bytes);
                  e->usc_words_heap = NULL;
               }
               dev_cache->count = count + 1U;
               sub_cmd->eot_pds_data_offset = pds_data_offset;
               simple_mtx_unlock(&dev_cache->mtx);
               if (new_pds_slab)
                  pvr_bo_free(device, new_pds_slab);
               if (l1_cacheable &&
                   sub_cmd->eot_usc_dwords <= ARRAY_SIZE(l1_cache->usc_words)) {
                  memcpy(l1_cache->state_words, rts[0].state_words,
                         sizeof(l1_cache->state_words));
                  memcpy(l1_cache->usc_words, sub_cmd->eot_usc_words,
                         code_bytes);
                  l1_cache->pds_data_offset = pds_data_offset;
                  l1_cache->usc_dwords = sub_cmd->eot_usc_dwords;
               }
               return true;
            }
            simple_mtx_unlock(&dev_cache->mtx);
         }
         if (new_pds_slab)
            pvr_bo_free(device, new_pds_slab);
      }
      if (usc_bo)
         pvr_bo_suballoc_free(usc_bo);
      vk_free(&device->vk.alloc, words_heap);
   }

   pvr_dev_addr_t usc_addr;
   if (!pvr_volcanic_cmd_get_cached_usc(cmd_buffer, sub_cmd->eot_usc_words,
                                        sub_cmd->eot_usc_dwords, &usc_addr))
      return false;

   const pvr_dev_addr_t exec_off =
      PVR_DEV_ADDR(usc_addr.addr - device->heaps.usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog pds = { 0 };
   pvr_volcanic_emit_eot_pds(&device->pdevice->dev_info, exec_off, temps, &pds);
   if (!pvr_volcanic_cmd_upload_pds(cmd_buffer, pds.data, pds.data_size_dw,
                                     NULL, 0U, &sub_cmd->eot_pds_data_offset, NULL))
      return false;

   if (l1_cacheable &&
       sub_cmd->eot_usc_dwords <= ARRAY_SIZE(l1_cache->usc_words)) {
      memcpy(l1_cache->state_words, rts[0].state_words,
             sizeof(l1_cache->state_words));
      memcpy(l1_cache->usc_words, sub_cmd->eot_usc_words,
             PVR_DW_TO_BYTES(sub_cmd->eot_usc_dwords));
      l1_cache->pds_data_offset = sub_cmd->eot_pds_data_offset;
      l1_cache->usc_dwords = sub_cmd->eot_usc_dwords;
   }

   return true;
}

static uint32_t
pvr_volcanic_build_bgnd_load_usc(unsigned bytes,
                                 enum pvr_pbe_accum_format accum_fmt,
                                 unsigned accum_bytes,
                                 bool raw,
                                 uint32_t samples,
                                 uint32_t out[static 32])
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   if (samples > 1U) {
      ASSERTED const bool ok =
         emit_sample_lookup(out, 32U, &n, pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2U));
      assert(ok);
   }

   /* Pack screen-space pixel coordinates (sr27=x, sr29=y) into r0 (sf=W0). */
   out[n++] = 0x4301e1e0U;
   out[n++] = 0xd091a13aU;

   const unsigned outputs = DIV_ROUND_UP(accum_bytes, 4U);

   /* A raw unsigned view yields one accumulator word per sample channel.
    * Normalized and F16-accumulated views sample RGBA floats for USC packing.
    */
   len = pco_volcanic_encode_smp(&(struct pco_volcanic_smp){
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_wait = 1U,
      .fence_set = 0U,
      .dmn = 1U,
      .lodm = 1U,
      .chan = raw ? outputs - 1 : 3,
      .sb_mode = 3U,
      .fcnorm = !raw,
      .sno = samples > 1U,
      .img_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
      .smp_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
      .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
      .lod = pco_vreg(PCO_VOLCANIC_BANK_SH, 4U),
      .img_off = { 1U, 0U, 0U, 0U },
   }, w);
   assert(len == 3U && n + len <= 32U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   /* CTRL.OLCHK (0x800101dc) before pixel-output write. */
   out[n++] = 0x800101dcU;

   /* Drain SMP Desched-Fence D0 (0x0000029c 0x80040000) so r0..r3 are ready. */
   out[n++] = 0x0000029cU;
   out[n++] = 0x80040000U;

   unsigned pck_idx_addr = 59U;
   unsigned channels = 4U;
   if (!raw) {
      pvr_volcanic_bgnd_load_pck_info(bytes,
                                      accum_fmt,
                                      &pck_idx_addr,
                                      &channels);
   }

   for (unsigned i = 0; i < outputs; ++i) {
      if (!raw) {
         len = pco_volcanic_encode_mov(&(struct pco_volcanic_mov){
            .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = 1U,
            .fence_set = 1U,
            .fence_wait = 0U,
            .elem_size = 0U,
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 4U),
            .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, i * channels),
            .bst_len = pco_vreg_none(),
            .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
            .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, pck_idx_addr),
            .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, channels),
         }, w);
         assert(len > 0U && n + len <= 32U);
         memcpy(&out[n], w, len * sizeof(uint32_t));
         n += len;

         /* Drain MOV PCK Desched-Fence D0 before POUTWRITE reads r4. */
         out[n++] = 0x0000029cU;
         out[n++] = 0x80040000U;
      }

      len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 1U,
         .fence_wait = 0U,
         .wr_mode = 1U,
         .end_flag = i + 1 == outputs,
         .fmt_src0 = 2U,
         .fmt_src1 = 1U,
         .write_mask = 2U,
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, raw ? i : 4U),
         .src1 = pco_vreg_none(),
         .pout = i,
      }, w);
      assert(len > 0U && n + len <= 32U);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;

      if (i + 1 < outputs) {
         /* Drain Desched-Fence D0 before the next D0-setting instruction. */
         assert(n + 2U <= 32U);
         out[n++] = 0x0000029cU;
         out[n++] = 0x80040000U;
      }
   }

   /* CTRL.END (0x8000031c) */
   assert(n + 1U <= 32U);
   out[n++] = 0x8000031cU;

   return n;
}

static void
pvr_volcanic_bgnd_load_prepare_image(const struct pvr_image_view *iview,
                                     uint32_t view_index,
                                     uint64_t img_words[4],
                                     unsigned *out_bytes,
                                     enum pvr_pbe_accum_format *out_accum_fmt,
                                     unsigned *out_accum_bytes,
                                     bool *out_raw)
{
   const struct pvr_image *img = pvr_image_view_get_image(iview);
   memcpy(img_words, iview->image_state[0].words, 16U);
   memcpy(img_words + 2U, iview->image_state[0].meta, 16U);
   if (view_index && img->memlayout != PVR_MEMLAYOUT_3DTWIDDLED) {
      /* The unshifted address occupies WORD1[44:0] in both stride and
       * twiddled descriptors. Preserve the layout-specific upper fields;
       * the image view already includes baseArrayLayer.
       */
      const uint64_t offset = (uint64_t)view_index * img->planes[0].layer_size;
      assert((img_words[1] & BITFIELD64_MASK(45)) + offset <= BITFIELD64_MASK(45));
      img_words[1] += offset;
   }
   const unsigned bytes = vk_format_get_blocksize(iview->vk.format);
   const enum pvr_pbe_accum_format accum_fmt =
      pvr_rogue_get_pbe_accum_format(iview->vk.format);
   const unsigned accum_bytes =
      pvr_get_pbe_accum_format_size_in_bytes(iview->vk.format);
   /* A normalized fetch and signed repack maps INT_MIN to -INT_MAX.
    * Fetch sub-dword SINT texels as one unsigned lane instead: R8G8_SINT
    * already has both bytes in the order needed by the accumulator.
    */
   const bool narrow_sint = bytes <= 2U && vk_format_is_sint(iview->vk.format);
   const bool raw =
      bytes == accum_bytes &&
      (narrow_sint || bytes == 4U || bytes == 8U || bytes == 12U || bytes == 16U) &&
      accum_fmt != PVR_PBE_ACCUM_FORMAT_U8 &&
      accum_fmt != PVR_PBE_ACCUM_FORMAT_S8;
   if (raw || bytes == 6U) {
      /* Fetch the stored accumulator bits directly. RGB16 needs a
       * three-channel fetch to preserve the six-byte texel stride.
       */
      pvr_cmd_struct(TEXSTATE_IMAGE_WORD0) image =
         pvr_csb_unpack(img_words, TEXSTATE_IMAGE_WORD0);
      switch (bytes) {
      case 1: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U8; break;
      case 2: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U16; break;
      case 4: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U32; break;
      case 6: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U16U16U16; break;
      case 8: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U32U32; break;
      case 12: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U32U32U32; break;
      case 16: image.texformat = VOLCANIC_TEXSTATE_FORMAT_U32U32U32U32; break;
      default: UNREACHABLE("unsupported raw render target");
      }
      image.swiz0 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_0;
      image.swiz1 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_1;
      image.swiz2 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_2;
      image.swiz3 = VOLCANIC_TEXSTATE_SWIZ_SRCCHAN_3;
      pvr_cmd_pack(TEXSTATE_IMAGE_WORD0)(img_words, &image);
   }
   *out_bytes = bytes;
   *out_accum_fmt = accum_fmt;
   *out_accum_bytes = accum_bytes;
   *out_raw = raw;
}

struct pvr_volcanic_bgnd_mrt_rt {
   bool is_clear;
   bool in_tile_buffer;
   uint8_t tile_buffer_idx;
   uint8_t tile_offset_dw;
   uint8_t pout_offset;
   uint8_t load_tex_slot;
   uint8_t load_outputs;
   uint8_t load_pck_idx_addr;
   uint8_t load_channels;
   bool load_raw;
   bool volume;
   uint32_t zslice;
   uint8_t clear_word_count;
   uint32_t clear_words[PVR_CLEAR_COLOR_ARRAY_SIZE];
};

static bool
pvr_volcanic_emit_bgnd_tile_store(uint32_t tb_sh_start,
                                  uint8_t tile_buffer_idx,
                                  uint8_t tile_offset_dw,
                                  uint8_t src_temp_reg,
                                  uint8_t off_temp_reg,
                                  enum pco_volcanic_cc store_cc,
                                  uint32_t *out,
                                  unsigned out_cap,
                                  uint32_t *n)
{
   uint32_t w[4];
   unsigned len;
   const uint32_t sr_st =
      (tile_offset_dw < 4U) ? (PCO_VOLCANIC_SR_TILE_ST0 + tile_offset_dw)
                            : (PCO_VOLCANIC_SR_TILE_ST4 + tile_offset_dw - 4U);
   const uint16_t addr_sh = (uint16_t)(tb_sh_start + (uint32_t)tile_buffer_idx * 2U);

   /* r_off = sr(TILE_ST*), sf=W0. */
   len = pco_volcanic_encode_bit(&(struct pco_volcanic_bit){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_0,
      .fence_wait = 0U,
      .mask_en = false,
      .tst_op0 = 2U,
      .src_sel = 2U,
      .lut = 0xccccU,
      .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, off_temp_reg),
      .dst1 = pco_vreg_none(),
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_SR, sr_st),
      .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
      .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
   }, w);
   if (!pvr_volcanic_usc_append(out, out_cap, n, w, len))
      return false;

   /* Cached write-back DMA.ST via hardware SH base + TEMP offset:
    * sf=5 (W1), fw=1 (W0: src_temp_reg + off_temp_reg).
    */
   len = pco_volcanic_encode_dma(&(struct pco_volcanic_dma){
      .op = PCO_VOLCANIC_DMA_ST,
      .cc = store_cc,
      .sf = 5U,
      .fence_set = 0U,
      .fence_wait = 1U,
      .cache_bypass = false,
      .cache_coherent = false,
      .data = pco_vreg(PCO_VOLCANIC_BANK_TEMP, src_temp_reg),
      .index = pco_vreg_none(),
      .addr_base = pco_vreg(PCO_VOLCANIC_BANK_SH, addr_sh),
      .addr_off = pco_vreg(PCO_VOLCANIC_BANK_TEMP, off_temp_reg),
      .dst = pco_vreg_none(),
      .stride_src = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
      .burst_bytes = pco_vreg(PCO_VOLCANIC_BANK_IMM, 4U),
      .elem_count = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1U),
      .aux_state = pco_vreg_none(),
   }, w);
   return pvr_volcanic_usc_append(out, out_cap, n, w, len);
}

static bool
pvr_volcanic_emit_bgnd_psb_wr(uint8_t src_temp_reg,
                              uint8_t pout_idx,
                              uint8_t fence_wait,
                              bool is_last_psb,
                              bool is_last,
                              uint32_t *out,
                              unsigned out_cap,
                              uint32_t *n)
{
   static const uint32_t d0_nop[2] = { 0x0000029cU, 0x80040000U };
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_psb_wr(&(struct pco_volcanic_psb_wr){
      .cc = PCO_VOLCANIC_CC_ALWAYS,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = fence_wait,
      .wr_mode = 1U,
      .end_flag = is_last_psb,
      .fmt_src0 = 2U,
      .fmt_src1 = 1U,
      .write_mask = 2U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, src_temp_reg),
      .src1 = pco_vreg_none(),
      .pout = pout_idx,
   }, w);
   if (!pvr_volcanic_usc_append(out, out_cap, n, w, len))
      return false;

   return is_last || pvr_volcanic_usc_append(out, out_cap, n, d0_nop, 2U);
}

static bool
pvr_volcanic_emit_bgnd_w1_drain(uint32_t *tb_w1_slot_mask,
                                uint32_t *tb_w1_bank_mask,
                                uint32_t *out,
                                unsigned out_cap,
                                uint32_t *n)
{
   /* Drain tile-buffer DMA.ST Wait-Fence W1 before reusing slots/banks or POUT. */
   uint32_t w[4];
   const unsigned len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
      .op = PCO_VOLCANIC_CTRL_NOP,
      .fence_wait = 2U,
   }, w);
   if (!pvr_volcanic_usc_append(out, out_cap, n, w, len))
      return false;
   *tb_w1_slot_mask = 0U;
   *tb_w1_bank_mask = 0U;
   return true;
}

static uint32_t
pvr_volcanic_build_bgnd_mrt_usc(const struct pvr_volcanic_bgnd_mrt_rt *rts,
                                unsigned rt_count,
                                unsigned lod_sh_reg,
                                unsigned tb_sh_start,
                                uint32_t preserve_pouts,
                                unsigned tile_clear_samples,
                                unsigned load_samples,
                                uint32_t *out,
                                unsigned out_cap)
{
   unsigned total_writes = util_bitcount(preserve_pouts);
   unsigned psb_writes = total_writes;
   for (unsigned r = 0U; r < rt_count; r++) {
      const unsigned cnt = rts[r].is_clear ? rts[r].clear_word_count : rts[r].load_outputs;
      total_writes += cnt;
      if (!rts[r].in_tile_buffer)
         psb_writes += cnt;
   }
   if (total_writes == 0U)
      return 0U;

   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;
   unsigned emitted = 0U;
   unsigned psb_emitted = 0U;
   static const uint32_t olchk_word = 0x800101dcU;
   static const uint32_t d0_nop[2] = { 0x0000029cU, 0x80040000U };
   static const uint32_t coord_pack[2] = { 0x4301e1e0U, 0xd091a13aU };
   static const uint32_t end_word = 0x8000031cU;

   /* Emit CTRL.OLCHK once before any tile-buffer or pixel-output write so
    * BGND overlaps synchronize with subsequent draws on both POUT and TB.
    */
   if (!pvr_volcanic_usc_append(out, out_cap, &n, &olchk_word, 1U))
      return 0U;

   /* Unlike background fills, scissored draws have uncovered helper lanes.
    * Predicate tile-buffer stores on coverage as for ordinary FS outputs.
    */
   if (tile_clear_samples) {
      const unsigned sr = tile_clear_samples == 1 ? PCO_VOLCANIC_SR_VALID_MASK
                                                  : PCO_VOLCANIC_SR_INPUT_COV_MASK;
      len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
         .op = PCO_VOLCANIC_INT_TEST_NEQ,
         .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
         .cc = PCO_VOLCANIC_CC_ALWAYS,
         .sf = PCO_VOLCANIC_SF_0,
         .res_fmt = PCO_VOLCANIC_INT_ALU_MOV_TEST,
         .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .pred_out_en = true,
         .dst0 = pco_vreg_none(),
         .dst1 = pco_vreg_none(),
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_SR, sr),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0),
         .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
         .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
      }, w);
      if (!pvr_volcanic_usc_append(out, out_cap, &n, w, len))
         return 0;
   }

   /* Emit tile-buffer writes before on-chip PSB_WRs so PSB_WR end_flag stays last.
    * r0 holds coord_pack across both passes once packed; r4..r7 (bank 0) and
    * r12..r15 (bank 1) ping-pong raw SMP/clear data and packed non-raw LOAD data;
    * r8..r11 and r16..r19 hold TILE_ST offsets in an 8-way ring (each
    * tile_buffer plane has a planar 4 KiB stride).
    */
   bool coord_packed = false;
   uint32_t tb_w1_slot_mask = 0U;
   uint32_t tb_w1_bank_mask = 0U;
   unsigned tb_ring = 0U;
   unsigned raw_bank = 0U;

   for (unsigned pass = 0U; pass < 2U; pass++) {
      const bool want_tb = (pass == 0U);
      if (pass == 1U && (tb_w1_slot_mask != 0U || tb_w1_bank_mask != 0U)) {
         if (!pvr_volcanic_emit_bgnd_w1_drain(&tb_w1_slot_mask, &tb_w1_bank_mask,
                                              out, out_cap, &n))
            return 0U;
      }
      /* A fragment replaces the pixel's entire on-chip output. Translucency
       * orders the draw, but omitted POUTs still need explicit feedback.
       * Tile-buffer stores, in contrast, only touch the addressed words.
       */
      if (!want_tb) {
         u_foreach_bit(pout, preserve_pouts) {
            len = pco_volcanic_encode_psb_rd(&(struct pco_volcanic_psb_rd){
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = PCO_VOLCANIC_SF_1,
               .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 1),
               .pout = pout,
            }, w);
            if (!pvr_volcanic_usc_append(out, out_cap, &n, w, len) ||
                !pvr_volcanic_usc_append(out, out_cap, &n, d0_nop, 2))
               return 0;
            emitted++;
            psb_emitted++;
            if (!pvr_volcanic_emit_bgnd_psb_wr(1, pout, 0, psb_emitted == psb_writes,
                                               emitted == total_writes, out, out_cap, &n))
               return 0;
         }
      }
      for (unsigned r = 0U; r < rt_count; r++) {
         const struct pvr_volcanic_bgnd_mrt_rt *rt = &rts[r];
         if (rt->in_tile_buffer != want_tb)
            continue;
         if (rt->is_clear) {
            for (unsigned i = 0U; i < rt->clear_word_count; i++) {
               unsigned slot = 0U;
               unsigned bank = 0U;
               if (rt->in_tile_buffer) {
                  slot = tb_ring & 7U;
                  bank = slot >> 2;
                  if ((tb_w1_slot_mask & BITFIELD_BIT(slot)) ||
                      (tb_w1_bank_mask & BITFIELD_BIT(bank))) {
                     if (!pvr_volcanic_emit_bgnd_w1_drain(&tb_w1_slot_mask,
                                                          &tb_w1_bank_mask,
                                                          out, out_cap, &n))
                        return 0U;
                  }
               }
               const uint8_t data_reg = rt->in_tile_buffer
                  ? (uint8_t)((bank ? 12U : 4U) + (slot & 3U))
                  : 1U;
               const uint8_t off_reg = (uint8_t)((slot < 4U) ? (8U + slot) : (16U + (slot & 3U)));
               len = pco_volcanic_encode_ctrl(&(struct pco_volcanic_ctrl){
                  .op = PCO_VOLCANIC_CTRL_LIMM,
                  .bcc = 1U,
                  .dst = 0U,
                  .imm = rt->clear_words[i],
                  .min_words = 2U,
               }, w);
               if (len != 2U || !pvr_volcanic_usc_append(out, out_cap, &n, w, len))
                  return 0U;

               len = pco_volcanic_encode_int(&(struct pco_volcanic_int){
                  .op = PCO_VOLCANIC_INT_TEST_NONE,
                  .alu_mode = PCO_VOLCANIC_INT_MODE_ALU,
                  .cc = PCO_VOLCANIC_CC_ALWAYS,
                  .sf = PCO_VOLCANIC_SF_0,
                  .fence_wait = 0U,
                  .res_fmt = PCO_VOLCANIC_INT_ALU_ADD,
                  .dst_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .dest_mask = true,
                  .dst0 = pco_vreg(PCO_VOLCANIC_BANK_TEMP, data_reg),
                  .dst1 = pco_vreg_none(),
                  .src0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
                  .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src3 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
                  .src0_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src1_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src2_fmt = PCO_VOLCANIC_INT_FMT_U32,
                  .src3_fmt = PCO_VOLCANIC_INT_FMT_U32,
               }, w);
               if (!pvr_volcanic_usc_append(out, out_cap, &n, w, len))
                  return 0U;

               if (rt->in_tile_buffer) {
                  if (!pvr_volcanic_emit_bgnd_tile_store(
                         tb_sh_start, rt->tile_buffer_idx, rt->tile_offset_dw + i,
                         data_reg, off_reg,
                         tile_clear_samples ? PCO_VOLCANIC_CC_P0 : PCO_VOLCANIC_CC_EXEC_MASK,
                         out, out_cap, &n))
                     return 0U;
                  tb_w1_slot_mask |= BITFIELD_BIT(slot);
                  tb_ring++;
               } else {
                  const bool is_last_psb = (++psb_emitted == psb_writes);
                  const bool is_last = (emitted + 1U == total_writes);
                  if (!pvr_volcanic_emit_bgnd_psb_wr(
                         data_reg, rt->pout_offset + i, 1U, is_last_psb, is_last,
                         out, out_cap, &n))
                     return 0U;
               }
               emitted++;
            }
            continue;
         }

         unsigned smp_bank = 0U;
         if (rt->in_tile_buffer && rt->load_raw) {
            smp_bank = raw_bank;
            raw_bank ^= 1U;
         }
         if (rt->in_tile_buffer && (tb_w1_bank_mask & BITFIELD_BIT(smp_bank))) {
            /* Drain W1 before SMP overwrites this data bank. */
            if (!pvr_volcanic_emit_bgnd_w1_drain(&tb_w1_slot_mask,
                                                 &tb_w1_bank_mask,
                                                 out, out_cap, &n))
               return 0U;
         }

         if (!coord_packed) {
            if (load_samples > 1U &&
                !emit_sample_lookup(out, out_cap, &n,
                                    pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2U)))
               return 0U;
            /* Pack screen-space pixel coordinates (sr27=x, sr29=y) into r0 (sf=W0). */
            if (!pvr_volcanic_usc_append(out, out_cap, &n, coord_pack, 2U))
               return 0U;
            coord_packed = true;
         }

         /* The Z coordinate and the sample lookup word share r2. */
         assert(!rt->volume || load_samples <= 1U);
         if (rt->volume) {
            /* The unnormalized nearest fetch needs a third coordinate in
             * r2. Unlike PBE, SMP doesn't add the render target ID for us.
             */
            const struct pco_volcanic_reg z = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 2);
            const struct pco_volcanic_reg layer =
               pco_vreg(PCO_VOLCANIC_BANK_SR, PCO_VOLCANIC_SR_RENDER_TGT_ID);
            if (!emit_layer_imm(out, out_cap, &n, rt->zslice) ||
                !emit_layer_op(out, out_cap, &n, PCO_VOLCANIC_INT_ALU_ADD, z, layer,
                               pco_vreg(PCO_VOLCANIC_BANK_SLOT, 3),
                               pco_vreg(PCO_VOLCANIC_BANK_SC, 0)))
               return 0U;
            len = pco_volcanic_encode_mov(&(struct pco_volcanic_mov){
               .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = 1U,
               .fence_set = 1U,
               .dst = z,
               .src = z,
               .bst_len = pco_vreg_none(),
               .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0),
               .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, 84), /* U32 to F32 */
               .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, 1),
            }, w);
            if (!pvr_volcanic_usc_append(out, out_cap, &n, w, len) ||
                !pvr_volcanic_usc_append(out, out_cap, &n, d0_nop, 2U))
               return 0U;
         }

         const uint8_t smp_dst = smp_bank ? 12U : 4U;
         len = pco_volcanic_encode_smp(&(struct pco_volcanic_smp){
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_wait = 1U,
            .fence_set = 0U,
            .dmn = rt->volume ? 2U : 1U,
            .lodm = 1U,
            .chan = rt->load_raw ? rt->load_outputs - 1U : 3U,
            .sb_mode = 3U,
            .fcnorm = !rt->load_raw,
            .sno = load_samples > 1U,
            .img_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
            .smp_base = pco_vreg(PCO_VOLCANIC_BANK_SH, 0U),
            .coord = pco_vreg(PCO_VOLCANIC_BANK_TEMP, 0U),
            .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, smp_dst),
            .lod = pco_vreg(PCO_VOLCANIC_BANK_SH, lod_sh_reg),
            .img_off = {
               (rt->load_tex_slot >> 0) & 1U,
               (rt->load_tex_slot >> 1) & 1U,
               (rt->load_tex_slot >> 2) & 1U,
               (rt->load_tex_slot >> 3) & 1U,
            },
         }, w);
         if (len != 3U || !pvr_volcanic_usc_append(out, out_cap, &n, w, len) ||
             !pvr_volcanic_usc_append(out, out_cap, &n, d0_nop, 2U))
            return 0U;

         for (unsigned i = 0U; i < rt->load_outputs; i++) {
            unsigned slot = 0U;
            uint8_t off_reg = 8U;
            if (rt->in_tile_buffer) {
               slot = tb_ring & 7U;
               off_reg = (uint8_t)((slot < 4U) ? (8U + slot) : (16U + (slot & 3U)));
               if ((tb_w1_slot_mask & BITFIELD_BIT(slot)) ||
                   (!rt->load_raw && (tb_w1_bank_mask & BITFIELD_BIT(1U)))) {
                  if (!pvr_volcanic_emit_bgnd_w1_drain(&tb_w1_slot_mask,
                                                       &tb_w1_bank_mask,
                                                       out, out_cap, &n))
                     return 0U;
               }
            }

            if (!rt->load_raw) {
               const uint8_t pck_dst = rt->in_tile_buffer ? (uint8_t)(12U + (slot & 3U)) : 12U;
               len = pco_volcanic_encode_mov(&(struct pco_volcanic_mov){
                  .mov_mode = PCO_VOLCANIC_MOV_NORMAL,
                  .cc = PCO_VOLCANIC_CC_EXEC_MASK,
                  .sf = 1U,
                  .fence_set = 1U,
                  .fence_wait = 0U,
                  .elem_size = 0U,
                  .dst = pco_vreg(PCO_VOLCANIC_BANK_TEMP, pck_dst),
                  .src = pco_vreg(PCO_VOLCANIC_BANK_TEMP, smp_dst + i * rt->load_channels),
                  .bst_len = pco_vreg_none(),
                  .conv_fmt = pco_vreg(PCO_VOLCANIC_BANK_IMM, 0U),
                  .idx_addr = pco_vreg(PCO_VOLCANIC_BANK_IMM, rt->load_pck_idx_addr),
                  .idx_mod = pco_vreg(PCO_VOLCANIC_BANK_IMM, rt->load_channels),
               }, w);
               if (!pvr_volcanic_usc_append(out, out_cap, &n, w, len) ||
                   !pvr_volcanic_usc_append(out, out_cap, &n, d0_nop, 2U))
                  return 0U;
            }

            if (rt->in_tile_buffer) {
               const uint8_t st_src =
                  (uint8_t)(rt->load_raw ? (smp_dst + i) : (12U + (slot & 3U)));
               if (!pvr_volcanic_emit_bgnd_tile_store(
                      tb_sh_start, rt->tile_buffer_idx, rt->tile_offset_dw + i,
                      st_src, off_reg, PCO_VOLCANIC_CC_EXEC_MASK, out, out_cap, &n))
                  return 0U;
               tb_w1_slot_mask |= BITFIELD_BIT(slot);
               if (rt->load_raw)
                  tb_w1_bank_mask |= BITFIELD_BIT(smp_bank);
               else if ((slot & 3U) == 3U)
                  tb_w1_bank_mask |= BITFIELD_BIT(1U);
               tb_ring++;
            } else {
               const bool is_last_psb = (++psb_emitted == psb_writes);
               const bool is_last = (emitted + 1U == total_writes);
               if (!pvr_volcanic_emit_bgnd_psb_wr(
                      (uint8_t)(rt->load_raw ? (smp_dst + i) : 12U),
                      rt->pout_offset + i, 0U, is_last_psb, is_last,
                      out, out_cap, &n))
                  return 0U;
            }
            emitted++;
         }
      }
   }

   if (tb_w1_slot_mask != 0U || tb_w1_bank_mask != 0U) {
      if (!pvr_volcanic_emit_bgnd_w1_drain(&tb_w1_slot_mask, &tb_w1_bank_mask,
                                           out, out_cap, &n))
         return 0U;
   }

   if (!pvr_volcanic_usc_append(out, out_cap, &n, &end_word, 1U) ||
       !pco_volcanic_validate_binary(out, n, NULL))
      return 0U;

   return n;
}

static void
pvr_volcanic_pack_bgnd_pds_blob(const struct pvr_device_info *dev_info,
                                const struct pvr_winsys_heap *usc_heap,
                                pvr_dev_addr_t usc_addr,
                                uint32_t temps,
                                uint32_t samples,
                                uint32_t blob_out[9])
{
   const bool sample_rate = samples > 1U;
   /* TEMPs are allocated per pixel, not per sample-rate invocation. */
   if (sample_rate)
      temps *= samples;
   const pvr_dev_addr_t bgnd_exec_off =
      PVR_DEV_ADDR(usc_addr.addr - usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(dev_info, bgnd_exec_off, temps, sample_rate,
                                  &bgnd_pds);
   memset(blob_out, 0, 9U * sizeof(uint32_t));
   blob_out[0] = bgnd_pds.data[0];
   blob_out[1] = bgnd_pds.data[1];
   blob_out[2] = bgnd_pds.data[2];
   blob_out[8] = bgnd_pds.code[0];
}

static bool
pvr_volcanic_get_cached_bgnd_load(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                  unsigned bytes,
                                  enum pvr_pbe_accum_format accum_fmt,
                                  unsigned accum_bytes,
                                  bool raw,
                                  uint32_t samples,
                                  uint32_t usc_words_out[static 32],
                                  uint32_t *usc_dwords_out,
                                  uint32_t pds_blob_out[9])
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_winsys_heap *usc_heap = device->heaps.usc_heap;

   if (usc_heap) {
      const uint32_t count =
         MIN2(__atomic_load_n(&device->volcanic.bgnd_load_cache_count,
                              __ATOMIC_ACQUIRE),
              PVR_VOLCANIC_BGND_LOAD_CACHE_SIZE);
      for (uint32_t i = 0U; i < count; i++) {
         const struct pvr_volcanic_bgnd_load_cache_entry *e =
            &device->volcanic.bgnd_load_cache[i];
         if (e->valid && e->bytes == bytes &&
             e->accum_fmt == (uint32_t)accum_fmt &&
             e->accum_bytes == accum_bytes && e->raw == raw &&
             e->samples == samples) {
            *usc_dwords_out = e->usc_dwords;
            memcpy(usc_words_out, e->usc_words,
                   e->usc_dwords * sizeof(uint32_t));
            memcpy(pds_blob_out, e->pds_blob, sizeof(e->pds_blob));
            return true;
         }
      }
   }

   const uint32_t dwords = pvr_volcanic_build_bgnd_load_usc(
      bytes, accum_fmt, accum_bytes, raw, samples, usc_words_out);
   *usc_dwords_out = dwords;

   if (usc_heap && dwords > 0U && dwords <= 32U) {
      const uint32_t cache_line =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
      const size_t code_bytes = (size_t)dwords * sizeof(uint32_t);
      const size_t padded_bytes = code_bytes + ROGUE_MAX_INSTR_BYTES;
      struct pvr_suballoc_bo *bo = NULL;
      if (pvr_bo_suballoc(&device->suballoc_usc, padded_bytes, cache_line,
                          false, &bo) == VK_SUCCESS) {
         void *map = pvr_bo_suballoc_get_map_addr(bo);
         memcpy(map, usc_words_out, code_bytes);
         memset((uint8_t *)map + code_bytes, 0, ROGUE_MAX_INSTR_BYTES);

         uint32_t blob[9];
         pvr_volcanic_pack_bgnd_pds_blob(&device->pdevice->dev_info, usc_heap,
                                         bo->dev_addr, 6U, samples, blob);

         simple_mtx_lock(&device->volcanic.bgnd_load_cache_mtx);
         const uint32_t count =
            __atomic_load_n(&device->volcanic.bgnd_load_cache_count,
                            __ATOMIC_RELAXED);
         for (uint32_t i = 0U; i < count; i++) {
            const struct pvr_volcanic_bgnd_load_cache_entry *e =
               &device->volcanic.bgnd_load_cache[i];
            if (e->valid && e->bytes == bytes &&
                e->accum_fmt == (uint32_t)accum_fmt &&
                e->accum_bytes == accum_bytes && e->raw == raw &&
                e->samples == samples) {
               memcpy(pds_blob_out, e->pds_blob, sizeof(e->pds_blob));
               simple_mtx_unlock(&device->volcanic.bgnd_load_cache_mtx);
               pvr_bo_suballoc_free(bo);
               return true;
            }
         }
         if (count < PVR_VOLCANIC_BGND_LOAD_CACHE_SIZE) {
            struct pvr_volcanic_bgnd_load_cache_entry *e =
               &device->volcanic.bgnd_load_cache[count];
            e->bytes = bytes;
            e->accum_fmt = (uint32_t)accum_fmt;
            e->accum_bytes = accum_bytes;
            e->raw = raw;
            e->samples = samples;
            e->bo = bo;
            e->dev_addr = bo->dev_addr;
            e->usc_dwords = dwords;
            memcpy(e->usc_words, usc_words_out, code_bytes);
            memcpy(e->pds_blob, blob, sizeof(blob));
            e->valid = true;
            __atomic_store_n(&device->volcanic.bgnd_load_cache_count,
                             count + 1U,
                             __ATOMIC_RELEASE);
            memcpy(pds_blob_out, blob, sizeof(blob));
            simple_mtx_unlock(&device->volcanic.bgnd_load_cache_mtx);
            return true;
         }
         simple_mtx_unlock(&device->volcanic.bgnd_load_cache_mtx);
         pvr_bo_suballoc_free(bo);
      }
   }

   pvr_dev_addr_t bgnd_usc_addr = PVR_DEV_ADDR_INVALID;
   if (!usc_heap || !pvr_volcanic_cmd_get_cached_usc(cmd_buffer, usc_words_out,
                                                     dwords, &bgnd_usc_addr))
      return false;

   pvr_volcanic_pack_bgnd_pds_blob(&device->pdevice->dev_info, usc_heap,
                                   bgnd_usc_addr, 6U, samples, pds_blob_out);
   return true;
}

static bool
pvr_volcanic_get_cached_bgnd_mrt(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                 const struct pvr_volcanic_bgnd_mrt_rt *rts,
                                 unsigned rt_count,
                                 unsigned lod_sh_reg,
                                 unsigned tb_sh_start,
                                 uint32_t bgnd_temps,
                                 uint32_t samples,
                                 uint32_t *usc_words_out,
                                 unsigned usc_cap,
                                 uint32_t *usc_dwords_out,
                                 uint32_t pds_blob_out[9],
                                 bool *oom_out)
{
   struct pvr_device *device = cmd_buffer->device;
   struct pvr_winsys_heap *usc_heap = device->heaps.usc_heap;
   *oom_out = false;

   bool cacheable = usc_heap != NULL && rt_count > 0U && rt_count <= 8U;
   uint32_t key_words[PVR_VOLCANIC_BGND_MRT_KEY_WORDS];
   uint32_t key_len = 0U;
   uint64_t h = 0U;

   if (cacheable) {
      for (unsigned r = 0U; r < rt_count; r++) {
         if (rts[r].is_clear) {
            cacheable = false;
            break;
         }
      }
   }

   if (cacheable) {
      key_words[0] = rt_count;
      key_words[1] = lod_sh_reg;
      key_words[2] = tb_sh_start;
      key_words[3] = bgnd_temps | (samples << 16);
      for (unsigned r = 0U; r < rt_count; r++) {
         const struct pvr_volcanic_bgnd_mrt_rt *rt = &rts[r];
         key_words[4U + r * 3U + 0U] =
            (rt->in_tile_buffer ? 1U : 0U) |
            (rt->load_raw ? 2U : 0U) |
            (rt->volume ? 4U : 0U) |
            ((uint32_t)rt->tile_buffer_idx << 8) |
            ((uint32_t)rt->tile_offset_dw << 16) |
            ((uint32_t)rt->pout_offset << 24);
         key_words[4U + r * 3U + 1U] =
            (uint32_t)rt->load_tex_slot |
            ((uint32_t)rt->load_outputs << 8) |
            ((uint32_t)rt->load_pck_idx_addr << 16) |
            ((uint32_t)rt->load_channels << 24);
         key_words[4U + r * 3U + 2U] = rt->volume ? rt->zslice : 0U;
      }
      key_len = 4U + rt_count * 3U;
      h = (uint64_t)key_len * UINT64_C(0x9e3779b97f4a7c15);
      for (uint32_t i = 0U; i < key_len; i++)
         h = (h ^ (uint64_t)key_words[i]) * UINT64_C(0xbf58476d1ce4e5b9);
      h ^= h >> 31;

      const uint32_t count =
         MIN2(__atomic_load_n(&device->volcanic.bgnd_mrt_cache_count,
                              __ATOMIC_ACQUIRE),
              PVR_VOLCANIC_BGND_MRT_CACHE_SIZE);
      for (uint32_t i = 0U; i < count; i++) {
         const struct pvr_volcanic_bgnd_mrt_cache_entry *e =
            &device->volcanic.bgnd_mrt_cache[i];
         if (e->valid && e->usc_words && e->hash == h && e->key_len == key_len &&
             e->usc_dwords <= usc_cap &&
             memcmp(e->key_words, key_words, key_len * sizeof(uint32_t)) == 0) {
            *usc_dwords_out = e->usc_dwords;
            memcpy(usc_words_out, e->usc_words,
                   e->usc_dwords * sizeof(uint32_t));
            memcpy(pds_blob_out, e->pds_blob, sizeof(e->pds_blob));
            return true;
         }
      }
   }

   const uint32_t dwords = pvr_volcanic_build_bgnd_mrt_usc(
      rts, rt_count, lod_sh_reg, tb_sh_start, 0, 0, samples, usc_words_out, usc_cap);
   *usc_dwords_out = dwords;
   if (dwords == 0U) {
      *oom_out = true;
      return false;
   }

   if (cacheable) {
      const uint32_t cache_line =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
      const size_t code_bytes = (size_t)dwords * sizeof(uint32_t);
      const size_t padded_bytes = code_bytes + ROGUE_MAX_INSTR_BYTES;
      uint32_t *words_copy = vk_alloc(&device->vk.alloc, code_bytes, 4U,
                                      VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      struct pvr_suballoc_bo *bo = NULL;
      if (words_copy &&
          pvr_bo_suballoc(&device->suballoc_usc, padded_bytes, cache_line,
                          false, &bo) == VK_SUCCESS) {
         memcpy(words_copy, usc_words_out, code_bytes);
         void *map = pvr_bo_suballoc_get_map_addr(bo);
         memcpy(map, usc_words_out, code_bytes);
         memset((uint8_t *)map + code_bytes, 0, ROGUE_MAX_INSTR_BYTES);

         uint32_t blob[9];
         pvr_volcanic_pack_bgnd_pds_blob(&device->pdevice->dev_info, usc_heap,
                                         bo->dev_addr, bgnd_temps, samples, blob);

         simple_mtx_lock(&device->volcanic.bgnd_mrt_cache_mtx);
         const uint32_t count =
            __atomic_load_n(&device->volcanic.bgnd_mrt_cache_count,
                            __ATOMIC_RELAXED);
         for (uint32_t i = 0U; i < count; i++) {
            const struct pvr_volcanic_bgnd_mrt_cache_entry *e =
               &device->volcanic.bgnd_mrt_cache[i];
            if (e->valid && e->hash == h && e->key_len == key_len &&
                e->usc_dwords <= usc_cap &&
                memcmp(e->key_words, key_words,
                       key_len * sizeof(uint32_t)) == 0) {
               memcpy(pds_blob_out, e->pds_blob, sizeof(e->pds_blob));
               simple_mtx_unlock(&device->volcanic.bgnd_mrt_cache_mtx);
               pvr_bo_suballoc_free(bo);
               vk_free(&device->vk.alloc, words_copy);
               return true;
            }
         }
         if (count < PVR_VOLCANIC_BGND_MRT_CACHE_SIZE) {
            struct pvr_volcanic_bgnd_mrt_cache_entry *e =
               &device->volcanic.bgnd_mrt_cache[count];
            e->hash = h;
            e->key_len = key_len;
            memcpy(e->key_words, key_words, key_len * sizeof(uint32_t));
            e->bo = bo;
            e->dev_addr = bo->dev_addr;
            e->usc_dwords = dwords;
            e->usc_words = words_copy;
            memcpy(e->pds_blob, blob, sizeof(blob));
            e->valid = true;
            __atomic_store_n(&device->volcanic.bgnd_mrt_cache_count,
                             count + 1U,
                             __ATOMIC_RELEASE);
            memcpy(pds_blob_out, blob, sizeof(blob));
            simple_mtx_unlock(&device->volcanic.bgnd_mrt_cache_mtx);
            return true;
         }
         simple_mtx_unlock(&device->volcanic.bgnd_mrt_cache_mtx);
         pvr_bo_suballoc_free(bo);
      }
      vk_free(&device->vk.alloc, words_copy);
   }

   pvr_dev_addr_t bgnd_usc_addr = PVR_DEV_ADDR_INVALID;
   if (!usc_heap || !pvr_volcanic_cmd_get_cached_usc(cmd_buffer, usc_words_out,
                                                     dwords, &bgnd_usc_addr))
      return false;

   pvr_volcanic_pack_bgnd_pds_blob(&device->pdevice->dev_info, usc_heap,
                                   bgnd_usc_addr, bgnd_temps, samples, pds_blob_out);
   return true;
}

static void pvr_volcanic_pack_clear_color(
   VkFormat format,
   VkClearColorValue value,
   uint32_t packed[static PVR_CLEAR_COLOR_ARRAY_SIZE])
{
   /* The first blend reads the linear half-float tile, not the PBE's
    * packed result. Convert the clear to the attachment's UNORM codes
    * first, just as for a store followed by a load. In particular, a
    * clear alpha of 0.875 must supply DST_ALPHA = 3/3, not 0.875.
    */
   if (format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
       format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
      for (unsigned c = 0; c < 4; c++) {
         const unsigned bits = c == 3 ? 2 : 10;
         const unsigned code = _mesa_float_to_unorm(value.float32[c], bits);
         value.float32[c] = _mesa_unorm_to_float(code, bits);
      }
   }

   pvr_get_hw_clear_color(format, value, packed);
}

static void init_clear_rt(struct pvr_volcanic_bgnd_mrt_rt *rt,
                          const struct pvr_volcanic_mrt_rt *loc,
                          VkFormat format,
                          VkClearColorValue value)
{
   rt->is_clear = true;
   rt->in_tile_buffer = loc->in_tile_buffer;
   rt->tile_buffer_idx = loc->in_tile_buffer ? loc->pout_or_tb : 0;
   rt->tile_offset_dw = loc->offset_dw;
   rt->pout_offset = loc->in_tile_buffer ? loc->offset_dw : loc->pout_or_tb;
   rt->clear_word_count = loc->dwords;
   pvr_volcanic_pack_clear_color(format, value, rt->clear_words);
}

static void pack_tile_buffer_addrs(const struct pvr_device *device,
                                   unsigned count,
                                   uint32_t *sh)
{
   for (unsigned i = 0; i < count; i++) {
      const uint64_t va = device->tile_buffer_state.buffers[i]->vma->dev_addr.addr;
      sh[2 * i] = (uint32_t)va;
      sh[2 * i + 1] = va >> 32;
   }
}

#define PVR_VOLCANIC_PBE_FMT_LUT_SIZE 192U
#define PVR_VOLCANIC_PBE_FMT_LUT_VALID (1ULL << 63)

struct pvr_volcanic_pbe_format_props {
   uint16_t packmode;
   uint8_t source_format;
   uint8_t blocksize;
   uint8_t accum_dwords;
   bool norm;
   bool is_srgb;
   uint8_t swiz_chan[4];
};

static uint64_t pvr_volcanic_pbe_fmt_lut[PVR_VOLCANIC_PBE_FMT_LUT_SIZE];

static inline struct pvr_volcanic_pbe_format_props
pvr_volcanic_unpack_pbe_format_props(uint64_t packed)
{
   return (struct pvr_volcanic_pbe_format_props){
      .packmode = (uint16_t)(packed & 0xfffU),
      .source_format = (packed & (1ULL << 12))
                          ? VOLCANIC_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL
                          : VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL,
      .norm = (packed & (1ULL << 13)) != 0ULL,
      .is_srgb = (packed & (1ULL << 14)) != 0ULL,
      .blocksize = (uint8_t)((packed >> 15) & 0xffU),
      .accum_dwords = (uint8_t)((packed >> 23) & 0xffU),
      .swiz_chan = {
         (uint8_t)((packed >> 31) & 0xfU),
         (uint8_t)((packed >> 35) & 0xfU),
         (uint8_t)((packed >> 39) & 0xfU),
         (uint8_t)((packed >> 43) & 0xfU),
      },
   };
}

static inline struct pvr_volcanic_pbe_format_props
pvr_volcanic_get_pbe_format_props(VkFormat format)
{
   const uint32_t idx = (uint32_t)format;
   if (likely(idx < PVR_VOLCANIC_PBE_FMT_LUT_SIZE)) {
      const uint64_t packed = p_atomic_read_relaxed(&pvr_volcanic_pbe_fmt_lut[idx]);
      if (likely(packed & PVR_VOLCANIC_PBE_FMT_LUT_VALID))
         return pvr_volcanic_unpack_pbe_format_props(packed);
   }

   const uint32_t packmode = pvr_arch_get_pbe_packmode(format);
   const bool source_is_f16 =
      pvr_rogue_get_pbe_accum_format(format) == PVR_PBE_ACCUM_FORMAT_F16;
   const bool norm = pvr_vk_format_is_fully_normalized(format);
   const bool is_srgb = vk_format_is_srgb(format);
   const uint32_t blocksize = vk_format_get_blocksize(format);
   const uint32_t accum_dwords =
      DIV_ROUND_UP(pvr_get_pbe_accum_format_size_in_bytes(format), 4U);
   /* The format swizzle selects storage channels for RGBA reads.
    * PBE selects the RGBA source for each storage channel on write.
    */
   const uint8_t *swizzle = pvr_get_format_swizzle(format);
   uint8_t channels[4] = { 0 };
   for (unsigned c = 0; c < ARRAY_SIZE(channels); c++) {
      if (swizzle[c] <= PIPE_SWIZZLE_W)
         channels[swizzle[c]] = VOLCANIC_PBESTATE_SWIZ_SOURCE_CHAN0 + c;
      else
         channels[c] = swizzle[c] == PIPE_SWIZZLE_1 ? VOLCANIC_PBESTATE_SWIZ_ONE
                                                    : VOLCANIC_PBESTATE_SWIZ_ZERO;
   }

   if (likely(idx < PVR_VOLCANIC_PBE_FMT_LUT_SIZE &&
              packmode <= 0xfffU && blocksize <= 0xffU && accum_dwords <= 0xffU &&
              channels[0] <= 0xfU && channels[1] <= 0xfU &&
              channels[2] <= 0xfU && channels[3] <= 0xfU)) {
      const uint64_t packed =
         PVR_VOLCANIC_PBE_FMT_LUT_VALID |
         (uint64_t)packmode |
         (source_is_f16 ? (1ULL << 12) : 0ULL) |
         (norm ? (1ULL << 13) : 0ULL) |
         (is_srgb ? (1ULL << 14) : 0ULL) |
         ((uint64_t)blocksize << 15) |
         ((uint64_t)accum_dwords << 23) |
         ((uint64_t)channels[0] << 31) |
         ((uint64_t)channels[1] << 35) |
         ((uint64_t)channels[2] << 39) |
         ((uint64_t)channels[3] << 43);
      p_atomic_set(&pvr_volcanic_pbe_fmt_lut[idx], packed);
   }

   return (struct pvr_volcanic_pbe_format_props){
      .packmode = (uint16_t)packmode,
      .source_format = source_is_f16
                          ? VOLCANIC_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL
                          : VOLCANIC_PBESTATE_SOURCE_FORMAT_8_OR_RAW_PER_CHANNEL,
      .norm = norm,
      .is_srgb = is_srgb,
      .blocksize = (uint8_t)blocksize,
      .accum_dwords = (uint8_t)accum_dwords,
      .swiz_chan = { channels[0], channels[1], channels[2], channels[3] },
   };
}

static uint32_t pvr_volcanic_build_bgnd_clear_usc(VkFormat format,
                                                  VkClearColorValue value,
                                                  uint32_t out[static 32])
{
   uint32_t packed[PVR_CLEAR_COLOR_ARRAY_SIZE];
   pvr_volcanic_pack_clear_color(format, value, packed);
   const unsigned count = pvr_volcanic_get_pbe_format_props(format).accum_dwords;
   return pco_volcanic_build_bgnd_clear_usc(packed, count, out);
}

static inline uint16_t
pvr_volcanic_sub_cmd_isp_mode_ctl(const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   const bool process_empty_tiles =
      sub_cmd->color_clear_mask != 0U ||
      sub_cmd->depth_clear ||
      sub_cmd->stencil_clear ||
      sub_cmd->has_resolve_attachment;
   return process_empty_tiles ? 0x7540U : 0x7500U;
}

static void update_fs_shared_size(struct pvr_volcanic_sub_cmd *sub, unsigned dwords)
{
   if (dwords <= sub->max_fs_shared_dwords)
      return;

   sub->max_fs_shared_dwords = dwords;
   sub->isp_ctl = pvr_volcanic_pack_cr_isp_ctl(
      pvr_volcanic_calc_tiles_in_flight(dwords, sub->pout_dwords, sub->samples),
      pvr_volcanic_sub_cmd_isp_mode_ctl(sub));
}

static bool pvr_volcanic_d24_bias(VkFormat format)
{
   return format == VK_FORMAT_D24_UNORM_S8_UINT ||
          format == VK_FORMAT_X8_D24_UNORM_PACK32;
}

static __attribute__((noinline)) void
pvr_volcanic_log_bisect_rp(const char *g4a2_bisect)
{
   if (strcmp(g4a2_bisect, "tagwrite_disable") == 0 ||
       strcmp(g4a2_bisect, "no_bgnd") == 0 ||
       strcmp(g4a2_bisect, "single_tile_tri") == 0 ||
       strcmp(g4a2_bisect, "tif_1") == 0 ||
       strcmp(g4a2_bisect, "pstbl_entry1_0") == 0 ||
       strcmp(g4a2_bisect, "single_tile_2_5") == 0 ||
       strcmp(g4a2_bisect, "two_tile_tri") == 0 ||
       strcmp(g4a2_bisect, "three_tile_tri") == 0 ||
       strcmp(g4a2_bisect, "true_no_scissor_dbias") == 0 ||
       strcmp(g4a2_bisect, "no_so_cam") == 0 ||
       strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0 ||
       strcmp(g4a2_bisect, "tif_7") == 0 ||
       strcmp(g4a2_bisect, "full_cover_tri") == 0 ||
       strcmp(g4a2_bisect, "eot_end_fw0") == 0 ||
       strcmp(g4a2_bisect, "eot_shipping") == 0 ||
       strcmp(g4a2_bisect, "eot_shipping_fmt2") == 0 ||
       strcmp(g4a2_bisect, "ppp_mode_words") == 0 ||
       strcmp(g4a2_bisect, "ppp_upass_ff") == 0 ||
       strcmp(g4a2_bisect, "ppp_prim_id") == 0 ||
       strcmp(g4a2_bisect, "dce_barrier_term") == 0 ||
       strcmp(g4a2_bisect, "so0_zero") == 0 ||
       strcmp(g4a2_bisect, "so0_zero_tif1") == 0 ||
       strcmp(g4a2_bisect, "eot_no_wop") == 0 ||
       strcmp(g4a2_bisect, "eot_no_wop_shipping") == 0)
      fprintf(stderr, "[pvr-volcanic] bisect=%s\n", g4a2_bisect);
}

static uint32_t
pvr_volcanic_bgnd_load_pds_cache_bucket(VkFormat format,
                                        const uint64_t words[static 4])
{
   uint64_t h = (uint64_t)format * UINT64_C(0x9e3779b97f4a7c15);
   for (uint32_t i = 0U; i < 4U; i++)
      h = (h ^ words[i]) * UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 31;
   return (uint32_t)h & (PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_BUCKETS - 1U);
}

static void
pvr_volcanic_emit_bgnd_load_object(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                   struct pvr_volcanic_sub_cmd *sub_cmd,
                                   const struct pvr_volcanic_mrt_layout *mrt,
                                   uint32_t active_clear_mask,
                                   uint32_t active_load_mask,
                                   bool is_pr_bgnd,
                                   uint64_t pds_out[static 3])
{
   struct pvr_device *device = cmd_buffer->device;
   uint32_t local_usc_words[ARRAY_SIZE(sub_cmd->bgnd_usc_words)];
   uint32_t *usc_words_out = is_pr_bgnd ? local_usc_words : sub_cmd->bgnd_usc_words;
   uint32_t local_usc_dwords = 0U;
   uint32_t *usc_dwords_out = is_pr_bgnd ? &local_usc_dwords : &sub_cmd->bgnd_usc_dwords;

   /* The single-RT0 fast path only emits a 2D fetch. */
   if (active_clear_mask == 0U && active_load_mask == 1U &&
       cmd_buffer->color_views[0] &&
       pvr_image_view_get_image(cmd_buffer->color_views[0])->memlayout !=
          PVR_MEMLAYOUT_3DTWIDDLED) {
      if (!device->heaps.texture_state_heap) {
         cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      const struct pvr_image_view *color0 = cmd_buffer->color_views[0];
      const struct pvr_image *color0_img = pvr_image_view_get_image(color0);
      uint64_t bgnd_key_words[4];
      memcpy(bgnd_key_words, color0->image_state[0].words, 16U);
      memcpy(bgnd_key_words + 2U, color0->image_state[0].meta, 16U);
      if (sub_cmd->view_index && color0_img->memlayout != PVR_MEMLAYOUT_3DTWIDDLED) {
         const uint64_t offset =
            (uint64_t)sub_cmd->view_index * color0_img->planes[0].layer_size;
         assert((bgnd_key_words[1] & BITFIELD64_MASK(45)) + offset <=
                BITFIELD64_MASK(45));
         bgnd_key_words[1] += offset;
      }
      struct pvr_volcanic_cmd_draw_caches *bgnd_caches =
         likely(!PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM) && cmd_buffer->cache_gen != 0U)
            ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
            : NULL;
      struct pvr_volcanic_bgnd_load_pds_cache_entry *bgnd_slot = NULL;
      if (bgnd_caches) {
         const uint32_t bgnd_bucket =
            pvr_volcanic_bgnd_load_pds_cache_bucket(color0->vk.format,
                                                    bgnd_key_words);
         const uint32_t bgnd_base =
            bgnd_bucket * PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_WAYS;
         for (uint32_t w = 0U; w < PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_WAYS; w++) {
            struct pvr_volcanic_bgnd_load_pds_cache_entry *cand =
               &bgnd_caches->bgnd_load_pds_cache[bgnd_base + w];
            if (cand->valid_gen == cmd_buffer->cache_gen &&
                cand->format == color0->vk.format &&
                memcmp(cand->img_words, bgnd_key_words,
                       sizeof(bgnd_key_words)) == 0) {
               if (!is_pr_bgnd) {
                  sub_cmd->bgnd_tex_state_addr = cand->tex_state_addr;
                  memcpy(sub_cmd->bgnd_pds_blob, cand->pds_blob,
                         sizeof(cand->pds_blob));
               }
               memcpy(pds_out, cand->pds_bgnd, sizeof(cand->pds_bgnd));
               return;
            }
            if (!bgnd_slot && cand->valid_gen != cmd_buffer->cache_gen)
               bgnd_slot = cand;
         }
         if (!bgnd_slot) {
            bgnd_slot = &bgnd_caches->bgnd_load_pds_cache[
               bgnd_base + (bgnd_caches->bgnd_load_pds_cache_next++ &
                            (PVR_VOLCANIC_BGND_LOAD_PDS_CACHE_WAYS - 1U))];
         }
      }
      uint64_t tex_block[8] = { 0 };
      /* +0x00..+0x0f: sampler descriptor. */
      const uint64_t sampler_words[2] = { 0x0112401fffffefffULL, 0ULL };
      memcpy(tex_block, sampler_words, 16U);
      /* +0x20..+0x3f: color0 IMAGE_WORD0..3 (exact VA/stride/dims/format). */
      unsigned bytes = 0U;
      enum pvr_pbe_accum_format accum_fmt = PVR_PBE_ACCUM_FORMAT_INVALID;
      unsigned accum_bytes = 0U;
      bool raw = false;
      pvr_volcanic_bgnd_load_prepare_image(color0, sub_cmd->view_index,
                                           tex_block + 4, &bytes, &accum_fmt,
                                           &accum_bytes, &raw);
      pvr_dev_addr_t tex_addr = PVR_DEV_ADDR_INVALID;
      struct pvr_winsys_heap *bgnd_tex_heap = device->heaps.texture_state_heap;
      if (pvr_volcanic_cmd_upload_in_heap(cmd_buffer,
                                          bgnd_tex_heap,
                                          64U,
                                          32U,
                                          tex_block,
                                          &tex_addr)) {
         uint32_t sh[8] = { 0 };
         pvr_dev_addr_t sh_addr = PVR_DEV_ADDR_INVALID;
         if (pvr_volcanic_tex_state_index(cmd_buffer,
                                          bgnd_tex_heap,
                                          tex_addr,
                                          0U,
                                          &sh[0]) &&
             pvr_volcanic_cmd_upload(cmd_buffer,
                                     8U * sizeof(uint32_t),
                                     16U,
                                     sh,
                                     &sh_addr)) {
            if (!is_pr_bgnd)
               sub_cmd->bgnd_tex_state_addr = tex_addr;
            struct pvr_volcanic_compute_pds_prog bgnd_tex_pds;
            pvr_volcanic_emit_sh_dma_pds(sh_addr, 8U, &bgnd_tex_pds);
            uint32_t tex_data_offset = 0U;
            uint32_t tex_code_offset = 0U;
            if (pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                            bgnd_tex_pds.data,
                                            bgnd_tex_pds.data_size_dw,
                                            bgnd_tex_pds.code,
                                            bgnd_tex_pds.code_size_dw,
                                            &tex_data_offset,
                                            &tex_code_offset)) {
               uint32_t bgnd_blob[9];
               if (pvr_volcanic_get_cached_bgnd_load(cmd_buffer,
                                                     bytes,
                                                     accum_fmt,
                                                     accum_bytes,
                                                     raw,
                                                     sub_cmd->samples,
                                                     usc_words_out,
                                                     usc_dwords_out,
                                                     bgnd_blob)) {
                  if (!is_pr_bgnd)
                     memcpy(sub_cmd->bgnd_pds_blob, bgnd_blob, sizeof(bgnd_blob));
                  uint32_t bgnd_data_offset = 0U;
                  if (pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                                  bgnd_blob,
                                                  ARRAY_SIZE(bgnd_blob),
                                                  NULL,
                                                  0U,
                                                  &bgnd_data_offset,
                                                  NULL)) {
                     pvr_volcanic_pack_pds_bgnd(
                        bgnd_data_offset,
                        tex_code_offset,
                        tex_data_offset,
                        32U,
                        bgnd_tex_pds.temps_used,
                        bgnd_tex_pds.data_size_dw,
                        pds_out);
                     if (bgnd_slot) {
                        bgnd_slot->valid_gen = cmd_buffer->cache_gen;
                        bgnd_slot->format = color0->vk.format;
                        memcpy(bgnd_slot->img_words, bgnd_key_words,
                               sizeof(bgnd_key_words));
                        bgnd_slot->tex_state_addr = tex_addr;
                        memcpy(bgnd_slot->pds_bgnd, pds_out,
                               sizeof(bgnd_slot->pds_bgnd));
                        memcpy(bgnd_slot->pds_blob, bgnd_blob,
                               sizeof(bgnd_slot->pds_blob));
                     }
                  }
               }
            }
         }
      }
   } else if (active_load_mask != 0U ||
              (active_clear_mask != 0U && mrt->num_tile_buffers > 0U)) {
      if (active_load_mask != 0U && !device->heaps.texture_state_heap) {
         cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      struct pvr_volcanic_bgnd_mrt_rt mrt_rts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
      unsigned mrt_count = 0U;
      uint64_t tex_block[4 * (1 + PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)] = { 0 };
      const uint64_t sampler_words[2] = { 0x0112401fffffefffULL, 0ULL };
      memcpy(tex_block, sampler_words, 16U);
      unsigned load_count = 0U;
      uint32_t tb_used_mask = 0U;

      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         const struct pvr_image_view *iview = cmd_buffer->color_views[i];
         const struct pvr_volcanic_mrt_rt *rt_loc = &mrt->rts[i];
         if (!iview)
            continue;
         if (active_clear_mask & BITFIELD_BIT(i)) {
            struct pvr_volcanic_bgnd_mrt_rt *rt = &mrt_rts[mrt_count++];
            init_clear_rt(rt, rt_loc, iview->vk.format, sub_cmd->clear_values[i].color);
            if (rt->in_tile_buffer)
               tb_used_mask |= BITFIELD_BIT(rt->tile_buffer_idx);
         } else if (active_load_mask & BITFIELD_BIT(i)) {
            const unsigned tex_slot = 1U + load_count;
            unsigned bytes = 0U;
            enum pvr_pbe_accum_format accum_fmt = PVR_PBE_ACCUM_FORMAT_INVALID;
            unsigned accum_bytes = 0U;
            bool raw = false;
            pvr_volcanic_bgnd_load_prepare_image(iview, sub_cmd->view_index,
                                                 tex_block + 4U * tex_slot,
                                                 &bytes, &accum_fmt,
                                                 &accum_bytes, &raw);
            unsigned pck_idx_addr = 59U;
            unsigned channels = 4U;
            if (!raw) {
               pvr_volcanic_bgnd_load_pck_info(bytes, accum_fmt,
                                               &pck_idx_addr, &channels);
            }
            struct pvr_volcanic_bgnd_mrt_rt *rt = &mrt_rts[mrt_count++];
            rt->is_clear = false;
            rt->in_tile_buffer = rt_loc->in_tile_buffer;
            rt->tile_buffer_idx = rt_loc->in_tile_buffer ? rt_loc->pout_or_tb : 0U;
            rt->tile_offset_dw = rt_loc->in_tile_buffer ? rt_loc->offset_dw : 0U;
            rt->pout_offset = rt_loc->in_tile_buffer ? rt_loc->offset_dw : rt_loc->pout_or_tb;
            rt->load_tex_slot = (uint8_t)tex_slot;
            rt->load_outputs = (uint8_t)DIV_ROUND_UP(accum_bytes, 4U);
            rt->load_pck_idx_addr = (uint8_t)pck_idx_addr;
            rt->load_channels = (uint8_t)channels;
            rt->load_raw = raw;
            rt->volume = pvr_image_view_get_image(iview)->memlayout ==
                         PVR_MEMLAYOUT_3DTWIDDLED;
            rt->zslice = iview->vk.base_array_layer + sub_cmd->view_index;
            if (rt->in_tile_buffer)
               tb_used_mask |= BITFIELD_BIT(rt->tile_buffer_idx);
            load_count++;
         }
      }

      bool tex_ok = true;
      pvr_dev_addr_t tex_addr = PVR_DEV_ADDR_INVALID;
      struct pvr_winsys_heap *bgnd_tex_heap = device->heaps.texture_state_heap;
      if (load_count > 0U) {
         const uint32_t tex_bytes = (1U + load_count) * 32U;
         tex_ok = pvr_volcanic_cmd_upload_in_heap(cmd_buffer, bgnd_tex_heap, tex_bytes,
                                                  32U, tex_block, &tex_addr);
      }

      const unsigned lod_sh_reg = 4U;
      const unsigned tb_sh_start = (load_count > 0U) ? 6U : 0U;
      const unsigned tb_count =
         tb_used_mask ? (unsigned)util_last_bit(tb_used_mask) : 0U;
      const unsigned raw_sh_dw =
         MAX2((load_count > 0U) ? (lod_sh_reg + 1U) : 0U,
              tb_sh_start + tb_count * 2U);
      const unsigned sh_dw = ALIGN_POT(MAX2(raw_sh_dw, 4U), 4U);
      uint32_t sh[32] = { 0 };
      bool idx_ok = tex_ok;
      if (idx_ok && load_count > 0U) {
         idx_ok = pvr_volcanic_tex_state_index(cmd_buffer, bgnd_tex_heap,
                                               tex_addr, 0U, &sh[0]);
      }
      pack_tile_buffer_addrs(device, tb_count, &sh[tb_sh_start]);

      pvr_dev_addr_t sh_addr = PVR_DEV_ADDR_INVALID;
      if (idx_ok && pvr_volcanic_cmd_upload(cmd_buffer,
                                            sh_dw * sizeof(uint32_t), 16U,
                                            sh, &sh_addr)) {
         if (!is_pr_bgnd)
            sub_cmd->bgnd_tex_state_addr = tex_addr;
         struct pvr_volcanic_compute_pds_prog bgnd_tex_pds;
         pvr_volcanic_emit_sh_dma_pds(sh_addr, sh_dw, &bgnd_tex_pds);
         uint32_t tex_data_offset = 0U;
         uint32_t tex_code_offset = 0U;
         if (pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                         bgnd_tex_pds.data,
                                         bgnd_tex_pds.data_size_dw,
                                         bgnd_tex_pds.code,
                                         bgnd_tex_pds.code_size_dw,
                                         &tex_data_offset,
                                         &tex_code_offset)) {
            const uint32_t bgnd_temps =
               (load_count > 0U || tb_count > 0U) ? 20U : 2U;
            uint32_t bgnd_blob[9];
            bool bgnd_oom = false;
            if (pvr_volcanic_get_cached_bgnd_mrt(cmd_buffer,
                                                 mrt_rts,
                                                 mrt_count,
                                                 lod_sh_reg,
                                                 tb_sh_start,
                                                 bgnd_temps,
                                                 load_count > 0U ? sub_cmd->samples : 1U,
                                                 usc_words_out,
                                                 ARRAY_SIZE(local_usc_words),
                                                 usc_dwords_out,
                                                 bgnd_blob,
                                                 &bgnd_oom)) {
               if (!is_pr_bgnd)
                  memcpy(sub_cmd->bgnd_pds_blob, bgnd_blob, sizeof(bgnd_blob));
               uint32_t bgnd_data_offset = 0U;
               if (pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                               bgnd_blob,
                                               ARRAY_SIZE(bgnd_blob),
                                               NULL,
                                               0U,
                                               &bgnd_data_offset,
                                               NULL)) {
                  pvr_volcanic_pack_pds_bgnd(
                     bgnd_data_offset,
                     tex_code_offset,
                     tex_data_offset,
                     sh_dw * sizeof(uint32_t),
                     bgnd_tex_pds.temps_used,
                     bgnd_tex_pds.data_size_dw,
                     pds_out);
               }
            } else if (bgnd_oom) {
               cmd_buffer->status =
                  vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
               return;
            }
         }
      }
   }
}

static void pvr_volcanic_setup_render_pass_pbe_isp(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   struct pvr_rt_dataset *rt_dataset,
   const struct pvr_image_view * const color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS],
   uint32_t width,
   uint32_t height,
   const struct pvr_volcanic_mrt_layout *precomputed_mrt)
{
   struct pvr_device *device = cmd_buffer->device;

   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++)
      cmd_buffer->color_views[i] = color_views ? color_views[i] : NULL;
   if (color_views)
      cmd_buffer->reset_dirty_flags |= PVR_VOLCANIC_RESET_COLOR_VIEWS;
   sub_cmd->rt_dataset = rt_dataset;
   sub_cmd->fb_width = width;
   sub_cmd->fb_height = height;
   sub_cmd->isp_ctl = pvr_volcanic_pack_cr_isp_ctl(
      pvr_volcanic_calc_tiles_in_flight(sub_cmd->max_fs_shared_dwords,
                                        sub_cmd->pout_dwords,
                                        sub_cmd->samples),
      pvr_volcanic_sub_cmd_isp_mode_ctl(sub_cmd));
   /* Opt-in G4-A.2 IPP-stall bisect modes (strictly NO-OP when unset). */
   const char *g4a2_bisect = pvr_volcanic_g4a2_bisect(cmd_buffer->device);
   if (unlikely(g4a2_bisect != NULL))
      pvr_volcanic_log_bisect_rp(g4a2_bisect);

   struct pvr_volcanic_mrt_layout mrt;
   if (precomputed_mrt) {
      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         const struct pvr_image_view *iview = cmd_buffer->color_views[i];
         sub_cmd->color_formats[i] = iview ? iview->vk.format : VK_FORMAT_UNDEFINED;
      }
      mrt = *precomputed_mrt;
   } else {
      VkFormat mrt_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         const struct pvr_image_view *iview = cmd_buffer->color_views[i];
         sub_cmd->color_formats[i] = iview ? iview->vk.format : VK_FORMAT_UNDEFINED;
         mrt_formats[i] = sub_cmd->color_formats[i];
      }
      pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                    mrt_formats,
                                    PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS,
                                    &mrt);
   }
   if (mrt.num_tile_buffers > 0U &&
       pvr_device_tile_buffer_ensure_cap(device, mrt.num_tile_buffers) != VK_SUCCESS) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   const uint32_t active_regs = MAX2(mrt.tile_buffer_regs, sub_cmd->pout_dwords);
   sub_cmd->isp_xtp_pipe_enable = pvr_volcanic_pack_cr_isp_xtp_pipe_enable(
      active_regs > 4U ? VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_8DW
                       : VOLCANIC_CR_ISP_XTP_PIPE_WIDTH_4DW,
      pvr_volcanic_d24_bias(sub_cmd->ds_format));

   uint32_t empty_pbe_w1 = 0U;
   pvr_csb_pack (&empty_pbe_w1, PBESTATE_STATE_WORD1, w1) {
      w1.emptytile = true;
   }
   uint8_t rt_accum_dwords[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
   struct pvr_volcanic_eot_rt eot_rts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
   uint32_t eot_rt_count = 0U;

   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      const struct pvr_image_view *iview = cmd_buffer->color_views[i];
      if (!iview || !(sub_cmd->color_store_mask & BITFIELD_BIT(i))) {
         sub_cmd->pbe_state_words[i][0] = 0U;
         sub_cmd->pbe_state_words[i][1] = empty_pbe_w1;
         sub_cmd->pbe_state_words[i][2] = 0U;
         sub_cmd->pbe_reg_words[i][0] = 0ULL;
         sub_cmd->pbe_reg_words[i][1] = 0ULL;
         sub_cmd->pbe_reg_words[i][2] = 0ULL;
         continue;
      }

      const struct pvr_volcanic_mrt_rt *rt_loc = &mrt.rts[i];
      struct pvr_volcanic_pbe_info pbe_info = { 0 };
      uint64_t layer_stride = 0U;
      const struct pvr_image *img = pvr_image_view_get_image(iview);
      const VkFormat format = iview->vk.format;
      const bool volume = img->memlayout == PVR_MEMLAYOUT_3DTWIDDLED;
      const uint32_t layer = iview->vk.base_array_layer + sub_cmd->view_index;
      const VkImageSubresource resource = {
         .aspectMask = iview->vk.aspects,
         .mipLevel = iview->vk.base_mip_level,
         .arrayLayer = volume ? 0U : layer,
      };
      VkSubresourceLayout layout;
      pvr_get_image_subresource_layout(img, &resource, &layout);
      const VkExtent3D extent = iview->vk.extent;
      const VkRect2D area = sub_cmd->render_area;
      const int64_t x0 = MAX2(area.offset.x, 0);
      const int64_t y0 = MAX2(area.offset.y, 0);
      const int64_t x1 = MIN2((int64_t)extent.width, (int64_t)area.offset.x + area.extent.width);
      const int64_t y1 = MIN2((int64_t)extent.height, (int64_t)area.offset.y + area.extent.height);
      pbe_info.minclip_x = MIN2(x0, extent.width - 1);
      pbe_info.minclip_y = MIN2(y0, extent.height - 1);
      pbe_info.emptytile = x1 <= x0 || y1 <= y0;
      pbe_info.maxclip_x = MAX2(x1 - 1, 0);
      pbe_info.maxclip_y = MAX2(y1 - 1, 0);
      if (img->fbcdc.bound) {
         sub_cmd->load_tile_clip_align_x =
            MAX2(sub_cmd->load_tile_clip_align_x, (uint16_t)img->fbcdc.store_w);
         sub_cmd->load_tile_clip_align_y =
            MAX2(sub_cmd->load_tile_clip_align_y, (uint16_t)img->fbcdc.store_h);
      }
      if (iview->vk.base_mip_level == 0U) {
         pvr_volcanic_fbcdc_adjust_pbe_clip(
            &img->fbcdc,
            extent,
            sub_cmd->color_load_mask & BITFIELD_BIT(i),
            &pbe_info);
      }
      assert(!img->fbcdc.bound || layout.offset < img->fbcdc.data_bytes);
      pbe_info.surface_addr =
         img->fbcdc.bound
            ? PVR_DEV_ADDR_OFFSET(img->fbcdc.encoded_addr, layout.offset)
            : PVR_DEV_ADDR_OFFSET(img->dev_addr, layout.offset);
      const struct pvr_volcanic_pbe_format_props fmt_props =
         pvr_volcanic_get_pbe_format_props(format);
      pbe_info.packmode = fmt_props.packmode;
      pbe_info.mrt_index = i;
      pbe_info.source_pos =
         rt_loc->in_tile_buffer ? rt_loc->offset_dw : rt_loc->pout_or_tb;
      pbe_info.source_format = fmt_props.source_format;
      pbe_info.norm = fmt_props.norm;
      /* On Volcanic silicon, PBESTATE_REG_WORD0[5] (gamma_reg) enables
       * linear-to-sRGB encoding, whereas setting STATE_WORD1[29] triggers
       * 2x2 PBE downscale on sRGB render targets.
       */
      pbe_info.gamma = false;
      pbe_info.gamma_reg = fmt_props.is_srgb ? 1U : 0U;
      pbe_info.linestride = layout.rowPitch / fmt_props.blocksize;
      const uint32_t mip_phys_w =
         MAX2(u_minify(img->planes[0].physical_extent.width,
                       iview->vk.base_mip_level), 1U);
      const uint32_t mip_phys_h =
         MAX2(u_minify(img->planes[0].physical_extent.height,
                       iview->vk.base_mip_level), 1U);
      pbe_info.size_x_log2 = util_logbase2_ceil(
         (img->fbcdc.bound && img->memlayout != PVR_MEMLAYOUT_LINEAR)
            ? mip_phys_w
            : extent.width);
      pbe_info.size_y_log2 = util_logbase2_ceil(
         (img->fbcdc.bound && img->memlayout != PVR_MEMLAYOUT_LINEAR)
            ? mip_phys_h
            : extent.height);
      if (volume) {
         /* Each mip is a grid of 4x4x4 cubes. PBE adds the render target
          * ID to zslice; arrayPitch would skip the entire mip chain.
          */
         pbe_info.memlayout = VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_3D;
         pbe_info.size_x_log2 = MAX2(pbe_info.size_x_log2, 2U);
         pbe_info.size_y_log2 = MAX2(pbe_info.size_y_log2, 2U);
         pbe_info.size_z_log2 = util_logbase2_ceil(MAX2(extent.depth, 4U));
         pbe_info.zslice = layer;
      } else {
         if (sub_cmd->layers > 1U)
            layer_stride = layout.arrayPitch;
         pbe_info.memlayout = img->memlayout == PVR_MEMLAYOUT_LINEAR
                                 ? VOLCANIC_PBESTATE_MEMLAYOUT_STRIDE
                                 : VOLCANIC_PBESTATE_MEMLAYOUT_TWIDDLED_2D;
      }
      pbe_info.fbc_mode = img->fbcdc.bound ? img->fbcdc.tile_shape
                                           : VOLCANIC_PBESTATE_FBC_MODE_NONE;
      pbe_info.swiz_chan0 = fmt_props.swiz_chan[0];
      pbe_info.swiz_chan1 = fmt_props.swiz_chan[1];
      pbe_info.swiz_chan2 = fmt_props.swiz_chan[2];
      pbe_info.swiz_chan3 = fmt_props.swiz_chan[3];

      pvr_volcanic_pack_pbe_state_words(&pbe_info, sub_cmd->pbe_state_words[i]);
      pvr_volcanic_pack_pbe_reg_words(&pbe_info, sub_cmd->pbe_reg_words[i]);

      const uint8_t word_count = fmt_props.accum_dwords;
      rt_accum_dwords[i] = word_count;
      const uint64_t tb_addr =
         rt_loc->in_tile_buffer
            ? device->tile_buffer_state.buffers[rt_loc->pout_or_tb]->vma->dev_addr.addr
            : 0ULL;
      eot_rts[eot_rt_count++] = (struct pvr_volcanic_eot_rt){
         .state_words = sub_cmd->pbe_state_words[i],
         .layer_stride = layer_stride,
         .pout_offset = rt_loc->in_tile_buffer ? rt_loc->offset_dw : rt_loc->pout_or_tb,
         .in_tile_buffer = rt_loc->in_tile_buffer,
         .tile_buffer_idx = rt_loc->in_tile_buffer ? rt_loc->pout_or_tb : 0U,
         .dwords = word_count,
         .tile_buffer_addr = tb_addr,
      };
   }

   if (eot_rt_count == 0U) {
      eot_rts[0] = (struct pvr_volcanic_eot_rt){
         .state_words = sub_cmd->pbe_state_words[0],
         .layer_stride = 0ULL,
         .pout_offset = 0U,
      };
      eot_rt_count = 1U;
   } else if (mrt.num_tile_buffers > 0U) {
      /* Emit all on-chip RTs first, then group tile-buffer RTs by buffer index. */
      struct pvr_volcanic_eot_rt ordered[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS];
      uint32_t ord_count = 0U;
      for (uint32_t k = 0U; k < eot_rt_count; k++) {
         if (!eot_rts[k].in_tile_buffer)
            ordered[ord_count++] = eot_rts[k];
      }
      for (uint32_t tb = 0U; tb < mrt.num_tile_buffers; tb++) {
         for (uint32_t k = 0U; k < eot_rt_count; k++) {
            if (eot_rts[k].in_tile_buffer && eot_rts[k].tile_buffer_idx == tb)
               ordered[ord_count++] = eot_rts[k];
         }
      }
      assert(ord_count == eot_rt_count);
      memcpy(eot_rts, ordered, ord_count * sizeof(ordered[0]));
   }

   if (!pvr_volcanic_setup_eot(cmd_buffer, sub_cmd, eot_rts, eot_rt_count,
                               mrt.tile_buffer_regs))
      return;

   /* Upload BGND Clear/Load USC + combined 36B PDS blob. */
   memset(sub_cmd->pds_bgnd, 0, sizeof(sub_cmd->pds_bgnd));
   memset(sub_cmd->pds_pr_bgnd, 0, sizeof(sub_cmd->pds_pr_bgnd));
   memset(sub_cmd->usc_clear_register, 0, sizeof(sub_cmd->usc_clear_register));
   memset(sub_cmd->bgnd_pds_blob, 0, sizeof(sub_cmd->bgnd_pds_blob));
   sub_cmd->hw_color_clear_active = false;
   sub_cmd->bgnd_usc_dwords = 0U;

   uint32_t active_view_mask = 0U;
   uint32_t active_clear_mask = 0U;
   uint32_t active_load_mask = 0U;
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (!cmd_buffer->color_views[i])
         continue;
      active_view_mask |= BITFIELD_BIT(i);
      if (sub_cmd->color_clear_mask & BITFIELD_BIT(i))
         active_clear_mask |= BITFIELD_BIT(i);
      else if (sub_cmd->color_load_mask & BITFIELD_BIT(i))
         active_load_mask |= BITFIELD_BIT(i);
   }

   if (active_clear_mask != 0U && active_load_mask == 0U && mrt.num_tile_buffers == 0U) {
      unsigned max_clear_pout = 0U;
      for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
         if (!(active_clear_mask & BITFIELD_BIT(i)))
            continue;
         const unsigned word_count =
            rt_accum_dwords[i]
               ? rt_accum_dwords[i]
               : pvr_volcanic_get_pbe_format_props(sub_cmd->color_formats[i]).accum_dwords;
         rt_accum_dwords[i] = (uint8_t)word_count;
         max_clear_pout = MAX2(max_clear_pout, mrt.rts[i].pout_or_tb + word_count);
      }

      const bool full_fb_clear =
         sub_cmd->render_area.offset.x == 0 &&
         sub_cmd->render_area.offset.y == 0 &&
         sub_cmd->render_area.extent.width >= sub_cmd->fb_width &&
         sub_cmd->render_area.extent.height >= sub_cmd->fb_height;
      const bool use_hw_clear =
         !sub_cmd->needs_bgnd_color_clear &&
         full_fb_clear &&
         sub_cmd->layers == 1U &&
         sub_cmd->samples == VK_SAMPLE_COUNT_1_BIT &&
         sub_cmd->pout_dwords <= ARRAY_SIZE(sub_cmd->usc_clear_register) &&
         max_clear_pout <= ARRAY_SIZE(sub_cmd->usc_clear_register);

      if (use_hw_clear) {
         sub_cmd->hw_color_clear_active = true;
         for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
            if (!(active_clear_mask & BITFIELD_BIT(i)))
               continue;
            const VkFormat fmt = sub_cmd->color_formats[i];
            const unsigned word_count = rt_accum_dwords[i];
            uint32_t packed[4] = { 0 };
            pvr_volcanic_pack_clear_color(fmt, sub_cmd->clear_values[i].color,
                                          packed);
            for (unsigned w = 0U; w < word_count; w++)
               sub_cmd->usc_clear_register[mrt.rts[i].pout_or_tb + w] = packed[w];
         }
      } else {
         pvr_volcanic_emit_bgnd_clear_shader(cmd_buffer, sub_cmd, &mrt,
                                             active_clear_mask);
      }
   }

   pvr_volcanic_emit_bgnd_load_object(cmd_buffer, sub_cmd, &mrt,
                                      active_clear_mask, active_load_mask,
                                      false, sub_cmd->pds_bgnd);
   if (cmd_buffer->status != VK_SUCCESS)
      return;

   /* Build a real SPM partial-render reload background object for all stored
    * color attachments so resumed/final 3D passes after a PR reload flushed
    * 32x32 tiles instead of re-running CLEAR or zero. Multisampled reloads
    * run at sample rate and restore each stored sample individually.
    */
   const uint32_t pr_load_mask = sub_cmd->color_store_mask & active_view_mask;
   if (pr_load_mask != 0U) {
      if (sub_cmd->pds_bgnd[0] != 0ULL && active_clear_mask == 0U &&
          active_load_mask == pr_load_mask && mrt.num_tile_buffers == 0U) {
         memcpy(sub_cmd->pds_pr_bgnd, sub_cmd->pds_bgnd,
                sizeof(sub_cmd->pds_pr_bgnd));
      } else {
         pvr_volcanic_emit_bgnd_load_object(cmd_buffer, sub_cmd, &mrt,
                                            0U, pr_load_mask,
                                            true, sub_cmd->pds_pr_bgnd);
      }
   }
}

static bool pvr_volcanic_upload_sh_dma_pds(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   pvr_dev_addr_t sh_addr,
   uint32_t total_sh_dw,
   const uint32_t *sh_buf,
   const pco_gfx_ubo_sh *ubo_sh,
   struct pvr_volcanic_compute_pds_prog *prog_out,
   uint32_t *code_offset_out,
   uint32_t *data_offset_out)
{
   struct pvr_device *device = cmd_buffer->device;
   /* Splice GPU reads into the zero-initialized stage image. The gaps
    * include any short descriptor tails and linked epilogue constants.
    * Use the final descriptor words, including template offset patches.
    */
   struct pvr_doutd_burst bursts[2 * ARRAY_SIZE(ubo_sh->spans) + 1];
   STATIC_ASSERT(ARRAY_SIZE(bursts) < 32); /* Five-bit pixel PDS data size. */
   uint32_t n = 0, cursor = 0;
   if (!total_sh_dw || ubo_sh->count > ARRAY_SIZE(ubo_sh->spans))
      goto invalid;
   for (unsigned i = 0; i < ubo_sh->count; i++) {
      const pco_ubo_sh_span *sp = &ubo_sh->spans[i];
      if (sp->desc_sh + 4U > ubo_sh->spans[0].sh_start || sp->sh_start < cursor ||
          sp->sh_start + sp->dword_count > total_sh_dw)
         goto invalid;

      const uint32_t *desc = sh_buf + sp->desc_sh;
      const uint64_t base = (((uint64_t)desc[1] << 32) | desc[0]) + desc[3];
      const unsigned valid = pvr_volcanic_ubo_dma_dwords(sp, base, desc[2]);
      if (!valid)
         continue;
      if (sp->sh_start > cursor) {
         bursts[n++] = (struct pvr_doutd_burst){
            cursor, sp->sh_start - cursor, PVR_DEV_ADDR_OFFSET(sh_addr, cursor * 4U)
         };
      }
      bursts[n++] = (struct pvr_doutd_burst){
         sp->sh_start, valid, PVR_DEV_ADDR(base + sp->ubo_dword_offset * 4U)
      };
      cursor = sp->sh_start + valid;
   }
   if (cursor < total_sh_dw) {
      bursts[n++] = (struct pvr_doutd_burst){
         cursor, total_sh_dw - cursor, PVR_DEV_ADDR_OFFSET(sh_addr, cursor * 4U)
      };
   }
   pvr_volcanic_pack_doutd_bursts(bursts, n, prog_out->data, prog_out->code);
   prog_out->code_size_dw = n;
   prog_out->data_size_dw = 4 * n;
   prog_out->temps_used = 1;
   if (device->volcanic.sh_dma_pds_code.pvr_bo &&
       prog_out->code_size_dw == 1U &&
       prog_out->code[0] == 0xf4001000U) {
      if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                       prog_out->data,
                                       prog_out->data_size_dw,
                                       NULL,
                                       0U,
                                       data_offset_out,
                                       NULL))
         return false;
      *code_offset_out = device->volcanic.sh_dma_pds_code.code_offset;
      return true;
   }
   /* DOUTD instruction operands select consecutive data words. Only the
    * burst count determines the code; addresses and bounds are per draw.
    * Compute appends HALT and must use its own cache.
    */
   STATIC_ASSERT(ARRAY_SIZE(bursts) <=
                 ARRAY_SIZE(cmd_buffer->gfx_load_code_offsets));
   assert(n > 0U && n <= ARRAY_SIZE(bursts));
   uint32_t *cached = &cmd_buffer->gfx_load_code_offsets[n - 1U];
   if (!*cached)
      cmd_buffer->reset_dirty_flags |= PVR_VOLCANIC_RESET_GFX_LOAD_OFFSETS;
   if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                    prog_out->data,
                                    prog_out->data_size_dw,
                                    *cached ? NULL : prog_out->code,
                                    *cached ? 0U : n,
                                    data_offset_out,
                                    *cached ? NULL : cached))
      return false;
   *code_offset_out = *cached;
   return true;
invalid:
   cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   return false;
}

/* Shared SH register image builder (Packets 54/55): assemble the full
 * shared-register image from every used descriptor set (static and dynamic
 * UBOs/SSBOs, indirect texture/sampler indices), push constants, and per-stage
 * scratch memory, and upload it with DOUTD to SH.
 * Used by BOTH FS and VS. */
static uint32_t
pvr_volcanic_dyn_patches_new_cap(uint32_t needed)
{
   const uint32_t elem_size = (uint32_t)sizeof(struct pvr_volcanic_dyn_sh_patch);
   const uint32_t max_count =
      (uint32_t)MIN2((size_t)UINT32_MAX, SIZE_MAX / elem_size);
   if (needed > max_count)
      return 0U;

   const uint32_t target = MAX2(needed, 8U);
   /* util_next_power_of_two() shifts signed int 1, so stay at or below 2^30. */
   if (target > (1U << 30))
      return target <= (1U << 31) ? MIN2(1U << 31, max_count) : target;

   return MIN2(util_next_power_of_two(target), max_count);
}

static bool pvr_volcanic_ensure_cache_words(const VkAllocationCallbacks *alloc,
                                            uint32_t **words_io,
                                            uint32_t *cap_io,
                                            uint32_t needed_dw)
{
   if (*cap_io >= needed_dw)
      return true;
   vk_free(alloc, *words_io);
   const uint32_t new_cap = ALIGN_POT(MAX2(needed_dw, 64U), 16U);
   *words_io = vk_alloc(alloc,
                        new_cap * sizeof(uint32_t),
                        4U,
                        VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!*words_io) {
      *cap_io = 0U;
      return false;
   }
   *cap_io = new_cap;
   return true;
}

static uint32_t pvr_volcanic_get_color_write_enables(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_pipeline *pipe)
{
   if (!pipe)
      return 0xffU;
   const uint32_t raw_cwe = pipe->graphics.dynamic_color_write_enable
      ? cmd_buffer->vk.dynamic_graphics_state.cb.color_write_enables
      : pipe->graphics.color_write_enables;
   if (raw_cwe == 0xffU)
      return 0xffU;
   uint32_t cwe_mask = 0U;
   const uint32_t rt_count = MIN2(pipe->graphics.color_attachment_count,
                                  PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   for (uint32_t a = 0U; a < rt_count; a++) {
      const uint8_t loc_idx = pipe->graphics.color_attachment_locations[a];
      if (loc_idx < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS &&
          (raw_cwe & BITFIELD_BIT(a)))
         cwe_mask |= BITFIELD_BIT(loc_idx);
   }
   return cwe_mask;
}

static uint32_t pvr_volcanic_build_fs_meta(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_pipeline *pipe)
{
   uint32_t fs_meta = 0U;
   const uint32_t smask =
      (pipe ? pipe->graphics.sample_mask : 0xffffU) &
      ((1U << PVR_FS_META_SAMPLE_MASK_LENGTH) - 1U);
   if (pipe && pipe->graphics.alpha_to_one)
      fs_meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_ONE_OFFSET);
   fs_meta |= (pvr_volcanic_get_color_write_enables(cmd_buffer, pipe) & 0xffU)
              << PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET;
   fs_meta |= smask << PVR_FS_META_SAMPLE_MASK_OFFSET;
   if (pipe && pipe->graphics.alpha_to_coverage)
      fs_meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET);
   if (pipe && pipe->graphics.fs_sample_rate)
      fs_meta |= BITFIELD_BIT(PVR_FS_META_SAMPLE_SHADING);
   return fs_meta;
}

static inline uint32_t
pvr_volcanic_desc_set_used_mask(const bool *desc_set_used)
{
   uint32_t mask = 0U;
   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      if (desc_set_used[s])
         mask |= BITFIELD_BIT(s);
   }
   return mask;
}

static inline void
pvr_volcanic_tmpl_stamp_dyn_gens(struct pvr_volcanic_stage_desc_template *tmpl,
                                 const struct pvr_volcanic_draw_state *draw)
{
   if (!tmpl->dyn_patch_count)
      return;
   uint32_t mask = tmpl->dyn_set_mask;
   if (!mask)
      mask = (1U << PVR_MAX_DESCRIPTOR_SETS) - 1U;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      tmpl->dyn_gens[s] = draw->dyn_offset_gen[s];
   }
}

static inline bool
pvr_volcanic_tmpl_dyn_gens_match(
   const struct pvr_volcanic_stage_desc_template *tmpl,
   const struct pvr_volcanic_draw_state *draw)
{
   if (!tmpl->dyn_patch_count)
      return true;
   uint32_t mask = tmpl->dyn_set_mask;
   if (!mask)
      mask = (1U << PVR_MAX_DESCRIPTOR_SETS) - 1U;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      if (tmpl->dyn_gens[s] != draw->dyn_offset_gen[s])
         return false;
   }
   return true;
}

struct pvr_volcanic_stage_scratch_key {
   uint64_t scratch_addr;
   uint64_t spill_addr;
   uint64_t sg_shmem_addr;
   uint32_t scratch_stride;
   uint32_t spill_stride;
};

static inline bool
pvr_volcanic_stage_scratch_key_get(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   bool fragment,
   bool scratch_active,
   uint32_t scratch_size,
   bool spill_active,
   uint32_t spill_size,
   bool sg_shmem_active,
   uint32_t sg_shmem_size,
   struct pvr_volcanic_stage_scratch_key *out)
{
   *out = (struct pvr_volcanic_stage_scratch_key){ 0 };
   bool ready = true;
   if (scratch_active) {
      if (cmd_buffer->scratch.bo && cmd_buffer->scratch.stride >= scratch_size) {
         out->scratch_addr = cmd_buffer->scratch.bo->vma->dev_addr.addr;
         out->scratch_stride = cmd_buffer->scratch.stride;
      } else {
         ready = false;
      }
   }
   if (spill_active) {
      if (cmd_buffer->spill.bo && cmd_buffer->spill.stride >= spill_size) {
         out->spill_addr = cmd_buffer->spill.bo->vma->dev_addr.addr;
         out->spill_stride = cmd_buffer->spill.stride;
      } else {
         ready = false;
      }
   }
   if (sg_shmem_active) {
      const uint32_t stride = pco_global_shmem_stride(sg_shmem_size);
      const struct util_dynarray *slot_bos =
         fragment ? &cmd_buffer->fs_sg_shmem_bos
                  : &cmd_buffer->vs_sg_shmem_bos;
      bool found = false;
      util_dynarray_foreach (slot_bos, struct pvr_volcanic_slot_bo, slot_bo) {
         if (slot_bo->stride == stride) {
            out->sg_shmem_addr = slot_bo->bo->vma->dev_addr.addr;
            found = true;
            break;
         }
      }
      if (!found)
         ready = false;
   }
   return ready;
}

static inline bool
pvr_volcanic_stage_tmpl_matches(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_pipeline *pipe,
   bool fragment,
   const VkViewport *viewport,
   uint32_t front_face_op,
   uint32_t meta_count,
   uint32_t fs_meta,
   const float *blend_vals,
   uint32_t total_sh_dw,
   uint32_t used_mask,
   const struct pvr_volcanic_stage_scratch_key *scratch_key,
   const struct pvr_volcanic_stage_desc_template *cand)
{
   if (cand->valid_gen != cmd_buffer->cache_gen ||
       cand->pipe != pipe ||
       cand->total_dw != total_sh_dw ||
       cand->used_mask != used_mask ||
       cand->xfb_active ||
       cand->scratch_addr != scratch_key->scratch_addr ||
       cand->scratch_stride != scratch_key->scratch_stride ||
       cand->spill_addr != scratch_key->spill_addr ||
       cand->spill_stride != scratch_key->spill_stride ||
       cand->sg_shmem_addr != scratch_key->sg_shmem_addr ||
       (fragment && pipe->graphics.fs_front_face_op_count &&
        cand->front_face_op != front_face_op) ||
       (fragment && meta_count > 0U &&
        cand->fs_meta != fs_meta) ||
       (fragment && pipe->graphics.fs_fragcoord_vp_count &&
        memcmp(&cand->viewport, viewport, sizeof(VkViewport)) != 0) ||
       (blend_vals &&
        memcmp(cand->blend_consts, blend_vals, sizeof(cand->blend_consts)) != 0))
      return false;

   uint32_t mask = used_mask;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      const struct pvr_descriptor_set *set = cmd_buffer->draw.gfx_desc_sets[s];
      if (cand->sets[s] != set)
         return false;
      if ((cand->check_gen_mask & BITFIELD_BIT(s)) &&
          cand->set_gens[s] != set->update_gen)
         return false;
   }
   return true;
}

static inline uint32_t
pvr_volcanic_stage_tmpl_bucket(
   const struct pvr_volcanic_cmd_buffer *cmd_buffer,
   const struct pvr_volcanic_pipeline *pipe,
   bool fragment,
   const VkViewport *viewport,
   uint32_t front_face_op,
   uint32_t meta_count,
   uint32_t fs_meta,
   const float *blend_vals,
   uint32_t total_sh_dw,
   uint32_t used_mask,
   const struct pvr_volcanic_stage_scratch_key *scratch_key)
{
   uint64_t h = (uint64_t)(uintptr_t)pipe;
   h ^= (uint64_t)total_sh_dw << 1;
   h ^= (uint64_t)used_mask << 32;
   h *= UINT64_C(0x9e3779b97f4a7c15);

   uint32_t mask = used_mask;
   while (mask) {
      const uint32_t s = u_bit_scan(&mask);
      const uintptr_t set_ptr = (uintptr_t)cmd_buffer->draw.gfx_desc_sets[s];
      h ^= (uint64_t)set_ptr + (uint64_t)s;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
   }
   if (fragment && pipe->graphics.fs_front_face_op_count) {
      h ^= (uint64_t)front_face_op;
      h *= UINT64_C(0x94d049bb133111eb);
   }
   if (fragment && meta_count > 0U) {
      h ^= (uint64_t)fs_meta;
      h *= UINT64_C(0x9e3779b97f4a7c15);
   }
   if (fragment && pipe->graphics.fs_fragcoord_vp_count) {
      uint64_t vp_words[3];
      static_assert(sizeof(vp_words) == sizeof(*viewport),
                    "VkViewport size mismatch");
      memcpy(vp_words, viewport, sizeof(vp_words));
      for (uint32_t i = 0U; i < ARRAY_SIZE(vp_words); i++) {
         h ^= vp_words[i];
         h *= UINT64_C(0xbf58476d1ce4e5b9);
      }
   }
   if (blend_vals) {
      uint64_t bc_words[2];
      static_assert(sizeof(bc_words) == sizeof(((struct pvr_volcanic_stage_desc_template *)0)->blend_consts),
                    "blend_consts size mismatch");
      memcpy(bc_words, blend_vals, sizeof(bc_words));
      for (uint32_t i = 0U; i < ARRAY_SIZE(bc_words); i++) {
         h ^= bc_words[i];
         h *= UINT64_C(0x94d049bb133111eb);
      }
   }
   if (unlikely(scratch_key->scratch_addr || scratch_key->scratch_stride ||
                scratch_key->spill_addr || scratch_key->spill_stride ||
                scratch_key->sg_shmem_addr)) {
      h ^= scratch_key->scratch_addr;
      h *= UINT64_C(0x9e3779b97f4a7c15);
      h ^= scratch_key->spill_addr;
      h *= UINT64_C(0xbf58476d1ce4e5b9);
      h ^= scratch_key->sg_shmem_addr;
      h *= UINT64_C(0x94d049bb133111eb);
      h ^= (uint64_t)scratch_key->scratch_stride |
           ((uint64_t)scratch_key->spill_stride << 32);
      h *= UINT64_C(0x9e3779b97f4a7c15);
   }
   h ^= h >> 30;
   h *= UINT64_C(0xbf58476d1ce4e5b9);
   h ^= h >> 27;
   h *= UINT64_C(0x94d049bb133111eb);
   return (uint32_t)(h ^ (h >> 31)) &
          (PVR_VOLCANIC_STAGE_TMPL_CACHE_BUCKETS - 1U);
}

static inline uint64_t
pvr_volcanic_stage_sh_tmpl_hash(
   const struct pvr_volcanic_stage_desc_template *tmpl,
   uint32_t total_sh_dw,
   uint32_t push_const_start,
   uint32_t push_const_count,
   const uint8_t *push_constants,
   size_t push_constants_bytes,
   const uint32_t *sh_buf)
{
   uint64_t h = ((uint64_t)(uintptr_t)tmpl ^
                 ((uint64_t)total_sh_dw << 1)) *
                UINT64_C(0x9e3779b97f4a7c15);
   if (push_const_count > 0U && push_const_start < total_sh_dw) {
      const uint32_t pc_dw =
         MIN2(MIN2(push_const_count, total_sh_dw - push_const_start),
              (uint32_t)(push_constants_bytes / sizeof(uint32_t)));
      for (uint32_t i = 0U; i < pc_dw; i++) {
         uint32_t w;
         memcpy(&w, push_constants + (size_t)i * sizeof(uint32_t), sizeof(w));
         h = (h ^ (uint64_t)w) * UINT64_C(0xbf58476d1ce4e5b9);
      }
   }
   if (sh_buf) {
      for (uint32_t p = 0U; p < tmpl->dyn_patch_count; p++) {
         const struct pvr_volcanic_dyn_sh_patch *dp = &tmpl->dyn_patches[p];
         if (!dp->active)
            continue;
         for (uint32_t i = 0U; i < 4U && dp->dst_dw + i < total_sh_dw; i++) {
            h = (h ^ (uint64_t)sh_buf[dp->dst_dw + i]) *
                UINT64_C(0xbf58476d1ce4e5b9);
         }
      }
   }
   return h;
}

/* Add the dynamic offset of a draw to the address, so that shaders don't have
 * to do it for each access. If that wraps, nothing is in range.
 */
static void
pvr_volcanic_write_dynamic_desc(uint32_t *sh,
                                struct pvr_buffer_descriptor desc,
                                uint32_t dynamic_offset)
{
   uint64_t addr = desc.addr;
   if (util_add_overflow(uint64_t, addr, (uint64_t)dynamic_offset, &addr))
      desc.size = 0U;
   else
      desc.addr = addr;
   memcpy(sh, &desc, sizeof(desc));
}

#define PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES 32U

/* Pre-sort dynamic descriptor patches by ascending dst_dw and validate that
 * active patches stay within [0, total_sh_dw), fit within
 * PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES, and do not overlap each other.
 */
static bool
pvr_volcanic_sort_and_validate_dyn_patches(
   struct pvr_volcanic_dyn_sh_patch *patches,
   uint32_t count,
   uint32_t total_sh_dw)
{
   for (uint32_t i = 1U; i < count; i++) {
      const struct pvr_volcanic_dyn_sh_patch key = patches[i];
      uint32_t j = i;
      while (j > 0U && patches[j - 1U].dst_dw > key.dst_dw) {
         patches[j] = patches[j - 1U];
         j--;
      }
      patches[j] = key;
   }

   uint32_t active_dyn = 0U;
   bool have_prev_active = false;
   uint32_t prev_end_dw = 0U;
   for (uint32_t i = 0U; i < count; i++) {
      const struct pvr_volcanic_dyn_sh_patch *dp = &patches[i];
      if (!dp->active)
         continue;
      if (active_dyn >= PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES ||
          dp->dst_dw >= total_sh_dw ||
          total_sh_dw - dp->dst_dw < 4U)
         return false;
      if (have_prev_active && dp->dst_dw < prev_end_dw)
         return false;
      prev_end_dw = dp->dst_dw + 4U;
      have_prev_active = true;
      active_dyn++;
   }
   return true;
}

static inline uint64_t
pvr_volcanic_next_tmpl_static_gen(struct pvr_volcanic_cmd_draw_caches *caches)
{
   uint64_t next = ++caches->sh_tmpl_static_gen_next;
   if (unlikely(next == 0ULL)) {
      for (uint32_t i = 0U; i < PVR_VOLCANIC_STAGE_SH_CACHE_SIZE; i++) {
         caches->fs_sh_cache[i].tmpl_static_gen = 0ULL;
         caches->vs_sh_cache[i].tmpl_static_gen = 0ULL;
      }
      for (uint32_t i = 0U; i < PVR_VOLCANIC_STAGE_TMPL_CACHE_SIZE; i++) {
         caches->fs_desc_tmpl[i].static_gen = 0ULL;
         caches->vs_desc_tmpl[i].static_gen = 0ULL;
      }
      next = 1ULL;
      caches->sh_tmpl_static_gen_next = 1ULL;
   }
   return next;
}

static bool
pvr_volcanic_sh_cache_lookup_pc_only(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_stage_sh_cache *sh_caches,
   const pco_gfx_ubo_sh *ubo_sh,
   uint32_t total_sh_dw,
   uint32_t push_const_start,
   uint32_t push_const_count,
   uint32_t stage_push_gen,
   struct pvr_volcanic_stage_desc_template *tmpl,
   struct pvr_volcanic_compute_pds_prog *prog_out,
   pvr_dev_addr_t *code_off_out,
   pvr_dev_addr_t *data_off_out,
   uint32_t *data_dw_out,
   bool *probed_out,
   uint64_t *hash_out,
   uint32_t *bucket_out)
{
   if (probed_out)
      *probed_out = false;
   const size_t bytes = (size_t)total_sh_dw * sizeof(uint32_t);
   const size_t pc_off_bytes =
      (size_t)MIN2(push_const_start, total_sh_dw) * sizeof(uint32_t);
   const uint32_t pc_dw =
      push_const_start < total_sh_dw
         ? MIN2(push_const_count, total_sh_dw - push_const_start)
         : 0U;
   const size_t pc_bytes =
      MIN2((size_t)pc_dw * sizeof(uint32_t),
           sizeof(cmd_buffer->draw.push_constants));
   const size_t pc_end_bytes = pc_off_bytes + pc_bytes;

   uint64_t sh_hash = pvr_volcanic_stage_sh_tmpl_hash(
      tmpl, total_sh_dw, push_const_start, push_const_count,
      cmd_buffer->draw.push_constants, sizeof(cmd_buffer->draw.push_constants),
      NULL);

   uint32_t dyn_words[PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES][4];
   uint32_t active_dyn = 0U;

   if (tmpl->dyn_patch_count > 0U) {
      if (!tmpl->dyn_patches_sorted_valid)
         return false;
      for (uint32_t p = 0U; p < tmpl->dyn_patch_count; p++) {
         const struct pvr_volcanic_dyn_sh_patch *dp = &tmpl->dyn_patches[p];
         if (!dp->active)
            continue;
         if (active_dyn >= PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES)
            return false;
         const size_t dp_off = (size_t)dp->dst_dw * sizeof(uint32_t);
         const size_t dp_end = dp_off + 4U * sizeof(uint32_t);
         if (pc_bytes > 0U && dp_off < pc_end_bytes && pc_off_bytes < dp_end)
            return false;
         uint32_t *w = dyn_words[active_dyn++];
         pvr_volcanic_write_dynamic_desc(
            w, dp->desc,
            cmd_buffer->draw.gfx_dynamic_offsets[dp->set_idx][dp->dyn_idx]);
         for (uint32_t i = 0U; i < 4U; i++) {
            sh_hash = (sh_hash ^ (uint64_t)w[i]) *
                      UINT64_C(0xbf58476d1ce4e5b9);
         }
      }
   }

   const uint32_t sh_bucket =
      ((uint32_t)(sh_hash ^ (sh_hash >> 32))) &
      (PVR_VOLCANIC_STAGE_SH_CACHE_BUCKETS - 1U);
   for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_SH_CACHE_WAYS; w++) {
      struct pvr_volcanic_stage_sh_cache *sc =
         &sh_caches[sh_bucket * PVR_VOLCANIC_STAGE_SH_CACHE_WAYS + w];
      if (sc->valid_gen != cmd_buffer->cache_gen ||
          sc->ubo_sh != ubo_sh ||
          sc->total_dw != total_sh_dw ||
          sc->hash != sh_hash ||
          !sc->words)
         continue;

      const bool skip_static =
         tmpl->static_gen != 0ULL && sc->tmpl_static_gen == tmpl->static_gen;
      bool match = true;
      if (skip_static) {
         if (pc_bytes > 0U &&
             memcmp((const uint8_t *)sc->words + pc_off_bytes,
                    cmd_buffer->draw.push_constants, pc_bytes) != 0) {
            match = false;
         } else if (active_dyn > 0U) {
            uint32_t d = 0U;
            for (uint32_t p = 0U; p < tmpl->dyn_patch_count; p++) {
               const struct pvr_volcanic_dyn_sh_patch *dp = &tmpl->dyn_patches[p];
               if (!dp->active)
                  continue;
               const size_t s_off = (size_t)dp->dst_dw * sizeof(uint32_t);
               if (memcmp((const uint8_t *)sc->words + s_off,
                          dyn_words[d++], 4U * sizeof(uint32_t)) != 0) {
                  match = false;
                  break;
               }
            }
         }
      } else if (active_dyn == 0U) {
         match =
            (pc_off_bytes == 0U ||
             memcmp(sc->words, tmpl->words, pc_off_bytes) == 0) &&
            (pc_bytes == 0U ||
             memcmp((const uint8_t *)sc->words + pc_off_bytes,
                    cmd_buffer->draw.push_constants, pc_bytes) == 0) &&
            (pc_end_bytes == bytes ||
             memcmp((const uint8_t *)sc->words + pc_end_bytes,
                    (const uint8_t *)tmpl->words + pc_end_bytes,
                    bytes - pc_end_bytes) == 0);
      } else {
         size_t pos = 0U;
         bool pc_pending = pc_bytes > 0U;
         uint32_t d = 0U;
         for (uint32_t p = 0U; p < tmpl->dyn_patch_count; p++) {
            const struct pvr_volcanic_dyn_sh_patch *dp = &tmpl->dyn_patches[p];
            if (!dp->active)
               continue;
            const size_t s_off = (size_t)dp->dst_dw * sizeof(uint32_t);
            if (pc_pending && pc_off_bytes < s_off) {
               if ((pc_off_bytes > pos &&
                    memcmp((const uint8_t *)sc->words + pos,
                           (const uint8_t *)tmpl->words + pos,
                           pc_off_bytes - pos) != 0) ||
                   memcmp((const uint8_t *)sc->words + pc_off_bytes,
                          cmd_buffer->draw.push_constants, pc_bytes) != 0) {
                  match = false;
                  break;
               }
               pos = pc_end_bytes;
               pc_pending = false;
            }
            if ((s_off > pos &&
                 memcmp((const uint8_t *)sc->words + pos,
                        (const uint8_t *)tmpl->words + pos,
                        s_off - pos) != 0) ||
                memcmp((const uint8_t *)sc->words + s_off,
                       dyn_words[d++], 4U * sizeof(uint32_t)) != 0) {
               match = false;
               break;
            }
            pos = s_off + 4U * sizeof(uint32_t);
         }
         if (match && pc_pending) {
            if ((pc_off_bytes > pos &&
                 memcmp((const uint8_t *)sc->words + pos,
                        (const uint8_t *)tmpl->words + pos,
                        pc_off_bytes - pos) != 0) ||
                memcmp((const uint8_t *)sc->words + pc_off_bytes,
                       cmd_buffer->draw.push_constants, pc_bytes) != 0)
               match = false;
            else
               pos = pc_end_bytes;
         }
         if (match && pos < bytes &&
             memcmp((const uint8_t *)sc->words + pos,
                    (const uint8_t *)tmpl->words + pos,
                    bytes - pos) != 0)
            match = false;
      }
      if (!match)
         continue;
      if (!skip_static && tmpl->static_gen != 0ULL)
         sc->tmpl_static_gen = tmpl->static_gen;

      if (prog_out) {
         prog_out->data_size_dw = sc->data_dw;
         prog_out->code_size_dw = sc->data_dw / 4U;
      }
      tmpl->push_gen = stage_push_gen;
      pvr_volcanic_tmpl_stamp_dyn_gens(tmpl, &cmd_buffer->draw);
      tmpl->code_offset = sc->code_off.addr;
      tmpl->data_offset = sc->data_off.addr;
      tmpl->data_dw = sc->data_dw;
      tmpl->valid_gen = cmd_buffer->cache_gen;
      *code_off_out = sc->code_off;
      *data_off_out = sc->data_off;
      *data_dw_out = sc->data_dw;
      return true;
   }
   if (probed_out) {
      *probed_out = true;
      *hash_out = sh_hash;
      *bucket_out = sh_bucket;
   }
   return false;
}

/* Write all descriptors of a binding to where a draw has them. */
static bool
pvr_volcanic_write_shared_desc(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                               const struct vk_pipeline_layout *pipe_layout,
                               const pco_desc_sh *desc,
                               uint64_t zero_va,
                               uint32_t *sh_buf,
                               uint32_t total_sh_dw)
{
   const struct pvr_descriptor_set *set = cmd_buffer->draw.gfx_desc_sets[desc->set];
   const struct pvr_descriptor_set_layout *layout = set ? set->layout : NULL;
   if (!layout && pipe_layout && desc->set < pipe_layout->set_count &&
       pipe_layout->set_layouts[desc->set])
      layout = vk_to_pvr_descriptor_set_layout(pipe_layout->set_layouts[desc->set]);
   if (!layout || desc->binding >= layout->binding_count)
      return true;

   const struct pvr_descriptor_set_layout_binding *bind = &layout->bindings[desc->binding];
   if (bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      if (set && set->mapping &&
          desc->sh_start * sizeof(uint32_t) + bind->descriptor_count <=
             total_sh_dw * sizeof(uint32_t))
         memcpy(sh_buf + desc->sh_start, (const uint8_t *)set->mapping + bind->offset,
                bind->descriptor_count);
      return true;
   }

   if (desc->sh_start + desc->dwords * bind->descriptor_count > total_sh_dw)
      return false;

   for (uint32_t elem = 0U; elem < bind->descriptor_count; elem++) {
      uint32_t *dst = sh_buf + desc->sh_start + elem * desc->dwords;
      if (bind->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
          bind->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
         struct pvr_buffer_descriptor buffer = { 0 };
         if (set && set->mapping)
            memcpy(&buffer, (const uint8_t *)set->mapping + bind->offset + elem * bind->stride,
                   sizeof(buffer));
         if (!buffer.addr)
            buffer.addr = zero_va;
         memcpy(dst, &buffer, sizeof(buffer));
         continue;
      }

      /* The shader may not need all of it. */
      uint32_t words[PVR_MAX_DESCRIPTOR_SIZE / sizeof(uint32_t)] = { 0 };
      assert(desc->dwords <= ARRAY_SIZE(words));
      if (!pvr_volcanic_upload_static_desc(cmd_buffer, set, bind, elem, layout->size,
                                           ARRAY_SIZE(words), 0U, words, true, true))
         return false;
      memcpy(dst, words, desc->dwords * sizeof(uint32_t));
   }
   return true;
}

static __attribute__((noinline)) bool
pvr_volcanic_build_stage_sh_pds_slow(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_cmd_draw_caches *caches,
   uint32_t view_index,
   const struct pvr_volcanic_pipeline *pipe,
   const VkViewport *viewport,
   uint32_t front_face_op,
   bool use_template,
   uint32_t tmpl_bucket,
   uint32_t used_mask,
   struct pvr_volcanic_stage_desc_template *tmpl,
   bool pc_only_probed,
   uint64_t pc_only_hash,
   uint32_t pc_only_bucket,
   uint32_t fs_meta,
   const float *blend_vals,
   struct pvr_volcanic_compute_pds_prog *prog_out,
   pvr_dev_addr_t *code_off_out,
   pvr_dev_addr_t *data_off_out,
   uint32_t *data_dw_out)
{
   struct pvr_device *device = cmd_buffer->device;
   const bool fragment = viewport != NULL;
   const bool *desc_set_used =
      fragment ? pipe->graphics.fs_desc_set_used
               : pipe->graphics.vs_desc_set_used;
   const bool *desc_set_in_memory =
      fragment ? pipe->graphics.fs_desc_set_in_memory
               : pipe->graphics.vs_desc_set_in_memory;
   const uint32_t *desc_set_sh_start =
      fragment ? pipe->graphics.fs_desc_set_sh_start
               : pipe->graphics.vs_desc_set_sh_start;
   const uint32_t *desc_set_sh_count =
      fragment ? pipe->graphics.fs_desc_set_sh_count
               : pipe->graphics.vs_desc_set_sh_count;
   const uint32_t *desc_set_dyn_sh_start =
      fragment ? pipe->graphics.fs_desc_set_dyn_sh_start
               : pipe->graphics.vs_desc_set_dyn_sh_start;
   const uint32_t *desc_set_dyn_sh_count =
      fragment ? pipe->graphics.fs_desc_set_dyn_sh_count
               : pipe->graphics.vs_desc_set_dyn_sh_count;
   const uint32_t total_sh_dw =
      fragment ? pipe->graphics.fs_usc_shareds
               : pipe->graphics.vs_usc_shareds;
   const uint32_t push_const_start =
      fragment ? pipe->graphics.fs_push_const_start
               : pipe->graphics.vs_push_const_start;
   const uint32_t push_const_count =
      fragment ? pipe->graphics.fs_push_const_count
               : pipe->graphics.vs_push_const_count;
   const uint32_t meta_start = fragment ? pipe->graphics.fs_meta_start : 0U;
   const uint32_t meta_count = fragment ? pipe->graphics.fs_meta_count : 0U;
   const uint32_t scratch_size =
      fragment ? pipe->graphics.fs_scratch_size : pipe->graphics.vs_scratch_size;
   const uint32_t scratch_start =
      fragment ? pipe->graphics.fs_scratch_start : pipe->graphics.vs_scratch_start;
   const uint32_t scratch_count =
      fragment ? pipe->graphics.fs_scratch_count : pipe->graphics.vs_scratch_count;
   const uint32_t spill_size =
      fragment ? pipe->graphics.fs_spill_size : pipe->graphics.vs_spill_size;
   const uint32_t spill_start =
      fragment ? pipe->graphics.fs_spill_start : pipe->graphics.vs_spill_start;
   const uint32_t spill_count =
      fragment ? pipe->graphics.fs_spill_count : pipe->graphics.vs_spill_count;
   const uint32_t sg_shmem_size =
      fragment ? pipe->graphics.fs_sg_shmem_size : pipe->graphics.vs_sg_shmem_size;
   const uint32_t sg_shmem_start =
      fragment ? pipe->graphics.fs_sg_shmem_start : pipe->graphics.vs_sg_shmem_start;
   const uint32_t sg_shmem_count =
      fragment ? pipe->graphics.fs_sg_shmem_count : pipe->graphics.vs_sg_shmem_count;
   const pco_range view = fragment ? pipe->graphics.fs_view_index
                                   : pipe->graphics.vs_view_index;
   const pco_gfx_ubo_sh *ubo_sh = fragment ? &pipe->graphics.fs_ubo_sh
                                           : &pipe->graphics.vs_ubo_sh;
   const uint32_t *const_pool = fragment ? pipe->graphics.fs_const_pool
                                         : pipe->graphics.vs_const_pool;
   const uint32_t const_pool_count =
      fragment ? pipe->graphics.fs_const_pool_count
               : pipe->graphics.vs_const_pool_count;
   const uint32_t const_pool_sh_start =
      fragment ? pipe->graphics.fs_const_pool_sh_start
               : pipe->graphics.vs_const_pool_sh_start;
   const struct vk_pipeline_layout *pipe_layout = pipe->layout;
   struct pvr_volcanic_stage_desc_template *tmpls =
      fragment ? caches->fs_desc_tmpl : caches->vs_desc_tmpl;
   uint32_t *tmpl_next =
      fragment ? &caches->fs_desc_tmpl_next : &caches->vs_desc_tmpl_next;
   struct pvr_volcanic_stage_sh_cache *sh_caches =
      fragment ? caches->fs_sh_cache : caches->vs_sh_cache;
   uint32_t *sh_cache_next =
      fragment ? &caches->fs_sh_cache_next : &caches->vs_sh_cache_next;
   struct pvr_volcanic_stage_desc_template **last_tmpl =
      fragment ? &caches->last_fs_desc_tmpl : &caches->last_vs_desc_tmpl;
   struct pvr_volcanic_compute_pds_prog local_prog;
   struct pvr_volcanic_compute_pds_prog *out_prog =
      prog_out ? prog_out : &local_prog;
   uint32_t sh_buf[PVR_VOLCANIC_MAX_STAGE_SHAREDS];

   if (tmpl) {
      if (push_const_start == 0U && push_const_count == total_sh_dw &&
          push_const_count * 4U <= sizeof(cmd_buffer->draw.push_constants) &&
          !tmpl->dyn_patch_count) {
         memcpy(sh_buf, cmd_buffer->draw.push_constants,
                total_sh_dw * sizeof(uint32_t));
      } else {
         memcpy(sh_buf, tmpl->words, total_sh_dw * sizeof(uint32_t));
         if (push_const_count > 0U && push_const_start < total_sh_dw) {
            const uint32_t pc_dw =
               MIN2(push_const_count, total_sh_dw - push_const_start);
            const uint32_t pc_bytes =
               MIN2(pc_dw * 4U, (uint32_t)sizeof(cmd_buffer->draw.push_constants));
            memcpy(sh_buf + push_const_start, cmd_buffer->draw.push_constants,
                   pc_bytes);
         }
         for (uint32_t p = 0U; p < tmpl->dyn_patch_count; p++) {
            const struct pvr_volcanic_dyn_sh_patch *dp = &tmpl->dyn_patches[p];
            if (dp->active)
               pvr_volcanic_write_dynamic_desc(
                  sh_buf + dp->dst_dw, dp->desc,
                  cmd_buffer->draw.gfx_dynamic_offsets[dp->set_idx][dp->dyn_idx]);
         }
      }
      goto upload_image;
   }

   memset(sh_buf, 0, total_sh_dw * sizeof(uint32_t));
   if (view.count && view.start < total_sh_dw)
      sh_buf[view.start] = view_index;
   uint32_t dyn_patch_count = 0U;
   struct pvr_volcanic_dyn_sh_patch
      dyn_patches[PVR_MAX_DESCRIPTOR_SETS * PVR_MAX_DYNAMIC_BUFFERS];
   if (!fragment && pipe->graphics.has_xfb && cmd_buffer->xfb.active) {
      unsigned start = pipe->graphics.vs_xfb_range.start;
      assert(start + PVR_VOLCANIC_XFB_SH_COUNT <= total_sh_dw);
      memcpy(sh_buf + start, cmd_buffer->xfb.shared, sizeof(cmd_buffer->xfb.shared));
   }
   if (!fragment && pipe->graphics.vs_gs_out_va_count) {
      unsigned start = pipe->graphics.vs_gs_out_va_start;
      assert(start + pipe->graphics.vs_gs_out_va_count <= total_sh_dw);
      sh_buf[start + 0U] = (uint32_t)cmd_buffer->draw.gs_out_vbo_va;
      sh_buf[start + 1U] = (uint32_t)(cmd_buffer->draw.gs_out_vbo_va >> 32);
      if (pipe->graphics.tess_eval_vs) {
         sh_buf[start + 2U] = (uint32_t)cmd_buffer->draw.tess_patch_buf_va;
         sh_buf[start + 3U] = (uint32_t)(cmd_buffer->draw.tess_patch_buf_va >> 32);
      }
   }
   const uint64_t zero_va =
      (device->null_state.zero_bo && device->null_state.zero_bo->vma)
         ? device->null_state.zero_bo->vma->dev_addr.addr
         : 0ULL;
   if (fragment && pipe->graphics.fs_fragcoord_vp_count) {
      float half_w = viewport->width * 0.5f;
      float half_h = viewport->height * 0.5f;
      const float values[] = { viewport->x + half_w, viewport->y + half_h, half_w, half_h,
                               MIN2(viewport->minDepth, viewport->maxDepth),
                               MAX2(viewport->minDepth, viewport->maxDepth) };
      unsigned start = pipe->graphics.fs_fragcoord_vp_start;
      unsigned count = pipe->graphics.fs_fragcoord_vp_count;
      assert(count <= ARRAY_SIZE(values) && start + count <= total_sh_dw);
      memcpy(sh_buf + start, values, count * sizeof(float));
   }
   if (fragment && pipe->graphics.fs_blend_consts_count) {
      const float *values = blend_vals;
      unsigned dst = pipe->graphics.fs_blend_consts_start;
      assert(dst + pipe->graphics.fs_blend_consts_count <= total_sh_dw);
      u_foreach_bit (component, pipe->graphics.fs_blend_consts_needed)
         memcpy(&sh_buf[dst++], &values[component], sizeof(float));
   }
   if (!pvr_volcanic_write_static_sampler(cmd_buffer, sh_buf, total_sh_dw,
                                          fragment ? pipe->graphics.fs_point_sampler
                                                   : pipe->graphics.vs_point_sampler,
                                          false))
      return false;
   if (fragment && !pvr_volcanic_write_static_sampler(cmd_buffer, sh_buf, total_sh_dw,
                                                      pipe->graphics.fs_ia_sampler, true))
      return false;
   if (meta_count > 0U && meta_start < total_sh_dw)
      sh_buf[meta_start] = fs_meta;
   if (fragment && pipe->graphics.fs_front_face_op_count > 0U &&
       pipe->graphics.fs_front_face_op_start < total_sh_dw) {
      sh_buf[pipe->graphics.fs_front_face_op_start] = front_face_op;
   }
   if (fragment && pipe->graphics.fs_tile_buffers_count > 0U) {
      const uint32_t tb_start = pipe->graphics.fs_tile_buffers_start;
      const uint32_t tb_count = pipe->graphics.fs_tile_buffers_count / 2U;
      if (tb_start + tb_count * 2U <= total_sh_dw) {
         if (pvr_device_tile_buffer_ensure_cap(device, tb_count) != VK_SUCCESS) {
            cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
            return false;
         }
         for (uint32_t u = 0U; u < tb_count; u++) {
            const uint64_t tb_va =
               device->tile_buffer_state.buffers[u]->vma->dev_addr.addr;
            sh_buf[tb_start + u * 2U + 0U] = (uint32_t)(tb_va & 0xffffffffULL);
            sh_buf[tb_start + u * 2U + 1U] = (uint32_t)(tb_va >> 32);
         }
      }
   }
   if (push_const_count > 0U && push_const_start < total_sh_dw) {
      const uint32_t pc_dw =
         MIN2(push_const_count, total_sh_dw - push_const_start);
      const uint32_t pc_bytes =
         MIN2(pc_dw * 4U, (uint32_t)sizeof(cmd_buffer->draw.push_constants));
      memcpy(sh_buf + push_const_start, cmd_buffer->draw.push_constants, pc_bytes);
   }
   if (!pvr_volcanic_write_instance_bo(cmd_buffer,
                                       &device->volcanic.shared_private,
                                       &cmd_buffer->scratch,
                                       sh_buf, total_sh_dw, scratch_size,
                                       (pco_range){ .start = scratch_start, .count = scratch_count }) ||
       !pvr_volcanic_write_instance_bo(cmd_buffer,
                                       &device->volcanic.shared_spill,
                                       &cmd_buffer->spill,
                                       sh_buf, total_sh_dw, spill_size,
                                       (pco_range){ .start = spill_start, .count = spill_count }) ||
       !pvr_volcanic_write_slot_bo(cmd_buffer,
                                   fragment ? &cmd_buffer->fs_sg_shmem_bos
                                            : &cmd_buffer->vs_sg_shmem_bos,
                                   sh_buf, total_sh_dw, sg_shmem_size,
                                   (pco_range){ .start = sg_shmem_start, .count = sg_shmem_count }))
      return false;

   uint32_t check_gen_mask = 0U;
   for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
      (void)desc_set_dyn_sh_count;
      if (!desc_set_used[s])
         continue;
      const struct pvr_descriptor_set *set = cmd_buffer->draw.gfx_desc_sets[s];
      const bool in_mem = desc_set_in_memory && desc_set_in_memory[s];
      if (set && (!in_mem || set == cmd_buffer->push_set_gfx.set ||
                  (set->layout && set->layout->dynamic_buffer_count > 0U)))
         check_gen_mask |= BITFIELD_BIT(s);
      const struct pvr_descriptor_set_layout *layout =
         (set && set->layout)
            ? set->layout
            : ((pipe_layout && s < pipe_layout->set_count &&
                pipe_layout->set_layouts[s])
                  ? vk_to_pvr_descriptor_set_layout(pipe_layout->set_layouts[s])
                  : NULL);
      if (!layout)
         continue;
      const uint32_t sh_base = desc_set_sh_start[s];
      const uint32_t dyn_sh_base = desc_set_dyn_sh_start[s];
      assert(sh_base <= total_sh_dw);
      if (in_mem && desc_set_sh_count[s] >= 3U &&
          sh_base + desc_set_sh_count[s] <= total_sh_dw) {
         if (set && set == cmd_buffer->push_set_gfx.set &&
             !pvr_volcanic_upload_push_set(cmd_buffer, cmd_buffer->push_set_gfx.set))
            return false;
         const uint64_t set_va =
            (set && set->dev_addr.addr) ? set->dev_addr.addr : zero_va;
         sh_buf[sh_base + 0U] = (uint32_t)(set_va & 0xffffffffULL);
         sh_buf[sh_base + 1U] = (uint32_t)(set_va >> 32);
         sh_buf[sh_base + 2U] = set ? set->tex_state_base_idx : 0U;
         if (desc_set_sh_count[s] > 3U)
            sh_buf[sh_base + 3U] = 0U;
      }
      for (uint32_t b = 0U; layout->dynamic_buffer_count && b < layout->binding_count; b++) {
         const struct pvr_descriptor_set_layout_binding *bind =
            &layout->bindings[b];
         if (bind->dynamic_buffer_idx == ~0U)
            continue;
         for (uint32_t elem = 0U; elem < bind->descriptor_count; elem++) {
            const uint32_t dst_dw =
               dyn_sh_base + (bind->dynamic_buffer_idx + elem) * 4U;
            if (dst_dw + 4U > total_sh_dw)
               continue;
            uint64_t dyn_addr = 0ULL;
            uint32_t dyn_size = 0U;
            uint32_t dyn_off = 0U;
            if (set) {
               const struct pvr_buffer_descriptor *desc =
                  &set->dynamic_buffers[bind->dynamic_buffer_idx + elem];
               dyn_addr = desc->addr;
               dyn_size = desc->size;
               dyn_off = desc->size
                         ? cmd_buffer->draw.gfx_dynamic_offsets[s][bind->dynamic_buffer_idx + elem]
                         : 0U;
            }
            if (dyn_addr == 0ULL && zero_va != 0ULL) {
               dyn_addr = zero_va;
               dyn_off = 0U;
            }
            const struct pvr_buffer_descriptor dyn_desc = {
               .addr = dyn_addr, .size = dyn_size,
            };
            pvr_volcanic_write_dynamic_desc(sh_buf + dst_dw, dyn_desc, dyn_off);
            if (dyn_patch_count < ARRAY_SIZE(dyn_patches)) {
               dyn_patches[dyn_patch_count++] = (struct pvr_volcanic_dyn_sh_patch){
                  .desc = dyn_desc,
                  .dst_dw = dst_dw,
                  .set_idx = (uint8_t)s,
                  .dyn_idx = (uint8_t)(bind->dynamic_buffer_idx + elem),
                  .active = (set != NULL && dyn_size != 0U &&
                             !(dyn_addr == zero_va && dyn_off == 0U &&
                               set->dynamic_buffers[bind->dynamic_buffer_idx + elem].addr == 0ULL)),
               };
            }
         }
      }
   }
   for (uint32_t d = 0U; d < ubo_sh->desc_count; d++) {
      if (!pvr_volcanic_write_shared_desc(cmd_buffer, pipe_layout, &ubo_sh->descs[d],
                                          zero_va, sh_buf, total_sh_dw))
         return false;
   }
   if (const_pool_count > 0U) {
      if (const_pool_count > PCO_VOLCANIC_MAX_CONST_POOL ||
          const_pool_sh_start > total_sh_dw ||
          const_pool_count > total_sh_dw - const_pool_sh_start) {
         cmd_buffer->status = vk_error(device, VK_ERROR_UNKNOWN);
         return false;
      }
      memcpy(sh_buf + const_pool_sh_start, const_pool,
             const_pool_count * sizeof(uint32_t));
   }

   if (use_template) {
      struct pvr_volcanic_stage_scratch_key scratch_key = { 0 };
      const bool scratch_active =
         scratch_count >= 3U && scratch_size > 0U &&
         scratch_start + 3U <= total_sh_dw;
      const bool spill_active =
         spill_count >= 3U && spill_size > 0U &&
         spill_start + 3U <= total_sh_dw;
      const bool sg_shmem_active =
         sg_shmem_count >= 2U && sg_shmem_size > 0U &&
         sg_shmem_start + 2U <= total_sh_dw;
      if (unlikely(scratch_active || spill_active || sg_shmem_active)) {
         if (!pvr_volcanic_stage_scratch_key_get(
                cmd_buffer, fragment, scratch_active, scratch_size,
                spill_active, spill_size, sg_shmem_active, sg_shmem_size,
                &scratch_key))
            goto upload_image;
         tmpl_bucket = pvr_volcanic_stage_tmpl_bucket(
            cmd_buffer, pipe, fragment, viewport, front_face_op,
            meta_count, fs_meta, blend_vals, total_sh_dw, used_mask,
            &scratch_key);
      }
      const uint32_t tmpl_base_slot =
         tmpl_bucket * PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS;
      uint32_t tmpl_slot =
         tmpl_base_slot + ((*tmpl_next)++ & (PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS - 1U));
      for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS; w++) {
         if (tmpls[tmpl_base_slot + w].valid_gen != cmd_buffer->cache_gen) {
            tmpl_slot = tmpl_base_slot + w;
            break;
         }
      }
      tmpl = &tmpls[tmpl_slot];
      if (!pvr_volcanic_ensure_cache_words(&cmd_buffer->vk.pool->alloc,
                                           &tmpl->words,
                                           &tmpl->words_cap,
                                           total_sh_dw)) {
         tmpl->valid_gen = 0U;
         tmpl->static_gen = 0ULL;
         cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         return false;
      }
      tmpl->valid_gen = 0U;
      tmpl->static_gen = 0ULL;
      tmpl->pipe = pipe;
      tmpl->total_dw = total_sh_dw;
      tmpl->used_mask = (uint8_t)used_mask;
      tmpl->check_gen_mask = (uint8_t)check_gen_mask;
      tmpl->front_face_op = front_face_op;
      tmpl->fs_meta = fs_meta;
      tmpl->xfb_active = false;
      tmpl->scratch_addr = scratch_key.scratch_addr;
      tmpl->spill_addr = scratch_key.spill_addr;
      tmpl->sg_shmem_addr = scratch_key.sg_shmem_addr;
      tmpl->scratch_stride = scratch_key.scratch_stride;
      tmpl->spill_stride = scratch_key.spill_stride;
      if (fragment && pipe->graphics.fs_fragcoord_vp_count)
         tmpl->viewport = *viewport;
      if (blend_vals)
         memcpy(tmpl->blend_consts, blend_vals, sizeof(tmpl->blend_consts));
      for (uint32_t s = 0U; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         const struct pvr_descriptor_set *set =
            desc_set_used[s] ? cmd_buffer->draw.gfx_desc_sets[s] : NULL;
         tmpl->sets[s] = set;
         tmpl->set_gens[s] = set ? set->update_gen : 0U;
      }
      tmpl->dyn_patch_count = dyn_patch_count;
      if (dyn_patch_count > 0U) {
         if (tmpl->dyn_patches_cap < dyn_patch_count) {
            const uint32_t new_cap =
               pvr_volcanic_dyn_patches_new_cap(dyn_patch_count);
            struct pvr_volcanic_dyn_sh_patch *new_patches =
               new_cap ? vk_alloc(&cmd_buffer->vk.pool->alloc,
                                  (size_t)new_cap * sizeof(dyn_patches[0]),
                                  _Alignof(struct pvr_volcanic_dyn_sh_patch),
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)
                       : NULL;
            if (!new_patches) {
               tmpl->dyn_patch_count = 0U;
               tmpl->dyn_set_mask = 0U;
               tmpl->dyn_patches_sorted_valid = false;
               tmpl->valid_gen = 0U;
               cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
               return false;
            }
            vk_free(&cmd_buffer->vk.pool->alloc, tmpl->dyn_patches);
            tmpl->dyn_patches = new_patches;
            tmpl->dyn_patches_cap = new_cap;
         }
         memcpy(tmpl->dyn_patches, dyn_patches,
                (size_t)dyn_patch_count * sizeof(dyn_patches[0]));
         tmpl->dyn_patches_sorted_valid =
            pvr_volcanic_sort_and_validate_dyn_patches(tmpl->dyn_patches,
                                                       dyn_patch_count,
                                                       total_sh_dw);
         if (!tmpl->dyn_patches_sorted_valid) {
            memcpy(tmpl->dyn_patches, dyn_patches,
                   (size_t)dyn_patch_count * sizeof(dyn_patches[0]));
         }
         uint8_t dyn_set_mask = 0U;
         if (!tmpl->dyn_patches_sorted_valid ||
             dyn_patch_count > PVR_VOLCANIC_PC_ONLY_MAX_DYN_PATCHES) {
            dyn_set_mask = (uint8_t)((1U << PVR_MAX_DESCRIPTOR_SETS) - 1U);
         } else {
            for (uint32_t p = 0U; p < dyn_patch_count; p++) {
               const uint32_t s = tmpl->dyn_patches[p].set_idx;
               if (s < PVR_MAX_DESCRIPTOR_SETS) {
                  dyn_set_mask |= (uint8_t)BITFIELD_BIT(s);
               } else {
                  dyn_set_mask = (uint8_t)((1U << PVR_MAX_DESCRIPTOR_SETS) - 1U);
                  break;
               }
            }
         }
         tmpl->dyn_set_mask = dyn_set_mask;
      } else {
         tmpl->dyn_set_mask = 0U;
         tmpl->dyn_patches_sorted_valid = true;
      }
      memcpy(tmpl->words, sh_buf, total_sh_dw * sizeof(uint32_t));
      tmpl->static_gen = pvr_volcanic_next_tmpl_static_gen(caches);
   }

upload_image:
   if (unlikely(PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))) {
      fprintf(stderr,
              "[pvr-volcanic] sh_buf(%udw scratch=%u@sh%u+%u):",
              total_sh_dw,
              scratch_size,
              scratch_start,
              scratch_count);
      for (uint32_t i = 0U; i < total_sh_dw; i++)
         fprintf(stderr, " %08x", sh_buf[i]);
      fprintf(stderr, "\n");
   }

   /* Compare the patched image, not the UBO contents. Reusing the DMA
    * program still fetches the addressed UBO on every execution. For
    * templated stages up to PVR_VOLCANIC_MAX_STAGE_SHAREDS, hash only the
    * template pointer and variable words (push constants and active dynamic
    * descriptor patches); full memcmp against sc->words prevents false
    * aliasing across template eviction or static descriptor updates.
    */
   const bool by_content =
      !tmpl ||
      (total_sh_dw <= PVR_VOLCANIC_MAX_STAGE_SHAREDS &&
       (push_const_count || tmpl->dyn_patch_count));
   uint32_t sh_data_offset = 0U, sh_code_offset = 0U;
   uint64_t sh_hash = 0ULL;
   uint32_t sh_bucket = 0U;
   if (by_content) {
      if (pc_only_probed && tmpl) {
         /* Already hashed and probed all ways in pc_only() with identical bytes. */
         sh_hash = pc_only_hash;
         sh_bucket = pc_only_bucket;
      } else {
         if (tmpl) {
            sh_hash = pvr_volcanic_stage_sh_tmpl_hash(
               tmpl, total_sh_dw, push_const_start, push_const_count,
               cmd_buffer->draw.push_constants,
               sizeof(cmd_buffer->draw.push_constants),
               sh_buf);
         } else {
            sh_hash = (uint64_t)total_sh_dw * UINT64_C(0x9e3779b97f4a7c15);
            for (uint32_t i = 0U; i < total_sh_dw; i++)
               sh_hash = (sh_hash ^ (uint64_t)sh_buf[i]) * UINT64_C(0xbf58476d1ce4e5b9);
         }
         sh_bucket = ((uint32_t)(sh_hash ^ (sh_hash >> 32))) &
                     (PVR_VOLCANIC_STAGE_SH_CACHE_BUCKETS - 1U);
         for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_SH_CACHE_WAYS; w++) {
            struct pvr_volcanic_stage_sh_cache *sc =
               &sh_caches[sh_bucket * PVR_VOLCANIC_STAGE_SH_CACHE_WAYS + w];
            if (sc->valid_gen == cmd_buffer->cache_gen &&
                sc->ubo_sh == ubo_sh &&
                sc->total_dw == total_sh_dw &&
                sc->hash == sh_hash &&
                sc->words &&
                memcmp(sc->words, sh_buf, total_sh_dw * sizeof(uint32_t)) == 0) {
               if (tmpl && tmpl->dyn_patches_sorted_valid &&
                   tmpl->static_gen != 0ULL)
                  sc->tmpl_static_gen = tmpl->static_gen;
               out_prog->data_size_dw = sc->data_dw;
               out_prog->code_size_dw = sc->data_dw / 4U;
               sh_code_offset = sc->code_off.addr;
               sh_data_offset = sc->data_off.addr;
               goto done;
            }
         }
      }
   }

   pvr_dev_addr_t sh_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                total_sh_dw * sizeof(uint32_t),
                                16U,
                                sh_buf,
                                &sh_addr))
      return false;
   if (!pvr_volcanic_upload_sh_dma_pds(cmd_buffer, sh_addr, total_sh_dw,
                                       sh_buf, ubo_sh, out_prog, &sh_code_offset,
                                       &sh_data_offset))
      return false;
   if (!by_content)
      goto done;

   const uint32_t sh_base_slot =
      sh_bucket * PVR_VOLCANIC_STAGE_SH_CACHE_WAYS;
   uint32_t sh_slot = sh_base_slot + ((*sh_cache_next)++ &
                                      (PVR_VOLCANIC_STAGE_SH_CACHE_WAYS - 1U));
   for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_SH_CACHE_WAYS; w++) {
      if (sh_caches[sh_base_slot + w].valid_gen != cmd_buffer->cache_gen) {
         sh_slot = sh_base_slot + w;
         break;
      }
   }
   struct pvr_volcanic_stage_sh_cache *stage_cache = &sh_caches[sh_slot];
   if (!pvr_volcanic_ensure_cache_words(&cmd_buffer->vk.pool->alloc,
                                        &stage_cache->words,
                                        &stage_cache->words_cap,
                                        total_sh_dw)) {
      stage_cache->valid_gen = 0U;
      stage_cache->tmpl_static_gen = 0ULL;
      goto done;
   }
   memcpy(stage_cache->words, sh_buf, total_sh_dw * sizeof(uint32_t));
   stage_cache->valid_gen = cmd_buffer->cache_gen;
   stage_cache->ubo_sh = ubo_sh;
   stage_cache->total_dw = total_sh_dw;
   stage_cache->hash = sh_hash;
   stage_cache->tmpl_static_gen =
      (tmpl && tmpl->dyn_patches_sorted_valid) ? tmpl->static_gen : 0ULL;
   stage_cache->code_off = PVR_DEV_ADDR(sh_code_offset);
   stage_cache->data_off = PVR_DEV_ADDR(sh_data_offset);
   stage_cache->data_dw = out_prog->data_size_dw;

done:
   if (tmpl) {
      tmpl->push_gen = fragment ? cmd_buffer->draw.fs_push_const_gen
                                : cmd_buffer->draw.vs_push_const_gen;
      pvr_volcanic_tmpl_stamp_dyn_gens(tmpl, &cmd_buffer->draw);
      tmpl->code_offset = sh_code_offset;
      tmpl->data_offset = sh_data_offset;
      tmpl->data_dw = out_prog->data_size_dw;
      tmpl->valid_gen = cmd_buffer->cache_gen;
      *last_tmpl = tmpl;
   }
   *code_off_out = PVR_DEV_ADDR(sh_code_offset);
   *data_off_out = PVR_DEV_ADDR(sh_data_offset);
   *data_dw_out = out_prog->data_size_dw;
   return true;
}

static bool pvr_volcanic_build_stage_sh_pds(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   uint32_t view_index,
   const struct pvr_volcanic_pipeline *pipe,
   const VkViewport *viewport,
   uint32_t front_face_op,
   struct pvr_volcanic_compute_pds_prog *prog_out,
   pvr_dev_addr_t *code_off_out,
   pvr_dev_addr_t *data_off_out,
   uint32_t *data_dw_out)
{
   struct pvr_device *device = cmd_buffer->device;
   const bool fragment = viewport != NULL;
   const uint32_t total_sh_dw =
      fragment ? pipe->graphics.fs_usc_shareds
               : pipe->graphics.vs_usc_shareds;
   if (total_sh_dw > 512U) {
      cmd_buffer->status = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      return false;
   }
   struct pvr_volcanic_cmd_draw_caches *caches =
      pvr_volcanic_cmd_ensure_caches(cmd_buffer);
   if (!caches) {
      cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return false;
   }
   const bool *desc_set_used =
      fragment ? pipe->graphics.fs_desc_set_used
               : pipe->graphics.vs_desc_set_used;
   const uint32_t push_const_start =
      fragment ? pipe->graphics.fs_push_const_start
               : pipe->graphics.vs_push_const_start;
   const uint32_t push_const_count =
      fragment ? pipe->graphics.fs_push_const_count
               : pipe->graphics.vs_push_const_count;
   const uint32_t meta_start = fragment ? pipe->graphics.fs_meta_start : 0U;
   const uint32_t meta_count = fragment ? pipe->graphics.fs_meta_count : 0U;
   const uint32_t scratch_size =
      fragment ? pipe->graphics.fs_scratch_size : pipe->graphics.vs_scratch_size;
   const uint32_t scratch_start =
      fragment ? pipe->graphics.fs_scratch_start : pipe->graphics.vs_scratch_start;
   const uint32_t scratch_count =
      fragment ? pipe->graphics.fs_scratch_count : pipe->graphics.vs_scratch_count;
   const uint32_t spill_size =
      fragment ? pipe->graphics.fs_spill_size : pipe->graphics.vs_spill_size;
   const uint32_t spill_start =
      fragment ? pipe->graphics.fs_spill_start : pipe->graphics.vs_spill_start;
   const uint32_t spill_count =
      fragment ? pipe->graphics.fs_spill_count : pipe->graphics.vs_spill_count;
   const uint32_t sg_shmem_size =
      fragment ? pipe->graphics.fs_sg_shmem_size : pipe->graphics.vs_sg_shmem_size;
   const uint32_t sg_shmem_start =
      fragment ? pipe->graphics.fs_sg_shmem_start : pipe->graphics.vs_sg_shmem_start;
   const uint32_t sg_shmem_count =
      fragment ? pipe->graphics.fs_sg_shmem_count : pipe->graphics.vs_sg_shmem_count;
   const pco_range view = fragment ? pipe->graphics.fs_view_index
                                   : pipe->graphics.vs_view_index;
   const pco_gfx_ubo_sh *ubo_sh = fragment ? &pipe->graphics.fs_ubo_sh
                                           : &pipe->graphics.vs_ubo_sh;
   const bool xfb_active = !fragment && pipe->graphics.has_xfb && cmd_buffer->xfb.active;
   const float *blend_vals =
      (fragment && pipe->graphics.fs_blend_consts_count)
         ? (pipe->graphics.dynamic_blend_constants
               ? cmd_buffer->vk.dynamic_graphics_state.cb.blend_constants
               : pipe->graphics.blend_constants)
         : NULL;
   const uint32_t fs_meta =
      (fragment && meta_count > 0U && meta_start < total_sh_dw)
         ? pvr_volcanic_build_fs_meta(cmd_buffer, pipe)
         : 0U;
   const bool use_template = !view.count && !xfb_active &&
                             (fragment || !pipe->graphics.vs_gs_out_va_count);
   const bool scratch_active =
      scratch_count >= 3U && scratch_size > 0U &&
      scratch_start + 3U <= total_sh_dw;
   const bool spill_active =
      spill_count >= 3U && spill_size > 0U &&
      spill_start + 3U <= total_sh_dw;
   const bool sg_shmem_active =
      sg_shmem_count >= 2U && sg_shmem_size > 0U &&
      sg_shmem_start + 2U <= total_sh_dw;
   const bool has_scratch_key =
      scratch_active || spill_active || sg_shmem_active;
   const uint32_t used_mask = pvr_volcanic_desc_set_used_mask(desc_set_used);

   const uint32_t *const_pool = fragment ? pipe->graphics.fs_const_pool
                                         : pipe->graphics.vs_const_pool;
   const uint32_t const_pool_count =
      fragment ? pipe->graphics.fs_const_pool_count
               : pipe->graphics.vs_const_pool_count;
   const uint32_t const_pool_sh_start =
      fragment ? pipe->graphics.fs_const_pool_sh_start
               : pipe->graphics.vs_const_pool_sh_start;

   /* A stage with only push constants (and optional trailing const_pool)
    * needs neither a descriptor template nor a slow-path build on every
    * new push generation. Reserved unused spill registers and padding must
    * still be loaded as zeros. With no UBO spans this is exactly one
    * DOUTD. Check the 1-entry MRU first, then probe sh_caches directly on
    * cycling push constants or pipeline switches.
    */
   const uint32_t stage_push_gen =
      fragment ? cmd_buffer->draw.fs_push_const_gen
               : cmd_buffer->draw.vs_push_const_gen;
   const bool const_pool_ok =
      !const_pool_count ||
      (const_pool_count <= PCO_VOLCANIC_MAX_CONST_POOL &&
       const_pool_sh_start >= push_const_count &&
       const_pool_sh_start <= total_sh_dw &&
       const_pool_count <= total_sh_dw - const_pool_sh_start);
   const bool stage_push_only =
      use_template && !scratch_size && !spill_size && !sg_shmem_size &&
      !ubo_sh->count && !push_const_start && push_const_count &&
      push_const_count <= PVR_MAX_PUSH_CONSTANTS_SIZE / sizeof(uint32_t) &&
      push_const_count <= total_sh_dw &&
      total_sh_dw <= ARRAY_SIZE(caches->vs_push.words) &&
      const_pool_ok &&
      used_mask == 0U &&
      (fragment
          ? (!pipe->graphics.fs_fragcoord_vp_count &&
             !pipe->graphics.fs_blend_consts_count &&
             !pipe->graphics.fs_point_sampler.count &&
             !pipe->graphics.fs_ia_sampler.count &&
             !meta_count &&
             !pipe->graphics.fs_front_face_op_count)
          : (!pipe->graphics.vs_point_sampler.count && !meta_count));
   if (stage_push_only) {
      struct pvr_volcanic_vs_push_upload *push =
         fragment ? &caches->fs_push : &caches->vs_push;
      const size_t bytes = PVR_DW_TO_BYTES(push_const_count);
      const size_t total = PVR_DW_TO_BYTES(total_sh_dw);
      const bool mru_meta_match =
         push->valid_gen == cmd_buffer->cache_gen &&
         push->push_dw == push_const_count &&
         push->total_dw == total_sh_dw &&
         push->const_pool_count == const_pool_count &&
         push->const_pool_sh_start == const_pool_sh_start &&
         (!const_pool_count || push->pipe == pipe);
      if (!mru_meta_match ||
          (push->push_gen != stage_push_gen &&
           memcmp(push->words, cmd_buffer->draw.push_constants, bytes) != 0)) {
         struct pvr_volcanic_compute_pds_prog local_prog;
         struct pvr_volcanic_compute_pds_prog *out_prog =
            prog_out ? prog_out : &local_prog;
         push->valid_gen = 0U;
         memcpy(push->words, cmd_buffer->draw.push_constants, bytes);
         if (!mru_meta_match) {
            if (total > bytes)
               memset(push->words + push_const_count, 0, total - bytes);
            if (const_pool_count > 0U)
               memcpy(push->words + const_pool_sh_start, const_pool,
                      PVR_DW_TO_BYTES(const_pool_count));
         }

         struct pvr_volcanic_stage_sh_cache *sh_caches =
            fragment ? caches->fs_sh_cache : caches->vs_sh_cache;
         uint32_t *sh_cache_next =
            fragment ? &caches->fs_sh_cache_next : &caches->vs_sh_cache_next;
         const bool use_sh_cache =
            likely(!PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM));
         uint64_t sh_hash = 0ULL;
         uint32_t sh_bucket = 0U;
         if (use_sh_cache) {
            sh_hash = (uint64_t)total_sh_dw * UINT64_C(0x9e3779b97f4a7c15);
            sh_hash = (sh_hash ^ (uint64_t)push_const_count) *
                      UINT64_C(0xbf58476d1ce4e5b9);
            sh_hash = (sh_hash ^
                       (const_pool_count ? (uint64_t)(uintptr_t)pipe : 0ULL)) *
                      UINT64_C(0xbf58476d1ce4e5b9);
            for (uint32_t i = 0U; i < push_const_count; i++)
               sh_hash = (sh_hash ^ (uint64_t)push->words[i]) *
                         UINT64_C(0xbf58476d1ce4e5b9);
            sh_bucket = ((uint32_t)(sh_hash ^ (sh_hash >> 32))) &
                        (PVR_VOLCANIC_STAGE_SH_CACHE_BUCKETS - 1U);
            for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_SH_CACHE_WAYS; w++) {
               struct pvr_volcanic_stage_sh_cache *sc =
                  &sh_caches[sh_bucket * PVR_VOLCANIC_STAGE_SH_CACHE_WAYS + w];
               if (sc->valid_gen == cmd_buffer->cache_gen &&
                   sc->ubo_sh == ubo_sh &&
                   sc->total_dw == total_sh_dw &&
                   sc->hash == sh_hash &&
                   sc->words &&
                   memcmp(sc->words, push->words, total) == 0) {
                  push->code_offset = sc->code_off.addr;
                  push->data_offset = sc->data_off.addr;
                  push->push_dw = push_const_count;
                  push->total_dw = total_sh_dw;
                  push->pipe = pipe;
                  push->const_pool_sh_start = const_pool_sh_start;
                  push->const_pool_count = const_pool_count;
                  push->push_gen = stage_push_gen;
                  push->valid_gen = cmd_buffer->cache_gen;
                  goto push_only_hit;
               }
            }
         }

         pvr_dev_addr_t addr;
         if (!pvr_volcanic_cmd_upload(cmd_buffer, total, 16U, push->words, &addr) ||
             !pvr_volcanic_upload_sh_dma_pds(cmd_buffer, addr, total_sh_dw,
                                             push->words, ubo_sh, out_prog,
                                             &push->code_offset, &push->data_offset))
            return false;
         if (use_sh_cache) {
            const uint32_t sh_base_slot =
               sh_bucket * PVR_VOLCANIC_STAGE_SH_CACHE_WAYS;
            uint32_t sh_slot = sh_base_slot + ((*sh_cache_next)++ &
                                               (PVR_VOLCANIC_STAGE_SH_CACHE_WAYS - 1U));
            for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_SH_CACHE_WAYS; w++) {
               if (sh_caches[sh_base_slot + w].valid_gen != cmd_buffer->cache_gen) {
                  sh_slot = sh_base_slot + w;
                  break;
               }
            }
            struct pvr_volcanic_stage_sh_cache *sc = &sh_caches[sh_slot];
            if (pvr_volcanic_ensure_cache_words(&cmd_buffer->vk.pool->alloc,
                                                &sc->words,
                                                &sc->words_cap,
                                                total_sh_dw)) {
               memcpy(sc->words, push->words, total);
               sc->valid_gen = cmd_buffer->cache_gen;
               sc->ubo_sh = ubo_sh;
               sc->total_dw = total_sh_dw;
               sc->hash = sh_hash;
               sc->tmpl_static_gen = 0ULL;
               sc->code_off = PVR_DEV_ADDR(push->code_offset);
               sc->data_off = PVR_DEV_ADDR(push->data_offset);
               sc->data_dw = out_prog->data_size_dw;
            } else {
               sc->valid_gen = 0U;
               sc->tmpl_static_gen = 0ULL;
            }
         }
         push->push_dw = push_const_count;
         push->total_dw = total_sh_dw;
         push->pipe = pipe;
         push->const_pool_sh_start = const_pool_sh_start;
         push->const_pool_count = const_pool_count;
         push->push_gen = stage_push_gen;
         push->valid_gen = cmd_buffer->cache_gen;
      } else {
         push->push_gen = stage_push_gen;
      }
push_only_hit:
      if (prog_out) {
         prog_out->code_size_dw = 1U;
         prog_out->data_size_dw = 4U;
      }
      *code_off_out = PVR_DEV_ADDR(push->code_offset);
      *data_off_out = PVR_DEV_ADDR(push->data_offset);
      *data_dw_out = 4U;
      return true;
   }

   struct pvr_volcanic_stage_desc_template **last_tmpl =
      fragment ? &caches->last_fs_desc_tmpl : &caches->last_vs_desc_tmpl;
   struct pvr_volcanic_stage_desc_template *tmpl = NULL;
   uint32_t tmpl_bucket = 0U;
   if (use_template) {
      struct pvr_volcanic_stage_scratch_key scratch_key = { 0 };
      const bool scratch_ready =
         likely(!has_scratch_key) ||
         pvr_volcanic_stage_scratch_key_get(
            cmd_buffer, fragment, scratch_active, scratch_size,
            spill_active, spill_size, sg_shmem_active, sg_shmem_size,
            &scratch_key);
      if (scratch_ready) {
         struct pvr_volcanic_stage_desc_template *mru = *last_tmpl;
         if (mru && pvr_volcanic_stage_tmpl_matches(cmd_buffer, pipe, fragment,
                                                    viewport, front_face_op,
                                                    meta_count, fs_meta, blend_vals,
                                                    total_sh_dw, used_mask,
                                                    &scratch_key, mru)) {
            tmpl = mru;
         } else {
            struct pvr_volcanic_stage_desc_template *tmpls =
               fragment ? caches->fs_desc_tmpl : caches->vs_desc_tmpl;
            tmpl_bucket = pvr_volcanic_stage_tmpl_bucket(cmd_buffer, pipe, fragment,
                                                         viewport, front_face_op,
                                                         meta_count, fs_meta, blend_vals,
                                                         total_sh_dw, used_mask,
                                                         &scratch_key);
            for (uint32_t w = 0U; w < PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS; w++) {
               struct pvr_volcanic_stage_desc_template *cand =
                  &tmpls[tmpl_bucket * PVR_VOLCANIC_STAGE_TMPL_CACHE_WAYS + w];
               if (cand != mru &&
                   pvr_volcanic_stage_tmpl_matches(cmd_buffer, pipe, fragment,
                                                   viewport, front_face_op,
                                                   meta_count, fs_meta, blend_vals,
                                                   total_sh_dw, used_mask,
                                                   &scratch_key, cand)) {
                  tmpl = cand;
                  *last_tmpl = cand;
                  break;
               }
            }
         }
      }
   }

   bool pc_only_probed = false;
   uint64_t pc_only_hash = 0ULL;
   uint32_t pc_only_bucket = 0U;
   if (tmpl) {
      if ((!push_const_count || tmpl->push_gen == stage_push_gen) &&
          pvr_volcanic_tmpl_dyn_gens_match(tmpl, &cmd_buffer->draw)) {
         if (prog_out) {
            prog_out->data_size_dw = tmpl->data_dw;
            prog_out->code_size_dw = tmpl->data_dw / 4U;
         }
         *code_off_out = PVR_DEV_ADDR(tmpl->code_offset);
         *data_off_out = PVR_DEV_ADDR(tmpl->data_offset);
         *data_dw_out = tmpl->data_dw;
         return true;
      }
      if ((push_const_count > 0U || tmpl->dyn_patch_count > 0U) &&
          total_sh_dw <= PVR_VOLCANIC_MAX_STAGE_SHAREDS &&
          likely(!PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM))) {
         struct pvr_volcanic_stage_sh_cache *sh_caches =
            fragment ? caches->fs_sh_cache : caches->vs_sh_cache;
         if (pvr_volcanic_sh_cache_lookup_pc_only(cmd_buffer, sh_caches, ubo_sh,
                                                  total_sh_dw, push_const_start,
                                                  push_const_count,
                                                  stage_push_gen, tmpl,
                                                  prog_out, code_off_out,
                                                  data_off_out, data_dw_out,
                                                  &pc_only_probed,
                                                  &pc_only_hash,
                                                  &pc_only_bucket))
            return true;
      }
   }

   return pvr_volcanic_build_stage_sh_pds_slow(cmd_buffer, caches, view_index,
                                               pipe, viewport, front_face_op,
                                               use_template, tmpl_bucket,
                                               used_mask, tmpl,
                                               pc_only_probed, pc_only_hash,
                                               pc_only_bucket, fs_meta,
                                               blend_vals, prog_out,
                                               code_off_out, data_off_out,
                                               data_dw_out);
}

static bool
pvr_volcanic_upload_pixel_shader_entry(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                                       const uint64_t entry[static 2],
                                       pvr_dev_addr_t *addr_out)
{
   struct pvr_suballocator *allocator = &cmd_buffer->device->suballoc_pds_indirect;
   if (!allocator->heap) {
      cmd_buffer->status = VK_ERROR_FEATURE_NOT_PRESENT;
      return false;
   }
   void *map = pvr_volcanic_alloc_upload_aligned(cmd_buffer,
                                                 &cmd_buffer->pds_indirect_upload,
                                                 allocator,
                                                 16U,
                                                 16U,
                                                 addr_out);
   if (!map)
      return false;
   memcpy(map, entry, 16U);
   return true;
}

static bool
pvr_volcanic_rasterizer_discard(const struct pvr_volcanic_cmd_buffer *cmd)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   if (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_RASTERIZER_DISCARD_ENABLE))
      return dyn->rs.rasterizer_discard_enable;
   return pipe && pipe->graphics.rasterizer_discard;
}

struct pvr_volcanic_hw_indirect_info {
   pvr_dev_addr_t draw_data_addr;
   pvr_dev_addr_t count_addr;
   uint32_t draw_count;
   uint32_t stride_bytes;
   bool has_count_buffer;
   bool driver_internal;
};

struct pvr_volcanic_draw_bisect_flags {
   bool ppp_only;
   bool scissor_ppp;
   bool shader_no_draw;
   bool draw_zero_verts;
   bool vs_vdm_sync;
   bool vs_const4_no_doutw;
   bool vs_full_no_doutw;
   bool pstbl_bgnd_blob;
   bool fs_no_scissor;
   bool fs_ppp_23dw;
   bool tagwrite_disable;
   bool single_tile_tri;
   bool single_tile_2_5;
   bool two_tile_tri;
   bool three_tile_tri;
   bool full_cover_tri;
   bool pstbl_entry1_0;
   bool true_no_scissor;
   bool no_so_cam;
   bool ppp_upass_ff;
   bool ppp_prim_id;
   bool ppp_mode_words;
   bool so0_zero;
};

static __attribute__((noinline)) void
pvr_volcanic_parse_draw_bisect_flags(const char *g4a2_bisect,
                                     struct pvr_volcanic_draw_bisect_flags *f)
{
   f->ppp_only = strcmp(g4a2_bisect, "ppp_only") == 0;
   f->scissor_ppp = strcmp(g4a2_bisect, "scissor_ppp") == 0;
   f->shader_no_draw = strcmp(g4a2_bisect, "shader_no_draw") == 0;
   f->draw_zero_verts = strcmp(g4a2_bisect, "draw_zero_verts") == 0;
   f->vs_vdm_sync = strcmp(g4a2_bisect, "vs_vdm_sync") == 0;
   f->vs_const4_no_doutw = strcmp(g4a2_bisect, "vs_const4_no_doutw") == 0;
   f->vs_full_no_doutw = strcmp(g4a2_bisect, "vs_full_no_doutw") == 0;
   f->pstbl_bgnd_blob = strcmp(g4a2_bisect, "pstbl_bgnd_blob") == 0;
   f->fs_no_scissor = strcmp(g4a2_bisect, "fs_no_scissor") == 0;
   f->fs_ppp_23dw = strcmp(g4a2_bisect, "fs_ppp_23dw") == 0;
   f->tagwrite_disable = strcmp(g4a2_bisect, "tagwrite_disable") == 0;
   f->single_tile_tri = strcmp(g4a2_bisect, "single_tile_tri") == 0;
   f->single_tile_2_5 = strcmp(g4a2_bisect, "single_tile_2_5") == 0;
   f->two_tile_tri = strcmp(g4a2_bisect, "two_tile_tri") == 0;
   f->three_tile_tri = strcmp(g4a2_bisect, "three_tile_tri") == 0;
   f->full_cover_tri = strcmp(g4a2_bisect, "full_cover_tri") == 0;
   f->pstbl_entry1_0 = strcmp(g4a2_bisect, "pstbl_entry1_0") == 0;
   f->true_no_scissor =
      strcmp(g4a2_bisect, "true_no_scissor_dbias") == 0 ||
      strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0;
   f->no_so_cam =
      strcmp(g4a2_bisect, "no_so_cam") == 0 ||
      strcmp(g4a2_bisect, "true_no_scissor_no_so_cam") == 0;
   f->ppp_upass_ff = strcmp(g4a2_bisect, "ppp_upass_ff") == 0;
   f->ppp_prim_id = strcmp(g4a2_bisect, "ppp_prim_id") == 0;
   f->ppp_mode_words = strcmp(g4a2_bisect, "ppp_mode_words") == 0;
   f->so0_zero =
      strcmp(g4a2_bisect, "so0_zero") == 0 ||
      strcmp(g4a2_bisect, "so0_zero_tif1") == 0;
}

/* Map binding slot -> first matching pipe->graphics.vertex_bindings[] entry
 * in O(bindings) and return the bitmask of instance-rate bindings. */
static inline uint32_t
pvr_volcanic_build_vertex_binding_map(
   const struct pvr_volcanic_pipeline *pipe,
   int8_t binding_map[PVR_VOLCANIC_MAX_VERTEX_BINDINGS])
{
   memset(binding_map, -1, PVR_VOLCANIC_MAX_VERTEX_BINDINGS);
   const uint32_t n_bindings = MIN2(pipe->graphics.vertex_binding_count,
                                    PVR_VOLCANIC_MAX_VERTEX_BINDINGS);
   uint32_t inst_mask = 0U;
   for (uint32_t p = 0U; p < n_bindings; p++) {
      const uint32_t pb = pipe->graphics.vertex_bindings[p].binding;
      if (pb < PVR_VOLCANIC_MAX_VERTEX_BINDINGS && binding_map[pb] < 0) {
         binding_map[pb] = (int8_t)p;
         if (pipe->graphics.vertex_bindings[p].input_rate ==
             VK_VERTEX_INPUT_RATE_INSTANCE)
            inst_mask |= 1U << pb;
      }
   }
   return inst_mask;
}

static void pvr_volcanic_emit_dce_draw_common(
   struct pvr_volcanic_cmd_buffer *cmd_buffer,
   struct pvr_volcanic_sub_cmd *sub_cmd,
   bool indexed,
   const void *draw_data,
   size_t draw_data_size,
   uint32_t instance,
   uint32_t draw_id,
   const struct pvr_volcanic_hw_indirect_info *hw_indirect)
{
   const struct pvr_volcanic_pipeline *pipe = cmd_buffer->draw.gfx_pipeline;
   struct pvr_device *device = cmd_buffer->device;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      return;

   const uint32_t fb_w = MAX2(sub_cmd->fb_width, 1U);
   const uint32_t fb_h = MAX2(sub_cmd->fb_height, 1U);
   const struct vk_dynamic_graphics_state *dyn = &cmd_buffer->vk.dynamic_graphics_state;
   uint32_t vp_count = 1U;
   VkViewport vps[PVR_VOLCANIC_MAX_VIEWPORTS];
   if (pipe && pipe->graphics.has_static_viewport) {
      vp_count = CLAMP(pipe->graphics.static_viewport_count, 1U, PVR_VOLCANIC_MAX_VIEWPORTS);
      if (vp_count == 1U)
         vps[0] = pipe->graphics.static_viewports[0];
      else
         memcpy(vps, pipe->graphics.static_viewports, vp_count * sizeof(VkViewport));
   } else if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_VIEWPORTS) ||
              BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT)) {
      /* CmdSetViewport updates the array, not its pipeline-owned count. */
      vp_count = pipe && pipe->graphics.static_viewport_count
                    ? pipe->graphics.static_viewport_count : dyn->vp.viewport_count;
      vp_count = CLAMP(vp_count, 1U, PVR_VOLCANIC_MAX_VIEWPORTS);
      if (vp_count == 1U)
         vps[0] = dyn->vp.viewports[0];
      else
         memcpy(vps, dyn->vp.viewports, vp_count * sizeof(VkViewport));
   } else {
      vps[0] = (VkViewport){ 0, 0, fb_w, fb_h, 0, 1 };
   }

   uint32_t sc_count = 1U;
   VkRect2D scs[PVR_VOLCANIC_MAX_VIEWPORTS];
   if (pipe && pipe->graphics.has_static_scissor) {
      sc_count = CLAMP(pipe->graphics.static_scissor_count, 1U, PVR_VOLCANIC_MAX_VIEWPORTS);
      if (sc_count == 1U)
         scs[0] = pipe->graphics.static_scissors[0];
      else
         memcpy(scs, pipe->graphics.static_scissors, sc_count * sizeof(VkRect2D));
   } else if (BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_SCISSORS) ||
              BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_VP_SCISSOR_COUNT)) {
      sc_count = pipe && pipe->graphics.static_scissor_count
                    ? pipe->graphics.static_scissor_count : dyn->vp.scissor_count;
      sc_count = CLAMP(sc_count, 1U, PVR_VOLCANIC_MAX_VIEWPORTS);
      if (sc_count == 1U)
         scs[0] = dyn->vp.scissors[0];
      else
         memcpy(scs, dyn->vp.scissors, sc_count * sizeof(VkRect2D));
   } else {
      scs[0] = (VkRect2D){ { 0, 0 }, { fb_w, fb_h } };
   }
   if (pipe && pipe->graphics.gs_viewport_dw_plus_one) {
      const uint32_t index = cmd_buffer->draw.gs_viewport;
      vps[0] = vps[index < vp_count ? index : 0];
      scs[0] = scs[index < sc_count ? index : 0];
      vp_count = sc_count = 1;
   }
   VkViewport vp = vps[0];
   VkRect2D sc = scs[0];

   /* Optional env-gated bisect hooks (strictly NO-OP when unset). */
   const char *g4a2_bisect = pvr_volcanic_g4a2_bisect(device);
   struct pvr_volcanic_draw_bisect_flags bf = { 0 };
   if (unlikely(g4a2_bisect != NULL))
      pvr_volcanic_parse_draw_bisect_flags(g4a2_bisect, &bf);
   const bool bisect_ppp_only = bf.ppp_only;
   const bool bisect_scissor_ppp = bf.scissor_ppp;
   const bool bisect_shader_no_draw = bf.shader_no_draw;
   const bool bisect_draw_zero_verts = bf.draw_zero_verts;
   const bool bisect_vs_vdm_sync = bf.vs_vdm_sync;
   const bool bisect_vs_const4_no_doutw = bf.vs_const4_no_doutw;
   const bool bisect_vs_full_no_doutw = bf.vs_full_no_doutw;
   const bool bisect_pstbl_bgnd_blob = bf.pstbl_bgnd_blob;
   const bool bisect_fs_no_scissor = bf.fs_no_scissor;
   const bool bisect_fs_ppp_23dw = bf.fs_ppp_23dw;
   const bool bisect_tagwrite_disable = bf.tagwrite_disable;
   const bool bisect_single_tile_tri = bf.single_tile_tri;
   const bool bisect_single_tile_2_5 = bf.single_tile_2_5;
   const bool bisect_two_tile_tri = bf.two_tile_tri;
   const bool bisect_three_tile_tri = bf.three_tile_tri;
   const bool bisect_full_cover_tri = bf.full_cover_tri;
   const bool bisect_pstbl_entry1_0 = bf.pstbl_entry1_0;
   const bool bisect_true_no_scissor = bf.true_no_scissor;
   const bool bisect_no_so_cam = bf.no_so_cam;
   const bool bisect_ppp_upass_ff = bf.ppp_upass_ff;
   const bool bisect_ppp_prim_id = bf.ppp_prim_id;
   const bool bisect_ppp_mode_words = bf.ppp_mode_words;
   const bool bisect_so0_zero = bf.so0_zero;

   /* Strictly opt-in viewport overrides (NO-OP when unset). */
   if (bisect_single_tile_tri) {
      vp.x = 96.0f;
      vp.y = 96.0f;
      vp.width = 32.0f;
      vp.height = 32.0f;
      vp.minDepth = 0.0f;
      vp.maxDepth = 1.0f;
   } else if (bisect_single_tile_2_5) {
      vp = (VkViewport){ .x = 64.0f,
                         .y = 160.0f,
                         .width = 32.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_two_tile_tri) {
      vp = (VkViewport){ .x = 96.0f,
                         .y = 96.0f,
                         .width = 64.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_three_tile_tri) {
      /* Tiles (3,3), (4,3), (5,3): 2 on SPU0 + 1 on SPU1. */
      vp = (VkViewport){ .x = 96.0f,
                         .y = 96.0f,
                         .width = 96.0f,
                         .height = 32.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   } else if (bisect_full_cover_tri) {
      /* NDC (0,-0.5), (-0.5,0.5), (0.5,0.5) through x=-2W..+3W and
       * y=-2H..+3H. Apex (0.5W, -0.75H), base (-0.75W..1.75W, 1.75H)
       * covers every 32x32 tile of [0..W, 0..H] (6/6 of 96x64).
       */
      vp = (VkViewport){ .x = -(float)fb_w * 2.0f,
                         .y = -(float)fb_h * 2.0f,
                         .width = (float)fb_w * 5.0f,
                         .height = (float)fb_h * 5.0f,
                         .minDepth = 0.0f,
                         .maxDepth = 1.0f };
   }

   const bool has_ds_attachment =
      (cmd_buffer->draw.framebuffer &&
       cmd_buffer->draw.framebuffer->has_depth_stencil) ||
      (cmd_buffer->render_sub_cmd &&
       (cmd_buffer->render_sub_cmd->has_depth_buffer ||
        cmd_buffer->render_sub_cmd->has_stencil_buffer));
   const bool rasterizer_discard = pvr_volcanic_rasterizer_discard(cmd_buffer);
   const bool depth_clamp_enable =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE))
         ? dyn->rs.depth_clamp_enable
         : (pipe ? pipe->graphics.depth_clamp_enable : false);
   const enum vk_mesa_depth_clip_enable depth_clip_mode =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE))
         ? dyn->rs.depth_clip_enable
         : (pipe ? pipe->graphics.depth_clip_enable : VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP);
   const bool depth_clip_enable =
      depth_clip_mode == VK_MESA_DEPTH_CLIP_ENABLE_TRUE ||
      (depth_clip_mode == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP && !depth_clamp_enable);
   const bool enable_ds = has_ds_attachment && !rasterizer_discard;

   if (depth_clamp_enable && !depth_clip_enable && enable_ds &&
       pipe && pipe->graphics.clamp_state) {
      struct pvr_volcanic_pipeline *clamp_pipe =
         pvr_volcanic_get_clamp_pipeline(device, pipe);
      if (clamp_pipe)
         pipe = clamp_pipe;
   }

   /* 1. Upload 16-byte indirect Pixel Shader Descriptor Table entry into
    *    DRM_PVR_HEAP_PDS_INDIRECT (0xED_0000_0000) with real FS PDS blob offset.
    *    ENTRY1.pds_data_size/pds_temp_size and PPP.pds_data_addr belong to the
    *    optional texture/uniform PDS (pds_tex_unicode_base) and remain 0 when
    *    no texture/uniform PDS is bound.
    */
   const bool has_fs_pds =
      pipe && pipe->graphics.fs_pds_primary.pvr_bo != NULL;
   pvr_dev_addr_t fs_pds_blob_off =
      has_fs_pds ? PVR_DEV_ADDR(pipe->graphics.fs_pds_primary.data_offset)
                 : PVR_DEV_ADDR(device->volcanic.fs_nop_pds.data_offset);
   uint32_t bisect_bgnd_blob[9] = { 0 };
   bool have_bisect_bgnd = false;
   if (bisect_pstbl_bgnd_blob && sub_cmd->color_formats[0] != VK_FORMAT_UNDEFINED) {
      uint32_t bgnd_usc_words[32];
      const uint32_t bgnd_usc_dwords = pvr_volcanic_build_bgnd_clear_usc(
         sub_cmd->color_formats[0], sub_cmd->clear_values[0].color, bgnd_usc_words);
      const uint32_t cache_line_size =
         pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
      struct pvr_suballoc_bo *bgnd_usc_bo = NULL;
      VkResult res = pvr_gpu_upload_usc(device,
                                        bgnd_usc_words,
                                        bgnd_usc_dwords * sizeof(uint32_t),
                                        cache_line_size,
                                        &bgnd_usc_bo);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&bgnd_usc_bo->link, &cmd_buffer->suballoc_bo_list);
      const pvr_dev_addr_t bgnd_exec_off = PVR_DEV_ADDR(
         bgnd_usc_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
      struct pvr_volcanic_compute_pds_prog bgnd_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                     bgnd_exec_off,
                                     2U,
                                     false,
                                     &bgnd_pds);
      assert(bgnd_pds.data_size_dw == 3U && bgnd_pds.code_size_dw == 1U &&
             bgnd_pds.code[0] == 0xf4001002U);
      bisect_bgnd_blob[0] = bgnd_pds.data[0];
      bisect_bgnd_blob[1] = bgnd_pds.data[1];
      bisect_bgnd_blob[2] = 0U;
      bisect_bgnd_blob[8] = 0xf4001002U;
      struct pvr_pds_upload bgnd_upload = { 0 };
      res = pvr_gpu_upload_pds(device,
                               bisect_bgnd_blob,
                               ARRAY_SIZE(bisect_bgnd_blob),
                               16U,
                               NULL,
                               0U,
                               0U,
                               16U,
                               &bgnd_upload);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&bgnd_upload.pvr_bo->link,
                   &cmd_buffer->suballoc_bo_list);
      fs_pds_blob_off = PVR_DEV_ADDR(bgnd_upload.data_offset);
      have_bisect_bgnd = true;
   }
   pvr_dev_addr_t fs_tex_pds_code_off = PVR_DEV_ADDR(0U);
   pvr_dev_addr_t fs_tex_pds_data_off = PVR_DEV_ADDR(0U);
   uint32_t fs_tex_pds_data_dw = 0U;
   uint32_t fs_usc_bytes = 0U;

   const VkPrimitiveTopology topology =
      (pipe && pipe->graphics.has_gs)
         ? pipe->graphics.gs_output_topology
         : (pipe && pipe->graphics.is_tess)
            ? pipe->graphics.topology
            : ((pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
                BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY))
                  ? dyn->ia.primitive_topology
                  : (pipe ? pipe->graphics.topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST));
   const VkPolygonMode polygon_mode =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_POLYGON_MODE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_POLYGON_MODE))
         ? dyn->rs.polygon_mode
         : (pipe ? pipe->graphics.polygon_mode : VK_POLYGON_MODE_FILL);
   const VkCullModeFlags cull_mode =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_CULL_MODE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_CULL_MODE))
         ? dyn->rs.cull_mode
         : (pipe ? pipe->graphics.cull_mode : VK_CULL_MODE_NONE);
   const VkFrontFace front_face =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_FRONT_FACE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_FRONT_FACE))
         ? dyn->rs.front_face
         : (pipe ? pipe->graphics.front_face : VK_FRONT_FACE_COUNTER_CLOCKWISE);
   const uint32_t front_face_op =
      pvr_volcanic_is_polygon_topology(topology) ? PCO_FRONT_FACE_OP_NOP
                                                 : PCO_FRONT_FACE_OP_TRUE;

   /* FS shared-register descriptor upload (DOUTD -> SH) via shared helper. */
   if (pipe && pipe->graphics.fs_usc_shareds > 0U) {
      const bool dump_cs = unlikely(PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM));
      struct pvr_volcanic_compute_pds_prog tex_pds;
      pvr_dev_addr_t code_off;
      pvr_dev_addr_t data_off;
      uint32_t data_dw;
      VkViewport fs_vp = vp;
      if (!depth_clamp_enable) {
         fs_vp.minDepth = 0.0f;
         fs_vp.maxDepth = 1.0f;
      }
      if (!pvr_volcanic_build_stage_sh_pds(cmd_buffer,
                                           sub_cmd->view_index,
                                           pipe,
                                           &fs_vp,
                                           front_face_op,
                                           dump_cs ? &tex_pds : NULL,
                                           &code_off,
                                           &data_off,
                                           &data_dw))
         return;
      fs_tex_pds_code_off = code_off;
      fs_tex_pds_data_off = data_off;
      fs_tex_pds_data_dw = data_dw;
      fs_usc_bytes = ALIGN_POT(MIN2(pipe->graphics.fs_usc_shareds, 512U) * 4U, 16U);
      if (dump_cs) {
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_pds: (data %udw code %udw) data:",
                 tex_pds.data_size_dw,
                 tex_pds.code_size_dw);
         for (uint32_t dw = 0U; dw < tex_pds.data_size_dw; dw++)
            fprintf(stderr, " %08x", tex_pds.data[dw]);
         fprintf(stderr, " code:");
         for (uint32_t dw = 0U; dw < tex_pds.code_size_dw; dw++)
            fprintf(stderr, " %08x", tex_pds.code[dw]);
         fprintf(stderr, "\n");
      }
   }
   const uint32_t fs_usc_coeffs =
      pipe ? pipe->graphics.fs_usc_coeffs : 0U;
   /* DRAW0 generates a per-primitive word that PPP must consume. This is
    * distinct from enabling a shader-stage PrimitiveId input.
    */
   const bool generate_prim_id = pipe && pipe->graphics.generate_prim_id;
   const uint32_t flat_vertex =
      pvr_volcanic_flat_vertex(topology, pipe && pipe->graphics.provoking_last);
   const struct pvr_pds_upload *coeff = pipe ? &pipe->graphics.fs_coeff_pds : NULL;
   if (pipe && topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN &&
       pipe->graphics.fs_coeff_pds_fan.pvr_bo)
      coeff = &pipe->graphics.fs_coeff_pds_fan;
   const pvr_dev_addr_t fs_coeff_off =
      (has_fs_pds && coeff->pvr_bo)
         ? PVR_DEV_ADDR(coeff->data_offset)
         : PVR_DEV_ADDR(0U);
   if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
      if (fs_tex_pds_data_off.addr == 0U)
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_desc: none (fs_tex_pds=0)\n");
      if (coeff && coeff->pvr_bo) {
         const uint32_t *data = pvr_bo_suballoc_get_map_addr(coeff->pvr_bo);
         const uint32_t *code = data + (coeff->code_offset - coeff->data_offset) / 4;
         fprintf(stderr, "[pvr-volcanic] fs_coeff_pds: (data %udw code %udw) data:",
                 coeff->data_size, coeff->code_size);
         for (unsigned i = 0; i < coeff->data_size; i++)
            fprintf(stderr, " %08x", data[i]);
         fprintf(stderr, " code:");
         for (unsigned i = 0; i < coeff->code_size; i++)
            fprintf(stderr, " %08x", code[i]);
         fprintf(stderr, "\n");
      }
      if (fs_tex_pds_data_off.addr != 0U)
         fprintf(stderr,
                 "[pvr-volcanic] fs_tex_pds: data_off=0x%" PRIx64
                 " code_off=0x%" PRIx64 " data_size_dw=%u\n",
                 fs_tex_pds_data_off.addr,
                 fs_tex_pds_code_off.addr,
                 fs_tex_pds_data_dw);
   }

   const bool primitive_restart =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE))
         ? dyn->ia.primitive_restart_enable
         : (pipe ? pipe->graphics.primitive_restart : false);
   const uint32_t eff_gs_vp =
      (pipe && pipe->graphics.gs_viewport_dw_plus_one) ? cmd_buffer->draw.gs_viewport : 0U;
   const uint32_t vs_vtxouts =
      (bisect_vs_vdm_sync || bisect_vs_const4_no_doutw)
         ? 4U
         : ((pipe && pipe->graphics.vs_usc_vtxouts >= 4U)
               ? pipe->graphics.vs_usc_vtxouts
               : 4U);
   const bool ppp_base_hit =
      likely(!g4a2_bisect) &&
      sub_cmd->draw_count > 0U &&
      sub_cmd->last_ppp_valid &&
      sub_cmd->last_dce_sc_valid &&
      sub_cmd->last_ppp_cache_valid &&
      pipe != NULL &&
      sub_cmd->last_ppp_pipe == pipe &&
      !vk_dynamic_graphics_state_any_dirty(dyn) &&
      sub_cmd->last_ppp_fb_w == fb_w &&
      sub_cmd->last_ppp_fb_h == fb_h &&
      sub_cmd->last_ppp_gs_viewport == eff_gs_vp &&
      sub_cmd->last_ppp_has_ds == has_ds_attachment &&
      sub_cmd->last_ppp_occ_pool == cmd_buffer->draw.occlusion_pool &&
      sub_cmd->last_ppp_occ_query == cmd_buffer->draw.occlusion_query &&
      sub_cmd->last_ppp_has_fs_pds == has_fs_pds &&
      sub_cmd->last_ppp_fs_pds_blob_off == fs_pds_blob_off.addr &&
      sub_cmd->last_ppp_fs_tex_pds_code == fs_tex_pds_code_off.addr &&
      sub_cmd->last_ppp_fs_tex_pds_dw == fs_tex_pds_data_dw &&
      sub_cmd->last_ppp_fs_coeff_off == fs_coeff_off.addr &&
      sub_cmd->last_ppp_fs_usc_bytes == fs_usc_bytes &&
      ((sub_cmd->last_ppp_fs_tex_pds_data != 0ULL) == (fs_tex_pds_data_off.addr != 0ULL));

   bool emit_ppp = false;
   bool ppp_fast_delta = false;
   uint32_t fast_delta_word = 0U;
   uint32_t emit_ppp_count = 0U;
   pvr_dev_addr_t ppp_addr = PVR_DEV_ADDR_INVALID;
   bool emit_scissor = false;
   uint32_t effective_vp_count = vp_count;
   uint64_t sc_rects[PVR_VOLCANIC_MAX_VIEWPORTS];
   uint64_t vp_rects[PVR_VOLCANIC_MAX_VIEWPORTS];
   size_t rect_bytes = 0U;
   uint32_t cur_sample_mask = 0U;
   bool depth_bias_enable = false;
   float db_const = 0.0f, db_slope = 0.0f, db_clamp = 0.0f;

   if (ppp_base_hit) {
      if (sub_cmd->last_ppp_fs_tex_pds_data != fs_tex_pds_data_off.addr) {
         /* Only the PDS data address changed; emit the 3-dword delta directly
          * without re-packing PPP state or running a full-state compare.
          */
         const uint32_t pds_idx = sub_cmd->last_ppp_pds_idx;
         uint32_t delta_words[3];
         delta_words[0] = sub_cmd->last_ppp_delta_hdr;
         pvr_csb_pack (&delta_words[1], TA_STATE_PDS_DATA_ADDR, pds_data) {
            pds_data.pds_data_addr = fs_tex_pds_data_off;
         }
         delta_words[2] = sub_cmd->last_ppp_words[pds_idx + 1U];
         if (delta_words[1] != sub_cmd->last_ppp_words[pds_idx]) {
            emit_ppp_count = 3U;
            if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                         PVR_DW_TO_BYTES(3U),
                                         16U,
                                         delta_words,
                                         &ppp_addr))
               return;
            emit_ppp = true;
            ppp_fast_delta = true;
            fast_delta_word = delta_words[1];
         }
      }
   } else {
      const float line_width =
         (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_LINE_WIDTH) &&
          BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_LINE_WIDTH))
            ? dyn->rs.line.width
            : (pipe && pipe->graphics.line_width > 0.0f ? pipe->graphics.line_width : 1.0f);
      const uint32_t point_line_width =
         (uint32_t)CLAMP(lroundf(line_width * 16.0f) - 1L, 0L, 255L);
      const bool depth_bias_active =
         (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE) &&
          BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE))
            ? dyn->rs.depth_bias.enable
            : (pipe ? pipe->graphics.depth_bias_enable : false);
      /* DOUTI.depthbias needs a valid bias even when the dynamic state is off. */
      depth_bias_enable =
         depth_bias_active || (pipe && pvr_volcanic_bias_feedback_z(pipe));
      /* Without late depth feedback, let the clipper generate the clamped
       * portions of primitives instead of interpolating clamped vertices.
       */
      enum VOLCANIC_TA_CLIP_MODE clip_mode = VOLCANIC_TA_CLIP_MODE_NO_FRONT_OR_REAR;
      if (depth_clip_enable)
         clip_mode = VOLCANIC_TA_CLIP_MODE_FRONT_REAR;
      else if (depth_clamp_enable && !(pipe && pipe->graphics.fs_uses_depth_feedback))
         clip_mode = VOLCANIC_TA_CLIP_MODE_FRONT_REAR_DEPTH;

      /* Suppressing tag writes skips shading, but the ISP can still update
       * depth and stencil for discarded primitives.
       */
      const bool depth_test_enable =
         enable_ds &&
         ((pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) &&
           BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE))
             ? dyn->ds.depth.test_enable
             : (pipe ? pipe->graphics.depth_test_enable : false));
      const bool depth_write_flag =
         depth_test_enable &&
         ((pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) &&
           BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE))
             ? dyn->ds.depth.write_enable
             : (pipe ? pipe->graphics.depth_write_enable : false));
      const VkCompareOp depth_cmp_vk =
         depth_test_enable
            ? ((pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) &&
                BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP))
                  ? dyn->ds.depth.compare_op
                  : (pipe ? pipe->graphics.depth_compare_op : VK_COMPARE_OP_ALWAYS))
            : VK_COMPARE_OP_ALWAYS;

      const bool stencil_enable =
         enable_ds &&
         ((pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) &&
           BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE))
             ? dyn->ds.stencil.test_enable
             : (pipe ? pipe->graphics.stencil_test_enable : false));
      const VkStencilOpState default_stencil = {
         .failOp = VK_STENCIL_OP_KEEP,
         .passOp = VK_STENCIL_OP_KEEP,
         .depthFailOp = VK_STENCIL_OP_KEEP,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xffU,
         .writeMask = 0xffU,
         .reference = 0U,
      };
      const bool dyn_st_ref =
         pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE) &&
         BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_STENCIL_REFERENCE);
      VkStencilOpState st_front = default_stencil;
      VkStencilOpState st_back = default_stencil;
      bool two_sided = false;
      if (stencil_enable) {
         const bool dyn_st_op =
            pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_STENCIL_OP) &&
            BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_STENCIL_OP);
         const bool dyn_st_cmp =
            pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) &&
            BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK);
         const bool dyn_st_write =
            pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK) &&
            BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK);
         st_front = pvr_volcanic_resolve_stencil_face(
            pipe ? &pipe->graphics.stencil_front : &default_stencil,
            &dyn->ds.stencil.front, dyn_st_op, dyn_st_cmp, dyn_st_write, dyn_st_ref);
         st_back = pvr_volcanic_resolve_stencil_face(
            pipe ? &pipe->graphics.stencil_back : &default_stencil,
            &dyn->ds.stencil.back, dyn_st_op, dyn_st_cmp, dyn_st_write, dyn_st_ref);

         if (memcmp(&st_front, &st_back, sizeof(st_front)) != 0) {
            if (cull_mode & VK_CULL_MODE_BACK_BIT) {
               /* Single face, using front state. */
            } else if (cull_mode & VK_CULL_MODE_FRONT_BIT) {
               st_front = st_back;
            } else if (cull_mode == VK_CULL_MODE_NONE) {
               two_sided = true;
            }
         }
      } else {
         st_front.reference =
            dyn_st_ref ? dyn->ds.stencil.front.reference
                       : (pipe ? pipe->graphics.stencil_front.reference : 0U);
         st_back.reference =
            dyn_st_ref ? dyn->ds.stencil.back.reference
                       : (pipe ? pipe->graphics.stencil_back.reference : 0U);
      }

      const bool draw_reads_depth =
         (depth_test_enable && depth_cmp_vk != VK_COMPARE_OP_ALWAYS &&
          depth_cmp_vk != VK_COMPARE_OP_NEVER) ||
         (!rasterizer_discard && pipe && pipe->graphics.fs_uses_depth_feedback);
      const bool draw_writes_depth = depth_write_flag;
      const bool draw_reads_stencil =
         stencil_enable &&
         ((st_front.compareOp != VK_COMPARE_OP_ALWAYS &&
           st_front.compareOp != VK_COMPARE_OP_NEVER) ||
          (two_sided && st_back.compareOp != VK_COMPARE_OP_ALWAYS &&
           st_back.compareOp != VK_COMPARE_OP_NEVER));
      const bool draw_writes_stencil =
         stencil_enable &&
         ((st_front.writeMask != 0U &&
           (st_front.failOp != VK_STENCIL_OP_KEEP ||
            st_front.passOp != VK_STENCIL_OP_KEEP ||
            st_front.depthFailOp != VK_STENCIL_OP_KEEP)) ||
          (two_sided && st_back.writeMask != 0U &&
           (st_back.failOp != VK_STENCIL_OP_KEEP ||
            st_back.passOp != VK_STENCIL_OP_KEEP ||
            st_back.depthFailOp != VK_STENCIL_OP_KEEP)));
      if (draw_reads_depth)
         sub_cmd->any_draw_reads_depth = true;
      if (draw_writes_depth)
         sub_cmd->any_draw_writes_depth = true;
      if (draw_reads_stencil)
         sub_cmd->any_draw_reads_stencil = true;
      if (draw_writes_stencil)
         sub_cmd->any_draw_writes_stencil = true;

      /* Track whether every draw in the pass is idempotent under full replay
       * on loaded attachments (used by speculative tessellation replay).
       */
      if (!rasterizer_discard &&
          sub_cmd->spec_load_replay_mode != PVR_VOLCANIC_SPEC_LOAD_BLOCKED) {
         uint8_t req = PVR_VOLCANIC_SPEC_LOAD_UNSET;
         uint8_t wf = 0U, wb = 0U, rf = 0U, rb = 0U;
         bool st_ok = true;
         if (stencil_enable) {
            st_ok = pvr_volcanic_stencil_face_idempotent_replace(
               &st_front, &wf, &rf);
            if (two_sided)
               st_ok &= pvr_volcanic_stencil_face_idempotent_replace(
                  &st_back, &wb, &rb);
            else
               wb = wf;
         }
         const uint8_t draw_wmask = (uint8_t)(wf | wb);
         const uint8_t draw_rmask = (uint8_t)(rf | rb);
         const uint32_t cwe =
            pipe ? pvr_volcanic_get_color_write_enables(cmd_buffer, pipe) : 0U;
         const uint32_t full_cmask = sub_cmd->color_store_mask;
         const uint32_t written_cmask =
            (has_fs_pds && pipe) ? (pipe->graphics.fs_color_write_mask & cwe & full_cmask)
                                 : 0U;
         if (written_cmask == 0U) {
            if (draw_writes_depth) {
               if (full_cmask != 0U || sub_cmd->color_load_mask != 0U) {
                  req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
                  PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                           PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR);
               } else if (!depth_test_enable || depth_cmp_vk == VK_COMPARE_OP_ALWAYS) {
                  req = PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE;
               } else if (depth_cmp_vk == VK_COMPARE_OP_LESS ||
                          depth_cmp_vk == VK_COMPARE_OP_LESS_OR_EQUAL) {
                  req = PVR_VOLCANIC_SPEC_LOAD_DEPTH_MIN;
               } else if (depth_cmp_vk == VK_COMPARE_OP_GREATER ||
                          depth_cmp_vk == VK_COMPARE_OP_GREATER_OR_EQUAL) {
                  req = PVR_VOLCANIC_SPEC_LOAD_DEPTH_MAX;
               } else {
                  req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
                  PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                           PVR_DIAG_SPEC_REJ_LOAD_BLK_DEPTH_OP);
               }
            } else if (draw_writes_stencil) {
               if (!depth_test_enable || depth_cmp_vk == VK_COMPARE_OP_ALWAYS) {
                  req = PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE;
               } else {
                  req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
                  PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                           PVR_DIAG_SPEC_REJ_LOAD_BLK_DEPTH_OP);
               }
            }
         } else if (!pipe || pipe->graphics.is_translucent ||
                    written_cmask != full_cmask) {
            req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
            if (!pipe || pipe->graphics.is_translucent)
               PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                        PVR_DIAG_SPEC_REJ_LOAD_BLK_BLEND);
            if (pipe && written_cmask != full_cmask)
               PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                        PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK);
         } else if (!depth_test_enable || depth_cmp_vk == VK_COMPARE_OP_ALWAYS) {
            req = PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE;
         } else if (draw_writes_depth && depth_cmp_vk == VK_COMPARE_OP_LESS_OR_EQUAL) {
            req = PVR_VOLCANIC_SPEC_LOAD_LEQUAL_OPAQUE;
         } else if (draw_writes_depth && depth_cmp_vk == VK_COMPARE_OP_GREATER_OR_EQUAL) {
            req = PVR_VOLCANIC_SPEC_LOAD_GEQUAL_OPAQUE;
         } else {
            req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
            PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                     PVR_DIAG_SPEC_REJ_LOAD_BLK_DEPTH_OP);
         }
         if (!st_ok)
            req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
         uint8_t next_rmask = (uint8_t)(sub_cmd->spec_stencil_read_mask | draw_rmask);
         uint8_t next_wmask = sub_cmd->spec_stencil_write_mask;
         if (req != PVR_VOLCANIC_SPEC_LOAD_BLOCKED &&
             req != PVR_VOLCANIC_SPEC_LOAD_UNSET) {
            if (sub_cmd->spec_load_replay_mode != PVR_VOLCANIC_SPEC_LOAD_UNSET &&
                sub_cmd->spec_load_replay_mode != req) {
               req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
               PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd,
                                        PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR);
            } else if (req == PVR_VOLCANIC_SPEC_LOAD_DEPTH_MIN ||
                       req == PVR_VOLCANIC_SPEC_LOAD_DEPTH_MAX) {
               if (draw_wmask != 0U)
                  req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
            } else if (req == PVR_VOLCANIC_SPEC_LOAD_LEQUAL_OPAQUE ||
                       req == PVR_VOLCANIC_SPEC_LOAD_GEQUAL_OPAQUE) {
               if ((two_sided && wf != wb) ||
                   (sub_cmd->spec_load_replay_mode != PVR_VOLCANIC_SPEC_LOAD_UNSET &&
                    sub_cmd->spec_stencil_write_mask != wf)) {
                  req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
               } else {
                  next_wmask = wf;
               }
            } else if (req == PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE) {
               next_wmask = (uint8_t)(sub_cmd->spec_stencil_write_mask | draw_wmask);
            }
         }
         if (req != PVR_VOLCANIC_SPEC_LOAD_BLOCKED &&
             (next_rmask & next_wmask) != 0U) {
            req = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
         }
         sub_cmd->spec_stencil_read_mask = next_rmask;
         sub_cmd->spec_stencil_write_mask = next_wmask;
         if (req != PVR_VOLCANIC_SPEC_LOAD_UNSET)
            sub_cmd->spec_load_replay_mode = req;
      }

      if (sub_cmd->hw_color_clear_active && !rasterizer_discard && pipe) {
         const uint32_t written = pipe->graphics.fs_color_write_mask;
         if (written != 0U && (sub_cmd->color_clear_mask & ~written) != 0U)
            sub_cmd->needs_bgnd_color_clear = true;
      }

      const enum VOLCANIC_TA_OBJTYPE objtype =
         pvr_volcanic_ta_objtype(topology, polygon_mode);
      /* Early-tested shaders with external memory writes clear depth_feedback and
       * discard, so mark them translucent to keep overlapping draws from being
       * dropped by opaque HSR while keeping pixel merging intact.
       */
      const enum VOLCANIC_TA_PASSTYPE passtype =
         pvr_volcanic_passtype(has_fs_pds && !rasterizer_discard,
                               pipe && pipe->graphics.fs_uses_depth_feedback,
                               pipe && pipe->graphics.fs_uses_discard,
                               pipe && (pipe->graphics.is_translucent ||
                                        pipe->graphics.fs_writes_memory));

      const bool depth_write_disable = !depth_write_flag;
      const uint32_t depth_cmp_mode = (uint32_t)depth_cmp_vk;
      const bool disable_tri_merge =
         passtype == VOLCANIC_TA_PASSTYPE_TRANSLUCENT ||
         passtype == VOLCANIC_TA_PASSTYPE_PUNCH_THROUGH ||
         passtype == VOLCANIC_TA_PASSTYPE_DEPTH_FEEDBACK ||
         objtype != VOLCANIC_TA_OBJTYPE_TRIANGLE ||
         (depth_write_disable && depth_cmp_mode == VOLCANIC_TA_CMPMODE_ALWAYS);

      if (unlikely(device->volcanic.draw_attr)) {
         uint32_t da_flags = 0U;
         if (depth_test_enable)
            da_flags |= PVR_DA_DRAW_DEPTH_TEST;
         if (depth_write_flag)
            da_flags |= PVR_DA_DRAW_DEPTH_WRITE;
         if (pipe && pipe->graphics.is_translucent)
            da_flags |= PVR_DA_DRAW_BLEND;
         if (pipe && pipe->graphics.fs_uses_discard)
            da_flags |= PVR_DA_DRAW_DISCARD;
         if (indexed)
            da_flags |= PVR_DA_DRAW_INDEXED;
         if (hw_indirect) {
            da_flags |= PVR_DA_DRAW_INDIRECT;
            if (hw_indirect->has_count_buffer)
               da_flags |= PVR_DA_DRAW_INDIRECT_COUNT;
         }
         if (pipe && pipe->graphics.is_tess)
            da_flags |= PVR_DA_DRAW_TESS;
         if (pipe && pipe->graphics.has_gs)
            da_flags |= PVR_DA_DRAW_GS;

         uint32_t da_count = 0U;
         uint32_t da_inst = 0U;
         uint32_t da_ind = hw_indirect ? hw_indirect->draw_count : 0U;
         if (!hw_indirect && draw_data) {
            if (indexed &&
                draw_data_size >= sizeof(struct pvr_volcanic_dce_indexed_draw_data)) {
               const struct pvr_volcanic_dce_indexed_draw_data *el = draw_data;
               da_count = el->index_count;
               da_inst = el->instance_count;
            } else if (!indexed &&
                       draw_data_size >= sizeof(struct pvr_volcanic_dce_non_indexed_draw_data)) {
               const struct pvr_volcanic_dce_non_indexed_draw_data *dr = draw_data;
               da_count = dr->vertex_count;
               da_inst = dr->instance_count;
            }
         }

         const uint32_t geom_hash = pipe ? pipe->graphics.prof_geom_hash : 0U;
         const uint32_t frag_hash = pipe ? pipe->graphics.prof_frag_hash : 0U;
         const uint32_t vp_w = vp.width > 0.0f ? (uint32_t)vp.width : 0U;
         const uint32_t vp_h = vp.height > 0.0f ? (uint32_t)vp.height : 0U;
         const uint32_t sc_w = sc.extent.width;
         const uint32_t sc_h = sc.extent.height;
         uint32_t att_count = has_ds_attachment ? 1U : 0U;
         struct pvr_draw_attr_draw_rec rec = {
            .sub_id = sub_cmd->da_sub_id,
            .draw_idx = sub_cmd->draw_count,
            .pipe_hash = pvr_draw_attr_pipe_hash(geom_hash, frag_hash, da_flags),
            .geom_hash = geom_hash,
            .frag_hash = frag_hash,
            .count = da_count,
            .instance_count = da_inst,
            .indirect_count = da_ind,
            .vp_w = vp_w,
            .vp_h = vp_h,
            .vp_area = vp_w * vp_h,
            .sc_w = sc_w,
            .sc_h = sc_h,
            .sc_area = sc_w * sc_h,
            .fb_w = fb_w,
            .fb_h = fb_h,
            .samples = sub_cmd->samples,
            .ds_format = has_ds_attachment ? (uint32_t)sub_cmd->ds_format : 0U,
            .flags = da_flags,
         };
         for (uint32_t c = 0U; c < PVR_DRAW_ATTR_MAX_COLORS; c++) {
            rec.color_formats[c] = (uint32_t)sub_cmd->color_formats[c];
            if (sub_cmd->color_formats[c] != VK_FORMAT_UNDEFINED)
               att_count++;
         }
         rec.att_count = att_count;
         pvr_volcanic_draw_attr_record_draw(device->volcanic.draw_attr, &rec);
      }

      /* Backstop for pipelines whose sample count was not known (or did not
       * match the render pass) at creation: never emit a pixel shader table
       * entry whose per-sample coefficient blocks overflow the per-pixel
       * common-store pool.
       */
      if (pipe && (pipe->graphics.fs_sample_rate ||
                   pipe->graphics.sample_shading_enable) &&
          !pvr_volcanic_fs_coeff_common_fits(fs_usc_coeffs, true, sub_cmd->samples)) {
         cmd_buffer->status = vk_errorf(device,
                                        VK_ERROR_FEATURE_NOT_PRESENT,
                                        "sample-rate fragment coefficients exceed the "
                                        "per-pixel common-store allocation "
                                        "(coeffs=%u dwords samples=%u)",
                                        fs_usc_coeffs, sub_cmd->samples);
         return;
      }

      uint64_t ps_entry[2] = { 0 };
      pvr_volcanic_pack_pixel_shader_table_entry_ex(
         fs_pds_blob_off,
         fs_tex_pds_code_off,
         fs_coeff_off,
         fs_tex_pds_data_dw,
         coeff ? coeff->data_size : 0U,
         fs_usc_bytes,
         fs_usc_coeffs,
         disable_tri_merge,
         ps_entry);
      /* Strictly opt-in PSTBL ENTRY1 clear (NO-OP when unset). */
      if (bisect_pstbl_entry1_0)
         ps_entry[1] = 0ULL;
      pvr_dev_addr_t ps_entry_va = PVR_DEV_ADDR_INVALID;
      bool ps_entry_hit =
         sub_cmd->draw_count > 0U && sub_cmd->last_ps_entry_va != 0ULL &&
         sub_cmd->last_ps_entry[0] == ps_entry[0] &&
         sub_cmd->last_ps_entry[1] == ps_entry[1];
      if (ps_entry_hit) {
         ps_entry_va = PVR_DEV_ADDR(sub_cmd->last_ps_entry_va);
      } else {
         struct pvr_volcanic_cmd_draw_caches *ps_caches =
            (!have_bisect_bgnd && cmd_buffer->cache_gen != 0U)
               ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
               : NULL;
         uint32_t ps_base = 0U;
         if (likely(ps_caches)) {
            uint64_t h = ps_entry[0] ^ (ps_entry[1] * UINT64_C(0x9e3779b97f4a7c15));
            h ^= h >> 30;
            h *= UINT64_C(0xbf58476d1ce4e5b9);
            h ^= h >> 27;
            h *= UINT64_C(0x94d049bb133111eb);
            ps_base = ((uint32_t)(h ^ (h >> 31)) &
                       (PVR_VOLCANIC_PS_ENTRY_CACHE_BUCKETS - 1U)) *
                      PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS;
            for (uint32_t w = 0U; w < PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS; w++) {
               const struct pvr_volcanic_ps_entry_cache_entry *e =
                  &ps_caches->ps_entry_cache[ps_base + w];
               if (e->valid_gen == cmd_buffer->cache_gen &&
                   e->ps_entry[0] == ps_entry[0] &&
                   e->ps_entry[1] == ps_entry[1]) {
                  ps_entry_va = PVR_DEV_ADDR(e->va);
                  ps_entry_hit = true;
                  break;
               }
            }
         }
         if (!ps_entry_hit) {
            if (!pvr_volcanic_upload_pixel_shader_entry(cmd_buffer,
                                                        ps_entry,
                                                        &ps_entry_va))
               return;
            if (likely(ps_caches)) {
               uint32_t ps_slot =
                  ps_base + (ps_caches->ps_entry_cache_next++ &
                             (PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS - 1U));
               for (uint32_t w = 0U; w < PVR_VOLCANIC_PS_ENTRY_CACHE_WAYS; w++) {
                  if (ps_caches->ps_entry_cache[ps_base + w].valid_gen !=
                      cmd_buffer->cache_gen) {
                     ps_slot = ps_base + w;
                     break;
                  }
               }
               ps_caches->ps_entry_cache[ps_slot] =
                  (struct pvr_volcanic_ps_entry_cache_entry){
                     .ps_entry = { ps_entry[0], ps_entry[1] },
                     .va = ps_entry_va.addr,
                     .valid_gen = cmd_buffer->cache_gen,
                  };
            }
         }
         sub_cmd->last_ps_entry[0] = ps_entry[0];
         sub_cmd->last_ps_entry[1] = ps_entry[1];
         sub_cmd->last_ps_entry_va = ps_entry_va.addr;
      }
      const uint32_t shader_table_index =
         (ps_entry_va.addr - device->heaps.pds_indirect_heap->base_addr.addr) / 16;

      if (unlikely(!ps_entry_hit || sub_cmd->draw_count == 0U || have_bisect_bgnd)) {
         if (have_bisect_bgnd)
            memcpy(sub_cmd->last_fs_pds_blob,
                   bisect_bgnd_blob,
                   sizeof(sub_cmd->last_fs_pds_blob));
         else if (has_fs_pds)
            memcpy(sub_cmd->last_fs_pds_blob,
                   pipe->graphics.fs_pds_blob,
                   sizeof(sub_cmd->last_fs_pds_blob));
         else
            memcpy(sub_cmd->last_fs_pds_blob,
                   device->volcanic.fs_nop_pds_blob,
                   sizeof(sub_cmd->last_fs_pds_blob));
      }

      update_fs_shared_size(sub_cmd, fs_usc_bytes / 4U);

      /* 2. Pack and upload the draw's PPP state. */
      const bool sc_inactive =
         (bisect_ppp_only || bisect_fs_no_scissor || bisect_true_no_scissor);
      if (bisect_single_tile_tri || bisect_single_tile_2_5 || bisect_two_tile_tri ||
          bisect_three_tile_tri || bisect_full_cover_tri) {
         vp_count = 1U;
         vps[0] = vp;
      }
      effective_vp_count = vp_count;
      const bool cull_all_tris =
         cull_mode == VK_CULL_MODE_FRONT_AND_BACK &&
         pvr_volcanic_is_polygon_topology(topology);

      const VkRect2D area =
         (cmd_buffer->in_render_pass || cmd_buffer->expand_queue)
            ? cmd_buffer->render_area
            : sub_cmd->render_area;
      float viewports[PVR_VOLCANIC_MAX_VIEWPORTS][6];
      bool has_draw_bbox = false;
      uint16_t draw_min_x = 0U, draw_min_y = 0U, draw_max_x = 0U, draw_max_y = 0U;
      for (uint32_t v = 0U; v < effective_vp_count; v++) {
         const VkRect2D cur_sc = (v < sc_count) ? scs[v] : sc;
         uint16_t sc_min_x = 0U, sc_min_y = 0U, sc_max_x = 0U, sc_max_y = 0U;
         (void)pvr_volcanic_clamp_rect_to_bounds(cur_sc, &area, fb_w, fb_h,
                                                 &sc_min_x, &sc_min_y,
                                                 &sc_max_x, &sc_max_y);
         sc_rects[v] = pvr_volcanic_pack_dce_scissor_rect(sc_min_x, sc_max_x,
                                                          sc_min_y, sc_max_y);

         const VkViewport cur_vp = vps[v];
         uint16_t vp_min_x, vp_max_x, vp_min_y, vp_max_y;
         if (likely(cur_vp.x == 0.0f && cur_vp.y == 0.0f &&
                    cur_vp.width == (float)fb_w && cur_vp.height == (float)fb_h)) {
            vp_min_x = 0U;
            vp_max_x = (uint16_t)fb_w;
            vp_min_y = 0U;
            vp_max_y = (uint16_t)fb_h;
         } else {
            const float vp_x0_f = MIN2(cur_vp.x, cur_vp.x + cur_vp.width);
            const float vp_x1_f = MAX2(cur_vp.x, cur_vp.x + cur_vp.width);
            const float vp_y0_f = MIN2(cur_vp.y, cur_vp.y + cur_vp.height);
            const float vp_y1_f = MAX2(cur_vp.y, cur_vp.y + cur_vp.height);
            const int64_t vp_x0_i = (int64_t)floorf(vp_x0_f);
            const int64_t vp_x1_ceil = (int64_t)ceilf(vp_x1_f);
            const int64_t vp_y0_i = (int64_t)floorf(vp_y0_f);
            const int64_t vp_y1_ceil = (int64_t)ceilf(vp_y1_f);
            const int64_t fb_lim_x = (int64_t)fb_w;
            const int64_t fb_lim_y = (int64_t)fb_h;
            vp_min_x = (uint16_t)CLAMP(vp_x0_i, 0, fb_lim_x);
            vp_max_x = (uint16_t)CLAMP(
               MAX2((int64_t)vp_min_x, vp_x1_ceil), (int64_t)vp_min_x, fb_lim_x);
            vp_min_y = (uint16_t)CLAMP(vp_y0_i, 0, fb_lim_y);
            vp_max_y = (uint16_t)CLAMP(
               MAX2((int64_t)vp_min_y, vp_y1_ceil), (int64_t)vp_min_y, fb_lim_y);
         }
         vp_rects[v] = pvr_volcanic_pack_dce_scissor_rect(vp_min_x, vp_max_x,
                                                          vp_min_y, vp_max_y);

         /* Build the transform while the viewport is live. Collapse culled
          * polygons outside the guard band, without changing the clip rects.
          */
         float *a = viewports[v];
         a[0] = cull_all_tris ? -2.0f : cur_vp.x + cur_vp.width * 0.5f;
         a[1] = cull_all_tris ? 0.0f : cur_vp.width * 0.5f;
         a[2] = cull_all_tris ? -2.0f : cur_vp.y + cur_vp.height * 0.5f;
         a[3] = cull_all_tris ? 0.0f : cur_vp.height * 0.5f;
         a[4] = cull_all_tris ? -2.0f : cur_vp.minDepth;
         a[5] = cull_all_tris ? 0.0f : cur_vp.maxDepth - cur_vp.minDepth;

         uint16_t eff_min_x = sc_inactive ? 0U : sc_min_x;
         uint16_t eff_max_x = sc_inactive ? (uint16_t)fb_w : sc_max_x;
         uint16_t eff_min_y = sc_inactive ? 0U : sc_min_y;
         uint16_t eff_max_y = sc_inactive ? (uint16_t)fb_h : sc_max_y;
         if (objtype == VOLCANIC_TA_OBJTYPE_TRIANGLE) {
            eff_min_x = MAX2(eff_min_x, vp_min_x);
            eff_max_x = MIN2(eff_max_x, vp_max_x);
            eff_min_y = MAX2(eff_min_y, vp_min_y);
            eff_max_y = MIN2(eff_max_y, vp_max_y);
         }
         if (!rasterizer_discard && !cull_all_tris) {
            pvr_volcanic_extend_bbox_fields(&has_draw_bbox, &draw_min_x,
                                            &draw_min_y, &draw_max_x, &draw_max_y,
                                            eff_min_x, eff_min_y,
                                            eff_max_x, eff_max_y);
         }
      }
      if (has_draw_bbox)
         pvr_volcanic_sub_cmd_extend_bbox(sub_cmd, draw_min_x, draw_min_y,
                                          draw_max_x, draw_max_y);
      if (pipe && pipe->graphics.vs_has_viewport && effective_vp_count > 1U)
         sub_cmd->load_tile_clip_uncertain = true;

      uint32_t rc_left = 0U, rc_right = 0U, rc_top = 0U, rc_bottom = 0U;
      pvr_volcanic_compute_region_clip_tiles(device, sub_cmd,
                                             has_draw_bbox,
                                             draw_min_x, draw_min_y,
                                             draw_max_x, draw_max_y,
                                             fb_w, fb_h,
                                             &rc_left, &rc_right,
                                             &rc_top, &rc_bottom);

      const bool tag_write_disable =
         bisect_tagwrite_disable || rasterizer_discard || !has_fs_pds;

      /* ISPCTL participates in the PPP delta comparison, including replay. */
      struct pvr_volcanic_ppp_state_info ppp_info = {
         .vis_test = cmd_buffer->draw.occlusion_pool && !rasterizer_discard,
         .vis_reg = cmd_buffer->draw.occlusion_query & PVR_VOLCANIC_VISREG_MASK,
         .dce_scissor_active = !sc_inactive,
         .upass = (bisect_ppp_upass_ff || bisect_ppp_mode_words) ? 0xFFU : 0U,
         .two_sided = two_sided,
         .db_enable = bisect_true_no_scissor ? false : depth_bias_enable,
         .sc_enable = !sc_inactive,
         .omit_stream_out_program = bisect_no_so_cam,
         .stream0_ta_output_zero = bisect_so0_zero || rasterizer_discard,
         .stencil_test_enable = stencil_enable,
         .objtype = objtype,
         .passtype = passtype,
         .tag_write_disable = tag_write_disable,
         .depth_write_disable = depth_write_disable,
         .depth_cmp_mode = depth_cmp_mode,
         .point_line_width = point_line_width,
         .stencil_ref = st_front.reference,
         .stencil_back_ref = st_back.reference,
         .pds_data_addr = fs_tex_pds_data_off,
         .shader_table_index = shader_table_index,
         .coeff_prog_present = (fs_usc_coeffs > 0U && fs_coeff_off.addr != 0U),
         .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
         .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
         .region_clip_left = rc_left,
         .region_clip_right = rc_right,
         .region_clip_top = rc_top,
         .region_clip_bottom = rc_bottom,
         .viewport_count = effective_vp_count,
         .viewports = viewports,
         .wclamp = 0x29e12e13U,
         .vtxsize = vs_vtxouts,
         .f32_linear = pipe ? pipe->graphics.vs_f32_linear : 0U,
         .f32_flat = pipe ? pipe->graphics.vs_f32_flat : 0U,
         .f32_npc = pipe ? pipe->graphics.vs_f32_npc : 0U,
         .psprite_size_pres =
            (pipe && topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST &&
             pipe->graphics.vs_has_psiz),
         .vpt_tgt_pres = pipe && pipe->graphics.vs_has_viewport,
         .render_tgt_pres = pipe && pipe->graphics.vs_has_layer,
         .rhw_pres = true,
         .unclamped_z_pres = pipe && pipe->graphics.fs_uses_z,
         .clip_cull_planes = pipe ? pipe->graphics.vs_clip_cull_planes : 0U,
         .output_clip_planes = pipe ? pipe->graphics.vs_output_clip_planes : 0U,
         .winding_ccw = (front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE),
         .pres_prim_id_mode = generate_prim_id || bisect_ppp_prim_id ||
                              bisect_ppp_mode_words,
         .clip_mode = clip_mode,
         .flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_0 + flat_vertex,
         .cullmode = pvr_volcanic_ta_cullmode(cull_mode),
      };
      /* ISPA still carries the reference when the ISPB words are absent. */
      if (stencil_enable || bisect_fs_ppp_23dw) {
         ppp_info.stencil_front = pvr_volcanic_pack_stencil_info(&st_front);
         if (two_sided)
            ppp_info.stencil_back = pvr_volcanic_pack_stencil_info(&st_back);
      }
      /* Pixel merging is a whole-job setting, distinct from triangle merging.
       * DEPTH_FEEDBACK (including that synthesized for late-tested stores)
       * already disables triangle merging per draw. Early-tested stores use
       * the ISP test result directly. Neither needs to serialize the whole job.
       */
      if (sub_cmd->samples > VK_SAMPLE_COUNT_1_BIT ||
          (pipe && (pipe->graphics.fs_sample_rate ||
                    pipe->graphics.alpha_to_coverage)))
         sub_cmd->disable_pixel_merging = true;
      uint32_t ppp_words[PVR_VOLCANIC_MAX_PPP_DWORDS];
      uint32_t ppp_count =
         pvr_volcanic_pack_ppp_state(&ppp_info, ppp_words, ARRAY_SIZE(ppp_words));
      if (bisect_fs_ppp_23dw) {
         /* Force the legacy 23-dw stencil-enabled shape so the hook still
          * exercises pres_pds_data_addr; no-op when env var unset.
          */
         struct pvr_volcanic_ppp_state_info forced = ppp_info;
         forced.stencil_test_enable = true;
         forced.viewport_count = 1U;
         forced.pds_data_addr = PVR_DEV_ADDR(16U);
         uint32_t forced_words[23] = { 0 };
         const uint32_t forced_count =
            pvr_volcanic_pack_ppp_state(&forced, forced_words, ARRAY_SIZE(forced_words));
         assert(forced_count == 23U);
         forced_words[4] = 0U;
         assert(forced_words[0] == 0x00ff0d87U);
         memcpy(ppp_words, forced_words, sizeof(forced_words));
         ppp_count = forced_count;
      }

      uint32_t delta_words[3];
      emit_ppp_count = pvr_volcanic_ppp_update(
         ppp_words, ppp_count, sub_cmd->last_ppp_words,
         sub_cmd->last_ppp_valid ? sub_cmd->last_ppp_count : 0U, delta_words);
      emit_ppp = emit_ppp_count != 0U;
      if (emit_ppp) {
         if (bisect_fs_ppp_23dw)
            emit_ppp_count = ppp_count;
         const uint32_t *update =
            emit_ppp_count == ppp_count ? ppp_words : delta_words;
         if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                      PVR_DW_TO_BYTES(emit_ppp_count),
                                      16U,
                                      update,
                                      &ppp_addr))
            return;

         /* Remember the full image even when only the PDS words were uploaded. */
         memcpy(sub_cmd->last_ppp_words, ppp_words, ppp_count * sizeof(uint32_t));
         sub_cmd->last_ppp_count = ppp_count;
         sub_cmd->last_ppp_valid = true;
      }

      cur_sample_mask = pipe ? pipe->graphics.sample_mask : 0xffffU;
      if (depth_bias_active) {
         const bool dyn_db_factors =
            pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS) &&
            BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
         db_const = dyn_db_factors
                       ? dyn->rs.depth_bias.constant_factor
                       : (pipe ? pipe->graphics.depth_bias_constant_factor : 0.0f);
         /* Integer bias uses an absolute increment, independent of Z exponent. */
         if (pvr_volcanic_d24_bias(sub_cmd->ds_format))
            db_const *= 0x1p-23f;
         db_slope = dyn_db_factors
                       ? dyn->rs.depth_bias.slope_factor
                       : (pipe ? pipe->graphics.depth_bias_slope_factor : 0.0f);
         db_clamp = dyn_db_factors
                       ? dyn->rs.depth_bias.clamp
                       : (pipe ? pipe->graphics.depth_bias_clamp : 0.0f);
      }

      rect_bytes = effective_vp_count * sizeof(uint64_t);
      emit_scissor = !bisect_ppp_only && !bisect_true_no_scissor;
      if (emit_scissor && sub_cmd->last_dce_sc_valid &&
          sub_cmd->last_sc_vp_count == effective_vp_count &&
          sub_cmd->last_sample_mask == cur_sample_mask &&
          sub_cmd->last_db_enable == depth_bias_enable &&
          (!depth_bias_enable ||
           (sub_cmd->last_db_const == db_const &&
            sub_cmd->last_db_slope == db_slope &&
            sub_cmd->last_db_clamp == db_clamp)) &&
          (effective_vp_count == 1U
              ? sub_cmd->last_sc_rects[0] == sc_rects[0] &&
                sub_cmd->last_vp_rects[0] == vp_rects[0]
              : memcmp(sub_cmd->last_sc_rects, sc_rects, rect_bytes) == 0 &&
                memcmp(sub_cmd->last_vp_rects, vp_rects, rect_bytes) == 0)) {
         emit_scissor = false;
      }
   }

   /* 3. DCE draw-argument descriptor (device-static constant) + draw-data struct. */
   const uint32_t arg_desc_count = indexed ? 2U : 1U;
   pvr_dev_addr_t arg_desc_addr = PVR_DEV_ADDR_INVALID;
   if (device->volcanic.dce_arg_desc_bo && device->volcanic.dce_arg_desc_bo->vma) {
      arg_desc_addr = PVR_DEV_ADDR_OFFSET(
         device->volcanic.dce_arg_desc_bo->vma->dev_addr,
         indexed ? 16U : 0U);
   } else {
      uint64_t arg_desc[2] = { 0 };
      if (indexed)
         pvr_volcanic_dce_indexed_arg_desc(arg_desc);
      else
         arg_desc[0] = pvr_volcanic_dce_non_indexed_arg_desc();
      if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                   arg_desc_count * sizeof(uint64_t),
                                   16U,
                                   arg_desc,
                                   &arg_desc_addr))
         return;
   }
   const void *upload_draw_data;
   struct pvr_volcanic_dce_non_indexed_draw_data direct;
   struct pvr_volcanic_dce_indexed_draw_data elements;
   int64_t vtx_offset;
   uint32_t first_instance;
   /* Hardware VDM DCE_DRAW natively adds firstVertex/vertexOffset into
    * TEMP[0] and firstInstance into TEMP[1] before PDS DDMAD and VS run.
    * Keep vtx_offset/first_instance for explicit gl_BaseVertex/gl_BaseInstance,
    * divisor != 1 instanced attributes, split draws, and OOB zero-fill checks.
    */
   if (hw_indirect) {
      vtx_offset = 0;
      first_instance = 0;
      upload_draw_data = NULL;
   } else if (indexed) {
      elements = *(const struct pvr_volcanic_dce_indexed_draw_data *)draw_data;
      vtx_offset = elements.vertex_offset;
      first_instance = elements.first_instance;
      if (bisect_draw_zero_verts)
         elements.index_count = 0;
      upload_draw_data = &elements;
   } else {
      direct = *(const struct pvr_volcanic_dce_non_indexed_draw_data *)draw_data;
      vtx_offset = direct.first_vertex;
      first_instance = direct.first_instance;
      if (bisect_draw_zero_verts)
         direct.vertex_count = 0;
      upload_draw_data = &direct;
   }

   pvr_dev_addr_t draw_data_addr = PVR_DEV_ADDR_INVALID;
   /* The normalized draw record is immutable. Compare only the hardware
    * fields, not the trailing padding of the indexed record.
    */
   const size_t indexed_size =
      offsetof(struct pvr_volcanic_dce_indexed_draw_data, first_instance) +
      sizeof(elements.first_instance);
   if (hw_indirect) {
      draw_data_addr = hw_indirect->draw_data_addr;
   } else if (indexed &&
              cmd_buffer->last_indexed_draw_addr.addr != PVR_DEV_ADDR_INVALID.addr &&
              memcmp(&cmd_buffer->last_indexed_draw, &elements, indexed_size) == 0) {
      draw_data_addr = cmd_buffer->last_indexed_draw_addr;
   } else if (indexed) {
      struct pvr_volcanic_cmd_draw_caches *dd_caches =
         (cmd_buffer->cache_gen != 0U)
            ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
            : NULL;
      bool dd_hit = false;
      uint32_t dd_base = 0U;
      if (likely(dd_caches)) {
         uint64_t h = elements.index_buffer_va;
         h ^= (uint64_t)elements.index_buffer_size |
              ((uint64_t)elements.index_type << 32);
         h *= UINT64_C(0x9e3779b97f4a7c15);
         h ^= (uint64_t)elements.index_count |
              ((uint64_t)elements.instance_count << 32);
         h *= UINT64_C(0xbf58476d1ce4e5b9);
         h ^= (uint64_t)elements.first_index |
              ((uint64_t)(uint32_t)elements.vertex_offset << 32);
         h *= UINT64_C(0x94d049bb133111eb);
         h ^= (uint64_t)elements.first_instance;
         h ^= h >> 30;
         h *= UINT64_C(0xbf58476d1ce4e5b9);
         dd_base = ((uint32_t)(h ^ (h >> 32)) &
                    (PVR_VOLCANIC_DRAW_DATA_CACHE_BUCKETS - 1U)) *
                   PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS;
         for (uint32_t w = 0U; w < PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS; w++) {
            const struct pvr_volcanic_indexed_draw_cache_entry *e =
               &dd_caches->indexed_draw_cache[dd_base + w];
            if (e->valid_gen == cmd_buffer->cache_gen &&
                memcmp(&e->draw, &elements, indexed_size) == 0) {
               draw_data_addr = e->addr;
               dd_hit = true;
               break;
            }
         }
      }
      if (!dd_hit) {
         if (!pvr_volcanic_cmd_upload(cmd_buffer, draw_data_size, 16U,
                                      upload_draw_data, &draw_data_addr))
            return;
         if (likely(dd_caches)) {
            uint32_t dd_slot =
               dd_base + (dd_caches->indexed_draw_cache_next++ &
                          (PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS - 1U));
            for (uint32_t w = 0U; w < PVR_VOLCANIC_DRAW_DATA_CACHE_WAYS; w++) {
               if (dd_caches->indexed_draw_cache[dd_base + w].valid_gen !=
                   cmd_buffer->cache_gen) {
                  dd_slot = dd_base + w;
                  break;
               }
            }
            dd_caches->indexed_draw_cache[dd_slot] =
               (struct pvr_volcanic_indexed_draw_cache_entry){
                  .draw = elements,
                  .addr = draw_data_addr,
                  .valid_gen = cmd_buffer->cache_gen,
               };
         }
      }
      cmd_buffer->last_indexed_draw = elements;
      cmd_buffer->last_indexed_draw_addr = draw_data_addr;
   } else {
      struct pvr_volcanic_cmd_draw_caches *dd_caches =
         (cmd_buffer->cache_gen != 0U)
            ? pvr_volcanic_cmd_ensure_caches(cmd_buffer)
            : NULL;
      if (likely(dd_caches) &&
          dd_caches->last_non_indexed_draw_valid_gen == cmd_buffer->cache_gen &&
          memcmp(&dd_caches->last_non_indexed_draw, &direct, sizeof(direct)) == 0) {
         draw_data_addr = dd_caches->last_non_indexed_draw_addr;
      } else {
         if (!pvr_volcanic_cmd_upload(cmd_buffer, draw_data_size, 16U,
                                      upload_draw_data, &draw_data_addr))
            return;
         if (likely(dd_caches)) {
            dd_caches->last_non_indexed_draw = direct;
            dd_caches->last_non_indexed_draw_addr = draw_data_addr;
            dd_caches->last_non_indexed_draw_valid_gen = cmd_buffer->cache_gen;
         }
      }
   }

   /* 4. Emit 64-bit QWORD DCE packets: SCISSOR + SAMPLE_MASK + PPP + SHADER + DRAW. */
   if (pipe && pipe != cmd_buffer->last_recorded_gfx_pipeline) {
      bool pipe_seen = false;
      struct pvr_volcanic_cmd_draw_caches *caches =
         pvr_volcanic_cmd_ensure_caches(cmd_buffer);
      if (likely(caches)) {
         const uint32_t pbucket =
            pvr_volcanic_ptr_hash(pipe) & (PVR_VOLCANIC_RECORDED_PIPE_CACHE_BUCKETS - 1U);
         if ((caches->recorded_pipe_cache[pbucket * 2U].valid_gen == cmd_buffer->cache_gen &&
              caches->recorded_pipe_cache[pbucket * 2U].pipe == pipe) ||
             (caches->recorded_pipe_cache[pbucket * 2U + 1U].valid_gen == cmd_buffer->cache_gen &&
              caches->recorded_pipe_cache[pbucket * 2U + 1U].pipe == pipe)) {
            pipe_seen = true;
         } else {
            uint32_t pslot = pbucket * 2U;
            if (caches->recorded_pipe_cache[pslot].valid_gen == cmd_buffer->cache_gen) {
               pslot = caches->recorded_pipe_cache[pbucket * 2U + 1U].valid_gen != cmd_buffer->cache_gen
                          ? (pbucket * 2U + 1U)
                          : (pbucket * 2U + (caches->recorded_pipe_cache_next++ & 1U));
            }
            caches->recorded_pipe_cache[pslot].pipe = pipe;
            caches->recorded_pipe_cache[pslot].valid_gen = cmd_buffer->cache_gen;
         }
      }
      if (!pipe_seen) {
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            pipe->graphics.vs_pds_primary.pvr_bo ? pipe->graphics.vs_pds_primary.pvr_bo->bo
                                                 : NULL);
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            pipe->graphics.fs_pds_primary.pvr_bo ? pipe->graphics.fs_pds_primary.pvr_bo->bo
                                                 : NULL);
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            coeff->pvr_bo ? coeff->pvr_bo->bo : NULL);
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            pipe->graphics.fs_tex_pds.pvr_bo ? pipe->graphics.fs_tex_pds.pvr_bo->bo
                                             : NULL);
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            pipe->graphics.vs_shader_bo ? pipe->graphics.vs_shader_bo->bo : NULL);
         pvr_volcanic_cmd_record_compute_bo(
            cmd_buffer,
            pipe->graphics.fs_shader_bo ? pipe->graphics.fs_shader_bo->bo : NULL);
      }
      cmd_buffer->last_recorded_gfx_pipeline = pipe;
   }
   const bool has_vs_pds =
      pipe && pipe->graphics.vs_pds_primary.pvr_bo != NULL;
   const uint32_t vs_vtxins =
      (pipe && pipe->graphics.vs_usc_vtxins > 0U)
         ? pipe->graphics.vs_usc_vtxins
         : 1U;
   uint32_t vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);
   uint32_t vs_pds_data_size =
      has_vs_pds ? DIV_ROUND_UP(4U + pipe->graphics.vs_pds_data_size_dw, 4U) : 1U;
   uint32_t vs_pds_temp_size =
      has_vs_pds ? DIV_ROUND_UP(pipe->graphics.vs_pds_temps, 2U) : 0U;
   pvr_dev_addr_t vs_pds_code_addr =
      has_vs_pds ? PVR_DEV_ADDR(pipe->graphics.vs_pds_primary.code_offset)
                 : PVR_DEV_ADDR(device->pds_volcanic_doutu_code.code_offset);
   pvr_dev_addr_t vs_pds_data_addr =
      has_vs_pds ? PVR_DEV_ADDR(pipe->graphics.vs_pds_primary.data_offset)
                 : PVR_DEV_ADDR(0U);

   /* Packet 55 §2: multi-VBO / per-attribute DDMAD vertex input PDS.
    * Build the per-attribute DMA list from pipe->graphics.vertex_attribs[]
    * (sorted by vi_start, coalescing adjacent attributes sharing the same
    * binding with contiguous byte offsets & vi slots up to 8 dwords). */
   if (pipe && has_vs_pds &&
       ((!pipe->graphics.has_gs && !pipe->graphics.is_tess &&
         pipe->graphics.vertex_attrib_count) ||
        pipe->graphics.vertex_pds_info.has_base_vertex ||
        pipe->graphics.vertex_pds_info.has_base_instance || pipe->graphics.vertex_pds_info.has_draw_id ||
        (instance && pipe->graphics.vertex_pds_info.has_instance_id)) &&
       !(bisect_vs_vdm_sync || bisect_vs_const4_no_doutw ||
         bisect_vs_full_no_doutw)) {
      struct pvr_volcanic_cmd_draw_caches *vbo_caches =
         pvr_volcanic_cmd_ensure_caches(cmd_buffer);
      const bool has_draw_id = pipe->graphics.vertex_pds_info.has_draw_id;
      if (likely(vbo_caches && cmd_buffer->cache_gen != 0U)) {
         const struct pvr_volcanic_last_vbo_pds *last = &vbo_caches->last_vbo_pds;
         if (last->valid_gen == cmd_buffer->cache_gen &&
             last->bindings_gen == cmd_buffer->draw.vertex_bindings_gen &&
             last->pipe == pipe &&
             last->raw_vtx_offset == vtx_offset &&
             last->raw_first_instance == first_instance &&
             last->instance == instance &&
             (!has_draw_id || (last->has_draw_id && last->draw_id == draw_id))) {
            vs_pds_code_addr = last->code_addr;
            vs_pds_data_addr = last->data_addr;
            vs_pds_data_size = last->data_size;
            vs_pds_temp_size = last->temp_size;
            vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);
            goto vbo_pds_done;
         }
      }
      /* Only key the PDS cache on vtx_offset/first_instance when the PDS
       * program actually depends on them (explicit base sysvals, split
       * instance_id, divisor != 1, or OOB zero-fill).
       */
      int64_t key_vtx_offset =
         pipe->graphics.vertex_pds_info.has_base_vertex ? vtx_offset : 0;
      uint32_t key_first_instance =
         (pipe->graphics.vertex_pds_info.has_base_instance ||
          (instance && pipe->graphics.vertex_pds_info.has_instance_id))
            ? first_instance
            : 0U;
      int8_t binding_map[PVR_VOLCANIC_MAX_VERTEX_BINDINGS];
      bool binding_map_valid = false;
      if (!pipe->graphics.has_gs && !pipe->graphics.is_tess &&
          pipe->graphics.vertex_attrib_count) {
         bool check_vtx = key_vtx_offset != vtx_offset && vtx_offset > 0;
         bool check_inst = key_first_instance != first_instance;
         if (check_vtx || check_inst) {
            const uint32_t inst_mask =
               pvr_volcanic_build_vertex_binding_map(pipe, binding_map);
            binding_map_valid = true;
            if (!inst_mask)
               check_inst = false;
            const uint32_t n_attribs = MIN2(pipe->graphics.vertex_attrib_count,
                                            PVR_VOLCANIC_MAX_VERTEX_ATTRIBS);
            for (uint32_t a = 0U; a < n_attribs && (check_vtx || check_inst); a++) {
               if (!pipe->graphics.vertex_attribs[a].vi_dwords)
                  continue;
               const uint32_t b = pipe->graphics.vertex_attribs[a].binding;
               if (b >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS ||
                   !(cmd_buffer->draw.vertex_bindings_mask & (1U << b)))
                  continue;
               const bool is_inst = (inst_mask & (1U << b)) != 0U;
               if (is_inst ? !check_inst : !check_vtx)
                  continue;
               const struct pvr_volcanic_vertex_binding_state *binding =
                  &cmd_buffer->draw.vertex_bindings[b];
               if (!binding->valid || !binding->dev_addr.addr)
                  continue;
               uint32_t stride = binding->stride;
               uint32_t divisor = 1U;
               const int8_t p = binding_map[b];
               if (p >= 0) {
                  if (!pipe->graphics.dynamic_stride)
                     stride = pipe->graphics.vertex_bindings[p].stride;
                  divisor = pipe->graphics.vertex_bindings[p].divisor;
               }
               const uint32_t attr_off = pipe->graphics.vertex_attribs[a].offset;
               if (is_inst) {
                  const int64_t oob_idx =
                     (int64_t)pvr_volcanic_instance_attribute_index(first_instance,
                                                                    instance,
                                                                    divisor);
                  if (divisor != 1U ||
                      pvr_volcanic_vertex_base_oob(binding->size, attr_off,
                                                   oob_idx, stride)) {
                     key_first_instance = first_instance;
                     check_inst = false;
                  }
               } else if (pvr_volcanic_vertex_base_oob(binding->size, attr_off,
                                                       vtx_offset, stride)) {
                  key_vtx_offset = vtx_offset;
                  check_vtx = false;
               }
            }
         }
      }
      /* Spread a pipeline's draws across buckets by all active vertex buffer
       * addresses, sizes, dynamic strides, bindings mask, base vertex offset,
       * base instance, instance flag, and draw_id so merged-VBO or multi-draw
       * sequences don't thrash a single 4-way bucket.
       */
      const bool dyn_stride = pipe->graphics.dynamic_stride;
      uint32_t vc_base = 0U;
      struct pvr_volcanic_vbo_pds_cache *vc = NULL;
      bool vbo_hit = false;
      if (vbo_caches) {
         uint32_t vb_mask = cmd_buffer->draw.vertex_bindings_mask;
         uint64_t h = (uint64_t)vb_mask * UINT64_C(0x9e3779b97f4a7c15);
         while (vb_mask) {
            const uint32_t b = u_bit_scan(&vb_mask);
            if (b < ARRAY_SIZE(cmd_buffer->draw.vertex_bindings)) {
               const struct pvr_volcanic_vertex_binding_state *vb =
                  &cmd_buffer->draw.vertex_bindings[b];
               h ^= (vb->dev_addr.addr >> 4) + (uint64_t)b;
               h *= UINT64_C(0x9e3779b97f4a7c15);
               h ^= vb->size;
               h *= UINT64_C(0xbf58476d1ce4e5b9);
               if (dyn_stride) {
                  h ^= vb->stride;
                  h *= UINT64_C(0x94d049bb133111eb);
               }
            }
         }
         h ^= (uint64_t)key_vtx_offset;
         h *= UINT64_C(0x9e3779b97f4a7c15);
         h ^= ((uint64_t)key_first_instance << 1) | (uint64_t)(instance != 0U);
         h *= UINT64_C(0xbf58476d1ce4e5b9);
         if (pipe->graphics.vertex_pds_info.has_draw_id) {
            h ^= (uint64_t)draw_id;
            h *= UINT64_C(0x94d049bb133111eb);
         }
         h ^= h >> 30;
         h *= UINT64_C(0xbf58476d1ce4e5b9);
         h ^= h >> 27;
         h *= UINT64_C(0x94d049bb133111eb);
         const uint32_t vb_hash = (uint32_t)(h ^ (h >> 31));
         const uint32_t vc_bucket =
            (pvr_volcanic_ptr_hash(pipe) ^ vb_hash) &
            (PVR_VOLCANIC_VBO_PDS_CACHE_BUCKETS - 1U);
         vc_base = vc_bucket * PVR_VOLCANIC_VBO_PDS_CACHE_WAYS;
         for (uint32_t w = 0U; w < PVR_VOLCANIC_VBO_PDS_CACHE_WAYS; w++) {
            struct pvr_volcanic_vbo_pds_cache *cand =
               &vbo_caches->vbo_pds_cache[vc_base + w];
            if (cand->valid_gen != cmd_buffer->cache_gen ||
                cand->pipe != pipe ||
                cand->bindings_mask != cmd_buffer->draw.vertex_bindings_mask ||
                cand->vtx_offset != key_vtx_offset ||
                cand->first_instance != key_first_instance ||
                cand->instance != instance ||
                (pipe->graphics.vertex_pds_info.has_draw_id && cand->draw_id != draw_id))
               continue;
            bool match = true;
            uint32_t m = cand->bindings_mask;
            while (m) {
               uint32_t b = u_bit_scan(&m);
               if (cand->binding_addrs[b] != cmd_buffer->draw.vertex_bindings[b].dev_addr.addr ||
                   cand->binding_sizes[b] != cmd_buffer->draw.vertex_bindings[b].size ||
                   (dyn_stride &&
                    cand->binding_strides[b] != cmd_buffer->draw.vertex_bindings[b].stride)) {
                  match = false;
                  break;
               }
            }
            if (match) {
               vc = cand;
               vbo_hit = true;
               break;
            }
         }
      }
      if (vbo_hit) {
         vs_pds_code_addr = vc->code_addr;
         vs_pds_data_addr = vc->data_addr;
         vs_pds_data_size = vc->data_size;
         vs_pds_temp_size = vc->temp_size;
         vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);
      } else {
      struct pvr_volcanic_compute_pds_prog vbo_prog;
      uint32_t vbo_data_offset = 0U;
      uint32_t vbo_code_offset = 0U;
      const bool span_in_bounds =
         pipe->graphics.vertex_span.bytes &&
         (vtx_offset < 0 ||
          ((cmd_buffer->draw.vertex_bindings_mask &
            BITFIELD_BIT(pipe->graphics.vertex_span.binding)) &&
           !pvr_volcanic_vertex_base_oob(
              cmd_buffer->draw.vertex_bindings[pipe->graphics.vertex_span.binding].size,
              pipe->graphics.vertex_span.offset,
              vtx_offset,
              pipe->graphics.vertex_span.data[1])));
      if (span_in_bounds &&
          pvr_volcanic_patch_vertex_span(&pipe->graphics.vertex_span,
                                         cmd_buffer->draw.vertex_bindings,
                                         cmd_buffer->draw.vertex_bindings_mask,
                                         0,
                                         &vbo_prog))
         goto upload_vbo;

      /* Gather attributes with a bound, valid vertex buffer. */
      struct pvr_volcanic_vbo_attr {
         uint32_t vi_start;
         uint32_t vi_dwords;
         uint32_t binding;
         uint32_t offset;
         uint32_t stride;
         bool instanced;
         bool zero_fill;
         uint64_t base;
      };
      struct pvr_volcanic_vbo_attr attrs[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
      uint32_t n_attrs = 0U;
      if (!binding_map_valid)
         pvr_volcanic_build_vertex_binding_map(pipe, binding_map);
      for (uint32_t a = 0U; a < pipe->graphics.vertex_attrib_count; a++) {
         if (pipe->graphics.vertex_attribs[a].vi_dwords == 0U)
            continue;
         const uint32_t b = pipe->graphics.vertex_attribs[a].binding;
         if (b >= PVR_VOLCANIC_MAX_VERTEX_BINDINGS)
            continue;
         if (!(cmd_buffer->draw.vertex_bindings_mask & (1U << b)))
            continue;
         if (!cmd_buffer->draw.vertex_bindings[b].valid ||
             cmd_buffer->draw.vertex_bindings[b].dev_addr.addr == 0ULL)
            continue;
         uint32_t stride = cmd_buffer->draw.vertex_bindings[b].stride;
         bool is_inst = false;
         uint32_t divisor = 1;
         const int8_t p = binding_map[b];
         if (p >= 0) {
            if (!pipe->graphics.dynamic_stride)
               stride = pipe->graphics.vertex_bindings[p].stride;
            divisor = pipe->graphics.vertex_bindings[p].divisor;
            is_inst = pipe->graphics.vertex_bindings[p].input_rate ==
                      VK_VERTEX_INPUT_RATE_INSTANCE;
         }
         attrs[n_attrs].vi_start =
            pipe->graphics.vertex_attribs[a].vi_start;
         attrs[n_attrs].vi_dwords =
            pipe->graphics.vertex_attribs[a].vi_dwords;
         attrs[n_attrs].binding = b;
         attrs[n_attrs].offset = pipe->graphics.vertex_attribs[a].offset;
         attrs[n_attrs].stride = is_inst && divisor != 1 ? 0 : stride;
         attrs[n_attrs].instanced = is_inst;
         const int64_t oob_index = is_inst
            ? (int64_t)pvr_volcanic_instance_attribute_index(first_instance, instance, divisor)
            : vtx_offset;
         const int64_t ddmad_index = is_inst
            ? (divisor != 1
                  ? oob_index
                  : (int64_t)instance)
            : 0;
         const struct pvr_volcanic_vertex_binding_state *binding =
            &cmd_buffer->draw.vertex_bindings[b];
         const uint32_t offset = attrs[n_attrs].offset;
         attrs[n_attrs].zero_fill =
            pvr_volcanic_vertex_base_oob(binding->size, offset, oob_index, stride);
         if (attrs[n_attrs].zero_fill) {
            /* No dynamic vertex or instance index can bring this fetch
             * back in bounds. Keep the DMA on the device's zero page.
             */
            attrs[n_attrs].base = device->null_state.zero_bo->vma->dev_addr.addr;
            attrs[n_attrs].stride = 0;
         } else {
            attrs[n_attrs].base = binding->dev_addr.addr + offset + (uint64_t)ddmad_index * stride;
         }
         n_attrs++;
      }
      /* Sort by vi_start (insertion sort, tiny N). */
      for (uint32_t i = 1U; i < n_attrs; i++) {
         const struct pvr_volcanic_vbo_attr key = attrs[i];
         uint32_t j = i;
         while (j > 0U && attrs[j - 1U].vi_start > key.vi_start) {
            attrs[j] = attrs[j - 1U];
            j--;
         }
         attrs[j] = key;
      }
      /* Coalesce adjacent attributes sharing a binding with contiguous byte
       * offsets & vi slots up to 8 dwords; split spans >8 dwords. */
      struct pvr_volcanic_vertex_vbo_dma dmas[PVR_VOLCANIC_MAX_VERTEX_ATTRIBS];
      uint32_t dma_count = 0U;
      for (uint32_t i = 0U; i < n_attrs;) {
         uint32_t run_dwords = attrs[i].vi_dwords;
         uint32_t j = i + 1U;
         while (j < n_attrs) {
            if (attrs[j].binding != attrs[i].binding ||
                attrs[j].zero_fill != attrs[i].zero_fill)
               break;
            /* contiguous: byte offset continues exactly, vi continues. */
            const uint32_t prev_end_byte =
               attrs[j - 1U].offset + attrs[j - 1U].vi_dwords * 4U;
            if (attrs[j].offset != prev_end_byte)
               break;
            if (attrs[j].vi_start !=
                attrs[i].vi_start + run_dwords)
               break;
            if (run_dwords + attrs[j].vi_dwords > 8U)
               break;
            run_dwords += attrs[j].vi_dwords;
            j++;
         }
         dmas[dma_count++] = (struct pvr_volcanic_vertex_vbo_dma){
            .buffer_addr = PVR_DEV_ADDR(attrs[i].base),
            .stride = attrs[i].stride,
            .copy_dwords = run_dwords,
            .dst_vi_offset = attrs[i].vi_start,
            .instanced = attrs[i].instanced,
         };
         i = j;
      }

      struct pvr_volcanic_vertex_pds_info pds_info = pipe->graphics.vertex_pds_info;
      pds_info.instance_id = instance ? first_instance + instance : 0U;
      pds_info.draw_id = draw_id;
      pvr_volcanic_emit_vertex_pds_vbo_multi(
         &device->pdevice->dev_info,
         dmas,
         dma_count,
         &pds_info,
         (uint32_t)vtx_offset,
         first_instance,
         &vbo_prog);
upload_vbo:
      if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                       vbo_prog.data,
                                       vbo_prog.data_size_dw,
                                       vbo_prog.code,
                                       vbo_prog.code_size_dw,
                                       &vbo_data_offset,
                                       &vbo_code_offset))
         return;
      if (PVR_IS_DEBUG_SET(DUMP_CONTROL_STREAM)) {
         fprintf(stderr,
                 "[pvr-volcanic] vbo_pds_multi: (data %udw code %udw) data:",
                 vbo_prog.data_size_dw,
                 vbo_prog.code_size_dw);
         for (uint32_t dw = 0U; dw < vbo_prog.data_size_dw; dw++)
            fprintf(stderr, " %08x", vbo_prog.data[dw]);
         fprintf(stderr, " code:");
         for (uint32_t dw = 0U; dw < vbo_prog.code_size_dw; dw++)
            fprintf(stderr, " %08x", vbo_prog.code[dw]);
         fprintf(stderr, "\n");
      }
      vs_pds_code_addr = PVR_DEV_ADDR(vbo_code_offset);
      vs_pds_data_addr = PVR_DEV_ADDR(vbo_data_offset);
      vs_pds_data_size = DIV_ROUND_UP(4U + vbo_prog.data_size_dw, 4U);
      vs_pds_temp_size = 1U;
      vs_usc_unified_size = DIV_ROUND_UP(vs_vtxins, 2U);

      if (vbo_caches) {
         uint32_t vc_slot = vc_base;
         bool found_free = false;
         for (uint32_t w = 0U; w < PVR_VOLCANIC_VBO_PDS_CACHE_WAYS; w++) {
            if (vbo_caches->vbo_pds_cache[vc_base + w].valid_gen != cmd_buffer->cache_gen) {
               vc_slot = vc_base + w;
               found_free = true;
               break;
            }
         }
         if (!found_free) {
            vc_slot = vc_base + (vbo_caches->vbo_pds_cache_next++ &
                                 (PVR_VOLCANIC_VBO_PDS_CACHE_WAYS - 1U));
         }
         vc = &vbo_caches->vbo_pds_cache[vc_slot];
         vc->valid_gen = cmd_buffer->cache_gen;
         vc->pipe = pipe;
         vc->bindings_mask = cmd_buffer->draw.vertex_bindings_mask;
         uint32_t m = vc->bindings_mask;
         while (m) {
            uint32_t b = u_bit_scan(&m);
            vc->binding_addrs[b] = cmd_buffer->draw.vertex_bindings[b].dev_addr.addr;
            vc->binding_sizes[b] = cmd_buffer->draw.vertex_bindings[b].size;
            vc->binding_strides[b] = cmd_buffer->draw.vertex_bindings[b].stride;
         }
         vc->vtx_offset = key_vtx_offset;
         vc->first_instance = key_first_instance;
         vc->instance = instance;
         vc->draw_id = draw_id;
         vc->code_addr = vs_pds_code_addr;
         vc->data_addr = vs_pds_data_addr;
         vc->data_size = vs_pds_data_size;
         vc->temp_size = vs_pds_temp_size;
      }
      }
      if (likely(vbo_caches && cmd_buffer->cache_gen != 0U)) {
         vbo_caches->last_vbo_pds = (struct pvr_volcanic_last_vbo_pds){
            .valid_gen = cmd_buffer->cache_gen,
            .bindings_gen = cmd_buffer->draw.vertex_bindings_gen,
            .pipe = pipe,
            .raw_vtx_offset = vtx_offset,
            .raw_first_instance = first_instance,
            .instance = instance,
            .draw_id = draw_id,
            .has_draw_id = has_draw_id,
            .code_addr = vs_pds_code_addr,
            .data_addr = vs_pds_data_addr,
            .data_size = vs_pds_data_size,
            .temp_size = vs_pds_temp_size,
         };
      }
vbo_pds_done:;
   }

   /* Strictly opt-in VS micro-bisect overrides (NO-OP when env var unset). */
   if (bisect_vs_vdm_sync || bisect_vs_const4_no_doutw || bisect_vs_full_no_doutw) {
      pvr_dev_addr_t ov_usc_exec_off = PVR_DEV_ADDR(0ULL);
      uint32_t ov_temps = 0U;
      if (bisect_vs_vdm_sync) {
         ov_usc_exec_off = PVR_DEV_ADDR(0ULL);
         ov_temps = 0U;
         vs_usc_unified_size = 0U;
      } else if (bisect_vs_const4_no_doutw) {
         uint32_t c4_usc[16] = { 0 };
         uint32_t n = 0U;
         uint32_t w[4];
         unsigned len;
         /* FOP.FMOV sl0, sc0 (0.0f) */
         len = pco_volcanic_encode_fop(&(struct pco_volcanic_fop){
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
         }, w);
         assert(len > 0U && n + len <= ARRAY_SIZE(c4_usc));
         memcpy(&c4_usc[n], w, len * sizeof(uint32_t));
         n += len;
         for (uint16_t slot = 0U; slot < 3U; slot++) {
            len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
               .op = PCO_VOLCANIC_EMI_UVSW_WRITE,
               .cc = PCO_VOLCANIC_CC_EXEC_MASK,
               .sf = PCO_VOLCANIC_SF_1,
               .fence_set = 0U,
               .fence_wait = 0U,
               .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, slot),
               .src1 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 0U),
               .dst = pco_vreg_none(),
            }, w);
            assert(len == 1U && n + len <= ARRAY_SIZE(c4_usc));
            c4_usc[n++] = w[0];
         }
         /* FOP.FMOV sl1, sc1 (1.0f) */
         len = pco_volcanic_encode_fop(&(struct pco_volcanic_fop){
            .op = PCO_VOLCANIC_FOP_FMOV,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_NONE,
            .dst0 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 1U),
            .dst1 = pco_vreg_none(),
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SC, 0U),
            .src2 = pco_vreg(PCO_VOLCANIC_BANK_SC, 1U),
         }, w);
         assert(len > 0U && n + len <= ARRAY_SIZE(c4_usc));
         memcpy(&c4_usc[n], w, len * sizeof(uint32_t));
         n += len;
         /* EMI op=20 IMM(3) <- sl1 (cc=EXEC_MASK, sf=1, fset=1, fw=1) */
         len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
            .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
            .cc = PCO_VOLCANIC_CC_EXEC_MASK,
            .sf = PCO_VOLCANIC_SF_1,
            .fence_set = 1U,
            .fence_wait = 1U,
            .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, 3U),
            .src1 = pco_vreg(PCO_VOLCANIC_BANK_SLOT, 1U),
            .dst = pco_vreg_none(),
         }, w);
         assert(len == 1U && n + len <= ARRAY_SIZE(c4_usc));
         c4_usc[n++] = w[0];
         c4_usc[n++] = 0x8000031cU; /* CTRL.END fw=0 */

         const uint32_t cache_line_size =
            pvr_get_slc_cache_line_size(&device->pdevice->dev_info);
         struct pvr_suballoc_bo *c4_bo = NULL;
         VkResult res = pvr_gpu_upload_usc(device,
                                           c4_usc,
                                           n * sizeof(uint32_t),
                                           cache_line_size,
                                           &c4_bo);
         if (res != VK_SUCCESS) {
            cmd_buffer->status = res;
            return;
         }
         list_addtail(&c4_bo->link, &cmd_buffer->suballoc_bo_list);
         ov_usc_exec_off = PVR_DEV_ADDR(
            c4_bo->dev_addr.addr - device->heaps.usc_heap->base_addr.addr);
         ov_temps = 0U;
         vs_usc_unified_size = 0U;
      } else if (pipe && pipe->graphics.vs_shader_bo) {
         ov_usc_exec_off = PVR_DEV_ADDR(
            (pipe->graphics.vs_shader_bo->dev_addr.addr -
             device->heaps.usc_heap->base_addr.addr) +
            pipe->graphics.vs_entry_offset);
         ov_temps = pipe->graphics.vs_usc_temps;
      }

      struct pvr_volcanic_compute_pds_prog ov_pds = { 0 };
      pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                     ov_usc_exec_off,
                                     ov_temps,
                                     false,
                                     &ov_pds);
      struct pvr_pds_upload ov_up = { 0 };
      VkResult res = pvr_gpu_upload_pds(device,
                                        ov_pds.data,
                                        ov_pds.data_size_dw,
                                        16U,
                                        NULL,
                                        0U,
                                        0U,
                                        16U,
                                        &ov_up);
      if (res != VK_SUCCESS) {
         cmd_buffer->status = res;
         return;
      }
      list_addtail(&ov_up.pvr_bo->link, &cmd_buffer->suballoc_bo_list);
      vs_pds_code_addr = PVR_DEV_ADDR(device->pds_volcanic_doutu_code.code_offset);
      vs_pds_data_addr = PVR_DEV_ADDR(ov_up.data_offset);
      vs_pds_data_size = 1U;
      vs_pds_temp_size = 0U;
   }

   uint64_t vs_qws[3];
   bool emit_shader = !(bisect_ppp_only || bisect_scissor_ppp);
   const bool vs_qws_hit =
      likely(!g4a2_bisect) &&
      sub_cmd->last_vs_qws_valid &&
      sub_cmd->last_vs_pipe == pipe &&
      sub_cmd->last_vs_vtxins == vs_vtxins &&
      sub_cmd->last_vs_vtxouts == vs_vtxouts &&
      sub_cmd->last_vs_flat_vertex == flat_vertex &&
      sub_cmd->last_vs_pds_data_size == vs_pds_data_size &&
      sub_cmd->last_vs_pds_temp_size == vs_pds_temp_size &&
      sub_cmd->last_vs_pds_code_addr == vs_pds_code_addr.addr &&
      sub_cmd->last_vs_pds_data_addr == vs_pds_data_addr.addr;
   if (vs_qws_hit) {
      emit_shader = false;
   } else {
      const uint32_t vs_in_flight =
         pvr_volcanic_vs_max_vertices_in_flight(vs_vtxouts);
      const struct pvr_volcanic_dce_shader_info vs_info = {
         .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
         .present = true,
         .max_instances = MIN2(vs_in_flight, 64U),
         .flatshade_ctrl = flat_vertex,
         .vertex_output_stride = 1U,
         .output_size = vs_vtxouts,
         .input_size = vs_vtxins,
         .cam_vertex_count = bisect_no_so_cam ? 32U : 0U,
         /* 7 bits, 0 means 128. */
         .cam_size = (bisect_no_so_cam ? 64U : vs_in_flight) & 0x7fU,
         .usc_unified_size = vs_usc_unified_size,
         .pds_data_size = vs_pds_data_size,
         .pds_temp_size = vs_pds_temp_size,
         .pds_code_addr = vs_pds_code_addr,
         .pds_data_addr = vs_pds_data_addr,
      };
      pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);
      if (emit_shader && sub_cmd->last_vs_qws_valid &&
          sub_cmd->last_vs_qws[0] == vs_qws[0] &&
          sub_cmd->last_vs_qws[1] == vs_qws[1] &&
          sub_cmd->last_vs_qws[2] == vs_qws[2]) {
         emit_shader = false;
      }
   }

   /* Packet 55 §1: VS SH DDM_SECONDARY packet (before primary VERTEX). */
   uint64_t vs_sh_qws[3];
   bool emit_vs_sh = false;
   pvr_dev_addr_t vs_sh_code = PVR_DEV_ADDR(0U);
   pvr_dev_addr_t vs_sh_data = PVR_DEV_ADDR(0U);
   uint32_t vs_sh_data_dw = 0U;
   if (pipe && pipe->graphics.vs_usc_shareds > 0U) {
      if (!pvr_volcanic_build_stage_sh_pds(cmd_buffer,
                                           sub_cmd->view_index,
                                           pipe,
                                           NULL,
                                           0U,
                                           NULL,
                                           &vs_sh_code,
                                           &vs_sh_data,
                                           &vs_sh_data_dw))
         return;
      const bool vs_sh_hit =
         likely(!g4a2_bisect) &&
         sub_cmd->last_vs_sh_valid &&
         sub_cmd->last_vs_sh_pipe == pipe &&
         sub_cmd->last_vs_sh_code == vs_sh_code.addr &&
         sub_cmd->last_vs_sh_data == vs_sh_data.addr &&
         sub_cmd->last_vs_sh_data_dw == vs_sh_data_dw;
      if (!vs_sh_hit) {
         /* Volcanic DCE stage=4 BIT(50) (stage_aux_flag) selects VS secondary (0,
          * 0x0480_0000_0800_0000) vs DDM/TES/GS secondary (1, 0x0484_0000_0800_0000).
          * Vertex shaders without tess/GS MUST use stage_aux_flag = false so DOUTD
          * loads VS Common Store instead of routing to DDM/GS. */
         const struct pvr_volcanic_dce_shader_info ddm_info = {
            .stage = VOLCANIC_DCE_SHADER_STAGE_DDM_SECONDARY,
            .stage_aux_flag = false,
            .present = false,
            .vertex_output_stride = 1U,
            .usc_common_size = MAX2(
               DIV_ROUND_UP(PVR_DW_TO_BYTES(pipe->graphics.vs_usc_shareds),
                            VOLCANIC_DCE_SHADER_STATE1_USC_COMMON_SIZE_UNIT_SIZE),
               2U),
            .pds_data_size = DIV_ROUND_UP(vs_sh_data_dw, 4U),
            .pds_temp_size = 0U,
            .pds_code_addr = vs_sh_code,
            .pds_data_addr = vs_sh_data,
         };
         pvr_volcanic_pack_dce_shader_state(&ddm_info, vs_sh_qws);
         emit_vs_sh = !(bisect_ppp_only || bisect_scissor_ppp);
         if (emit_vs_sh && sub_cmd->last_vs_sh_valid &&
             sub_cmd->last_vs_sh_qws[0] == vs_sh_qws[0] &&
             sub_cmd->last_vs_sh_qws[1] == vs_sh_qws[1] &&
             sub_cmd->last_vs_sh_qws[2] == vs_sh_qws[2]) {
            emit_vs_sh = false;
         }
      }
   }

   const bool use_cut_index =
      indexed && primitive_restart && !cmd_buffer->draw.is_tess_ibo;
   uint64_t draw_qws[5] = { 0 };
   const bool hw_multi =
      hw_indirect && (hw_indirect->draw_count > 1U || hw_indirect->has_count_buffer);
   const bool hw_count = hw_indirect && hw_indirect->has_count_buffer;
   const struct pvr_volcanic_dce_draw_info dinfo = {
      .cut_index_enable = use_cut_index,
      .cut_index = use_cut_index
                      ? pvr_volcanic_restart_index(cmd_buffer->draw.index_type) : 0,
      .primitive_topology = pvr_volcanic_dce_topology(topology),
      .generate_prim_id = generate_prim_id,
      .degen_cull_enable = true,
      .indirect_count_present = hw_count,
      .multi_draw_present = hw_multi,
      .arg_desc_count = arg_desc_count,
      .arg_desc_addr = arg_desc_addr,
      .split_count = 0xfcU,
      .draw_data_addr = draw_data_addr,
      .indirect_count_addr = hw_count ? hw_indirect->count_addr : PVR_DEV_ADDR(0U),
      .draw_stride_bytes = hw_multi ? hw_indirect->stride_bytes : 0U,
      .max_draw_count = hw_multi ? hw_indirect->draw_count : 0U,
   };
   const uint32_t draw_qw_count = pvr_volcanic_pack_dce_draw(&dinfo, draw_qws);

   /* 4. Emit 64-bit QWORD DCE packets in Volcanic hardware order:
    *    SCISSOR(USER) -> SCISSOR(VIEWPORT_CLIP) -> SAMPLE_MASK ->
    *    [DEPTH_BIAS] -> SCISSOR_DBIAS_EMIT -> PPP_UPDATE -> SHADER -> DRAW.
    *    All scissor rects and viewport clips were computed above.
    */
   const bool emit_draw =
      !(bisect_ppp_only || bisect_scissor_ppp || bisect_shader_no_draw);
   const uint32_t total_qws =
      (emit_scissor ? (2U + 2U * effective_vp_count + 1U + (depth_bias_enable ? 2U : 0U) + 1U) : 0U) +
      (emit_ppp ? 1U : 0U) +
      (emit_shader ? 3U : 0U) + (emit_vs_sh ? 3U : 0U) +
      (emit_draw ? draw_qw_count : 0U);
   pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
   uint64_t *dst =
      pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
   if (dst) {
      uint32_t q = 0U;
      if (emit_scissor) {
         dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
            effective_vp_count, VOLCANIC_DCE_SCISSOR_TABLE_USER);
         for (uint32_t v = 0U; v < effective_vp_count; v++)
            dst[q++] = sc_rects[v];
         dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
            effective_vp_count, VOLCANIC_DCE_SCISSOR_TABLE_VIEWPORT_CLIP);
         for (uint32_t v = 0U; v < effective_vp_count; v++)
            dst[q++] = vp_rects[v];
         dst[q++] = pvr_volcanic_pack_dce_sample_mask(cur_sample_mask);
         if (depth_bias_enable) {
            pvr_volcanic_pack_dce_depth_bias(db_const, db_slope, db_clamp, &dst[q]);
            q += 2U;
         }
         sub_cmd->last_dce_sc_valid = true;
         sub_cmd->last_sc_vp_count = effective_vp_count;
         memcpy(sub_cmd->last_sc_rects, sc_rects, rect_bytes);
         memcpy(sub_cmd->last_vp_rects, vp_rects, rect_bytes);
         sub_cmd->last_sample_mask = cur_sample_mask;
         sub_cmd->last_db_enable = depth_bias_enable;
         sub_cmd->last_db_const = db_const;
         sub_cmd->last_db_slope = db_slope;
         sub_cmd->last_db_clamp = db_clamp;
      }
      /* Emit VS secondary (0x0480) before SCISSOR_DBIAS_EMIT / PPP_UPDATE /
       * VERTEX, matching shipping Volcanic DCE packet ordering. */
      if (emit_vs_sh) {
         memcpy(&dst[q], vs_sh_qws, sizeof(vs_sh_qws));
         q += 3U;
         memcpy(sub_cmd->last_vs_sh_qws, vs_sh_qws, sizeof(vs_sh_qws));
         sub_cmd->last_vs_sh_valid = true;
         if (likely(!g4a2_bisect)) {
            sub_cmd->last_vs_sh_pipe = pipe;
            sub_cmd->last_vs_sh_code = vs_sh_code.addr;
            sub_cmd->last_vs_sh_data = vs_sh_data.addr;
            sub_cmd->last_vs_sh_data_dw = vs_sh_data_dw;
         }
      }
      if (emit_scissor) {
         dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(
            effective_vp_count, true, true);
         sub_cmd->scissor_emit_count += effective_vp_count;
      }
      if (emit_ppp) {
         dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(ppp_addr,
                                                           emit_ppp_count);
         sub_cmd->ppp_state_count++;
      }
      if (emit_shader) {
         memcpy(&dst[q], vs_qws, sizeof(vs_qws));
         q += 3U;
         memcpy(sub_cmd->last_vs_qws, vs_qws, sizeof(vs_qws));
         sub_cmd->last_vs_qws_valid = true;
         if (likely(!g4a2_bisect)) {
            sub_cmd->last_vs_pipe = pipe;
            sub_cmd->last_vs_vtxins = vs_vtxins;
            sub_cmd->last_vs_vtxouts = vs_vtxouts;
            sub_cmd->last_vs_flat_vertex = flat_vertex;
            sub_cmd->last_vs_pds_data_size = vs_pds_data_size;
            sub_cmd->last_vs_pds_temp_size = vs_pds_temp_size;
            sub_cmd->last_vs_pds_code_addr = vs_pds_code_addr.addr;
            sub_cmd->last_vs_pds_data_addr = vs_pds_data_addr.addr;
         }
      }
      if (emit_draw) {
         memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
         q += draw_qw_count;
      }
      assert(q == total_qws);

      if (!ppp_base_hit && likely(!g4a2_bisect && pipe != NULL) &&
          sub_cmd->last_ppp_valid && sub_cmd->last_dce_sc_valid) {
         const struct VOLCANIC_TA_STATE_HEADER hdr =
            pvr_csb_unpack(sub_cmd->last_ppp_words, TA_STATE_HEADER);
         const uint32_t pds_idx =
            3U + hdr.pres_ispctl_fb + hdr.pres_ispctl_ba + hdr.pres_ispctl_bb;
         uint32_t dhdr_word = 0U;
         pvr_csb_pack (&dhdr_word, TA_STATE_HEADER, dhdr) {
            dhdr.pres_pds_data_addr = hdr.pres_pds_data_addr;
            dhdr.pres_pds_shader_table_fsr = true;
         }
         sub_cmd->last_ppp_pds_idx = (uint8_t)pds_idx;
         sub_cmd->last_ppp_delta_hdr = dhdr_word;
         sub_cmd->last_ppp_pipe = pipe;
         sub_cmd->last_ppp_fb_w = fb_w;
         sub_cmd->last_ppp_fb_h = fb_h;
         sub_cmd->last_ppp_gs_viewport = eff_gs_vp;
         sub_cmd->last_ppp_has_ds = has_ds_attachment;
         sub_cmd->last_ppp_occ_pool = cmd_buffer->draw.occlusion_pool;
         sub_cmd->last_ppp_occ_query = cmd_buffer->draw.occlusion_query;
         sub_cmd->last_ppp_has_fs_pds = has_fs_pds;
         sub_cmd->last_ppp_fs_pds_blob_off = fs_pds_blob_off.addr;
         sub_cmd->last_ppp_fs_tex_pds_code = fs_tex_pds_code_off.addr;
         sub_cmd->last_ppp_fs_tex_pds_data = fs_tex_pds_data_off.addr;
         sub_cmd->last_ppp_fs_tex_pds_dw = fs_tex_pds_data_dw;
         sub_cmd->last_ppp_fs_coeff_off = fs_coeff_off.addr;
         sub_cmd->last_ppp_fs_usc_bytes = fs_usc_bytes;
         sub_cmd->last_ppp_cache_valid = true;
         vk_dynamic_graphics_state_clear_dirty(&cmd_buffer->vk.dynamic_graphics_state);
      } else if (ppp_fast_delta) {
         sub_cmd->last_ppp_words[sub_cmd->last_ppp_pds_idx] = fast_delta_word;
         sub_cmd->last_ppp_fs_tex_pds_data = fs_tex_pds_data_off.addr;
      }

      if (unlikely(pipe && pipe->graphics.prof_geom_hash != 0U)) {
         for (uint32_t i = sub_cmd->draw_count ? 1U : 0U; i < 2U; i++) {
            sub_cmd->prof_geom_hash[i] = pipe->graphics.prof_geom_hash;
            sub_cmd->prof_frag_hash[i] = pipe->graphics.prof_frag_hash;
         }
         sub_cmd->prof_tess |= pipe->graphics.is_tess;
      }
      sub_cmd->draw_count++;
      /* Barriers for indirect arguments always wait. Still fail closed if the
       * barrier doesn't name that access.
       */
      pvr_volcanic_sub_cmd_check_draw_geom_hazard(
         cmd_buffer, sub_cmd, pipe, hw_indirect && !hw_indirect->driver_internal);
      if (pipe && (pipe->graphics.fs_writes_memory || pipe->graphics.vs_writes_memory))
         sub_cmd->has_mem_write = true;
   } else {
      cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
   }
   pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
}

bool
pvr_volcanic_ds_zls_format(VkFormat format, uint32_t *zformat_out)
{
   switch (format) {
   case VK_FORMAT_D32_SFLOAT:
   case VK_FORMAT_S8_UINT:
      *zformat_out = VOLCANIC_CR_ZLS_FORMAT_F32Z;
      return true;
   case VK_FORMAT_D24_UNORM_S8_UINT:
   case VK_FORMAT_X8_D24_UNORM_PACK32:
      *zformat_out = VOLCANIC_CR_ZLS_FORMAT_D24S8;
      return true;
   case VK_FORMAT_D16_UNORM:
      *zformat_out = VOLCANIC_CR_ZLS_FORMAT_U16;
      return true;
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      *zformat_out = VOLCANIC_CR_ZLS_FORMAT_EXT;
      return true;
   default:
      return false;
   }
}

static void
pvr_volcanic_set_zls_bases(struct pvr_volcanic_sub_cmd *sub_cmd,
                           bool depth,
                           bool stencil)
{
   /* Packed stencil loads use the Z base even when ZLOADEN is clear.
    * Keep the address and array stride without enabling depth traffic.
    */
   const bool needs_z_base = depth || (stencil && sub_cmd->zls_packed_ds);
   sub_cmd->isp_zload_store_base =
      needs_z_base ? sub_cmd->zls_ds_addr : PVR_DEV_ADDR_INVALID;
   sub_cmd->zls_stride = needs_z_base ? sub_cmd->zls_array_pitch : 0U;
   sub_cmd->isp_stencil_load_store_base =
      stencil ? sub_cmd->sls_ds_addr : PVR_DEV_ADDR_INVALID;
   sub_cmd->sls_stride = stencil ? sub_cmd->sls_array_pitch : 0U;
}

/* Return the load-op aspects that need a scissored clear at render start. */
static VkImageAspectFlags
pvr_volcanic_setup_sub_cmd_zls(struct pvr_volcanic_sub_cmd *sub_cmd,
                               const struct pvr_image_view *ds_view)
{
   sub_cmd->zls_configured = false;
   sub_cmd->zls_packed_ds = false;
   sub_cmd->zls_has_depth = sub_cmd->has_depth_buffer || sub_cmd->depth_clear;
   sub_cmd->zls_has_stencil = sub_cmd->has_stencil_buffer || sub_cmd->stencil_clear;
   sub_cmd->zls_ds_addr = PVR_DEV_ADDR_INVALID;
   sub_cmd->zls_array_pitch = 0U;
   sub_cmd->sls_ds_addr = PVR_DEV_ADDR_INVALID;
   sub_cmd->sls_array_pitch = 0U;
   sub_cmd->isp_zlsctl = 0ULL;
   memset(sub_cmd->zls_words, 0, sizeof(sub_cmd->zls_words));
   sub_cmd->pr_isp_zlsctl = 0ULL;
   memset(sub_cmd->pr_zls_words, 0, sizeof(sub_cmd->pr_zls_words));
   pvr_volcanic_set_zls_bases(sub_cmd, false, false);

   if (!ds_view)
      return 0;

   const struct pvr_image *ds_img = pvr_image_view_get_image(ds_view);
   if (!ds_img || !ds_img->dev_addr.addr)
      return 0;

   /* Split D32S8 stores depth (F32) and stencil (U8) as independent FBCDC
    * planes with separate base addresses, using the shared F32Z ZLS format.
    */
   const bool split_ds = ds_img->fbcdc.split_ds;
   const VkFormat ds_fmt = split_ds ? VK_FORMAT_D32_SFLOAT : ds_view->vk.format;
   uint32_t zformat = 0U;
   if (!pvr_volcanic_ds_zls_format(ds_fmt, &zformat))
      return 0;

   const VkExtent3D extent = ds_view->vk.extent;
   const VkRect2D area = sub_cmd->render_area;
   int64_t x0 = MAX2(area.offset.x, 0);
   int64_t y0 = MAX2(area.offset.y, 0);
   int64_t x1 = MIN2(extent.width, (int64_t)area.offset.x + area.extent.width);
   int64_t y1 = MIN2(extent.height, (int64_t)area.offset.y + area.extent.height);
   if (x1 <= x0 || y1 <= y0)
      return 0;

   /* Compressed ZLS operates on whole blocks, whose size depends on the format.
    * Load the intersecting blocks so stores preserve pixels outside the render
    * area. Only the clear draw uses the exact rect.
    */
   VkImageAspectFlags clear = 0;
   if (pvr_volcanic_fbcdc_needs_clear_draw(&ds_img->fbcdc, extent, area)) {
      const unsigned block_w = ds_img->fbcdc.store_w;
      const unsigned block_h = ds_img->fbcdc.store_h;
      x0 &= ~(int64_t)(block_w - 1U);
      y0 &= ~(int64_t)(block_h - 1U);
      const uint32_t zls_w = ds_img->fbcdc.pad_w ? ds_img->fbcdc.pad_w
                                                : extent.width;
      const uint32_t zls_h = ds_img->fbcdc.pad_h ? ds_img->fbcdc.pad_h
                                                : extent.height;
      x1 = MIN2(ALIGN_POT(x1, block_w), zls_w);
      y1 = MIN2(ALIGN_POT(y1, block_h), zls_h);
      if (sub_cmd->depth_clear)
         clear |= VK_IMAGE_ASPECT_DEPTH_BIT;
      if (sub_cmd->stencil_clear)
         clear |= VK_IMAGE_ASPECT_STENCIL_BIT;
      sub_cmd->depth_clear = sub_cmd->stencil_clear = false;
      sub_cmd->depth_dont_care = sub_cmd->stencil_dont_care = false;
      sub_cmd->depth_load = sub_cmd->has_depth_buffer;
      sub_cmd->stencil_load = sub_cmd->has_stencil_buffer;
   } else if (ds_img->fbcdc.bound && ds_img->fbcdc.pad_w &&
              ds_img->fbcdc.pad_h) {
      if (x1 == (int64_t)extent.width)
         x1 = ds_img->fbcdc.pad_w;
      if (y1 == (int64_t)extent.height)
         y1 = ds_img->fbcdc.pad_h;
   }
   if (ds_img->fbcdc.bound) {
      sub_cmd->load_tile_clip_align_x =
         MAX2(sub_cmd->load_tile_clip_align_x, (uint16_t)ds_img->fbcdc.store_w);
      sub_cmd->load_tile_clip_align_y =
         MAX2(sub_cmd->load_tile_clip_align_y, (uint16_t)ds_img->fbcdc.store_h);
   }

   const bool packed_ds =
      vk_format_has_depth(ds_fmt) && vk_format_has_stencil(ds_fmt);
   bool zloaden = sub_cmd->has_depth_buffer && sub_cmd->depth_load;
   bool zstoreen = sub_cmd->has_depth_buffer && sub_cmd->depth_store;
   bool sloaden = sub_cmd->has_stencil_buffer && sub_cmd->stencil_load;
   bool sstoreen = sub_cmd->has_stencil_buffer && sub_cmd->stencil_store;

   /* Packed depth+stencil formats cannot store a single aspect without
    * overwriting the sibling aspect; load any un-cleared sibling aspect
    * unless the app explicitly marked that aspect DONT_CARE for both load
    * and store.
    */
   if (packed_ds && (zstoreen || sstoreen)) {
      zstoreen = true;
      sstoreen = true;
      sub_cmd->zls_has_depth = true;
      sub_cmd->zls_has_stencil = true;
      if (!sub_cmd->depth_clear && !sub_cmd->depth_dont_care)
         zloaden = true;
      if (!sub_cmd->stencil_clear && !sub_cmd->stencil_dont_care)
         sloaden = true;
   }

   const VkImageSubresource ds_res = {
      .aspectMask = ds_view->vk.aspects,
      .mipLevel = ds_view->vk.base_mip_level,
      .arrayLayer = ds_view->vk.base_array_layer + sub_cmd->view_index,
   };
   VkSubresourceLayout ds_layout = { 0 };
   pvr_get_image_subresource_layout(ds_img, &ds_res, &ds_layout);

   const uint32_t bpp = MAX2(vk_format_get_blocksize(ds_fmt), 1U);
   const bool twiddled = ds_img->memlayout != PVR_MEMLAYOUT_LINEAR;
   const uint32_t stride_pixels =
      twiddled ? 0U : (uint32_t)(ds_layout.rowPitch / bpp);
   assert(twiddled || (stride_pixels > 0U && (stride_pixels % 8U) == 0U));

   const struct pvr_volcanic_zls_v2_info pr_zls_info = {
      .zformat = zformat,
      .z_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_NONE,
      .s_resolve_mode = VOLCANIC_CR_ZLS_RESOLVE_MODE_NONE,
      .zloaden = zloaden,
      .zstoreen = sub_cmd->has_depth_buffer || packed_ds,
      .sloaden = sloaden,
      .sstoreen = sub_cmd->has_stencil_buffer || packed_ds,
      .z_fbc_or_flush = false,
      .s_fbc_or_flush = false,
      .size_x_log2 = util_logbase2_ceil(
         (ds_img->fbcdc.bound && twiddled)
            ? ds_img->planes[0].physical_extent.width
            : extent.width),
      .size_y_log2 = util_logbase2_ceil(
         (ds_img->fbcdc.bound && twiddled)
            ? ds_img->planes[0].physical_extent.height
            : extent.height),
      .twiddled = twiddled,
      .fbcdc_enable = ds_img->fbcdc.bound,
      .min_x = (uint16_t)x0,
      .max_x = (uint16_t)x1,
      .min_y = (uint16_t)y0,
      .max_y = (uint16_t)y1,
      .stride_pixels = (uint16_t)stride_pixels,
   };

   assert(!ds_img->fbcdc.bound || ds_layout.offset < ds_img->fbcdc.data_bytes);
   const pvr_dev_addr_t ds_addr =
      ds_img->fbcdc.bound
         ? PVR_DEV_ADDR_OFFSET(ds_img->fbcdc.encoded_addr, ds_layout.offset)
         : PVR_DEV_ADDR_OFFSET(ds_img->dev_addr, ds_layout.offset);
   sub_cmd->zls_packed_ds = packed_ds;
   sub_cmd->zls_ds_addr = ds_addr;
   sub_cmd->zls_array_pitch = (uint32_t)ds_layout.arrayPitch;
   if (split_ds) {
      const struct pvr_image_plane *stencil = &ds_img->planes[1];
      sub_cmd->sls_ds_addr = ds_img->fbcdc.bound
                                ? ds_img->fbcdc.stencil.encoded_addr
                                : PVR_DEV_ADDR_OFFSET(ds_img->dev_addr,
                                                      stencil->offset);
      sub_cmd->sls_array_pitch = (uint32_t)stencil->layer_size;
   } else {
      sub_cmd->sls_ds_addr = sub_cmd->zls_ds_addr;
      sub_cmd->sls_array_pitch = sub_cmd->zls_array_pitch;
   }

   uint32_t pr_zlsctl = 0U;
   pvr_volcanic_pack_cr_zls_v2(&pr_zls_info, &pr_zlsctl, sub_cmd->pr_zls_words);
   sub_cmd->pr_isp_zlsctl = (uint64_t)pr_zlsctl;

   if (!(zloaden || zstoreen || sloaden || sstoreen))
      return clear;

   struct pvr_volcanic_zls_v2_info zls_info = pr_zls_info;
   zls_info.zloaden = zloaden;
   zls_info.zstoreen = zstoreen;
   zls_info.sloaden = sloaden;
   zls_info.sstoreen = sstoreen;

   uint32_t zlsctl = 0U;
   pvr_volcanic_pack_cr_zls_v2(&zls_info, &zlsctl, sub_cmd->zls_words);
   sub_cmd->isp_zlsctl = (uint64_t)zlsctl;
   sub_cmd->zls_configured = true;
   pvr_volcanic_set_zls_bases(sub_cmd, zloaden || zstoreen, sloaden || sstoreen);
   return clear;
}

/* Return the color attachments that need a scissored clear at render start. */
static uint32_t
setup_partial_color_loads(
   struct pvr_volcanic_sub_cmd *sub,
   const struct pvr_image_view *const views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS])
{
   /* Stores write whole blocks, so the pixels outside of the render area have
    * to be loaded, even for DONT_CARE. Switch BGND to LOAD before setting up
    * the PBE and issue the clear draw just once, not on a PBE rebuild.
    */
   uint32_t load = 0U;
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (!views[i])
         continue;

      const struct pvr_image *img = pvr_image_view_get_image(views[i]);
      if (pvr_volcanic_fbcdc_needs_clear_draw(&img->fbcdc, views[i]->vk.extent,
                                               sub->render_area))
         load |= BITFIELD_BIT(i);
   }

   const uint32_t clear = sub->color_clear_mask & load;
   sub->color_clear_mask &= ~load;
   sub->color_load_mask |= load;
   return clear;
}

static void clear_partial_attachments(struct pvr_volcanic_cmd_buffer *cmd,
                                      struct pvr_volcanic_sub_cmd *sub,
                                      uint32_t color_mask,
                                      VkImageAspectFlags ds_aspects);

static void
pvr_volcanic_finalize_sub_cmd_zls(const struct pvr_device *device,
                                  struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!device->volcanic.elide_noop_zls || !sub_cmd->zls_configured)
      return;

   const bool depth_modified =
      sub_cmd->depth_clear || sub_cmd->any_draw_writes_depth;
   const bool stencil_modified =
      sub_cmd->stencil_clear || sub_cmd->any_draw_writes_stencil;

   bool zstoreen = sub_cmd->has_depth_buffer && sub_cmd->depth_store &&
                   depth_modified;
   bool zloaden = sub_cmd->has_depth_buffer && sub_cmd->depth_load &&
                  (sub_cmd->any_draw_reads_depth || zstoreen);
   bool sstoreen = sub_cmd->has_stencil_buffer && sub_cmd->stencil_store &&
                   stencil_modified;
   bool sloaden = sub_cmd->has_stencil_buffer && sub_cmd->stencil_load &&
                  (sub_cmd->any_draw_reads_stencil || sstoreen);

   sub_cmd->zls_has_depth = zloaden || zstoreen || depth_modified ||
                            sub_cmd->any_draw_reads_depth;
   sub_cmd->zls_has_stencil = sloaden || sstoreen || stencil_modified ||
                              sub_cmd->any_draw_reads_stencil;

   if (sub_cmd->zls_packed_ds && (zstoreen || sstoreen)) {
      zstoreen = true;
      sstoreen = true;
      sub_cmd->zls_has_depth = true;
      sub_cmd->zls_has_stencil = true;
      if (!sub_cmd->depth_clear && !sub_cmd->depth_dont_care)
         zloaden = true;
      if (!sub_cmd->stencil_clear && !sub_cmd->stencil_dont_care)
         sloaden = true;
   }

   pvr_volcanic_set_zls_bases(sub_cmd, zloaden || zstoreen, sloaden || sstoreen);
   if (!(zloaden || zstoreen || sloaden || sstoreen)) {
      sub_cmd->isp_zlsctl = 0ULL;
      memset(sub_cmd->zls_words, 0, sizeof(sub_cmd->zls_words));
      return;
   }

   uint32_t zlsctl_val = (uint32_t)sub_cmd->isp_zlsctl;
   struct VOLCANIC_CR_ISP_ZLSCTL zlsctl =
      pvr_csb_unpack(&zlsctl_val, CR_ISP_ZLSCTL);
   zlsctl.zloaden = zloaden;
   zlsctl.zstoreen = zstoreen;
   zlsctl.sloaden = sloaden;
   zlsctl.sstoreen = sstoreen;
   pvr_csb_pack (&zlsctl_val, CR_ISP_ZLSCTL, packed) {
      packed = zlsctl;
   }
   sub_cmd->isp_zlsctl = (uint64_t)zlsctl_val;
}

static void activate_clear_layers(struct pvr_volcanic_cmd_buffer *cmd,
                                  struct pvr_volcanic_sub_cmd *sub);

static void begin_subpass_view(struct pvr_volcanic_cmd_buffer *cmd,
                               struct pvr_volcanic_sub_cmd *sub,
                               bool skip_color0_load)
{
   const struct pvr_volcanic_render_pass *pass = cmd->render_pass;
   const struct pvr_volcanic_framebuffer *fb = cmd->draw.framebuffer;
   const struct pvr_volcanic_subpass *sp = &pass->subpasses[cmd->subpass_idx];
   const uint32_t view = BITFIELD_BIT(sub->view_index);

   sub->has_fused_fbcdc_recompress = skip_color0_load;
   sub->render_area = cmd->render_area;
   /* Keep the framebuffer default for outputless subpasses. Otherwise
    * take the sample count from the active color or depth/stencil outputs,
    * never from input attachments or another subpass.
    */
   sub->samples = fb->samples;
   sub->layers = MAX2(fb->layers, 1U);
   if (pass->geom_wait_frag)
      pvr_volcanic_sub_cmd_force_geom_wait_frag(sub);
   sub->clear_value_count = sp->color_attachment_count;
   cmd->resolve_mask = 0;
   /* Find first subpass after the merged chain starting at cmd->subpass_idx. */
   uint32_t next_unmerged = cmd->subpass_idx + 1U;
   while (next_unmerged < pass->subpass_count &&
          pass->subpasses[next_unmerged].merges_with_prev)
      next_unmerged++;

   const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { NULL };
   VkFormat color_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { VK_FORMAT_UNDEFINED };
   unsigned ccount = MIN2(sp->color_attachment_count, PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS);
   for (unsigned i = 0; i < ccount; ++i) {
      unsigned index = sp->color_attachments[i];
      if (index == VK_ATTACHMENT_UNUSED) {
         color_formats[i] = VK_FORMAT_UNDEFINED;
         continue;
      }
      struct pvr_volcanic_attachment_state *state = &cmd->attachments[index];
      const struct pvr_volcanic_render_pass_attachment *att = &pass->attachments[index];
      sub->samples = att->samples;
      color_formats[i] = state->view ? state->view->vk.format : att->format;
      if ((state->used_views & view) || att->load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
         if (!(i == 0 && skip_color0_load))
            sub->color_load_mask |= BITFIELD_BIT(i);
      } else if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         sub->color_clear_mask |= BITFIELD_BIT(i);
         sub->clear_values[i] = state->clear;
      }
      state->used_views |= view;
      const unsigned resolve = sp->resolve_attachments[i];
      if (resolve != VK_ATTACHMENT_UNUSED) {
         sub->has_resolve_attachment = true;
         cmd->resolve_mask |= BITFIELD_BIT(i);
         cmd->resolve_views[i] = cmd->attachments[resolve].view;
         cmd->attachments[resolve].used_views |= view;
      }
      if (att->store_op == VK_ATTACHMENT_STORE_OP_STORE ||
          att->last_subpass >= next_unmerged ||
          resolve != VK_ATTACHMENT_UNUSED) {
         sub->color_store_mask |= BITFIELD_BIT(i);
         pvr_volcanic_sub_cmd_mark_external_write(sub, state->view);
      }
      color_views[i] = state->view;
   }
   struct pvr_volcanic_mrt_layout mrt;
   pvr_volcanic_alloc_mrt_layout(&cmd->device->pdevice->dev_info,
                                 color_formats, ccount, &mrt);
   unsigned pout_dwords = mrt.tile_buffer_regs;
   sub->pout_dwords = pout_dwords;
   sub->usc_pixel_output_ctrl = pvr_volcanic_pack_pixel_output_ctrl(
      &cmd->device->pdevice->dev_info, pout_dwords);
   const struct pvr_image_view *ds_view = NULL;
   if (sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      unsigned index = sp->depth_stencil_attachment;
      const struct pvr_volcanic_render_pass_attachment *ds = &pass->attachments[index];
      sub->samples = ds->samples;
      ds_view = cmd->attachments[index].view;
      const VkFormat ds_fmt = ds_view ? ds_view->vk.format : ds->format;
      sub->ds_format = ds_fmt;
      sub->has_depth_buffer = vk_format_has_depth(ds_fmt);
      sub->has_stencil_buffer = vk_format_has_stencil(ds_fmt);
      const bool has_later_ds_subpass = ds->last_subpass >= next_unmerged;
      if (!(cmd->attachments[index].used_views & view)) {
         sub->depth_clear =
            sub->has_depth_buffer && ds->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
         sub->depth_load =
            sub->has_depth_buffer && ds->load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
         sub->stencil_clear =
            sub->has_stencil_buffer &&
            ds->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
         sub->stencil_load =
            sub->has_stencil_buffer &&
            ds->stencil_load_op == VK_ATTACHMENT_LOAD_OP_LOAD;
         sub->ds_clear_value = cmd->attachments[index].clear.depthStencil;
         cmd->attachments[index].used_views |= view;
      } else {
         sub->depth_load = sub->has_depth_buffer;
         sub->stencil_load = sub->has_stencil_buffer;
      }
      /* The resolve draws read the multisample ZLS stores, even when
       * the application discards the source at the end of the pass.
       */
      const bool resolve_depth = sp->ds_resolve_aspects & VK_IMAGE_ASPECT_DEPTH_BIT;
      const bool resolve_stencil = sp->ds_resolve_aspects & VK_IMAGE_ASPECT_STENCIL_BIT;
      if (sp->ds_resolve_aspects) {
         struct pvr_volcanic_attachment_state *dst =
            &cmd->attachments[sp->ds_resolve_attachment];
         dst->used_views |= view;
         sub->has_resolve_attachment = true;
         if (resolve_depth) {
            cmd->resolve_mask |= BITFIELD_BIT(PVR_VOLCANIC_RESOLVE_DEPTH);
            cmd->resolve_views[PVR_VOLCANIC_RESOLVE_DEPTH] = dst->view;
            cmd->resolve_modes[PVR_VOLCANIC_RESOLVE_DEPTH] = sp->depth_mode;
         }
         if (resolve_stencil) {
            cmd->resolve_mask |= BITFIELD_BIT(PVR_VOLCANIC_RESOLVE_STENCIL);
            cmd->resolve_views[PVR_VOLCANIC_RESOLVE_STENCIL] = dst->view;
            cmd->resolve_modes[PVR_VOLCANIC_RESOLVE_STENCIL] = sp->stencil_mode;
         }
      }
      sub->depth_store =
         sub->has_depth_buffer &&
         (ds->store_op == VK_ATTACHMENT_STORE_OP_STORE || has_later_ds_subpass ||
          resolve_depth);
      sub->stencil_store =
         sub->has_stencil_buffer &&
         (ds->stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE ||
          has_later_ds_subpass || resolve_stencil);
      sub->depth_dont_care =
         sub->has_depth_buffer && !sub->depth_load && !sub->depth_clear &&
         !sub->depth_store && ds->load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      sub->stencil_dont_care =
         sub->has_stencil_buffer && !sub->stencil_load && !sub->stencil_clear &&
         !sub->stencil_store && ds->stencil_load_op == VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   }
   if (sub->depth_store || sub->stencil_store)
      pvr_volcanic_sub_cmd_mark_external_write(sub, ds_view);
   cmd->ds_view = ds_view;
   const VkImageAspectFlags ds_clear = pvr_volcanic_setup_sub_cmd_zls(sub, ds_view);
   const uint32_t color_clear = setup_partial_color_loads(sub, color_views);
   struct pvr_rt_dataset *rt = fb->rt_dataset;
   if (rt && rt->samples == sub->samples) {
      p_atomic_inc(&rt->ref_count);
   } else {
      VkResult result = pvr_volcanic_rt_cache_get(cmd->device, fb->width,
                                                 fb->height, sub->samples,
                                                 sub->layers, &rt);
      if (result != VK_SUCCESS) {
         cmd->status = result;
         vk_command_buffer_set_error(&cmd->vk, result);
         return;
      }
   }
   pvr_volcanic_setup_render_pass_pbe_isp(cmd, sub, rt, color_views,
                                          fb->width, fb->height, &mrt);
   if (color_clear || ds_clear)
      clear_partial_attachments(cmd, sub, color_clear, ds_clear);
   activate_clear_layers(cmd, sub);
}

static void begin_subpass(struct pvr_volcanic_cmd_buffer *cmd,
                          bool skip_color0_load)
{
   /* Also for outgoing dependencies, which may continue an earlier one through
    * this render pass's geometry.
    */
   if (cmd->render_pass->geom_chain_dep && cmd->geom_hazard_check_pending)
      cmd->geom_wait_frag_pending = true;
   for (uint32_t i = 0U; i < cmd->render_pass->attachment_count; i++) {
      const struct pvr_image_view *view = cmd->attachments[i].view;
      pvr_volcanic_fbcdc_storage_access(
         cmd,
         view ? container_of(view->vk.image, struct pvr_image, vk) : NULL,
         true);
   }
   for (struct pvr_volcanic_sub_cmd *sub = start_render_views(cmd); sub;
        sub = sub->next_view)
      begin_subpass_view(cmd, sub, skip_color0_load);
}

static VkRect2D
rect2d_clamp(VkRect2D rect, uint32_t fb_w, uint32_t fb_h)
{
   const int64_t x0 = MAX2((int64_t)rect.offset.x, 0);
   const int64_t y0 = MAX2((int64_t)rect.offset.y, 0);
   const int64_t x1 =
      MIN2((int64_t)rect.offset.x + rect.extent.width, (int64_t)fb_w);
   const int64_t y1 =
      MIN2((int64_t)rect.offset.y + rect.extent.height, (int64_t)fb_h);
   if (x1 <= x0 || y1 <= y0)
      return (VkRect2D){ 0 };
   return (VkRect2D){
      .offset = { (int32_t)x0, (int32_t)y0 },
      .extent = { (uint32_t)(x1 - x0), (uint32_t)(y1 - y0) },
   };
}

static bool
rect2d_equal(VkRect2D a, VkRect2D b)
{
   return a.offset.x == b.offset.x && a.offset.y == b.offset.y &&
          a.extent.width == b.extent.width &&
          a.extent.height == b.extent.height;
}

static bool
rect2d_contains(VkRect2D outer, VkRect2D inner)
{
   if (inner.extent.width == 0U || inner.extent.height == 0U)
      return true;
   if (outer.extent.width == 0U || outer.extent.height == 0U)
      return false;
   const int64_t ox0 = outer.offset.x;
   const int64_t oy0 = outer.offset.y;
   const int64_t ox1 = ox0 + outer.extent.width;
   const int64_t oy1 = oy0 + outer.extent.height;
   const int64_t ix0 = inner.offset.x;
   const int64_t iy0 = inner.offset.y;
   const int64_t ix1 = ix0 + inner.extent.width;
   const int64_t iy1 = iy0 + inner.extent.height;
   return ix0 >= ox0 && iy0 >= oy0 && ix1 <= ox1 && iy1 <= oy1;
}

static VkRect2D
rect2d_union(VkRect2D a, VkRect2D b)
{
   if (a.extent.width == 0U || a.extent.height == 0U)
      return b;
   if (b.extent.width == 0U || b.extent.height == 0U)
      return a;
   const int64_t x0 = MIN2((int64_t)a.offset.x, (int64_t)b.offset.x);
   const int64_t y0 = MIN2((int64_t)a.offset.y, (int64_t)b.offset.y);
   const int64_t x1 = MAX2((int64_t)a.offset.x + a.extent.width,
                           (int64_t)b.offset.x + b.extent.width);
   const int64_t y1 = MAX2((int64_t)a.offset.y + a.extent.height,
                           (int64_t)b.offset.y + b.extent.height);
   return (VkRect2D){
      .offset = { (int32_t)x0, (int32_t)y0 },
      .extent = { (uint32_t)(x1 - x0), (uint32_t)(y1 - y0) },
   };
}

static bool
can_grow_deferred_render_area(const struct pvr_volcanic_sub_cmd *sub,
                              VkRect2D next_area)
{
   const VkRect2D cur_area = rect2d_clamp(sub->render_area, sub->fb_width,
                                          sub->fb_height);
   if (rect2d_contains(cur_area, next_area))
      return true;
   if (sub->layers != 1U || sub->color_clear_mask || sub->depth_clear ||
       sub->stencil_clear || sub->has_fused_fbcdc_recompress)
      return false;
   for (uint32_t c = 0U; c < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; c++) {
      if (sub->color_formats[c] == VK_FORMAT_UNDEFINED)
         continue;
      if (!(sub->color_load_mask & BITFIELD_BIT(c)) ||
          vk_format_is_srgb(sub->color_formats[c]))
         return false;
   }
   if (sub->has_depth_buffer && !sub->depth_load)
      return false;
   if (sub->has_stencil_buffer && !sub->stencil_load)
      return false;
   return true;
}

static bool
continued_clear_is_full_overwrite(const struct pvr_volcanic_sub_cmd *sub,
                                  VkRect2D next_area,
                                  uint32_t clear_color_mask,
                                  VkImageAspectFlags clear_ds_aspects)
{
   if (!clear_color_mask && !clear_ds_aspects)
      return false;
   if (next_area.offset.x != 0 || next_area.offset.y != 0 ||
       next_area.extent.width < sub->fb_width ||
       next_area.extent.height < sub->fb_height)
      return false;
   for (uint32_t c = 0U; c < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; c++) {
      if (sub->color_formats[c] != VK_FORMAT_UNDEFINED &&
          !(clear_color_mask & BITFIELD_BIT(c)))
         return false;
   }
   if (sub->has_depth_buffer &&
       !(clear_ds_aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
      return false;
   if (sub->has_stencil_buffer &&
       !(clear_ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
      return false;
   return true;
}

static void clear_view(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                       struct pvr_volcanic_sub_cmd *sub_cmd,
                       uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount,
                       const VkClearRect *pRects,
                       bool activate_layers);

static void
emit_continued_clears(struct pvr_volcanic_cmd_buffer *cmd,
                      struct pvr_volcanic_sub_cmd *sub,
                      VkRect2D area,
                      uint32_t clear_color_mask,
                      const VkClearColorValue *color_values,
                      VkImageAspectFlags clear_ds_aspects,
                      VkClearDepthStencilValue ds_value)
{
   if (cmd->status != VK_SUCCESS || (!clear_color_mask && !clear_ds_aspects) ||
       area.extent.width == 0U || area.extent.height == 0U)
      return;

   VkClearAttachment atts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS + 1U];
   uint32_t count = 0U;
   u_foreach_bit (c, clear_color_mask) {
      atts[count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = c,
         .clearValue.color = color_values[c],
      };
   }
   if (clear_ds_aspects) {
      atts[count++] = (VkClearAttachment){
         .aspectMask = clear_ds_aspects,
         .clearValue.depthStencil = ds_value,
      };
   }
   const VkClearRect rect = { .rect = area, .layerCount = 1U };
   clear_view(cmd, sub, count, atts, 1U, &rect, false);
}

static bool
describe_render_view(const struct pvr_volcanic_cmd_buffer *cmd,
                     const struct pvr_image_view *iv,
                     VkImageLayout layout,
                     struct pvr_volcanic_dyn_render_att *desc)
{
   if (!iv)
      return true;
   const struct pvr_image *image = pvr_image_view_get_image(iv);
   if (!image || image->vk.samples != VK_SAMPLE_COUNT_1_BIT || !image->vma ||
       !image->vma->bo || image->vma->bo->is_imported ||
       image->vma->bo->is_exported || image->fbcdc.shadow_of ||
       (image->fbcdc.storage_id &&
        pvr_volcanic_fbcdc_storage_image_is_moved(image, cmd->fbcdc_home_gen)))
      return false;

   desc->view = vk_image_view_to_handle((struct vk_image_view *)&iv->vk);
   desc->image = iv->vk.image;
   desc->format = iv->vk.format;
   desc->layout = layout;
   desc->aspects = iv->vk.aspects;
   desc->base_mip_level = iv->vk.base_mip_level;
   desc->base_array_layer = iv->vk.base_array_layer;
   desc->layer_count = iv->vk.layer_count;
   return true;
}

static bool
subpass_contents_can_defer(VkSubpassContents contents)
{
   return contents == VK_SUBPASS_CONTENTS_INLINE ||
          contents == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS ||
          contents == VK_SUBPASS_CONTENTS_INLINE_AND_SECONDARY_COMMAND_BUFFERS_KHR;
}

static bool
describe_legacy_render(const struct pvr_volcanic_cmd_buffer *cmd,
                       const VkRenderPassBeginInfo *begin,
                       const VkSubpassBeginInfo *sp_begin,
                       struct pvr_volcanic_dyn_render_desc *desc)
{
   memset(desc, 0, sizeof(*desc));
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->dyn_defer_block || cmd->syncing_fbcdc_shadows ||
       !begin || !sp_begin || !subpass_contents_can_defer(sp_begin->contents))
      return false;

   const VkRenderPassAttachmentBeginInfo *views = NULL;
   for (const VkBaseInStructure *ext = (const VkBaseInStructure *)begin->pNext;
        ext; ext = ext->pNext) {
      if (ext->sType != VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO ||
          views)
         return false;
      views = (const VkRenderPassAttachmentBeginInfo *)ext;
   }

   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, begin->renderPass);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, begin->framebuffer);
   if (!pass || !fb || pass->subpass_count != 1U ||
       pass->max_samples > VK_SAMPLE_COUNT_1_BIT ||
       fb->samples > VK_SAMPLE_COUNT_1_BIT)
      return false;

   const struct pvr_volcanic_subpass *sp = &pass->subpasses[0];
   if (sp->view_mask != 0U || sp->input_attachment_count != 0U ||
       sp->ds_resolve_aspects != 0U ||
       sp->color_attachment_count > PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
      return false;

   const uint32_t view_count =
      (views && views->attachmentCount) ? views->attachmentCount
                                        : fb->attachment_count;
   desc->render_area = begin->renderArea;
   desc->fb_width = fb->width;
   desc->fb_height = fb->height;
   desc->layer_count = MAX2(fb->layers, 1U);
   desc->color_count = sp->color_attachment_count;

   bool has_view = false;
   for (uint32_t c = 0U; c < sp->color_attachment_count; c++) {
      if (sp->resolve_attachments[c] != VK_ATTACHMENT_UNUSED)
         return false;
      const uint32_t idx = sp->color_attachments[c];
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;
      if (idx >= pass->attachment_count || idx >= view_count)
         return false;
      const struct pvr_image_view *iv =
         (views && views->attachmentCount)
            ? pvr_image_view_from_handle(views->pAttachments[idx])
            : fb->attachments[idx];
      if (!iv || !describe_render_view(cmd, iv,
                                       pass->attachments[idx].final_layout,
                                       &desc->color[c]))
         return false;
      has_view = true;
   }

   if (sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      const uint32_t ds_idx = sp->depth_stencil_attachment;
      if (ds_idx >= pass->attachment_count || ds_idx >= view_count)
         return false;
      const struct pvr_image_view *ds_iv =
         (views && views->attachmentCount)
            ? pvr_image_view_from_handle(views->pAttachments[ds_idx])
            : fb->attachments[ds_idx];
      if (!ds_iv)
         return false;
      const VkFormat ds_fmt = ds_iv->vk.format;
      const VkImageLayout final_ds = pass->attachments[ds_idx].final_layout;
      if (vk_format_has_depth(ds_fmt)) {
         if (!describe_render_view(cmd, ds_iv, final_ds, &desc->depth))
            return false;
         has_view = true;
      }
      if (vk_format_has_stencil(ds_fmt)) {
         if (!describe_render_view(cmd, ds_iv, final_ds, &desc->stencil))
            return false;
         has_view = true;
      }
   }

   return has_view;
}

static bool
dyn_render_desc_targets_equal(const struct pvr_volcanic_dyn_render_desc *a,
                              const struct pvr_volcanic_dyn_render_desc *b);
static bool
continued_load_op_ok(VkAttachmentLoadOp op, bool resume);
static bool
continued_store(bool stored, bool store, VkAttachmentStoreOp op,
                bool read_only, bool *out);
static bool
ds_layout_is_read_only(VkImageLayout layout, VkImageAspectFlags aspect);

static bool
can_continue_deferred_legacy_render(const struct pvr_volcanic_cmd_buffer *cmd,
                                    const VkRenderPassBeginInfo *begin,
                                    const VkSubpassBeginInfo *sp_begin,
                                    struct pvr_volcanic_dyn_render_desc *desc_out,
                                    VkRect2D *next_area_out,
                                    uint32_t *color_store_mask,
                                    uint32_t *clear_color_mask,
                                    bool *depth_store,
                                    bool *stencil_store,
                                    VkImageAspectFlags *clear_ds_aspects)
{
   const struct pvr_volcanic_dyn_render_defer *defer = &cmd->dyn_defer;
   const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, begin->renderPass);
   struct pvr_volcanic_dyn_render_desc desc;

   if (!defer->pending || !defer->is_legacy_rp || cmd->status != VK_SUCCESS ||
       !sub || sub != defer->sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       sub->next_view || cmd->dirty_fbcdc_shadows || !pass ||
       pass->has_unabsorbable_ext_before || pass->lanes_before ||
       pass->geom_wait_frag || pass->geom_chain_dep ||
       !describe_legacy_render(cmd, begin, sp_begin, &desc) ||
       !dyn_render_desc_targets_equal(&desc, &defer->desc) ||
       memcmp(cmd->color_views, defer->color_views, sizeof(defer->color_views)))
      return false;

   const bool can_clear_in_pass =
      sub->layers == 1U && sub->samples == VK_SAMPLE_COUNT_1_BIT;
   const struct pvr_volcanic_subpass *sp = &pass->subpasses[0];
   *color_store_mask = 0U;
   *clear_color_mask = 0U;
   for (uint32_t c = 0U; c < desc.color_count; c++) {
      const uint32_t idx = sp->color_attachments[c];
      bool store;
      if (idx == VK_ATTACHMENT_UNUSED)
         continue;
      const struct pvr_volcanic_render_pass_attachment *att =
         &pass->attachments[idx];
      if (!pvr_volcanic_color_layout_is_compatible(defer->desc.color[c].layout) ||
          !pvr_volcanic_color_layout_is_compatible(sp->color_layouts[c]))
         return false;
      if (att->initial_layout != defer->desc.color[c].layout &&
          att->initial_layout != VK_IMAGE_LAYOUT_UNDEFINED)
         return false;
      if (att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         if (!can_clear_in_pass || !begin->pClearValues ||
             idx >= begin->clearValueCount)
            return false;
         *clear_color_mask |= BITFIELD_BIT(c);
      } else if (!continued_load_op_ok(att->load_op, false)) {
         return false;
      }
      if (!continued_store(sub->color_store_mask & BITFIELD_BIT(c),
                           att->store_op == VK_ATTACHMENT_STORE_OP_STORE,
                           att->store_op, false, &store))
         return false;
      if (store)
         *color_store_mask |= BITFIELD_BIT(c);
   }

   *depth_store = sub->depth_store;
   *stencil_store = sub->stencil_store;
   *clear_ds_aspects = 0U;
   if (sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED) {
      const uint32_t ds_idx = sp->depth_stencil_attachment;
      const struct pvr_volcanic_render_pass_attachment *ds =
         &pass->attachments[ds_idx];
      if (!pvr_volcanic_ds_att_layout_is_compatible(sp->ds_layout))
         return false;
      if (desc.depth.view != VK_NULL_HANDLE) {
         if (!pvr_volcanic_ds_att_layout_is_compatible(defer->desc.depth.layout) ||
             (ds->initial_layout != defer->desc.depth.layout &&
              ds->initial_layout != VK_IMAGE_LAYOUT_UNDEFINED))
            return false;
      }
      if (desc.stencil.view != VK_NULL_HANDLE) {
         if (!pvr_volcanic_ds_att_layout_is_compatible(defer->desc.stencil.layout) ||
             (ds->initial_layout != defer->desc.stencil.layout &&
              ds->initial_layout != VK_IMAGE_LAYOUT_UNDEFINED))
            return false;
      }
      if (desc.depth.view != VK_NULL_HANDLE) {
         const bool depth_ro =
            ds_layout_is_read_only(sp->ds_layout, VK_IMAGE_ASPECT_DEPTH_BIT);
         if (ds->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            if (!can_clear_in_pass || depth_ro || !begin->pClearValues ||
                ds_idx >= begin->clearValueCount)
               return false;
            *clear_ds_aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
         } else if (!continued_load_op_ok(ds->load_op, false)) {
            return false;
         }
         if (!continued_store(sub->depth_store,
                              ds->store_op == VK_ATTACHMENT_STORE_OP_STORE,
                              ds->store_op, depth_ro, depth_store))
            return false;
      }
      if (desc.stencil.view != VK_NULL_HANDLE) {
         const bool stencil_ro =
            ds_layout_is_read_only(sp->ds_layout, VK_IMAGE_ASPECT_STENCIL_BIT);
         if (ds->stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            if (!can_clear_in_pass || stencil_ro || !begin->pClearValues ||
                ds_idx >= begin->clearValueCount)
               return false;
            *clear_ds_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
         } else if (!continued_load_op_ok(ds->stencil_load_op, false)) {
            return false;
         }
         if (!continued_store(sub->stencil_store,
                              ds->stencil_store_op == VK_ATTACHMENT_STORE_OP_STORE,
                              ds->stencil_store_op, stencil_ro, stencil_store))
            return false;
      }
   }

   const VkRect2D next_area =
      rect2d_clamp(begin->renderArea, sub->fb_width, sub->fb_height);
   if (continued_clear_is_full_overwrite(sub, next_area, *clear_color_mask,
                                         *clear_ds_aspects))
      return false;
   if (!can_grow_deferred_render_area(sub, next_area))
      return false;

   *desc_out = desc;
   *next_area_out = next_area;
   return true;
}

static void
continue_deferred_legacy_render(struct pvr_volcanic_cmd_buffer *cmd,
                                const VkRenderPassBeginInfo *begin,
                                const struct pvr_volcanic_dyn_render_desc *desc,
                                VkRect2D next_area,
                                uint32_t color_store_mask,
                                uint32_t clear_color_mask,
                                bool depth_store,
                                bool stencil_store,
                                VkImageAspectFlags clear_ds_aspects)
{
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, begin->renderPass);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, begin->framebuffer);
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   struct pvr_volcanic_attachment_state *attachments = NULL;

   if (pass->attachment_count) {
      attachments = vk_zalloc(&cmd->vk.pool->alloc,
                              sizeof(*attachments) * pass->attachment_count,
                              8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!attachments) {
         pvr_volcanic_flush_deferred_render(cmd);
         cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }

   const VkRenderPassAttachmentBeginInfo *views =
      vk_find_struct_const(begin->pNext, RENDER_PASS_ATTACHMENT_BEGIN_INFO);
   const bool use_override = views && views->attachmentCount;
   const uint32_t view_count =
      use_override ? views->attachmentCount : fb->attachment_count;
   for (unsigned i = 0U; i < pass->attachment_count; ++i) {
      if (i < view_count) {
         attachments[i].view = use_override
                                  ? pvr_image_view_from_handle(views->pAttachments[i])
                                  : fb->attachments[i];
      }
      if (i < begin->clearValueCount)
         attachments[i].clear = begin->pClearValues[i];
   }
   const struct pvr_volcanic_subpass *sp = &pass->subpasses[0];
   for (uint32_t c = 0U; c < sp->color_attachment_count; c++) {
      const uint32_t idx = sp->color_attachments[c];
      if (idx != VK_ATTACHMENT_UNUSED)
         attachments[idx].used_views |= BITFIELD_BIT(0);
   }
   if (sp->depth_stencil_attachment != VK_ATTACHMENT_UNUSED)
      attachments[sp->depth_stencil_attachment].used_views |= BITFIELD_BIT(0);

   const VkRect2D cur_area =
      rect2d_clamp(sub->render_area, sub->fb_width, sub->fb_height);
   const bool grew_area = !rect2d_contains(cur_area, next_area);
   const VkRect2D union_area =
      grew_area ? rect2d_union(cur_area, next_area) : sub->render_area;

   cmd->dyn_defer.pending = false;
   cmd->dyn_defer.eligible = pass->can_defer_end;
   cmd->dyn_defer.is_legacy_rp = pass->can_defer_end;
   cmd->dyn_defer.desc = *desc;
   cmd->dyn_defer.desc.render_area = union_area;
   cmd->attachments = attachments;
   cmd->render_pass = pass;
   cmd->draw.framebuffer = fb;
   if (!rect2d_equal(cmd->render_area, next_area)) {
      sub->last_dce_sc_valid = false;
      sub->last_ppp_valid = false;
      sub->last_ppp_cache_valid = false;
   }
   cmd->render_area = next_area;
   sub->render_area = union_area;
   cmd->render_sub_cmd = sub;
   cmd->in_render_pass = true;
   cmd->in_dynamic_rendering = false;
   cmd->subpass_idx = 0U;
   cmd->resolve_mask = 0U;
   cmd->ds_view = cmd->dyn_defer.ds_view;

   for (uint32_t c = 0U; c < desc->color_count; c++) {
      if (cmd->color_views[c])
         (void)pvr_volcanic_fbcdc_storage_attachment(cmd, cmd->color_views[c]);
   }

   if (sub->color_store_mask != color_store_mask ||
       (grew_area && color_store_mask != 0U)) {
      sub->color_store_mask = color_store_mask;
      pvr_volcanic_setup_render_pass_pbe_isp(cmd, sub, sub->rt_dataset,
                                             cmd->color_views, sub->fb_width,
                                             sub->fb_height, NULL);
   }
   if (sub->depth_store != depth_store || sub->stencil_store != stencil_store ||
       (grew_area && cmd->ds_view != NULL)) {
      sub->depth_store = depth_store;
      sub->stencil_store = stencil_store;
      if (cmd->ds_view)
         pvr_volcanic_setup_sub_cmd_zls(sub, cmd->ds_view);
   }
   if (clear_color_mask || clear_ds_aspects) {
      VkClearColorValue colors[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
      u_foreach_bit (c, clear_color_mask)
         colors[c] = begin->pClearValues[sp->color_attachments[c]].color;
      VkClearDepthStencilValue ds_val = { 0 };
      if (clear_ds_aspects)
         ds_val = begin->pClearValues[sp->depth_stencil_attachment].depthStencil;
      emit_continued_clears(cmd, sub, next_area, clear_color_mask, colors,
                            clear_ds_aspects, ds_val);
   }
}

void PVR_PER_ARCH(CmdBeginRenderPass2)(
   VkCommandBuffer commandBuffer,
   const VkRenderPassBeginInfo *pRenderPassBegin,
   const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(pvr_volcanic_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(pvr_volcanic_framebuffer, fb, pRenderPassBegin->framebuffer);

   if (unlikely(cmd->dyn_defer.pending)) {
      struct pvr_volcanic_dyn_render_desc desc;
      VkRect2D next_area = { 0 };
      uint32_t color_store_mask = 0U, clear_color_mask = 0U;
      bool depth_store = false, stencil_store = false;
      VkImageAspectFlags clear_ds_aspects = 0U;
      if (can_continue_deferred_legacy_render(cmd, pRenderPassBegin,
                                              pSubpassBeginInfo,
                                              &desc, &next_area,
                                              &color_store_mask,
                                              &clear_color_mask,
                                              &depth_store, &stencil_store,
                                              &clear_ds_aspects)) {
         continue_deferred_legacy_render(cmd, pRenderPassBegin, &desc,
                                         next_area, color_store_mask,
                                         clear_color_mask, depth_store,
                                         stencil_store, clear_ds_aspects);
         return;
      }
      pvr_volcanic_flush_deferred_render(cmd);
   }
   if (cmd->status != VK_SUCCESS)
      return;
   cmd->dyn_defer.eligible =
      pass->can_defer_end &&
      describe_legacy_render(cmd, pRenderPassBegin, pSubpassBeginInfo,
                             &cmd->dyn_defer.desc);
   cmd->dyn_defer.is_legacy_rp = cmd->dyn_defer.eligible;
   cmd->render_pass = pass;
   cmd->draw.framebuffer = fb;
   cmd->in_render_pass = true;
   cmd->subpass_idx = 0;
   pvr_volcanic_add_wait_lanes(&cmd->wait_lanes_pending,
                               &cmd->wait_gfx_geom_safe_pending,
                               pass->lanes_before,
                               pass->lanes_before_geom_safe);
   if (unlikely(cmd->device->volcanic.draw_attr) && pass->lanes_before != 0U) {
      cmd->da_wait_reasons_pending |= PVR_DA_BLK_RP_EXT_BEFORE;
      cmd->da_wait_src_stage_pending |= pass->da_before_src_stage;
      cmd->da_wait_dst_stage_pending |= pass->da_before_dst_stage;
      cmd->da_wait_src_access_pending |= pass->da_before_src_access;
      cmd->da_wait_dst_access_pending |= pass->da_before_dst_access;
   }
   cmd->render_area = pRenderPassBegin->renderArea;
   if (pass->attachment_count) {
      cmd->attachments = vk_zalloc(&cmd->vk.pool->alloc,
                                   sizeof(*cmd->attachments) * pass->attachment_count,
                                   8, VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (!cmd->attachments) {
         cmd->status = VK_ERROR_OUT_OF_HOST_MEMORY;
         return;
      }
   }
   const VkRenderPassAttachmentBeginInfo *views =
      vk_find_struct_const(pRenderPassBegin->pNext, RENDER_PASS_ATTACHMENT_BEGIN_INFO);
   for (unsigned i = 0; i < pass->attachment_count; ++i) {
      cmd->attachments[i].view = views && views->attachmentCount
                                    ? pvr_image_view_from_handle(views->pAttachments[i])
                                    : fb->attachments[i];
      if (i < pRenderPassBegin->clearValueCount)
         cmd->attachments[i].clear = pRenderPassBegin->pClearValues[i];
   }
   struct pvr_image *fused_img =
      pvr_volcanic_fbcdc_storage_begin_render_pass(cmd,
                                                   pSubpassBeginInfo->contents);
   begin_subpass(cmd, fused_img != NULL);
   if (fused_img && cmd->status == VK_SUCCESS &&
       !pvr_volcanic_emit_fbcdc_i2i_color_in_pass(
          cmd, fused_img->fbcdc.storage_shadow, fused_img) &&
       cmd->status == VK_SUCCESS) {
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
}

static void end_render_with_resolves(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (pvr_volcanic_cmd_buffer_end_sub_cmd(cmd) != VK_SUCCESS ||
       cmd->status != VK_SUCCESS || !cmd->resolve_mask)
      return;

   /* Internal draws replace color_views and ds_view. Snapshot the sources
    * and consume the mask before recording any of those draws.
    */
   const struct pvr_image_view *sources[ARRAY_SIZE(cmd->resolve_views)];
   memcpy(sources, cmd->color_views, sizeof(cmd->color_views));
   sources[PVR_VOLCANIC_RESOLVE_DEPTH] = cmd->ds_view;
   sources[PVR_VOLCANIC_RESOLVE_STENCIL] = cmd->ds_view;
   const VkRect2D area = cmd->render_sub_cmd->render_area;
   const uint32_t layer_count = cmd->render_sub_cmd->layers;
   const uint32_t views = cmd->in_dynamic_rendering
                             ? cmd->dyn_view_mask
                             : cmd->render_pass->subpasses[cmd->subpass_idx].view_mask;
   const uint32_t mask = cmd->resolve_mask;
   cmd->resolve_mask = 0;
   u_foreach_bit(i, mask) {
      const struct pvr_image_view *src = sources[i];
      const struct pvr_image_view *dst = cmd->resolve_views[i];
      const VkImageAspectFlags aspect =
         i == PVR_VOLCANIC_RESOLVE_DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT :
         i == PVR_VOLCANIC_RESOLVE_STENCIL ? VK_IMAGE_ASPECT_STENCIL_BIT :
                                             VK_IMAGE_ASPECT_COLOR_BIT;
      const VkResolveModeFlagBits mode = aspect == VK_IMAGE_ASPECT_COLOR_BIT
                                            ? VK_RESOLVE_MODE_NONE
                                            : cmd->resolve_modes[i];
      u_foreach_bit(layer, views ? views : 1U) {
         const uint32_t layers = views ? 1 : layer_count;
         const VkImageResolve2 region = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_RESOLVE_2,
            .srcSubresource = { aspect, src->vk.base_mip_level,
                                src->vk.base_array_layer + layer, layers },
            .dstSubresource = { aspect, dst->vk.base_mip_level,
                                dst->vk.base_array_layer + layer, layers },
            .srcOffset = { area.offset.x, area.offset.y, 0 },
            .dstOffset = { area.offset.x, area.offset.y, 0 },
            .extent = { area.extent.width, area.extent.height, 1 },
         };
         pvr_volcanic_resolve_image(cmd, vk_image_to_handle(src->vk.image),
                                    vk_image_to_handle(dst->vk.image),
                                    src->vk.format, &region, mode);
         if (cmd->status != VK_SUCCESS)
            return;
      }
   }
}

void PVR_PER_ARCH(CmdNextSubpass2)(VkCommandBuffer commandBuffer,
                                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   if (cmd->status != VK_SUCCESS)
      return;
   cmd->dyn_defer.eligible = false;
   cmd->dyn_defer.is_legacy_rp = false;
   const uint32_t next_idx = cmd->subpass_idx + 1U;
   if (cmd->render_pass &&
       next_idx < cmd->render_pass->subpass_count &&
       cmd->render_pass->subpasses[next_idx].merges_with_prev &&
       cmd->current_sub_cmd &&
       cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      cmd->subpass_idx = next_idx;
      return;
   }
   if (unlikely(cmd->device->volcanic.draw_attr) && cmd->current_sub_cmd &&
       cmd->current_sub_cmd->da_kick_reason == PVR_DA_KR_NONE)
      cmd->current_sub_cmd->da_kick_reason = PVR_DA_KR_SUBPASS;
   end_render_with_resolves(cmd);
   if (cmd->status != VK_SUCCESS)
      return;
   pvr_volcanic_fbcdc_storage_flush(cmd);
   cmd->in_render_pass = true;
   ++cmd->subpass_idx;
   begin_subpass(cmd, false);
}

static bool
can_defer_legacy_render_end(const struct pvr_volcanic_cmd_buffer *cmd)
{
   const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;

   return cmd->dyn_defer.eligible && cmd->dyn_defer.is_legacy_rp &&
          !cmd->dyn_defer.pending && cmd->status == VK_SUCCESS &&
          cmd->in_render_pass && !cmd->in_dynamic_rendering &&
          cmd->render_pass && cmd->render_pass->can_defer_end &&
          !cmd->dyn_defer_block && !cmd->syncing_fbcdc_shadows &&
          !cmd->dirty_fbcdc_shadows && !cmd->resolve_mask &&
          !cmd->draw.occlusion_pool && !cmd->xfb.active && sub &&
          sub == cmd->render_sub_cmd &&
          sub->type == PVR_SUB_CMD_TYPE_GRAPHICS && !sub->next_view &&
          !sub->has_resolve_attachment &&
          !sub->has_fused_fbcdc_recompress &&
          sub->samples <= VK_SAMPLE_COUNT_1_BIT &&
          !sub->gs_pre_compute_sub_cmd && !sub->indirect_draws.size &&
          !sub->has_xfb_writes && !sub->writes_external_bo &&
          !sub->writes_imported_bo && !sub->query_ops.size &&
          !sub->pre_timestamp_ops.size && !sub->post_timestamp_ops.size &&
          !sub->tess_resets.size && !sub->vis_test_base.addr &&
          !sub->copy_release_pending;
}

void PVR_PER_ARCH(CmdEndRenderPass2)(VkCommandBuffer commandBuffer,
                                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   (void)pSubpassEndInfo;
   if (can_defer_legacy_render_end(cmd_buffer)) {
      struct pvr_volcanic_dyn_render_defer *defer = &cmd_buffer->dyn_defer;
      struct pvr_volcanic_sub_cmd *sub = cmd_buffer->current_sub_cmd;
      note_graphics_pass_end(cmd_buffer, sub);
      defer->pending = true;
      defer->is_legacy_rp = true;
      defer->sub = sub;
      typed_memcpy(defer->color_views, cmd_buffer->color_views,
                   ARRAY_SIZE(defer->color_views));
      defer->ds_view = cmd_buffer->ds_view;
      defer->color_store_mask = sub->color_store_mask;
      defer->depth_store = sub->depth_store;
      defer->stencil_store = sub->stencil_store;
      vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->attachments);
      cmd_buffer->attachments = NULL;
      cmd_buffer->render_sub_cmd = NULL;
      cmd_buffer->in_render_pass = false;
      cmd_buffer->render_pass = NULL;
      cmd_buffer->ds_view = NULL;
      cmd_buffer->draw.framebuffer = NULL;
      return;
   }
   cmd_buffer->dyn_defer.eligible = false;
   cmd_buffer->dyn_defer.is_legacy_rp = false;
   if (unlikely(cmd_buffer->device->volcanic.draw_attr) &&
       cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->da_kick_reason == PVR_DA_KR_NONE)
      cmd_buffer->current_sub_cmd->da_kick_reason = PVR_DA_KR_RP_END;
   end_render_with_resolves(cmd_buffer);
   if (cmd_buffer->render_pass) {
      const struct pvr_volcanic_render_pass *pass = cmd_buffer->render_pass;
      if (pass->external_geom_wait_frag ||
          (pass->external_geom_hazard_check &&
           !can_check_geom_hazard(cmd_buffer)))
         cmd_buffer->geom_wait_frag_pending = true;
      else if (pass->external_geom_hazard_check)
         cmd_buffer->geom_hazard_check_pending = true;
      pvr_volcanic_add_wait_lanes(&cmd_buffer->wait_lanes_pending,
                                  &cmd_buffer->wait_gfx_geom_safe_pending,
                                  pass->lanes_after,
                                  pass->lanes_after_geom_safe &&
                                     !pass->external_geom_wait_frag &&
                                     can_check_geom_hazard(cmd_buffer));
      if (unlikely(cmd_buffer->device->volcanic.draw_attr) &&
          cmd_buffer->render_pass->lanes_after != 0U) {
         cmd_buffer->da_wait_reasons_pending |= PVR_DA_BLK_RP_EXT_AFTER;
         cmd_buffer->da_wait_src_stage_pending |=
            cmd_buffer->render_pass->da_after_src_stage;
         cmd_buffer->da_wait_dst_stage_pending |=
            cmd_buffer->render_pass->da_after_dst_stage;
         cmd_buffer->da_wait_src_access_pending |=
            cmd_buffer->render_pass->da_after_src_access;
         cmd_buffer->da_wait_dst_access_pending |=
            cmd_buffer->render_pass->da_after_dst_access;
      }
   }
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->attachments);
   cmd_buffer->attachments = NULL;
   cmd_buffer->render_sub_cmd = NULL;
   cmd_buffer->in_render_pass = false;
   cmd_buffer->render_pass = NULL;
   cmd_buffer->ds_view = NULL;
   cmd_buffer->draw.framebuffer = NULL;
}

/* ZLS has one load/store base per aspect. Keep the multisample image
 * there and resolve from it after the render, even for a discard store.
 */
static bool record_ds_resolve(struct pvr_volcanic_cmd_buffer *cmd,
                              const VkRenderingAttachmentInfo *att,
                              unsigned slot)
{
   if (att->resolveMode == VK_RESOLVE_MODE_NONE || !att->resolveImageView)
      return false;
   cmd->resolve_modes[slot] = att->resolveMode;

   cmd->resolve_mask |= BITFIELD_BIT(slot);
   cmd->resolve_views[slot] = pvr_image_view_from_handle(att->resolveImageView);
   return true;
}

#define PVR_VOLCANIC_DEFER_RENDERING_FLAGS \
   (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT | \
    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT | \
    VK_RENDERING_CONTENTS_INLINE_BIT_KHR)

/* Describe an attachment for comparison. Fail for those whose render
 * CmdEndRendering() must close: resolves, multisampling, external memory
 * and moved FBCDC storage shadows.
 */
static bool
describe_dyn_render_att(const struct pvr_volcanic_cmd_buffer *cmd,
                        const VkRenderingAttachmentInfo *att,
                        struct pvr_volcanic_dyn_render_att *desc)
{
   memset(desc, 0, sizeof(*desc));
   if (!att || att->imageView == VK_NULL_HANDLE)
      return true;

   if (att->pNext || att->resolveMode != VK_RESOLVE_MODE_NONE)
      return false;
   VK_FROM_HANDLE(pvr_image_view, iv, att->imageView);
   return iv && describe_render_view(cmd, iv, att->imageLayout, desc);
}

static bool
dyn_render_att_target_equal(const struct pvr_volcanic_dyn_render_att *a,
                            const struct pvr_volcanic_dyn_render_att *b)
{
   if (!a->image && !b->image)
      return true;
   return a->image == b->image && a->format == b->format &&
          a->aspects == b->aspects &&
          a->base_mip_level == b->base_mip_level &&
          a->base_array_layer == b->base_array_layer &&
          a->layer_count == b->layer_count;
}

/* Whether CmdEndRendering() may leave the job of this render open. Single
 * view, single sample renders of a primary command buffer only.
 */
static bool
describe_dyn_render(const struct pvr_volcanic_cmd_buffer *cmd,
                    const VkRenderingInfo *info,
                    struct pvr_volcanic_dyn_render_desc *desc)
{
   memset(desc, 0, sizeof(*desc));
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       cmd->dyn_defer_block || cmd->syncing_fbcdc_shadows || info->pNext ||
       (info->flags & ~PVR_VOLCANIC_DEFER_RENDERING_FLAGS) || info->viewMask ||
       info->colorAttachmentCount > PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS ||
       (info->colorAttachmentCount && !info->pColorAttachments))
      return false;

   desc->render_area = info->renderArea;
   desc->layer_count = MAX2(info->layerCount, 1U);
   desc->color_count = info->colorAttachmentCount;
   bool has_view = false;
   for (uint32_t i = 0U; i < desc->color_count; i++) {
      if (!describe_dyn_render_att(cmd, &info->pColorAttachments[i],
                                   &desc->color[i]))
         return false;
      has_view |= desc->color[i].view != VK_NULL_HANDLE;
   }
   if (!describe_dyn_render_att(cmd, info->pDepthAttachment, &desc->depth) ||
       !describe_dyn_render_att(cmd, info->pStencilAttachment, &desc->stencil))
      return false;
   return has_view || desc->depth.view != VK_NULL_HANDLE ||
          desc->stencil.view != VK_NULL_HANDLE;
}

static bool
dyn_render_desc_targets_equal(const struct pvr_volcanic_dyn_render_desc *a,
                              const struct pvr_volcanic_dyn_render_desc *b)
{
   if (a->fb_width != b->fb_width || a->fb_height != b->fb_height ||
       a->layer_count != b->layer_count || a->color_count != b->color_count)
      return false;
   for (uint32_t i = 0U; i < a->color_count; i++) {
      if (!dyn_render_att_target_equal(&a->color[i], &b->color[i]))
         return false;
   }
   return dyn_render_att_target_equal(&a->depth, &b->depth) &&
          dyn_render_att_target_equal(&a->stencil, &b->stencil);
}

/* The tile keeps what the open job has so far. LOAD_OP_CLEAR is handled
 * separately via an in-pass clear_view().
 */
static bool
continued_load_op_ok(VkAttachmentLoadOp op, bool resume)
{
   return resume || op == VK_ATTACHMENT_LOAD_OP_LOAD ||
          op == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
          op == VK_ATTACHMENT_LOAD_OP_NONE_KHR;
}

/* The final store of a continued attachment. The job's store stays when the
 * new instance stores, or neither stores nor discards (STORE_OP_NONE, or a
 * read-only depth/stencil aspect). Only a DONT_CARE of a writable attachment
 * drops it. A store the open job lacks can't be added.
 */
static bool
continued_store(bool stored, bool store, VkAttachmentStoreOp op,
                bool read_only, bool *out)
{
   if (store) {
      *out = true;
      return stored;
   }
   *out = stored && (op != VK_ATTACHMENT_STORE_OP_DONT_CARE || read_only);
   return true;
}

static bool
can_continue_deferred_render(const struct pvr_volcanic_cmd_buffer *cmd,
                             const VkRenderingInfo *info,
                             struct pvr_volcanic_dyn_render_desc *desc_out,
                             VkRect2D *next_area_out,
                             uint32_t *color_store_mask,
                             uint32_t *clear_color_mask,
                             bool *depth_store,
                             bool *stencil_store,
                             VkImageAspectFlags *clear_ds_aspects)
{
   const struct pvr_volcanic_dyn_render_defer *defer = &cmd->dyn_defer;
   const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   struct pvr_volcanic_dyn_render_desc desc;

   if (!defer->pending || defer->is_legacy_rp || cmd->status != VK_SUCCESS || !sub ||
       sub != defer->sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       sub->next_view || cmd->dirty_fbcdc_shadows ||
       !describe_dyn_render(cmd, info, &desc) ||
       !dyn_render_desc_targets_equal(&desc, &defer->desc) ||
       memcmp(cmd->color_views, defer->color_views, sizeof(defer->color_views)))
      return false;

   const bool resume = info->flags & VK_RENDERING_RESUMING_BIT;
   const bool suspend = info->flags & VK_RENDERING_SUSPENDING_BIT;
   const bool can_clear_in_pass =
      !resume && sub->layers == 1U && sub->samples == VK_SAMPLE_COUNT_1_BIT;
   *color_store_mask = 0U;
   *clear_color_mask = 0U;
   for (uint32_t i = 0U; i < desc.color_count; i++) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      bool store;
      if (att->imageView == VK_NULL_HANDLE)
         continue;
      if (!pvr_volcanic_color_layout_is_compatible(defer->desc.color[i].layout) ||
          !pvr_volcanic_color_layout_is_compatible(desc.color[i].layout))
         return false;
      if (!resume && att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         if (!can_clear_in_pass)
            return false;
         *clear_color_mask |= BITFIELD_BIT(i);
      } else if (!continued_load_op_ok(att->loadOp, resume)) {
         return false;
      }
      if (!continued_store(sub->color_store_mask & BITFIELD_BIT(i),
                           suspend || att->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
                           att->storeOp, false, &store))
         return false;
      if (store)
         *color_store_mask |= BITFIELD_BIT(i);
   }
   *depth_store = sub->depth_store;
   *stencil_store = sub->stencil_store;
   *clear_ds_aspects = 0U;
   if (desc.depth.view != VK_NULL_HANDLE) {
      const VkRenderingAttachmentInfo *att = info->pDepthAttachment;
      const bool depth_ro =
         ds_layout_is_read_only(att->imageLayout, VK_IMAGE_ASPECT_DEPTH_BIT);
      if (!pvr_volcanic_ds_att_layout_is_compatible(defer->desc.depth.layout) ||
          !pvr_volcanic_ds_att_layout_is_compatible(desc.depth.layout))
         return false;
      if (!resume && att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         if (!can_clear_in_pass || depth_ro)
            return false;
         *clear_ds_aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
      } else if (!continued_load_op_ok(att->loadOp, resume)) {
         return false;
      }
      if (!continued_store(sub->depth_store,
                           suspend || att->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
                           att->storeOp, depth_ro, depth_store))
         return false;
   }
   if (desc.stencil.view != VK_NULL_HANDLE) {
      const VkRenderingAttachmentInfo *att = info->pStencilAttachment;
      const bool stencil_ro =
         ds_layout_is_read_only(att->imageLayout, VK_IMAGE_ASPECT_STENCIL_BIT);
      if (!pvr_volcanic_ds_att_layout_is_compatible(defer->desc.stencil.layout) ||
          !pvr_volcanic_ds_att_layout_is_compatible(desc.stencil.layout))
         return false;
      if (!resume && att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         if (!can_clear_in_pass || stencil_ro)
            return false;
         *clear_ds_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
      } else if (!continued_load_op_ok(att->loadOp, resume)) {
         return false;
      }
      if (!continued_store(sub->stencil_store,
                           suspend || att->storeOp == VK_ATTACHMENT_STORE_OP_STORE,
                           att->storeOp, stencil_ro, stencil_store))
         return false;
   }

   const VkRect2D next_area =
      rect2d_clamp(info->renderArea, sub->fb_width, sub->fb_height);
   if (continued_clear_is_full_overwrite(sub, next_area, *clear_color_mask,
                                         *clear_ds_aspects))
      return false;
   if (!can_grow_deferred_render_area(sub, next_area))
      return false;

   *desc_out = desc;
   *next_area_out = next_area;
   return true;
}

/* Reopen the job without a store, load or kick in between. It keeps the first
 * instance's loads and clears; only the final stores follow the new one.
 */
static void
continue_deferred_render(struct pvr_volcanic_cmd_buffer *cmd,
                         const VkRenderingInfo *info,
                         const struct pvr_volcanic_dyn_render_desc *desc,
                         VkRect2D next_area,
                         uint32_t color_store_mask,
                         uint32_t clear_color_mask,
                         bool depth_store,
                         bool stencil_store,
                         VkImageAspectFlags clear_ds_aspects)
{
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   const VkRect2D cur_area =
      rect2d_clamp(sub->render_area, sub->fb_width, sub->fb_height);
   const bool grew_area = !rect2d_contains(cur_area, next_area);
   const VkRect2D union_area =
      grew_area ? rect2d_union(cur_area, next_area) : sub->render_area;

   cmd->dyn_defer.pending = false;
   cmd->dyn_defer.desc = *desc;
   cmd->dyn_defer.desc.render_area = union_area;
   cmd->in_render_pass = true;
   cmd->in_dynamic_rendering = true;
   cmd->dyn_view_mask = 0U;
   cmd->resolve_mask = 0U;
   if (!rect2d_equal(cmd->render_area, next_area)) {
      sub->last_dce_sc_valid = false;
      sub->last_ppp_valid = false;
      sub->last_ppp_cache_valid = false;
   }
   cmd->render_area = next_area;
   sub->render_area = union_area;
   cmd->ds_view = cmd->dyn_defer.ds_view;
   cmd->dyn_color_store_mask = color_store_mask;
   cmd->dyn_depth_store = depth_store;
   cmd->dyn_stencil_store = stencil_store;

   for (uint32_t c = 0U; c < desc->color_count; c++) {
      if (cmd->color_views[c])
         (void)pvr_volcanic_fbcdc_storage_attachment(cmd, cmd->color_views[c]);
   }

   if (sub->color_store_mask != color_store_mask ||
       (grew_area && color_store_mask != 0U)) {
      sub->color_store_mask = color_store_mask;
      pvr_volcanic_setup_render_pass_pbe_isp(cmd, sub, sub->rt_dataset,
                                             cmd->color_views, sub->fb_width,
                                             sub->fb_height, NULL);
   }
   if (sub->depth_store != depth_store || sub->stencil_store != stencil_store ||
       (grew_area && cmd->ds_view != NULL)) {
      sub->depth_store = depth_store;
      sub->stencil_store = stencil_store;
      if (cmd->ds_view)
         pvr_volcanic_setup_sub_cmd_zls(sub, cmd->ds_view);
   }
   if (clear_color_mask || clear_ds_aspects) {
      VkClearColorValue colors[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
      u_foreach_bit (c, clear_color_mask)
         colors[c] = info->pColorAttachments[c].clearValue.color;
      VkClearDepthStencilValue ds_val = { 0 };
      if ((clear_ds_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
          info->pDepthAttachment)
         ds_val.depth = info->pDepthAttachment->clearValue.depthStencil.depth;
      if ((clear_ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) &&
          info->pStencilAttachment) {
         ds_val.stencil =
            info->pStencilAttachment->clearValue.depthStencil.stencil;
      }
      emit_continued_clears(cmd, sub, next_area, clear_color_mask, colors,
                            clear_ds_aspects, ds_val);
   }
}

void PVR_PER_ARCH(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   if (unlikely(cmd_buffer->dyn_defer.pending)) {
      struct pvr_volcanic_dyn_render_desc desc;
      VkRect2D next_area = { 0 };
      uint32_t color_store_mask = 0U, clear_color_mask = 0U;
      bool depth_store = false, stencil_store = false;
      VkImageAspectFlags clear_ds_aspects = 0U;
      if (can_continue_deferred_render(cmd_buffer, pRenderingInfo,
                                       &desc, &next_area,
                                       &color_store_mask, &clear_color_mask,
                                       &depth_store, &stencil_store,
                                       &clear_ds_aspects)) {
         continue_deferred_render(cmd_buffer, pRenderingInfo, &desc, next_area,
                                  color_store_mask, clear_color_mask,
                                  depth_store, stencil_store,
                                  clear_ds_aspects);
         return;
      }
      pvr_volcanic_flush_deferred_render(cmd_buffer);
   }
   cmd_buffer->dyn_defer.eligible =
      describe_dyn_render(cmd_buffer, pRenderingInfo, &cmd_buffer->dyn_defer.desc);
   cmd_buffer->dyn_defer.is_legacy_rp = false;

   /* Each segment is a separate render job. Spill live attachments across
    * the break, applying the application's load only on the first segment
    * and its store and resolve only on the last.
    */
   const bool resume = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;
   const bool suspend = pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT;

   struct pvr_image *fused_img =
      pvr_volcanic_fbcdc_storage_begin_rendering(cmd_buffer, pRenderingInfo);

   cmd_buffer->in_render_pass = true;
   cmd_buffer->in_dynamic_rendering = true;
   cmd_buffer->render_area = pRenderingInfo->renderArea;
   cmd_buffer->dyn_view_mask = pRenderingInfo->viewMask;
   cmd_buffer->resolve_mask = 0;
   cmd_buffer->dyn_color_store_mask = 0U;
   cmd_buffer->dyn_depth_store = false;
   cmd_buffer->dyn_stencil_store = false;
   for (struct pvr_volcanic_sub_cmd *sub_cmd = start_render_views(cmd_buffer);
        sub_cmd; sub_cmd = sub_cmd->next_view) {
      sub_cmd->has_fused_fbcdc_recompress = fused_img != NULL;
      sub_cmd->render_area = pRenderingInfo->renderArea;
      sub_cmd->samples = VK_SAMPLE_COUNT_1_BIT;
      sub_cmd->layers = pRenderingInfo->viewMask ? 1U : MAX2(pRenderingInfo->layerCount, 1U);
      sub_cmd->has_resolve_attachment = false;
      sub_cmd->color_clear_mask = 0U;
      sub_cmd->color_load_mask = 0U;
      sub_cmd->color_store_mask = 0U;
      sub_cmd->depth_clear = false;
      sub_cmd->stencil_clear = false;
      sub_cmd->depth_load = false;
      sub_cmd->depth_store = false;
      sub_cmd->stencil_load = false;
      sub_cmd->stencil_store = false;

      const uint32_t ccount =
         pRenderingInfo->pColorAttachments
            ? MIN2(pRenderingInfo->colorAttachmentCount,
                   PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS)
            : 0U;
      sub_cmd->clear_value_count = ccount;
      VkFormat color_formats[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { VK_FORMAT_UNDEFINED };
      const struct pvr_image_view *color_views[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { NULL };
      const struct pvr_image_view *first_color_iview = NULL;
      for (uint32_t i = 0; i < ccount; i++) {
         const VkRenderingAttachmentInfo *att =
            &pRenderingInfo->pColorAttachments[i];
         if (att->imageView == VK_NULL_HANDLE)
            continue;

         const struct pvr_image_view *iv = pvr_volcanic_fbcdc_storage_attachment(
            cmd_buffer, pvr_image_view_from_handle(att->imageView));
         color_views[i] = iv;
         if (!first_color_iview)
            first_color_iview = iv;
         color_formats[i] = iv->vk.format;
         const bool resolve = !suspend && att->resolveMode != VK_RESOLVE_MODE_NONE;
         if (resolve) {
            sub_cmd->has_resolve_attachment = true;
            cmd_buffer->resolve_mask |= BITFIELD_BIT(i);
            cmd_buffer->resolve_views[i] = pvr_image_view_from_handle(att->resolveImageView);
         }
         sub_cmd->clear_values[i] = att->clearValue;
         if ((resume || att->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD) &&
             !(i == 0U && fused_img != NULL))
            sub_cmd->color_load_mask |= (1U << i);
         else if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
            sub_cmd->color_clear_mask |= (1U << i);
         if (suspend || att->storeOp == VK_ATTACHMENT_STORE_OP_STORE || resolve) {
            sub_cmd->color_store_mask |= (1U << i);
            pvr_volcanic_sub_cmd_mark_external_write(sub_cmd, iv);
         }
      }
      cmd_buffer->dyn_color_store_mask = sub_cmd->color_store_mask;
      struct pvr_volcanic_mrt_layout mrt;
      pvr_volcanic_alloc_mrt_layout(&cmd_buffer->device->pdevice->dev_info,
                                    color_formats, ccount, &mrt);
      unsigned pout_dwords = mrt.tile_buffer_regs;
      sub_cmd->pout_dwords = pout_dwords;
      sub_cmd->usc_pixel_output_ctrl = pvr_volcanic_pack_pixel_output_ctrl(
         &cmd_buffer->device->pdevice->dev_info, pout_dwords);
      const struct pvr_image_view *ds_iview = NULL;
      if (pRenderingInfo->pDepthAttachment &&
          pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(pvr_image_view, iv,
                        pRenderingInfo->pDepthAttachment->imageView);
         const VkRenderingAttachmentInfo *depth = pRenderingInfo->pDepthAttachment;
         if (!suspend && (depth->resolveMode != VK_RESOLVE_MODE_NONE ||
                          depth->resolveImageView != VK_NULL_HANDLE)) {
            sub_cmd->has_resolve_attachment = true;
         }
         ds_iview = iv;
         sub_cmd->has_depth_buffer = true;
         sub_cmd->depth_load = resume || depth->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
         sub_cmd->depth_store = suspend || depth->storeOp == VK_ATTACHMENT_STORE_OP_STORE;
         if (!resume && depth->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            sub_cmd->depth_clear = true;
            sub_cmd->ds_clear_value.depth = depth->clearValue.depthStencil.depth;
         }
         sub_cmd->depth_dont_care =
            !resume && !suspend && depth->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
            depth->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE;
      }
      if (pRenderingInfo->pStencilAttachment &&
          pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(pvr_image_view, iv,
                        pRenderingInfo->pStencilAttachment->imageView);
         const VkRenderingAttachmentInfo *stencil = pRenderingInfo->pStencilAttachment;
         if (!suspend && (stencil->resolveMode != VK_RESOLVE_MODE_NONE ||
                          stencil->resolveImageView != VK_NULL_HANDLE)) {
            sub_cmd->has_resolve_attachment = true;
         }
         if (!ds_iview)
            ds_iview = iv;
         sub_cmd->has_stencil_buffer = true;
         sub_cmd->stencil_load = resume || stencil->loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
         sub_cmd->stencil_store = suspend || stencil->storeOp == VK_ATTACHMENT_STORE_OP_STORE;
         if (!resume && stencil->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            sub_cmd->stencil_clear = true;
            sub_cmd->ds_clear_value.stencil = stencil->clearValue.depthStencil.stencil;
         }
         sub_cmd->stencil_dont_care =
            !resume && !suspend && stencil->loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
            stencil->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE;
      }
      if (ds_iview) {
         sub_cmd->ds_format = ds_iview->vk.format;
         if (!suspend && sub_cmd->has_depth_buffer &&
             record_ds_resolve(cmd_buffer, pRenderingInfo->pDepthAttachment,
                               PVR_VOLCANIC_RESOLVE_DEPTH)) {
            sub_cmd->depth_store = true;
            sub_cmd->depth_dont_care = false;
         }
         if (!suspend && sub_cmd->has_stencil_buffer &&
             record_ds_resolve(cmd_buffer, pRenderingInfo->pStencilAttachment,
                               PVR_VOLCANIC_RESOLVE_STENCIL)) {
            sub_cmd->stencil_store = true;
            sub_cmd->stencil_dont_care = false;
         }
         /* A view supplied with mode NONE is not a resolve. */
         sub_cmd->has_resolve_attachment = cmd_buffer->resolve_mask != 0;
      }
      if (sub_cmd->depth_store || sub_cmd->stencil_store)
         pvr_volcanic_sub_cmd_mark_external_write(sub_cmd, ds_iview);
      cmd_buffer->dyn_depth_store = sub_cmd->depth_store;
      cmd_buffer->dyn_stencil_store = sub_cmd->stencil_store;
      cmd_buffer->ds_view = ds_iview;
      const VkImageAspectFlags ds_clear =
         pvr_volcanic_setup_sub_cmd_zls(sub_cmd, ds_iview);
      const uint32_t color_clear =
         setup_partial_color_loads(sub_cmd, color_views);
      uint32_t w = pRenderingInfo->renderArea.extent.width;
      uint32_t h = pRenderingInfo->renderArea.extent.height;
      if (first_color_iview) {
         w = first_color_iview->vk.extent.width;
         h = first_color_iview->vk.extent.height;
      } else if (ds_iview) {
         w = ds_iview->vk.extent.width;
         h = ds_iview->vk.extent.height;
      }
      const struct pvr_image_view *sample_iview =
         first_color_iview ? first_color_iview : ds_iview;
      if (sample_iview) {
         const struct pvr_image *sample_img =
            pvr_image_view_get_image(sample_iview);
         if (sample_img && sample_img->vk.samples > 1)
            sub_cmd->samples = sample_img->vk.samples;
      }
      struct pvr_rt_dataset *rt_dataset = NULL;
      VkResult rt_res = pvr_volcanic_rt_cache_get(
         cmd_buffer->device,
         w,
         h,
         MAX2((uint32_t)sub_cmd->samples, 1U),
         sub_cmd->layers,
         &rt_dataset);
      if (rt_res != VK_SUCCESS) {
         cmd_buffer->status = rt_res;
         vk_command_buffer_set_error(&cmd_buffer->vk, rt_res);
         return;
      }
      pvr_volcanic_setup_render_pass_pbe_isp(cmd_buffer,
                                             sub_cmd,
                                             rt_dataset,
                                             color_views,
                                             w,
                                             h,
                                             &mrt);
      if (color_clear || ds_clear)
         clear_partial_attachments(cmd_buffer, sub_cmd, color_clear, ds_clear);
      activate_clear_layers(cmd_buffer, sub_cmd);
   }
   if (fused_img && cmd_buffer->status == VK_SUCCESS &&
       !pvr_volcanic_emit_fbcdc_i2i_color_in_pass(
          cmd_buffer, fused_img->fbcdc.storage_shadow, fused_img) &&
       cmd_buffer->status == VK_SUCCESS) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }
}

/* A render can continue in the next CmdBeginRendering() if its job is still
 * open and nothing could have observed it in between.
 */
static bool
can_defer_render_end(const struct pvr_volcanic_cmd_buffer *cmd)
{
   const struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;

   return cmd->dyn_defer.eligible && !cmd->dyn_defer.pending &&
          cmd->status == VK_SUCCESS && cmd->in_dynamic_rendering &&
          !cmd->dyn_defer_block && !cmd->syncing_fbcdc_shadows &&
          !cmd->dirty_fbcdc_shadows && !cmd->resolve_mask &&
          !cmd->dyn_view_mask && !cmd->draw.occlusion_pool &&
          !cmd->xfb.active && sub && sub == cmd->render_sub_cmd &&
          sub->type == PVR_SUB_CMD_TYPE_GRAPHICS && !sub->next_view &&
          !sub->has_resolve_attachment &&
          !sub->has_fused_fbcdc_recompress &&
          sub->samples <= VK_SAMPLE_COUNT_1_BIT &&
          !sub->gs_pre_compute_sub_cmd && !sub->indirect_draws.size &&
          !sub->has_xfb_writes && !sub->writes_external_bo &&
          !sub->writes_imported_bo && !sub->query_ops.size &&
          !sub->pre_timestamp_ops.size && !sub->post_timestamp_ops.size &&
          !sub->tess_resets.size && !sub->vis_test_base.addr &&
          !sub->copy_release_pending;
}

static void defer_render_end(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_dyn_render_defer *defer = &cmd->dyn_defer;

   /* What closing the job shows later commands, they see right away. */
   note_graphics_pass_end(cmd, cmd->current_sub_cmd);
   defer->pending = true;
   defer->sub = cmd->current_sub_cmd;
   typed_memcpy(defer->color_views, cmd->color_views,
                ARRAY_SIZE(defer->color_views));
   defer->ds_view = cmd->ds_view;
   defer->color_store_mask = cmd->dyn_color_store_mask;
   defer->depth_store = cmd->dyn_depth_store;
   defer->stencil_store = cmd->dyn_stencil_store;
}

static void end_rendering(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                          bool allow_defer)
{
   if (allow_defer && can_defer_render_end(cmd_buffer)) {
      defer_render_end(cmd_buffer);
   } else {
      cmd_buffer->dyn_defer.eligible = false;
      if (unlikely(cmd_buffer->device->volcanic.draw_attr) &&
          cmd_buffer->current_sub_cmd &&
          cmd_buffer->current_sub_cmd->da_kick_reason == PVR_DA_KR_NONE)
         cmd_buffer->current_sub_cmd->da_kick_reason = PVR_DA_KR_RP_END;
      end_render_with_resolves(cmd_buffer);
   }
   cmd_buffer->in_render_pass = false;
   cmd_buffer->in_dynamic_rendering = false;
   cmd_buffer->dyn_color_store_mask = 0U;
   cmd_buffer->dyn_depth_store = false;
   cmd_buffer->dyn_stencil_store = false;
   cmd_buffer->ds_view = NULL;
}

void PVR_PER_ARCH(CmdEndRendering)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   end_rendering(cmd_buffer, true);
}

/* For the driver's own renders, which may destroy their views right after. */
void pvr_volcanic_cmd_end_rendering_now(struct pvr_volcanic_cmd_buffer *cmd)
{
   end_rendering(cmd, false);
}

/* The commands of secondary command buffers are replayed here. Close a
 * deferred render first, and keep their renders from being deferred.
 */
void PVR_PER_ARCH(CmdExecuteCommands)(VkCommandBuffer commandBuffer,
                                      uint32_t commandBufferCount,
                                      const VkCommandBuffer *pCommandBuffers)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);

   pvr_volcanic_flush_deferred_render(cmd_buffer);
   cmd_buffer->dyn_defer_block++;
   vk_common_CmdExecuteCommands(commandBuffer, commandBufferCount,
                                pCommandBuffers);
   cmd_buffer->dyn_defer_block--;
}

/* Queue expansion runs after the preceding job (including semaphore waits).
 * Take a map reference even when the application already has a host mapping,
 * or GPU-bounce non-HOST_VISIBLE buffers via a temporary staging BO.
 */
static VkResult map_draw_buffer(struct pvr_volcanic_cmd_buffer *work,
                                struct pvr_buffer *buffer,
                                VkDeviceSize offset,
                                VkDeviceSize size,
                                bool write,
                                struct pvr_volcanic_bo_cpu_view *view,
                                void **data)
{
   const struct pvr_winsys_vma *vma = buffer ? buffer->vma : NULL;
   if (!vma || !vma->bo || offset > buffer->vk.size || size > buffer->vk.size - offset ||
       vma->bo_offset > vma->bo->size || buffer->vk.size > vma->bo->size - vma->bo_offset)
      return VK_ERROR_MEMORY_MAP_FAILED;
   VkResult result = pvr_volcanic_bo_cpu_view_map(
      work->device,
      work->expand_queue,
      vma->bo,
      buffer->dev_addr.addr + offset,
      vma->bo_offset + offset,
      size,
      write,
      false,
      view);
   if (result != VK_SUCCESS)
      return result;
   *data = view->data;
   return VK_SUCCESS;
}

static VkResult unmap_draw_buffer(struct pvr_volcanic_cmd_buffer *work,
                                  struct pvr_volcanic_bo_cpu_view *view)
{
   return pvr_volcanic_bo_cpu_view_unmap(
      work->device, work->expand_queue, view, &work->expand_accepted);
}

static unsigned xfb_primitive_size(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return 1;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return 2;
   default: return 3;
   }
}

static uint32_t xfb_capacity(const struct pvr_volcanic_cmd_buffer *cmd)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   uint32_t count = UINT32_MAX;
   bool bound = false;
   u_foreach_bit (b, pipe->graphics.xfb_buffers_written) {
      const struct pvr_volcanic_xfb_binding *binding = &cmd->xfb.buffers[b];
      uint32_t stride = pipe->graphics.xfb_strides[b];
      if (!binding->buffer || !stride)
         continue;
      uint32_t start = cmd->xfb.offsets[b];
      uint32_t remaining = binding->size - MIN2(binding->size, start);
      count = MIN2(count, remaining / stride);
      bound = true;
   }
   return bound ? count : 0;
}

/* Preserve the hardware draw and its vertex IDs. Build an inverse mapping
 * from each raw vertex to its positions in the XFB primitive stream.
 */
static VkResult prepare_xfb_map(struct pvr_volcanic_cmd_buffer *cmd,
                                bool indexed, unsigned width, uint32_t first,
                                uint32_t count, uint32_t *vertices,
                                uint32_t *needed_prims_out)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   VkPrimitiveTopology topology =
      (pipe->graphics.has_gs && !pipe->graphics.is_tess)
         ? pipe->graphics.gs_output_topology
         : pipe->graphics.topology;
   const bool tess_ibo =
      indexed && cmd->draw.is_tess_ibo && cmd->draw.tess_ibo_map;
   unsigned n = xfb_primitive_size(topology);
   uint32_t capacity = xfb_capacity(cmd);
   capacity -= capacity % n;
   bool strip = topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
                topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
   bool fan = topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   const bool need_restart_count =
      needed_prims_out &&
      (cmd->xfb_query.active_mask & BITFIELD_BIT(0)) &&
      indexed && pipe->graphics.primitive_restart && !tess_ibo;
   memset(cmd->xfb.shared, 0, sizeof(cmd->xfb.shared));
   *vertices = 0;
   if (needed_prims_out) {
      *needed_prims_out = count < n ? 0 :
         ((strip || fan) ? (count - n + 1) : (count / n));
   }
   if (count < n || (!capacity && !need_restart_count))
      return VK_SUCCESS;
   if (!indexed && !strip && !fan) {
      *vertices = MIN2(count - count % n, capacity);
      return VK_SUCCESS;
   }

   void *indices = NULL;
   struct pvr_volcanic_bo_cpu_view idx_view = { 0 };
   if (indexed) {
      VkDeviceSize offset = (VkDeviceSize)first * width;
      VkDeviceSize bytes = (VkDeviceSize)count * width;
      if (offset > cmd->draw.index_buffer_size || bytes > cmd->draw.index_buffer_size - offset)
         return VK_ERROR_MEMORY_MAP_FAILED;
      if (tess_ibo) {
         indices = (uint8_t *)cmd->draw.tess_ibo_map + offset;
      } else {
         VkResult result = map_draw_buffer(cmd, cmd->draw.index_buffer,
            cmd->draw.index_buffer_offset + offset, bytes, false, &idx_view, &indices);
         if (result != VK_SUCCESS)
            return result;
      }
   }
   uint64_t maximum = (strip || fan) ? (uint64_t)(count - n + 1) * n : count;
   uint32_t limit = MIN2(maximum, capacity);
   /* All shader table offsets are unsigned byte offsets. */
   VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   if (limit > UINT32_MAX / 16)
      goto done;
   uint32_t buckets = 0;
   struct pvr_bo *table = NULL;
   uint32_t *heads = NULL;
   uint32_t *nodes = NULL;
   if (limit > 0) {
      buckets = util_next_power_of_two(MAX2(limit, 2u));
      result = pvr_bo_alloc(cmd->device, cmd->device->heaps.general_heap,
                            (buckets + 2 * (size_t)limit) * sizeof(uint32_t), 16,
                            PVR_BO_ALLOC_FLAG_CPU_MAPPED | PVR_BO_ALLOC_FLAG_GPU_UNCACHED,
                            &table);
      if (result != VK_SUCCESS)
         goto done;
      list_addtail(&table->link, &cmd->bo_list);
      heads = table->bo->map;
      memset(heads, 0, buckets * sizeof(*heads));
      nodes = heads + buckets;
   }
   uint32_t sequence[3], used = 0;
   uint32_t needed_prims = 0;
   bool odd = false;
   const uint32_t restart = width == 4 ? UINT32_MAX : width == 2 ? UINT16_MAX : UINT8_MAX;
   for (uint32_t i = 0; i < count && (limit - *vertices >= n || need_restart_count); ++i) {
      uint32_t key = i;
      if (indexed) {
         key = 0;
         memcpy(&key, (const uint8_t *)indices + (size_t)i * width, width);
         if (pipe->graphics.primitive_restart && !tess_ibo && key == restart) {
            used = 0;
            odd = false;
            continue;
         }
      }
      sequence[used++] = key;
      if (used != n)
         continue;
      needed_prims++;
      if (limit - *vertices >= n) {
         for (unsigned j = 0; j < n; ++j) {
            uint32_t v = sequence[odd && j < 2 ? 1 - j : j];
            uint32_t bucket = v & (buckets - 1);
            nodes[2 * *vertices] = v;
            nodes[2 * *vertices + 1] = heads[bucket];
            heads[bucket] = ++*vertices;
         }
      }
      if (strip) {
         memmove(sequence, sequence + 1, (n - 1) * sizeof(*sequence));
         used = n - 1;
         if (n == 3)
            odd = !odd;
      } else if (fan) {
         sequence[1] = key;
         used = 2;
      } else {
         used = 0;
      }
   }
   if (need_restart_count && needed_prims_out)
      *needed_prims_out = needed_prims;
   /* Finish CPU access before publishing the table to vertex DMA. The
    * command buffer owns its GPU mapping until the draw completes.
    */
   if (table) {
      pvr_bo_cpu_unmap(cmd->device, table);
      cmd->xfb.shared[PVR_VOLCANIC_XFB_MAP_SH] = (uint32_t)table->vma->dev_addr.addr;
      cmd->xfb.shared[PVR_VOLCANIC_XFB_MAP_SH + 1] = table->vma->dev_addr.addr >> 32;
      cmd->xfb.shared[PVR_VOLCANIC_XFB_MAP_SH + 2] = buckets - 1;
   }
   result = VK_SUCCESS;
done:
   if (indexed && !tess_ibo) {
      VkResult unmap = unmap_draw_buffer(cmd, &idx_view);
      if (result == VK_SUCCESS)
         result = unmap;
   }
   return result;
}

static uint32_t prepare_xfb_instance(struct pvr_volcanic_cmd_buffer *cmd, uint32_t vertices)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   VkPrimitiveTopology topology =
      (pipe->graphics.has_gs && !pipe->graphics.is_tess)
         ? pipe->graphics.gs_output_topology
         : pipe->graphics.topology;
   vertices = MIN2(vertices, xfb_capacity(cmd));
   vertices -= vertices % xfb_primitive_size(topology);
   u_foreach_bit (b, pipe->graphics.xfb_buffers_written) {
      const struct pvr_volcanic_xfb_binding *binding = &cmd->xfb.buffers[b];
      if (!binding->buffer || !pipe->graphics.xfb_strides[b])
         continue;
      uint64_t va = binding->buffer->dev_addr.addr + binding->offset;
      uint32_t *desc = &cmd->xfb.shared[4 * b];
      desc[0] = va;
      desc[1] = va >> 32;
      desc[3] = cmd->xfb.offsets[b];
      cmd->xfb.offsets[b] += vertices * pipe->graphics.xfb_strides[b];
      desc[2] = vertices;
   }
   return vertices;
}

static void pvr_volcanic_draw(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                              bool indexed,
                              uint32_t count,
                              uint32_t instance_count,
                              uint32_t first,
                              int32_t vertex_offset,
                              uint32_t first_instance,
                              uint32_t draw_id)
{
   /* The vertex fetch program consumes an unscaled instance ID. For divisors
    * above one, specialize each draw's binding bases for that instance.
    */
   bool capture = cmd_buffer->xfb.active && cmd_buffer->draw.gfx_pipeline &&
                  cmd_buffer->draw.gfx_pipeline->graphics.has_xfb;
   bool split = capture || (cmd_buffer->draw.gfx_pipeline &&
                cmd_buffer->draw.gfx_pipeline->graphics.split_instances);
   if (!count || !instance_count)
      return;
   if (indexed && !cmd_buffer->draw.index_buffer &&
       cmd_buffer->draw.index_buffer_va.addr == PVR_DEV_ADDR_INVALID.addr)
      return;
   const struct pvr_volcanic_dce_non_indexed_draw_data direct = {
      .vertex_count = count,
      .instance_count = split ? 1 : instance_count,
      .first_vertex = first,
      .first_instance = first_instance,
   };
   const unsigned width = cmd_buffer->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT32 ? 4 :
                          cmd_buffer->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT16 ? 2 : 1;
   VkDeviceSize skip = indexed && cmd_buffer->draw.index_buffer_size > UINT32_MAX
                          ? MIN2((VkDeviceSize)first * width, cmd_buffer->draw.index_buffer_size) : 0;
   const struct pvr_volcanic_dce_indexed_draw_data elements = {
      .index_buffer_va = cmd_buffer->draw.index_buffer_va.addr + skip,
      .index_buffer_size = MIN2(cmd_buffer->draw.index_buffer_size - skip, UINT32_MAX),
      .index_type = cmd_buffer->draw.index_type,
      .index_count = count,
      .instance_count = direct.instance_count,
      .first_index = skip ? 0 : first,
      .vertex_offset = vertex_offset,
      .first_instance = first_instance,
   };
   uint32_t vertices = 0;
   uint32_t needed_prims = 0;
   if (capture) {
      cmd_buffer->status = prepare_xfb_map(cmd_buffer, indexed, width, first, count,
                                           &vertices, &needed_prims);
      if (cmd_buffer->status != VK_SUCCESS)
         return;
   }
   for (uint32_t i = 0; i < (split ? instance_count : 1) && cmd_buffer->status == VK_SUCCESS; ++i) {
      if (capture) {
         uint32_t inst_vertices = prepare_xfb_instance(cmd_buffer, vertices);
         if (cmd_buffer->xfb_query.active_mask & BITFIELD_BIT(0)) {
            const struct pvr_volcanic_pipeline *pipe = cmd_buffer->draw.gfx_pipeline;
            VkPrimitiveTopology topology =
               (pipe->graphics.has_gs && !pipe->graphics.is_tess)
                  ? pipe->graphics.gs_output_topology
                  : pipe->graphics.topology;
            unsigned n = xfb_primitive_size(topology);
            cmd_buffer->xfb_query.streams[0].prims_written += inst_vertices / n;
            cmd_buffer->xfb_query.streams[0].prims_needed += needed_prims;
         }
      }
      for (struct pvr_volcanic_sub_cmd *sub = cmd_buffer->current_sub_cmd; sub;
           sub = sub->next_view) {
         pvr_volcanic_emit_dce_draw_common(cmd_buffer, sub, indexed,
                                           indexed ? (const void *)&elements : &direct,
                                           indexed ? sizeof(elements) : sizeof(direct),
                                           i, draw_id, NULL);
         if (cmd_buffer->status != VK_SUCCESS)
            return;
      }
   }
}

enum pvr_volcanic_draw_op {
   PVR_VOLCANIC_DRAW_DIRECT,
   PVR_VOLCANIC_DRAW_INDIRECT,
   PVR_VOLCANIC_DRAW_BYTE_COUNT,
   PVR_VOLCANIC_DRAW_TESS,
   PVR_VOLCANIC_DRAW_TESS_INDIRECT,
   PVR_VOLCANIC_XFB_BEGIN,
   PVR_VOLCANIC_XFB_END,
   PVR_VOLCANIC_XFB_QUERY_BEGIN,
   PVR_VOLCANIC_XFB_QUERY_END,
};

struct pvr_volcanic_counter_ref {
   struct pvr_buffer *buffer;
   VkDeviceSize offset;
};

struct pvr_volcanic_counter_write {
   struct pvr_volcanic_counter_ref ref;
   uint32_t value;
};

struct pvr_volcanic_xfb_query_write {
   struct pvr_query_pool *pool;
   uint32_t query;
   uint64_t prims_written;
   uint64_t prims_needed;
};

struct pvr_volcanic_indirect_draw {
   enum pvr_volcanic_draw_op op;
   struct pvr_volcanic_draw_state state;
   struct vk_dynamic_graphics_state dynamic;
   VkRect2D render_area;
   struct pvr_volcanic_xfb_binding bindings[PVR_XFB_MAX_BUFFERS];
   struct pvr_volcanic_counter_ref counters[PVR_XFB_MAX_BUFFERS];
   struct pvr_query_pool *query_pool;
   uint32_t query_index;
   uint32_t query_stream;
   struct pvr_buffer *buffer;
   struct pvr_buffer *count_buffer;
   VkDeviceSize offset;
   VkDeviceSize count_offset;
   uint32_t count;
   uint32_t stride;
   uint32_t stream_offset;
   uint32_t instance_count;
   uint32_t first_instance;
   uint32_t first;
   uint32_t counter_offset;
   int32_t vertex_offset;
   bool indexed;
   bool has_count_buffer;
   bool xfb_active;
   bool spec_hw_ind;
   uint32_t spec_end_offset;
   const struct pvr_volcanic_tess_params *tess_params_map;
   struct pvr_volcanic_tess_draw_cmd *tess_draw_cmd_map;
   struct pvr_volcanic_tess_patch_desc *tess_patch_desc_map;
   void *tess_ibo_map;
   uint64_t tess_ibo_va;
   uint64_t tess_vbo_va;
   uint32_t tess_patch_count;
   uint32_t tess_chunk_vtx_limit;
   uint32_t tess_chunk_idx_limit;
   uint32_t tess_flags;
};

/* Events and CPU-expanded draws can interrupt both kinds of render pass.
 * Resume from the attachment contents left by the preceding graphics job.
 */
static void resume_render_view(struct pvr_volcanic_cmd_buffer *cmd,
                               struct pvr_volcanic_sub_cmd *sub,
                               const struct pvr_volcanic_sub_cmd *prev)
{
   sub->render_area = prev->render_area;
   sub->samples = prev->samples;
   sub->layers = prev->layers;
   sub->has_resolve_attachment = prev->has_resolve_attachment;
   sub->pout_dwords = prev->pout_dwords;
   sub->usc_pixel_output_ctrl = prev->usc_pixel_output_ctrl;
   sub->color_load_mask = 0U;
   for (uint32_t i = 0U; i < PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS; i++) {
      if (cmd->color_views[i] &&
          ((prev->color_load_mask | prev->color_store_mask) & BITFIELD_BIT(i)))
         sub->color_load_mask |= BITFIELD_BIT(i);
   }
   sub->color_store_mask =
      cmd->in_dynamic_rendering ? cmd->dyn_color_store_mask : prev->color_store_mask;
   sub->has_depth_buffer = prev->has_depth_buffer;
   sub->has_stencil_buffer = prev->has_stencil_buffer;
   sub->ds_format = prev->ds_format;
   sub->depth_load =
      prev->depth_load || (prev->has_depth_buffer && prev->depth_store);
   sub->depth_store =
      cmd->in_dynamic_rendering ? cmd->dyn_depth_store : prev->depth_store;
   sub->depth_dont_care = prev->depth_dont_care && !sub->depth_load;
   sub->stencil_load =
      prev->stencil_load || (prev->has_stencil_buffer && prev->stencil_store);
   sub->stencil_store =
      cmd->in_dynamic_rendering ? cmd->dyn_stencil_store : prev->stencil_store;
   sub->stencil_dont_care = prev->stencil_dont_care && !sub->stencil_load;
   if (cmd->ds_view) {
      pvr_volcanic_setup_sub_cmd_zls(sub, cmd->ds_view);
   } else {
      sub->zls_configured = prev->zls_configured;
      sub->zls_packed_ds = prev->zls_packed_ds;
      sub->zls_has_depth = prev->zls_has_depth;
      sub->zls_has_stencil = prev->zls_has_stencil;
      sub->zls_ds_addr = prev->zls_ds_addr;
      sub->zls_array_pitch = prev->zls_array_pitch;
      sub->sls_ds_addr = prev->sls_ds_addr;
      sub->sls_array_pitch = prev->sls_array_pitch;
      sub->isp_zlsctl = prev->isp_zlsctl;
      memcpy(sub->zls_words, prev->zls_words, sizeof(sub->zls_words));
      sub->pr_isp_zlsctl = prev->pr_isp_zlsctl;
      memcpy(sub->pr_zls_words, prev->pr_zls_words, sizeof(sub->pr_zls_words));
      sub->isp_zload_store_base = prev->isp_zload_store_base;
      sub->isp_stencil_load_store_base = prev->isp_stencil_load_store_base;
      sub->zls_stride = prev->zls_stride;
      sub->sls_stride = prev->sls_stride;
   }
   sub->prof_started = prev->prof_started;
   sub->prof_part = prev->prof_part ? prev->prof_part + 1U : 0U;
   sub->prof_part_hash = prev->prof_part_hash;
   sub->writes_external_bo = prev->writes_external_bo;
   sub->writes_imported_bo = prev->writes_imported_bo;
   pvr_volcanic_copy_written_imported_bos(sub, prev);
   if (prev->rt_dataset)
      p_atomic_inc(&prev->rt_dataset->ref_count);
   pvr_volcanic_setup_render_pass_pbe_isp(cmd, sub, prev->rt_dataset,
                                          cmd->color_views, prev->fb_width,
                                          prev->fb_height, NULL);
}

static struct pvr_volcanic_sub_cmd *
ensure_graphics_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd)
{
   if (cmd->status != VK_SUCCESS || !cmd->in_render_pass)
      return NULL;
   if (cmd->current_sub_cmd && cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS)
      return cmd->current_sub_cmd;

   const struct pvr_volcanic_sub_cmd *prev = cmd->render_sub_cmd;
   if (!prev)
      return NULL;
   for (struct pvr_volcanic_sub_cmd *sub = start_render_views(cmd); sub;
        sub = sub->next_view, prev = prev->next_view) {
      assert(prev && prev->view_index == sub->view_index);
      resume_render_view(cmd, sub, prev);
   }
   return cmd->status == VK_SUCCESS ? cmd->current_sub_cmd : NULL;
}

/* Like ensure_graphics_sub_cmd(), for the next draw. When the kick profiler
 * splits this render, a draw with another fragment shader gets a new job.
 */
static struct pvr_volcanic_sub_cmd *
ensure_draw_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd)
{
   struct pvr_volcanic_sub_cmd *sub = ensure_graphics_sub_cmd(cmd);
   struct pvr_device *device = cmd->device;
   if (likely(!device->volcanic.prof_split_hash) || !sub ||
       !cmd->draw.gfx_pipeline)
      return sub;

   const uint32_t hash = cmd->draw.gfx_pipeline->graphics.prof_frag_hash;
   if (!sub->prof_started) {
      /* Leave every second render whole, to compare the parts with. */
      sub->prof_started = true;
      if (hash == device->volcanic.prof_split_hash && !sub->next_view &&
          (p_atomic_inc_return(&device->volcanic.prof_split_count) & 1U))
         sub->prof_part = 1U;
   } else if (sub->prof_part && hash != sub->prof_part_hash &&
              !cmd->draw.occlusion_pool && !cmd->xfb.active) {
      pvr_volcanic_split_render(cmd);
      sub = ensure_graphics_sub_cmd(cmd);
      if (!sub)
         return NULL;
   }
   sub->prof_part_hash = hash;
   return sub;
}

/* A deferred draw can change state between two recorded draws, and vice
 * versa. Delta packets are valid only within one uninterrupted run.
 */
static void invalidate_draw_packets(struct pvr_volcanic_sub_cmd *sub)
{
   sub->last_dce_sc_valid = false;
   sub->last_ppp_valid = false;
   sub->last_ppp_cache_valid = false;
   sub->last_vs_sh_valid = false;
   sub->last_vs_qws_valid = false;
}

static struct pvr_volcanic_sub_cmd *
prepare_draw_op(struct pvr_volcanic_cmd_buffer *cmd, enum pvr_volcanic_draw_op op)
{
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   if (cmd->status != VK_SUCCESS)
      return NULL;
   if (sub && sub->has_xfb_writes &&
       (op == PVR_VOLCANIC_DRAW_INDIRECT ||
        op == PVR_VOLCANIC_DRAW_TESS_INDIRECT ||
        op == PVR_VOLCANIC_DRAW_BYTE_COUNT)) {
      if (pvr_volcanic_cmd_buffer_end_sub_cmd(cmd) != VK_SUCCESS)
         return NULL;
   }
   return ensure_draw_sub_cmd(cmd);
}

static struct pvr_volcanic_indirect_draw *
record_view_op(struct pvr_volcanic_cmd_buffer *cmd,
               struct pvr_volcanic_sub_cmd *sub, enum pvr_volcanic_draw_op op)
{
   struct pvr_volcanic_push_set *push_set = &cmd->push_set_gfx;
   const struct pvr_descriptor_set *push_snapshot = NULL;
   if (push_set->bound &&
       cmd->draw.gfx_desc_sets[push_set->bound_set] == push_set->set) {
      push_snapshot = pvr_volcanic_push_set_snapshot(cmd, push_set);
      if (!push_snapshot)
         return NULL;
   }

   /* A begin only reads counters. Captured draws and end-counter writes
    * must finish before another draw reads its arguments on the CPU.
    */
   sub->has_xfb_writes |= cmd->xfb.active;
   sub->serial_indirect |= op != PVR_VOLCANIC_DRAW_INDIRECT || cmd->xfb.active ||
                           (cmd->render_pass && cmd->render_pass->has_dependencies) ||
                           (cmd->draw.gfx_pipeline && cmd->draw.gfx_pipeline->graphics.has_gs);
   invalidate_draw_packets(sub);
   struct pvr_volcanic_indirect_draw *draw =
      util_dynarray_grow(&sub->indirect_draws, struct pvr_volcanic_indirect_draw, 1);
   if (!draw) {
      cmd->status = VK_ERROR_OUT_OF_HOST_MEMORY;
      return NULL;
   }
   *draw = (struct pvr_volcanic_indirect_draw){
      .op = op,
      .xfb_active = cmd->xfb.active,
      .state = cmd->draw,
      .dynamic = cmd->vk.dynamic_graphics_state,
      .render_area = cmd->render_area,
      .stream_offset = sub->control_stream.deferred_cs_mem.size,
   };
   if (push_snapshot)
      draw->state.gfx_desc_sets[push_set->bound_set] = push_snapshot;
   /* A deferred draw may change ISPCTL between two recorded direct draws. */
   if (sub->vis_test_base.addr)
      sub->last_ppp_valid = false;
   memcpy(draw->bindings, cmd->xfb.buffers, sizeof(draw->bindings));
   return draw;
}

/* Tessellation, geometry shaders and transform feedback are single-view. */
static struct pvr_volcanic_indirect_draw *
record_draw_op(struct pvr_volcanic_cmd_buffer *cmd, enum pvr_volcanic_draw_op op)
{
   struct pvr_volcanic_sub_cmd *sub = prepare_draw_op(cmd, op);
   return sub ? record_view_op(cmd, sub, op) : NULL;
}

static uint32_t
pvr_volcanic_gs_prim_count(VkPrimitiveTopology topo, uint32_t count)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      return count;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return count / 2U;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return count >= 2U ? count - 1U : 0U;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return count / 3U;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return count >= 3U ? count - 2U : 0U;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      return count / 4U;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return count >= 4U ? count - 3U : 0U;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      return count / 6U;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return count >= 6U ? (count - 4U) / 2U : 0U;
   default:
      return 0U;
   }
}

static struct pvr_volcanic_sub_cmd *
pvr_volcanic_ensure_gs_pre_compute_sub_cmd(struct pvr_volcanic_cmd_buffer *cmd,
                                           struct pvr_volcanic_sub_cmd *gfx_sub)
{
   if (gfx_sub->gs_pre_compute_sub_cmd)
      return gfx_sub->gs_pre_compute_sub_cmd;

   struct pvr_volcanic_sub_cmd *gs_sub =
      vk_zalloc(&cmd->vk.pool->alloc, sizeof(*gs_sub), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!gs_sub) {
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   gs_sub->type = PVR_SUB_CMD_TYPE_COMPUTE;
   gs_sub->is_gs_pre_compute = true;
   gs_sub->geom_wait_frag =
      (gfx_sub->geom_wait_frag && !gfx_sub->geom_wait_frag_defer_to_queue) ||
      cmd->geom_wait_frag_pending;
   gs_sub->simultaneous_use =
      (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0U;
   gs_sub->transfer_ops = UTIL_DYNARRAY_INIT;
   gs_sub->shmem_patches = UTIL_DYNARRAY_INIT;
   gs_sub->indirect_draws = UTIL_DYNARRAY_INIT;
   gs_sub->query_ops = UTIL_DYNARRAY_INIT;
   gs_sub->pre_timestamp_ops = UTIL_DYNARRAY_INIT;
   gs_sub->post_timestamp_ops = UTIL_DYNARRAY_INIT;
   gs_sub->tess_resets = UTIL_DYNARRAY_INIT;
   gs_sub->gs_compact_ops = UTIL_DYNARRAY_INIT;
   gs_sub->tess_batch_ops = UTIL_DYNARRAY_INIT;
   pvr_csb_init(cmd->device, PVR_CMD_STREAM_TYPE_COMPUTE, &gs_sub->control_stream);
   if (cmd->device->volcanic.recycle_csb_bos)
      gs_sub->control_stream.recycle_bo_list = &cmd->free_csb_bos;
   /* Insert immediately before gfx_sub so CDM completes before TA/3D reads out_vbo. */
   list_addtail(&gs_sub->link, &gfx_sub->link);
   gfx_sub->gs_pre_compute_sub_cmd = gs_sub;
   return gs_sub;
}

static VkResult
pvr_volcanic_scatter_gs_stream_xfb(
   struct pvr_volcanic_cmd_buffer *work,
   const struct pvr_volcanic_pipeline *pipe,
   const uint32_t stream_counts[PVR_VOLCANIC_XFB_MAX_STREAMS],
   void *const stream_maps[PVR_VOLCANIC_XFB_MAX_STREAMS])
{
   if (!work->xfb.active || !pipe || !pipe->graphics.gs_xfb_streams_written)
      return VK_SUCCESS;

   const uint32_t align = pipe->graphics.gs_out_verts_per_prim;
   u_foreach_bit (s, pipe->graphics.gs_xfb_streams_written) {
      const uint32_t *src_dwords = stream_maps[s];
      const uint32_t src_stride_dw = pipe->graphics.gs_xfb_stream_dwords[s];
      if (!src_dwords || src_stride_dw == 0U)
         continue;

      /* A primitive is captured only if all buffers of the stream fit. */
      uint32_t buffers = pipe->graphics.gs_xfb_buffers[s];
      uint32_t needed_vtx = stream_counts[s];
      uint32_t emit_vtx = needed_vtx;
      u_foreach_bit (b, buffers) {
         const struct pvr_volcanic_xfb_binding *binding = &work->xfb.buffers[b];
         const uint32_t stride = pipe->graphics.gs_xfb_strides[b];
         if (!binding->buffer || !stride) {
            buffers &= ~BITFIELD_BIT(b);
            continue;
         }
         const uint32_t start = work->xfb.offsets[b];
         const uint32_t remaining = binding->size - MIN2(binding->size, start);
         emit_vtx = MIN2(emit_vtx, remaining / stride);
      }
      emit_vtx -= emit_vtx % align;
      if (work->xfb_query.active_mask & BITFIELD_BIT(s)) {
         work->xfb_query.streams[s].prims_written += buffers ? (emit_vtx / align) : 0U;
         work->xfb_query.streams[s].prims_needed += needed_vtx / align;
      }
      if (!emit_vtx)
         continue;

      u_foreach_bit (b, buffers) {
         const struct pvr_volcanic_xfb_binding *binding = &work->xfb.buffers[b];
         const uint32_t dst_stride = pipe->graphics.gs_xfb_strides[b];
         const uint32_t start = work->xfb.offsets[b];
         const uint64_t dst_bytes = (uint64_t)emit_vtx * dst_stride;
         void *dst_map = NULL;
         struct pvr_volcanic_bo_cpu_view xfb_view = { 0 };
         VkResult map_res = map_draw_buffer(
            work, binding->buffer, binding->offset + start, dst_bytes, true, &xfb_view, &dst_map);
         if (map_res != VK_SUCCESS)
            return map_res;

         for (uint32_t v = 0U; v < emit_vtx; v++) {
            const uint32_t *v_src = src_dwords + (size_t)v * src_stride_dw;
            uint8_t *v_dst = (uint8_t *)dst_map + (size_t)v * dst_stride;
            for (uint32_t fi = 0U; fi < pipe->graphics.gs_xfb_output_count; fi++) {
               const struct pvr_volcanic_gs_xfb_output *fld =
                  &pipe->graphics.gs_xfb_outputs[fi];
               if (fld->stream != s || fld->buffer != b)
                  continue;
               memcpy(v_dst + fld->dst_byte_offset,
                      v_src + fld->src_dword,
                      fld->num_components * sizeof(uint32_t));
            }
         }

         VkResult unmap_res = unmap_draw_buffer(work, &xfb_view);
         if (unmap_res != VK_SUCCESS)
            return unmap_res;

         work->xfb.offsets[b] += (uint32_t)dst_bytes;
      }
   }
   return VK_SUCCESS;
}

static void
pvr_volcanic_fill_tess_vbos(struct pvr_volcanic_cmd_buffer *cmd,
                            const struct pvr_volcanic_pipeline *pipe,
                            struct pvr_volcanic_tess_params *params)
{
   for (uint32_t b = 0U; b < PVR_VOLCANIC_MAX_VERTEX_BINDINGS; b++) {
      if (!(cmd->draw.vertex_bindings_mask & BITFIELD_BIT(b)) ||
          !cmd->draw.vertex_bindings[b].valid)
         continue;
      uint32_t stride = cmd->draw.vertex_bindings[b].stride;
      if (!pipe->graphics.dynamic_stride) {
         for (uint32_t p = 0U; p < pipe->graphics.vertex_binding_count; p++) {
            if (pipe->graphics.vertex_bindings[p].binding == b) {
               stride = pipe->graphics.vertex_bindings[p].stride;
               break;
            }
         }
      }
      params->vbos[b].addr = cmd->draw.vertex_bindings[b].dev_addr.addr;
      params->vbos[b].stride = stride;
      params->vbos[b].size =
         (uint32_t)MIN2(cmd->draw.vertex_bindings[b].size, UINT32_MAX);
   }
}

static uint32_t
pvr_volcanic_tess_flags_for_draw(const struct pvr_volcanic_cmd_buffer *cmd,
                                 const struct pvr_volcanic_pipeline *pipe)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const uint32_t domain_origin =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN))
         ? dyn->ts.domain_origin
         : pipe->graphics.tess_domain_origin_static;
   bool ccw = pipe->graphics.tess_ccw;
   if (domain_origin != VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT)
      ccw = !ccw;
   return ((uint32_t)pipe->graphics.tess_spacing & 3U) |
          (pipe->graphics.tess_point_mode ? (1U << 2) : 0U) |
          (ccw ? (1U << 3) : 0U);
}

static uint32_t
pvr_volcanic_tess_patch_cp_for_draw(const struct pvr_volcanic_cmd_buffer *cmd,
                                    const struct pvr_volcanic_pipeline *pipe)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t cp =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS))
         ? dyn->ts.patch_control_points
         : pipe->graphics.tess_patch_cp_static;
   return CLAMP(cp, 1U, 32U);
}

/* One read-only 16-bit grid serves every draw of the same orientation.
 * Rebase the post-TES VBO at patch boundaries, never in the middle of a
 * primitive. The application index binding is still needed by the next TCS.
 */
static void pvr_volcanic_draw_tess_grid(struct pvr_volcanic_cmd_buffer *cmd,
                                        uint32_t level, bool swap,
                                        uint32_t patches, uint64_t vbo,
                                        uint32_t stride)
{
   const uint32_t edge = level + 1;
   const uint32_t vertices = edge * edge;
   const uint32_t batch = MIN2(patches, 65536U / vertices);
   const uint32_t indices = 6 * level * level;
   if (cmd->tess_grid.level != level || cmd->tess_grid.swap != swap ||
       cmd->tess_grid.patches < batch) {
      void *map;
      if (pvr_volcanic_alloc_tess_uncached(cmd, batch * indices * 2,
                                            &cmd->tess_grid.va, &map) != VK_SUCCESS)
         return;
      uint16_t *out = map;
      for (uint32_t p = 0; p < batch; ++p) {
         for (uint32_t y = 0; y < level; ++y) {
            for (uint32_t x = 0; x < level; ++x) {
               const uint32_t a = p * vertices + y * edge + x;
               const uint32_t b = a + 1, c = a + edge, d = c + 1;
               *out++ = a;
               *out++ = swap ? c : b;
               *out++ = swap ? b : c;
               *out++ = b;
               *out++ = swap ? c : d;
               *out++ = swap ? d : c;
            }
         }
      }
      cmd->tess_grid.level = level;
      cmd->tess_grid.swap = swap;
      cmd->tess_grid.patches = batch;
      cmd->reset_dirty_flags |= PVR_VOLCANIC_RESET_TESS_GRID;
   }

   const struct pvr_volcanic_draw_state saved = cmd->draw;
   cmd->draw.is_tess_ibo = true;
   cmd->draw.index_buffer_va = PVR_DEV_ADDR(cmd->tess_grid.va);
   cmd->draw.index_buffer_size = batch * indices * 2;
   cmd->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
   for (uint32_t p = 0; p < patches && cmd->status == VK_SUCCESS; p += batch) {
      cmd->draw.gs_out_vbo_va = vbo + (uint64_t)p * vertices * stride;
      pvr_volcanic_draw(cmd, true, MIN2(patches - p, batch) * indices,
                        1, 0, 0, 0, 0);
   }
   cmd->draw = saved;
}

static inline void
pvr_volcanic_diag_set_ind_reason(enum pvr_diag_ind_reason *out,
                                 enum pvr_diag_ind_reason reason)
{
   if (out)
      *out = reason;
}

#define PVR_VOLCANIC_TESS_HW_IND_MAX_CHUNKS 8U

static uint32_t
pvr_volcanic_tess_hw_indirect_max_patches(const struct pvr_volcanic_cmd_buffer *cmd,
                                          const struct pvr_volcanic_sub_cmd *gfx_sub,
                                          const struct pvr_volcanic_pipeline *pipe,
                                          uint32_t tess_flags,
                                          bool allow_single_patch_over_bo_cap,
                                          enum pvr_diag_ind_reason *rsn_out)
{
   if (cmd->status != VK_SUCCESS || !gfx_sub || !pipe || cmd->xfb.active ||
       pipe->graphics.tess_has_gs ||
       (tess_flags & (PVR_VOLCANIC_TESS_GRID_BIT | PVR_VOLCANIC_TESS_COUNT_ONLY_BIT)) ||
       gfx_sub->has_xfb_writes) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OTHER);
      return 0U;
   }

   const bool point_mode = pipe->graphics.tess_point_mode;
   const uint32_t tes_stride_bytes =
      MAX2(pipe->graphics.tess_tes_out_dwords, 1U) * 4U;
   uint32_t max_vtx = 0U, max_idx = 0U;
   pvr_volcanic_tess_max_per_patch_level(pipe->graphics.tess_domain,
                                         pipe->graphics.tess_spacing,
                                         point_mode,
                                         pipe->graphics.tess_max_level,
                                         &max_vtx, &max_idx);
   if (max_vtx == 0U) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OVF);
      return 0U;
   }

   const uint32_t vtx_cap =
      MAX2(4225U, MIN2(262144U, (16U << 20) / MAX2(tes_stride_bytes, 16U)));
   uint64_t max_patches = vtx_cap / max_vtx;
   if (!point_mode && max_idx > 0U)
      max_patches = MIN2(max_patches, 1048576ULL / max_idx);

   if (max_patches == 0ULL) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OVF);
      return 0U;
   }

   /* Single-patch draws already reserve worst-case capacity in
    * pvr_volcanic_tess_limits(). For multi-patch draws, allow up to one
    * cacheable GPU scratch BO to avoid CPU readback.
    */
   if (!allow_single_patch_over_bo_cap) {
      const uint64_t per_patch_bytes =
         (uint64_t)max_vtx * 16ULL +
         (uint64_t)max_idx * 4ULL +
         (pipe->graphics.tess_eval_vs ? 0ULL : (uint64_t)max_vtx * tes_stride_bytes);
      const uint64_t bo_cap = per_patch_bytes
         ? (PVR_VOLCANIC_TESS_GPU_MAX_CACHED_BO_SIZE / per_patch_bytes)
         : UINT64_MAX;
      max_patches = MIN2(max_patches, bo_cap);
   }

   if (max_patches == 0ULL) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OVF);
      return 0U;
   }
   return (uint32_t)MIN2(max_patches, UINT32_MAX);
}

static bool
pvr_volcanic_tess_can_hw_indirect(const struct pvr_volcanic_cmd_buffer *cmd,
                                  const struct pvr_volcanic_sub_cmd *gfx_sub,
                                  const struct pvr_volcanic_pipeline *pipe,
                                  uint64_t patch_count,
                                  uint32_t tess_flags,
                                  enum pvr_diag_ind_reason *rsn_out)
{
   if (patch_count == 0ULL || patch_count > UINT32_MAX) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OTHER);
      return false;
   }
   const uint32_t max_patches =
      pvr_volcanic_tess_hw_indirect_max_patches(cmd, gfx_sub, pipe, tess_flags,
                                                patch_count == 1ULL, rsn_out);
   if (max_patches == 0U)
      return false;
   if (patch_count > max_patches) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OVF);
      return false;
   }
   return true;
}

static uint32_t
pvr_volcanic_tess_hw_indirect_chunk_plan(const struct pvr_volcanic_cmd_buffer *cmd,
                                         const struct pvr_volcanic_sub_cmd *gfx_sub,
                                         const struct pvr_volcanic_pipeline *pipe,
                                         uint32_t prims_per_inst,
                                         uint32_t batch_insts,
                                         uint32_t tess_flags,
                                         uint32_t *max_patches_out)
{
   if (prims_per_inst == 0U || batch_insts == 0U)
      return 0U;
   const uint32_t max_patches =
      pvr_volcanic_tess_hw_indirect_max_patches(cmd, gfx_sub, pipe, tess_flags,
                                                false, NULL);
   if (max_patches == 0U)
      return 0U;

   uint64_t chunks = 0ULL;
   if (prims_per_inst <= max_patches) {
      const uint32_t insts_per_chunk = MAX2(max_patches / prims_per_inst, 1U);
      chunks = DIV_ROUND_UP(batch_insts, insts_per_chunk);
   } else {
      if (batch_insts > PVR_VOLCANIC_TESS_HW_IND_MAX_CHUNKS)
         return 0U;
      const uint64_t chunks_per_inst = DIV_ROUND_UP(prims_per_inst, max_patches);
      chunks = (uint64_t)batch_insts * chunks_per_inst;
   }
   if (chunks == 0ULL || chunks > PVR_VOLCANIC_TESS_HW_IND_MAX_CHUNKS)
      return 0U;
   if (max_patches_out)
      *max_patches_out = max_patches;
   return (uint32_t)chunks;
}

static void
pvr_volcanic_emit_tess_hw_indirect_draw(struct pvr_volcanic_cmd_buffer *cmd,
                                        struct pvr_volcanic_sub_cmd *gfx_sub,
                                        const struct pvr_volcanic_pipeline *pipe,
                                        const struct pvr_volcanic_tess_params *params_map,
                                        uint64_t tes_vbo_va,
                                        uint64_t ibo_va,
                                        uint32_t c_idx_lim)
{
   const bool point_mode = pipe->graphics.tess_point_mode;
   const struct pvr_volcanic_draw_state saved = cmd->draw;
   cmd->draw.gs_out_vbo_va = tes_vbo_va;
   cmd->draw.is_tess_ibo = !point_mode;
   cmd->draw.tess_ibo_map = NULL;
   if (pipe->graphics.tess_eval_vs)
      cmd->draw.tess_patch_buf_va = params_map->patch_buf_va;
   if (!point_mode) {
      cmd->draw.index_buffer_va = PVR_DEV_ADDR(ibo_va);
      cmd->draw.index_buffer_size = (uint64_t)c_idx_lim * 4U;
      cmd->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
   }
   const struct pvr_volcanic_hw_indirect_info hw_ind = {
      .draw_data_addr = PVR_DEV_ADDR(
         params_map->draw_cmd_va +
         offsetof(struct pvr_volcanic_tess_draw_cmd, hw_draw)),
      .draw_count = 1U,
      .driver_internal = true,
   };
   pvr_volcanic_emit_dce_draw_common(
      cmd, gfx_sub, !point_mode, NULL, 0U, 0U, 0U, &hw_ind);
   cmd->draw = saved;
}

struct pvr_volcanic_tess_batch_op {
   uint64_t params_va;
   uint64_t prefix_blocks_va;
   uint32_t prefix_blocks;
   uint32_t patch_count;
   uint32_t tes_group_x;
   const struct pvr_volcanic_pipeline *tess_gen_pipeline;
   const struct pvr_volcanic_pipeline *tes_cs_pipeline;
   const struct pvr_volcanic_pipeline *gfx_pipeline;
   bool tess_eval_vs;
   const struct pvr_descriptor_set *gfx_desc_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t gfx_dyn_offsets[PVR_MAX_DESCRIPTOR_SETS][PVR_MAX_DYNAMIC_BUFFERS];
   uint8_t push_constants[PVR_MAX_PUSH_CONSTANTS_SIZE];
   uint32_t push_constants_size;
};

static bool
pvr_volcanic_cs_may_write_mem(const struct pvr_volcanic_cmd_buffer *cmd,
                              const struct pvr_volcanic_pipeline *cs)
{
   if (!cs)
      return true;
   u_foreach_bit (s, cs->compute.desc_set_used_mask) {
      if (s >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      const struct pvr_descriptor_set *set = cmd->draw.gfx_desc_sets[s];
      if (!set || !set->layout)
         continue;
      if (set->layout->has_update_after_bind ||
          set->layout->has_mutable_descriptor)
         return true;
      for (unsigned b = 0; b < set->layout->binding_count; b++) {
         switch (set->layout->bindings[b].type) {
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

static bool
pvr_volcanic_cs_uses_push_set(const struct pvr_volcanic_cmd_buffer *cmd,
                              const struct pvr_volcanic_pipeline *cs)
{
   if (!cmd->push_set_gfx.bound || !cmd->push_set_gfx.set || !cs)
      return false;
   u_foreach_bit (s, cs->compute.desc_set_used_mask) {
      if (s < PVR_MAX_DESCRIPTOR_SETS &&
          cmd->draw.gfx_desc_sets[s] == cmd->push_set_gfx.set)
         return true;
   }
   return false;
}

static void
pvr_volcanic_flush_tess_batch(struct pvr_volcanic_cmd_buffer *cmd,
                              struct pvr_volcanic_sub_cmd *comp_sub)
{
   if (!comp_sub || !comp_sub->tess_batch_ops.size)
      return;

   if (cmd->status != VK_SUCCESS) {
      util_dynarray_clear(&comp_sub->tess_batch_ops);
      return;
   }

   bool any_serial_prefix = false;
   bool any_parallel_prefix = false;
   util_dynarray_foreach (&comp_sub->tess_batch_ops,
                          struct pvr_volcanic_tess_batch_op, op) {
      if (op->prefix_blocks_va)
         any_parallel_prefix = true;
      else
         any_serial_prefix = true;
   }

   struct pvr_volcanic_pipeline *prefix_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_block_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_scan_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_add_pipe = NULL;
   VkResult res = VK_SUCCESS;
   if (any_serial_prefix)
      res = pvr_volcanic_get_tess_prefix_pipeline(cmd->device, &prefix_pipe);
   if (res == VK_SUCCESS && any_parallel_prefix) {
      res = pvr_volcanic_get_tess_prefix_parallel_pipelines(
         cmd->device, &prefix_block_pipe, &prefix_scan_pipe, &prefix_add_pipe);
   }
   if (res != VK_SUCCESS) {
      cmd->status = res;
      util_dynarray_clear(&comp_sub->tess_batch_ops);
      return;
   }

   /* 1. Single CDM fence after all queued Pass 1 (tcs_cs) dispatches. */
   pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

   /* 2. Emit Pass 1.5 (serial for small draws, block scan for large draws). */
   comp_sub->cdm_batch_independent = true;
   util_dynarray_foreach (&comp_sub->tess_batch_ops,
                          struct pvr_volcanic_tess_batch_op, op) {
      if (cmd->status != VK_SUCCESS)
         break;
      if (op->prefix_blocks_va) {
         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            prefix_block_pipe,
                                            op->prefix_blocks, 1U, 1U,
                                            false, op->params_va);
      } else {
         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            prefix_pipe,
                                            1U, 1U, 1U,
                                            false, op->params_va);
      }
   }
   comp_sub->cdm_batch_independent = false;
   if (cmd->status != VK_SUCCESS) {
      util_dynarray_clear(&comp_sub->tess_batch_ops);
      return;
   }

   if (any_parallel_prefix) {
      /* 2b. Single-WG exclusive scan of block totals per large draw. */
      pvr_volcanic_emit_cdm_fence(cmd, comp_sub);
      comp_sub->cdm_batch_independent = true;
      util_dynarray_foreach (&comp_sub->tess_batch_ops,
                             struct pvr_volcanic_tess_batch_op, op) {
         if (cmd->status != VK_SUCCESS)
            break;
         if (!op->prefix_blocks_va)
            continue;
         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            prefix_scan_pipe,
                                            1U, 1U, 1U,
                                            false, op->params_va);
      }
      comp_sub->cdm_batch_independent = false;
      if (cmd->status != VK_SUCCESS) {
         util_dynarray_clear(&comp_sub->tess_batch_ops);
         return;
      }

      /* 2c. Parallel block-offset add back into patch_desc. */
      pvr_volcanic_emit_cdm_fence(cmd, comp_sub);
      comp_sub->cdm_batch_independent = true;
      util_dynarray_foreach (&comp_sub->tess_batch_ops,
                             struct pvr_volcanic_tess_batch_op, op) {
         if (cmd->status != VK_SUCCESS)
            break;
         if (!op->prefix_blocks_va)
            continue;
         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            prefix_add_pipe,
                                            op->prefix_blocks, 1U, 1U,
                                            false, op->params_va);
      }
      comp_sub->cdm_batch_independent = false;
      if (cmd->status != VK_SUCCESS) {
         util_dynarray_clear(&comp_sub->tess_batch_ops);
         return;
      }
   }

   /* 3. Single CDM fence after all Pass 1.5 dispatches. */
   pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

   /* 4. Emit all Pass 2 (tess_gen) dispatches in parallel. */
   bool any_tes_cs = false;
   comp_sub->cdm_batch_independent = true;
   util_dynarray_foreach (&comp_sub->tess_batch_ops,
                          struct pvr_volcanic_tess_batch_op, op) {
      if (cmd->status != VK_SUCCESS)
         break;
      if (!op->tess_eval_vs)
         any_tes_cs = true;
      pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                         op->tess_gen_pipeline,
                                         DIV_ROUND_UP(op->patch_count, 64U), 1U, 1U,
                                         false, op->params_va);
   }
   comp_sub->cdm_batch_independent = false;
   if (cmd->status != VK_SUCCESS || !any_tes_cs) {
      util_dynarray_clear(&comp_sub->tess_batch_ops);
      return;
   }

   /* 5. Single CDM fence after all Pass 2 dispatches. */
   pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

   /* 6. Emit all Pass 3 (tes_cs) dispatches in parallel with snapshotted state. */
   const struct pvr_volcanic_pipeline *saved_gfx_pipe = cmd->draw.gfx_pipeline;
   const struct pvr_descriptor_set *saved_sets[PVR_MAX_DESCRIPTOR_SETS];
   uint32_t saved_dyn[PVR_MAX_DESCRIPTOR_SETS][PVR_MAX_DYNAMIC_BUFFERS];
   uint8_t saved_pc[PVR_MAX_PUSH_CONSTANTS_SIZE];
   const uint32_t saved_pc_size = cmd->draw.push_constants_size;
   memcpy(saved_sets, cmd->draw.gfx_desc_sets, sizeof(saved_sets));
   memcpy(saved_dyn, cmd->draw.gfx_dynamic_offsets, sizeof(saved_dyn));
   memcpy(saved_pc, cmd->draw.push_constants, sizeof(saved_pc));

   comp_sub->cdm_batch_independent = true;
   util_dynarray_foreach (&comp_sub->tess_batch_ops,
                          struct pvr_volcanic_tess_batch_op, op) {
      if (cmd->status != VK_SUCCESS)
         break;
      if (op->tess_eval_vs)
         continue;
      cmd->draw.gfx_pipeline = op->gfx_pipeline;
      memcpy(cmd->draw.gfx_desc_sets, op->gfx_desc_sets, sizeof(op->gfx_desc_sets));
      memcpy(cmd->draw.gfx_dynamic_offsets, op->gfx_dyn_offsets, sizeof(op->gfx_dyn_offsets));
      memcpy(cmd->draw.push_constants, op->push_constants, sizeof(op->push_constants));
      cmd->draw.push_constants_size = op->push_constants_size;
      pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                         op->tes_cs_pipeline,
                                         op->tes_group_x, 1U, 1U,
                                         true, op->params_va);
   }
   comp_sub->cdm_batch_independent = false;

   cmd->draw.gfx_pipeline = saved_gfx_pipe;
   memcpy(cmd->draw.gfx_desc_sets, saved_sets, sizeof(saved_sets));
   memcpy(cmd->draw.gfx_dynamic_offsets, saved_dyn, sizeof(saved_dyn));
   memcpy(cmd->draw.push_constants, saved_pc, sizeof(saved_pc));
   cmd->draw.push_constants_size = saved_pc_size;

   util_dynarray_clear(&comp_sub->tess_batch_ops);
}

static VkResult
pvr_volcanic_encode_tess_prepass(struct pvr_volcanic_cmd_buffer *cmd,
                                 struct pvr_volcanic_sub_cmd *comp_sub,
                                 const struct pvr_volcanic_pipeline *pipe,
                                 bool indexed,
                                 uint32_t count,
                                 uint32_t instances,
                                 uint32_t first,
                                 int32_t vertex_offset,
                                 uint32_t first_instance,
                                 uint32_t draw_id,
                                 uint32_t patch_cp,
                                 uint32_t first_patch,
                                 uint32_t tess_flags,
                                 bool hw_indirect,
                                 const struct pvr_volcanic_tess_params **params_map_out,
                                 struct pvr_volcanic_tess_draw_cmd **draw_cmd_map_out,
                                 struct pvr_volcanic_tess_patch_desc **patch_desc_map_out,
                                 void **ibo_map_out,
                                 uint64_t *ibo_va_out,
                                 uint64_t *tes_vbo_va_out,
                                 uint32_t *patch_count_out,
                                 uint32_t *chunk_vtx_limit_out,
                                 uint32_t *chunk_idx_limit_out)
{
   const uint32_t prims_per_inst = count / patch_cp;
   const uint64_t total_patches64 = (uint64_t)prims_per_inst * instances;
   if (total_patches64 == 0ULL || total_patches64 > UINT32_MAX)
      return VK_SUCCESS;
   const uint32_t patch_count = (uint32_t)total_patches64;

   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const bool prim_restart =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE))
         ? dyn->ia.primitive_restart_enable
         : pipe->graphics.primitive_restart;

   const bool point_mode = pipe->graphics.tess_point_mode;
   const bool has_gs = pipe->graphics.tess_has_gs;
   const uint32_t tes_stride_bytes =
      MAX2(pipe->graphics.tess_tes_out_dwords, 1U) * 4U;
   const uint32_t level = pipe->graphics.tess_grid_level;
   /* Assign TES ranges in patch order before launching any GS work. */
   if (has_gs)
      tess_flags |= PVR_VOLCANIC_TESS_COUNT_ONLY_BIT;
   const bool grid = tess_flags & PVR_VOLCANIC_TESS_GRID_BIT;
   const bool count_only = tess_flags & PVR_VOLCANIC_TESS_COUNT_ONLY_BIT;
   const struct pvr_volcanic_tess_limits limits =
      pvr_volcanic_tess_limits(patch_count, tes_stride_bytes, level, point_mode);
   uint32_t alloc_vtx = grid ? patch_count * (level + 1) * (level + 1)
                             : limits.vertices;
   uint32_t alloc_idx = grid ? 0 : limits.indices;
   if (hw_indirect && !grid && !count_only) {
      uint32_t max_vtx = 0U, max_idx = 0U;
      pvr_volcanic_tess_max_per_patch_level(pipe->graphics.tess_domain,
                                            pipe->graphics.tess_spacing,
                                            point_mode,
                                            pipe->graphics.tess_max_level,
                                            &max_vtx, &max_idx);
      alloc_vtx = patch_count * max_vtx;
      alloc_idx = point_mode ? 0U : patch_count * max_idx;
   }

   const uint32_t tes_group_x =
      (uint32_t)CLAMP(DIV_ROUND_UP(alloc_vtx, 64U), 1U, 512ULL);
   const uint32_t tes_threads = tes_group_x * 64U;

   const uint64_t vs_scratch_bytes = pipe->graphics.tess_use_global_vs
      ? MAX2((uint64_t)patch_count * MAX2(pipe->graphics.tess_vs_out_dwords, 1U) * 32U * 4U,
             64ULL)
      : 0ULL;
   const uint64_t patch_buf_bytes =
      MAX2((uint64_t)patch_count * MAX2(pipe->graphics.tess_patch_stride_dw, 4U) * 4U,
           64ULL);
   const uint64_t patch_desc_bytes =
      MAX2((uint64_t)patch_count * sizeof(struct pvr_volcanic_tess_patch_desc), 64ULL);

   uint64_t draw_cmd_va = 0ULL;
   void *draw_cmd_raw = NULL;

   uint64_t vs_scratch_va = 0ULL;
   uint64_t patch_buf_va = 0ULL;
   uint64_t coord_va = 0ULL;
   uint64_t tes_vbo_va = 0ULL;
   uint64_t ibo_va = 0ULL;
   void *ibo_map = NULL;
   /* Keep a draw's cache-line-sized header and descriptor array together. */
   static_assert(sizeof(struct pvr_volcanic_tess_draw_cmd) == 64);
   VkResult res = pvr_volcanic_alloc_tess_uncached(
      cmd, sizeof(struct pvr_volcanic_tess_draw_cmd) + patch_desc_bytes,
      &draw_cmd_va, &draw_cmd_raw);
   if (res == VK_SUCCESS && vs_scratch_bytes)
      res = pvr_volcanic_alloc_tess_gpu(cmd, vs_scratch_bytes, &vs_scratch_va);
   if (res == VK_SUCCESS)
      res = pvr_volcanic_alloc_tess_gpu(cmd, patch_buf_bytes, &patch_buf_va);
   if (res == VK_SUCCESS && !grid && !count_only)
      res = pvr_volcanic_alloc_tess_gpu(cmd, (uint64_t)alloc_vtx * 16U, &coord_va);
   if (res == VK_SUCCESS && !count_only && !pipe->graphics.tess_eval_vs) {
      const uint64_t size = (uint64_t)alloc_vtx * tes_stride_bytes;
      /* Each slot is used at most once in a graphics job. Never alias
       * draw-local scratch, or depend on a CDM fence to retire TA reads.
       */
      if (grid && size > PVR_VOLCANIC_TESS_GPU_SUBALLOCATOR_SIZE &&
          !comp_sub->simultaneous_use &&
          comp_sub->tess_grid_vbos < ARRAY_SIZE(cmd->tess_grid_vbos)) {
         const unsigned slot = comp_sub->tess_grid_vbos++;
         if (cmd->tess_grid_vbos[slot].size < size) {
            res = pvr_volcanic_alloc_tess_gpu(cmd, size, &cmd->tess_grid_vbos[slot].va);
            if (res == VK_SUCCESS) {
               cmd->tess_grid_vbos[slot].size = size;
               cmd->reset_dirty_flags |= PVR_VOLCANIC_RESET_TESS_GRID;
            }
         }
         tes_vbo_va = cmd->tess_grid_vbos[slot].va;
      } else {
         res = pvr_volcanic_alloc_tess_gpu(cmd, size, &tes_vbo_va);
      }
   }
   if (res == VK_SUCCESS && !point_mode && !grid && !count_only) {
      if (cmd->xfb.active && !has_gs) {
         res = pvr_volcanic_alloc_tess_uncached(
            cmd, (uint64_t)alloc_idx * 4U, &ibo_va, &ibo_map);
      } else {
         res = pvr_volcanic_alloc_tess_gpu(
            cmd, (uint64_t)alloc_idx * 4U, &ibo_va);
      }
   }
   const uint32_t prefix_blocks_raw =
      DIV_ROUND_UP(patch_count, PVR_VOLCANIC_TESS_PREFIX_BLOCK_PATCHES);
   const bool use_parallel_prefix =
      !grid && !count_only &&
      patch_count > PVR_VOLCANIC_TESS_PREFIX_THRESHOLD &&
      prefix_blocks_raw <= 65536U;
   const uint32_t prefix_blocks = use_parallel_prefix ? prefix_blocks_raw : 0U;
   uint64_t prefix_blocks_va = 0ULL;
   if (res == VK_SUCCESS && use_parallel_prefix) {
      res = pvr_volcanic_alloc_tess_gpu(
         cmd, (uint64_t)prefix_blocks * 16U, &prefix_blocks_va);
   }
   if (res != VK_SUCCESS)
      return res;

   struct pvr_volcanic_tess_draw_cmd *draw_cmd_map =
      (struct pvr_volcanic_tess_draw_cmd *)draw_cmd_raw;
   struct pvr_volcanic_tess_patch_desc *patch_desc_map =
      (struct pvr_volcanic_tess_patch_desc *)(draw_cmd_map + 1);
   *draw_cmd_map = (struct pvr_volcanic_tess_draw_cmd){
      .chunk_patch_start = 0U,
      .chunk_patch_end = patch_count,
   };
   if (point_mode) {
      draw_cmd_map->hw_draw.ni = (struct pvr_volcanic_dce_non_indexed_draw_data){
         .vertex_count = 0U,
         .instance_count = 1U,
         .first_vertex = 0U,
         .first_instance = 0U,
      };
   } else {
      draw_cmd_map->hw_draw.idx = (struct pvr_volcanic_dce_indexed_draw_data){
         .index_buffer_va = ibo_va,
         .index_buffer_size = alloc_idx * 4U,
         .index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32,
         .index_count = 0U,
         .instance_count = 1U,
         .first_index = 0U,
         .vertex_offset = 0,
         .first_instance = 0U,
      };
   }
   if (grid) {
      draw_cmd_map->vtx_count = alloc_vtx;
   } else if (!count_only) {
      const struct pvr_volcanic_tess_reset tess_reset = {
         .draw_cmd_map = draw_cmd_map,
         .patch_count = patch_count,
      };
      util_dynarray_append(&comp_sub->tess_resets, tess_reset);
   }

   static_assert(sizeof(struct pvr_volcanic_tess_draw_cmd) % 16U == 0U,
                 "patch_desc_va must remain 16-byte aligned");
   struct pvr_volcanic_tess_params params = {
      .draw_cmd_va = draw_cmd_va,
      .patch_desc_va = draw_cmd_va + sizeof(*draw_cmd_map),
      .tess_coord_va = coord_va,
      .tess_ibo_va = ibo_va,
      .tess_flags = tess_flags,
      .patch_count = patch_count,
      .prims_per_instance = prims_per_inst,
      .first_patch = first_patch,
      .patch_cp = patch_cp,
      .first_vertex_or_index = first,
      .vertex_offset = indexed ? vertex_offset : 0,
      .first_instance = first_instance,
      .index_type = 0U,
      .prim_restart = prim_restart ? 1U : 0U,
      .index_count = 0U,
      .draw_id = draw_id,
      .chunk_vtx_limit = alloc_vtx,
      .chunk_idx_limit = alloc_idx,
      .tes_threads = tes_threads,
      .index_buf_va = indexed ? cmd->draw.index_buffer_va.addr : 0ULL,
      .vs_scratch_va = vs_scratch_va,
      .patch_buf_va = patch_buf_va,
      .tes_vbo_va = tes_vbo_va,
      .prefix_blocks_va = prefix_blocks_va,
   };
   if (indexed) {
      const uint64_t ib_bytes = cmd->draw.index_buffer ? cmd->draw.index_buffer_size : 0U;
      if (cmd->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT32) {
         params.index_type = 2U;
         params.index_count = (uint32_t)MIN2(ib_bytes / 4U, UINT32_MAX);
      } else if (cmd->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT8) {
         params.index_type = 3U;
         params.index_count = (uint32_t)MIN2(ib_bytes, UINT32_MAX);
      } else {
         params.index_type = 1U;
         params.index_count = (uint32_t)MIN2(ib_bytes / 2U, UINT32_MAX);
      }
   }
   pvr_volcanic_fill_tess_vbos(cmd, pipe, &params);
   pvr_dev_addr_t params_addr = PVR_DEV_ADDR_INVALID;
   const struct pvr_volcanic_tess_params *params_map = pvr_volcanic_cmd_upload(
      cmd, sizeof(params), 64U, &params, &params_addr);
   if (!params_map)
      return cmd->status;

   if (comp_sub->gs_compact_ops.size > 0U) {
      pvr_volcanic_flush_gs_compact_batch(cmd, comp_sub);
      if (cmd->status != VK_SUCCESS)
         return cmd->status;
   }

   const bool uses_push_set =
      !pipe->graphics.tess_eval_vs &&
      pvr_volcanic_cs_uses_push_set(cmd, pipe->graphics.tes_cs_pipeline);
   const bool cur_may_write_mem =
      pvr_volcanic_cs_may_write_mem(cmd, pipe->graphics.tcs_cs_pipeline) ||
      (!pipe->graphics.tess_eval_vs &&
       pvr_volcanic_cs_may_write_mem(cmd, pipe->graphics.tes_cs_pipeline));
   const bool cur_uses_shared_scratch =
      pipe->graphics.tcs_cs_pipeline->compute.scratch_info.count > 0U ||
      pipe->graphics.tcs_cs_pipeline->compute.spill_size > 0U ||
      (!pipe->graphics.tess_eval_vs &&
       (pipe->graphics.tes_cs_pipeline->compute.scratch_info.count > 0U ||
        pipe->graphics.tes_cs_pipeline->compute.spill_size > 0U));
   const bool can_batch =
      !grid && !count_only && !pipe->graphics.tess_has_gs &&
      !uses_push_set && !cur_may_write_mem && !cur_uses_shared_scratch &&
      !comp_sub->barrier_pending;

   if (can_batch) {
      if (use_parallel_prefix) {
         struct pvr_volcanic_pipeline *pb = NULL, *ps = NULL, *pa = NULL;
         res = pvr_volcanic_get_tess_prefix_parallel_pipelines(
            cmd->device, &pb, &ps, &pa);
      } else {
         struct pvr_volcanic_pipeline *prefix_pipe = NULL;
         res = pvr_volcanic_get_tess_prefix_pipeline(cmd->device, &prefix_pipe);
      }
      if (res != VK_SUCCESS)
         return res;

      if (comp_sub->tess_batch_ops.size == 0U) {
         if (!pvr_csb_is_empty(&comp_sub->control_stream))
            pvr_volcanic_emit_cdm_fence(cmd, comp_sub);
      } else {
         comp_sub->cdm_batch_independent = true;
      }

      /* Pass 1: VS + TCS + count (Pass 1.5/2/3 deferred to batch flush). */
      const uint32_t group_patches =
         pipe->graphics.tcs_cs_pipeline->compute.workgroup_size[0] /
         pipe->graphics.tess_tcs_out_cp;
      pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                         pipe->graphics.tcs_cs_pipeline,
                                         DIV_ROUND_UP(patch_count, group_patches), 1U, 1U,
                                         true, params_addr.addr);
      comp_sub->cdm_batch_independent = false;
      if (cmd->status != VK_SUCCESS)
         return cmd->status;

      struct pvr_volcanic_tess_batch_op *op =
         util_dynarray_grow(&comp_sub->tess_batch_ops,
                            struct pvr_volcanic_tess_batch_op, 1);
      if (!op) {
         cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
         return cmd->status;
      }
      op->params_va = params_addr.addr;
      op->prefix_blocks_va = prefix_blocks_va;
      op->prefix_blocks = prefix_blocks;
      op->patch_count = patch_count;
      op->tes_group_x = tes_group_x;
      op->tess_gen_pipeline = pipe->graphics.tess_gen_pipeline;
      op->tes_cs_pipeline = pipe->graphics.tes_cs_pipeline;
      op->gfx_pipeline = pipe;
      op->tess_eval_vs = pipe->graphics.tess_eval_vs;
      if (!pipe->graphics.tess_eval_vs) {
         memcpy(op->gfx_desc_sets, cmd->draw.gfx_desc_sets,
                sizeof(op->gfx_desc_sets));
         memcpy(op->gfx_dyn_offsets, cmd->draw.gfx_dynamic_offsets,
                sizeof(op->gfx_dyn_offsets));
         memcpy(op->push_constants, cmd->draw.push_constants,
                sizeof(op->push_constants));
         op->push_constants_size = cmd->draw.push_constants_size;
      } else {
         tes_vbo_va = coord_va;
      }
      goto done;
   }

   if (comp_sub->tess_batch_ops.size > 0U) {
      pvr_volcanic_flush_tess_batch(cmd, comp_sub);
      if (cmd->status != VK_SUCCESS)
         return cmd->status;
   }

   if (!pvr_csb_is_empty(&comp_sub->control_stream))
      pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

   /* Pass 1: VS + TCS + count. */
   const uint32_t group_patches =
      pipe->graphics.tcs_cs_pipeline->compute.workgroup_size[0] /
      pipe->graphics.tess_tcs_out_cp;
   pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                      pipe->graphics.tcs_cs_pipeline,
                                      DIV_ROUND_UP(patch_count, group_patches), 1U, 1U,
                                      true, params_addr.addr);
   if (cmd->status != VK_SUCCESS)
      return cmd->status;

   if (count_only)
      goto done;

   pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

   if (!grid) {
      if (use_parallel_prefix) {
         struct pvr_volcanic_pipeline *pb = NULL, *ps = NULL, *pa = NULL;
         res = pvr_volcanic_get_tess_prefix_parallel_pipelines(
            cmd->device, &pb, &ps, &pa);
         if (res != VK_SUCCESS)
            return res;

         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            pb, prefix_blocks, 1U, 1U,
                                            false, params_addr.addr);
         if (cmd->status != VK_SUCCESS)
            return cmd->status;
         pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            ps, 1U, 1U, 1U,
                                            false, params_addr.addr);
         if (cmd->status != VK_SUCCESS)
            return cmd->status;
         pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            pa, prefix_blocks, 1U, 1U,
                                            false, params_addr.addr);
      } else {
         struct pvr_volcanic_pipeline *prefix_pipe = NULL;
         res = pvr_volcanic_get_tess_prefix_pipeline(cmd->device, &prefix_pipe);
         if (res != VK_SUCCESS)
            return res;

         /* Pass 1.5: Deterministic submission-order prefix sum over patch_desc. */
         pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                            prefix_pipe,
                                            1U, 1U, 1U,
                                            false, params_addr.addr);
      }
      if (cmd->status != VK_SUCCESS)
         return cmd->status;
      pvr_volcanic_emit_cdm_fence(cmd, comp_sub);

      /* Pass 2: Fixed-function tessellation generator. */
      pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                         pipe->graphics.tess_gen_pipeline,
                                         DIV_ROUND_UP(patch_count, 64U), 1U, 1U,
                                         false, params_addr.addr);
      if (cmd->status != VK_SUCCESS)
         return cmd->status;
      pvr_volcanic_emit_cdm_fence(cmd, comp_sub);
   }

   if (pipe->graphics.tess_eval_vs) {
      tes_vbo_va = coord_va;
      goto done;
   }

   /* Pass 3: Tessellation evaluation shader. */
   pvr_volcanic_emit_compute_dispatch(cmd, comp_sub,
                                      pipe->graphics.tes_cs_pipeline,
                                      tes_group_x, 1U, 1U,
                                      true, params_addr.addr);
   if (cmd->status != VK_SUCCESS)
      return cmd->status;

done:
   *params_map_out = params_map;
   *draw_cmd_map_out = draw_cmd_map;
   *patch_desc_map_out = patch_desc_map;
   *ibo_map_out = ibo_map;
   *ibo_va_out = ibo_va;
   *tes_vbo_va_out = tes_vbo_va;
   *patch_count_out = patch_count;
   *chunk_vtx_limit_out = alloc_vtx;
   *chunk_idx_limit_out = alloc_idx;
   return VK_SUCCESS;
}

static bool
pvr_volcanic_tess_can_speculate(const struct pvr_volcanic_cmd_buffer *cmd,
                                const struct pvr_volcanic_sub_cmd *gfx_sub,
                                const struct pvr_volcanic_pipeline *pipe)
{
   return cmd->status == VK_SUCCESS && gfx_sub && pipe &&
          !cmd->xfb.active && !pipe->graphics.tess_has_gs &&
          pvr_volcanic_sub_cmd_spec_meta_ok(gfx_sub);
}

static void
pvr_volcanic_record_tess_draw(struct pvr_volcanic_cmd_buffer *cmd,
                              bool indexed,
                              uint32_t count,
                              uint32_t instances,
                              uint32_t first,
                              int32_t vertex_offset,
                              uint32_t first_instance)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (!pipe || !pipe->graphics.is_tess || !pipe->graphics.tcs_cs_pipeline ||
       !pipe->graphics.tess_gen_pipeline ||
       (!pipe->graphics.tes_cs_pipeline && !pipe->graphics.tess_eval_vs))
      return;

   const uint32_t patch_cp = pvr_volcanic_tess_patch_cp_for_draw(cmd, pipe);
   uint32_t tess_flags = pvr_volcanic_tess_flags_for_draw(cmd, pipe);
   const uint32_t prims_per_inst = count / patch_cp;
   if (prims_per_inst == 0U || instances == 0U)
      return;

   struct pvr_volcanic_sub_cmd *gfx_sub = ensure_draw_sub_cmd(cmd);
   if (!gfx_sub)
      return;
   const uint32_t level = pipe->graphics.tess_grid_level;
   const uint32_t stride = MAX2(pipe->graphics.tess_tes_out_dwords, 1U) * 4U;
   const uint64_t patches = (uint64_t)prims_per_inst * instances;
   const uint64_t bytes_per_patch =
      (uint64_t)sizeof(struct pvr_volcanic_tess_patch_desc) +
      (uint64_t)MAX2(pipe->graphics.tess_patch_stride_dw, 4U) * 4U +
      (pipe->graphics.tess_use_global_vs
          ? (uint64_t)MAX2(pipe->graphics.tess_vs_out_dwords, 1U) * 32U * 4U
          : 0ULL);
   const uint32_t max_pass1_patches =
      (uint32_t)MAX2((UINT64_C(64) * 1024U * 1024U) / MAX2(bytes_per_patch, 64ULL), 1ULL);
   /* Direct, exclusively pending draws can use the existing post-CDM
    * readback to choose topology before allocating coordinates or indices.
    * Do not rewrite descriptors shared by simultaneous submissions.
    */
   enum pvr_diag_ind_reason pre_rsn = PVR_DIAG_IND_TESS_OTHER;
   const bool can_spec_pre = pvr_volcanic_tess_can_speculate(cmd, gfx_sub, pipe);
   const bool can_hw_ind_pre =
      pvr_volcanic_tess_can_hw_indirect(cmd, gfx_sub, pipe, patches, tess_flags,
                                        PVR_DIAG_ENABLED() ? &pre_rsn : NULL) ||
      (prims_per_inst <= max_pass1_patches && patches <= UINT32_MAX &&
       pvr_volcanic_tess_hw_indirect_chunk_plan(cmd, gfx_sub, pipe,
                                                prims_per_inst, instances,
                                                tess_flags, NULL) > 0U);
   if (pipe->graphics.tess_eval_vs && !cmd->xfb.active && !gfx_sub->simultaneous_use &&
       !can_spec_pre && !can_hw_ind_pre)
      tess_flags |= PVR_VOLCANIC_TESS_COUNT_ONLY_BIT;
   const uint32_t density = level ? level : 16U;
   const uint64_t triangles = MIN2(patches, UINT32_MAX) * 2 * density * density;
   /* Bound parameter-buffer pressure on long overlapping draws. Only
    * interrupt passes whose live attachments can be stored and reloaded.
    */
   if (gfx_sub->tess_triangles &&
       gfx_sub->tess_triangles + triangles > PVR_VOLCANIC_TESS_KICK_TRIANGLES &&
       !gfx_sub->has_resolve_attachment && !cmd->xfb.active &&
       (!gfx_sub->has_depth_buffer || gfx_sub->depth_store) &&
       (!gfx_sub->has_stencil_buffer || gfx_sub->stencil_store)) {
      bool can_store = true;
      for (unsigned i = 0; i < ARRAY_SIZE(cmd->color_views); i++) {
         if (cmd->color_views[i] && !(gfx_sub->color_store_mask & BITFIELD_BIT(i)))
            can_store = false;
      }
      if (can_store) {
         if (pvr_volcanic_cmd_buffer_end_sub_cmd(cmd) != VK_SUCCESS)
            return;
         gfx_sub = ensure_graphics_sub_cmd(cmd);
         if (!gfx_sub)
            return;
      }
   }
   gfx_sub->tess_triangles += triangles;

   struct pvr_volcanic_sub_cmd *gs_sub =
      pvr_volcanic_ensure_gs_pre_compute_sub_cmd(cmd, gfx_sub);
   if (!gs_sub)
      return;

   pvr_volcanic_sub_cmd_check_draw_geom_hazard(cmd, gfx_sub, pipe, false);
   if (pipe->graphics.fs_writes_memory || pipe->graphics.vs_writes_memory)
      gfx_sub->has_mem_write = true;

   if (prims_per_inst <= max_pass1_patches) {
      if (level && !cmd->xfb.active && patches <= UINT32_MAX &&
          patches * (level + 1) * (level + 1) <=
             pvr_volcanic_tess_limits(patches, stride, level, false).vertices)
         tess_flags |= PVR_VOLCANIC_TESS_GRID_BIT;
      const uint32_t max_insts = MAX2(max_pass1_patches / prims_per_inst, 1U);
      for (uint32_t inst_off = 0U; inst_off < instances; inst_off += max_insts) {
         const uint32_t batch_insts = MIN2(instances - inst_off, max_insts);
         const struct pvr_volcanic_tess_params *params_map = NULL;
         struct pvr_volcanic_tess_draw_cmd *draw_cmd_map = NULL;
         struct pvr_volcanic_tess_patch_desc *patch_desc_map = NULL;
         void *ibo_map = NULL;
         uint64_t ibo_va = 0ULL;
         uint64_t tes_vbo_va = 0ULL;
         uint32_t patch_count = 0U;
         uint32_t c_vtx_lim = 0U;
         uint32_t c_idx_lim = 0U;

         enum pvr_diag_ind_reason batch_rsn = PVR_DIAG_IND_TESS_OTHER;
         const uint64_t batch_patches = (uint64_t)prims_per_inst * batch_insts;
         const bool hw_indirect = pvr_volcanic_tess_can_hw_indirect(
            cmd, gfx_sub, pipe, batch_patches, tess_flags,
            PVR_DIAG_ENABLED() ? &batch_rsn : NULL);
         if (!hw_indirect && !(tess_flags & PVR_VOLCANIC_TESS_GRID_BIT)) {
            uint32_t max_chunk_patches = 0U;
            const uint32_t chunk_count =
               pvr_volcanic_tess_hw_indirect_chunk_plan(
                  cmd, gfx_sub, pipe, prims_per_inst, batch_insts,
                  tess_flags, &max_chunk_patches);
            if (chunk_count > 0U && max_chunk_patches > 0U) {
               if (prims_per_inst <= max_chunk_patches) {
                  const uint32_t insts_per_chunk =
                     MAX2(max_chunk_patches / prims_per_inst, 1U);
                  for (uint32_t ci = 0U; ci < batch_insts; ci += insts_per_chunk) {
                     const uint32_t chunk_insts =
                        MIN2(batch_insts - ci, insts_per_chunk);
                     VkResult res = pvr_volcanic_encode_tess_prepass(
                        cmd, gs_sub, pipe, indexed, count, chunk_insts, first,
                        vertex_offset, first_instance + inst_off + ci, 0U,
                        patch_cp, 0U, tess_flags, true,
                        &params_map, &draw_cmd_map, &patch_desc_map, &ibo_map,
                        &ibo_va, &tes_vbo_va, &patch_count, &c_vtx_lim,
                        &c_idx_lim);
                     if (res != VK_SUCCESS) {
                        cmd->status = res;
                        return;
                     }
                     if (params_map && draw_cmd_map) {
                        pvr_volcanic_emit_tess_hw_indirect_draw(
                           cmd, gfx_sub, pipe, params_map, tes_vbo_va, ibo_va,
                           c_idx_lim);
                        if (cmd->status != VK_SUCCESS)
                           return;
                     }
                  }
               } else {
                  for (uint32_t ci = 0U; ci < batch_insts; ci++) {
                     for (uint32_t p_off = 0U; p_off < prims_per_inst;
                          p_off += max_chunk_patches) {
                        const uint32_t slice_prims =
                           MIN2(prims_per_inst - p_off, max_chunk_patches);
                        VkResult res = pvr_volcanic_encode_tess_prepass(
                           cmd, gs_sub, pipe, indexed, slice_prims * patch_cp,
                           1U, first + p_off * patch_cp, vertex_offset,
                           first_instance + inst_off + ci, 0U, patch_cp, p_off,
                           tess_flags, true,
                           &params_map, &draw_cmd_map, &patch_desc_map, &ibo_map,
                           &ibo_va, &tes_vbo_va, &patch_count, &c_vtx_lim,
                           &c_idx_lim);
                        if (res != VK_SUCCESS) {
                           cmd->status = res;
                           return;
                        }
                        if (params_map && draw_cmd_map) {
                           pvr_volcanic_emit_tess_hw_indirect_draw(
                              cmd, gfx_sub, pipe, params_map, tes_vbo_va,
                              ibo_va, c_idx_lim);
                           if (cmd->status != VK_SUCCESS)
                              return;
                        }
                     }
                  }
               }
               continue;
            }
         }
         VkResult res = pvr_volcanic_encode_tess_prepass(
            cmd, gs_sub, pipe, indexed, count, batch_insts, first, vertex_offset,
            first_instance + inst_off, 0U, patch_cp, 0U, tess_flags, hw_indirect,
            &params_map, &draw_cmd_map, &patch_desc_map, &ibo_map, &ibo_va,
            &tes_vbo_va,
            &patch_count, &c_vtx_lim, &c_idx_lim);
         if (res != VK_SUCCESS) {
            cmd->status = res;
            return;
         }

         if (tess_flags & PVR_VOLCANIC_TESS_GRID_BIT) {
            pvr_volcanic_draw_tess_grid(cmd, level, tess_flags & BITFIELD_BIT(3),
                                        patch_count, tes_vbo_va, stride);
            if (cmd->status != VK_SUCCESS)
               return;
            continue;
         }
         if (hw_indirect && params_map && draw_cmd_map) {
            pvr_volcanic_emit_tess_hw_indirect_draw(
               cmd, gfx_sub, pipe, params_map, tes_vbo_va, ibo_va, c_idx_lim);
            if (cmd->status != VK_SUCCESS)
               return;
            continue;
         }
         const bool spec_hw_ind =
            !hw_indirect &&
            !(tess_flags & (PVR_VOLCANIC_TESS_GRID_BIT |
                            PVR_VOLCANIC_TESS_COUNT_ONLY_BIT)) &&
            params_map && draw_cmd_map &&
            pvr_volcanic_tess_can_speculate(cmd, gfx_sub, pipe);
         struct pvr_volcanic_indirect_draw *draw =
            record_draw_op(cmd, PVR_VOLCANIC_DRAW_TESS);
         if (!draw)
            return;
         if (spec_hw_ind) {
            const bool point_mode = pipe->graphics.tess_point_mode;
            const struct pvr_volcanic_draw_state saved = cmd->draw;
            cmd->draw.gs_out_vbo_va = tes_vbo_va;
            cmd->draw.is_tess_ibo = !point_mode;
            cmd->draw.tess_ibo_map = NULL;
            if (pipe->graphics.tess_eval_vs)
               cmd->draw.tess_patch_buf_va = params_map->patch_buf_va;
            if (!point_mode) {
               cmd->draw.index_buffer_va = PVR_DEV_ADDR(ibo_va);
               cmd->draw.index_buffer_size = (uint64_t)c_idx_lim * 4U;
               cmd->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
            }
            const struct pvr_volcanic_hw_indirect_info hw_ind = {
               .draw_data_addr = PVR_DEV_ADDR(
                  params_map->draw_cmd_va +
                  offsetof(struct pvr_volcanic_tess_draw_cmd, hw_draw)),
               .draw_count = 1U,
               .driver_internal = true,
            };
            pvr_volcanic_emit_dce_draw_common(
               cmd, gfx_sub, !point_mode, NULL, 0U, 0U, 0U, &hw_ind);
            cmd->draw = saved;
            if (cmd->status != VK_SUCCESS)
               return;
            draw->spec_hw_ind = true;
            draw->spec_end_offset = gfx_sub->control_stream.deferred_cs_mem.size;
            gfx_sub->spec_tess_hw_ind = true;
            invalidate_draw_packets(gfx_sub);
         } else if (PVR_DIAG_ENABLED()) {
            uint32_t rec_rej = 0U;
            if (tess_flags & PVR_VOLCANIC_TESS_COUNT_ONLY_BIT)
               rec_rej |= PVR_DIAG_SPEC_REJ_REC_COUNT_ONLY;
            if (pipe->graphics.tess_has_gs)
               rec_rej |= PVR_DIAG_SPEC_REJ_REC_TESS_HAS_GS;
            if (cmd->xfb.active)
               rec_rej |= PVR_DIAG_SPEC_REJ_REC_XFB_ACTIVE;
            if (!params_map || !draw_cmd_map)
               rec_rej |= PVR_DIAG_SPEC_REJ_REC_NO_MAPS;
            PVR_DIAG_SPEC_REJ_REC_OR(gfx_sub, rec_rej);
         }
         if (!hw_indirect && (tess_flags & PVR_VOLCANIC_TESS_COUNT_ONLY_BIT))
            batch_rsn = pre_rsn;
         if (batch_rsn == PVR_DIAG_IND_TESS_OVF) {
            const uint64_t lvl = pipe->graphics.tess_max_level
               ? pipe->graphics.tess_max_level : 64U;
            PVR_DIAG_IND_TESS_OVF_ADD(batch_patches, lvl);
         } else {
            PVR_DIAG_IND_RSN_ADD(batch_rsn);
         }
         draw->tess_params_map = params_map;
         draw->tess_draw_cmd_map = draw_cmd_map;
         draw->tess_patch_desc_map = patch_desc_map;
         draw->tess_ibo_map = ibo_map;
         draw->tess_ibo_va = ibo_va;
         draw->tess_vbo_va = tes_vbo_va;
         draw->tess_patch_count = patch_count;
         draw->tess_chunk_vtx_limit = c_vtx_lim;
         draw->tess_chunk_idx_limit = c_idx_lim;
         draw->tess_flags = tess_flags;
      }
      return;
   }

   for (uint32_t inst = 0U; inst < instances; inst++) {
      for (uint32_t p_off = 0U; p_off < prims_per_inst; p_off += max_pass1_patches) {
         const uint32_t slice_prims = MIN2(prims_per_inst - p_off, max_pass1_patches);
         const struct pvr_volcanic_tess_params *params_map = NULL;
         struct pvr_volcanic_tess_draw_cmd *draw_cmd_map = NULL;
         struct pvr_volcanic_tess_patch_desc *patch_desc_map = NULL;
         void *ibo_map = NULL;
         uint64_t ibo_va = 0ULL;
         uint64_t tes_vbo_va = 0ULL;
         uint32_t patch_count = 0U;
         uint32_t c_vtx_lim = 0U;
         uint32_t c_idx_lim = 0U;

         VkResult res = pvr_volcanic_encode_tess_prepass(
            cmd, gs_sub, pipe, indexed, slice_prims * patch_cp, 1U,
            first + p_off * patch_cp, vertex_offset, first_instance + inst, 0U,
            patch_cp, p_off, tess_flags, false,
            &params_map, &draw_cmd_map, &patch_desc_map, &ibo_map, &ibo_va,
            &tes_vbo_va,
            &patch_count, &c_vtx_lim, &c_idx_lim);
         if (res != VK_SUCCESS) {
            cmd->status = res;
            return;
         }

         struct pvr_volcanic_indirect_draw *draw =
            record_draw_op(cmd, PVR_VOLCANIC_DRAW_TESS);
         if (!draw)
            return;
         {
            const uint64_t lvl = pipe->graphics.tess_max_level
               ? pipe->graphics.tess_max_level : 64U;
            PVR_DIAG_IND_TESS_OVF_ADD(prims_per_inst, lvl);
            PVR_DIAG_SPEC_REJ_REC_OR(gfx_sub, PVR_DIAG_SPEC_REJ_REC_MULTI_SLICE);
         }
         draw->tess_params_map = params_map;
         draw->tess_draw_cmd_map = draw_cmd_map;
         draw->tess_patch_desc_map = patch_desc_map;
         draw->tess_ibo_map = ibo_map;
         draw->tess_ibo_va = ibo_va;
         draw->tess_vbo_va = tes_vbo_va;
         draw->tess_patch_count = patch_count;
         draw->tess_chunk_vtx_limit = c_vtx_lim;
         draw->tess_chunk_idx_limit = c_idx_lim;
         draw->tess_flags = tess_flags;
      }
   }
}

static bool
pvr_volcanic_gs_may_alias_mem(const struct pvr_volcanic_cmd_buffer *work,
                              const struct pvr_volcanic_pipeline *pipe);

static uint32_t
pvr_volcanic_fill_gs_params(const struct pvr_volcanic_cmd_buffer *cmd,
                            const struct pvr_volcanic_pipeline *pipe,
                            bool indexed,
                            uint32_t count,
                            uint32_t first,
                            int32_t vertex_offset,
                            uint32_t first_instance,
                            uint32_t draw_id,
                            struct pvr_volcanic_gs_params *params_out)
{
   const struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   const VkPrimitiveTopology in_topo =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY))
         ? dyn->ia.primitive_topology
         : pipe->graphics.gs_input_topology;
   const bool prim_restart =
      (pvr_volcanic_pipe_is_dyn(pipe, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) &&
       BITSET_TEST(dyn->set, MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE))
         ? dyn->ia.primitive_restart_enable
         : pipe->graphics.primitive_restart;

   const uint32_t prim_count = pvr_volcanic_gs_prim_count(in_topo, count);
   if (prim_count == 0U)
      return 0U;

   *params_out = (struct pvr_volcanic_gs_params){
      .index_buf_va = indexed ? cmd->draw.index_buffer_va.addr : 0ULL,
      .prim_count = prim_count,
      .first_vertex_or_index = first,
      .vertex_offset = indexed ? vertex_offset : 0,
      .first_instance = first_instance,
      .input_topology = (uint32_t)in_topo,
      .index_type = 0U,
      .prim_restart = prim_restart ? 1U : 0U,
      .index_count = 0U,
      .draw_id = draw_id,
   };
   if (indexed) {
      const uint64_t ib_bytes = cmd->draw.index_buffer ? cmd->draw.index_buffer_size : 0U;
      if (cmd->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT32) {
         params_out->index_type = 2U;
         params_out->index_count = (uint32_t)MIN2(ib_bytes / 4U, UINT32_MAX);
      } else if (cmd->draw.index_type == VOLCANIC_DCE_INDEX_TYPE_UINT8) {
         params_out->index_type = 3U;
         params_out->index_count = (uint32_t)MIN2(ib_bytes, UINT32_MAX);
      } else {
         params_out->index_type = 1U;
         params_out->index_count = (uint32_t)MIN2(ib_bytes / 2U, UINT32_MAX);
      }
   }
   for (uint32_t b = 0U; b < PVR_VOLCANIC_MAX_VERTEX_BINDINGS; b++) {
      if (!(cmd->draw.vertex_bindings_mask & BITFIELD_BIT(b)) ||
          !cmd->draw.vertex_bindings[b].valid)
         continue;
      uint32_t stride = cmd->draw.vertex_bindings[b].stride;
      if (!pipe->graphics.dynamic_stride) {
         for (uint32_t p = 0U; p < pipe->graphics.vertex_binding_count; p++) {
            if (pipe->graphics.vertex_bindings[p].binding == b) {
               stride = pipe->graphics.vertex_bindings[p].stride;
               break;
            }
         }
      }
      params_out->vbos[b].addr = cmd->draw.vertex_bindings[b].dev_addr.addr;
      params_out->vbos[b].stride = stride;
      params_out->vbos[b].size = (uint32_t)MIN2(cmd->draw.vertex_bindings[b].size, UINT32_MAX);
   }
   return prim_count;
}

struct pvr_volcanic_gs_compact_op {
   uint64_t params_va;
   uint32_t groups;
   uint32_t prefix_blocks;
   bool fused;
   struct pvr_volcanic_gs_compact_params fused_params;
};

static void
pvr_volcanic_flush_gs_compact_batch(struct pvr_volcanic_cmd_buffer *cmd,
                                    struct pvr_volcanic_sub_cmd *gs_sub)
{
   if (!gs_sub)
      return;
   if (gs_sub->tess_batch_ops.size > 0U)
      pvr_volcanic_flush_tess_batch(cmd, gs_sub);
   if (!gs_sub->gs_compact_ops.size)
      return;

   uint32_t fused_count = 0U;
   uint32_t large_count = 0U;
   util_dynarray_foreach (&gs_sub->gs_compact_ops,
                          struct pvr_volcanic_gs_compact_op, op) {
      if (op->fused)
         fused_count++;
      else
         large_count++;
   }

   struct pvr_volcanic_pipeline *fused_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_block_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_scan_pipe = NULL;
   struct pvr_volcanic_pipeline *prefix_add_pipe = NULL;
   struct pvr_volcanic_pipeline *idx_fill_pipe = NULL;
   VkResult res = VK_SUCCESS;
   if (fused_count > 0U)
      res = pvr_volcanic_get_gs_compact_fused_pipeline(cmd->device, &fused_pipe);
   if (res == VK_SUCCESS && large_count > 0U) {
      res = pvr_volcanic_get_gs_compact_pipelines(cmd->device,
                                                  &prefix_block_pipe,
                                                  &prefix_scan_pipe,
                                                  &prefix_add_pipe,
                                                  &idx_fill_pipe);
   }
   if (res != VK_SUCCESS) {
      cmd->status = res;
      util_dynarray_clear(&gs_sub->gs_compact_ops);
      return;
   }

   /* Emit a single CDM fence after all Pass 1 dispatches. Small-slot draws
    * (slot_count <= 64) run in one fused dispatch(N, 1, 1) with no offsets
    * buffer and no second fence; larger draws run a 2-level parallel prefix
    * scan (block_scan -> scan_blocks -> add_block_totals) followed by idx_fill.
    * Dispatches within each compaction phase operate on disjoint per-draw
    * scratch buffers and overlap via cdm_batch_independent.
    */
   pvr_volcanic_emit_cdm_fence(cmd, gs_sub);

   if ((fused_count > 0U || large_count > 0U) && cmd->status == VK_SUCCESS) {
      gs_sub->cdm_batch_independent = true;
      if (fused_count > 0U) {
         struct pvr_volcanic_gs_compact_params stack_params[64];
         struct pvr_volcanic_gs_compact_params *params_buf = stack_params;
         if (fused_count > ARRAY_SIZE(stack_params)) {
            params_buf = malloc((size_t)fused_count * sizeof(*params_buf));
            if (!params_buf) {
               gs_sub->cdm_batch_independent = false;
               cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
               util_dynarray_clear(&gs_sub->gs_compact_ops);
               return;
            }
         }
         uint32_t idx = 0U;
         util_dynarray_foreach (&gs_sub->gs_compact_ops,
                                struct pvr_volcanic_gs_compact_op, op) {
            if (op->fused)
               params_buf[idx++] = op->fused_params;
         }
         for (uint32_t off = 0U; off < fused_count && cmd->status == VK_SUCCESS; ) {
            const uint32_t chunk = MIN2(fused_count - off, 65535U);
            pvr_dev_addr_t batch_va = PVR_DEV_ADDR_INVALID;
            if (!pvr_volcanic_cmd_upload(cmd, (size_t)chunk * sizeof(*params_buf),
                                         64U, params_buf + off, &batch_va))
               break;
            pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, fused_pipe,
                                               chunk, 1U, 1U, false, batch_va.addr);
            off += chunk;
         }
         if (params_buf != stack_params)
            free(params_buf);
      }

      if (large_count > 0U && cmd->status == VK_SUCCESS) {
         /* Phase 2a: parallel per-block exclusive prefix scan + block totals. */
         util_dynarray_foreach (&gs_sub->gs_compact_ops,
                                struct pvr_volcanic_gs_compact_op, op) {
            if (op->fused)
               continue;
            pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, prefix_block_pipe,
                                               op->prefix_blocks, 1U, 1U, false,
                                               op->params_va);
            if (cmd->status != VK_SUCCESS)
               break;
         }
      }
      gs_sub->cdm_batch_independent = false;
   }

   if (large_count > 0U && cmd->status == VK_SUCCESS) {
      /* Phase 2b: single-WG exclusive scan of block totals + draw_cmd write. */
      pvr_volcanic_emit_cdm_fence(cmd, gs_sub);
      gs_sub->cdm_batch_independent = true;
      util_dynarray_foreach (&gs_sub->gs_compact_ops,
                             struct pvr_volcanic_gs_compact_op, op) {
         if (op->fused)
            continue;
         pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, prefix_scan_pipe,
                                            1U, 1U, 1U, false, op->params_va);
         if (cmd->status != VK_SUCCESS)
            break;
      }
      gs_sub->cdm_batch_independent = false;

      if (cmd->status == VK_SUCCESS) {
         /* Phase 2c: parallel add of exclusive block offsets into offsets_va. */
         pvr_volcanic_emit_cdm_fence(cmd, gs_sub);
         gs_sub->cdm_batch_independent = true;
         util_dynarray_foreach (&gs_sub->gs_compact_ops,
                                struct pvr_volcanic_gs_compact_op, op) {
            if (op->fused)
               continue;
            pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, prefix_add_pipe,
                                               op->prefix_blocks, 1U, 1U, false,
                                               op->params_va);
            if (cmd->status != VK_SUCCESS)
               break;
         }
         gs_sub->cdm_batch_independent = false;
      }

      if (cmd->status == VK_SUCCESS) {
         /* Phase 2d: parallel dense 32-bit IBO fill. */
         pvr_volcanic_emit_cdm_fence(cmd, gs_sub);
         gs_sub->cdm_batch_independent = true;
         util_dynarray_foreach (&gs_sub->gs_compact_ops,
                                struct pvr_volcanic_gs_compact_op, op) {
            if (op->fused)
               continue;
            pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, idx_fill_pipe,
                                               op->groups, 1U, 1U, false,
                                               op->params_va);
            if (cmd->status != VK_SUCCESS)
               break;
         }
         gs_sub->cdm_batch_independent = false;
      }
   }
   gs_sub->gs_prev_may_alias_mem = false;
   util_dynarray_clear(&gs_sub->gs_compact_ops);
}

static bool
pvr_volcanic_try_record_direct_gs_hw_indirect(struct pvr_volcanic_cmd_buffer *cmd,
                                              bool indexed,
                                              uint32_t count,
                                              uint32_t instances,
                                              uint32_t first,
                                              int32_t vertex_offset,
                                              uint32_t first_instance)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (cmd->status != VK_SUCCESS || !pipe || !pipe->graphics.has_gs ||
       !pipe->graphics.gs_cs_pipeline || cmd->xfb.active ||
       pipe->graphics.has_xfb || pipe->graphics.gs_viewport_dw_plus_one != 0U ||
       pipe->graphics.tess_has_gs)
      return false;

   const uint32_t width = pipe->graphics.gs_out_verts_per_prim;
   const uint32_t capacity = pipe->graphics.gs_slot_capacity;
   const uint32_t invocations = pipe->graphics.gs_invocations;
   const uint32_t out_dwords = pipe->graphics.gs_out_dwords;
   if (!width || !capacity || !invocations || !out_dwords ||
       pvr_volcanic_rasterizer_discard(cmd))
      return false;

   if (!count || !instances)
      return true;

   struct pvr_volcanic_gs_params gs_params;
   const uint32_t prim_count =
      pvr_volcanic_fill_gs_params(cmd, pipe, indexed, count, first,
                                  vertex_offset, first_instance, 0U, &gs_params);
   if (!prim_count)
      return true;

   const uint64_t primitives = (uint64_t)prim_count * (uint64_t)instances;
   if (primitives > UINT64_MAX / invocations)
      return false;
   const uint64_t slots64 = primitives * (uint64_t)invocations;
   if (!slots64 || slots64 > 65535ULL * PVR_VOLCANIC_GS_WORKGROUP_SIZE ||
       capacity > UINT32_MAX / (uint32_t)slots64)
      return false;

   const bool use_fused = slots64 <= PVR_VOLCANIC_GS_WORKGROUP_SIZE;
   const uint32_t prefix_blocks = use_fused
      ? 0U
      : DIV_ROUND_UP((uint32_t)slots64, PVR_VOLCANIC_GS_PREFIX_BLOCK_SLOTS);
   const uint64_t total_cap = 64ULL << 20;
   const uint64_t cap_verts64 = slots64 * (uint64_t)capacity;
   const uint64_t stride64 = (uint64_t)out_dwords * 4ULL;
   if (stride64 > total_cap / cap_verts64 || 4ULL > total_cap / cap_verts64)
      return false;

   const uint64_t counts_bytes =
      ALIGN_POT(MAX2(slots64 * sizeof(struct pvr_volcanic_gs_counts), 64ULL), 64ULL);
   const uint64_t offsets_bytes = use_fused
      ? 0ULL
      : ALIGN_POT(MAX2(slots64 * sizeof(uint32_t), 64ULL), 64ULL);
   const uint64_t prefix_blocks_bytes = use_fused
      ? 0ULL
      : ALIGN_POT(MAX2((uint64_t)prefix_blocks * 8ULL, 64ULL), 64ULL);
   const uint64_t slot_vbo_bytes =
      ALIGN_POT(MAX2(cap_verts64 * stride64, 64ULL), 64ULL);
   const uint64_t ibo_raw_bytes = cap_verts64 * 4ULL;
   const uint64_t ibo_bytes = ALIGN_POT(MAX2(ibo_raw_bytes, 64ULL), 64ULL);
   const uint64_t draw_cmd_bytes = 64ULL;
   if (ibo_raw_bytes > UINT32_MAX ||
       counts_bytes + offsets_bytes + prefix_blocks_bytes + slot_vbo_bytes +
          ibo_bytes + draw_cmd_bytes > total_cap)
      return false;

   struct pvr_volcanic_sub_cmd *gfx_sub = ensure_draw_sub_cmd(cmd);
   if (!gfx_sub)
      return true;
   if (gfx_sub->simultaneous_use)
      return false;
   /* Keep strict recording order if an earlier CPU-expanded draw is queued. */
   for (const struct pvr_volcanic_sub_cmd *s = gfx_sub; s; s = s->next_view) {
      if (s->indirect_draws.size || s->has_xfb_writes)
         return false;
   }

   if (use_fused) {
      struct pvr_volcanic_pipeline *fused_pipe = NULL;
      if (pvr_volcanic_get_gs_compact_fused_pipeline(cmd->device, &fused_pipe) != VK_SUCCESS)
         return false;
   } else {
      struct pvr_volcanic_pipeline *pb = NULL, *ps = NULL, *pa = NULL;
      struct pvr_volcanic_pipeline *idx_fill_pipe = NULL;
      if (pvr_volcanic_get_gs_compact_pipelines(cmd->device, &pb, &ps, &pa,
                                                &idx_fill_pipe) != VK_SUCCESS)
         return false;
   }

   uint64_t counts_va = 0ULL;
   uint64_t offsets_va = 0ULL;
   uint64_t prefix_blocks_va = 0ULL;
   uint64_t slot_vbo_va = 0ULL;
   uint64_t ibo_va = 0ULL;
   uint64_t draw_cmd_va = 0ULL;
   if (pvr_volcanic_alloc_tess_gpu(cmd, counts_bytes, &counts_va) != VK_SUCCESS ||
       (!use_fused &&
        pvr_volcanic_alloc_tess_gpu(cmd, offsets_bytes, &offsets_va) != VK_SUCCESS) ||
       (!use_fused &&
        pvr_volcanic_alloc_tess_gpu(cmd, prefix_blocks_bytes, &prefix_blocks_va) != VK_SUCCESS) ||
       pvr_volcanic_alloc_tess_gpu(cmd, slot_vbo_bytes, &slot_vbo_va) != VK_SUCCESS ||
       pvr_volcanic_alloc_tess_gpu(cmd, ibo_bytes, &ibo_va) != VK_SUCCESS ||
       pvr_volcanic_alloc_tess_gpu(cmd, draw_cmd_bytes, &draw_cmd_va) != VK_SUCCESS) {
      cmd->status = VK_SUCCESS;
      return false;
   }

   const uint32_t slots = (uint32_t)slots64;
   gs_params.counts_va = counts_va;
   gs_params.stream_va[0] = slot_vbo_va;
   gs_params.slot_count = slots;
   gs_params.first_prim = 0U;
   gs_params.instance_offset = 0U;

   const struct pvr_volcanic_gs_compact_params compact_params = {
      .counts_va = counts_va,
      .offsets_va = offsets_va,
      .ibo_va = ibo_va,
      .draw_cmd_va = draw_cmd_va,
      .slot_count = slots,
      .capacity = capacity,
      .width = width,
      .ibo_cap_verts = (uint32_t)cap_verts64,
      .ibo_size_bytes = (uint32_t)ibo_raw_bytes,
      .block_count = prefix_blocks,
      .prefix_blocks_va = prefix_blocks_va,
   };

   pvr_dev_addr_t gs_params_addr = PVR_DEV_ADDR_INVALID;
   pvr_dev_addr_t compact_params_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload(cmd, sizeof(gs_params), 64U, &gs_params,
                                &gs_params_addr) ||
       (!use_fused &&
        !pvr_volcanic_cmd_upload(cmd, sizeof(compact_params), 64U,
                                 &compact_params, &compact_params_addr)))
      return true;

   struct pvr_volcanic_sub_cmd *gs_sub =
      pvr_volcanic_ensure_gs_pre_compute_sub_cmd(cmd, gfx_sub);
   if (!gs_sub)
      return true;
   pvr_volcanic_sub_cmd_check_draw_geom_hazard(cmd, gfx_sub, pipe, false);
   if (pipe->graphics.fs_writes_memory || pipe->graphics.vs_writes_memory)
      gfx_sub->has_mem_write = true;
   if (gs_sub->tess_batch_ops.size > 0U)
      pvr_volcanic_flush_tess_batch(cmd, gs_sub);

   const bool had_batched_gs = gs_sub->gs_compact_ops.size > 0U;
   const bool cur_uses_shared_scratch =
      pipe->graphics.gs_cs_pipeline->compute.scratch_info.count > 0U ||
      pipe->graphics.gs_cs_pipeline->compute.spill_size > 0U;
   const bool cur_may_alias =
      pvr_volcanic_gs_may_alias_mem(cmd, pipe) || cur_uses_shared_scratch;
   const bool need_pass1_fence =
      gs_sub->dispatch_count > 0U &&
      (gfx_sub->uses_barrier || gs_sub->barrier_pending ||
       gs_sub->gs_prev_may_alias_mem || cur_may_alias);
   if (need_pass1_fence)
      pvr_volcanic_emit_cdm_fence(cmd, gs_sub);

   const bool batch_independent =
      had_batched_gs && !need_pass1_fence &&
      !gfx_sub->uses_barrier && !gs_sub->barrier_pending &&
      !gs_sub->gs_prev_may_alias_mem && !cur_may_alias;

   const uint32_t groups = DIV_ROUND_UP(slots, PVR_VOLCANIC_GS_WORKGROUP_SIZE);
   /* Pass 1: fused VS+GS compute dispatch into disjoint per-slot VBO + counts.
    * Defer compaction until gs_sub flush so all direct GS draws in the pass
    * share one CDM compaction fence (and one fused dispatch when slots <= 64).
    */
   gs_sub->cdm_batch_independent = batch_independent;
   pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, pipe->graphics.gs_cs_pipeline,
                                      groups, 1U, 1U, true, gs_params_addr.addr);
   gs_sub->cdm_batch_independent = false;
   if (cmd->status != VK_SUCCESS)
      return true;

   struct pvr_volcanic_gs_compact_op *op =
      util_dynarray_grow(&gs_sub->gs_compact_ops,
                         struct pvr_volcanic_gs_compact_op, 1);
   if (!op) {
      cmd->status = vk_error(cmd->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return true;
   }
   *op = (struct pvr_volcanic_gs_compact_op){
      .params_va = compact_params_addr.addr,
      .groups = groups,
      .prefix_blocks = prefix_blocks,
      .fused = use_fused,
      .fused_params = use_fused ? compact_params
                                : (struct pvr_volcanic_gs_compact_params){ 0 },
   };
   gs_sub->gs_prev_may_alias_mem = cur_may_alias;

   const struct pvr_volcanic_draw_state saved = cmd->draw;
   cmd->draw.gs_out_vbo_va = slot_vbo_va;
   cmd->draw.is_tess_ibo = true;
   cmd->draw.tess_ibo_map = NULL;
   cmd->draw.index_buffer_va = PVR_DEV_ADDR(ibo_va);
   cmd->draw.index_buffer_size = ibo_raw_bytes;
   cmd->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;

   const struct pvr_volcanic_hw_indirect_info hw_ind = {
      .draw_data_addr = PVR_DEV_ADDR(draw_cmd_va),
      .draw_count = 1U,
      .driver_internal = true,
   };
   for (struct pvr_volcanic_sub_cmd *sub = gfx_sub; sub; sub = sub->next_view) {
      if (sub->vis_test_base.addr)
         sub->last_ppp_valid = false;
      pvr_volcanic_emit_dce_draw_common(cmd, sub, true, NULL, 0U, 0U, 0U, &hw_ind);
      if (cmd->status != VK_SUCCESS)
         break;
   }
   cmd->draw = saved;
   return true;
}

static void record_direct_draw(struct pvr_volcanic_cmd_buffer *cmd, bool indexed,
                               uint32_t count, uint32_t instances, uint32_t first,
                               int32_t vertex_offset, uint32_t first_instance)
{
   pvr_volcanic_fbcdc_storage_draw(cmd);
   if (cmd->draw.gfx_pipeline && cmd->draw.gfx_pipeline->graphics.is_tess) {
      pvr_volcanic_record_tess_draw(cmd, indexed, count, instances, first,
                                    vertex_offset, first_instance);
      return;
   }
   if (!cmd->xfb.active &&
       !(cmd->draw.gfx_pipeline && cmd->draw.gfx_pipeline->graphics.has_gs)) {
      if (!ensure_draw_sub_cmd(cmd))
         return;
      pvr_volcanic_draw(cmd, indexed, count, instances, first, vertex_offset, first_instance, 0);
      return;
   }
   if (!cmd->xfb.active &&
       pvr_volcanic_try_record_direct_gs_hw_indirect(cmd, indexed, count, instances,
                                                     first, vertex_offset, first_instance))
      return;
   struct pvr_volcanic_indirect_draw *draw = record_draw_op(cmd, PVR_VOLCANIC_DRAW_DIRECT);
   if (draw) {
      const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
      for (struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd; sub;
           sub = sub->next_view) {
         pvr_volcanic_sub_cmd_check_draw_geom_hazard(cmd, sub, pipe,
                                                     cmd->xfb.active);
         if (pipe &&
             (pipe->graphics.fs_writes_memory || pipe->graphics.vs_writes_memory))
            sub->has_mem_write = true;
      }
      PVR_DIAG_IND_RSN_ADD(cmd->xfb.active ? PVR_DIAG_IND_XFB : PVR_DIAG_IND_GS);
      draw->indexed = indexed;
      draw->count = count;
      draw->first = first;
      draw->vertex_offset = vertex_offset;
      draw->instance_count = instances;
      draw->first_instance = first_instance;
   }
}

void PVR_PER_ARCH(CmdDraw)(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   record_direct_draw(cmd, false, vertexCount, instanceCount, firstVertex, 0, firstInstance);
}

void PVR_PER_ARCH(CmdDrawIndexed)(VkCommandBuffer commandBuffer, uint32_t indexCount,
                                  uint32_t instanceCount, uint32_t firstIndex,
                                  int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   record_direct_draw(cmd, true, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

/* A sequence of single draws from a CPU-visible argument array needs only
 * one state snapshot and one map. Never extend a staging copy over gaps,
 * or change the DrawIndex seen by a shader. For a single record Vulkan
 * ignores stride, so infer the spacing from the first two offsets.
 */
static bool try_append_indirect(struct pvr_volcanic_cmd_buffer *cmd,
                                struct pvr_buffer *buffer,
                                VkDeviceSize offset,
                                bool indexed)
{
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (cmd->status != VK_SUCCESS || !sub || sub->next_view || !sub->indirect_draws.size ||
       sub->has_xfb_writes || sub->uses_barrier || cmd->xfb.active ||
       cmd->push_set_gfx.bound || !pipe || pipe->graphics.is_tess ||
       pipe->graphics.has_gs || pipe->graphics.vertex_pds_info.has_draw_id ||
       !buffer || !buffer->vma || !buffer->vma->bo || !buffer->vma->bo->cpu_accessible)
      return false;

   struct pvr_volcanic_indirect_draw *prev =
      util_dynarray_top_ptr(&sub->indirect_draws, struct pvr_volcanic_indirect_draw);
   if (prev->op != PVR_VOLCANIC_DRAW_INDIRECT || prev->has_count_buffer ||
       prev->buffer != buffer || prev->indexed != indexed || prev->count == UINT32_MAX ||
       prev->stream_offset != sub->control_stream.deferred_cs_mem.size ||
       offset <= prev->offset)
      return false;

   const VkDeviceSize distance = offset - prev->offset;
   const VkDeviceSize stride = prev->count == 1 ? distance : prev->stride;
   const size_t size = indexed ? sizeof(VkDrawIndexedIndirectCommand)
                               : sizeof(VkDrawIndirectCommand);
   if (stride < size || stride > UINT32_MAX || distance != stride * prev->count ||
       memcmp(&prev->state, &cmd->draw, sizeof(prev->state)) ||
       memcmp(&prev->dynamic, &cmd->vk.dynamic_graphics_state, sizeof(prev->dynamic)))
      return false;

   prev->stride = stride;
   prev->count++;
   return true;
}

static bool
pvr_volcanic_try_hw_non_indexed_indirect(struct pvr_volcanic_cmd_buffer *cmd,
                                         struct pvr_buffer *buf,
                                         VkDeviceSize offset,
                                         struct pvr_buffer *cnt_buf,
                                         VkDeviceSize cnt_offset,
                                         uint32_t count,
                                         uint32_t stride,
                                         bool has_count_buffer,
                                         bool indexed,
                                         enum pvr_diag_ind_reason *rsn_out)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (cmd->status != VK_SUCCESS || !cmd->in_render_pass || indexed || !count ||
       !pipe) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }
   if (pipe->graphics.is_tess) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OTHER);
      return false;
   }
   if (cmd->xfb.active || pipe->graphics.has_xfb) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_XFB);
      return false;
   }
   if (pipe->graphics.has_gs) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_GS);
      return false;
   }
   if (pipe->graphics.split_instances ||
       pipe->graphics.has_zero_divisor_instance ||
       pipe->graphics.vertex_pds_info.has_base_vertex ||
       pipe->graphics.vertex_pds_info.has_base_instance ||
       pipe->graphics.vertex_pds_info.has_draw_id) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BASE);
      return false;
   }

   if (!buf || !buf->vma || !buf->vma->bo || (offset & 3ULL) != 0ULL ||
       offset > buf->vk.size) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   const uint32_t eff_stride =
      count > 1U ? stride : sizeof(VkDrawIndirectCommand);
   if (eff_stride < sizeof(VkDrawIndirectCommand) ||
       (eff_stride & 3U) != 0U ||
       (count > 1U && (eff_stride >> 2) >= (1U << 30))) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   const uint64_t src_span =
      (uint64_t)(count - 1U) * eff_stride +
      sizeof(VkDrawIndirectCommand);
   if (src_span > buf->vk.size - offset) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   pvr_dev_addr_t count_addr = PVR_DEV_ADDR(0U);
   if (has_count_buffer) {
      if (!cnt_buf || !cnt_buf->vma || !cnt_buf->vma->bo ||
          (cnt_offset & 3ULL) != 0ULL || cnt_offset > cnt_buf->vk.size ||
          sizeof(uint32_t) > cnt_buf->vk.size - cnt_offset) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
         return false;
      }
      count_addr = PVR_DEV_ADDR_OFFSET(cnt_buf->vma->dev_addr, cnt_offset);
   }

   /* Preserve strict draw order and avoid reading an indirect buffer that may
    * have been produced by a barrier or shader write inside this render pass.
    */
   if (cmd->current_sub_cmd &&
       cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      for (const struct pvr_volcanic_sub_cmd *s = cmd->current_sub_cmd; s;
           s = s->next_view) {
         if (s->uses_barrier || s->has_storage_image_write || s->has_mem_write) {
            pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BARRIER);
            return false;
         }
         if (s->indirect_draws.size || s->has_xfb_writes) {
            pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_ORDER);
            return false;
         }
      }
   }

   struct pvr_volcanic_sub_cmd *first_sub = ensure_draw_sub_cmd(cmd);
   if (!first_sub)
      return true;
   for (const struct pvr_volcanic_sub_cmd *s = first_sub; s; s = s->next_view) {
      if (s->uses_barrier || s->has_storage_image_write || s->has_mem_write) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BARRIER);
         return false;
      }
      if (s->indirect_draws.size || s->has_xfb_writes) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_ORDER);
         return false;
      }
   }

   const struct pvr_volcanic_hw_indirect_info hw_ind = {
      .draw_data_addr = PVR_DEV_ADDR_OFFSET(buf->vma->dev_addr, offset),
      .count_addr = count_addr,
      .draw_count = count,
      .stride_bytes = eff_stride,
      .has_count_buffer = has_count_buffer,
   };
   for (struct pvr_volcanic_sub_cmd *sub = first_sub; sub; sub = sub->next_view) {
      sub->has_app_indirect_draw = true;
      pvr_volcanic_emit_dce_draw_common(cmd, sub, false, NULL, 0U, 0U, 0U, &hw_ind);
      if (cmd->status != VK_SUCCESS)
         break;
   }
   return true;
}

#define PVR_VOLCANIC_HW_IDX_IND_MAX_COUNT 65536U

static bool
pvr_volcanic_try_hw_indexed_indirect(struct pvr_volcanic_cmd_buffer *cmd,
                                     struct pvr_buffer *buf,
                                     VkDeviceSize offset,
                                     struct pvr_buffer *cnt_buf,
                                     VkDeviceSize cnt_offset,
                                     uint32_t count,
                                     uint32_t stride,
                                     bool has_count_buffer,
                                     bool indexed,
                                     enum pvr_diag_ind_reason *rsn_out)
{
   struct pvr_device *device = cmd->device;
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (cmd->status != VK_SUCCESS || !cmd->in_render_pass || !indexed ||
       !count || count > PVR_VOLCANIC_HW_IDX_IND_MAX_COUNT ||
       !pipe || cmd->draw.is_tess_ibo) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }
   if (pipe->graphics.is_tess) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_TESS_OTHER);
      return false;
   }
   if (cmd->xfb.active || pipe->graphics.has_xfb) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_XFB);
      return false;
   }
   if (pipe->graphics.has_gs) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_GS);
      return false;
   }
   if (pipe->graphics.split_instances ||
       pipe->graphics.has_zero_divisor_instance ||
       pipe->graphics.vertex_pds_info.has_base_vertex ||
       pipe->graphics.vertex_pds_info.has_base_instance ||
       pipe->graphics.vertex_pds_info.has_draw_id) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BASE);
      return false;
   }

   if (!pvr_volcanic_gpu_transfer_enabled(device) ||
       !device->volcanic.xfer_progs[PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND].usc_bo) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   if (cmd->draw.index_buffer_va.addr == 0ULL ||
       cmd->draw.index_buffer_va.addr == PVR_DEV_ADDR_INVALID.addr ||
       cmd->draw.index_buffer_size == 0U ||
       cmd->draw.index_buffer_size > UINT32_MAX) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   if (!buf || !buf->vma || !buf->vma->bo || (offset & 3ULL) != 0ULL ||
       offset > buf->vk.size) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   const uint32_t eff_stride =
      count > 1U ? stride : sizeof(VkDrawIndexedIndirectCommand);
   if (eff_stride < sizeof(VkDrawIndexedIndirectCommand) ||
       (eff_stride & 3U) != 0U ||
       (count > 1U && (eff_stride >> 2) >= (1U << 30))) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   const uint64_t src_span =
      (uint64_t)(count - 1U) * eff_stride +
      sizeof(VkDrawIndexedIndirectCommand);
   if (src_span > buf->vk.size - offset) {
      pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
      return false;
   }

   pvr_dev_addr_t count_addr = PVR_DEV_ADDR(0U);
   if (has_count_buffer) {
      if (!cnt_buf || !cnt_buf->vma || !cnt_buf->vma->bo ||
          (cnt_offset & 3ULL) != 0ULL || cnt_offset > cnt_buf->vk.size ||
          sizeof(uint32_t) > cnt_buf->vk.size - cnt_offset) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_OTHER);
         return false;
      }
      count_addr = PVR_DEV_ADDR_OFFSET(cnt_buf->vma->dev_addr, cnt_offset);
   }

   /* Preserve strict draw order and avoid packing an indirect buffer that may
    * have been produced by a barrier or shader write inside this render pass.
    */
   if (cmd->current_sub_cmd &&
       cmd->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      for (const struct pvr_volcanic_sub_cmd *s = cmd->current_sub_cmd; s;
           s = s->next_view) {
         if (s->uses_barrier || s->has_storage_image_write || s->has_mem_write) {
            pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BARRIER);
            return false;
         }
         if (s->indirect_draws.size || s->has_xfb_writes) {
            pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_ORDER);
            return false;
         }
      }
   }

   struct pvr_volcanic_sub_cmd *first_sub = ensure_draw_sub_cmd(cmd);
   if (!first_sub)
      return true;
   for (const struct pvr_volcanic_sub_cmd *s = first_sub; s; s = s->next_view) {
      if (s->uses_barrier || s->has_storage_image_write || s->has_mem_write) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_BARRIER);
         return false;
      }
      if (s->indirect_draws.size || s->has_xfb_writes) {
         pvr_volcanic_diag_set_ind_reason(rsn_out, PVR_DIAG_IND_ORDER);
         return false;
      }
   }

   const uint32_t packed_stride = 9U * sizeof(uint32_t);
   uint64_t dst_va = 0ULL;
   if (pvr_volcanic_alloc_tess_gpu(cmd,
                                   (uint64_t)count * packed_stride,
                                   &dst_va) != VK_SUCCESS)
      return true;

   struct pvr_volcanic_sub_cmd *pack_sub =
      pvr_volcanic_ensure_gs_pre_compute_sub_cmd(cmd, first_sub);
   if (!pack_sub)
      return true;
   if (pack_sub->tess_batch_ops.size > 0U)
      pvr_volcanic_flush_tess_batch(cmd, pack_sub);
   if (pack_sub->gs_compact_ops.size > 0U)
      pvr_volcanic_flush_gs_compact_batch(cmd, pack_sub);

   const uint64_t src_va =
      PVR_DEV_ADDR_OFFSET(buf->vma->dev_addr, offset).addr;
   const uint64_t spill_va = device->compute_local_mem_spill_bo
      ? device->compute_local_mem_spill_bo->vma->dev_addr.addr
      : 0ULL;
   const uint64_t ibo_va = cmd->draw.index_buffer_va.addr;
   const uint32_t sh_img[14] = {
      (uint32_t)(src_va & 0xffffffffULL),
      (uint32_t)(src_va >> 32),
      count,
      eff_stride,
      (uint32_t)(spill_va & 0xffffffffULL),
      (uint32_t)(spill_va >> 32),
      device->volcanic.wgid_spill_stride,
      cmd->draw.index_type,
      (uint32_t)(dst_va & 0xffffffffULL),
      (uint32_t)(dst_va >> 32),
      (uint32_t)(ibo_va & 0xffffffffULL),
      (uint32_t)(ibo_va >> 32),
      (uint32_t)cmd->draw.index_buffer_size,
      packed_stride,
   };

   const uint32_t groups = DIV_ROUND_UP(count, 128U);
   if (pvr_volcanic_emit_cached_transfer_dispatch_sub(
          cmd,
          pack_sub,
          PVR_VOLCANIC_XFER_PROG_PACK_IDX_IND,
          sh_img,
          ARRAY_SIZE(sh_img),
          groups,
          1U,
          1U) != VK_SUCCESS)
      return true;

   const struct pvr_volcanic_hw_indirect_info hw_ind = {
      .draw_data_addr = PVR_DEV_ADDR(dst_va),
      .count_addr = count_addr,
      .draw_count = count,
      .stride_bytes = packed_stride,
      .has_count_buffer = has_count_buffer,
   };
   for (struct pvr_volcanic_sub_cmd *sub = first_sub; sub; sub = sub->next_view) {
      sub->has_app_indirect_draw = true;
      pvr_volcanic_emit_dce_draw_common(cmd, sub, true, NULL, 0U, 0U, 0U, &hw_ind);
      if (cmd->status != VK_SUCCESS)
         break;
   }
   return true;
}

static void pvr_volcanic_record_indirect(VkCommandBuffer commandBuffer,
                                         VkBuffer buffer, VkDeviceSize offset,
                                         VkBuffer countBuffer, VkDeviceSize countOffset,
                                         uint32_t count, uint32_t stride,
                                         bool has_count_buffer, bool indexed)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   if (!count)
      return;
   pvr_volcanic_fbcdc_storage_draw(cmd);
   enum pvr_diag_ind_reason rsn = PVR_DIAG_IND_OTHER;
   enum pvr_diag_ind_reason *rsn_ptr = PVR_DIAG_ENABLED() ? &rsn : NULL;
   if (pvr_volcanic_try_hw_non_indexed_indirect(
          cmd, pvr_buffer_from_handle(buffer), offset,
          pvr_buffer_from_handle(countBuffer), countOffset,
          count, stride, has_count_buffer, indexed,
          !indexed ? rsn_ptr : NULL))
      return;
   if (pvr_volcanic_try_hw_indexed_indirect(
          cmd, pvr_buffer_from_handle(buffer), offset,
          pvr_buffer_from_handle(countBuffer), countOffset,
          count, stride, has_count_buffer, indexed,
          indexed ? rsn_ptr : NULL))
      return;
   if (count == 1 && !has_count_buffer &&
       try_append_indirect(cmd, pvr_buffer_from_handle(buffer), offset, indexed))
      return;
   const bool is_tess =
      cmd->draw.gfx_pipeline && cmd->draw.gfx_pipeline->graphics.is_tess;
   PVR_DIAG_IND_RSN_ADD(is_tess ? PVR_DIAG_IND_TESS_OTHER : rsn);
   const enum pvr_volcanic_draw_op op =
      is_tess ? PVR_VOLCANIC_DRAW_TESS_INDIRECT : PVR_VOLCANIC_DRAW_INDIRECT;
   for (struct pvr_volcanic_sub_cmd *sub = prepare_draw_op(cmd, op); sub;
        sub = sub->next_view) {
      struct pvr_volcanic_indirect_draw *draw = record_view_op(cmd, sub, op);
      if (!draw)
         return;
      sub->has_app_indirect_draw = true;
      draw->buffer = pvr_buffer_from_handle(buffer);
      draw->offset = offset;
      draw->count_buffer = pvr_buffer_from_handle(countBuffer);
      draw->count_offset = countOffset;
      draw->has_count_buffer = has_count_buffer;
      draw->stride = stride;
      draw->count = count;
      draw->indexed = indexed;
   }
}

void PVR_PER_ARCH(CmdDrawIndirect)(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                   VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   pvr_volcanic_record_indirect(commandBuffer, buffer, offset, VK_NULL_HANDLE, 0U,
                                drawCount, stride, false, false);
}

void PVR_PER_ARCH(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                          VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   pvr_volcanic_record_indirect(commandBuffer, buffer, offset, VK_NULL_HANDLE, 0U,
                                drawCount, stride, false, true);
}

void PVR_PER_ARCH(CmdDrawIndirectCount)(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                        VkDeviceSize offset, VkBuffer countBuffer,
                                        VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                                        uint32_t stride)
{
   pvr_volcanic_record_indirect(commandBuffer, buffer, offset, countBuffer,
                                countBufferOffset, maxDrawCount, stride, true, false);
}

void PVR_PER_ARCH(CmdDrawIndexedIndirectCount)(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                               VkDeviceSize offset, VkBuffer countBuffer,
                                               VkDeviceSize countBufferOffset,
                                               uint32_t maxDrawCount, uint32_t stride)
{
   pvr_volcanic_record_indirect(commandBuffer, buffer, offset, countBuffer,
                                countBufferOffset, maxDrawCount, stride, true, true);
}

void PVR_PER_ARCH(CmdBindTransformFeedbackBuffersEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBuffer *pBuffers, const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   if (firstBinding > PVR_XFB_MAX_BUFFERS || bindingCount > PVR_XFB_MAX_BUFFERS - firstBinding)
      return;
   for (unsigned i = 0; i < bindingCount; ++i) {
      struct pvr_buffer *buffer = pvr_buffer_from_handle(pBuffers[i]);
      VkDeviceSize offset = pOffsets[i];
      VkDeviceSize available = buffer && offset <= buffer->vk.size ? buffer->vk.size - offset : 0;
      cmd->xfb.buffers[firstBinding + i] = (struct pvr_volcanic_xfb_binding){
         .buffer = buffer, .offset = offset,
         .size = MIN2(MIN2(available, pSizes ? pSizes[i] : VK_WHOLE_SIZE), UINT32_MAX),
      };
      cmd->xfb.offsets[firstBinding + i] = 0;
   }
}

static void record_xfb_counters(VkCommandBuffer commandBuffer, enum pvr_volcanic_draw_op op,
                                uint32_t first, uint32_t count, const VkBuffer *buffers,
                                const VkDeviceSize *offsets)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   if (first > PVR_XFB_MAX_BUFFERS || count > PVR_XFB_MAX_BUFFERS - first)
      return;
   struct pvr_volcanic_indirect_draw *op_data = record_draw_op(cmd, op);
   if (!op_data)
      return;
   cmd->xfb.active = op == PVR_VOLCANIC_XFB_BEGIN;
   for (unsigned i = 0; buffers && i < count; ++i)
      op_data->counters[first + i] = (struct pvr_volcanic_counter_ref){
         .buffer = pvr_buffer_from_handle(buffers[i]), .offset = offsets ? offsets[i] : 0,
      };
}

void PVR_PER_ARCH(CmdBeginTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
   const VkBuffer *pCounterBuffers, const VkDeviceSize *pCounterBufferOffsets)
{
   record_xfb_counters(commandBuffer, PVR_VOLCANIC_XFB_BEGIN, firstCounterBuffer, counterBufferCount,
                       pCounterBuffers, pCounterBufferOffsets);
}

void PVR_PER_ARCH(CmdEndTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
   const VkBuffer *pCounterBuffers, const VkDeviceSize *pCounterBufferOffsets)
{
   record_xfb_counters(commandBuffer, PVR_VOLCANIC_XFB_END, firstCounterBuffer, counterBufferCount,
                       pCounterBuffers, pCounterBufferOffsets);
}

void PVR_PER_ARCH(CmdDrawIndirectByteCountEXT)(VkCommandBuffer commandBuffer,
                                               uint32_t instanceCount, uint32_t firstInstance,
                                               VkBuffer counterBuffer, VkDeviceSize counterBufferOffset,
                                               uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   const enum pvr_volcanic_draw_op op = PVR_VOLCANIC_DRAW_BYTE_COUNT;
   pvr_volcanic_fbcdc_storage_draw(cmd);
   for (struct pvr_volcanic_sub_cmd *sub = prepare_draw_op(cmd, op); sub;
        sub = sub->next_view) {
      struct pvr_volcanic_indirect_draw *draw = record_view_op(cmd, sub, op);
      if (!draw)
         return;
      sub->has_app_indirect_draw = true;
      draw->buffer = pvr_buffer_from_handle(counterBuffer);
      draw->offset = counterBufferOffset;
      draw->counter_offset = counterOffset;
      draw->stride = vertexStride;
      draw->instance_count = instanceCount;
      draw->first_instance = firstInstance;
   }
}

static VkResult read_xfb_counter(struct pvr_volcanic_cmd_buffer *work,
                                 struct pvr_volcanic_counter_ref ref, uint32_t *value)
{
   /* Consecutive end/begin operations can expand in the same job.
    * Forward its pending counter write until geometry has completed.
    */
   const struct pvr_winsys_vma *vma = ref.buffer->vma;
   if (!vma || !vma->bo)
      return VK_ERROR_MEMORY_MAP_FAILED;
   const struct pvr_volcanic_counter_write *writes = work->xfb_counter_writes.data;
   for (unsigned i = util_dynarray_num_elements(&work->xfb_counter_writes,
                                                struct pvr_volcanic_counter_write); i > 0; --i) {
      const struct pvr_volcanic_counter_write *w = &writes[i - 1];
      const struct pvr_winsys_vma *other = w->ref.buffer->vma;
      if (other && other->bo == vma->bo &&
          other->bo_offset + w->ref.offset == vma->bo_offset + ref.offset) {
         *value = w->value;
         return VK_SUCCESS;
      }
   }
   void *data;
   struct pvr_volcanic_bo_cpu_view cnt_view = { 0 };
   VkResult result = map_draw_buffer(work, ref.buffer, ref.offset, sizeof(*value), false, &cnt_view, &data);
   if (result != VK_SUCCESS)
      return result;
   memcpy(value, data, sizeof(*value));
   return unmap_draw_buffer(work, &cnt_view);
}

VkResult pvr_volcanic_write_xfb_counters(struct pvr_volcanic_cmd_buffer *work,
                                         bool *modified_out)
{
   util_dynarray_foreach(&work->xfb_counter_writes, struct pvr_volcanic_counter_write, write) {
      void *data;
      struct pvr_volcanic_bo_cpu_view cnt_view = { 0 };
      VkResult result = map_draw_buffer(work, write->ref.buffer, write->ref.offset,
                                        sizeof(write->value), true, &cnt_view, &data);
      if (result != VK_SUCCESS)
         return result;
      if (modified_out)
         *modified_out = true;
      memcpy(data, &write->value, sizeof(write->value));
      result = unmap_draw_buffer(work, &cnt_view);
      if (result != VK_SUCCESS)
         return result;
   }
   util_dynarray_foreach(&work->xfb_query_writes, struct pvr_volcanic_xfb_query_write, write) {
      pvr_query_pool_write_xfb_result(write->pool,
                                      write->query,
                                      write->prims_written,
                                      write->prims_needed);
      if (modified_out)
         *modified_out = true;
   }
   return VK_SUCCESS;
}

static VkResult expand_xfb_counters(struct pvr_volcanic_cmd_buffer *work,
                                    const struct pvr_volcanic_indirect_draw *draw)
{
   work->xfb.active = draw->op == PVR_VOLCANIC_XFB_BEGIN;
   if (work->xfb.active)
      memset(work->xfb.offsets, 0, sizeof(work->xfb.offsets));
   for (unsigned i = 0; i < PVR_XFB_MAX_BUFFERS; ++i) {
      struct pvr_volcanic_counter_ref ref = draw->counters[i];
      if (!ref.buffer)
         continue;
      if (work->xfb.active) {
         VkResult result = read_xfb_counter(work, ref, &work->xfb.offsets[i]);
         if (result != VK_SUCCESS)
            return result;
      } else {
         struct pvr_volcanic_counter_write *write =
            util_dynarray_grow(&work->xfb_counter_writes, struct pvr_volcanic_counter_write, 1);
         if (!write)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         *write = (struct pvr_volcanic_counter_write){ ref, work->xfb.offsets[i] };
      }
   }
   return VK_SUCCESS;
}

/* Multi-viewport PPP state can lose even the layer of later primitives.
 * GS expansion already waits for the output count. Read the index from
 * that same completed stream, keeping adjacent equal targets together
 * without reordering overlapping primitives or repeating XFB writes.
 */
static void
pvr_volcanic_draw_gs_output(struct pvr_volcanic_cmd_buffer *work,
                            uint64_t va, const uint32_t *map, uint32_t count)
{
   const struct pvr_volcanic_pipeline *pipe = work->draw.gfx_pipeline;
   const uint32_t stride = pipe->graphics.gs_out_dwords;
   for (uint32_t first = 0; first < count && work->status == VK_SUCCESS;) {
      const uint32_t end = pvr_volcanic_gs_viewport_run(
         pipe, map, first, count, &work->draw.gs_viewport);
      work->draw.gs_out_vbo_va = va + (uint64_t)first * stride * 4;
      pvr_volcanic_draw(work, false, end - first, 1, 0, 0, 0, 0);
      first = end;
   }
}

static void
pvr_volcanic_emit_tess_chunk_draw(
   struct pvr_volcanic_cmd_buffer *work,
   const struct pvr_volcanic_pipeline *pipe,
   uint32_t vtx_count,
   uint32_t idx_count,
   void *ibo_map,
   uint64_t ibo_va,
   uint64_t tes_vbo_va)
{
   if (pipe->graphics.tess_point_mode) {
      if (!tes_vbo_va || vtx_count == 0U)
         return;
      work->draw.gs_out_vbo_va = tes_vbo_va;
      work->draw.is_tess_ibo = false;
      work->draw.tess_ibo_map = NULL;
      pvr_volcanic_draw(work, false, vtx_count, 1U, 0U, 0, 0U, 0U);
      return;
   }

   if (!tes_vbo_va || !ibo_va || vtx_count == 0U || idx_count == 0U)
      return;
   work->draw.gs_out_vbo_va = tes_vbo_va;
   work->draw.is_tess_ibo = true;
   work->draw.tess_ibo_map = ibo_map;
   work->draw.index_buffer_va = PVR_DEV_ADDR(ibo_va);
   work->draw.index_buffer_size = (uint64_t)idx_count * 4U;
   work->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT32;
   pvr_volcanic_draw(work, true, idx_count, 1U, 0U, 0, 0U, 0U);
}

static VkResult
pvr_volcanic_run_work_compute_sub(struct pvr_volcanic_cmd_buffer *work,
                                  struct pvr_volcanic_sub_cmd *comp_sub,
                                  enum pvr_diag_ind_reason wait_rsn)
{
   VkResult res = work->status;
   if (res == VK_SUCCESS && comp_sub->tess_batch_ops.size > 0U) {
      pvr_volcanic_flush_tess_batch(work, comp_sub);
      res = work->status;
   }
   util_dynarray_clear(&comp_sub->tess_batch_ops);
   if (res == VK_SUCCESS)
      res = pvr_volcanic_terminate_compute(&comp_sub->control_stream, false);
   if (res == VK_SUCCESS) {
      const bool non_empty = !pvr_csb_is_empty(&comp_sub->control_stream);
      res = pvr_volcanic_submit_compute_sub_cmd(work->device, work->expand_queue, comp_sub);
      if (res == VK_SUCCESS && non_empty) {
         work->expand_accepted = true;
         PVR_DIAG_WAIT_SCOPE(PVR_DIAG_WAIT_INDIRECT);
         PVR_DIAG_IND_RSN_ADD(wait_rsn);
         res = pvr_volcanic_wait_queue_sync_complete(work->expand_queue);
      }
   }
   pvr_csb_finish(&comp_sub->control_stream);
   util_dynarray_fini(&comp_sub->shmem_patches);
   util_dynarray_fini(&comp_sub->tess_resets);
   util_dynarray_fini(&comp_sub->tess_batch_ops);
   util_dynarray_fini(&comp_sub->written_imported_bos);
   return res;
}

static void
pvr_volcanic_init_work_compute_sub(struct pvr_volcanic_cmd_buffer *work,
                                   struct pvr_volcanic_sub_cmd *comp_sub)
{
   *comp_sub = (struct pvr_volcanic_sub_cmd){
      .type = PVR_SUB_CMD_TYPE_COMPUTE,
      .transfer_ops = UTIL_DYNARRAY_INIT,
      .shmem_patches = UTIL_DYNARRAY_INIT,
      .indirect_draws = UTIL_DYNARRAY_INIT,
      .query_ops = UTIL_DYNARRAY_INIT,
      .pre_timestamp_ops = UTIL_DYNARRAY_INIT,
      .post_timestamp_ops = UTIL_DYNARRAY_INIT,
      .tess_resets = UTIL_DYNARRAY_INIT,
      .tess_batch_ops = UTIL_DYNARRAY_INIT,
      .written_imported_bos = UTIL_DYNARRAY_INIT,
   };
   pvr_csb_init(work->device, PVR_CMD_STREAM_TYPE_COMPUTE, &comp_sub->control_stream);
}

#define PVR_VOLCANIC_GS_BATCH_SCRATCH_BUDGET \
   PVR_VOLCANIC_GS_SCRATCH_MAX_CACHED_TOTAL_BYTES

struct pvr_volcanic_gs_batch_entry {
   const struct pvr_volcanic_indirect_draw *draw;
   void *counts;
   void *maps[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint64_t stream_va[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint32_t strides[PVR_VOLCANIC_XFB_MAX_STREAMS];
   uint32_t slot_count;
   uint32_t capacity;
   uint32_t width;
   bool discard;
};

struct pvr_volcanic_gs_batch {
   struct pvr_volcanic_sub_cmd *sub;
   struct pvr_volcanic_sub_cmd comp;
   struct util_dynarray entries;
   uint64_t scratch_bytes;
   bool comp_initialized;
   bool prev_may_alias_mem;
};

static void
pvr_volcanic_restore_draw_state(struct pvr_volcanic_cmd_buffer *work,
                                const struct pvr_volcanic_indirect_draw *draw)
{
   work->xfb.active = draw->xfb_active;
   work->draw = draw->state;
   work->vk.dynamic_graphics_state = draw->dynamic;
   memcpy(work->xfb.buffers, draw->bindings, sizeof(draw->bindings));
}

static bool
pvr_volcanic_gs_may_alias_mem(const struct pvr_volcanic_cmd_buffer *work,
                              const struct pvr_volcanic_pipeline *pipe)
{
   const struct pvr_volcanic_pipeline *cs = pipe->graphics.gs_cs_pipeline;
   if (!cs)
      return true;
   if (cs->compute.push_consts_range.count > 0U ||
       cs->compute.desc_set_in_memory_mask != 0U)
      return true;
   u_foreach_bit (s, cs->compute.desc_set_used_mask) {
      if (s >= PVR_MAX_DESCRIPTOR_SETS)
         continue;
      const struct pvr_descriptor_set *set = work->draw.gfx_desc_sets[s];
      if (!set || !set->layout)
         continue;
      if (set->layout->has_update_after_bind ||
          set->layout->has_mutable_descriptor)
         return true;
      for (unsigned b = 0; b < set->layout->binding_count; b++) {
         switch (set->layout->bindings[b].type) {
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

static void
pvr_volcanic_gs_batch_discard(struct pvr_volcanic_gs_batch *batch)
{
   if (batch->comp_initialized) {
      pvr_csb_finish(&batch->comp.control_stream);
      util_dynarray_fini(&batch->comp.shmem_patches);
      util_dynarray_fini(&batch->comp.tess_resets);
      util_dynarray_fini(&batch->comp.tess_batch_ops);
      batch->comp_initialized = false;
   }
   util_dynarray_fini(&batch->entries);
   batch->scratch_bytes = 0U;
   batch->prev_may_alias_mem = false;
}

static VkResult
pvr_volcanic_gs_batch_flush(struct pvr_volcanic_cmd_buffer *work,
                            struct pvr_volcanic_gs_batch *batch)
{
   const unsigned count =
      util_dynarray_num_elements(&batch->entries,
                                 struct pvr_volcanic_gs_batch_entry);
   if (!count) {
      pvr_volcanic_gs_batch_discard(batch);
      return work->status;
   }

   if (work->status != VK_SUCCESS || !batch->comp_initialized) {
      VkResult err = work->status;
      pvr_volcanic_gs_batch_discard(batch);
      return err;
   }

   /* Pass 1: submit and wait once for all batched GS CDM dispatches. */
   VkResult res = pvr_volcanic_run_work_compute_sub(work, &batch->comp,
                                                    PVR_DIAG_IND_W_COMP_GS);
   batch->comp_initialized = false;
   if (res != VK_SUCCESS) {
      util_dynarray_fini(&batch->entries);
      batch->scratch_bytes = 0U;
      batch->prev_may_alias_mem = false;
      return res;
   }

   /* Pass 2: compact, scatter XFB, and draw in exact original order. */
   util_dynarray_foreach(&batch->entries, struct pvr_volcanic_gs_batch_entry, entry) {
      pvr_volcanic_restore_draw_state(work, entry->draw);
      const struct pvr_volcanic_pipeline *pipe = work->draw.gfx_pipeline;

      uint32_t vertices[PVR_VOLCANIC_XFB_MAX_STREAMS] = { 0 };
      for (unsigned s = 0; s < ARRAY_SIZE(entry->strides); s++) {
         if (entry->maps[s]) {
            vertices[s] = pvr_volcanic_compact_gs_stream(
               entry->maps[s], entry->strides[s], s, entry->counts,
               entry->slot_count, entry->capacity, entry->width);
         }
      }

      res = pvr_volcanic_scatter_gs_stream_xfb(work, pipe, vertices, entry->maps);
      if (res != VK_SUCCESS)
         break;

      if (!entry->discard && vertices[0]) {
         if (batch->sub->vis_test_base.addr)
            batch->sub->last_ppp_valid = false;
         work->draw.is_tess_ibo = false;
         work->draw.tess_ibo_map = NULL;
         pvr_volcanic_draw_gs_output(work, entry->stream_va[0],
                                     entry->maps[0], vertices[0]);
         if (work->status != VK_SUCCESS) {
            res = work->status;
            break;
         }
      }
   }

   util_dynarray_fini(&batch->entries);
   batch->scratch_bytes = 0U;
   batch->prev_may_alias_mem = false;
   return res;
}

/* A slot holds the worst-case expanded strip of one invocation. Limit
 * the entire scratch allocation, including counts and additional streams,
 * and split before dispatch: retrying a GS can repeat shader side effects.
 */
static VkResult
pvr_volcanic_run_gs(struct pvr_volcanic_cmd_buffer *work,
                    struct pvr_volcanic_gs_params *params,
                    uint64_t primitives,
                    struct pvr_volcanic_gs_batch *batch,
                    const struct pvr_volcanic_indirect_draw *draw)
{
   if (!primitives)
      return VK_SUCCESS;

   const struct pvr_volcanic_pipeline *pipe = work->draw.gfx_pipeline;
   const bool discard = pvr_volcanic_rasterizer_discard(work);
   const uint32_t width = pipe->graphics.gs_out_verts_per_prim;
   const uint32_t capacity = pipe->graphics.gs_slot_capacity;
   const uint32_t invocations = pipe->graphics.gs_invocations;
   if (!work->expand_queue || !pipe->graphics.gs_cs_pipeline || !invocations || !width)
      return vk_error(work->device, VK_ERROR_INITIALIZATION_FAILED);

   uint32_t strides[PVR_VOLCANIC_XFB_MAX_STREAMS] = { pipe->graphics.gs_out_dwords * 4 };
   if (work->xfb.active) {
      u_foreach_bit (s, pipe->graphics.gs_xfb_streams_written & ~1U)
         strides[s] = pipe->graphics.gs_xfb_stream_dwords[s] * 4;
   }
   uint64_t bytes = sizeof(struct pvr_volcanic_gs_counts);
   for (unsigned s = 0; s < ARRAY_SIZE(strides); s++)
      bytes += (uint64_t)capacity * strides[s];
   const uint64_t budget = (pipe->graphics.tess_has_gs ? 16ULL : 64ULL) << 20;
   const uint32_t max_slots = MIN2(budget / bytes, 65535U * PVR_VOLCANIC_GS_WORKGROUP_SIZE);
   const uint32_t limit = MIN2(primitives, max_slots / invocations);
   if (!limit)
      return vk_error(work->device, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   bool use_batch = batch && draw && !pipe->graphics.tess_has_gs;
   uint64_t entry_bytes = 0U;
   if (use_batch) {
      if (primitives > limit) {
         use_batch = false;
      } else {
         const uint64_t slots64 = primitives * invocations;
         entry_bytes = ALIGN_POT(
            MAX2(slots64 * sizeof(struct pvr_volcanic_gs_counts), 64ULL), 64ULL);
         for (unsigned s = 0; s < ARRAY_SIZE(strides); s++) {
            if (!strides[s])
               continue;
            entry_bytes +=
               ALIGN_POT(MAX2(slots64 * capacity * strides[s], 64ULL), 64ULL);
         }
         if (entry_bytes > PVR_VOLCANIC_GS_BATCH_SCRATCH_BUDGET)
            use_batch = false;
      }
      if (batch->entries.size > 0U &&
          (!use_batch ||
           batch->scratch_bytes > PVR_VOLCANIC_GS_BATCH_SCRATCH_BUDGET - entry_bytes)) {
         VkResult flush_res = pvr_volcanic_gs_batch_flush(work, batch);
         if (flush_res != VK_SUCCESS)
            return flush_res;
         pvr_volcanic_restore_draw_state(work, draw);
      }
   }

   const uint32_t slots = limit * invocations;
   void *counts;
   VkResult res = pvr_volcanic_alloc_gs_scratch(
      work, (uint64_t)slots * sizeof(struct pvr_volcanic_gs_counts),
      &params->counts_va, &counts);
   if (res != VK_SUCCESS)
      return res;
   void *maps[PVR_VOLCANIC_XFB_MAX_STREAMS] = { NULL };
   for (unsigned s = 0; s < ARRAY_SIZE(strides); s++) {
      if (!strides[s])
         continue;
      res = pvr_volcanic_alloc_gs_scratch(
         work, (uint64_t)slots * capacity * strides[s], &params->stream_va[s], &maps[s]);
      if (res != VK_SUCCESS)
         return res;
   }

   if (use_batch) {
      params->first_prim = 0U;
      params->instance_offset = 0U;
      params->slot_count = slots;
      /* Invalid indexed primitives never enter the GS body. */
      memset(counts, 0, params->slot_count * sizeof(struct pvr_volcanic_gs_counts));
      pvr_dev_addr_t addr;
      if (!pvr_volcanic_cmd_upload(work, sizeof(*params), 64, params, &addr))
         return work->status;
      if (!batch->comp_initialized) {
         pvr_volcanic_init_work_compute_sub(work, &batch->comp);
         batch->comp_initialized = true;
      }
      const bool cur_uses_shared_scratch =
         pipe->graphics.gs_cs_pipeline->compute.scratch_info.count > 0U ||
         pipe->graphics.gs_cs_pipeline->compute.spill_size > 0U;
      const bool cur_may_alias =
         pvr_volcanic_gs_may_alias_mem(work, pipe) || cur_uses_shared_scratch;
      const bool need_batch_fence =
         batch->comp.dispatch_count > 0U &&
         (batch->sub->uses_barrier || batch->comp.barrier_pending ||
          batch->prev_may_alias_mem || cur_may_alias);
      if (need_batch_fence)
         pvr_volcanic_emit_cdm_fence(work, &batch->comp);
      batch->comp.cdm_batch_independent =
         batch->comp.dispatch_count > 0U && !need_batch_fence &&
         !batch->sub->uses_barrier && !batch->comp.barrier_pending &&
         !batch->prev_may_alias_mem && !cur_may_alias;
      pvr_volcanic_emit_compute_dispatch(
         work, &batch->comp, pipe->graphics.gs_cs_pipeline,
         DIV_ROUND_UP(params->slot_count, PVR_VOLCANIC_GS_WORKGROUP_SIZE),
         1, 1, true, addr.addr);
      batch->comp.cdm_batch_independent = false;
      if (work->status != VK_SUCCESS)
         return work->status;

      struct pvr_volcanic_gs_batch_entry *entry =
         util_dynarray_grow(&batch->entries, struct pvr_volcanic_gs_batch_entry, 1);
      if (!entry)
         return vk_error(work->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      *entry = (struct pvr_volcanic_gs_batch_entry){
         .draw = draw,
         .counts = counts,
         .slot_count = slots,
         .capacity = capacity,
         .width = width,
         .discard = discard,
      };
      memcpy(entry->maps, maps, sizeof(maps));
      memcpy(entry->stream_va, params->stream_va, sizeof(params->stream_va));
      memcpy(entry->strides, strides, sizeof(strides));
      batch->scratch_bytes += entry_bytes;
      batch->prev_may_alias_mem = cur_may_alias;
      return VK_SUCCESS;
   }

   for (uint64_t first = 0; first < primitives;) {
      /* TES indices address this entire patch batch. Standalone draws
       * instead wrap the primitive ID at each instance boundary.
       */
      if (pipe->graphics.tess_has_gs) {
         params->first_prim = first;
      } else {
         params->first_prim = first % params->prim_count;
         params->instance_offset = first / params->prim_count;
      }
      uint32_t n = MIN2(primitives - first, limit);
      n = MIN2(n, UINT32_MAX - params->first_prim);
      params->slot_count = n * invocations;
      first += n;

      /* Invalid indexed primitives never enter the GS body. */
      memset(counts, 0, params->slot_count * sizeof(struct pvr_volcanic_gs_counts));
      pvr_dev_addr_t addr;
      if (!pvr_volcanic_cmd_upload(work, sizeof(*params), 64, params, &addr))
         return work->status;
      struct pvr_volcanic_sub_cmd comp;
      pvr_volcanic_init_work_compute_sub(work, &comp);
      pvr_volcanic_emit_compute_dispatch(
         work, &comp, pipe->graphics.gs_cs_pipeline,
         DIV_ROUND_UP(params->slot_count, PVR_VOLCANIC_GS_WORKGROUP_SIZE),
         1, 1, true, addr.addr);
      res = pvr_volcanic_run_work_compute_sub(work, &comp,
                                              PVR_DIAG_IND_W_COMP_GS);
      if (res != VK_SUCCESS)
         return res;

      uint32_t vertices[PVR_VOLCANIC_XFB_MAX_STREAMS] = { 0 };
      for (unsigned s = 0; s < ARRAY_SIZE(strides); s++) {
         if (maps[s]) {
            vertices[s] = pvr_volcanic_compact_gs_stream(
               maps[s], strides[s], s, counts, params->slot_count, capacity, width);
         }
      }

      /* Capture every stream exactly once, independent of viewport runs
       * and of whether any rasterization is needed.
       */
      res = pvr_volcanic_scatter_gs_stream_xfb(work, pipe, vertices, maps);
      if (res != VK_SUCCESS)
         return res;

      if (!discard && vertices[0]) {
         /* Graphics consumes the VBO later. Retain only the live prefix
          * when another chunk will overwrite the scratch allocation.
          */
         uint64_t va = params->stream_va[0];
         void *map = maps[0];
         if (first < primitives) {
            size_t size = (size_t)vertices[0] * strides[0];
            res = pvr_volcanic_alloc_gs_scratch(work, size, &va, &map);
            if (res != VK_SUCCESS)
               return res;
            memcpy(map, maps[0], size);
         }
         work->draw.is_tess_ibo = false;
         work->draw.tess_ibo_map = NULL;
         pvr_volcanic_draw_gs_output(work, va, map, vertices[0]);
         if (work->status != VK_SUCCESS)
            return work->status;
      }
   }
   return VK_SUCCESS;
}

static void
pvr_volcanic_expand_graphics_draw(struct pvr_volcanic_cmd_buffer *cmd,
                                   bool indexed, uint32_t count, uint32_t instances,
                                   uint32_t first, int32_t vertex_offset,
                                   uint32_t first_instance, uint32_t draw_id,
                                   struct pvr_volcanic_gs_batch *gs_batch,
                                   const struct pvr_volcanic_indirect_draw *draw)
{
   const struct pvr_volcanic_pipeline *pipe = cmd->draw.gfx_pipeline;
   if (!pipe || !pipe->graphics.has_gs) {
      pvr_volcanic_draw(cmd, indexed, count, instances, first, vertex_offset,
                        first_instance, draw_id);
      return;
   }
   if (!count || !instances)
      return;

   struct pvr_volcanic_gs_params params;
   const uint32_t prim_count =
      pvr_volcanic_fill_gs_params(cmd, pipe, indexed, count, first,
                                  vertex_offset, first_instance, draw_id, &params);
   if (prim_count == 0U)
      return;
   cmd->status = pvr_volcanic_run_gs(cmd, &params, (uint64_t)prim_count * instances,
                                     gs_batch, draw);
}

/* The template is immutable and contains no shader data. Its fourth
 * coordinate word steps the control patch index between instances.
 */
static VkResult
pvr_volcanic_tess_template(struct pvr_volcanic_cmd_buffer *work,
                           const uint8_t *levels,
                           unsigned count, unsigned vertices, unsigned indices,
                           bool swap, uint64_t *coord_va, uint64_t *ibo_va)
{
   if (work->tess_template.swap == swap && work->tess_template.count == count &&
       !memcmp(work->tess_template.levels, levels, count)) {
      *coord_va = work->tess_template.coords;
      *ibo_va = work->tess_template.indices;
      return VK_SUCCESS;
   }

   struct coord {
      float u, v;
      uint32_t patch, period;
   };
   const size_t bytes = vertices * sizeof(struct coord) + indices * sizeof(uint16_t);
   void *map;
   VkResult res = pvr_volcanic_alloc_tess_uncached(work, bytes, coord_va, &map);
   if (res != VK_SUCCESS)
      return res;
   struct coord *out = map;
   uint16_t *ibo = (uint16_t *)(out + vertices);
   *ibo_va = *coord_va + vertices * sizeof(*out);
   work->tess_template.coords = *coord_va;
   work->tess_template.indices = *ibo_va;
   work->tess_template.count = count;
   memcpy(work->tess_template.levels, levels, count);
   work->tess_template.swap = swap;
   unsigned base = 0;
   for (unsigned i = 0; i < count; i++) {
      const unsigned n = levels[i];
      pvr_tess_regular_strips(ibo, n, base, swap);
      ibo += 6 * n * n;
      base += (n + 1) * (n + 1);
      float uv[65];
      for (unsigned x = 0; x <= n; x++)
         uv[x] = pvr_tess_regular_coord(x, n);
      for (unsigned y = 0; y <= n; y++) {
         for (unsigned x = 0; x <= n; x++)
            *out++ = (struct coord){ uv[x], uv[y], i, count };
      }
   }
   return VK_SUCCESS;
}

static VkResult
pvr_volcanic_expand_tess_draw(
   struct pvr_volcanic_cmd_buffer *work,
   const struct pvr_volcanic_pipeline *pipe,
   const struct pvr_volcanic_tess_params *params_map,
   struct pvr_volcanic_tess_draw_cmd *dc,
   struct pvr_volcanic_tess_patch_desc *pdescs,
   void *ibo_map,
   uint64_t ibo_va,
   uint64_t tes_vbo_va,
   uint32_t patch_count,
   uint32_t chunk_vtx_limit,
   uint32_t chunk_idx_limit)
{
   if (!pipe || !dc)
      return VK_SUCCESS;

   struct pvr_volcanic_tess_draw_cmd cmd0;
   memcpy(&cmd0, dc, sizeof(cmd0));
   const bool eval_vs = pipe->graphics.tess_eval_vs;
   if (eval_vs && !params_map)
      return vk_error(work->device, VK_ERROR_INITIALIZATION_FAILED);
   const bool count_only =
      params_map && (params_map->tess_flags & PVR_VOLCANIC_TESS_COUNT_ONLY_BIT);

   const bool point_mode = pipe->graphics.tess_point_mode;
   const bool has_gs = pipe->graphics.tess_has_gs;
   const uint32_t k_verts =
      point_mode ? 1U : (pipe->graphics.tess_domain == 2U ? 2U : 3U);

   if (!count_only && cmd0.overflow == 0U) {
      if (eval_vs)
         work->draw.tess_patch_buf_va = params_map->patch_buf_va;
      pvr_volcanic_emit_tess_chunk_draw(
         work, pipe, MIN2(cmd0.vtx_count, chunk_vtx_limit),
         MIN2(cmd0.idx_count, chunk_idx_limit), ibo_map, ibo_va, tes_vbo_va);
      return work->status;
   }

   if (!work->expand_queue || !pdescs || !params_map)
      return vk_error(work->device, VK_ERROR_INITIALIZATION_FAILED);

   const uint32_t tes_stride_bytes =
      MAX2(pipe->graphics.tess_tes_out_dwords, 1U) * 4U;
   const uint32_t eff_vtx_limit =
      MAX2(MIN2(262144U, (16U * 1024U * 1024U) / MAX2(tes_stride_bytes, 16U)), 4225U);
   const uint32_t eff_idx_limit = 1048576U;

   uint64_t diag_tot_v = 0ULL;
   uint64_t diag_tot_i = 0ULL;
   uint64_t diag_reg_draws = 0ULL;
   uint32_t p = 0U;
   while (p < patch_count && work->status == VK_SUCCESS) {
      while (p < patch_count && pdescs[p].vtx_count == 0U)
         p++;
      if (p >= patch_count)
         break;

      /* Split at patch boundaries. A nonregular run keeps absolute patch
       * IDs and goes through the normal generator with its own header.
       */
      uint8_t levels[ARRAY_SIZE(work->tess_template.levels)];
      const bool regular = eval_vs && count_only && pvr_tess_regular_level(&pdescs[p]);
      const uint32_t vtx_limit = regular ? 65536U : eff_vtx_limit;
      uint32_t p_start = p;
      uint32_t c_vtx = 0U;
      uint32_t c_idx = 0U;
      while (p < patch_count) {
         const uint32_t pv = pdescs[p].vtx_count;
         const uint32_t pi = pdescs[p].idx_count;
         const unsigned n = eval_vs && count_only ? pvr_tess_regular_level(&pdescs[p]) : 0;
         if (p > p_start &&
             ((uint64_t)c_vtx + pv > vtx_limit ||
              (!point_mode && (uint64_t)c_idx + pi > eff_idx_limit) ||
              regular != (n != 0) || (regular && p - p_start == ARRAY_SIZE(levels))))
            break;
         if (regular) {
            levels[p - p_start] = n;
         } else {
            pdescs[p].vtx_base = c_vtx;
            pdescs[p].idx_base = c_idx;
         }
         c_vtx += pv;
         c_idx += pi;
         p++;
         if (c_vtx >= vtx_limit || (!point_mode && c_idx >= eff_idx_limit))
            break;
      }
      uint32_t p_end = p;
      if (c_vtx == 0U)
         continue;
      if (PVR_DIAG_ENABLED()) {
         diag_tot_v += c_vtx;
         diag_tot_i += c_idx;
         if (regular)
            diag_reg_draws++;
      }

      uint64_t c_coord_va = 0ULL;
      uint64_t c_ibo_va = 0ULL;
      void *c_ibo_map = NULL;
      uint64_t c_tes_vbo_va = 0ULL;
      VkResult res;
      if (regular) {
         const unsigned period = pvr_tess_regular_period(levels, p_end - p_start);
         const unsigned repeats = (p_end - p_start) / period;
         const unsigned indices = c_idx / repeats;
         res = pvr_volcanic_tess_template(work, levels, period, c_vtx / repeats,
                                          indices, params_map->tess_flags & BITFIELD_BIT(3),
                                          &c_coord_va, &c_ibo_va);
         if (res != VK_SUCCESS)
            return res;
         work->draw.tess_patch_buf_va = params_map->patch_buf_va +
            (uint64_t)p_start * pipe->graphics.tess_patch_stride_dw * 4;
         work->draw.gs_out_vbo_va = c_coord_va;
         work->draw.is_tess_ibo = true;
         work->draw.tess_ibo_map = NULL;
         work->draw.index_buffer_va = PVR_DEV_ADDR(c_ibo_va);
         work->draw.index_buffer_size = indices * 2U;
         work->draw.index_type = VOLCANIC_DCE_INDEX_TYPE_UINT16;
         pvr_volcanic_draw(work, true, indices, repeats, 0U, 0, 0U, 0U);
         continue;
      }
      res = pvr_volcanic_alloc_tess_gpu(work, (uint64_t)c_vtx * 16U, &c_coord_va);
      if (res == VK_SUCCESS && !eval_vs) {
         res = pvr_volcanic_alloc_tess_gpu(
            work, (uint64_t)c_vtx * tes_stride_bytes, &c_tes_vbo_va);
      }
      if (res == VK_SUCCESS && !point_mode && c_idx > 0U) {
         if (work->xfb.active && !has_gs) {
            res = pvr_volcanic_alloc_tess_uncached(
               work, (uint64_t)c_idx * 4U, &c_ibo_va, &c_ibo_map);
         } else {
            res = pvr_volcanic_alloc_tess_gpu(
               work, (uint64_t)c_idx * 4U, &c_ibo_va);
         }
      }
      if (res != VK_SUCCESS)
         return res;

      const uint32_t tes_group_x =
         (uint32_t)CLAMP(DIV_ROUND_UP(c_vtx, 64U), 1U, 512U);
      const uint32_t chunk_prims =
         point_mode ? c_vtx : (c_idx / k_verts);
      struct pvr_volcanic_tess_params c_params = *params_map;
      /* GS output counts and XFB scatter require CPU readback. Otherwise
       * give each chunk its own header and append it to the submission's
       * CDM stream. The graphics fence retains both streams and outputs.
       */
      const bool batch = !has_gs && !work->xfb.active;
      if (batch) {
         void *map;
         res = pvr_volcanic_alloc_tess_uncached(work, sizeof(*dc),
                                                &c_params.draw_cmd_va, &map);
         if (res != VK_SUCCESS)
            return res;
         dc = map;
      }
      c_params.tess_coord_va = c_coord_va;
      c_params.tess_ibo_va = c_ibo_va;
      c_params.tes_vbo_va = c_tes_vbo_va;
      c_params.chunk_vtx_limit = c_vtx;
      c_params.chunk_idx_limit = c_idx;
      c_params.tes_threads = tes_group_x * 64U;
      pvr_dev_addr_t c_params_addr = PVR_DEV_ADDR_INVALID;
      if (!pvr_volcanic_cmd_upload(work, sizeof(c_params), 64U, &c_params, &c_params_addr))
         return work->status;

      *dc = (struct pvr_volcanic_tess_draw_cmd){
         .vtx_count = c_vtx,
         .idx_count = c_idx,
         .cpu_chunk_mode = 1U,
         .chunk_patch_start = p_start,
         .chunk_patch_end = p_end,
      };

      struct pvr_volcanic_sub_cmd local, *comp = &local;
      if (batch) {
         comp = pvr_volcanic_ensure_gs_pre_compute_sub_cmd(work, work->current_sub_cmd);
         if (!comp)
            return work->status;
         if (comp->tess_batch_ops.size > 0U)
            pvr_volcanic_flush_tess_batch(work, comp);
         if (comp->gs_compact_ops.size > 0U)
            pvr_volcanic_flush_gs_compact_batch(work, comp);
      } else {
         pvr_volcanic_init_work_compute_sub(work, comp);
      }

      pvr_volcanic_emit_compute_dispatch(work, comp,
                                         pipe->graphics.tess_gen_pipeline,
                                         DIV_ROUND_UP(p_end - p_start, 64U), 1U, 1U,
                                         false, c_params_addr.addr);
      if (eval_vs) {
         work->draw.tess_patch_buf_va = params_map->patch_buf_va;
         c_tes_vbo_va = c_coord_va;
      } else if (work->status == VK_SUCCESS) {
         pvr_volcanic_emit_cdm_fence(work, comp);
         pvr_volcanic_emit_compute_dispatch(work, comp,
                                            pipe->graphics.tes_cs_pipeline,
                                            tes_group_x, 1U, 1U,
                                            true, c_params_addr.addr);
      }
      res = batch ? work->status
                  : pvr_volcanic_run_work_compute_sub(work, comp,
                                                      PVR_DIAG_IND_W_COMP_TESS);
      if (res != VK_SUCCESS)
         return res;

      if (has_gs) {
         struct pvr_volcanic_gs_params gs = {
            .index_buf_va = c_ibo_va,
            .tes_vbo_va = c_tes_vbo_va,
            .tess_coord_va = c_coord_va,
            .prim_count = params_map->prims_per_instance,
            .first_patch = params_map->first_patch,
         };
         res = pvr_volcanic_run_gs(work, &gs, chunk_prims, NULL, NULL);
         if (res != VK_SUCCESS)
            return res;
      } else {
         pvr_volcanic_emit_tess_chunk_draw(
            work, pipe, c_vtx, c_idx, c_ibo_map, c_ibo_va, c_tes_vbo_va);
      }
   }
   if (PVR_DIAG_ENABLED() && (diag_tot_v || diag_tot_i || diag_reg_draws))
      PVR_DIAG_IND_TESS_OVF_EXPAND_ADD(diag_tot_v, diag_tot_i, diag_reg_draws);
   return work->status;
}

static VkResult pvr_volcanic_expand_draw_inner(struct pvr_volcanic_cmd_buffer *work,
                                               const struct pvr_volcanic_indirect_draw *draw,
                                               struct pvr_volcanic_gs_batch *gs_batch)
{
   const struct pvr_volcanic_pipeline *pipe = draw->state.gfx_pipeline;
   const bool is_gs_draw =
      (draw->op == PVR_VOLCANIC_DRAW_DIRECT ||
       draw->op == PVR_VOLCANIC_DRAW_INDIRECT) &&
      pipe && pipe->graphics.has_gs;
   if (gs_batch && (!is_gs_draw ||
                    (draw->op == PVR_VOLCANIC_DRAW_INDIRECT &&
                     draw->has_count_buffer))) {
      VkResult flush_res = pvr_volcanic_gs_batch_flush(work, gs_batch);
      if (flush_res != VK_SUCCESS)
         return flush_res;
   }
   pvr_volcanic_restore_draw_state(work, draw);
   switch (draw->op) {
   case PVR_VOLCANIC_XFB_BEGIN:
   case PVR_VOLCANIC_XFB_END:
      return expand_xfb_counters(work, draw);
   case PVR_VOLCANIC_XFB_QUERY_BEGIN:
      if (draw->query_stream < PVR_VOLCANIC_XFB_MAX_STREAMS && draw->query_pool) {
         work->xfb_query.streams[draw->query_stream] = (struct pvr_volcanic_xfb_query_slot){
            .pool = draw->query_pool,
            .query = draw->query_index,
         };
         work->xfb_query.active_mask |= BITFIELD_BIT(draw->query_stream);
         work->reset_dirty_flags |= PVR_VOLCANIC_RESET_XFB_QUERY;
      }
      return VK_SUCCESS;
   case PVR_VOLCANIC_XFB_QUERY_END:
      if (draw->query_stream < PVR_VOLCANIC_XFB_MAX_STREAMS &&
          (work->xfb_query.active_mask & BITFIELD_BIT(draw->query_stream))) {
         const struct pvr_volcanic_xfb_query_slot *slot =
            &work->xfb_query.streams[draw->query_stream];
         struct pvr_volcanic_xfb_query_write *write =
            util_dynarray_grow(&work->xfb_query_writes,
                               struct pvr_volcanic_xfb_query_write, 1);
         if (!write)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         *write = (struct pvr_volcanic_xfb_query_write){
            .pool = slot->pool,
            .query = slot->query,
            .prims_written = slot->prims_written,
            .prims_needed = slot->prims_needed,
         };
         work->xfb_query.active_mask &= ~BITFIELD_BIT(draw->query_stream);
         work->xfb_query.streams[draw->query_stream].pool = NULL;
      }
      return VK_SUCCESS;
   case PVR_VOLCANIC_DRAW_BYTE_COUNT: {
      uint32_t bytes;
      VkResult result = read_xfb_counter(work,
         (struct pvr_volcanic_counter_ref){ draw->buffer, draw->offset }, &bytes);
      if (result != VK_SUCCESS)
         return result;
      uint32_t vertices = draw->stride && bytes > draw->counter_offset
                             ? (bytes - draw->counter_offset) / draw->stride : 0;
      pvr_volcanic_expand_graphics_draw(work, false, vertices, draw->instance_count,
                                        0, 0, draw->first_instance, 0, NULL, NULL);
      return work->status;
   }
   case PVR_VOLCANIC_DRAW_DIRECT:
      pvr_volcanic_expand_graphics_draw(work, draw->indexed, draw->count,
                                        draw->instance_count, draw->first,
                                        draw->vertex_offset, draw->first_instance, 0,
                                        gs_batch, draw);
      return work->status;
   case PVR_VOLCANIC_DRAW_TESS:
      return pvr_volcanic_expand_tess_draw(
         work, draw->state.gfx_pipeline,
         draw->tess_params_map, draw->tess_draw_cmd_map,
         draw->tess_patch_desc_map, draw->tess_ibo_map,
         draw->tess_ibo_va, draw->tess_vbo_va,
         draw->tess_patch_count, draw->tess_chunk_vtx_limit,
         draw->tess_chunk_idx_limit);
   case PVR_VOLCANIC_DRAW_TESS_INDIRECT:
   case PVR_VOLCANIC_DRAW_INDIRECT:
      break;
   }
   uint32_t draw_count = draw->count;
   if (draw->has_count_buffer) {
      uint32_t hw_count = 0U;
      VkResult cnt_res = read_xfb_counter(work,
         (struct pvr_volcanic_counter_ref){ draw->count_buffer, draw->count_offset },
         &hw_count);
      if (cnt_res != VK_SUCCESS)
         return cnt_res;
      draw_count = MIN2(draw_count, hw_count);
      if (!draw_count)
         return VK_SUCCESS;
   }
   const size_t size = draw->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                     : sizeof(VkDrawIndirectCommand);
   void *data;
   struct pvr_volcanic_bo_cpu_view draw_view = { 0 };
   VkResult result = map_draw_buffer(work, draw->buffer, draw->offset,
      (uint64_t)(draw_count - 1) * draw->stride + size, false, &draw_view, &data);
   if (result != VK_SUCCESS)
      return result;
   for (uint32_t i = 0; i < draw_count && work->status == VK_SUCCESS; ++i) {
      work->draw = draw->state;
      const void *args = (const uint8_t *)data + (VkDeviceSize)i * draw->stride;
      if (draw->op == PVR_VOLCANIC_DRAW_TESS_INDIRECT) {
         if (!pipe || !pipe->graphics.is_tess || !work->expand_queue)
            continue;
         uint32_t cnt = 0U, insts = 0U, first = 0U, first_inst = 0U;
         int32_t vtx_off = 0;
         if (draw->indexed) {
            VkDrawIndexedIndirectCommand cmd;
            memcpy(&cmd, args, sizeof(cmd));
            cnt = cmd.indexCount;
            insts = cmd.instanceCount;
            first = cmd.firstIndex;
            vtx_off = cmd.vertexOffset;
            first_inst = cmd.firstInstance;
         } else {
            VkDrawIndirectCommand cmd;
            memcpy(&cmd, args, sizeof(cmd));
            cnt = cmd.vertexCount;
            insts = cmd.instanceCount;
            first = cmd.firstVertex;
            first_inst = cmd.firstInstance;
         }
         const uint32_t patch_cp = pvr_volcanic_tess_patch_cp_for_draw(work, pipe);
         const uint32_t tess_flags = pvr_volcanic_tess_flags_for_draw(work, pipe);
         const uint32_t prims_per_inst = cnt / patch_cp;
         if (prims_per_inst == 0U || insts == 0U)
            continue;
         struct pvr_volcanic_tess_indirect_inst {
            const struct pvr_volcanic_tess_params *params_map;
            struct pvr_volcanic_tess_draw_cmd *draw_cmd_map;
            struct pvr_volcanic_tess_patch_desc *patch_desc_map;
            void *ibo_map;
            uint64_t ibo_va;
            uint64_t tes_vbo_va;
            uint32_t patch_count;
            uint32_t c_vtx_lim;
            uint32_t c_idx_lim;
         };
         struct pvr_volcanic_tess_indirect_inst stack_prepasses[8];
         struct pvr_volcanic_tess_indirect_inst *prepasses = stack_prepasses;
         if (insts > ARRAY_SIZE(stack_prepasses)) {
            size_t alloc_bytes = 0U;
            if (__builtin_mul_overflow((size_t)insts, sizeof(*prepasses), &alloc_bytes)) {
               work->status = vk_error(work->device, VK_ERROR_OUT_OF_HOST_MEMORY);
               break;
            }
            prepasses = vk_alloc(&work->device->vk.alloc,
                                 alloc_bytes,
                                 8U,
                                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
            if (!prepasses) {
               work->status = vk_error(work->device, VK_ERROR_OUT_OF_HOST_MEMORY);
               break;
            }
         }
         struct pvr_volcanic_sub_cmd comp_sub;
         pvr_volcanic_init_work_compute_sub(work, &comp_sub);
         VkResult t_res = VK_SUCCESS;
         uint32_t encoded = 0U;
         for (uint32_t inst_i = 0U; inst_i < insts && work->status == VK_SUCCESS; inst_i++) {
            struct pvr_volcanic_tess_indirect_inst *out = &prepasses[inst_i];
            *out = (struct pvr_volcanic_tess_indirect_inst){ 0 };
            /* encode_tess_prepass emits a CDM fence whenever comp_sub is non-empty
             * and allocates distinct draw_cmd_map / patch_desc_map / scratch per call.
             */
            t_res = pvr_volcanic_encode_tess_prepass(
               work, &comp_sub, pipe, draw->indexed, prims_per_inst * patch_cp, 1U,
               first, vtx_off, first_inst + inst_i, i, patch_cp, 0U, tess_flags, false,
               &out->params_map, &out->draw_cmd_map, &out->patch_desc_map,
               &out->ibo_map, &out->ibo_va, &out->tes_vbo_va,
               &out->patch_count, &out->c_vtx_lim, &out->c_idx_lim);
            if (t_res != VK_SUCCESS)
               break;
            encoded++;
         }
         if (t_res == VK_SUCCESS && encoded > 0U && work->status == VK_SUCCESS) {
            t_res = pvr_volcanic_run_work_compute_sub(work, &comp_sub,
                                                      PVR_DIAG_IND_W_COMP_TESS);
         } else {
            pvr_csb_finish(&comp_sub.control_stream);
            util_dynarray_fini(&comp_sub.shmem_patches);
            util_dynarray_fini(&comp_sub.tess_resets);
            util_dynarray_fini(&comp_sub.tess_batch_ops);
         }
         if (t_res != VK_SUCCESS) {
            work->status = t_res;
         } else {
            for (uint32_t inst_i = 0U; inst_i < encoded && work->status == VK_SUCCESS; inst_i++) {
               const struct pvr_volcanic_tess_indirect_inst *in = &prepasses[inst_i];
               work->draw = draw->state;
               work->status = pvr_volcanic_expand_tess_draw(
                  work, pipe, in->params_map, in->draw_cmd_map, in->patch_desc_map,
                  in->ibo_map, in->ibo_va, in->tes_vbo_va,
                  in->patch_count, in->c_vtx_lim, in->c_idx_lim);
            }
         }
         if (prepasses != stack_prepasses)
            vk_free(&work->device->vk.alloc, prepasses);
         continue;
      }
      if (draw->indexed) {
         VkDrawIndexedIndirectCommand cmd;
         memcpy(&cmd, args, sizeof(cmd));
         pvr_volcanic_expand_graphics_draw(work, true, cmd.indexCount, cmd.instanceCount,
                                           cmd.firstIndex, cmd.vertexOffset, cmd.firstInstance, i,
                                           gs_batch, draw);
      } else {
         VkDrawIndirectCommand cmd;
         memcpy(&cmd, args, sizeof(cmd));
         pvr_volcanic_expand_graphics_draw(work, false, cmd.vertexCount, cmd.instanceCount,
                                           cmd.firstVertex, 0, cmd.firstInstance, i,
                                           gs_batch, draw);
      }
   }
   result = unmap_draw_buffer(work, &draw_view);
   return work->status != VK_SUCCESS ? work->status : result;
}

static VkResult pvr_volcanic_expand_draw(struct pvr_volcanic_cmd_buffer *work,
                                         const struct pvr_volcanic_indirect_draw *draw,
                                         struct pvr_volcanic_gs_batch *gs_batch)
{
   const VkRect2D saved_area = work->render_area;
   const bool area_changed = !rect2d_equal(saved_area, draw->render_area);
   if (area_changed && work->current_sub_cmd)
      invalidate_draw_packets(work->current_sub_cmd);
   work->render_area = draw->render_area;
   VkResult res = pvr_volcanic_expand_draw_inner(work, draw, gs_batch);
   work->render_area = saved_area;
   if (area_changed && work->current_sub_cmd)
      invalidate_draw_packets(work->current_sub_cmd);
   return res;
}

static VkResult pvr_volcanic_copy_draw_packets(struct pvr_csb *csb,
                                               const struct util_dynarray *source,
                                               uint32_t begin, uint32_t end)
{
   if (end != begin) {
      void *dst = pvr_arch_csb_alloc_dwords(csb, (end - begin) / sizeof(uint32_t));
      if (!dst)
         return pvr_csb_get_status(csb);
      memcpy(dst, (uint8_t *)source->data + begin, end - begin);
   }
   return VK_SUCCESS;
}

bool
pvr_volcanic_sub_cmd_needs_cpu_arg_wait(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd || sub_cmd->indirect_draws.size == 0U)
      return false;

   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      switch (draw->op) {
      case PVR_VOLCANIC_DRAW_INDIRECT:
      case PVR_VOLCANIC_DRAW_TESS_INDIRECT:
      case PVR_VOLCANIC_DRAW_BYTE_COUNT:
         return true;
      case PVR_VOLCANIC_XFB_BEGIN:
      case PVR_VOLCANIC_XFB_END:
         for (uint32_t i = 0U; i < PVR_XFB_MAX_BUFFERS; i++) {
            if (draw->counters[i].buffer != NULL)
               return true;
         }
         break;
      case PVR_VOLCANIC_DRAW_DIRECT:
         if (draw->xfb_active)
            return true;
         break;
      case PVR_VOLCANIC_DRAW_TESS:
         if (draw->tess_draw_cmd_map || draw->xfb_active)
            return true;
         break;
      case PVR_VOLCANIC_XFB_QUERY_BEGIN:
      case PVR_VOLCANIC_XFB_QUERY_END:
         break;
      }
   }

   return false;
}

bool
pvr_volcanic_sub_cmd_only_needs_tess_cdm_draws(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd || sub_cmd->indirect_draws.size == 0U)
      return false;

   bool has_tess_wait = false;
   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      switch (draw->op) {
      case PVR_VOLCANIC_DRAW_INDIRECT:
      case PVR_VOLCANIC_DRAW_TESS_INDIRECT:
      case PVR_VOLCANIC_DRAW_BYTE_COUNT:
         return false;
      case PVR_VOLCANIC_XFB_BEGIN:
      case PVR_VOLCANIC_XFB_END:
         for (uint32_t i = 0U; i < PVR_XFB_MAX_BUFFERS; i++) {
            if (draw->counters[i].buffer != NULL)
               return false;
         }
         break;
      case PVR_VOLCANIC_DRAW_DIRECT:
         if (draw->xfb_active)
            return false;
         break;
      case PVR_VOLCANIC_DRAW_TESS:
         if (draw->xfb_active)
            return false;
         if (draw->tess_draw_cmd_map)
            has_tess_wait = true;
         break;
      case PVR_VOLCANIC_XFB_QUERY_BEGIN:
      case PVR_VOLCANIC_XFB_QUERY_END:
         break;
      }
   }

   return has_tess_wait;
}

static bool
pvr_volcanic_sub_cmd_spec_load_idempotent(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   const uint8_t mode = sub_cmd->spec_load_replay_mode;
   if (mode == PVR_VOLCANIC_SPEC_LOAD_DEPTH_MIN ||
       mode == PVR_VOLCANIC_SPEC_LOAD_DEPTH_MAX) {
      return !sub_cmd->any_draw_writes_stencil &&
             sub_cmd->color_load_mask == 0U &&
             sub_cmd->color_store_mask == 0U;
   }
   if (mode == PVR_VOLCANIC_SPEC_LOAD_LEQUAL_OPAQUE ||
       mode == PVR_VOLCANIC_SPEC_LOAD_GEQUAL_OPAQUE ||
       mode == PVR_VOLCANIC_SPEC_LOAD_ALWAYS_OPAQUE) {
      return (sub_cmd->spec_stencil_read_mask &
              sub_cmd->spec_stencil_write_mask) == 0U &&
             (!sub_cmd->any_draw_writes_stencil ||
              sub_cmd->spec_stencil_write_mask != 0U);
   }
   return false;
}

static bool
pvr_volcanic_sub_cmd_spec_loaded_readonly_or_clear(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   return sub_cmd->color_load_mask == 0U &&
          (!sub_cmd->depth_load || !sub_cmd->any_draw_writes_depth) &&
          (!sub_cmd->stencil_load || !sub_cmd->any_draw_writes_stencil);
}

static bool
pvr_volcanic_sub_cmd_can_emit_spec_pass_abort(
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   bool *mixed_out)
{
   if (mixed_out)
      *mixed_out = false;
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       !sub_cmd->spec_tess_hw_ind ||
       !pvr_volcanic_sub_cmd_spec_meta_ok(sub_cmd))
      return false;

   const struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
   if (!gs_sub || gs_sub->cdm_terminated ||
       pvr_csb_is_empty(&gs_sub->control_stream) ||
       gs_sub->has_xfb_writes || gs_sub->has_mem_write ||
       gs_sub->has_storage_image_write || gs_sub->writes_external_bo ||
       gs_sub->writes_imported_bo)
      return false;

   if (pvr_volcanic_sub_cmd_spec_loaded_readonly_or_clear(sub_cmd) ||
       pvr_volcanic_sub_cmd_spec_load_idempotent(sub_cmd))
      return false;

   const size_t n_draws =
      sub_cmd->indirect_draws.size / sizeof(struct pvr_volcanic_indirect_draw);
   if (n_draws == 0U || sub_cmd->draw_count < n_draws)
      return false;
   const bool mixed = sub_cmd->draw_count > n_draws;
   if (!mixed && n_draws < 2U)
      return false;
   if (mixed_out)
      *mixed_out = mixed;

   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      if (draw->op != PVR_VOLCANIC_DRAW_TESS || draw->xfb_active ||
          !draw->spec_hw_ind || !draw->tess_draw_cmd_map ||
          !draw->tess_params_map || draw->tess_params_map->draw_cmd_va == 0ULL ||
          draw->spec_end_offset < draw->stream_offset)
         return false;
   }

   return true;
}

static void
pvr_volcanic_emit_spec_tess_pass_abort(struct pvr_volcanic_cmd_buffer *cmd,
                                       struct pvr_volcanic_sub_cmd *sub_cmd,
                                       struct pvr_volcanic_sub_cmd *gs_sub)
{
   bool mixed = false;
   if (cmd->status != VK_SUCCESS ||
       !pvr_volcanic_sub_cmd_can_emit_spec_pass_abort(sub_cmd, &mixed))
      return;
   if (mixed &&
       (sub_cmd->dce_resident_desc_addr.addr == 0ULL ||
        sub_cmd->dce_abort_handle_addr.addr == 0ULL ||
        sub_cmd->dce_handle_count == 0U))
      return;

   struct pvr_volcanic_pipeline *abort_pipe = NULL;
   VkResult res = pvr_volcanic_get_tess_pass_abort_pipeline(cmd->device,
                                                            &abort_pipe);
   if (res != VK_SUCCESS || !abort_pipe)
      return;

   const uint32_t n_draws =
      (uint32_t)(sub_cmd->indirect_draws.size /
                 sizeof(struct pvr_volcanic_indirect_draw));
   size_t entries_bytes = 0U;
   size_t total_bytes = 0U;
   if (__builtin_mul_overflow((size_t)n_draws,
                              sizeof(struct pvr_volcanic_tess_pass_abort_entry),
                              &entries_bytes) ||
       __builtin_add_overflow(sizeof(struct pvr_volcanic_tess_pass_abort_params),
                              entries_bytes,
                              &total_bytes))
      return;

   pvr_dev_addr_t params_addr = PVR_DEV_ADDR_INVALID;
   uint8_t *raw = pvr_volcanic_cmd_upload(cmd, total_bytes, 16U, NULL,
                                          &params_addr);
   if (!raw)
      return;

   struct pvr_volcanic_tess_pass_abort_params hdr = {
      .draw_count = n_draws,
   };
   if (mixed) {
      const pvr_dev_addr_t state_va =
         PVR_DEV_ADDR_OFFSET(sub_cmd->dce_resident_desc_addr, 0x20U);
      uint64_t normal_rdesc[2] = { 0 };
      uint64_t abort_rdesc[2] = { 0 };
      pvr_volcanic_pack_dce_resident_desc(sub_cmd->dce_handle_addr, state_va,
                                          normal_rdesc);
      pvr_volcanic_pack_dce_resident_desc(sub_cmd->dce_abort_handle_addr,
                                          state_va, abort_rdesc);
      hdr.normal_handle_count = sub_cmd->dce_handle_count;
      hdr.dce_rdesc_va = sub_cmd->dce_resident_desc_addr.addr;
      hdr.normal_rdesc0 = normal_rdesc[0];
      hdr.abort_rdesc0 = abort_rdesc[0];
   }
   memcpy(raw, &hdr, sizeof(hdr));
   struct pvr_volcanic_tess_pass_abort_entry *entries =
      (struct pvr_volcanic_tess_pass_abort_entry *)(raw + sizeof(hdr));
   uint32_t idx = 0U;
   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      const bool point_mode =
         (draw->tess_params_map->tess_flags &
          PVR_VOLCANIC_TESS_POINT_MODE_BIT) != 0U;
      entries[idx++] = (struct pvr_volcanic_tess_pass_abort_entry){
         .draw_cmd_va = draw->tess_params_map->draw_cmd_va,
         .hw_cnt_offset = point_mode
            ? (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd,
                                 hw_draw.ni.vertex_count)
            : (uint32_t)offsetof(struct pvr_volcanic_tess_draw_cmd,
                                 hw_draw.idx.index_count),
      };
   }

   if (!gs_sub->last_was_fence)
      pvr_volcanic_emit_cdm_fence(cmd, gs_sub);
   if (cmd->status != VK_SUCCESS)
      return;
   pvr_volcanic_emit_compute_dispatch(cmd, gs_sub, abort_pipe,
                                      1U, 1U, 1U, false, params_addr.addr);
   if (cmd->status == VK_SUCCESS)
      sub_cmd->spec_tess_pass_abort_guarded = true;
}

bool
pvr_volcanic_sub_cmd_can_speculate_tess(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       !sub_cmd->spec_tess_hw_ind || sub_cmd->indirect_draws.size == 0U ||
       !pvr_volcanic_sub_cmd_spec_meta_ok(sub_cmd) ||
       !sub_cmd->rt_dataset || !sub_cmd->rt_dataset->ws_rt_dataset ||
       !sub_cmd->dce_handle_map || !sub_cmd->dce_resident_desc_map)
      return false;

   const struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
   if (!gs_sub || !gs_sub->cdm_terminated ||
       pvr_csb_is_empty(&gs_sub->control_stream) ||
       gs_sub->has_xfb_writes || gs_sub->has_mem_write ||
       gs_sub->has_storage_image_write || gs_sub->writes_external_bo ||
       gs_sub->writes_imported_bo)
      return false;

   /* Replay idempotency: allow
    * - clear/dont-care color with unloaded or read-only loaded depth/stencil,
    * - a single speculative draw (a hardware 0-vertex no-op if overflow == 1),
    *   even when cleared and loaded attachments are mixed,
    * - a pass whose draws are all speculative tess draws guarded by the
    *   pass-abort compute dispatch (zeroing every draw if any overflows), or
    * - passes where every draw is idempotent under replay (depth-only min/max
    *   without stencil writes, or opaque full-mask LEQUAL/GEQUAL/ALWAYS with
    *   either no stencil writes or disjoint overwrite-only REPLACE stencil).
    */
   const bool loaded_readonly_or_clear =
      pvr_volcanic_sub_cmd_spec_loaded_readonly_or_clear(sub_cmd);
   const bool single_spec_draw =
      sub_cmd->draw_count == 1U &&
      sub_cmd->indirect_draws.size == sizeof(struct pvr_volcanic_indirect_draw);
   const bool abort_guarded_pass =
      single_spec_draw || sub_cmd->spec_tess_pass_abort_guarded;
   const bool idempotent_load =
      pvr_volcanic_sub_cmd_spec_load_idempotent(sub_cmd);
   if (!loaded_readonly_or_clear && !abort_guarded_pass && !idempotent_load)
      return false;

   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      if (draw->op != PVR_VOLCANIC_DRAW_TESS || draw->xfb_active ||
          !draw->spec_hw_ind || !draw->tess_draw_cmd_map ||
          draw->spec_end_offset < draw->stream_offset)
         return false;
   }

   return true;
}

#ifdef PVR_VOLCANIC_DIAG_TELEMETRY
uint32_t
pvr_volcanic_sub_cmd_spec_reject_mask(
   const struct pvr_volcanic_sub_cmd *sub_cmd)
{
   if (!sub_cmd || sub_cmd->type != PVR_SUB_CMD_TYPE_GRAPHICS ||
       sub_cmd->indirect_draws.size == 0U)
      return 0U;

   bool has_tess_draw = false;
   uint32_t draw_mask = 0U;
   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      if (draw->op == PVR_VOLCANIC_DRAW_TESS)
         has_tess_draw = true;
      else
         draw_mask |= PVR_DIAG_SPEC_REJ_DRAW_NON_TESS;
      if (draw->xfb_active)
         draw_mask |= PVR_DIAG_SPEC_REJ_DRAW_XFB_ACTIVE;
      if (!draw->spec_hw_ind)
         draw_mask |= PVR_DIAG_SPEC_REJ_DRAW_NOT_SPEC;
      if (!draw->tess_draw_cmd_map)
         draw_mask |= PVR_DIAG_SPEC_REJ_DRAW_NO_CMD_MAP;
      if (draw->spec_end_offset < draw->stream_offset)
         draw_mask |= PVR_DIAG_SPEC_REJ_DRAW_BAD_OFFSET;
   }
   if (!has_tess_draw)
      return 0U;

   uint32_t mask = draw_mask;
   if (!sub_cmd->spec_tess_hw_ind)
      mask |= PVR_DIAG_SPEC_REJ_NO_SPEC_FLAG;
   if (sub_cmd->simultaneous_use)
      mask |= PVR_DIAG_SPEC_REJ_SIMULTANEOUS_USE;
   if (sub_cmd->has_xfb_writes)
      mask |= PVR_DIAG_SPEC_REJ_HAS_XFB_WRITES;
   if (sub_cmd->has_mem_write)
      mask |= PVR_DIAG_SPEC_REJ_HAS_MEM_WRITE;
   if (sub_cmd->has_storage_image_write)
      mask |= PVR_DIAG_SPEC_REJ_HAS_STORAGE_WRITE;
   if (sub_cmd->has_mid_rp_barrier)
      mask |= PVR_DIAG_SPEC_REJ_HAS_MID_RP_BARR;
   if (sub_cmd->writes_external_bo || sub_cmd->writes_imported_bo)
      mask |= PVR_DIAG_SPEC_REJ_WRITES_EXT_IMP_BO;
   if (sub_cmd->query_ops.size != 0U)
      mask |= PVR_DIAG_SPEC_REJ_QUERY_OPS;
   if (!pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->pre_timestamp_ops) ||
       !pvr_volcanic_timestamp_ops_spec_safe(&sub_cmd->post_timestamp_ops))
      mask |= PVR_DIAG_SPEC_REJ_TIMESTAMP_OPS;
   if (sub_cmd->vis_test_base.addr != 0ULL)
      mask |= PVR_DIAG_SPEC_REJ_VIS_TEST;

   if (!sub_cmd->rt_dataset || !sub_cmd->rt_dataset->ws_rt_dataset ||
       !sub_cmd->dce_handle_map || !sub_cmd->dce_resident_desc_map)
      mask |= PVR_DIAG_SPEC_REJ_NO_RT_OR_DCE_MAPS;

   const struct pvr_volcanic_sub_cmd *gs_sub = sub_cmd->gs_pre_compute_sub_cmd;
   if (!gs_sub || !gs_sub->cdm_terminated ||
       pvr_csb_is_empty(&gs_sub->control_stream)) {
      mask |= PVR_DIAG_SPEC_REJ_GS_SUB_MISSING;
   } else if (gs_sub->has_xfb_writes || gs_sub->has_mem_write ||
              gs_sub->has_storage_image_write || gs_sub->writes_external_bo ||
              gs_sub->writes_imported_bo) {
      mask |= PVR_DIAG_SPEC_REJ_GS_SUB_SIDE_FX;
   }

   const bool loaded_readonly_or_clear =
      pvr_volcanic_sub_cmd_spec_loaded_readonly_or_clear(sub_cmd);
   const bool single_spec_draw =
      sub_cmd->draw_count == 1U &&
      sub_cmd->indirect_draws.size == sizeof(struct pvr_volcanic_indirect_draw);
   const bool abort_guarded_pass =
      single_spec_draw || sub_cmd->spec_tess_pass_abort_guarded;
   const bool idempotent_load =
      pvr_volcanic_sub_cmd_spec_load_idempotent(sub_cmd);
   if (!loaded_readonly_or_clear && !abort_guarded_pass && !idempotent_load) {
      if (sub_cmd->any_draw_writes_stencil)
         mask |= PVR_DIAG_SPEC_REJ_STENCIL_WRITE;
      if (sub_cmd->color_load_mask != 0U)
         mask |= PVR_DIAG_SPEC_REJ_COLOR_LOAD;
      if (sub_cmd->depth_load && sub_cmd->any_draw_writes_depth)
         mask |= PVR_DIAG_SPEC_REJ_DEPTH_LOAD_WRITE;
      if (sub_cmd->spec_load_replay_mode == PVR_VOLCANIC_SPEC_LOAD_BLOCKED) {
         mask |= PVR_DIAG_SPEC_REJ_LOAD_BLOCKED;
         mask |= (sub_cmd->spec_rej_rec_mask &
                  PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK_ALL);
      } else {
         mask |= PVR_DIAG_SPEC_REJ_LOAD_MODE_UNSAFE;
      }
   }

   if (!sub_cmd->spec_tess_hw_ind ||
       (draw_mask & PVR_DIAG_SPEC_REJ_DRAW_NOT_SPEC)) {
      mask |= (sub_cmd->spec_rej_rec_mask &
               ~PVR_DIAG_SPEC_REJ_LOAD_BLK_MASK_ALL);
   }

   return mask;
}
#endif /* PVR_VOLCANIC_DIAG_TELEMETRY */

uint32_t
pvr_volcanic_sub_cmd_collect_tess_draw_cmds(
   const struct pvr_volcanic_sub_cmd *sub_cmd,
   struct pvr_volcanic_tess_draw_cmd **out,
   uint32_t max_out)
{
   uint32_t count = 0U;
   if (!sub_cmd)
      return 0U;
   util_dynarray_foreach (&sub_cmd->indirect_draws,
                          const struct pvr_volcanic_indirect_draw,
                          draw) {
      if (draw->op == PVR_VOLCANIC_DRAW_TESS && draw->spec_hw_ind &&
          draw->tess_draw_cmd_map) {
         if (out && count < max_out)
            out[count] = draw->tess_draw_cmd_map;
         count++;
      }
   }
   return count;
}

VkResult pvr_volcanic_expand_indirect_draws(
   struct pvr_volcanic_cmd_buffer *work,
   const struct pvr_volcanic_cmd_buffer *recorded,
   const struct pvr_volcanic_sub_cmd *source)
{
   work->device = recorded->device;
   work->vk.pool = recorded->vk.pool;
   list_inithead(&work->bo_list);
   list_inithead(&work->suballoc_bo_list);
   list_inithead(&work->free_csb_bos);
   list_inithead(&work->sub_cmds);
   list_inithead(&work->free_sub_cmds);
   struct pvr_volcanic_sub_cmd *sub =
      pvr_volcanic_cmd_buffer_start_sub_cmd(work, PVR_SUB_CMD_TYPE_GRAPHICS);
   if (!sub)
      return work->status;
   /* The recorded pass owns its direct draw resources and background state.
    * The submission owns the interleaved control stream and indirect draws.
    */
   const struct list_head link = sub->link;
   const struct pvr_csb stream = sub->control_stream;
   *sub = *source;
   sub->spec_tess_pass_abort_guarded = false;
   sub->check_geom_hazard = false;
   sub->next_view = NULL;
   sub->link = link;
   sub->control_stream = stream;
   sub->dce_handle_map = NULL;
   sub->dce_resident_desc_map = NULL;
   sub->dce_handle_addr = PVR_DEV_ADDR_INVALID;
   sub->dce_resident_desc_addr = PVR_DEV_ADDR_INVALID;
   sub->dce_abort_handle_addr = PVR_DEV_ADDR_INVALID;
   sub->indirect_draws = UTIL_DYNARRAY_INIT;
   /* Query operations belong to the recorded pass, not the replay copy. */
   sub->query_ops = UTIL_DYNARRAY_INIT;
   sub->pre_timestamp_ops = UTIL_DYNARRAY_INIT;
   sub->post_timestamp_ops = UTIL_DYNARRAY_INIT;
   sub->imp_sync_fallback = false;
   sub->written_imported_bos = UTIL_DYNARRAY_INIT;
   pvr_volcanic_copy_written_imported_bos(sub, source);
   sub->gs_pre_compute_sub_cmd = NULL;
   if (sub->rt_dataset)
      p_atomic_inc(&sub->rt_dataset->ref_count);

   /* Dynamic rendering has no framebuffer. The draw path consults this
    * pass for depth/stencil attachment presence when building PPP state.
    */
   work->render_sub_cmd = sub;
   invalidate_draw_packets(sub);
   struct pvr_volcanic_gs_batch gs_batch = {
      .sub = sub,
      .entries = UTIL_DYNARRAY_INIT,
   };
   uint32_t cursor = 0;
   const struct util_dynarray *packets = &source->control_stream.deferred_cs_mem;
   VkResult result = VK_SUCCESS;
   util_dynarray_foreach(&source->indirect_draws, struct pvr_volcanic_indirect_draw, draw) {
      if (cursor != draw->stream_offset) {
         result = pvr_volcanic_gs_batch_flush(work, &gs_batch);
         if (result != VK_SUCCESS)
            goto out;
         invalidate_draw_packets(sub);
      }
      result = pvr_volcanic_copy_draw_packets(&sub->control_stream, packets,
                                              cursor, draw->stream_offset);
      if (result != VK_SUCCESS)
         goto out;
      if (sub->vis_test_base.addr)
         sub->last_ppp_valid = false;
      result = pvr_volcanic_expand_draw(work, draw, &gs_batch);
      if (result != VK_SUCCESS)
         goto out;
      cursor = draw->spec_hw_ind ? draw->spec_end_offset : draw->stream_offset;
   }
   result = pvr_volcanic_gs_batch_flush(work, &gs_batch);
   if (result != VK_SUCCESS)
      goto out;
   const uint32_t end_off =
      source->indirect_cs_end ? source->indirect_cs_end : packets->size;
   result = pvr_volcanic_copy_draw_packets(&sub->control_stream, packets,
                                           cursor, end_off);
   if (result == VK_SUCCESS)
      result = pvr_volcanic_cmd_buffer_end_sub_cmd(work);
out:
   pvr_volcanic_gs_batch_discard(&gs_batch);
   return result != VK_SUCCESS ? result : work->status;
}

static uint32_t
pvr_volcanic_build_clear_vs_usc(uint32_t out[static 16], uint32_t vertex_dw)
{
   uint32_t n = 0U;
   uint32_t w[4];
   unsigned len;

   for (uint16_t slot = 0U; slot < vertex_dw - 1U; slot++) {
      len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
         .op = PCO_VOLCANIC_EMI_UVSW_WRITE,
         .cc = PCO_VOLCANIC_CC_EXEC_MASK,
         .sf = PCO_VOLCANIC_SF_1,
         .fence_set = 0U,
         .fence_wait = 0U,
         .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, slot),
         .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, slot),
         .dst = pco_vreg_none(),
      }, w);
      assert(len > 0U && n + len <= 16U);
      memcpy(&out[n], w, len * sizeof(uint32_t));
      n += len;
   }

   len = pco_volcanic_encode_emi(&(struct pco_volcanic_emi){
      .op = PCO_VOLCANIC_EMI_UVSW_WRITE_EMIT_ENDTASK,
      .cc = PCO_VOLCANIC_CC_EXEC_MASK,
      .sf = PCO_VOLCANIC_SF_1,
      .fence_set = 1U,
      .fence_wait = 1U,
      .src0 = pco_vreg(PCO_VOLCANIC_BANK_IMM, vertex_dw - 1U),
      .src1 = pco_vreg(PCO_VOLCANIC_BANK_VI, vertex_dw - 1U),
      .dst = pco_vreg_none(),
   }, w);
   assert(len > 0U && n + len <= 16U);
   memcpy(&out[n], w, len * sizeof(uint32_t));
   n += len;

   assert(n + 1U <= 16U);
   out[n++] = 0x8000031cU; /* CTRL.END fw=0 */
   return n;
}

static void clear_view(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                       struct pvr_volcanic_sub_cmd *sub_cmd,
                       uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount,
                       const VkClearRect *pRects,
                       bool activate_layers)
{
   struct pvr_device *device = cmd_buffer->device;
   const uint32_t fb_w = sub_cmd->fb_width;
   const uint32_t fb_h = sub_cmd->fb_height;
   if (fb_w == 0U || fb_h == 0U)
      return;

   const struct pvr_volcanic_clear_targets targets =
      pvr_volcanic_select_clear_targets(sub_cmd->color_formats,
                                        attachmentCount, pAttachments);
   bool clear_depth = false;
   bool clear_stencil = false;
   float clear_depth_val = 1.0f;
   uint32_t clear_stencil_val = 0U;
   for (uint32_t a = 0U; a < attachmentCount; a++) {
      if ((pAttachments[a].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0U &&
          sub_cmd->has_depth_buffer) {
         clear_depth = true;
         clear_depth_val =
            CLAMP(pAttachments[a].clearValue.depthStencil.depth, 0.0f, 1.0f);
      }
      if ((pAttachments[a].aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) != 0U &&
          sub_cmd->has_stencil_buffer) {
         clear_stencil = true;
         clear_stencil_val = pAttachments[a].clearValue.depthStencil.stencil;
      }
   }
   if (!activate_layers && !targets.color_mask && !clear_depth && !clear_stencil)
      return;

   uint32_t fs_usc[PVR_VOLCANIC_BGND_USC_MAX_DW];
   uint32_t fs_usc_dw;
   uint32_t fs_temps;
   uint32_t sh_dw = 0, sh_data_offset = 0, sh_code_offset = 0, sh_data_dw = 0;
   if (targets.color_mask) {
      /* Allocate the full pass layout, not a compacted set of cleared RTs. */
      struct pvr_volcanic_mrt_layout mrt;
      pvr_volcanic_alloc_mrt_layout(&device->pdevice->dev_info,
                                    sub_cmd->color_formats,
                                    ARRAY_SIZE(sub_cmd->color_formats), &mrt);
      struct pvr_volcanic_bgnd_mrt_rt rts[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS] = { 0 };
      unsigned count = 0, tb_count = 0;
      u_foreach_bit(i, targets.color_mask) {
         const struct pvr_volcanic_mrt_rt *loc = &mrt.rts[i];
         init_clear_rt(&rts[count++], loc, sub_cmd->color_formats[i],
                       *targets.colors[i]);
         if (loc->in_tile_buffer)
            tb_count = MAX2(tb_count, loc->pout_or_tb + 1U);
      }
      const uint32_t preserve =
         pvr_volcanic_clear_preserve_pouts(&mrt, targets.color_mask);
      if (sub_cmd->hw_color_clear_active && preserve != 0U)
         sub_cmd->needs_bgnd_color_clear = true;
      fs_usc_dw = pvr_volcanic_build_bgnd_mrt_usc(rts, count, 0, 0, preserve,
                                                   tb_count ? sub_cmd->samples : 0, 0,
                                                   fs_usc, ARRAY_SIZE(fs_usc));
      if (!fs_usc_dw) {
         cmd_buffer->status = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      fs_temps = tb_count ? 20U : 2U;
      if (tb_count) {
         /* PBE setup already allocated the pass's spill buffers. */
         uint32_t sh[ALIGN_POT(2 * PVR_MAX_TILE_BUFFER_COUNT, 4)] = { 0 };
         sh_dw = ALIGN_POT(2 * tb_count, 4);
         pack_tile_buffer_addrs(device, tb_count, sh);
         pvr_dev_addr_t addr;
         if (!pvr_volcanic_cmd_upload(cmd_buffer, PVR_DW_TO_BYTES(sh_dw),
                                      16, sh, &addr))
            return;
         struct pvr_volcanic_compute_pds_prog dma;
         pvr_volcanic_emit_sh_dma_pds(addr, sh_dw, &dma);
         sh_data_dw = dma.data_size_dw;
         if (!pvr_volcanic_cmd_upload_pds(cmd_buffer, dma.data, sh_data_dw,
                                          dma.code, dma.code_size_dw,
                                          &sh_data_offset, &sh_code_offset))
            return;
         update_fs_shared_size(sub_cmd, sh_dw);
      }
   } else {
      fs_usc[0] = 0x8000031cU; /* CTRL.END fw=0 */
      fs_usc[1] = 0U;
      fs_usc[2] = 0U;
      fs_usc[3] = 0U;
      fs_usc_dw = 4U;
      fs_temps = 0U;
   }
   pvr_dev_addr_t fs_usc_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload_usc(cmd_buffer,
                                    fs_usc,
                                    fs_usc_dw * sizeof(uint32_t),
                                    &fs_usc_addr))
      return;

   const pvr_dev_addr_t fs_exec_off = PVR_DEV_ADDR(
      fs_usc_addr.addr - device->heaps.usc_heap->base_addr.addr);
   struct pvr_volcanic_compute_pds_prog fs_pds = { 0 };
   pvr_volcanic_emit_fragment_pds(&device->pdevice->dev_info,
                                  fs_exec_off,
                                  fs_temps,
                                  false,
                                  &fs_pds);
   assert(fs_pds.data_size_dw == 3U && fs_pds.code_size_dw == 1U);

   uint32_t fs_blob[9] = { 0 };
   fs_blob[0] = fs_pds.data[0];
   fs_blob[1] = fs_pds.data[1];
   fs_blob[2] = fs_pds.data[2];
   fs_blob[8] = fs_pds.code[0];
   uint32_t fs_data_offset = 0U;
   if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                    fs_blob,
                                    ARRAY_SIZE(fs_blob),
                                    NULL,
                                    0U,
                                    &fs_data_offset,
                                    NULL))
      return;

   uint64_t ps_entry[2] = { 0 };
   pvr_volcanic_pack_pixel_shader_table_entry_ex(
      PVR_DEV_ADDR(fs_data_offset),
      PVR_DEV_ADDR(sh_code_offset),
      PVR_DEV_ADDR(0U),
      sh_data_dw,
      0U,
      PVR_DW_TO_BYTES(sh_dw),
      0U,
      !targets.opaque,
      ps_entry);
   pvr_dev_addr_t ps_entry_va = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_upload_pixel_shader_entry(cmd_buffer,
                                               ps_entry,
                                               &ps_entry_va))
      return;
   const uint32_t shader_table_index =
      (ps_entry_va.addr - device->heaps.pds_indirect_heap->base_addr.addr) / 16;


   /* 2. Upload fullscreen clip-space triangle VBO + pass-through VS USC + VBO PDS. */
   const float clear_z = clear_depth ? clear_depth_val : 0.0f;
   const float fs_tri[12] = {
      -1.0f, -1.0f, clear_z, 1.0f,
       3.0f, -1.0f, clear_z, 1.0f,
      -1.0f,  3.0f, clear_z, 1.0f,
   };
   pvr_dev_addr_t vbo_addr = PVR_DEV_ADDR_INVALID;
   /* Share one triangle per framebuffer layer across all rectangles. The
    * PBE and ZLS already account for the view base, including 3D slices.
    */
   const bool layered = sub_cmd->layers > 1;
   const uint32_t vertex_dw = layered ? 5U : 4U;
   const uint32_t vertex_count = 3U * sub_cmd->layers;
   uint32_t *vertices = pvr_volcanic_cmd_upload(cmd_buffer,
                                                PVR_DW_TO_BYTES(vertex_count * vertex_dw),
                                                16U, NULL, &vbo_addr);
   if (!vertices)
      return;
   for (uint32_t v = 0; v < vertex_count; v++) {
      memcpy(vertices, &fs_tri[(v % 3U) * 4U], 4U * sizeof(float));
      if (layered)
         vertices[4] = v / 3U;
      vertices += vertex_dw;
   }

   uint32_t vs_usc[16] = { 0 };
   const uint32_t vs_usc_dw = pvr_volcanic_build_clear_vs_usc(vs_usc, vertex_dw);
   pvr_dev_addr_t vs_usc_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload_usc(cmd_buffer,
                                    vs_usc,
                                    vs_usc_dw * sizeof(uint32_t),
                                    &vs_usc_addr))
      return;

   const struct pvr_volcanic_vertex_vbo_info vbo_info = {
      .buffer_addr = vbo_addr,
      .stride = PVR_DW_TO_BYTES(vertex_dw),
      .copy_dwords = vertex_dw,
      .usc_exec_offset = PVR_DEV_ADDR(
         vs_usc_addr.addr - device->heaps.usc_heap->base_addr.addr),
      .usc_temps = 0U,
   };
   struct pvr_volcanic_compute_pds_prog vs_pds = { 0 };
   pvr_volcanic_emit_vertex_pds_vbo(&device->pdevice->dev_info,
                                    &vbo_info,
                                    &vs_pds);
   uint32_t vs_data_offset = 0U;
   uint32_t vs_code_offset = 0U;
   if (!pvr_volcanic_cmd_upload_pds(cmd_buffer,
                                    vs_pds.data,
                                    vs_pds.data_size_dw,
                                    vs_pds.code,
                                    vs_pds.code_size_dw,
                                    &vs_data_offset,
                                    &vs_code_offset))
      return;

   /* 3. Pack PPP state + DCE draw. */
   if (clear_depth)
      sub_cmd->any_draw_writes_depth = true;
   if (clear_stencil)
      sub_cmd->any_draw_writes_stencil = true;
   if (targets.color_mask || clear_depth || clear_stencil) {
      sub_cmd->spec_load_replay_mode = PVR_VOLCANIC_SPEC_LOAD_BLOCKED;
      PVR_DIAG_SPEC_REJ_REC_OR(sub_cmd, PVR_DIAG_SPEC_REJ_LOAD_BLK_MIX_CLR);
   }

   bool has_clear_bbox = false;
   uint16_t clear_min_x = 0U, clear_min_y = 0U, clear_max_x = 0U, clear_max_y = 0U;
   for (uint32_t r = 0U; r < rectCount; r++) {
      if (pRects[r].baseArrayLayer != 0U || pRects[r].layerCount != 1U)
         sub_cmd->load_tile_clip_uncertain = true;
      uint16_t rx0 = 0U, ry0 = 0U, rx1 = 0U, ry1 = 0U;
      if (pvr_volcanic_clamp_rect_to_bounds(pRects[r].rect, NULL, fb_w, fb_h,
                                            &rx0, &ry0, &rx1, &ry1)) {
         pvr_volcanic_extend_bbox_fields(&has_clear_bbox, &clear_min_x,
                                         &clear_min_y, &clear_max_x, &clear_max_y,
                                         rx0, ry0, rx1, ry1);
      }
   }
   if (has_clear_bbox)
      pvr_volcanic_sub_cmd_extend_bbox(sub_cmd, clear_min_x, clear_min_y,
                                       clear_max_x, clear_max_y);

   uint32_t rc_left = 0U, rc_right = 0U, rc_top = 0U, rc_bottom = 0U;
   pvr_volcanic_compute_region_clip_tiles(device, sub_cmd,
                                          has_clear_bbox,
                                          clear_min_x, clear_min_y,
                                          clear_max_x, clear_max_y,
                                          fb_w, fb_h,
                                          &rc_left, &rc_right,
                                          &rc_top, &rc_bottom);

   const struct pvr_volcanic_ppp_state_info ppp_info = {
      .dce_scissor_active = true,
      .upass = 0U,
      .two_sided = false,
      .db_enable = false,
      .sc_enable = true,
      .stencil_test_enable = clear_stencil,
      .objtype = VOLCANIC_TA_OBJTYPE_TRIANGLE,
      .passtype = targets.opaque ? VOLCANIC_TA_PASSTYPE_OPAQUE
                                 : VOLCANIC_TA_PASSTYPE_TRANSLUCENT,
      .tag_write_disable = !targets.color_mask,
      .depth_write_disable = !clear_depth,
      .depth_cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
      .point_line_width = 15U,
      .stencil_ref = clear_stencil ? (clear_stencil_val & 0xffU) : 0U,
      .stencil_front = {
         .cmp_mode = VOLCANIC_TA_CMPMODE_ALWAYS,
         .sfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dpfail_op = VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .dppass_op = clear_stencil ? VOLCANIC_TA_ISPB_STENCILOP_REPLACE
                                    : VOLCANIC_TA_ISPB_STENCILOP_KEEP,
         .compare_mask = 0xffU,
         .write_mask = clear_stencil ? 0xffU : 0U,
      },
      .pds_data_addr = PVR_DEV_ADDR(sh_data_offset),
      .shader_table_index = shader_table_index,
      .coeff_prog_present = false,
      .fsr_width_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .fsr_height_log2 = VOLCANIC_TA_FSR_SIZE_1PX,
      .region_clip_left = rc_left,
      .region_clip_right = rc_right,
      .region_clip_top = rc_top,
      .region_clip_bottom = rc_bottom,
      .viewport_count = 1U,
      .viewports = (const float[][6]){
         {
            (float)fb_w * 0.5f,
            (float)fb_w * 0.5f,
            (float)fb_h * 0.5f,
            (float)fb_h * 0.5f,
            0.0f,
            1.0f,
         },
      },
      .wclamp = 0x29e12e13U,
      .vtxsize = vertex_dw,
      .render_tgt_pres = layered,
      .psprite_size_pres = false,
      .rhw_pres = true,
      .winding_ccw = true,
      .pres_prim_id_mode = false,
      .clip_mode = VOLCANIC_TA_CLIP_MODE_FRONT_REAR,
      .flatshade_vtx = VOLCANIC_TA_FLATSHADE_VTX_VERTEX_0,
      .cullmode = VOLCANIC_TA_CULLMODE_NO_CULLING,
   };
   uint32_t ppp_words[PVR_VOLCANIC_MAX_PPP_DWORDS] = { 0 };
   const uint32_t ppp_count =
      pvr_volcanic_pack_ppp_state(&ppp_info, ppp_words, ARRAY_SIZE(ppp_words));
   pvr_dev_addr_t ppp_addr = PVR_DEV_ADDR_INVALID;
   if (!pvr_volcanic_cmd_upload(cmd_buffer,
                                PVR_DW_TO_BYTES(ppp_count),
                                16U,
                                ppp_words,
                                &ppp_addr))
      return;

   const uint64_t arg_desc = pvr_volcanic_dce_non_indexed_arg_desc();
   pvr_dev_addr_t arg_desc_addr = PVR_DEV_ADDR_INVALID;
   const void *arg_desc_map = pvr_volcanic_cmd_upload(
      cmd_buffer, sizeof(arg_desc), 16U, &arg_desc, &arg_desc_addr);
   if (!arg_desc_map)
      return;

   uint64_t vs_qws[3] = { 0 };
   const struct pvr_volcanic_dce_shader_info vs_info = {
      .stage = VOLCANIC_DCE_SHADER_STAGE_VERTEX,
      .present = true,
      .max_instances = 64U,
      .flatshade_ctrl = VOLCANIC_DCE_FLATSHADE_CTRL_DEFAULT,
      .vertex_output_stride = 1U,
      .output_size = vertex_dw,
      .input_size = vertex_dw,
      .usc_unified_size = DIV_ROUND_UP(vertex_dw, 2U),
      .pds_data_size = 3U,
      .pds_temp_size = 1U,
      .pds_code_addr = PVR_DEV_ADDR(vs_code_offset),
      .pds_data_addr = PVR_DEV_ADDR(vs_data_offset),
   };
   pvr_volcanic_pack_dce_shader_state(&vs_info, vs_qws);

   uint64_t draw_qws[5] = { 0 };
   uint32_t draw_qw_count = 0;
   struct pvr_volcanic_dce_draw_info dinfo = {
      .primitive_topology =
         pvr_volcanic_dce_topology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
      .degen_cull_enable = true,
      .arg_desc_count = 1U,
      .arg_desc_addr = arg_desc_addr,
      .split_count = 0xfcU,
   };

   /* Reuse draw arguments for consecutive rects covering the same layers. */
   const VkClearRect *last = NULL;
   for (uint32_t r = 0U; r < rectCount; r++) {
      uint16_t sc_min_x = 0U, sc_min_y = 0U, sc_max_x = 0U, sc_max_y = 0U;
      if (!pvr_volcanic_clamp_rect_to_bounds(pRects[r].rect, NULL, fb_w, fb_h,
                                             &sc_min_x, &sc_min_y,
                                             &sc_max_x, &sc_max_y))
         continue;

      if (!last || pRects[r].baseArrayLayer != last->baseArrayLayer ||
          pRects[r].layerCount != last->layerCount) {
         const struct pvr_volcanic_dce_non_indexed_draw_data draw =
            pvr_volcanic_clear_draw(&pRects[r]);
         if (!pvr_volcanic_cmd_upload(cmd_buffer, sizeof(draw), 16, &draw,
                                      &dinfo.draw_data_addr))
            return;
         draw_qw_count = pvr_volcanic_pack_dce_draw(&dinfo, draw_qws);
         last = &pRects[r];
      }

      const uint32_t total_qws = 6U + 1U + 3U + draw_qw_count;
      pvr_csb_set_relocation_mark(&sub_cmd->control_stream);
      uint64_t *dst =
         pvr_arch_csb_alloc_dwords(&sub_cmd->control_stream, total_qws * 2U);
      if (!dst) {
         cmd_buffer->status = pvr_csb_get_status(&sub_cmd->control_stream);
         pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);
         return;
      }

      uint32_t q = 0U;
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
         1U, VOLCANIC_DCE_SCISSOR_TABLE_USER);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         sc_min_x, sc_max_x, sc_min_y, sc_max_y);
      dst[q++] = pvr_volcanic_pack_dce_scissor_hdr(
         1U, VOLCANIC_DCE_SCISSOR_TABLE_VIEWPORT_CLIP);
      dst[q++] = pvr_volcanic_pack_dce_scissor_rect(
         sc_min_x, sc_max_x, sc_min_y, sc_max_y);
      /* Attachment clears cover all samples, independent of draw state. */
      dst[q++] = pvr_volcanic_pack_dce_sample_mask(BITFIELD_MASK(sub_cmd->samples));
      dst[q++] = pvr_volcanic_pack_dce_scissor_dbias_emit(1U, true, true);
      dst[q++] = pvr_volcanic_pack_dce_ppp_state_update(ppp_addr, ppp_count);
      memcpy(&dst[q], vs_qws, sizeof(vs_qws));
      q += 3U;
      memcpy(&dst[q], draw_qws, draw_qw_count * sizeof(uint64_t));
      q += draw_qw_count;
      assert(q == total_qws);
      pvr_csb_clear_relocation_mark(&sub_cmd->control_stream);

      sub_cmd->scissor_emit_count++;
      invalidate_draw_packets(sub_cmd);
      sub_cmd->ppp_state_count++;
      sub_cmd->draw_count++;
   }
}

static void clear_partial_attachments(struct pvr_volcanic_cmd_buffer *cmd,
                                      struct pvr_volcanic_sub_cmd *sub,
                                      uint32_t color_mask,
                                      VkImageAspectFlags ds_aspects)
{
   VkClearAttachment attachments[PVR_VOLCANIC_MAX_COLOR_ATTACHMENTS + 1U];
   unsigned count = 0;
   u_foreach_bit(i, color_mask) {
      attachments[count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = sub->clear_values[i],
      };
   }
   if (ds_aspects) {
      attachments[count++] = (VkClearAttachment){
         .aspectMask = ds_aspects,
         .clearValue.depthStencil = sub->ds_clear_value,
      };
   }
   const VkClearRect rect = { .rect = sub->render_area, .layerCount = 1 };
   clear_view(cmd, sub, count, attachments, 1, &rect, false);
}

/* Processing empty tiles does not activate untouched array layers. Bin a
 * triangle per layer with tag, depth and stencil writes disabled so that the
 * background program supplies the load-op clear, including all MRTs. Do this
 * once at pass begin, not when resuming a split render or rebuilding the PBE.
 */
static void activate_clear_layers(struct pvr_volcanic_cmd_buffer *cmd,
                                  struct pvr_volcanic_sub_cmd *sub)
{
   if (cmd->status != VK_SUCCESS || sub->layers <= 1U || !sub->color_clear_mask)
      return;

   const VkClearRect rect = {
      .rect = sub->render_area,
      .layerCount = sub->layers,
   };
   clear_view(cmd, sub, 0, NULL, 1, &rect, true);
}

void PVR_PER_ARCH(CmdClearAttachments)(VkCommandBuffer commandBuffer,
                                       uint32_t attachmentCount,
                                       const VkClearAttachment *pAttachments,
                                       uint32_t rectCount,
                                       const VkClearRect *pRects)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   if (!attachmentCount || !pAttachments || !rectCount || !pRects)
      return;
   for (struct pvr_volcanic_sub_cmd *sub = ensure_graphics_sub_cmd(cmd); sub;
        sub = sub->next_view)
      clear_view(cmd, sub, attachmentCount, pAttachments, rectCount, pRects, false);
}

static struct pvr_volcanic_query_op *
pvr_volcanic_append_query_op(struct pvr_volcanic_cmd_buffer *cmd_buffer,
                             struct util_dynarray *arr)
{
   struct pvr_volcanic_query_op *op =
      util_dynarray_grow(arr, struct pvr_volcanic_query_op, 1);
   if (!op) {
      cmd_buffer->status =
         vk_error(cmd_buffer->device, VK_ERROR_OUT_OF_HOST_MEMORY);
      return NULL;
   }
   memset(op, 0, sizeof(*op));
   return op;
}

void PVR_PER_ARCH(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                            VkQueryPool queryPool,
                                            uint32_t query,
                                            VkQueryControlFlags flags,
                                            uint32_t index)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);

   pvr_volcanic_flush_deferred_render(cmd);
   if (cmd->status != VK_SUCCESS)
      return;
   if (!pool || query >= pool->query_count) {
      cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (pool->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      if (index >= PVR_VOLCANIC_XFB_MAX_STREAMS ||
          (cmd->xfb_query.active_mask & BITFIELD_BIT(index))) {
         cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      cmd->xfb_query.streams[index] = (struct pvr_volcanic_xfb_query_slot){
         .pool = pool,
         .query = query,
      };
      cmd->xfb_query.active_mask |= BITFIELD_BIT(index);
      cmd->reset_dirty_flags |= PVR_VOLCANIC_RESET_XFB_QUERY;
      if (cmd->in_render_pass) {
         struct pvr_volcanic_indirect_draw *draw =
            record_draw_op(cmd, PVR_VOLCANIC_XFB_QUERY_BEGIN);
         if (!draw)
            return;
         draw->query_pool = pool;
         draw->query_index = query;
         draw->query_stream = index;
      } else {
         struct pvr_volcanic_sub_cmd *sub =
            pvr_volcanic_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_QUERY);
         if (!sub)
            return;
         struct pvr_volcanic_query_op *op =
            pvr_volcanic_append_query_op(cmd, &sub->query_ops);
         if (!op)
            return;
         op->kind = PVR_VOLCANIC_QUERY_OP_BEGIN_XFB;
         op->query_pool = queryPool;
         op->first_query = query;
         op->query_count = 1U;
         op->query_stream = index;
      }
      return;
   }

   if (pool->query_type != VK_QUERY_TYPE_OCCLUSION || index ||
       cmd->draw.occlusion_pool) {
      cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* The ISP counts passing samples for both precise and boolean queries. */
   cmd->draw.occlusion_pool = pool;
   cmd->draw.occlusion_query = query;
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   if (sub && sub->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      const pvr_dev_addr_t base = pvr_volcanic_vis_base(&cmd->draw);
      if (sub->vis_test_base.addr && sub->vis_test_base.addr != base.addr) {
         pvr_volcanic_split_render(cmd);
      } else {
         for (; sub; sub = sub->next_view)
            sub->vis_test_base = base;
      }
   }
}

void PVR_PER_ARCH(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                          VkQueryPool queryPool,
                                          uint32_t query,
                                          uint32_t index)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);

   pvr_volcanic_flush_deferred_render(cmd);
   if (cmd->status != VK_SUCCESS)
      return;
   if (!pool) {
      cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   if (pool->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      if (index >= PVR_VOLCANIC_XFB_MAX_STREAMS ||
          !(cmd->xfb_query.active_mask & BITFIELD_BIT(index)) ||
          cmd->xfb_query.streams[index].pool != pool ||
          cmd->xfb_query.streams[index].query != query) {
         cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      cmd->xfb_query.active_mask &= ~BITFIELD_BIT(index);
      cmd->xfb_query.streams[index].pool = NULL;
      if (cmd->in_render_pass) {
         struct pvr_volcanic_indirect_draw *draw =
            record_draw_op(cmd, PVR_VOLCANIC_XFB_QUERY_END);
         if (!draw)
            return;
         draw->query_pool = pool;
         draw->query_index = query;
         draw->query_stream = index;
      } else {
         struct pvr_volcanic_sub_cmd *sub =
            pvr_volcanic_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_QUERY);
         if (!sub)
            return;
         struct pvr_volcanic_query_op *op =
            pvr_volcanic_append_query_op(cmd, &sub->query_ops);
         if (!op)
            return;
         op->kind = PVR_VOLCANIC_QUERY_OP_END_XFB;
         op->query_pool = queryPool;
         op->first_query = query;
         op->query_count = 1U;
         op->query_stream = index;
      }
      return;
   }

   if (cmd->draw.occlusion_pool != pool ||
       cmd->draw.occlusion_query != query || index) {
      cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }
   cmd->draw.occlusion_pool = NULL;

   /* End, not the last draw, makes even an empty query available. */
   struct pvr_volcanic_sub_cmd *sub = cmd->current_sub_cmd;
   if (!sub || sub->type != PVR_SUB_CMD_TYPE_GRAPHICS)
      sub = pvr_volcanic_cmd_buffer_start_sub_cmd(cmd, PVR_SUB_CMD_TYPE_QUERY);
   if (!sub)
      return;

   while (sub->next_view)
      sub = sub->next_view;
   struct pvr_volcanic_query_op *op =
      pvr_volcanic_append_query_op(cmd, &sub->query_ops);
   if (!op)
      return;

   /* A multiview query reserves one slot per view. Vulkan allows the ISP
    * aggregate in the first slot and zero in the remaining reset slots.
    */
   uint32_t view_mask = 0;
   if (cmd->in_dynamic_rendering)
      view_mask = cmd->dyn_view_mask;
   else if (cmd->render_pass)
      view_mask = cmd->render_pass->subpasses[cmd->subpass_idx].view_mask;
   op->kind = PVR_VOLCANIC_QUERY_OP_END_OCCLUSION;
   op->query_pool = queryPool;
   op->first_query = query;
   op->query_count = MAX2(1U, util_bitcount(view_mask));
   if (op->query_count > pool->query_count - query)
      cmd->status = vk_error(cmd->device, VK_ERROR_FEATURE_NOT_PRESENT);
}

void PVR_PER_ARCH(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                     VkQueryPool queryPool,
                                     uint32_t firstQuery,
                                     uint32_t queryCount)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pool || queryCount == 0U || firstQuery >= pool->query_count ||
       queryCount > pool->query_count - firstQuery)
      return;

   /* Reset counters and availability together in submission order. */
   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (!sub_cmd)
      return;

   struct pvr_volcanic_query_op *op =
      pvr_volcanic_append_query_op(cmd_buffer, &sub_cmd->query_ops);
   if (!op)
      return;

   op->kind = PVR_VOLCANIC_QUERY_OP_RESET_POOL;
   op->query_pool = queryPool;
   op->first_query = firstQuery;
   op->query_count = queryCount;
}

void PVR_PER_ARCH(CmdCopyQueryPoolResults)(VkCommandBuffer commandBuffer,
                                           VkQueryPool queryPool,
                                           uint32_t firstQuery,
                                           uint32_t queryCount,
                                           VkBuffer dstBuffer,
                                           VkDeviceSize dstOffset,
                                           VkDeviceSize stride,
                                           VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pool || !dstBuffer || queryCount == 0U ||
       firstQuery >= pool->query_count ||
       queryCount > pool->query_count - firstQuery)
      return;

   struct pvr_device *device = cmd_buffer->device;
   VK_FROM_HANDLE(pvr_buffer, dst_buf, dstBuffer);
   const uint64_t copy_bytes = (uint64_t)queryCount * sizeof(uint64_t);
   if (!cmd_buffer->in_render_pass &&
       pvr_volcanic_gpu_transfer_enabled(device) &&
       device->ws->ops->fbsc_invalidate != NULL &&
       pool->query_type == VK_QUERY_TYPE_TIMESTAMP &&
       pool->result_buffer &&
       dst_buf && dst_buf->vma && dst_buf->vma->bo &&
       (flags & VK_QUERY_RESULT_64_BIT) != 0U &&
       (flags & (VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                 VK_QUERY_RESULT_PARTIAL_BIT)) == 0U &&
       stride == sizeof(uint64_t) &&
       dstOffset <= dst_buf->vk.size &&
       copy_bytes <= dst_buf->vk.size - dstOffset) {
      struct pvr_volcanic_sub_cmd *flush_sub =
         pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                               PVR_SUB_CMD_TYPE_QUERY);
      if (!flush_sub)
         return;
      struct pvr_volcanic_query_op *flush_op =
         pvr_volcanic_append_query_op(cmd_buffer, &flush_sub->query_ops);
      if (!flush_op)
         return;
      flush_op->kind = PVR_VOLCANIC_QUERY_OP_FLUSH_TIMESTAMPS;
      flush_op->query_pool = queryPool;
      flush_op->first_query = firstQuery;
      flush_op->query_count = queryCount;
      flush_op->flags = flags;

      if (pvr_volcanic_emit_gpu_linear_copy(
             cmd_buffer,
             pool->result_buffer->dev_addr.addr +
                (uint64_t)firstQuery * sizeof(uint64_t),
             dst_buf->dev_addr.addr + dstOffset,
             copy_bytes) == VK_SUCCESS) {
         flush_op->gpu_copy_pending = true;
         cmd_buffer->current_sub_cmd->has_internal_transfer_dispatch = true;
         pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst_buf->vma);
         return;
      }
   }

   if (!cmd_buffer->in_render_pass &&
       pvr_volcanic_gpu_transfer_enabled(device) &&
       device->ws->ops->fbsc_invalidate != NULL &&
       pool->query_type == VK_QUERY_TYPE_OCCLUSION &&
       pool->result_buffer &&
       pool->result_elem_stride == sizeof(uint64_t) &&
       device->pdevice->dev_runtime_info.core_count == 1U &&
       dst_buf && dst_buf->vma && dst_buf->vma->bo) {
      const bool is_64bit = (flags & VK_QUERY_RESULT_64_BIT) != 0U;
      const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0U;
      const VkDeviceSize val_bytes = is_64bit ? sizeof(uint64_t) : sizeof(uint32_t);
      const VkDeviceSize elem_bytes = val_bytes * (with_avail ? 2U : 1U);
      const uint64_t dst_va = dst_buf->dev_addr.addr + dstOffset;
      const bool stride_ok =
         queryCount == 1U ||
         (stride >= elem_bytes && stride <= UINT32_MAX &&
          (stride & (val_bytes - 1U)) == 0U);
      const VkDeviceSize copy_span =
         queryCount > 1U ? (queryCount - 1U) * stride + elem_bytes : elem_bytes;
      if (stride_ok &&
          (dst_va & (val_bytes - 1U)) == 0U &&
          dstOffset <= dst_buf->vk.size &&
          copy_span <= dst_buf->vk.size - dstOffset &&
          pvr_volcanic_emit_gpu_occlusion_copy(
             cmd_buffer,
             pool->result_buffer->dev_addr.addr +
                (uint64_t)firstQuery * pool->result_elem_stride,
             dst_va,
             queryCount,
             stride,
             is_64bit,
             with_avail) == VK_SUCCESS) {
         pvr_volcanic_mark_bo_write(cmd_buffer->current_sub_cmd, dst_buf->vma);
         /* Track the GPU copy job fence per query slot so resetting this pool
          * waits only on its own copy completion, never unrelated queue work.
          */
         struct pvr_volcanic_query_op *pend_op =
            pvr_volcanic_append_query_op(cmd_buffer,
                                         &cmd_buffer->current_sub_cmd->query_ops);
         if (pend_op) {
            pend_op->kind = PVR_VOLCANIC_QUERY_OP_END_OCCLUSION;
            pend_op->query_pool = queryPool;
            pend_op->first_query = firstQuery;
            pend_op->query_count = queryCount;
         }
         return;
      }
   }

   struct pvr_volcanic_sub_cmd *sub_cmd =
      pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer, PVR_SUB_CMD_TYPE_QUERY);
   if (!sub_cmd)
      return;

   struct pvr_volcanic_query_op *op =
      pvr_volcanic_append_query_op(cmd_buffer, &sub_cmd->query_ops);
   if (!op)
      return;

   op->kind = PVR_VOLCANIC_QUERY_OP_COPY_RESULTS;
   op->query_pool = queryPool;
   op->first_query = firstQuery;
   op->query_count = queryCount;
   op->dst_buffer = dstBuffer;
   op->dst_offset = dstOffset;
   op->stride = stride;
   op->flags = flags;
}

void PVR_PER_ARCH(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                      VkPipelineStageFlags2 stage,
                                      VkQueryPool queryPool,
                                      uint32_t query)
{
   VK_FROM_HANDLE(pvr_volcanic_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(pvr_query_pool, pool, queryPool);
   pvr_volcanic_flush_deferred_render(cmd_buffer);
   if (!pool || pool->query_type != VK_QUERY_TYPE_TIMESTAMP ||
       query >= pool->query_count)
      return;

   struct util_dynarray *target = NULL;
   if (cmd_buffer->in_render_pass && cmd_buffer->current_sub_cmd &&
       cmd_buffer->current_sub_cmd->type == PVR_SUB_CMD_TYPE_GRAPHICS) {
      struct pvr_volcanic_sub_cmd *rp_sub = cmd_buffer->current_sub_cmd;
      if (rp_sub->draw_count == 0U &&
          stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) {
         target = &rp_sub->pre_timestamp_ops;
      } else {
         while (rp_sub->next_view)
            rp_sub = rp_sub->next_view;
         target = &rp_sub->post_timestamp_ops;
      }
   } else {
      struct pvr_volcanic_sub_cmd *sub_cmd =
         pvr_volcanic_cmd_buffer_start_sub_cmd(cmd_buffer,
                                               PVR_SUB_CMD_TYPE_QUERY);
      if (!sub_cmd)
         return;
      target = &sub_cmd->query_ops;
   }

   struct pvr_volcanic_query_op *op =
      pvr_volcanic_append_query_op(cmd_buffer, target);
   if (!op)
      return;

   op->kind = PVR_VOLCANIC_QUERY_OP_WRITE_TIMESTAMP;
   op->stage = stage;
   op->query_pool = queryPool;
   op->first_query = query;
   op->query_count = 1U;
}
