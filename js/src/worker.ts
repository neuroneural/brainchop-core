/*
 * The worker entry point: one segmentation, off the calling thread.
 *
 * This is bundled STANDALONE rather than importing ./index.js at run time. A
 * host that bundles the package (Vite, Rollup) rewrites its own copy of
 * index.js and this file would then be unable to find it.
 */

import { BrainchopError } from './error.js'
import { segment, segmentTissues } from './index.js'
import { setSessionHealth, setSessionHealthObserver } from './session-state.js'
import { isWebgl2RuntimeFailure } from './webgl2-errors.js'
import { isWebGpuRuntimeFailure } from './webgpu-errors.js'
import {
  configureV4HostEnv,
  importV4ProfileCacheEntries,
  setV4ProfileWriteObserver,
} from './webgpu/gpu-compatibility.js'
import { disposeWebGpuResources } from './webgpu/pipeline.js'
import type {
  Backend, ProgressEvent, SegmentOptions, TissueOptions, TissueMaps,
} from './types.js'

/** Main-thread hints forwarded into the worker (where DOM/localStorage are absent). */
export interface WorkerHostContext {
  maxTouchPoints?: number
  search?: string
  profileCache?: Record<string, unknown>
  webgpuUnhealthy?: boolean
  webgl2Unhealthy?: boolean
}

/** Everything the main thread sends. `options` is already structured-clonable. */
export interface WorkerRequest {
  input: Uint8Array
  tissueMode?: boolean
  options: Omit<SegmentOptions, 'device' | 'glContext' | 'onLog' | 'onProgress' | 'worker'>
  hostContext?: WorkerHostContext
}

export type WorkerResponse =
  | { type: 'log'; line: string }
  | { type: 'progress'; event: ProgressEvent }
  | {
      type: 'profile-cache'
      action: 'write' | 'clear'
      storageKey: string | null
      payload?: Record<string, unknown>
    }
  | { type: 'backend-health'; webgpuUnhealthy: boolean; webgl2Unhealthy: boolean }
  | { type: 'done'; image: ArrayBuffer; mask?: ArrayBuffer; tissues?: TissueMaps; elapsedMs: number
      backend: Backend }
  | { type: 'error'; code: string; message: string; log?: string[]; resetWorker?: boolean }

const post = (message: WorkerResponse, transfer: Transferable[] = []) =>
  (self as unknown as Worker).postMessage(message, transfer)

// Stream V4 calibration / safe-mode writes and backend health updates to the
// main thread immediately so they survive worker crashes, resets, and reloads.
setV4ProfileWriteObserver(({ action, storageKey, payload }) => {
  post({ type: 'profile-cache', action, storageKey, payload })
})
setSessionHealthObserver(({ webgpuUnhealthy, webgl2Unhealthy }) => {
  post({ type: 'backend-health', webgpuUnhealthy, webgl2Unhealthy })
})

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  try {
    const ctx = event.data.hostContext
    if (ctx) {
      configureV4HostEnv({
        maxTouchPoints: ctx.maxTouchPoints,
        search: ctx.search,
      })
      if (ctx.profileCache) {
        importV4ProfileCacheEntries(ctx.profileCache)
      }
      setSessionHealth({
        webgpuUnhealthy: Boolean(ctx.webgpuUnhealthy),
        webgl2Unhealthy: Boolean(ctx.webgl2Unhealthy),
      }, false)
    }

    const options = {
      ...event.data.options,
      onLog: (line: string) => post({ type: 'log', line }),
      onProgress: (progressEvent: ProgressEvent) => post({ type: 'progress', event: progressEvent }),
    }
    const tissue = event.data.tissueMode ? await segmentTissues(event.data.input, options as TissueOptions) : null
    const result = tissue ? { ...tissue, image: tissue.tissues.gm, mask: undefined } : await segment(event.data.input, options)
    // The buffers are transferred, not copied: this side is done with them, and
    // a 16 MB conformed volume is worth not duplicating. The INPUT is never
    // transferred in the other direction -- see the note in index.ts.
    const transfer: Transferable[] = [result.image]
    if (result.mask) transfer.push(result.mask)
    if (tissue) transfer.push(tissue.tissues.wm, tissue.tissues.csf, tissue.tissues.brain)
    post({
      type: 'done', image: result.image, mask: result.mask, tissues: tissue?.tissues,
      elapsedMs: result.elapsedMs, backend: result.backend,
    }, transfer)
  } catch (error) {
    // BrainchopError does not survive structured clone, so its shape is sent
    // explicitly and rebuilt on the other side. Losing the `code` would turn
    // every refusal into a generic failure.
    const e = error as BrainchopError
    const resetWorker = isWebGpuRuntimeFailure(error) || isWebgl2RuntimeFailure(error)
    if (resetWorker) {
      try { disposeWebGpuResources() } catch { /* ignore */ }
    }
    post({
      type: 'error',
      code: (e && e.code) || 'inference-failed',
      message: (e && e.message) || String(error),
      log: e && e.log,
      resetWorker,
    })
  }
}
