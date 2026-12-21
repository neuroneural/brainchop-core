import type { V4ExecutionPlan } from './gpu-compatibility.js'
import type { CatLiteStats } from './cat-lite.js'

/** Fit tissues on the GPU and return u8 [gm, wm, csf, brain] on this grid. */
export interface CatLiteGpuRequest {
  conformedImg: Uint8Array
  options: Record<string, number>
  /** Output grid; a slice must not exceed 256^3 voxels (one readback). */
  dims: [number, number, number]
  /** Row-major voxel affines between the output and conformed grids. */
  dstToSrc: number[]
  srcToDst: number[]
}

/** `catLiteStats` is set only when the GPU tissue fit was applied. */
export type V4Outputs = Array<Uint8Array | Float32Array> & { catLiteStats?: CatLiteStats }

export interface V4ExecuteFn {
  (
    volume: Uint8Array | Float32Array,
    ioOpts?: {
      gpuNativeInput?: boolean
      gpuNativeOutput?: boolean
      normOffset?: number
      normRange?: number
      normClamp?: boolean
      catLite?: CatLiteGpuRequest
      onProgress?: (frac: number, stage: string) => void
    },
  ): Promise<V4Outputs>
  dispose: (opts?: { keepSharedWorkspace?: boolean }) => void
  gpuBytes: () => number
  __v4Plan: () => V4ExecutionPlan
  kernels: string
}

export declare const supportsF32Fallback: boolean
export declare const supportsGpuNativeIO: boolean
export declare function releaseV4Workspace(device: GPUDevice | null | undefined): void
export declare function warmupV4CorePipelines(device: GPUDevice | null | undefined): Promise<void>
export declare function setupNet(
  device: GPUDevice,
  weightBytes: Uint8Array | ArrayBuffer,
  callbackUI?: (message: string, progress: number) => void,
  modelEntry?: Record<string, unknown>,
): Promise<V4ExecuteFn>
