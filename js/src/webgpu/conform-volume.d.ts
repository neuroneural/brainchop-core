export declare const DISPLAY_CONFORM_FHIGH: number
export declare const INFERENCE_CONFORM_FHIGH: number
export declare function hounsfieldToCormackInPlace(vol: Float32Array): void
export declare function scaleIntensityFullRangeInPlace(vol: Float32Array): void

export interface ConformVolumeParams {
  img: ArrayBuffer | ArrayBufferView
  datatypeCode: number
  dims: number[]
  affine: number[] | number[][]
  sclSlope?: number
  sclInter?: number
  toRAS?: boolean
  isLinear?: boolean
  asFloat32?: boolean
  fHigh?: number
  inferenceFHigh?: number | null
  ct?: boolean
  comply?: boolean
  rejectConstant?: boolean
  /** Bound on GPU pipeline compile and readback before falling back to CPU (default 10000). */
  gpuTimeoutMs?: number
}

export interface ConformVolumeResult {
  img: Uint8Array | Float32Array
  hist: Uint32Array | null
  inferenceImg?: Uint8Array | null
  inferenceHist?: Uint32Array | null
  dims: number[]
  pixDims: number[]
  affine: number[]
  datatypeCode: number
  bitsPerVoxel: number
  sclSlope: number
  sclInter: number
  calMin: number
  calMax: number
}

export declare function conformVolumeData(params: ConformVolumeParams): ConformVolumeResult
export declare function conformVolumeWebGpu(
  deviceOrProvider: GPUDevice | (() => Promise<GPUDevice | null>) | null | undefined,
  params: ConformVolumeParams,
): Promise<ConformVolumeResult>
