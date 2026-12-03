const WEBGPU_NON_RUNTIME_RE =
  /found no brain|segmentation is empty|excessively fragmented|tissue prior contains non-finite|tissue prior is empty|failed to load .* weights|fetching weights for/i

const WEBGPU_RUNTIME_FAILURE_RE =
  /device(?:\s+was|\s+is)?\s+lost|device-lost|device\s+destroyed|gpu\s+reset|engine\s+reset|\btdr\b|instance\s+dropped|could\s+not\s+acquire\s+fresh\s+gpudevice|safe-mode\s+retry\s+aborted|map\s*async\s+was\s+not\s+successful|out[- ]of[- ]memory|\boom\b|allocation\s+failed|failed\s+to\s+allocate|exceeds\s+device\s+limit|maxbuffersize|maxstoragebufferbinding|requestadapter|requestdevice|webgpu\s+inference\s+did\s+not\s+finish|gpu\s+device\s+may\s+have\s+been\s+lost|webgpu\s+micro-probe/i

interface ErrorLike {
  code?: unknown
  message?: unknown
  log?: readonly string[]
  oomError?: unknown
  webgpuFailureKind?: unknown
}

/**
 * True when an error from a WebGPU run represents a GPU/driver/memory/timeout
 * runtime failure (device-lost, OOM, adapter/device acquisition failure or
 * hang, safe-mode retry exhaustion) rather than an invalid input volume,
 * unsupported option, weight-fetch network error, or empty-brain quality guard.
 */
export function isWebGpuRuntimeFailure(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false
  const e = error as ErrorLike
  if (e.code === 'bad-input' || e.code === 'unsupported-option') return false

  const msg = typeof e.message === 'string' ? e.message : ''
  const logLines = Array.isArray(e.log) ? e.log : []

  if (WEBGPU_NON_RUNTIME_RE.test(msg) || logLines.some((line) => WEBGPU_NON_RUNTIME_RE.test(line))) {
    return false
  }
  if (e.oomError || e.webgpuFailureKind) return true
  if (
    e.code === 'no-webgpu' ||
    e.code === 'no-adapter' ||
    e.code === 'device-too-small' ||
    e.code === 'initialization-failed'
  ) {
    return true
  }
  if (WEBGPU_RUNTIME_FAILURE_RE.test(msg)) return true
  if (logLines.some((line) => WEBGPU_RUNTIME_FAILURE_RE.test(line))) return true
  return false
}
