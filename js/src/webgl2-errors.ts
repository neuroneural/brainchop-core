const WEBGL2_CONTEXT_LOSS_RE =
  /GL context was lost|WebGL2 context was lost|GL error 0x0507|GL error 0x9242|GL_CONTEXT_LOST|CONTEXT_LOST/i

const WEBGL2_RUNTIME_FAILURE_RE =
  /webgl2:|WebGL2 context was lost|GL context was lost|GL error|GL_CONTEXT_LOST|0x0507|0x9242|CONTEXT_LOST/i

interface ErrorLike {
  code?: unknown
  message?: unknown
  log?: readonly string[]
}

/** True when C/WASM module logs record a WebGL2/GLES context loss (0x9242 or 0x0507). */
export function hasWebgl2ContextLossLog(log: readonly string[] | undefined): boolean {
  return (log ?? []).some((line) => WEBGL2_CONTEXT_LOSS_RE.test(line))
}

/**
 * True when an error from a WebGL2 run represents a GPU/driver/runtime failure
 * (context loss, OOM, framebuffer/shader error, slow-software abort, init stall)
 * rather than a caller option error or invalid/empty input volume.
 */
export function isWebgl2RuntimeFailure(error: unknown): boolean {
  if (!error || typeof error !== 'object') return true
  const e = error as ErrorLike
  if (e.code === 'bad-input' || e.code === 'unsupported-option') return false
  if (e.code === 'initialization-failed') return true
  if (typeof e.message === 'string' && WEBGL2_RUNTIME_FAILURE_RE.test(e.message)) return true
  if (Array.isArray(e.log) && e.log.some((line) => WEBGL2_RUNTIME_FAILURE_RE.test(line))) return true
  // Non-BrainchopError throws (e.g. unexpected WebGL/WASM runtime trap) still qualify.
  return typeof e.code !== 'string'
}
