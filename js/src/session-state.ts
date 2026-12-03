/**
 * Sticky per-session backend runtime health shared between index.ts and
 * worker.ts so `auto` stops hitting a broken GPU backend repeatedly after
 * failover, and worker <-> main-thread resets stay synchronized.
 */
export interface SessionHealth {
  webgpuUnhealthy: boolean
  webgl2Unhealthy: boolean
}

let webgpuUnhealthy = false
let webgl2Unhealthy = false
let observer: ((state: SessionHealth) => void) | null = null

export function getSessionHealth(): SessionHealth {
  return { webgpuUnhealthy, webgl2Unhealthy }
}

export function setSessionHealth(next: Partial<SessionHealth>, notify = true): void {
  const prevGpu = webgpuUnhealthy
  const prevGl = webgl2Unhealthy
  if (next.webgpuUnhealthy !== undefined) webgpuUnhealthy = next.webgpuUnhealthy
  if (next.webgl2Unhealthy !== undefined) webgl2Unhealthy = next.webgl2Unhealthy
  if (notify && observer && (prevGpu !== webgpuUnhealthy || prevGl !== webgl2Unhealthy)) {
    observer({ webgpuUnhealthy, webgl2Unhealthy })
  }
}

export function resetSessionHealth(): void {
  webgpuUnhealthy = false
  webgl2Unhealthy = false
}

export function setSessionHealthObserver(fn: ((state: SessionHealth) => void) | null): void {
  observer = fn
}
