export interface V4ExecutionPlan {
  layout: 'std' | 'LowMem128'
  execMode: 'single' | 'pipelined' | 'paced' | 'calibrate'
  chunkableStd: boolean
  reason: string
  tier: 'fast' | 'moderate' | 'very-slow' | null
  probeMs: number | null
  estFullLayerMs: number | null
  msPerStrip: number | null
  fromCache: boolean
  safeMode: boolean
  fingerprint: string
  storageKey: string
  subgroupMode?: string
  subgroupRange?: string
}

export interface V4ProfileWriteEvent {
  action: 'write' | 'clear'
  storageKey: string | null
  payload?: Record<string, unknown>
}

export interface V4HostEnvHints {
  maxTouchPoints?: number
  search?: string
  isIOS?: boolean
}

export declare function configureV4HostEnv(hints?: V4HostEnvHints | null): void
export declare function setV4ProfileWriteObserver(fn?: ((event: V4ProfileWriteEvent) => void) | null): void
export declare function exportV4ProfileCacheEntries(env?: Record<string, unknown> | null): Record<string, unknown>
export declare function importV4ProfileCacheEntries(
  entries: Record<string, unknown> | null | undefined,
  env?: Record<string, unknown> | null,
): number
export declare function clearV4ProfileCache(
  device: GPUDevice | null,
  storageKey?: string | null,
  env?: Record<string, unknown> | null,
): void
export declare function formatV4PlanDiagnostic(plan: V4ExecutionPlan, d?: unknown): string
export declare function executeWithWebGpuSafeModeRetry<T>(params: {
  device: GPUDevice
  modelEntry: Record<string, unknown>
  runAttempt: (device: GPUDevice, entry: Record<string, unknown>, meta: { isRetry: boolean }) => Promise<T>
  requestFreshDevice: ((info: { failedDevice: GPUDevice; failureKind: string; error: unknown }) => Promise<GPUDevice | null>) | null
  onRetry?: (info: { failureKind: string; error: unknown; retryEntry: Record<string, unknown>; freshDevice: GPUDevice }) => void
  freshDeviceTimeoutMs?: number
  env?: Record<string, unknown> | null
}): Promise<T>
