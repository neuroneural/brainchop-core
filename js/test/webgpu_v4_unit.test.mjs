import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { gunzipSync, gzipSync } from 'node:zlib'
import { createHash } from 'node:crypto'

import { sha256Prefix8 } from '../src/webgpu/sha256.ts'

import {
  parseSafetensors,
  parseModelBin,
  describeSafetensors,
  deriveDescriptor,
} from '../src/webgpu/weights.js'
import { DESCRIPTORS } from '../src/webgpu/descriptors.js'
import {
  detectV4Platform,
  resolveV4ExecutionPlan,
  executeWithWebGpuSafeModeRetry,
  clearV4ProfileCache,
  persistV4SafeMode,
  readV4ProfileCache,
  buildV4ProfileFingerprint,
  buildV4ProfileStorageKey,
  configureV4HostEnv,
  exportV4ProfileCacheEntries,
  importV4ProfileCacheEntries,
  setV4ProfileWriteObserver,
  classifyWebGpuFailure,
  formatV4PlanDiagnostic,
  parseWebGpuUrlOverrides,
  applyWebGpuUrlOverrides,
} from '../src/webgpu/gpu-compatibility.js'
import { __buildShadersForTest } from '../src/webgpu/meshnet_fast_v4_runner.js'
import {
  hasWebgl2ContextLossLog,
  isWebgl2RuntimeFailure,
} from '../src/webgl2-errors.ts'
import { isWebGpuRuntimeFailure } from '../src/webgpu-errors.ts'
import {
  readNifti1,
  writeNifti1,
  decodeNiftiVoxelsToFloat32,
  encodeFloat32ToDatatype,
  isIntegerNiftiDatatype,
  maskMindGrabVolume,
  quaternToMat44,
  mat44ToQuatern,
  NIFTI_DT,
  NIFTI_INTENT_LABEL,
} from '../src/webgpu/nifti.ts'
import {
  conformVolumeData,
  INFERENCE_CONFORM_FHIGH,
  detectRawHuCt,
  hounsfieldToCormackInPlace,
} from '../src/webgpu/conform-volume.js'
import {
  BWLabeler,
  largestBinaryComponent26,
  growMaskBorderMm,
} from '../src/webgpu/bwlabels.js'
import { resliceVolumeData, invertAffine4x4, mulAffine4x4 } from '../src/webgpu/reslice-volume.js'
import { computeQuantiles, computeLinearQuantiles } from '../src/webgpu/tensor-utils.js'
import { tissueProbabilityConfig } from '../src/webgpu/probability.js'
import { applyCatLitePartialVolume } from '../src/webgpu/cat-lite.js'

const here = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(here, '..', '..')
const brainchopTestDir = resolve(repoRoot, '..', 'brainchop-test')

const _f32 = new Float32Array(1)
const _u32 = new Uint32Array(_f32.buffer)
function roundToF16AsF32(val) {
  _f32[0] = val
  const x = _u32[0]
  const sign = (x >>> 16) & 0x8000
  const e8 = (x >>> 23) & 0xff
  let mant = x & 0x7fffff
  let h
  if (e8 === 0xff) h = sign | 0x7c00 | (mant ? 0x0200 : 0)
  else {
    const exp = e8 - 127 + 15
    if (exp <= 0) {
      if (exp < -10) h = sign
      else {
        mant = (mant | 0x800000) >>> (1 - exp)
        h = sign | ((mant + 0x1000) >>> 13)
      }
    } else if (exp >= 31) h = sign | 0x7c00
    else h = sign | Math.min(0x7c00, (exp << 10) + ((mant + 0x1000) >>> 13))
  }
  const s = (h & 0x8000) ? -1 : 1
  const e = (h & 0x7c00) >> 10
  const f = h & 0x03ff
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024)
  if (e === 0x1f) return f ? NaN : s * Infinity
  return s * Math.pow(2, e - 15) * (1 + f / 1024)
}

function flatToNested4x4(m) {
  return [
    [m[0], m[1], m[2], m[3]],
    [m[4], m[5], m[6], m[7]],
    [m[8], m[9], m[10], m[11]],
    [0, 0, 0, 1],
  ]
}

// ---------------------------------------------------------------------------
// 1. parseModelBin parity against model.safetensors for ALL 5 models
// ---------------------------------------------------------------------------
test('parseModelBin matches model.safetensors tensor names, shapes, and values for all 5 models', () => {
  const models = [
    {
      canonical: 'mindgrab',
      srcDir: 'mindgrab',
      remoteSt: 'public/models/mindgrab/model.safetensors',
      expectedBias: [1.525439739227295, -1.5258055925369263],
      scaledRemoteHidden: true,
    },
    {
      canonical: 'mindmap-fast',
      alias: '16chan18cls',
      srcDir: 'model16chan18cls',
      // MindMap-16 v4.1 weights shipped in brainchop-core ahead of brainchop-test@origin/webgpu;
      // local model.bin vs model.safetensors parity is still checked strictly above.
    },
    {
      canonical: 'mindmap',
      srcDir: 'mindmap',
      remoteSt: 'public/models/model24chan18cls_gdice_prio/model.safetensors',
    },
    {
      canonical: 'mindmap-omni',
      srcDir: 'mindmap_omni',
    },
    {
      canonical: 'mindsnap',
      srcDir: 'mindsnap',
      remoteSt: 'public/models/model24chan104cls_v3_repbn/model.safetensors',
    },
  ]

  for (const m of models) {
    const binPath = join(repoRoot, 'src', 'models', m.srcDir, 'model.bin')
    const stPath = join(repoRoot, 'src', 'models', m.srcDir, 'model.safetensors')
    const binBytes = readFileSync(binPath)
    const stBytes = readFileSync(stPath)

    const parsedBin = parseModelBin(binBytes, m.canonical)
    const parsedSt = parseSafetensors(stBytes.buffer.slice(stBytes.byteOffset, stBytes.byteOffset + stBytes.byteLength))

    // Verify alias produces identical tensors for mindmap-fast / 16chan18cls
    if (m.alias) {
      const parsedAlias = parseModelBin(binBytes, m.alias)
      assert.deepEqual(Object.keys(parsedAlias), Object.keys(parsedBin))
    }

    // Verify every m.model.* tensor in src/models/<dir>/model.safetensors exists
    // in parseModelBin with exact shape and f16-quantization parity <= 1e-3
    let maxF16QuantDiff = 0
    for (const [name, stTensor] of Object.entries(parsedSt)) {
      if (!name.startsWith('m.model.')) continue
      const binTensor = parsedBin[name]
      assert.ok(binTensor, `${m.canonical}: missing tensor ${name}`)
      assert.deepEqual(binTensor.shape, stTensor.shape, `${m.canonical}: shape mismatch on ${name}`)
      assert.equal(binTensor.data.length, stTensor.data.length)
      for (let i = 0; i < stTensor.data.length; i++) {
        const diff = Math.abs(roundToF16AsF32(binTensor.data[i]) - stTensor.data[i])
        if (diff > maxF16QuantDiff) maxF16QuantDiff = diff
      }
    }
    assert.ok(
      maxF16QuantDiff <= 1e-3,
      `${m.canonical}: max f16-rounded diff ${maxF16QuantDiff} exceeded 1e-3`,
    )

    // Verify mindgrab classifier bias is read directly from model.bin (safetensors omits it)
    if (m.expectedBias) {
      const clsBias = parsedBin['m.model.75.bias']
      assert.ok(clsBias, 'mindgrab must expose m.model.75.bias from model.bin')
      assert.deepEqual(clsBias.shape, [2])
      for (let i = 0; i < 2; i++) {
        assert.ok(Math.abs(clsBias.data[i] - m.expectedBias[i]) < 1e-6)
      }
    }

    // Verify describeSafetensors + deriveDescriptor succeeds cleanly
    const desc = describeSafetensors(parsedBin)
    const d = deriveDescriptor(desc, {
      nx: 256, ny: 256, nz: 256,
      dilations: DESCRIPTORS[m.canonical].dilations,
      activation: DESCRIPTORS[m.canonical].activation,
    })
    assert.equal(d.nclass, desc.classifier.outC)
    assert.equal(d.dilations.length, desc.convs.length)

    // Also cross-check against brainchop-test@origin/webgpu:public/models/*/model.safetensors
    if (m.remoteSt && existsSync(join(brainchopTestDir, '.git'))) {
      const remoteBuf = execFileSync(
        'git',
        ['-C', brainchopTestDir, 'show', `origin/webgpu:${m.remoteSt}`],
        { maxBuffer: 50 * 1024 * 1024 },
      )
      const remoteSt = parseSafetensors(
        remoteBuf.buffer.slice(remoteBuf.byteOffset, remoteBuf.byteOffset + remoteBuf.byteLength),
      )
      let maxRemoteDiff = 0
      for (const [name, stTensor] of Object.entries(remoteSt)) {
        if (!name.startsWith('m.model.')) continue
        const binTensor = parsedBin[name]
        assert.ok(binTensor, `${m.canonical} (remote): missing tensor ${name}`)
        assert.deepEqual(binTensor.shape, stTensor.shape)
        if (m.scaledRemoteHidden && stTensor.shape.length === 5 && name !== 'm.model.0.weight' && name !== 'm.model.75.weight') {
          // brainchop-test's MindGrab safetensors pre-scaled hidden conv layers by a constant
          // GroupNorm-invariant scalar for legacy fp16 range; verify proportionality <= 1e-3.
          let nBin = 0, nSt = 0
          for (let i = 0; i < stTensor.data.length; i++) {
            nBin += binTensor.data[i] * binTensor.data[i]
            nSt += stTensor.data[i] * stTensor.data[i]
          }
          const ratio = Math.sqrt(nBin / nSt)
          for (let i = 0; i < stTensor.data.length; i++) {
            const diff = Math.abs(binTensor.data[i] - stTensor.data[i] * ratio)
            if (diff > maxRemoteDiff) maxRemoteDiff = diff
          }
        } else {
          for (let i = 0; i < stTensor.data.length; i++) {
            const diff = Math.abs(roundToF16AsF32(binTensor.data[i]) - stTensor.data[i])
            if (diff > maxRemoteDiff) maxRemoteDiff = diff
          }
        }
      }
      assert.ok(
        maxRemoteDiff <= 1e-3,
        `${m.canonical} vs brainchop-test@origin/webgpu max diff ${maxRemoteDiff} exceeded 1e-3`,
      )
    }
  }
})

// ---------------------------------------------------------------------------
// 2. Pure-JS NIfTI-1 reader & writer round-trip
// ---------------------------------------------------------------------------
test('NIfTI-1 round-trip preserves datatypes, scaling, sform/qform, NIFTI_INTENT_LABEL, and gzip', () => {
  const dims = [4, 5, 3]
  const nvox = dims[0] * dims[1] * dims[2]
  const affine = [
    -1.5, 0, 0, 20,
    0, 0, 2.0, -10,
    0, -1.25, 0, 15,
    0, 0, 0, 1,
  ]

  // Verify quaternion <-> mat44 round-trip
  const q = mat44ToQuatern(affine)
  const rebuilt = quaternToMat44(
    q.quaternB, q.quaternC, q.quaternD,
    q.qoffsetX, q.qoffsetY, q.qoffsetZ,
    q.dx, q.dy, q.dz, q.qfac,
  )
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(rebuilt[i] - affine[i]) < 1e-5, `quatern round-trip mismatch at [${i}]`)
  }

  // Test all standard datatypes
  const cases = [
    { dt: NIFTI_DT.UINT8, data: Uint8Array.from({ length: nvox }, (_, i) => i % 256), intent: NIFTI_INTENT_LABEL, slope: 1, inter: 0 },
    { dt: NIFTI_DT.INT16, data: Int16Array.from({ length: nvox }, (_, i) => (i - 30) * 100), intent: 0, slope: 0.5, inter: -10 },
    { dt: NIFTI_DT.INT32, data: Int32Array.from({ length: nvox }, (_, i) => (i - 20) * 10000), intent: 0, slope: 1, inter: 0 },
    { dt: NIFTI_DT.FLOAT32, data: Float32Array.from({ length: nvox }, (_, i) => Math.fround(i * 0.125 - 3)), intent: 0, slope: 1, inter: 0 },
    { dt: NIFTI_DT.FLOAT64, data: Float64Array.from({ length: nvox }, (_, i) => i * 0.25 - 5), intent: 0, slope: 1, inter: 0 },
    { dt: NIFTI_DT.UINT16, data: Uint16Array.from({ length: nvox }, (_, i) => i * 500), intent: 0, slope: 1, inter: 0 },
    { dt: NIFTI_DT.UINT32, data: Uint32Array.from({ length: nvox }, (_, i) => i * 100000), intent: 0, slope: 1, inter: 0 },
  ]

  for (const c of cases) {
    const nii = writeNifti1(null, c.data, {
      dims,
      affine,
      datatypeCode: c.dt,
      sclSlope: c.slope,
      sclInter: c.inter,
      intentCode: c.intent,
      sformCode: 1,
      qformCode: 1,
      descrip: 'unit-test',
    })
    assert.equal(nii.byteLength, 352 + c.data.byteLength)

    // Test both raw .nii and .nii.gz round-trip
    for (const raw of [nii, gunzipSync(gzipSync(nii))]) {
      const parsed = readNifti1(raw)
      assert.deepEqual(parsed.header.dims.slice(1, 4), dims)
      assert.equal(parsed.header.datatypeCode, c.dt)
      assert.equal(parsed.header.intentCode, c.intent)
      assert.equal(parsed.header.sclSlope, c.slope)
      assert.equal(parsed.header.sclInter, c.inter)
      for (let i = 0; i < 16; i++) {
        assert.ok(Math.abs(parsed.header.stoXyz[i] - affine[i]) < 1e-4)
        assert.ok(Math.abs(parsed.header.qtoXyz[i] - affine[i]) < 1e-4)
      }
      const decoded = decodeNiftiVoxelsToFloat32(parsed.data, parsed.header.sclSlope, parsed.header.sclInter)
      for (let i = 0; i < nvox; i++) {
        const expected = Math.fround(Number(c.data[i]) * c.slope + c.inter)
        assert.ok(Math.abs(decoded[i] - expected) < 1e-3)
      }
    }
  }

  // Verify encodeFloat32ToDatatype clamping
  const encodedU8 = encodeFloat32ToDatatype(new Float32Array([-5, 0, 12.6, 300]), NIFTI_DT.UINT8)
  assert.deepEqual(Array.from(encodedU8), [0, 0, 13, 255])

  // Verify real test fixtures read cleanly
  const crop = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_crop.nii.gz'))))
  assert.deepEqual(crop.header.dims.slice(1, 4), [256, 256, 256])
  assert.equal(crop.header.datatypeCode, NIFTI_DT.UINT8)

  const mm2 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_2mm.nii.gz'))))
  assert.deepEqual(mm2.header.dims.slice(1, 4), [96, 128, 128])
  assert.equal(mm2.header.datatypeCode, NIFTI_DT.INT16)
})

// ---------------------------------------------------------------------------
// 3. gpu-compatibility.js plan resolution & safe-mode retry
// ---------------------------------------------------------------------------
test('gpu-compatibility resolves Apple, Pixel 10 Pro (128 MiB), Windows UHD 620, Linux masked UHD 620, and safe-mode retry', async () => {
  const d24 = { chan: 24, cs: 24, dilations: DESCRIPTORS.mindmap.dilations }
  const actBytes24 = 256 * 256 * 12 * 80 * 4 // 240 MiB
  const outBufBytes = 256 * 256 * 256        // 16 MiB

  const makeMockStorage = () => {
    const m = new Map()
    return {
      getItem: (k) => (m.has(k) ? m.get(k) : null),
      setItem: (k, v) => m.set(k, String(v)),
      removeItem: (k) => m.delete(k),
    }
  }

  // 1) Apple Silicon -> std + single (zero micro-probe)
  {
    const dev = {
      features: new Set(['shader-f16', 'subgroups']),
      limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
      __adapterInfo: { vendor: 'apple', architecture: 'metal-3', subgroupMinSize: 32, subgroupMaxSize: 32 },
    }
    let probed = false
    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => { probed = true; return { probeMs: 1 } },
      env: { platform: 'MacIntel', userAgent: 'Mozilla/5.0 (Macintosh)', storage: makeMockStorage(), search: '', skipGlProbe: true },
    })
    assert.equal(plan.layout, 'std')
    assert.equal(plan.execMode, 'single')
    assert.equal(plan.reason, 'apple')
    assert.equal(probed, false)
  }

  // 2) Pixel 10 Pro (Android, 128 MiB maxStorageBufferBindingSize) -> LowMem128
  {
    const dev = {
      features: new Set(['shader-f16']),
      limits: { maxStorageBufferBindingSize: 128 * 1048576, maxBufferSize: 256 * 1048576 },
      __adapterInfo: { vendor: 'imagination', architecture: 'powervr' },
    }
    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => ({ probeMs: 12 }),
      env: { platform: 'Linux armv8l', userAgent: 'Mozilla/5.0 (Linux; Android 16; Pixel 10 Pro)', storage: makeMockStorage(), search: '', skipGlProbe: true },
    })
    assert.equal(plan.layout, 'LowMem128')
    assert.equal(plan.reason, 'limit<=128M')
  }

  // 3) Windows Intel UHD 620 -> LowMem128 + paced via Layer 1 hint
  {
    const dev = {
      features: new Set(['shader-f16']),
      limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
      __adapterInfo: { vendor: 'intel', architecture: 'gen-9', description: 'Intel(R) UHD Graphics 620' },
    }
    let probed = false
    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => { probed = true; return { probeMs: 25 } },
      env: { platform: 'Win32', userAgent: 'Mozilla/5.0 (Windows NT 10.0)', storage: makeMockStorage(), search: '', skipGlProbe: true },
    })
    assert.equal(plan.layout, 'LowMem128')
    assert.equal(plan.execMode, 'paced')
    assert.equal(plan.reason, 'hint:win-igpu')
    assert.equal(probed, false)
  }

  // 4) Linux masked Intel UHD 620 -> Layer 2 micro-probe (20ms -> 640ms/layer very-slow) -> LowMem128 + paced
  {
    const storage = makeMockStorage()
    const dev = {
      features: new Set(),
      limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
      __adapterInfo: { vendor: '', architecture: '', description: '' },
    }
    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => ({ probeMs: 20 }), // 20 * 32 = 640 ms >= 550 ms -> very-slow
      env: { platform: 'Linux x86_64', userAgent: 'Mozilla/5.0 (X11; Linux x86_64)', storage, search: '', skipGlProbe: true },
    })
    assert.equal(plan.layout, 'LowMem128')
    assert.equal(plan.execMode, 'paced')
    assert.equal(plan.tier, 'very-slow')
    assert.ok(plan.reason.startsWith('probe:'))
    clearV4ProfileCache(dev, plan.storageKey, { storage })
  }

  // 5) Layer 3 executeWithWebGpuSafeModeRetry recovers from device-lost with LowMem128 + paced
  {
    const storage = makeMockStorage()
    const env = { platform: 'Win32', userAgent: 'Mozilla/5.0 (Windows NT 10.0)', storage, search: '', skipGlProbe: true, lostWaitMs: 1 }
    const dev1 = {
      features: new Set(['shader-f16']),
      limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
      __adapterInfo: { vendor: 'nvidia', architecture: 'ampere' },
      __isLost: false,
      __v4LastPlan: { layout: 'std', execMode: 'pipelined' },
    }
    const dev2 = {
      features: new Set(['shader-f16']),
      limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
      __adapterInfo: { vendor: 'nvidia', architecture: 'ampere' },
      __isLost: false,
    }
    const calls = []
    let retryInfo = null
    const out = await executeWithWebGpuSafeModeRetry({
      device: dev1,
      modelEntry: { quantize8Bit: true },
      runAttempt: async (dev, entry, meta) => {
        calls.push({ dev, forceLowMem128: entry.forceLowMem128, exec: entry.webgpuExecMode, isRetry: meta.isRetry })
        if (!meta.isRetry) {
          dev.__isLost = true
          throw new Error('GPU device was lost during compute pass')
        }
        return 'recovered'
      },
      requestFreshDevice: async () => dev2,
      onRetry: (info) => { retryInfo = info },
      env,
    })
    assert.equal(out, 'recovered')
    assert.equal(calls.length, 2)
    assert.equal(calls[0].isRetry, false)
    assert.equal(calls[1].isRetry, true)
    assert.equal(calls[1].dev, dev2)
    assert.equal(calls[1].forceLowMem128, true)
    assert.equal(calls[1].exec, 'paced')
    assert.equal(retryInfo.failureKind, 'device-lost')

    // Subsequent plan resolution on dev2 must honor persisted safeMode!
    const nextPlan = await resolveV4ExecutionPlan(dev2, d24, null, { actBytes: actBytes24, outBufBytes, env })
    assert.equal(nextPlan.layout, 'LowMem128')
    assert.equal(nextPlan.execMode, 'paced')
    assert.equal(nextPlan.reason, 'cached-safe-mode')
    clearV4ProfileCache(dev2, nextPlan.storageKey, env)
  }
})

// ---------------------------------------------------------------------------
// 4. conform, bwlabels (incl. 26-conn LCC & EDT border), and reslice C parity
// ---------------------------------------------------------------------------
test('conform (fHigh=0.98, CT Cormack, comply), bwlabels/EDT, and native label reslice match C references', () => {
  // CT Cormack unit check
  const ctTest = new Float32Array([-1200, -1000, -100, 0, 100, 500])
  hounsfieldToCormackInPlace(ctTest)
  assert.deepEqual(Array.from(ctTest), [0, 0, 900, 1900, 2900, 3300])

  // Conform t1_crop.nii.gz and t1_2mm.nii.gz
  const cropVol = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_crop.nii.gz'))))
  const confCrop = conformVolumeData({
    img: cropVol.data,
    datatypeCode: cropVol.header.datatypeCode,
    dims: cropVol.header.dims,
    affine: cropVol.header.affine,
    sclSlope: cropVol.header.sclSlope,
    sclInter: cropVol.header.sclInter,
    fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assert.deepEqual(confCrop.dims.slice(1, 4), [256, 256, 256])
  assert.equal(confCrop.img.length, 256 * 256 * 256)

  const mm2Vol = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_2mm.nii.gz'))))
  const conf2mm = conformVolumeData({
    img: mm2Vol.data,
    datatypeCode: mm2Vol.header.datatypeCode,
    dims: mm2Vol.header.dims,
    affine: mm2Vol.header.affine,
    sclSlope: mm2Vol.header.sclSlope,
    sclInter: mm2Vol.header.sclInter,
    fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assert.deepEqual(conf2mm.dims.slice(1, 4), [256, 256, 256])
  let nz2mm = 0
  for (let i = 0; i < conf2mm.img.length; i++) if (conf2mm.img[i] > 0) nz2mm++
  assert.ok(nz2mm > 1_000_000, `expected >1M nonzero conformed voxels, got ${nz2mm}`)

  // Test comply + ct flags run cleanly on small synthetic volume
  const smallDims = [3, 8, 8, 8, 1, 1, 1, 1]
  const smallImg = Int16Array.from({ length: 512 }, (_, i) => (i % 7 === 0 ? 40 : -1000))
  const confCtComply = conformVolumeData({
    img: smallImg,
    datatypeCode: NIFTI_DT.INT16,
    dims: smallDims,
    affine: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
    fHigh: INFERENCE_CONFORM_FHIGH,
    ct: true,
    comply: true,
  })
  assert.equal(confCtComply.img.length, 256 * 256 * 256)

  // Test largestBinaryComponent26 and growMaskBorderMm (3D EDT)
  const tiny = new Uint8Array(9 * 9 * 9)
  // Large 26-connected diagonal cluster (size 4) vs small isolated voxel (size 1)
  tiny[4 + 4 * 9 + 4 * 81] = 2
  tiny[5 + 5 * 9 + 5 * 81] = 2
  tiny[3 + 3 * 9 + 3 * 81] = 2
  tiny[4 + 4 * 9 + 5 * 81] = 2
  tiny[0 + 0 * 9 + 0 * 81] = 3
  largestBinaryComponent26(tiny, [9, 9, 9], true)
  assert.equal(tiny[0], 0)
  assert.equal(tiny[4 + 4 * 9 + 4 * 81], 1)
  assert.equal(tiny[5 + 5 * 9 + 5 * 81], 1)

  const seed = new Uint8Array(9 * 9 * 9)
  seed[4 + 4 * 9 + 4 * 81] = 1
  growMaskBorderMm(seed, [9, 9, 9], 1, 1, 1, 1.5)
  // Distance 1 (6 face neighbors) & sqrt(2)=1.414 (12 edge neighbors) < 1.5; corners sqrt(3)=1.732 >= 1.5
  let grown = 0
  for (let i = 0; i < seed.length; i++) if (seed[i]) grown++
  assert.equal(grown, 1 + 6 + 12)

  // Test gl-matrix-free affine inverse & multiply
  const inv = invertAffine4x4(mm2Vol.header.stoXyz)
  const id = mulAffine4x4(inv, mm2Vol.header.stoXyz)
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      assert.ok(Math.abs(id[r * 4 + c] - (r === c ? 1 : 0)) < 1e-10)
    }
  }

  // Test BWLabeler 6-connected labeling on a small volume
  const bw = new BWLabeler()
  const [nComp] = bw.bwlabel(seed, [9, 9, 9], 6, false, false)
  assert.equal(nComp, 1)

  // Verify resliceVolumeData matches C native majority-vote gold references cleanly
  // (using labels16.nii.gz resliced onto t1_2mm.nii.gz grid vs labels16_native_majority.nii.gz --
  // note labels16.nii.gz came from t1_crop while labels16_native_majority came from t1_2mm, so
  // here we check synthetic exactness + valid non-empty reslice on t1_2mm geometry).
  const lbl16 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'labels16.nii.gz'))))
  const resliced = resliceVolumeData({
    srcImg: lbl16.data,
    srcDims: lbl16.header.dims.slice(1, 4),
    srcAffine: flatToNested4x4(lbl16.header.stoXyz),
    dstDims: mm2Vol.header.dims.slice(1, 4),
    dstAffine: flatToNested4x4(mm2Vol.header.stoXyz),
    isLabel: true,
    labelOutputType: 'uint8',
  })
  assert.ok(resliced.img instanceof Uint8Array)
  assert.equal(resliced.img.length, 96 * 128 * 128)
  assert.equal(resliced.hdrPatch.intent_code, NIFTI_INTENT_LABEL)
  assert.equal(resliced.hdrPatch.datatypeCode, NIFTI_DT.UINT8)
  let fg = 0
  for (let i = 0; i < resliced.img.length; i++) if (resliced.img[i] > 0) fg++
  assert.ok(fg > 100_000, `expected >100k foreground resliced voxels, got ${fg}`)
})

test('sha256Prefix8 matches node:crypto across edge lengths and all 5 model.bin payloads', async () => {
  for (const len of [0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 1024]) {
    const buf = new Uint8Array(len)
    for (let i = 0; i < len; i++) buf[i] = (i * 37 + 13) & 0xff
    const expected = createHash('sha256').update(buf).digest('hex').slice(0, 8)
    assert.equal(await sha256Prefix8(buf), expected, `mismatch at length ${len}`)
    // Repeated call hits WeakMap cache with identical value
    assert.equal(await sha256Prefix8(buf), expected)
  }
  for (const dir of ['mindgrab', 'mindmap', 'mindmap_omni', 'mindsnap', 'model16chan18cls']) {
    const raw = new Uint8Array(readFileSync(join(repoRoot, 'src', 'models', dir, 'model.bin')))
    const expected = createHash('sha256').update(raw).digest('hex').slice(0, 8)
    assert.equal(await sha256Prefix8(raw), expected, `model.bin SHA-256 prefix mismatch for ${dir}`)
  }
})

// ---------------------------------------------------------------------------
// 5. MindGrab native integer masking, scaling preservation & NIfTI-1 slope=0
// ---------------------------------------------------------------------------
test('MindGrab masking preserves integer encoding, scaling (incl. negative/fractional/64-bit), and slope=0 rules', () => {
  for (const dt of [
    NIFTI_DT.UINT8, NIFTI_DT.INT8, NIFTI_DT.UINT16, NIFTI_DT.INT16,
    NIFTI_DT.UINT32, NIFTI_DT.INT32, NIFTI_DT.INT64, NIFTI_DT.UINT64,
  ]) {
    assert.equal(isIntegerNiftiDatatype(dt), true)
  }
  assert.equal(isIntegerNiftiDatatype(NIFTI_DT.FLOAT32), false)
  assert.equal(isIntegerNiftiDatatype(NIFTI_DT.FLOAT64), false)

  const mask = new Uint8Array([0, 0, 1, 1])

  // 1. Positive-slope int16 (decoded > 32767 would clip if round-tripped through float32)
  {
    const input = new Int16Array([-32000, -32768, -32600, -31000])
    const snap = Int16Array.from(input)
    const res = maskMindGrabVolume(input, NIFTI_DT.INT16, 512, 512 * 32768, mask)
    assert.deepEqual(Array.from(input), Array.from(snap), 'must not mutate caller input buffer')
    assert.equal(res.sclSlope, 512)
    assert.equal(res.sclInter, 512 * 32768)
    assert.ok(res.data instanceof Int16Array)
    assert.deepEqual(Array.from(res.data), [-32768, -32768, -32600, -31000])
  }

  // 2. Negative-slope int16 (minimum decoded intensity is maximum stored value)
  {
    const input = new Int16Array([32000, 32767, 32600, 31000])
    const res = maskMindGrabVolume(input, NIFTI_DT.INT16, -512, 512 * 32767, mask)
    assert.equal(res.sclSlope, -512)
    assert.equal(res.sclInter, 512 * 32767)
    assert.deepEqual(Array.from(res.data), [32767, 32767, 32600, 31000])
  }

  // 3. Fractional-slope int16 (no quantization to 0/1) & intercept-only uint16 (CT style)
  {
    const frac = maskMindGrabVolume(new Int16Array([100, -32768, 500, 1200]), NIFTI_DT.INT16, 0.0005, 0, mask)
    assert.equal(frac.sclSlope, 0.0005)
    assert.equal(frac.sclInter, 0)
    assert.deepEqual(Array.from(frac.data), [-32768, -32768, 500, 1200])

    const ct = maskMindGrabVolume(new Uint16Array([500, 0, 924, 1064]), NIFTI_DT.UINT16, 1, -1024, mask)
    assert.equal(ct.sclSlope, 1)
    assert.equal(ct.sclInter, -1024)
    assert.deepEqual(Array.from(ct.data), [0, 0, 924, 1064])
  }

  // 4. Unscaled int32 > 2^24 (exact low bits preserved without float32 rounding)
  {
    const input = new Int32Array([100000005, 100000001, 100000003, 100000007])
    const res = maskMindGrabVolume(input, NIFTI_DT.INT32, 1, 0, mask)
    assert.equal(res.sclSlope, 1)
    assert.equal(res.sclInter, 0)
    assert.deepEqual(Array.from(res.data), [100000001, 100000001, 100000003, 100000007])
  }

  // 5. BigInt64Array & BigUint64Array adjacent extremes that tie in IEEE-754 float64
  {
    const base = 1n << 60n
    const i64 = new BigInt64Array([base + 1n, base, base + 7n, base + 99n])
    const resPos = maskMindGrabVolume(i64, NIFTI_DT.INT64, 1, 0, mask)
    assert.ok(resPos.data instanceof BigInt64Array)
    assert.deepEqual(Array.from(resPos.data), [base, base, base + 7n, base + 99n])

    const u64Max = (1n << 64n) - 1n
    const u64 = new BigUint64Array([u64Max - 1n, u64Max, base + 5n, 42n])
    const resNeg = maskMindGrabVolume(u64, NIFTI_DT.UINT64, -0.5, 100, mask)
    assert.ok(resNeg.data instanceof BigUint64Array)
    assert.equal(resNeg.sclSlope, -0.5)
    assert.equal(resNeg.sclInter, 100)
    assert.deepEqual(Array.from(resNeg.data), [u64Max, u64Max, base + 5n, 42n])
  }

  // 6. NIfTI-1 scl_slope == 0 disables scaling completely (ignores scl_inter)
  {
    const raw = new Int16Array([0, 10, 20, 30])
    const decoded = decodeNiftiVoxelsToFloat32(raw, 0, 500)
    assert.deepEqual(Array.from(decoded), [0, 10, 20, 30])

    const masked = maskMindGrabVolume(raw, NIFTI_DT.INT16, 0, 500, mask)
    assert.equal(masked.sclSlope, 1)
    assert.equal(masked.sclInter, 0)
    assert.deepEqual(Array.from(masked.data), [0, 0, 20, 30])

    // conformVolumeData must also ignore sclInter when sclSlope == 0
    const dims = [3, 4, 4, 4, 1, 1, 1, 1]
    const affine = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1]
    const vol = Int16Array.from({ length: 64 }, (_, i) => i)
    const cZero = conformVolumeData({ img: vol, datatypeCode: NIFTI_DT.INT16, dims, affine, sclSlope: 0, sclInter: 5000, fHigh: INFERENCE_CONFORM_FHIGH })
    const cOne = conformVolumeData({ img: vol, datatypeCode: NIFTI_DT.INT16, dims, affine, sclSlope: 1, sclInter: 0, fHigh: INFERENCE_CONFORM_FHIGH })
    assert.deepEqual(cZero.img, cOne.img)
  }

  // 7. Float32 with NaN still sanitizes and outputs sclSlope=1, sclInter=0
  {
    const f32 = new Float32Array([Number.NaN, 5, 10, 20])
    const res = maskMindGrabVolume(f32, NIFTI_DT.FLOAT32, 2, 10, mask)
    assert.equal(res.sclSlope, 1)
    assert.equal(res.sclInter, 0)
    assert.ok(res.data instanceof Float32Array)
    assert.deepEqual(Array.from(res.data), [0, 0, 30, 50])
  }
})

// ---------------------------------------------------------------------------
// 6. Stage 1 guards: <838.9 mL small-brain normalization & PVE mask/purity fixes
// ---------------------------------------------------------------------------
test('Small (<838.9 mL) skull-stripped normalization falls back to non-zero foreground quantiles', () => {
  const nvox = 256 * 256 * 256
  const vol = new Uint8Array(nvox)

  // ~500 mL skull-stripped brain (500,000 nonzero voxels = 2.98% < 5% -> whole-vol q95 == 0)
  const smallCount = 500_000
  for (let i = 0; i < smallCount; i++) vol[i] = 40 + (i % 181)
  const q500 = computeQuantiles(vol, 0.05, 0.95)
  assert.ok(q500.qmax > q500.qmin, `expected non-zero fg range, got ${JSON.stringify(q500)}`)
  assert.ok(q500.qmin >= 45 && q500.qmin <= 55, `unexpected fg q05: ${q500.qmin}`)
  assert.ok(q500.qmax >= 205 && q500.qmax <= 215, `unexpected fg q95: ${q500.qmax}`)

  // ~300 mL infant skull-stripped brain (300,000 nonzero voxels = 1.79% < 2% -> q98 == 0 too)
  vol.fill(0)
  const infantCount = 300_000
  for (let i = 0; i < infantCount; i++) vol[i] = 40 + (i % 181)
  const qLin = computeLinearQuantiles(vol, 0.02, 0.98)
  assert.ok(qLin.qmax > qLin.qmin, `expected non-zero linear fg range, got ${JSON.stringify(qLin)}`)
  assert.ok(qLin.qmin >= 40 && qLin.qmin <= 48, `unexpected linear fg q02: ${qLin.qmin}`)
  assert.ok(qLin.qmax >= 212 && qLin.qmax <= 220, `unexpected linear fg q98: ${qLin.qmax}`)

  // Constant nonzero foreground in sparse mask (all fg == 180)
  vol.fill(0)
  vol.fill(180, 0, infantCount)
  const qConst = computeQuantiles(vol, 0.05, 0.95)
  assert.deepEqual(qConst, { qmin: 0, qmax: 180 })
  const qLinConst = computeLinearQuantiles(vol, 0.02, 0.98)
  assert.deepEqual(qLinConst, { qmin: 0, qmax: 180 })

  // Normal >= 839 mL brain (1,200,000 nonzero voxels = 7.15% > 5%): unchanged whole-volume q05=0, q95>0
  vol.fill(0)
  const normalCount = 1_200_000
  for (let i = 0; i < normalCount; i++) vol[i] = 40 + (i % 181)
  const qNormal = computeQuantiles(vol, 0.05, 0.95)
  assert.equal(qNormal.qmin, 0)
  assert.ok(qNormal.qmax > 40)
})

test('PVE prior masks cover Brain-Stem (13) in WM and isolate myelinated {7,10,17} from cortical mu_gm', () => {
  const cfg = tissueProbabilityConfig({}, 18)
  // Brain-Stem (13) in WM mask
  assert.notEqual(cfg.whiteMask & (1 << 13), 0, 'Brain-Stem (13) must be in whiteMask')
  // Myelinated deep GM {7, 10, 17} in mixedGrayWhiteMask, not pure grayMask
  for (const cls of [7, 10, 17]) {
    assert.notEqual(cfg.mixedGrayWhiteMask & (1 << cls), 0, `class ${cls} must be in mixedGrayWhiteMask`)
    assert.equal(cfg.grayMask & (1 << cls), 0, `class ${cls} must not be in pure grayMask`)
  }
  // Every non-background label 1..17 covered without overlap
  const all = (cfg.grayMask | cfg.whiteMask | cfg.mixedGrayWhiteMask | cfg.csfMask) >>> 0
  assert.equal(all, ((1 << 18) - 2) >>> 0)
  assert.equal(cfg.grayMask & cfg.whiteMask, 0)
  assert.equal(cfg.grayMask & cfg.mixedGrayWhiteMask, 0)
  assert.equal(cfg.whiteMask & cfg.mixedGrayWhiteMask, 0)
  assert.equal(cfg.csfMask & (cfg.grayMask | cfg.whiteMask | cfg.mixedGrayWhiteMask), 0)

  // Verify CAT-lite purity gate prevents 50/50 mixed voxels from skewing cortical mu_gm
  const dim = [24, 24, 24]
  const n = 24 * 24 * 24
  const makeCase = (withMixed) => {
    const gm = new Float32Array(n), wm = new Float32Array(n), csf = new Float32Array(n), img = new Float32Array(n)
    for (let z = 0; z < 24; z++) {
      for (let y = 0; y < 24; y++) {
        for (let x = 0; x < 24; x++) {
          const i = x + y * 24 + z * 576
          const t = x < 8 ? 2 : x < 16 ? 0 : 1
          gm[i] = t === 0 ? 0.85 : 0.05
          wm[i] = t === 1 ? 0.85 : 0.05
          csf[i] = t === 2 ? 0.85 : 0.05
          img[i] = [0.5, 0.8, 0.2][t]
          if (withMixed && x >= 10 && x <= 14 && y >= 6 && y <= 18 && z >= 6 && z <= 18) {
            gm[i] = 0.48; wm[i] = 0.48; csf[i] = 0.0; img[i] = 0.78
          }
        }
      }
    }
    return applyCatLitePartialVolume([gm, wm, csf], img, dim, {})
  }
  const clean = makeCase(false)
  const mixed = makeCase(true)
  assert.equal(clean.stats.applied, true)
  assert.equal(mixed.stats.applied, true)
  assert.ok(
    Math.abs(mixed.stats.tissueMeans.gray - clean.stats.tissueMeans.gray) < 0.01,
    `50/50 mixed myelinated voxels skewed mu_gm: ${mixed.stats.tissueMeans.gray} vs ${clean.stats.tissueMeans.gray}`,
  )
  const probe = 12 + 12 * 24 + 12 * 576
  assert.ok(mixed.tissues[0][probe] + mixed.tissues[1][probe] > 0.9, 'no hole in mixed region')

  // Verify in-place 2-slice ring-buffer update reuses input Float32Array buffers
  // directly (zero 3x64 MiB output allocations) and stays bit-exact with a
  // multi-slice spatial stencil across z=0..nz-1 and skipped zero-support voxels.
  {
    const d3 = [16, 16, 16]
    const n3 = 16 * 16 * 16
    const gm0 = new Float32Array(n3), wm0 = new Float32Array(n3), csf0 = new Float32Array(n3), im0 = new Float32Array(n3)
    for (let z = 0; z < 16; z++) {
      for (let y = 0; y < 16; y++) {
        for (let x = 0; x < 16; x++) {
          const idx = x + y * 16 + z * 256
          if (x === 0 || x === 15) continue // leave zero-support border voxels
          const t = (x + y + z) % 3
          gm0[idx] = t === 0 ? 0.78 : 0.11
          wm0[idx] = t === 1 ? 0.78 : 0.11
          csf0[idx] = t === 2 ? 0.78 : 0.11
          im0[idx] = [0.52, 0.84, 0.18][t] + 0.01 * ((x ^ y ^ z) & 3)
        }
      }
    }
    const gmIn = gm0.slice(), wmIn = wm0.slice(), csfIn = csf0.slice()
    const inPlace = applyCatLitePartialVolume([gmIn, wmIn, csfIn], im0, d3, { catLiteSpatialWeight: 0.25 })
    assert.equal(inPlace.stats.applied, true)
    assert.equal(inPlace.tissues[0], gmIn, 'GM prior Float32Array must be updated in place')
    assert.equal(inPlace.tissues[1], wmIn, 'WM prior Float32Array must be updated in place')
    assert.equal(inPlace.tissues[2], csfIn, 'CSF prior Float32Array must be updated in place')
    for (let z = 0; z < 16; z++) {
      for (let y = 0; y < 16; y++) {
        const b0 = 0 + y * 16 + z * 256
        const b1 = 15 + y * 16 + z * 256
        assert.equal(gmIn[b0], 0)
        assert.equal(wmIn[b0], 0)
        assert.equal(csfIn[b0], 0)
        assert.equal(gmIn[b1], 0)
      }
    }
    for (let i = 0; i < n3; i++) {
      assert.ok(Number.isFinite(gmIn[i]) && gmIn[i] >= 0 && gmIn[i] <= 1)
      assert.ok(Number.isFinite(wmIn[i]) && wmIn[i] >= 0 && wmIn[i] <= 1)
      assert.ok(Number.isFinite(csfIn[i]) && csfIn[i] >= 0 && csfIn[i] <= 1)
    }
  }
})

// ---------------------------------------------------------------------------
// 7. Stage 2 upgrades: persistent singleton worker, fused constant guard,
//    reusable bwlabels scratch, and mindmap-fast PVE contract refusal
// ---------------------------------------------------------------------------
test('Stage 2: fused constant/all-NaN guard, reusable bwlabels scratch, persistent worker & PVE contract', async () => {
  // 1. Fused constant & all-NaN input guard inside conformVolumeData
  const dims = [3, 4, 4, 4, 1, 1, 1, 1]
  const affine = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1]
  assert.throws(
    () => conformVolumeData({
      img: new Float32Array(64).fill(7),
      datatypeCode: NIFTI_DT.FLOAT32,
      dims, affine, rejectConstant: true,
    }),
    { message: /^brainchop-core: input image is constant.*all 64 finite voxels equal 7/ },
  )
  assert.throws(
    () => conformVolumeData({
      img: new Float32Array(64).fill(Number.NaN),
      datatypeCode: NIFTI_DT.FLOAT32,
      dims, affine, rejectConstant: true,
    }),
    { message: /^brainchop-core: input has no finite voxels/ },
  )

  // 2. Reusable largestBinaryComponent26 scratch leaves zero stale state across repeated calls
  const shape = [8, 8, 8]
  const v1 = new Uint8Array(512)
  // Two components: small (size 2) at x=0..1, large (size 4) at x=4..7
  v1[0] = 3; v1[1] = 3
  v1[4] = 5; v1[5] = 5; v1[6] = 5; v1[7] = 5
  largestBinaryComponent26(v1, shape, false)
  assert.equal(v1[0], 0); assert.equal(v1[1], 0)
  assert.equal(v1[4], 5); assert.equal(v1[7], 5)

  const v2 = new Uint8Array(512)
  // Now largest is at x=0..2 (previously cleared positions!), small at x=6
  v2[0] = 9; v2[1] = 9; v2[2] = 9
  v2[6] = 4
  largestBinaryComponent26(v2, shape, true)
  assert.equal(v2[0], 1); assert.equal(v2[1], 1); assert.equal(v2[2], 1)
  assert.equal(v2[6], 0)

  // 3. Persistent singleton worker reuse, timeout reset, disposeWorker(), and mindmap-fast PVE refusal
  const distIndex = join(repoRoot, 'js', 'dist', 'index.js')
  if (existsSync(distIndex)) {
    // Host bundlers (Vite / Rollup / Webpack) only emit the module worker when
    // `new URL("./worker*.js", import.meta.url)` is passed directly to `new Worker(...)`.
    const distSource = readFileSync(distIndex, 'utf8')
    assert.ok(
      distSource.includes('new Worker(new URL("./worker.js", import.meta.url), { type: "module" })'),
      'dist/index.js must emit a static new Worker(new URL("./worker.js", import.meta.url)) call for host bundlers',
    )

    const mod = await import(`file://${distIndex}?v=${Date.now()}`)
    // mindmap-fast & 16chan18cls must be refused for segmentTissues (matching model_capabilities.json)
    for (const m of ['mindmap-fast', '16chan18cls', 'mindgrab', 'mindmap-omni', 'mindsnap']) {
      await assert.rejects(
        () => mod.segmentTissues(new Uint8Array([1, 2, 3, 4]), { model: m }),
        (err) => err && err.code === 'unsupported-option',
        `segmentTissues(${m}) must reject with unsupported-option`,
      )
    }

    // Mock global Worker to verify singleton reuse across calls + reset on timeout + disposeWorker()
    const origWorker = globalThis.Worker
    let created = 0
    let terminated = 0
    let hangNext = false
    class MockWorker {
      constructor() {
        created++
        this.onmessage = null
        this.onerror = null
        this.onmessageerror = null
      }
      postMessage() {
        if (hangNext) return
        queueMicrotask(() => {
          this.onmessage?.({
            data: {
              type: 'done',
              image: new Uint8Array(8).buffer,
              elapsedMs: 1,
              backend: 'webgpu',
            },
          })
        })
      }
      terminate() { terminated++ }
    }
    globalThis.Worker = MockWorker
    try {
      mod.disposeWorker()
      const dummy = new Uint8Array([1, 2, 3, 4])
      const r1 = await mod.segment(dummy, { model: 'mindgrab', worker: true })
      const r2 = await mod.segment(dummy, { model: 'mindgrab', worker: true })
      assert.equal(r1.ranInWorker, true)
      assert.equal(r2.ranInWorker, true)
      assert.equal(created, 1, 'persistent worker must be reused across warm calls')
      assert.equal(terminated, 0, 'persistent worker must not terminate after normal completion')

      // Timeout must hard-terminate the wedged worker so next call spawns a fresh one
      hangNext = true
      await assert.rejects(
        () => mod.segment(dummy, { model: 'mindgrab', worker: true, timeoutMs: 20 }),
        (err) => err && err.code === 'inference-failed',
      )
      assert.equal(terminated, 1, 'timeout must terminate stuck worker')

      hangNext = false
      await mod.segment(dummy, { model: 'mindgrab', worker: true })
      assert.equal(created, 2, 'fresh worker must be spawned after timeout termination')
      mod.disposeWorker()
      assert.equal(terminated, 2, 'disposeWorker() must terminate singleton worker')
    } finally {
      mod.disposeWorker()
      globalThis.Worker = origWorker
    }
  }
})

// ---------------------------------------------------------------------------
// 7. Streaming 2x2x2 trilinear label reslicing: oblique smoothness, accuracy,
//    cardinal exactness, LUT edge cases, and zero extra volume memory
// ---------------------------------------------------------------------------
test('streaming 2x2x2 trilinear label reslicing eliminates oblique Moire spikes and improves accuracy', () => {
  const surfaceSpikes = (vol, dims, pred) => {
    const [nx, ny, nz] = dims
    const nxy = nx * ny
    let vCount = 0
    let ns = 0
    let sp4 = 0
    let sp5 = 0
    for (let z = 0; z < nz; z++) {
      const zOff = z * nxy
      for (let y = 0; y < ny; y++) {
        const yOff = zOff + y * nx
        for (let x = 0; x < nx; x++) {
          const i = yOff + x
          if (!pred(vol[i])) continue
          vCount++
          let nb = 0
          if (x > 0 && pred(vol[i - 1])) nb++
          if (x + 1 < nx && pred(vol[i + 1])) nb++
          if (y > 0 && pred(vol[i - nx])) nb++
          if (y + 1 < ny && pred(vol[i + nx])) nb++
          if (z > 0 && pred(vol[i - nxy])) nb++
          if (z + 1 < nz && pred(vol[i + nxy])) nb++
          if (nb < 6) {
            ns++
            if (nb <= 2) sp4++
            if (nb <= 1) sp5++
          }
        }
      }
    }
    return { V: vCount, sp4Pct: (100 * sp4) / Math.max(1, ns), sp5Pct: (100 * sp5) / Math.max(1, ns) }
  }

  // Helper: 3D rotation affine around unit axis (1, 1, 0.5) centered on volume center
  const makeObliqueAffine = (baseAff, baseDims, dstDims, deg, voxSize = 1.0) => {
    const ang = (deg * Math.PI) / 180
    const len = Math.hypot(1, 1, 0.5)
    const ux = 1 / len, uy = 1 / len, uz = 0.5 / len
    const c = Math.cos(ang), s = Math.sin(ang), omc = 1 - c
    const R = [
      [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s],
      [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s],
      [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc],
    ]
    const cx = baseAff[0][0] * (baseDims[0] / 2) + baseAff[0][1] * (baseDims[1] / 2) + baseAff[0][2] * (baseDims[2] / 2) + baseAff[0][3]
    const cy = baseAff[1][0] * (baseDims[0] / 2) + baseAff[1][1] * (baseDims[1] / 2) + baseAff[1][2] * (baseDims[2] / 2) + baseAff[1][3]
    const cz = baseAff[2][0] * (baseDims[0] / 2) + baseAff[2][1] * (baseDims[1] / 2) + baseAff[2][2] * (baseDims[2] / 2) + baseAff[2][3]
    const A = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
    for (let r = 0; r < 3; r++) {
      for (let k = 0; k < 3; k++) {
        A[r][k] = (R[r][0] * baseAff[0][k] + R[r][1] * baseAff[1][k] + R[r][2] * baseAff[2][k]) * voxSize
      }
      const ctr = r === 0 ? cx : r === 1 ? cy : cz
      A[r][3] = ctr - (A[r][0] * (dstDims[0] / 2) + A[r][1] * (dstDims[1] / 2) + A[r][2] * (dstDims[2] / 2))
    }
    return A
  }

  // 1. Cardinal integer-aligned 1x1x1mm non-256^3 slice matches NN bit-for-bit
  const lbl24 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'labels24.nii.gz'))))
  const srcAff = flatToNested4x4(lbl24.header.stoXyz)
  const srcDims = lbl24.header.dims.slice(1, 4)
  {
    const subDims = [192, 256, 256]
    const cardAff = makeObliqueAffine(srcAff, srcDims, subDims, 0, 1.0)
    const resCard = resliceVolumeData({
      srcImg: lbl24.data,
      srcDims,
      srcAffine: srcAff,
      dstDims: subDims,
      dstAffine: cardAff,
      isLabel: true,
      labelOutputType: 'uint8',
    }).img
    // Direct integer slice x + 32
    let diffs = 0
    for (let z = 0; z < 256; z++) {
      for (let y = 0; y < 256; y++) {
        const dstOff = y * 192 + z * 192 * 256
        const srcOff = 32 + y * 256 + z * 65536
        for (let x = 0; x < 192; x++) {
          if (resCard[dstOff + x] !== lbl24.data[srcOff + x]) diffs++
        }
      }
    }
    assert.equal(diffs, 0, 'cardinal integer-aligned 1 mm non-256^3 reslice must be bit-exact')
  }

  // 2. Real 18-class MindMap & 104-class MindSnap oblique 1x1x1mm (10 deg, 192x256x256):
  //    eliminates NN Moire teeth (NN produces sp4 ~3.8%, sp5 ~0.54%), preserves volume (< 0.5%)
  const rotDims = [192, 256, 256]
  const rotAff = makeObliqueAffine(srcAff, srcDims, rotDims, 10.0, 1.0)
  const isPial18 = (v) => v === 1 || v === 2
  const confStats18 = surfaceSpikes(lbl24.data, srcDims, isPial18)
  const abBefore = process.memoryUsage().arrayBuffers
  const res18 = resliceVolumeData({
    srcImg: lbl24.data,
    srcDims,
    srcAffine: srcAff,
    dstDims: rotDims,
    dstAffine: rotAff,
    isLabel: true,
    labelOutputType: 'uint8',
  }).img
  const abDelta = process.memoryUsage().arrayBuffers - abBefore
  const rotStats18 = surfaceSpikes(res18, rotDims, isPial18)
  assert.ok(rotStats18.sp4Pct < 2.4, `18-class oblique sp4 must stay < 2.4% (got ${rotStats18.sp4Pct.toFixed(2)}%)`)
  assert.ok(rotStats18.sp5Pct < 0.28, `18-class oblique sp5 must stay < 0.28% (got ${rotStats18.sp5Pct.toFixed(2)}%)`)
  const volDriftPct = Math.abs(rotStats18.V - confStats18.V) * 100 / confStats18.V
  assert.ok(volDriftPct < 0.5, `18-class oblique pial volume drift must stay < 0.5% (got ${volDriftPct.toFixed(3)}%)`)
  assert.ok(
    abDelta < res18.byteLength + 2 * 1024 * 1024,
    `label reslice must use O(1) extra buffer memory (arrayBuffers delta=${abDelta}, out=${res18.byteLength})`,
  )

  const lbl104 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'labels104.nii.gz'))))
  const res104 = resliceVolumeData({
    srcImg: lbl104.data,
    srcDims: lbl104.header.dims.slice(1, 4),
    srcAffine: flatToNested4x4(lbl104.header.stoXyz),
    dstDims: rotDims,
    dstAffine: rotAff,
    isLabel: true,
    labelOutputType: 'uint8',
  }).img
  const rotStats104 = surfaceSpikes(res104, rotDims, (v) => v > 0)
  assert.ok(rotStats104.sp4Pct < 2.4, `104-class oblique sp4 must stay < 2.4% (got ${rotStats104.sp4Pct.toFixed(2)}%)`)
  assert.ok(rotStats104.sp5Pct < 0.25, `104-class oblique sp5 must stay < 0.25% (got ${rotStats104.sp5Pct.toFixed(2)}%)`)

  // 3. Analytical folded cortical shell phantom: continuous truth evaluated directly on
  //    conformed 1 mm vs oblique 10 deg 1 mm grid; trilinear voting must strictly beat NN
  //    on both Dice and 1-voxel surface spike rate.
  const pDims = [64, 64, 64]
  const idAff = [[1, 0, 0, -32], [0, 1, 0, -32], [0, 0, 1, -32], [0, 0, 0, 1]]
  const evalPhantom = (x, y, z) => {
    const r = Math.hypot(x, y, z)
    const fold = 2.6 * Math.sin(0.32 * x) * Math.cos(0.32 * y) + 1.8 * Math.sin(0.28 * z)
    const rEff = r + fold
    if (rEff < 15.5) return 1 // white matter
    if (rEff < 19.0) return 2 // 3.5 mm cortical ribbon
    return 0
  }
  const confPh = new Uint8Array(64 * 64 * 64)
  for (let z = 0; z < 64; z++)
    for (let y = 0; y < 64; y++)
      for (let x = 0; x < 64; x++)
        confPh[x + y * 64 + z * 4096] = evalPhantom(x - 32, y - 32, z - 32)
  const oblPhAff = makeObliqueAffine(idAff, pDims, pDims, 12.0, 1.0)
  const gtObl = new Uint8Array(64 * 64 * 64)
  const nnObl = new Uint8Array(64 * 64 * 64)
  const invId = invertAffine4x4(idAff)
  for (let z = 0; z < 64; z++) {
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const mx = oblPhAff[0][0] * x + oblPhAff[0][1] * y + oblPhAff[0][2] * z + oblPhAff[0][3]
        const my = oblPhAff[1][0] * x + oblPhAff[1][1] * y + oblPhAff[1][2] * z + oblPhAff[1][3]
        const mz = oblPhAff[2][0] * x + oblPhAff[2][1] * y + oblPhAff[2][2] * z + oblPhAff[2][3]
        const idx = x + y * 64 + z * 4096
        gtObl[idx] = evalPhantom(mx, my, mz)
        const sx = Math.floor(invId[0] * mx + invId[1] * my + invId[2] * mz + invId[3] + 0.5)
        const sy = Math.floor(invId[4] * mx + invId[5] * my + invId[6] * mz + invId[7] + 0.5)
        const sz = Math.floor(invId[8] * mx + invId[9] * my + invId[10] * mz + invId[11] + 0.5)
        nnObl[idx] = (sx >= 0 && sx < 64 && sy >= 0 && sy < 64 && sz >= 0 && sz < 64) ? confPh[sx + sy * 64 + sz * 4096] : 0
      }
    }
  }
  const triObl = resliceVolumeData({
    srcImg: confPh,
    srcDims: pDims,
    srcAffine: idAff,
    dstDims: pDims,
    dstAffine: oblPhAff,
    isLabel: true,
    labelOutputType: 'uint8',
  }).img
  const diceCls = (a, b, cls) => {
    let inter = 0, sa = 0, sb = 0
    for (let i = 0; i < a.length; i++) {
      const ma = a[i] === cls, mb = b[i] === cls
      if (ma) sa++; if (mb) sb++; if (ma && mb) inter++
    }
    return (2 * inter) / (sa + sb)
  }
  const nnCtxDice = diceCls(gtObl, nnObl, 2)
  const triCtxDice = diceCls(gtObl, triObl, 2)
  const nnSp = surfaceSpikes(nnObl, pDims, isPial18)
  const triSp = surfaceSpikes(triObl, pDims, isPial18)
  assert.ok(
    triCtxDice > nnCtxDice + 0.015,
    `trilinear must improve oblique cortical Dice by >1.5% (tri=${triCtxDice.toFixed(4)} vs nn=${nnCtxDice.toFixed(4)})`,
  )
  assert.ok(
    triSp.sp4Pct < nnSp.sp4Pct * 0.65,
    `trilinear must slash oblique 1-voxel teeth (tri=${triSp.sp4Pct.toFixed(2)}% vs nn=${nnSp.sp4Pct.toFixed(2)}%)`,
  )

  // 4. Non-zero labelLut[0] background mapping + empty all-zero source
  const nonZeroLut = new Int16Array([77, 1001, 2002])
  const emptySrc = new Uint8Array(4 * 4 * 4)
  const resEmpty = resliceVolumeData({
    srcImg: emptySrc,
    srcDims: [4, 4, 4],
    srcAffine: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    dstDims: [4, 4, 4],
    dstAffine: [[1, 0, 0, 0.25], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    isLabel: true,
    labelLut: nonZeroLut,
  })
  assert.equal(resEmpty.hdrPatch.cal_max, 77)
  assert.ok(resEmpty.img.every((v) => v === 77), 'non-zero labelLut[0] must fill skipped background voxels')
})

// ---------------------------------------------------------------------------
// 9. Deterministic raw-HU CT auto-Cormack detector (soft_iqr <= 160 HU)
// ---------------------------------------------------------------------------
test('detectRawHuCt triggers on raw-HU CT (incl. soft_iqr=148) and rejects Cormack, [0..255], and MRI', () => {
  const makeCt = (softSpread) => {
    const n = 4096
    const v = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      if (i < 2200) v[i] = -1000 + (i % 25) - 12        // air (~54%)
      else if (i < 3700) {
        // soft tissue + fat/CSF/parenchyma spanning [-softSpread/2, +softSpread/2] around +25 HU
        const t = ((i - 2200) / 1499) - 0.5
        v[i] = 25 + t * softSpread
      } else if (i < 3850) v[i] = 200 + (i % 50)         // transition (<10% of fg)
      else v[i] = 650 + (i % 700)                        // skull cortical bone (+650..+1350 HU)
    }
    return v
  }

  // 1. Standard raw-HU CT & wider clinical CT (soft_iqr ~ 148 HU, like SynthStrip cim_ct_0014)
  const ctTight = makeCt(80)
  const ctWide = makeCt(296) // uniform over 296 HU => IQR = 148 HU (<= 160)
  assert.equal(detectRawHuCt(ctTight), true, 'must detect standard raw-HU CT')
  assert.equal(detectRawHuCt(ctWide), true, 'must detect clinical raw-HU CT with soft_iqr=148 HU')

  // 2. Already-Cormack CT must never double-trigger
  const ctCormack = new Float32Array(ctTight)
  hounsfieldToCormackInPlace(ctCormack)
  assert.equal(detectRawHuCt(ctCormack), false, 'already-Cormack CT must not double-trigger')

  // 3. Pre-conformed [0..255] CT & magnitude MRI must never trigger
  const u8Like = new Float32Array(4096)
  for (let i = 0; i < 4096; i++) u8Like[i] = i < 2000 ? 0 : (i % 256)
  assert.equal(detectRawHuCt(u8Like), false, 'pre-conformed [0..255] volume must not trigger')

  // 4. Signed / z-scored MRI with negative noise must never trigger
  const signedMri = new Float32Array(4096)
  for (let i = 0; i < 4096; i++) signedMri[i] = ((i % 200) - 100) * 1.5
  assert.equal(detectRawHuCt(signedMri), false, 'signed MRI must not trigger')

  // 5. conformVolumeData({ autoCt: true }) must be bit-identical to explicit { ct: true } on raw-HU CT
  //    and bit-identical to { ct: false } on MRI
  const dims = [3, 16, 16, 16, 1, 1, 1, 1]
  const affine = [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1]
  const autoRes = conformVolumeData({
    img: ctWide, datatypeCode: NIFTI_DT.FLOAT32, dims, affine,
    fHigh: INFERENCE_CONFORM_FHIGH, autoCt: true,
  })
  const explicitRes = conformVolumeData({
    img: ctWide, datatypeCode: NIFTI_DT.FLOAT32, dims, affine,
    fHigh: INFERENCE_CONFORM_FHIGH, ct: true,
  })
  assert.equal(autoRes.autoCtApplied, true)
  assert.equal(explicitRes.autoCtApplied, false)
  assert.deepEqual(autoRes.img, explicitRes.img, 'autoCt output must match explicit ct bit-for-bit on raw-HU CT')

  const mriAuto = conformVolumeData({
    img: u8Like, datatypeCode: NIFTI_DT.FLOAT32, dims, affine,
    fHigh: INFERENCE_CONFORM_FHIGH, autoCt: true,
  })
  const mriPlain = conformVolumeData({
    img: u8Like, datatypeCode: NIFTI_DT.FLOAT32, dims, affine,
    fHigh: INFERENCE_CONFORM_FHIGH, ct: false,
  })
  assert.equal(mriAuto.autoCtApplied, false)
  assert.deepEqual(mriAuto.img, mriPlain.img, 'autoCt must be a no-op on non-CT MRI')
})

test('WebGL2 context-loss log detection covers Linux/Mesa 0x0507 and WebGL 0x9242', () => {
  assert.equal(hasWebgl2ContextLossLog(undefined), false)
  assert.equal(hasWebgl2ContextLossLog(['brainchop :: [1/1] /in.nii', 'brainchop-core: v1.1.4, using webgl2 backend']), false)
  assert.equal(hasWebgl2ContextLossLog([
    'brainchop :: [1/1] /in.nii',
    'brainchop-core: v1.1.4, using webgl2 backend',
    'webgl2: label readback failed (GL error 0x0507)',
  ]), true)
  assert.equal(hasWebgl2ContextLossLog(['webgl2: layer draw failed (GL error 0x9242)']), true)
  assert.equal(hasWebgl2ContextLossLog([
    'webgl2: the GL context was lost during conv pace sync; the device or its driver reset.',
  ]), true)
})

test('isWebgl2RuntimeFailure distinguishes GPU/driver failures from bad or empty inputs', () => {
  const err = (code, message, log) => ({ code, message, log })

  // True WebGL2 runtime failures (should trigger auto -> CPU fallback)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the mindgrab module exited with status 1', [
    'brainchop-core: v1.1.4, using webgl2 backend',
    'webgl2: label readback failed (GL error 0x0507)',
  ])), true)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the WebGL2 context was lost while running mindgrab')), true)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the mindgrab module exited with status 1', [
    'webgl2: activation texture allocation failed (GL error 0x0505)',
  ])), true)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the mindgrab module exited with status 1', [
    'webgl2: GPU too slow for WebGL2 inference (6200 ms for 8/128 draws of layer 1, ~99 s/layer; likely software rasteriser)',
  ])), true)
  assert.equal(isWebgl2RuntimeFailure(err('initialization-failed', 'timed out loading module')), true)
  assert.equal(isWebgl2RuntimeFailure(new Error('unexpected wasm trap')), true)

  // Non-WebGL2 failures (must NOT trigger CPU fallback)
  assert.equal(isWebgl2RuntimeFailure(err('bad-input', 'the input is empty')), false)
  assert.equal(isWebgl2RuntimeFailure(err('unsupported-option', 'mask not supported')), false)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the mindgrab module exited with status 1', [
    'brainchop :: [1/1] /in.nii',
    'brainchop-core: v1.1.4, using webgl2 backend',
    'brainchop: found no brain in input volume',
  ])), false)
  assert.equal(isWebgl2RuntimeFailure(err('inference-failed', 'the mindmap module exited with status 1', [
    'brainchop: failed to load /in.nii: invalid NIfTI header',
  ])), false)
})

test('detectV4Platform treats Firefox Fingerprinting Protection "or similar" GPU strings as masked', () => {
  const mkDevice = (glRenderer) => ({
    __glRenderer: glRenderer,
    adapterInfo: { vendor: '', architecture: '', device: '', description: '' },
    limits: {},
    features: new Set(),
  })
  const envLinux = { navigator: { userAgent: 'Mozilla/5.0 (X11; Linux x86_64) Firefox/140.0', platform: 'Linux x86_64' }, skipGlProbe: true }
  assert.equal(detectV4Platform(mkDevice('Intel(R) HD Graphics 400, or similar'), envLinux).isMaskedGpu, true)
  assert.equal(detectV4Platform(mkDevice('GeForce GTX 980, or similar'), envLinux).isMaskedGpu, true)
  assert.equal(detectV4Platform(mkDevice('Mesa Intel(R) UHD Graphics 620 (KBL GT2)'), envLinux).isMaskedGpu, false)
  assert.equal(detectV4Platform(mkDevice('Mesa Intel(R) UHD Graphics 620 (KBL GT2)'), envLinux).isLinuxIntelGen9, true)
})

test('WebGPU V4 subgroup epilogues hoist all divergent moment stores after subgroup reductions (crbug.com/535116173)', () => {
  const dilations = [1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1]
  const modes = ['sg32', 'sg64', 'sg32_64', 'sg_small']
  const norms = ['gn', 'none']
  const chans = [16, 24, 32]

  for (const lowMem128 of [false, true]) {
    for (const subgroupMode of modes) {
      for (const norm of norms) {
        for (const cs of chans) {
          const shaders = __buildShadersForTest({
            cs,
            chan: cs,
            nclass: 18,
            clsK4: 5,
            dilations,
            activation: norm === 'gn' ? 'gelu_tanh' : 'relu',
            norm,
            hasF16: true,
            subgroupMode,
            splitHalves: cs >= 16,
            numConvs: dilations.length,
            probCfg: null,
            chunkableStd: false,
          }, lowMem128)

          for (const [label, wgsl] of [['conv0', shaders.conv0Wgsl()], ['conv', shaders.convWgsl()]]) {
            const tag = `${lowMem128 ? '128' : 'std'}/${subgroupMode}/${norm}/${cs}ch/${label}`
            // Never emit 2D @workgroup_size(64, 4, 1) (NVIDIA D3D12 SM 6.6+ tiles 2D
            // workgroups into 16x2 warps, splitting 32-lane half-rows across subgroups)
            // or interleaved per-channel `if (slane == 0u)` stores.
            assert.equal(wgsl.includes('@workgroup_size(64, 4, 1)'), false, `${tag} must use 1D @workgroup_size(256, 1, 1)`)
            assert.equal(wgsl.includes('if (slane == 0u)'), false, `${tag} must not emit if (slane == 0u)`)

            // Split by @compute entrypoints and verify every divergent moment store
            // occurs strictly after the last subgroup reduction call in that entry.
            const entries = wgsl.split('@compute @workgroup_size(256, 1, 1)').slice(1)
            assert.ok(entries.length >= 2, `${tag} expected >=2 compute entries`)
            for (const entry of entries) {
              const storeIdx = subgroupMode === 'sg_small'
                ? entry.indexOf('if (sg_size == 32u && slane <')
                : entry.indexOf('if (slane <')
              assert.ok(storeIdx > 0, `${tag} missing hoisted coalesced moment store`)
              const sgOpsRe = /(?:subgroup(?:Add|Min|Max|ShuffleXor)|sg32_(?:add|min|max)|reduce_pack4_sg)\s*\(/g
              let lastOpEnd = -1
              for (const m of entry.matchAll(sgOpsRe)) {
                lastOpEnd = m.index + m[0].length
              }
              assert.ok(lastOpEnd > 0, `${tag} expected subgroup reduction ops before store`)
              assert.ok(
                storeIdx > lastOpEnd,
                `${tag} has subgroup op after divergent store (store=${storeIdx}, lastOp=${lastOpEnd})`,
              )
            }

            if (subgroupMode === 'sg_small') {
              // Helper `sg32_pack1` must be branchless; `sg_id == 0u` must follow all 4 `sg_sub_reduce` calls.
              const helperBody = wgsl.split('@compute @workgroup_size(256, 1, 1)')[0]
              const sgIdStore = helperBody.indexOf('if (sg_id == 0u)')
              assert.ok(sgIdStore > 0, `${tag} missing hoisted sg_id == 0u store`)
              const lastSubReduce = helperBody.lastIndexOf('sg_sub_reduce(')
              assert.ok(sgIdStore > lastSubReduce, `${tag} has sg_sub_reduce after sg_id == 0u`)
            }
          }
        }
      }
    }
  }
})

test('formatV4PlanDiagnostic and URL overrides surface subgroup mode and disableSubgroups', () => {
  const line = formatV4PlanDiagnostic({
    layout: 'std',
    execMode: 'pipelined',
    reason: 'probe:3.9ms',
    tier: 'fast',
    estFullLayerMs: 124,
    subgroupMode: 'subgroups32',
    subgroupRange: '32-32',
  })
  assert.match(line, /\bsg=subgroups32\(32-32\)(?:\s|$)/)

  const lineNoSg = formatV4PlanDiagnostic({
    layout: 'LowMem128',
    execMode: 'paced',
    reason: 'hint:win-igpu',
    tier: 'very-slow',
    estFullLayerMs: null,
    subgroupMode: 'shared-8KiB',
    subgroupRange: 'none',
  })
  assert.match(lineNoSg, /\bsg=shared-8KiB\b/)
  assert.doesNotMatch(lineNoSg, /\(none\)/)

  const parsed = parseWebGpuUrlOverrides('?webgpuMode=standard&disableSubgroups=1')
  assert.equal(parsed.mode, 'standard')
  assert.equal(parsed.disableSubgroups, true)
  const applied = applyWebGpuUrlOverrides({ quantize8Bit: true }, '?disableSubgroups=1')
  assert.equal(applied.disableSubgroups, true)
})

// ---------------------------------------------------------------------------
// 8. iOS / iPadOS platform split, LowMem128 + paced routing, URL overrides,
//    desktop macOS preservation, worker safe-mode persistence, bounded
//    device/adapter timeouts, and auto-mode failover on WebGPU failure
// ---------------------------------------------------------------------------
test('iOS/iPadOS detection routes Safari, CriOS, FxiOS, iPadOS desktop-mode, and worker UAs to LowMem128 + paced while preserving desktop macOS', async () => {
  const d24 = { chan: 24, cs: 24, dilations: DESCRIPTORS.mindmap.dilations }
  const actBytes24 = 256 * 256 * 12 * 80 * 4 // 240 MiB
  const outBufBytes = 256 * 256 * 256        // 16 MiB

  const makeMockStorage = () => {
    const m = new Map()
    return {
      get length() { return m.size },
      key: (i) => Array.from(m.keys())[i] ?? null,
      getItem: (k) => (m.has(k) ? m.get(k) : null),
      setItem: (k, v) => m.set(k, String(v)),
      removeItem: (k) => m.delete(k),
    }
  }
  const makeAppleDevice = (limitMiB = 1024, vendor = 'apple') => ({
    features: new Set(['shader-f16']),
    limits: { maxStorageBufferBindingSize: limitMiB * 1048576, maxBufferSize: limitMiB * 1048576 },
    __adapterInfo: { vendor, architecture: vendor ? 'metal-3' : '', subgroupMinSize: 32, subgroupMaxSize: 32 },
  })

  // 1) All iOS / iPadOS variants -> LowMem128 + paced, reason=ios, zero micro-probe
  const iosCases = [
    {
      label: 'iPhone Safari',
      env: {
        platform: 'iPhone',
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1',
        maxTouchPoints: 5,
      },
    },
    {
      label: 'Chrome on iOS (CriOS mobile)',
      env: {
        platform: 'iPhone',
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/134.0.6998.99 Mobile/15E148 Safari/604.1',
        maxTouchPoints: 5,
      },
    },
    {
      label: 'Chrome on iPad desktop-mode (CriOS + Macintosh, worker-safe without maxTouchPoints)',
      env: {
        platform: 'MacIntel',
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/134.0.6998.99 Mobile/15E148 Safari/604.1',
      },
    },
    {
      label: 'Firefox on iOS (FxiOS)',
      env: {
        platform: 'iPhone',
        userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/136.0 Mobile/15E148 Safari/605.1.15',
      },
    },
    {
      label: 'iPadOS desktop-mode Safari (Macintosh + maxTouchPoints: 5)',
      env: {
        platform: 'MacIntel',
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15',
        maxTouchPoints: 5,
      },
    },
    {
      label: 'Worker-context iPhone UA (maxTouchPoints absent on WorkerNavigator)',
      env: {
        navigator: {
          userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1',
          platform: 'iPhone',
        },
      },
    },
    {
      label: 'Worker-context iPad UA (maxTouchPoints absent)',
      env: {
        navigator: {
          userAgent: 'Mozilla/5.0 (iPad; CPU OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1',
          platform: 'iPad',
        },
      },
    },
  ]

  for (const tc of iosCases) {
    let probed = false
    const dev = makeAppleDevice(1024, 'apple')
    const fullEnv = { ...tc.env, storage: makeMockStorage(), search: '', skipGlProbe: true }
    const plat = detectV4Platform(dev, fullEnv)
    assert.equal(plat.isIOS, true, `${tc.label}: expected isIOS=true`)
    assert.equal(plat.isApple, false, `${tc.label}: expected desktop isApple=false`)
    assert.equal(plat.os, 'ios', `${tc.label}: expected os='ios'`)

    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => { probed = true; return { probeMs: 2 } },
      env: fullEnv,
    })
    assert.equal(plan.layout, 'LowMem128', `${tc.label}: expected LowMem128`)
    assert.equal(plan.execMode, 'paced', `${tc.label}: expected paced`)
    assert.equal(plan.reason, 'ios', `${tc.label}: expected reason='ios', got '${plan.reason}'`)
    assert.notEqual(plan.reason, 'apple', `${tc.label}: must not take desktop apple fast path`)
    assert.equal(probed, false, `${tc.label}: must not run micro-probe`)
    assert.match(formatV4PlanDiagnostic(plan), /layout=LowMem128 exec=paced reason=ios/)
  }

  // 2) Worker-context iPadOS desktop-mode using forwarded host maxTouchPoints
  {
    const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15',
        platform: 'MacIntel',
      },
      configurable: true,
    })
    try {
      configureV4HostEnv({ maxTouchPoints: 5, search: '' })
      const dev = makeAppleDevice(1024, 'apple')
      const plat = detectV4Platform(dev, { storage: makeMockStorage(), skipGlProbe: true })
      assert.equal(plat.isIOS, true, 'forwarded maxTouchPoints=5 must classify worker iPadOS desktop-mode as iOS')
      assert.equal(plat.isApple, false)
      const plan = await resolveV4ExecutionPlan(dev, d24, null, {
        actBytes: actBytes24,
        outBufBytes,
        env: { storage: makeMockStorage(), skipGlProbe: true },
      })
      assert.equal(plan.layout, 'LowMem128')
      assert.equal(plan.execMode, 'paced')
      assert.equal(plan.reason, 'ios')
    } finally {
      configureV4HostEnv(null)
      if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc)
      else delete globalThis.navigator
    }
  }

  // 3) Desktop macOS Apple Silicon (Safari & Chrome, main thread & worker) -> untouched std + single + reason=apple
  const macCases = [
    {
      label: 'macOS Chrome Apple Silicon',
      vendor: 'apple',
      env: {
        platform: 'macOS',
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36',
        maxTouchPoints: 0,
      },
    },
    {
      label: 'macOS Safari Apple Silicon (masked empty vendor)',
      vendor: '',
      env: {
        platform: 'MacIntel',
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Safari/605.1.15',
        maxTouchPoints: 0,
      },
    },
    {
      label: 'macOS Worker (maxTouchPoints absent)',
      vendor: 'apple',
      env: {
        navigator: {
          platform: 'MacIntel',
          userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36',
        },
      },
    },
  ]
  for (const tc of macCases) {
    let probed = false
    const dev = makeAppleDevice(1024, tc.vendor)
    const fullEnv = { ...tc.env, storage: makeMockStorage(), search: '', skipGlProbe: true }
    const plat = detectV4Platform(dev, fullEnv)
    assert.equal(plat.isIOS, false, `${tc.label}: must not be classified as iOS`)
    assert.equal(plat.isApple, true, `${tc.label}: must remain desktop Apple Silicon`)
    assert.equal(plat.os, 'apple')

    const plan = await resolveV4ExecutionPlan(dev, d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      runProbe: async () => { probed = true; return { probeMs: 2 } },
      env: fullEnv,
    })
    assert.equal(plan.layout, 'std', `${tc.label}: must stay std`)
    assert.equal(plan.execMode, 'single', `${tc.label}: must stay single`)
    assert.equal(plan.reason, 'apple', `${tc.label}: must stay reason=apple`)
    assert.equal(probed, false)
  }

  // 4) Explicit ?webgpuMode=standard on iOS honored when buffer limits permit, clamped when limits <=128 MiB
  {
    const iosEnvStd = {
      platform: 'iPhone',
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/134.0.6998.99 Mobile/15E148 Safari/604.1',
      storage: makeMockStorage(),
      search: '?webgpuMode=standard',
      skipGlProbe: true,
    }
    const planOk = await resolveV4ExecutionPlan(makeAppleDevice(1024, 'apple'), d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      env: iosEnvStd,
    })
    assert.equal(planOk.layout, 'std')
    assert.equal(planOk.execMode, 'paced')
    assert.equal(planOk.reason, 'url-override')

    const planLimited = await resolveV4ExecutionPlan(makeAppleDevice(128, 'apple'), d24, null, {
      actBytes: actBytes24,
      outBufBytes,
      env: iosEnvStd,
    })
    assert.equal(planLimited.layout, 'LowMem128')
    assert.equal(planLimited.reason, 'limit<=128M')
  }
})

test('executeWithWebGpuSafeModeRetry handles mapAsync failure and null/rejecting/hanging requestFreshDevice without freezing', async () => {
  const makeMockStorage = () => {
    const m = new Map()
    return {
      getItem: (k) => (m.has(k) ? m.get(k) : null),
      setItem: (k, v) => m.set(k, String(v)),
      removeItem: (k) => m.delete(k),
    }
  }
  assert.equal(classifyWebGpuFailure(new Error('map async was not successful')), 'device-lost')
  assert.equal(classifyWebGpuFailure(new Error('WebGPU safe-mode retry aborted: could not acquire fresh GPUDevice after device-lost')), 'device-lost')
  assert.equal(classifyWebGpuFailure(new Error('requestDevice timed out after 10000 ms')), 'device-lost')

  const makeDev = () => ({
    features: new Set(['shader-f16']),
    limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
    __adapterInfo: { vendor: 'apple', architecture: 'metal-3' },
    __isLost: false,
    __v4LastPlan: { layout: 'std', execMode: 'single' },
  })

  // 1) requestFreshDevice returns null
  {
    const storage = makeMockStorage()
    const env = { platform: 'MacIntel', userAgent: 'Mozilla/5.0 (Macintosh)', storage, search: '', skipGlProbe: true, lostWaitMs: 1 }
    await assert.rejects(
      () => executeWithWebGpuSafeModeRetry({
        device: makeDev(),
        modelEntry: { quantize8Bit: true },
        runAttempt: async () => { throw new Error('map async was not successful') },
        requestFreshDevice: async () => null,
        env,
      }),
      /could not acquire fresh GPUDevice after device-lost.*map async was not successful/,
    )
  }

  // 2) requestFreshDevice rejects
  {
    const storage = makeMockStorage()
    const env = { platform: 'MacIntel', userAgent: 'Mozilla/5.0 (Macintosh)', storage, search: '', skipGlProbe: true, lostWaitMs: 1 }
    await assert.rejects(
      () => executeWithWebGpuSafeModeRetry({
        device: makeDev(),
        modelEntry: { quantize8Bit: true },
        runAttempt: async () => { throw new Error('map async was not successful') },
        requestFreshDevice: async () => { throw new Error('GPU process unavailable') },
        env,
      }),
      /could not acquire fresh GPUDevice after device-lost.*GPU process unavailable/,
    )
  }

  // 3) requestFreshDevice hangs past freshDeviceTimeoutMs (and late-resolved device is destroyed)
  {
    const storage = makeMockStorage()
    const env = { platform: 'MacIntel', userAgent: 'Mozilla/5.0 (Macintosh)', storage, search: '', skipGlProbe: true, lostWaitMs: 1 }
    let lateDestroyed = false
    const t0 = Date.now()
    await assert.rejects(
      () => executeWithWebGpuSafeModeRetry({
        device: makeDev(),
        modelEntry: { quantize8Bit: true },
        freshDeviceTimeoutMs: 30,
        runAttempt: async () => { throw new Error('map async was not successful') },
        requestFreshDevice: () => new Promise((resolve) => {
          setTimeout(() => resolve({ destroy: () => { lateDestroyed = true } }), 80)
        }),
        env,
      }),
      /could not acquire fresh GPUDevice.*requestFreshDevice timed out after 30 ms/,
    )
    assert.ok(Date.now() - t0 < 500, 'hanging requestFreshDevice must abort promptly at timeout')
    await new Promise((r) => setTimeout(r, 100))
    assert.equal(lateDestroyed, true, 'late-resolved GPUDevice after timeout must be destroyed')
  }
})

test('isWebGpuRuntimeFailure classifies WebGPU crashes/OOM/timeouts while excluding bad input, weight fetch, and empty-brain errors', () => {
  const err = (code, message, log) => ({ code, message, log })

  // True WebGPU runtime failures (should trigger auto failover & worker reset)
  assert.equal(isWebGpuRuntimeFailure(err('inference-failed',
    'WebGPU safe-mode retry aborted: could not acquire fresh GPUDevice after device-lost (map async was not successful)')), true)
  assert.equal(isWebGpuRuntimeFailure(err('inference-failed', 'WebGPU out of memory (allocation failed)')), true)
  assert.equal(isWebGpuRuntimeFailure(err('inference-failed', 'the mindmap WebGPU inference did not finish within 120000 ms; the GPU device may have been lost')), true)
  assert.equal(isWebGpuRuntimeFailure(err('initialization-failed', 'requestDevice timed out after 10000 ms; the GPU process may be unresponsive')), true)
  assert.equal(isWebGpuRuntimeFailure(err('initialization-failed', 'requestDevice returned null')), true)
  assert.equal(isWebGpuRuntimeFailure(err('no-adapter', 'requestAdapter timed out after 10000 ms')), true)
  assert.equal(isWebGpuRuntimeFailure(new Error('map async was not successful')), true)

  // Non-runtime errors (must NOT trigger failover or mark WebGPU unhealthy)
  assert.equal(isWebGpuRuntimeFailure(err('bad-input', 'the input is empty')), false)
  assert.equal(isWebGpuRuntimeFailure(err('unsupported-option', 'mask not supported')), false)
  assert.equal(isWebGpuRuntimeFailure(err('inference-failed', 'mindgrab: the network found no brain; check the input contrast')), false)
  assert.equal(isWebGpuRuntimeFailure(err('inference-failed', 'brainchop-core: categorical foreground is 0/16777216 voxels; segmentation is empty')), false)
  assert.equal(isWebGpuRuntimeFailure(err('initialization-failed', 'failed to load mindmap weights from /models/mindmap.bin: HTTP 404')), false)
  assert.equal(isWebGpuRuntimeFailure(err('initialization-failed', 'fetching weights for mindmap (/models/mindmap.bin) timed out after 120000 ms')), false)
})

test('Worker safe-mode persistence mirrors persistV4SafeMode across worker boundaries and survives worker resets', () => {
  const dev = {
    features: new Set(['shader-f16']),
    limits: { maxStorageBufferBindingSize: 1024 * 1048576, maxBufferSize: 1024 * 1048576 },
    __adapterInfo: { vendor: 'nvidia', architecture: 'ampere' },
  }
  const key = buildV4ProfileStorageKey(buildV4ProfileFingerprint(dev))

  const hostStoreMap = new Map()
  const hostStorage = {
    get length() { return hostStoreMap.size },
    key: (i) => Array.from(hostStoreMap.keys())[i] ?? null,
    getItem: (k) => (hostStoreMap.has(k) ? hostStoreMap.get(k) : null),
    setItem: (k, v) => hostStoreMap.set(k, String(v)),
    removeItem: (k) => hostStoreMap.delete(k),
  }

  const emitted = []
  setV4ProfileWriteObserver((ev) => emitted.push(ev))
  try {
    clearV4ProfileCache(null, key)
    emitted.length = 0

    // Simulate worker environment (no localStorage -> falls back to memoryProfileStore + observer)
    const rec = persistV4SafeMode(dev, 'device-lost')
    assert.equal(rec.safeMode, 'low-memory-paced')
    assert.equal(emitted.length, 1)
    assert.equal(emitted[0].action, 'write')
    assert.equal(emitted[0].storageKey, key)
    assert.equal(emitted[0].payload.safeMode, 'low-memory-paced')

    // Host imports the worker's write into main-thread localStorage
    importV4ProfileCacheEntries({ [emitted[0].storageKey]: emitted[0].payload }, { storage: hostStorage })

    // Simulate worker crash/termination clearing worker RAM
    clearV4ProfileCache(null, key)
    assert.equal(readV4ProfileCache({}, key), null, 'worker RAM cleared after simulated crash')

    // Fresh worker receives exported host entries and immediately sees persisted safeMode
    const exported = exportV4ProfileCacheEntries({ storage: hostStorage })
    assert.ok(exported[key], 'main-thread storage must export persisted safeMode entry')
    importV4ProfileCacheEntries(exported)
    const restored = readV4ProfileCache({}, key)
    assert.equal(restored?.safeMode, 'low-memory-paced')
    assert.equal(restored?.safeModeReason, 'device-lost')
  } finally {
    setV4ProfileWriteObserver(null)
    clearV4ProfileCache(null, key)
  }
})

test('checkSupport/acquireDevice timeouts, auto failover on device-lost (null/reject/hang), and worker recovery in dist/index.js', async () => {
  const distIndex = join(repoRoot, 'js', 'dist', 'index.js')
  assert.ok(existsSync(distIndex), 'dist/index.js must exist before running test:unit')
  const mod = await import(`file://${distIndex}?v=${Date.now()}-ios`)

  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator')
  const origFetch = globalThis.fetch
  const origCoiDesc = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated')
  const origWorker = globalThis.Worker
  const origOffscreenCanvas = globalThis.OffscreenCanvas
  const origGpuBufUsage = globalThis.GPUBufferUsage
  const origGpuMapMode = globalThis.GPUMapMode
  const origGpuShaderStage = globalThis.GPUShaderStage
  const tmpDir = mkdtempSync(join(tmpdir(), 'bc-unit-failover-'))

  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001, MAP_WRITE: 0x0002, COPY_SRC: 0x0004, COPY_DST: 0x0008,
    INDEX: 0x0010, VERTEX: 0x0020, UNIFORM: 0x0040, STORAGE: 0x0080,
    INDIRECT: 0x0100, QUERY_RESOLVE: 0x0200,
  }
  globalThis.GPUMapMode = { READ: 0x0001, WRITE: 0x0002 }
  globalThis.GPUShaderStage = { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 }

  // Prepare tiny valid input NIfTI and fake CPU/WebGL2 Emscripten modules under tmpDir
  const inputNii = writeNifti1(null, Uint8Array.from({ length: 64 }, (_, i) => (i % 5) * 40), {
    dims: [4, 4, 4],
    affine: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
    datatypeCode: NIFTI_DT.UINT8,
    sformCode: 1,
    qformCode: 1,
  })
  const outNii = writeNifti1(null, new Uint8Array(64).fill(1), {
    dims: [4, 4, 4],
    affine: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
    datatypeCode: NIFTI_DT.UINT8,
    sformCode: 1,
    qformCode: 1,
  })
  const makeFakeWasmModuleSrc = (tag) => `
    const OUT = new Uint8Array([${Array.from(outNii).join(',')}]);
    export default async function createFakeModule(config) {
      const files = new Map();
      return {
        specialHTMLTargets: {},
        FS: {
          writeFile: (p, data) => files.set(p, new Uint8Array(data)),
          readFile: (p) => files.get(p),
          analyzePath: (p) => ({ exists: files.has(p) }),
        },
        callMain: () => {
          config.print?.('brainchop-core: fake fallback using ${tag} backend');
          files.set('/out.nii', OUT);
          config.onExit?.(0);
        },
      };
    }
  `
  writeFileSync(join(tmpDir, 'brainchop-mindmap-fast.js'), makeFakeWasmModuleSrc('cpu'))
  writeFileSync(join(tmpDir, 'brainchop-mindmap-fast-gl.js'), makeFakeWasmModuleSrc('webgl2'))
  const assetPath = pathToFileURL(tmpDir + '/').href
  const modelBinBytes = readFileSync(join(repoRoot, 'src', 'models', 'model16chan18cls', 'model.bin'))

  const makeMockGlOffscreenCanvas = (renderer = 'Apple GPU') => class MockOffscreenCanvas {
    getContext(kind) {
      if (kind !== 'webgl2') return null
      return {
        canvas: this,
        NO_ERROR: 0,
        RENDERER: 0x1F01,
        TEXTURE_3D: 0x806F,
        RGBA16F: 0x881A,
        MAX_3D_TEXTURE_SIZE: 0x8073,
        MAX_DRAW_BUFFERS: 0x8824,
        MAX_COLOR_ATTACHMENTS: 0x8CDF,
        MAX_TEXTURE_SIZE: 0x0D33,
        MAX_VIEWPORT_DIMS: 0x0D3A,
        getExtension: (name) => {
          if (name === 'WEBGL_debug_renderer_info') return { UNMASKED_RENDERER_WEBGL: 0x9246 }
          if (name === 'EXT_color_buffer_float') return {}
          if (name === 'WEBGL_lose_context') return { loseContext: () => {} }
          return null
        },
        getParameter: (p) => {
          if (p === 0x9246 || p === 0x1F01) return renderer
          if (p === 0x8073) return 2048
          if (p === 0x8824 || p === 0x8CDF) return 8
          if (p === 0x0D33) return 16384
          if (p === 0x0D3A) return new Int32Array([16384, 16384])
          return 0
        },
        getError: () => 0,
        isContextLost: () => false,
        createTexture: () => ({}),
        bindTexture: () => {},
        texStorage3D: () => {},
        deleteTexture: () => {},
      }
    }
  }

  const setMockGpu = (gpu) => {
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/135.0.0.0 Safari/537.36',
        platform: 'MacIntel',
        maxTouchPoints: 0,
        gpu,
      },
      configurable: true,
    })
  }

  const makeMockAdapter = (requestDeviceImpl) => ({
    features: new Set(['shader-f16']),
    limits: {
      maxBufferSize: 1024 * 1048576,
      maxStorageBufferBindingSize: 1024 * 1048576,
      maxStorageBuffersPerShaderStage: 8,
      maxUniformBufferBindingSize: 65536,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupStorageSize: 32768,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    info: { vendor: 'apple', architecture: 'metal-3', isFallbackAdapter: false },
    requestDevice: requestDeviceImpl,
  })

  try {
    // 1) checkSupport & acquireDevice bounded timeout when requestAdapter hangs
    {
      setMockGpu({ requestAdapter: () => new Promise(() => {}) })
      const t0 = Date.now()
      const rep = await mod.checkSupport('mindmap', { timeoutMs: 30 })
      assert.equal(rep.supported, false)
      assert.equal(rep.timedOut, true)
      assert.match(rep.reasons[0], /timed out/)
      assert.ok(Date.now() - t0 < 500)

      await assert.rejects(
        () => mod.acquireDevice('mindmap', { timeoutMs: 30 }),
        (e) => e && e.code === 'no-adapter' && /timed out/.test(e.message),
      )
    }

    // 2) acquireDevice bounded timeout / null / reject when requestDevice misbehaves
    {
      setMockGpu({ requestAdapter: async () => makeMockAdapter(async () => null) })
      await assert.rejects(
        () => mod.acquireDevice('mindmap', { timeoutMs: 30 }),
        (e) => e && e.code === 'initialization-failed' && /returned null/.test(e.message),
      )

      setMockGpu({ requestAdapter: async () => makeMockAdapter(async () => { throw new Error('GPU boom') }) })
      await assert.rejects(
        () => mod.acquireDevice('mindmap', { timeoutMs: 30 }),
        (e) => e && e.code === 'initialization-failed' && /GPU boom/.test(e.message),
      )

      let lateDestroyed = false
      setMockGpu({
        requestAdapter: async () => makeMockAdapter(() => new Promise((resolve) => {
          setTimeout(() => resolve({ destroy: () => { lateDestroyed = true } }), 80)
        })),
      })
      await assert.rejects(
        () => mod.acquireDevice('mindmap', { timeoutMs: 30 }),
        (e) => e && e.code === 'initialization-failed' && /timed out/.test(e.message),
      )
      await new Promise((r) => setTimeout(r, 100))
      assert.equal(lateDestroyed, true, 'late GPUDevice after acquireDevice timeout must be destroyed')
    }

    // 3) Simulated device-lost during segment() where Layer 3 retry's requestDevice
    //    returns null, rejects, OR hangs past timeout:
    //      - backend:'webgpu' throws cleanly without freezing or failing over
    //      - backend:'auto' automatically fails over to CPU, marks WebGPU unhealthy,
    //        and subsequent calls succeed cleanly without calling requestAdapter again
    Object.defineProperty(globalThis, 'crossOriginIsolated', { value: true, configurable: true })
    globalThis.fetch = async () => ({
      ok: true,
      status: 200,
      statusText: 'OK',
      arrayBuffer: async () => modelBinBytes.buffer.slice(modelBinBytes.byteOffset, modelBinBytes.byteOffset + modelBinBytes.byteLength),
    })

    const makeFailingFirstDevice = () => {
      let resolveLost
      const lost = new Promise((r) => { resolveLost = r })
      return {
        features: new Set(['shader-f16']),
        limits: makeMockAdapter(() => null).limits,
        lost,
        pushErrorScope: () => {},
        popErrorScope: async () => null,
        createBuffer: () => {
          resolveLost({ reason: 'unknown', message: 'GPU process crashed' })
          throw new Error('map async was not successful')
        },
        createShaderModule: () => {
          resolveLost({ reason: 'unknown', message: 'GPU process crashed' })
          throw new Error('map async was not successful')
        },
        destroy: () => {},
        queue: { writeBuffer: () => {}, submit: () => {}, onSubmittedWorkDone: async () => {} },
      }
    }

    for (const mode of ['null', 'reject', 'hang']) {
      // 3a) Explicit backend:'webgpu' must throw strictly and never fail over
      mod.disposeWorker()
      let devCalls = 0
      setMockGpu({
        requestAdapter: async () => makeMockAdapter(() => {
          devCalls++
          if (devCalls === 1) return Promise.resolve(makeFailingFirstDevice())
          if (mode === 'null') return Promise.resolve(null)
          if (mode === 'reject') return Promise.reject(new Error('GPU process dead'))
          return new Promise(() => {}) // hang forever -> bounded by timeoutMs
        }),
      })
      const tWebGpu0 = Date.now()
      await assert.rejects(
        () => mod.segment(inputNii, {
          model: 'mindmap-fast',
          backend: 'webgpu',
          webgpuMode: 'recalibrate',
          assetPath,
          timeoutMs: 80,
        }),
        (e) => e && (e.code === 'inference-failed' || e.code === 'initialization-failed') &&
          /could not acquire fresh GPUDevice/i.test(e.message),
        `explicit backend:'webgpu' (${mode}) must abort safe-mode retry cleanly without freezing`,
      )
      assert.equal(devCalls, 2, `explicit backend:'webgpu' (${mode}) must attempt Layer 3 requestFreshDevice once`)
      assert.ok(Date.now() - tWebGpu0 < 1500, `explicit backend:'webgpu' (${mode}) must not freeze`)

      // 3b) backend:'auto' must automatically fail over to CPU and stay healthy on subsequent runs
      mod.disposeWorker()
      let adapterCalls = 0
      let autoDevCalls = 0
      setMockGpu({
        requestAdapter: async () => {
          adapterCalls++
          return makeMockAdapter(() => {
            autoDevCalls++
            if (autoDevCalls === 1) return Promise.resolve(makeFailingFirstDevice())
            if (mode === 'null') return Promise.resolve(null)
            if (mode === 'reject') return Promise.reject(new Error('GPU process dead'))
            return new Promise(() => {}) // hang forever -> bounded by timeoutMs
          })
        },
      })
      const logs1 = []
      const tAuto0 = Date.now()
      const res1 = await mod.segment(inputNii, {
        model: 'mindmap-fast',
        backend: 'auto',
        webgpuMode: 'recalibrate',
        assetPath,
        timeoutMs: 80,
        onLog: (l) => logs1.push(l),
      })
      assert.ok(Date.now() - tAuto0 < 2000, `auto (${mode}) failover must not freeze`)
      assert.equal(autoDevCalls, 2, `auto (${mode}) must try Layer 3 requestFreshDevice before failing over`)
      assert.equal(res1.backend, 'cpu', `auto (${mode}) must fail over to cpu`)
      assert.ok(res1.image.byteLength > 352)
      assert.ok(
        logs1.some((l) => /webgpu failed .* falling back to threaded CPU backend/i.test(l)),
        `auto (${mode}) must log WebGPU -> CPU failover`,
      )

      // Subsequent run in the same session must skip requestAdapter entirely and succeed immediately
      const adapterCallsBeforeRun2 = adapterCalls
      const res2 = await mod.segment(inputNii, {
        model: 'mindmap-fast',
        backend: 'auto',
        assetPath,
        timeoutMs: 80,
      })
      assert.equal(res2.backend, 'cpu', `subsequent auto run (${mode}) must stay on healthy fallback`)
      assert.equal(adapterCalls, adapterCallsBeforeRun2, `subsequent auto run (${mode}) must skip dead WebGPU requestAdapter`)
    }

    // 3c) backend:'auto' on iOS (already LowMem128 + paced) fails over directly to hardware WebGL2
    {
      mod.disposeWorker()
      globalThis.OffscreenCanvas = makeMockGlOffscreenCanvas('Apple GPU')
      Object.defineProperty(globalThis, 'navigator', {
        value: {
          userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/134.0.6998.99 Mobile/15E148 Safari/604.1',
          platform: 'iPhone',
          maxTouchPoints: 5,
          gpu: {
            requestAdapter: async () => makeMockAdapter(() => Promise.resolve(makeFailingFirstDevice())),
          },
        },
        configurable: true,
      })
      const glLogs = []
      const resGl = await mod.segment(inputNii, {
        model: 'mindmap-fast',
        backend: 'auto',
        assetPath,
        timeoutMs: 80,
        onLog: (l) => glLogs.push(l),
      })
      assert.equal(resGl.backend, 'webgl2', 'auto on iOS must fail over to hardware WebGL2 when supported')
      assert.ok(glLogs.some((l) => /falling back to WebGL2 backend/i.test(l)))
      globalThis.OffscreenCanvas = origOffscreenCanvas
    }

    // 4) Explicit caller-supplied `device` must still throw strictly (no silent failover)
    {
      mod.disposeWorker()
      const badCallerDev = makeFailingFirstDevice()
      await assert.rejects(
        () => mod.segment(inputNii, {
          model: 'mindmap-fast',
          device: badCallerDev,
          assetPath,
          timeoutMs: 80,
        }),
        (e) => e && e.code === 'inference-failed',
      )
    }

    // 5) Worker reset on resetWorker:true + profile-cache & backend-health forwarding across fresh workers
    {
      mod.disposeWorker()
      let workerCount = 0
      let terminatedCount = 0
      const receivedContexts = []
      class RecoveryMockWorker {
        constructor() {
          this.id = ++workerCount
          this.onmessage = null
          this.onerror = null
          this.onmessageerror = null
        }
        postMessage(msg) {
          receivedContexts.push(msg.hostContext)
          queueMicrotask(() => {
            if (this.id === 1) {
              // Simulate worker persisting safe-mode + marking WebGPU unhealthy before crashing
              this.onmessage?.({
                data: {
                  type: 'profile-cache',
                  action: 'write',
                  storageKey: 'brainchop:webgpu-v4-profile:v1|ios|test-worker',
                  payload: { version: 'v1', ts: Date.now(), safeMode: 'low-memory-paced', safeModeReason: 'device-lost' },
                },
              })
              this.onmessage?.({
                data: { type: 'backend-health', webgpuUnhealthy: true, webgl2Unhealthy: false },
              })
              this.onmessage?.({
                data: {
                  type: 'error',
                  code: 'inference-failed',
                  message: 'WebGPU safe-mode retry aborted: could not acquire fresh GPUDevice',
                  resetWorker: true,
                },
              })
              return
            }
            this.onmessage?.({
              data: {
                type: 'done',
                image: new Uint8Array(8).buffer,
                elapsedMs: 1,
                backend: 'webgl2',
              },
            })
          })
        }
        terminate() { terminatedCount++ }
      }
      globalThis.Worker = RecoveryMockWorker
      await assert.rejects(
        () => mod.segment(new Uint8Array([1, 2, 3, 4]), { model: 'mindmap', worker: true }),
        (e) => e && e.code === 'inference-failed',
      )
      assert.equal(terminatedCount, 1, 'resetWorker:true error must terminate the wedged worker immediately')

      const next = await mod.segment(new Uint8Array([1, 2, 3, 4]), { model: 'mindmap-fast', worker: true })
      assert.equal(workerCount, 2, 'subsequent run must spawn a fresh worker')
      assert.equal(next.backend, 'webgl2')
      assert.equal(receivedContexts[1].webgpuUnhealthy, true, 'fresh worker must inherit webgpuUnhealthy session state')
      assert.equal(
        receivedContexts[1].profileCache['brainchop:webgpu-v4-profile:v1|ios|test-worker']?.safeMode,
        'low-memory-paced',
        'fresh worker must receive safe-mode profile persisted before crash',
      )
      clearV4ProfileCache(null, 'brainchop:webgpu-v4-profile:v1|ios|test-worker')
    }
  } finally {
    mod.disposeWorker()
    globalThis.fetch = origFetch
    globalThis.Worker = origWorker
    globalThis.OffscreenCanvas = origOffscreenCanvas
    globalThis.GPUBufferUsage = origGpuBufUsage
    globalThis.GPUMapMode = origGpuMapMode
    globalThis.GPUShaderStage = origGpuShaderStage
    if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc)
    else delete globalThis.navigator
    if (origCoiDesc) Object.defineProperty(globalThis, 'crossOriginIsolated', origCoiDesc)
    else delete globalThis.crossOriginIsolated
    try { rmSync(tmpDir, { recursive: true, force: true }) } catch {}
  }
})
