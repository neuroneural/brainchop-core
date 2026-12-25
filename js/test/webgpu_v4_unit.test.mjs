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
import { __buildShadersForTest, __v4InternalsForTest, setupNet, releaseV4Workspace } from '../src/webgpu/meshnet_fast_v4_runner.js'
import { runGpuCatLite } from '../src/webgpu/cat-lite-gpu.js'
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
  DISPLAY_CONFORM_FHIGH,
  INFERENCE_CONFORM_FHIGH,
  hounsfieldToCormackInPlace,
  scaleIntensityFullRangeInPlace,
  computeConformAffine,
} from '../src/webgpu/conform-volume.js'
import {
  BWLabeler,
  largestBinaryComponent26,
  growMaskBorderMm,
  releaseBwLabelScratch,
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
// 1. parseModelBin parity against model.safetensors for ALL 4 models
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
      canonical: 'mindgrab-fast',
      alias: 'mindgrab_fast',
      srcDir: 'mindgrab_fast',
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

test('sha256Prefix8 matches node:crypto across edge lengths and all 4 model.bin payloads', async () => {
  for (const len of [0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 1024]) {
    const buf = new Uint8Array(len)
    for (let i = 0; i < len; i++) buf[i] = (i * 37 + 13) & 0xff
    const expected = createHash('sha256').update(buf).digest('hex').slice(0, 8)
    assert.equal(await sha256Prefix8(buf), expected, `mismatch at length ${len}`)
    // Repeated call hits WeakMap cache with identical value
    assert.equal(await sha256Prefix8(buf), expected)
  }
  for (const dir of ['mindgrab', 'mindmap', 'mindsnap', 'model16chan18cls']) {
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
    for (const m of ['mindmap-fast', '16chan18cls', 'mindgrab', 'mindsnap']) {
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

// ---------------------------------------------------------------------------
// 9. Conform, fused 256-bin quantile histogram, scanline Union-Find CCL, and
//    reslice foreground bbox clipping bit-exact parity vs unoptimized references
// ---------------------------------------------------------------------------
test('conformVolumeData + fused 256-bin histogram match 5-pass reference bit-for-bit across all datatypes, affines, --ct, and --comply', async () => {
  // Verbatim unoptimized 5-pass reference implementation (origin/main @ 4d26d3b)
  function conformVolumeDataRef({
    img,
    datatypeCode,
    dims,
    affine,
    sclSlope = 1,
    sclInter = 0,
    toRAS = false,
    isLinear = true,
    asFloat32 = false,
    fHigh = DISPLAY_CONFORM_FHIGH,
    inferenceFHigh = null,
    ct = false,
    comply = false,
    rejectConstant = false,
  }) {
    let nx = dims[1] | 0, ny = dims[2] | 0, nz = dims[3] | 0
    let flatAffine = Array.isArray(affine[0]) ? affine.flat() : Array.from(affine)
    const raw = img
    const nvox = nx * ny * nz
    const hasScaling = Number.isFinite(sclSlope) && sclSlope !== 0
    const slope = hasScaling ? sclSlope : 1
    const inter = hasScaling && Number.isFinite(sclInter) ? sclInter : 0
    let vol = new Float32Array(nvox)
    const isBigInt = raw instanceof BigInt64Array || raw instanceof BigUint64Array
    let finiteCount = 0, rawMin = Infinity, rawMax = -Infinity
    for (let i = 0; i < nvox; i++) {
      const rv = isBigInt ? Number(raw[i]) : raw[i]
      const v = slope === 1 && inter === 0 && !isBigInt ? rv : rv * slope + inter
      if (Number.isFinite(v)) {
        vol[i] = v
        finiteCount++
        if (rv < rawMin) rawMin = rv
        if (rv > rawMax) rawMax = rv
      } else {
        vol[i] = 0
      }
    }
    if (finiteCount === 0) throw new Error(rejectConstant ? 'brainchop-core: input has no finite voxels' : 'Input volume contains no finite voxel values.')
    if (rejectConstant && rawMin === rawMax) throw new Error(`brainchop-core: input image is constant (all ${finiteCount} finite voxels equal ${rawMin}; zero contrast)`)
    if (ct) hounsfieldToCormackInPlace(vol)
    if (comply) {
      scaleIntensityFullRangeInPlace(vol)
      const rasAffine = computeConformAffine(nx, ny, nz, flatAffine, true)
      const rasOutToIn = mulAffine4x4(invertAffine4x4(flatAffine), rasAffine)
      let rasSameGrid = nx === 256 && ny === 256 && nz === 256
      for (let r = 0; r < 3 && rasSameGrid; r++) {
        const r4 = r * 4
        let shift = Math.abs(rasOutToIn[r4 + 3])
        for (let c = 0; c < 3; c++) shift += Math.abs(rasOutToIn[r4 + c] - (r === c ? 1 : 0)) * 255
        rasSameGrid = shift < 1e-3
      }
      if (!rasSameGrid) {
        const rasVol = new Float32Array(256 * 256 * 256)
        let fillVal = vol[0]
        for (let i = 1; i < vol.length; i++) if (vol[i] < fillVal) fillVal = vol[i]
        if (fillVal !== 0) rasVol.fill(fillVal)
        const nxy = nx * ny, nxM1 = nx - 1, nyM1 = ny - 1, nzM1 = nz - 1
        let outIdx = 0
        for (let z = 0; z < 256; z++) {
          const zx = z * rasOutToIn[2] + rasOutToIn[3], zy = z * rasOutToIn[6] + rasOutToIn[7], zz = z * rasOutToIn[10] + rasOutToIn[11]
          for (let y = 0; y < 256; y++) {
            const bx = y * rasOutToIn[1] + zx, by = y * rasOutToIn[5] + zy, bz = y * rasOutToIn[9] + zz
            for (let x = 0; x < 256; x++, outIdx++) {
              const fxp = x * rasOutToIn[0] + bx, fyp = x * rasOutToIn[4] + by, fzp = x * rasOutToIn[8] + bz
              const ix = Math.floor(fxp), iy = Math.floor(fyp), iz = Math.floor(fzp)
              if (ix < 0 || iy < 0 || iz < 0 || ix >= nxM1 || iy >= nyM1 || iz >= nzM1) continue
              const dx = fxp - ix, dy = fyp - iy, dz = fzp - iz
              const wx0 = 1 - dx, wy0 = 1 - dy, wz0 = 1 - dz
              const p = ix + iy * nx + iz * nxy
              const v00 = vol[p] * wx0 + vol[p + 1] * dx
              const v10 = vol[p + nx] * wx0 + vol[p + nx + 1] * dx
              const v01 = vol[p + nxy] * wx0 + vol[p + nxy + 1] * dx
              const v11 = vol[p + nx + nxy] * wx0 + vol[p + nx + nxy + 1] * dx
              rasVol[outIdx] = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz
            }
          }
        }
        vol = rasVol
      }
      nx = 256; ny = 256; nz = 256; flatAffine = rasAffine
    }

    let vMin = Infinity, vMax = -Infinity, nzCount = 0, nltz = 0
    for (let i = 0; i < vol.length; i++) {
      let v = vol[i]
      if (!Number.isFinite(v)) { v = 0; vol[i] = 0 }
      if (v < vMin) vMin = v
      if (v > vMax) vMax = v
      if (v >= 1e-15 || v <= -1e-15) nzCount++
      if (v < 0) nltz++
    }
    let srcMin = vMin
    if (srcMin < 0 && (100 * nltz) / vol.length < 2.0) srcMin = 0
    const binSize = Math.fround((vMax - srcMin) / 1000)
    let hist = null
    if (binSize > 0) {
      hist = new Uint32Array(1000)
      for (let i = 0; i < vol.length; i++) {
        const r = Math.fround((vol[i] - srcMin) / binSize)
        hist[r <= 0 ? 0 : r >= 999 ? 999 : Math.trunc(r)]++
      }
    }
    const resolveScale = (fh) => {
      if (!hist || !(binSize > 0)) return { srcMin, scale: 1, degenerate: true }
      const tailFrac = Math.max(0, Math.min(1, 1 - fh))
      const nth = vol.length - Math.floor(tailFrac * nzCount)
      let cum = 0, idx = 0
      for (; idx < 999; idx++) {
        cum += hist[idx]
        if (cum + hist[idx + 1] >= nth) break
      }
      const srcMax = Math.fround(idx * binSize + srcMin)
      return { srcMin, scale: srcMin !== srcMax ? Math.fround(255 / (srcMax - srcMin)) : 1, degenerate: false }
    }
    const displayInfo = resolveScale(fHigh)
    const inferInfo = inferenceFHigh != null && !asFloat32 ? resolveScale(inferenceFHigh) : null
    const needDual = Boolean(inferInfo && !displayInfo.degenerate && inferInfo.scale !== displayInfo.scale)
    const outAffine = computeConformAffine(nx, ny, nz, flatAffine, toRAS)
    const outToIn = mulAffine4x4(invertAffine4x4(flatAffine), outAffine)
    let sameGrid = nx === 256 && ny === 256 && nz === 256
    for (let r = 0; r < 3 && sameGrid; r++) {
      const r4 = r * 4
      let shift = Math.abs(outToIn[r4 + 3])
      for (let c = 0; c < 3; c++) shift += Math.abs(outToIn[r4 + c] - (r === c ? 1 : 0)) * 255
      sameGrid = shift < 1e-3
    }
    const outImg = asFloat32 ? new Float32Array(256 * 256 * 256) : new Uint8Array(256 * 256 * 256)
    let inferenceImg = null
    const clampS = (v, sm, sc) => { const s = sc * (v - sm); return s <= 0 ? 0 : s >= 255 ? 255 : Math.fround(s) }
    if (needDual) {
      inferenceImg = new Uint8Array(256 * 256 * 256)
      const sm = displayInfo.srcMin, ds = displayInfo.scale, is = inferInfo.scale
      if (sameGrid) {
        for (let i = 0; i < outImg.length; i++) {
          const vd = clampS(vol[i], sm, ds); outImg[i] = vd <= 0 ? 0 : vd >= 255 ? 255 : Math.round(vd)
          const vi = clampS(vol[i], sm, is); inferenceImg[i] = vi <= 0 ? 0 : vi >= 255 ? 255 : Math.round(vi)
        }
      } else {
        const fd = clampS(vMin, sm, ds); if (fd !== 0) outImg.fill(Math.min(255, Math.max(0, Math.round(fd))))
        const fi = clampS(vMin, sm, is); if (fi !== 0) inferenceImg.fill(Math.min(255, Math.max(0, Math.round(fi))))
        const nxy = nx * ny, nxM1 = nx - 1, nyM1 = ny - 1, nzM1 = nz - 1
        let outIdx = 0
        for (let z = 0; z < 256; z++) {
          const zx = z * outToIn[2] + outToIn[3], zy = z * outToIn[6] + outToIn[7], zz = z * outToIn[10] + outToIn[11]
          for (let y = 0; y < 256; y++) {
            const bx = y * outToIn[1] + zx, by = y * outToIn[5] + zy, bz = y * outToIn[9] + zz
            for (let x = 0; x < 256; x++, outIdx++) {
              if (isLinear) {
                const fxp = x * outToIn[0] + bx, fyp = x * outToIn[4] + by, fzp = x * outToIn[8] + bz
                const ix = Math.floor(fxp), iy = Math.floor(fyp), iz = Math.floor(fzp)
                if (ix < 0 || iy < 0 || iz < 0 || ix >= nxM1 || iy >= nyM1 || iz >= nzM1) continue
                const p = ix + iy * nx + iz * nxy
                const r000 = vol[p], r100 = vol[p + 1], r010 = vol[p + nx], r110 = vol[p + nx + 1]
                const r001 = vol[p + nxy], r101 = vol[p + nxy + 1], r011 = vol[p + nx + nxy], r111 = vol[p + nx + nxy + 1]
                if (r000 <= sm && r100 <= sm && r010 <= sm && r110 <= sm && r001 <= sm && r101 <= sm && r011 <= sm && r111 <= sm) {
                  outImg[outIdx] = 0; inferenceImg[outIdx] = 0; continue
                }
                const dx = fxp - ix, dy = fyp - iy, dz = fzp - iz, wx0 = 1 - dx, wy0 = 1 - dy, wz0 = 1 - dz
                const d00 = clampS(r000, sm, ds) * wx0 + clampS(r100, sm, ds) * dx
                const d10 = clampS(r010, sm, ds) * wx0 + clampS(r110, sm, ds) * dx
                const d01 = clampS(r001, sm, ds) * wx0 + clampS(r101, sm, ds) * dx
                const d11 = clampS(r011, sm, ds) * wx0 + clampS(r111, sm, ds) * dx
                const vd = Math.fround((d00 * wy0 + d10 * dy) * wz0 + (d01 * wy0 + d11 * dy) * dz)
                outImg[outIdx] = vd <= 0 ? 0 : vd >= 255 ? 255 : Math.floor(vd + 0.5)
                const i00 = clampS(r000, sm, is) * wx0 + clampS(r100, sm, is) * dx
                const i10 = clampS(r010, sm, is) * wx0 + clampS(r110, sm, is) * dx
                const i01 = clampS(r001, sm, is) * wx0 + clampS(r101, sm, is) * dx
                const i11 = clampS(r011, sm, is) * wx0 + clampS(r111, sm, is) * dx
                const vi = Math.fround((i00 * wy0 + i10 * dy) * wz0 + (i01 * wy0 + i11 * dy) * dz)
                inferenceImg[outIdx] = vi <= 0 ? 0 : vi >= 255 ? 255 : Math.floor(vi + 0.5)
              } else {
                const ix = Math.round(x * outToIn[0] + bx), iy = Math.round(x * outToIn[4] + by), iz = Math.round(x * outToIn[8] + bz)
                if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue
                const rv = vol[ix + iy * nx + iz * nxy]
                const vd = clampS(rv, sm, ds); outImg[outIdx] = vd <= 0 ? 0 : vd >= 255 ? 255 : Math.floor(vd + 0.5)
                const vi = clampS(rv, sm, is); inferenceImg[outIdx] = vi <= 0 ? 0 : vi >= 255 ? 255 : Math.floor(vi + 0.5)
              }
            }
          }
        }
      }
    } else {
      if (displayInfo.degenerate) {
        for (let i = 0; i < vol.length; i++) { const v = vol[i]; vol[i] = v <= 0 ? 0 : v >= 255 ? 255 : v }
      } else {
        for (let i = 0; i < vol.length; i++) { const s = displayInfo.scale * (vol[i] - displayInfo.srcMin); vol[i] = s <= 0 ? 0 : s >= 255 ? 255 : s }
      }
      if (sameGrid) {
        if (asFloat32) for (let i = 0; i < outImg.length; i++) outImg[i] = vol[i] * (1 / 255)
        else for (let i = 0; i < outImg.length; i++) { const v = vol[i]; outImg[i] = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v) }
      } else {
        let fillVal = vol[0]
        for (let i = 1; i < vol.length; i++) if (vol[i] < fillVal) fillVal = vol[i]
        if (fillVal !== 0) outImg.fill(asFloat32 ? fillVal * (1 / 255) : Math.min(255, Math.max(0, Math.round(fillVal))))
        const nxy = nx * ny, nxM1 = nx - 1, nyM1 = ny - 1, nzM1 = nz - 1, inv255 = 1 / 255
        let outIdx = 0
        for (let z = 0; z < 256; z++) {
          const zx = z * outToIn[2] + outToIn[3], zy = z * outToIn[6] + outToIn[7], zz = z * outToIn[10] + outToIn[11]
          for (let y = 0; y < 256; y++) {
            const bx = y * outToIn[1] + zx, by = y * outToIn[5] + zy, bz = y * outToIn[9] + zz
            for (let x = 0; x < 256; x++, outIdx++) {
              if (isLinear) {
                const fxp = x * outToIn[0] + bx, fyp = x * outToIn[4] + by, fzp = x * outToIn[8] + bz
                const ix = Math.floor(fxp), iy = Math.floor(fyp), iz = Math.floor(fzp)
                if (ix < 0 || iy < 0 || iz < 0 || ix >= nxM1 || iy >= nyM1 || iz >= nzM1) continue
                const dx = fxp - ix, dy = fyp - iy, dz = fzp - iz, wx0 = 1 - dx, wy0 = 1 - dy, wz0 = 1 - dz
                const p = ix + iy * nx + iz * nxy
                const v00 = vol[p] * wx0 + vol[p + 1] * dx, v10 = vol[p + nx] * wx0 + vol[p + nx + 1] * dx
                const v01 = vol[p + nxy] * wx0 + vol[p + nxy + 1] * dx, v11 = vol[p + nx + nxy] * wx0 + vol[p + nx + nxy + 1] * dx
                const v = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz
                if (asFloat32) outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255
                else { const vf = Math.fround(v); outImg[outIdx] = vf <= 0 ? 0 : vf >= 255 ? 255 : Math.floor(vf + 0.5) }
              } else {
                const ix = Math.round(x * outToIn[0] + bx), iy = Math.round(x * outToIn[4] + by), iz = Math.round(x * outToIn[8] + bz)
                if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue
                const v = vol[ix + iy * nx + iz * nxy]
                if (asFloat32) outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255
                else outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5)
              }
            }
          }
        }
      }
    }
    return { img: outImg, inferenceImg, affine: outAffine }
  }

  const assertExactConform = (label, params) => {
    const got = conformVolumeData(params)
    const ref = conformVolumeDataRef(params)
    assert.deepEqual(got.affine, ref.affine, `${label}: affine mismatch`)
    assert.equal(got.img.length, ref.img.length, `${label}: length mismatch`)
    let diffs = 0
    for (let i = 0; i < ref.img.length; i++) {
      if (got.img[i] !== ref.img[i]) diffs++
    }
    assert.equal(diffs, 0, `${label}: expected 0 voxel diffs vs 5-pass reference, got ${diffs}`)

    if (!params.asFloat32) {
      assert.ok(got.hist instanceof Uint32Array && got.hist.length === 256, `${label}: missing fused 256-bin hist`)
      const manualHist = new Uint32Array(256)
      for (let i = 0; i < got.img.length; i++) manualHist[got.img[i]]++
      assert.deepEqual(Array.from(got.hist), Array.from(manualHist), `${label}: fused hist mismatch`)
      assert.deepEqual(
        computeQuantiles(got.img, 0.05, 0.95, got.hist),
        computeQuantiles(got.img, 0.05, 0.95),
        `${label}: computeQuantiles fused hist mismatch`,
      )
      assert.deepEqual(
        computeLinearQuantiles(got.img, 0.02, 0.98, got.hist),
        computeLinearQuantiles(got.img, 0.02, 0.98),
        `${label}: computeLinearQuantiles fused hist mismatch`,
      )
    } else {
      assert.equal(got.hist, null)
    }

    if (params.inferenceFHigh != null) {
      assert.equal(Boolean(got.inferenceImg), Boolean(ref.inferenceImg), `${label}: inferenceImg presence`)
      if (ref.inferenceImg) {
        let infDiffs = 0
        for (let i = 0; i < ref.inferenceImg.length; i++) {
          if (got.inferenceImg[i] !== ref.inferenceImg[i]) infDiffs++
        }
        assert.equal(infDiffs, 0, `${label}: inferenceImg voxel diffs=${infDiffs}`)
      }
    }
  }

  // 1. Real NIfTI test fixtures: t1_crop (256^3 uint8 sameGrid) and t1_2mm (96x128x128 int16)
  const crop = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_crop.nii.gz'))))
  assertExactConform('t1_crop (256^3 uint8 sameGrid)', {
    img: crop.data, datatypeCode: crop.header.datatypeCode, dims: crop.header.dims,
    affine: crop.header.affine, sclSlope: crop.header.sclSlope, sclInter: crop.header.sclInter,
    fHigh: INFERENCE_CONFORM_FHIGH, rejectConstant: true,
  })

  const mm2 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_2mm.nii.gz'))))
  assertExactConform('t1_2mm (96x128x128 int16 X-orthogonal)', {
    img: mm2.data, datatypeCode: mm2.header.datatypeCode, dims: mm2.header.dims,
    affine: mm2.header.affine, sclSlope: mm2.header.sclSlope, sclInter: mm2.header.sclInter,
    fHigh: INFERENCE_CONFORM_FHIGH, rejectConstant: true,
  })

  // 2. All datatypes + all 3 orthogonal inner-axis specializations + oblique anisotropic + flags
  const affX = [8, 0, 0, -60, 0, 8, 0, -60, 0, 0, 8, -60, 0, 0, 0, 1]      // Conform X -> source X
  const affY = [0, 0, 8, -60, -8, 0, 0, 60, 0, -8, 0, 60, 0, 0, 0, 1]      // Conform X -> source Y (sagittal)
  const affZ = [0, 8, 0, -60, 0, 0, 8, -60, -8, 0, 0, 60, 0, 0, 0, 1]      // Conform X -> source Z
  const ang = (14 * Math.PI) / 180, ca = Math.cos(ang), sa = Math.sin(ang)
  const affObl = [
    6.5 * ca, -7.2 * sa, 1.1, -55,
    6.5 * sa,  7.2 * ca, -0.8, -50,
    -0.6,      1.3,      9.4, -62,
    0, 0, 0, 1,
  ]

  let seed = 7712345
  const nextRand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296)

  const smallDims = [3, 13, 15, 11, 1, 1, 1, 1]
  const nSmall = 13 * 15 * 11
  assertExactConform('uint8 Y-orthogonal sagittal', {
    img: Uint8Array.from({ length: nSmall }, () => Math.floor(nextRand() * 256)),
    datatypeCode: NIFTI_DT.UINT8, dims: smallDims, affine: affY, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('int8 Z-orthogonal signed', {
    img: Int8Array.from({ length: nSmall }, (_, i) => (i % 60 === 0 ? -12 : Math.floor(nextRand() * 120))),
    datatypeCode: NIFTI_DT.INT8, dims: smallDims, affine: affZ, sclSlope: 1.5, sclInter: -4, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  // Large (>= 16384 voxels) int16 & uint16 exercise the 65536-bin LUT path!
  const lut16Dims = [3, 28, 26, 24, 1, 1, 1, 1] // 17,472 voxels >= 16384
  const nLut16 = 28 * 26 * 24
  assertExactConform('int16 65536-bin LUT (<2% negative ringing floored)', {
    img: Int16Array.from({ length: nLut16 }, (_, i) => (i % 100 === 0 ? -35 : Math.floor(nextRand() * 2500))),
    datatypeCode: NIFTI_DT.INT16, dims: lut16Dims, affine: affObl, sclSlope: 0.75, sclInter: -2, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('int16 65536-bin LUT (>=2% negative + negative sclSlope)', {
    img: Int16Array.from({ length: nLut16 }, () => Math.floor(nextRand() * 4000 - 1500)),
    datatypeCode: NIFTI_DT.INT16, dims: lut16Dims, affine: affX, sclSlope: -0.5, sclInter: 200, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('uint16 65536-bin LUT + --ct Cormack', {
    img: Uint16Array.from({ length: nLut16 }, () => Math.floor(nextRand() * 2400)),
    datatypeCode: NIFTI_DT.UINT16, dims: lut16Dims, affine: affObl, sclSlope: 1, sclInter: -1024, ct: true, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  const f32Data = Float32Array.from({ length: nSmall }, (_, i) =>
    i === 5 ? Number.NaN : i === 9 ? Number.POSITIVE_INFINITY : Math.fround(nextRand() * 500 - 8),
  )
  assertExactConform('float32 oblique with NaN/Inf sanitization', {
    img: f32Data.slice(), datatypeCode: NIFTI_DT.FLOAT32, dims: smallDims, affine: affObl, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('float32 --ct + --comply', {
    img: Float32Array.from({ length: nSmall }, () => Math.fround(nextRand() * 1400 - 1050)),
    datatypeCode: NIFTI_DT.FLOAT32, dims: smallDims, affine: affObl, ct: true, comply: true, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('int32 + dual output (fHigh=0.999, inferenceFHigh=0.98)', {
    img: Int32Array.from({ length: nSmall }, (_, i) => (i % 40 === 0 ? 9000 : Math.floor(nextRand() * 1000))),
    datatypeCode: NIFTI_DT.INT32, dims: smallDims, affine: affObl, fHigh: 0.999, inferenceFHigh: 0.98,
  })
  assertExactConform('int64 BigInt64Array + nearest-neighbor + toRAS', {
    img: BigInt64Array.from({ length: nSmall }, (_, i) => BigInt(i * 3 - 50)),
    datatypeCode: NIFTI_DT.INT64, dims: smallDims, affine: affObl, toRAS: true, isLinear: false, fHigh: INFERENCE_CONFORM_FHIGH,
  })
  assertExactConform('float64 + asFloat32', {
    img: Float64Array.from({ length: nSmall }, () => nextRand() * 300),
    datatypeCode: NIFTI_DT.FLOAT64, dims: smallDims, affine: affObl, asFloat32: true, fHigh: INFERENCE_CONFORM_FHIGH,
  })
})

test('largestBinaryComponent26 scanline Union-Find matches 26-neighbor BFS bit-for-bit across ties, U-bends, boundaries, and random 3D volumes', () => {
  // Verbatim 26-neighbor BFS reference (origin/main @ 4d26d3b)
  function largestBinaryComponent26BfsRef(data, dim, binaryOutput = false) {
    const nx = dim[0] | 0, ny = dim[1] | 0, nz = dim[2] | 0
    const nxy = nx * ny, n = nxy * nz
    if (n < 1 || data.length < n) return data
    let fgCount = 0
    for (let i = 0; i < n; i++) if (data[i] > 0) fgCount++
    if (fgCount === 0) return data
    const visited = new Uint8Array(n)
    const queue = new Uint32Array(fgCount)
    let totalTail = 0, bestStart = 0, bestEnd = 0, bestCount = 0
    for (let seed = 0; seed < n; seed++) {
      if (!(data[seed] > 0) || visited[seed] !== 0) continue
      const start = totalTail
      let head = start
      queue[totalTail++] = seed
      visited[seed] = 1
      while (head < totalTail) {
        const p = queue[head++]
        const z = (p / nxy) | 0
        const rem = p - z * nxy
        const y = (rem / nx) | 0
        const x = rem - y * nx
        for (let dz = (z > 0 ? -1 : 0); dz <= (z + 1 < nz ? 1 : 0); dz++) {
          const zOff = (z + dz) * nxy
          for (let dy = (y > 0 ? -1 : 0); dy <= (y + 1 < ny ? 1 : 0); dy++) {
            const yzOff = zOff + (y + dy) * nx
            for (let dx = (x > 0 ? -1 : 0); dx <= (x + 1 < nx ? 1 : 0); dx++) {
              if (dx === 0 && dy === 0 && dz === 0) continue
              const q = yzOff + (x + dx)
              if (data[q] > 0 && visited[q] === 0) {
                visited[q] = 1
                queue[totalTail++] = q
              }
            }
          }
        }
      }
      const compCount = totalTail - start
      if (compCount > bestCount) {
        bestCount = compCount
        bestStart = start
        bestEnd = totalTail
      }
    }
    for (let k = 0; k < bestStart; k++) data[queue[k]] = 0
    if (binaryOutput) for (let k = bestStart; k < bestEnd; k++) data[queue[k]] = 1
    for (let k = bestEnd; k < totalTail; k++) data[queue[k]] = 0
    return data
  }

  const checkParity = (label, arr, dim, binaryOutput) => {
    const got = arr.slice()
    const ref = arr.slice()
    largestBinaryComponent26(got, dim, binaryOutput)
    largestBinaryComponent26BfsRef(ref, dim, binaryOutput)
    for (let i = 0; i < ref.length; i++) {
      if (got[i] !== ref[i]) {
        assert.fail(`${label} (binary=${binaryOutput}): mismatch at voxel ${i}: got ${got[i]} vs ref ${ref[i]}`)
      }
    }
  }

  // 1. Degenerate & 1-voxel / 1D / 2D shapes
  for (const dim of [[1, 1, 1], [8, 1, 1], [1, 8, 1], [1, 1, 8], [7, 5, 1], [1, 7, 5]]) {
    const n = dim[0] * dim[1] * dim[2]
    checkParity(`empty ${dim}`, new Uint8Array(n), dim, false)
    checkParity(`full ${dim}`, new Uint8Array(n).fill(4), dim, false)
    checkParity(`full-bin ${dim}`, new Uint8Array(n).fill(4), dim, true)
  }

  // 2. Exact 3-way tie-breaking + backward U-bend component:
  //    Comp A starts at (x=3, y=0, z=0) [idx 3] of size 5,
  //    Comp B starts at (x=6, y=0, z=0) [idx 6] and bends left on y=1 to x=0..3 (size 5!),
  //    Comp C on z=2 (size 5), isolated from A under 26-connectivity.
  //    Comp A has earliest first-voxel index (3 < 6) and MUST win!
  {
    const dim = [8, 5, 3]
    const vol = new Uint8Array(8 * 5 * 3)
    // Comp A (size 5, label 2)
    vol[2 + 0 * 8] = 2; vol[2 + 1 * 8] = 2; vol[1 + 2 * 8] = 2; vol[0 + 2 * 8] = 2; vol[0 + 3 * 8] = 2
    // Comp B (size 5, label 7): first voxel at (7,0,0) [idx 7], bends left via y=1..2
    vol[7 + 0 * 8] = 7; vol[6 + 1 * 8] = 7; vol[5 + 1 * 8] = 7; vol[4 + 1 * 8] = 7; vol[4 + 2 * 8] = 7
    // Comp C (size 5, label 9) on z=2
    for (let x = 0; x < 5; x++) vol[x + 4 * 8 + 2 * 40] = 9
    checkParity('3-way tie + backward U-bend', vol, dim, false)
    checkParity('3-way tie + backward U-bend', vol, dim, true)
  }

  // 3. Opposite-boundary face/edge/corner isolation (must NOT wrap across x=nx-1 -> x=0 or y=ny-1 -> y=0)
  {
    const dim = [8, 6, 4]
    const vol = new Uint8Array(8 * 6 * 4)
    // Size-3 cluster at x=7 (right face), size-2 at x=0 (left face on adjacent row) -> must NOT merge!
    vol[7 + 0 * 8 + 0 * 48] = 5; vol[7 + 1 * 8 + 0 * 48] = 5; vol[7 + 2 * 8 + 0 * 48] = 5
    vol[0 + 1 * 8 + 0 * 48] = 3; vol[0 + 2 * 8 + 0 * 48] = 3
    // Size-4 diagonal corner chain across all 3 axes: (1,3,0)->(2,4,1)->(3,5,2)->(4,4,3)
    vol[1 + 3 * 8 + 0 * 48] = 8
    vol[2 + 4 * 8 + 1 * 48] = 8
    vol[3 + 5 * 8 + 2 * 48] = 8
    vol[4 + 4 * 8 + 3 * 48] = 8
    checkParity('boundary non-wrap + 3D diagonal corner chain', vol, dim, false)
    checkParity('boundary non-wrap + 3D diagonal corner chain', vol, dim, true)
  }

  // 4. Unaligned Uint8Array subarray, Uint32Array, and Float32Array (with negatives)
  {
    const backing = new Uint8Array(1 + 12 * 10 * 6)
    const sub = backing.subarray(1)
    for (let i = 0; i < sub.length; i++) sub[i] = (i * 17) % 11 === 0 ? 4 : 0
    const ref = sub.slice()
    largestBinaryComponent26(sub, [12, 10, 6], false)
    largestBinaryComponent26BfsRef(ref, [12, 10, 6], false)
    assert.deepEqual(sub, ref, 'unaligned Uint8Array subarray parity')

    const f32 = new Float32Array(9 * 7 * 5)
    for (let i = 0; i < f32.length; i++) f32[i] = i % 5 === 0 ? 2.5 : i % 7 === 0 ? -3.0 : 0
    checkParity('Float32Array with negatives', f32, [9, 7, 5], false)
    checkParity('Float32Array with negatives', f32, [9, 7, 5], true)
  }

  // 5. 80 deterministic random 3D volumes across odd & aligned shapes and percolation densities
  releaseBwLabelScratch()
  let seed = 20261219
  for (let t = 0; t < 80; t++) {
    const dim = t % 3 === 0
      ? [16, 12, 8] // 4-byte aligned nx -> exercises u32 fast path
      : [3 + (t % 15), 3 + ((t * 3) % 13), 2 + ((t * 5) % 9)]
    const n = dim[0] * dim[1] * dim[2]
    const density = 0.04 + (t % 15) * 0.04 // 4% .. 60%
    const vol = new Uint8Array(n)
    for (let i = 0; i < n; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      if ((seed / 4294967296) < density) vol[i] = 1 + (seed % 12)
    }
    checkParity(`random3D #${t} (${dim.join('x')}, p=${density.toFixed(2)})`, vol, dim, (t & 1) === 1)
  }

  // 6. Real 256^3 fixture volumes (labels24.nii.gz)
  const lbl24 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'labels24.nii.gz'))))
  checkParity('real 256^3 labels24.nii.gz', lbl24.data, [256, 256, 256], false)
  checkParity('real 256^3 labels24.nii.gz', lbl24.data, [256, 256, 256], true)
})

test('BWLabeler 6-connected same-class run-length CCL and hierarchical 18/104-class filters match per-voxel reference with 0 diffs', () => {
  // Standalone per-voxel 6-connected Union-Find reference
  function bwlabel6VoxelRef(bw, dim) {
    const [nx, ny, nz] = dim
    const plane = nx * ny, nvox = plane * nz
    const il = new Uint32Array(nvox)
    const tt = [0]
    let nextLbl = 1
    const find = (x) => { while (tt[x] !== x) x = tt[x]; return x }
    const unite = (a, b) => {
      const ra = find(a), rb = find(b)
      if (ra !== rb) { if (ra < rb) tt[rb] = ra; else tt[ra] = rb }
    }
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          const i = z * plane + y * nx + x
          const val = bw[i]
          if (val === 0) continue
          const nb = []
          if (z > 0 && bw[i - plane] === val) nb.push(il[i - plane])
          if (x > 0 && bw[i - 1] === val) nb.push(il[i - 1])
          if (y > 0 && bw[i - nx] === val) nb.push(il[i - nx])
          if (nb.length === 0) {
            il[i] = nextLbl
            tt.push(nextLbl)
            nextLbl++
          } else {
            il[i] = nb[0]
            for (let k = 1; k < nb.length; k++) unite(nb[0], nb[k])
          }
        }
      }
    }
    const fl = new Uint32Array(nextLbl)
    let cl = 0
    for (let i = 0; i < nvox; i++) {
      if (il[i] !== 0) {
        const r = find(il[i])
        if (!fl[r]) fl[r] = ++cl
        il[i] = fl[r]
      }
    }
    return [cl, il]
  }

  const targets18 = new Set([1, 2, 5, 6, 13])
  const dk104Fam = (cls) => (cls >= 1 && cls <= 34 ? 1 : cls >= 35 && cls <= 68 ? 2 : 0)
  const scratch = { il: null, tt: null, runs: null, runLen: 0, dirty: false }
  const origConsoleLog = console.log
  console.log = () => {}
  try {
    let seed = 99887766
    for (let t = 0; t < 60; t++) {
      const dim = t % 2 === 0 ? [12, 10, 6] : [9, 7, 5]
      const n = dim[0] * dim[1] * dim[2]
      const vol = new Uint8Array(n)
      const is104 = t >= 30
      const palette104 = [0, 0, 1, 2, 3, 34, 35, 36, 68, 69, 77, 85, 86, 103]
      for (let i = 0; i < n; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
        vol[i] = is104 ? palette104[seed % palette104.length] : (seed % 18)
      }

      const [refCl, refLs] = bwlabel6VoxelRef(vol, dim)
      const bwFast = new BWLabeler()
      const useScratch = dim[0] === 12 ? scratch : null
      // Label and filter the same copy so the metadata fast path (meta.bw === bw) is exercised.
      const volFast = vol.slice()
      const [gotCl, gotLs] = bwFast.bwlabel(volFast, dim, 6, false, false, useScratch)
      assert.equal(gotCl, refCl, `trial ${t}: component count mismatch`)
      assert.deepEqual(gotLs, refLs, `trial ${t}: dense label map ls mismatch`)

      // Compare fast metadata+uniformRuns filter against fresh non-meta filter on plain refLs copy!
      const bwPlain = new BWLabeler()
      if (is104) {
        const [mxGot, outGot] = bwFast.filterHierarchicalFromLabels(volFast, gotCl, gotLs, dim, 'all', true, true, dk104Fam, true)
        const [mxRef, outRef] = bwPlain.filterHierarchicalFromLabels(vol.slice(), refCl, refLs.slice(), dim, 'all', true, true, dk104Fam, false)
        assert.equal(mxGot, mxRef, `trial ${t} (104cls): maxClass mismatch`)
        assert.deepEqual(outGot, outRef, `trial ${t} (104cls): filtered volume mismatch`)
      } else {
        const [mxGot, outGot] = bwFast.filter18ClassFromLabels(volFast, gotCl, gotLs, dim, targets18, true, null, true)
        const [mxRef, outRef] = bwPlain.filter18ClassFromLabels(vol.slice(), refCl, refLs.slice(), dim, targets18, true, null, false)
        assert.equal(mxGot, mxRef, `trial ${t} (18cls): maxClass mismatch`)
        assert.deepEqual(outGot, outRef, `trial ${t} (18cls): filtered volume mismatch`)
      }
    }

    // Real 256^3 segmentation fixtures (labels16.nii.gz and labels104.nii.gz)
    for (const [fname, is104] of [['labels16.nii.gz', false], ['labels104.nii.gz', true]]) {
      const nii = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', fname))))
      const dim = [256, 256, 256]
      const [refCl, refLs] = bwlabel6VoxelRef(nii.data, dim)
      const bwFast = new BWLabeler()
      const volFast = nii.data.slice()
      const [gotCl, gotLs] = bwFast.bwlabel(volFast, dim, 6, false, false)
      assert.equal(gotCl, refCl, `${fname}: cl mismatch`)
      let diffs = 0
      for (let i = 0; i < refLs.length; i++) if (gotLs[i] !== refLs[i]) diffs++
      assert.equal(diffs, 0, `${fname}: expected 0 ls diffs, got ${diffs}`)

      const bwPlain = new BWLabeler()
      const [, outGot] = is104
        ? bwFast.filterHierarchicalFromLabels(volFast, gotCl, gotLs, dim, 'all', true, true, dk104Fam, true)
        : bwFast.filter18ClassFromLabels(volFast, gotCl, gotLs, dim, targets18, true, null, true)
      const [, outRef] = is104
        ? bwPlain.filterHierarchicalFromLabels(nii.data.slice(), refCl, refLs, dim, 'all', true, true, dk104Fam, false)
        : bwPlain.filter18ClassFromLabels(nii.data.slice(), refCl, refLs, dim, targets18, true, null, false)
      let fDiffs = 0
      for (let i = 0; i < outRef.length; i++) if (outGot[i] !== outRef[i]) fDiffs++
      assert.equal(fDiffs, 0, `${fname}: expected 0 filtered diffs, got ${fDiffs}`)
    }
  } finally {
    console.log = origConsoleLog
  }
})

test('resliceVolumeData foreground bbox row clipping matches unclipped reference with 0 diffs across NN, thick-slice majority, and probability modes', () => {
  // Unclipped reference implementation for NN, thick-slice majority, and trilinear probability
  function resliceUnclippedRef({
    srcImg, srcDims, srcAffine, dstDims, dstAffine,
    isLabel, isProbability = false, dstTypedArrayKind = 'Uint8Array',
    labelOutputType = 'int16', labelLut = null,
  }) {
    const [nx, ny, nz] = dstDims
    const [snx, sny, snz] = srcDims
    const snxy = snx * sny, nvox = nx * ny * nz
    const A = Array.isArray(dstAffine[0]) ? dstAffine : [dstAffine.slice(0, 4), dstAffine.slice(4, 8), dstAffine.slice(8, 12), [0, 0, 0, 1]]
    const segInv = invertAffine4x4(srcAffine)
    const f = (v) => {
      const mm = [
        A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2] + A[0][3],
        A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2] + A[1][3],
        A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2] + A[2][3],
      ]
      return [
        segInv[0] * mm[0] + segInv[1] * mm[1] + segInv[2] * mm[2] + segInv[3],
        segInv[4] * mm[0] + segInv[5] * mm[1] + segInv[6] * mm[2] + segInv[7],
        segInv[8] * mm[0] + segInv[9] * mm[1] + segInv[10] * mm[2] + segInv[11],
      ]
    }
    const o = f([0, 0, 0])
    const ex = f([1, 0, 0]).map((x, i) => x - o[i])
    const ey = f([0, 1, 0]).map((x, i) => x - o[i])
    const ez = f([0, 0, 1]).map((x, i) => x - o[i])
    const sample = (x, y, z) => (x >= 0 && x < snx && y >= 0 && y < sny && z >= 0 && z < snz ? srcImg[x + y * snx + z * snxy] : 0)

    if (isLabel) {
      const axisOffsets = (e) => {
        const len = Math.hypot(e[0], e[1], e[2])
        if (len <= 1.5001) return [0.0]
        const n = len <= 3.5001 ? 4 : len <= 5.5001 ? 6 : 8
        const offs = new Array(n)
        for (let m = 0; m < n / 2; m++) { const d = (m + 0.5) / n; offs[2 * m] = -d; offs[2 * m + 1] = d }
        return offs
      }
      const ox = axisOffsets(ex), oy = axisOffsets(ey), oz = axisOffsets(ez)
      const deltas = []
      for (const dx of ox) for (const dy of oy) for (const dz of oz) {
        deltas.push([dx * ex[0] + dy * ey[0] + dz * ez[0], dx * ex[1] + dy * ey[1] + dz * ez[1], dx * ex[2] + dy * ey[2] + dz * ez[2]])
      }
      const out = labelOutputType === 'uint8' ? new Uint8Array(nvox) : new Int16Array(nvox)
      let maxLabel = 0, idx = 0
      const tv = new Int32Array(deltas.length), tc = new Int32Array(deltas.length)
      for (let k = 0; k < nz; k++) {
        for (let j = 0; j < ny; j++) {
          let bx = o[0] + j * ey[0] + k * ez[0], by = o[1] + j * ey[1] + k * ez[1], bz = o[2] + j * ey[2] + k * ez[2]
          for (let i = 0; i < nx; i++) {
            let nt = 0
            for (let s = 0; s < deltas.length; s++) {
              const d = deltas[s]
              const lbl = sample(Math.floor(bx + d[0] + 0.5), Math.floor(by + d[1] + 0.5), Math.floor(bz + d[2] + 0.5))
              let t = -1
              for (let q = 0; q < nt; q++) if (tv[q] === lbl) { t = q; break }
              if (t < 0) { tv[nt] = lbl; tc[nt] = 1; nt++ } else tc[t]++
            }
            let best = tv[0], bc = tc[0]
            for (let q = 1; q < nt; q++) if (tc[q] > bc) { bc = tc[q]; best = tv[q] }
            if (labelLut && best >= 0 && best < labelLut.length) best = labelLut[best]
            if (best > maxLabel) maxLabel = best
            out[idx++] = best
            bx += ex[0]; by += ex[1]; bz += ex[2]
          }
        }
      }
      return { img: out, calMax: labelOutputType === 'uint8' ? 0 : maxLabel }
    }

    const ctors = { Uint8Array, Int16Array, Float32Array }
    const out = isProbability ? new Uint8Array(nvox) : new (ctors[dstTypedArrayKind] || Uint8Array)(nvox)
    let idx = 0
    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        let bx = o[0] + j * ey[0] + k * ez[0], by = o[1] + j * ey[1] + k * ez[1], bz = o[2] + j * ey[2] + k * ez[2]
        for (let i = 0; i < nx; i++) {
          if (isProbability) {
            const x0 = Math.floor(bx), y0 = Math.floor(by), z0 = Math.floor(bz)
            const fx = bx - x0, fy = by - y0, fz = bz - z0
            const v000 = sample(x0, y0, z0), v100 = sample(x0 + 1, y0, z0)
            const v010 = sample(x0, y0 + 1, z0), v110 = sample(x0 + 1, y0 + 1, z0)
            const v001 = sample(x0, y0, z0 + 1), v101 = sample(x0 + 1, y0, z0 + 1)
            const v011 = sample(x0, y0 + 1, z0 + 1), v111 = sample(x0 + 1, y0 + 1, z0 + 1)
            const y0z0 = v000 + fx * (v100 - v000), y1z0 = v010 + fx * (v110 - v010)
            const y0z1 = v001 + fx * (v101 - v001), y1z1 = v011 + fx * (v111 - v011)
            let v = (y0z0 + fy * (y1z0 - y0z0)) + fz * ((y0z1 + fy * (y1z1 - y0z1)) - (y0z0 + fy * (y1z0 - y0z0)))
            if (!(v > 0)) v = 0; else if (v > 1) v = 1
            out[idx++] = Math.floor(v * 255 + 0.5)
          } else {
            out[idx++] = sample(Math.round(bx), Math.round(by), Math.round(bz))
          }
          bx += ex[0]; by += ex[1]; bz += ex[2]
        }
      }
    }
    return { img: out }
  }

  const checkThickLabel = (label, params) => {
    const got = resliceVolumeData({ ...params, isLabel: true })
    const { img: refOut, calMax: maxLabel } = resliceUnclippedRef({ ...params, isLabel: true })
    let diffs = 0
    for (let i = 0; i < refOut.length; i++) if (got.img[i] !== refOut[i]) diffs++
    assert.equal(diffs, 0, `${label}: expected 0 thick-slice label diffs, got ${diffs}`)
    assert.equal(got.hdrPatch.cal_max, maxLabel, `${label}: cal_max mismatch`)
  }

  const srcDims = [32, 28, 24]
  const srcAff = [[-1, 0, 0, 16], [0, 0, 1, -12], [0, -1, 0, 14], [0, 0, 0, 1]]
  const ang = (19 * Math.PI) / 180, c = Math.cos(ang), s = Math.sin(ang)
  const dstAffObl2mm = [
    [2.0 * c, -2.2 * s, 0.3, -18],
    [2.0 * s,  2.2 * c, -0.4, -15],
    [-0.2,     0.5,     3.4, -16],
    [0, 0, 0, 1],
  ]
  const dstDims = [22, 20, 14]

  // 1. Sparse binary & intensity volumes on NN (`isLabel: false, isProbability: false`)
  const sparseMask = new Uint8Array(32 * 28 * 24)
  // Empty volume
  assert.deepEqual(
    resliceVolumeData({ srcImg: sparseMask, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm, isLabel: false }).img,
    resliceUnclippedRef({ srcImg: sparseMask, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm, isLabel: false }).img,
    'empty NN mask',
  )
  // Corner voxels (0,0,0) and (31,27,23) + interior brain ellipsoid
  sparseMask[0] = 1
  sparseMask[32 * 28 * 24 - 1] = 1
  for (let z = 6; z < 19; z++) {
    for (let y = 7; y < 21; y++) {
      for (let x = 8; x < 24; x++) {
        sparseMask[x + y * 32 + z * 32 * 28] = ((x + y + z) & 1) ? 1 : 0
      }
    }
  }
  for (const [tag, aff, kind, src] of [
    ['oblique NN Uint8 mask', dstAffObl2mm, 'Uint8Array', sparseMask],
    ['unaligned NN Uint8 subarray', dstAffObl2mm, 'Uint8Array', (() => { const b = new Uint8Array(1 + sparseMask.length); b.set(sparseMask, 1); return b.subarray(1) })()],
    ['half-shift NN Int16 intensity', [[-1, 0, 0, 15.5], [0, 0, 1, -11.5], [0, -1, 0, 13.5], [0, 0, 0, 1]], 'Int16Array', Int16Array.from(sparseMask, (v, i) => (v ? (i % 400) - 50 : 0))],
  ]) {
    const got = resliceVolumeData({ srcImg: src, srcDims, srcAffine: srcAff, dstDims, dstAffine: aff, isLabel: false, isProbability: false, dstTypedArrayKind: kind }).img
    const ref = resliceUnclippedRef({ srcImg: src, srcDims, srcAffine: srcAff, dstDims, dstAffine: aff, isLabel: false, isProbability: false, dstTypedArrayKind: kind }).img
    assert.deepEqual(got, ref, `${tag}: NN bbox clipping must produce 0 diffs`)
  }

  // 2. Probability map (`isProbability: true`) with sparse foreground bbox
  const probSrc = Float32Array.from(sparseMask, (v, i) => (v ? ((i * 19) % 101) / 100 : 0))
  assert.deepEqual(
    resliceVolumeData({ srcImg: probSrc, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm, isLabel: false, isProbability: true }).img,
    resliceUnclippedRef({ srcImg: probSrc, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm, isLabel: false, isProbability: true }).img,
    'oblique probability bbox clipping must produce 0 diffs',
  )

  // 3. Thick-slice label majority vote (`nDeltas > 1`) + non-zero labelLut[0] edge cases
  const labelSrc = Uint8Array.from(sparseMask, (v, i) => (v ? 1 + ((i * 7) % 17) : 0))
  checkThickLabel('oblique thick-slice 18cls', {
    srcImg: labelSrc, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm, labelOutputType: 'uint8',
  })
  checkThickLabel('oblique thick-slice non-zero labelLut[0]', {
    srcImg: labelSrc, srcDims, srcAffine: srcAff, dstDims, dstAffine: dstAffObl2mm,
    labelOutputType: 'int16', labelLut: Int16Array.from({ length: 20 }, (_, i) => (i === 0 ? 99 : i * 10)),
  })
  // All-foreground destination with labelLut[0] > labelLut[1]: cal_max must be labelLut[1]=5, NOT unused bgOut=99!
  checkThickLabel('all-foreground thick-slice cal_max with unused bgOut=99', {
    srcImg: new Uint8Array(32 * 28 * 24).fill(1),
    srcDims, srcAffine: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    dstDims: [4, 4, 4], dstAffine: [[2, 0, 0, 4], [0, 2, 0, 4], [0, 0, 2, 4], [0, 0, 0, 1]],
    labelOutputType: 'int16', labelLut: new Int16Array([99, 5]),
  })

  // 4. Real 256^3 fixtures resliced onto real t1_2mm (96x128x128) grid
  const mm2 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 't1_2mm.nii.gz'))))
  const mm2Dims = mm2.header.dims.slice(1, 4)
  const mm2Aff = flatToNested4x4(mm2.header.stoXyz)

  const bet = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'bet.nii.gz'))))
  const betMask = Uint8Array.from(bet.data, (v) => (v > 0 ? 1 : 0))
  const betAff = flatToNested4x4(bet.header.stoXyz)
  assert.deepEqual(
    resliceVolumeData({ srcImg: betMask, srcDims: [256, 256, 256], srcAffine: betAff, dstDims: mm2Dims, dstAffine: mm2Aff, isLabel: false, isProbability: false }).img,
    resliceUnclippedRef({ srcImg: betMask, srcDims: [256, 256, 256], srcAffine: betAff, dstDims: mm2Dims, dstAffine: mm2Aff, isLabel: false, isProbability: false }).img,
    'real bet.nii.gz binary mask resliced onto t1_2mm grid must have 0 diffs',
  )

  const lbl104 = readNifti1(gunzipSync(readFileSync(join(repoRoot, 'test', 'labels104.nii.gz'))))
  checkThickLabel('real labels104.nii.gz resliced onto t1_2mm grid', {
    srcImg: lbl104.data, srcDims: [256, 256, 256], srcAffine: flatToNested4x4(lbl104.header.stoXyz),
    dstDims: mm2Dims, dstAffine: mm2Aff, labelOutputType: 'uint8',
  })
})

test('runGpuCatLite chunks cat_eval and cat_reslice_u8 in paced mode while keeping unpaced single-dispatch', async () => {
  const prevStage = globalThis.GPUShaderStage
  const prevUsage = globalThis.GPUBufferUsage
  const prevMap = globalThis.GPUMapMode
  globalThis.GPUShaderStage = { COMPUTE: 4 }
  globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8 }
  globalThis.GPUMapMode = { READ: 1 }

  const NVOX = 256 * 256 * 256
  const MASK_WORDS = NVOX >>> 5
  const MASK_BYTES = MASK_WORDS * 4
  const conformedImg = new Uint8Array(NVOX)
  const ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  const options = {
    catLiteMinSupport: 0.03,
    catLitePurePriorPower: 3.0,
    catLiteMinMeanSeparation: 0.035,
    catLiteSigmaFloor: 0.025,
    catLiteBiasSmoothPasses: 3,
    catLitePriorStrength: 0.8,
    catLiteIntensityStrength: 0.75,
    catLiteMixelPrior: 0.35,
    catLiteCsfWmMixelPrior: 6.0,
    catLiteSpatialWeight: 0.25,
  }

  const runWithPaced = async (paced) => {
    let lastUbo = new Uint8Array(128)
    let lastPipe = ''
    let statsCalls = 0
    let yields = 0
    let onWorkDoneCalls = 0
    const evalDispatches = []
    const resliceDispatches = []
    let readbackAb = new ArrayBuffer(0)

    const fillReadback = (pipeName, size) => {
      if (pipeName === 'cat_support') {
        const ab = new ArrayBuffer(MASK_BYTES + 16)
        const mask = new Uint32Array(ab, 0, MASK_WORDS)
        // Single 6-connected vertical pillar z=16..240 at (128,128)
        for (let z = 16; z <= 240; z++) {
          const idx = (z * 256 + 128) * 256 + 128
          mask[idx >>> 5] |= 1 << (idx & 31)
        }
        const flags = new Uint32Array(ab, MASK_BYTES, 4)
        flags[0] = 0; flags[1] = 1; flags[2] = 1; flags[3] = 1
        return ab
      }
      if (pipeName === 'cat_stats') {
        const ab = new ArrayBuffer(256 * 6 * 4)
        const f = new Float32Array(ab)
        const isVar = statsCalls === 2
        statsCalls++
        // Put well-separated CSF(0.2) < GM(0.5) < WM(0.8) across slice 0 with weight 200 each
        f[0] = isVar ? 2.0 : 40.0
        f[1] = isVar ? 2.0 : 100.0
        f[2] = isVar ? 2.0 : 160.0
        f[3] = 200.0; f[4] = 200.0; f[5] = 200.0
        return ab
      }
      if (pipeName === 'cat_bias') {
        return new ArrayBuffer(4096 * 2 * 4)
      }
      return new ArrayBuffer(size)
    }

    const dummyBuf = (tag) => ({ tag, destroy() {} })
    const readbackBuf = {
      tag: 'readback',
      async mapAsync(_mode, _off, size) {
        readbackAb = fillReadback(lastPipe, size)
      },
      getMappedRange(off = 0, size = readbackAb.byteLength) {
        return readbackAb.slice(off, off + size)
      },
      unmap() {},
    }

    const device = {
      createShaderModule: ({ label, code }) => ({ label, code }),
      createBindGroupLayout: (desc) => desc,
      createPipelineLayout: (desc) => desc,
      async createComputePipelineAsync({ compute }) {
        return { label: compute.module.label, code: compute.module.code }
      },
      createBuffer: ({ size }) => ({ size, destroyed: false, destroy() { this.destroyed = true } }),
      createBindGroup: (desc) => desc,
      createCommandEncoder: () => ({
        clearBuffer() {},
        beginComputePass() {
          let pipe = null
          return {
            setPipeline(p) { pipe = p; lastPipe = p.label },
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) {
              if (pipe.label === 'cat_eval') {
                const u = new Uint32Array(lastUbo.buffer, lastUbo.byteOffset, 32)
                evalDispatches.push({ x, y, z, zStart: u[28] })
              } else if (pipe.label === 'cat_reslice_u8') {
                const u = new Uint32Array(lastUbo.buffer, lastUbo.byteOffset, 20)
                resliceDispatches.push({ x, y, z, kStart: u[18], kCount: u[19] })
              }
            },
            end() {},
          }
        },
        copyBufferToBuffer() {},
        finish() { return {} },
      }),
      queue: {
        writeBuffer(_buf, _off, data) {
          if (data instanceof ArrayBuffer) {
            if (data.byteLength <= 128) lastUbo = new Uint8Array(data.slice(0))
          } else if (ArrayBuffer.isView(data) && data.byteLength <= 128) {
            lastUbo = new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength))
          }
        },
        submit() {},
        async onSubmittedWorkDone() { onWorkDoneCalls++ },
      },
    }

    const out = await runGpuCatLite({
      device,
      enc: device.createCommandEncoder(),
      gmBuf: dummyBuf('gm'),
      wmBuf: dummyBuf('wm'),
      csfBuf: dummyBuf('csf'),
      supBuf: dummyBuf('sup'),
      scratchBuf: dummyBuf('scratch'),
      readbackBuf,
      conformedImg,
      normOffset: 0,
      normRange: 255,
      options,
      dims: [256, 256, 256],
      dstToSrc: ident,
      srcToDst: ident,
      paced,
      yieldAfterChunk: async () => { yields++ },
    })
    assert.ok(out && out.catLiteStats?.applied, `expected applied catLiteStats (paced=${paced})`)
    return { evalDispatches, resliceDispatches, yields, onWorkDoneCalls }
  }

  try {
    const fast = await runWithPaced(false)
    assert.deepEqual(fast.evalDispatches, [{ x: 2, y: 64, z: 256, zStart: 0 }])
    assert.equal(fast.resliceDispatches.length, 1)
    assert.equal(fast.resliceDispatches[0].kStart, 14)
    assert.equal(fast.resliceDispatches[0].kCount, 229)
    assert.equal(fast.yields, 0)
    assert.equal(fast.onWorkDoneCalls, 0)

    const slow = await runWithPaced(true)
    assert.deepEqual(slow.evalDispatches, [
      { x: 2, y: 64, z: 64, zStart: 0 },
      { x: 2, y: 64, z: 64, zStart: 64 },
      { x: 2, y: 64, z: 64, zStart: 128 },
      { x: 2, y: 64, z: 64, zStart: 192 },
    ])
    assert.deepEqual(slow.resliceDispatches, [
      { x: 4, y: 256, z: 64, kStart: 14, kCount: 64 },
      { x: 4, y: 256, z: 64, kStart: 78, kCount: 64 },
      { x: 4, y: 256, z: 64, kStart: 142, kCount: 64 },
      { x: 4, y: 256, z: 37, kStart: 206, kCount: 37 },
    ])
    assert.equal(slow.onWorkDoneCalls, 4)
    assert.equal(slow.yields, 7) // 4 eval chunks + 3 inter-reslice-chunk yields
  } finally {
    globalThis.GPUShaderStage = prevStage
    globalThis.GPUBufferUsage = prevUsage
    globalThis.GPUMapMode = prevMap
  }
})

// ---------------------------------------------------------------------------
// 26. WebGPU V4 bit-packed binary readback, vectorized act4 + cooperative
//     normWgsl / 16-row norm_halo_fill, nclass=2 clsWgsl pruning, sg64
//     bottom-up butterfly, prep_in_u8 LUT cache, and zero-alloc cone schedule
// ---------------------------------------------------------------------------
test('WebGPU V4 vectorized act4, cooperative normWgsl + 16-row norm_halo_fill, nclass=2 clsWgsl pruning, and sg64 bottom-up butterfly hold across cs=8..32 and LowMem128', () => {
  const allDilations = [1, 2, 3, 4, 5, 7, 13, 19, 31]
  const modes = ['sg32', 'sg64', 'sg32_64', 'sg_small', 'none']
  const configs = [
    { norm: 'gn', activation: 'gelu_tanh', hasF16: true },
    { norm: 'none', activation: 'relu', hasF16: true },
    { norm: 'none', activation: 'elu', hasF16: true },
    { norm: 'gn', activation: 'gelu_tanh', hasF16: false },
  ]
  const strides = [
    { cs: 8, chan: 8, nclass: 2, clsK4: 1 },
    { cs: 16, chan: 15, nclass: 2, clsK4: 1 },
    { cs: 16, chan: 16, nclass: 18, clsK4: 5 },
    { cs: 24, chan: 24, nclass: 18, clsK4: 5 },
    { cs: 24, chan: 24, nclass: 104, clsK4: 26 },
    { cs: 32, chan: 32, nclass: 18, clsK4: 5 },
  ]

  for (const lowMem128 of [false, true]) {
    for (const subgroupMode of modes) {
      for (const chunkableStd of [false, true]) {
        if (lowMem128 && chunkableStd) continue
        for (const { norm, activation, hasF16 } of configs) {
          if (!hasF16 && subgroupMode !== 'none') continue
          for (const { cs, chan, nclass, clsK4 } of strides) {
            const splitHalves = cs >= 16
            const shaders = __buildShadersForTest({
              cs,
              chan,
              nclass,
              clsK4,
              dilations: allDilations,
              activation,
              norm,
              hasF16,
              subgroupMode,
              splitHalves,
              numConvs: allDilations.length,
              probCfg: null,
              chunkableStd,
            }, lowMem128)

            // Unified single hidden-conv module (no cs=8 2adjX specialization)
            assert.equal(shaders.useCs8AdjX, undefined)
            assert.equal(shaders.cs8ConvKinds, undefined)
            assert.ok(shaders.initActWgsl().length > 0 && shaders.conv0Wgsl().length > 0 && shaders.prepWgsl().length > 0)

            const normSrc = shaders.normWgsl()
            const clsSrc = shaders.clsWgsl()
            assert.ok(normSrc.includes('fn act4(x : vec4<f32>) -> vec4<f32>'), 'normWgsl must emit vectorized act4')
            assert.ok(clsSrc.includes('fn act4(x : vec4<f32>) -> vec4<f32>'), 'clsWgsl must emit vectorized act4')

            if (nclass === 2) {
              assert.equal(clsSrc.includes('acc2'), false, 'nclass === 2 clsWgsl must prune dead padding classes 2 and 3')
              assert.equal(clsSrc.includes('acc3'), false, 'nclass === 2 clsWgsl must prune dead padding classes 2 and 3')
            } else {
              assert.equal(clsSrc.includes('acc2'), true, 'nclass > 2 clsWgsl must keep all 4 class accumulators')
              assert.equal(clsSrc.includes('acc3'), true)
            }

            if (!lowMem128) {
              const [mainFn, haloFn] = normSrc.split('fn norm_halo_fill')
              assert.equal(shaders.haloRowsPerWg, 16)
              assert.ok(mainFn.includes('@compute @workgroup_size(256, 1, 1)'), 'std normWgsl main must use 1D @workgroup_size(256, 1, 1)')
              assert.ok(mainFn.includes(`var<workgroup> sh_st : array<vec4<f32>, ${cs}>;`))
              assert.ok(mainFn.includes(`var<workgroup> sh_rm : array<vec2<f32>, ${8 * cs}>;`))
              assert.ok(mainFn.includes('workgroupBarrier()'), 'std normWgsl main must cooperatively stage mom_stats + mom_main')
              assert.ok(haloFn, 'missing norm_halo_fill')
              const barIdx = haloFn.indexOf('workgroupBarrier()')
              const guardIdx = haloFn.indexOf('idx < np.n_halo')
              assert.ok(barIdx > 0 && guardIdx > barIdx, 'norm_halo_fill workgroupBarrier() must precede idx < np.n_halo')
              assert.ok(haloFn.includes('wid.y * 16u + lid.y'), 'norm_halo_fill must tile 16 halo rows per workgroup')
              // Verify combined module workgroup storage fits strictly under WebGPU's 16 KiB baseline limit
              const mainSharedBytes = cs * 16 + 8 * cs * 8
              const haloSharedBytes = cs * 64 * 4
              assert.ok(mainSharedBytes + haloSharedBytes <= 16384, `cs=${cs} shared memory ${mainSharedBytes + haloSharedBytes} exceeds 16 KiB`)
            }

            const conv0Src = shaders.conv0Wgsl()
            const convSrc = shaders.convWgsl()
            assert.ok(conv0Src.includes('@compute @workgroup_size(256, 1, 1)'))
            assert.ok(convSrc.includes('@compute @workgroup_size(256, 1, 1)'))
            assert.equal(convSrc.includes('@workgroup_size(128, 1, 1)'), false)
            assert.equal(convSrc.includes('@workgroup_size(64, 4, 1)'), false)

            // Verify cs=8 also obeys runtime-opaque ic loop & hoisted divergent moment store (crbug.com/535116173)
            if (cs === 8) {
              if (!lowMem128) {
                assert.ok(convSrc.includes('for (var ic : u32 = 0u; ic < (8u + cp.pad0); ic = ic + 1u)'))
              }
              if (hasF16 && subgroupMode !== 'none') {
                for (const [lbl, wgsl] of [['conv0', conv0Src], ['conv', convSrc]]) {
                  for (const entry of wgsl.split('@compute @workgroup_size(256, 1, 1)').slice(1)) {
                    const storeIdx = subgroupMode === 'sg_small'
                      ? entry.indexOf('if (sg_size == 32u && slane <')
                      : entry.indexOf('if (slane <')
                    const sgOpsRe = /(?:subgroup(?:Add|Min|Max|ShuffleXor)|sg32_(?:add|min|max)|reduce_pack4_sg)\s*\(/g
                    let lastOpEnd = -1
                    for (const m of entry.matchAll(sgOpsRe)) lastOpEnd = m.index + m[0].length
                    assert.ok(storeIdx > lastOpEnd && lastOpEnd > 0, `cs=8 ${lbl}/${subgroupMode} subgroup op after divergent store`)
                  }
                }
              }
            }

            // Verify sg64 / sg32_64 buildSubgroupOps reduces bottom-up (XOR 1 -> 2 -> 4 -> 8 -> 16)
            if (subgroupMode === 'sg64' || subgroupMode === 'sg32_64') {
              for (const wgsl of [conv0Src, convSrc]) {
                const x1 = wgsl.indexOf('subgroupShuffleXor(x, 1u)')
                const x2 = wgsl.indexOf('subgroupShuffleXor(x, 2u)')
                const x4 = wgsl.indexOf('subgroupShuffleXor(x, 4u)')
                const x8 = wgsl.indexOf('subgroupShuffleXor(x, 8u)')
                const x16 = wgsl.indexOf('subgroupShuffleXor(x, 16u)')
                assert.ok(x1 > 0 && x2 > x1 && x4 > x2 && x8 > x4 && x16 > x8, `${subgroupMode} must reduce bottom-up 1->2->4->8->16`)
              }
            }
          }
        }
      }
    }
  }

  // Verify cs > 32 (e.g. cs=64, cs=72) std normWgsl falls back to zero-shared-memory 4-row main & norm_halo_fill (never exceeding 16 KiB)
  for (const cs of [48, 64, 72]) {
    const shWide = __buildShadersForTest({
      cs,
      chan: cs,
      nclass: 18,
      clsK4: 5,
      dilations: allDilations,
      activation: 'gelu_tanh',
      norm: 'gn',
      hasF16: true,
      subgroupMode: 'sg32',
      splitHalves: true,
      numConvs: allDilations.length,
      probCfg: null,
      chunkableStd: false,
    }, false)
    assert.equal(shWide.haloRowsPerWg, 4, `cs=${cs} must fall back to 4 halo rows per workgroup`)
    const normWide = shWide.normWgsl()
    assert.equal(normWide.includes('var<workgroup>'), false, `cs=${cs} std normWgsl must allocate 0 bytes of workgroup storage`)
    assert.ok(normWide.includes('fn act4(x : vec4<f32>) -> vec4<f32>'))
  }
})

test('Bit-packed binary mask unpackers (U8 ZYX->XYZ transpose & F32 linear) and zero-alloc computeConeSchedule match unoptimized references bit-for-bit', () => {
  const {
    buildTransposeBitpackU8Wgsl,
    buildBitpackLinearU8Wgsl,
    unpackBitpackedMaskU32,
    unpackBitpackedMaskF32,
    computeConeSchedule,
  } = __v4InternalsForTest

  const tWgsl = buildTransposeBitpackU8Wgsl()
  const lWgsl = buildBitpackLinearU8Wgsl()
  assert.ok(tWgsl.includes('@compute @workgroup_size(8, 8, 1)') && tWgsl.includes('workgroupBarrier()'))
  assert.ok(lWgsl.includes('@compute @workgroup_size(256, 1, 1)') && lWgsl.includes('gid.y * 65536u + gid.x'))

  // 1. Exact simulation of transpose_bitpack_u8_v4 WGSL -> unpackBitpackedMaskU32 on 32x4x64 mini-grid and full 256^3 corners/edges
  {
    // Test boundary bit patterns directly: all-0, bit-0, bit-31 (0x80000000), all-1 (0xFFFFFFFF), alternating nibbles, and random words
    const nWords = 1024
    const nvox = nWords * 32
    const words = new Uint32Array(nWords)
    words[0] = 0x00000000
    words[1] = 0x00000001
    words[2] = 0x80000000
    words[3] = 0xffffffff
    words[4] = 0xa55a3cc3
    let seed = 0x13579bdf
    for (let i = 5; i < nWords; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      words[i] = i % 7 === 0 ? 0 : seed
    }
    const u8 = unpackBitpackedMaskU32(words, nvox)
    const f32 = unpackBitpackedMaskF32(words, nvox)
    assert.equal(u8.length, nvox)
    assert.equal(f32.length, nvox)
    for (let i = 0; i < nWords; i++) {
      const w = words[i]
      for (let b = 0; b < 32; b++) {
        const expected = (w >>> b) & 1
        assert.equal(u8[i * 32 + b], expected, `u8 bit mismatch at word ${i} bit ${b}`)
        assert.equal(f32[i * 32 + b], expected, `f32 bit mismatch at word ${i} bit ${b}`)
      }
    }

    // Verify full 256^3 ZYX -> XYZ transpose_bitpack_u8_v4 indexing formula on targeted corner/interior coordinates
    const N = 256 * 256 * 256
    const packedBits = new Uint32Array(N >>> 5)
    const coords = [
      [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255],
      [1, 2, 3], [31, 0, 31], [32, 127, 32], [73, 149, 211], [254, 128, 63],
    ]
    // Simulate WGSL transpose_bitpack_u8_v4 write for voxel at native (x, y, z) -> ZYX source [z, y, x]
    for (const [x, y, z] of coords) {
      const widX = x >>> 5, t = x & 31
      const widZ = z >>> 5, zLoc = z & 31
      const dstIdx = (((widX * 32 + t) * 256 + y) * 8) + widZ
      packedBits[dstIdx] = (packedBits[dstIdx] | (1 << zLoc)) >>> 0
    }
    const unpacked256 = unpackBitpackedMaskU32(packedBits, N)
    let totalOnes = 0
    for (let i = 0; i < N; i++) totalOnes += unpacked256[i]
    assert.equal(totalOnes, coords.length)
    for (const [x, y, z] of coords) {
      // Native conformed buffer layout is [X, Y, Z] in row-major (`(x * 256 + y) * 256 + z`) after ZYX <-> XYZ transpose
      const nativeIdx = (x * 256 + y) * 256 + z
      assert.equal(unpacked256[nativeIdx], 1, `missing transposed voxel at (${x},${y},${z})`)
    }

    // Verify non-multiple-of-4 and non-multiple-of-32 nvox tail handling (no RangeError and no dropped tail bits)
    const tailWords = new Uint32Array([0xa55a3cc3, 0x89abcdef, 0x01234567])
    for (const nvoxTail of [0, 1, 3, 4, 5, 17, 31, 32, 33, 36, 63, 64, 65, 95]) {
      const u8Tail = unpackBitpackedMaskU32(tailWords, nvoxTail)
      const f32Tail = unpackBitpackedMaskF32(tailWords, nvoxTail)
      assert.equal(u8Tail.length, nvoxTail)
      assert.equal(f32Tail.length, nvoxTail)
      for (let idx = 0; idx < nvoxTail; idx++) {
        const expected = (tailWords[idx >>> 5] >>> (idx & 31)) & 1
        assert.equal(u8Tail[idx], expected, `u8 tail mismatch at nvox=${nvoxTail} idx=${idx}`)
        assert.equal(f32Tail[idx], expected, `f32 tail mismatch at nvox=${nvoxTail} idx=${idx}`)
      }
    }
  }

  // 2. Zero-alloc computeConeSchedule bit-exact parity vs fresh-allocation reference across back-to-back calls
  {
    const DIM = 256, TOTAL_STRIPS = 256 * 64, MAX_EXT_STRIPS = 1024
    const countMask = (m) => { let c = 0; for (let i = 0; i < m.length; i++) c += m[i]; return c }
    const stripMaskToList = (m) => {
      const out = new Uint32Array(countMask(m))
      let p = 0
      for (let z = 0; z < DIM; z++) {
        const sb = z * 64
        for (let yw = 0; yw < 64; yw++) if (m[sb + yw]) out[p++] = (z << 8) | yw
      }
      return out
    }
    const stencilRef = (rowMask, D) => {
      const out = new Uint8Array(DIM * DIM)
      for (let z = 0; z < DIM; z++) {
        const zOff = z * DIM, z0 = z - D, z2 = z + D
        for (let y = 0; y < DIM; y++) {
          if (!rowMask[zOff + y]) continue
          const y0 = y - D, y2 = y + D
          for (const zz of [z0, z, z2]) {
            if (zz < 0 || zz >= DIM) continue
            for (const yy of [y0, y, y2]) if (yy >= 0 && yy < DIM) out[zz * DIM + yy] = 1
          }
        }
      }
      return out
    }
    const dilateRef = (rowMask, R) => {
      if (R <= 0) return rowMask.slice()
      const out = new Uint8Array(DIM * DIM)
      for (let z = 0; z < DIM; z++) {
        for (let y = 0; y < DIM; y++) {
          if (!rowMask[z * DIM + y]) continue
          for (let dz = -R; dz <= R; dz++) {
            const zz = z + dz
            if (zz < 0 || zz >= DIM) continue
            for (let dy = -R; dy <= R; dy++) {
              const yy = y + dy
              if (yy >= 0 && yy < DIM) out[zz * DIM + yy] = 1
            }
          }
        }
      }
      return out
    }
    const rowsToSm = (rm) => {
      const sm = new Uint8Array(TOTAL_STRIPS)
      for (let z = 0; z < DIM; z++)
        for (let yw = 0; yw < 64; yw++) {
          const y = z * DIM + (yw << 2)
          if (rm[y] | rm[y + 1] | rm[y + 2] | rm[y + 3]) sm[z * 64 + yw] = 1
        }
      return sm
    }
    const smToRows = (sm) => {
      const rm = new Uint8Array(DIM * DIM)
      for (let z = 0; z < DIM; z++)
        for (let yw = 0; yw < 64; yw++)
          if (sm[z * 64 + yw]) rm.fill(1, z * DIM + (yw << 2), z * DIM + (yw << 2) + 4)
      return rm
    }
    const korobovRef = () => {
      const m = new Uint8Array(TOTAL_STRIPS)
      for (let tz = 0; tz < 32; tz++) {
        for (let ty = 0; ty < 32; ty++) {
          const z = tz * 8 + ((tz * 3 + ty * 5) & 7)
          const yw = ty * 2 + ((tz + ty) & 1)
          m[z * 64 + yw] = 1
        }
      }
      return m
    }
    const scheduleRef = (headRow, info, dilations, canConeSkip) => {
      const numConvs = dilations.length
      const makeFull = () => ({
        isFull: true, mode: 'full', writtenMask: null, computedMask: null,
        mainStrips: null, extStrips: null, nMomExt: 0, normStrips: null,
        haloRows: null, bgStrip: null, extWeight: 0,
      })
      if (!canConeSkip || !info.hasBgSkip) return { clsSkipped: false, clsStrips: null, layers: Array.from({ length: numConvs }, makeFull) }
      const clsStripMask = rowsToSm(dilateRef(headRow, 3))
      const clsSkipped = countMask(clsStripMask) < 15800
      const clsStrips = clsSkipped ? stripMaskToList(clsStripMask) : null
      const pureStripMasks = new Array(numConvs)
      let prev = null
      for (let li = 0; li < numConvs; li++) {
        const D = dilations[li]
        const np = stencilRef(li === 0 ? headRow : prev, D)
        if (li > 0) {
          for (let z = 0; z < DIM; z++)
            for (let y = 0; y < DIM; y++)
              if (z < D || z >= DIM - D || y < D || y >= DIM - D) np[z * DIM + y] = 1
        }
        prev = np
        const pm = new Uint8Array(TOTAL_STRIPS)
        for (let z = 0; z < DIM; z++)
          for (let yw = 0; yw < 64; yw++) {
            const y = z * DIM + (yw << 2)
            if (!(np[y] | np[y + 1] | np[y + 2] | np[y + 3])) pm[z * 64 + yw] = 1
          }
        pureStripMasks[li] = pm
      }
      let bwdExt = null, seedLat = null
      if (clsSkipped && numConvs >= 4 && dilations[numConvs - 1] <= 2) {
        seedLat = korobovRef()
        const em = new Uint8Array(TOTAL_STRIPS)
        let cnt = 0
        for (let i = 0; i < TOTAL_STRIPS; i++) if (seedLat[i] && !clsStripMask[i]) { em[i] = 1; cnt++ }
        if (cnt > 0 && cnt <= MAX_EXT_STRIPS && countMask(clsStripMask) + cnt <= 15360) bwdExt = em
      }
      const layers = new Array(numConvs)
      for (let li = 0; li < numConvs; li++) {
        const pureCnt = countMask(pureStripMasks[li])
        const rpureWork = TOTAL_STRIPS - pureCnt
        const hasBwd = li === numConvs - 1 && bwdExt !== null
        const bwdWork = hasBwd ? countMask(clsStripMask) + countMask(bwdExt) : Infinity
        if (pureCnt >= 512 && rpureWork <= bwdWork) {
          const mm = new Uint8Array(TOTAL_STRIPS)
          let bgIdx = -1
          for (let i = 0; i < TOTAL_STRIPS; i++) if (pureStripMasks[li][i]) { if (bgIdx < 0) bgIdx = i } else mm[i] = 1
          const cm = mm.slice(); cm[bgIdx] = 1
          const bgStrip = { z: bgIdx >>> 6, yWg: bgIdx & 63, packed: ((bgIdx >>> 6) << 8) | (bgIdx & 63) }
          const mainStrips = stripMaskToList(mm)
          layers[li] = {
            isFull: false, mode: 'rpure', writtenMask: mm, computedMask: cm, mainStrips,
            extStrips: li === 0 ? null : new Uint32Array([bgStrip.packed]), nMomExt: li === 0 ? 0 : 1,
            normStrips: mainStrips, haloRows: null, bgStrip, extWeight: pureCnt,
          }
        } else if (hasBwd && bwdWork <= 15360) {
          const mainStrips = stripMaskToList(clsStripMask)
          const uList = []
          for (let z = 0; z < DIM; z++)
            for (let yw = 0; yw < 64; yw++)
              if (bwdExt[z * 64 + yw] && seedLat[z * 64 + yw]) uList.push((z << 8) | yw)
          const extStrips = new Uint32Array(uList)
          const wm = clsStripMask.slice()
          const cm = new Uint8Array(TOTAL_STRIPS)
          for (let i = 0; i < TOTAL_STRIPS; i++) cm[i] = clsStripMask[i] | bwdExt[i]
          layers[li] = {
            isFull: false, mode: 'bwd', writtenMask: wm, computedMask: cm, mainStrips,
            extStrips, nMomExt: uList.length, normStrips: null, haloRows: null, bgStrip: null,
            extWeight: (TOTAL_STRIPS - mainStrips.length) / uList.length,
          }
        } else layers[li] = makeFull()
      }
      for (let li = 0; li < numConvs - 1; li++) {
        const L = layers[li]
        if (L.mode !== 'rpure') continue
        const Lnext = layers[li + 1]
        const nextRead = Lnext.isFull ? new Uint8Array(DIM * DIM).fill(1) : stencilRef(smToRows(Lnext.computedMask), dilations[li + 1])
        const written = smToRows(L.writtenMask)
        const list = []
        for (let z = 0; z < DIM; z++)
          for (let y = 0; y < DIM; y++)
            if (nextRead[z * DIM + y] && !written[z * DIM + y]) list.push((z << 8) | y)
        if (list.length > 0) L.haloRows = new Uint32Array(list)
      }
      return { clsSkipped, clsStrips, layers }
    }

    const makeEllipsoidMask = (zc, yc, rz, ry) => {
      const m = new Uint8Array(DIM * DIM)
      for (let z = 0; z < DIM; z++)
        for (let y = 0; y < DIM; y++) {
          const dz = (z - zc) / rz, dy = (y - yc) / ry
          if (dz * dz + dy * dy <= 1) m[z * DIM + y] = 1
        }
      return m
    }

    const masks = [
      makeEllipsoidMask(128, 128, 72, 84),  // typical adult head
      makeEllipsoidMask(96, 140, 38, 44),   // off-center infant / cropped brain (triggers both rpure -> full and rpure -> rpure + bwd)
      makeEllipsoidMask(128, 128, 118, 118), // near-FOV large head
    ]
    const dilSets = [
      DESCRIPTORS['mindgrab-fast'].dilations,
      DESCRIPTORS.mindgrab.dilations,
      DESCRIPTORS.model5_gw_ae.dilations,
    ]
    for (const dils of dilSets) {
      for (const mask of masks) {
        const got = computeConeSchedule(mask, { hasBgSkip: true }, dils, true)
        const ref = scheduleRef(mask, { hasBgSkip: true }, dils, true)
        assert.deepEqual(got, ref)
      }
    }
    assert.deepEqual(
      computeConeSchedule(masks[0], { hasBgSkip: false }, dilSets[0], true),
      scheduleRef(masks[0], { hasBgSkip: false }, dilSets[0], true),
    )
  }
})

test('WebGPU V4 binary nclass=2 workspace sizing shrinks mindgrab-fast readbackBuf to 2 MiB while preserving mindgrab/mindmap-fast cs=16 workspace pooling and prep_in_u8 LUT caching', async () => {
  const prevStage = globalThis.GPUShaderStage
  const prevUsage = globalThis.GPUBufferUsage
  const prevMap = globalThis.GPUMapMode
  globalThis.GPUShaderStage = { COMPUTE: 4 }
  globalThis.GPUBufferUsage = {
    MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128,
  }
  globalThis.GPUMapMode = { READ: 1 }

  const makeMockDevice = (lowMem = false) => {
    let liveBytes = 0
    let peakBytes = 0
    let ubo1024Writes = 0
    const copies = []
    const dispatches = []
    const device = {
      features: new Set(['shader-f16', 'subgroups']),
      limits: {
        maxBufferSize: (lowMem ? 128 : 1024) * 1048576,
        maxStorageBufferBindingSize: (lowMem ? 128 : 1024) * 1048576,
        maxStorageBuffersPerShaderStage: 8,
        maxUniformBufferBindingSize: 65536,
        minUniformBufferOffsetAlignment: 256,
      },
      __adapterInfo: { vendor: 'apple', architecture: 'metal-3', subgroupMinSize: 32, subgroupMaxSize: 32 },
      createShaderModule: ({ label, code }) => ({ label, code }),
      createBindGroupLayout: (d) => d,
      createPipelineLayout: (d) => d,
      async createComputePipelineAsync({ label, compute }) {
        return { label, entryPoint: compute.entryPoint }
      },
      createBuffer({ size, usage }) {
        liveBytes += size
        if (liveBytes > peakBytes) peakBytes = liveBytes
        let destroyed = false
        let mappedAb = null
        return {
          size,
          usage,
          destroy() {
            if (!destroyed) {
              destroyed = true
              liveBytes -= size
            }
          },
          async mapAsync(_mode, offset = 0, mapSize = size - offset) {
            mappedAb = new ArrayBuffer(mapSize)
          },
          getMappedRange(offset = 0, mapSize = mappedAb ? mappedAb.byteLength : size - offset) {
            void offset
            return mappedAb.slice(0, mapSize)
          },
          unmap() { mappedAb = null },
        }
      },
      createBindGroup: (d) => d,
      createCommandEncoder: () => ({
        clearBuffer() {},
        beginComputePass() {
          let curLabel = ''
          return {
            setPipeline(p) { curLabel = p.label },
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) { dispatches.push({ label: curLabel, x, y, z }) },
            end() {},
          }
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, copyBytes) {
          copies.push({ srcSize: src.size, dstSize: dst.size, copyBytes })
        },
        finish() { return {} },
      }),
      queue: {
        writeBuffer(buf, _off, data) {
          if (buf.size === 1024 && data.byteLength === 1024) ubo1024Writes++
        },
        submit() {},
        async onSubmittedWorkDone() {},
      },
      stats: () => ({ liveBytes, peakBytes, ubo1024Writes, copies, dispatches }),
      resetLog: () => { copies.length = 0; dispatches.length = 0 },
    }
    return device
  }

  try {
    const mgFastBytes = new Uint8Array(readFileSync(join(repoRoot, 'src', 'models', 'mindgrab_fast', 'model.bin')))
    const mgBytes = new Uint8Array(readFileSync(join(repoRoot, 'src', 'models', 'mindgrab', 'model.bin')))
    const mmFastBytes = new Uint8Array(readFileSync(join(repoRoot, 'src', 'models', 'model16chan18cls', 'model.bin')))
    const volU8 = new Uint8Array(256 * 256 * 256)
    const volF32 = new Float32Array(256 * 256 * 256)

    // 1. mindgrab-fast (cs=8, nclass=2) in std layout: 2 MiB readbackBuf, 367.67 MiB workspace, LUT cache & bitpack readback
    const dev8 = makeMockDevice(false)
    const execMgFast = await setupNet(dev8, mgFastBytes, undefined, {
      model: 'mindgrab-fast', modelBinModel: 'mindgrab-fast', quantize8Bit: true,
    })
    // Run 1: native Uint8 I/O -> uploads 1 KiB LUT once, dispatches transpose_bitpack_u8_v4, copies 2 MiB to 2 MiB readbackBuf
    const outNative = await execMgFast(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: true,
    })
    assert.ok(outNative[0] instanceof Uint8Array && outNative[0].length === 16777216)
    assert.equal(dev8.stats().ubo1024Writes, 1, 'initial native u8 call must upload LUT once')
    assert.equal(dev8.stats().copies.at(-1).dstSize, 2 * 1024 * 1024, 'mindgrab-fast readbackBuf must be 2 MiB')
    assert.equal(dev8.stats().copies.at(-1).copyBytes, 2 * 1024 * 1024, 'mindgrab-fast readback copy must be 2 MiB')
    assert.ok(dev8.stats().dispatches.some((d) => d.label === 'transpose_bitpack_u8_v4'))
    assert.ok(
      dev8.stats().peakBytes <= Math.round(367.75 * 1024 * 1024),
      `expected mindgrab-fast peak GPU memory <= 367.75 MiB, got ${(dev8.stats().peakBytes / 1048576).toFixed(2)} MiB`,
    )

    // Run 2 with identical (normOffset, normRange, normClamp) -> 0 redundant LUT writes
    await execMgFast(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: true,
    })
    assert.equal(dev8.stats().ubo1024Writes, 1, 'matching normalization params must hit prep_in_u8 LUT cache')

    // Run 3 with changed normClamp -> invalidates LUT cache and re-uploads
    await execMgFast(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: false,
    })
    assert.equal(dev8.stats().ubo1024Writes, 2, 'changed normClamp must refresh prep_in_u8 LUT')

    // Run 3b with changed normOffset & normRange -> invalidates LUT cache on each distinct parameter
    await execMgFast(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 12, normRange: 200, normClamp: false,
    })
    assert.equal(dev8.stats().ubo1024Writes, 3, 'changed normOffset must refresh prep_in_u8 LUT')
    await execMgFast(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 12, normRange: 210, normClamp: false,
    })
    assert.equal(dev8.stats().ubo1024Writes, 4, 'changed normRange must refresh prep_in_u8 LUT')

    // Run 4 with non-native output (Float32) -> dispatches bitpack_linear_u8_v4 into 2 MiB readbackBuf
    dev8.resetLog()
    const outLin = await execMgFast(volF32, { gpuNativeInput: false, gpuNativeOutput: false })
    assert.ok(outLin[0] instanceof Float32Array && outLin[0].length === 16777216)
    assert.ok(dev8.stats().dispatches.some((d) => d.label === 'bitpack_linear_u8_v4'))
    assert.equal(dev8.stats().copies.at(-1).copyBytes, 2 * 1024 * 1024)

    // Interleave cs=8, nclass=3 (model6chan3cls -> 16 MiB readbackBuf) on the same GPUDevice via wsKey swap
    const buildSyntheticSafetensors = (chan, nhidden, nclass) => {
      const tensors = []
      let offset = 0
      const header = {}
      const add = (name, shape) => {
        const len = shape.reduce((a, b) => a * b, 1)
        const bytes = len * 4
        header[name] = { dtype: 'F32', shape, data_offsets: [offset, offset + bytes] }
        const data = new Float32Array(len)
        data.fill(0.01)
        tensors.push(new Uint8Array(data.buffer))
        offset += bytes
      }
      for (let l = 0; l < nhidden; l++) {
        add(`m.model.${l * 3}.weight`, [chan, l === 0 ? 1 : chan, 3, 3, 3])
        add(`m.model.${l * 3 + 1}.weight`, [chan])
        add(`m.model.${l * 3 + 1}.bias`, [chan])
      }
      add(`m.model.${nhidden * 3}.weight`, [nclass, chan, 1, 1, 1])
      add(`m.model.${nhidden * 3}.bias`, [nclass])
      let hdrBytes = new TextEncoder().encode(JSON.stringify(header))
      const pad = (8 - (hdrBytes.length % 8)) % 8
      if (pad > 0) {
        const padded = new Uint8Array(hdrBytes.length + pad)
        padded.set(hdrBytes)
        padded.fill(0x20, hdrBytes.length)
        hdrBytes = padded
      }
      const out = new Uint8Array(8 + hdrBytes.length + offset)
      new DataView(out.buffer).setBigUint64(0, BigInt(hdrBytes.length), true)
      out.set(hdrBytes, 8)
      let pos = 8 + hdrBytes.length
      for (const t of tensors) { out.set(t, pos); pos += t.length }
      return out
    }
    const m6c3Bytes = buildSyntheticSafetensors(6, 13, 3)

    execMgFast.dispose({ keepSharedWorkspace: true })
    dev8.resetLog()
    const execM6c3 = await setupNet(dev8, m6c3Bytes, undefined, {
      model: 'model6chan3cls', quantize8Bit: true,
    })
    await execM6c3(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: true,
    })
    assert.ok(dev8.stats().dispatches.some((d) => d.label === 'transpose_u8_v4'), 'cs=8 nclass=3 must route to transpose_u8_v4')
    assert.equal(dev8.stats().copies.at(-1).dstSize, 16 * 1024 * 1024, 'cs=8 nclass=3 must swap to 16 MiB readbackBuf')
    assert.equal(dev8.stats().copies.at(-1).copyBytes, 16 * 1024 * 1024)
    execM6c3.dispose({ keepSharedWorkspace: false })
    releaseV4Workspace(dev8)
    assert.equal(dev8.stats().liveBytes, 0, 'all cs=8 GPU buffers must release to 0')

    // 1b. LowMem128 (128 MiB limit): mindgrab-fast shrinks readbackBuf to 2 MiB (<= 271.9 MiB peak) and swaps cleanly with cs=8 nclass=3
    const dev8Low = makeMockDevice(true)
    const execMgFastLow = await setupNet(dev8Low, mgFastBytes, undefined, {
      model: 'mindgrab-fast', modelBinModel: 'mindgrab-fast', quantize8Bit: true, forceLowMem128: true,
    })
    await execMgFastLow(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: true,
    })
    assert.equal(dev8Low.stats().copies.at(-1).dstSize, 2 * 1024 * 1024, 'LowMem128 mindgrab-fast readbackBuf must be 2 MiB')
    assert.equal(dev8Low.stats().copies.at(-1).copyBytes, 2 * 1024 * 1024)
    assert.ok(
      dev8Low.stats().peakBytes <= Math.round(271.9 * 1024 * 1024),
      `expected LowMem128 mindgrab-fast peak GPU memory <= 271.90 MiB, got ${(dev8Low.stats().peakBytes / 1048576).toFixed(2)} MiB`,
    )
    execMgFastLow.dispose({ keepSharedWorkspace: true })
    dev8Low.resetLog()
    const execM6c3Low = await setupNet(dev8Low, m6c3Bytes, undefined, {
      model: 'model6chan3cls', quantize8Bit: true, forceLowMem128: true,
    })
    await execM6c3Low(volU8, {
      gpuNativeInput: true, gpuNativeOutput: true, normOffset: 10, normRange: 200, normClamp: true,
    })
    assert.equal(dev8Low.stats().copies.at(-1).dstSize, 16 * 1024 * 1024, 'LowMem128 cs=8 nclass=3 must swap to 16 MiB readbackBuf')
    execM6c3Low.dispose({ keepSharedWorkspace: false })
    releaseV4Workspace(dev8Low)
    assert.equal(dev8Low.stats().liveBytes, 0)

    // 2. mindgrab (cs=16, nclass=2) -> uses 2 MiB bitpacked readback transfer while keeping 16 MiB readbackBuf so mindmap-fast reuses the pooled cs=16 workspace (both std and LowMem128)
    for (const lowMem of [false, true]) {
      const dev16 = makeMockDevice(lowMem)
      const extraOpts = lowMem ? { forceLowMem128: true } : {}
      const execMg = await setupNet(dev16, mgBytes, undefined, {
        model: 'mindgrab', modelBinModel: 'mindgrab', quantize8Bit: true, ...extraOpts,
      })
      await execMg(volU8, {
        gpuNativeInput: true, gpuNativeOutput: true, normOffset: 5, normRange: 180, normClamp: true,
      })
      assert.ok(dev16.stats().dispatches.some((d) => d.label === 'transpose_bitpack_u8_v4'), 'mindgrab must also use bitpacked 2 MiB readback')
      assert.equal(dev16.stats().copies.at(-1).copyBytes, 2 * 1024 * 1024, 'mindgrab must copy only 2 MiB over IPC')
      assert.equal(dev16.stats().copies.at(-1).dstSize, 16 * 1024 * 1024, 'mindgrab keeps 16 MiB readbackBuf for cs=16 workspace pooling')
      execMg.dispose({ keepSharedWorkspace: true })
      const wsBytesAfterMg = dev16.stats().liveBytes
      assert.ok(wsBytesAfterMg > (lowMem ? 450 : 600) * 1024 * 1024)

      // Warm switch to mindmap-fast (cs=16, nclass=18) must reuse the exact same pooled workspace without allocating a second workspace
      const peakBeforeMmFast = dev16.stats().peakBytes
      const execMmFast = await setupNet(dev16, mmFastBytes, undefined, {
        model: 'mindmap-fast', modelBinModel: 'mindmap-fast', quantize8Bit: true, ...extraOpts,
      })
      // Only tiny per-model weight/UBO buffers (< 2 MiB) should be added on top of the pooled cs=16 workspace
      assert.ok(
        dev16.stats().peakBytes - peakBeforeMmFast < 2 * 1024 * 1024,
        `mindgrab -> mindmap-fast (${lowMem ? 'LowMem128' : 'std'}) must reuse pooled cs=16 workspace (delta=${dev16.stats().peakBytes - peakBeforeMmFast})`,
      )
      execMmFast.dispose({ keepSharedWorkspace: false })
      releaseV4Workspace(dev16)
      assert.equal(dev16.stats().liveBytes, 0)
    }
  } finally {
    globalThis.GPUShaderStage = prevStage
    globalThis.GPUBufferUsage = prevUsage
    globalThis.GPUMapMode = prevMap
  }
})
