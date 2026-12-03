#!/usr/bin/env node
// Real-browser verification of WebGL2 hardening:
//   1. Explicit backend:'webgl2' reports 0x0507 (Linux/Mesa GL_CONTEXT_LOST) as
//      context loss even when Firefox has not flipped isContextLost() yet, and
//      never silently downgrades to CPU.
//   2. backend:'auto' automatically falls back to threaded WASM CPU on 0x0507
//      context loss (both in-thread and inside the persistent Web Worker),
//      produces bit-exact CPU output, and remembers WebGL2 unhealthy for the
//      session until disposeWorker().
//   3. backend:'auto' falls back to CPU on VRAM GL_OUT_OF_MEMORY (0x0505) after
//      the 128 MiB capability probe succeeds.
//   4. Non-WebGL2 failures (corrupt NIfTI) do NOT trigger spurious CPU fallback.
//   5. segmentTissues (PVE) runs with per-64-slice WebGL2 pacing and falls back
//      to CPU on 0x0507 under backend:'auto'.
//   6. Optional Firefox Fingerprinting Protection check (BC_TEST_FIREFOX_RFP=1)
//      reproducing "Intel(R) HD Graphics 400, or similar".
//   7. Optional forced-pacing bit-exact equivalence (BC_TEST_PACED_DIR) and
//      software-rasteriser slow-abort auto-fallback (BC_TEST_SLOW_DIR).

import { existsSync, mkdirSync, readFileSync, writeFileSync, mkdtempSync, copyFileSync, rmSync } from 'node:fs'
import { dirname, join, normalize, resolve, sep } from 'node:path'
import { tmpdir } from 'node:os'
import { createRequire } from 'node:module'
import { pathToFileURL, fileURLToPath } from 'node:url'
import { createServer } from 'node:http'
import { gunzipSync } from 'node:zlib'

const here = dirname(fileURLToPath(import.meta.url))
const repo = resolve(here, '..', '..')
const dist = join(here, '..', 'dist')

const root = [
  process.env.BC_PLAYWRIGHT_ROOT,
  join(repo, '..', 'brainchop-test'),
  join(repo, '..', 'brainchop-v4-app'),
].filter(Boolean).find((r) => existsSync(join(r, 'node_modules', 'playwright')))
if (!root) { console.error('playwright not found; set BC_PLAYWRIGHT_ROOT'); process.exit(2) }
const require = createRequire(pathToFileURL(join(root, 'package.json')))
const playwright = require('playwright')

const browserName = process.env.BC_TEST_BROWSER || 'chromium'
const firefoxRfp = process.env.BC_TEST_FIREFOX_RFP === '1'
const skipSlowCpu = process.env.BC_SKIP_SLOW_CPU === '1'
const pacedDir = process.env.BC_TEST_PACED_DIR || ''
const slowDir = process.env.BC_TEST_SLOW_DIR || ''

let failures = 0
function check(ok, label, detail = '') {
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? ' -- ' + detail : ''}`)
  if (!ok) failures++
}

const stage = mkdtempSync(join(tmpdir(), 'bc-gl-harden-'))
process.on('exit', () => {
  try { rmSync(stage, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }) }
  catch (e) { console.error(`could not remove ${stage}: ${e.message}`) }
})

const stageFiles = [
  'index.js', 'worker.js', 'mindgrab.js', 'worker-mindgrab.js',
  'mindmap-fast.js', 'worker-mindmap-fast.js', '16chan18cls.js', 'worker-16chan18cls.js',
  'mindmap.js', 'worker-mindmap.js', 'mindsnap.js', 'worker-mindsnap.js',
  ...['mindgrab', 'mindmap-fast', 'mindmap', 'mindsnap'].map((m) => join('models', `${m}.bin`)),
  ...['mindgrab', 'mindmap-fast', 'mindmap', 'mindsnap'].flatMap((m) =>
    ['.js', '.wasm'].flatMap((e) => [`brainchop-${m}-gl${e}`, `brainchop-${m}${e}`])),
]
mkdirSync(join(stage, 'models'), { recursive: true })
for (const f of stageFiles) {
  if (!existsSync(join(dist, f))) { console.error(`missing dist/${f}; run npm run build`); process.exit(2) }
  copyFileSync(join(dist, f), join(stage, f))
}
for (const f of ['t1_2mm.nii.gz', 't1_crop.nii.gz']) {
  copyFileSync(join(repo, 'test', f), join(stage, f))
}
if (pacedDir) {
  mkdirSync(join(stage, 'paced'), { recursive: true })
  for (const f of ['brainchop-mindgrab-gl.js', 'brainchop-mindgrab-gl.wasm']) {
    copyFileSync(join(pacedDir, f), join(stage, 'paced', f))
  }
}
if (slowDir) {
  mkdirSync(join(stage, 'slow'), { recursive: true })
  for (const f of ['brainchop-mindmap-fast-gl.js', 'brainchop-mindmap-fast-gl.wasm']) {
    copyFileSync(join(slowDir, f), join(stage, 'slow', f))
  }
  for (const f of ['brainchop-mindmap-fast.js', 'brainchop-mindmap-fast.wasm']) {
    copyFileSync(join(dist, f), join(stage, 'slow', f))
  }
}
writeFileSync(join(stage, 'index.html'), '<!doctype html><title>webgl2 hardening</title>')

const types = {
  '.html': 'text/html', '.js': 'text/javascript',
  '.wasm': 'application/wasm', '.gz': 'application/gzip', '.bin': 'application/octet-stream',
}
const received = new Map()
const server = createServer((req, res) => {
  if (req.method === 'POST') {
    const chunks = []
    req.on('data', (c) => chunks.push(c))
    req.on('end', () => {
      received.set(req.url.slice(1), Buffer.concat(chunks))
      res.writeHead(204); res.end()
    })
    return
  }
  const raw = req.url === '/' ? '/index.html' : decodeURIComponent(req.url.split('?')[0])
  const file = join(stage, normalize(raw).replace(/^(\.\.[/\\])+/, ''))
  if (!file.startsWith(stage + sep) || !existsSync(file)) { res.writeHead(404); res.end(); return }
  const ext = file.slice(file.lastIndexOf('.'))
  res.writeHead(200, {
    'Content-Type': types[ext] ?? 'application/octet-stream',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
  })
  res.end(readFileSync(file))
})
await new Promise((r) => server.listen(0, '127.0.0.1', r))
const origin = `http://127.0.0.1:${server.address().port}`

const launchArgs = { headless: process.env.BC_WGSL_HEADLESS === '1' }
if (browserName === 'chromium') {
  launchArgs.args = ['--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu']
  if (process.env.BC_CHROME_EXECUTABLE) launchArgs.executablePath = process.env.BC_CHROME_EXECUTABLE
} else if (browserName === 'firefox' && firefoxRfp) {
  launchArgs.firefoxUserPrefs = { 'privacy.resistFingerprinting': true }
}

console.log(`WebGL2 hardening suite: browser=${browserName}${firefoxRfp ? ' (RFP=true)' : ''}`)
const browser = await playwright[browserName].launch(launchArgs)
const page = await browser.newPage()
page.on('pageerror', (e) => console.error('  pageerror:', e.message))
await page.goto(`${origin}/index.html`, { waitUntil: 'domcontentloaded' })

function diffVoxels(gotGzOrRaw, refPath) {
  const plain = gotGzOrRaw[0] === 0x1f && gotGzOrRaw[1] === 0x8b ? gunzipSync(gotGzOrRaw) : gotGzOrRaw
  const want = gunzipSync(readFileSync(refPath))
  if (plain.length !== want.length) return Infinity
  let differ = 0
  for (let i = 352; i < want.length; i++) if (plain[i] !== want[i]) differ++
  return differ
}

try {
  // 0. If Firefox RFP is enabled, verify we actually reproduced the spoofed GPU string
  if (browserName === 'firefox' && firefoxRfp) {
    const rfp = await page.evaluate(async ({ origin }) => {
      const { checkWebgl2Support, segment } = await import(`${origin}/index.js`)
      const report = checkWebgl2Support('mindgrab')
      const bytes = await (await fetch(`${origin}/t1_crop.nii.gz`)).arrayBuffer()
      const log = []
      const out = await segment(bytes, { model: 'mindgrab', backend: 'auto', worker: true, onLog: (l) => log.push(l) })
      await fetch(`${origin}/rfp-mindgrab`, { method: 'POST', body: out.image })
      return { renderer: report.renderer, supported: report.supported, backend: out.backend, elapsedMs: Math.round(out.elapsedMs), log }
    }, { origin })
    const differ = diffVoxels(received.get('rfp-mindgrab'), join(repo, 'test', 'bet.nii.gz'))
    check(rfp.supported && differ <= 64,
      `Firefox RFP mindgrab succeeds (renderer="${rfp.renderer}")`,
      `backend=${rfp.backend}, differ=${differ} (budget 64), ${rfp.elapsedMs} ms`)
  }

  // 1. Explicit backend:'webgl2' with injected 0x0507 on label readback (isContextLost still false)
  {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment } = await import(`${origin}/index.js`)
      const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
      const proto = WebGL2RenderingContext.prototype
      const origReadPixels = proto.readPixels
      const origGetError = proto.getError
      let inject0507 = false
      proto.readPixels = function (...args) {
        if (args[2] === 2048 && args[3] === 2048) inject0507 = true
        return origReadPixels.apply(this, args)
      }
      proto.getError = function () {
        if (inject0507) { inject0507 = false; return 0x0507 }
        return origGetError.call(this)
      }
      try {
        await segment(bytes, { model: '16chan18cls', backend: 'webgl2' })
        return { threw: false }
      } catch (e) {
        return { threw: true, code: e.code, message: e.message, log: e.log || [] }
      } finally {
        proto.readPixels = origReadPixels
        proto.getError = origGetError
      }
    }, { origin })
    check(
      r.threw && r.code === 'inference-failed' && /WebGL2 context was lost/i.test(r.message) &&
      r.log.some((l) => /GL context was lost during label readback/i.test(l)),
      'explicit backend:"webgl2" maps 0x0507 to clear context-loss error without falling back',
      r.message,
    )
  }

  // 2. backend:'auto' in-thread recovers from 0x0507 via CPU + sticky unhealthy session state
  if (!skipSlowCpu) {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment, disposeWorker } = await import(`${origin}/index.js`)
      disposeWorker()
      const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
      const origGpuDesc = Object.getOwnPropertyDescriptor(Navigator.prototype, 'gpu')
      Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
      const proto = WebGL2RenderingContext.prototype
      const origReadPixels = proto.readPixels
      const origGetError = proto.getError
      let inject0507 = false
      let readPixelsCalls = 0
      proto.readPixels = function (...args) {
        readPixelsCalls++
        if (readPixelsCalls === 1) inject0507 = true // trigger on very first pace sync!
        return origReadPixels.apply(this, args)
      }
      proto.getError = function () {
        if (inject0507) { inject0507 = false; return 0x0507 }
        return origGetError.call(this)
      }
      const log1 = [], prog1 = [], log2 = []
      try {
        const out1 = await segment(bytes, {
          model: '16chan18cls',
          backend: 'auto',
          onLog: (l) => log1.push(l),
          onProgress: (ev) => prog1.push(ev),
        })
        await fetch(`${origin}/auto-0507-1`, { method: 'POST', body: out1.image })

        // Second call in the same session should skip WebGL2 completely (sticky unhealthy)
        const out2 = await segment(bytes, {
          model: '16chan18cls',
          backend: 'auto',
          onLog: (l) => log2.push(l),
        })
        await fetch(`${origin}/auto-0507-2`, { method: 'POST', body: out2.image })
        return {
          backend1: out1.backend, backend2: out2.backend,
          log1, prog1, log2,
        }
      } finally {
        proto.readPixels = origReadPixels
        proto.getError = origGetError
        if (origGpuDesc) Object.defineProperty(Navigator.prototype, 'gpu', origGpuDesc)
        delete navigator.gpu
        disposeWorker()
      }
    }, { origin })
    const d1 = diffVoxels(received.get('auto-0507-1'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
    const d2 = diffVoxels(received.get('auto-0507-2'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
    check(
      r.backend1 === 'cpu' && d1 === 0 &&
      r.log1.some((l) => /GL context was lost during conv pace sync/i.test(l)) &&
      r.log1.some((l) => /falling back to threaded CPU backend/i.test(l)) &&
      r.prog1.some((e) => e.stage === 'load' && /switching to CPU/i.test(e.message || '')),
      'auto in-thread fails fast on 0x0507 pace sync and completes bit-exact on CPU',
      `backend=${r.backend1}, differ=${d1}`,
    )
    check(
      r.backend2 === 'cpu' && d2 === 0 && !r.log2.some((l) => /using webgl2 backend/i.test(l)),
      'sticky session fallback skips WebGL2 on subsequent auto runs',
      `backend2=${r.backend2}, differ=${d2}`,
    )
  }

  // 3. backend:'auto' inside worker:true (exact brainchop.org execution path) recovers from 0x0507
  if (!skipSlowCpu) {
    const workerPath = join(stage, 'worker.js')
    const originalWorker = readFileSync(workerPath, 'utf8')
    const prelude = `
      Object.defineProperty(self.navigator, 'gpu', { value: undefined, configurable: true });
      {
        const proto = WebGL2RenderingContext.prototype;
        const origRP = proto.readPixels;
        const origGE = proto.getError;
        let armed = false;
        let calls = 0;
        proto.readPixels = function (...args) {
          calls++;
          if (calls === 1) armed = true;
          return origRP.apply(this, args);
        };
        proto.getError = function () {
          if (armed) { armed = false; return 0x0507; }
          return origGE.call(this);
        };
      }
    `
    writeFileSync(workerPath, prelude + '\n' + originalWorker)
    try {
      const r = await page.evaluate(async ({ origin }) => {
        const { segment, disposeWorker } = await import(`${origin}/index.js`)
        disposeWorker()
        const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
        const log1 = [], prog1 = [], log2 = []
        const out1 = await segment(bytes, {
          model: '16chan18cls',
          backend: 'auto',
          worker: true,
          onLog: (l) => log1.push(l),
          onProgress: (ev) => prog1.push(ev),
        })
        await fetch(`${origin}/worker-0507-1`, { method: 'POST', body: out1.image })
        const out2 = await segment(bytes, {
          model: '16chan18cls',
          backend: 'auto',
          worker: true,
          onLog: (l) => log2.push(l),
        })
        await fetch(`${origin}/worker-0507-2`, { method: 'POST', body: out2.image })
        disposeWorker()
        return {
          backend1: out1.backend, worker1: out1.ranInWorker,
          backend2: out2.backend, worker2: out2.ranInWorker,
          log1, prog1, log2,
        }
      }, { origin })
      const d1 = diffVoxels(received.get('worker-0507-1'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
      const d2 = diffVoxels(received.get('worker-0507-2'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
      check(
        r.worker1 && r.backend1 === 'cpu' && d1 === 0 &&
        r.log1.some((l) => /falling back to threaded CPU backend/i.test(l)) &&
        r.prog1.some((e) => /switching to CPU/i.test(e.message || '')),
        'auto worker:true recovers from 0x0507 via nested-pthread CPU fallback',
        `backend=${r.backend1}, differ=${d1}`,
      )
      check(
        r.worker2 && r.backend2 === 'cpu' && d2 === 0 && !r.log2.some((l) => /using webgl2 backend/i.test(l)),
        'persistent worker remembers WebGL2 unhealthy on second run',
        `backend2=${r.backend2}, differ=${d2}`,
      )
    } finally {
      writeFileSync(workerPath, originalWorker)
    }
  }

  // 4. VRAM GL_OUT_OF_MEMORY (0x0505) on 1 GiB activation allocation after 128 MiB probe succeeds
  if (!skipSlowCpu) {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment, disposeWorker } = await import(`${origin}/index.js`)
      disposeWorker()
      const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
      Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
      const proto = WebGL2RenderingContext.prototype
      const origTex3D = proto.texStorage3D
      const origGetError = proto.getError
      let calls = 0, oom = false
      proto.texStorage3D = function (...args) {
        calls++
        // 1 = 128 MiB probe, 2 = input_tex, 3 = first activation plane -> fail with OOM!
        if (calls >= 3) { oom = true; return }
        return origTex3D.apply(this, args)
      }
      proto.getError = function () {
        if (oom) { oom = false; return 0x0505 }
        return origGetError.call(this)
      }
      const log = []
      try {
        const out = await segment(bytes, { model: '16chan18cls', backend: 'auto', onLog: (l) => log.push(l) })
        await fetch(`${origin}/auto-oom`, { method: 'POST', body: out.image })
        return { backend: out.backend, log }
      } finally {
        proto.texStorage3D = origTex3D
        proto.getError = origGetError
        delete navigator.gpu
        disposeWorker()
      }
    }, { origin })
    const d = diffVoxels(received.get('auto-oom'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
    check(
      r.backend === 'cpu' && d === 0 &&
      r.log.some((l) => /activation texture allocation failed \(GL error 0x0505\)/i.test(l)) &&
      r.log.some((l) => /falling back to threaded CPU backend/i.test(l)),
      'auto recovers from 1 GiB VRAM GL_OUT_OF_MEMORY (0x0505) via CPU',
      `backend=${r.backend}, differ=${d}`,
    )
  }

  // 5. Corrupt NIfTI input must NOT trigger CPU fallback
  {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment, disposeWorker } = await import(`${origin}/index.js`)
      disposeWorker()
      Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
      const bad = new Uint8Array(512)
      bad[0] = 99
      const log = []
      try {
        await segment(bad, { model: '16chan18cls', backend: 'auto', onLog: (l) => log.push(l) })
        return { threw: false, log }
      } catch (e) {
        return { threw: true, code: e.code, message: e.message, log }
      } finally {
        delete navigator.gpu
        disposeWorker()
      }
    }, { origin })
    check(
      r.threw && !r.log.some((l) => /falling back to threaded CPU backend/i.test(l)),
      'corrupt NIfTI fails immediately without spurious CPU fallback',
      r.message,
    )
  }

  // 6. segmentTissues (PVE) WebGL2 normal run + 0x0507 auto fallback to CPU
  {
    const r = await page.evaluate(async ({ origin, skipSlowCpu }) => {
      const { segmentTissues, disposeWorker } = await import(`${origin}/index.js`)
      disposeWorker()
      const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
      const normal = await segmentTissues(bytes, { model: 'mindmap', backend: 'webgl2' })
      const normalSizes = [
        normal.tissues.gm.byteLength, normal.tissues.wm.byteLength,
        normal.tissues.csf.byteLength, normal.tissues.brain.byteLength,
      ]
      if (skipSlowCpu) {
        return { normalBackend: normal.backend, normalSizes, skippedFb: true }
      }
      Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
      const proto = WebGL2RenderingContext.prototype
      const origReadPixels = proto.readPixels
      const origGetError = proto.getError
      let calls = 0, armed = false
      proto.readPixels = function (...args) {
        calls++
        if (calls === 1) armed = true
        return origReadPixels.apply(this, args)
      }
      proto.getError = function () {
        if (armed) { armed = false; return 0x0507 }
        return origGetError.call(this)
      }
      const log = []
      try {
        const fb = await segmentTissues(bytes, { model: 'mindmap', backend: 'auto', onLog: (l) => log.push(l) })
        return {
          normalBackend: normal.backend,
          normalSizes,
          fbBackend: fb.backend,
          fbSizes: [fb.tissues.gm.byteLength, fb.tissues.wm.byteLength, fb.tissues.csf.byteLength, fb.tissues.brain.byteLength],
          log,
        }
      } finally {
        proto.readPixels = origReadPixels
        proto.getError = origGetError
        delete navigator.gpu
        disposeWorker()
      }
    }, { origin, skipSlowCpu })
    check(
      r.normalBackend === 'webgl2' && r.normalSizes.every((s) => s > 352),
      'segmentTissues (PVE) succeeds on WebGL2 with per-64-slice pacing',
      `sizes=${r.normalSizes.join('/')}`,
    )
    if (!r.skippedFb) {
      check(
        r.fbBackend === 'cpu' && r.fbSizes.every((s) => s > 352) &&
        r.log.some((l) => /falling back to threaded CPU backend/i.test(l)),
        'segmentTissues (PVE) auto-falls back to CPU on 0x0507',
        `backend=${r.fbBackend}, sizes=${r.fbSizes.join('/')}`,
      )
    }
  }

  // 7a. Forced-pacing C build equivalence (when BC_TEST_PACED_DIR is provided)
  if (pacedDir) {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment } = await import(`${origin}/index.js`)
      const bytes = await (await fetch(`${origin}/t1_crop.nii.gz`)).arrayBuffer()
      const logBase = [], logPaced = []
      const base = await segment(bytes, { model: 'mindgrab', backend: 'webgl2', onLog: (l) => logBase.push(l) })
      const paced = await segment(bytes, {
        model: 'mindgrab', backend: 'webgl2', assetPath: '/paced/',
        onLog: (l) => logPaced.push(l),
      })
      await fetch(`${origin}/mindgrab-base`, { method: 'POST', body: base.image })
      await fetch(`${origin}/mindgrab-paced`, { method: 'POST', body: paced.image })
      return { baseMs: Math.round(base.elapsedMs), pacedMs: Math.round(paced.elapsedMs), logBase, logPaced }
    }, { origin })
    const bPlain = gunzipSync(received.get('mindgrab-base'))
    const pPlain = gunzipSync(received.get('mindgrab-paced'))
    let diffAB = bPlain.length !== pPlain.length ? Infinity : 0
    for (let i = 352; diffAB !== Infinity && i < bPlain.length; i++) if (bPlain[i] !== pPlain[i]) diffAB++
    const diffRef = diffVoxels(received.get('mindgrab-paced'), join(repo, 'test', 'bet.nii.gz'))
    check(
      diffAB === 0 && diffRef <= 64 && r.logPaced.some((l) => /webgl2: pacing GPU bursts every/i.test(l)),
      'forced mid-layer pacing produces bit-identical output to unpaced WebGL2',
      `diff(paced,base)=${diffAB}, diff(ref)=${diffRef}, base=${r.baseMs}ms, paced=${r.pacedMs}ms`,
    )
  }

  // 7b. Software-rasteriser slow-abort guard triggers CPU fallback (when BC_TEST_SLOW_DIR is provided)
  if (slowDir && !skipSlowCpu) {
    const r = await page.evaluate(async ({ origin }) => {
      const { segment, disposeWorker } = await import(`${origin}/index.js`)
      disposeWorker()
      Object.defineProperty(navigator, 'gpu', { value: undefined, configurable: true })
      const bytes = await (await fetch(`${origin}/t1_2mm.nii.gz`)).arrayBuffer()
      const log = []
      try {
        const out = await segment(bytes, {
          model: '16chan18cls', backend: 'auto', assetPath: '/slow/',
          onLog: (l) => log.push(l),
        })
        await fetch(`${origin}/slow-abort`, { method: 'POST', body: out.image })
        return { backend: out.backend, log }
      } finally {
        delete navigator.gpu
        disposeWorker()
      }
    }, { origin })
    const d = diffVoxels(received.get('slow-abort'), join(repo, 'test', 'labels16_native_majority_wasm.nii.gz'))
    check(
      r.backend === 'cpu' && d === 0 &&
      r.log.some((l) => /GPU too slow for WebGL2 inference/i.test(l)) &&
      r.log.some((l) => /falling back to threaded CPU backend/i.test(l)),
      'slow-software-rasteriser guard aborts at layer 1 and completes bit-exact on CPU',
      `backend=${r.backend}, differ=${d}`,
    )
  }
} finally {
  await browser.close()
  server.close()
}

console.log(failures ? `\n${failures} check(s) failed` : '\nall hardening checks passed')
process.exit(failures ? 1 : 0)
