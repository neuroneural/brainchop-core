// WebGPU port of cat-lite.js (256^3, 16^3 bias cells) plus the trilinear reslice to
// the output grid. Works in the V4 runner's idle 64 MiB buffers. f32 arithmetic and
// 16-bit intermediates stayed within 1/255 of the f64 CPU fit on test scans; a voxel
// whose support ties catLiteMinSupport can be kept by one and dropped by the other.
import { floodComponents, smoothBiasGrid } from './cat-lite.js';

const DIM = 256;
const PLANE = DIM * DIM;
const NVOX = DIM * PLANE;
const MASK_WORDS = NVOX >>> 5; // 524,288 u32s = 2 MiB
const MASK_BYTES = MASK_WORDS * 4;
const SUP_MASK_U32_OFF = NVOX >>> 2; // 16 MiB in u32s (4,194,304)
const SUP_AUX_U32_OFF = SUP_MASK_U32_OFF + MASK_WORDS; // 18 MiB in u32s (4,718,592)
const SUP_CSF_U32_OFF = NVOX >>> 1; // 32 MiB in u32s (8,388,608)

const pipeCache = new WeakMap();

function getCatPipes(device) {
  let prom = pipeCache.get(device);
  if (prom) return prom;
  prom = (async () => {
    const mk = async (label, code, entryPoint, types) => {
      const mod = device.createShaderModule({ label, code });
      const bgl = device.createBindGroupLayout({
        entries: types.map((type, binding) => ({
          binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type },
        })),
      });
      const pipe = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: mod, entryPoint },
      });
      return { pipe, bgl };
    };

    const [pSupport, pStats, pBias, pEval, pReslice] = await Promise.all([
      mk('cat_support', buildSupportWgsl(), 'main', [
        'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'uniform',
      ]),
      mk('cat_stats', buildStatsWgsl(), 'main', [
        'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'uniform',
      ]),
      mk('cat_bias', buildBiasWgsl(), 'main', [
        'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'uniform',
      ]),
      mk('cat_eval', buildEvalWgsl(), 'main', [
        'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'uniform',
      ]),
      mk('cat_reslice_u8', buildResliceWgsl(), 'main', [
        'read-only-storage', 'read-only-storage', 'storage', 'uniform',
      ]),
    ]);
    return { pSupport, pStats, pBias, pEval, pReslice };
  })().catch((err) => {
    pipeCache.delete(device);
    throw err;
  });
  pipeCache.set(device, prom);
  return prom;
}

function buildSupportWgsl() {
  return `
struct SupParams { minSupport : f32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(0) @binding(0) var<storage, read> gm : array<f32>;
@group(0) @binding(1) var<storage, read> wm : array<f32>;
@group(0) @binding(2) var<storage, read> csf : array<f32>;
@group(0) @binding(3) var<storage, read_write> maskOut : array<u32>;
@group(0) @binding(4) var<storage, read_write> flags : array<atomic<u32>, 4>;
@group(0) @binding(5) var<uniform> p : SupParams;
var<workgroup> wMask : array<atomic<u32>, 8>;
var<workgroup> wf : array<atomic<u32>, 4>;
fn is_nonfinite(v : f32) -> bool { return (bitcast<u32>(v) & 0x7F800000u) == 0x7F800000u; }
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) li : u32, @builtin(workgroup_id) wid : vec3<u32>) {
  if (li < 8u) { atomicStore(&wMask[li], 0u); }
  if (li < 4u) { atomicStore(&wf[li], 0u); }
  workgroupBarrier();
  let row = wid.y * 256u + wid.x;
  let i = row * 256u + li;
  let g = gm[i]; let w = wm[i]; let c = csf[i];
  if (is_nonfinite(g) || is_nonfinite(w) || is_nonfinite(c)) { atomicOr(&wf[0], 1u); }
  if (g > 0.0) { atomicOr(&wf[1], 1u); }
  if (w > 0.0) { atomicOr(&wf[2], 1u); }
  if (c > 0.0) { atomicOr(&wf[3], 1u); }
  if (max(g, 0.0) + max(w, 0.0) + max(c, 0.0) >= p.minSupport) {
    atomicOr(&wMask[li >> 5u], 1u << (li & 31u));
  }
  workgroupBarrier();
  if (li < 8u) { maskOut[row * 8u + li] = atomicLoad(&wMask[li]); }
  if (li < 4u) {
    let v = atomicLoad(&wf[li]);
    if (v != 0u) { atomicOr(&flags[li], v); }
  }
}`;
}

// Helper WGSL snippet shared by stats/bias/eval for reading u8 intensity & trilinear bias.
const WGSL_INTENSITY_AND_BIAS = `
fn load_intensity(i : u32, normOffset : f32, invNormRange : f32) -> f32 {
  let word = supBuf[i >> 2u];
  let byteVal = (word >> ((i & 3u) * 8u)) & 255u;
  return (f32(byteVal) - normOffset) * invNormRange;
}
fn sample_bias(x : u32, y : u32, z : u32) -> f32 {
  let gx = clamp((f32(x) + 0.5) * 0.0625 - 0.5, 0.0, 15.0);
  let gy = clamp((f32(y) + 0.5) * 0.0625 - 0.5, 0.0, 15.0);
  let gz = clamp((f32(z) + 0.5) * 0.0625 - 0.5, 0.0, 15.0);
  let x0 = u32(floor(gx)); let x1 = min(x0 + 1u, 15u); let tx = gx - f32(x0);
  let y0 = u32(floor(gy)); let y1 = min(y0 + 1u, 15u); let ty = gy - f32(y0);
  let z0 = u32(floor(gz)); let z1 = min(z0 + 1u, 15u); let tz = gz - f32(z0);
  let base = ${SUP_AUX_U32_OFF}u;
  let r00 = base + (z0 * 16u + y0) * 16u;
  let r01 = base + (z0 * 16u + y1) * 16u;
  let r10 = base + (z1 * 16u + y0) * 16u;
  let r11 = base + (z1 * 16u + y1) * 16u;
  let v000 = bitcast<f32>(supBuf[r00 + x0]); let v100 = bitcast<f32>(supBuf[r00 + x1]);
  let v010 = bitcast<f32>(supBuf[r01 + x0]); let v110 = bitcast<f32>(supBuf[r01 + x1]);
  let v001 = bitcast<f32>(supBuf[r10 + x0]); let v101 = bitcast<f32>(supBuf[r10 + x1]);
  let v011 = bitcast<f32>(supBuf[r11 + x0]); let v111 = bitcast<f32>(supBuf[r11 + x1]);
  let z0y0 = v000 + (v100 - v000) * tx;
  let z0y1 = v010 + (v110 - v010) * tx;
  let z1y0 = v001 + (v101 - v001) * tx;
  let z1y1 = v011 + (v111 - v011) * tx;
  let z0v = z0y0 + (z0y1 - z0y0) * ty;
  let z1v = z1y0 + (z1y1 - z1y0) * ty;
  return z0v + (z1v - z0v) * tz;
}
`;

function buildStatsWgsl() {
  return `
struct StatsParams {
  normOffset : f32, invNormRange : f32, mode : u32, priorPower : f32,
  muCsf : f32, muGm : f32, muWm : f32, pad0 : u32,
};
@group(0) @binding(0) var<storage, read> gm : array<f32>;
@group(0) @binding(1) var<storage, read> wm : array<f32>;
@group(0) @binding(2) var<storage, read> csf : array<f32>;
@group(0) @binding(3) var<storage, read_write> supBuf : array<u32>;
@group(0) @binding(4) var<uniform> p : StatsParams;
${WGSL_INTENSITY_AND_BIAS}
var<workgroup> sh : array<vec4<f32>, 256>;
var<workgroup> sh2 : array<vec2<f32>, 256>;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_index) x : u32, @builtin(workgroup_id) wid : vec3<u32>) {
  let z = wid.x;
  let zOff = z * 65536u;
  var s0 : f32 = 0.0; var s1 : f32 = 0.0; var s2 : f32 = 0.0;
  var w0 : f32 = 0.0; var w1 : f32 = 0.0; var w2 : f32 = 0.0;
  let cubic = abs(p.priorPower - 3.0) < 1e-5;
  for (var y : u32 = 0u; y < 256u; y++) {
    let i = zOff + y * 256u + x;
    let mWord = supBuf[${SUP_MASK_U32_OFF}u + (i >> 5u)];
    if ((mWord & (1u << (i & 31u))) == 0u) { continue; }
    let g = max(gm[i], 0.0); let w = max(wm[i], 0.0); let c = max(csf[i], 0.0);
    let raw = g + w + c;
    let sup = min(raw, 1.0);
    let invRaw = 1.0 / raw;
    let pc = c * invRaw; let pg = g * invRaw; let pw = w * invRaw;
    let wc = select(0.0, sup * select(pow(pc, p.priorPower), pc * pc * pc, cubic), pc > 0.55);
    let wg = select(0.0, sup * select(pow(pg, p.priorPower), pg * pg * pg, cubic), pg > 0.55);
    let ww = select(0.0, sup * select(pow(pw, p.priorPower), pw * pw * pw, cubic), pw > 0.55);
    var val = load_intensity(i, p.normOffset, p.invNormRange);
    if (p.mode != 0u) { val -= sample_bias(x, y, z); }
    if (p.mode == 2u) {
      let dc = val - p.muCsf; let dg = val - p.muGm; let dw = val - p.muWm;
      s0 += wc * dc * dc; s1 += wg * dg * dg; s2 += ww * dw * dw;
    } else {
      s0 += wc * val; s1 += wg * val; s2 += ww * val;
      w0 += wc; w1 += wg; w2 += ww;
    }
  }
  sh[x] = vec4<f32>(s0, s1, s2, w0);
  sh2[x] = vec2<f32>(w1, w2);
  workgroupBarrier();
  for (var st : u32 = 128u; st > 0u; st >>= 1u) {
    if (x < st) {
      sh[x] += sh[x + st];
      sh2[x] += sh2[x + st];
    }
    workgroupBarrier();
  }
  if (x == 0u) {
    let outBase = ${SUP_AUX_U32_OFF + 4096}u + z * 6u;
    let a = sh[0]; let b = sh2[0];
    supBuf[outBase + 0u] = bitcast<u32>(a.x);
    supBuf[outBase + 1u] = bitcast<u32>(a.y);
    supBuf[outBase + 2u] = bitcast<u32>(a.z);
    supBuf[outBase + 3u] = bitcast<u32>(a.w);
    supBuf[outBase + 4u] = bitcast<u32>(b.x);
    supBuf[outBase + 5u] = bitcast<u32>(b.y);
  }
}`;
}

function buildBiasWgsl() {
  return `
struct BiasParams {
  normOffset : f32, invNormRange : f32, muCsf : f32, muGm : f32,
  muWm : f32, pad0 : u32, pad1 : u32, pad2 : u32,
};
@group(0) @binding(0) var<storage, read> gm : array<f32>;
@group(0) @binding(1) var<storage, read> wm : array<f32>;
@group(0) @binding(2) var<storage, read> csf : array<f32>;
@group(0) @binding(3) var<storage, read_write> supBuf : array<u32>;
@group(0) @binding(4) var<uniform> p : BiasParams;
${WGSL_INTENSITY_AND_BIAS}
var<workgroup> sh : array<vec2<f32>, 256>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(local_invocation_index) li : u32,
        @builtin(workgroup_id) wid : vec3<u32>) {
  let x = wid.x * 16u + lid.x;
  let y = wid.y * 16u + lid.y;
  let z0 = wid.z * 16u;
  var sum : f32 = 0.0;
  var wt : f32 = 0.0;
  for (var dz : u32 = 0u; dz < 16u; dz++) {
    let i = ((z0 + dz) * 256u + y) * 256u + x;
    let mWord = supBuf[${SUP_MASK_U32_OFF}u + (i >> 5u)];
    if ((mWord & (1u << (i & 31u))) == 0u) { continue; }
    let g = max(gm[i], 0.0); let w = max(wm[i], 0.0); let c = max(csf[i], 0.0);
    let raw = g + w + c;
    let sup = min(raw, 1.0);
    let invRaw = 1.0 / raw;
    let pg = g * invRaw; let pw = w * invRaw; let pc = c * invRaw;
    let expected = pc * p.muCsf + pg * p.muGm + pw * p.muWm;
    let conf = sup * (pc * pc + pg * pg + pw * pw);
    let val = load_intensity(i, p.normOffset, p.invNormRange);
    sum += conf * (val - expected);
    wt += conf;
  }
  sh[li] = vec2<f32>(sum, wt);
  workgroupBarrier();
  for (var st : u32 = 128u; st > 0u; st >>= 1u) {
    if (li < st) { sh[li] += sh[li + st]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    let cell = (wid.z * 16u + wid.y) * 16u + wid.x;
    let outOff = ${SUP_AUX_U32_OFF}u + cell * 2u;
    supBuf[outOff] = bitcast<u32>(sh[0].x);
    supBuf[outOff + 1u] = bitcast<u32>(sh[0].y);
  }
}`;
}

function buildEvalWgsl() {
  return `
struct EvalParams {
  normOffset : f32, invNormRange : f32, minSupport : f32, spatialWeight : f32,
  priorStrength : f32, mixel2 : f32, cw2 : f32, muCsf : f32,
  muGm : f32, muWm : f32, mixGcMean : f32, mixGwMean : f32,
  mixCwMean : f32, kCsf : f32, kGm : f32, kWm : f32,
  kGc : f32, kGw : f32, kCw : f32, cLogCsf : f32,
  cLogGm : f32, cLogWm : f32, cLogGc : f32, cLogGw : f32,
  cLogCw : f32, invMuGmCsf : f32, invMuWmGm : f32, invMuWmCsf : f32,
  zStart : u32, pad0 : u32, pad1 : u32, pad2 : u32,
};
@group(0) @binding(0) var<storage, read> gm : array<f32>;
@group(0) @binding(1) var<storage, read> wm : array<f32>;
@group(0) @binding(2) var<storage, read> csf : array<f32>;
@group(0) @binding(3) var<storage, read_write> supBuf : array<u32>;
@group(0) @binding(4) var<storage, read_write> gmWmOut : array<u32>;
@group(0) @binding(5) var<uniform> p : EvalParams;
${WGSL_INTENSITY_AND_BIAS}
fn in_mask(i : u32) -> bool {
  return (supBuf[${SUP_MASK_U32_OFF}u + (i >> 5u)] & (1u << (i & 31u))) != 0u;
}
fn load_nb(j : u32) -> vec4<f32> {
  let g = max(gm[j], 0.0); let w = max(wm[j], 0.0); let c = max(csf[j], 0.0);
  let raw = g + w + c;
  // Voxels >= minSupport outside the kept mask belonged to removed components.
  if (!(raw > 1e-8) || (raw >= p.minSupport && !in_mask(j))) { return vec4<f32>(0.0); }
  let inv = 1.0 / raw;
  return vec4<f32>(g * inv, w * inv, c * inv, 1.0);
}
fn eval_voxel(x : u32, y : u32, z : u32, i : u32) -> vec3<f32> {
  if (!in_mask(i)) { return vec3<f32>(0.0); }
  let g = max(gm[i], 0.0); let w = max(wm[i], 0.0); let c = max(csf[i], 0.0);
  let raw = g + w + c;
  let sup = min(raw, 1.0);
  let invRaw = 1.0 / raw;
  var pg = g * invRaw; var pw = w * invRaw; var pc = c * invRaw;
  if (p.spatialWeight > 0.0) {
    var acc = vec4<f32>(0.0);
    if (x > 0u) { acc += load_nb(i - 1u); }
    if (x < 255u) { acc += load_nb(i + 1u); }
    if (y > 0u) { acc += load_nb(i - 256u); }
    if (y < 255u) { acc += load_nb(i + 256u); }
    if (z > 0u) { acc += load_nb(i - 65536u); }
    if (z < 255u) { acc += load_nb(i + 65536u); }
    if (acc.w > 0.0) {
      let keep = 1.0 - p.spatialWeight;
      let sw = p.spatialWeight / acc.w;
      pg = keep * pg + sw * acc.x;
      pw = keep * pw + sw * acc.y;
      pc = keep * pc + sw * acc.z;
    }
  }
  let val = load_intensity(i, p.normOffset, p.invNormRange) - sample_bias(x, y, z);
  let dCsf = val - p.muCsf; let dGm = val - p.muGm; let dWm = val - p.muWm;
  let dGc = val - p.mixGcMean; let dGw = val - p.mixGwMean; let dCw = val - p.mixCwMean;
  let oneMinusPg = 1.0 - pg;
  let logCsf = p.priorStrength * log(pc + 1e-8) + p.kCsf * dCsf * dCsf + p.cLogCsf;
  let logGm  = p.priorStrength * log(pg + 1e-8) + p.kGm  * dGm  * dGm  + p.cLogGm;
  let logWm  = p.priorStrength * log(pw + 1e-8) + p.kWm  * dWm  * dWm  + p.cLogWm;
  let logGc  = p.priorStrength * log(p.mixel2 * sqrt(pc * pg) + 1e-8) + p.kGc * dGc * dGc + p.cLogGc;
  let logGw  = p.priorStrength * log(p.mixel2 * sqrt(pg * pw) + 1e-8) + p.kGw * dGw * dGw + p.cLogGw;
  let logCw  = p.priorStrength * log(p.cw2 * sqrt(pc * pw) * oneMinusPg * oneMinusPg + 1e-8) + p.kCw * dCw * dCw + p.cLogCw;
  let mx = max(max(max(logCsf, logGm), max(logWm, logGc)), max(logGw, logCw));
  let pureCsf = exp(logCsf - mx);
  let pureGm  = exp(logGm  - mx);
  let pureWm  = exp(logWm  - mx);
  let mixGc   = exp(logGc  - mx);
  let mixGw   = exp(logGw  - mx);
  let mixCw   = exp(logCw  - mx);
  let invTot = 1.0 / (pureCsf + pureGm + pureWm + mixGc + mixGw + mixCw);
  let gmInGc = clamp(dCsf * p.invMuGmCsf, 0.0, 1.0);
  let gmInGw = clamp((p.muWm - val) * p.invMuWmGm, 0.0, 1.0);
  let wmInCw = clamp(dCsf * p.invMuWmCsf, 0.0, 1.0);
  let gmFrac  = (pureGm  + mixGc * gmInGc + mixGw * gmInGw) * invTot;
  let wmFrac  = (pureWm  + mixGw * (1.0 - gmInGw) + mixCw * wmInCw) * invTot;
  let csfFrac = (pureCsf + mixGc * (1.0 - gmInGc) + mixCw * (1.0 - wmInCw)) * invTot;
  let csfWmMin = min(pc, pw);
  let csfWmDom = clamp((csfWmMin - pg) / (csfWmMin + 1e-8), 0.0, 1.0);
  let csfWmCon = clamp(4.0 * pc * pw, 0.0, 1.0);
  let tg = 1.0 - csfWmCon * csfWmDom;
  let topoGate = tg * tg;
  let gmOut = clamp(gmFrac * sup * topoGate, 0.0, 1.0);
  let restScale = (1.0 - gmFrac * topoGate) / max(wmFrac + csfFrac, 1e-8);
  let wmOut = clamp(wmFrac * restScale * sup, 0.0, 1.0);
  let csfOut = clamp(csfFrac * restScale * sup, 0.0, 1.0);
  return vec3<f32>(gmOut, wmOut, csfOut);
}
@compute @workgroup_size(64, 4, 1)
fn main(@builtin(global_invocation_id) g : vec3<u32>) {
  let x0 = g.x * 2u;
  let y = g.y;
  let z = p.zStart + g.z;
  let i0 = (z * 256u + y) * 256u + x0;
  let t0 = eval_voxel(x0, y, z, i0);
  let t1 = eval_voxel(x0 + 1u, y, z, i0 + 1u);
  gmWmOut[i0] = pack2x16unorm(vec2<f32>(t0.x, t0.y));
  gmWmOut[i0 + 1u] = pack2x16unorm(vec2<f32>(t1.x, t1.y));
  supBuf[${SUP_CSF_U32_OFF}u + (i0 >> 1u)] = pack2x16unorm(vec2<f32>(t0.z, t1.z));
}`;
}

function buildResliceWgsl() {
  return `
struct ResliceParams {
  o0 : f32, o1 : f32, o2 : f32, pad0 : f32,
  ex0 : f32, ex1 : f32, ex2 : f32, pad1 : f32,
  ey0 : f32, ey1 : f32, ey2 : f32, pad2 : f32,
  ez0 : f32, ez1 : f32, ez2 : f32, pad3 : f32,
  nx : u32, ny : u32, kStart : u32, kCount : u32,
};
@group(0) @binding(0) var<storage, read> gmWmIn : array<u32>;
@group(0) @binding(1) var<storage, read> supBuf : array<u32>;
@group(0) @binding(2) var<storage, read_write> rgbaOut : array<u32>;
@group(0) @binding(3) var<uniform> p : ResliceParams;
fn sample_t(x : i32, y : i32, z : i32) -> vec3<f32> {
  if (x < 0 || x >= 256 || y < 0 || y >= 256 || z < 0 || z >= 256) { return vec3<f32>(0.0); }
  let i = (u32(z) * 256u + u32(y)) * 256u + u32(x);
  let gw = unpack2x16unorm(gmWmIn[i]);
  let cp = unpack2x16unorm(supBuf[${SUP_CSF_U32_OFF}u + (i >> 1u)]);
  let c = select(cp.y, cp.x, (i & 1u) == 0u);
  return vec3<f32>(gw.x, gw.y, c);
}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g : vec3<u32>) {
  if (g.x >= p.nx || g.y >= p.ny || g.z >= p.kCount) { return; }
  let fi = f32(g.x); let fj = f32(g.y); let fk = f32(p.kStart + g.z);
  let bx = p.o0 + fi * p.ex0 + fj * p.ey0 + fk * p.ez0;
  let by = p.o1 + fi * p.ex1 + fj * p.ey1 + fk * p.ez1;
  let bz = p.o2 + fi * p.ex2 + fj * p.ey2 + fk * p.ez2;
  let x0 = i32(floor(bx)); let y0 = i32(floor(by)); let z0 = i32(floor(bz));
  var out = 0u;
  if (x0 >= -1 && x0 < 256 && y0 >= -1 && y0 < 256 && z0 >= -1 && z0 < 256) {
    let fx = bx - f32(x0); let fy = by - f32(y0); let fz = bz - f32(z0);
    let v000 = sample_t(x0, y0, z0); let v100 = sample_t(x0 + 1, y0, z0);
    let v010 = sample_t(x0, y0 + 1, z0); let v110 = sample_t(x0 + 1, y0 + 1, z0);
    let v001 = sample_t(x0, y0, z0 + 1); let v101 = sample_t(x0 + 1, y0, z0 + 1);
    let v011 = sample_t(x0, y0 + 1, z0 + 1); let v111 = sample_t(x0 + 1, y0 + 1, z0 + 1);
    let y0z0 = v000 + fx * (v100 - v000);
    let y1z0 = v010 + fx * (v110 - v010);
    let y0z1 = v001 + fx * (v101 - v001);
    let y1z1 = v011 + fx * (v111 - v011);
    let z0v = y0z0 + fy * (y1z0 - y0z0);
    let z1v = y0z1 + fy * (y1z1 - y0z1);
    let v = clamp(z0v + fz * (z1v - z0v), vec3<f32>(0.0), vec3<f32>(1.0));
    out = pack4x8unorm(vec4<f32>(v.x, v.y, v.z, min(v.x + v.y, 1.0)));
  }
  rgbaOut[(g.z * p.ny + g.y) * p.nx + g.x] = out;
}`;
}

// Reduce the support bitmask to its principal component in place; return its box.
function keepPrincipalSupport(maskU32) {
  const support = new Uint8Array(NVOX);
  let supported = 0;
  for (let w = 0; w < MASK_WORDS; w++) {
    for (let bits = maskU32[w]; bits !== 0; bits &= bits - 1) {
      support[(w << 5) + 31 - Math.clz32(bits & -bits)] = 1;
      supported++;
    }
  }
  const { queue, bestStart, bestEnd } = floodComponents(support, supported, DIM, DIM);
  maskU32.fill(0);
  let minZ = DIM, maxZ = -1;
  let minY = DIM, maxY = -1;
  let minX = DIM, maxX = -1;
  for (let q = bestStart; q < bestEnd; q++) {
    const i = queue[q];
    maskU32[i >>> 5] |= 1 << (i & 31);
    const x = i & 255, y = (i >>> 8) & 255, z = i >>> 16;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  return [[minX, maxX], [minY, maxY], [minZ, maxZ]];
}

// Output slices the box can reach, with the trilinear footprint as margin.
function reachableSlices(box, srcToDst, nz) {
  let lo = srcToDst[11], hi = lo;
  for (let a = 0; a < 3; a++) {
    const u = srcToDst[8 + a] * (box[a][0] - 1.25), v = srcToDst[8 + a] * (box[a][1] + 1.25);
    lo += Math.min(u, v);
    hi += Math.max(u, v);
  }
  return [Math.max(0, Math.floor(lo)), Math.min(nz - 1, Math.ceil(hi))];
}

/**
 * Fit the [GM, WM, CSF] priors and return u8 [gm, wm, csf, brain] on the output grid
 * (`catLiteStats` attached), or null with the priors intact (and `enc` submitted) if
 * the fit is declined, including when its pipelines fail to build.
 */
export async function runGpuCatLite({
  device,
  enc,
  gmBuf,
  wmBuf,
  csfBuf,
  supBuf,
  scratchBuf,
  readbackBuf,
  conformedImg,
  normOffset,
  normRange,
  options,
  dims: [nx, ny, nz],
  dstToSrc,
  srcToDst,
  paced = false,
  yieldAfterChunk = null,
}) {
  const {
    catLiteMinSupport: minSupport,
    catLitePurePriorPower: priorPower,
    catLiteMinMeanSeparation: minSeparation,
    catLiteSigmaFloor: sigmaFloor,
    catLiteBiasSmoothPasses: smoothingPasses,
    catLitePriorStrength: priorStrength,
    catLiteIntensityStrength: intensityStrength,
    catLiteMixelPrior: mixelPrior,
    catLiteCsfWmMixelPrior: csfWmMixelPrior,
    catLiteSpatialWeight: spatialWeight,
  } = options;

  let pipes;
  try {
    pipes = await getCatPipes(device);
  } catch (err) {
    // A driver that rejects these shaders falls back to the CPU fit. `enc` still
    // holds the passes that produce the priors, so submit it before declining.
    console.warn(`[WebGPU-V4] GPU tissue fit unavailable, using CPU: ${err?.message ?? err}`);
    device.queue.submit([enc.finish()]);
    return null;
  }
  const UCD = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
  const ubo = device.createBuffer({ size: 128, usage: UCD });
  const s64 = (buf) => ({ buffer: buf, offset: 0, size: NVOX * 4 });
  const mkBg = (bgl, bufs) => device.createBindGroup({
    layout: bgl,
    entries: bufs.map((resource, binding) => ({ binding, resource })),
  });
  const yieldIfPaced = async () => {
    if (paced && yieldAfterChunk) await yieldAfterChunk();
  };

  try {
    // 1. Support bitmask + finite/nonzero validation (reads back 2 MiB + 16 B)
    const supUboData = new ArrayBuffer(16);
    new Float32Array(supUboData)[0] = minSupport;
    device.queue.writeBuffer(ubo, 0, supUboData);
    enc.clearBuffer(scratchBuf, MASK_BYTES, 16);
    {
      const p = enc.beginComputePass();
      p.setPipeline(pipes.pSupport.pipe);
      p.setBindGroup(0, mkBg(pipes.pSupport.bgl, [
        s64(gmBuf), s64(wmBuf), s64(csfBuf),
        { buffer: scratchBuf, offset: 0, size: MASK_BYTES },
        { buffer: scratchBuf, offset: MASK_BYTES, size: 16 },
        { buffer: ubo, offset: 0, size: 16 },
      ]));
      p.dispatchWorkgroups(256, 256, 1);
      p.end();
    }
    enc.copyBufferToBuffer(scratchBuf, 0, readbackBuf, 0, MASK_BYTES + 16);
    device.queue.submit([enc.finish()]);
    await readbackBuf.mapAsync(GPUMapMode.READ, 0, MASK_BYTES + 16);
    const mapped = readbackBuf.getMappedRange(0, MASK_BYTES + 16);
    const maskU32 = new Uint32Array(mapped, 0, MASK_WORDS).slice();
    const [nonFinite, hasGm, hasWm, hasCsf] = new Uint32Array(mapped, MASK_BYTES, 4);
    const usable = !nonFinite && hasGm && hasWm && hasCsf;
    readbackBuf.unmap();
    if (!usable) return null;

    // 2. CPU 6-connected principal component on the 2 MiB bitmask
    const box = keepPrincipalSupport(maskU32);

    // Upload conformedImg (16 MiB) + cleaned mask (2 MiB) into supBuf
    device.queue.writeBuffer(supBuf, 0, conformedImg, 0, NVOX);
    device.queue.writeBuffer(supBuf, SUP_MASK_U32_OFF * 4, maskU32);

    const invNormRange = 1 / normRange;
    const bgStats = mkBg(pipes.pStats.bgl, [
      s64(gmBuf), s64(wmBuf), s64(csfBuf), s64(supBuf), { buffer: ubo, offset: 0, size: 32 },
    ]);

    const runStatsPass = async (mode, mu = [0, 0, 0]) => {
      const ab = new ArrayBuffer(32);
      const f = new Float32Array(ab), u = new Uint32Array(ab);
      f[0] = normOffset; f[1] = invNormRange; u[2] = mode; f[3] = priorPower;
      f.set(mu, 4);
      device.queue.writeBuffer(ubo, 0, ab);
      const e = device.createCommandEncoder();
      const p = e.beginComputePass();
      p.setPipeline(pipes.pStats.pipe);
      p.setBindGroup(0, bgStats);
      p.dispatchWorkgroups(DIM, 1, 1);
      p.end();
      const bytes = DIM * 6 * 4;
      e.copyBufferToBuffer(supBuf, (SUP_AUX_U32_OFF + 4096) * 4, readbackBuf, 0, bytes);
      device.queue.submit([e.finish()]);
      await readbackBuf.mapAsync(GPUMapMode.READ, 0, bytes);
      const sliceData = new Float32Array(readbackBuf.getMappedRange(0, bytes));
      const sums = [0, 0, 0], wts = [0, 0, 0];
      for (let z = 0; z < DIM; z++) {
        const o = z * 6;
        sums[0] += sliceData[o]; sums[1] += sliceData[o + 1]; sums[2] += sliceData[o + 2];
        wts[0] += sliceData[o + 3]; wts[1] += sliceData[o + 4]; wts[2] += sliceData[o + 5];
      }
      readbackBuf.unmap();
      return { sums, wts };
    };

    // Means in [CSF, GM, WM] order, or null when cat-lite.js would decline too.
    const fitMeans = ({ sums, wts }) => {
      if (wts.some((w) => w < 100)) return null;
      const means = sums.map((sum, t) => sum / wts[t]);
      return means[0] + minSeparation < means[1] && means[1] + minSeparation < means[2] ? means : null;
    };

    // 3. Initial tissue means
    const initMeans = fitMeans(await runStatsPass(0));
    if (!initMeans) return null;

    // 4. Coarse 16x16x16 bias field accumulation on GPU + 3-pass smoothing on CPU
    {
      const ab = new ArrayBuffer(32);
      const f = new Float32Array(ab);
      f[0] = normOffset; f[1] = invNormRange;
      f.set(initMeans, 2);
      device.queue.writeBuffer(ubo, 0, ab);
      const e = device.createCommandEncoder();
      const p = e.beginComputePass();
      p.setPipeline(pipes.pBias.pipe);
      p.setBindGroup(0, mkBg(pipes.pBias.bgl, [
        s64(gmBuf), s64(wmBuf), s64(csfBuf), s64(supBuf), { buffer: ubo, offset: 0, size: 32 },
      ]));
      p.dispatchWorkgroups(16, 16, 16);
      p.end();
      const biasBytes = 4096 * 2 * 4;
      e.copyBufferToBuffer(supBuf, SUP_AUX_U32_OFF * 4, readbackBuf, 0, biasBytes);
      device.queue.submit([e.finish()]);
      await readbackBuf.mapAsync(GPUMapMode.READ, 0, biasBytes);
      const pairs = new Float32Array(readbackBuf.getMappedRange(0, biasBytes));
      const sums = Float32Array.from({ length: 4096 }, (_, i) => pairs[2 * i]);
      const weights = Float32Array.from({ length: 4096 }, (_, i) => pairs[2 * i + 1]);
      readbackBuf.unmap();
      device.queue.writeBuffer(supBuf, SUP_AUX_U32_OFF * 4, smoothBiasGrid(sums, weights, 16, 16, 16, smoothingPasses));
    }

    // 5. Bias-corrected means and sigmas
    const st1 = await runStatsPass(1);
    const means = fitMeans(st1);
    if (!means) return null;
    const st2 = await runStatsPass(2, means);
    const sigmas = [0, 1, 2].map((t) => Math.sqrt(Math.max(sigmaFloor * sigmaFloor, st2.sums[t] / st1.wts[t])));

    // 6. Full 256^3 CAT-lite partial-volume evaluation on GPU (16-bit unorm outputs)
    const [muCsf, muGm, muWm] = means;
    const [sigmaCsf, sigmaGm, sigmaWm] = sigmas;
    const mixGcMean = 0.5 * (muCsf + muGm);
    const mixGwMean = 0.5 * (muGm + muWm);
    const mixCwMean = 0.5 * (muCsf + muWm);
    const mixGcSigma = Math.sqrt((muGm - muCsf) ** 2 / 12 + 0.5 * (sigmaCsf ** 2 + sigmaGm ** 2));
    const mixGwSigma = Math.sqrt((muWm - muGm) ** 2 / 12 + 0.5 * (sigmaGm ** 2 + sigmaWm ** 2));
    const mixCwSigma = Math.sqrt((muWm - muCsf) ** 2 / 12 + 0.5 * (sigmaCsf ** 2 + sigmaWm ** 2));

    const gain = (sigma) => intensityStrength * (-0.5 / (sigma * sigma));
    const logNorm = (sigma) => -intensityStrength * Math.log(sigma);
    const evalAb = new ArrayBuffer(128);
    new Float32Array(evalAb, 0, 28).set([
      normOffset, invNormRange, minSupport, spatialWeight,
      priorStrength, mixelPrior * 2, csfWmMixelPrior * 2, muCsf,
      muGm, muWm, mixGcMean, mixGwMean,
      mixCwMean, gain(sigmaCsf), gain(sigmaGm), gain(sigmaWm),
      gain(mixGcSigma), gain(mixGwSigma), gain(mixCwSigma), logNorm(sigmaCsf),
      logNorm(sigmaGm), logNorm(sigmaWm), logNorm(mixGcSigma), logNorm(mixGwSigma),
      logNorm(mixCwSigma), 1 / (muGm - muCsf), 1 / (muWm - muGm), 1 / (muWm - muCsf),
    ]);
    const evalU32 = new Uint32Array(evalAb);
    const bgEval = mkBg(pipes.pEval.bgl, [
      s64(gmBuf), s64(wmBuf), s64(csfBuf), s64(supBuf), s64(scratchBuf), { buffer: ubo, offset: 0, size: 128 },
    ]);
    const evalSliceChunk = paced ? 64 : DIM;
    for (let z0 = 0; z0 < DIM; z0 += evalSliceChunk) {
      const zCount = Math.min(evalSliceChunk, DIM - z0);
      evalU32[28] = z0;
      device.queue.writeBuffer(ubo, 0, evalAb);
      const eEval = device.createCommandEncoder();
      const p = eEval.beginComputePass();
      p.setPipeline(pipes.pEval.pipe);
      p.setBindGroup(0, bgEval);
      p.dispatchWorkgroups(2, 64, zCount);
      p.end();
      device.queue.submit([eEval.finish()]);
      if (paced) {
        await device.queue.onSubmittedWorkDone();
        await yieldIfPaced();
      }
    }

    // 7. Reslice to the output grid in chunks of at most 64 MiB (16 MiB when paced),
    // only reading back slices the fitted box can reach.
    const nvox = nx * ny * nz;
    const maps = [0, 1, 2, 3].map(() => new Uint8Array(nvox));
    const [gmOut, wmOut, csfOut, brainOut] = maps;
    const [kMin, kMax] = reachableSlices(box, srcToDst, nz);
    const nxy = nx * ny;
    const maxChunkVox = paced ? Math.min(NVOX, 4_194_304) : NVOX;
    const maxSlicesPerChunk = Math.max(1, Math.floor(maxChunkVox / nxy));
    const bgReslice = mkBg(pipes.pReslice.bgl, [
      s64(scratchBuf), s64(supBuf), s64(gmBuf), { buffer: ubo, offset: 0, size: 80 },
    ]);

    for (let k0 = kMin; k0 <= kMax; k0 += maxSlicesPerChunk) {
      const kCount = Math.min(maxSlicesPerChunk, kMax - k0 + 1);
      const ab = new ArrayBuffer(80);
      const f = new Float32Array(ab), u = new Uint32Array(ab);
      // Rows of the shader struct: origin, then the source step per output i, j, k.
      [3, 0, 1, 2].forEach((col, row) => {
        for (let a = 0; a < 3; a++) f[row * 4 + a] = dstToSrc[a * 4 + col];
      });
      u[16] = nx; u[17] = ny; u[18] = k0; u[19] = kCount;
      device.queue.writeBuffer(ubo, 0, ab);
      const eR = device.createCommandEncoder();
      const pr = eR.beginComputePass();
      pr.setPipeline(pipes.pReslice.pipe);
      pr.setBindGroup(0, bgReslice);
      pr.dispatchWorkgroups(Math.ceil(nx / 64), ny, kCount);
      pr.end();
      const chunkVox = kCount * nxy;
      const bytes = chunkVox * 4;
      eR.copyBufferToBuffer(gmBuf, 0, readbackBuf, 0, bytes);
      device.queue.submit([eR.finish()]);
      await readbackBuf.mapAsync(GPUMapMode.READ, 0, bytes);
      const rgba = new Uint8Array(readbackBuf.getMappedRange(0, bytes));
      let dst = k0 * nxy;
      for (let q = 0, end = chunkVox * 4; q < end; q += 4, dst++) {
        gmOut[dst] = rgba[q];
        wmOut[dst] = rgba[q + 1];
        csfOut[dst] = rgba[q + 2];
        brainOut[dst] = rgba[q + 3];
      }
      readbackBuf.unmap();
      if (paced && k0 + maxSlicesPerChunk <= kMax) {
        await yieldIfPaced();
      }
    }

    maps.catLiteStats = {
      applied: true,
      tissueMeans: { csf: muCsf, gray: muGm, white: muWm },
      tissueSigmas: { csf: sigmaCsf, gray: sigmaGm, white: sigmaWm },
    };
    return maps;
  } finally {
    ubo.destroy();
  }
}
