/**
 * Clinical-robust NIfTI volume conforming (256³ isotropic 1 mm LIA uint8).
 *
 * Keeps FreeSurfer mri_convert --conform's 0–99.9% upper clip for display
 * (preserving bright white matter and natural highlights) while optionally
 * emitting a paired 0–98% upper-clipped uint8 buffer (`inferenceFHigh = 0.98`)
 * in the same pass for model inference — matching `brainchopC/src/conform.c`
 * and training (`q_drop_nz = 0.02`) so bright scalp fat / coil flare (1–1.5%
 * at 4–8×) cannot crush brain contrast or blow up GroupNorm variance:
 *   1. Single-pass fused decode + NaN sanitization + constant-volume check +
 *      min/max/nz/nltz (with zero-allocation 256-bin / 65536-bin LUT fast paths
 *      for 8-bit and 16-bit integer inputs).
 *   2. Floor rare negative ringing (< 2% negative voxels) to 0 so background air
 *      stays pure black instead of lifting to gray, and compute upper clips from
 *      a single 1000-bin histogram (f_high = 0.999 display, 0.98 inference).
 *   3. Reslice to 256³ isotropic 1 mm (FreeSurfer LIA by default, or RAS when
 *      toRAS is true), short-circuiting when already on the target grid, with
 *      exact row-level valid-bounds clipping, axis-aligned/orthogonal inner-loop
 *      specializations, and an optional WebGPU compute path (`conformVolumeWebGpu`).
 *   4. Round and clamp directly to uint8 [0..255] while fusing the exact 256-bin
 *      output uint8 histogram (`hist`) so downstream quantile normalization runs
 *      in O(256) (~0 ms) without rescanning 16.77M voxels.
 *
 * Pure JS + optional WebGPU compute (no Worker/DOM/WASM dependency) so Web Workers,
 * browsers, and Node tests all run identically.
 */

const CONFORM_DIM = 256;
const CONFORM_PLANE = CONFORM_DIM * CONFORM_DIM;
const CONFORM_NVOX = CONFORM_DIM * CONFORM_PLANE;

export const DISPLAY_CONFORM_FHIGH = 0.999;
export const INFERENCE_CONFORM_FHIGH = 0.98;

/**
 * In-place CT Hounsfield-to-Cormack intensity transform, matching
 * `brainchopc_hounsfield_to_cormack()` in `src/preprocess.c`.
 *
 * @param {Float32Array} vol
 */
export function hounsfieldToCormackInPlace(vol) {
  const minimum = -1000.0;
  const darkUnits = 900.0;
  const midUnits = 200.0;
  const boostScale = 9.0; // scaleRatio (10.0) - 1.0
  for (let i = 0; i < vol.length; i++) {
    const v = vol[i];
    const value = (v > minimum ? v : minimum) - minimum;
    const shifted = value - darkUnits;
    const boost = shifted <= 0 ? 0 : shifted >= midUnits ? midUnits : shifted;
    vol[i] = Math.fround(value + boost * boostScale);
  }
}

/**
 * In-place full-range intensity floor & clamp used by `--comply`, matching
 * `scale_intensity_full_range()` in `src/conform.c`.
 *
 * @param {Float32Array} vol
 */
export function scaleIntensityFullRangeInPlace(vol) {
  const n = vol.length;
  if (n === 0) return;
  let srcMin = Infinity;
  let nltz = 0;
  for (let i = 0; i < n; i++) {
    let v = vol[i];
    if (!Number.isFinite(v)) {
      v = 0;
      vol[i] = 0;
    }
    if (v < srcMin) srcMin = v;
    if (v < 0) nltz++;
  }
  if (srcMin < 0 && (100 * nltz) / n < 2.0) {
    srcMin = 0;
  }
  for (let i = 0; i < n; i++) {
    const shifted = vol[i] - srcMin;
    vol[i] = shifted <= 0 ? 0 : shifted >= 255 ? 255 : Math.fround(shifted);
  }
}

/**
 * Return true iff an NVImage-like volume is already on the conformed
 * 256³ isotropic 1 mm LIA uint8 grid with unscaled intensities.
 */
export function isVolumeConformed(vol) {
  if (!vol || !vol.dims || !(vol.img instanceof Uint8Array)) return false;
  if (
    vol.dims[1] !== CONFORM_DIM ||
    vol.dims[2] !== CONFORM_DIM ||
    vol.dims[3] !== CONFORM_DIM ||
    vol.img.length !== CONFORM_NVOX
  ) {
    return false;
  }
  const pixDims = vol.hdr?.pixDims;
  const is1mm = !pixDims || (
    Math.abs(Math.abs(pixDims[1]) - 1) < 1e-3 &&
    Math.abs(Math.abs(pixDims[2]) - 1) < 1e-3 &&
    Math.abs(Math.abs(pixDims[3]) - 1) < 1e-3
  );
  if (!is1mm) return false;
  const slope = vol.hdr?.scl_slope;
  const inter = vol.hdr?.scl_inter;
  const hasScaling = Number.isFinite(slope) && slope !== 0;
  const isUnscaled =
    !hasScaling ||
    (Math.abs(slope - 1) < 1e-6 && (inter === undefined || Math.abs(inter) < 1e-6));
  if (!isUnscaled) return false;
  const perm = vol.permRAS;
  if (!perm || perm[0] !== -1 || perm[1] !== 3 || perm[2] !== -2) return false;
  return true;
}

/**
 * Identity-bound cache holding at most one 0–98% conformed uint8 inference
 * buffer paired to the active display base volume (`nv1.volumes[0]`).
 */
export function createInferenceInputCache() {
  let entry = null; // { volume, img }
  return {
    set(volume, img) {
      entry = volume && img && img !== volume.img ? { volume, img } : null;
    },
    get(volume) {
      if (!volume) return null;
      if (entry && entry.volume === volume) return entry.img;
      return volume.img;
    },
    sync(currentVolume) {
      if (entry && entry.volume !== currentVolume) {
        entry = null;
      }
    },
    clear() {
      entry = null;
    },
    hasDistinctBuffer(volume) {
      return Boolean(entry && (!volume || entry.volume === volume));
    },
  };
}

function toTypedArray(img, datatypeCode) {
  if (!(img instanceof ArrayBuffer)) {
    return img;
  }
  switch (datatypeCode) {
    case 2:
      return new Uint8Array(img);
    case 4:
      return new Int16Array(img);
    case 8:
      return new Int32Array(img);
    case 16:
      return new Float32Array(img);
    case 64:
      return new Float64Array(img);
    case 256:
      return new Int8Array(img);
    case 512:
      return new Uint16Array(img);
    case 768:
      return new Uint32Array(img);
    case 1024:
      return new BigInt64Array(img);
    case 1280:
      return new BigUint64Array(img);
    default:
      return new Float32Array(img);
  }
}

function det3x3(m) {
  return (
    m[0] * (m[5] * m[10] - m[6] * m[9]) -
    m[1] * (m[4] * m[10] - m[6] * m[8]) +
    m[2] * (m[4] * m[9] - m[5] * m[8])
  );
}

function isValidAffine(m) {
  if (!m || m.length < 16) return false;
  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(m[i])) return false;
  }
  return Math.abs(det3x3(m)) >= 1e-6;
}

/**
 * Invert an affine 4x4 row-major matrix (bottom row [0, 0, 0, 1]).
 */
function invertAffine4x4(m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    throw new Error('Cannot conform volume: singular affine transform.');
  }
  const invDet = 1 / det;

  const r00 = c00 * invDet;
  const r01 = -(a01 * a22 - a02 * a21) * invDet;
  const r02 = (a01 * a12 - a02 * a11) * invDet;

  const r10 = c01 * invDet;
  const r11 = (a00 * a22 - a02 * a20) * invDet;
  const r12 = -(a00 * a12 - a02 * a10) * invDet;

  const r20 = c02 * invDet;
  const r21 = -(a00 * a21 - a01 * a20) * invDet;
  const r22 = (a00 * a11 - a01 * a10) * invDet;

  const t0 = -(r00 * a03 + r01 * a13 + r02 * a23);
  const t1 = -(r10 * a03 + r11 * a13 + r12 * a23);
  const t2 = -(r20 * a03 + r21 * a13 + r22 * a23);

  return [
    r00, r01, r02, t0,
    r10, r11, r12, t1,
    r20, r21, r22, t2,
    0, 0, 0, 1,
  ];
}

function mulAffine4x4(a, b) {
  const out = new Array(16);
  for (let r = 0; r < 3; r++) {
    const r4 = r * 4;
    const a0 = a[r4], a1 = a[r4 + 1], a2 = a[r4 + 2], a3 = a[r4 + 3];
    out[r4]     = a0 * b[0] + a1 * b[4] + a2 * b[8];
    out[r4 + 1] = a0 * b[1] + a1 * b[5] + a2 * b[9];
    out[r4 + 2] = a0 * b[2] + a1 * b[6] + a2 * b[10];
    out[r4 + 3] = a0 * b[3] + a1 * b[7] + a2 * b[11] + a3;
  }
  out[12] = 0; out[13] = 0; out[14] = 0; out[15] = 1;
  return out;
}

/**
 * Compute FreeSurfer-style conformed 256³ 1 mm output affine (LIA or RAS).
 * Matches brainchopC/src/conform.c conform_xform().
 */
export function computeConformAffine(nx, ny, nz, inAffine, toRAS = false) {
  const hx = nx * 0.5;
  const hy = ny * 0.5;
  const hz = nz * 0.5;
  const cx = inAffine[0] * hx + inAffine[1] * hy + inAffine[2] * hz + inAffine[3];
  const cy = inAffine[4] * hx + inAffine[5] * hy + inAffine[6] * hz + inAffine[7];
  const cz = inAffine[8] * hx + inAffine[9] * hy + inAffine[10] * hz + inAffine[11];

  const half = CONFORM_DIM * 0.5;
  if (toRAS) {
    return [
      1, 0, 0, cx - half,
      0, 1, 0, cy - half,
      0, 0, 1, cz - half,
      0, 0, 0, 1,
    ];
  }
  return [
    -1, 0, 0, cx + half,
    0, 0, 1, cy - half,
    0, -1, 0, cz + half,
    0, 0, 0, 1,
  ];
}

function isConformSameGrid(nx, ny, nz, outToIn) {
  if (nx !== CONFORM_DIM || ny !== CONFORM_DIM || nz !== CONFORM_DIM) return false;
  for (let r = 0; r < 3; r++) {
    const r4 = r * 4;
    let shift = Math.abs(outToIn[r4 + 3]);
    for (let c = 0; c < 3; c++) {
      shift += Math.abs(outToIn[r4 + c] - (r === c ? 1 : 0)) * (CONFORM_DIM - 1);
    }
    if (shift >= 1e-3) return false;
  }
  return true;
}

function clampScaledF32(v, srcMin, scale) {
  const scaled = scale * (v - srcMin);
  return scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.fround(scaled);
}

function buildHistogram1000FromFloatVol(vol, n, rawMin, rawMax, nz, nltz) {
  let srcMin = rawMin;
  let flooredNegative = false;
  if (srcMin < 0 && (100 * nltz) / n < 2.0) {
    srcMin = 0;
    flooredNegative = true;
  }

  const binSize = Math.fround((rawMax - srcMin) / 1000);
  if (!(binSize > 0)) {
    return { n, rawMin, rawMax, srcMin, nz, flooredNegative, binSize: 0, hist: null };
  }

  const invBinSize = 1 / binSize;
  const hist = new Uint32Array(1000);
  for (let i = 0; i < n; i++) {
    const raw = Math.fround((vol[i] - srcMin) * invBinSize);
    const bin = raw <= 0 ? 0 : raw >= 999 ? 999 : raw | 0;
    hist[bin]++;
  }

  return { n, rawMin, rawMax, srcMin, nz, flooredNegative, binSize, hist };
}

function analyzeIntensityDistribution(vol) {
  const n = vol.length;
  if (n === 0) {
    return {
      n: 0,
      rawMin: 0,
      rawMax: 0,
      srcMin: 0,
      nz: 0,
      flooredNegative: false,
      binSize: 0,
      hist: null,
    };
  }

  let rawMin = Infinity;
  let rawMax = -Infinity;
  let nz = 0;
  let nltz = 0;
  for (let i = 0; i < n; i++) {
    let v = vol[i];
    if (!Number.isFinite(v)) {
      v = 0;
      vol[i] = 0;
    }
    if (v < rawMin) rawMin = v;
    if (v > rawMax) rawMax = v;
    if (v >= 1e-15 || v <= -1e-15) nz++;
    if (v < 0) nltz++;
  }

  return buildHistogram1000FromFloatVol(vol, n, rawMin, rawMax, nz, nltz);
}

function resolveUpperClipScale(stats, fHigh = DISPLAY_CONFORM_FHIGH) {
  if (!stats.hist || !(stats.binSize > 0)) {
    return {
      srcMin: stats.srcMin,
      srcMax: stats.rawMax,
      scale: 1,
      flooredNegative: stats.flooredNegative,
      degenerate: true,
    };
  }

  const tailFrac = Math.max(0, Math.min(1, 1 - fHigh));
  const nth = stats.n - Math.floor(tailFrac * stats.nz);
  let cumulative = 0;
  let idx = 0;
  for (; idx < 999; idx++) {
    cumulative += stats.hist[idx];
    if (cumulative + stats.hist[idx + 1] >= nth) break;
  }

  const srcMax = Math.fround(idx * stats.binSize + stats.srcMin);
  const scale = stats.srcMin !== srcMax ? Math.fround(255 / (srcMax - stats.srcMin)) : 1;
  return {
    srcMin: stats.srcMin,
    srcMax,
    scale,
    flooredNegative: stats.flooredNegative,
    degenerate: false,
  };
}

function applyScaleInPlace(vol, info) {
  const n = vol.length;
  let minScaled = Infinity;
  if (info.degenerate) {
    for (let i = 0; i < n; i++) {
      const v = vol[i];
      const sv = v <= 0 ? 0 : v >= 255 ? 255 : v;
      vol[i] = sv;
      if (sv < minScaled) minScaled = sv;
    }
    return n > 0 ? minScaled : 0;
  }
  const { srcMin, scale } = info;
  for (let i = 0; i < n; i++) {
    const scaled = scale * (vol[i] - srcMin);
    const sv = scaled <= 0 ? 0 : scaled >= 255 ? 255 : scaled;
    vol[i] = sv;
    if (sv < minScaled) minScaled = sv;
  }
  return n > 0 ? Math.fround(minScaled) : 0;
}

/**
 * In-place intensity rescale:
 *   - Floors src_min to 0 when < 2% of voxels are negative (suppressing Gibbs/air ringing).
 *   - Clips the upper tail of non-zero voxels via a 1000-bin histogram.
 *   - Linearly rescales and clamps into [0, 255] in Float32.
 *
 * @param {Float32Array} vol - Finite float32 voxel array modified in place.
 * @param {number} [fHigh=0.999] - Upper non-zero quantile clip in (0, 1].
 * @returns {{ srcMin: number, srcMax: number, scale: number, flooredNegative: boolean }}
 */
export function scaleIntensityConform(vol, fHigh = DISPLAY_CONFORM_FHIGH) {
  if (vol.length === 0) {
    return { srcMin: 0, srcMax: 0, scale: 1, flooredNegative: false };
  }
  const stats = analyzeIntensityDistribution(vol);
  const info = resolveUpperClipScale(stats, fHigh);
  applyScaleInPlace(vol, info);
  return {
    srcMin: info.srcMin,
    srcMax: info.srcMax,
    scale: info.scale,
    flooredNegative: info.flooredNegative,
  };
}

/**
 * Clip inner X loop [0..255] to the exact valid trilinear range where
 * `0 <= Math.floor(x * m_r0 + b_r) < limit_r` for all 3 source axes.
 * Uses a ±1 voxel analytical guard followed by exact endpoint trimming so
 * floating-point roundoff can never drop or include an out-of-bounds voxel.
 */
function clipConformLinearX1D(b, m, limit) {
  if (limit <= 0) return [1, 0];
  if (m === 0) {
    const ib = Math.floor(b);
    return ib >= 0 && ib < limit ? [0, CONFORM_DIM - 1] : [1, 0];
  }
  let t0 = (-b) / m;
  let t1 = (limit - b) / m;
  if (t0 > t1) {
    const tmp = t0;
    t0 = t1;
    t1 = tmp;
  }
  let x0 = Math.max(0, Math.floor(t0) - 1);
  let x1 = Math.min(CONFORM_DIM - 1, Math.ceil(t1) + 1);
  while (x0 <= x1) {
    const ix = Math.floor(x0 * m + b);
    if (ix >= 0 && ix < limit) break;
    x0++;
  }
  while (x1 >= x0) {
    const ix = Math.floor(x1 * m + b);
    if (ix >= 0 && ix < limit) break;
    x1--;
  }
  return [x0, x1];
}

function clipConformLinearX3D(bx, by, bz, m00, m10, m20, nxM1, nyM1, nzM1) {
  if (nxM1 <= 0 || nyM1 <= 0 || nzM1 <= 0) return [1, 0];
  let x0 = 0;
  let x1 = CONFORM_DIM - 1;

  if (m00 === 0) {
    const ix = Math.floor(bx);
    if (ix < 0 || ix >= nxM1) return [1, 0];
  } else {
    let t0 = (-bx) / m00;
    let t1 = (nxM1 - bx) / m00;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    const a = Math.floor(t0) - 1;
    const b = Math.ceil(t1) + 1;
    if (a > x0) x0 = a;
    if (b < x1) x1 = b;
    if (x0 > x1) return [1, 0];
  }

  if (m10 === 0) {
    const iy = Math.floor(by);
    if (iy < 0 || iy >= nyM1) return [1, 0];
  } else {
    let t0 = (-by) / m10;
    let t1 = (nyM1 - by) / m10;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    const a = Math.floor(t0) - 1;
    const b = Math.ceil(t1) + 1;
    if (a > x0) x0 = a;
    if (b < x1) x1 = b;
    if (x0 > x1) return [1, 0];
  }

  if (m20 === 0) {
    const iz = Math.floor(bz);
    if (iz < 0 || iz >= nzM1) return [1, 0];
  } else {
    let t0 = (-bz) / m20;
    let t1 = (nzM1 - bz) / m20;
    if (t0 > t1) { const tmp = t0; t0 = t1; t1 = tmp; }
    const a = Math.floor(t0) - 1;
    const b = Math.ceil(t1) + 1;
    if (a > x0) x0 = a;
    if (b < x1) x1 = b;
    if (x0 > x1) return [1, 0];
  }

  while (x0 <= x1) {
    const ix = Math.floor(x0 * m00 + bx);
    const iy = Math.floor(x0 * m10 + by);
    const iz = Math.floor(x0 * m20 + bz);
    if (ix >= 0 && ix < nxM1 && iy >= 0 && iy < nyM1 && iz >= 0 && iz < nzM1) break;
    x0++;
  }
  while (x1 >= x0) {
    const ix = Math.floor(x1 * m00 + bx);
    const iy = Math.floor(x1 * m10 + by);
    const iz = Math.floor(x1 * m20 + bz);
    if (ix >= 0 && ix < nxM1 && iy >= 0 && iy < nyM1 && iz >= 0 && iz < nzM1) break;
    x1--;
  }
  return [x0, x1];
}

function resliceTrilinearFloatToU8OrF32(vol, nx, ny, nz, outToIn, outImg, asFloat32, fillVal, outHist256) {
  let fillU8 = 0;
  if (fillVal !== 0) {
    if (asFloat32) {
      outImg.fill(fillVal * (1 / 255));
    } else {
      fillU8 = Math.min(255, Math.max(0, Math.round(fillVal)));
      if (fillU8 !== 0) outImg.fill(fillU8);
    }
  }

  const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
  const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
  const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
  const nxy = nx * ny;
  const nxM1 = nx - 1;
  const nyM1 = ny - 1;
  const nzM1 = nz - 1;
  const inv255 = 1 / 255;
  let written = 0;

  if (!asFloat32 && m10 === 0 && m20 === 0) {
    // Fast orthogonal specialization: Conform X maps purely along source X (RAS/LAS/LIA/RIA/LPS/RPS).
    for (let z = 0; z < CONFORM_DIM; z++) {
      const zOut = z * CONFORM_PLANE;
      const zx = z * m02 + m03;
      const zy = z * m12 + m13;
      const zz = z * m22 + m23;
      for (let y = 0; y < CONFORM_DIM; y++) {
        const by = y * m11 + zy;
        const iy = Math.floor(by);
        if (iy < 0 || iy >= nyM1) continue;
        const bz = y * m21 + zz;
        const iz = Math.floor(bz);
        if (iz < 0 || iz >= nzM1) continue;
        const bx = y * m01 + zx;
        const [x0, x1] = clipConformLinearX1D(bx, m00, nxM1);
        if (x0 > x1) continue;

        const dy = by - iy;
        const dz = bz - iz;
        const wy0 = 1 - dy;
        const wz0 = 1 - dz;
        const row00 = iy * nx + iz * nxy;
        const row10 = row00 + nx;
        const row01 = row00 + nxy;
        const row11 = row01 + nx;
        let outIdx = zOut + y * CONFORM_DIM + x0;
        for (let x = x0; x <= x1; x++, outIdx++) {
          const fxp = x * m00 + bx;
          const ix = Math.floor(fxp);
          const dx = fxp - ix;
          const wx0 = 1 - dx;
          const v00 = vol[row00 + ix] * wx0 + vol[row00 + ix + 1] * dx;
          const v10 = vol[row10 + ix] * wx0 + vol[row10 + ix + 1] * dx;
          const v01 = vol[row01 + ix] * wx0 + vol[row01 + ix + 1] * dx;
          const v11 = vol[row11 + ix] * wx0 + vol[row11 + ix + 1] * dx;
          const vf = Math.fround((v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz);
          const q = vf <= 0 ? 0 : vf >= 255 ? 255 : (vf + 0.5) | 0;
          outImg[outIdx] = q;
          outHist256[q]++;
        }
        written += x1 - x0 + 1;
      }
    }
    outHist256[fillU8] += CONFORM_NVOX - written;
    return;
  }

  if (!asFloat32 && m00 === 0 && m20 === 0) {
    // Fast orthogonal specialization: Conform X maps purely along source Y (sagittal PIL/PIR/ASL/ASR).
    for (let z = 0; z < CONFORM_DIM; z++) {
      const zOut = z * CONFORM_PLANE;
      const zx = z * m02 + m03;
      const zy = z * m12 + m13;
      const zz = z * m22 + m23;
      for (let y = 0; y < CONFORM_DIM; y++) {
        const bx = y * m01 + zx;
        const ix = Math.floor(bx);
        if (ix < 0 || ix >= nxM1) continue;
        const bz = y * m21 + zz;
        const iz = Math.floor(bz);
        if (iz < 0 || iz >= nzM1) continue;
        const by = y * m11 + zy;
        const [x0, x1] = clipConformLinearX1D(by, m10, nyM1);
        if (x0 > x1) continue;

        const dx = bx - ix;
        const wx0 = 1 - dx;
        const dz = bz - iz;
        const wz0 = 1 - dz;
        const xz0 = ix + iz * nxy;
        const xz1 = xz0 + nxy;
        let outIdx = zOut + y * CONFORM_DIM + x0;
        for (let x = x0; x <= x1; x++, outIdx++) {
          const fyp = x * m10 + by;
          const iy = Math.floor(fyp);
          const dy = fyp - iy;
          const wy0 = 1 - dy;
          const yOff = iy * nx;
          const p0 = xz0 + yOff;
          const p1 = xz1 + yOff;
          const v00 = vol[p0] * wx0 + vol[p0 + 1] * dx;
          const v10 = vol[p0 + nx] * wx0 + vol[p0 + nx + 1] * dx;
          const v01 = vol[p1] * wx0 + vol[p1 + 1] * dx;
          const v11 = vol[p1 + nx] * wx0 + vol[p1 + nx + 1] * dx;
          const vf = Math.fround((v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz);
          const q = vf <= 0 ? 0 : vf >= 255 ? 255 : (vf + 0.5) | 0;
          outImg[outIdx] = q;
          outHist256[q]++;
        }
        written += x1 - x0 + 1;
      }
    }
    outHist256[fillU8] += CONFORM_NVOX - written;
    return;
  }

  if (!asFloat32 && m00 === 0 && m10 === 0) {
    // Fast orthogonal specialization: Conform X maps purely along source Z.
    for (let z = 0; z < CONFORM_DIM; z++) {
      const zOut = z * CONFORM_PLANE;
      const zx = z * m02 + m03;
      const zy = z * m12 + m13;
      const zz = z * m22 + m23;
      for (let y = 0; y < CONFORM_DIM; y++) {
        const bx = y * m01 + zx;
        const ix = Math.floor(bx);
        if (ix < 0 || ix >= nxM1) continue;
        const by = y * m11 + zy;
        const iy = Math.floor(by);
        if (iy < 0 || iy >= nyM1) continue;
        const bz = y * m21 + zz;
        const [x0, x1] = clipConformLinearX1D(bz, m20, nzM1);
        if (x0 > x1) continue;

        const dx = bx - ix;
        const wx0 = 1 - dx;
        const dy = by - iy;
        const wy0 = 1 - dy;
        const xy0 = ix + iy * nx;
        const xy1 = xy0 + nx;
        let outIdx = zOut + y * CONFORM_DIM + x0;
        for (let x = x0; x <= x1; x++, outIdx++) {
          const fzp = x * m20 + bz;
          const iz = Math.floor(fzp);
          const dz = fzp - iz;
          const wz0 = 1 - dz;
          const z0Off = iz * nxy;
          const z1Off = z0Off + nxy;
          const v00 = vol[xy0 + z0Off] * wx0 + vol[xy0 + z0Off + 1] * dx;
          const v10 = vol[xy1 + z0Off] * wx0 + vol[xy1 + z0Off + 1] * dx;
          const v01 = vol[xy0 + z1Off] * wx0 + vol[xy0 + z1Off + 1] * dx;
          const v11 = vol[xy1 + z1Off] * wx0 + vol[xy1 + z1Off + 1] * dx;
          const vf = Math.fround((v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz);
          const q = vf <= 0 ? 0 : vf >= 255 ? 255 : (vf + 0.5) | 0;
          outImg[outIdx] = q;
          outHist256[q]++;
        }
        written += x1 - x0 + 1;
      }
    }
    outHist256[fillU8] += CONFORM_NVOX - written;
    return;
  }

  // General oblique trilinear path with exact row clipping (zero inner bounds branches).
  for (let z = 0; z < CONFORM_DIM; z++) {
    const zOut = z * CONFORM_PLANE;
    const zx = z * m02 + m03;
    const zy = z * m12 + m13;
    const zz = z * m22 + m23;
    for (let y = 0; y < CONFORM_DIM; y++) {
      const bx = y * m01 + zx;
      const by = y * m11 + zy;
      const bz = y * m21 + zz;
      const [x0, x1] = clipConformLinearX3D(bx, by, bz, m00, m10, m20, nxM1, nyM1, nzM1);
      if (x0 > x1) continue;
      let outIdx = zOut + y * CONFORM_DIM + x0;
      for (let x = x0; x <= x1; x++, outIdx++) {
        const fxp = x * m00 + bx;
        const fyp = x * m10 + by;
        const fzp = x * m20 + bz;
        const ix = Math.floor(fxp);
        const iy = Math.floor(fyp);
        const iz = Math.floor(fzp);
        const dx = fxp - ix;
        const dy = fyp - iy;
        const dz = fzp - iz;
        const wx0 = 1 - dx;
        const wy0 = 1 - dy;
        const wz0 = 1 - dz;
        const p = ix + iy * nx + iz * nxy;
        const v00 = vol[p] * wx0 + vol[p + 1] * dx;
        const v10 = vol[p + nx] * wx0 + vol[p + nx + 1] * dx;
        const v01 = vol[p + nxy] * wx0 + vol[p + nxy + 1] * dx;
        const v11 = vol[p + nx + nxy] * wx0 + vol[p + nx + nxy + 1] * dx;
        const v = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz;
        if (asFloat32) {
          outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255;
        } else {
          const vf = Math.fround(v);
          const q = vf <= 0 ? 0 : vf >= 255 ? 255 : (vf + 0.5) | 0;
          outImg[outIdx] = q;
          outHist256[q]++;
        }
      }
      written += x1 - x0 + 1;
    }
  }
  if (!asFloat32) {
    outHist256[fillU8] += CONFORM_NVOX - written;
  }
}

function resliceTrilinearCodeLutToU8OrF32(codeView, lutF32, nx, ny, nz, outToIn, outImg, asFloat32, fillVal, outHist256) {
  let fillU8 = 0;
  if (fillVal !== 0) {
    if (asFloat32) {
      outImg.fill(fillVal * (1 / 255));
    } else {
      fillU8 = Math.min(255, Math.max(0, Math.round(fillVal)));
      if (fillU8 !== 0) outImg.fill(fillU8);
    }
  }

  const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
  const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
  const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
  const nxy = nx * ny;
  const nxM1 = nx - 1;
  const nyM1 = ny - 1;
  const nzM1 = nz - 1;
  const inv255 = 1 / 255;
  let written = 0;

  for (let z = 0; z < CONFORM_DIM; z++) {
    const zOut = z * CONFORM_PLANE;
    const zx = z * m02 + m03;
    const zy = z * m12 + m13;
    const zz = z * m22 + m23;
    for (let y = 0; y < CONFORM_DIM; y++) {
      const bx = y * m01 + zx;
      const by = y * m11 + zy;
      const bz = y * m21 + zz;
      const [x0, x1] = clipConformLinearX3D(bx, by, bz, m00, m10, m20, nxM1, nyM1, nzM1);
      if (x0 > x1) continue;
      let outIdx = zOut + y * CONFORM_DIM + x0;
      for (let x = x0; x <= x1; x++, outIdx++) {
        const fxp = x * m00 + bx;
        const fyp = x * m10 + by;
        const fzp = x * m20 + bz;
        const ix = Math.floor(fxp);
        const iy = Math.floor(fyp);
        const iz = Math.floor(fzp);
        const dx = fxp - ix;
        const dy = fyp - iy;
        const dz = fzp - iz;
        const wx0 = 1 - dx;
        const wy0 = 1 - dy;
        const wz0 = 1 - dz;
        const p = ix + iy * nx + iz * nxy;
        const v00 = lutF32[codeView[p]] * wx0 + lutF32[codeView[p + 1]] * dx;
        const v10 = lutF32[codeView[p + nx]] * wx0 + lutF32[codeView[p + nx + 1]] * dx;
        const v01 = lutF32[codeView[p + nxy]] * wx0 + lutF32[codeView[p + nxy + 1]] * dx;
        const v11 = lutF32[codeView[p + nx + nxy]] * wx0 + lutF32[codeView[p + nx + nxy + 1]] * dx;
        const v = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz;
        if (asFloat32) {
          outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255;
        } else {
          const vf = Math.fround(v);
          const q = vf <= 0 ? 0 : vf >= 255 ? 255 : (vf + 0.5) | 0;
          outImg[outIdx] = q;
          outHist256[q]++;
        }
      }
      written += x1 - x0 + 1;
    }
  }
  if (!asFloat32) {
    outHist256[fillU8] += CONFORM_NVOX - written;
  }
}

const _histU8Lanes = new Uint32Array(1024);
const _pairLut16 = new Uint16Array(65536);

function countHistU8Chunk(u32, start, end, lanes) {
  let zWords = 0;
  for (let q = start; q < end; q++) {
    const w = u32[q];
    if (w === 0) {
      zWords++;
      continue;
    }
    lanes[w & 0xff]++;
    lanes[256 + ((w >>> 8) & 0xff)]++;
    lanes[512 + ((w >>> 16) & 0xff)]++;
    lanes[768 + (w >>> 24)]++;
  }
  return zWords;
}

function countHistU8Fast(srcU8, nvox) {
  const out = new Uint32Array(256);
  let i = 0;
  if ((srcU8.byteOffset & 3) === 0 && nvox >= 64) {
    _histU8Lanes.fill(0);
    const qLen = nvox >>> 2;
    const u32 = new Uint32Array(srcU8.buffer, srcU8.byteOffset, qLen);
    let zWords = 0;
    for (let s = 0; s < qLen; s += 16384) {
      zWords += countHistU8Chunk(u32, s, s + 16384 < qLen ? s + 16384 : qLen, _histU8Lanes);
    }
    for (let b = 0; b < 256; b++) {
      out[b] =
        _histU8Lanes[b] +
        _histU8Lanes[256 + b] +
        _histU8Lanes[512 + b] +
        _histU8Lanes[768 + b];
    }
    out[0] += zWords * 4;
    i = qLen << 2;
  }
  for (; i < nvox; i++) {
    out[srcU8[i]]++;
  }
  return out;
}

function countHistU16Chunk(u32, start, end, out) {
  let zWords = 0;
  for (let q = start; q < end; q++) {
    const w = u32[q];
    if (w === 0) {
      zWords++;
      continue;
    }
    out[w & 0xffff]++;
    out[w >>> 16]++;
  }
  return zWords;
}

function countHistU16Fast(srcU16, nvox) {
  const out = new Uint32Array(65536);
  let i = 0;
  if ((srcU16.byteOffset & 3) === 0 && nvox >= 64) {
    const qLen = nvox >>> 1;
    const u32 = new Uint32Array(srcU16.buffer, srcU16.byteOffset, qLen);
    let zWords = 0;
    for (let s = 0; s < qLen; s += 16384) {
      zWords += countHistU16Chunk(u32, s, s + 16384 < qLen ? s + 16384 : qLen, out);
    }
    out[0] += zWords * 2;
    i = qLen << 1;
  }
  for (; i < nvox; i++) {
    out[srcU16[i]]++;
  }
  return out;
}

function mapLutU8ZeroChunk(s32, d32, lut16, start, end) {
  for (let q = start; q < end; q++) {
    const w = s32[q];
    if (w === 0) continue;
    d32[q] = (lut16[w & 0xffff] | (lut16[w >>> 16] << 16)) >>> 0;
  }
}

function mapLutU8DenseChunk(s32, d32, lut16, start, end) {
  for (let q = start; q < end; q++) {
    const w = s32[q];
    d32[q] = (lut16[w & 0xffff] | (lut16[w >>> 16] << 16)) >>> 0;
  }
}

function mapSameGridLutU8Fast(srcU8, dstU8, lut8, nvox) {
  let i = 0;
  if ((srcU8.byteOffset & 3) === 0 && (dstU8.byteOffset & 3) === 0 && nvox >= 65536) {
    for (let hi = 0; hi < 256; hi++) {
      const mHi = lut8[hi] << 8;
      const base = hi << 8;
      for (let lo = 0; lo < 256; lo++) {
        _pairLut16[base + lo] = mHi | lut8[lo];
      }
    }
    const qLen = nvox >>> 2;
    const s32 = new Uint32Array(srcU8.buffer, srcU8.byteOffset, qLen);
    const d32 = new Uint32Array(dstU8.buffer, dstU8.byteOffset, qLen);
    if (lut8[0] === 0) {
      for (let s = 0; s < qLen; s += 16384) {
        mapLutU8ZeroChunk(s32, d32, _pairLut16, s, s + 16384 < qLen ? s + 16384 : qLen);
      }
    } else {
      for (let s = 0; s < qLen; s += 16384) {
        mapLutU8DenseChunk(s32, d32, _pairLut16, s, s + 16384 < qLen ? s + 16384 : qLen);
      }
    }
    i = qLen << 2;
  }
  for (; i < nvox; i++) {
    dstU8[i] = lut8[srcU8[i]];
  }
}

function mapSameGridLutU16Fast(srcU16, dstU8, lut16To8, nvox) {
  for (let s = 0; s < nvox; s += 16384) {
    const end = s + 16384 < nvox ? s + 16384 : nvox;
    for (let i = s; i < end; i++) {
      dstU8[i] = lut16To8[srcU16[i]];
    }
  }
}

/**
 * Prepare & validate input volume, resolving intensity clip parameters, target
 * affine, and `sameGrid` status in a single pass over `raw` (with zero 64 MiB
 * `Float32Array` allocation for 8-bit and 16-bit integer inputs when `!comply`).
 */
function prepareConformInput({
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
  let nx = dims[1] | 0;
  let ny = dims[2] | 0;
  let nz = dims[3] | 0;
  if (nx < 1 || ny < 1 || nz < 1) {
    throw new Error(`Invalid input volume dimensions: [${nx}, ${ny}, ${nz}]`);
  }

  let flatAffine = Array.isArray(affine[0]) ? affine.flat() : Array.from(affine);
  if (!isValidAffine(flatAffine)) {
    throw new Error('Cannot conform volume: invalid or singular affine matrix.');
  }

  const raw = toTypedArray(img, datatypeCode);
  const nvox = nx * ny * nz;
  if (!raw || raw.length < nvox) {
    throw new Error(`Input buffer length (${raw ? raw.length : 0}) is smaller than ${nx}x${ny}x${nz}`);
  }

  const hasScaling = Number.isFinite(sclSlope) && sclSlope !== 0;
  const slope = hasScaling ? sclSlope : 1;
  const inter = hasScaling && Number.isFinite(sclInter) ? sclInter : 0;

  const is8Bit =
    raw instanceof Uint8Array ||
    raw instanceof Uint8ClampedArray ||
    raw instanceof Int8Array;
  const is16Bit = raw instanceof Uint16Array || raw instanceof Int16Array;

  // Fast zero-Float32Array histogram + LUT analysis for 8-bit (nvox >= 256) and 16-bit (nvox >= 16384).
  if (!comply && ((is8Bit && nvox >= 256) || (is16Bit && nvox >= 16384))) {
    const numCodes = is8Bit ? 256 : 65536;
    const isSigned = raw instanceof Int8Array || raw instanceof Int16Array;
    const signBit = numCodes >> 1;
    const codeView = is8Bit
      ? (raw instanceof Uint8Array ? raw : new Uint8Array(raw.buffer, raw.byteOffset, nvox))
      : (raw instanceof Uint16Array ? raw : new Uint16Array(raw.buffer, raw.byteOffset, nvox));

    const codeHist = is8Bit
      ? countHistU8Fast(codeView, nvox)
      : countHistU16Fast(codeView, nvox);

    const codeToVal = new Float32Array(numCodes);
    let finiteCount = 0;
    let rawConstMin = Infinity;
    let rawConstMax = -Infinity;
    let volMin = Infinity;
    let volMax = -Infinity;
    let nzCount = 0;
    let nltz = 0;
    let hadF32Overflow = false;

    for (let k = 0; k < numCodes; k++) {
      const cnt = codeHist[k];
      if (cnt === 0) continue;
      const rv = isSigned && k >= signBit ? k - numCodes : k;
      const dv = rv * slope + inter;
      let fv;
      if (Number.isFinite(dv)) {
        finiteCount += cnt;
        if (rv < rawConstMin) rawConstMin = rv;
        if (rv > rawConstMax) rawConstMax = rv;
        fv = Math.fround(dv);
        if (!Number.isFinite(fv)) {
          fv = 0;
          hadF32Overflow = true;
        }
      } else {
        fv = 0;
        hadF32Overflow = true;
      }
      if (ct) {
        const val = (fv > -1000.0 ? fv : -1000.0) + 1000.0;
        const shifted = val - 900.0;
        const boost = shifted <= 0 ? 0 : shifted >= 200.0 ? 200.0 : shifted;
        fv = Math.fround(val + boost * 9.0);
      }
      codeToVal[k] = fv;
      if (fv < volMin) volMin = fv;
      if (fv > volMax) volMax = fv;
      if (fv >= 1e-15 || fv <= -1e-15) nzCount += cnt;
      if (fv < 0) nltz += cnt;
    }

    if (finiteCount === 0) {
      throw new Error(
        rejectConstant
          ? 'brainchop-core: input has no finite voxels'
          : 'Input volume contains no finite voxel values.'
      );
    }
    if (rejectConstant && rawConstMin === rawConstMax) {
      throw new Error(
        `brainchop-core: input image is constant (all ${finiteCount} finite voxels equal ${rawConstMin}; zero contrast)`
      );
    }

    let srcMin = volMin;
    let flooredNegative = false;
    if (srcMin < 0 && (100 * nltz) / nvox < 2.0) {
      srcMin = 0;
      flooredNegative = true;
    }
    const binSize = Math.fround((volMax - srcMin) / 1000);
    let hist1000 = null;
    if (binSize > 0) {
      hist1000 = new Uint32Array(1000);
      const invBinSize = 1 / binSize;
      for (let k = 0; k < numCodes; k++) {
        const cnt = codeHist[k];
        if (cnt === 0) continue;
        const rawBin = Math.fround((codeToVal[k] - srcMin) * invBinSize);
        const bin = rawBin <= 0 ? 0 : rawBin >= 999 ? 999 : rawBin | 0;
        hist1000[bin] += cnt;
      }
    }

    const stats = {
      n: nvox,
      rawMin: volMin,
      rawMax: volMax,
      srcMin,
      nz: nzCount,
      flooredNegative,
      binSize: binSize > 0 ? binSize : 0,
      hist: hist1000,
    };
    const displayInfo = resolveUpperClipScale(stats, fHigh);
    const inferInfo =
      inferenceFHigh != null && !asFloat32 ? resolveUpperClipScale(stats, inferenceFHigh) : null;
    const needDualOutput = Boolean(
      inferInfo && !displayInfo.degenerate && inferInfo.scale !== displayInfo.scale
    );

    const outAffine = computeConformAffine(nx, ny, nz, flatAffine, toRAS);
    const outToIn = mulAffine4x4(invertAffine4x4(flatAffine), outAffine);
    const sameGrid = isConformSameGrid(nx, ny, nz, outToIn);

    const dtypeMode = raw instanceof Int8Array
      ? 1
      : (raw instanceof Uint8Array || raw instanceof Uint8ClampedArray)
        ? 0
        : raw instanceof Uint16Array
          ? 2
          : 3;

    return {
      mode: 'lut',
      raw,
      codeView,
      codeHist,
      codeToVal,
      numCodes,
      dtypeMode,
      hadF32Overflow,
      nx,
      ny,
      nz,
      nvox,
      slope,
      inter,
      hasScaling: slope !== 1 || inter !== 0,
      ct,
      comply: false,
      isLinear,
      asFloat32,
      inferenceFHigh,
      stats,
      displayInfo,
      inferInfo,
      needDualOutput,
      outAffine,
      outToIn,
      sameGrid,
    };
  }

  // General fused single-pass decode + NaN sanitize + constant guard + CT Cormack + min/max/nz/nltz.
  let vol = new Float32Array(nvox);
  const isBigInt = raw instanceof BigInt64Array || raw instanceof BigUint64Array;
  let finiteCount = 0;
  let rawConstMin = Infinity;
  let rawConstMax = -Infinity;
  let volMin = Infinity;
  let volMax = -Infinity;
  let nzCount = 0;
  let nltz = 0;

  if (isBigInt) {
    for (let i = 0; i < nvox; i++) {
      const rv = Number(raw[i]);
      const dv = rv * slope + inter;
      let fv = 0;
      if (Number.isFinite(dv)) {
        finiteCount++;
        if (rv < rawConstMin) rawConstMin = rv;
        if (rv > rawConstMax) rawConstMax = rv;
        fv = Math.fround(dv);
        if (!Number.isFinite(fv)) fv = 0;
      }
      if (ct) {
        const val = (fv > -1000.0 ? fv : -1000.0) + 1000.0;
        const shifted = val - 900.0;
        const boost = shifted <= 0 ? 0 : shifted >= 200.0 ? 200.0 : shifted;
        fv = Math.fround(val + boost * 9.0);
      }
      vol[i] = fv;
      if (fv < volMin) volMin = fv;
      if (fv > volMax) volMax = fv;
      if (fv >= 1e-15 || fv <= -1e-15) nzCount++;
      if (fv < 0) nltz++;
    }
  } else if (slope === 1 && inter === 0) {
    for (let i = 0; i < nvox; i++) {
      const rv = raw[i];
      let fv = 0;
      if (Number.isFinite(rv)) {
        finiteCount++;
        if (rv < rawConstMin) rawConstMin = rv;
        if (rv > rawConstMax) rawConstMax = rv;
        fv = Math.fround(rv);
        if (!Number.isFinite(fv)) fv = 0;
      }
      if (ct) {
        const val = (fv > -1000.0 ? fv : -1000.0) + 1000.0;
        const shifted = val - 900.0;
        const boost = shifted <= 0 ? 0 : shifted >= 200.0 ? 200.0 : shifted;
        fv = Math.fround(val + boost * 9.0);
      }
      vol[i] = fv;
      if (fv < volMin) volMin = fv;
      if (fv > volMax) volMax = fv;
      if (fv >= 1e-15 || fv <= -1e-15) nzCount++;
      if (fv < 0) nltz++;
    }
  } else {
    for (let i = 0; i < nvox; i++) {
      const rv = raw[i];
      const dv = rv * slope + inter;
      let fv = 0;
      if (Number.isFinite(dv)) {
        finiteCount++;
        if (rv < rawConstMin) rawConstMin = rv;
        if (rv > rawConstMax) rawConstMax = rv;
        fv = Math.fround(dv);
        if (!Number.isFinite(fv)) fv = 0;
      }
      if (ct) {
        const val = (fv > -1000.0 ? fv : -1000.0) + 1000.0;
        const shifted = val - 900.0;
        const boost = shifted <= 0 ? 0 : shifted >= 200.0 ? 200.0 : shifted;
        fv = Math.fround(val + boost * 9.0);
      }
      vol[i] = fv;
      if (fv < volMin) volMin = fv;
      if (fv > volMax) volMax = fv;
      if (fv >= 1e-15 || fv <= -1e-15) nzCount++;
      if (fv < 0) nltz++;
    }
  }

  if (finiteCount === 0) {
    throw new Error(
      rejectConstant
        ? 'brainchop-core: input has no finite voxels'
        : 'Input volume contains no finite voxel values.'
    );
  }
  if (rejectConstant && rawConstMin === rawConstMax) {
    throw new Error(
      `brainchop-core: input image is constant (all ${finiteCount} finite voxels equal ${rawConstMin}; zero contrast)`
    );
  }

  // Optional `--comply` transform before standard conform (matches src/brainchopc.c:483).
  if (comply) {
    scaleIntensityFullRangeInPlace(vol);
    const rasAffine = computeConformAffine(nx, ny, nz, flatAffine, true);
    const rasOutToIn = mulAffine4x4(invertAffine4x4(flatAffine), rasAffine);
    const rasSameGrid = isConformSameGrid(nx, ny, nz, rasOutToIn);
    if (!rasSameGrid) {
      const rasVol = new Float32Array(CONFORM_NVOX);
      let fillVal = vol[0];
      for (let i = 1; i < vol.length; i++) {
        if (vol[i] < fillVal) fillVal = vol[i];
      }
      if (fillVal !== 0) rasVol.fill(fillVal);
      const m00 = rasOutToIn[0], m01 = rasOutToIn[1], m02 = rasOutToIn[2], m03 = rasOutToIn[3];
      const m10 = rasOutToIn[4], m11 = rasOutToIn[5], m12 = rasOutToIn[6], m13 = rasOutToIn[7];
      const m20 = rasOutToIn[8], m21 = rasOutToIn[9], m22 = rasOutToIn[10], m23 = rasOutToIn[11];
      const nxy = nx * ny;
      const nxM1 = nx - 1, nyM1 = ny - 1, nzM1 = nz - 1;
      for (let z = 0; z < CONFORM_DIM; z++) {
        const zOut = z * CONFORM_PLANE;
        const zx = z * m02 + m03, zy = z * m12 + m13, zz = z * m22 + m23;
        for (let y = 0; y < CONFORM_DIM; y++) {
          const bx = y * m01 + zx, by = y * m11 + zy, bz = y * m21 + zz;
          const [x0, x1] = clipConformLinearX3D(bx, by, bz, m00, m10, m20, nxM1, nyM1, nzM1);
          if (x0 > x1) continue;
          let outIdx = zOut + y * CONFORM_DIM + x0;
          for (let x = x0; x <= x1; x++, outIdx++) {
            const fxp = x * m00 + bx, fyp = x * m10 + by, fzp = x * m20 + bz;
            const ix = Math.floor(fxp), iy = Math.floor(fyp), iz = Math.floor(fzp);
            const dx = fxp - ix, dy = fyp - iy, dz = fzp - iz;
            const wx0 = 1 - dx, wy0 = 1 - dy, wz0 = 1 - dz;
            const p = ix + iy * nx + iz * nxy;
            const v00 = vol[p] * wx0 + vol[p + 1] * dx;
            const v10 = vol[p + nx] * wx0 + vol[p + nx + 1] * dx;
            const v01 = vol[p + nxy] * wx0 + vol[p + nxy + 1] * dx;
            const v11 = vol[p + nx + nxy] * wx0 + vol[p + nx + nxy + 1] * dx;
            rasVol[outIdx] = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz;
          }
        }
      }
      vol = rasVol;
    }
    nx = CONFORM_DIM;
    ny = CONFORM_DIM;
    nz = CONFORM_DIM;
    flatAffine = rasAffine;
  }

  const stats = comply
    ? analyzeIntensityDistribution(vol)
    : buildHistogram1000FromFloatVol(vol, nvox, volMin, volMax, nzCount, nltz);
  const displayInfo = resolveUpperClipScale(stats, fHigh);
  const inferInfo =
    inferenceFHigh != null && !asFloat32 ? resolveUpperClipScale(stats, inferenceFHigh) : null;
  const needDualOutput = Boolean(
    inferInfo && !displayInfo.degenerate && inferInfo.scale !== displayInfo.scale
  );

  const outAffine = computeConformAffine(nx, ny, nz, flatAffine, toRAS);
  const outToIn = mulAffine4x4(invertAffine4x4(flatAffine), outAffine);
  const sameGrid = isConformSameGrid(nx, ny, nz, outToIn);

  return {
    mode: 'float',
    vol,
    dtypeMode: 4,
    hadF32Overflow: false,
    nx,
    ny,
    nz,
    nvox: vol.length,
    slope: 1,
    inter: 0,
    hasScaling: false,
    ct: false,
    comply,
    isLinear,
    asFloat32,
    inferenceFHigh,
    stats,
    displayInfo,
    inferInfo,
    needDualOutput,
    outAffine,
    outToIn,
    sameGrid,
  };
}

function finishConformOnCpu(prep) {
  const {
    nx,
    ny,
    nz,
    isLinear,
    asFloat32,
    inferenceFHigh,
    stats,
    displayInfo,
    inferInfo,
    needDualOutput,
    outAffine,
    outToIn,
    sameGrid,
  } = prep;

  const outImg = asFloat32 ? new Float32Array(CONFORM_NVOX) : new Uint8Array(CONFORM_NVOX);
  const outHist256 = asFloat32 ? null : new Uint32Array(256);
  let inferenceImg = null;
  let inferenceHist256 = null;

  if (prep.mode === 'lut' && !needDualOutput) {
    const { codeView, codeHist, codeToVal, numCodes } = prep;
    let fillVal = Infinity;
    if (displayInfo.degenerate) {
      for (let k = 0; k < numCodes; k++) {
        if (codeHist[k] === 0) continue;
        const v = codeToVal[k];
        const sv = v <= 0 ? 0 : v >= 255 ? 255 : v;
        codeToVal[k] = sv;
        if (sv < fillVal) fillVal = sv;
      }
    } else {
      const sMin = displayInfo.srcMin;
      const sc = displayInfo.scale;
      for (let k = 0; k < numCodes; k++) {
        if (codeHist[k] === 0) continue;
        const scaled = sc * (codeToVal[k] - sMin);
        const sv = scaled <= 0 ? 0 : scaled >= 255 ? 255 : Math.fround(scaled);
        codeToVal[k] = sv;
        if (sv < fillVal) fillVal = sv;
      }
    }
    if (!Number.isFinite(fillVal)) fillVal = 0;

    if (sameGrid) {
      if (asFloat32) {
        const lutOutF32 = new Float32Array(numCodes);
        for (let k = 0; k < numCodes; k++) {
          if (codeHist[k] !== 0) lutOutF32[k] = codeToVal[k] * (1 / 255);
        }
        for (let i = 0; i < CONFORM_NVOX; i++) {
          outImg[i] = lutOutF32[codeView[i]];
        }
      } else {
        const codeToU8 = new Uint8Array(numCodes);
        let isIdentityU8 = numCodes === 256 && !(prep.raw instanceof Int8Array);
        for (let k = 0; k < numCodes; k++) {
          const cnt = codeHist[k];
          if (cnt === 0) continue;
          const v = codeToVal[k];
          const u = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
          codeToU8[k] = u;
          outHist256[u] += cnt;
          if (u !== k) isIdentityU8 = false;
        }
        if (isIdentityU8) {
          outImg.set(codeView.subarray(0, CONFORM_NVOX));
        } else if (numCodes === 256) {
          mapSameGridLutU8Fast(codeView, outImg, codeToU8, CONFORM_NVOX);
        } else {
          mapSameGridLutU16Fast(codeView, outImg, codeToU8, CONFORM_NVOX);
        }
      }
    } else if (isLinear) {
      if (prep.nvox <= 4_194_304) {
        const vol = new Float32Array(prep.nvox);
        for (let i = 0; i < prep.nvox; i++) vol[i] = codeToVal[codeView[i]];
        resliceTrilinearFloatToU8OrF32(vol, nx, ny, nz, outToIn, outImg, asFloat32, fillVal, outHist256);
      } else {
        resliceTrilinearCodeLutToU8OrF32(codeView, codeToVal, nx, ny, nz, outToIn, outImg, asFloat32, fillVal, outHist256);
      }
    } else {
      let fillU8 = 0;
      if (fillVal !== 0) {
        if (asFloat32) outImg.fill(fillVal * (1 / 255));
        else {
          fillU8 = Math.min(255, Math.max(0, Math.round(fillVal)));
          if (fillU8 !== 0) outImg.fill(fillU8);
        }
      }
      const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
      const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
      const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
      const nxy = nx * ny;
      const inv255 = 1 / 255;
      let outIdx = 0;
      let written = 0;
      for (let z = 0; z < CONFORM_DIM; z++) {
        const zx = z * m02 + m03, zy = z * m12 + m13, zz = z * m22 + m23;
        for (let y = 0; y < CONFORM_DIM; y++) {
          const bx = y * m01 + zx, by = y * m11 + zy, bz = y * m21 + zz;
          for (let x = 0; x < CONFORM_DIM; x++, outIdx++) {
            const ix = Math.round(x * m00 + bx);
            const iy = Math.round(x * m10 + by);
            const iz = Math.round(x * m20 + bz);
            if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue;
            const v = codeToVal[codeView[ix + iy * nx + iz * nxy]];
            if (asFloat32) {
              outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255;
            } else {
              const q = v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5);
              outImg[outIdx] = q;
              outHist256[q]++;
            }
            written++;
          }
        }
      }
      if (!asFloat32) outHist256[fillU8] += CONFORM_NVOX - written;
    }

    return buildConformReturn(outImg, outAffine, asFloat32, outHist256, inferenceFHigh, null, null);
  }

  // Materialize float32 `vol` if `needDualOutput` came through `lut` mode.
  let vol = prep.vol;
  if (!vol) {
    vol = new Float32Array(prep.nvox);
    const { codeView, codeToVal } = prep;
    for (let i = 0; i < prep.nvox; i++) vol[i] = codeToVal[codeView[i]];
  }

  if (needDualOutput) {
    inferenceImg = new Uint8Array(CONFORM_NVOX);
    inferenceHist256 = new Uint32Array(256);
    const srcMin = displayInfo.srcMin;
    const displayScale = displayInfo.scale;
    const inferScale = inferInfo.scale;

    if (sameGrid) {
      for (let i = 0; i < CONFORM_NVOX; i++) {
        const rawV = vol[i];
        const vd = clampScaledF32(rawV, srcMin, displayScale);
        const qd = vd <= 0 ? 0 : vd >= 255 ? 255 : Math.round(vd);
        outImg[i] = qd;
        outHist256[qd]++;
        const vi = clampScaledF32(rawV, srcMin, inferScale);
        const qi = vi <= 0 ? 0 : vi >= 255 ? 255 : Math.round(vi);
        inferenceImg[i] = qi;
        inferenceHist256[qi]++;
      }
    } else {
      const fillDisplayF = clampScaledF32(stats.rawMin, srcMin, displayScale);
      const fillDisplayU8 = fillDisplayF !== 0 ? Math.min(255, Math.max(0, Math.round(fillDisplayF))) : 0;
      if (fillDisplayU8 !== 0) outImg.fill(fillDisplayU8);

      const fillInferF = clampScaledF32(stats.rawMin, srcMin, inferScale);
      const fillInferU8 = fillInferF !== 0 ? Math.min(255, Math.max(0, Math.round(fillInferF))) : 0;
      if (fillInferU8 !== 0) inferenceImg.fill(fillInferU8);

      const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
      const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
      const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
      const nxy = nx * ny;
      const nxM1 = nx - 1;
      const nyM1 = ny - 1;
      const nzM1 = nz - 1;
      let written = 0;

      if (isLinear) {
        for (let z = 0; z < CONFORM_DIM; z++) {
          const zOut = z * CONFORM_PLANE;
          const zx = z * m02 + m03, zy = z * m12 + m13, zz = z * m22 + m23;
          for (let y = 0; y < CONFORM_DIM; y++) {
            const bx = y * m01 + zx, by = y * m11 + zy, bz = y * m21 + zz;
            const [x0, x1] = clipConformLinearX3D(bx, by, bz, m00, m10, m20, nxM1, nyM1, nzM1);
            if (x0 > x1) continue;
            let outIdx = zOut + y * CONFORM_DIM + x0;
            for (let x = x0; x <= x1; x++, outIdx++) {
              const fxp = x * m00 + bx, fyp = x * m10 + by, fzp = x * m20 + bz;
              const ix = Math.floor(fxp), iy = Math.floor(fyp), iz = Math.floor(fzp);
              const p = ix + iy * nx + iz * nxy;
              const r000 = vol[p], r100 = vol[p + 1];
              const r010 = vol[p + nx], r110 = vol[p + nx + 1];
              const r001 = vol[p + nxy], r101 = vol[p + nxy + 1];
              const r011 = vol[p + nx + nxy], r111 = vol[p + nx + nxy + 1];
              if (
                r000 <= srcMin && r100 <= srcMin && r010 <= srcMin && r110 <= srcMin &&
                r001 <= srcMin && r101 <= srcMin && r011 <= srcMin && r111 <= srcMin
              ) {
                outImg[outIdx] = 0;
                inferenceImg[outIdx] = 0;
                outHist256[0]++;
                inferenceHist256[0]++;
                continue;
              }
              const dx = fxp - ix, dy = fyp - iy, dz = fzp - iz;
              const wx0 = 1 - dx, wy0 = 1 - dy, wz0 = 1 - dz;

              const d00 = clampScaledF32(r000, srcMin, displayScale) * wx0 + clampScaledF32(r100, srcMin, displayScale) * dx;
              const d10 = clampScaledF32(r010, srcMin, displayScale) * wx0 + clampScaledF32(r110, srcMin, displayScale) * dx;
              const d01 = clampScaledF32(r001, srcMin, displayScale) * wx0 + clampScaledF32(r101, srcMin, displayScale) * dx;
              const d11 = clampScaledF32(r011, srcMin, displayScale) * wx0 + clampScaledF32(r111, srcMin, displayScale) * dx;
              const vd = Math.fround((d00 * wy0 + d10 * dy) * wz0 + (d01 * wy0 + d11 * dy) * dz);
              const qd = vd <= 0 ? 0 : vd >= 255 ? 255 : (vd + 0.5) | 0;
              outImg[outIdx] = qd;
              outHist256[qd]++;

              const i00 = clampScaledF32(r000, srcMin, inferScale) * wx0 + clampScaledF32(r100, srcMin, inferScale) * dx;
              const i10 = clampScaledF32(r010, srcMin, inferScale) * wx0 + clampScaledF32(r110, srcMin, inferScale) * dx;
              const i01 = clampScaledF32(r001, srcMin, inferScale) * wx0 + clampScaledF32(r101, srcMin, inferScale) * dx;
              const i11 = clampScaledF32(r011, srcMin, inferScale) * wx0 + clampScaledF32(r111, srcMin, inferScale) * dx;
              const vi = Math.fround((i00 * wy0 + i10 * dy) * wz0 + (i01 * wy0 + i11 * dy) * dz);
              const qi = vi <= 0 ? 0 : vi >= 255 ? 255 : (vi + 0.5) | 0;
              inferenceImg[outIdx] = qi;
              inferenceHist256[qi]++;
            }
            written += x1 - x0 + 1;
          }
        }
      } else {
        let outIdx = 0;
        for (let z = 0; z < CONFORM_DIM; z++) {
          const zx = z * m02 + m03, zy = z * m12 + m13, zz = z * m22 + m23;
          for (let y = 0; y < CONFORM_DIM; y++) {
            const bx = y * m01 + zx, by = y * m11 + zy, bz = y * m21 + zz;
            for (let x = 0; x < CONFORM_DIM; x++, outIdx++) {
              const ix = Math.round(x * m00 + bx);
              const iy = Math.round(x * m10 + by);
              const iz = Math.round(x * m20 + bz);
              if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue;
              const rawV = vol[ix + iy * nx + iz * nxy];
              const vd = clampScaledF32(rawV, srcMin, displayScale);
              const qd = vd <= 0 ? 0 : vd >= 255 ? 255 : (vd + 0.5) | 0;
              outImg[outIdx] = qd;
              outHist256[qd]++;
              const vi = clampScaledF32(rawV, srcMin, inferScale);
              const qi = vi <= 0 ? 0 : vi >= 255 ? 255 : (vi + 0.5) | 0;
              inferenceImg[outIdx] = qi;
              inferenceHist256[qi]++;
              written++;
            }
          }
        }
      }
      outHist256[fillDisplayU8] += CONFORM_NVOX - written;
      inferenceHist256[fillInferU8] += CONFORM_NVOX - written;
    }
  } else {
    const fillVal = applyScaleInPlace(vol, displayInfo);

    if (sameGrid) {
      if (asFloat32) {
        for (let i = 0; i < CONFORM_NVOX; i++) {
          outImg[i] = vol[i] * (1 / 255);
        }
      } else {
        for (let i = 0; i < CONFORM_NVOX; i++) {
          const v = vol[i];
          const q = v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v);
          outImg[i] = q;
          outHist256[q]++;
        }
      }
    } else if (isLinear) {
      resliceTrilinearFloatToU8OrF32(vol, nx, ny, nz, outToIn, outImg, asFloat32, fillVal, outHist256);
    } else {
      let fillU8 = 0;
      if (fillVal !== 0) {
        if (asFloat32) outImg.fill(fillVal * (1 / 255));
        else {
          fillU8 = Math.min(255, Math.max(0, Math.round(fillVal)));
          if (fillU8 !== 0) outImg.fill(fillU8);
        }
      }
      const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
      const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
      const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
      const nxy = nx * ny;
      const inv255 = 1 / 255;
      let outIdx = 0;
      let written = 0;
      for (let z = 0; z < CONFORM_DIM; z++) {
        const zx = z * m02 + m03, zy = z * m12 + m13, zz = z * m22 + m23;
        for (let y = 0; y < CONFORM_DIM; y++) {
          const bx = y * m01 + zx, by = y * m11 + zy, bz = y * m21 + zz;
          for (let x = 0; x < CONFORM_DIM; x++, outIdx++) {
            const ix = Math.round(x * m00 + bx);
            const iy = Math.round(x * m10 + by);
            const iz = Math.round(x * m20 + bz);
            if (ix < 0 || iy < 0 || iz < 0 || ix >= nx || iy >= ny || iz >= nz) continue;
            const v = vol[ix + iy * nx + iz * nxy];
            if (asFloat32) {
              outImg[outIdx] = v <= 0 ? 0 : v >= 255 ? 1 : v * inv255;
            } else {
              const q = v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5);
              outImg[outIdx] = q;
              outHist256[q]++;
            }
            written++;
          }
        }
      }
      if (!asFloat32) outHist256[fillU8] += CONFORM_NVOX - written;
    }
  }

  return buildConformReturn(outImg, outAffine, asFloat32, outHist256, inferenceFHigh, inferenceImg, inferenceHist256);
}

function buildConformReturn(outImg, outAffine, asFloat32, outHist256, inferenceFHigh, inferenceImg, inferenceHist256) {
  const out = {
    img: outImg,
    hist: outHist256,
    dims: [3, CONFORM_DIM, CONFORM_DIM, CONFORM_DIM, 1, 1, 1, 1],
    pixDims: [1, 1, 1, 1, 1, 0, 0, 0],
    affine: outAffine,
    datatypeCode: asFloat32 ? 16 : 2,
    bitsPerVoxel: asFloat32 ? 32 : 8,
    sclSlope: 1,
    sclInter: 0,
    calMin: 0,
    calMax: 0,
  };
  if (inferenceFHigh != null) {
    out.inferenceImg = inferenceImg;
    out.inferenceHist = inferenceHist256;
  }
  return out;
}

/**
 * Conform a 3D NIfTI volume to 256³ isotropic 1 mm LIA (or RAS) uint8 (or float32).
 */
export function conformVolumeData(params) {
  const prep = prepareConformInput(params);
  return finishConformOnCpu(prep);
}

// ============================================================================
// WebGPU Compute 256³ Trilinear Conform + Fused 256-Bin Output Histogram
// ============================================================================

function toQ20_44(v) {
  const s = v * 4096; // exact in IEEE-754 f64 (exponent + 12)
  let hi = Math.floor(s);
  let lo = Math.round((s - hi) * 4294967296);
  if (lo >= 4294967296) {
    lo = 0;
    hi += 1;
  }
  return [lo >>> 0, hi >>> 0];
}

// Same row expressions and clip as resliceTrilinearFloatToU8OrF32, so GPU in-bounds sets match the CPU.
function buildConformRowRanges({ nx, ny, nz, outToIn }) {
  const m00 = outToIn[0], m01 = outToIn[1], m02 = outToIn[2], m03 = outToIn[3];
  const m10 = outToIn[4], m11 = outToIn[5], m12 = outToIn[6], m13 = outToIn[7];
  const m20 = outToIn[8], m21 = outToIn[9], m22 = outToIn[10], m23 = outToIn[11];
  const ranges = new Uint32Array(CONFORM_PLANE);
  for (let z = 0; z < CONFORM_DIM; z++) {
    const zx = z * m02 + m03;
    const zy = z * m12 + m13;
    const zz = z * m22 + m23;
    for (let y = 0; y < CONFORM_DIM; y++) {
      const [x0, x1] = clipConformLinearX3D(
        y * m01 + zx, y * m11 + zy, y * m21 + zz, m00, m10, m20, nx - 1, ny - 1, nz - 1);
      ranges[z * CONFORM_DIM + y] = x0 > x1 ? 1 : x0 | (x1 << 16);
    }
  }
  return ranges;
}

function isQ20_44Safe(outToIn) {
  for (let r = 0; r < 3; r++) {
    const m0 = Math.abs(outToIn[r * 4]);
    const m1 = Math.abs(outToIn[r * 4 + 1]);
    const m2 = Math.abs(outToIn[r * 4 + 2]);
    const m3 = Math.abs(outToIn[r * 4 + 3]);
    if (!(m0 < 1000 && m1 < 1000 && m2 < 1000)) return false;
    if (!(255 * (m0 + m1 + m2) + m3 < 260000)) return false;
  }
  return true;
}

const CONFORM_WGSL = /* wgsl */ `
struct ConformParams {
  nx: u32,
  ny: u32,
  nz: u32,
  nxy: u32,
  dtypeMode: u32,
  flags: u32,
  fillU8: u32,
  pad0: u32,
  m0Lo: vec4<u32>,
  m0Hi: vec4<u32>,
  m1Lo: vec4<u32>,
  m1Hi: vec4<u32>,
  m2Lo: vec4<u32>,
  m2Hi: vec4<u32>,
  scaleParams: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> srcWords: array<u32>;
@group(0) @binding(1) var<storage, read_write> outWords: array<u32>;
@group(0) @binding(2) var<storage, read_write> globalHist: array<atomic<u32>, 256>;
@group(0) @binding(3) var<uniform> params: ConformParams;
// Per-row in-bounds [x0, x1] (x0 | x1 << 16) from the CPU's double-precision clip, so fixed-point
// rounding of the affine (e.g. 1/3 at 3 mm) cannot move voxels across the source boundary.
@group(0) @binding(4) var<storage, read> rowRange: array<u32>;

var<workgroup> wgHist: array<atomic<u32>, 256>;

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  let carry = select(0u, 1u, lo < a.x);
  return vec2<u32>(lo, a.y + b.y + carry);
}

fn mul64U8(a: vec2<u32>, k: u32) -> vec2<u32> {
  let p0 = (a.x & 0xffffu) * k;
  let p1 = (a.x >> 16u) * k + (p0 >> 16u);
  let lo = (p0 & 0xffffu) | ((p1 & 0xffffu) << 16u);
  let hi = u32(i32(a.y) * i32(k)) + (p1 >> 16u);
  return vec2<u32>(lo, hi);
}

fn loadScaledVoxel(p: u32) -> f32 {
  var raw: f32 = 0.0;
  let mode = params.dtypeMode;
  if (mode == 0u) {
    let w = srcWords[p >> 2u];
    let b = (w >> ((p & 3u) * 8u)) & 0xffu;
    raw = f32(b);
  } else if (mode == 1u) {
    let w = srcWords[p >> 2u];
    let b = (w >> ((p & 3u) * 8u)) & 0xffu;
    raw = f32(select(i32(b), i32(b) - 256, b >= 128u));
  } else if (mode == 2u) {
    let w = srcWords[p >> 1u];
    let h = (w >> ((p & 1u) * 16u)) & 0xffffu;
    raw = f32(h);
  } else if (mode == 3u) {
    let w = srcWords[p >> 1u];
    let h = (w >> ((p & 1u) * 16u)) & 0xffffu;
    raw = f32(select(i32(h), i32(h) - 65536, h >= 32768u));
  } else {
    raw = bitcast<f32>(srcWords[p]);
  }

  var v: f32 = raw;
  if ((params.flags & 1u) != 0u) {
    v = raw * params.scaleParams.x + params.scaleParams.y;
  }
  if ((params.flags & 2u) != 0u) {
    let val = max(v, -1000.0) + 1000.0;
    let shifted = val - 900.0;
    let boost = clamp(shifted, 0.0, 200.0);
    v = val + boost * 9.0;
  }
  if ((params.flags & 4u) != 0u) {
    return clamp(v, 0.0, 255.0);
  }
  let scaled = params.scaleParams.w * (v - params.scaleParams.z);
  return clamp(scaled, 0.0, 255.0);
}

// In-bounds coordinate within fixed-point error of a boundary: clamp to the edge cell.
fn cellAndFrac(f: vec2<u32>, nM1: i32) -> vec2<f32> {
  let iS = i32(f.y) >> 12u;
  if (iS < 0) { return vec2<f32>(0.0, 0.0); }
  if (iS >= nM1) { return vec2<f32>(f32(nM1 - 1), 1.0); }
  return vec2<f32>(f32(iS), f32(((f.y & 0xfffu) << 20u) | (f.x >> 12u)) * (1.0 / 4294967296.0));
}

fn sampleConformU8(
  fxp: vec2<u32>,
  fyp: vec2<u32>,
  fzp: vec2<u32>,
  nxM1: i32,
  nyM1: i32,
  nzM1: i32,
  inside: bool
) -> u32 {
  if (!inside) {
    return params.fillU8;
  }
  let cx = cellAndFrac(fxp, nxM1);
  let cy = cellAndFrac(fyp, nyM1);
  let cz = cellAndFrac(fzp, nzM1);
  let ix = u32(cx.x);
  let iy = u32(cy.x);
  let iz = u32(cz.x);
  let dx = cx.y;
  let dy = cy.y;
  let dz = cz.y;
  let wx0 = 1.0 - dx;
  let wy0 = 1.0 - dy;
  let wz0 = 1.0 - dz;
  let nx = params.nx;
  let nxy = params.nxy;
  let p = ix + iy * nx + iz * nxy;
  let v00 = loadScaledVoxel(p) * wx0 + loadScaledVoxel(p + 1u) * dx;
  let v10 = loadScaledVoxel(p + nx) * wx0 + loadScaledVoxel(p + nx + 1u) * dx;
  let v01 = loadScaledVoxel(p + nxy) * wx0 + loadScaledVoxel(p + nxy + 1u) * dx;
  let v11 = loadScaledVoxel(p + nx + nxy) * wx0 + loadScaledVoxel(p + nx + nxy + 1u) * dx;
  let v = (v00 * wy0 + v10 * dy) * wz0 + (v01 * wy0 + v11 * dy) * dz;
  if (v <= 0.0) { return 0u; }
  if (v >= 255.0) { return 255u; }
  let fv = floor(v);
  return u32(fv) + select(0u, 1u, (v - fv) >= 0.5);
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(local_invocation_id) lid3: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let lid = lid3.x;
  let hBase = lid * 4u;
  atomicStore(&wgHist[hBase], 0u);
  atomicStore(&wgHist[hBase + 1u], 0u);
  atomicStore(&wgHist[hBase + 2u], 0u);
  atomicStore(&wgHist[hBase + 3u], 0u);
  workgroupBarrier();

  let y = wid.y;
  let z = wid.z;
  let zx = add64(mul64U8(vec2<u32>(params.m0Lo.z, params.m0Hi.z), z), vec2<u32>(params.m0Lo.w, params.m0Hi.w));
  let zy = add64(mul64U8(vec2<u32>(params.m1Lo.z, params.m1Hi.z), z), vec2<u32>(params.m1Lo.w, params.m1Hi.w));
  let zz = add64(mul64U8(vec2<u32>(params.m2Lo.z, params.m2Hi.z), z), vec2<u32>(params.m2Lo.w, params.m2Hi.w));
  let bx = add64(mul64U8(vec2<u32>(params.m0Lo.y, params.m0Hi.y), y), zx);
  let by = add64(mul64U8(vec2<u32>(params.m1Lo.y, params.m1Hi.y), y), zy);
  let bz = add64(mul64U8(vec2<u32>(params.m2Lo.y, params.m2Hi.y), y), zz);
  let mx = vec2<u32>(params.m0Lo.x, params.m0Hi.x);
  let my = vec2<u32>(params.m1Lo.x, params.m1Hi.x);
  let mz = vec2<u32>(params.m2Lo.x, params.m2Hi.x);
  let nxM1 = i32(params.nx - 1u);
  let nyM1 = i32(params.ny - 1u);
  let nzM1 = i32(params.nz - 1u);

  let rr = rowRange[z * 256u + y];
  let rx0 = rr & 0xffffu;
  let rx1 = rr >> 16u;
  let x0 = lid * 4u;
  var fxp = add64(mul64U8(mx, x0), bx);
  var fyp = add64(mul64U8(my, x0), by);
  var fzp = add64(mul64U8(mz, x0), bz);
  let b0 = sampleConformU8(fxp, fyp, fzp, nxM1, nyM1, nzM1, x0 + 0u >= rx0 && x0 + 0u <= rx1);
  fxp = add64(fxp, mx); fyp = add64(fyp, my); fzp = add64(fzp, mz);
  let b1 = sampleConformU8(fxp, fyp, fzp, nxM1, nyM1, nzM1, x0 + 1u >= rx0 && x0 + 1u <= rx1);
  fxp = add64(fxp, mx); fyp = add64(fyp, my); fzp = add64(fzp, mz);
  let b2 = sampleConformU8(fxp, fyp, fzp, nxM1, nyM1, nzM1, x0 + 2u >= rx0 && x0 + 2u <= rx1);
  fxp = add64(fxp, mx); fyp = add64(fyp, my); fzp = add64(fzp, mz);
  let b3 = sampleConformU8(fxp, fyp, fzp, nxM1, nyM1, nzM1, x0 + 3u >= rx0 && x0 + 3u <= rx1);

  outWords[(z * 65536u + y * 256u) / 4u + lid] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);

  if (b0 == b1 && b1 == b2 && b2 == b3) {
    atomicAdd(&wgHist[b0], 4u);
  } else {
    atomicAdd(&wgHist[b0], 1u);
    atomicAdd(&wgHist[b1], 1u);
    atomicAdd(&wgHist[b2], 1u);
    atomicAdd(&wgHist[b3], 1u);
  }
  workgroupBarrier();

  let c0 = atomicLoad(&wgHist[hBase]);
  if (c0 > 0u) { atomicAdd(&globalHist[hBase], c0); }
  let c1 = atomicLoad(&wgHist[hBase + 1u]);
  if (c1 > 0u) { atomicAdd(&globalHist[hBase + 1u], c1); }
  let c2 = atomicLoad(&wgHist[hBase + 2u]);
  if (c2 > 0u) { atomicAdd(&globalHist[hBase + 2u], c2); }
  let c3 = atomicLoad(&wgHist[hBase + 3u]);
  if (c3 > 0u) { atomicAdd(&globalHist[hBase + 3u], c3); }
}
`;

const conformPipelineCache = new WeakMap();

function getConformGpuPipeline(device) {
  let cached = conformPipelineCache.get(device);
  if (!cached) {
    cached = (async () => {
      const module = device.createShaderModule({ label: 'bc-conform-256', code: CONFORM_WGSL });
      const bgl = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        ],
      });
      const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
      const pipe = typeof device.createComputePipelineAsync === 'function'
        ? await device.createComputePipelineAsync({
            layout,
            compute: { module, entryPoint: 'main' },
          })
        : device.createComputePipeline({
            layout,
            compute: { module, entryPoint: 'main' },
          });
      return { pipe, bgl };
    })().catch((err) => {
      // A newer compile may have replaced this one after a timeout eviction.
      if (conformPipelineCache.get(device) === cached) conformPipelineCache.delete(device);
      throw err;
    });
    conformPipelineCache.set(device, cached);
  }
  return cached;
}

// One rejection per device, so repeated conforms do not pile handlers onto device.lost.
const deviceLostRejection = new WeakMap();
function lostRejection(device) {
  let p = deviceLostRejection.get(device);
  if (!p) {
    p = device.lost.then(() => { throw new Error('GPU device lost'); });
    p.catch(() => {});
    deviceLostRejection.set(device, p);
  }
  return p;
}

// Bounds a GPU await so a stalled driver or lost device falls back to CPU and frees temp buffers.
function boundGpuWait(promise, device, timeoutMs) {
  promise.catch(() => {});
  let timer;
  const racers = [
    promise,
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('conform GPU timeout')), timeoutMs);
    }),
  ];
  if (device.lost && typeof device.lost.then === 'function') {
    racers.push(lostRejection(device));
  }
  return Promise.race(racers).finally(() => clearTimeout(timer));
}

async function popScopeFast(device, timeoutMs = 1000) {
  if (!device || device.__isLost || typeof device.popErrorScope !== 'function') return null;
  let timer;
  const p = Promise.resolve().then(() => device.popErrorScope());
  p.catch(() => {});
  try {
    return await Promise.race([
      p,
      new Promise((resolve) => { timer = setTimeout(() => resolve(null), timeoutMs); }),
    ]);
  } catch {
    return null;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

/**
 * Conform a 3D NIfTI volume to 256³ 1 mm uint8 using a WebGPU compute shader
 * for spatial trilinear interpolation + fused 256-bin output histogram, with
 * deterministic temporary buffer destruction and seamless fallback to the
 * optimized JS `conformVolumeData` path for `sameGrid`, `--comply`, tiny inputs,
 * or any GPU limitation/error.
 *
 * @param {GPUDevice|(() => Promise<GPUDevice|null>)|null|undefined} deviceOrProvider
 * @param {object} params
 */
export async function conformVolumeWebGpu(deviceOrProvider, params) {
  const prep = prepareConformInput(params);
  const gpuTimeoutMs = params.gpuTimeoutMs ?? 10_000;

  const eligibleForGpu =
    Boolean(deviceOrProvider) &&
    typeof GPUBufferUsage !== 'undefined' &&
    typeof GPUMapMode !== 'undefined' &&
    typeof GPUShaderStage !== 'undefined' &&
    !prep.sameGrid &&
    !prep.comply &&
    !prep.asFloat32 &&
    !prep.needDualOutput &&
    prep.inferenceFHigh == null &&
    prep.isLinear &&
    !prep.hadF32Overflow &&
    isQ20_44Safe(prep.outToIn) &&
    prep.nvox >= 4096 &&
    prep.nx >= 2 &&
    prep.ny >= 2 &&
    prep.nz >= 2;

  if (!eligibleForGpu) {
    return finishConformOnCpu(prep);
  }

  let device = null;
  try {
    device = typeof deviceOrProvider === 'function' ? await deviceOrProvider() : deviceOrProvider;
  } catch {
    device = null;
  }

  const canRunGpu =
    Boolean(device) &&
    !device.__isLost &&
    typeof device.createBuffer === 'function' &&
    typeof device.createShaderModule === 'function' &&
    typeof device.createCommandEncoder === 'function';

  if (!canRunGpu) {
    return finishConformOnCpu(prep);
  }

  const srcTyped = prep.mode === 'lut' ? prep.raw : prep.vol;
  const srcByteLen = prep.nvox * srcTyped.BYTES_PER_ELEMENT;
  // Arithmetic, not bitwise: `& ~3` wraps negative at 2 GiB and would bypass the limit check.
  const srcAlignedBytes = Math.max(16, Math.ceil(srcByteLen / 4) * 4);
  const outBytes = CONFORM_NVOX;
  const histBytes = 1024;
  const readbackBytes = outBytes + histBytes;

  const maxStorage = device.limits?.maxStorageBufferBindingSize ?? 134_217_728;
  const maxBuffer = device.limits?.maxBufferSize ?? 268_435_456;
  if (
    srcAlignedBytes > maxStorage ||
    srcAlignedBytes > maxBuffer ||
    outBytes > maxStorage ||
    readbackBytes > maxBuffer
  ) {
    return finishConformOnCpu(prep);
  }

  // Resolve out-of-bounds fill byte (matches conform.c minimum of scaled input, typically 0).
  const { stats, displayInfo, outToIn, outAffine } = prep;
  let fillScaled;
  if (displayInfo.degenerate) {
    const v = stats.rawMin;
    fillScaled = v <= 0 ? 0 : v >= 255 ? 255 : v;
  } else {
    fillScaled = clampScaledF32(stats.rawMin, displayInfo.srcMin, displayInfo.scale);
  }
  const fillU8 = fillScaled !== 0 ? Math.min(255, Math.max(0, Math.round(fillScaled))) : 0;

  const hasScopes =
    typeof device.pushErrorScope === 'function' && typeof device.popErrorScope === 'function';
  let scopesPushed = 0;
  const tempBuffers = [];
  const allocTemp = (size, usage) => {
    const b = device.createBuffer({ size, usage });
    tempBuffers.push(b);
    return b;
  };

  try {
    if (hasScopes) {
      device.pushErrorScope('out-of-memory');
      scopesPushed++;
      device.pushErrorScope('validation');
      scopesPushed++;
    }

    const pipeP = getConformGpuPipeline(device);
    let compiled;
    try {
      compiled = await boundGpuWait(pipeP, device, gpuTimeoutMs);
    } catch (err) {
      // Evict a stalled compile so the next call can retry.
      if (conformPipelineCache.get(device) === pipeP) conformPipelineCache.delete(device);
      throw err;
    }
    const { pipe, bgl } = compiled;

    const srcBuf = allocTemp(srcAlignedBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const outBuf = allocTemp(outBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const histBuf = allocTemp(histBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    const uboBuf = allocTemp(144, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const readBuf = allocTemp(readbackBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const rowBuf = allocTemp(CONFORM_PLANE * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(rowBuf, 0, buildConformRowRanges(prep));

    // Upload source voxels (4-byte aligned writeBuffer without copying the whole volume on odd sizes).
    const rawBytes = new Uint8Array(srcTyped.buffer, srcTyped.byteOffset, srcByteLen);
    const alignedFloor = srcByteLen - (srcByteLen % 4);
    if (alignedFloor > 0) {
      device.queue.writeBuffer(srcBuf, 0, rawBytes, 0, alignedFloor);
    }
    if (alignedFloor < srcByteLen) {
      const tail = new Uint8Array(4);
      for (let t = alignedFloor; t < srcByteLen; t++) tail[t - alignedFloor] = rawBytes[t];
      device.queue.writeBuffer(srcBuf, alignedFloor, tail, 0, 4);
    }

    // Pack uniform parameters (36 x 4 bytes = 144 bytes) with exact Q20.44 64-bit integer
    // fixed-point affine coordinates (immune to GPU -ffast-math, matching 64-bit floor() across 256^3).
    const uboAb = new ArrayBuffer(144);
    const u32 = new Uint32Array(uboAb);
    const f32 = new Float32Array(uboAb);
    const flags =
      (prep.hasScaling ? 1 : 0) |
      (prep.ct ? 2 : 0) |
      (displayInfo.degenerate ? 4 : 0);
    u32[0] = prep.nx >>> 0;
    u32[1] = prep.ny >>> 0;
    u32[2] = prep.nz >>> 0;
    u32[3] = (prep.nx * prep.ny) >>> 0;
    u32[4] = prep.dtypeMode >>> 0;
    u32[5] = flags >>> 0;
    u32[6] = fillU8 >>> 0;
    u32[7] = 0;
    for (let r = 0; r < 3; r++) {
      const loBase = 8 + r * 8;
      const hiBase = loBase + 4;
      for (let c = 0; c < 4; c++) {
        const [lo, hi] = toQ20_44(outToIn[r * 4 + c]);
        u32[loBase + c] = lo;
        u32[hiBase + c] = hi;
      }
    }
    f32[32] = prep.slope;
    f32[33] = prep.inter;
    f32[34] = displayInfo.srcMin;
    f32[35] = displayInfo.scale;
    device.queue.writeBuffer(uboBuf, 0, uboAb);

    const bg = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: srcBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: histBuf } },
        { binding: 3, resource: { buffer: uboBuf } },
        { binding: 4, resource: { buffer: rowBuf } },
      ],
    });

    const enc = device.createCommandEncoder();
    enc.clearBuffer(histBuf);
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, CONFORM_DIM, CONFORM_DIM);
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    enc.copyBufferToBuffer(histBuf, 0, readBuf, outBytes, histBytes);
    device.queue.submit([enc.finish()]);

    await boundGpuWait(readBuf.mapAsync(GPUMapMode.READ), device, gpuTimeoutMs);
    const mapped = readBuf.getMappedRange();
    const outHist256 = new Uint32Array(256);
    outHist256.set(new Uint32Array(mapped, outBytes, 256));

    let histSum = 0;
    for (let b = 0; b < 256; b++) histSum += outHist256[b];
    if (histSum !== CONFORM_NVOX) {
      readBuf.unmap();
      return finishConformOnCpu(prep);
    }

    const outImg = new Uint8Array(CONFORM_NVOX);
    outImg.set(new Uint8Array(mapped, 0, outBytes));
    readBuf.unmap();

    while (scopesPushed > 0) {
      scopesPushed--;
      const gpuErr = await popScopeFast(device);
      if (gpuErr) return finishConformOnCpu(prep);
    }

    return buildConformReturn(outImg, outAffine, false, outHist256, null, null, null);
  } catch {
    return finishConformOnCpu(prep);
  } finally {
    while (scopesPushed > 0) {
      scopesPushed--;
      popScopeFast(device).catch(() => {});
    }
    for (const b of tempBuffers) {
      try { b.destroy(); } catch { /* ignore */ }
    }
    tempBuffers.length = 0;
  }
}
