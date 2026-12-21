// Lightweight, browser-side approximation of CAT's AMAP/PVE idea.
//
// This is deliberately separate from the ordinary grouped-softmax output. It
// jointly considers GM, WM and CSF model priors plus the subject's normalized
// T1 intensity, estimates a coarse local bias field, and evaluates CAT-like
// pure/mixed tissue classes. A sixth, zero-GM CSF-WM nuisance class prevents a
// direct ventricular boundary from being explained as a false gray rim. It is
// not CAT12 and does not use a hard segmentation boundary.

const EPSILON = 1e-8;
// Exclude 50/50 mixed priors (myelinated subcorticals {7,10,17} and PVE
// borders) from global tissue mean/sigma estimation so they cannot skew
// cortical GM / WM statistics.
const STAT_PURITY = 0.55;
// main.js conforms every input to 256^3 before dispatching to a backend.
const CONFORMED_SHAPE = [256, 256, 256];

function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

export function isCatLite(modelEntry) {
  return modelEntry.outputType === 'probability' && modelEntry.probabilityPostprocess === 'cat-lite';
}

function retainPrincipalSupport(volumes, shape, minSupport) {
  const [gm, wm, csf] = volumes;
  const length = gm.length;
  const supportMask = new Uint8Array(length);
  let supported = 0;
  for (let i = 0; i < length; i++) {
    if (Math.max(0, gm[i]) + Math.max(0, wm[i]) + Math.max(0, csf[i]) >= minSupport) {
      supportMask[i] = 1;
      supported++;
    }
  }

  const [nx, ny, nz] = shape;
  if (nx < 2 || ny < 2 || nz < 1) return { componentCount: 0, removedVoxels: 0, supportMask };
  const { queue, tail, bestStart, bestEnd, componentCount } = floodComponents(supportMask, supported, nx, ny);
  let removedVoxels = 0;
  if (componentCount > 1) {
    // Queue spans partition the support; no second full-volume mask is needed.
    for (let q = 0; q < tail; q++) {
      if (q >= bestStart && q < bestEnd) continue;
      const i = queue[q];
      gm[i] = 0;
      wm[i] = 0;
      csf[i] = 0;
      supportMask[i] = 0;
      removedVoxels++;
    }
  }
  return { componentCount, removedVoxels, supportMask };
}

// Binary 6-connected flood fill needs one byte per voxel and one queue
// entry per supported voxel, rather than several full Uint32 label maps.
// Components are discovered in voxel order, matching BWLabeler numbering;
// the last component wins size ties, just like its largest-cluster filter.
export function floodComponents(supportMask, supported, nx, ny) {
  const length = supportMask.length;
  const is256 = nx === 256 && ny === 256;
  const queue = new Uint32Array(supported);
  const plane = nx * ny;
  let tail = 0, bestStart = 0, bestEnd = 0, componentCount = 0;
  for (let seed = 0; seed < length; seed++) {
    if (supportMask[seed] !== 1) continue;
    componentCount++;
    const start = tail;
    queue[tail++] = seed;
    supportMask[seed] = 2;
    for (let head = start; head < tail; head++) {
      const i = queue[head];
      const x = is256 ? (i & 255) : (i % nx);
      const y = is256 ? ((i >>> 8) & 255) : (Math.floor(i / nx) % ny);
      if (x > 0 && supportMask[i - 1] === 1) { supportMask[i - 1] = 2; queue[tail++] = i - 1; }
      if (x + 1 < nx && supportMask[i + 1] === 1) { supportMask[i + 1] = 2; queue[tail++] = i + 1; }
      if (y > 0 && supportMask[i - nx] === 1) { supportMask[i - nx] = 2; queue[tail++] = i - nx; }
      if (y + 1 < ny && supportMask[i + nx] === 1) { supportMask[i + nx] = 2; queue[tail++] = i + nx; }
      if (i >= plane && supportMask[i - plane] === 1) { supportMask[i - plane] = 2; queue[tail++] = i - plane; }
      if (i + plane < length && supportMask[i + plane] === 1) { supportMask[i + plane] = 2; queue[tail++] = i + plane; }
    }
    if (tail - start >= bestEnd - bestStart) { bestStart = start; bestEnd = tail; }
  }
  return { queue, tail, bestStart, bestEnd, componentCount };
}

// Keep only fitted voxels, in their original accumulation order. Float64
// caches preserve the JS Number results exactly (Float32 would change the fit).
// Weights are invariant across both fits and the final variance pass.
function makeFitData([gm, wm, csf], intensity, { minSupport, priorPower }, supportMask = null) {
  const useMask = Boolean(supportMask && minSupport > 0 && minSupport <= 1);
  let count = 0;
  for (let i = 0; i < intensity.length; i++) {
    if (useMask && supportMask[i] !== 2) continue;
    const raw = Math.max(0, gm[i]) + Math.max(0, wm[i]) + Math.max(0, csf[i]);
    if (Math.min(raw, 1) >= minSupport && Number.isFinite(intensity[i])) count++;
  }
  const indices = new Uint32Array(count);
  const values = new Float64Array(count);
  // Bound the total fit cache to 192 MiB at 256³, even for unusually dense
  // support. Dense inputs recompute weights; indices + values alone fit the cap.
  const cachedCount = count * 36 <= 192 * 2 ** 20 ? count : 0;
  const weightCsf = new Float64Array(cachedCount), weightGm = new Float64Array(cachedCount), weightWm = new Float64Array(cachedCount);
  for (let i = 0, k = 0; i < intensity.length; i++) {
    if (useMask && supportMask[i] !== 2) continue;
    const g = Math.max(0, gm[i]), w = Math.max(0, wm[i]), c = Math.max(0, csf[i]);
    const raw = g + w + c;
    const support = Math.min(raw, 1);
    if (!(support >= minSupport) || !Number.isFinite(intensity[i])) continue;
    indices[k] = i;
    values[k] = intensity[i] - 0;
    if (cachedCount) {
      const pc = c / raw, pg = g / raw, pw = w / raw;
      weightCsf[k] = pc > STAT_PURITY ? support * Math.pow(pc, priorPower) : 0;
      weightGm[k] = pg > STAT_PURITY ? support * Math.pow(pg, priorPower) : 0;
      weightWm[k] = pw > STAT_PURITY ? support * Math.pow(pw, priorPower) : 0;
    }
    k++;
  }
  return { indices, values, weightCsf, weightGm, weightWm, volumes: [gm, wm, csf] };
}

function loadFitWeights([gm, wm, csf], i, priorPower, weights) {
  const g = Math.max(0, gm[i]), w = Math.max(0, wm[i]), c = Math.max(0, csf[i]);
  const raw = g + w + c;
  const support = Math.min(raw, 1);
  const pc = c / raw, pg = g / raw, pw = w / raw;
  weights[0] = pc > STAT_PURITY ? support * Math.pow(pc, priorPower) : 0;
  weights[1] = pg > STAT_PURITY ? support * Math.pow(pg, priorPower) : 0;
  weights[2] = pw > STAT_PURITY ? support * Math.pow(pw, priorPower) : 0;
}

function estimateStats({ indices, values, weightCsf, weightGm, weightWm, volumes }, { minSeparation, sigmaFloor, priorPower }, meansOnly = false) {
  const uncached = weightCsf.length === 0 ? new Float64Array(3) : null;
  const sums = new Float64Array(3);
  const weights = new Float64Array(3);
  for (let k = 0; k < values.length; k++) {
    const value = values[k];
    if (uncached) loadFitWeights(volumes, indices[k], priorPower, uncached);
    const wc = uncached ? uncached[0] : weightCsf[k];
    const wg = uncached ? uncached[1] : weightGm[k];
    const ww = uncached ? uncached[2] : weightWm[k];
    sums[0] += wc * value; weights[0] += wc;
    sums[1] += wg * value; weights[1] += wg;
    sums[2] += ww * value; weights[2] += ww;
  }

  if (weights.some((weight) => weight < 100)) {
    return { applied: false, reason: 'too few high-confidence tissue voxels' };
  }

  const means = Array.from(sums, (sum, tissue) => sum / weights[tissue]);
  if (!(means[0] + minSeparation < means[1] && means[1] + minSeparation < means[2])) {
    return {
      applied: false,
      reason: `implausible T1 tissue ordering (${means.map((v) => v.toFixed(3)).join(', ')})`,
    };
  }

  // The initial fit only supplies means to the bias estimator.
  if (meansOnly) return { applied: true, means };

  const squareSums = new Float64Array(3);
  for (let k = 0; k < values.length; k++) {
    const value = values[k];
    if (uncached) loadFitWeights(volumes, indices[k], priorPower, uncached);
    const wc = uncached ? uncached[0] : weightCsf[k];
    const wg = uncached ? uncached[1] : weightGm[k];
    const ww = uncached ? uncached[2] : weightWm[k];
    const dCsf = value - means[0], dGm = value - means[1], dWm = value - means[2];
    squareSums[0] += wc * dCsf * dCsf;
    squareSums[1] += wg * dGm * dGm;
    squareSums[2] += ww * dWm * dWm;
  }

  const sigmas = Array.from(squareSums, (sum, tissue) =>
    Math.sqrt(Math.max(sigmaFloor * sigmaFloor, sum / weights[tissue]))
  );
  return { applied: true, means, sigmas };
}

export function smoothBiasGrid(sums, weights, gx, gy, gz, smoothingPasses) {
  const count = sums.length;
  let values = new Float32Array(count);
  let valid = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (weights[i] > 1) {
      values[i] = sums[i] / weights[i];
      valid[i] = 1;
    }
  }

  for (let pass = 0; pass < smoothingPasses; pass++) {
    const next = new Float32Array(count);
    const nextValid = new Uint8Array(count);
    for (let z = 0; z < gz; z++) {
      for (let y = 0; y < gy; y++) {
        for (let x = 0; x < gx; x++) {
          let sum = 0;
          let n = 0;
          for (let dz = -1; dz <= 1; dz++) {
            const zz = z + dz;
            if (zz < 0 || zz >= gz) continue;
            for (let dy = -1; dy <= 1; dy++) {
              const yy = y + dy;
              if (yy < 0 || yy >= gy) continue;
              for (let dx = -1; dx <= 1; dx++) {
                const xx = x + dx;
                if (xx < 0 || xx >= gx) continue;
                const neighbour = (zz * gy + yy) * gx + xx;
                if (!valid[neighbour]) continue;
                sum += values[neighbour];
                n++;
              }
            }
          }
          const cell = (z * gy + y) * gx + x;
          if (n > 0) {
            next[cell] = sum / n;
            nextValid[cell] = 1;
          }
        }
      }
    }
    values = next;
    valid = nextValid;
  }
  return values;
}

function makeCoarseBiasField(volumes, intensity, shape, means, { minSupport, block, smoothingPasses }, supportMask = null) {
  const [gm, wm, csf] = volumes;
  const [nx, ny, nz] = shape;
  const useMask = Boolean(supportMask && minSupport > 0 && minSupport <= 1);
  const gx = Math.ceil(nx / block);
  const gy = Math.ceil(ny / block);
  const gz = Math.ceil(nz / block);
  const count = gx * gy * gz;
  const sums = new Float64Array(count);
  const weights = new Float64Array(count);
  const [muCsf, muGm, muWm] = means;

  const plane = nx * ny;
  for (let z = 0; z < nz; z++) {
    const bz = Math.floor(z / block);
    for (let y = 0; y < ny; y++) {
      const by = Math.floor(y / block);
      let voxel = z * plane + y * nx;
      const base = (bz * gy + by) * gx;
      for (let x = 0; x < nx; x++, voxel++) {
        if (useMask && supportMask[voxel] !== 2) continue;
        const g = Math.max(0, gm[voxel]), w = Math.max(0, wm[voxel]), c = Math.max(0, csf[voxel]);
        const raw = g + w + c;
        const support = Math.min(raw, 1);
        if (!(support >= minSupport) || !Number.isFinite(intensity[voxel])) continue;
        const pg = g / raw, pw = w / raw, pc = c / raw;
        const expected = pc * muCsf + pg * muGm + pw * muWm;
        const confidence = support * (pc * pc + pg * pg + pw * pw);
        const cell = base + Math.floor(x / block);
        sums[cell] += confidence * (intensity[voxel] - expected);
        weights[cell] += confidence;
      }
    }
  }

  const values = smoothBiasGrid(sums, weights, gx, gy, gz, smoothingPasses);

  // Interpolate between block-centre estimates. A nearest-cell lookup creates
  // artificial intensity steps every `block` voxels; those steps can become
  // contours after the tissue likelihoods are evaluated (especially beside
  // ventricles). Trilinear interpolation keeps this field genuinely smooth.
  const axisTable = (voxels, cells) => {
    const low = new Int32Array(voxels), high = new Int32Array(voxels), t = new Float32Array(voxels);
    for (let v = 0; v < voxels; v++) {
      const grid = clamp((v + 0.5) / block - 0.5, 0, cells - 1);
      low[v] = Math.floor(grid);
      high[v] = Math.min(low[v] + 1, cells - 1);
      t[v] = grid - low[v];
    }
    return { low, high, t };
  };
  const ax = axisTable(nx, gx), ay = axisTable(ny, gy), az = axisTable(nz, gz);
  const is256 = nx === 256 && ny === 256;
  return (index) => {
    let x, y, z;
    if (is256) {
      z = index >>> 16;
      y = (index >>> 8) & 255;
      x = index & 255;
    } else {
      z = Math.floor(index / plane);
      const remainder = index - z * plane;
      y = Math.floor(remainder / nx);
      x = remainder - y * nx;
    }
    const x0 = ax.low[x], x1 = ax.high[x], tx = ax.t[x];
    const row00 = (az.low[z] * gy + ay.low[y]) * gx, row01 = (az.low[z] * gy + ay.high[y]) * gx;
    const row10 = (az.high[z] * gy + ay.low[y]) * gx, row11 = (az.high[z] * gy + ay.high[y]) * gx;
    const z0y0 = values[row00 + x0] + (values[row00 + x1] - values[row00 + x0]) * tx;
    const z0y1 = values[row01 + x0] + (values[row01 + x1] - values[row01 + x0]) * tx;
    const z1y0 = values[row10 + x0] + (values[row10 + x1] - values[row10 + x0]) * tx;
    const z1y1 = values[row11 + x0] + (values[row11 + x1] - values[row11 + x0]) * tx;
    const ty = ay.t[y];
    const z0 = z0y0 + (z0y1 - z0y0) * ty, z1 = z1y0 + (z1y1 - z1y0) * ty;
    return z0 + (z1 - z0) * az.t[z];
  };
}

function addNeighbourPrior([gm, wm, csf], j, sums) {
  const g = Math.max(0, gm[j]), w = Math.max(0, wm[j]), c = Math.max(0, csf[j]);
  const raw = g + w + c;
  if (!(raw > EPSILON)) return;
  sums[0] += g / raw;
  sums[1] += w / raw;
  sums[2] += c / raw;
  sums[3]++;
}

function gaussianLogLikelihood(value, mean, sigma, logSigma) {
  const z = (value - mean) / sigma;
  return -0.5 * z * z - logSigma;
}

/**
 * Return partial-volume [GM, WM, CSF] fractions (`tissues`) in native voxel order.
 * `volumes` must be [GM, WM, CSF] model probabilities in the same orientation
 * as `intensity`; they are updated in place (first by support cleanup, then via
 * a 2-slice ring buffer so the 6-neighbor stencil sees unmodified priors without
 * allocating three extra 64 MiB Float32Array volumes).
 */
export function applyCatLitePartialVolume(volumes, intensity, shape, options = {}) {
  const {
    catLiteMinSupport: minSupport = 0.03,
    catLitePurePriorPower: priorPower = 3,
    catLiteMinMeanSeparation: minSeparation = 0.035,
    catLiteSigmaFloor: sigmaFloor = 0.025,
    catLiteBiasBlockSize: block = 16,
    catLiteBiasSmoothPasses: smoothingPasses = 3,
    catLitePriorStrength: priorStrength = 0.8,
    catLiteIntensityStrength: intensityStrength = 0.75,
    catLiteMixelPrior: mixelPrior = 0.35,
    catLiteCsfWmMixelPrior: csfWmMixelPrior = 6,
    catLiteSpatialWeight: spatialWeight = 0.25,
  } = options;
  const statOptions = { priorPower, minSupport, minSeparation, sigmaFloor };
  const [nx, ny, nz] = shape;
  const useMask = minSupport > 0 && minSupport <= 1;
  const { componentCount, removedVoxels, supportMask } = retainPrincipalSupport(volumes, shape, minSupport);
  const supportCleanup = { componentCount, removedVoxels };
  const fit = makeFitData(volumes, intensity, statOptions, supportMask);
  const initialStats = estimateStats(fit, statOptions, true);
  if (!initialStats.applied) return { tissues: volumes, stats: initialStats };

  const biasAt = makeCoarseBiasField(
    volumes, intensity, shape, initialStats.means, { minSupport, block, smoothingPasses }, supportMask
  );
  // Interpolate once, then reuse the exact double-precision corrected values
  // for means, variances, and the mixed-class likelihoods.
  for (let k = 0; k < fit.indices.length; k++) {
    const i = fit.indices[k];
    fit.values[k] = intensity[i] - biasAt(i);
  }
  const tissueStats = estimateStats(fit, statOptions);
  if (!tissueStats.applied) return { tissues: volumes, stats: tissueStats };
  // Only corrected values are needed from here on. Release the larger caches
  // before updating the three prior volumes in place via a 2-slice ring buffer
  // (1.5 MiB at 256^3 instead of 192 MiB for three extra full-volume outputs).
  fit.indices = fit.weightCsf = fit.weightGm = fit.weightWm = null;

  const [muCsf, muGm, muWm] = tissueStats.means;
  const [sigmaCsf, sigmaGm, sigmaWm] = tissueStats.sigmas;
  const [gm, wm, csf] = volumes;
  const plane = nx * ny;
  const sliceRing = [
    [new Float32Array(plane), new Float32Array(plane), new Float32Array(plane)],
    [new Float32Array(plane), new Float32Array(plane), new Float32Array(plane)],
  ];

  const mixGcMean = 0.5 * (muCsf + muGm);
  const mixGwMean = 0.5 * (muGm + muWm);
  const mixCwMean = 0.5 * (muCsf + muWm);
  const mixGcSigma = Math.sqrt((muGm - muCsf) ** 2 / 12 + 0.5 * (sigmaCsf ** 2 + sigmaGm ** 2));
  const mixGwSigma = Math.sqrt((muWm - muGm) ** 2 / 12 + 0.5 * (sigmaGm ** 2 + sigmaWm ** 2));
  const mixCwSigma = Math.sqrt((muWm - muCsf) ** 2 / 12 + 0.5 * (sigmaCsf ** 2 + sigmaWm ** 2));

  // These six logarithms are invariant across the entire volume.
  const logSigmaCsf = Math.log(sigmaCsf), logSigmaGm = Math.log(sigmaGm), logSigmaWm = Math.log(sigmaWm);
  const logMixGcSigma = Math.log(mixGcSigma), logMixGwSigma = Math.log(mixGwSigma), logMixCwSigma = Math.log(mixCwSigma);

  let fittedVoxel = 0;

  for (let z = 0; z < nz; z++) {
    const cur = sliceRing[z & 1];
    const curGm = cur[0], curWm = cur[1], curCsf = cur[2];
    curGm.fill(0);
    curWm.fill(0);
    curCsf.fill(0);

    for (let y = 0; y < ny; y++) {
      let s = y * nx;
      let index = z * plane + s;
      for (let x = 0; x < nx; x++, index++, s++) {
        if (useMask && supportMask[index] !== 2) continue;
        const g = Math.max(0, gm[index]), w = Math.max(0, wm[index]), c = Math.max(0, csf[index]);
        const raw = g + w + c;
        const support = Math.min(raw, 1);
        if (!(support >= minSupport) || !Number.isFinite(intensity[index])) continue;
        let pg = g / raw, pw = w / raw, pc = c / raw;
        if (spatialWeight > 0) {
          let sumG = 0, sumW = 0, sumC = 0, neighbours = 0;
          if (x > 0) {
            const j = index - 1;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (x + 1 < nx) {
            const j = index + 1;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (y > 0) {
            const j = index - nx;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (y + 1 < ny) {
            const j = index + nx;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (z > 0) {
            const j = index - plane;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (z + 1 < nz) {
            const j = index + plane;
            const njG = Math.max(0, gm[j]), njW = Math.max(0, wm[j]), njC = Math.max(0, csf[j]), njRaw = njG + njW + njC;
            if (njRaw > EPSILON) { sumG += njG / njRaw; sumW += njW / njRaw; sumC += njC / njRaw; neighbours++; }
          }
          if (neighbours) {
            const keep = 1 - spatialWeight;
            pg = keep * pg + spatialWeight * sumG / neighbours;
            pw = keep * pw + spatialWeight * sumW / neighbours;
            pc = keep * pc + spatialWeight * sumC / neighbours;
          }
        }
        const value = fit.values[fittedVoxel++];

        const logCsf = priorStrength * Math.log(pc + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, muCsf, sigmaCsf, logSigmaCsf);
        const logGm = priorStrength * Math.log(pg + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, muGm, sigmaGm, logSigmaGm);
        const logWm = priorStrength * Math.log(pw + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, muWm, sigmaWm, logSigmaWm);
        const logGc = priorStrength * Math.log(mixelPrior * 2 * Math.sqrt(pc * pg) + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, mixGcMean, mixGcSigma, logMixGcSigma);
        const logGw = priorStrength * Math.log(mixelPrior * 2 * Math.sqrt(pg * pw) + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, mixGwMean, mixGwSigma, logMixGwSigma);
        // CAT's five-class model has no explicit CSF-WM mixel, but the two
        // tissues do meet at the ventricles. Without this zero-GM nuisance
        // hypothesis, uncertainty at that interface can only be explained by
        // the two GM-containing mixel classes and appears as a spurious rim.
        const logCw = priorStrength * Math.log(csfWmMixelPrior * 2 * Math.sqrt(pc * pw) * (1 - pg) ** 2 + EPSILON)
          + intensityStrength * gaussianLogLikelihood(value, mixCwMean, mixCwSigma, logMixCwSigma);
        const maximum = Math.max(logCsf, logGm, logWm, logGc, logGw, logCw);
        const pureCsf = Math.exp(logCsf - maximum);
        const pureGm = Math.exp(logGm - maximum);
        const pureWm = Math.exp(logWm - maximum);
        const mixGc = Math.exp(logGc - maximum);
        const mixGw = Math.exp(logGw - maximum);
        const mixCw = Math.exp(logCw - maximum);
        const total = pureCsf + pureGm + pureWm + mixGc + mixGw + mixCw;

        // Fractions within each mixed class follow the observed T1 position.
        // Class membership itself remains fully probabilistic and continuous.
        const gmInGc = clamp((value - muCsf) / (muGm - muCsf), 0, 1);
        const gmInGw = clamp((muWm - value) / (muWm - muGm), 0, 1);
        const wmInCw = clamp((value - muCsf) / (muWm - muCsf), 0, 1);
        const gmFraction = (pureGm + mixGc * gmInGc + mixGw * gmInGw) / total;
        const wmFraction = (pureWm + mixGw * (1 - gmInGw) + mixCw * wmInCw) / total;
        const csfFraction = (pureCsf + mixGc * (1 - gmInGc) + mixCw * (1 - wmInCw)) / total;
        // When CSF and WM both dominate the local priors, their direct contact
        // must not leave a one-voxel GM contour. Do not apply this gate where
        // GM is at least as plausible as either neighbour: that is the normal
        // CSF-GM-WM cortical partial-volume configuration.
        const csfWmMinimum = Math.min(pc, pw);
        const csfWmDominance = clamp((csfWmMinimum - pg) / (csfWmMinimum + EPSILON), 0, 1);
        const csfWmContact = clamp(4 * pc * pw, 0, 1);
        const topologyGate = (1 - csfWmContact * csfWmDominance) ** 2;
        curGm[s] = clamp(gmFraction * support * topologyGate, 0, 1);
        // GM removed by the gate goes to WM/CSF so the three maps still sum to support.
        const restScale = (1 - gmFraction * topologyGate) / Math.max(wmFraction + csfFraction, EPSILON);
        curWm[s] = clamp(wmFraction * restScale * support, 0, 1);
        curCsf[s] = clamp(csfFraction * restScale * support, 0, 1);
      }
    }

    // Slice z - 1 is never read by slices >= z + 1 (6-neighbor stencil only
    // reaches z +/- 1), so flushing it in place is bit-exact with out-of-place.
    if (z > 0) {
      const prev = sliceRing[(z - 1) & 1];
      const prevOff = (z - 1) * plane;
      gm.set(prev[0], prevOff);
      wm.set(prev[1], prevOff);
      csf.set(prev[2], prevOff);
    }
  }
  if (nz > 0) {
    const last = sliceRing[(nz - 1) & 1];
    const lastOff = (nz - 1) * plane;
    gm.set(last[0], lastOff);
    wm.set(last[1], lastOff);
    csf.set(last[2], lastOff);
  }

  return {
    tissues: volumes,
    stats: {
      applied: true,
      tissueMeans: { csf: muCsf, gray: muGm, white: muWm },
      tissueSigmas: { csf: sigmaCsf, gray: sigmaGm, white: sigmaWm },
      supportCleanup,
    },
  };
}

const formatTissues = ({ csf, gray, white }) =>
  `CSF=${csf.toFixed(3)} GM=${gray.toFixed(3)} WM=${white.toFixed(3)}`;

/**
 * Backend-shared partial-volume tail. `priors` are the runner's [GM, WM, CSF] maps in
 * model order; `toNative(prior, tissueIndex)` returns one in native voxel order.
 * Fills `statData` and returns the [GM, WM, CSF] maps to display.
 */
export async function runCatLite(priors, intensity, modelEntry, statData, toNative) {
  const native = [];
  for (let tissue = 0; tissue < 3; tissue++) {
    native.push(await toNative(priors[tissue], tissue));
    priors[tissue] = null; // release each model-order map before the next readback
  }
  const { tissues, stats } = applyCatLitePartialVolume(native, intensity, CONFORMED_SHAPE, modelEntry);
  statData.Output_Type = 'Continuous tissue probability';
  statData.Tissue = 'GM/WM/CSF';
  statData.Softmax_Temperature = modelEntry.softmaxTemperature ?? 1;
  if (stats.applied) {
    statData.Partial_Volume = 'Mixed-class partial-volume estimation';
    statData.PVE_Tissue_Means = formatTissues(stats.tissueMeans);
    statData.PVE_Tissue_Sigmas = formatTissues(stats.tissueSigmas);
    const { componentCount, removedVoxels } = stats.supportCleanup;
    console.log(
      `[PVE] means ${statData.PVE_Tissue_Means}; sigmas ${statData.PVE_Tissue_Sigmas}; ` +
      `removed ${removedVoxels} voxels outside the largest of ${componentCount} support components`
    );
  } else {
    statData.Partial_Volume = `Skipped: ${stats.reason}`;
    console.warn(`[PVE] skipped: ${stats.reason}`);
  }
  return tissues;
}
