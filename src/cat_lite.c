/*
 * CAT-lite partial-volume estimation.
 *
 * A port of ../brainchop-test/cat-lite.js, which is itself a browser-side
 * approximation of CAT's AMAP/PVE idea. It jointly considers the model's GM,
 * WM and CSF priors and the subject's normalized T1, estimates a coarse local
 * bias field, and evaluates pure and mixed tissue classes. It is NOT CAT12.
 *
 * The constants are upstream's and are compiled in rather than exposed: they
 * were tuned against the 24-channel model, and a CLI knob would invite tuning
 * them per subject, which is how a reproducible pipeline stops being one.
 */

#include "cat_lite.h"

#if BC_HAS_PVE

#include "bc_threads.h"
#include "bwlabel.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CL_EPSILON 1e-8

/* Upstream's model-entry values; see brainchop-parameters.js for the entry. */
#define CL_MIN_SUPPORT 0.03
#define CL_PRIOR_POWER 3.0
#define CL_MIN_SEPARATION 0.035
#define CL_SIGMA_FLOOR 0.025
#define CL_BIAS_BLOCK 16
#define CL_BIAS_PASSES 3
#define CL_PRIOR_STRENGTH 0.8
#define CL_INTENSITY_STRENGTH 0.75
#define CL_MIXEL_PRIOR 0.35
#define CL_CSF_WM_MIXEL_PRIOR 6.0
#define CL_SPATIAL_WEIGHT 0.25
#define CL_STAT_PURITY 0.55
#define CL_PARTIAL_VOLUME_SIGMA BC_PVE_BLUR_SIGMA

static double cl_clamp(double v, double low, double high) {
	return v < low ? low : (v > high ? high : v);
}

/*
 * Separable Gaussian, matching the WGSL in the page's probability runner.
 *
 * The denominator deliberately accumulates weights for samples that fall
 * OUTSIDE the volume, because the shader adds to weight_sum before its bounds
 * test and only the numerator is skipped. That darkens a two-voxel border.
 * Reproducing it is the point: moving the bounds test first is more defensible
 * and does not match the reference.
 */
typedef struct {
	const float *source;
	float *destination;
	const double *weight;
	int radius, axis;
	const size_t *dim;
} cl_blur_slab;

static void cl_blur_rows(void *context, int z_low, int z_high) {
	const cl_blur_slab *slab = (const cl_blur_slab *)context;
	const size_t nx = slab->dim[0], ny = slab->dim[1], nz = slab->dim[2];
	const size_t plane = nx * ny;
	const int r = slab->radius;
	const double *w = slab->weight;
	double total = 0.0;
	for (int d = -r; d <= r; d++) total += w[d + r];

	if (slab->axis == 0) {
		for (int z = z_low; z <= z_high; z++)
		for (size_t y = 0; y < ny; y++) {
			const float *src = slab->source + y * nx + (size_t)z * plane;
			float *dst = slab->destination + y * nx + (size_t)z * plane;
			size_t x_hi = nx > (size_t)r ? nx - (size_t)r : 0;
			size_t x_lo = (size_t)r < nx ? (size_t)r : nx;
			for (size_t x = 0; x < x_lo; x++) {
				double weighted = 0.0;
				for (int d = -r; d <= r; d++) {
					int64_t sx = (int64_t)x + d;
					if (sx >= 0 && sx < (int64_t)nx) weighted += w[d + r] * src[sx];
				}
				dst[x] = (float)(weighted / total);
			}
			for (size_t x = x_lo; x < x_hi; x++) {
				double weighted = 0.0;
				for (int d = -r; d <= r; d++) weighted += w[d + r] * src[x + (size_t)(int64_t)d];
				dst[x] = (float)(weighted / total);
			}
			for (size_t x = x_hi > x_lo ? x_hi : x_lo; x < nx; x++) {
				double weighted = 0.0;
				for (int d = -r; d <= r; d++) {
					int64_t sx = (int64_t)x + d;
					if (sx >= 0 && sx < (int64_t)nx) weighted += w[d + r] * src[sx];
				}
				dst[x] = (float)(weighted / total);
			}
		}
	} else if (slab->axis == 1) {
		for (int z = z_low; z <= z_high; z++) {
			const float *src_z = slab->source + (size_t)z * plane;
			float *dst_z = slab->destination + (size_t)z * plane;
			for (size_t y = 0; y < ny; y++) {
				float *dst = dst_z + y * nx;
				const float *ptrs[32];
				double ws[32];
				int nt = 0;
				for (int d = -r; d <= r; d++) {
					int64_t sy = (int64_t)y + d;
					if (sy >= 0 && sy < (int64_t)ny) {
						ptrs[nt] = src_z + (size_t)sy * nx;
						ws[nt] = w[d + r];
						nt++;
					}
				}
				for (size_t x = 0; x < nx; x++) {
					double weighted = 0.0;
					for (int t = 0; t < nt; t++) weighted += ws[t] * ptrs[t][x];
					dst[x] = (float)(weighted / total);
				}
			}
		}
	} else {
		for (int z = z_low; z <= z_high; z++) {
			float *dst_z = slab->destination + (size_t)z * plane;
			const float *ptrs[32];
			double ws[32];
			int nt = 0;
			for (int d = -r; d <= r; d++) {
				int64_t sz = (int64_t)z + d;
				if (sz >= 0 && sz < (int64_t)nz) {
					ptrs[nt] = slab->source + (size_t)sz * plane;
					ws[nt] = w[d + r];
					nt++;
				}
			}
			for (size_t p = 0; p < plane; p++) {
				double weighted = 0.0;
				for (int t = 0; t < nt; t++) weighted += ws[t] * ptrs[t][p];
				dst_z[p] = (float)(weighted / total);
			}
		}
	}
}

static int cl_blur(float *volume, float *scratch, const size_t dim[3]) {
	const double sigma = CL_PARTIAL_VOLUME_SIGMA;
	int radius = (int)(3.0 * sigma + 0.5);
	if (radius < 1) radius = 1;
	double *weight = (double *)malloc((size_t)(2 * radius + 1) * sizeof(*weight));
	if (!weight) return 1;
	for (int i = -radius; i <= radius; i++)
		weight[i + radius] = exp(-0.5 * (double)i * i / (sigma * sigma));
	float *source = volume, *destination = scratch;
	for (int axis = 0; axis < 3; axis++) {
		cl_blur_slab slab = { .source = source, .destination = destination,
			.weight = weight, .radius = radius, .axis = axis, .dim = dim };
		bc_parallel_for(0, (int)dim[2] - 1, 0, cl_blur_rows, &slab);
		float *swap = source; source = destination; destination = swap;
	}
	if (source != volume) memcpy(volume, source, dim[0] * dim[1] * dim[2] * sizeof(*volume));
	free(weight);
	return 0;
}

/* Tissue means and sigmas, weighted by each tissue's share of the support. */
typedef struct { int applied, refusal; double mean[3], sigma[3]; } cl_stats;

/* BRAINCHOPC_PVE_DEBUG: the fitted tissue model, for comparing against the
   reference's own printout when the two implementations disagree. */
static void cl_debug_stats(const char *label, const cl_stats *stats) {
	if (!getenv("BRAINCHOPC_PVE_DEBUG")) return;
	fprintf(stderr, "[c] %s means csf=%.17g gray=%.17g white=%.17g\n"
		"[c] %s sigmas csf=%.17g gray=%.17g white=%.17g\n",
		label, stats->mean[0], stats->mean[1], stats->mean[2],
		label, stats->sigma[0], stats->sigma[1], stats->sigma[2]);
}

/* Supported voxels retain raster order, so cached reductions have exactly the
   same addition order. The 192 MiB cap includes indices, corrected values and
   optional weights; dense support recomputes weights instead. */
typedef struct {
	size_t count;
	uint32_t *indices;
	double *values, *weights;
	const float *gm, *wm, *csf;
} cl_fit_data;

static void cl_fit_free(cl_fit_data *fit) {
	free(fit->indices); free(fit->values); free(fit->weights);
	memset(fit, 0, sizeof(*fit));
}

static void cl_weights(const cl_fit_data *fit, size_t i, double w[3]) {
	double g = fit->gm[i] > 0 ? fit->gm[i] : 0;
	double v = fit->wm[i] > 0 ? fit->wm[i] : 0;
	double c = fit->csf[i] > 0 ? fit->csf[i] : 0;
	double raw = g + v + c, support = raw < 1.0 ? raw : 1.0;
	double pc = c / raw, pg = g / raw, pv = v / raw;
	/* Exclude 50/50 mixed priors (myelinated subcorticals {7,10,17} and PVE
	   borders) from global tissue mean/sigma estimation so they cannot skew
	   cortical GM / WM statistics. */
	w[0] = pc > CL_STAT_PURITY ? support * pow(pc, CL_PRIOR_POWER) : 0.0;
	w[1] = pg > CL_STAT_PURITY ? support * pow(pg, CL_PRIOR_POWER) : 0.0;
	w[2] = pv > CL_STAT_PURITY ? support * pow(pv, CL_PRIOR_POWER) : 0.0;
}

/* Positive comparisons preserve the reference's NaN-to-zero behavior here.
   Unlike fmaxf under GCC with -fno-finite-math-only, they do not call libm
   three times per voxel in each full-volume support scan. */
#define CL_FIT_CHUNKS 64

typedef struct {
	const float *gm, *wm, *csf, *intensity;
	size_t count;
	int nchunks;
	size_t chunk_counts[CL_FIT_CHUNKS];
	size_t chunk_offsets[CL_FIT_CHUNKS];
	cl_fit_data *fit;
} cl_fit_make_ctx;

static void cl_fit_count_chunk(void *context, int c0, int c1) {
	cl_fit_make_ctx *c = (cl_fit_make_ctx *)context;
	const float *gm = c->gm, *wm = c->wm, *csf = c->csf, *intensity = c->intensity;
	for (int ch = c0; ch <= c1; ch++) {
		size_t i0 = (size_t)ch * c->count / (size_t)c->nchunks;
		size_t i1 = (size_t)(ch + 1) * c->count / (size_t)c->nchunks;
		size_t cnt = 0;
		for (size_t i = i0; i < i1; i++) {
			double raw = (double)(gm[i] > 0 ? gm[i] : 0) +
				(wm[i] > 0 ? wm[i] : 0) + (csf[i] > 0 ? csf[i] : 0);
			if (raw >= CL_MIN_SUPPORT && isfinite(intensity[i])) cnt++;
		}
		c->chunk_counts[ch] = cnt;
	}
}

static void cl_fit_fill_chunk(void *context, int c0, int c1) {
	const cl_fit_make_ctx *c = (const cl_fit_make_ctx *)context;
	const float *gm = c->gm, *wm = c->wm, *csf = c->csf, *intensity = c->intensity;
	cl_fit_data *fit = c->fit;
	for (int ch = c0; ch <= c1; ch++) {
		size_t i0 = (size_t)ch * c->count / (size_t)c->nchunks;
		size_t i1 = (size_t)(ch + 1) * c->count / (size_t)c->nchunks;
		size_t k = c->chunk_offsets[ch];
		for (size_t i = i0; i < i1; i++) {
			double raw = (double)(gm[i] > 0 ? gm[i] : 0) +
				(wm[i] > 0 ? wm[i] : 0) + (csf[i] > 0 ? csf[i] : 0);
			if (!(raw >= CL_MIN_SUPPORT) || !isfinite(intensity[i])) continue;
			fit->indices[k] = (uint32_t)i;
			fit->values[k] = intensity[i];
			if (fit->weights) cl_weights(fit, i, fit->weights + 3 * k);
			k++;
		}
	}
}

static int cl_fit_make(cl_fit_data *fit, const float *gm, const float *wm,
		const float *csf, const float *intensity, size_t count) {
	*fit = (cl_fit_data){.gm=gm, .wm=wm, .csf=csf};
	if (count > UINT32_MAX) return 1;
	int nchunks = count >= 65536 ? CL_FIT_CHUNKS : 1;
	cl_fit_make_ctx ctx;
	memset(&ctx, 0, sizeof(ctx));
	ctx.gm = gm; ctx.wm = wm; ctx.csf = csf; ctx.intensity = intensity;
	ctx.count = count; ctx.nchunks = nchunks; ctx.fit = fit;
	if (count > 0)
		bc_parallel_for(0, nchunks - 1, 1, cl_fit_count_chunk, &ctx);
	size_t total = 0;
	for (int ch = 0; ch < nchunks; ch++) {
		ctx.chunk_offsets[ch] = total;
		total += ctx.chunk_counts[ch];
	}
	fit->count = total;
	size_t n = fit->count ? fit->count : 1;
	fit->indices = malloc(n * sizeof(*fit->indices));
	fit->values = malloc(n * sizeof(*fit->values));
	if (n <= (192u * 1024u * 1024u) / 36u)
		fit->weights = malloc(n * 3 * sizeof(*fit->weights));
	if (!fit->indices || !fit->values) { cl_fit_free(fit); return 1; }
	if (fit->count > 0)
		bc_parallel_for(0, nchunks - 1, 1, cl_fit_fill_chunk, &ctx);
	return 0;
}

#define CL_EST_CHUNKS 64

typedef struct {
	const cl_fit_data *fit;
	int nchunks;
	double mean[3];
	double sums[CL_EST_CHUNKS][3];
	double weights[CL_EST_CHUNKS][3];
	double squares[CL_EST_CHUNKS][3];
} cl_est_ctx;

static void cl_estimate_means_chunk(void *context, int c0, int c1) {
	cl_est_ctx *c = (cl_est_ctx *)context;
	const cl_fit_data *fit = c->fit;
	for (int ch = c0; ch <= c1; ch++) {
		size_t k0 = (size_t)ch * fit->count / (size_t)c->nchunks;
		size_t k1 = (size_t)(ch + 1) * fit->count / (size_t)c->nchunks;
		double s0 = 0.0, s1 = 0.0, s2 = 0.0;
		double w0 = 0.0, w1 = 0.0, w2 = 0.0;
		for (size_t k = k0; k < k1; k++) {
			double local[3];
			const double *w = fit->weights ? fit->weights + 3 * k : local;
			if (!fit->weights) cl_weights(fit, fit->indices[k], local);
			double val = fit->values[k];
			s0 += w[0] * val; w0 += w[0];
			s1 += w[1] * val; w1 += w[1];
			s2 += w[2] * val; w2 += w[2];
		}
		c->sums[ch][0] = s0; c->sums[ch][1] = s1; c->sums[ch][2] = s2;
		c->weights[ch][0] = w0; c->weights[ch][1] = w1; c->weights[ch][2] = w2;
	}
}

static void cl_estimate_vars_chunk(void *context, int c0, int c1) {
	cl_est_ctx *c = (cl_est_ctx *)context;
	const cl_fit_data *fit = c->fit;
	const double m0 = c->mean[0], m1 = c->mean[1], m2 = c->mean[2];
	for (int ch = c0; ch <= c1; ch++) {
		size_t k0 = (size_t)ch * fit->count / (size_t)c->nchunks;
		size_t k1 = (size_t)(ch + 1) * fit->count / (size_t)c->nchunks;
		double q0 = 0.0, q1 = 0.0, q2 = 0.0;
		for (size_t k = k0; k < k1; k++) {
			double local[3];
			const double *w = fit->weights ? fit->weights + 3 * k : local;
			if (!fit->weights) cl_weights(fit, fit->indices[k], local);
			double val = fit->values[k];
			double d0 = val - m0, d1 = val - m1, d2 = val - m2;
			q0 += w[0] * d0 * d0;
			q1 += w[1] * d1 * d1;
			q2 += w[2] * d2 * d2;
		}
		c->squares[ch][0] = q0; c->squares[ch][1] = q1; c->squares[ch][2] = q2;
	}
}

static cl_stats cl_estimate(const cl_fit_data *fit, int means_only) {
	cl_stats stats; memset(&stats, 0, sizeof(stats));
	int nchunks = fit->count >= 4096 ? CL_EST_CHUNKS : 1;
	cl_est_ctx ctx;
	memset(&ctx, 0, sizeof(ctx));
	ctx.fit = fit;
	ctx.nchunks = nchunks;
	if (fit->count > 0)
		bc_parallel_for(0, nchunks - 1, 1, cl_estimate_means_chunk, &ctx);
	double sums[3] = {0}, weights[3] = {0};
	for (int ch = 0; ch < nchunks; ch++) {
		for (int t = 0; t < 3; t++) {
			sums[t] += ctx.sums[ch][t];
			weights[t] += ctx.weights[ch][t];
		}
	}
	for (int t=0; t<3; t++) {
		if (weights[t] < 100.0) { stats.refusal=1; return stats; }
		stats.mean[t] = sums[t] / weights[t];
	}
	if (!(stats.mean[0] + CL_MIN_SEPARATION < stats.mean[1] &&
			stats.mean[1] + CL_MIN_SEPARATION < stats.mean[2])) { stats.refusal=2; return stats; }
	stats.applied = 1;
	if (means_only) return stats;
	for (int t = 0; t < 3; t++) ctx.mean[t] = stats.mean[t];
	if (fit->count > 0)
		bc_parallel_for(0, nchunks - 1, 1, cl_estimate_vars_chunk, &ctx);
	double squares[3] = {0};
	for (int ch = 0; ch < nchunks; ch++) {
		for (int t = 0; t < 3; t++)
			squares[t] += ctx.squares[ch][t];
	}
	for (int t=0; t<3; t++) {
		double variance = squares[t] / weights[t];
		stats.sigma[t] = sqrt(fmax(CL_SIGMA_FLOOR * CL_SIGMA_FLOOR, variance));
	}
	return stats;
}

/*
 * Coarse multiplicative-free bias estimate on a block grid, smoothed, then
 * trilinearly interpolated back. Nearest-cell lookup would step every block
 * and those steps become contours once the likelihoods are evaluated.
 */
typedef struct {
	const float *gm, *wm, *csf, *intensity;
	const double *mean;
	size_t nx, ny, nz, plane, gx, gy;
	double *sums, *weights;
} cl_bias_accum_ctx;

static void cl_bias_accum_row(void *context, int r0, int r1) {
	const cl_bias_accum_ctx *c = (const cl_bias_accum_ctx *)context;
	const float *gm = c->gm, *wm = c->wm, *csf = c->csf, *intensity = c->intensity;
	const double *mean = c->mean;
	const size_t nx = c->nx, ny = c->ny, nz = c->nz, plane = c->plane;
	const size_t gx = c->gx, gy = c->gy;
	for (int r = r0; r <= r1; r++) {
		size_t zb = (size_t)r / gy;
		size_t yb = (size_t)r % gy;
		size_t z_start = zb * CL_BIAS_BLOCK;
		size_t z_end = z_start + CL_BIAS_BLOCK;
		if (z_end > nz) z_end = nz;
		size_t y_start = yb * CL_BIAS_BLOCK;
		size_t y_end = y_start + CL_BIAS_BLOCK;
		if (y_end > ny) y_end = ny;
		double *row_sums = c->sums + ((zb * gy + yb) * gx);
		double *row_weights = c->weights + ((zb * gy + yb) * gx);
		for (size_t z = z_start; z < z_end; z++)
			for (size_t y = y_start; y < y_end; y++)
				for (size_t x = 0; x < nx; x++) {
					size_t i = x + y * nx + z * plane;
					double g = gm[i] > 0 ? gm[i] : 0, w = wm[i] > 0 ? wm[i] : 0;
					double ch = csf[i] > 0 ? csf[i] : 0;
					double raw = g + w + ch, support = raw < 1.0 ? raw : 1.0;
					if (!(support >= CL_MIN_SUPPORT) || !isfinite(intensity[i])) continue;
					double pg = g / raw, pw = w / raw, pc = ch / raw;
					double expected = pc * mean[0] + pg * mean[1] + pw * mean[2];
					double confidence = support * (pc * pc + pg * pg + pw * pw);
					size_t xb = x / CL_BIAS_BLOCK;
					row_sums[xb] += confidence * (intensity[i] - expected);
					row_weights[xb] += confidence;
				}
	}
}

typedef struct {
	const float *intensity, *values;
	const int64_t *low, *high;
	const double *frac;
	cl_fit_data *fit;
	size_t nx, plane, gx, gy, max_axis;
	int nchunks;
} cl_bias_apply_ctx;

static void cl_bias_apply_chunk(void *context, int c0, int c1) {
	const cl_bias_apply_ctx *b = (const cl_bias_apply_ctx *)context;
	const float *intensity = b->intensity, *values = b->values;
	const int64_t *low = b->low, *high = b->high;
	const double *frac = b->frac;
	cl_fit_data *fit = b->fit;
	const size_t nx = b->nx, plane = b->plane, gx = b->gx, gy = b->gy, max_axis = b->max_axis;
	for (int ch = c0; ch <= c1; ch++) {
		size_t k0 = (size_t)ch * fit->count / (size_t)b->nchunks;
		size_t k1 = (size_t)(ch + 1) * fit->count / (size_t)b->nchunks;
		for (size_t k = k0; k < k1; k++) {
			size_t i = fit->indices[k], z = i / plane, y = (i % plane) / nx, x = i % nx;
			size_t zs = 2 * max_axis + z, ys = max_axis + y;
			size_t r00 = ((size_t)low[zs] * gy + (size_t)low[ys]) * gx;
			size_t r01 = ((size_t)low[zs] * gy + (size_t)high[ys]) * gx;
			size_t r10 = ((size_t)high[zs] * gy + (size_t)low[ys]) * gx;
			size_t r11 = ((size_t)high[zs] * gy + (size_t)high[ys]) * gx;
			size_t x0 = (size_t)low[x], x1 = (size_t)high[x];
			double tx = frac[x], ty = frac[ys], tz = frac[zs];
			double a = values[r00 + x0] + (values[r00 + x1] - values[r00 + x0]) * tx;
			double bv = values[r01 + x0] + (values[r01 + x1] - values[r01 + x0]) * tx;
			double c = values[r10 + x0] + (values[r10 + x1] - values[r10 + x0]) * tx;
			double d = values[r11 + x0] + (values[r11 + x1] - values[r11 + x0]) * tx;
			double z0 = a + (bv - a) * ty, z1 = c + (d - c) * ty;
			/* Keep the C reference's float32 bias boundary, then subtract in
			   double once for both statistics and the likelihood evaluation. */
			float bias = (float)(z0 + (z1 - z0) * tz);
			fit->values[k] = (double)intensity[i] - bias;
		}
	}
}

static int cl_bias_values(const float *gm, const float *wm, const float *csf,
		const float *intensity, const double mean[3], const size_t dim[3], cl_fit_data *fit) {
	const size_t nx = dim[0], ny = dim[1], nz = dim[2], plane = nx * ny;
	const size_t gx = (nx + CL_BIAS_BLOCK - 1) / CL_BIAS_BLOCK;
	const size_t gy = (ny + CL_BIAS_BLOCK - 1) / CL_BIAS_BLOCK;
	const size_t gz = (nz + CL_BIAS_BLOCK - 1) / CL_BIAS_BLOCK;
	const size_t cells = gx * gy * gz;
	double *sums = (double *)calloc(cells, sizeof(*sums));
	double *weights = (double *)calloc(cells, sizeof(*weights));
	float *values = (float *)calloc(cells, sizeof(*values));
	float *next = (float *)calloc(cells, sizeof(*next));
	unsigned char *valid = (unsigned char *)calloc(cells, 1);
	unsigned char *next_valid = (unsigned char *)calloc(cells, 1);
	if (!sums || !weights || !values || !next || !valid || !next_valid) {
		free(sums); free(weights); free(values); free(next);
		free(valid); free(next_valid);
		return 1;
	}

	cl_bias_accum_ctx actx = {
		.gm = gm, .wm = wm, .csf = csf, .intensity = intensity, .mean = mean,
		.nx = nx, .ny = ny, .nz = nz, .plane = plane, .gx = gx, .gy = gy,
		.sums = sums, .weights = weights
	};
	if (gz * gy > 0 && gz * gy <= INT_MAX)
		bc_parallel_for(0, (int)(gz * gy) - 1, 1, cl_bias_accum_row, &actx);
	for (size_t i = 0; i < cells; i++)
		if (weights[i] > 1.0) { values[i] = (float)(sums[i] / weights[i]); valid[i] = 1; }

	for (int pass = 0; pass < CL_BIAS_PASSES; pass++) {
		memset(next, 0, cells * sizeof(*next));
		memset(next_valid, 0, cells);
		for (size_t z = 0; z < gz; z++)
			for (size_t y = 0; y < gy; y++)
				for (size_t x = 0; x < gx; x++) {
					double sum = 0.0; int n = 0;
					for (int dz = -1; dz <= 1; dz++)
					for (int dy = -1; dy <= 1; dy++)
					for (int dx = -1; dx <= 1; dx++) {
						int64_t zz = (int64_t)z + dz, yy = (int64_t)y + dy;
						int64_t xx = (int64_t)x + dx;
						if (zz < 0 || yy < 0 || xx < 0 || zz >= (int64_t)gz ||
								yy >= (int64_t)gy || xx >= (int64_t)gx) continue;
						size_t nb = ((size_t)zz * gy + (size_t)yy) * gx + (size_t)xx;
						if (!valid[nb]) continue;
						sum += values[nb]; n++;
					}
					size_t cell = (z * gy + y) * gx + x;
					if (n > 0) { next[cell] = (float)(sum / n); next_valid[cell] = 1; }
				}
		memcpy(values, next, cells * sizeof(*values));
		memcpy(valid, next_valid, cells);
	}

	/* Per-axis trilinear tables, exactly as the reference builds them. */
	size_t max_axis = nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz);
	int64_t *low = (int64_t *)malloc(3 * max_axis * sizeof(*low));
	int64_t *high = (int64_t *)malloc(3 * max_axis * sizeof(*high));
	double *frac = (double *)malloc(3 * max_axis * sizeof(*frac));
	if (!low || !high || !frac) {
		free(sums); free(weights); free(values); free(next); free(valid);
		free(next_valid); free(low); free(high); free(frac);
		return 1;
	}
	const size_t extent[3] = { nx, ny, nz }, grid[3] = { gx, gy, gz };
	for (int axis = 0; axis < 3; axis++)
		for (size_t v = 0; v < extent[axis]; v++) {
			double g = cl_clamp(((double)v + 0.5) / CL_BIAS_BLOCK - 0.5, 0.0,
				(double)grid[axis] - 1.0);
			int64_t base = (int64_t)floor(g);
			size_t slot = (size_t)axis * max_axis + v;
			low[slot] = base;
			high[slot] = base + 1 < (int64_t)grid[axis] ? base + 1 : (int64_t)grid[axis] - 1;
			frac[slot] = g - (double)base;
		}

	if (fit->count > 0) {
		int apply_chunks = fit->count >= 4096 ? 64 : 1;
		cl_bias_apply_ctx bctx = {
			.intensity = intensity, .values = values,
			.low = low, .high = high, .frac = frac, .fit = fit,
			.nx = nx, .plane = plane, .gx = gx, .gy = gy, .max_axis = max_axis,
			.nchunks = apply_chunks
		};
		bc_parallel_for(0, apply_chunks - 1, 1, cl_bias_apply_chunk, &bctx);
	}

	free(sums); free(weights); free(values); free(next); free(valid);
	free(next_valid); free(low); free(high); free(frac);
	return 0;
}

static void cl_neighbour_prior(const float *gm, const float *wm, const float *csf,
		size_t j, double *sums) {
	double g = gm[j] > 0 ? gm[j] : 0, w = wm[j] > 0 ? wm[j] : 0;
	double c = csf[j] > 0 ? csf[j] : 0;
	double raw = g + w + c;
	if (!(raw > CL_EPSILON)) return;
	sums[0] += g / raw; sums[1] += w / raw; sums[2] += c / raw; sums[3] += 1.0;
}

static double cl_log_likelihood(double value, double mean, double sigma, double log_sigma) {
	double z = (value - mean) / sigma;
	return -0.5 * z * z - log_sigma;
}

typedef struct {
	const float *gm, *wm, *csf;
	const cl_fit_data *fit;
	float *out_gm, *out_wm, *out_csf;
	const cl_stats *stats;
	const size_t *dim;
} cl_fit_slab;

static void cl_fit_rows(void *context, int k_low, int k_high) {
	const cl_fit_slab *s = (const cl_fit_slab *)context;
	const float *gm = s->gm, *wm = s->wm, *csf = s->csf;
	const size_t nx = s->dim[0], ny = s->dim[1], nz = s->dim[2], plane = nx * ny;
	const double mu_csf = s->stats->mean[0], mu_gm = s->stats->mean[1];
	const double mu_wm = s->stats->mean[2];
	const double sd_csf = s->stats->sigma[0], sd_gm = s->stats->sigma[1];
	const double sd_wm = s->stats->sigma[2];
	const double mix_gc_mean = 0.5 * (mu_csf + mu_gm);
	const double mix_gw_mean = 0.5 * (mu_gm + mu_wm);
	const double mix_cw_mean = 0.5 * (mu_csf + mu_wm);
	const double mix_gc_sigma = sqrt((mu_gm - mu_csf) * (mu_gm - mu_csf) / 12.0 +
		0.5 * (sd_csf * sd_csf + sd_gm * sd_gm));
	const double mix_gw_sigma = sqrt((mu_wm - mu_gm) * (mu_wm - mu_gm) / 12.0 +
		0.5 * (sd_gm * sd_gm + sd_wm * sd_wm));
	const double mix_cw_sigma = sqrt((mu_wm - mu_csf) * (mu_wm - mu_csf) / 12.0 +
		0.5 * (sd_csf * sd_csf + sd_wm * sd_wm));

	const double log_sd_csf=log(sd_csf), log_sd_gm=log(sd_gm), log_sd_wm=log(sd_wm);
	const double log_gc=log(mix_gc_sigma), log_gw=log(mix_gw_sigma), log_cw=log(mix_cw_sigma);
	for (int k=k_low; k<=k_high; k++) {
		size_t i=s->fit->indices[k], z=i/plane, y=(i%plane)/nx, x=i%nx;
		double g=gm[i]>0?gm[i]:0, w=wm[i]>0?wm[i]:0, c=csf[i]>0?csf[i]:0;
		double raw=g+w+c, support=raw<1.0?raw:1.0;

		double pg = g / raw, pw = w / raw, pc = c / raw;
		double sums[4] = {0, 0, 0, 0};
		if (x > 0) cl_neighbour_prior(gm, wm, csf, i - 1, sums);
		if (x + 1 < nx) cl_neighbour_prior(gm, wm, csf, i + 1, sums);
		if (y > 0) cl_neighbour_prior(gm, wm, csf, i - nx, sums);
		if (y + 1 < ny) cl_neighbour_prior(gm, wm, csf, i + nx, sums);
		if (z > 0) cl_neighbour_prior(gm, wm, csf, i - plane, sums);
		if ((size_t)z + 1 < nz) cl_neighbour_prior(gm, wm, csf, i + plane, sums);
		if (sums[3] != 0.0) {
			double keep = 1.0 - CL_SPATIAL_WEIGHT;
			pg = keep * pg + CL_SPATIAL_WEIGHT * sums[0] / sums[3];
			pw = keep * pw + CL_SPATIAL_WEIGHT * sums[1] / sums[3];
			pc = keep * pc + CL_SPATIAL_WEIGHT * sums[2] / sums[3];
		}
		double value = s->fit->values[k];

		double l_csf = CL_PRIOR_STRENGTH * log(pc + CL_EPSILON) +
			CL_INTENSITY_STRENGTH * cl_log_likelihood(value, mu_csf, sd_csf, log_sd_csf);
		double l_gm = CL_PRIOR_STRENGTH * log(pg + CL_EPSILON) +
			CL_INTENSITY_STRENGTH * cl_log_likelihood(value, mu_gm, sd_gm, log_sd_gm);
		double l_wm = CL_PRIOR_STRENGTH * log(pw + CL_EPSILON) +
			CL_INTENSITY_STRENGTH * cl_log_likelihood(value, mu_wm, sd_wm, log_sd_wm);
		double l_gc = CL_PRIOR_STRENGTH *
			log(CL_MIXEL_PRIOR * 2.0 * sqrt(pc * pg) + CL_EPSILON) +
			CL_INTENSITY_STRENGTH *
			cl_log_likelihood(value, mix_gc_mean, mix_gc_sigma, log_gc);
		double l_gw = CL_PRIOR_STRENGTH *
			log(CL_MIXEL_PRIOR * 2.0 * sqrt(pg * pw) + CL_EPSILON) +
			CL_INTENSITY_STRENGTH *
			cl_log_likelihood(value, mix_gw_mean, mix_gw_sigma, log_gw);
		/*
		 * CAT's five-class model has no CSF-WM mixel, but the two meet
		 * at the ventricles. Without this zero-GM nuisance class the
		 * uncertainty there can only be explained by the GM-containing
		 * mixels and shows up as a spurious gray rim.
		 */
		double l_cw = CL_PRIOR_STRENGTH *
			log(CL_CSF_WM_MIXEL_PRIOR * 2.0 * sqrt(pc * pw) *
				(1.0 - pg) * (1.0 - pg) + CL_EPSILON) +
			CL_INTENSITY_STRENGTH *
			cl_log_likelihood(value, mix_cw_mean, mix_cw_sigma, log_cw);

		double maximum = l_csf;
		if (l_gm > maximum) maximum = l_gm;
		if (l_wm > maximum) maximum = l_wm;
		if (l_gc > maximum) maximum = l_gc;
		if (l_gw > maximum) maximum = l_gw;
		if (l_cw > maximum) maximum = l_cw;
		double pure_csf = exp(l_csf - maximum), pure_gm = exp(l_gm - maximum);
		double pure_wm = exp(l_wm - maximum), mix_gc = exp(l_gc - maximum);
		double mix_gw = exp(l_gw - maximum), mix_cw = exp(l_cw - maximum);
		double total = pure_csf + pure_gm + pure_wm + mix_gc + mix_gw + mix_cw;

		double gm_in_gc = cl_clamp((value - mu_csf) / (mu_gm - mu_csf), 0, 1);
		double gm_in_gw = cl_clamp((mu_wm - value) / (mu_wm - mu_gm), 0, 1);
		double wm_in_cw = cl_clamp((value - mu_csf) / (mu_wm - mu_csf), 0, 1);
		double f_gm = (pure_gm + mix_gc * gm_in_gc + mix_gw * gm_in_gw) / total;
		double f_wm = (pure_wm + mix_gw * (1.0 - gm_in_gw) +
			mix_cw * wm_in_cw) / total;
		double f_csf = (pure_csf + mix_gc * (1.0 - gm_in_gc) +
			mix_cw * (1.0 - wm_in_cw)) / total;

		/* Where CSF and WM both dominate, their direct contact must not
		   leave a one-voxel GM contour -- but not where GM is at least
		   as plausible, which is the normal cortical configuration. */
		double minimum = pc < pw ? pc : pw;
		double dominance = cl_clamp((minimum - pg) / (minimum + CL_EPSILON), 0, 1);
		double contact = cl_clamp(4.0 * pc * pw, 0, 1);
		double gate = (1.0 - contact * dominance) * (1.0 - contact * dominance);
		s->out_gm[i] = (float)cl_clamp(f_gm * support * gate, 0, 1);
		/* GM the gate removed goes to WM/CSF so the three still sum to support. */
		double rest = f_wm + f_csf;
		double rescale = (1.0 - f_gm * gate) / (rest > CL_EPSILON ? rest : CL_EPSILON);
		s->out_wm[i] = (float)cl_clamp(f_wm * rescale * support, 0, 1);
		s->out_csf[i] = (float)cl_clamp(f_csf * rescale * support, 0, 1);
	}
}

typedef struct {
	float *gm, *wm, *csf;
	const float *support;
	size_t plane;
} cl_gate_slab;

static void cl_gate_rows(void *ctx, int z0, int z1) {
	const cl_gate_slab *s = ctx;
	size_t start = (size_t)z0 * s->plane;
	size_t end = (size_t)(z1 + 1) * s->plane;
	for (size_t i = start; i < end; i++) {
		double g = cl_clamp(s->support[i], 0.0, 1.0);
		s->gm[i] = (float)(s->gm[i] * g);
		s->wm[i] = (float)(s->wm[i] * g);
		s->csf[i] = (float)(s->csf[i] * g);
	}
}

int bc_cat_lite_priors(float *planes, const size_t dim[3]) {
	const size_t count = dim[0] * dim[1] * dim[2];
	float *gm = planes + (size_t)BC_PVE_GM * count;
	float *wm = planes + (size_t)BC_PVE_WM * count;
	float *csf = planes + (size_t)BC_PVE_CSF * count;
	const float *support = planes + (size_t)BC_PVE_SUPPORT * count;
	float *scratch = (float *)malloc(count * sizeof(*scratch));
	if (!scratch) return 1;
	/* Blur each prior, then apply the (unblurred) support, matching the
	   reference's pass order: three separable blurs, then the support gate. */
	if (cl_blur(gm, scratch, dim) || cl_blur(wm, scratch, dim) ||
			cl_blur(csf, scratch, dim)) {
		free(scratch);
		return 1;
	}
	cl_gate_slab gs = { .gm = gm, .wm = wm, .csf = csf, .support = support,
		.plane = dim[0] * dim[1] };
	bc_parallel_for(0, (int)dim[2] - 1, 8, cl_gate_rows, &gs);
	free(scratch);
	return 0;
}

#define CL_MAX_SLABS 16

typedef struct {
	uint32_t *parent;
	uint32_t *size;
	uint32_t *first;
	uint32_t count;
	uint32_t cap;
	int failed;
} cl_dsu;

static void cl_dsu_free(cl_dsu *d) {
	free(d->parent);
	free(d->size);
	free(d->first);
	memset(d, 0, sizeof(*d));
}

static int cl_dsu_reserve(cl_dsu *d, uint32_t need) {
	if (need <= d->cap) return 0;
	uint32_t ncap = d->cap ? d->cap * 2u : 4096u;
	while (ncap < need) {
		if (ncap > UINT32_MAX / 2u) { ncap = need; break; }
		ncap *= 2u;
	}
	uint32_t *np = realloc(d->parent, (size_t)ncap * sizeof(*np));
	if (!np) return 1;
	d->parent = np;
	uint32_t *ns = realloc(d->size, (size_t)ncap * sizeof(*ns));
	if (!ns) return 1;
	d->size = ns;
	uint32_t *nf = realloc(d->first, (size_t)ncap * sizeof(*nf));
	if (!nf) return 1;
	d->first = nf;
	if (d->cap == 0) {
		d->parent[0] = 0;
		d->size[0] = 0;
		d->first[0] = UINT32_MAX;
	}
	d->cap = ncap;
	return 0;
}

static inline uint32_t cl_dsu_find(uint32_t *parent, uint32_t x) {
	uint32_t r = x;
	while (parent[r] != r) r = parent[r];
	while (parent[x] != r) {
		uint32_t next = parent[x];
		parent[x] = r;
		x = next;
	}
	return r;
}

static inline uint32_t cl_dsu_union(uint32_t *parent, uint32_t *size,
		uint32_t *first, uint32_t a, uint32_t b) {
	a = cl_dsu_find(parent, a);
	b = cl_dsu_find(parent, b);
	if (a == b) return a;
	if (a > b) { uint32_t t = a; a = b; b = t; }
	parent[b] = a;
	size[a] += size[b];
	if (first[b] < first[a]) first[a] = first[b];
	return a;
}

static int cl_choose_slabs(size_t nz) {
#ifdef BC_THREADS
	if (bc_threads_count() <= 1 || nz < 16) return 1;
	int s = (int)(nz / 8);
	if (s < 2) s = 2;
	if (s > CL_MAX_SLABS) s = CL_MAX_SLABS;
	return s;
#else
	(void)nz;
	return 1;
#endif
}

typedef struct {
	const float *gm, *wm, *csf;
	uint8_t *fg;
	size_t xy;
} cl_fg_extract_ctx;

static void cl_fg_extract_rows(void *ctx, int z0, int z1) {
	const cl_fg_extract_ctx *c = (const cl_fg_extract_ctx *)ctx;
	size_t start = (size_t)z0 * c->xy;
	size_t end = (size_t)(z1 + 1) * c->xy;
	const float *gm = c->gm, *wm = c->wm, *csf = c->csf;
	uint8_t *fg = c->fg;
	for (size_t i = start; i < end; i++) {
		double raw = (double)(gm[i] > 0 ? gm[i] : 0) +
			(wm[i] > 0 ? wm[i] : 0) + (csf[i] > 0 ? csf[i] : 0);
		fg[i] = (raw >= CL_MIN_SUPPORT) ? 1u : 0u;
	}
}

typedef struct {
	const uint8_t *fg;
	uint32_t *map;
	size_t nx, ny, nz, xy;
	int nslabs;
	int slab_z0[CL_MAX_SLABS];
	int slab_z1[CL_MAX_SLABS];
	cl_dsu dsu[CL_MAX_SLABS];
} cl_retain_slab_ctx;

static void cl_retain_slab_run(void *ctx, int s0, int s1) {
	cl_retain_slab_ctx *c = (cl_retain_slab_ctx *)ctx;
	const size_t nx = c->nx, ny = c->ny, xy = c->xy;
	const uint8_t *fg = c->fg;
	uint32_t *map = c->map;
	for (int s = s0; s <= s1; s++) {
		cl_dsu *d = &c->dsu[s];
		const int z0 = c->slab_z0[s], z1 = c->slab_z1[s];
		for (int z = z0; z <= z1; z++) {
			const size_t z_off = (size_t)z * xy;
			for (size_t y = 0; y < ny; y++) {
				const size_t row_off = z_off + y * nx;
				const uint8_t *row = fg + row_off;
				uint32_t *mrow = map + row_off;
				size_t x = 0;
				while (x < nx) {
					/* Explicit background zeroing: map is allocated via malloc for parallel first-touch. */
					while (x < nx && !row[x]) {
						mrow[x] = 0;
						x++;
					}
					if (x >= nx) break;
					size_t rx0 = x;
					while (x < nx && row[x]) x++;
					size_t rx1 = x;
					uint32_t run_len = (uint32_t)(rx1 - rx0);
					uint32_t root = 0;

					if (y > 0) {
						const uint32_t *pm = mrow - nx;
						for (size_t k = rx0; k < rx1; k++) {
							uint32_t l = pm[k];
							if (l) root = root ? cl_dsu_union(d->parent, d->size, d->first, root, l) : cl_dsu_find(d->parent, l);
						}
					}
					if (z > z0) {
						const uint32_t *pm = mrow - xy;
						for (size_t k = rx0; k < rx1; k++) {
							uint32_t l = pm[k];
							if (l) root = root ? cl_dsu_union(d->parent, d->size, d->first, root, l) : cl_dsu_find(d->parent, l);
						}
					}

					uint32_t first_idx = (uint32_t)(row_off + rx0);
					if (!root) {
						if (d->count >= UINT32_MAX - 1u) { d->failed = 1; return; }
						uint32_t id = ++d->count;
						if (cl_dsu_reserve(d, id + 1u)) { d->failed = 1; return; }
						d->parent[id] = id;
						d->size[id] = run_len;
						d->first[id] = first_idx;
						root = id;
					} else {
						d->size[root] += run_len;
						if (first_idx < d->first[root]) d->first[root] = first_idx;
					}
					for (size_t k = rx0; k < rx1; k++) mrow[k] = root;
				}
			}
		}
	}
}

typedef struct {
	float *gm, *wm, *csf;
	const uint32_t *map;
	const uint8_t *keep;
	size_t xy;
	int slab_z0[CL_MAX_SLABS];
	int slab_z1[CL_MAX_SLABS];
	uint32_t slab_off[CL_MAX_SLABS];
} cl_retain_apply_ctx;

static void cl_retain_apply_slab(void *ctx, int s0, int s1) {
	const cl_retain_apply_ctx *c = (const cl_retain_apply_ctx *)ctx;
	float *gm = c->gm, *wm = c->wm, *csf = c->csf;
	const uint32_t *map = c->map;
	const uint8_t *keep = c->keep;
	for (int s = s0; s <= s1; s++) {
		size_t start = (size_t)c->slab_z0[s] * c->xy;
		size_t end = (size_t)(c->slab_z1[s] + 1) * c->xy;
		uint32_t off = c->slab_off[s];
		for (size_t i = start; i < end; i++) {
			uint32_t l = map[i];
			if (l && !keep[off + l]) gm[i] = wm[i] = csf[i] = 0.0f;
		}
	}
}

/* Parallel z-slab scanline 6-connected union-find; retains the last component
   on size ties (maximizing (gsize[r], gfirst[r])). Below-threshold priors are
   untouched: they still contribute to neighboring spatial priors. */
static int cl_retain_support(float *gm, float *wm, float *csf, const size_t dim[3],
		bc_cat_lite_report *report) {
	if (!dim || dim[0] < 1 || dim[1] < 1 || dim[2] < 1) return 1;
	if (dim[0] > SIZE_MAX / dim[1] || dim[0] * dim[1] > SIZE_MAX / dim[2]) return 1;
	const size_t nx = dim[0], ny = dim[1], nz = dim[2];
	const size_t xy = nx * ny, n = xy * nz;
	if (n > UINT32_MAX || n > SIZE_MAX / sizeof(uint32_t)) return 1;

	uint8_t *fg = malloc(n);
	uint32_t *map = malloc(n * sizeof(*map));
	if (!fg || !map) { free(fg); free(map); return 1; }

	cl_fg_extract_ctx fctx = { .gm = gm, .wm = wm, .csf = csf, .fg = fg, .xy = xy };
	bc_parallel_for(0, (int)nz - 1, 8, cl_fg_extract_rows, &fctx);

	int nslabs = cl_choose_slabs(nz);
	cl_retain_slab_ctx sc;
	memset(&sc, 0, sizeof(sc));
	sc.fg = fg; sc.map = map;
	sc.nx = nx; sc.ny = ny; sc.nz = nz; sc.xy = xy;
	sc.nslabs = nslabs;
	for (int s = 0; s < nslabs; s++) {
		sc.slab_z0[s] = (int)((size_t)s * nz / (size_t)nslabs);
		sc.slab_z1[s] = (int)((size_t)(s + 1) * nz / (size_t)nslabs) - 1;
	}
	bc_parallel_for(0, nslabs - 1, 1, cl_retain_slab_run, &sc);

	int failed = 0;
	uint32_t slab_off[CL_MAX_SLABS];
	size_t total_prov = 0;
	for (int s = 0; s < nslabs; s++) {
		if (sc.dsu[s].failed) failed = 1;
		slab_off[s] = (uint32_t)total_prov;
		total_prov += sc.dsu[s].count;
	}
	if (failed || total_prov > UINT32_MAX - 1u) {
		for (int s = 0; s < nslabs; s++) cl_dsu_free(&sc.dsu[s]);
		free(fg); free(map);
		return 1;
	}
	if (total_prov == 0) {
		for (int s = 0; s < nslabs; s++) cl_dsu_free(&sc.dsu[s]);
		free(fg); free(map);
		if (report) {
			report->component_count = 0;
			report->removed_voxels = 0;
		}
		return 0;
	}

	uint32_t *gparent = malloc((total_prov + 1) * sizeof(*gparent));
	uint32_t *gsize = malloc((total_prov + 1) * sizeof(*gsize));
	uint32_t *gfirst = malloc((total_prov + 1) * sizeof(*gfirst));
	uint8_t *keep = calloc(total_prov + 1, 1);
	if (!gparent || !gsize || !gfirst || !keep) {
		for (int s = 0; s < nslabs; s++) cl_dsu_free(&sc.dsu[s]);
		free(gparent); free(gsize); free(gfirst); free(keep);
		free(fg); free(map);
		return 1;
	}
	gparent[0] = 0; gsize[0] = 0; gfirst[0] = UINT32_MAX;
	for (int s = 0; s < nslabs; s++) {
		uint32_t off = slab_off[s];
		const cl_dsu *d = &sc.dsu[s];
		for (uint32_t i = 1; i <= d->count; i++) {
			gparent[off + i] = off + d->parent[i];
			gsize[off + i] = d->size[i];
			gfirst[off + i] = d->first[i];
		}
		cl_dsu_free(&sc.dsu[s]);
	}
	free(fg);
	fg = NULL;

	/* Merge touching foreground voxels across the nslabs - 1 z-seams. */
	for (int s = 0; s + 1 < nslabs; s++) {
		uint32_t off_a = slab_off[s], off_b = slab_off[s + 1];
		const uint32_t *sl_a = map + (size_t)sc.slab_z1[s] * xy;
		const uint32_t *sl_b = map + (size_t)sc.slab_z0[s + 1] * xy;
		for (size_t i = 0; i < xy; i++) {
			if (sl_a[i] && sl_b[i])
				cl_dsu_union(gparent, gsize, gfirst, off_a + sl_a[i], off_b + sl_b[i]);
		}
	}

	unsigned int comp_count = 0;
	uint32_t best_root = 0, best_size = 0, best_first = 0;
	size_t total_supported = 0;
	for (uint32_t r = 1; r <= (uint32_t)total_prov; r++) {
		if (gparent[r] != r) continue;
		comp_count++;
		total_supported += gsize[r];
		if (gsize[r] > best_size || (gsize[r] == best_size && gfirst[r] > best_first)) {
			best_size = gsize[r];
			best_first = gfirst[r];
			best_root = r;
		}
	}
	for (uint32_t i = 1; i <= (uint32_t)total_prov; i++) {
		if (cl_dsu_find(gparent, i) == best_root) keep[i] = 1;
	}
	if (report) {
		report->component_count = comp_count;
		report->removed_voxels = (unsigned int)(total_supported - best_size);
	}

	cl_retain_apply_ctx app;
	app.gm = gm; app.wm = wm; app.csf = csf;
	app.map = map; app.keep = keep; app.xy = xy;
	for (int s = 0; s < nslabs; s++) {
		app.slab_z0[s] = sc.slab_z0[s];
		app.slab_z1[s] = sc.slab_z1[s];
		app.slab_off[s] = slab_off[s];
	}
	bc_parallel_for(0, nslabs - 1, 1, cl_retain_apply_slab, &app);

	free(gparent); free(gsize); free(gfirst); free(keep);
	free(map);
	return 0;
}

typedef struct {
	float *out_gm, *out_wm, *out_csf;
	float *gm, *wm, *csf;
	size_t xy;
} cl_buf_rows_ctx;

static void cl_zero_out_rows(void *ctx, int z0, int z1) {
	const cl_buf_rows_ctx *c = (const cl_buf_rows_ctx *)ctx;
	size_t start = (size_t)z0 * c->xy;
	size_t bytes = (size_t)(z1 - z0 + 1) * c->xy * sizeof(float);
	memset(c->out_gm + start, 0, bytes);
	memset(c->out_wm + start, 0, bytes);
	memset(c->out_csf + start, 0, bytes);
}

static void cl_copy_back_rows(void *ctx, int z0, int z1) {
	const cl_buf_rows_ctx *c = (const cl_buf_rows_ctx *)ctx;
	size_t start = (size_t)z0 * c->xy;
	size_t bytes = (size_t)(z1 - z0 + 1) * c->xy * sizeof(float);
	memcpy(c->gm + start, c->out_gm + start, bytes);
	memcpy(c->wm + start, c->out_wm + start, bytes);
	memcpy(c->csf + start, c->out_csf + start, bytes);
}

static void cl_report(const cl_stats *stats, bc_cat_lite_report *report) {
    if (!report) return;
    memcpy(report->mean,stats->mean,sizeof(report->mean));
    memcpy(report->sigma,stats->sigma,sizeof(report->sigma));
    report->applied=stats->applied; report->refusal=stats->refusal;
}

int bc_cat_lite_fit_report(float *planes, const float *intensity, const size_t dim[3],
        bc_cat_lite_report *report) {
    if (report) memset(report,0,sizeof(*report));
	const size_t count = dim[0] * dim[1] * dim[2];
	float *gm = planes + (size_t)BC_PVE_GM * count;
	float *wm = planes + (size_t)BC_PVE_WM * count;
	float *csf = planes + (size_t)BC_PVE_CSF * count;
	float *support = planes + (size_t)BC_PVE_SUPPORT * count;
	if (cl_retain_support(gm,wm,csf,dim,report)) return 1;
	cl_fit_data fit;
	if (cl_fit_make(&fit,gm,wm,csf,intensity,count)) return 1;
	cl_stats initial=cl_estimate(&fit,1);
	cl_report(&initial,report);
	if (!initial.applied) { cl_fit_free(&fit); return 0; }
	cl_debug_stats("initial", &initial);
	if (cl_bias_values(gm,wm,csf,intensity,initial.mean,dim,&fit)) {
		cl_fit_free(&fit); return 1;
	}
	cl_stats stats=cl_estimate(&fit,0);
	cl_report(&stats,report);
	if (!stats.applied) { cl_fit_free(&fit); return 0; }
	cl_debug_stats("fitted", &stats);
	free(fit.weights); fit.weights=NULL;

	/* The fit reads all three priors at neighbouring voxels, so it cannot write
	   them in place; support doubles as the third output buffer. */
	float *out_gm = malloc(count * sizeof(float)), *out_wm = support;
	float *out_csf = (float *)malloc(count * sizeof(*out_csf));
	if (!out_csf || !out_gm) { free(out_csf); free(out_gm); cl_fit_free(&fit); return 1; }
	cl_buf_rows_ctx bctx = {
		.out_gm = out_gm, .out_wm = out_wm, .out_csf = out_csf,
		.gm = gm, .wm = wm, .csf = csf, .xy = dim[0] * dim[1]
	};
	bc_parallel_for(0, (int)dim[2] - 1, 8, cl_zero_out_rows, &bctx);
	cl_fit_slab slab = { .gm = gm, .wm = wm, .csf = csf, .fit = &fit, .out_gm = out_gm, .out_wm = out_wm, .out_csf = out_csf,
		.stats = &stats, .dim = dim };
	bc_parallel_for(0, (int)fit.count - 1, 0, cl_fit_rows, &slab);

	bc_parallel_for(0, (int)dim[2] - 1, 8, cl_copy_back_rows, &bctx);
	free(out_gm); free(out_csf); cl_fit_free(&fit);
	return 0;
}

int bc_cat_lite_fit(float *planes, const float *intensity, const size_t dim[3]) {
    return bc_cat_lite_fit_report(planes,intensity,dim,NULL);
}

#endif /* BC_HAS_PVE */
