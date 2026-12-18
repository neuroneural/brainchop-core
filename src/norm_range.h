#ifndef BC_NORM_RANGE_H
#define BC_NORM_RANGE_H

/*
 * Input normalization range from a uint8 histogram, shared by the CPU engine
 * and the GPU backends: a drift between them is a scale factor on the input
 * and shows up as a subtly wrong segmentation rather than an error. Header-only
 * because tests include meshnet_cpu.c whole and the CUDA DLL compiles
 * backend_accel.c separately. Per-scan cost only.
 */

#include "model_specs.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if BC_MODEL_QUANTILE_MODE == 0
/* numpy's default linear quantile, including its numerically stable lerp
   branch. Selected by quantile_mode in model_meta.json. */
static inline double bc_u8_quantile(const int64_t *cum, size_t count, double q, int upper) {
	(void)upper;
	double rank = q * (double)(count - 1);
	double base = floor(rank);
	double t = rank - base;
	size_t i = (size_t)base;
	int a = 0;
	while (a < 255 && cum[a] <= (int64_t)i) a++;
	int b = a;
	while (b < 255 && cum[b] <= (int64_t)(i + 1)) b++;
	if (t < 0.5) return (double)a + (double)(b - a) * t;
	return (double)b - (double)(b - a) * (1.0 - t);
}
#else
/* Plain rank selection. `upper` says which end this is, rather than inferring
   it from the value: the upper rank uses ceil()-1 and the lower a plain
   truncation, and guessing from `q > 0.5` would silently pick the wrong form
   for a model whose quantile pair sits entirely above or below the midpoint. */
static inline double bc_u8_quantile(const int64_t *cum, size_t count, double q, int upper) {
	double raw = upper ? ceil((double)count * q) : (double)count * q;
	size_t rank = upper ? (raw > 0.0 ? (size_t)raw - 1 : 0) : (size_t)raw;
	if (rank >= count) rank = count - 1;
	int bin = 0;
	while (bin < 255 && cum[bin] <= (int64_t)rank) bin++;
	return (double)bin;
}
#endif

/* cum is the cumulative histogram of count voxels. A degenerate range (mostly
   zero background) retries on foreground voxels only. */
static inline void bc_u8_norm_range(const int64_t cum[256], size_t count,
		float *low_out, float *denominator_out) {
	float low = (float)bc_u8_quantile(cum, count, BC_MODEL_NORM_Q_LOW, 0);
	float high = (float)bc_u8_quantile(cum, count, BC_MODEL_NORM_Q_HIGH, 1);
	if (high <= low && cum[0] < (int64_t)count) {
		int64_t fg_cum[256];
		fg_cum[0] = 0;
		for (int i = 1; i < 256; i++) fg_cum[i] = cum[i] - cum[0];
		size_t fg_n = count - (size_t)cum[0];
		low = (float)bc_u8_quantile(fg_cum, fg_n, BC_MODEL_NORM_Q_LOW, 0);
		high = (float)bc_u8_quantile(fg_cum, fg_n, BC_MODEL_NORM_Q_HIGH, 1);
		if (high <= low && high > 0.0f) low = 0.0f;
	}
	float denominator = high - low + BC_MODEL_NORM_DENOM_EPS;
	if (!(denominator > 0.0f)) denominator = 1.0f;
	*low_out = low;
	*denominator_out = denominator;
}

#endif
