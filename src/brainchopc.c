/*
 * clock_gettime is POSIX, not ISO C, and this file is built with -std=c11 which
 * hides it. The host stage profiler needs a monotonic clock. Must precede every
 * include -- note the comment below celebrating the removal of an earlier
 * _POSIX_C_SOURCE preamble; this one is back for a different reason.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
/*
 * The weights are compiled into this executable (see payload.S), so there is no
 * longer any need to locate the executable on disk. That removed the only uses
 * of readlink(), realpath() and _NSGetExecutablePath(), and with them the
 * _POSIX_C_SOURCE preamble those prototypes required on Linux.
 */

#include "brainchopc.h"
#include "backend.h"
#include "bwlabel.h"
#include "backend_accel.h"
#include "cat_lite.h"
#include "cli.h"
#include "model_specs.h"
#include "model_weights_sha.h"
#include "payload.h"
#include "preprocess.h"
#include "version.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include "bc_threads.h"
#ifdef BC_THREADS
#include <pthread.h>
#endif

/*
 * Host stage timing, gated on BRAINCHOPC_PROFILE.
 *
 * The GPU backends each carry a stage profiler (BRAINCHOPC_CUDA_PROFILE and
 * friends) and the host side carried none, which was fine while the host side
 * was noise: the project's percentages were measured against a 140 s CPU run,
 * where conform was ~0.1% and gzip "within noise".
 *
 * That stopped being true. A tuned CUDA run is ~1.08 s of which only ~0.35 s is
 * on the GPU, so roughly two thirds of it is host work that nothing measured --
 * and it barely responds to the thread count (1.115 s at one thread, 1.085 s at
 * 32 -- measured through OMP_NUM_THREADS, which is inert now that threading is
 * pthreads; the spellings are `-cpu N` and BC_NUM_THREADS), so most of it is
 * serial. This exists to find out which part.
 */
static double bc_now_ms(void) {
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return now.tv_sec * 1000.0 + now.tv_nsec / 1000000.0;
}

static int bc_profiling(void) {
	static int state = -1;
	if (state < 0) state = getenv("BRAINCHOPC_PROFILE") ? 1 : 0;
	return state;
}

/*
 * NOT a partition of wall time. Two windows are deliberately unmarked -- process
 * start to the first mark, and the DT_FLOAT32 convert plus sanitize_input
 * between the read and run_model -- so the stages sum to less than the clock.
 * Read them as "where the big pieces are", not as an accounting.
 */
static double bc_stage_start = 0.0;
static void bc_stage(const char *label) {
	if (!bc_profiling()) return;
	double now = bc_now_ms();
	if (bc_stage_start > 0.0 && label)
		fprintf(stderr, "brainchop-core: host %-18s %8.1f ms\n", label,
			now - bc_stage_start);
	bc_stage_start = now;
}

int nii_mul_size(size_t a, size_t b, size_t *out) {
	if (!out || (a && b > SIZE_MAX / a)) return 1;
	*out = a * b;
	return 0;
}

void *nii_malloc(size_t count, size_t size) {
	size_t bytes;
	if (nii_mul_size(count, size, &bytes)) return NULL;
	void *p = malloc(bytes);
	if (!p && bytes) fprintf(stderr, "brainchop-core: out of memory\n");
	return p;
}

vec4 setVec4(float x, float y, float z) {
	vec4 v = {{x,y,z,1}};
	return v;
}

vec4 nifti_vect44mat44_mul(vec4 v, mat44 m) {
	vec4 out = {{0,0,0,0}};
	for (int r=0;r<4;r++) for(int c=0;c<4;c++) out.v[r] += m.m[r][c]*v.v[c];
	return out;
}

static double voxel(const nifti_image *nim, size_t i) {
	switch (nim->datatype) {
	case DT_UINT8: return ((uint8_t *)nim->data)[i];
	case DT_INT8: return ((int8_t *)nim->data)[i];
	case DT_UINT16: return ((uint16_t *)nim->data)[i];
	case DT_INT16: return ((int16_t *)nim->data)[i];
	case DT_UINT32: return ((uint32_t *)nim->data)[i];
	case DT_INT32: return ((int32_t *)nim->data)[i];
	case DT_UINT64: return (double)((uint64_t *)nim->data)[i];
	case DT_INT64: return (double)((int64_t *)nim->data)[i];
	case DT_FLOAT32: return ((float *)nim->data)[i];
	case DT_FLOAT64: return ((double *)nim->data)[i];
	default: return NAN;
	}
}

static double clamp_round(double x, double lo, double hi) {
	if (x < lo) return lo;
	if (x > hi) return hi;
	return round(x);
}

/*
 * The 64-bit integer cases cannot go through clamp_round, and the reason is a
 * trap rather than a style preference: its bounds are doubles, and both
 * (double)INT64_MAX and (double)UINT64_MAX round UP to the first out-of-range
 * power of two. A value "clamped" to one of those still converts out of range,
 * which is undefined behaviour and not a wrap. 2^63 and 2^64 ARE exactly
 * representable, so the bound to test is the power of two, exclusive above.
 *
 * Reachable, not theoretical: voxel() reads both datatypes, so a 64-bit input
 * round-trips through float32 -- where INT64_MAX becomes exactly 2^63 -- and
 * comes back here to be restored.
 *
 * Negated comparisons, so a NaN takes a clamp branch instead of the cast. That
 * is belt-and-braces rather than a live hole: the only call with an integer
 * target is the restore at the end of a run, by which point the earlier
 * conversion to float has already forced scl_slope to 1 and scl_inter to 0 and
 * sanitize_input has replaced every non-finite voxel. MAGNITUDE is what makes
 * this reachable, not NaN -- and note clamp_round above shares the NaN
 * assumption for the same reason.
 *
 * round() cannot push a value back out of range: every double at or above 2^52
 * is already an integer, so it is the identity everywhere near these bounds.
 */
static uint64_t round_u64(double x) {
	if (!(x > 0.0)) return 0;
	if (!(x < 18446744073709551616.0)) return UINT64_MAX;   /* 2^64 */
	return (uint64_t)round(x);
}

static int64_t round_i64(double x) {
	if (!(x >= -9223372036854775808.0)) return INT64_MIN;   /* -2^63 */
	if (!(x < 9223372036854775808.0)) return INT64_MAX;     /* 2^63 */
	return (int64_t)round(x);
}

/*
 * Every stage downstream of here converts float to int somewhere -- histogram
 * bins in conform, nearest-neighbour indices in reslice, output quantisation --
 * and those conversions are undefined for NaN. Rather than guard each one, make
 * the data finite once, at the single point where a user file enters.
 *
 * voxel() decodes unreadable datatypes (complex, RGB) as NaN, so the same pass
 * also catches them; an all-NaN volume otherwise ran to completion and wrote a
 * full-size image of +Inf with exit status 0.
 */
#define BC_HOST_CHUNKS 32

typedef struct {
	float *value;
	size_t nvox;
	int nchunks;
	size_t finite[BC_HOST_CHUNKS];
	size_t replaced[BC_HOST_CHUNKS];
	float vmin[BC_HOST_CHUNKS];
	float vmax[BC_HOST_CHUNKS];
} sanitize_ctx;

static void sanitize_chunk(void *ctx, int c0, int c1) {
	sanitize_ctx *c = ctx;
	float *value = c->value;
	for (int ch = c0; ch <= c1; ch++) {
		size_t i0 = (size_t)ch * c->nvox / (size_t)c->nchunks;
		size_t i1 = (size_t)(ch + 1) * c->nvox / (size_t)c->nchunks;
		size_t fin = 0, rep = 0;
		float mn = INFINITY, mx = -INFINITY;
		for (size_t i = i0; i < i1; i++) {
			float v = value[i];
			if (isfinite(v)) {
				fin++;
				if (v < mn) mn = v;
				if (v > mx) mx = v;
			} else {
				value[i] = 0.0f;
				rep++;
			}
		}
		c->finite[ch] = fin;
		c->replaced[ch] = rep;
		c->vmin[ch] = mn;
		c->vmax[ch] = mx;
	}
}

static int sanitize_input(nifti_image *nim, int source_datatype) {
	size_t nvox = (size_t)nim->nvox;
	int nchunks = nvox >= 65536 ? BC_HOST_CHUNKS : 1;
	sanitize_ctx sc;
	memset(&sc, 0, sizeof(sc));
	sc.value = nim->data; sc.nvox = nvox; sc.nchunks = nchunks;
	bc_parallel_for(0, nchunks - 1, 1, sanitize_chunk, &sc);
	size_t finite = 0, replaced = 0;
	float vmin = INFINITY, vmax = -INFINITY;
	for (int ch = 0; ch < nchunks; ch++) {
		finite += sc.finite[ch];
		replaced += sc.replaced[ch];
		if (sc.finite[ch]) {
			if (sc.vmin[ch] < vmin) vmin = sc.vmin[ch];
			if (sc.vmax[ch] > vmax) vmax = sc.vmax[ch];
		}
	}
	if (!finite) {
		/* Report the datatype the file actually had: the caller has already
		   converted nim->datatype to float by this point. */
		fprintf(stderr, "brainchop-core: input has no finite voxels "
			"(datatype %d is unreadable, or the image is entirely NaN)\n",
			source_datatype);
		return 1;
	}
	if (replaced)
		fprintf(stderr, "brainchop-core: WARNING - replaced %zu non-finite voxels with 0\n",
			replaced);
	if (vmin == vmax) {
		fprintf(stderr, "brainchop-core: input image is constant (all %zu finite voxels equal %g; zero contrast)\n",
			finite, (double)vmin);
		return 1;
	}
	return 0;
}

static void resolve_nifti_scaling(const nifti_image *nim, double *slope, double *inter) {
	if (isfinite(nim->scl_slope) && nim->scl_slope != 0.0) {
		*slope = nim->scl_slope;
		*inter = isfinite(nim->scl_inter) ? nim->scl_inter : 0.0;
	} else {
		/* Per NIfTI-1, scl_slope == 0 (or non-finite) disables scaling,
		 * including scl_inter. */
		*slope = 1.0;
		*inter = 0.0;
	}
}

#define BC_DECODE_F32_RANGE(T, src_ptr, dst_ptr, i0, i1, slope_val, inter_val) do { \
	const T *in = (const T *)(src_ptr); \
	if ((slope_val) == 1.0 && (inter_val) == 0.0) { \
		for (size_t i = (i0); i < (i1); i++) (dst_ptr)[i] = (float)(double)in[i]; \
	} else { \
		for (size_t i = (i0); i < (i1); i++) \
			(dst_ptr)[i] = (float)((double)in[i] * (slope_val) + (inter_val)); \
	} \
} while (0)

typedef struct {
	const void *src;
	float *dst;
	size_t n;
	int datatype;
	double slope, inter;
	int nchunks;
} decode_f32_ctx;

static void decode_f32_chunk(void *ctx, int c0, int c1) {
	const decode_f32_ctx *c = ctx;
	for (int ch = c0; ch <= c1; ch++) {
		size_t i0 = (size_t)ch * c->n / (size_t)c->nchunks;
		size_t i1 = (size_t)(ch + 1) * c->n / (size_t)c->nchunks;
		switch (c->datatype) {
		case DT_UINT8:   BC_DECODE_F32_RANGE(uint8_t,  c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_INT8:    BC_DECODE_F32_RANGE(int8_t,   c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_UINT16:  BC_DECODE_F32_RANGE(uint16_t, c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_INT16:   BC_DECODE_F32_RANGE(int16_t,  c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_UINT32:  BC_DECODE_F32_RANGE(uint32_t, c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_INT32:   BC_DECODE_F32_RANGE(int32_t,  c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_UINT64:  BC_DECODE_F32_RANGE(uint64_t, c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_INT64:   BC_DECODE_F32_RANGE(int64_t,  c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_FLOAT32: BC_DECODE_F32_RANGE(float,    c->src, c->dst, i0, i1, c->slope, c->inter); break;
		case DT_FLOAT64: BC_DECODE_F32_RANGE(double,   c->src, c->dst, i0, i1, c->slope, c->inter); break;
		default:
			for (size_t i = i0; i < i1; i++) c->dst[i] = NAN;
			break;
		}
	}
}

static void decode_to_float32(const nifti_image *src, float *dst) {
	double slope, inter;
	resolve_nifti_scaling(src, &slope, &inter);
	size_t n = (size_t)src->nvox;
	if (src->datatype == DT_FLOAT32 && slope == 1.0 && inter == 0.0) {
		memcpy(dst, src->data, n * sizeof(*dst));
		return;
	}
	int nchunks = n >= 65536 ? BC_HOST_CHUNKS : 1;
	decode_f32_ctx ctx = { .src = src->data, .dst = dst, .n = n,
		.datatype = src->datatype, .slope = slope, .inter = inter, .nchunks = nchunks };
	bc_parallel_for(0, nchunks - 1, 1, decode_f32_chunk, &ctx);
}

#undef BC_DECODE_F32_RANGE

typedef struct {
	const float *in;
	uint8_t *out;
	size_t n;
	int nchunks;
} f32_to_u8_ctx;

static void f32_to_u8_chunk(void *ctx, int c0, int c1) {
	const f32_to_u8_ctx *c = ctx;
	const float *in = c->in;
	uint8_t *out = c->out;
	for (int ch = c0; ch <= c1; ch++) {
		size_t i0 = (size_t)ch * c->n / (size_t)c->nchunks;
		size_t i1 = (size_t)(ch + 1) * c->n / (size_t)c->nchunks;
		for (size_t i = i0; i < i1; i++) {
			float v = in[i];
			out[i] = !(v > 0.0f) ? 0u : v >= 255.0f ? 255u : (uint8_t)roundf(v);
		}
	}
}

int brainchopc_convert(nifti_image *nim, int datatype) {
	if (!nim || !nim->data || nim->nvox < 1) return 1;
	if (nim->datatype == datatype && nim->scl_slope == 1.0 && nim->scl_inter == 0.0) return 0;
	int nbyper=0;
	nifti_datatype_sizes(datatype,&nbyper,NULL);
	if (nbyper < 1 || datatype == DT_RGB24 || datatype == DT_RGBA32) return 1;
	void *out=nii_malloc((size_t)nim->nvox,(size_t)nbyper);
	if (!out) return 1;
	if (datatype == DT_FLOAT32) {
		decode_to_float32(nim, (float *)out);
	} else if (datatype == DT_UINT8 && nim->datatype == DT_FLOAT32) {
		double slope, inter;
		resolve_nifti_scaling(nim, &slope, &inter);
		if (slope == 1.0 && inter == 0.0) {
			size_t n = (size_t)nim->nvox;
			int nchunks = n >= 65536 ? BC_HOST_CHUNKS : 1;
			f32_to_u8_ctx ctx = { .in = (const float *)nim->data,
				.out = (uint8_t *)out, .n = n, .nchunks = nchunks };
			bc_parallel_for(0, nchunks - 1, 1, f32_to_u8_chunk, &ctx);
		} else {
			for (size_t i = 0; i < (size_t)nim->nvox; i++)
				((uint8_t *)out)[i] = (uint8_t)clamp_round(
					(double)((const float *)nim->data)[i] * slope + inter, 0, UINT8_MAX);
		}
	} else {
		double slope, inter;
		resolve_nifti_scaling(nim, &slope, &inter);
		for (size_t i=0;i<(size_t)nim->nvox;i++) {
			double v=voxel(nim,i)*slope+inter;
			switch(datatype) {
			case DT_UINT8: ((uint8_t*)out)[i]=(uint8_t)clamp_round(v,0,UINT8_MAX); break;
			case DT_INT8: ((int8_t*)out)[i]=(int8_t)clamp_round(v,INT8_MIN,INT8_MAX); break;
			case DT_UINT16: ((uint16_t*)out)[i]=(uint16_t)clamp_round(v,0,UINT16_MAX); break;
			case DT_INT16: ((int16_t*)out)[i]=(int16_t)clamp_round(v,INT16_MIN,INT16_MAX); break;
			case DT_UINT32: ((uint32_t*)out)[i]=(uint32_t)clamp_round(v,0,UINT32_MAX); break;
			case DT_INT32: ((int32_t*)out)[i]=(int32_t)clamp_round(v,INT32_MIN,INT32_MAX); break;
			case DT_UINT64: ((uint64_t*)out)[i]=round_u64(v); break;
			case DT_INT64: ((int64_t*)out)[i]=round_i64(v); break;
			case DT_FLOAT64: ((double*)out)[i]=v; break;
			default: free(out); return 1;
			}
		}
	}
	free(nim->data);
	nim->data=out; nim->datatype=datatype; nim->nbyper=nbyper;
	nim->scl_slope=1; nim->scl_inter=0;
	return 0;
}

static int integer_input(const nifti_image *image) {
	switch (image->datatype) {
	case DT_UINT8: case DT_INT8:
	case DT_UINT16: case DT_INT16:
	case DT_UINT32: case DT_INT32:
	case DT_UINT64: case DT_INT64:
		return 1;
	default:
		return 0;
	}
}

#define BC_MASK_TYPED(T, ptr, count, mask_arr, desc) do { \
	T *vals = (T *)(ptr); \
	T bg = vals[0]; \
	if (desc) { \
		for (size_t i = 1; i < (count); i++) if (vals[i] > bg) bg = vals[i]; \
	} else { \
		for (size_t i = 1; i < (count); i++) if (vals[i] < bg) bg = vals[i]; \
	} \
	for (size_t i = 0; i < (count); i++) if ((mask_arr)[i] <= 0.0f) vals[i] = bg; \
} while (0)

static void mask_integer_input(nifti_image *image, const float *mask) {
	/* Preserve the native integer encoding and scaling. The lowest decoded
	 * intensity is at the largest stored value when scl_slope < 0; scl_slope == 0
	 * (or non-finite) disables scaling per NIfTI-1 and is normalized to (1, 0). */
	if (!image || !image->data || !mask || image->nvox < 1) return;
	int descending = 0;
	if (isfinite(image->scl_slope) && image->scl_slope != 0.0) {
		descending = image->scl_slope < 0.0;
		if (!isfinite(image->scl_inter)) image->scl_inter = 0.0;
	} else {
		image->scl_slope = 1.0;
		image->scl_inter = 0.0;
	}
	size_t n = (size_t)image->nvox;
	switch (image->datatype) {
	case DT_UINT8:  BC_MASK_TYPED(uint8_t,  image->data, n, mask, descending); break;
	case DT_INT8:   BC_MASK_TYPED(int8_t,   image->data, n, mask, descending); break;
	case DT_UINT16: BC_MASK_TYPED(uint16_t, image->data, n, mask, descending); break;
	case DT_INT16:  BC_MASK_TYPED(int16_t,  image->data, n, mask, descending); break;
	case DT_UINT32: BC_MASK_TYPED(uint32_t, image->data, n, mask, descending); break;
	case DT_INT32:  BC_MASK_TYPED(int32_t,  image->data, n, mask, descending); break;
	case DT_UINT64: BC_MASK_TYPED(uint64_t, image->data, n, mask, descending); break;
	case DT_INT64:  BC_MASK_TYPED(int64_t,  image->data, n, mask, descending); break;
	default: break;
	}
}

#undef BC_MASK_TYPED

static nifti_image *copy_header(const nifti_image *source) {
	nifti_image *copy=calloc(1,sizeof(*copy));
	if(!copy)return NULL;
	*copy=*source;
	copy->fname=NULL;
	copy->iname=NULL;
	copy->data=NULL;
	copy->num_ext=0;
	copy->ext_list=NULL;
	return copy;
}

static nifti_image *private_float_copy(const nifti_image *src) {
	if (!src || !src->data || src->nvox < 1) return NULL;
	nifti_image *dst = copy_header(src);
	if (!dst) return NULL;
	float *out = nii_malloc((size_t)src->nvox, sizeof(*out));
	if (!out) { free(dst); return NULL; }
	decode_to_float32(src, out);
	dst->data = out;
	dst->datatype = DT_FLOAT32;
	dst->nbyper = (int)sizeof(float);
	dst->scl_slope = 1.0;
	dst->scl_inter = 0.0;
	return dst;
}

/*
 * Locate this build's embedded weights for a model. The size is checked against
 * what the generated descriptor says the model contains: the Makefile makes the
 * same assertion before assembling, so reaching a mismatch here means the
 * payload and the descriptor were built from different models -- exactly the
 * drift `make check-generated` exists to prevent, caught once more at the point
 * of use because the consequence is a plausible-looking wrong segmentation
 * rather than a crash.
 */
static const float *model_payload(size_t *count) {
	size_t bytes = (size_t)(bc_model_payload_end - bc_model_payload_begin);
	if (bytes != (size_t)BC_MODEL_WEIGHT_FLOATS * sizeof(float)) {
		fprintf(stderr,"brainchop: embedded weights are %zu bytes but this "
			"build expects %zu\n", bytes,
			(size_t)BC_MODEL_WEIGHT_FLOATS * sizeof(float));
		return NULL;
	}
	*count = BC_MODEL_WEIGHT_FLOATS;
	return (const float *)(const void *)bc_model_payload_begin;
}

static float *load_model_weights(void) {
	size_t count=0;
	const float *raw=model_payload(&count);
	if(!raw)return NULL;
	float *packed=malloc(count*sizeof(*packed));
	if(!packed){fprintf(stderr,"brainchop-core: out of memory\n");return NULL;}
#if !BC_MODEL_LOADER_TRANSPOSE
	memcpy(packed,raw,count*sizeof(*packed));
	return packed;
#else
	/* Match the compiled MindGrab table: transpose TFJS [D,H,W] taps to
	   NIfTI [x,y,z] while retaining channel-last kernel order. */
	size_t src_off=0,dst_off=0;
	for(int l=0;l<BC_MODEL_NHIDDEN;l++) {
		int cin=l?BC_MODEL_CHAN:1;
		for(int dz=-1;dz<=1;dz++)for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++) {
			int kd=dx+1,kh=dy+1,kw=dz+1;
			size_t src=src_off+(size_t)(kd*9+kh*3+kw)*cin*BC_MODEL_CHAN;
			memcpy(packed+dst_off,raw+src,(size_t)cin*BC_MODEL_CHAN*sizeof(float));
			dst_off+=(size_t)cin*BC_MODEL_CHAN;
		}
		src_off+=(size_t)27*cin*BC_MODEL_CHAN;
	}
	memcpy(packed+dst_off,raw+src_off,(count-src_off)*sizeof(float));
	return packed;
#endif
}

static void format_provenance_descrip(char descrip[80],
		const char *backend_name, int no_turbo, int is_pve) {
	const char *model_name =
		!strcmp(BC_MODEL_NAME, "model16chan18cls") ? "mindmap-fast" :
		!strcmp(BC_MODEL_NAME, "mindmap_omni") ? "mindmap-omni" : BC_MODEL_NAME;
	const char *bname = backend_name ? backend_name : "unknown";
	const char *wsha = BC_MODEL_WEIGHTS_SHA8;
	memset(descrip, 0, 80);
	if (is_pve) {
		snprintf(descrip, 80, "brainchop %s %s/%s %s pve",
			BC_VERSION, model_name, wsha, bname);
	} else if (!strcmp(bname, "metal") || !strcmp(bname, "webgpu")) {
		snprintf(descrip, 80, "brainchop %s %s/%s %s %s",
			BC_VERSION, model_name, wsha, bname, no_turbo ? "exact" : "turbo");
	} else if (!strcmp(bname, "cpu")) {
#ifdef __EMSCRIPTEN__
		snprintf(descrip, 80, "brainchop %s %s/%s %s exact",
			BC_VERSION, model_name, wsha, bname);
#else
		snprintf(descrip, 80, "brainchop %s %s/%s %s %s",
			BC_VERSION, model_name, wsha, bname, no_turbo ? "exact" : "turbo");
#endif
	} else {
		snprintf(descrip, 80, "brainchop %s %s/%s %s",
			BC_VERSION, model_name, wsha, bname);
	}
}

static int write_float_image(const nifti_image *reference, const float *values,
		const char *path, const char *backend_name, int no_turbo) {
	nifti_image *image=copy_header(reference);
	if(!image)return 1;
	image->data=(void *)values;
	image->datatype=DT_FLOAT32;
	image->nbyper=4;
	image->scl_slope=1.0;
	image->scl_inter=0.0;
	image->intent_code=NIFTI_INTENT_NONE;
	image->intent_p1=image->intent_p2=image->intent_p3=0.0;
	memset(image->intent_name,0,sizeof(image->intent_name));
	format_provenance_descrip(image->descrip,backend_name,no_turbo,0);
	int failed=nifti_set_filenames(image,path,0,1)||nifti_image_write_status(image);
	image->data=NULL;
	nifti_image_free(image);
	if(failed)fprintf(stderr,"brainchop-core: unable to write %s\n",path);
	return failed;
}

typedef struct {
	const nifti_image *reference;
	const char *output;
	const char *backend_name;
	int no_turbo;
} class_output_context;

static int write_class(int class_index, const float *values, size_t count,
		void *opaque) {
	class_output_context *context=(class_output_context *)opaque;
	if(!context||!context->reference||count!=(size_t)context->reference->nvox)return 1;
	char base[4096],path[4096];
	size_t length=strlen(context->output);
	if(length>=sizeof(base))return 1;
	memcpy(base,context->output,length+1);
	/* Carry the caller's extension over. Forcing .nii here wrote 18 x 67 MB of
	   uncompressed float for model16 from a run whose main output was gzipped. */
	const char *suffix=".nii.gz";
	if(length>=7&&!strcmp(base+length-7,".nii.gz"))base[length-7]=0;
	else if(length>=8&&!strcmp(base+length-8,".nii.zst")){base[length-8]=0;suffix=".nii.zst";}
	else if(length>=4&&!strcmp(base+length-4,".nii")){base[length-4]=0;suffix=".nii";}
	if(snprintf(path,sizeof(path),"%s_c%d%s",base,class_index,suffix)>=(int)sizeof(path))
		return 1;
	if(write_float_image(context->reference,values,path,
			context->backend_name,context->no_turbo))return 1;
	fprintf(stderr,"brainchop :: Saved %s\n",path);
	return 0;
}

static int write_mask(const nifti_image *reference, const float *values,
		const char *path, const char *backend_name, int no_turbo) {
	nifti_image *mask=copy_header(reference);
	if(!mask)return 1;
	unsigned char *data=nii_malloc((size_t)reference->nvox,1);
	if(!data){nifti_image_free(mask);return 1;}
	for(size_t i=0;i<(size_t)reference->nvox;i++)data[i]=values[i]>0.0f?1:0;
	mask->data=data;
	mask->datatype=DT_UINT8;
	mask->nbyper=1;
	mask->scl_slope=1.0;
	mask->scl_inter=0.0;
	mask->cal_min=0.0;
	mask->cal_max=0.0;
	mask->intent_code=NIFTI_INTENT_LABEL;
	mask->intent_p1=mask->intent_p2=mask->intent_p3=0.0;
	memset(mask->intent_name,0,sizeof(mask->intent_name));
	format_provenance_descrip(mask->descrip,backend_name,no_turbo,0);
	int failed=nifti_set_filenames(mask,path,0,1)||nifti_image_write_status(mask);
	nifti_image_free(mask);
	if(failed)fprintf(stderr,"brainchop-core: unable to write %s\n",path);
	else fprintf(stderr,"brainchop :: Saved %s\n",path);
	return failed;
}

#if BC_HAS_PVE
/*
 * One tissue-fraction map.
 *
 * Resliced to the input grid unless --save-conform, exactly as the label path
 * is, so `--pve` obeys the same output-space default as every other mode --
 * with LINEAR interpolation, because a continuous fraction is not a label.
 * Written as uint8 with scl_slope 1/255 so a reader recovers [0, 1]: a
 * deliberate 4x size cut, and 1/255 is finer than the fit's own agreement with
 * the reference.
 */
typedef struct {
	const float *src;
	unsigned char *dst;
	size_t n;
	int chunks;
} quant_frac_ctx;

static void quant_frac_chunk(void *context, int lo, int hi) {
	const quant_frac_ctx *q = (const quant_frac_ctx *)context;
	size_t b0 = (q->n * (size_t)lo) / (size_t)q->chunks;
	size_t b1 = (q->n * (size_t)(hi + 1)) / (size_t)q->chunks;
	const float *src = q->src;
	unsigned char *dst = q->dst;
	for (size_t i = b0; i < b1; i++) {
		float v = src[i];
		if (!(v > 0.0f)) v = 0.0f;
		if (v > 1.0f) v = 1.0f;
		dst[i] = (unsigned char)(v * 255.0f + 0.5f);
	}
}

static int write_fraction(const nifti_image *conformed, const nifti_image *original,
		const float *values, const char *output, const char *tissue,
		int save_conform, const char *backend_name, int no_turbo) {
	char base[4096],path[4096];
	size_t length=strlen(output);
	if(length>=sizeof(base))return 1;
	memcpy(base,output,length+1);
	/* Carry the caller's extension over, as write_class does and for the same
	   reason: forcing .nii here would write uncompressed float from a run whose
	   main output was gzipped. */
	const char *suffix=".nii.gz";
	if(length>=7&&!strcmp(base+length-7,".nii.gz"))base[length-7]=0;
	else if(length>=8&&!strcmp(base+length-8,".nii.zst")){base[length-8]=0;suffix=".nii.zst";}
	else if(length>=4&&!strcmp(base+length-4,".nii")){base[length-4]=0;suffix=".nii";}
	if(snprintf(path,sizeof(path),"%s_%s%s",base,tissue,suffix)>=(int)sizeof(path))
		return 1;

	nifti_image *image=copy_header(conformed);
	if(!image)return 1;
	float *data=nii_malloc((size_t)conformed->nvox,sizeof(*data));
	if(!data){nifti_image_free(image);return 1;}
	memcpy(data,values,(size_t)conformed->nvox*sizeof(*data));
	image->data=data;
	image->datatype=DT_FLOAT32;
	image->nbyper=(int)sizeof(float);
	image->scl_slope=1.0f;
	image->scl_inter=0.0;
	if(!save_conform&&brainchopc_reslice(image,original,1)) {
		fprintf(stderr,"brainchop-core: cannot reslice to the input grid; its "
			"sform is not a usable spatial transform\n");
		nifti_image_free(image);return 1;
	}

	/* Quantise in place, AFTER the reslice: interpolating uint8 codes would
	   round twice. */
	const float *resliced=(const float *)image->data;
	unsigned char *quantised=nii_malloc((size_t)image->nvox,1);
	if(!quantised){nifti_image_free(image);return 1;}
	quant_frac_ctx qctx = { resliced, quantised, (size_t)image->nvox, 32 };
	bc_parallel_for(0, qctx.chunks - 1, 0, quant_frac_chunk, &qctx);
	free(image->data);
	image->data=quantised;
	image->datatype=DT_UINT8;
	image->nbyper=1;
	image->scl_slope=1.0f/255.0f;
	image->scl_inter=0.0;
	image->cal_min=0.0;
	image->cal_max=1.0;
	image->intent_code=NIFTI_INTENT_NONE;
	image->intent_p1=image->intent_p2=image->intent_p3=0.0;
	memset(image->intent_name,0,sizeof(image->intent_name));
	format_provenance_descrip(image->descrip,backend_name,no_turbo,1);
	int failed=nifti_set_filenames(image,path,0,1)||nifti_image_write_status(image);
	nifti_image_free(image);
	if(failed)fprintf(stderr,"brainchop-core: unable to write %s\n",path);
	else fprintf(stderr,"brainchop :: Saved %s\n",path);
	return failed;
}
#endif

/* Treat unusable categorical output as inference failure, so automatic backend
   fallback follows the same policy as allocation/dispatch failures. */
static int segment_checked_session(const bc_backend *backend,
		bc_backend_session *session, const nifti_image *image,
		float *result, const float *weights, const bc_inference_options *options) {
	if (options->tissue_priors_prepared) *options->tissue_priors_prepared = 0;
	int failed = session
		? backend->session_segment(session, image->data, result, options)
		: backend->segment(image->data, result, weights, options);
	if (!failed && !BC_MODEL_OUTPUT_IS_MASK && !options->tissue_planes && !options->class_writer) {
		const size_t dim[3] = {(size_t)image->nx, (size_t)image->ny, (size_t)image->nz};
		failed = bwlabel_validate(result, dim, BC_MODEL_NCLASS);
	}
	/* An empty mask is a failure, not a warning: it is what a GPU stack that
	   silently drops draws returns (SwiftShader, brainchop#78). */
	if (!failed && BC_MODEL_OUTPUT_IS_MASK && !options->class_writer) {
		size_t foreground = 0;
		for (size_t i = 0; i < (size_t)image->nvox && !foreground; i++) foreground = result[i] > 0.0f;
		if (!foreground) {
			fprintf(stderr, "mindgrab: the network found no brain; check the input contrast\n");
			failed = 1;
		}
	}
	return failed;
}

static int segment_checked(const bc_backend *backend, const nifti_image *image,
		float *result, const float *weights, const bc_inference_options *options) {
	return segment_checked_session(backend, NULL, image, result, weights, options);
}

static int run_model_ex(nifti_image *original, int input_datatype,
		int mindgrab_output, const float *weights, const bc_backend *backend,
		int allow_fallback, const bc_cli_options *cli, nifti_image **output,
		int consume_input) {
	*output=NULL;
	int preserve_encoding=mindgrab_output && integer_input(original);
	bc_stage(NULL);
	nifti_image *conformed;
	if (!consume_input || mindgrab_output) {
		conformed=private_float_copy(original);
	} else {
		/* Label and --pve CLI runs never read original->data again (only its
		   header/sform for native-space reslicing). Move the sanitized float
		   buffer directly into conformed to skip a 67.1 MB allocation+copy. */
		conformed=copy_header(original);
		if (conformed) {
			conformed->data=original->data;
			original->data=NULL;
		}
	}
	if (!conformed) return 1;
	if(preserve_encoding && sanitize_input(conformed,input_datatype)) {
		nifti_image_free(conformed);return 1;
	}
	bc_stage("copy");
	int apply_ct=cli->ct;
#if defined(BC_MODEL_IS_MINDMAP_OMNI)
	if(!apply_ct&&brainchopc_is_raw_hu_ct(conformed)) {
		fprintf(stderr,"brainchop-core: detected raw-HU CT input; applying Hounsfield-to-Cormack transform\n");
		apply_ct=1;
	}
#endif
	if(apply_ct&&brainchopc_hounsfield_to_cormack(conformed)) {
		fprintf(stderr,"brainchop-core: CT conversion failed\n");
		nifti_image_free(conformed);return 1;
	}
	if(cli->comply&&brainchopc_comply(conformed)) {
		fprintf(stderr,"brainchop-core: compliance transform failed\n");
		nifti_image_free(conformed);return 1;
	}
	if (brainchopc_conform(conformed)) {
		fprintf(stderr,"brainchop-core: conform failed\n");
		nifti_image_free(conformed);
		return 1;
	}
	bc_stage("conform");
	if (brainchopc_convert(conformed,DT_UINT8)) {
		nifti_image_free(conformed);
		return 1;
	}
	bc_inference_options inference={0};
	inference.force_tuning=cli->tune;
	/* Not the {0} above: 0 is a valid adapter index, -1 is "backend chooses". */
	inference.adapter=cli->adapter;
	inference.no_turbo=cli->no_turbo;
	if(cli->crop) {
		bc_crop_box box;
		if(brainchopc_crop_box(conformed->data,(int)conformed->nx,
				(int)conformed->ny,(int)conformed->nz,cli->crop_percent,&box)||
				box.x_high<box.x_low) {
			fprintf(stderr,"brainchop-core: --crop found no foreground voxels\n");
			nifti_image_free(conformed);return 1;
		}
		inference.roi_enabled=1;
		inference.x_low=box.x_low; inference.x_high=box.x_high;
		inference.y_low=box.y_low; inference.y_high=box.y_high;
		inference.z_low=box.z_low; inference.z_high=box.z_high;
	}
	class_output_context class_context={conformed,cli->output,backend->name,cli->no_turbo};
	if(cli->export_classes) {
		inference.class_writer=write_class;
		inference.class_writer_context=&class_context;
	}
	float *result=nii_malloc((size_t)conformed->nvox,sizeof(*result));
	int failed=!result;
#if BC_HAS_PVE
	float *planes=NULL;
	int priors_prepared=0;
	if(!failed&&cli->pve) {
		planes=nii_malloc((size_t)conformed->nvox*BC_PVE_PLANES,sizeof(*planes));
		if(!planes) {
			fprintf(stderr,"brainchop-core: out of memory (--pve needs about %.1f GB "
				"beyond the network)\n",
				(double)conformed->nvox*BC_PVE_PLANES*sizeof(float)/1e9);
			failed=1;
		}
		inference.tissue_planes=planes;
		inference.tissue_priors_prepared=&priors_prepared;
	}
#endif
	bc_stage("to uint8 + setup");
	const bc_backend *effective_backend=backend;
	/* Retry on CPU only when the backend ran: a host OOM leaves planes NULL. */
	if(!failed) {
		failed=segment_checked(effective_backend,conformed,result,weights,&inference);
		bc_stage("segment (incl GPU)");
		if(failed && allow_fallback && effective_backend!=&bc_cpu_backend) {
			fprintf(stderr,"brainchop-core: %s backend failed; falling back to CPU\n",effective_backend->name);
			effective_backend=&bc_cpu_backend;
			class_context.backend_name=effective_backend->name;
			failed=segment_checked(effective_backend,conformed,result,weights,&inference);
		}
	}
	if (failed) {
#if BC_HAS_PVE
		free(planes);
#endif
		free(result);
		nifti_image_free(conformed);
		return 1;
	}
	size_t dimensions[3]={(size_t)conformed->nx,(size_t)conformed->ny,
		(size_t)conformed->nz};
#if BC_HAS_PVE
	if(cli->pve) {
		float *intensity=bc_accel_normalize_input(conformed->data);
		int pve_failed=!intensity;
		if(!pve_failed&&!priors_prepared)pve_failed=bc_cat_lite_priors(planes,dimensions);
		bc_stage("pve priors");
		/* BRAINCHOPC_PVE_DUMP: the blurred, support-gated priors and the
		   normalized intensity, raw f32, at exactly the boundary cat-lite.js
		   takes as input. Feeding both implementations this file is what
		   tests the port rather than the network in front of it. */
		const char *dump=getenv("BRAINCHOPC_PVE_DUMP");
		if(!pve_failed&&dump&&*dump) {
			FILE *handle=fopen(dump,"wb");
			if(!handle||
					fwrite(planes,sizeof(float),(size_t)conformed->nvox*BC_PVE_PLANES,handle)!=
						(size_t)conformed->nvox*BC_PVE_PLANES||
					fwrite(intensity,sizeof(float),(size_t)conformed->nvox,handle)!=
						(size_t)conformed->nvox) {
				fprintf(stderr,"brainchop-core: unable to write %s\n",dump);
				pve_failed=1;
			}
			/* Checked: a 335 MB write that fails only at flush would
			   otherwise report success and leave a truncated dump, and the
			   gate would blame the port for a full disk. */
			if(handle&&fclose(handle)&&!pve_failed) {
				fprintf(stderr,"brainchop-core: unable to flush %s\n",dump);
				pve_failed=1;
			}
			if(!pve_failed)fprintf(stderr,"brainchop :: Dumped priors to %s\n",dump);
		}
		if(!pve_failed)pve_failed=bc_cat_lite_fit(planes,intensity,dimensions);
		bc_stage("pve fit");
		free(intensity);
		static const char *const tissue[3]={"gm","wm","csf"};
		for(int i=0;i<3&&!pve_failed;i++)
			pve_failed=write_fraction(conformed,original,
				planes+(size_t)i*conformed->nvox,cli->output,tissue[i],
				cli->save_conform,effective_backend->name,cli->no_turbo);
		/* brain = GM + WM combined continuous tissue fraction map, summed in place. */
		for(size_t v=0;v<(size_t)conformed->nvox&&!pve_failed;v++)
			planes[v]+=planes[(size_t)conformed->nvox+v];
		if(!pve_failed)
			pve_failed=write_fraction(conformed,original,planes,cli->output,
				"brain",cli->save_conform,effective_backend->name,cli->no_turbo);
		bc_stage("pve write");
		free(planes);free(result);nifti_image_free(conformed);
		return pve_failed;
	}
#endif
	/* Optional raw label capture lets the independent browser implementation
	   validate cleanup on exactly the same network output. */
	const char *label_dump=getenv("BRAINCHOPC_LABEL_DUMP");
	if(label_dump&&*label_dump) {
		FILE *handle=fopen(label_dump,"wb");
		int error=!handle;
		if(handle) {
			error=fwrite(result,sizeof(float),(size_t)conformed->nvox,handle)!=
				(size_t)conformed->nvox;
			if(fclose(handle))error=1;
		}
		if(error) {
			fprintf(stderr,"brainchop-core: unable to write %s\n",label_dump);
			free(result);nifti_image_free(conformed);return 1;
		}
	}
	int cleanup_failed;
#if defined(BC_MODEL_IS_MINDMAP) || defined(BC_MODEL_IS_MINDMAP_OMNI) || defined(BC_MODEL_IS_MODEL16CHAN18CLS)
	cleanup_failed=cli->legacy_cleanup ? bwlabel_largest(result,dimensions,0,26) :
		bwlabel_cleanup18(result,dimensions);
#elif defined(BC_MODEL_IS_MINDSNAP)
	cleanup_failed=cli->legacy_cleanup ? bwlabel_largest(result,dimensions,0,26) :
		bwlabel_cleanup104(result,dimensions);
#else
	cleanup_failed=bwlabel_largest(result,dimensions,BC_MODEL_OUTPUT_IS_MASK,26);
#endif
	if(cleanup_failed) {
		free(result);nifti_image_free(conformed);return 1;
	}
	if(mindgrab_output&&cli->border_mm>0&&
			brainchopc_grow_mask(result,(int)conformed->nx,(int)conformed->ny,
				(int)conformed->nz,(float)conformed->dx,(float)conformed->dy,
				(float)conformed->dz,(float)cli->border_mm)) {
		fprintf(stderr,"brainchop-core: unable to grow mask border\n");
		free(result);nifti_image_free(conformed);return 1;
	}
	bc_stage("bwlabel + border");
	free(conformed->data);
	conformed->data=result; conformed->datatype=DT_FLOAT32; conformed->nbyper=4;
	if(mindgrab_output) {
		if(brainchopc_reslice(conformed,original,0)) {
			fprintf(stderr,"brainchop-core: cannot reslice to the input grid; its "
				"sform is not a usable spatial transform\n");
			nifti_image_free(conformed);return 1;
		}
		float *resliced=conformed->data;
		if(cli->mask_output&&write_mask(original,resliced,cli->mask_output,
				effective_backend->name,cli->no_turbo)) {
			nifti_image_free(conformed);return 1;
		}
		if(preserve_encoding) {
			mask_integer_input(original,resliced);
		} else {
			float *img=original->data;
			float mn=INFINITY;
			for(size_t i=0;i<(size_t)original->nvox;i++)mn=fminf(mn,img[i]);
			for(size_t i=0;i<(size_t)original->nvox;i++)
				if(resliced[i]<=0.0f)img[i]=mn;
		}
		nifti_image_free(conformed);
		if(!preserve_encoding && brainchopc_convert(original,input_datatype))return 1;
		bc_stage("reslice + mask");
		format_provenance_descrip(original->descrip,effective_backend->name,cli->no_turbo,0);
		*output=original;
		return 0;
	}

	/*
	 * Label models write their output in the INPUT image's own space by
	 * default, matching what a caller almost always wants: a label map aligned
	 * to the image they supplied. --save-conform keeps the conformed 256^3
	 * volume instead. This inverts the older behaviour, where conformed was the
	 * default and --inverse-conform opted into the input grid.
	 */
	conformed->intent_code=NIFTI_INTENT_LABEL;
	conformed->intent_p1=conformed->intent_p2=conformed->intent_p3=0.0;
	memset(conformed->intent_name,0,sizeof(conformed->intent_name));
	if(!cli->save_conform&&brainchopc_reslice(conformed,original,BC_RESAMPLE_LABELS)) {
		fprintf(stderr,"brainchop-core: cannot reslice to the input grid; its "
			"sform is not a usable spatial transform\n");
		nifti_image_free(conformed);return 1;
	}
	if(brainchopc_convert(conformed,DT_UINT8)) {
		nifti_image_free(conformed);return 1;
	}
	bc_stage("reslice + convert");
	format_provenance_descrip(conformed->descrip,effective_backend->name,cli->no_turbo,0);
	*output=conformed;
	return 0;
}

static int has_suffix_ci(const char *path, const char *suffix) {
	size_t plen = strlen(path), slen = strlen(suffix);
	if (plen < slen) return 0;
	const char *tail = path + (plen - slen);
	for (size_t i = 0; i < slen; i++) {
		if (tolower((unsigned char)tail[i]) != tolower((unsigned char)suffix[i]))
			return 0;
	}
	return 1;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static inline int run_model(nifti_image *original, int input_datatype,
		int mindgrab_output, const float *weights, const bc_backend *backend,
		int allow_fallback, const bc_cli_options *cli, nifti_image **output) {
	return run_model_ex(original, input_datatype, mindgrab_output, weights,
		backend, allow_fallback, cli, output, 0);
}

static char *bc_strdup(const char *s) {
	if (!s) return NULL;
	size_t n = strlen(s) + 1;
	char *copy = (char *)malloc(n);
	if (copy) memcpy(copy, s, n);
	return copy;
}

static const char *public_model_name(void) {
	return !strcmp(BC_MODEL_NAME, "model16chan18cls") ? "mindmap-fast" : BC_MODEL_NAME;
}

typedef struct {
	char *input;
	char *output;
	char *mask_output;
	int index;
} bc_batch_job;

static void bc_batch_jobs_free(bc_batch_job *jobs, int count) {
	if (!jobs) return;
	for (int i = 0; i < count; i++) {
		free(jobs[i].input);
		free(jobs[i].output);
		free(jobs[i].mask_output);
	}
	free(jobs);
}

static char *derive_batch_output(const char *input_path, const char *output_dir, int index1) {
	const char *base = input_path;
	const char *slash = strrchr(input_path, '/');
#ifdef _WIN32
	const char *bslash = strrchr(input_path, '\\');
	if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
	if (slash) base = slash + 1;
	size_t blen = strlen(base);
	if (blen >= 7 && !strcmp(base + blen - 7, ".nii.gz")) blen -= 7;
	else if (blen >= 8 && !strcmp(base + blen - 8, ".nii.zst")) blen -= 8;
	else if (blen >= 4 && !strcmp(base + blen - 4, ".nii")) blen -= 4;
	const char *mname = public_model_name();
	size_t dlen = output_dir ? strlen(output_dir) : 0;
	while (dlen > 1 && (output_dir[dlen - 1] == '/'
#ifdef _WIN32
			|| output_dir[dlen - 1] == '\\'
#endif
			))
		dlen--;
	size_t cap = dlen + 1 + blen + 1 + strlen(mname) + 32;
	char *out = (char *)malloc(cap);
	if (!out) return NULL;
	if (dlen > 0) {
		int sep = output_dir[dlen - 1] != '/'
#ifdef _WIN32
			&& output_dir[dlen - 1] != '\\'
#endif
			;
		snprintf(out, cap, "%.*s%s%.*s_%s_%d.nii.gz",
			(int)dlen, output_dir, sep ? "/" : "", (int)blen, base, mname, index1);
	} else {
		snprintf(out, cap, "%.*s_%s_%d.nii.gz", (int)blen, base, mname, index1);
	}
	return out;
}

static size_t nifti_stem_len(const char *path) {
	size_t len = strlen(path);
	if (len >= 7 && !strcmp(path + len - 7, ".nii.gz")) return len - 7;
	if (len >= 8 && !strcmp(path + len - 8, ".nii.zst")) return len - 8;
	if (len >= 4 && !strcmp(path + len - 4, ".nii")) return len - 4;
	return len;
}

/* Is path one of the <stem>_<name><ext> files --export-classes (cN) or --pve
   (tissue fractions) write beside output? Mirrors write_class/write_fraction. */
static int is_output_sibling(const char *output, const char *path, int classes, int pve) {
	size_t stem = nifti_stem_len(output);
	if (strncmp(output, path, stem) || path[stem] != '_') return 0;
	const char *name = path + stem + 1, *ext = output[stem] ? output + stem : ".nii.gz";
	size_t n = strlen(name), e = strlen(ext);
	if (n <= e || strcmp(name + n - e, ext)) return 0;
	n -= e;
	if (classes && n > 1 && name[0] == 'c' && strspn(name + 1, "0123456789") >= n - 1)
		return 1;
	static const char *const tissue[4] = { "gm", "wm", "csf", "brain" };
	for (int i = 0; pve && i < 4; i++)
		if (strlen(tissue[i]) == n && !strncmp(name, tissue[i], n)) return 1;
	return 0;
}

static char *derive_batch_mask(const char *output_path) {
	size_t stem = nifti_stem_len(output_path);
	const char *suffix = output_path[stem] ? output_path + stem : ".nii.gz";
	size_t cap = stem + 5 + strlen(suffix) + 1;
	char *mask = (char *)malloc(cap);
	if (!mask) return NULL;
	snprintf(mask, cap, "%.*s_mask%s", (int)stem, output_path, suffix);
	return mask;
}

static int read_manifest_line(FILE *fp, char **buf, size_t *cap, size_t *out_len) {
	size_t len = 0;
	int ch;
	while ((ch = fgetc(fp)) != EOF) {
		if (len + 2 > *cap) {
			size_t ncap = *cap ? *cap * 2 : 512;
			char *nb = (char *)realloc(*buf, ncap);
			if (!nb) return -1;
			*buf = nb;
			*cap = ncap;
		}
		if (ch == '\n') break;
		(*buf)[len++] = (char)ch;
	}
	if (ch == EOF && ferror(fp)) return -1;
	if (ch == EOF && len == 0) return 0;
	while (len > 0 && (*buf)[len - 1] == '\r') len--;
	if (*buf) (*buf)[len] = '\0';
	*out_len = len;
	return 1;
}

static int append_batch_job(bc_batch_job **jobs, int *count, int *cap,
		const char *in_path, char *out_path, char *mask_path) {
	if (*count >= *cap) {
		int ncap = *cap ? *cap * 2 : 16;
		bc_batch_job *nj = (bc_batch_job *)realloc(*jobs, (size_t)ncap * sizeof(*nj));
		if (!nj) { free(out_path); free(mask_path); return 1; }
		*jobs = nj;
		*cap = ncap;
	}
	char *in_dup = bc_strdup(in_path);
	if (!in_dup || !out_path) {
		free(in_dup); free(out_path); free(mask_path);
		return 1;
	}
	bc_batch_job *j = &(*jobs)[*count];
	j->input = in_dup;
	j->output = out_path;
	j->mask_output = mask_path;
	j->index = *count;
	(*count)++;
	return 0;
}

static const char *undot(const char *path) {
	while (path[0] == '.' && path[1] == '/') path += 2;
	return path;
}

/* Does writing dst (plus its class/tissue maps when it is a primary output) write path? */
static int writes_path(const char *dst, int is_output, const char *path, int classes, int pve) {
	dst = undot(dst);
	path = undot(path);
	return !strcmp(dst, path) || (is_output && is_output_sibling(dst, path, classes, pve));
}

static const char *batch_job_dest(const bc_batch_job *jobs, int t) {
	return t & 1 ? jobs[t / 2].mask_output : jobs[t / 2].output;
}

/* Returns 0 on success, 2 on CLI/manifest usage error, 1 on OOM/I/O error. */
static int load_batch_jobs(const bc_cli_options *cli, bc_batch_job **out_jobs, int *out_count) {
	*out_jobs = NULL;
	*out_count = 0;
	if (cli->output_dir) {
		struct stat st;
		if (stat(cli->output_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
			fprintf(stderr, "brainchop: --output-dir '%s' does not exist or is not a directory\n",
				cli->output_dir);
			return 2;
		}
	}
	bc_batch_job *jobs = NULL;
	int count = 0, cap = 0;
	if (cli->batch_manifest) {
		int from_stdin = !strcmp(cli->batch_manifest, "-");
		FILE *fp = from_stdin ? stdin : fopen(cli->batch_manifest, "r");
		if (!fp) {
			fprintf(stderr, "brainchop: unable to open batch manifest '%s'\n",
				cli->batch_manifest);
			return 1;
		}
		char *line = NULL;
		size_t lcap = 0, llen = 0, lineno = 0;
		int status = 0;
		int rd;
		while ((rd = read_manifest_line(fp, &line, &lcap, &llen)) > 0) {
			lineno++;
			const char *p = line;
			while (*p == ' ' || *p == '\t') p++;
			if (*p == '\0' || *p == '#') continue;
			char *tab1 = strchr(line, '\t');
			char *in_col = line;
			char *out_col = NULL;
			char *mask_col = NULL;
			if (tab1) {
				*tab1 = '\0';
				out_col = tab1 + 1;
				char *tab2 = strchr(out_col, '\t');
				if (tab2) {
					*tab2 = '\0';
					mask_col = tab2 + 1;
					if (strchr(mask_col, '\t')) {
						fprintf(stderr, "brainchop: batch manifest line %zu has too many tab-separated columns (expected at most 3)\n",
							lineno);
						status = 2;
						break;
					}
				}
			}
			if (!in_col[0]) {
				fprintf(stderr, "brainchop: batch manifest line %zu has an empty input path\n",
					lineno);
				status = 2;
				break;
			}
			char *out_path = NULL;
			if (out_col && out_col[0]) {
				out_path = bc_strdup(out_col);
			} else if (cli->output_dir) {
				out_path = derive_batch_output(in_col, cli->output_dir, count + 1);
			} else {
				fprintf(stderr, "brainchop: batch manifest line %zu has no output path; "
					"use '<input>\\t<output>' or pass --output-dir\n", lineno);
				status = 2;
				break;
			}
			char *mask_path = NULL;
			if (mask_col && mask_col[0]) {
#if !BC_SUPPORTS_MASK
				fprintf(stderr, "brainchop: batch manifest line %zu specifies a mask path, "
					"which applies only to mindgrab\n", lineno);
				free(out_path);
				status = 2;
				break;
#else
				mask_path = bc_strdup(mask_col);
				if (!mask_path) { free(out_path); status = 1; break; }
#endif
			} else if (cli->mask_output) {
				mask_path = derive_batch_mask(out_path);
				if (!mask_path) { free(out_path); status = 1; break; }
			}
			if (append_batch_job(&jobs, &count, &cap, in_col, out_path, mask_path)) {
				status = 1;
				break;
			}
		}
		free(line);
		if (!from_stdin) fclose(fp);
		if (rd < 0) {
			fprintf(stderr, "brainchop: unable to read batch manifest '%s'\n",
				cli->batch_manifest);
			status = 1;
		}
		if (status) { bc_batch_jobs_free(jobs, count); return status; }
		if (count == 0) {
			fprintf(stderr, "brainchop: batch manifest contains no inputs\n");
			bc_batch_jobs_free(jobs, count);
			return 2;
		}
	} else {
		for (int i = 0; i < cli->input_count; i++) {
			char *out_path = (cli->input_count == 1 && !cli->output_dir)
				? bc_strdup(cli->output)
				: derive_batch_output(cli->inputs[i], cli->output_dir, i + 1);
			char *mask_path = NULL;
			if (cli->mask_output) {
				mask_path = derive_batch_mask(out_path);
				if (!mask_path) {
					free(out_path);
					bc_batch_jobs_free(jobs, count);
					return 1;
				}
			}
			if (append_batch_job(&jobs, &count, &cap, cli->inputs[i], out_path, mask_path)) {
				bc_batch_jobs_free(jobs, count);
				return 1;
			}
		}
	}
#if BC_HAS_PVE
	int pve = cli->pve;
#else
	int pve = 0;
#endif
	/* ponytail: O(n^2) literal compare after stripping ./; a/../a or symlinks slip through. */
	for (int t = 0; t < 2 * count; t++) {
		const char *dst = batch_job_dest(jobs, t);
		if (!dst) continue;
		const char *clash = NULL;
		/* Own input is read before its outputs are written; another scan's is not. */
		for (int k = 0; k < count && !clash; k++)
			if (k != t / 2 && writes_path(dst, !(t & 1), jobs[k].input,
					cli->export_classes, pve))
				clash = "another scan's input";
		for (int u = t + 1; u < 2 * count && !clash; u++) {
			const char *other = batch_job_dest(jobs, u);
			if (other && (writes_path(dst, !(t & 1), other, cli->export_classes, pve) ||
					writes_path(other, !(u & 1), dst, cli->export_classes, pve)))
				clash = "another output";
		}
		if (clash) {
			fprintf(stderr, "brainchop: batch scan %d writes '%s' (or a class/tissue "
				"map beside it), which is also %s\n", t / 2 + 1, dst, clash);
			bc_batch_jobs_free(jobs, count);
			return 2;
		}
	}
	*out_jobs = jobs;
	*out_count = count;
	return 0;
}

typedef struct {
	const bc_batch_job *job;
	nifti_image *original;
	nifti_image *conformed;
	float *result;
#if BC_HAS_PVE
	float *planes;
	int priors_prepared;
#endif
	int input_datatype;
	int preserve_encoding;
	int roi_enabled;
	bc_crop_box crop_box;
	const char *effective_backend_name;
	int failed;
	double prep_ms;
	double infer_ms;
	double post_ms;
} bc_scan_item;

static void bc_scan_item_free(bc_scan_item *item) {
	if (!item) return;
#if BC_HAS_PVE
	free(item->planes);
	item->planes = NULL;
#endif
	free(item->result);
	item->result = NULL;
	if (item->conformed) {
		nifti_image_free(item->conformed);
		item->conformed = NULL;
	}
	if (item->original) {
		nifti_image_free(item->original);
		item->original = NULL;
	}
}

static int check_supported_input_suffix(const char *path) {
	if (has_suffix_ci(path, ".mgz") || has_suffix_ci(path, ".mgh")) {
		fprintf(stderr, "brainchop-core: unsupported format '%s' (FreeSurfer MGZ/MGH); "
			"CLI reads NIfTI-1 (.nii, .nii.gz, .nii.zst). Convert with: "
			"mri_convert input.mgz input.nii.gz\n", path);
		return 1;
	}
	if (has_suffix_ci(path, ".dcm") || has_suffix_ci(path, ".nrrd") ||
			has_suffix_ci(path, ".nhdr") || has_suffix_ci(path, ".mha") ||
			has_suffix_ci(path, ".mhd")) {
		fprintf(stderr, "brainchop-core: unsupported format '%s'; "
			"CLI reads NIfTI-1 (.nii, .nii.gz, .nii.zst) -- convert to NIfTI first\n",
			path);
		return 1;
	}
	return 0;
}

/* Stage 1 (host prefetch): read, validate, sanitize, conform, convert to uint8. */
static int bc_scan_prepare(bc_scan_item *item, const bc_batch_job *job,
		const bc_cli_options *cli, int mindgrab_output) {
	double t0 = bc_now_ms();
	memset(item, 0, sizeof(*item));
	item->job = job;
	if (check_supported_input_suffix(job->input)) {
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	nifti_image *nim = nifti_image_read(job->input, 1);
	if (!nim) {
		fprintf(stderr, "brainchop-core: unable to read %s\n", job->input);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (nim->nx < 1 || nim->ny < 1 || nim->nz < 1 ||
			nim->nvox != nim->nx * nim->ny * nim->nz) {
		if (nim->ndim >= 4 && nim->nt > 1) {
			fprintf(stderr, "brainchop-core: input is 4D (%lldx%lldx%lldx%lld); "
				"BrainChop expects a single 3D scalar volume (extract one 3D frame first)\n",
				(long long)nim->nx, (long long)nim->ny, (long long)nim->nz, (long long)nim->nt);
		} else {
			fprintf(stderr, "brainchop-core: input must be a scalar 3D image "
				"(got %lldD, dims %lldx%lldx%lld, nvox=%lld)\n",
				(long long)nim->ndim, (long long)nim->nx, (long long)nim->ny,
				(long long)nim->nz, (long long)nim->nvox);
		}
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	int input_datatype = nim->datatype;
	int preserve_encoding = mindgrab_output && integer_input(nim);
	if (!preserve_encoding &&
			(brainchopc_convert(nim, DT_FLOAT32) || sanitize_input(nim, input_datatype))) {
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	nifti_image *conformed;
	if (mindgrab_output) {
		conformed = private_float_copy(nim);
	} else {
		conformed = copy_header(nim);
		if (conformed) {
			conformed->data = nim->data;
			nim->data = NULL;
		}
	}
	if (!conformed) {
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (preserve_encoding && sanitize_input(conformed, input_datatype)) {
		nifti_image_free(conformed);
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (cli->ct && brainchopc_hounsfield_to_cormack(conformed)) {
		fprintf(stderr, "brainchop-core: CT conversion failed\n");
		nifti_image_free(conformed);
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (cli->comply && brainchopc_comply(conformed)) {
		fprintf(stderr, "brainchop-core: compliance transform failed\n");
		nifti_image_free(conformed);
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (brainchopc_conform(conformed)) {
		fprintf(stderr, "brainchop-core: conform failed\n");
		nifti_image_free(conformed);
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (brainchopc_convert(conformed, DT_UINT8)) {
		nifti_image_free(conformed);
		nifti_image_free(nim);
		item->failed = 1;
		item->prep_ms = bc_now_ms() - t0;
		return 1;
	}
	if (cli->crop) {
		if (brainchopc_crop_box(conformed->data, (int)conformed->nx,
				(int)conformed->ny, (int)conformed->nz, cli->crop_percent, &item->crop_box) ||
				item->crop_box.x_high < item->crop_box.x_low) {
			fprintf(stderr, "brainchop-core: --crop found no foreground voxels\n");
			nifti_image_free(conformed);
			nifti_image_free(nim);
			item->failed = 1;
			item->prep_ms = bc_now_ms() - t0;
			return 1;
		}
		item->roi_enabled = 1;
	}
	item->original = nim;
	item->conformed = conformed;
	item->input_datatype = input_datatype;
	item->preserve_encoding = preserve_encoding;
	item->prep_ms = bc_now_ms() - t0;
	return 0;
}

/* Stage 2 (main/GPU thread): run model inference on a persistent session. */
static int bc_scan_infer(bc_scan_item *item, const float *weights,
		const bc_backend *backend, bc_backend_session *session,
		bc_backend_session **cpu_fallback_session, int allow_fallback,
		const bc_cli_options *cli) {
	double t0 = bc_now_ms();
	bc_inference_options inference = {0};
	inference.force_tuning = cli->tune;
	inference.adapter = cli->adapter;
	inference.no_turbo = cli->no_turbo;
	if (item->roi_enabled) {
		inference.roi_enabled = 1;
		inference.x_low = item->crop_box.x_low; inference.x_high = item->crop_box.x_high;
		inference.y_low = item->crop_box.y_low; inference.y_high = item->crop_box.y_high;
		inference.z_low = item->crop_box.z_low; inference.z_high = item->crop_box.z_high;
	}
	class_output_context class_context = {
		item->conformed, item->job->output, backend->name, cli->no_turbo
	};
	if (cli->export_classes) {
		inference.class_writer = write_class;
		inference.class_writer_context = &class_context;
	}
	item->result = (float *)nii_malloc((size_t)item->conformed->nvox, sizeof(*item->result));
	int failed = !item->result;
#if BC_HAS_PVE
	item->priors_prepared = 0;
	if (!failed && cli->pve) {
		inference.pve_mode = 1;
		item->planes = (float *)nii_malloc((size_t)item->conformed->nvox * BC_PVE_PLANES,
			sizeof(*item->planes));
		if (!item->planes) {
			fprintf(stderr, "brainchop-core: out of memory (--pve needs about %.1f GB "
				"beyond the network)\n",
				(double)item->conformed->nvox * BC_PVE_PLANES * sizeof(float) / 1e9);
			failed = 1;
		}
		inference.tissue_planes = item->planes;
		inference.tissue_priors_prepared = &item->priors_prepared;
	}
#endif
	const bc_backend *effective_backend = backend;
	/* Retry on CPU only when the backend ran: a host OOM leaves planes NULL. */
	if (!failed) {
		failed = segment_checked_session(effective_backend, session, item->conformed,
			item->result, weights, &inference);
		if (failed && allow_fallback && effective_backend != &bc_cpu_backend) {
			fprintf(stderr, "brainchop-core: %s backend failed; falling back to CPU\n",
				effective_backend->name);
			effective_backend = &bc_cpu_backend;
			class_context.backend_name = effective_backend->name;
			if (cpu_fallback_session && !*cpu_fallback_session && bc_cpu_backend.session_create)
				*cpu_fallback_session = bc_cpu_backend.session_create(weights, &inference);
			failed = segment_checked_session(effective_backend,
				cpu_fallback_session ? *cpu_fallback_session : NULL,
				item->conformed, item->result, weights, &inference);
		}
	}
	item->effective_backend_name = effective_backend->name;
	item->infer_ms = bc_now_ms() - t0;
	if (failed) {
		bc_scan_item_free(item);
		item->failed = 1;
		return 1;
	}
	return 0;
}

/* Stage 3 (writeback thread): bwlabel/pve-fit, native reslice, NIfTI write & free. */
static int bc_scan_finish(bc_scan_item *item, const bc_cli_options *cli,
		int mindgrab_output) {
	double t0 = bc_now_ms();
	nifti_image *conformed = item->conformed;
	nifti_image *original = item->original;
	float *result = item->result;
	size_t dimensions[3] = {
		(size_t)conformed->nx, (size_t)conformed->ny, (size_t)conformed->nz
	};
#if BC_HAS_PVE
	if (cli->pve) {
		float *planes = item->planes;
		float *intensity = bc_accel_normalize_input(conformed->data);
		int pve_failed = !intensity;
		if (!pve_failed && !item->priors_prepared)
			pve_failed = bc_cat_lite_priors(planes, dimensions);
		const char *dump = getenv("BRAINCHOPC_PVE_DUMP");
		if (!pve_failed && dump && *dump) {
			FILE *handle = fopen(dump, "wb");
			if (!handle ||
					fwrite(planes, sizeof(float), (size_t)conformed->nvox * BC_PVE_PLANES, handle) !=
						(size_t)conformed->nvox * BC_PVE_PLANES ||
					fwrite(intensity, sizeof(float), (size_t)conformed->nvox, handle) !=
						(size_t)conformed->nvox) {
				fprintf(stderr, "brainchop-core: unable to write %s\n", dump);
				pve_failed = 1;
			}
			if (handle && fclose(handle) && !pve_failed) {
				fprintf(stderr, "brainchop-core: unable to flush %s\n", dump);
				pve_failed = 1;
			}
			if (!pve_failed) fprintf(stderr, "brainchop :: Dumped priors to %s\n", dump);
		}
		if (!pve_failed) pve_failed = bc_cat_lite_fit(planes, intensity, dimensions);
		free(intensity);
		static const char *const tissue[3] = {"gm", "wm", "csf"};
		for (int i = 0; i < 3 && !pve_failed; i++)
			pve_failed = write_fraction(conformed, original,
				planes + (size_t)i * conformed->nvox, item->job->output, tissue[i],
				cli->save_conform, item->effective_backend_name, cli->no_turbo);
		for (size_t v = 0; v < (size_t)conformed->nvox && !pve_failed; v++)
			planes[v] += planes[(size_t)conformed->nvox + v];
		if (!pve_failed)
			pve_failed = write_fraction(conformed, original, planes, item->job->output,
				"brain", cli->save_conform, item->effective_backend_name, cli->no_turbo);
		bc_scan_item_free(item);
		item->post_ms = bc_now_ms() - t0;
		return pve_failed;
	}
#endif
	const char *label_dump = getenv("BRAINCHOPC_LABEL_DUMP");
	if (label_dump && *label_dump) {
		FILE *handle = fopen(label_dump, "wb");
		int error = !handle;
		if (handle) {
			error = fwrite(result, sizeof(float), (size_t)conformed->nvox, handle) !=
				(size_t)conformed->nvox;
			if (fclose(handle)) error = 1;
		}
		if (error) {
			fprintf(stderr, "brainchop-core: unable to write %s\n", label_dump);
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
	}
	int cleanup_failed;
#if defined(BC_MODEL_IS_MINDMAP) || defined(BC_MODEL_IS_MODEL16CHAN18CLS)
	cleanup_failed = cli->legacy_cleanup ? bwlabel_largest(result, dimensions, 0, 26) :
		bwlabel_cleanup18(result, dimensions);
#elif defined(BC_MODEL_IS_MINDSNAP)
	cleanup_failed = cli->legacy_cleanup ? bwlabel_largest(result, dimensions, 0, 26) :
		bwlabel_cleanup104(result, dimensions);
#else
	cleanup_failed = bwlabel_largest(result, dimensions, BC_MODEL_OUTPUT_IS_MASK, 26);
#endif
	if (cleanup_failed) {
		bc_scan_item_free(item);
		item->post_ms = bc_now_ms() - t0;
		return 1;
	}
	if (mindgrab_output && cli->border_mm > 0 &&
			brainchopc_grow_mask(result, (int)conformed->nx, (int)conformed->ny,
				(int)conformed->nz, (float)conformed->dx, (float)conformed->dy,
				(float)conformed->dz, (float)cli->border_mm)) {
		fprintf(stderr, "brainchop-core: unable to grow mask border\n");
		bc_scan_item_free(item);
		item->post_ms = bc_now_ms() - t0;
		return 1;
	}
	free(conformed->data);
	conformed->data = result;
	item->result = NULL;
	conformed->datatype = DT_FLOAT32;
	conformed->nbyper = 4;

	nifti_image *to_write = NULL;
	if (mindgrab_output) {
		if (brainchopc_reslice(conformed, original, 0)) {
			fprintf(stderr, "brainchop-core: cannot reslice to the input grid; its "
				"sform is not a usable spatial transform\n");
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
		float *resliced = (float *)conformed->data;
		if (item->job->mask_output && write_mask(original, resliced, item->job->mask_output,
				item->effective_backend_name, cli->no_turbo)) {
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
		if (item->preserve_encoding) {
			mask_integer_input(original, resliced);
		} else {
			float *img = (float *)original->data;
			float mn = INFINITY;
			for (size_t i = 0; i < (size_t)original->nvox; i++) mn = fminf(mn, img[i]);
			for (size_t i = 0; i < (size_t)original->nvox; i++)
				if (resliced[i] <= 0.0f) img[i] = mn;
		}
		nifti_image_free(conformed);
		item->conformed = NULL;
		if (!item->preserve_encoding && brainchopc_convert(original, item->input_datatype)) {
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
		format_provenance_descrip(original->descrip, item->effective_backend_name, cli->no_turbo, 0);
		to_write = original;
	} else {
		conformed->intent_code = NIFTI_INTENT_LABEL;
		conformed->intent_p1 = conformed->intent_p2 = conformed->intent_p3 = 0.0;
		memset(conformed->intent_name, 0, sizeof(conformed->intent_name));
		if (!cli->save_conform && brainchopc_reslice(conformed, original, BC_RESAMPLE_LABELS)) {
			fprintf(stderr, "brainchop-core: cannot reslice to the input grid; its "
				"sform is not a usable spatial transform\n");
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
		if (brainchopc_convert(conformed, DT_UINT8)) {
			bc_scan_item_free(item);
			item->post_ms = bc_now_ms() - t0;
			return 1;
		}
		format_provenance_descrip(conformed->descrip, item->effective_backend_name, cli->no_turbo, 0);
		to_write = conformed;
	}
	int write_failed = nifti_set_filenames(to_write, item->job->output, 0, 1) ||
		nifti_image_write_status(to_write);
	if (write_failed)
		fprintf(stderr, "brainchop-core: unable to write %s\n", item->job->output);
	else
		fprintf(stderr, "brainchop :: Saved %s\n", item->job->output);
	bc_scan_item_free(item);
	item->post_ms = bc_now_ms() - t0;
	return write_failed;
}

#ifdef BC_THREADS
typedef struct {
	pthread_mutex_t mu;
	pthread_cond_t cv;
	int pre_has_item;
	int pre_eof;
	bc_scan_item pre_item;
	int wb_busy;
	int wb_has_item;
	int wb_eof;
	bc_scan_item wb_item;
	int abort;
	int failed_count;
	int succeeded_count;
	double sum_prep_ms;
	double sum_post_ms;
	const bc_batch_job *jobs;
	int job_count;
	const bc_cli_options *cli;
	int mindgrab_output;
} bc_pipeline;

static void *bc_prefetch_worker(void *arg) {
	bc_pipeline *p = (bc_pipeline *)arg;
	for (int i = 0; i < p->job_count; i++) {
		pthread_mutex_lock(&p->mu);
		while (p->pre_has_item && !p->abort)
			pthread_cond_wait(&p->cv, &p->mu);
		if (p->abort) {
			pthread_mutex_unlock(&p->mu);
			break;
		}
		pthread_mutex_unlock(&p->mu);

		bc_scan_item item;
		bc_scan_prepare(&item, &p->jobs[i], p->cli, p->mindgrab_output);

		pthread_mutex_lock(&p->mu);
		if (p->abort) {
			pthread_mutex_unlock(&p->mu);
			bc_scan_item_free(&item);
			break;
		}
		p->sum_prep_ms += item.prep_ms;
		p->pre_item = item;
		p->pre_has_item = 1;
		pthread_cond_broadcast(&p->cv);
		int stop_now = item.failed && !p->cli->continue_on_error;
		pthread_mutex_unlock(&p->mu);
		if (stop_now) break;
	}
	pthread_mutex_lock(&p->mu);
	p->pre_eof = 1;
	pthread_cond_broadcast(&p->cv);
	pthread_mutex_unlock(&p->mu);
	return NULL;
}

static void *bc_writeback_worker(void *arg) {
	bc_pipeline *p = (bc_pipeline *)arg;
	for (;;) {
		pthread_mutex_lock(&p->mu);
		while (!p->wb_has_item && !p->wb_eof)
			pthread_cond_wait(&p->cv, &p->mu);
		if (!p->wb_has_item && p->wb_eof) {
			pthread_mutex_unlock(&p->mu);
			break;
		}
		bc_scan_item item = p->wb_item;
		memset(&p->wb_item, 0, sizeof(p->wb_item));
		p->wb_has_item = 0;
		pthread_mutex_unlock(&p->mu);

		int err = bc_scan_finish(&item, p->cli, p->mindgrab_output);

		pthread_mutex_lock(&p->mu);
		p->sum_post_ms += item.post_ms;
		if (err) {
			p->failed_count++;
			if (!p->cli->continue_on_error) p->abort = 1;
		} else {
			p->succeeded_count++;
		}
		p->wb_busy = 0;
		pthread_cond_broadcast(&p->cv);
		pthread_mutex_unlock(&p->mu);
	}
	return NULL;
}

static int run_batch_pipelined(const bc_batch_job *jobs, int job_count,
		const float *weights, const bc_backend *backend, bc_backend_session *session,
		bc_backend_session **cpu_fallback_session, int allow_fallback,
		const bc_cli_options *cli, int mindgrab_output, double init_ms) {
	double wall0 = bc_now_ms();
	double sum_infer_ms = 0.0;
	/* Ensure the shared worker pool and profiling flag are initialized before
	   spawning pipeline threads. */
	(void)bc_threads_count();
	(void)bc_profiling();

	bc_pipeline pipe;
	memset(&pipe, 0, sizeof(pipe));
	pthread_mutex_init(&pipe.mu, NULL);
	pthread_cond_init(&pipe.cv, NULL);
	pipe.jobs = jobs;
	pipe.job_count = job_count;
	pipe.cli = cli;
	pipe.mindgrab_output = mindgrab_output;

	pthread_t pre_tid, wb_tid;
	int pre_started = pthread_create(&pre_tid, NULL, bc_prefetch_worker, &pipe) == 0;
	int wb_started = pre_started &&
		pthread_create(&wb_tid, NULL, bc_writeback_worker, &pipe) == 0;
	if (!pre_started || !wb_started) {
		if (pre_started) {
			pthread_mutex_lock(&pipe.mu);
			pipe.abort = 1;
			pthread_cond_broadcast(&pipe.cv);
			pthread_mutex_unlock(&pipe.mu);
			pthread_join(pre_tid, NULL);
			if (pipe.pre_has_item) bc_scan_item_free(&pipe.pre_item);
		}
		pthread_cond_destroy(&pipe.cv);
		pthread_mutex_destroy(&pipe.mu);
		return -1; /* caller falls back to sequential */
	}

	for (;;) {
		pthread_mutex_lock(&pipe.mu);
		while (!pipe.pre_has_item && !pipe.pre_eof && !pipe.abort)
			pthread_cond_wait(&pipe.cv, &pipe.mu);
		if (pipe.abort) {
			if (pipe.pre_has_item) {
				bc_scan_item drop = pipe.pre_item;
				memset(&pipe.pre_item, 0, sizeof(pipe.pre_item));
				pipe.pre_has_item = 0;
				pthread_cond_broadcast(&pipe.cv);
				pthread_mutex_unlock(&pipe.mu);
				bc_scan_item_free(&drop);
				break;
			}
			pthread_mutex_unlock(&pipe.mu);
			break;
		}
		if (!pipe.pre_has_item && pipe.pre_eof) {
			pthread_mutex_unlock(&pipe.mu);
			break;
		}
		bc_scan_item item = pipe.pre_item;
		memset(&pipe.pre_item, 0, sizeof(pipe.pre_item));
		pipe.pre_has_item = 0;
		pthread_cond_broadcast(&pipe.cv);
		pthread_mutex_unlock(&pipe.mu);

		fprintf(stderr, "brainchop :: [%d/%d] %s\n",
			item.job->index + 1, job_count, item.job->input);

		if (item.failed) {
			pthread_mutex_lock(&pipe.mu);
			pipe.failed_count++;
			if (!cli->continue_on_error) {
				pipe.abort = 1;
				pthread_cond_broadcast(&pipe.cv);
				pthread_mutex_unlock(&pipe.mu);
				break;
			}
			pthread_mutex_unlock(&pipe.mu);
			continue;
		}

		int infer_err = bc_scan_infer(&item, weights, backend, session,
			cpu_fallback_session, allow_fallback, cli);
		sum_infer_ms += item.infer_ms;
		if (infer_err) {
			pthread_mutex_lock(&pipe.mu);
			pipe.failed_count++;
			if (!cli->continue_on_error) {
				pipe.abort = 1;
				pthread_cond_broadcast(&pipe.cv);
				pthread_mutex_unlock(&pipe.mu);
				break;
			}
			pthread_mutex_unlock(&pipe.mu);
			continue;
		}

		pthread_mutex_lock(&pipe.mu);
		while (pipe.wb_busy)
			pthread_cond_wait(&pipe.cv, &pipe.mu);
		if (pipe.abort) {
			pthread_mutex_unlock(&pipe.mu);
			bc_scan_item_free(&item);
			break;
		}
		pipe.wb_item = item;
		pipe.wb_has_item = 1;
		pipe.wb_busy = 1;
		pthread_cond_broadcast(&pipe.cv);
		pthread_mutex_unlock(&pipe.mu);
	}

	pthread_mutex_lock(&pipe.mu);
	if (!pipe.pre_eof) pipe.abort = 1;
	pipe.wb_eof = 1;
	pthread_cond_broadcast(&pipe.cv);
	pthread_mutex_unlock(&pipe.mu);

	pthread_join(pre_tid, NULL);
	pthread_join(wb_tid, NULL);
	if (pipe.pre_has_item) {
		bc_scan_item_free(&pipe.pre_item);
		pipe.pre_has_item = 0;
	}
	int failed_count = pipe.failed_count;
	int succeeded_count = pipe.succeeded_count;
	double sum_prep_ms = pipe.sum_prep_ms;
	double sum_post_ms = pipe.sum_post_ms;
	pthread_cond_destroy(&pipe.cv);
	pthread_mutex_destroy(&pipe.mu);

	if (bc_profiling()) {
		double wall_ms = bc_now_ms() - wall0;
		fprintf(stderr, "brainchop-core: batch summary (%d/%d scans, pipelined): "
			"wall %.1f ms (%.1f ms/scan), init %.1f ms, prep %.1f ms, infer %.1f ms, post %.1f ms\n",
			succeeded_count, job_count, wall_ms,
			succeeded_count > 0 ? wall_ms / succeeded_count : 0.0,
			init_ms, sum_prep_ms, sum_infer_ms, sum_post_ms);
	}
	if (failed_count > 0) {
		fprintf(stderr, "brainchop :: Batch finished with %d failure(s) (%d/%d succeeded)\n",
			failed_count, succeeded_count, job_count);
		return 1;
	}
	fprintf(stderr, "brainchop :: Done!\n");
	return 0;
}
#endif

static int run_batch_sequential(const bc_batch_job *jobs, int job_count,
		const float *weights, const bc_backend *backend, bc_backend_session *session,
		bc_backend_session **cpu_fallback_session, int allow_fallback,
		const bc_cli_options *cli, int mindgrab_output, double init_ms) {
	double wall0 = bc_now_ms();
	double sum_prep_ms = 0.0, sum_infer_ms = 0.0, sum_post_ms = 0.0;
	int failed_count = 0, succeeded_count = 0;
	for (int i = 0; i < job_count; i++) {
		fprintf(stderr, "brainchop :: [%d/%d] %s\n", i + 1, job_count, jobs[i].input);
		bc_scan_item item;
		int err = bc_scan_prepare(&item, &jobs[i], cli, mindgrab_output);
		sum_prep_ms += item.prep_ms;
		if (!err) {
			err = bc_scan_infer(&item, weights, backend, session,
				cpu_fallback_session, allow_fallback, cli);
			sum_infer_ms += item.infer_ms;
		}
		if (!err) {
			err = bc_scan_finish(&item, cli, mindgrab_output);
			sum_post_ms += item.post_ms;
		}
		if (err) {
			failed_count++;
			if (!cli->continue_on_error) break;
		} else {
			succeeded_count++;
		}
	}
	if (bc_profiling()) {
		double wall_ms = bc_now_ms() - wall0;
		fprintf(stderr, "brainchop-core: batch summary (%d/%d scans, sequential): "
			"wall %.1f ms (%.1f ms/scan), init %.1f ms, prep %.1f ms, infer %.1f ms, post %.1f ms\n",
			succeeded_count, job_count, wall_ms,
			succeeded_count > 0 ? wall_ms / succeeded_count : 0.0,
			init_ms, sum_prep_ms, sum_infer_ms, sum_post_ms);
	}
	if (failed_count > 0) {
		fprintf(stderr, "brainchop :: Batch finished with %d failure(s) (%d/%d succeeded)\n",
			failed_count, succeeded_count, job_count);
		return 1;
	}
	fprintf(stderr, "brainchop :: Done!\n");
	return 0;
}

int main(int argc, char **argv) {
	bc_cli_options cli;
	int parse_status = bc_cli_parse(argc, argv, &cli);
	if (parse_status) return parse_status == 1 ? 0 : 2;
	const char *backend_name = cli.backend;
#ifdef BC_THREADS
	/* Passed raw. bc_threads.c's resolve_count() owns the clamp -- this used to
	   reject anything over INT_MAX with exit 2 while the pool silently clamped
	   everything else, so one question had two answers depending on how large
	   the number was. */
	if (cli.cpu_threads > 0) bc_threads_set_count(cli.cpu_threads);
#else
	if (cli.cpu_threads > 0)
		fprintf(stderr, "brainchop-core: warning: -cpu has no effect in this serial build\n");
#endif
	int mindgrab_output = BC_MODEL_OUTPUT_IS_MASK;
#if BC_HAS_PVE
	if (cli.pve && cli.export_classes) {
		fprintf(stderr, "brainchop-core: --pve and --export-classes ask for different "
			"outputs; pick one\n");
		bc_cli_free(&cli);
		return 2;
	}
#endif
	int special_cpu = cli.crop || cli.export_classes;
	int explicit_gpu = backend_name && *backend_name && strcmp(backend_name, "auto") &&
		strcmp(backend_name, "cpu");
	if (special_cpu && explicit_gpu && !cli.cpu_requested) {
		fprintf(stderr, "brainchop-core: --crop and --export-classes "
			"require the CPU backend\n");
		bc_cli_free(&cli);
		return 2;
	}
	int force_cpu = cli.cpu_requested || special_cpu ||
		(backend_name && !strcmp(backend_name, "cpu"));
	int automatic_backend = !backend_name || !*backend_name || !strcmp(backend_name, "auto");
	const bc_backend *backend = bc_backend_select(force_cpu, backend_name);
#if BC_HAS_PVE
	/* PVE requires a backend that fills all four tissue planes. Automatic
	 * selection falls back to CPU when its preferred GPU has no such head;
	 * an explicit unsupported GPU must fail, never consume uninitialized data. */
	if (cli.pve && backend && backend != &bc_cpu_backend
#ifdef HAVE_CUDA
		&& backend != &bc_cuda_backend
#endif
#ifdef HAVE_HIP
		&& backend != &bc_hip_backend
#endif
#ifdef HAVE_WEBGPU
		&& backend != &bc_webgpu_backend
#endif
#ifdef HAVE_WEBGL2
		&& backend != &bc_webgl2_backend
#endif
#ifdef HAVE_METAL
		&& backend != &bc_metal_backend
#endif
		) {
		if (explicit_gpu && !cli.cpu_requested) {
			fprintf(stderr, "brainchop-core: --pve requires a backend with tissue priors (CPU, CUDA, HIP, Metal, WebGPU or WebGL2)\n");
			bc_cli_free(&cli);
			return 2;
		}
		backend = &bc_cpu_backend;
	}
#endif
	if (!backend) {
		/* A backend the Makefile left out of THIS executable is a different
		 * failure from a machine with no usable device; say which. */
		const char *excluded = NULL;
#ifdef BC_OPENCL_EXCLUDED
		if (backend_name && !strcmp(backend_name, "opencl"))
			excluded = "its channel count exceeds the OpenCL backend's 16-channel limit";
#endif
#ifdef BC_CUDA_EXCLUDED
		if (backend_name && !strcmp(backend_name, "cuda"))
			excluded = "no CUDA module is built for this model";
#endif
		if (excluded)
			fprintf(stderr, "brainchop-core: backend '%s' is not built into this executable: %s\n",
				backend_name, excluded);
		else
			fprintf(stderr, "brainchop-core: requested backend '%s' is unavailable\n",
				backend_name ? backend_name : "");
		bc_cli_free(&cli);
		return 1;
	}
	if (!bc_backend_adapter_valid(backend, cli.adapter)) {
		bc_cli_free(&cli);
		return 1;
	}

	int is_batch = cli.batch_manifest != NULL || cli.output_dir != NULL || cli.input_count > 1;
	if (!is_batch) {
		/* Preserve exact single-scan behavior and stage timings. */
		if (check_supported_input_suffix(cli.input)) {
			bc_cli_free(&cli);
			return 1;
		}
		float *weights = load_model_weights();
		if (!weights) { bc_cli_free(&cli); return 1; }
		bc_stage(NULL);
		nifti_image *nim = nifti_image_read(cli.input, 1);
		bc_stage("read + gunzip");
		if (!nim) {
			fprintf(stderr, "brainchop-core: unable to read %s\n", cli.input);
			free(weights); bc_cli_free(&cli); return 1;
		}
		if (nim->nx < 1 || nim->ny < 1 || nim->nz < 1 ||
				nim->nvox != nim->nx * nim->ny * nim->nz) {
			if (nim->ndim >= 4 && nim->nt > 1) {
				fprintf(stderr, "brainchop-core: input is 4D (%lldx%lldx%lldx%lld); "
					"BrainChop expects a single 3D scalar volume (extract one 3D frame first)\n",
					(long long)nim->nx, (long long)nim->ny, (long long)nim->nz, (long long)nim->nt);
			} else {
				fprintf(stderr, "brainchop-core: input must be a scalar 3D image "
					"(got %lldD, dims %lldx%lldx%lld, nvox=%lld)\n",
					(long long)nim->ndim, (long long)nim->nx, (long long)nim->ny,
					(long long)nim->nz, (long long)nim->nvox);
			}
			free(weights); nifti_image_free(nim); bc_cli_free(&cli); return 1;
		}
		int input_datatype = nim->datatype;
		fprintf(stderr, "brainchop :: [1/1] %s\n", cli.input);
		fprintf(stderr, "brainchop-core: v%s, using %s backend\n", BC_VERSION, backend->name);
		if (cli.tune && !BC_TUNABLE_BACKEND(backend->name))
			fprintf(stderr, "brainchop-core: --tune has no effect on the %s backend; "
				"it does not tune its kernel shape\n", backend->name);
		nifti_image *output = NULL;
		int preserve_encoding = mindgrab_output && integer_input(nim);
		if ((!preserve_encoding &&
			 (brainchopc_convert(nim, DT_FLOAT32) || sanitize_input(nim, input_datatype))) ||
		    run_model_ex(nim, input_datatype, mindgrab_output, weights, backend, automatic_backend,
				&cli, &output, !mindgrab_output)) {
			free(weights); nifti_image_free(nim); bc_cli_free(&cli); return 1;
		}
		free(weights);
		bc_stage(NULL);
		if (output != nim) nifti_image_free(nim);
		if (!output) {
			bc_stage("write + gzip");
			fprintf(stderr, "brainchop :: Done!\n");
			bc_cli_free(&cli);
			return 0;
		}
		if (nifti_set_filenames(output, cli.output, 0, 1) ||
		    nifti_image_write_status(output)) {
			fprintf(stderr, "brainchop-core: unable to write %s\n", cli.output);
			nifti_image_free(output); bc_cli_free(&cli); return 1;
		}
		bc_stage("write + gzip");
		fprintf(stderr, "brainchop :: Saved %s\nbrainchop :: Done!\n", cli.output);
		nifti_image_free(output);
		bc_cli_free(&cli);
		return 0;
	}

	/* Batch mode: load job manifest, initialize weights & persistent session once. */
	bc_batch_job *jobs = NULL;
	int job_count = 0;
	int load_err = load_batch_jobs(&cli, &jobs, &job_count);
	if (load_err) {
		bc_cli_free(&cli);
		return load_err;
	}
	float *weights = load_model_weights();
	if (!weights) {
		bc_batch_jobs_free(jobs, job_count);
		bc_cli_free(&cli);
		return 1;
	}
	fprintf(stderr, "brainchop-core: v%s, using %s backend (batch: %d scan%s)\n",
		BC_VERSION, backend->name, job_count, job_count == 1 ? "" : "s");
	if (cli.tune && !BC_TUNABLE_BACKEND(backend->name))
		fprintf(stderr, "brainchop-core: --tune has no effect on the %s backend; "
			"it does not tune its kernel shape\n", backend->name);

	bc_inference_options session_opts = {0};
	session_opts.force_tuning = cli.tune;
	session_opts.adapter = cli.adapter;
	session_opts.no_turbo = cli.no_turbo;
	session_opts.roi_enabled = cli.crop;
	if (cli.export_classes) session_opts.class_writer = write_class;
#if BC_HAS_PVE
	session_opts.pve_mode = cli.pve;
#endif

	double init0 = bc_now_ms();
	const bc_backend *effective_backend = backend;
	bc_backend_session *session = NULL;
	if (effective_backend->session_create && effective_backend->session_segment &&
			effective_backend->session_destroy) {
		session = effective_backend->session_create(weights, &session_opts);
		if (!session) {
			if (automatic_backend && effective_backend != &bc_cpu_backend) {
				fprintf(stderr, "brainchop-core: %s backend init failed; falling back to CPU\n",
					effective_backend->name);
				effective_backend = &bc_cpu_backend;
				if (effective_backend->session_create)
					session = effective_backend->session_create(weights, &session_opts);
			}
			if (!session && effective_backend->session_create) {
				free(weights);
				bc_batch_jobs_free(jobs, job_count);
				bc_cli_free(&cli);
				return 1;
			}
		}
	}
	double init_ms = bc_now_ms() - init0;
	bc_backend_session *cpu_fallback_session = NULL;

	int status = -1;
#ifdef BC_THREADS
	const char *pipe_env = getenv("BRAINCHOPC_PIPELINE");
	int pipe_disable = pipe_env && !strcmp(pipe_env, "0");
	int pipe_force = pipe_env && !strcmp(pipe_env, "1");
	int use_pipeline = (job_count > 1) && !cli.export_classes && !pipe_disable &&
		(effective_backend != &bc_cpu_backend || pipe_force);
	if (use_pipeline) {
		status = run_batch_pipelined(jobs, job_count, weights, effective_backend, session,
			&cpu_fallback_session, automatic_backend, &cli, mindgrab_output, init_ms);
	}
#endif
	if (status < 0) {
		status = run_batch_sequential(jobs, job_count, weights, effective_backend, session,
			&cpu_fallback_session, automatic_backend, &cli, mindgrab_output, init_ms);
	}

	if (cpu_fallback_session && bc_cpu_backend.session_destroy)
		bc_cpu_backend.session_destroy(cpu_fallback_session);
	if (session && effective_backend->session_destroy)
		effective_backend->session_destroy(session);
	free(weights);
	bc_batch_jobs_free(jobs, job_count);
	bc_cli_free(&cli);
	return status;
}
