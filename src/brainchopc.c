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

static const char *public_model_name(void) {
	if (!strcmp(BC_MODEL_NAME, "model16chan18cls")) return "mindmap-fast";
	if (!strcmp(BC_MODEL_NAME, "mindgrab_fast")) return "mindgrab-fast";
	return BC_MODEL_NAME;
}

static void format_provenance_descrip(char descrip[80],
		const char *backend_name, int no_turbo, int is_pve) {
	const char *model_name = public_model_name();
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

/* Derived outputs keep the caller's extension: forcing .nii wrote 18 x 67 MB of
   uncompressed float beside a gzipped main output. */
static size_t nifti_stem_len(const char *path) {
	size_t len = strlen(path);
	if (len >= 7 && !strcmp(path + len - 7, ".nii.gz")) return len - 7;
	if (len >= 8 && !strcmp(path + len - 8, ".nii.zst")) return len - 8;
	if (len >= 4 && !strcmp(path + len - 4, ".nii")) return len - 4;
	return len;
}

static const char *const tissue_names[] = { "gm", "wm", "csf", "brain" };

static int write_image(nifti_image *image, const char *path) {
	int failed = nifti_set_filenames(image, path, 0, 1) || nifti_image_write_status(image);
	if (failed) fprintf(stderr, "brainchop-core: unable to write %s\n", path);
	else fprintf(stderr, "brainchop :: Saved %s\n", path);
	return failed;
}

#define BC_RESLICE_ERROR "brainchop-core: cannot reslice to the input grid; its " \
	"sform is not a usable spatial transform\n"

/* "<output stem>_<name><output ext>", the naming every sibling map shares. */
static int sibling_path(char *path, size_t capacity, const char *output, const char *name) {
	size_t stem = nifti_stem_len(output);
	const char *suffix = output[stem] ? output + stem : ".nii.gz";
	return stem >= capacity || snprintf(path, capacity, "%.*s_%s%s",
		(int)stem, output, name, suffix) >= (int)capacity;
}

/* Unscaled header for a map derived from reference; the caller sets data. */
static nifti_image *derived_header(const nifti_image *reference, int datatype, int nbyper,
		int intent, const char *backend_name, int no_turbo) {
	nifti_image *image = copy_header(reference);
	if (!image) return NULL;
	image->datatype = datatype;
	image->nbyper = nbyper;
	image->scl_slope = 1.0;
	image->scl_inter = 0.0;
	image->intent_code = intent;
	image->intent_p1 = image->intent_p2 = image->intent_p3 = 0.0;
	memset(image->intent_name, 0, sizeof(image->intent_name));
	format_provenance_descrip(image->descrip, backend_name, no_turbo, 0);
	return image;
}

static int write_float_image(const nifti_image *reference, const float *values,
		const char *path, const char *backend_name, int no_turbo) {
	nifti_image *image = derived_header(reference, DT_FLOAT32, 4, NIFTI_INTENT_NONE,
		backend_name, no_turbo);
	if (!image) return 1;
	image->data = (void *)values;
	int failed = write_image(image, path);
	image->data=NULL;
	nifti_image_free(image);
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
	char path[4096], name[16];
	snprintf(name, sizeof(name), "c%d", class_index);
	if (sibling_path(path, sizeof(path), context->output, name)) return 1;
	return write_float_image(context->reference, values, path,
		context->backend_name, context->no_turbo);
}

static int write_mask(const nifti_image *reference, const float *values,
		const char *path, const char *backend_name, int no_turbo) {
	nifti_image *mask = derived_header(reference, DT_UINT8, 1, NIFTI_INTENT_LABEL,
		backend_name, no_turbo);
	if (!mask) return 1;
	unsigned char *data = nii_malloc((size_t)reference->nvox, 1);
	if (!data) { nifti_image_free(mask); return 1; }
	for (size_t i = 0; i < (size_t)reference->nvox; i++) data[i] = values[i] > 0.0f;
	mask->data = data;
	mask->cal_min = mask->cal_max = 0.0;
	int failed = write_image(mask, path);
	nifti_image_free(mask);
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
	const float *gm;
	const float *wm;
	float *brain;
	size_t n;
	int chunks;
} pve_sum_brain_ctx;

static void pve_sum_brain_chunk(void *context, int lo, int hi) {
	const pve_sum_brain_ctx *c = (const pve_sum_brain_ctx *)context;
	size_t b0 = (c->n * (size_t)lo) / (size_t)c->chunks;
	size_t b1 = (c->n * (size_t)(hi + 1)) / (size_t)c->chunks;
	const float *gm = c->gm, *wm = c->wm;
	float *brain = c->brain;
	for (size_t i = b0; i < b1; i++)
		brain[i] = gm[i] + wm[i];
}

typedef struct {
	const nifti_image *hdr_template;
	const char *output;
	const char *backend_name;
	int no_turbo;
	uint8_t *qdata[4];
	int failed[4];
	char paths[4][4096];
} pve_write_ctx;

static void pve_write_worker(void *context, int lo, int hi) {
	pve_write_ctx *ctx = (pve_write_ctx *)context;
	for (int i = lo; i <= hi; i++) {
		if (sibling_path(ctx->paths[i], sizeof(ctx->paths[i]), ctx->output, tissue_names[i])) {
			ctx->paths[i][0] = '\0';
			ctx->failed[i] = 1;
			continue;
		}
		nifti_image *image = copy_header(ctx->hdr_template);
		if (!image) {
			ctx->failed[i] = 1;
			continue;
		}
		image->data = ctx->qdata[i];
		ctx->qdata[i] = NULL;
		format_provenance_descrip(image->descrip, ctx->backend_name, ctx->no_turbo, 1);
		int err = nifti_set_filenames(image, ctx->paths[i], 0, 1) ||
			nifti_image_write_status(image);
		nifti_image_free(image);
		ctx->failed[i] = err ? 1 : 0;
	}
}

static int write_pve_fractions(const nifti_image *conformed,
		const nifti_image *original, float **planes_io,
		const char *output, int save_conform,
		const char *backend_name, int no_turbo) {
	float *planes = *planes_io;
	size_t nvox = (size_t)conformed->nvox;
	int sum_chunks = nvox >= 65536 ? BC_HOST_CHUNKS : 1;
	/* brain = GM + WM combined continuous tissue fraction map, into dead support plane. */
	pve_sum_brain_ctx bctx = {
		.gm = planes, .wm = planes + nvox, .brain = planes + 3 * nvox,
		.n = nvox, .chunks = sum_chunks
	};
	bc_parallel_for(0, sum_chunks - 1, 0, pve_sum_brain_chunk, &bctx);

	nifti_image *hdr_template = copy_header(conformed);
	pve_write_ctx wctx;
	memset(&wctx, 0, sizeof(wctx));
	wctx.hdr_template = hdr_template;
	wctx.output = output;
	wctx.backend_name = backend_name;
	wctx.no_turbo = no_turbo;

	const float *const plane_ptrs[4] = {
		planes, planes + nvox, planes + 2 * nvox, planes + 3 * nvox
	};
	int pve_failed = 0;
	if (!hdr_template || brainchopc_pve_reslice_u8(conformed, original,
			plane_ptrs, save_conform, hdr_template, wctx.qdata)) {
		if (hdr_template && !save_conform)
			fprintf(stderr, BC_RESLICE_ERROR);
		pve_failed = 1;
	}
	free(planes);
	*planes_io = NULL;

	if (!pve_failed) {
		bc_parallel_for(0, 3, 1, pve_write_worker, &wctx);
		for (int i = 0; i < 4; i++) {
			free(wctx.qdata[i]);
			if (wctx.failed[i]) {
				if (wctx.paths[i][0])
					fprintf(stderr, "brainchop-core: unable to write %s\n", wctx.paths[i]);
				pve_failed = 1;
			} else {
				fprintf(stderr, "brainchop :: Saved %s\n", wctx.paths[i]);
			}
		}
	} else {
		for (int i = 0; i < 4; i++) free(wctx.qdata[i]);
	}
	nifti_image_free(hdr_template);
	return pve_failed;
}
#endif

/* Raw f32 debug capture (BRAINCHOPC_PVE_DUMP / BRAINCHOPC_LABEL_DUMP) for the
   browser port's parity gates. b may be empty. */
static int dump_f32(const char *path, const float *a, size_t na, const float *b, size_t nb) {
	FILE *handle = fopen(path, "wb");
	int error = !handle || fwrite(a, sizeof(float), na, handle) != na ||
		(nb && fwrite(b, sizeof(float), nb, handle) != nb);
	/* A write failing only at flush would leave a truncated dump that the
	   parity gate blames on the port. */
	if (handle && fclose(handle)) error = 1;
	if (error) fprintf(stderr, "brainchop-core: unable to write %s\n", path);
	return error;
}

/* Treat unusable categorical output as inference failure, so automatic backend
   fallback follows the same policy as allocation/dispatch failures. */
static int segment_checked(const bc_backend *backend,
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

static char *bc_strdup(const char *s) {
	if (!s) return NULL;
	size_t n = strlen(s) + 1;
	char *copy = (char *)malloc(n);
	if (copy) memcpy(copy, s, n);
	return copy;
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
	size_t blen = nifti_stem_len(base);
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

/* Is path one of the <stem>_<name><ext> files --export-classes (cN) or --pve
   (tissue fractions) write beside output? Mirrors write_class/write_pve_fractions. */
static int is_output_sibling(const char *output, const char *path, int classes, int pve) {
	size_t stem = nifti_stem_len(output);
	if (strncmp(output, path, stem) || path[stem] != '_') return 0;
	const char *name = path + stem + 1, *ext = output[stem] ? output + stem : ".nii.gz";
	size_t n = strlen(name), e = strlen(ext);
	if (n <= e || strcmp(name + n - e, ext)) return 0;
	n -= e;
	if (classes && n > 1 && name[0] == 'c' && strspn(name + 1, "0123456789") >= n - 1)
		return 1;
	for (int i = 0; pve && i < 4; i++)
		if (strlen(tissue_names[i]) == n && !strncmp(name, tissue_names[i], n)) return 1;
	return 0;
}

static char *derive_batch_mask(const char *output_path) {
	if (!output_path) return NULL;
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
static int load_jobs(const bc_cli_options *cli, bc_batch_job **out_jobs, int *out_count) {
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
			char *out_path = !cli->batch
				? bc_strdup(cli->output)
				: derive_batch_output(cli->inputs[i], cli->output_dir, i + 1);
			char *mask_path = NULL;
			if (cli->mask_output) {
				mask_path = cli->batch ? derive_batch_mask(out_path) : bc_strdup(cli->mask_output);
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
	for (int t = 0; cli->batch && t < 2 * count; t++) {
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
	bc_crop_box crop_box;
	const char *effective_backend_name;
	int failed;
	double stage_start;
} bc_scan_item;

/* Only standalone scans enable stage timings. Batch workers report totals.
   Not a partition of wall time: process start to scan start and the read-to-conform
   reset are unmarked, so stages sum to less than the clock. */
static void bc_stage(bc_scan_item *item, const char *label) {
	if (!item->stage_start) return;
	double now = bc_now_ms();
	if (label)
		fprintf(stderr, "brainchop-core: host %-18s %8.1f ms\n", label,
			now - item->stage_start);
	item->stage_start = now;
}

static void bc_scan_item_free(bc_scan_item *item) {
#if BC_HAS_PVE
	free(item->planes);
#endif
	free(item->result);
	nifti_image_free(item->conformed);
	nifti_image_free(item->original);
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

static int bc_scan_conform(bc_scan_item *item, const bc_cli_options *cli) {
	nifti_image *nim = item->original;
	item->input_datatype = nim->datatype;
	item->preserve_encoding = BC_MODEL_OUTPUT_IS_MASK && integer_input(nim);
	if (!item->preserve_encoding &&
			(brainchopc_convert(nim, DT_FLOAT32) || sanitize_input(nim, item->input_datatype))) {
		return 1;
	}
	nifti_image *conformed;
	bc_stage(item, NULL);
	if (BC_MODEL_OUTPUT_IS_MASK) {
		conformed = private_float_copy(nim);
	} else {
		/* Only the header is needed to reslice labels or tissue maps. */
		conformed = copy_header(nim);
		if (conformed) {
			conformed->data = nim->data;
			nim->data = NULL;
		}
	}
	item->conformed = conformed;
	if (!conformed || (item->preserve_encoding && sanitize_input(conformed, item->input_datatype)))
		return 1;
	bc_stage(item, "copy");
	if (cli->ct && brainchopc_hounsfield_to_cormack(conformed)) {
		fprintf(stderr, "brainchop-core: CT conversion failed\n");
		return 1;
	}
	if (cli->comply && brainchopc_comply(conformed)) {
		fprintf(stderr, "brainchop-core: compliance transform failed\n");
		return 1;
	}
	if (brainchopc_conform(conformed)) {
		fprintf(stderr, "brainchop-core: conform failed\n");
		return 1;
	}
	bc_stage(item, "conform");
	if (brainchopc_convert(conformed, DT_UINT8)) return 1;
	if (cli->crop) {
		if (brainchopc_crop_box(conformed->data, (int)conformed->nx,
				(int)conformed->ny, (int)conformed->nz, cli->crop_percent, &item->crop_box) ||
				item->crop_box.x_high < item->crop_box.x_low) {
			fprintf(stderr, "brainchop-core: --crop found no foreground voxels\n");
			return 1;
		}
	}
	bc_stage(item, "to uint8 + crop");
	return 0;
}

/* Stage 1. The caller owns the item, including partially prepared images. */
static int bc_scan_prepare(bc_scan_item *item, const bc_cli_options *cli) {
	const char *path = item->job->input;
	if (check_supported_input_suffix(path)) return 1;
	nifti_image *nim = nifti_image_read(path, 1);
	bc_stage(item, "read + gunzip");
	if (!nim) {
		fprintf(stderr, "brainchop-core: unable to read %s\n", path);
		return 1;
	}
	item->original = nim;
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
		return 1;
	}
	return bc_scan_conform(item, cli);
}

static bc_inference_options inference_options(const bc_cli_options *cli) {
	bc_inference_options options = {
		.force_tuning = cli->tune, .adapter = cli->adapter, .no_turbo = cli->no_turbo,
		.roi_enabled = cli->crop, .class_writer = cli->export_classes ? write_class : NULL,
#if BC_HAS_PVE
		.pve_mode = cli->pve,
#endif
	};
	return options;
}

typedef struct {
	const float *weights;
	const bc_backend *backend;
	bc_backend_session *session;
	bc_backend_session *cpu_fallback;
	int allow_fallback;
	int opened; /* 0 not yet, 1 ready, -1 failed */
	double init_ms;
} bc_run;

static int bc_run_open(bc_run *run, const bc_cli_options *cli) {
	if (!run->backend->session_create) return 0;
	bc_inference_options opts = inference_options(cli);
	run->session = run->backend->session_create(run->weights, &opts);
	if (!run->session && run->allow_fallback && run->backend != &bc_cpu_backend) {
		fprintf(stderr, "brainchop-core: %s backend init failed; falling back to CPU\n",
			run->backend->name);
		run->backend = &bc_cpu_backend;
		run->session = run->backend->session_create(run->weights, &opts);
	}
	if (run->session) return 0;
	fprintf(stderr, "brainchop-core: %s backend failed to initialize\n", run->backend->name);
	return 1;
}

static void bc_run_release(bc_run *run) {
	if (run->cpu_fallback) bc_cpu_backend.session_destroy(run->cpu_fallback);
	if (run->session) run->backend->session_destroy(run->session);
	run->cpu_fallback = run->session = NULL;
}

/* `last`: no scan follows, so free device and activation workspaces before
   CPU retry and post-processing (up to ~400 MB on large inputs). */
/* Stage 2. A NULL session means the backend has no session API. */
static int bc_scan_infer(bc_scan_item *item, bc_run *run, const bc_cli_options *cli, int last) {
	if (!run->opened) {
		/* Opened after the first read and conform, not before: their large freed
		   blocks are then reused by the workspace instead of adding to the peak
		   (~380 MB on a 480x640x640 input with macOS malloc). */
		double start = bc_now_ms();
		run->opened = bc_run_open(run, cli) ? -1 : 1;
		run->init_ms = bc_now_ms() - start;
		bc_stage(item, "backend init");
	}
	if (run->opened < 0) return 1;
	const bc_backend *backend = run->backend;
	bc_inference_options inference = inference_options(cli);
	if (cli->crop) {
		inference.x_low = item->crop_box.x_low; inference.x_high = item->crop_box.x_high;
		inference.y_low = item->crop_box.y_low; inference.y_high = item->crop_box.y_high;
		inference.z_low = item->crop_box.z_low; inference.z_high = item->crop_box.z_high;
	}
	class_output_context class_context = {
		item->conformed, item->job->output, backend->name, cli->no_turbo
	};
	if (cli->export_classes) inference.class_writer_context = &class_context;
	item->result = (float *)nii_malloc((size_t)item->conformed->nvox, sizeof(*item->result));
	if (!item->result) return 1;
#if BC_HAS_PVE
	if (cli->pve) {
		item->planes = (float *)nii_malloc((size_t)item->conformed->nvox * BC_PVE_PLANES,
			sizeof(*item->planes));
		if (!item->planes) {
			fprintf(stderr, "brainchop-core: out of memory (--pve needs about %.1f GB "
				"beyond the network)\n",
				(double)item->conformed->nvox * BC_PVE_PLANES * sizeof(float) / 1e9);
			return 1;
		}
		inference.tissue_planes = item->planes;
		inference.tissue_priors_prepared = &item->priors_prepared;
	}
#endif
	bc_stage(item, "setup");
	int failed = segment_checked(backend, run->session, item->conformed,
		item->result, run->weights, &inference);
	if (failed && run->allow_fallback && backend != &bc_cpu_backend) {
		fprintf(stderr, "brainchop-core: %s backend failed; falling back to CPU\n", backend->name);
		backend = &bc_cpu_backend;
		class_context.backend_name = backend->name;
		if (last && run->session) {
			run->backend->session_destroy(run->session);
			run->session = NULL;
		}
		if (!run->cpu_fallback)
			run->cpu_fallback = backend->session_create(run->weights, &inference);
		failed = !run->cpu_fallback || segment_checked(backend, run->cpu_fallback,
			item->conformed, item->result, run->weights, &inference);
	}
	if (last) bc_run_release(run);
	item->effective_backend_name = backend->name;
	bc_stage(item, "segment (incl GPU)");
	return failed;
}

#if BC_HAS_PVE
static int bc_scan_pve(bc_scan_item *item, const bc_cli_options *cli, const size_t dimensions[3]) {
	nifti_image *conformed = item->conformed;
	float *planes = item->planes;
	float *intensity = bc_accel_normalize_input(conformed->data);
	int pve_failed = !intensity;
	if (!pve_failed && !item->priors_prepared)
		pve_failed = bc_cat_lite_priors(planes, dimensions);
	bc_stage(item, "pve priors");
	/* Capture the exact priors and intensity consumed by cat-lite.js. */
	const char *dump = getenv("BRAINCHOPC_PVE_DUMP");
	if (!pve_failed && dump && *dump) {
		pve_failed = dump_f32(dump, planes, (size_t)conformed->nvox * BC_PVE_PLANES,
			intensity, (size_t)conformed->nvox);
		if (!pve_failed) fprintf(stderr, "brainchop :: Dumped priors to %s\n", dump);
	}
	if (!pve_failed) pve_failed = bc_cat_lite_fit(planes, intensity, dimensions);
	bc_stage(item, "pve fit");
	free(intensity);
	if (!pve_failed)
		pve_failed = write_pve_fractions(conformed, item->original, &item->planes,
			item->job->output, cli->save_conform,
			item->effective_backend_name, cli->no_turbo);
	bc_stage(item, "pve write");
	return pve_failed;
}
#endif

/* The output stays owned by the scan until the writer finishes. */
static nifti_image *bc_scan_output(bc_scan_item *item, const bc_cli_options *cli,
		const size_t dimensions[3]) {
	nifti_image *conformed = item->conformed;
	nifti_image *original = item->original;
	float *result = item->result;
	/* Lets the browser port validate cleanup on identical network output. */
	const char *label_dump = getenv("BRAINCHOPC_LABEL_DUMP");
	if (label_dump && *label_dump &&
			dump_f32(label_dump, result, (size_t)conformed->nvox, NULL, 0)) return NULL;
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
	if (cleanup_failed) return NULL;
	if (BC_MODEL_OUTPUT_IS_MASK && cli->border_mm > 0 &&
			brainchopc_grow_mask(result, (int)conformed->nx, (int)conformed->ny,
				(int)conformed->nz, (float)conformed->dx, (float)conformed->dy,
				(float)conformed->dz, (float)cli->border_mm)) {
		fprintf(stderr, "brainchop-core: unable to grow mask border\n");
		return NULL;
	}
	bc_stage(item, "bwlabel + border");
	free(conformed->data);
	conformed->data = result;
	item->result = NULL;
	conformed->datatype = DT_FLOAT32;
	conformed->nbyper = 4;

	nifti_image *to_write = NULL;
	if (BC_MODEL_OUTPUT_IS_MASK) {
		if (brainchopc_reslice(conformed, original, 0)) {
			fprintf(stderr, BC_RESLICE_ERROR);
			return NULL;
		}
		float *resliced = (float *)conformed->data;
		if (item->job->mask_output && write_mask(original, resliced, item->job->mask_output,
				item->effective_backend_name, cli->no_turbo)) return NULL;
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
		if (!item->preserve_encoding && brainchopc_convert(original, item->input_datatype)) return NULL;
		bc_stage(item, "reslice + mask");
		to_write = original;
	} else {
		conformed->intent_code = NIFTI_INTENT_LABEL;
		conformed->intent_p1 = conformed->intent_p2 = conformed->intent_p3 = 0.0;
		memset(conformed->intent_name, 0, sizeof(conformed->intent_name));
		if (!cli->save_conform && brainchopc_reslice(conformed, original, BC_RESAMPLE_LABELS)) {
			fprintf(stderr, BC_RESLICE_ERROR);
			return NULL;
		}
		if (brainchopc_convert(conformed, DT_UINT8)) return NULL;
		bc_stage(item, "reslice + convert");
		to_write = conformed;
	}
	format_provenance_descrip(to_write->descrip, item->effective_backend_name, cli->no_turbo, 0);
	return to_write;
}

/* Stage 3. Write either the four tissue maps or the single output volume. */
static int bc_scan_finish(bc_scan_item *item, const bc_cli_options *cli) {
	const nifti_image *image = item->conformed;
	size_t dimensions[3] = { (size_t)image->nx, (size_t)image->ny, (size_t)image->nz };
#if BC_HAS_PVE
	if (cli->pve) return bc_scan_pve(item, cli, dimensions);
#endif
	nifti_image *to_write = bc_scan_output(item, cli, dimensions);
	if (!to_write) return 1;
	int write_failed = write_image(to_write, item->job->output);
	bc_stage(item, "write + gzip");
	return write_failed;
}

typedef struct {
	int succeeded, failed;
	double prep_ms, infer_ms, post_ms;
} bc_batch_stats;

#ifdef BC_THREADS
typedef struct {
	pthread_mutex_t mu;
	pthread_cond_t cv;
	bc_scan_item pre_item;
	bc_scan_item wb_item;
	int pre_eof, wb_eof, abort;
	const bc_batch_job *jobs;
	int job_count;
	const bc_cli_options *cli;
	bc_batch_stats *stats;
} bc_pipeline;

static void *bc_prefetch_worker(void *arg) {
	bc_pipeline *p = arg;
	for (int i = 0; i < p->job_count; i++) {
		pthread_mutex_lock(&p->mu);
		while (p->pre_item.job && !p->abort)
			pthread_cond_wait(&p->cv, &p->mu);
		int stop = p->abort;
		pthread_mutex_unlock(&p->mu);
		if (stop) break;

		bc_scan_item item = { .job = &p->jobs[i] };
		double start = bc_now_ms();
		item.failed = bc_scan_prepare(&item, p->cli);
		p->stats->prep_ms += bc_now_ms() - start;

		pthread_mutex_lock(&p->mu);
		p->pre_item = item;
		pthread_cond_broadcast(&p->cv);
		pthread_mutex_unlock(&p->mu);
		if (item.failed && !p->cli->continue_on_error) break;
	}
	pthread_mutex_lock(&p->mu);
	p->pre_eof = 1;
	pthread_cond_broadcast(&p->cv);
	pthread_mutex_unlock(&p->mu);
	return NULL;
}

static void *bc_writeback_worker(void *arg) {
	bc_pipeline *p = arg;
	pthread_mutex_lock(&p->mu);
	for (;;) {
		while (!p->wb_item.job && !p->wb_eof)
			pthread_cond_wait(&p->cv, &p->mu);
		if (!p->wb_item.job) break;
		/* Keep the slot occupied until writeback succeeds or signals failure. */
		pthread_mutex_unlock(&p->mu);
		double start = bc_now_ms();
		int err = bc_scan_finish(&p->wb_item, p->cli);
		bc_scan_item_free(&p->wb_item);
		p->stats->post_ms += bc_now_ms() - start;

		pthread_mutex_lock(&p->mu);
		if (err) {
			p->stats->failed++;
			if (!p->cli->continue_on_error) p->abort = 1;
		} else {
			p->stats->succeeded++;
		}
		p->wb_item.job = NULL;
		pthread_cond_broadcast(&p->cv);
	}
	pthread_mutex_unlock(&p->mu);
	return NULL;
}

static int run_batch_pipelined(const bc_batch_job *jobs, int job_count,
		bc_run *run, const bc_cli_options *cli, bc_batch_stats *stats) {
	(void)bc_threads_count();
	bc_pipeline pipe = { .jobs = jobs, .job_count = job_count, .cli = cli, .stats = stats };
	pthread_mutex_init(&pipe.mu, NULL);
	pthread_cond_init(&pipe.cv, NULL);
	pthread_t pre_tid, wb_tid;
	/* Start the waiting consumer first so thread creation can fail before any I/O. */
	int wb_started = pthread_create(&wb_tid, NULL, bc_writeback_worker, &pipe) == 0;
	int pre_started = wb_started && pthread_create(&pre_tid, NULL, bc_prefetch_worker, &pipe) == 0;
	while (pre_started) {
		pthread_mutex_lock(&pipe.mu);
		while (!pipe.pre_item.job && !pipe.pre_eof && !pipe.abort)
			pthread_cond_wait(&pipe.cv, &pipe.mu);
		if (pipe.abort || !pipe.pre_item.job) {
			pthread_mutex_unlock(&pipe.mu);
			break;
		}
		bc_scan_item item = pipe.pre_item;
		pipe.pre_item.job = NULL;
		pthread_cond_broadcast(&pipe.cv);
		pthread_mutex_unlock(&pipe.mu);

		fprintf(stderr, "brainchop :: [%d/%d] %s\n",
			item.job->index + 1, job_count, item.job->input);
		if (!item.failed) {
			double start = bc_now_ms();
			item.failed = bc_scan_infer(&item, run, cli, item.job->index + 1 == job_count);
			stats->infer_ms += bc_now_ms() - start;
		}
		if (item.failed) {
			bc_scan_item_free(&item);
			pthread_mutex_lock(&pipe.mu);
			stats->failed++;
			pthread_mutex_unlock(&pipe.mu);
			/* A backend that failed to open fails every scan: stop reading. */
			if (!cli->continue_on_error || run->opened < 0) break;
			continue;
		}

		pthread_mutex_lock(&pipe.mu);
		while (pipe.wb_item.job)
			pthread_cond_wait(&pipe.cv, &pipe.mu);
		if (pipe.abort) {
			pthread_mutex_unlock(&pipe.mu);
			bc_scan_item_free(&item);
			break;
		}
		pipe.wb_item = item;
		pthread_cond_broadcast(&pipe.cv);
		pthread_mutex_unlock(&pipe.mu);
	}

	pthread_mutex_lock(&pipe.mu);
	pipe.abort = pipe.wb_eof = 1;
	pthread_cond_broadcast(&pipe.cv);
	pthread_mutex_unlock(&pipe.mu);
	if (pre_started) pthread_join(pre_tid, NULL);
	if (wb_started) pthread_join(wb_tid, NULL);
	if (pipe.pre_item.job) bc_scan_item_free(&pipe.pre_item);
	pthread_cond_destroy(&pipe.cv);
	pthread_mutex_destroy(&pipe.mu);
	return pre_started;
}
#endif

static void run_batch_sequential(const bc_batch_job *jobs, int job_count,
		bc_run *run, const bc_cli_options *cli, bc_batch_stats *stats) {
	for (int i = 0; i < job_count; i++) {
		fprintf(stderr, "brainchop :: [%d/%d] %s\n", i + 1, job_count, jobs[i].input);
		bc_scan_item item = { .job = &jobs[i] };
		double start = bc_now_ms();
		if (!cli->batch && getenv("BRAINCHOPC_PROFILE")) item.stage_start = start;
		int err = bc_scan_prepare(&item, cli);
		double prepared = bc_now_ms();
		if (!err) err = bc_scan_infer(&item, run, cli, i == job_count - 1);
		double inferred = bc_now_ms();
		if (!err) err = bc_scan_finish(&item, cli);
		bc_scan_item_free(&item);
		stats->prep_ms += prepared - start;
		stats->infer_ms += inferred - prepared;
		stats->post_ms += bc_now_ms() - inferred;
		if (err) {
			stats->failed++;
			if (!cli->continue_on_error || run->opened < 0) break;
		} else {
			stats->succeeded++;
		}
	}
}

static int run_scans(const bc_batch_job *jobs, int count, bc_run *run, const bc_cli_options *cli) {
	double wall0 = bc_now_ms();
	bc_batch_stats stats = {0};
	int pipelined = 0;
#ifdef BC_THREADS
	const char *mode = getenv("BRAINCHOPC_PIPELINE");
	if (count > 1 && !cli->export_classes && !(mode && !strcmp(mode, "0")) &&
			(run->backend != &bc_cpu_backend || (mode && !strcmp(mode, "1"))))
		pipelined = run_batch_pipelined(jobs, count, run, cli, &stats);
#endif
	if (!pipelined) run_batch_sequential(jobs, count, run, cli, &stats);

	if (cli->batch && getenv("BRAINCHOPC_PROFILE")) {
		double wall_ms = bc_now_ms() - wall0;
		fprintf(stderr, "brainchop-core: batch summary (%d/%d scans, %s): "
			"wall %.1f ms (%.1f ms/scan), init %.1f ms, prep %.1f ms, infer %.1f ms, post %.1f ms\n",
			stats.succeeded, count, pipelined ? "pipelined" : "sequential", wall_ms,
			stats.succeeded ? wall_ms / stats.succeeded : 0.0,
			run->init_ms, stats.prep_ms, stats.infer_ms - run->init_ms, stats.post_ms);
	}
	bc_run_release(run);
	if (stats.failed) {
		if (cli->batch)
			fprintf(stderr, "brainchop :: Batch finished with %d failure(s) (%d/%d succeeded)\n",
				stats.failed, stats.succeeded, count);
		return 1;
	}
	fprintf(stderr, "brainchop :: Done!\n");
	return 0;
}

static int run_cli(bc_cli_options cli) {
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
#if BC_HAS_PVE
	if (cli.pve && cli.export_classes) {
		fprintf(stderr, "brainchop-core: --pve and --export-classes ask for different "
			"outputs; pick one\n");
		return 2;
	}
#endif
	int special_cpu = cli.crop || cli.export_classes;
	int explicit_gpu = backend_name && *backend_name && strcmp(backend_name, "auto") &&
		strcmp(backend_name, "cpu");
	if (special_cpu && explicit_gpu && !cli.cpu_requested) {
		fprintf(stderr, "brainchop-core: --crop and --export-classes "
			"require the CPU backend\n");
		return 2;
	}
	int force_cpu = cli.cpu_requested || special_cpu ||
		(backend_name && !strcmp(backend_name, "cpu"));
	int automatic_backend = !backend_name || !*backend_name || !strcmp(backend_name, "auto");
	const bc_backend *backend = bc_backend_select(force_cpu, backend_name);
#if BC_HAS_PVE
	/* OpenCL is the one backend without tissue priors. Automatic selection
	 * falls back to CPU; an explicit request must fail, never consume
	 * uninitialized planes. */
#ifdef HAVE_OPENCL
	if (cli.pve && backend == &bc_opencl_backend) {
		if (explicit_gpu && !cli.cpu_requested) {
			fprintf(stderr, "brainchop-core: --pve requires a backend with tissue priors (CPU, CUDA, HIP, Metal, WebGPU or WebGL2)\n");
			return 2;
		}
		backend = &bc_cpu_backend;
	}
#endif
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
		return 1;
	}
	if (!bc_backend_adapter_valid(backend, cli.adapter)) return 1;

	bc_batch_job *jobs = NULL;
	int job_count = 0;
	int load_err = load_jobs(&cli, &jobs, &job_count);
	if (load_err) return load_err;
	float *weights = load_model_weights();
	if (!weights) {
		bc_batch_jobs_free(jobs, job_count);
		return 1;
	}
	fprintf(stderr, "brainchop-core: v%s, using %s backend", BC_VERSION, backend->name);
	if (cli.batch) fprintf(stderr, " (batch: %d scan%s)", job_count, job_count == 1 ? "" : "s");
	fputc('\n', stderr);
	if (cli.tune && !BC_TUNABLE_BACKEND(backend->name))
		fprintf(stderr, "brainchop-core: --tune has no effect on the %s backend; "
			"it does not tune its kernel shape\n", backend->name);

	bc_run run = { .weights = weights, .backend = backend, .allow_fallback = automatic_backend };
	int status = run_scans(jobs, job_count, &run, &cli);
	free(weights);
	bc_batch_jobs_free(jobs, job_count);
	return status;
}

int main(int argc, char **argv) {
	bc_cli_options cli;
	int status = bc_cli_parse(argc, argv, &cli);
	if (!status) status = run_cli(cli);
	else if (status == 1) status = 0;
	free(cli.inputs);
	return status;
}
