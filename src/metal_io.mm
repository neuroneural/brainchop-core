/* Experimental: conform's trilinear reslice + uint8 conversion on Metal.
   Opt-in via BRAINCHOPC_METAL_IO=1; any failure returns nonzero so the caller
   falls back to the CPU path. Buffers wrap the caller's page-aligned heap
   allocations (no copy) when possible. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_io.h"
#include <stdint.h>
#include <string.h>
#include <unistd.h>

static const char *bc_metal_io_source = R"(
#include <metal_stdlib>
using namespace metal;
struct bc_conform_args { float m[12]; int nx, ny, nz; uint n; };

/* Inputs are scalecrop output in [0, 255], so the float bits order as uints. */
kernel void bc_min_bits(device const uint *in [[buffer(0)]],
		device atomic_uint *mn [[buffer(1)]], constant bc_conform_args &a [[buffer(2)]],
		uint i [[thread_position_in_grid]], uint stride [[threads_per_grid]]) {
	uint m = 0xffffffffu;
	for (uint j = i; j < a.n; j += stride) m = min(m, in[j]);
	m = simd_min(m);
	if (simd_is_first()) atomic_fetch_min_explicit(mn, m, memory_order_relaxed);
}

/* conform.c reslice_rows (linear) + f32_to_u8_chunk, in the fma/lerp order
   that Apple clang -O3 -ffast-math -flto emits for it on arm64. The CPU result
   is compiler-dependent, so this is bit-exact only against that build. */
kernel void bc_conform_u8(device const float *in [[buffer(0)]],
		device uchar *out [[buffer(1)]], constant bc_conform_args &a [[buffer(2)]],
		device const uint *mn [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
	float x = g.x, y = g.y, z = g.z;
	float fxp = fma(x, a.m[0], fma(y, a.m[1], fma(z, a.m[2], a.m[3])));
	float fyp = fma(x, a.m[4], fma(y, a.m[5], fma(z, a.m[6], a.m[7])));
	float fzp = fma(x, a.m[8], fma(y, a.m[9], fma(z, a.m[10], a.m[11])));
	int ix = (int)floor(fxp), iy = (int)floor(fyp), iz = (int)floor(fzp);
	int nx = a.nx, nxy = a.nx * a.ny;
	float v;
	if (ix < 0 || iy < 0 || iz < 0 || ix+1 >= a.nx || iy+1 >= a.ny || iz+1 >= a.nz) {
		v = as_type<float>(mn[0]);
	} else {
		float dx = fxp-ix, dy = fyp-iy, dz = fzp-iz;
		float wy0 = 1-dy, wz0 = 1-dz;
		int p = ix + iy*nx + iz*nxy;
		float az = in[p] * wz0, cz = in[p+nx] * wz0;
		float ez = in[p+1] * wz0, gz = in[p+1+nx] * wz0;
		float ab = fma(in[p+nxy], dz, az), cd = fma(in[p+nx+nxy], dz, cz);
		float ef = fma(in[p+1+nxy], dz, ez), gh = fma(in[p+1+nx+nxy], dz, gz);
		float x0 = fma(ab, wy0, cd * dy);
		v = fma(dx, fma(ef, wy0, fma(gh, dy, -x0)), x0);
	}
	out[g.x + (g.y + g.z * 256u) * 256u] = !(v > 0.0f) ? 0 : v >= 255.0f ? 255 : (uchar)round(v);
}
)";

typedef struct {
	float m[12];
	int nx, ny, nz;
	uint32_t n;
} bc_conform_args;

static id<MTLDevice> g_device;
static id<MTLCommandQueue> g_queue;
static id<MTLComputePipelineState> g_min, g_conform;

static int metal_io_init(void) {
	static dispatch_once_t once;
	static int failed;
	dispatch_once(&once, ^{
		g_device = MTLCreateSystemDefaultDevice();
		if (!g_device) { failed = 1; return; }
		MTLCompileOptions *options = [MTLCompileOptions new];
		options.fastMathEnabled = NO;
		NSError *error = nil;
		id<MTLLibrary> lib = [g_device newLibraryWithSource:@(bc_metal_io_source)
			options:options error:&error];
		if (lib) {
			g_min = [g_device newComputePipelineStateWithFunction:
				[lib newFunctionWithName:@"bc_min_bits"] error:&error];
			g_conform = [g_device newComputePipelineStateWithFunction:
				[lib newFunctionWithName:@"bc_conform_u8"] error:&error];
		}
		g_queue = [g_device newCommandQueue];
		if (!g_min || !g_conform || !g_queue) {
			fprintf(stderr, "brainchop-core: Metal I/O init failed: %s\n",
				error ? error.localizedDescription.UTF8String : "unknown");
			failed = 1;
		}
	});
	return failed;
}

/* Wraps page-aligned heap memory without copying; malloc's large-allocation
   zone hands out whole pages, so rounding the length up stays in the mapping. */
static id<MTLBuffer> wrap(void *p, size_t bytes, int copy) {
	size_t page = (size_t)getpagesize();
	if (((uintptr_t)p & (page - 1)) == 0 && bytes >= (1u << 20))
		return [g_device newBufferWithBytesNoCopy:p length:(bytes + page - 1) & ~(page - 1)
			options:MTLResourceStorageModeShared deallocator:nil];
	if (copy) return [g_device newBufferWithBytes:p length:bytes options:MTLResourceStorageModeShared];
	return nil;
}

int bc_metal_conform_u8(const float *in, const int in_dim[3], const float out_to_in[3][4],
		uint8_t *out) {
	if (metal_io_init()) return 1;
	@autoreleasepool {
		size_t n = (size_t)in_dim[0] * in_dim[1] * in_dim[2];
		const size_t out_n = (size_t)256 * 256 * 256;
		bc_conform_args args;
		memcpy(args.m, out_to_in, sizeof(args.m));
		args.nx = in_dim[0]; args.ny = in_dim[1]; args.nz = in_dim[2];
		args.n = (uint32_t)n;
		id<MTLBuffer> src = wrap((void *)in, n * sizeof(float), 1);
		id<MTLBuffer> dst = wrap(out, out_n, 0);
		uint32_t init = 0xffffffffu;
		id<MTLBuffer> mn = [g_device newBufferWithBytes:&init length:4
			options:MTLResourceStorageModeShared];
		if (!src || !mn) return 1;
		int copy_out = !dst;
		if (copy_out) dst = [g_device newBufferWithLength:out_n options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> cb = [g_queue commandBuffer];
		id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
		[enc setComputePipelineState:g_min];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:mn offset:0 atIndex:1];
		[enc setBytes:&args length:sizeof(args) atIndex:2];
		[enc dispatchThreads:MTLSizeMake(64 * 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[enc setComputePipelineState:g_conform];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBuffer:mn offset:0 atIndex:3];
		[enc dispatchThreads:MTLSizeMake(256, 256, 256) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
		[enc endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		if (cb.status != MTLCommandBufferStatusCompleted) return 1;
		if (copy_out) memcpy(out, dst.contents, out_n);
	}
	return 0;
}
