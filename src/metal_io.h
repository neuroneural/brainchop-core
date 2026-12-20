#ifndef BC_METAL_IO_H
#define BC_METAL_IO_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Trilinear conform reslice of scaled [0, 255] input onto 256^3 uint8 `out`.
   Nonzero on failure; the caller then runs the CPU path. */
int bc_metal_conform_u8(const float *in, const int in_dim[3], const float out_to_in[3][4],
	uint8_t *out);
#ifdef __cplusplus
}
#endif
#endif
