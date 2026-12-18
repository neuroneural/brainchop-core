/*
 * Dedicated ThreadSanitizer, LeakSanitizer, and determinism stress test for
 * Track 2 (--pve parallel post-processing):
 *   1. Parallel 4-file nifti_image_write_status + readback verification
 *      across compressed (.nii.gz) and uncompressed (.nii) NIfTI-1 files.
 *   2. Fused 4-plane trilinear reslice + uint8 quantize
 *      (brainchopc_pve_reslice_u8) under both save_conform=1 and save_conform=0,
 *      asserting byte-exact parity against 4x brainchopc_reslice(..., 1).
 *   3. Parallel bc_cat_lite_priors + cl_retain_support (equal-size
 *      last-component tie-break & z-slab seam merging) + bc_cat_lite_fit_report
 *      determinism across thread counts (1 vs 8 vs 16).
 *
 * Uses the repo's #define main brainchopc_cli_main pattern (matching
 * test/label_resample_check.c) so brainchopc_pve_reslice_u8 and conform.c's
 * helpers in brainchopc.c are covered under TSan without adding test-only
 * entry points to production code.
 */
#define main brainchopc_cli_main
#include "../src/brainchopc.c"
#undef main

#if !BC_HAS_PVE
int main(void) {
	fprintf(stderr, "pve_tsan_check: this model has no PVE mode\n");
	return 77;
}
#else

static nifti_image *make_test_header(int nx, int ny, int nz,
		double m00, double m01, double m02, double m03,
		double m10, double m11, double m12, double m13,
		double m20, double m21, double m22, double m23,
		double dx, double dy, double dz) {
	nifti_image *nim = (nifti_image *)calloc(1, sizeof(*nim));
	if (!nim) return NULL;
	nim->ndim = nim->dim[0] = 3;
	nim->nx = nim->dim[1] = nx;
	nim->ny = nim->dim[2] = ny;
	nim->nz = nim->dim[3] = nz;
	nim->nt = nim->dim[4] = 1;
	nim->nu = nim->dim[5] = 1;
	nim->nv = nim->dim[6] = 1;
	nim->nw = nim->dim[7] = 1;
	nim->nvox = (int64_t)nx * (int64_t)ny * (int64_t)nz;
	nim->nifti_type = NIFTI_FTYPE_NIFTI1_1;
	nim->datatype = DT_UINT8;
	nim->nbyper = 1;
	nim->dx = nim->pixdim[1] = dx;
	nim->dy = nim->pixdim[2] = dy;
	nim->dz = nim->pixdim[3] = dz;
	nim->dt = nim->pixdim[4] = 1.0;
	nim->du = nim->pixdim[5] = 1.0;
	nim->dv = nim->pixdim[6] = 1.0;
	nim->dw = nim->pixdim[7] = 1.0;
	nim->scl_slope = 1.0f / 255.0f;
	nim->scl_inter = 0.0;
	nim->cal_min = 0.0;
	nim->cal_max = 1.0;
	nim->xyz_units = NIFTI_UNITS_MM;
	nim->qform_code = NIFTI_XFORM_SCANNER_ANAT;
	nim->sform_code = NIFTI_XFORM_SCANNER_ANAT;
	nim->sto_xyz.m[0][0] = m00; nim->sto_xyz.m[0][1] = m01;
	nim->sto_xyz.m[0][2] = m02; nim->sto_xyz.m[0][3] = m03;
	nim->sto_xyz.m[1][0] = m10; nim->sto_xyz.m[1][1] = m11;
	nim->sto_xyz.m[1][2] = m12; nim->sto_xyz.m[1][3] = m13;
	nim->sto_xyz.m[2][0] = m20; nim->sto_xyz.m[2][1] = m21;
	nim->sto_xyz.m[2][2] = m22; nim->sto_xyz.m[2][3] = m23;
	nim->sto_xyz.m[3][0] = 0.0; nim->sto_xyz.m[3][1] = 0.0;
	nim->sto_xyz.m[3][2] = 0.0; nim->sto_xyz.m[3][3] = 1.0;
	nim->qto_xyz = nim->sto_xyz;
	double qdx = dx, qdy = dy, qdz = dz;
	nifti_dmat44_to_quatern(nim->sto_xyz,
		&nim->quatern_b, &nim->quatern_c, &nim->quatern_d,
		&nim->qoffset_x, &nim->qoffset_y, &nim->qoffset_z,
		&qdx, &qdy, &qdz, &nim->qfac);
	nim->sto_ijk = nifti_dmat44_inverse(nim->sto_xyz);
	nim->qto_ijk = nim->sto_ijk;
	nim->byteorder = nifti_short_order();
	nim->iname_offset = 352;
	return nim;
}

typedef struct {
	const nifti_image *hdr_template;
	const char *prefix;
	const char *ext;
	int round;
	uint8_t *buf[4];
	char paths[4][4608];
	int failed[4];
	char expected_descrip[80];
} pve_write_stress_ctx;

static void pve_write_stress_worker(void *context, int lo, int hi) {
	pve_write_stress_ctx *ctx = (pve_write_stress_ctx *)context;
	const size_t nvox = (size_t)ctx->hdr_template->nvox;
	for (int i = lo; i <= hi; i++) {
		ctx->failed[i] = 1;
		int n = snprintf(ctx->paths[i], sizeof(ctx->paths[i]),
			"%s_r%d_s%d%s", ctx->prefix, ctx->round, i, ctx->ext);
		if (n < 0 || n >= (int)sizeof(ctx->paths[i])) continue;
		nifti_image *img = copy_header(ctx->hdr_template);
		if (!img) continue;
		uint8_t *data = (uint8_t *)malloc(nvox);
		if (!data) { nifti_image_free(img); continue; }
		memcpy(data, ctx->buf[i], nvox);
		img->data = data;
		memcpy(img->descrip, ctx->expected_descrip, sizeof(img->descrip));
		ctx->failed[i] = nifti_set_filenames(img, ctx->paths[i], 0, 1) ||
			nifti_image_write_status(img);
		nifti_image_free(img);
	}
}

static int test_parallel_nifti_writes(const char *prefix) {
	const int nx = 64, ny = 64, nz = 64;
	const size_t nvox = (size_t)nx * (size_t)ny * (size_t)nz;
	nifti_image *hdr = make_test_header(nx, ny, nz,
		-1.0, 0.0, 0.0, 32.0,
		 0.0, 0.0, 1.0, -32.0,
		 0.0,-1.0, 0.0, 32.0,
		1.0, 1.0, 1.0);
	if (!hdr) return 1;

	pve_write_stress_ctx ctx;
	memset(&ctx, 0, sizeof(ctx));
	ctx.hdr_template = hdr;
	ctx.prefix = prefix;
	format_provenance_descrip(ctx.expected_descrip, "cpu", 1, 1);

	for (int s = 0; s < 4; s++) {
		ctx.buf[s] = (uint8_t *)malloc(nvox);
		if (!ctx.buf[s]) {
			for (int k = 0; k < s; k++) free(ctx.buf[k]);
			nifti_image_free(hdr);
			return 1;
		}
	}

	int status = 0;
	for (int round = 0; round < 5 && !status; round++) {
		ctx.round = round;
		ctx.ext = (round < 4) ? ".nii.gz" : ".nii";
		for (int s = 0; s < 4; s++) {
			for (size_t i = 0; i < nvox; i++)
				ctx.buf[s][i] = (uint8_t)((i * (size_t)(s + 3) + (size_t)round * 41u + (size_t)s * 17u) & 0xffu);
		}
		bc_parallel_for(0, 3, 1, pve_write_stress_worker, &ctx);
		for (int s = 0; s < 4; s++) {
			if (ctx.failed[s]) {
				fprintf(stderr, "pve_tsan_check: parallel write failed round=%d slot=%d\n", round, s);
				status = 1;
				continue;
			}
			nifti_image *rd = nifti_image_read(ctx.paths[s], 1);
			if (!rd) {
				fprintf(stderr, "pve_tsan_check: readback failed %s\n", ctx.paths[s]);
				status = 1;
			} else {
				if (rd->nx != nx || rd->ny != ny || rd->nz != nz ||
						(size_t)rd->nvox != nvox ||
						rd->datatype != DT_UINT8 || rd->nbyper != 1 ||
						fabs(rd->scl_slope - (double)(1.0f / 255.0f)) > 1e-7 ||
						rd->scl_inter != 0.0 || rd->cal_min != 0.0 || rd->cal_max != 1.0 ||
						strcmp(rd->descrip, ctx.expected_descrip) != 0 ||
						memcmp(rd->data, ctx.buf[s], nvox) != 0) {
					fprintf(stderr, "pve_tsan_check: readback mismatch round=%d slot=%d\n", round, s);
					status = 1;
				}
				nifti_image_free(rd);
			}
			remove(ctx.paths[s]);
		}
	}

	for (int s = 0; s < 4; s++) free(ctx.buf[s]);
	nifti_image_free(hdr);
	return status;
}

static uint8_t ref_quant_u8(float v) {
	if (!(v > 0.0f)) v = 0.0f;
	if (v > 1.0f) v = 1.0f;
	return (uint8_t)(v * 255.0f + 0.5f);
}

static int test_reslice_u8_parity(const nifti_image *conformed_hdr,
		const nifti_image *original_hdr, const float *planes_4,
		uint8_t *out_qnat_capture[4]) {
	const size_t in_nvox = (size_t)conformed_hdr->nvox;
	const size_t out_nvox = (size_t)original_hdr->nvox;
	const float *ptrs[4] = {
		planes_4,
		planes_4 + in_nvox,
		planes_4 + 2 * in_nvox,
		planes_4 + 3 * in_nvox
	};

	/* 1. save_conform = 1 fast path */
	nifti_image *hdr_conf = copy_header(conformed_hdr);
	if (!hdr_conf) return 1;
	uint8_t *qconf[4] = { NULL, NULL, NULL, NULL };
	if (brainchopc_pve_reslice_u8(conformed_hdr, original_hdr, ptrs, 1, hdr_conf, qconf)) {
		fprintf(stderr, "pve_tsan_check: brainchopc_pve_reslice_u8 save_conform=1 failed\n");
		nifti_image_free(hdr_conf);
		return 1;
	}
	int status = 0;
	if (hdr_conf->nx != conformed_hdr->nx || hdr_conf->ny != conformed_hdr->ny ||
			hdr_conf->nz != conformed_hdr->nz || hdr_conf->datatype != DT_UINT8 ||
			hdr_conf->nbyper != 1 ||
			fabs(hdr_conf->scl_slope - (double)(1.0f / 255.0f)) > 1e-7 ||
			hdr_conf->scl_inter != 0.0 || hdr_conf->cal_min != 0.0 ||
			hdr_conf->cal_max != 1.0 || hdr_conf->intent_code != NIFTI_INTENT_NONE) {
		fprintf(stderr, "pve_tsan_check: save_conform=1 header mismatch\n");
		status = 1;
	}
	for (int p = 0; p < 4 && !status; p++) {
		if (!qconf[p]) { status = 1; break; }
		for (size_t i = 0; i < in_nvox; i++) {
			if (qconf[p][i] != ref_quant_u8(ptrs[p][i])) {
				fprintf(stderr, "pve_tsan_check: save_conform=1 quant mismatch plane=%d idx=%zu\n", p, i);
				status = 1;
				break;
			}
		}
	}
	for (int p = 0; p < 4; p++) free(qconf[p]);
	nifti_image_free(hdr_conf);
	if (status) return 1;

	/* 2. save_conform = 0 native reslice path vs 4x brainchopc_reslice(..., 1) */
	nifti_image *hdr_nat = copy_header(conformed_hdr);
	if (!hdr_nat) return 1;
	uint8_t *qnat[4] = { NULL, NULL, NULL, NULL };
	if (brainchopc_pve_reslice_u8(conformed_hdr, original_hdr, ptrs, 0, hdr_nat, qnat)) {
		fprintf(stderr, "pve_tsan_check: brainchopc_pve_reslice_u8 save_conform=0 failed\n");
		nifti_image_free(hdr_nat);
		return 1;
	}
	if (hdr_nat->nx != original_hdr->nx || hdr_nat->ny != original_hdr->ny ||
			hdr_nat->nz != original_hdr->nz || hdr_nat->datatype != DT_UINT8 ||
			hdr_nat->nbyper != 1 ||
			fabs(hdr_nat->scl_slope - (double)(1.0f / 255.0f)) > 1e-7 ||
			hdr_nat->scl_inter != 0.0 || hdr_nat->cal_min != 0.0 ||
			hdr_nat->cal_max != 1.0 || hdr_nat->intent_code != NIFTI_INTENT_NONE ||
			hdr_nat->dx != original_hdr->dx || hdr_nat->dy != original_hdr->dy ||
			hdr_nat->dz != original_hdr->dz) {
		fprintf(stderr, "pve_tsan_check: save_conform=0 header mismatch\n");
		status = 1;
	}

	uint8_t *ref_q = (uint8_t *)malloc(out_nvox);
	if (!ref_q) status = 1;
	for (int p = 0; p < 4 && !status; p++) {
		nifti_image *ref = copy_header(conformed_hdr);
		float *fdata = (float *)malloc(in_nvox * sizeof(*fdata));
		if (!ref || !fdata) {
			free(fdata); nifti_image_free(ref); status = 1; break;
		}
		memcpy(fdata, ptrs[p], in_nvox * sizeof(*fdata));
		ref->data = fdata;
		ref->datatype = DT_FLOAT32;
		ref->nbyper = (int)sizeof(float);
		ref->scl_slope = 1.0;
		ref->scl_inter = 0.0;
		if (brainchopc_reslice(ref, original_hdr, 1)) {
			nifti_image_free(ref); status = 1; break;
		}
		if (p == 0 && (memcmp(&hdr_nat->sto_xyz, &ref->sto_xyz, sizeof(nifti_dmat44)) != 0 ||
				hdr_nat->qform_code != ref->qform_code ||
				hdr_nat->sform_code != ref->sform_code)) {
			fprintf(stderr, "pve_tsan_check: save_conform=0 affine/xform code mismatch\n");
			nifti_image_free(ref); status = 1; break;
		}
		const float *rf = (const float *)ref->data;
		for (size_t i = 0; i < out_nvox; i++) ref_q[i] = ref_quant_u8(rf[i]);
		if (memcmp(qnat[p], ref_q, out_nvox) != 0) {
			for (size_t i = 0; i < out_nvox; i++) {
				if (qnat[p][i] != ref_q[i]) {
					fprintf(stderr, "pve_tsan_check: fused reslice mismatch plane=%d idx=%zu got=%u ref=%u\n",
						p, i, (unsigned)qnat[p][i], (unsigned)ref_q[i]);
					break;
				}
			}
			status = 1;
		}
		nifti_image_free(ref);
	}
	free(ref_q);
	nifti_image_free(hdr_nat);
	if (!status && out_qnat_capture) {
		for (int p = 0; p < 4; p++) out_qnat_capture[p] = qnat[p];
	} else {
		for (int p = 0; p < 4; p++) free(qnat[p]);
	}
	return status;
}

static void fill_synthetic_voxel(float *planes, float *intensity, size_t nvox,
		int nx, int ny, int x, int y, int z) {
	size_t idx = (size_t)x + (size_t)y * (size_t)nx + (size_t)z * (size_t)nx * (size_t)ny;
	int cls = (x + y + z) % 3;
	float bias = 0.05f * ((float)z / 64.0f - 0.5f);
	if (cls == 0) {
		planes[idx] = 0.10f;              /* gm */
		planes[nvox + idx] = 0.05f;       /* wm */
		planes[2 * nvox + idx] = 0.85f;   /* csf */
		intensity[idx] = 0.20f + bias;
	} else if (cls == 1) {
		planes[idx] = 0.85f;              /* gm */
		planes[nvox + idx] = 0.10f;       /* wm */
		planes[2 * nvox + idx] = 0.05f;   /* csf */
		intensity[idx] = 0.50f + bias;
	} else {
		planes[idx] = 0.10f;              /* gm */
		planes[nvox + idx] = 0.85f;       /* wm */
		planes[2 * nvox + idx] = 0.05f;   /* csf */
		intensity[idx] = 0.80f + bias;
	}
	planes[3 * nvox + idx] = 1.0f;
}

static int test_cat_lite_and_reslice(const char *out_bin_path) {
	const int nx = 64, ny = 64, nz = 64;
	const size_t dim[3] = { (size_t)nx, (size_t)ny, (size_t)nz };
	const size_t nvox = dim[0] * dim[1] * dim[2];

	/* 1. Exercise bc_cat_lite_priors under TSan on a dedicated buffer. */
	float *priors_buf = (float *)calloc(nvox * BC_PVE_PLANES, sizeof(*priors_buf));
	float *planes = (float *)calloc(nvox * BC_PVE_PLANES, sizeof(*planes));
	float *intensity = (float *)calloc(nvox, sizeof(*intensity));
	if (!priors_buf || !planes || !intensity) {
		free(priors_buf); free(planes); free(intensity);
		return 1;
	}

	/* Component A (earlier in raster order): x in [2..21], y in [2..21], z in [2..25] => 9600 voxels */
	for (int z = 2; z <= 25; z++)
		for (int y = 2; y <= 21; y++)
			for (int x = 2; x <= 21; x++)
				fill_synthetic_voxel(planes, intensity, nvox, nx, ny, x, y, z);

	/* Component B (later in raster order, tied size): x in [36..55], y in [36..55], z in [36..59] => 9600 voxels */
	for (int z = 36; z <= 59; z++)
		for (int y = 36; y <= 55; y++)
			for (int x = 36; x <= 55; x++)
				fill_synthetic_voxel(planes, intensity, nvox, nx, ny, x, y, z);

	/* Island 1 (spans z-slabs 28..31): x in [4..7], y in [4..7], z in [28..31] => 64 voxels */
	for (int z = 28; z <= 31; z++)
		for (int y = 4; y <= 7; y++)
			for (int x = 4; x <= 7; x++)
				fill_synthetic_voxel(planes, intensity, nvox, nx, ny, x, y, z);

	/* 3 small disconnected islands (4 voxels total; z=34 keeps >=2 slice gap from Island 1 z<=31 and Component B z>=36) */
	fill_synthetic_voxel(planes, intensity, nvox, nx, ny, 60, 10, 10);
	fill_synthetic_voxel(planes, intensity, nvox, nx, ny, 10, 60, 30);
	fill_synthetic_voxel(planes, intensity, nvox, nx, ny, 5, 5, 34);
	fill_synthetic_voxel(planes, intensity, nvox, nx, ny, 5, 6, 34);

	memcpy(priors_buf, planes, nvox * BC_PVE_PLANES * sizeof(*planes));
	if (bc_cat_lite_priors(priors_buf, dim)) {
		fprintf(stderr, "pve_tsan_check: bc_cat_lite_priors failed\n");
		free(priors_buf); free(planes); free(intensity);
		return 1;
	}

	bc_cat_lite_report report;
	memset(&report, 0, sizeof(report));
	if (bc_cat_lite_fit_report(planes, intensity, dim, &report)) {
		fprintf(stderr, "pve_tsan_check: bc_cat_lite_fit_report failed\n");
		free(priors_buf); free(planes); free(intensity);
		return 1;
	}

	if (report.component_count != 6 || report.removed_voxels != 9668 ||
			report.applied != 1 || report.refusal != 0) {
		fprintf(stderr,
			"pve_tsan_check: unexpected report (components=%u removed=%u applied=%d refusal=%d)\n",
			report.component_count, report.removed_voxels, report.applied, report.refusal);
		free(priors_buf); free(planes); free(intensity);
		return 1;
	}

	/* Verify Component A (tied earlier component) was zeroed and Component B (last) was retained. */
	int status = 0;
	for (int z = 2; z <= 25 && !status; z++)
		for (int y = 2; y <= 21 && !status; y++)
			for (int x = 2; x <= 21; x++) {
				size_t idx = (size_t)x + (size_t)y * (size_t)nx + (size_t)z * (size_t)nx * (size_t)ny;
				if (planes[idx] != 0.0f || planes[nvox + idx] != 0.0f || planes[2 * nvox + idx] != 0.0f) {
					fprintf(stderr, "pve_tsan_check: earlier tied component A not removed at (%d,%d,%d)\n", x, y, z);
					status = 1;
					break;
				}
			}
	size_t retained_nonzero = 0;
	for (int z = 36; z <= 59 && !status; z++)
		for (int y = 36; y <= 55; y++)
			for (int x = 36; x <= 55; x++) {
				size_t idx = (size_t)x + (size_t)y * (size_t)nx + (size_t)z * (size_t)nx * (size_t)ny;
				if (planes[idx] + planes[nvox + idx] + planes[2 * nvox + idx] > 0.0f)
					retained_nonzero++;
			}
	if (!status && retained_nonzero != 9600) {
		fprintf(stderr, "pve_tsan_check: expected 9600 retained voxels in component B, got %zu\n",
			retained_nonzero);
		status = 1;
	}

	/* 2. Build 4th brain = gm + wm plane and exercise brainchopc_pve_reslice_u8. */
	for (size_t i = 0; i < nvox; i++)
		planes[3 * nvox + i] = planes[i] + planes[nvox + i];
	/* Inject slight boundary out-of-range values on a few unused edge voxels to exercise clamp + mn fill. */
	planes[0] = -0.02f;
	planes[1] = 1.03f;

	nifti_image *conformed_hdr = make_test_header(nx, ny, nz,
		-1.0, 0.0, 0.0, 32.0,
		 0.0, 0.0, 1.0, -32.0,
		 0.0,-1.0, 0.0, 32.0,
		1.0, 1.0, 1.0);
	/* 2 mm anisotropic shifted+tilted native target grid */
	nifti_image *original_hdr = make_test_header(32, 40, 48,
		 1.98, 0.14, 0.00, -31.5,
		-0.14, 1.98, 0.10, -39.0,
		 0.00,-0.10, 2.09, -48.0,
		2.0, 2.0, 2.1);

	uint8_t *qnat_capture[4] = { NULL, NULL, NULL, NULL };
	if (!status && (!conformed_hdr || !original_hdr ||
			test_reslice_u8_parity(conformed_hdr, original_hdr, planes, qnat_capture))) {
		status = 1;
	}

	if (!status && out_bin_path && *out_bin_path) {
		const size_t orig_nvox = (size_t)original_hdr->nvox;
		FILE *f = fopen(out_bin_path, "wb");
		int ok = f != NULL;
		if (ok) {
			ok = fwrite(&report, sizeof(report), 1, f) == 1 &&
				fwrite(priors_buf, sizeof(float), 3 * nvox, f) == 3 * nvox &&
				fwrite(planes, sizeof(float), 3 * nvox, f) == 3 * nvox &&
				fwrite(qnat_capture[0], 1, orig_nvox, f) == orig_nvox &&
				fwrite(qnat_capture[1], 1, orig_nvox, f) == orig_nvox &&
				fwrite(qnat_capture[2], 1, orig_nvox, f) == orig_nvox &&
				fwrite(qnat_capture[3], 1, orig_nvox, f) == orig_nvox;
			if (fclose(f) != 0) ok = 0;
		}
		if (!ok) {
			fprintf(stderr, "pve_tsan_check: failed writing serialized output %s\n", out_bin_path);
			status = 1;
		}
	}

	for (int p = 0; p < 4; p++) free(qnat_capture[p]);
	nifti_image_free(conformed_hdr);
	nifti_image_free(original_hdr);
	free(priors_buf);
	free(planes);
	free(intensity);
	return status;
}

int main(int argc, char **argv) {
	const char *out_bin = (argc > 1 && argv[1][0]) ? argv[1] : NULL;
	const char *io_prefix = (argc > 2 && argv[2][0]) ? argv[2] : "/tmp/bc_pve_tsan_io";
	printf("pve_tsan_check: participants=%d\n", bc_threads_count());
	if (test_parallel_nifti_writes(io_prefix)) return 1;
	if (test_cat_lite_and_reslice(out_bin)) return 1;
	printf("pve_tsan_check: PASS\n");
	return 0;
}
#endif
