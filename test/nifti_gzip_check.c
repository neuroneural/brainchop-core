/*
 * nifti_gzip_check.c - Unit tests for libdeflate / zlib .nii.gz I/O in nifti_io.c
 *
 * Covers:
 *   1. Single-member .nii.gz read/write round-trip and bit-exact parity vs system zlib
 *      (including deterministic output, header-only reads, and NIfTI-1 extensions).
 *   2. Multi-member .nii.gz (pigz/bgzip/concatenated streams, unequal member sizes,
 *      small trailing ISIZE triggering buffer growth, and empty BGZF-style EOF member).
 *   3. Corrupt and truncated .nii.gz rejection (empty, short, bad magic, truncated stream,
 *      missing trailer, bit-flipped payload, bad CRC32, bad ISIZE, trailing garbage,
 *      truncated NIfTI voxel payload, bogus huge ISIZE).
 *   4. Large 4D float32 (--pve-shaped) .nii.gz round-trip verified against system zlib.
 *   5. Unwritable output path error reporting.
 */

#include "nifti_io.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

static void die(const char *msg) {
	fprintf(stderr, "FAIL: %s\n", msg);
	exit(1);
}

static unsigned char *read_raw_file(const char *path, size_t *out_len) {
	FILE *f = fopen(path, "rb");
	if (!f) return NULL;
	if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
	long sz = ftell(f);
	if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
	unsigned char *buf = (unsigned char *)malloc((size_t)sz + 1);
	if (!buf) { fclose(f); return NULL; }
	if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
		free(buf);
		fclose(f);
		return NULL;
	}
	fclose(f);
	*out_len = (size_t)sz;
	return buf;
}

static void write_raw_file(const char *path, const void *buf, size_t len) {
	FILE *f = fopen(path, "wb");
	if (!f) die("cannot open temp file for writing");
	if (len > 0 && fwrite(buf, 1, len, f) != len) {
		fclose(f);
		die("short write to temp file");
	}
	if (fclose(f) != 0) die("fclose failed on temp file");
}

/* Independent system-zlib gunzip into heap buffer for oracle comparison. */
static unsigned char *zlib_gunzip_all(const char *path, size_t *out_len) {
	gzFile gz = gzopen(path, "rb");
	if (!gz) return NULL;
	size_t cap = 65536, len = 0;
	unsigned char *buf = (unsigned char *)malloc(cap);
	if (!buf) { gzclose(gz); return NULL; }
	for (;;) {
		if (len == cap) {
			cap *= 2;
			unsigned char *nb = (unsigned char *)realloc(buf, cap);
			if (!nb) { free(buf); gzclose(gz); return NULL; }
			buf = nb;
		}
		int n = gzread(gz, buf + len, (unsigned)(cap - len));
		if (n < 0) { free(buf); gzclose(gz); return NULL; }
		if (n == 0) break;
		len += (size_t)n;
	}
	if (gzclose(gz) != Z_OK) { free(buf); return NULL; }
	*out_len = len;
	return buf;
}

/* Compress one standalone gzip member using system zlib. */
static unsigned char *zlib_gzip_member(const unsigned char *in, size_t in_len, size_t *out_len) {
	z_stream zs;
	memset(&zs, 0, sizeof(zs));
	if (deflateInit2(&zs, 6, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK)
		die("deflateInit2 failed");
	uLong bound = deflateBound(&zs, (uLong)in_len) + 64;
	unsigned char *out = (unsigned char *)malloc((size_t)bound);
	if (!out) die("malloc failed in zlib_gzip_member");
	zs.next_in = (Bytef *)in;
	zs.avail_in = (uInt)in_len;
	zs.next_out = out;
	zs.avail_out = (uInt)bound;
	int ret = deflate(&zs, Z_FINISH);
	if (ret != Z_STREAM_END) die("deflate Z_FINISH did not reach Z_STREAM_END");
	*out_len = (size_t)zs.total_out;
	deflateEnd(&zs);
	return out;
}

static void check_fixture_parity(const char *fixture, const char *tmpdir) {
	size_t zlen = 0;
	unsigned char *zraw = zlib_gunzip_all(fixture, &zlen);
	if (!zraw || zlen < 352) die("zlib oracle failed to gunzip fixture");

	/* Header-only read */
	nifti_image *hdr_only = nifti_image_read(fixture, 0);
	if (!hdr_only) die("header-only nifti_image_read failed");
	if (hdr_only->data != NULL) die("header-only read unexpectedly populated data");

	/* Full read */
	nifti_image *nim = nifti_image_read(fixture, 1);
	if (!nim || !nim->data) die("full nifti_image_read failed");
	if (nim->nx != hdr_only->nx || nim->ny != hdr_only->ny || nim->nz != hdr_only->nz ||
	    nim->datatype != hdr_only->datatype)
		die("header-only and full read metadata disagree");
	nifti_image_free(hdr_only);

	size_t ntot = (size_t)nim->nvox * (size_t)nim->nbyper;
	size_t ioff = (size_t)nim->iname_offset;
	if (ioff + ntot > zlen) die("fixture size mismatch vs zlib oracle");
	if (memcmp(nim->data, zraw + ioff, ntot) != 0)
		die("read voxel payload differs from system zlib oracle");

	/* Round-trip write #1 and #2 (verify determinism + zlib interoperability) */
	char p1[512], p2[512];
	snprintf(p1, sizeof(p1), "%s/bc-gz-rt1.nii.gz", tmpdir);
	snprintf(p2, sizeof(p2), "%s/bc-gz-rt2.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, p1, 0, 1) || nifti_image_write_status(nim) != 0)
		die("nifti_image_write_status failed (rt1)");
	if (nifti_set_filenames(nim, p2, 0, 1) || nifti_image_write_status(nim) != 0)
		die("nifti_image_write_status failed (rt2)");

	/* Deterministic compressed output */
	size_t c1_len = 0, c2_len = 0;
	unsigned char *c1 = read_raw_file(p1, &c1_len);
	unsigned char *c2 = read_raw_file(p2, &c2_len);
	if (!c1 || !c2 || c1_len != c2_len || memcmp(c1, c2, c1_len) != 0)
		die("repeated .nii.gz writes are not byte-identical");
	/* Verify single-member canonical RFC 1952 gzip stream via zlib inflateInit2(15+16) */
	z_stream zs;
	memset(&zs, 0, sizeof(zs));
	if (inflateInit2(&zs, 15 + 16) != Z_OK) die("inflateInit2(15+16) failed");
	zs.next_in = c1;
	zs.avail_in = (uInt)c1_len;
	unsigned char *infl_buf = (unsigned char *)malloc(352 + ntot + 64);
	if (!infl_buf) die("malloc infl_buf");
	zs.next_out = infl_buf;
	zs.avail_out = (uInt)(352 + ntot + 64);
	int iret = inflate(&zs, Z_FINISH);
	if (iret != Z_STREAM_END || zs.total_in != (uLong)c1_len || zs.total_out != (uLong)(352 + ntot))
		die("written .nii.gz is not a single canonical RFC 1952 gzip member");
	if (memcmp(infl_buf + 352, zraw + ioff, ntot) != 0)
		die("zlib single-member inflate voxel mismatch");
	inflateEnd(&zs);
	free(infl_buf);

	free(c1);
	free(c2);

	/* System zlib must decompress our written file identically to original header+voxels */
	size_t zrt_len = 0;
	unsigned char *zrt = zlib_gunzip_all(p1, &zrt_len);
	if (!zrt || zrt_len < 352 + ntot) die("zlib failed to gunzip written .nii.gz");
	if (memcmp(zrt + 352, zraw + ioff, ntot) != 0)
		die("written .nii.gz voxel bytes differ when decompressed by system zlib");

	/* Re-read with nifti_image_read and verify exact metadata + voxels */
	nifti_image *nim2 = nifti_image_read(p1, 1);
	if (!nim2 || !nim2->data) die("re-read of written .nii.gz failed");
	if (nim2->ndim != nim->ndim || nim2->nx != nim->nx || nim2->ny != nim->ny ||
	    nim2->nz != nim->nz || nim2->nt != nim->nt || nim2->datatype != nim->datatype ||
	    nim2->nbyper != nim->nbyper || nim2->qform_code != nim->qform_code ||
	    nim2->sform_code != nim->sform_code ||
	    memcmp(&nim2->sto_xyz, &nim->sto_xyz, sizeof(nim->sto_xyz)) != 0 ||
	    memcmp(nim2->data, nim->data, ntot) != 0)
		die("round-tripped nifti_image differs from original");

	nifti_image_free(nim2);
	nifti_image_free(nim);
	free(zrt);
	free(zraw);
	remove(p1);
	remove(p2);
}

static void check_extensions_roundtrip(const char *fixture, const char *tmpdir) {
	nifti_image *nim = nifti_image_read(fixture, 1);
	if (!nim || !nim->data) die("extension test: read fixture failed");
	size_t ntot = (size_t)nim->nvox * (size_t)nim->nbyper;

	/* Attach a valid 32-byte NIfTI-1 extension (esize must be multiple of 16, >= 16). */
	nifti1_extension *ext = (nifti1_extension *)calloc(1, sizeof(*ext));
	if (!ext) die("alloc ext");
	ext->esize = 32;
	ext->ecode = 6; /* comment */
	ext->edata = (char *)calloc(1, 24);
	if (!ext->edata) die("alloc edata");
	memcpy(ext->edata, "libdeflate-ext-test-123", 23);
	nim->num_ext = 1;
	nim->ext_list = ext;

	char path[512];
	snprintf(path, sizeof(path), "%s/bc-gz-ext.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, path, 0, 1) || nifti_image_write_status(nim) != 0)
		die("extension test: write failed");

	/* Verify via zlib that offset = 352 + 32 = 384 and extension bytes are intact */
	size_t zlen = 0;
	unsigned char *zraw = zlib_gunzip_all(path, &zlen);
	if (!zraw || zlen != 384 + ntot) die("extension test: unexpected decompressed size");
	if (zraw[348] != 1) die("extension test: extender flag not set");
	if (memcmp(zraw + 384, nim->data, ntot) != 0) die("extension test: voxel mismatch");
	free(zraw);

	/* Re-read via nifti_image_read */
	nifti_image *rd = nifti_image_read(path, 1);
	if (!rd || !rd->data) die("extension test: re-read failed");
	if (rd->num_ext != 1 || !rd->ext_list || rd->ext_list[0].esize != 32 ||
	    rd->ext_list[0].ecode != 6 ||
	    memcmp(rd->ext_list[0].edata, "libdeflate-ext-test-123", 23) != 0)
		die("extension test: extension metadata/payload corrupted");
	if (memcmp(rd->data, nim->data, ntot) != 0)
		die("extension test: re-read voxels differ");

	nifti_image_free(rd);
	nifti_image_free(nim);
	remove(path);

	/* Also verify >65535-byte header+extension prefix (exercises multi-stored-block path). */
	nim = nifti_image_read(fixture, 1);
	if (!nim || !nim->data) die("large extension test: read fixture failed");
	ntot = (size_t)nim->nvox * (size_t)nim->nbyper;
	nifti1_extension *big_ext = (nifti1_extension *)calloc(1, sizeof(*big_ext));
	if (!big_ext) die("alloc big_ext");
	big_ext->esize = 80000; /* multiple of 16, > 65535 */
	big_ext->ecode = 6;
	big_ext->edata = (char *)malloc(80000 - 8);
	if (!big_ext->edata) die("alloc big_ext edata");
	for (size_t i = 0; i < 80000 - 8; i++)
		big_ext->edata[i] = (char)('A' + (i % 26));
	nim->num_ext = 1;
	nim->ext_list = big_ext;
	snprintf(path, sizeof(path), "%s/bc-gz-bigext.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, path, 0, 1) || nifti_image_write_status(nim) != 0)
		die("large extension test: write failed");
	zraw = zlib_gunzip_all(path, &zlen);
	if (!zraw || zlen != 352 + 80000 + ntot) die("large extension test: unexpected decompressed size");
	if (memcmp(zraw + 352 + 80000, nim->data, ntot) != 0) die("large extension test: voxel mismatch");
	free(zraw);
	rd = nifti_image_read(path, 1);
	if (!rd || !rd->data || rd->num_ext != 1 || rd->ext_list[0].esize != 80000 ||
	    memcmp(rd->ext_list[0].edata, big_ext->edata, 80000 - 8) != 0 ||
	    memcmp(rd->data, nim->data, ntot) != 0)
		die("large extension test: re-read mismatch");
	nifti_image_free(rd);
	nifti_image_free(nim);
	remove(path);
}

static void check_multimember(const char *fixture, const char *tmpdir) {
	size_t raw_len = 0;
	unsigned char *raw = zlib_gunzip_all(fixture, &raw_len);
	if (!raw || raw_len < 100000) die("multimember: oracle read failed");

	/* Case A: 5 unequal chunks + trailing empty BGZF-style EOF member.
	   Also ensures trailing member ISIZE == 0 (tests fallback initial capacity + growth). */
	size_t splits[] = { 0, 500, 131072, 900000, 1800000, raw_len };
	char p_multi[512];
	snprintf(p_multi, sizeof(p_multi), "%s/bc-gz-multi.nii.gz", tmpdir);
	FILE *f = fopen(p_multi, "wb");
	if (!f) die("multimember: fopen failed");
	for (int i = 0; i < 5; i++) {
		size_t mlen = 0;
		unsigned char *m = zlib_gzip_member(raw + splits[i], splits[i + 1] - splits[i], &mlen);
		if (fwrite(m, 1, mlen, f) != mlen) die("multimember: write failed");
		free(m);
	}
	/* Append empty gzip member (BGZF EOF block pattern) */
	size_t eof_len = 0;
	unsigned char *eof_m = zlib_gzip_member(raw, 0, &eof_len);
	if (fwrite(eof_m, 1, eof_len, f) != eof_len) die("multimember: write eof member failed");
	free(eof_m);
	if (fclose(f) != 0) die("multimember: fclose failed");

	nifti_image *nim = nifti_image_read(p_multi, 1);
	if (!nim || !nim->data) die("multimember (5 chunks + empty EOF): read failed");
	size_t ntot = (size_t)nim->nvox * (size_t)nim->nbyper;
	if (memcmp(nim->data, raw + (size_t)nim->iname_offset, ntot) != 0)
		die("multimember (5 chunks + empty EOF): voxel data mismatch");
	nifti_image_free(nim);

	/* Case B: 2 members where member 1 is huge (>99%) and member 2 is tiny (64 bytes),
	   so the file's trailing ISIZE is 64 -- forces LIBDEFLATE_INSUFFICIENT_SPACE growth
	   on member 1! */
	char p_tiny_tail[512];
	snprintf(p_tiny_tail, sizeof(p_tiny_tail), "%s/bc-gz-tinytail.nii.gz", tmpdir);
	f = fopen(p_tiny_tail, "wb");
	if (!f) die("multimember tiny-tail: fopen failed");
	size_t m1_len = 0, m2_len = 0;
	unsigned char *m1 = zlib_gzip_member(raw, raw_len - 64, &m1_len);
	unsigned char *m2 = zlib_gzip_member(raw + raw_len - 64, 64, &m2_len);
	if (fwrite(m1, 1, m1_len, f) != m1_len || fwrite(m2, 1, m2_len, f) != m2_len)
		die("multimember tiny-tail: write failed");
	free(m1);
	free(m2);
	if (fclose(f) != 0) die("multimember tiny-tail: fclose failed");

	nim = nifti_image_read(p_tiny_tail, 1);
	if (!nim || !nim->data) die("multimember (tiny-tail ISIZE=64): read failed");
	if (memcmp(nim->data, raw + (size_t)nim->iname_offset, ntot) != 0)
		die("multimember (tiny-tail ISIZE=64): voxel data mismatch");
	nifti_image_free(nim);

	free(raw);
	remove(p_multi);
	remove(p_tiny_tail);
}

static void check_corrupt_rejection(const char *fixture, const char *tmpdir) {
	size_t gz_len = 0;
	unsigned char *gz = read_raw_file(fixture, &gz_len);
	if (!gz || gz_len < 1000) die("corrupt test: failed reading fixture");

	char path[512];
	snprintf(path, sizeof(path), "%s/bc-gz-corrupt.nii.gz", tmpdir);

	/* 1. Empty file */
	write_raw_file(path, "", 0);
	if (nifti_image_read(path, 1) != NULL) die("empty .nii.gz was not rejected");

	/* 2. Short file (< 18 bytes) with gzip magic */
	unsigned char short_gz[10] = { 0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff };
	write_raw_file(path, short_gz, sizeof(short_gz));
	if (nifti_image_read(path, 1) != NULL) die("10-byte .nii.gz was not rejected");

	/* 3. Non-gzip garbage */
	const char *garbage = "this is definitely not a gzip or nifti file at all!";
	write_raw_file(path, garbage, strlen(garbage));
	if (nifti_image_read(path, 1) != NULL) die("non-gzip garbage .nii.gz was not rejected");

	/* 4. Truncated mid-stream */
	write_raw_file(path, gz, gz_len / 2);
	if (nifti_image_read(path, 1) != NULL) die("mid-stream truncated .nii.gz was not rejected");

	/* 5. Truncated NIfTI payload inside a valid gzip stream */
	size_t raw_len = 0;
	unsigned char *raw = zlib_gunzip_all(fixture, &raw_len);
	if (!raw || raw_len < 4096) die("corrupt test: oracle gunzip failed");
	size_t trunc_gz_len = 0;
	unsigned char *trunc_gz = zlib_gzip_member(raw, 2048, &trunc_gz_len);
	write_raw_file(path, trunc_gz, trunc_gz_len);
	free(trunc_gz);
	free(raw);
	if (nifti_image_read(path, 1) != NULL) die("truncated NIfTI payload in valid gzip was not rejected");

#ifdef HAVE_LIBDEFLATE
	/* Strict gzip integrity checks guaranteed by libdeflate whole-stream verification */

	/* 6. Missing trailing 4 bytes (ISIZE trailer truncated) */
	write_raw_file(path, gz, gz_len - 4);
	if (nifti_image_read(path, 1) != NULL) die("trailer-truncated .nii.gz was not rejected");

	/* 7. Bit-flipped compressed payload byte */
	unsigned char *bad = (unsigned char *)malloc(gz_len + 16);
	if (!bad) die("malloc bad");
	memcpy(bad, gz, gz_len);
	bad[gz_len / 2] ^= 0x55;
	write_raw_file(path, bad, gz_len);
	if (nifti_image_read(path, 1) != NULL) die("bit-flipped payload .nii.gz was not rejected");

	/* 8. Corrupted CRC32 trailer */
	memcpy(bad, gz, gz_len);
	bad[gz_len - 6] ^= 0xff;
	write_raw_file(path, bad, gz_len);
	if (nifti_image_read(path, 1) != NULL) die("corrupted CRC32 .nii.gz was not rejected");

	/* 9. Corrupted ISIZE trailer (also tests huge bogus ISIZE = 0xffffffff DoS guard) */
	memcpy(bad, gz, gz_len);
	bad[gz_len - 4] = 0xff;
	bad[gz_len - 3] = 0xff;
	bad[gz_len - 2] = 0xff;
	bad[gz_len - 1] = 0xff;
	write_raw_file(path, bad, gz_len);
	if (nifti_image_read(path, 1) != NULL) die("corrupted/huge ISIZE .nii.gz was not rejected");

	/* 10. Valid gzip member followed by corrupt trailing garbage */
	memcpy(bad, gz, gz_len);
	memcpy(bad + gz_len, "TRAILING_GARBAGE", 16);
	write_raw_file(path, bad, gz_len + 16);
	if (nifti_image_read(path, 1) != NULL) die("trailing garbage after gzip member was not rejected");

	free(bad);
#endif

	free(gz);
	remove(path);
}

static void check_4d_float_roundtrip(const char *tmpdir) {
	/* 128x128x128x4 float32 (33.55 MB raw) -- models 4-plane --pve float volumes. */
	const int nx = 128, ny = 128, nz = 128, nt = 4;
	const size_t nvox = (size_t)nx * ny * nz * nt;
	const size_t nbytes = nvox * sizeof(float);

	nifti_image *nim = (nifti_image *)calloc(1, sizeof(*nim));
	if (!nim) die("4d: alloc nim");
	nim->ndim = 4;
	nim->dim[0] = 4;
	nim->nx = nim->dim[1] = nx;
	nim->ny = nim->dim[2] = ny;
	nim->nz = nim->dim[3] = nz;
	nim->nt = nim->dim[4] = nt;
	nim->nu = nim->dim[5] = 1;
	nim->nv = nim->dim[6] = 1;
	nim->nw = nim->dim[7] = 1;
	nim->nvox = (int64_t)nvox;
	nim->datatype = DT_FLOAT32;
	nim->nbyper = 4;
	nim->swapsize = 4;
	nim->dx = nim->pixdim[1] = 1.0;
	nim->dy = nim->pixdim[2] = 1.0;
	nim->dz = nim->pixdim[3] = 1.0;
	nim->dt = nim->pixdim[4] = 1.0;
	nim->scl_slope = 1.0;
	nim->scl_inter = 0.0;
	nim->nifti_type = NIFTI_FTYPE_NIFTI1_1;
	nim->byteorder = nifti_short_order();
	nim->sform_code = NIFTI_XFORM_SCANNER_ANAT;
	nim->sto_xyz.m[0][0] = 1.0;
	nim->sto_xyz.m[1][1] = 1.0;
	nim->sto_xyz.m[2][2] = 1.0;
	nim->sto_xyz.m[3][3] = 1.0;
	snprintf(nim->descrip, sizeof(nim->descrip), "4d-pve-roundtrip-check");

	float *vox = (float *)malloc(nbytes);
	if (!vox) die("4d: alloc vox");
	for (size_t t = 0; t < (size_t)nt; t++) {
		size_t base = t * (size_t)(nx * ny * nz);
		for (int z = 0; z < nz; z++) {
			for (int y = 0; y < ny; y++) {
				for (int x = 0; x < nx; x++) {
					int dx = x - nx / 2, dy = y - ny / 2, dz = z - nz / 2;
					int r2 = dx * dx + dy * dy + dz * dz;
					size_t idx = base + (size_t)(z * ny + y) * nx + (size_t)x;
					if (r2 < 45 * 45)
						vox[idx] = (float)((r2 + (int)(t * 137) + x * 3 + y * 5) & 1023) / 1023.0f;
					else
						vox[idx] = 0.0f;
				}
			}
		}
	}
	nim->data = vox;

	char path[512];
	snprintf(path, sizeof(path), "%s/bc-gz-4d-pve.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, path, 0, 1) || nifti_image_write_status(nim) != 0)
		die("4d: write failed");

	/* Cross-check against independent system zlib */
	size_t zlen = 0;
	unsigned char *zraw = zlib_gunzip_all(path, &zlen);
	if (!zraw || zlen != 352 + nbytes) die("4d: zlib gunzip size mismatch");
	if (memcmp(zraw + 352, vox, nbytes) != 0) die("4d: zlib voxel mismatch");
	free(zraw);

	/* Re-read with nifti_image_read */
	nifti_image *rd = nifti_image_read(path, 1);
	if (!rd || !rd->data) die("4d: nifti_image_read failed");
	if (rd->ndim != 4 || rd->nx != nx || rd->ny != ny || rd->nz != nz || rd->nt != nt ||
	    rd->datatype != DT_FLOAT32 || rd->nvox != (int64_t)nvox)
		die("4d: metadata mismatch");
	if (memcmp(rd->data, vox, nbytes) != 0)
		die("4d: re-read voxel mismatch");

	/* Unwritable path must fail closed */
	char badpath[512];
	snprintf(badpath, sizeof(badpath), "%s/nonexistent_dir_bc_gz_xyz/out.nii.gz", tmpdir);
	if (nifti_set_filenames(rd, badpath, 0, 1) == 0 && nifti_image_write_status(rd) == 0)
		die("unwritable .nii.gz path unexpectedly succeeded");

	nifti_image_free(rd);
	nifti_image_free(nim);
	remove(path);
}

int main(int argc, char **argv) {
	if (argc < 4) {
		fprintf(stderr, "usage: %s T1_CROP.nii.gz T1_2MM.nii.gz TMPDIR\n", argv[0]);
		return 2;
	}
	const char *t1_crop = argv[1];
	const char *t1_2mm = argv[2];
	const char *tmpdir = argv[3];

	check_fixture_parity(t1_crop, tmpdir);
	check_fixture_parity(t1_2mm, tmpdir);
	check_extensions_roundtrip(t1_2mm, tmpdir);
	check_multimember(t1_2mm, tmpdir);
	check_corrupt_rejection(t1_2mm, tmpdir);
	check_4d_float_roundtrip(tmpdir);

#ifdef HAVE_LIBDEFLATE
	printf("nifti_gzip_check: PASS (libdeflate + zlib cross-check: single-member, extensions, multi-member, corrupt/truncated rejection, 4D float32)\n");
#else
	printf("nifti_gzip_check: PASS (zlib-only mode)\n");
#endif
	return 0;
}
