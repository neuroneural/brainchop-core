/*
 * nifti_gzip_check.c - libdeflate/zlib .nii.gz I/O in nifti_io.c, cross-checked
 * against system zlib: round trip, extensions, multi-member, corrupt input, FIFO.
 */

#include "nifti_io.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#ifndef _WIN32
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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

	char p1[512];
	snprintf(p1, sizeof(p1), "%s/bc-gz-rt1.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, p1, 0, 1) || nifti_image_write_status(nim) != 0)
		die("nifti_image_write_status failed");
	size_t c1_len = 0;
	unsigned char *c1 = read_raw_file(p1, &c1_len);
	if (!c1) die("cannot read written .nii.gz");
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

	/* Unwritable path must fail closed */
	char badpath[512];
	snprintf(badpath, sizeof(badpath), "%s/nonexistent_dir_bc_gz_xyz/out.nii.gz", tmpdir);
	if (nifti_set_filenames(nim2, badpath, 0, 1) == 0 && nifti_image_write_status(nim2) == 0)
		die("unwritable .nii.gz path unexpectedly succeeded");

	nifti_image_free(nim2);
	nifti_image_free(nim);
	free(zraw);
	remove(p1);
}

static void check_extensions_roundtrip(const char *fixture, const char *tmpdir) {
	/* >65535-byte header+extension prefix exercises the multi-stored-block path. */
	nifti_image *nim = nifti_image_read(fixture, 1);
	if (!nim || !nim->data) die("large extension test: read fixture failed");
	size_t ntot = (size_t)nim->nvox * (size_t)nim->nbyper;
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
	char path[512];
	snprintf(path, sizeof(path), "%s/bc-gz-bigext.nii.gz", tmpdir);
	if (nifti_set_filenames(nim, path, 0, 1) || nifti_image_write_status(nim) != 0)
		die("large extension test: write failed");
	size_t zlen = 0;
	unsigned char *zraw = zlib_gunzip_all(path, &zlen);
	if (!zraw || zlen != 352 + 80000 + ntot) die("large extension test: unexpected decompressed size");
	if (memcmp(zraw + 352 + 80000, nim->data, ntot) != 0) die("large extension test: voxel mismatch");
	free(zraw);
	nifti_image *rd = nifti_image_read(path, 1);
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

	/* Empty file */
	write_raw_file(path, "", 0);
	if (nifti_image_read(path, 1) != NULL) die("empty .nii.gz was not rejected");

	/* Truncated mid-stream */
	write_raw_file(path, gz, gz_len / 2);
	if (nifti_image_read(path, 1) != NULL) die("mid-stream truncated .nii.gz was not rejected");

	/* Truncated NIfTI payload inside a valid gzip stream */
	size_t raw_len = 0;
	unsigned char *raw = zlib_gunzip_all(fixture, &raw_len);
	if (!raw || raw_len < 4096) die("corrupt test: oracle gunzip failed");
	size_t trunc_gz_len = 0;
	unsigned char *trunc_gz = zlib_gzip_member(raw, 2048, &trunc_gz_len);
	write_raw_file(path, trunc_gz, trunc_gz_len);
	free(trunc_gz);
	if (nifti_image_read(path, 1) != NULL) die("truncated NIfTI payload in valid gzip was not rejected");

	/* Uncompressed NIfTI named .nii.gz loads (zlib gzread passthrough) */
	write_raw_file(path, raw, raw_len);
	nifti_image *nim = nifti_image_read(path, 1);
	if (!nim) die("uncompressed NIfTI named .nii.gz was rejected");
	nifti_image_free(nim);
	free(raw);

#ifdef HAVE_LIBDEFLATE
	unsigned char *bad = (unsigned char *)malloc(gz_len + 16);
	if (!bad) die("malloc bad");

	/* Valid gzip member followed by corrupt trailing garbage */
	memcpy(bad, gz, gz_len);
	memcpy(bad + gz_len, "TRAILING_GARBAGE", 16);
	write_raw_file(path, bad, gz_len + 16);
	if (nifti_image_read(path, 1) != NULL) die("trailing garbage after gzip member was not rejected");

	/* Zero padding after the last member is accepted, as by zlib and gzip(1) */
	memset(bad + gz_len, 0, 16);
	write_raw_file(path, bad, gz_len + 16);
	nim = nifti_image_read(path, 1);
	if (!nim) die("zero padding after gzip member was rejected");
	nifti_image_free(nim);

	free(bad);
#endif

	free(gz);
	remove(path);
}

#ifndef _WIN32
struct fifo_writer { const char *path; const unsigned char *buf; size_t len; };

static void *fifo_write(void *arg) {
	const struct fifo_writer *w = (const struct fifo_writer *)arg;
	int fd = open(w->path, O_WRONLY);
	for (size_t off = 0; fd >= 0 && off < w->len;) {
		ssize_t n = write(fd, w->buf + off, w->len - off);
		if (n <= 0) break;
		off += (size_t)n;
	}
	if (fd >= 0) close(fd);
	return NULL;
}

/* Only the streaming reader may open the FIFO: an earlier probe open consumes the writer. */
static void check_fifo_read(const char *fixture, const char *tmpdir) {
	size_t gz_len = 0, raw_len = 0;
	unsigned char *gz = read_raw_file(fixture, &gz_len);
	unsigned char *raw = zlib_gunzip_all(fixture, &raw_len);
	if (!gz || !raw) die("fifo: fixture read failed");
	char p_fifo[512];
	snprintf(p_fifo, sizeof(p_fifo), "%s/bc-gz-fifo.nii.gz", tmpdir);
	remove(p_fifo);
	if (mkfifo(p_fifo, 0600) != 0) die("fifo: mkfifo failed");
	signal(SIGPIPE, SIG_IGN); /* a regression closes the read end early */
	struct fifo_writer w = { p_fifo, gz, gz_len };
	pthread_t th;
	if (pthread_create(&th, NULL, fifo_write, &w) != 0) die("fifo: pthread_create failed");
	alarm(10); /* a regression blocks forever in open() */
	nifti_image *nim = nifti_image_read(p_fifo, 1);
	alarm(0);
	if (!nim || !nim->data) die("fifo: read failed");
	pthread_join(th, NULL);
	if (memcmp(nim->data, raw + (size_t)nim->iname_offset, (size_t)nim->nvox * (size_t)nim->nbyper) != 0)
		die("fifo: voxel data mismatch");
	nifti_image_free(nim);
	free(gz);
	free(raw);
	remove(p_fifo);
}
#endif

int main(int argc, char **argv) {
	if (argc < 3) {
		fprintf(stderr, "usage: %s T1_2MM.nii.gz TMPDIR\n", argv[0]);
		return 2;
	}
	const char *t1_2mm = argv[1];
	const char *tmpdir = argv[2];

	check_fixture_parity(t1_2mm, tmpdir);
	check_extensions_roundtrip(t1_2mm, tmpdir);
	check_multimember(t1_2mm, tmpdir);
	check_corrupt_rejection(t1_2mm, tmpdir);
#ifndef _WIN32
	check_fifo_read(t1_2mm, tmpdir);
#endif

#ifdef HAVE_LIBDEFLATE
	printf("nifti_gzip_check: PASS (libdeflate + zlib cross-check: single-member, extensions, multi-member, corrupt/truncated rejection, FIFO)\n");
#else
	printf("nifti_gzip_check: PASS (zlib-only mode)\n");
#endif
	return 0;
}
