/*
 * ThreadSanitizer / AddressSanitizer harness for the real 3-stage pipelined
 * --batch engine (bc_prefetch_worker + main/GPU + bc_writeback_worker) exercising
 * real nifti_io.c, conform.c, bwlabel.c, cat_lite.c, and concurrent bc_parallel_for.
 */
#define main brainchopc_cli_main
#include "../src/brainchopc.c"
#undef main
#include <assert.h>

struct bc_backend_session {
	int calls;
};

static int mock_available(void) { return 1; }

static bc_backend_session *mock_create(const float *weights, const bc_inference_options *options) {
	(void)weights; (void)options;
	bc_backend_session *s = calloc(1, sizeof(*s));
	return s;
}

static void mock_fill_output(void *context, int lo, int hi) {
	float *out = (float *)context;
	for (int z = lo; z <= hi; z++) {
		for (int y = 0; y < 256; y++) {
			for (int x = 0; x < 256; x++) {
				size_t idx = (size_t)x + (size_t)y * 256u + (size_t)z * 65536u;
				int inside = (x >= 80 && x < 176 && y >= 80 && y < 176 && z >= 80 && z < 176);
				out[idx] = inside ? 1.0f : 0.0f;
			}
		}
	}
}

static int mock_segment_session(bc_backend_session *s, const unsigned char *conformed,
		float *result, const bc_inference_options *options) {
	(void)conformed; (void)options;
	s->calls++;
	/* Call bc_parallel_for on the main/GPU thread concurrently with prefetch and writeback! */
	bc_parallel_for(0, 255, 4, mock_fill_output, result);
	return 0;
}

static int mock_segment(const unsigned char *conformed, float *result,
		const float *weights, const bc_inference_options *options) {
	(void)weights;
	bc_backend_session s = {0};
	return mock_segment_session(&s, conformed, result, options);
}

static void mock_destroy(bc_backend_session *s) {
	free(s);
}

const bc_backend bc_cpu_backend = {
	"mock-gpu",
	mock_available,
	mock_segment,
	NULL,
	NULL,
	mock_create,
	mock_segment_session,
	mock_destroy
};

int main(int argc, char **argv) {
	if (argc < 4) {
		fprintf(stderr, "usage: %s <scan1.nii.gz> <scan2.nii.gz> <out_dir>\n", argv[0]);
		return 2;
	}
	const char *s1 = argv[1];
	const char *s2 = argv[2];
	const char *out_dir = argv[3];

	/* Force pipelined execution with concurrent bc_parallel_for across all 3 threads. */
	setenv("BRAINCHOPC_PIPELINE", "1", 1);
	setenv("BRAINCHOPC_PROFILE", "1", 1);
	setenv("BC_NUM_THREADS", "4", 1);

	/* 1. Multi-scan mixed-geometry pipelined batch */
	char manifest[1024];
	snprintf(manifest, sizeof(manifest), "%s/tsan_manifest.tsv", out_dir);
	FILE *f = fopen(manifest, "w");
	assert(f);
	for (int i = 0; i < 6; i++) {
		fprintf(f, "%s\t%s/out_%d.nii.gz\n", (i & 1) ? s2 : s1, out_dir, i);
	}
	assert(fclose(f) == 0);

	char *run_argv[] = {
		"brainchop-tsan", "-backend", "cpu", "--batch", manifest, NULL
	};
	int st = brainchopc_cli_main(5, run_argv);
	assert(st == 0);

	/* 2. Fail-fast mid-batch pipelined cancellation */
	char bad_manifest[1024];
	snprintf(bad_manifest, sizeof(bad_manifest), "%s/tsan_failfast.tsv", out_dir);
	f = fopen(bad_manifest, "w");
	assert(f);
	fprintf(f, "%s\t%s/ff_0.nii.gz\n", s1, out_dir);
	fprintf(f, "%s/does_not_exist.nii.gz\t%s/ff_1.nii.gz\n", out_dir, out_dir);
	fprintf(f, "%s\t%s/ff_2.nii.gz\n", s2, out_dir);
	fprintf(f, "%s\t%s/ff_3.nii.gz\n", s1, out_dir);
	assert(fclose(f) == 0);

	char *ff_argv[] = {
		"brainchop-tsan", "-backend", "cpu", "--batch", bad_manifest, NULL
	};
	st = brainchopc_cli_main(5, ff_argv);
	assert(st == 1);

	/* 3. --continue-on-error mid-batch pipelined recovery */
	char coe_manifest[1024];
	snprintf(coe_manifest, sizeof(coe_manifest), "%s/tsan_coe.tsv", out_dir);
	f = fopen(coe_manifest, "w");
	assert(f);
	fprintf(f, "%s\t%s/coe_0.nii.gz\n", s1, out_dir);
	fprintf(f, "%s/does_not_exist.nii.gz\t%s/coe_1.nii.gz\n", out_dir, out_dir);
	fprintf(f, "%s\t%s/coe_2.nii.gz\n", s2, out_dir);
	assert(fclose(f) == 0);

	char *coe_argv[] = {
		"brainchop-tsan", "-backend", "cpu", "--continue-on-error", "--batch", coe_manifest, NULL
	};
	st = brainchopc_cli_main(6, coe_argv);
	assert(st == 1);

	puts("PASS: 3-stage batch pipeline (mixed, fail-fast, continue-on-error) clean");
	return 0;
}
