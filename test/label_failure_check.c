/* Exercise the real orchestration with injected backend results. No network
   arithmetic is mocked in the numerical regression tests. */
#define main brainchopc_cli_main
#define bc_cpu_backend bc_test_cpu_backend
#include "../src/brainchopc.c"
#undef bc_cpu_backend
#undef main
#include <assert.h>

static int failure_mode, cpu_calls;

static int healthy(const unsigned char *input, float *out, const float *weights,
		const bc_inference_options *options) {
	(void)input; (void)weights;
	cpu_calls++;
	assert(!options->tissue_priors_prepared || !*options->tissue_priors_prepared);
	memset(out, 0, 256u * 256u * 256u * sizeof(*out));
	for (size_t z=64; z<192; z++) for (size_t y=64; y<192; y++)
	for (size_t x=64; x<192; x++) out[x+y*256+z*65536]=1;
	return 0;
}

static bc_backend_session *healthy_create(const float *weights,
		const bc_inference_options *options) {
	(void)weights; (void)options;
	static int token;
	return (bc_backend_session *)&token;
}

static int healthy_session(bc_backend_session *session, const unsigned char *input,
		float *out, const bc_inference_options *options) {
	(void)session;
	return healthy(input, out, NULL, options);
}

static void healthy_destroy(bc_backend_session *session) { (void)session; }

const bc_backend bc_test_cpu_backend = {.name="test-cpu", .session_create=healthy_create,
	.session_segment=healthy_session, .session_destroy=healthy_destroy};

static int broken(const unsigned char *input, float *out, const float *weights,
		const bc_inference_options *options) {
	healthy(input, out, weights, options);
	cpu_calls--;
	const size_t n=256u*256u*256u;
	switch (failure_mode) {
	case 0: out[0]=NAN; break;
	case 1: memset(out,0,n*sizeof(*out)); break;
	case 2: for(size_t i=0;i<n;i++)out[i]=1; break;
	case 3:
		for(size_t i=0;i<n;i++)out[i]=i<n/2 ? 1+(i+i/256+i/65536)%2 : 0;
		break;
	case 4: out[0]=18; break;
	case 5: out[0]=1.5f; break;
	default: return 1;
	}
	return 0; /* A backend reporting success must not bypass output checks. */
}

static bc_backend_session *dead_create(const float *weights,
		const bc_inference_options *options) {
	(void)weights; (void)options;
	return NULL;
}

int main(int argc, char **argv) {
	assert(argc==2);
	bc_batch_job job = { .input = argv[1] };
	bc_cli_options cli = { .save_conform = 1, .adapter = -1 };
	const bc_backend bad = { .name = "injected-failure", .segment = broken };
	const size_t dim[3] = {256, 256, 256};
	for (failure_mode = 0; failure_mode < 7; failure_mode++) {
		for (int fallback = 0; fallback <= 1; fallback++) {
			bc_run run = { .backend = &bad, .allow_fallback = fallback };
			bc_scan_item item = { .job = &job };
			cpu_calls = 0;
			assert(!bc_scan_prepare(&item, &cli));
			int err = bc_scan_infer(&item, &run, &cli, 1);
			assert(!!err == !fallback && cpu_calls == fallback);
			if (fallback) {
				nifti_image *output = bc_scan_output(&item, &cli, dim);
				assert(output && strstr(output->descrip, "test-cpu"));
			}
			bc_scan_item_free(&item);
		}
	}
	/* A backend that cannot open fails every scan; continuation must not keep
	   reading and conforming the rest of the manifest. */
	const bc_backend dead = { .name = "dead", .session_create = dead_create };
	bc_batch_job jobs[2] = { { .input = argv[1] }, { .input = argv[1] } };
	bc_batch_stats stats = {0};
	bc_run run = { .backend = &dead };
	cli.continue_on_error = 1;
	run_batch_sequential(jobs, 2, &run, &cli, &stats);
	assert(stats.failed == 1 && stats.succeeded == 0);
	puts("injected categorical failures: explicit refusal and automatic CPU fallback PASS");
	return 0;
}
