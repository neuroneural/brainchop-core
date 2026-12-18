#include "backend.h"
#include "meshnet_cpu.h"
#include "model_specs.h"

static int cpu_available(void) {
	return 1;
}

const bc_backend bc_cpu_backend = {
	"cpu",
	cpu_available,
	NULL,
	/* No adapters to choose between, so --adapter does not apply and this
	   backend is absent from the listing. Spelled out rather than left to the
	   partial-initializer rule, which -Wextra warns about. */
	NULL,
	NULL,
	meshnet_cpu_session_create,
	meshnet_cpu_session_segment,
	meshnet_cpu_session_destroy
};
