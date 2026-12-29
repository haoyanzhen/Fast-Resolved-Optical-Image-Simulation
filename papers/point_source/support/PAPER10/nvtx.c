#include <nvtx3/nvToolsExt.h>
int paper_range_push(const char *label) { return nvtxRangePushA(label); }
int paper_range_pop(void) { return nvtxRangePop(); }
