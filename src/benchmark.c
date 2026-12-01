#include "nbody.h"
#include <errno.h>
#include <limits.h>

static long parse_count(const char *arg, long minimum) {
  char *end;
  errno = 0;
  const long count = strtol(arg, &end, 10);
  if (errno || end == arg || *end || count < minimum || count > INT_MAX) {
    fprintf(stderr, "Invalid count: %s\n", arg);
    exit(2);
  }
  return count;
}

static double parse_number(const char *arg, bool allow_zero) {
  char *end;
  errno = 0;
  const double value = strtod(arg, &end);
  if (errno || end == arg || *end || !isfinite(value) || value < 0 || (!allow_zero && value == 0)) {
    fprintf(stderr, "Invalid numeric value: %s\n", arg);
    exit(2);
  }
  return value;
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--build-info") == 0) {
#ifdef _OPENMP
    const char *openmp = "true";
#else
    const char *openmp = "false";
#endif
    printf("{\"engine\":\"mero\",\"openmp\":%s,\"instrumented\":false}\n", openmp);
    return 0;
  }
  if ((argc != 10 && argc != 11) || strcmp(argv[6], "timing") != 0) {
    fprintf(stderr, "Usage: %s INPUT DT STEPS SAMPLES WARMUPS timing FINAL SOLVER EPS [THETA]\n", argv[0]);
    return 2;
  }
  Params p = default_params();
  p.input = argv[1];
  p.dt_global = parse_number(argv[2], false);
  const int steps = parse_count(argv[3], 1);
  const int samples = parse_count(argv[4], 2);
  const int warmups = parse_count(argv[5], 0);
  p.eps = parse_number(argv[9], true);
  p.recenter = false;
  p.mode = GLOBAL;
  if (strcmp(argv[8], "n2") == 0) p.method = DIRECT;
  else if (strcmp(argv[8], "fmm") == 0) p.method = FMM;
  else if (strcmp(argv[8], "barnes-hut") == 0 && argc == 11) {
    p.method = BH;
    p.theta_bh = parse_number(argv[10], true);
  } else {
    fprintf(stderr, "Unknown solver: %s\n", argv[8]);
    return 2;
  }
  if ((argc == 11 && p.method != BH) || !isfinite(steps * p.dt_global) || (p.eps > 0 && p.eps * p.eps == 0) || !isfinite(p.eps * p.eps)) {
    fprintf(stderr, "Invalid theta argument, duration, or squared softening\n");
    return 2;
  }
  benchmark(p, steps, samples, warmups, argv[7]);
  return 0;
}
