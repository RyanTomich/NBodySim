#include "nbody.h"

static const char *const METHOD_NAME[] = {"direct", "bh", "fmm"};

static Params scenario(const char *name) {
  static char input[512], output_dir[512];
  snprintf(input, sizeof input, "../gen-scenario/inputs/catalog/%s.txt", name);
  snprintf(output_dir, sizeof output_dir, "output/%s", name);
  Params p = default_params();
  p.input = input;
  p.output_dir = output_dir;
  return p;
}

static void reference(const char *name) {
  Params p = scenario(name);
  p.method = DIRECT;
  p.step_fraction = 0.003;
  p.name = "ref";
  run(p);
}

static void compare(const char *name) {
  const double step_fractions[3] = {0.01, 0.03, 0.1};
  const int steps_per_unit[3] = {32, 64, 128};
  char run_name[64];
  for (Method method = BH; method <= FMM; ++method) {
    Params p = scenario(name);
    p.method = method;
    p.name = run_name;
    for (int i = 0; i < 3; ++i) {
      p.mode = PER_PARTICLE;
      p.step_fraction = step_fractions[i];
      snprintf(run_name, sizeof run_name, "%s_individual_%g", METHOD_NAME[method],
               step_fractions[i]);
      run(p);
    }
    for (int i = 0; i < 3; ++i) {
      p.mode = GLOBAL;
      p.dt_global = 1.0 / steps_per_unit[i];
      snprintf(run_name, sizeof run_name, "%s_global_%d", METHOD_NAME[method], steps_per_unit[i]);
      run(p);
    }
  }
}

[[maybe_unused]] static void single(const char *name) {
  Params p = scenario(name);
  p.name = "bh_indiv_0.03";
  run(p);
}

int main(void) {
  omp_set_num_threads(omp_get_num_procs() / 2 > 0 ? omp_get_num_procs() / 2 : 1);
  const char *name = "spiral_merger/n4096";
  reference(name);
  compare(name);
  return 0;
}
