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
  p.step_accuracy = 0.0005;
  p.name = "ref";
  run(p);
  p.perturbation = 1e-5;
  p.name = "ref_perturbed";
  run(p);
}

static void compare(const char *name) {
  const double step_accuracies[3] = {0.01, 0.02, 0.04};
  const int steps_per_unit[3] = {128, 256, 512};
  char run_name[64];
  for (Method method = BH; method <= FMM; ++method) {
    Params p = scenario(name);
    p.method = method;
    p.name = run_name;
    for (int i = 0; i < 3; ++i) {
      p.step_accuracy = step_accuracies[i];
      p.mode = PER_PARTICLE;
      snprintf(run_name, sizeof run_name, "%s_indiv_%g", METHOD_NAME[method], step_accuracies[i]);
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

[[maybe_unused]] static void controlled(const char *name) {
  Params p = scenario(name);
  p.online_target = 0.5;
  p.name = "bh_online";
  run(p);
}

int main(void) {
  omp_set_num_threads(omp_get_num_procs() / 2 > 0 ? omp_get_num_procs() / 2 : 1);
  const char *name = "spiral_merger/n4096";
  reference(name);
  compare(name);
  return 0;
}
