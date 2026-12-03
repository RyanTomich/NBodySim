#include "nbody.h"

[[noreturn]] static void usage(void) {
  fprintf(stderr, "usage: simulate STATE T_END ref|ref_perturbed\n"
                  "       simulate STATE T_END bh|fmm indiv|global|controlled VALUE\n");
  exit(2);
}

int main(int argc, char **argv) {
  if (argc != 4 && argc != 6) usage();
  static char input[512], output_dir[512], name[64];
  snprintf(input, sizeof input, "gen-scenario/inputs/%s.txt", argv[1]);
  snprintf(output_dir, sizeof output_dir, "output/%s", argv[1]);
  Params p = default_params();
  p.input = input;
  p.output_dir = output_dir;
  p.t_end = atof(argv[2]);
  p.name = name;
  if (argc == 4) {
    if (strcmp(argv[3], "ref") != 0 && strcmp(argv[3], "ref_perturbed") != 0) usage();
    p.method = DIRECT;
    p.step_accuracy = 0.001;
    if (strcmp(argv[3], "ref_perturbed") == 0) p.perturbation = 1e-5;
    snprintf(name, sizeof name, "%s", argv[3]);
  } else {
    if (strcmp(argv[3], "bh") == 0)
      p.method = BH;
    else if (strcmp(argv[3], "fmm") == 0)
      p.method = FMM;
    else
      usage();
    const double value = atof(argv[5]);
    if (strcmp(argv[4], "indiv") == 0) {
      p.step_accuracy = value;
    } else if (strcmp(argv[4], "global") == 0) {
      p.mode = GLOBAL;
      p.dt_global = 1 / value;
    } else if (strcmp(argv[4], "controlled") == 0) {
      p.step_accuracy = 0.01;
      p.dt_output = 0.25;
      p.online_target = value;
    } else {
      usage();
    }
    snprintf(name, sizeof name, "%s_%s_%s", argv[3], argv[4], argv[5]);
  }
  run(p);
  return 0;
}
