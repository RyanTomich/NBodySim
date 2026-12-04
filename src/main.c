#include "nbody.h"

[[noreturn]] static void usage(void) {
  fprintf(
      stderr,
      "usage: simulate STATE T_END direct|bh|fmm indiv|controlled|global|global_perturbed VALUE\n"
      "  indiv: per-particle steps, eta = VALUE; controlled: per-particle steps, eta chosen at\n"
      "  every output for an online score of VALUE at T_END; global: fixed step 1/VALUE (a\n"
      "  power of two); global_perturbed: the same from a slightly perturbed start\n");
  exit(2);
}

int main(int argc, char **argv) {
  if (argc != 6) usage();
  static char input[512], output_dir[512], name[96];
  snprintf(input, sizeof input, "gen-scenario/inputs/%s.txt", argv[1]);
  snprintf(output_dir, sizeof output_dir, "output/%s", argv[1]);
  snprintf(name, sizeof name, "%s_%s_%s", argv[3], argv[4], argv[5]);
  const char *methods[] = {"direct", "bh", "fmm"};
  int method = 0;
  while (method < 3 && strcmp(argv[3], methods[method]) != 0) ++method;
  const bool fixed = strncmp(argv[4], "global", 6) == 0;
  const bool controlled = strcmp(argv[4], "controlled") == 0;
  if (method == 3 || (!fixed && !controlled && strcmp(argv[4], "indiv") != 0)) usage();
  const double value = atof(argv[5]);
  run((Params){.name = name,
               .input = input,
               .output_dir = output_dir,
               .method = (Method)method,
               .fixed = fixed,
               .fixed_level = fixed ? (int)lround(log2(value)) : 0,
               .eps = 0.002,
               .theta_bh = 0.4,
               .eta = fixed        ? 0
                      : controlled ? 0.06
                                   : value,
               .target = controlled ? value : 0,
               .t_end = atof(argv[2]),
               .perturbation = strcmp(argv[4], "global_perturbed") == 0 ? 1e-5 : 0});
  return 0;
}
