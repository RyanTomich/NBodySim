#include "nbody.h"

static double *initial, *mass, *acc;
static int *everyone;
static Force *force;

static void load_state(const char *path) {
  FILE *file = fopen(path, "r");
  if (!file || fscanf(file, "%d", &N) != 1) {
    fprintf(stderr, "cannot read %s\n", path);
    exit(1);
  }
  particles = calloc(N, sizeof *particles);
  initial = malloc(sizeof *initial * 6 * N);
  mass = malloc(sizeof *mass * N);
  acc = malloc(sizeof *acc * 3 * N);
  everyone = malloc(sizeof *everyone * N);
  force = malloc(sizeof *force * N);
  for (int c = 0; c < 3; ++c) {
    motion.x[c] = malloc(sizeof(double) * N);
    motion.v[c] = malloc(sizeof(double) * N);
  }
  motion.t0 = calloc(N, sizeof *motion.t0);
  for (int i = 0; i < N; ++i) {
    double *s = initial + 6 * i;
    if (fscanf(file, "%lf %lf %lf %lf %lf %lf %lf %*f %*f %*f", &mass[i], &s[0], &s[1], &s[2],
               &s[3], &s[4], &s[5]) != 7) {
      fprintf(stderr, "cannot read %s\n", path);
      exit(1);
    }
    particles[i].m = mass[i];
    everyone[i] = i;
  }
  fclose(file);
}

static void accelerations(void) {
  if (params.method == DIRECT) {
    memset(acc, 0, sizeof *acc * 3 * N);
    kick_everyone(motion.x[0], motion.x[1], motion.x[2], mass, 1, acc);
    return;
  }
  build_tree(0);
  compute_forces(N, everyone, 0, force);
  for (int i = 0; i < N; ++i)
    for (int c = 0; c < 3; ++c) acc[3 * i + c] = force[i].acc[c];
}

static void integrate(double dt, int steps) {
  for (int i = 0; i < N; ++i)
    for (int c = 0; c < 3; ++c) {
      motion.x[c][i] = initial[6 * i + c];
      motion.v[c][i] = initial[6 * i + 3 + c];
    }
  accelerations();
  for (int step = 0; step < steps; ++step) {
    for (int i = 0; i < N; ++i)
      for (int c = 0; c < 3; ++c) {
        motion.v[c][i] += 0.5 * dt * acc[3 * i + c];
        motion.x[c][i] += dt * motion.v[c][i];
      }
    accelerations();
    for (int i = 0; i < N; ++i)
      for (int c = 0; c < 3; ++c) motion.v[c][i] += 0.5 * dt * acc[3 * i + c];
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--build-info") == 0) {
#ifdef _OPENMP
    puts("{\"engine\":\"mero\",\"openmp\":true,\"instrumented\":false}");
#else
    puts("{\"engine\":\"mero\",\"openmp\":false,\"instrumented\":false}");
#endif
    return 0;
  }
  const char *solvers[] = {"n2", "barnes-hut", "fmm"};
  int solver = 0;
  while (argc >= 10 && solver < 3 && strcmp(argv[8], solvers[solver]) != 0) ++solver;
  if ((argc != 10 && argc != 11) || solver == 3) {
    fprintf(stderr,
            "Usage: %s INPUT DT STEPS SAMPLES WARMUPS timing FINAL n2|barnes-hut|fmm EPS [THETA]\n",
            argv[0]);
    return 2;
  }
  const double dt = atof(argv[2]);
  const int steps = atoi(argv[3]), samples = atoi(argv[4]), warmups = atoi(argv[5]);
  params.method = (Method)solver;
  params.fixed = true;
  params.eps = atof(argv[9]);
  params.theta_bh = argc == 11 ? atof(argv[10]) : 0.4;
  load_state(argv[1]);
  if (params.method != DIRECT) forces_init(N);
  puts("sample,seconds");
  for (int sample = -warmups; sample < samples; ++sample) {
    const double start = omp_get_wtime();
    integrate(dt, steps);
    if (sample >= 0) printf("%d,%.17g\n", sample + 1, omp_get_wtime() - start);
  }
  FILE *file = fopen(argv[7], "w");
  fprintf(file, "%d\n", N);
  for (int i = 0; i < N; ++i) {
    fprintf(file, "%.17g", mass[i]);
    for (int c = 0; c < 3; ++c) fprintf(file, " %.17g", motion.x[c][i]);
    for (int c = 0; c < 3; ++c) fprintf(file, " %.17g", motion.v[c][i]);
    for (int c = 0; c < 3; ++c) fprintf(file, " %.17g", acc[3 * i + c]);
    fputc('\n', file);
  }
  fclose(file);
  return 0;
}
