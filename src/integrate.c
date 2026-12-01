#include "nbody.h"
#include <sys/stat.h>

Params params;
int N;
Particle *particles;

static double tick_time;
static bool per_particle, track_errors;
static long long n_events, n_updates;

typedef struct {
  long long end_tick;
  int first;
} Group;
static Group *groups;
static int n_groups, groups_capacity;

static Force *force;
static int *active, *everyone;

Params default_params(void) {
  return (Params){
      .name = "run",
      .output_dir = "mini/out",
      .recenter = true,
      .method = BH,
      .mode = PER_PARTICLE,
      .eps = 0.002,
      .step_accuracy = 0.02,
      .t_end = 8,
      .dt_output = 1,
      .dt_global = 1.0 / 64,
      .theta_bh = 0.4,
      .theta_fmm = 0.5,
      .fmm_min_share = 2,
      .leaf_size = 16,
      .rebuild_interval = 1.0 / 32,
      .list_speed_margin = 0.5,
      .grid_subwork = 0.05,
  };
}

[[noreturn]] static void fail(const char *what, const char *path) {
  fprintf(stderr, "cannot %s %s\n", what, path);
  exit(1);
}

static double random_uniform(unsigned long long *state) {
  unsigned long long z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

static void load_particles(const char *path) {
  FILE *file = fopen(path, "r");
  if (!file || fscanf(file, "%d", &N) != 1 || N < 2) fail("read", path);
  particles = calloc(N, sizeof *particles);
  if (!particles) fail("allocate particles for", path);
  double center[3] = {}, velocity[3] = {}, mass = 0;
  for (int i = 0; i < N; ++i) {
    Particle *p = &particles[i];
    if (fscanf(file, "%lf %lf %lf %lf %lf %lf %lf %*f %*f %*f", &p->m, &p->x[0], &p->x[1], &p->x[2],
               &p->v[0], &p->v[1], &p->v[2]) != 7)
      fail("read", path);
    if (!(p->m > 0) || !isfinite(p->m)) fail("read mass from", path);
    for (int k = 0; k < 3; ++k)
      if (!isfinite(p->x[k]) || !isfinite(p->v[k])) fail("read state from", path);
    add_scaled3(center, p->m, p->x);
    add_scaled3(velocity, p->m, p->v);
    mass += p->m;
  }
  fclose(file);
  if (!params.recenter && params.perturbation == 0) return;
  unsigned long long state = 1;
  for (int i = 0; i < N; ++i) {
    if (params.recenter) {
      add_scaled3(particles[i].x, -1 / mass, center);
      add_scaled3(particles[i].v, -1 / mass, velocity);
    }
    for (int k = 0; k < 3; ++k)
      particles[i].x[k] += params.perturbation * (2 * random_uniform(&state) - 1);
  }
}

static double step_rule(double pot, const double *acc, const double *jerk) {
  const double phi = fabs(pot);
  return params.step_accuracy * sqrt(phi / (sqrt(phi) * norm3(jerk) / 12 + dot3(acc, acc) / 24));
}

static double natural_step_of(const Particle *p) {
  double h = step_rule(p->pot, p->acc, p->jerk);
  for (int iteration = 0; iteration < 3; ++iteration) {
    double acc_middle[3], jerk_middle[3];
    for (int k = 0; k < 3; ++k) {
      acc_middle[k] = p->acc[k] + p->jerk[k] * h / 2 + p->snap[k] * h * h / 8;
      jerk_middle[k] = p->jerk[k] + p->snap[k] * h / 2;
    }
    h = step_rule(p->pot - dot3(p->acc, p->v) * h / 2, acc_middle, jerk_middle);
  }
  return h;
}

static void finish_step(int i, const Force *f, double t, double h) {
  Particle *p = &particles[i];
  double dx[3], dv[3];
  for (int k = 0; k < 3; ++k) {
    dx[k] = -h * h * h / 6 * p->jerk[k];
    dv[k] = h * h / 12 * (f->jerk[k] - p->jerk[k]);
    p->snap[k] = (f->jerk[k] - p->jerk[k]) / (t - p->t_acc);
  }
  add_scaled3(p->v, 0.5 * h, f->acc);
  memcpy(p->acc, f->acc, sizeof f->acc);
  memcpy(p->jerk, f->jerk, sizeof f->jerk);
  p->t_acc = t;
  p->pot = f->pot;
  if (track_errors) record_step_error(i, dx, dv);
}

static void join_group(int i, long long end_tick) {
  int lo = 0, hi = n_groups;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (groups[mid].end_tick > end_tick)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == n_groups || groups[lo].end_tick != end_tick) {
    groups = reserve(groups, &groups_capacity, n_groups + 1, sizeof *groups);
    memmove(groups + lo + 1, groups + lo, sizeof *groups * (n_groups - lo));
    groups[lo] = (Group){end_tick, -1};
    ++n_groups;
  }
  particles[i].next_in_group = groups[lo].first;
  groups[lo].first = i;
}

static int level_of(double step) { return ilogb(step / tick_time) & 63; }

static void integrate_interval(long long now, long long sync) {
  static double work_per_level[64], work_total;
  long long grid = TICKS_PER_OUTPUT;
  int n_active = N;
  for (int i = 0; i < N; ++i) active[i] = i;
  for (bool first = true;; first = false) {
    if (!first) {
      const Group g = groups[--n_groups];
      now = g.end_tick;
      n_active = 0;
      for (int i = g.first; i >= 0; i = particles[i].next_in_group) active[n_active++] = i;
      const double t = now * tick_time;
      if (rebuild_due(t)) build_tree(t);
      for (int q = 0; q < n_active; ++q) {
        Particle *p = &particles[active[q]];
        add_scaled3(p->x, t - p->x_time, p->v);
        p->x_time = t;
      }
      compute_forces(n_active, active, t, force);
      ++n_events;
      n_updates += n_active;
      for (int q = 0; q < n_active; ++q)
        finish_step(active[q], &force[q], t, particles[active[q]].step_ticks * tick_time);
      if (now >= sync) break;
    }

    if (per_particle || track_errors) {
      if (first) {
        memset(work_per_level, 0, sizeof work_per_level);
        work_total = 0;
      }
      for (int q = 0; q < n_active; ++q) {
        Particle *p = &particles[active[q]];
        if (!first) {
          work_per_level[level_of(p->natural_step)] -= 1 / p->natural_step;
          work_total -= 1 / p->natural_step;
        }
        p->natural_step = natural_step_of(p);
        work_per_level[level_of(p->natural_step)] += 1 / p->natural_step;
        work_total += 1 / p->natural_step;
      }
      if (first || now % grid == 0) {
        double below = 0;
        int level = 0;
        while (level < 30 && below + work_per_level[level] <= params.grid_subwork * work_total)
          below += work_per_level[level++];
        grid = 1LL << level;
      }
    }
    const long long alignment = now ? now & -now : TICKS_PER_OUTPUT;
    for (int q = 0; q < n_active; ++q) {
      Particle *p = &particles[active[q]];
      const long long end = per_particle ? (now + (long long)(p->natural_step / tick_time)) / grid * grid : now;
      if (!per_particle) {
        p->step_ticks = llround(params.dt_global / tick_time);
      } else if (end > now) {
        p->step_ticks = end - now;
      } else {
        p->step_ticks = alignment < grid ? alignment : grid;
        while (p->step_ticks > 1 && (double)p->step_ticks * tick_time > p->natural_step)
          p->step_ticks >>= 1;
      }
      if (p->step_ticks < 1) p->step_ticks = 1;
      if (p->step_ticks > sync - now) p->step_ticks = sync - now;
      add_scaled3(p->v, 0.5 * p->step_ticks * tick_time, p->acc);
      join_group(active[q], now + p->step_ticks);
    }
    if (first)
      build_tree(now * tick_time);
    else
      update_tree_after_kicks(active, n_active, now * tick_time);
  }
}

static void write_snapshot(FILE *file, double t, const Force *exact) {
  double *frame = malloc(sizeof *frame * 9 * N);
  for (int i = 0; i < N; ++i) {
    memcpy(frame + 3 * i, particles[i].x, sizeof particles[i].x);
    memcpy(frame + 3 * N + 3 * i, particles[i].v, sizeof particles[i].v);
    frame[6 * N + i] = exact[i].pot;
    frame[7 * N + i] = particles[i].natural_step;
    frame[8 * N + i] = particles[i].stratum;
  }
  fwrite(&t, sizeof t, 1, file);
  fwrite(frame, sizeof *frame, 9 * N, file);
  free(frame);
}

static double median_force_error(const Force *exact) {
  double *relative_error = malloc(sizeof *relative_error * N);
  for (int i = 0; i < N; ++i) {
    double difference[3];
    sub3(particles[i].acc, exact[i].acc, difference);
    relative_error[i] = norm3(difference) / norm3(exact[i].acc);
  }
  const double median = median_of(relative_error, N);
  free(relative_error);
  return median;
}

static double total_energy(const Force *exact) {
  double E = 0;
  for (int i = 0; i < N; ++i)
    E += 0.5 * particles[i].m * (dot3(particles[i].v, particles[i].v) + exact[i].pot);
  return E;
}

static void make_directories(const char *path) {
  char directory[512];
  snprintf(directory, sizeof directory, "%s", path);
  for (char *c = directory + 1; *c; ++c)
    if (*c == '/') {
      *c = '\0';
      mkdir(directory, 0755);
      *c = '/';
    }
  mkdir(directory, 0755);
}

static FILE *open_output(const char *suffix, const char *mode) {
  char file_name[512];
  snprintf(file_name, sizeof file_name, "%s/%s%s", params.output_dir, params.name, suffix);
  FILE *file = fopen(file_name, mode);
  if (!file) fail("write", file_name);
  return file;
}

static void allocate_workspace(void) {
  force = malloc(sizeof *force * N);
  active = malloc(sizeof *active * N);
  everyone = malloc(sizeof *everyone * N);
  if (!force || !active || !everyone) fail("allocate workspace for", params.input);
  for (int i = 0; i < N; ++i) everyone[i] = i;
  forces_init();
}

static void initialize_forces(void) {
  n_events = n_updates = n_rebuilds = 0;
  build_tree(0);
  compute_forces(N, everyone, 0, force);
  for (int i = 0; i < N; ++i) {
    memcpy(particles[i].acc, force[i].acc, sizeof force[i].acc);
    memcpy(particles[i].jerk, force[i].jerk, sizeof force[i].jerk);
    particles[i].pot = force[i].pot;
  }
}

static void free_workspace(void) {
  forces_free();
  free(particles);
  free(force);
  free(active);
  free(everyone);
}

void run(Params p) {
  params = p;
  per_particle = params.mode == PER_PARTICLE;
  track_errors = true;
  load_particles(params.input);
  Force *exact = malloc(sizeof *exact * N);
  if (!exact) fail("allocate reference forces for", params.input);
  tick_time = params.dt_output / (double)TICKS_PER_OUTPUT;
  allocate_workspace();
  initialize_forces();
  exact_forces(N, everyone, 0, exact);
  online_init(exact);
  const double energy0 = total_energy(exact), initial_force_error = median_force_error(exact);

  make_directories(params.output_dir);
  FILE *snap_file = open_output(".snap", "wb"), *cost_file = open_output(".csv", "w");
  FILE *groups_file = open_output("_groups.csv", "w");
  fwrite(&N, sizeof N, 1, snap_file);
  write_snapshot(snap_file, 0, exact);
  fprintf(cost_file, "t,events,updates,rebuilds,wall,dE,ferr,eta\n0,0,0,0,0,0,%.3e,%.4g\n",
          initial_force_error, params.step_accuracy);
  write_groups_header(groups_file);

  double wall = 0;
  for (int output = 1; output * params.dt_output <= params.t_end + 1e-9; ++output) {
    const double wall_start = omp_get_wtime(), t = output * params.dt_output;
    integrate_interval((output - 1) * TICKS_PER_OUTPUT, output * TICKS_PER_OUTPUT);
    wall += omp_get_wtime() - wall_start;
    exact_forces(N, everyone, t, exact);
    const double predicted_end = online_end_of_interval(t, groups_file);
    write_snapshot(snap_file, t, exact);
    fprintf(cost_file, "%.5f,%lld,%lld,%lld,%.4f,%.4e,%.3e,%.4g\n", t, n_events, n_updates,
            n_rebuilds, wall, (total_energy(exact) - energy0) / fabs(energy0),
            median_force_error(exact), params.step_accuracy);
    if (params.online_target > 0 && per_particle)
      params.step_accuracy *=
          fmin(1.25, fmax(0.5, sqrt(params.online_target / fmax(predicted_end, 1e-9))));
    fflush(cost_file);
    fflush(groups_file);
  }
  printf("%-22s wall %7.2f s  events %8lld  updates/N %7.1f  rebuilds %5lld  force error %.1e\n",
         params.name, wall, n_events, (double)n_updates / N, n_rebuilds, initial_force_error);
  fflush(stdout);
  fclose(snap_file);
  fclose(cost_file);
  fclose(groups_file);
  online_free();
  free(exact);
  free_workspace();
}

static void check_final_state(void) {
  for (int i = 0; i < N; ++i) {
    for (int k = 0; k < 3; ++k) {
      if (!isfinite(particles[i].x[k]) || !isfinite(particles[i].v[k]) || !isfinite(particles[i].acc[k]))
        fail("produce finite state for", params.input);
    }
  }
}

static void write_final_state(const char *path) {
  FILE *file = fopen(path, "w");
  if (!file) fail("write", path);
  fprintf(file, "%d\n", N);
  for (int i = 0; i < N; ++i) {
    const Particle *p = &particles[i];
    fprintf(file, "%.17g", p->m);
    for (int k = 0; k < 3; ++k) fprintf(file, " %.17g", p->x[k]);
    for (int k = 0; k < 3; ++k) fprintf(file, " %.17g", p->v[k]);
    for (int k = 0; k < 3; ++k) fprintf(file, " %.17g", p->acc[k]);
    fputc('\n', file);
  }
  if (fclose(file)) fail("write", path);
}

void benchmark(Params p, int steps, int samples, int warmups, const char *output) {
  params = p;
  per_particle = track_errors = false;
  load_particles(params.input);
  Particle *initial = malloc(sizeof *initial * N);
  if (!initial) fail("allocate reset state for", params.input);
  memcpy(initial, particles, sizeof *initial * N);
  tick_time = params.dt_global;
  allocate_workspace();

  puts("sample,seconds");
  for (int sample = -warmups; sample < samples; ++sample) {
    memcpy(particles, initial, sizeof *initial * N);
    const double start = omp_get_wtime();
    initialize_forces();
    integrate_interval(0, steps);
    const double elapsed = omp_get_wtime() - start;
    check_final_state();
    if (sample >= 0) printf("%d,%.17g\n", sample + 1, elapsed);
  }
  fprintf(stderr, "events=%lld updates=%lld rebuilds=%lld\n", n_events, n_updates, n_rebuilds);
  write_final_state(output);
  free(initial);
  free_workspace();
}
