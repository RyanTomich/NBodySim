#include "nbody.h"
#include <sys/stat.h>

Params params;
int N;
Particle *particles;

static double tick_time;
static double force_noise;
static bool per_particle;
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
      .method = BH,
      .mode = PER_PARTICLE,
      .eps = 0.002,
      .step_fraction = 0.03,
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

static void load_particles(const char *path) {
  FILE *file = fopen(path, "r");
  if (!file || fscanf(file, "%d", &N) != 1 || N < 2) fail("read", path);
  particles = calloc(N, sizeof *particles);
  double center[3] = {}, velocity[3] = {}, mass = 0;
  for (int i = 0; i < N; ++i) {
    Particle *p = &particles[i];
    if (fscanf(file, "%lf %lf %lf %lf %lf %lf %lf %*f %*f %*f", &p->m, &p->x[0], &p->x[1], &p->x[2],
               &p->v[0], &p->v[1], &p->v[2]) != 7)
      fail("read", path);
    add_scaled3(center, p->m, p->x);
    add_scaled3(velocity, p->m, p->v);
    mass += p->m;
  }
  fclose(file);
  for (int i = 0; i < N; ++i) {
    add_scaled3(particles[i].x, -1 / mass, center);
    add_scaled3(particles[i].v, -1 / mass, velocity);
  }
}

static double dynamical_step(double pot, const double *acc) {
  return params.step_fraction * sqrt(fabs(pot)) / (norm3(acc) + 1e-300);
}

static double natural_step_of(const Particle *p) {
  const double h_start = dynamical_step(p->pot, p->acc[0]);
  if (p->t_acc[1] < 0) return h_start;
  double jerk[3], h = h_start;
  for (int k = 0; k < 3; ++k) jerk[k] = (p->acc[0][k] - p->acc[1][k]) / (p->t_acc[0] - p->t_acc[1]);
  for (int iteration = 0; iteration < 2; ++iteration) {
    double acc_end[3];
    for (int k = 0; k < 3; ++k) acc_end[k] = p->acc[0][k] + jerk[k] * h;
    const double pot_end = p->pot - dot3(p->acc[0], p->v) * h;
    h = 0.5 * (h_start + dynamical_step(pot_end, acc_end));
  }
  return h;
}

static StepError step_error(const Particle *p, const double *a_new, double t) {
  const double h = t - p->t_acc[0];
  StepError e = {.noise = 1.2 * h * force_noise * norm3(a_new)};
  if (p->t_acc[1] < 0) return e;
  const double d01 = h, d12 = p->t_acc[0] - p->t_acc[1];
  for (int k = 0; k < 3; ++k) {
    const double jerk = (a_new[k] - p->acc[0][k]) / d01;
    const double snap = 2 * (jerk - (p->acc[0][k] - p->acc[1][k]) / d12) / (d01 + d12);
    e.dv[k] = h * h * h / 12 * snap;
    e.dx[k] = -h * h * h / 6 * (jerk - 0.5 * h * snap);
  }
  return e;
}

static void finish_step(int i, const Force *f, double t, double h) {
  Particle *p = &particles[i];
  const StepError e = step_error(p, f->acc, t);
  memmove(p->acc[1], p->acc[0], 2 * sizeof p->acc[0]);
  memmove(p->t_acc + 1, p->t_acc, 2 * sizeof p->t_acc[0]);
  memcpy(p->acc[0], f->acc, sizeof f->acc);
  p->t_acc[0] = t;
  p->pot = f->pot;
  record_step_error(i, &e);
  add_scaled3(p->v, 0.5 * h, p->acc[0]);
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
    const long long alignment = now ? now & -now : TICKS_PER_OUTPUT;
    for (int q = 0; q < n_active; ++q) {
      Particle *p = &particles[active[q]];
      const long long end = (now + (long long)(p->natural_step / tick_time)) / grid * grid;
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
      add_scaled3(p->v, 0.5 * p->step_ticks * tick_time, p->acc[0]);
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

void run(Params p) {
  params = p;
  per_particle = params.mode == PER_PARTICLE;
  load_particles(params.input);
  Force *exact = malloc(sizeof *exact * N);
  force = malloc(sizeof *force * N);
  active = malloc(sizeof *active * N);
  everyone = malloc(sizeof *everyone * N);
  for (int i = 0; i < N; ++i) {
    particles[i].t_acc[1] = particles[i].t_acc[2] = -1;
    everyone[i] = i;
  }
  tick_time = params.dt_output / (double)TICKS_PER_OUTPUT;
  n_events = n_updates = 0;
  forces_init();
  build_tree(0);
  compute_forces(N, everyone, 0, force);
  exact_forces(N, everyone, 0, exact);
  for (int i = 0; i < N; ++i) {
    memcpy(particles[i].acc[0], force[i].acc, sizeof force[i].acc);
    particles[i].pot = force[i].pot;
  }
  online_init(exact);
  const double energy0 = total_energy(exact);
  force_noise = 2 * probe_force_error(exact, force, 0);

  make_directories(params.output_dir);
  FILE *snap_file = open_output(".snap", "wb"), *cost_file = open_output(".csv", "w");
  FILE *groups_file = open_output("_groups.csv", "w");
  fwrite(&N, sizeof N, 1, snap_file);
  write_snapshot(snap_file, 0, exact);
  fprintf(cost_file, "t,events,updates,rebuilds,wall,dE,ferr\n0,0,0,0,0,0,%.3e\n", force_noise / 2);
  write_groups_header(groups_file);

  double wall = 0;
  for (int output = 1; output * params.dt_output <= params.t_end + 1e-9; ++output) {
    const double wall_start = omp_get_wtime(), t = output * params.dt_output;
    integrate_interval((output - 1) * TICKS_PER_OUTPUT, output * TICKS_PER_OUTPUT);
    wall += omp_get_wtime() - wall_start;
    build_tree(t);
    exact_forces(N, everyone, t, exact);
    compute_forces(N, everyone, t, force);
    const double force_error = online_end_of_interval(t, exact, force, groups_file);
    write_snapshot(snap_file, t, exact);
    fprintf(cost_file, "%.5f,%lld,%lld,%lld,%.4f,%.4e,%.3e\n", t, n_events, n_updates, n_rebuilds,
            wall, (total_energy(exact) - energy0) / fabs(energy0), force_error);
    fflush(cost_file);
    fflush(groups_file);
  }
  printf("%-22s wall %7.2f s  events %8lld  updates/N %7.1f  rebuilds %5lld  force error %.1e\n",
         params.name, wall, n_events, (double)n_updates / N, n_rebuilds, force_noise / 2);
  fflush(stdout);
  fclose(snap_file);
  fclose(cost_file);
  fclose(groups_file);
  forces_free();
  online_free();
  free(particles);
  free(exact);
  free(force);
  free(active);
  free(everyone);
}
