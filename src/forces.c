#include "nbody.h"

constexpr int SUMS = 11;
constexpr int TILE = 512;

static double *gathered, *partial;
static int gathered_capacity, partial_capacity;

static double sweep(const DirectPass *pass, int n, const int *ids, const bool *skip, bool rule,
                    double *dv, double *acc, double *pot, double *far_acc, double *far_pot) {
  const int threads = omp_get_max_threads(), tiles = (N + TILE - 1) / TILE;
  gathered = reserve(gathered, &gathered_capacity, 7 * n, sizeof *gathered);
  for (int q = 0; q < n; ++q) {
    const int i = ids[q];
    double x[3];
    position_at(i, pass->now, x);
    for (int c = 0; c < 3; ++c) gathered[c * n + q] = x[c];
    gathered[3 * n + q] = pass->m[i];
    gathered[4 * n + q] = rule ? pass->close_half[i] : 0;
    gathered[5 * n + q] = pass->open_half[i];
    gathered[6 * n + q] = rule ? 0 : pass->old_open_half[i];
  }
  partial = reserve(partial, &partial_capacity, SUMS * n * threads, sizeof *partial);
  const double *ax = gathered, *ay = gathered + n, *az = gathered + 2 * n, *am = gathered + 3 * n;
  const double *ac = gathered + 4 * n, *ao = gathered + 5 * n, *ag = gathered + 6 * n;
  const double eps2 = params.eps * params.eps;
  double fastest = 0;
#pragma omp parallel if (tiles > 1) reduction(max : fastest)
  {
    double *mine = partial + (size_t)SUMS * n * omp_get_thread_num();
    memset(mine, 0, sizeof *mine * SUMS * n);
    double rx[TILE], ry[TILE], rz[TILE];
#pragma omp for schedule(dynamic, 1)
    for (int tile = 0; tile < tiles; ++tile) {
      const int j0 = tile * TILE, count = j0 + TILE < N ? TILE : N - j0;
      if (rule)
        for (int k = 0; k < count; ++k) {
          const double dt = (double)(pass->now - motion.t0[j0 + k]) * TICK_TIME;
          pass->x[j0 + k] = motion.x[0][j0 + k] + motion.v[0][j0 + k] * dt;
          pass->y[j0 + k] = motion.x[1][j0 + k] + motion.v[1][j0 + k] * dt;
          pass->z[j0 + k] = motion.x[2][j0 + k] + motion.v[2][j0 + k] * dt;
        }
      const double *sx = pass->x + j0, *sy = pass->y + j0, *sz = pass->z + j0, *sm = pass->m + j0;
      const double *sc = pass->close_half + j0, *so = pass->open_half + j0;
      const double *sg = pass->old_open_half + j0;
      memset(rx, 0, sizeof rx);
      memset(ry, 0, sizeof ry);
      memset(rz, 0, sizeof rz);
      for (int q = 0; q < n; ++q) {
        const double xi = ax[q], yi = ay[q], zi = az[q], mi = am[q], ci = ac[q], oi = ao[q],
                     gi = ag[q];
        double ix = 0, iy = 0, iz = 0, gx = 0, gy = 0, gz = 0, gp = 0, nx = 0, ny = 0, nz = 0,
               np = 0;
#pragma omp simd reduction(+ : ix, iy, iz, gx, gy, gz, gp, nx, ny, nz, np)
        for (int k = 0; k < count; ++k) {
          const double dx = sx[k] - xi, dy = sy[k] - yi, dz = sz[k] - zi;
          const double d2 = dx * dx + dy * dy + dz * dz;
          const double inv_r2 = d2 > 0 ? 1 / (d2 + eps2) : 0, inv_r = sqrt(inv_r2),
                       k3 = inv_r * inv_r2;
          const double w = (smaller(ci, sc[k]) + smaller(oi, so[k]) - smaller(gi, sg[k])) * k3;
          ix += sm[k] * w * dx;
          iy += sm[k] * w * dy;
          iz += sm[k] * w * dz;
          rx[k] -= mi * w * dx;
          ry[k] -= mi * w * dy;
          rz[k] -= mi * w * dz;
          if (rule) {
            const double mk = sm[k] * k3, s = near_fraction(d2);
            gx += mk * dx;
            gy += mk * dy;
            gz += mk * dz;
            gp -= sm[k] * inv_r;
            nx += s * mk * dx;
            ny += s * mk * dy;
            nz += s * mk * dz;
            np -= s * sm[k] * inv_r;
          }
        }
        const double sums[SUMS] = {ix, iy, iz, gx, gy, gz, gp, nx, ny, nz, np};
        for (int k = 0; k < SUMS; ++k) mine[(size_t)SUMS * q + k] += sums[k];
      }
      for (int k = 0; k < count; ++k) {
        const int j = j0 + k;
        if (skip && !skip[j]) {
          motion.x[0][j] = pass->x[j];
          motion.x[1][j] = pass->y[j];
          motion.x[2][j] = pass->z[j];
          motion.t0[j] = pass->now;
          motion.v[0][j] += rx[k];
          motion.v[1][j] += ry[k];
          motion.v[2][j] += rz[k];
        }
        double v[3];
        velocity_of(j, v);
        fastest = fmax(fastest, dot3(v, v));
      }
    }
#pragma omp for
    for (int q = 0; q < n; ++q) {
      double sum[SUMS] = {};
      for (int t = 0; t < omp_get_num_threads(); ++t)
        for (int k = 0; k < SUMS; ++k) sum[k] += partial[(size_t)SUMS * (n * t + q) + k];
      for (int c = 0; c < 3 && dv; ++c) dv[3 * ids[q] + c] += sum[c];
      if (!rule) continue;
      for (int c = 0; c < 3; ++c) {
        acc[3 * q + c] = sum[3 + c];
        far_acc[3 * q + c] = sum[3 + c] - sum[7 + c];
      }
      pot[q] = sum[6];
      far_pot[q] = sum[6] - sum[10];
    }
  }
  return fastest;
}

double direct_pass(const DirectPass *pass, int n, const int *ids, double *dv, double *acc,
                   double *pot, double *far_acc, double *far_pot) {
  return sweep(pass, n, ids, pass->is_active, true, dv, acc, pot, far_acc, far_pot);
}

void direct_field(const DirectPass *pass, int n, const int *ids, double *acc, double *pot,
                  double *far_acc, double *far_pot) {
  if (n) sweep(pass, n, ids, NULL, true, NULL, acc, pot, far_acc, far_pot);
}

void direct_correction(const DirectPass *pass, int n, const int *ids, const bool *is_changed,
                       double *dv) {
  if (n) sweep(pass, n, ids, is_changed, false, dv, NULL, NULL, NULL, NULL);
}

void direct_candidates(const DirectPass *pass, const double *y, double reach, int self,
                       void (*visit)(int j, void *context), void *context) {
  const double reach2 = reach * reach;
  for (int j0 = 0; j0 < N; j0 += TILE) {
    const int count = j0 + TILE < N ? TILE : N - j0;
    const double *sx = pass->x + j0, *sy = pass->y + j0, *sz = pass->z + j0;
    int hits = 0;
#pragma omp simd reduction(+ : hits)
    for (int k = 0; k < count; ++k) {
      const double dx = sx[k] - y[0], dy = sy[k] - y[1], dz = sz[k] - y[2];
      hits += dx * dx + dy * dy + dz * dz < reach2;
    }
    for (int k = 0; hits && k < count; ++k) {
      const double dx = sx[k] - y[0], dy = sy[k] - y[1], dz = sz[k] - y[2];
      if (j0 + k != self && dx * dx + dy * dy + dz * dz < reach2) visit(j0 + k, context);
    }
  }
}

void kick_everyone(const double *x, const double *y, const double *z, const double *m,
                   double weight, double *dv) {
  const int threads = omp_get_max_threads();
  partial = reserve(partial, &partial_capacity, 3 * N * threads, sizeof *partial);
  const double eps2 = params.eps * params.eps;
#pragma omp parallel
  {
    double *mine = partial + 3 * (size_t)N * omp_get_thread_num();
    memset(mine, 0, sizeof *mine * 3 * N);
#pragma omp for schedule(dynamic, 16)
    for (int i = 0; i < N; ++i) {
      const double xi = x[i], yi = y[i], zi = z[i], mi = m[i];
      double ax = 0, ay = 0, az = 0;
#pragma omp simd reduction(+ : ax, ay, az)
      for (int j = i + 1; j < N; ++j) {
        const double rx = x[j] - xi, ry = y[j] - yi, rz = z[j] - zi;
        const double inv_r2 = 1 / (rx * rx + ry * ry + rz * rz + eps2),
                     k = weight * inv_r2 * sqrt(inv_r2);
        ax += m[j] * k * rx;
        ay += m[j] * k * ry;
        az += m[j] * k * rz;
        mine[3 * j] -= mi * k * rx;
        mine[3 * j + 1] -= mi * k * ry;
        mine[3 * j + 2] -= mi * k * rz;
      }
      mine[3 * i] += ax;
      mine[3 * i + 1] += ay;
      mine[3 * i + 2] += az;
    }
#pragma omp for
    for (int k = 0; k < 3 * N; ++k) {
      double sum = 0;
      for (int t = 0; t < omp_get_num_threads(); ++t) sum += partial[3 * (size_t)N * t + k];
      dv[k] += sum;
    }
  }
}

constexpr int N_LOCAL = 40;

long long n_rebuilds;

typedef struct {
  double mass;
  double D[2][3];
  double S[3][9];
} Moments;

typedef struct {
  int child[8];
  int parent, depth;
  int first, count;
  double center[3];
  double half_size;
  double radius;
  double max_speed;
  double list_speed;
  Moments moments;
} Cell;

typedef struct {
  int *item, n, capacity;
} IntList;

typedef struct {
  IntList m2l;
  IntList p2p;
  double local[N_LOCAL];
  int n_users;
} FmmCell;

static Cell *cells;
static FmmCell *fmm_cells;
static int n_cells, cell_capacity, fmm_capacity;
static bool lists_stale, fmm_lists_ready, with_near;
static double t_build, eps2, theta2;
static int *tree_order, *place_in_tree, *leaf_of, *tree_scratch;
static double *tree_pos;
static double *line_x, *line_v, *line_m;

void forces_init(int n_all) {
  tree_order = malloc(sizeof(int) * N);
  place_in_tree = malloc(sizeof(int) * n_all);
  for (int j = 0; j < n_all; ++j) place_in_tree[j] = -1;
  leaf_of = malloc(sizeof(int) * N);
  tree_scratch = malloc(sizeof(int) * N);
  tree_pos = malloc(sizeof(double) * 3 * N);
  line_x = malloc(sizeof(double) * 3 * N);
  line_v = malloc(sizeof(double) * 3 * N);
  line_m = malloc(sizeof(double) * N);
  eps2 = params.eps * params.eps;
  theta2 = params.theta_bh * params.theta_bh;
  with_near = !params.fixed;
}

static void push(IntList *list, int value) {
  list->item = reserve(list->item, &list->capacity, list->n + 1, sizeof *list->item);
  list->item[list->n++] = value;
}

static int new_cell(int parent, const double *center, double half_size, int first, int count) {
  cells = reserve(cells, &cell_capacity, n_cells + 1, sizeof *cells);
  Cell *c = &cells[n_cells];
  *c = (Cell){.parent = parent,
              .depth = parent < 0 ? 0 : cells[parent].depth + 1,
              .first = first,
              .count = count,
              .half_size = half_size};
  memcpy(c->center, center, sizeof c->center);
  for (int k = 0; k < 8; ++k) c->child[k] = -1;
  return n_cells++;
}

static inline bool is_leaf(const Cell *c) {
  for (int k = 0; k < 8; ++k)
    if (c->child[k] >= 0) return false;
  return true;
}

static void add_line(Moments *mo, double w, const double *d, const double *u) {
  for (int a = 0; a < 3; ++a) {
    mo->D[0][a] += w * d[a];
    mo->D[1][a] += w * u[a];
    for (int b = 0; b < 3; ++b) {
      mo->S[0][3 * a + b] += w * d[a] * d[b];
      mo->S[1][3 * a + b] += w * (d[a] * u[b] + u[a] * d[b]);
      mo->S[2][3 * a + b] += w * u[a] * u[b];
    }
  }
}

static inline int octant(const double *p, const double *c) {
  return (p[0] > c[0]) | (p[1] > c[1]) << 1 | (p[2] > c[2]) << 2;
}

static void split_cell(int ci, const double *pos, int *scratch, int depth) {
  const int first = cells[ci].first, count = cells[ci].count;
  const double half = cells[ci].half_size;
  double center[3];
  memcpy(center, cells[ci].center, sizeof center);
  if (count <= LEAF_SIZE || depth > 40) return;
  int n_in[8] = {}, start[8], next[8];
  for (int q = first; q < first + count; ++q) n_in[octant(pos + 3 * tree_order[q], center)]++;
  start[0] = first;
  for (int k = 1; k < 8; ++k) start[k] = start[k - 1] + n_in[k - 1];
  memcpy(next, start, sizeof next);
  for (int q = first; q < first + count; ++q)
    scratch[next[octant(pos + 3 * tree_order[q], center)]++] = tree_order[q];
  memcpy(tree_order + first, scratch + first, sizeof(int) * count);
  for (int k = 0; k < 8; ++k) {
    if (!n_in[k]) continue;
    double child_center[3];
    for (int d = 0; d < 3; ++d) child_center[d] = center[d] + (k >> d & 1 ? 0.5 : -0.5) * half;
    const int c = new_cell(ci, child_center, half / 2, start[k], n_in[k]);
    cells[ci].child[k] = c;
    split_cell(c, pos, scratch, depth + 1);
  }
}

static void add_child_moments(Cell *parent, const Cell *child) {
  Moments *p = &parent->moments;
  const Moments *c = &child->moments;
  double h[3];
  sub3(child->center, parent->center, h);
  p->mass += c->mass;
  for (int a = 0; a < 3; ++a) {
    p->D[0][a] += c->D[0][a] + c->mass * h[a];
    p->D[1][a] += c->D[1][a];
    for (int b = 0; b < 3; ++b) {
      const int ab = 3 * a + b;
      p->S[0][ab] += c->S[0][ab] + h[a] * c->D[0][b] + c->D[0][a] * h[b] + c->mass * h[a] * h[b];
      p->S[1][ab] += c->S[1][ab] + h[a] * c->D[1][b] + c->D[1][a] * h[b];
      p->S[2][ab] += c->S[2][ab];
    }
  }
}

static int *dirty, n_dirty, dirty_capacity, *depth_count, *by_depth, depth_capacity,
    by_depth_capacity;
static unsigned char *is_dirty;
static int is_dirty_capacity;

static void start_dirty(void) {
  if (is_dirty_capacity < n_cells) {
    is_dirty = realloc(is_dirty, n_cells);
    memset(is_dirty + is_dirty_capacity, 0, n_cells - is_dirty_capacity);
    is_dirty_capacity = n_cells;
  }
  n_dirty = 0;
}

static void mark_dirty(int c) {
  if (is_dirty[c]) return;
  is_dirty[c] = 1;
  dirty = reserve(dirty, &dirty_capacity, n_dirty + 1, sizeof *dirty);
  dirty[n_dirty++] = c;
}

static void recompute_cell(int ci) {
  Cell *c = &cells[ci];
  c->moments = (Moments){};
  c->max_speed = 0;
  double radius2 = 0, radius = 0;
  if (is_leaf(c)) {
    for (int q = c->first; q < c->first + c->count; ++q) {
      double d[3];
      sub3(line_x + 3 * q, c->center, d);
      c->moments.mass += line_m[q];
      add_line(&c->moments, line_m[q], d, line_v + 3 * q);
      radius2 = fmax(radius2, dot3(d, d));
      c->max_speed = fmax(c->max_speed, norm3(line_v + 3 * q));
    }
    radius = sqrt(radius2);
  } else {
    for (int k = 0; k < 8; ++k) {
      if (c->child[k] < 0) continue;
      const Cell *child = &cells[c->child[k]];
      add_child_moments(c, child);
      c->max_speed = fmax(c->max_speed, child->max_speed);
      radius = fmax(radius, sqrt(dist2(child->center, c->center)) + child->radius);
    }
  }
  c->radius = radius;
}

static void recompute_dirty(void) {
  int deepest = 0;
  for (int k = 0; k < n_dirty; ++k)
    deepest = cells[dirty[k]].depth > deepest ? cells[dirty[k]].depth : deepest;
  depth_count = reserve(depth_count, &depth_capacity, deepest + 2, sizeof *depth_count);
  memset(depth_count, 0, sizeof *depth_count * (deepest + 2));
  for (int k = 0; k < n_dirty; ++k) ++depth_count[cells[dirty[k]].depth + 1];
  for (int d = 1; d <= deepest + 1; ++d) depth_count[d] += depth_count[d - 1];
  by_depth = reserve(by_depth, &by_depth_capacity, n_dirty, sizeof *by_depth);
  for (int k = 0; k < n_dirty; ++k) by_depth[depth_count[cells[dirty[k]].depth]++] = dirty[k];
  for (int d = deepest, end = n_dirty; d >= 0; --d) {
    const int begin = d == 0 ? 0 : depth_count[d - 1];
#pragma omp parallel for schedule(dynamic, 16) if (end - begin > 256)
    for (int k = begin; k < end; ++k) recompute_cell(by_depth[k]);
    end = begin;
  }
  for (int k = 0; k < n_dirty; ++k) is_dirty[dirty[k]] = 0;
}

void update_tree_after_kicks(const int *kicked, int n, double t) {
  const double dt = t - t_build;
  start_dirty();
  for (int q = 0; q < n; ++q) {
    const int j = kicked[q], place = place_in_tree[j];
    if (place < 0) continue;
    for (int k = 0; k < 3; ++k) {
      line_x[3 * place + k] = motion.x[k][j] + motion.v[k][j] * (t - time_of(motion.t0[j]) - dt);
      line_v[3 * place + k] = motion.v[k][j];
    }
    for (int c = leaf_of[j]; c >= 0 && !is_dirty[c]; c = cells[c].parent) mark_dirty(c);
  }
  recompute_dirty();
  for (int k = 0; k < n_dirty; ++k)
    lists_stale |= cells[dirty[k]].max_speed > cells[dirty[k]].list_speed;
}

void build_tree(double t) {
  double *pos = tree_pos, center[3], extent = 0;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  const int n = N;
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < 3; ++k) {
      pos[3 * j + k] = motion.x[k][j] + motion.v[k][j] * (t - time_of(motion.t0[j]));
      lo[k] = fmin(lo[k], pos[3 * j + k]);
      hi[k] = fmax(hi[k], pos[3 * j + k]);
    }
    tree_order[j] = j;
  }
  for (int k = 0; k < 3; ++k) {
    center[k] = (lo[k] + hi[k]) / 2;
    extent = fmax(extent, hi[k] - lo[k]);
  }
  n_cells = 0;
  new_cell(-1, center, extent / 2 * 1.0001 + 1e-12, 0, n);
  split_cell(0, pos, tree_scratch, 0);
#pragma omp parallel for if (n > 8192)
  for (int q = 0; q < n; ++q) {
    const int j = tree_order[q];
    place_in_tree[j] = q;
    line_m[q] = particles[j].m;
    memcpy(line_x + 3 * q, pos + 3 * j, sizeof(double) * 3);
    velocity_of(j, line_v + 3 * q);
  }
  start_dirty();
  for (int c = 0; c < n_cells; ++c) {
    mark_dirty(c);
    for (int q = cells[c].first; is_leaf(&cells[c]) && q < cells[c].first + cells[c].count; ++q)
      leaf_of[tree_order[q]] = c;
  }
  recompute_dirty();
  for (int c = 0; c < n_cells; ++c)
    cells[c].list_speed = (1 + LIST_SPEED_MARGIN) * cells[c].max_speed;
  t_build = t;
  ++n_rebuilds;
  lists_stale = false;
  fmm_lists_ready = false;
}

bool rebuild_due(double t) { return t - t_build > REBUILD_INTERVAL || lists_stale; }

static void sum_lines(const double *y, int q_begin, int q_end, int self, double dt, Force *f) {
  const bool near = with_near;
  double ax = 0, ay = 0, az = 0, pot = 0, nx = 0, ny = 0, nz = 0, near_pot = 0;
#pragma omp simd reduction(+ : ax, ay, az, pot, nx, ny, nz, near_pot)
  for (int q = q_begin; q < q_end; ++q) {
    if (q == self) continue;
    double r[3];
    for (int k = 0; k < 3; ++k) r[k] = line_x[3 * q + k] + line_v[3 * q + k] * dt - y[k];
    double inv_r;
    const double inv_r3 = softened(dot3(r, r), &inv_r), scale = line_m[q] * inv_r3;
    ax += scale * r[0];
    ay += scale * r[1];
    az += scale * r[2];
    pot -= line_m[q] * inv_r;
    if (near) {
      const double fraction = near_fraction(dot3(r, r)) * line_m[q];
      nx += fraction * inv_r3 * r[0];
      ny += fraction * inv_r3 * r[1];
      nz += fraction * inv_r3 * r[2];
      near_pot -= fraction * inv_r;
    }
  }
  f->acc[0] += ax;
  f->acc[1] += ay;
  f->acc[2] += az;
  f->pot += pot;
  f->near_acc[0] += nx;
  f->near_acc[1] += ny;
  f->near_acc[2] += nz;
  f->near_pot += near_pot;
}

static void multipole_to_local(double *L, const double *center_a, const Cell *b, double dt) {
  const Moments *mo = &b->moments;
  const double M = mo->mass;
  double R[3], SR[3], D[3], S[9];
  for (int k = 0; k < 3; ++k) D[k] = mo->D[0][k] + dt * mo->D[1][k];
  for (int k = 0; k < 9; ++k) S[k] = mo->S[0][k] + dt * (mo->S[1][k] + dt * mo->S[2][k]);
  sub3(center_a, b->center, R);
  const double g1 = 1 / sqrt(dot3(R, R) + eps2), inv_R2 = g1 * g1;
  const double g3 = g1 * inv_R2, g5 = g3 * inv_R2, g7 = g5 * inv_R2;
  for (int i = 0; i < 3; ++i) SR[i] = dot3(S + 3 * i, R);
  const double RD = dot3(R, D), RSR = dot3(R, SR), trace_S = S[0] + S[4] + S[8];
  L[0] += M * g1 + RD * g3 + 0.5 * (3 * RSR * g5 - trace_S * g3);
  for (int i = 0; i < 3; ++i) {
    L[1 + i] += -M * R[i] * g3 - 3 * R[i] * RD * g5 + D[i] * g3 +
                0.5 * (-15 * R[i] * RSR * g7 + 3 * (2 * SR[i] + R[i] * trace_S) * g5);
    for (int j = 0; j < 3; ++j) {
      L[4 + 3 * i + j] += M * (3 * R[i] * R[j] * g5 - (i == j) * g3) + 15 * R[i] * R[j] * RD * g7 -
                          3 * ((i == j) * RD + R[i] * D[j] + D[i] * R[j]) * g5;
      for (int k = 0; k < 3; ++k)
        L[13 + 9 * i + 3 * j + k] +=
            M * (-15 * R[i] * R[j] * R[k] * g7 +
                 3 * ((i == j) * R[k] + (i == k) * R[j] + (j == k) * R[i]) * g5);
    }
  }
}

static void evaluate_local(const double *L, const double *r, Force *f) {
  double L2r[3] = {}, L3rr[3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double L3r = 0;
      for (int k = 0; k < 3; ++k) L3r += L[13 + 9 * i + 3 * j + k] * r[k];
      L2r[i] += L[4 + 3 * i + j] * r[j];
      L3rr[i] += L3r * r[j];
    }
  for (int i = 0; i < 3; ++i) f->acc[i] += L[1 + i] + L2r[i] + 0.5 * L3rr[i];
  f->pot -= L[0] + dot3(r, L + 1) + 0.5 * dot3(r, L2r) + dot3(r, L3rr) / 6;
}

static inline bool bh_accepts(const Cell *c, const double *y, double dt) {
  const double R = c->radius + c->max_speed * fabs(dt);
  return R * R < theta2 * dist2(y, c->center);
}

static void multipoles_to_point(const double *y, const int *list, int n, double dt, Force *f) {
  double ax = 0, ay = 0, az = 0, pot = 0;
#pragma omp simd reduction(+ : ax, ay, az, pot)
  for (int k = 0; k < n; ++k) {
    const Cell *c = &cells[list[k]];
    const Moments *mo = &c->moments;
    const double Rx = y[0] - c->center[0], Ry = y[1] - c->center[1], Rz = y[2] - c->center[2];
    const double Dx = mo->D[0][0] + dt * mo->D[1][0], Dy = mo->D[0][1] + dt * mo->D[1][1];
    const double Dz = mo->D[0][2] + dt * mo->D[1][2];
    const double Sxx = mo->S[0][0] + dt * (mo->S[1][0] + dt * mo->S[2][0]);
    const double Sxy = mo->S[0][1] + dt * (mo->S[1][1] + dt * mo->S[2][1]);
    const double Sxz = mo->S[0][2] + dt * (mo->S[1][2] + dt * mo->S[2][2]);
    const double Syy = mo->S[0][4] + dt * (mo->S[1][4] + dt * mo->S[2][4]);
    const double Syz = mo->S[0][5] + dt * (mo->S[1][5] + dt * mo->S[2][5]);
    const double Szz = mo->S[0][8] + dt * (mo->S[1][8] + dt * mo->S[2][8]);
    const double SRx = Sxx * Rx + Sxy * Ry + Sxz * Rz, SRy = Sxy * Rx + Syy * Ry + Syz * Rz;
    const double SRz = Sxz * Rx + Syz * Ry + Szz * Rz;
    const double g1 = 1 / sqrt(Rx * Rx + Ry * Ry + Rz * Rz + eps2), inv_R2 = g1 * g1;
    const double g3 = g1 * inv_R2, g5 = g3 * inv_R2, g7 = g5 * inv_R2, M = mo->mass;
    const double RD = Rx * Dx + Ry * Dy + Rz * Dz, RSR = Rx * SRx + Ry * SRy + Rz * SRz,
                 trace = Sxx + Syy + Szz;
    pot -= M * g1 + RD * g3 + 0.5 * (3 * RSR * g5 - trace * g3);
    ax += -M * Rx * g3 - 3 * Rx * RD * g5 + Dx * g3 +
          0.5 * (-15 * Rx * RSR * g7 + 3 * (2 * SRx + Rx * trace) * g5);
    ay += -M * Ry * g3 - 3 * Ry * RD * g5 + Dy * g3 +
          0.5 * (-15 * Ry * RSR * g7 + 3 * (2 * SRy + Ry * trace) * g5);
    az += -M * Rz * g3 - 3 * Rz * RD * g5 + Dz * g3 +
          0.5 * (-15 * Rz * RSR * g7 + 3 * (2 * SRz + Rz * trace) * g5);
  }
  f->acc[0] += ax;
  f->acc[1] += ay;
  f->acc[2] += az;
  f->pot += pot;
}

constexpr int FAR_BATCH = 256;

static double window_radius(const Cell *c) { return c->radius + c->list_speed * REBUILD_INTERVAL; }

static void build_lists(int a, const IntList *candidates) {
  const Cell *A = &cells[a];
  IntList open = {}, left = {};
  for (int k = 0; k < candidates->n; ++k) push(&open, candidates->item[k]);
  fmm_cells[a].m2l.n = fmm_cells[a].p2p.n = 0;
  while (open.n) {
    const int b = open.item[--open.n];
    const Cell *B = &cells[b];
    const double ra = window_radius(A), rb = window_radius(B);
    if (ra + rb < THETA_FMM * sqrt(dist2(A->center, B->center))) {
      push(&fmm_cells[a].m2l, b);
    } else if (is_leaf(A) && is_leaf(B)) {
      push(&fmm_cells[a].p2p, b);
    } else if (is_leaf(A) || (!is_leaf(B) && rb > ra)) {
      for (int k = 0; k < 8; ++k)
        if (B->child[k] >= 0) push(&open, B->child[k]);
    } else {
      push(&left, b);
    }
  }
  for (int k = 0; k < 8; ++k) {
    const int c = A->child[k];
    if (c < 0) continue;
#pragma omp task if (cells[c].count > N / 512)
    build_lists(c, &left);
  }
#pragma omp taskwait
  free(open.item);
  free(left.item);
}

static void build_fmm_lists(void) {
  const int old_capacity = fmm_capacity;
  fmm_cells = reserve(fmm_cells, &fmm_capacity, n_cells, sizeof *fmm_cells);
  memset(fmm_cells + old_capacity, 0, sizeof(FmmCell) * (fmm_capacity - old_capacity));
  int root = 0;
  const IntList all = {&root, 1, 1};
#pragma omp parallel
#pragma omp single
  build_lists(0, &all);
  fmm_lists_ready = true;
}

static IntList used_cells;
static void prepare_local_expansions(int n, const int *ids, double dt) {
  for (int j = 0; j < n; ++j)
    for (int c = place_in_tree[ids[j]] < 0 ? -1 : leaf_of[ids[j]]; c >= 0; c = cells[c].parent)
      if (fmm_cells[c].n_users++ == 0) push(&used_cells, c);
#pragma omp parallel for schedule(dynamic, 1) if (used_cells.n > 16)
  for (int q = 0; q < used_cells.n; ++q) {
    const double *center = cells[used_cells.item[q]].center;
    FmmCell *a = &fmm_cells[used_cells.item[q]];
    if (a->n_users < FMM_MIN_SHARE) continue;
    memset(a->local, 0, sizeof a->local);
    for (int k = 0; k < a->m2l.n; ++k)
      multipole_to_local(a->local, center, &cells[a->m2l.item[k]], dt);
  }
}

static void bh_walk(const double *y, int c, int self, double dt, Force *f) {
  int stack[512], top = 0, far[FAR_BATCH], n_far = 0;
  stack[top++] = c;
  while (top) {
    const int ci = stack[--top];
    const Cell *cell = &cells[ci];
    if ((self < cell->first || self >= cell->first + cell->count) && bh_accepts(cell, y, dt)) {
      far[n_far++] = ci;
      if (n_far == FAR_BATCH) {
        multipoles_to_point(y, far, n_far, dt, f);
        n_far = 0;
      }
    } else if (is_leaf(cell)) {
      sum_lines(y, cell->first, cell->first + cell->count, self, dt, f);
    } else {
      for (int k = 0; k < 8; ++k)
        if (cell->child[k] >= 0) stack[top++] = cell->child[k];
    }
  }
  multipoles_to_point(y, far, n_far, dt, f);
}

static void fmm_sum(const double *y, int leaf, int self, double dt, Force *f) {
  for (int c = leaf; c >= 0; c = cells[c].parent) {
    const FmmCell *fc = &fmm_cells[c];
    if (fc->n_users >= FMM_MIN_SHARE) {
      double r[3];
      sub3(y, cells[c].center, r);
      evaluate_local(fc->local, r, f);
    } else {
      multipoles_to_point(y, fc->m2l.item, fc->m2l.n, dt, f);
    }
  }
  const IntList *near = &fmm_cells[leaf].p2p;
  int far[FAR_BATCH], n_far = 0;
  for (int k = 0; k < near->n; ++k) {
    const Cell *b = &cells[near->item[k]];
    if (near->item[k] != leaf && bh_accepts(b, y, dt)) {
      far[n_far++] = near->item[k];
      if (n_far == FAR_BATCH) {
        multipoles_to_point(y, far, n_far, dt, f);
        n_far = 0;
      }
    } else {
      sum_lines(y, b->first, b->first + b->count, self, dt, f);
    }
  }
  multipoles_to_point(y, far, n_far, dt, f);
}

typedef struct {
  int j, c;
} WorkItem;
static WorkItem *items;
static int n_items, items_capacity;

static void add_item(int j, int c) {
  items = reserve(items, &items_capacity, n_items + 1, sizeof *items);
  items[n_items++] = (WorkItem){j, c};
}

static void split_into_subtrees(int j, const double *y, int c, int depth, double dt) {
  const Cell *cell = &cells[c];
  if (depth == 2 || is_leaf(cell) || bh_accepts(cell, y, dt)) {
    add_item(j, c);
    return;
  }
  for (int k = 0; k < 8; ++k)
    if (cell->child[k] >= 0) split_into_subtrees(j, y, cell->child[k], depth + 1, dt);
}

void compute_forces(int n, const int *ids, int64_t tick, Force *out) {
  const double t = time_of(tick);
  static Force *partial;
  static int partial_capacity;
  if (n == 0) return;
  const double dt = t - t_build;
  const int n_threads = omp_get_max_threads();
  const bool use_fmm = params.method == FMM && fabs(dt) <= REBUILD_INTERVAL;
  if (use_fmm && !fmm_lists_ready) build_fmm_lists();
  n_items = 0;
  for (int j = 0; j < n; ++j) {
    if (use_fmm || n >= 4 * n_threads)
      add_item(j, 0);
    else {
      double y[3];
      position_at(ids[j], tick, y);
      split_into_subtrees(j, y, 0, 0, dt);
    }
  }
  if (use_fmm) prepare_local_expansions(n, ids, dt);
  partial = reserve(partial, &partial_capacity, n_items, sizeof *partial);
#pragma omp parallel for schedule(dynamic, 1 + n_items / (256 * n_threads)) if (n_items > 48)
  for (int w = 0; w < n_items; ++w) {
    const int i = ids[items[w].j];
    Force f = {};
    double y[3];
    position_at(i, tick, y);
    const int self = eps2 == 0 ? place_in_tree[i] : -1;
    if (use_fmm && place_in_tree[i] >= 0)
      fmm_sum(y, leaf_of[i], self, dt, &f);
    else
      bh_walk(y, items[w].c, self, dt, &f);
    partial[w] = f;
  }
  memset(out, 0, sizeof(Force) * n);
  for (int w = 0; w < n_items; ++w) {
    add_scaled3(out[items[w].j].acc, 1, partial[w].acc);
    add_scaled3(out[items[w].j].near_acc, 1, partial[w].near_acc);
    out[items[w].j].pot += partial[w].pot;
    out[items[w].j].near_pot += partial[w].near_pot;
  }
  if (params.eps > 0)
    for (int j = 0; j < n; ++j) out[j].pot += particles[ids[j]].m / params.eps;
  for (int q = 0; q < used_cells.n; ++q) fmm_cells[used_cells.item[q]].n_users = 0;
  used_cells.n = 0;
}

void tree_neighbors(const double *y, double reach, double t, int self,
                    void (*visit)(int j, void *context), void *context) {
  const double dt = t - t_build;
  int stack[512], top = 0;
  stack[top++] = 0;
  while (top) {
    const Cell *c = &cells[stack[--top]];
    const double r = reach + c->radius + c->max_speed * fabs(dt);
    if (dist2(y, c->center) > r * r) continue;
    if (!is_leaf(c)) {
      for (int k = 0; k < 8; ++k)
        if (c->child[k] >= 0) stack[top++] = c->child[k];
      continue;
    }
    for (int q = c->first; q < c->first + c->count; ++q) {
      const int j = tree_order[q];
      if (j == self) continue;
      double x[3];
      for (int k = 0; k < 3; ++k) x[k] = line_x[3 * q + k] + line_v[3 * q + k] * dt;
      if (dist2(y, x) < reach * reach) visit(j, context);
    }
  }
}
