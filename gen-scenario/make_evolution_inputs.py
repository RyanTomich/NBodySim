#!/usr/bin/env python3
"""Generate the evolution benchmark's initial states: galaxy merger, Hernquist sphere, Plummer sphere in equilibrium,
and satellite infall, each as <family>/n<N>.txt with a <family>/n<N>.source.json provenance file.

Run from the repository root after `make build/distribution_bench` (it relaxes the galaxy disk). Requires NumPy (the
galaxy merger reproduces GalaxyMerger's NumPy random stream, seed 42). Existing files are never overwritten.

  python3 gen-scenario/make_evolution_inputs.py 1024 4096                 # -> gen-scenario/inputs/generated/
  python3 gen-scenario/make_evolution_inputs.py --output-dir gen-scenario/inputs 16384 65536

Units G = 1, equal particle masses, seed 42.
  galaxy_merger:       GalaxyMerger (github.com/CorboPy/GalaxyMerger, revision 785b91b) recipe, as the catalog's
                       galaxy_merger: create_disk with N/2 particles, relaxed 1000 steps of 0.002 with direct sums and
                       softening 1e18 m (0.0162 scale radii), recentred, then setup_collision.py's defaults. Reproduces
                       the catalog's n1024 and n4096 to round-off (~1e-13: the parallel direct sums of the relaxation
                       depend on the thread count in the last digits, so files are not byte-identical across machines).
  hernquist_sphere:    M = 1, a = 1, truncated at 100 a, velocities from the isotropic distribution function.
  plummer_equilibrium: M = 1, b = 1, truncated at 20 b, Aarseth, Henon & Wielen (1974) sampling.
  satellite_infall:    Hernquist host (95 % of the particles) and a Plummer satellite (5 %, b = 0.05) starting at r = 1
                       with half the host's circular velocity.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

KPC = 3.086e19
GALAXY_REVISION = "785b91b568fdae3e080bad9ceb84fe01c284b1a8"


def write(path, m, x, v, provenance):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as fh:
        fh.write(f"{len(m)}\n")
        np.savetxt(fh, np.column_stack([m, x, v, np.zeros_like(x)]), fmt="%.17g")
    with open(path.with_suffix(".source.json"), "x") as fh:
        json.dump({"bodies": len(m), "seed": 42, "total_mass": float(m.sum()), **provenance}, fh, indent=2)
        fh.write("\n")


def read(path):
    a = np.loadtxt(path, skiprows=1)
    return a[:, 0], a[:, 1:4], a[:, 4:7]


def directions(rng, n):
    z, phi = rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - z * z)
    return np.column_stack([s * np.cos(phi), s * np.sin(phi), z])


def create_disk(n):  # make_galaxy.py create_disk(n, 1, 1, z_spread), same random calls in the same order
    np.random.seed(42)
    z_spread = 1.2e19 / (2.0 * KPC)
    pos, vel = np.zeros((n, 3)), np.zeros((n, 3))
    for i in range(n):
        r = np.random.exponential(scale=1.0)
        phi = 2 * np.pi * np.random.rand()
        pos[i] = r * np.cos(phi), r * np.sin(phi), np.random.normal(0, z_spread)
        v_circ = np.sqrt((r / (r + 1)) / r)
        vel[i, 0] = -v_circ * np.sin(phi) + np.random.normal(scale=0.05 * v_circ)
        vel[i, 1] = v_circ * np.cos(phi) + np.random.normal(scale=0.05 * v_circ)
        vel[i, 2] = np.random.normal(0, 0.05 * v_circ)
    return pos, vel


def galaxy_merger(n):
    disk, relaxed = Path(f"build/disk_{n // 2}.txt"), Path(f"build/relaxed_disk_{n // 2}.txt")
    pos, vel = create_disk(n // 2)
    with open(disk, "w") as fh:
        fh.write(f"{n // 2}\n")
        np.savetxt(fh, np.column_stack([np.full(n // 2, 1 / (n // 2)), pos, vel, np.zeros_like(pos)]), fmt="%.17g")
    subprocess.run(["build/distribution_bench", disk, "0.002", "1000", "2", "0", "timing", relaxed, "n2",
                    str(1e18 / (2.0 * KPC))], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, pos, vel = read(relaxed)
    pos, vel = pos - pos.mean(0), vel - vel.mean(0)
    scale_time = np.sqrt((2.0 * KPC) ** 3 / (6.67430e-11 * 1e40))
    separation = 10 * 3.24078e19 / (2.0 * KPC)
    speed = 0.1 * 10 * 3.24078e19 / 1.57788e15 * scale_time / (2.0 * KPC)
    offset = 0.5 * separation * np.array([np.cos(np.radians(35)), np.sin(np.radians(35)), 0])
    bulk = 0.5 * np.sqrt(2) / 2 * speed * np.array([1, 1, 0])
    provenance = {"distribution": "galaxy_merger", "source": "GalaxyMerger/make_galaxy.py:create_disk + setup_collision.py defaults",
                  "source_revision": GALAXY_REVISION, "generator": "gen-scenario/make_evolution_inputs.py",
                  "relaxation": {"steps": 1000, "dt": 0.002, "solver": "direct, build/distribution_bench n2",
                                 "softening": 1e18 / (2.0 * KPC)},
                  "separation": separation, "separation_angle_degrees": 35, "component_bulk_velocity": list(bulk)}
    return (np.full(n, 1 / (n // 2)), np.vstack([pos - offset, pos + offset]), np.vstack([vel + bulk, vel - bulk]),
            provenance)


def hernquist_distribution(e):  # isotropic distribution function of the Hernquist sphere (Hernquist 1990, eq. 17), G = M = a = 1
    q = np.sqrt(e)
    value = (3 * np.arcsin(q) + q * np.sqrt(1 - e) * (1 - 2 * e) * (8 * e * e - 8 * e - 3)) / (1 - e) ** 2.5
    return np.maximum(value, 0)


def hernquist(rng, n, mass, r_max=100.0):
    s = np.sqrt(rng.uniform(0, (r_max / (r_max + 1)) ** 2, n))
    r = s / (1 - s)
    psi = 1 / (r + 1)
    fraction = np.concatenate([[0], np.geomspace(1e-6, 1e-2, 100, endpoint=False), np.linspace(1e-2, 1, 400)])
    q = np.empty(n)
    for b in range(0, n, 4096):
        p = psi[b:b + 4096, None]
        density = fraction ** 2 * hernquist_distribution(p * (1 - fraction ** 2))
        cumulative = np.concatenate([np.zeros((len(p), 1)), np.cumsum(
            0.5 * (density[:, 1:] + density[:, :-1]) * np.diff(fraction), axis=1)], axis=1)
        cumulative /= cumulative[:, -1:]
        u = rng.uniform(0, 1, len(p))
        k = np.clip((cumulative < u[:, None]).sum(1), 1, len(fraction) - 1)
        rows = np.arange(len(p))
        lo, hi = cumulative[rows, k - 1], cumulative[rows, k]
        q[b:b + 4096] = fraction[k - 1] + (u - lo) / np.maximum(hi - lo, 1e-300) * (fraction[k] - fraction[k - 1])
    speed = q * np.sqrt(2 * psi * mass)
    return r[:, None] * directions(rng, n), speed[:, None] * directions(rng, n)


def plummer(rng, n, mass, b, r_max_over_b=20.0):
    u = rng.uniform(0, r_max_over_b ** 3 / (r_max_over_b ** 2 + 1) ** 1.5, n)
    r = b / np.sqrt(u ** (-2 / 3) - 1)
    q = np.empty(0)
    while len(q) < n:
        x, y = rng.uniform(0, 1, 2 * n), rng.uniform(0, 0.1, 2 * n)
        q = np.concatenate([q, x[y < x * x * (1 - x * x) ** 3.5]])
    speed = q[:n] * np.sqrt(2 * mass / b) * (1 + (r / b) ** 2) ** -0.25
    return r[:, None] * directions(rng, n), speed[:, None] * directions(rng, n)


def hernquist_sphere(n):
    x, v = hernquist(np.random.default_rng(42), n, 1.0)
    return np.full(n, 1 / n), x, v, {"distribution": "hernquist_sphere", "generator": "gen-scenario/make_evolution_inputs.py",
                                     "model": "Hernquist sphere, a = 1, truncated at 100 a",
                                     "velocity": "isotropic distribution function (Hernquist 1990)"}


def plummer_equilibrium(n):
    x, v = plummer(np.random.default_rng(42), n, 1.0, 1.0)
    return np.full(n, 1 / n), x, v, {"distribution": "plummer_equilibrium", "generator": "gen-scenario/make_evolution_inputs.py",
                                     "model": "Plummer sphere, b = 1, truncated at 20 b",
                                     "velocity": "equilibrium distribution function (Aarseth, Henon & Wielen 1974)"}


def satellite_infall(n):
    rng = np.random.default_rng(42)
    n_host = round(0.95 * n)
    host_mass, satellite_mass = n_host / n, (n - n_host) / n
    host_x, host_v = hernquist(rng, n_host, host_mass)
    sat_x, sat_v = plummer(rng, n - n_host, satellite_mass, 0.05)
    r0 = 1.0
    circular = np.sqrt(host_mass * r0) / (r0 + 1)
    sat_x += [r0, 0, 0]
    sat_v += [0, 0.5 * circular, 0]
    return np.full(n, 1 / n), np.vstack([host_x, sat_x]), np.vstack([host_v, sat_v]), {
        "distribution": "satellite_infall", "generator": "gen-scenario/make_evolution_inputs.py",
        "model": "Hernquist host (a = 1, 95 % of the particles, listed first) and Plummer satellite (b = 0.05, 5 %)",
        "satellite_start": {"radius": r0, "tangential_velocity_over_circular": 0.5},
        "velocity": "equilibrium distribution functions of host and satellite"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sizes", nargs="*", type=int, default=[1024, 4096, 16384, 65536])
    parser.add_argument("--output-dir", type=Path, default=Path("gen-scenario/inputs/generated"))
    args = parser.parse_args(argv)
    for n in args.sizes:
        for make in (galaxy_merger, hernquist_sphere, plummer_equilibrium, satellite_infall):
            path = args.output_dir / make.__name__ / f"n{n}.txt"
            if path.exists():
                print("exists, kept:", path)
                continue
            m, x, v, provenance = make(n)
            write(path, m, x, v, provenance)
            print("written:", path)


if __name__ == "__main__":
    main()
