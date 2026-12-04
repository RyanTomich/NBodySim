#!/usr/bin/env python3
"""Generate the evolution benchmark's initial states: galaxy merger, bulge merger, spiral galaxy merger, Hernquist sphere
and Plummer sphere in equilibrium, each as <family>/n<N>.txt with a <family>/n<N>.source.json provenance file.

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
  bulge_merger:        the galaxy merger with a bulge in each galaxy, in the proportions of Hernquist (1993, ApJS 86,
                       389): the disk above (mass 1) plus a Hernquist bulge of mass 1/3 and scale 0.1, sampled from
                       its own distribution function; disk velocities from the enclosed mass of disk and bulge; the
                       galaxy is relaxed and collided as above. Equal masses: 3/4 of each galaxy's particles in the disk.
  spiral_galaxy_merger: the recipe of the catalog's spiral_merger/n4096 (imported from another project; its generator
                       is not available), measured from that file, for every size: per galaxy (mass 1) an exponential
                       disk (mass .18, scale .6, cut at 3, Gaussian thickness .034, two logarithmic arms with
                       d(phase)/d ln R = 2.3 and a Gaussian angular spread .55), a Plummer bulge (mass .22, scale .18,
                       cut at 1.45) and a Plummer halo (mass .6, scale 1.4, cut at 6.5); 5/8, 1/8 and 2/8 of the
                       particles (unequal masses, as the original). Velocities: approximate Jeans (isotropic Gaussian
                       bulge and halo from the spherical Jeans equation in the total enclosed mass; disk rotating at the
                       circular velocity with Toomre Q = 1.65 radial dispersion, epicyclic tangential dispersion and
                       sigma_z^2 = 1.5 pi Sigma z_rms, fitted to the file), speeds below .95 of the escape speed;
                       bulge and halo velocities then scaled so that each galaxy has 2K/|W| = 1 (the file: .999). Galaxies at x = -4 / +4 with
                       velocities +-(.198, .074, 0); the second disk tilted 20 degrees about x.
  hernquist_sphere:    M = 1, a = 1, truncated at 100 a, velocities from the isotropic distribution function.
  plummer_equilibrium: M = 1, b = 1, truncated at 20 b, Aarseth, Henon & Wielen (1974) sampling.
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


def create_disk(n, bulge_mass=0.0, bulge_scale=1.0):  # make_galaxy.py create_disk(n, 1, 1, z_spread), same random calls
    np.random.seed(42)
    z_spread = 1.2e19 / (2.0 * KPC)
    pos, vel = np.zeros((n, 3)), np.zeros((n, 3))
    for i in range(n):
        r = np.random.exponential(scale=1.0)
        phi = 2 * np.pi * np.random.rand()
        pos[i] = r * np.cos(phi), r * np.sin(phi), np.random.normal(0, z_spread)
        v_circ = np.sqrt((r / (r + 1) + bulge_mass * r * r / (r + bulge_scale) ** 2) / r)
        vel[i, 0] = -v_circ * np.sin(phi) + np.random.normal(scale=0.05 * v_circ)
        vel[i, 1] = v_circ * np.cos(phi) + np.random.normal(scale=0.05 * v_circ)
        vel[i, 2] = np.random.normal(0, 0.05 * v_circ)
    return pos, vel


def relax(name, m, pos, vel):
    initial, relaxed = Path(f"build/{name}.txt"), Path(f"build/relaxed_{name}.txt")
    with open(initial, "w") as fh:
        fh.write(f"{len(m)}\n")
        np.savetxt(fh, np.column_stack([m, pos, vel, np.zeros_like(pos)]), fmt="%.17g")
    subprocess.run(["build/distribution_bench", initial, "0.002", "1000", "2", "0", "timing", relaxed, "n2",
                    str(1e18 / (2.0 * KPC))], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, pos, vel = read(relaxed)
    return pos - pos.mean(0), vel - vel.mean(0)


def collide(m, pos, vel, provenance):
    scale_time = np.sqrt((2.0 * KPC) ** 3 / (6.67430e-11 * 1e40))
    separation = 10 * 3.24078e19 / (2.0 * KPC)
    speed = 0.1 * 10 * 3.24078e19 / 1.57788e15 * scale_time / (2.0 * KPC)
    offset = 0.5 * separation * np.array([np.cos(np.radians(35)), np.sin(np.radians(35)), 0])
    bulk = 0.5 * np.sqrt(2) / 2 * speed * np.array([1, 1, 0])
    provenance = {**provenance, "source_revision": GALAXY_REVISION, "generator": "gen-scenario/make_evolution_inputs.py",
                  "relaxation": {"steps": 1000, "dt": 0.002, "solver": "direct, build/distribution_bench n2",
                                 "softening": 1e18 / (2.0 * KPC)},
                  "separation": separation, "separation_angle_degrees": 35, "component_bulk_velocity": list(bulk)}
    return np.concatenate([m, m]), np.vstack([pos - offset, pos + offset]), np.vstack([vel + bulk, vel - bulk]), provenance


def galaxy_merger(n):
    pos, vel = create_disk(n // 2)
    m = np.full(n // 2, 1 / (n // 2))
    return collide(m, *relax(f"disk_{n // 2}", m, pos, vel), {
        "distribution": "galaxy_merger", "source": "GalaxyMerger/make_galaxy.py:create_disk + setup_collision.py defaults"})


def bulge_merger(n, bulge_mass=1 / 3, bulge_scale=0.1):
    n_galaxy = n // 2
    n_disk = round(n_galaxy / (1 + bulge_mass))
    disk_x, disk_v = create_disk(n_disk, bulge_mass, bulge_scale)
    bulge_x, bulge_v = hernquist(np.random.default_rng(42), n_galaxy - n_disk, bulge_mass)
    m = np.full(n_galaxy, (1 + bulge_mass) / n_galaxy)
    pos = np.vstack([disk_x, bulge_scale * bulge_x])
    vel = np.vstack([disk_v, bulge_v / np.sqrt(bulge_scale)])
    return collide(m, *relax(f"bulge_galaxy_{n_galaxy}", m, pos, vel), {
        "distribution": "bulge_merger",
        "source": "GalaxyMerger/make_galaxy.py:create_disk (velocities from disk + bulge) + Hernquist bulge + setup_collision.py defaults",
        "bulge": {"mass": bulge_mass, "scale": bulge_scale, "model": "Hernquist (1993) proportions",
                  "particles_per_galaxy": n_galaxy - n_disk}})


def spiral_galaxy(rng, n):  # one galaxy of the spiral merger recipe, centred, disk in the xy plane
    counts = {"disk": 5 * n // 8, "bulge": n // 8}
    counts["halo"] = n - counts["disk"] - counts["bulge"]
    grid = np.geomspace(1e-4, 20, 4000)
    def plummer_mass(r, mass, b, cut):
        return mass * (np.minimum(r, cut) / b) ** 3 / (1 + (np.minimum(r, cut) / b) ** 2) ** 1.5 / \
            ((cut / b) ** 3 / (1 + (cut / b) ** 2) ** 1.5)
    disk_norm = 1 - (1 + 3 / .6) * np.exp(-3 / .6)
    enclosed = (plummer_mass(grid, .22, .18, 1.45) + plummer_mass(grid, .6, 1.4, 6.5)
                + .18 * (1 - (1 + np.minimum(grid, 3) / .6) * np.exp(-np.minimum(grid, 3) / .6)) / disk_norm)
    potential = -np.concatenate([np.cumsum((enclosed / grid ** 2 * np.gradient(grid))[::-1])[::-1][1:], [0]]) - 1 / grid[-1]
    def escape_capped(r, sigma):  # isotropic Gaussian velocities, redrawn above .95 of the escape speed
        v = rng.normal(0, 1, (len(r), 3)) * sigma[:, None]
        cap = .95 * np.sqrt(-2 * np.interp(r, grid, potential))
        while (bad := np.linalg.norm(v, axis=1) > cap).any():
            v[bad] = rng.normal(0, 1, (bad.sum(), 3)) * sigma[bad, None]
        return v
    parts = []
    for mass, b, cut, k in ((.22, .18, 1.45, "bulge"), (.6, 1.4, 6.5, "halo")):
        u = rng.uniform(0, (cut / b) ** 3 / (1 + (cut / b) ** 2) ** 1.5, counts[k])
        r = b / np.sqrt(u ** (-2 / 3) - 1)
        density = (1 + grid ** 2 / b ** 2) ** -2.5 * (grid <= cut)
        pressure = np.cumsum((density * enclosed / grid ** 2 * np.gradient(grid))[::-1])[::-1]
        sigma = np.sqrt(np.interp(r, grid, pressure / np.maximum(density, 1e-300)))
        parts.append((np.full(counts[k], mass / counts[k]), r[:, None] * directions(rng, counts[k]), escape_capped(r, sigma)))
    radius = np.linspace(0, 3, 4001)
    cdf = 1 - (1 + radius / .6) * np.exp(-radius / .6)
    R = np.interp(rng.uniform(0, cdf[-1], counts["disk"]), cdf, radius)
    phi = 2.3 * np.log(R) + np.pi * rng.integers(0, 2, counts["disk"]) + rng.normal(0, .55, counts["disk"])
    x = np.column_stack([R * np.cos(phi), R * np.sin(phi), rng.normal(0, .034, counts["disk"])])
    omega2 = np.interp(R, grid, enclosed / grid ** 3)
    kappa = np.sqrt(np.maximum(np.interp(R, grid, np.gradient(grid ** 4 * enclosed / grid ** 3, grid) / grid ** 3), 1e-12))
    surface = .18 / (2 * np.pi * .6 ** 2 * disk_norm) * np.exp(-R / .6)
    sigma_R = 1.65 * 3.36 * surface / kappa
    sigma_phi, sigma_z = sigma_R * kappa / (2 * np.sqrt(omega2)), np.sqrt(1.5 * np.pi * surface * .034)
    v_phi = np.sqrt(omega2) * R + rng.normal(0, 1, counts["disk"]) * sigma_phi
    v_R, v_z = rng.normal(0, 1, counts["disk"]) * sigma_R, rng.normal(0, 1, counts["disk"]) * sigma_z
    v = np.column_stack([v_R * np.cos(phi) - v_phi * np.sin(phi), v_R * np.sin(phi) + v_phi * np.cos(phi), v_z])
    parts.insert(0, (np.full(counts["disk"], .18 / counts["disk"]), x, v))
    m, x, v = (np.concatenate(c) for c in zip(*parts))
    x, v = x - np.average(x, 0, m), v - np.average(v, 0, m)
    potential_energy = 0.0  # direct sums, softening .002 (the benchmark's), in row blocks
    for i in range(0, len(m), 1024):
        d2 = ((x[i:i + 1024, None, :] - x[None, :, :]) ** 2).sum(-1) + .002 ** 2
        potential_energy -= 0.5 * np.sum(m[i:i + 1024, None] * m[None, :] / np.sqrt(d2))
    potential_energy += 0.5 * np.sum(m * m) / .002  # self terms
    kinetic = 0.5 * m[:, None] * v ** 2
    disk = slice(0, counts["disk"])
    scale = np.sqrt((-potential_energy / 2 - kinetic[disk].sum()) / kinetic[counts["disk"]:].sum())
    v[counts["disk"]:] *= scale  # bulge and halo velocities set so that 2K/|W| = 1, as in the original file
    return m, x, v - np.average(v, 0, m)


def spiral_galaxy_merger(n):
    rng = np.random.default_rng(42)
    m1, x1, v1 = spiral_galaxy(rng, n // 2)
    m2, x2, v2 = spiral_galaxy(rng, n - n // 2)
    tilt = np.radians(20)
    rotation = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    offset, bulk = np.array([4.0, 0, 0]), np.array([.198, .074, 0])
    return (np.concatenate([m1, m2]), np.vstack([x1 - offset, x2 @ rotation.T + offset]),
            np.vstack([v1 + bulk, v2 @ rotation.T - bulk]),
            {"distribution": "spiral_galaxy_merger", "generator": "gen-scenario/make_evolution_inputs.py",
             "model": "recipe of the catalog's spiral_merger/n4096 (Plummer bulge and halo, exponential disk with two "
                      "logarithmic arms), measured from that file; approximate Jeans velocities, bulge and halo scaled "
                      "to virial equilibrium per galaxy; not a certified equilibrium",
             "components": {"disk": {"mass": .18, "scale": .6, "cut": 3, "z_rms": .034, "arm_phase_per_lnR": 2.3,
                                     "arm_spread": .55, "toomre_q": 1.65, "particle_fraction": 5 / 8},
                            "bulge": {"mass": .22, "plummer_scale": .18, "cut": 1.45, "particle_fraction": 1 / 8},
                            "halo": {"mass": .6, "plummer_scale": 1.4, "cut": 6.5, "particle_fraction": 2 / 8}},
             "orbit": {"centres": [[-4, 0, 0], [4, 0, 0]], "velocities": [[.198, .074, 0], [-.198, -.074, 0]],
                       "second_disk_tilt_about_x_degrees": 20}})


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sizes", nargs="*", type=int, default=[1024, 4096, 16384, 65536])
    parser.add_argument("--output-dir", type=Path, default=Path("gen-scenario/inputs/generated"))
    args = parser.parse_args(argv)
    for n in args.sizes:
        for make in (galaxy_merger, bulge_merger, spiral_galaxy_merger, hernquist_sphere, plummer_equilibrium):
            path = args.output_dir / make.__name__ / f"n{n}.txt"
            if path.exists():
                print("exists, kept:", path)
                continue
            m, x, v, provenance = make(n)
            write(path, m, x, v, provenance)
            print("written:", path)


if __name__ == "__main__":
    main()
