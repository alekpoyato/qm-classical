"""Quick physics checks. Run with:  python checks.py

Each check compares the simulation with a result known from theory.
"""

import numpy as np

from potentials import make_potential
from simulation import Simulation


def check(name, value, expected, tolerance):
    verdict = "ok  " if abs(value - expected) <= tolerance else "FAIL"
    print(f"{verdict} {name}: got {value:.4f}, expected {expected:.4f} ± {tolerance:.2g}")


# 1. A free packet spreads as sigma(t) = sqrt(sigma^2 + (hbar t / (2 m sigma))^2).
sim = Simulation(*make_potential("free"), x0=0, p0=2, sigma=0.5, x_max=100, points=8192)
sim.step(4000)
obs = sim.observables()
check("free packet width at t = 4", obs["width_x"], np.sqrt(0.5**2 + 4.0**2), 1e-3)
check("free packet mean at t = 4", obs["mean_x"], 8.0, 1e-3)

# 2. In a harmonic potential the quantum mean follows the classical particle
#    exactly, and energy and total probability are conserved.
sim = Simulation(*make_potential("harmonic"), x0=3, sigma=1 / np.sqrt(2))
energy_start = sim.observables()["energy"]
sim.step(5000)
obs = sim.observables()
check("harmonic mean minus classical x", obs["mean_x"] - sim.xc, 0.0, 1e-5)
check("harmonic energy drift", obs["energy"] - energy_start, 0.0, 1e-5)
check("total probability", obs["norm"], 1.0, 1e-9)

# 3. Monitoring a free particle squeezes it to the width (hbar / (8 m k))^(1/4).
k = 2.0
sim = Simulation(*make_potential("free"), x0=0, strength=k, seed=1)
sim.step(3000)
check("monitored free-particle width", sim.observables()["width_x"],
      (1 / (8 * k)) ** 0.25, 0.01)

# 4. Averaged over many runs, monitoring heats the particle at the rate k hbar^2 / m.
gains = []
for seed in range(300):
    sim = Simulation(*make_potential("quartic"), strength=1.0, seed=seed,
                     dt=0.002, x_max=20, points=512)
    energy_start = sim.observables()["energy"]
    sim.step(500)
    gains.append(sim.observables()["energy"] - energy_start)
error = np.std(gains) / np.sqrt(len(gains))
check("average heating after t = 1 (statistical)", np.mean(gains), 1.0, 3 * error)
