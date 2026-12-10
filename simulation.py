"""One experiment: a quantum packet and its classical counterparts, side by side.

The Simulation owns everything that changes in time. The demos and the
experiments only create one, call step(), and read observables().
"""

import numpy as np

from classical import gaussian_ensemble, verlet_step
from quantum import (average, gaussian_packet, make_grid, mean_and_width,
                     measure_position, momentum_grid, split_step)


class Simulation:
    def __init__(self, V, F, *, x0=1.5, p0=0.0, sigma=0.5, mass=1.0, hbar=1.0,
                 strength=0.0, dt=0.001, seed=0, ensemble_size=0,
                 x_max=40.0, points=2048):
        """V and F are functions of position (see potentials.py).

        strength is the monitoring strength k; zero means no measurement.
        ensemble_size > 0 adds that many classical particles.
        """
        self.potential, self.F = V, F
        self.mass, self.hbar, self.dt = mass, hbar, dt
        self.strength = strength
        self.rng = np.random.default_rng(seed)
        self.time = 0.0

        # Quantum state, and the two phase arrays the split-step method reuses.
        self.x = make_grid(x_max, points)
        self.p = momentum_grid(self.x, hbar)
        self.V = V(self.x)
        self.half_potential = np.exp(-1j * self.V * dt / (2 * hbar))
        self.kinetic = np.exp(-1j * self.p**2 * dt / (2 * mass * hbar))
        self.psi = gaussian_packet(self.x, x0, p0, sigma, hbar)

        # One classical particle starting at the packet's mean position and momentum.
        self.xc, self.pc = x0, p0

        # Optional cloud of classical particles matching the packet's spread.
        self.ensemble = None
        if ensemble_size > 0:
            self.ensemble = gaussian_ensemble(self.rng, ensemble_size,
                                              x0, p0, sigma, hbar)

    def step(self, steps=1):
        """Advance everything by `steps` time steps of length dt."""
        for _ in range(steps):
            self.psi = split_step(self.psi, self.half_potential, self.kinetic)
            if self.strength > 0:
                # A weak measurement each step approximates continuous monitoring.
                resolution = 1 / np.sqrt(8 * self.strength * self.dt)
                self.measure(resolution)
            self.xc, self.pc = verlet_step(self.xc, self.pc, self.F, self.dt, self.mass)
            if self.ensemble is not None:
                self.ensemble = verlet_step(*self.ensemble, self.F, self.dt, self.mass)
            self.time += self.dt

    def measure(self, resolution):
        """Measure position once; the state is updated and the outcome returned."""
        outcome, self.psi = measure_position(self.x, self.psi, resolution, self.rng)
        return outcome

    def classical_energy(self):
        """Energy of the single classical particle (constant up to step error)."""
        return self.pc**2 / (2 * self.mass) + self.potential(self.xc)

    def observables(self):
        """Everything we report about the quantum state right now."""
        phi = np.fft.fft(self.psi)
        density = np.abs(self.psi) ** 2
        mean_x, width_x = mean_and_width(self.x, self.psi)
        mean_p, width_p = mean_and_width(self.p, phi)
        kinetic_energy = average(self.p**2 / (2 * self.mass), phi)
        return {
            "mean_x": mean_x, "width_x": width_x,
            "mean_p": mean_p, "width_p": width_p,
            "energy": kinetic_energy + average(self.V, self.psi),
            "norm": np.sum(density) * (self.x[1] - self.x[0]),
            # Energy of a classical particle sitting at the quantum mean.
            "orbit_energy": mean_p**2 / (2 * self.mass) + self.potential(mean_x),
            # Ehrenfest gap: zero when the mean feels the classical force.
            "force_gap": average(self.F(self.x), self.psi) - self.F(mean_x),
            # Probability near the grid edges; should stay negligible.
            "edge": np.sum(density[np.abs(self.x) > 0.8 * self.x[-1]]) / np.sum(density),
            "tail": (np.sum(np.abs(phi[np.abs(self.p) > 0.8 * self.p.max()]) ** 2)
                     / np.sum(np.abs(phi) ** 2)),
        }
