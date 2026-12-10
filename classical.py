"""Classical motion: one particle or many as an arrays."""

import numpy as np


def verlet_step(x, p, force, dt, mass=1.0):
    """Velocity Verlet: half kick, full drift, half kick.

    force is a function, force(x) = -dV/dx. x and p may be single numbers or
    arrays holding a whole ensemble of independent particles.
    """
    p = p + 0.5 * dt * force(x)
    x = x + dt * p / mass
    p = p + 0.5 * dt * force(x)
    return x, p


def gaussian_ensemble(rng, count, x0=0.0, p0=0.0, sigma=0.5, hbar=1.0):
    """Random particles with the same position and momentum spread as the packet.

    A Gaussian packet of width sigma has momentum width hbar / (2 sigma).
    """
    positions = rng.normal(x0, sigma, count)
    momenta = rng.normal(p0, hbar / (2 * sigma), count)
    return positions, momenta

