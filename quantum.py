"""Quantum tools for one particle on a 1D grid.

A state is a complex NumPy array psi holding the wavefunction at the grid
points x. The FFT treats the grid as periodic, so we keep the packet far
away from the edges and use enough points to resolve its fastest wiggles.
"""

import numpy as np


def make_grid(x_max=40.0, points=2048):
    """Return evenly spaced positions from -x_max up to (not including) x_max."""
    return np.linspace(-x_max, x_max, points, endpoint=False)


def momentum_grid(x, hbar=1.0):
    """Return the momentum of each FFT component, in NumPy's FFT order."""
    dx = x[1] - x[0]
    return 2 * np.pi * hbar * np.fft.fftfreq(x.size, d=dx)


def normalize(psi, dx):
    """Scale psi so that the total probability sum(|psi|^2) * dx equals one."""
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dx)


def gaussian_packet(x, x0=0.0, p0=0.0, sigma=0.5, hbar=1.0):
    """Gaussian packet with mean position x0, mean momentum p0, width sigma."""
    envelope = np.exp(-(x - x0) ** 2 / (4 * sigma**2))
    phase = np.exp(1j * p0 * (x - x0) / hbar)
    return normalize(envelope * phase, x[1] - x[0])


def split_step(psi, half_potential, kinetic):
    """Advance psi by one time step: half potential, full kinetic, half potential.

    half_potential = exp(-i V dt / (2 hbar))       multiplies psi(x)
    kinetic        = exp(-i p^2 dt / (2 m hbar))   multiplies its FFT
    Both are arrays computed once, before the time loop starts.
    """
    psi = half_potential * psi
    psi = np.fft.ifft(kinetic * np.fft.fft(psi))
    return half_potential * psi


def average(values, amplitudes):
    """Average of `values` weighted by the probabilities |amplitudes|^2.

    Use psi for functions of position and fft(psi) for functions of momentum.
    """
    weights = np.abs(amplitudes) ** 2
    return np.sum(values * weights) / np.sum(weights)


def mean_and_width(values, amplitudes):
    """Mean and standard deviation of position (or momentum)."""
    mean = average(values, amplitudes)
    width = np.sqrt(average((values - mean) ** 2, amplitudes))
    return mean, width


def momentum_density(x, psi, hbar=1.0):
    """Return momenta in increasing order and the probability density over them."""
    p = np.fft.fftshift(momentum_grid(x, hbar))
    density = np.abs(np.fft.fftshift(np.fft.fft(psi))) ** 2
    return p, density / (np.sum(density) * (p[1] - p[0]))


def measure_position(x, psi, resolution, rng):
    """Measure position with a detector of Gaussian resolution r.

    Returns (outcome, new_psi). The outcome is a true position drawn from
    |psi|^2 plus detector noise of standard deviation r. The state is then
    multiplied by a Gaussian of width r centered on the outcome: a sharp
    detector (small r) localizes the packet strongly, a blurry one barely
    changes it.
    """
    probabilities = np.abs(psi) ** 2
    probabilities = probabilities / probabilities.sum()
    outcome = rng.choice(x, p=probabilities) + rng.normal(0, resolution)
    psi = psi * np.exp(-((x - outcome) ** 2) / (4 * resolution**2))
    return outcome, normalize(psi, x[1] - x[0])

