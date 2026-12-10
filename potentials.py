"""Potentials, each returned as a pair of functions: V(x) and the force F(x).
The quantum code only needs V; the classical code only needs F = -dV/dx.
"""


def oscillator(mass=1.0, omega=1.0, lam=0.0, sign=1.0):
    """V(x) = sign * (1/2) m omega^2 x^2 + lam * x^4.

    lam = 0 gives the harmonic oscillator, omega = 0 and lam = 0 a free
    particle, and sign = -1 with lam > 0 a double well.
    """
    k = sign * mass * omega**2

    def V(x):
        return 0.5 * k * x**2 + lam * x**4

    def F(x):
        return -k * x - 4 * lam * x**3

    return V, F


def make_potential(kind, mass=1.0, omega=1.0, lam=0.1):
    """Build (V, F) from a name: free, harmonic, quartic or double_well."""
    if kind == "free":
        return oscillator(mass, 0.0, 0.0)
    if kind == "harmonic":
        return oscillator(mass, omega, 0.0)
    if kind == "quartic":
        return oscillator(mass, omega, lam)
    if kind == "double_well":
        return oscillator(mass, omega, lam, sign=-1.0)
    raise ValueError(f"Unknown potential: {kind}")
