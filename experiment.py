"""Experiments: does watching a quantum particle keep it classical?

For each monitoring strength k and each random seed, run one monitored
quantum trajectory next to the classical particle that starts at the same
mean position and momentum, then score how classical the quantum run stayed.

Examples:
    python experiment.py
    python experiment.py --hbar 1 --sigma 0.5 --x-max 20 --strengths 0 0.01 0.1 1
    python experiment.py --potential double_well --lam 0.05 --x0 2 --seeds 20
"""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np

from potentials import make_potential
from simulation import Simulation

# What is recorded at each saved time, in column order.
COLUMNS = ["time", "mean_x", "mean_p", "width_x", "width_p", "classical_x",
           "classical_p", "force_gap", "energy", "orbit_energy", "classical_energy"]

# The scores computed for each run, with the labels used on the plots.
METRICS = {
    "spread": "Spread: time-averaged σx",
    "x_error": "Tracking error: RMS of ⟨x⟩ − classical x",
    "orbit_error": "Orbit error: RMS of E(⟨x⟩, ⟨p⟩) − classical E",
    "force_gap": "Ehrenfest gap: RMS of ⟨F⟩ − F(⟨x⟩)",
}


def run_once(potential, strength, seed, *, t_end=40.0, record_every=10,
             mass=1.0, omega=1.0, lam=0.1, **state):
    """Run one trajectory and return its history, one row per recorded time.

    The columns are listed in COLUMNS. Extra keyword arguments (x0, p0, sigma,
    hbar, dt, x_max, points) go straight to Simulation. Returns None if the
    packet outgrew the grid, because such a run cannot be trusted.
    """
    V, F = make_potential(potential, mass, omega, lam)
    sim = Simulation(V, F, mass=mass, strength=strength, seed=seed, **state)
    rows = []
    while sim.time < t_end - sim.dt / 2:
        sim.step(record_every)
        obs = sim.observables()
        if obs["edge"] > 1e-5 or obs["tail"] > 1e-5:
            print(f"  skipped k = {strength:g}, seed {seed}: grid limit reached at "
                  f"t = {sim.time:.1f}. Use a larger --x-max or more --points.")
            return None
        rows.append([sim.time, obs["mean_x"], obs["mean_p"], obs["width_x"],
                     obs["width_p"], sim.xc, sim.pc, obs["force_gap"], obs["energy"],
                     obs["orbit_energy"], sim.classical_energy()])
    return np.array(rows)


def summarize(history):
    """Reduce one history to a few numbers that say how classical the run was."""
    h = dict(zip(COLUMNS, history.T))

    def rms(values):
        return np.sqrt(np.mean(values**2))

    return {
        "spread": np.mean(h["width_x"]),
        "x_error": rms(h["mean_x"] - h["classical_x"]),
        "p_error": rms(h["mean_p"] - h["classical_p"]),
        "orbit_error": rms(h["orbit_energy"] - h["classical_energy"]),
        "force_gap": rms(h["force_gap"]),
        "energy_gain": h["energy"][-1] - h["energy"][0],
    }


def sweep(potential, strengths, seeds, **settings):
    """Run every strength with every seed.

    Returns (results, examples). results is a list of dicts, one per run.
    examples maps each strength to the full history of its first good run.
    """
    results, examples = [], {}
    for strength in strengths:
        # Without measurement there is no randomness, so one run is enough.
        for seed in (seeds if strength > 0 else seeds[:1]):
            history = run_once(potential, strength, seed, **settings)
            if history is not None:
                results.append({"strength": strength, "seed": seed, **summarize(history)})
                examples.setdefault(strength, history)
        print(f"k = {strength:g} done")
    return results, examples


def mean_and_error(results, strength, metric):
    """Mean over seeds and the standard error of that mean."""
    values = np.array([r[metric] for r in results if r["strength"] == strength])
    error = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return values.mean(), error


def print_table(results):
    print(f"\n{'k':>8} {'runs':>5} " + " ".join(f"{m:>16}" for m in METRICS))
    for strength in sorted({r["strength"] for r in results}):
        runs = sum(r["strength"] == strength for r in results)
        cells = ["{:.3f} ± {:.3f}".format(*mean_and_error(results, strength, m))
                 for m in METRICS]
        print(f"{strength:>8g} {runs:>5} " + " ".join(f"{c:>16}" for c in cells))


def save_csv(results, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def plot(results, examples, title):
    """Four panels of score against strength, two panels of example runs."""
    strengths = sorted({r["strength"] for r in results})
    monitored = [k for k in strengths if k > 0]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(title)

    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        stats = [mean_and_error(results, k, metric) for k in monitored]
        ax.errorbar(monitored, [s[0] for s in stats], yerr=[s[1] for s in stats],
                    marker="o", capsize=3, label="Monitored (mean ± SE over seeds)")
        if 0 in strengths:
            ax.axhline(mean_and_error(results, 0, metric)[0], color="gray",
                       ls="--", label="Unmonitored (k = 0)")
        ax.set(xscale="log", yscale="log", xlabel="Monitoring strength k", title=label)
        ax.grid(alpha=.3, which="both")
    axes[0, 0].legend(fontsize=8)

    # Example runs: at most four strengths, so the curves stay readable.
    shown = strengths[::max(1, len(strengths) // 4)]
    for ax, column, label in [(axes[1, 1], "mean_x", "⟨x⟩"), (axes[1, 2], "width_x", "σx")]:
        for strength in shown:
            history = examples[strength]
            ax.plot(history[:, 0], history[:, COLUMNS.index(column)], lw=1,
                    label=f"k = {strength:g}")
        ax.set(xlabel="Time", title=f"Example runs: {label} over time")
        ax.grid(alpha=.3)
    first = examples[shown[0]]
    axes[1, 1].plot(first[:, 0], first[:, COLUMNS.index("classical_x")], "k--",
                    lw=1.5, label="Classical x")
    axes[1, 1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--potential", default="quartic",
                        choices=["free", "harmonic", "quartic", "double_well"])
    parser.add_argument("--strengths", type=float, nargs="+",
                        default=[0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    parser.add_argument("--seeds", type=int, default=8, help="runs per strength")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--t-end", type=float, default=40.0)
    parser.add_argument("--out", default="experiment", help="name for the CSV and PNG")
    parser.add_argument("--no-show", action="store_true", help="save files only")
    for name, default in [("x0", 1.5), ("p0", 0.0), ("sigma", 0.22), ("mass", 1.0),
                          ("omega", 1.0), ("lam", 0.1), ("hbar", 0.1), ("dt", 0.002),
                          ("x-max", 10.0)]:
        parser.add_argument(f"--{name}", type=float, default=default)
    parser.add_argument("--points", type=int, default=1024)
    args = parser.parse_args()

    settings = dict(t_end=args.t_end, x0=args.x0, p0=args.p0, sigma=args.sigma,
                    mass=args.mass, omega=args.omega, lam=args.lam, hbar=args.hbar,
                    dt=args.dt, x_max=args.x_max, points=args.points)
    seeds = list(range(args.first_seed, args.first_seed + args.seeds))
    results, examples = sweep(args.potential, args.strengths, seeds, **settings)
    print_table(results)
    save_csv(results, args.out + ".csv")
    figure = plot(results, examples, f"{args.potential} potential, ħ = {args.hbar:g}, "
                  f"{args.seeds} seeds per strength, t = 0 to {args.t_end:g}")
    figure.savefig(args.out + ".png", dpi=150)
    print(f"\nSaved {args.out}.csv and {args.out}.png")
    if not args.no_show:
        plt.show()
