# Quantum and Classical Motion

Simulations comparing a quantum wave packet with classical particles in one
dimension: free motion, harmonic and anharmonic potentials, single position
measurements, and continuous position monitoring. An experiment script then
measures how classical a monitored quantum particle stays.

## Requirements

```bash
python -m pip install numpy matplotlib
```

## Demos

One script plays all six demos:

```bash
python demo.py free          # free wave-packet spreading
python demo.py harmonic      # harmonic oscillator and a classical particle
python demo.py quartic       # anharmonic oscillator
python demo.py ensemble      # quantum packet vs. a classical ensemble
python demo.py measurement   # single position measurements
python demo.py monitoring    # continuous position monitoring
```

Use the sliders and buttons to change the preparation and watch the position
and momentum distributions. The demos use ħ = 1.

## Experiments

```bash
python experiment.py
```

runs monitored trajectories for several monitoring strengths `k` and random
seeds, compares each with the classical trajectory, prints a table, and saves
`experiment.csv` and `experiment.png`. The default run takes about a minute
and a half. Useful options:

```bash
python experiment.py --strengths 0 0.1 1 10 --seeds 20      # which k, how many runs each
python experiment.py --hbar 1 --sigma 0.5 --x-max 20         # the demos' quantum regime
python experiment.py --potential double_well --lam 0.05 --x0 2
python experiment.py --help                                  # everything else
```

Scores reported for each strength (mean ± standard error over seeds):

| Score | Meaning |
| --- | --- |
| `spread` | time-averaged position width σx of the packet |
| `x_error` | RMS distance between ⟨x⟩ and the classical trajectory |
| `orbit_error` | RMS difference between the energy of a particle at (⟨x⟩, ⟨p⟩) and the classical energy |
| `force_gap` | RMS of ⟨F⟩ − F(⟨x⟩): how far the mean is from obeying Newton's law |

## Files

| File | Contents |
| --- | --- |
| `quantum.py` | grid, Gaussian packet, split-step evolution, averages, position measurement |
| `classical.py` | velocity Verlet step, classical ensemble |
| `potentials.py` | potentials as pairs of functions V(x), F(x) |
| `simulation.py` | `Simulation`: quantum state and classical particles advanced together |
| `demo.py` | the interactive demos |
| `experiment.py` | the experiment runner |
| `checks.py` | comparisons with known results (`python checks.py`) |

README.md written with ChatGPT Astra 6.3
