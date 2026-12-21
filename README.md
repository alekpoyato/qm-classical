# Quantum and Classical Motion

Simulations comparing a quantum wave packet with classical particles in one
dimension: free motion, harmonic and anharmonic potentials, single position
measurements, and continuous position monitoring. An experiment script then
measures how classical a monitored quantum particle stays.

## Results

Does continuously measuring position help a wave packet follow the classical
trajectory more closely? In the quartic potential, stronger monitoring kept
the packet narrower. Yet every monitoring strength tested gave a larger
average RMS position error than the unmonitored run.

| Monitoring strength k | Average packet width | RMS position error | RMS orbit energy error |
| --- | ---: | ---: | ---: |
| 0 (unmonitored) | 0.842 | 0.708 | 1.283 |
| 0.1 | 0.380 | 1.101 | 0.484 |
| 10 | 0.162 | 1.475 | 3.604 |

At k = 0.1, the packet was less than half as wide as the unmonitored packet.
The energy calculated from its mean position and momentum also stayed closer
to the classical energy, even as its position error grew. You can see how the
timing matters in the lower middle panel. At k = 0.3, the packet's center
keeps oscillating, but its peaks drift out of step with the classical particle.

![Monitoring in a quartic potential. Packet width decreases with monitoring strength, while the example trajectories drift out of step with the classical trajectory.](results/experiment.png)

The simulation used ħ = 0.1 and ran from t = 0 to 40. The table shows selected
strengths. The figure shows all seven monitored strengths, with means and
standard errors over eight random seeds each, and one deterministic unmonitored
run as a baseline. [View the scores for each run](results/experiment.csv).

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
