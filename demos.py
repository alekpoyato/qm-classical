"""All six demos in one window.

    python demo.py free          Free wave packet spreading
    python demo.py harmonic      Harmonic oscillator next to a classical particle
    python demo.py quartic       Anharmonic oscillator: quantum mean leaves the classical path
    python demo.py ensemble      ...compared with a cloud of classical particles
    python demo.py measurement   Single position measurements at the click of a button
    python demo.py monitoring    Continuous position monitoring

The demos differ only in the potential and in which extras are drawn, so each
one is a row in the DEMOS table below.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

from potentials import make_potential
from quantum import momentum_density
from simulation import Simulation

HBAR = 1.0
STEPS_PER_FRAME = 15  # at playback speed 1; each step is dt = 0.001

# extras: particle = classical particle, mean = quantum mean, ensemble = classical
# cloud, measure = measurement button, monitor = continuous monitoring,
# scrub = time slider, follow = the view moves with the packet.
DEMOS = {
    "free": dict(title="Free quantum wave packet", potential="free", t_end=4.0,
                 extras="scrub follow", grid=(100.0, 8192), start=dict(x0=0.0, p0=2.0)),
    "harmonic": dict(title="Quantum packet in a harmonic potential", potential="harmonic",
                     t_end=4 * np.pi, extras="particle",
                     start=dict(x0=3.0, sigma=1 / np.sqrt(2))),
    "quartic": dict(title="Quantum vs. classical motion: harmonic + quartic potential",
                    potential="quartic", t_end=8.0, extras="particle mean"),
    "ensemble": dict(title="Quantum packet vs. classical ensemble", potential="quartic",
                     t_end=8.0, extras="particle mean ensemble"),
    "measurement": dict(title="Position measurement: localization and disturbance",
                        potential="quartic", t_end=8.0,
                        extras="particle mean ensemble measure"),
    "monitoring": dict(title="Continuous position monitoring", potential="quartic",
                       t_end=8.0, extras="particle mean ensemble monitor"),
}

# name: (label, lowest, highest, starting value)
SLIDERS = {
    "x0": ("Initial position", -4, 4, 1.5),
    "p0": ("Initial momentum", -4, 4, 0.0),
    "sigma": ("Initial width", 0.25, 2, 0.5),
    "mass": ("Mass", 0.5, 3, 1.0),
    "omega": ("Angular frequency ω", 0.5, 2, 1.0),
    "lam": ("Quartic strength λ", 0, 0.3, 0.1),
    "resolution": ("Detector resolution r", 0.2, 2, 0.5),
    "strength": ("Monitoring strength k", 0, 2, 0.5),
    "time": ("Time", 0, 4, 0.0),
}


def run(name, show=True, count=4096, seed=42):
    demo = DEMOS[name]
    kind, t_end, extras = demo["potential"], demo["t_end"], demo["extras"].split()
    x_max, points = demo.get("grid", (40.0, 2048))
    state = {"sim": None, "reference": None, "paused": False, "monitoring": True,
             "heating": 0.0, "note": ""}

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    fig.subplots_adjust(left=.08, right=.95, top=.76, bottom=.50, wspace=.25)
    fig.suptitle(demo["title"], fontsize=16)
    status = fig.text(.08, .93, "", fontsize=10, va="top")
    axes[0].set(title="Position", xlabel="Position x", ylabel="Probability density |ψ|²")
    axes[1].set(title="Momentum", xlabel="Momentum p", ylabel="Probability density |φ|²")

    def curves(**style):  # one curve on each plot
        return [ax.plot([], [], **style)[0] for ax in axes]

    def markers(**style):  # one vertical line on each plot
        return [ax.axvline(0, **style) for ax in axes]

    def move(lines, x_value, p_value):
        for line, value in zip(lines, (x_value, p_value)):
            line.set_xdata([value, value])

    art = {"quantum": curves(lw=2, color="#2768c7", label="Quantum density")}
    if "particle" in extras:
        art["particle"] = markers(color="#e77722", ls="--", label="Classical particle")
    if "mean" in extras:
        art["mean"] = markers(color="#169c89", ls=":", label="Quantum mean")
    if "ensemble" in extras:
        art["ensemble"] = curves(color="#c64a91", drawstyle="steps-mid", alpha=.8,
                                 label=f"Classical ensemble ({count:,})")
    if "monitor" in extras:
        art["reference"] = curves(color="black", ls="--", alpha=.6,
                                  label="Unmonitored quantum")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(loc="upper right", fontsize=8)

    # -------------------------------------------------------------- controls
    names = ["x0", "p0", "sigma", "mass"]
    names += ["omega"] if kind != "free" else []
    names += ["lam"] if kind == "quartic" else []
    names += [n for n, extra in [("resolution", "measure"), ("strength", "monitor"),
                                 ("time", "scrub")] if extra in extras]
    sliders = {}
    for row, key in enumerate(names):
        label, low, high, value = SLIDERS[key]
        value = demo.get("start", {}).get(key, value)
        slider_axis = fig.add_axes([.24, .40 - .04 * row, .64, .022])
        sliders[key] = Slider(slider_axis, label, low, high, valinit=value)
    speed = Slider(fig.add_axes([.24, .04, .22, .022]), "Playback speed", .25, 2, valinit=1)
    pause = Button(fig.add_axes([.52, .025, .10, .045]), "Pause")
    reset = Button(fig.add_axes([.64, .025, .10, .045]), "Reset")

    # ---------------------------------------------------------- the physics
    def prepare(_=None):
        """Build a fresh simulation from the sliders and restart at t = 0."""
        v = {key: slider.val for key, slider in sliders.items()}
        omega = v.get("omega", 1.0)
        V, F = make_potential(kind, v["mass"], omega, v.get("lam", 0.0))
        common = dict(x0=v["x0"], p0=v["p0"], sigma=v["sigma"], mass=v["mass"],
                      hbar=HBAR, seed=seed, x_max=x_max, points=points)
        state["sim"] = Simulation(V, F, ensemble_size=count if "ensemble" in extras else 0,
                                  **common)
        if "monitor" in extras:
            state["reference"] = Simulation(V, F, **common)
        state["heating"], state["note"] = 0.0, ""

        # Fixed view, wide enough for the whole classical orbit.
        reach = np.hypot(v["x0"], v["p0"] / (v["mass"] * omega))
        axes[0].set_xlim(-max(6, reach + 4), max(6, reach + 4))
        axes[1].set_xlim(-max(8, v["mass"] * omega * reach + 5),
                         max(8, v["mass"] * omega * reach + 5))
        for ax in axes:
            ax.set_ylim(0, 1e-9)  # draw() raises this to fit the curves
        draw()

    def advance(_=None):
        """One animation frame: step the physics, then redraw."""
        sim = state["sim"]
        if not state["paused"]:
            steps = max(1, round(STEPS_PER_FRAME * speed.val))
            if "monitor" in extras:
                sim.strength = sliders["strength"].val if state["monitoring"] else 0.0
                state["heating"] += sim.strength * HBAR**2 / sim.mass * steps * sim.dt
                state["reference"].step(steps)
            sim.step(steps)
            if sim.time >= t_end - 1e-9:
                set_paused(True)
        draw()

    def draw():
        sim = state["sim"]
        obs = sim.observables()
        p, density_p = momentum_density(sim.x, sim.psi, HBAR)
        art["quantum"][0].set_data(sim.x, np.abs(sim.psi) ** 2)
        art["quantum"][1].set_data(p, density_p)
        lines = [f"t = {sim.time:.2f}     ⟨x⟩ = {obs['mean_x']:.3f}     "
                 f"⟨p⟩ = {obs['mean_p']:.3f}     σx = {obs['width_x']:.3f}     "
                 f"σp = {obs['width_p']:.3f}     σxσp = {obs['width_x'] * obs['width_p']:.3f}"
                 f"     Probability = {obs['norm']:.6f}"]

        if "particle" in extras:
            move(art["particle"], sim.xc, sim.pc)
            lines.append(f"Total energy = {obs['energy']:.4f}     "
                         f"|⟨x⟩ − classical x| = {abs(obs['mean_x'] - sim.xc):.2e}     "
                         f"⟨F⟩ − F(⟨x⟩) = {obs['force_gap']:.3f}")
        if "mean" in extras:
            move(art["mean"], obs["mean_x"], obs["mean_p"])
        if "ensemble" in extras:
            text = "Ensemble:"
            for ax, line, values, symbol in zip(axes, art["ensemble"], sim.ensemble, "xp"):
                counts, edges = np.histogram(values, bins=100, range=ax.get_xlim())
                # Divide by ALL particles so the histogram is a true density.
                line.set_data((edges[:-1] + edges[1:]) / 2,
                              counts / (values.size * (edges[1] - edges[0])))
                text += (f"   ⟨{symbol}⟩ = {values.mean():.3f} ± "
                         f"{values.std() / np.sqrt(values.size):.3f} SE,"
                         f" σ{symbol} = {values.std():.3f}")
            lines.append(text)
        if "monitor" in extras:
            ref = state["reference"]
            ref_obs = ref.observables()
            art["reference"][0].set_data(ref.x, np.abs(ref.psi) ** 2)
            art["reference"][1].set_data(*momentum_density(ref.x, ref.psi, HBAR))
            lines.append(f"Monitoring {'ON' if state['monitoring'] else 'OFF'}     "
                         f"σx monitored / unmonitored = {obs['width_x']:.3f} / "
                         f"{ref_obs['width_x']:.3f}     E monitored − unmonitored = "
                         f"{obs['energy'] - ref_obs['energy']:+.3f}     "
                         f"Expected average heating = {state['heating']:.3f}")
        if obs["edge"] > 1e-5 or obs["tail"] > 1e-5:
            state["note"] = "Grid limit reached: press Reset before interpreting further."
            set_paused(True)
        status.set_text("\n".join(lines + [state["note"]]))

        if "follow" in extras:  # keep a moving, spreading packet in view
            half_x, half_p = max(12, 4 * obs["width_x"]), max(1, 4 * obs["width_p"])
            axes[0].set_xlim(obs["mean_x"] - half_x, obs["mean_x"] + half_x)
            axes[1].set_xlim(obs["mean_p"] - half_p, obs["mean_p"] + half_p)
        for ax in axes:  # grow the vertical range if a curve got taller
            top = max(line.get_ydata().max() for line in ax.lines
                      if len(line.get_xdata()) > 2)
            ax.set_ylim(0, max(ax.get_ylim()[1], 1.15 * top))
        if "scrub" in extras:  # show the time without triggering scrub()
            sliders["time"].eventson = False
            sliders["time"].set_val(min(sim.time, t_end))
            sliders["time"].eventson = True
        fig.canvas.draw_idle()

    # ------------------------------------------------------------- buttons
    def set_paused(paused):
        state["paused"] = paused
        pause.label.set_text("Play" if paused else "Pause")

    def toggle_pause(_):
        if state["sim"].time >= t_end - 1e-9 or state["note"].startswith("Grid"):
            prepare()
        set_paused(not state["paused"])

    def restart(_):
        set_paused(False)
        prepare()

    def measure(_):
        sim = state["sim"]
        before = sim.observables()
        outcome = sim.measure(sliders["resolution"].val)
        after = sim.observables()
        state["note"] = (
            f"Measured y = {outcome:.3f} with r = {sliders['resolution'].val:.2f}:     "
            f"σx {before['width_x']:.3f} → {after['width_x']:.3f}     "
            f"σp {before['width_p']:.3f} → {after['width_p']:.3f}     "
            f"ΔE = {after['energy'] - before['energy']:+.4f}")
        set_paused(True)
        draw()

    def toggle_monitoring(_):
        state["monitoring"] = not state["monitoring"]
        action.label.set_text(f"Monitoring: {'ON' if state['monitoring'] else 'OFF'}")

    def coherent_width(_):
        sliders["sigma"].set_val(np.sqrt(HBAR / (2 * sliders["mass"].val * sliders["omega"].val)))

    def harmonic_limit(_):
        sliders["lam"].set_val(0)

    def scrub(t):
        """Jump straight to time t. Free motion is exact for any time step."""
        prepare()
        sim = state["sim"]
        phase = np.exp(-1j * sim.p**2 * t / (2 * sim.mass * HBAR))
        sim.psi = np.fft.ifft(phase * np.fft.fft(sim.psi))
        sim.time = t
        set_paused(True)
        draw()

    actions = {"harmonic": ("Coherent width", coherent_width),
               "quartic": ("Harmonic limit", harmonic_limit),
               "ensemble": ("Harmonic limit", harmonic_limit),
               "measurement": ("Measure position", measure),
               "monitoring": ("Monitoring: ON", toggle_monitoring)}
    action = None
    if name in actions:
        action = Button(fig.add_axes([.76, .025, .19, .045]), actions[name][0])
        action.on_clicked(actions[name][1])

    for key, slider in sliders.items():
        if key == "time":
            slider.on_changed(scrub)
        elif key not in ("resolution", "strength"):  # those two act without a restart
            slider.on_changed(prepare)
    pause.on_clicked(toggle_pause)
    reset.on_clicked(restart)
    prepare()
    animation = FuncAnimation(fig, advance, interval=30, cache_frame_data=False)
    # Keep references so the widgets stay alive, and so tests can drive the demo.
    fig.demo = dict(animation=animation, sliders=sliders, speed=speed, state=state,
                    buttons=(pause, reset, action), advance=advance, measure=measure)
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("demo", choices=list(DEMOS), help="which demo to run")
    parser.add_argument("--count", type=int, default=4096, help="classical ensemble size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.demo, count=args.count, seed=args.seed)
