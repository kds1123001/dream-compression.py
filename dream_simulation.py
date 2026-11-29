import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import simpy


def build_sciviz_cmap():
    colors = [
        "#081d58",
        "#0c2c84",
        "#1d4ed8",
        "#38bdf8",
        "#f8fafc",
        "#fb923c",
        "#dc2626",
        "#991b1b",
        "#581828",
    ]
    cmap = ListedColormap(colors)
    bounds = np.linspace(0.01, 1.0, len(colors) + 1)
    norm = BoundaryNorm(bounds, cmap.N)
    return cmap, norm


def compute_density_field(t, fg_err, bg_err, ny=80, nx=220):
    y = np.linspace(-1.0, 1.0, ny)[:, None]
    x = np.linspace(0.0, 3.6, nx)[None, :]

    phase = 0.15 * t
    jitter = np.clip(fg_err * 0.6, 0.0, 0.25)
    envelope = (
        0.42
        + 0.23 * np.sin(1.7 * x - phase)
        + jitter * np.sin(5.0 * x - 2.3 * phase)
    )

    front_a = np.abs(y - envelope * np.sin(2.4 * x - phase))
    front_b = np.abs(y + envelope * np.sin(2.4 * x - phase))
    diamond_wave = np.minimum(front_a, front_b)

    shock_band = np.exp(-((diamond_wave / 0.055) ** 2))
    outer_level = np.clip(0.55 + (0.20 - bg_err) * 0.8, 0.25, 0.88)
    base_density = np.where(
        np.abs(y) > (0.48 + 0.18 * np.cos(2.4 * x - phase)),
        outer_level,
        0.04,
    )

    field = base_density + 0.24 * shock_band + 0.05 * np.cos(3.0 * x - phase) * np.cos(3.5 * y)
    return np.clip(field, 0.01, 1.0)


from matplotlib.patches import FancyArrowPatch


def draw_axes_triad(fig, origin=(0.065, 0.08), length=0.028):
    ox, oy = origin

    arrow_x = FancyArrowPatch(
        (ox, oy),
        (ox + length, oy),
        transform=fig.transFigure,
        arrowstyle="->",
        mutation_scale=10,
        color="#ef4444",
        linewidth=1.5,
    )
    fig.add_artist(arrow_x)
    fig.text(ox + length + 0.003, oy - 0.005, "X", color="#e2e8f0", fontsize=8)

    arrow_y = FancyArrowPatch(
        (ox, oy),
        (ox, oy + length),
        transform=fig.transFigure,
        arrowstyle="->",
        mutation_scale=10,
        color="#22c55e",
        linewidth=1.5,
    )
    fig.add_artist(arrow_y)
    fig.text(ox - 0.003, oy + length + 0.005, "Y", color="#e2e8f0", fontsize=8)

    arrow_z = FancyArrowPatch(
        (ox, oy),
        (ox - 0.009, oy - 0.013),
        transform=fig.transFigure,
        arrowstyle="->",
        mutation_scale=10,
        color="#3b82f6",
        linewidth=1.5,
    )
    fig.add_artist(arrow_z)
    fig.text(ox - 0.016, oy - 0.020, "Z", color="#e2e8f0", fontsize=8)
    fig.text(ox + length + 0.003, oy - 0.005, "X", color="#e2e8f0", fontsize=8)

    fig.annotate(
        "", xy=(ox, oy + length), xytext=(ox, oy),
        xycoords="figure fraction",
        arrowprops=dict(arrowstyle="->", color="#22c55e", lw=1.5),
    )
    fig.text(ox - 0.003, oy + length + 0.005, "Y", color="#e2e8f0", fontsize=8)

    fig.annotate(
        "", xy=(ox - 0.009, oy - 0.013), xytext=(ox, oy),
        xycoords="figure fraction",
        arrowprops=dict(arrowstyle="->", color="#3b82f6", lw=1.5),
    )
    fig.text(ox - 0.016, oy - 0.020, "Z", color="#e2e8f0", fontsize=8)


def sim_step_process(env, state, ax_field, im_field, term_text, max_steps=20):
    loss = 0.195
    fg_err = 0.165
    bg_err = 0.175
    psnr = 7.40
    ssim = 0.190
    kf_x, kf_y = 20, 47
    ratio = 768.00

    while env.now <= max_steps:
        step = int(env.now)

        burst = state["burst"]
        loss = max(0.012, loss * 0.94 - 0.002 + 0.015 * burst)
        fg_err = max(0.010, fg_err * (0.95 if burst == 0 else 1.06))
        bg_err = max(0.008, bg_err * 0.92)
        fitness = 1.0 / max(loss, 1e-6)
        psnr = min(34.0, psnr + (0.65 if burst == 0 else -0.4))
        ssim = min(0.96, max(0.12, ssim + (0.025 if burst == 0 else -0.02)))
        kf_x = int((kf_x + 2 + 4 * burst) % 64)
        kf_y = int((kf_y + 1 - 3 * burst) % 64)

        collapse_status = (
            f"epoch {step}" if (fg_err / max(bg_err, 1e-6) > 2.2 and step >= 5) else "no collapse detected"
        )

        field = compute_density_field(env.now, fg_err, bg_err)
        im_field.set_data(field)
        ax_field.set_title(f"Time: {step}", color="#f1f5f9", fontsize=10, pad=8)

        log_line = (
            f"Epoch {step:02d}/{max_steps:02d} | Loss:{loss:.5f} | Fit:{fitness:.2f} | "
            f"fg:{fg_err:.4f} bg:{bg_err:.4f} | PSNR:{psnr:.2f} SSIM:{ssim:.3f}"
        )
        state["lines"].append(log_line)
        state["lines"] = state["lines"][-11:]

        footer = (
            f"------------------------------------------------------------\n"
            f"Filtered position: {kf_x}, {kf_y}\n"
            f"Compression: {ratio:.2f}:1\n"
            f"Collapse: {collapse_status}"
        )
        term_text.set_text("\n".join(state["lines"]) + "\n" + footer)

        plt.pause(0.06)
        yield env.timeout(1)


def motion_burst_process(env, state, interval=7):
    while True:
        yield env.timeout(interval)
        state["burst"] = 1.0
        state["lines"].append(f"[simpy @ t={int(env.now)}] high-motion burst injected")
        yield env.timeout(2)
        state["burst"] = 0.0


def main():
    bg_color = "#3b434e"
    term_bg = "#0f172a"

    plt.ion()
    fig = plt.figure(figsize=(13.5, 5.8), facecolor=bg_color)

    cax = fig.add_axes([0.02, 0.20, 0.016, 0.62])
    ax_field = fig.add_axes([0.095, 0.24, 0.45, 0.52], facecolor=bg_color)

    ax_term = fig.add_axes([0.575, 0.14, 0.40, 0.74], facecolor=term_bg)
    ax_term.set_xticks([])
    ax_term.set_yticks([])
    for spine in ax_term.spines.values():
        spine.set_color("#475569")
        spine.set_linewidth(1.0)
    ax_term.set_title("Terminal Output (SimPy + DreamNet)", color="#e2e8f0", fontsize=9.5, loc="left", pad=8)

    cmap, norm = build_sciviz_cmap()
    init_field = compute_density_field(0.0, 0.165, 0.175)
    im_field = ax_field.imshow(init_field, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    ny, nx = init_field.shape
    ax_field.set_xticks(np.arange(0, nx, 4))
    ax_field.set_yticks(np.arange(0, ny, 4))
    ax_field.set_xticklabels([])
    ax_field.set_yticklabels([])
    ax_field.tick_params(length=0)
    ax_field.grid(color="#94a3b8", alpha=0.14, linewidth=0.5)
    for spine in ax_field.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im_field, cax=cax)
    cbar.ax.yaxis.set_ticks_position("right")
    ticks = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.01]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(["1.000", "0.9", "0.8", "0.7", "0.6", "0.5", "0.4", "0.3", "0.2", "0.1", "0.010"])
    cbar.ax.tick_params(colors="#e2e8f0", labelsize=8, length=2)
    cax.set_title("density", color="#e2e8f0", fontsize=8, loc="left", pad=6)

    draw_axes_triad(fig)

    term_text = ax_term.text(
        0.03,
        0.96,
        "",
        transform=ax_term.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=7.8,
        color="#86efac",
    )

    state = {
        "burst": 0.0,
        "lines": [
            "Run: smoke_pendulum_L4_transpose_mw_on  device=cpu",
            "============================================================",
        ],
    }

    env = simpy.Environment()
    env.process(motion_burst_process(env, state, interval=7))
    env.process(sim_step_process(env, state, ax_field, im_field, term_text, max_steps=20))
    env.run(until=21)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
