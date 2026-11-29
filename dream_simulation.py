import numpy as np
import matplotlib.pyplot as plt
import simpy


def render_dream_scene(t, true_pos, pred_pos, kf_pos, fg_err, bg_err, collapsed):
    grid_size = 64
    yy, xx = np.mgrid[0:grid_size, 0:grid_size].astype(np.float32)

    bg_level = np.clip(0.10 + 0.03 * np.sin(0.25 * t), 0.05, 0.20)
    canvas = np.full((grid_size, grid_size, 3), bg_level, dtype=np.float32)

    stripe = 0.04 * np.sin(0.35 * xx + 0.2 * np.cos(0.15 * t))
    canvas[:, :, 2] = np.clip(canvas[:, :, 2] + stripe + 0.06, 0.0, 1.0)

    tx, ty = true_pos
    dist_true = np.sqrt((xx - tx) ** 2 + (yy - ty) ** 2)
    obj_mask = np.exp(-((dist_true / 5.2) ** 2))
    canvas[:, :, 0] = np.clip(canvas[:, :, 0] + 0.85 * obj_mask, 0.0, 1.0)
    canvas[:, :, 1] = np.clip(canvas[:, :, 1] + 0.35 * obj_mask, 0.0, 1.0)

    px, py = pred_pos
    dream_radius = 4.5 + fg_err * 28.0 + (6.0 if collapsed else 0.0)
    dist_dream = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
    dream_wave = np.exp(-((dist_dream - dream_radius) / 2.2) ** 2)
    dream_core = np.exp(-((dist_dream / max(3.0, dream_radius * 0.6)) ** 2))

    canvas[:, :, 1] = np.clip(canvas[:, :, 1] + 0.70 * dream_wave + 0.25 * dream_core, 0.0, 1.0)
    canvas[:, :, 2] = np.clip(canvas[:, :, 2] + 0.55 * dream_wave, 0.0, 1.0)

    if collapsed:
        canvas[:, :, 0] = np.clip(canvas[:, :, 0] + 0.25 * (1.0 - bg_err), 0.0, 1.0)

    return np.clip(canvas, 0.0, 1.0), kf_pos


def dream_simpy_process(env, state, ax, im, scatter_true, scatter_kf, scatter_pred, info_text, max_steps=60):
    loss = 0.195
    fg_err = 0.165
    bg_err = 0.175
    kf_x, kf_y = 20.0, 47.0
    vx, vy = 1.4, -0.8
    pred_x, pred_y = 20.0, 47.0

    while env.now <= max_steps:
        step = int(env.now)

        true_x = 32.0 + 18.0 * np.cos(0.11 * step)
        true_y = 32.0 + 14.0 * np.sin(0.19 * step)

        meas_x = true_x + np.random.normal(0.0, 1.1)
        meas_y = true_y + np.random.normal(0.0, 1.1)

        vx = 0.7 * vx + 0.3 * (meas_x - kf_x)
        vy = 0.7 * vy + 0.3 * (meas_y - kf_y)
        kf_x = 0.65 * (kf_x + vx) + 0.35 * meas_x
        kf_y = 0.65 * (kf_y + vy) + 0.35 * meas_y

        burst = state["burst"]
        loss = max(0.012, loss * 0.94 - 0.0015 + 0.020 * burst)
        fg_err = max(0.015, fg_err * (0.94 if burst == 0 else 1.18))
        bg_err = max(0.010, bg_err * 0.93)

        collapsed = (fg_err / max(bg_err, 1e-6)) > 2.2 and step >= 6

        if collapsed:
            pred_x = 0.85 * pred_x + 0.15 * 32.0
            pred_y = 0.85 * pred_y + 0.15 * 32.0
        else:
            pred_x = kf_x + 1.5 * vx + burst * np.sin(step) * 5.0
            pred_y = kf_y + 1.5 * vy + burst * np.cos(step) * 5.0

        frame, (fx, fy) = render_dream_scene(
            env.now,
            (true_x, true_y),
            (pred_x, pred_y),
            (fx_val := kf_x, fy_val := kf_y),
            fg_err,
            bg_err,
            collapsed,
        )

        im.set_data(frame)
        scatter_true.set_offsets([[true_x, true_y]])
        scatter_kf.set_offsets([[fx_val, fy_val]])
        scatter_pred.set_offsets([[pred_x, pred_y]])

        status_line = f"COLLAPSED @ t={step}" if collapsed else "tracking / dreaming"
        ax.set_title(f"t={step:02d} | {status_line}", color="#e2e8f0", fontsize=10, pad=8)

        info_text.set_text(
            f"loss={loss:.4f}  fg={fg_err:.3f}  bg={bg_err:.3f}\n"
            f"kf=({fx_val:4.1f}, {fy_val:4.1f})  dream=({pred_x:4.1f}, {pred_y:4.1f})"
        )

        plt.pause(0.05)
        yield env.timeout(1)


def burst_process(env, state, interval=14):
    while True:
        yield env.timeout(interval)
        state["burst"] = 1.0
        yield env.timeout(3)
        state["burst"] = 0.0


def main():
    plt.ion()
    fig, ax = plt.subplots(figsize=(6.8, 6.8), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    ax.set_xlim(0, 63)
    ax.set_ylim(63, 0)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    init_frame, _ = render_dream_scene(0.0, (50.0, 32.0), (20.0, 47.0), (20.0, 47.0), 0.165, 0.175, False)
    im = ax.imshow(init_frame, interpolation="bilinear")

    scatter_true = ax.scatter([50.0], [32.0], c="#ff595e", s=36, label="target")
    scatter_kf = ax.scatter([20.0], [47.0], c="#ffca3a", s=45, marker="x", label="kalman")
    scatter_pred = ax.scatter([20.0], [47.0], c="#38bdf8", s=55, facecolors="none", edgecolors="#38bdf8", linewidths=1.5, label="dream pred")

    ax.legend(loc="upper right", frameon=True, facecolor="#111827", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    info_text = ax.text(
        0.02,
        0.02,
        "",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        family="monospace",
        fontsize=8,
        color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#111827", edgecolor="#334155", alpha=0.88),
    )

    state = {"burst": 0.0}
    env = simpy.Environment()
    env.process(burst_process(env, state, interval=14))
    env.process(dream_simpy_process(env, state, ax, im, scatter_true, scatter_kf, scatter_pred, info_text, max_steps=60))
    env.run(until=61)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
