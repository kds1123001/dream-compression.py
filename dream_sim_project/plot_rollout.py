import csv
import glob
import os
import sys
import matplotlib.pyplot as plt


def find_latest_csv(log_dir="rollout_logs"):
    pattern = os.path.join(log_dir, "rollout_*.csv")
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else ""


def load_rollout_csv(csv_path):
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV log not found: {csv_path}")

    steps = []
    mses = []
    ref_xs = []
    ref_ys = []
    meta = {}

    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            mses.append(float(row["mse"]))
            ref_xs.append(float(row["ref_x"]))
            ref_ys.append(float(row["ref_y"]))
            if not meta:
                meta = {
                    "start_x": float(row["start_x"]),
                    "start_y": float(row["start_y"]),
                    "vx": float(row["vx"]),
                    "vy": float(row["vy"]),
                    "horizon": int(row["horizon"]),
                    "timestamp": row["timestamp"],
                }

    return steps, mses, ref_xs, ref_ys, meta


def plot_rollout(csv_path):
    steps, mses, ref_xs, ref_ys, meta = load_rollout_csv(csv_path)
    if not steps:
        raise ValueError(f"No rollout rows found in {csv_path}")

    fig, (ax_mse, ax_traj) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="#0b1020")

    # Left panel: Step-by-step MSE growth curve
    ax_mse.set_facecolor("#0f172a")
    ax_mse.plot(steps, mses, marker="o", color="#c084fc", linewidth=2.0, markersize=5, label="Rollout MSE")
    ax_mse.fill_between(steps, mses, color="#c084fc", alpha=0.15)
    ax_mse.set_title(
        f"Autoregressive Dream MSE (Horizon={meta['horizon']})",
        color="#e2e8f0",
        fontsize=10,
    )
    ax_mse.set_xlabel("Future Step (t + k)", color="#cbd5e1", fontsize=9)
    ax_mse.set_ylabel("Pixel MSE vs Reference", color="#cbd5e1", fontsize=9)
    ax_mse.set_xticks(steps)
    ax_mse.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_mse.grid(color="#334155", alpha=0.45, linewidth=0.6)
    for spine in ax_mse.spines.values():
        spine.set_color("#475569")

    # Annotate first and last MSE values
    ax_mse.annotate(
        f"t+1: {mses[0]:.5f}",
        (steps[0], mses[0]),
        textcoords="offset points",
        xytext=(6, 8),
        color="#38bdf8",
        fontsize=8,
    )
    if len(steps) > 1:
        ax_mse.annotate(
            f"t+{steps[-1]}: {mses[-1]:.5f}",
            (steps[-1], mses[-1]),
            textcoords="offset points",
            xytext=(-48, 8),
            color="#fb923c",
            fontsize=8,
        )

    # Right panel: 64x64 spatial trajectory colored by step MSE
    ax_traj.set_facecolor("#0f172a")
    ax_traj.scatter([meta["start_x"]], [meta["start_y"]], color="#38bdf8", s=60, marker="s", label="Start (t+0)")
    sc = ax_traj.scatter(ref_xs, ref_ys, c=mses, cmap="magma", s=55, zorder=3, label="Ref Path (colored by MSE)")
    ax_traj.plot(ref_xs, ref_ys, color="#64748b", linestyle="--", linewidth=1.0, zorder=2)

    ax_traj.set_xlim(0, 63)
    ax_traj.set_ylim(63, 0)  # Match image coordinates (top-left origin)
    ax_traj.set_aspect("equal")
    ax_traj.set_title(
        f"Reference Path | v=({meta['vx']:.1f}, {meta['vy']:.1f})",
        color="#e2e8f0",
        fontsize=10,
    )
    ax_traj.set_xlabel("X (px)", color="#cbd5e1", fontsize=9)
    ax_traj.set_ylabel("Y (px)", color="#cbd5e1", fontsize=9)
    ax_traj.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_traj.grid(color="#334155", alpha=0.35, linewidth=0.5)
    for spine in ax_traj.spines.values():
        spine.set_color("#475569")

    cbar = fig.colorbar(sc, ax=ax_traj, fraction=0.046, pad=0.04)
    cbar.set_label("Step MSE", color="#cbd5e1", fontsize=8.5)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=8)

    fig.suptitle(os.path.basename(csv_path), color="#94a3b8", fontsize=9)
    plt.tight_layout()
    plt.show()


def main():
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        default_csv = find_latest_csv()
        prompt_label = f"Path to rollout CSV [{default_csv}]: " if default_csv else "Path to rollout CSV: "
        raw = input(prompt_label).strip()
        csv_path = raw if raw else default_csv

    if not csv_path:
        print("No rollout CSV logs found in rollout_logs/. Run option 3 in main.py first.")
        return

    plot_rollout(csv_path)


if __name__ == "__main__":
    main()