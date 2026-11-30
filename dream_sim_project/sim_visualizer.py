import numpy as np
import matplotlib.pyplot as plt


class TrainingDashboard:
    def __init__(self, device, model_name, dataset_size, batch_size):
        plt.ion()
        self.fig = plt.figure(figsize=(14.0, 6.4), facecolor="#0b1020")

        self.ax_in = self.fig.add_axes([0.03, 0.44, 0.17, 0.46])
        self.ax_rec = self.fig.add_axes([0.22, 0.44, 0.17, 0.46])
        self.ax_err = self.fig.add_axes([0.41, 0.44, 0.17, 0.46])
        self.ax_curve = self.fig.add_axes([0.05, 0.10, 0.51, 0.25], facecolor="#0f172a")
        self.ax_term = self.fig.add_axes([0.61, 0.10, 0.36, 0.80], facecolor="#0f172a")

        for ax in (self.ax_in, self.ax_rec, self.ax_err):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#334155")

        self.ax_curve.tick_params(colors="#94a3b8", labelsize=8)
        self.ax_curve.set_xlabel("Epoch", color="#cbd5e1", fontsize=8)
        self.ax_curve.set_ylabel("Loss", color="#cbd5e1", fontsize=8)
        self.ax_curve.grid(color="#334155", alpha=0.4, linewidth=0.5)
        for spine in self.ax_curve.spines.values():
            spine.set_color("#475569")

        self.ax_term.set_xticks([])
        self.ax_term.set_yticks([])
        for spine in self.ax_term.spines.values():
            spine.set_color("#475569")
        self.ax_term.set_title(
            f"DreamNet Epoch Training ({device})",
            color="#e2e8f0",
            fontsize=9.5,
            loc="left",
            pad=8,
        )

        blank = np.zeros((64, 64, 3), dtype=np.float32)
        self.im_in = self.ax_in.imshow(blank)
        self.im_rec = self.ax_rec.imshow(blank)
        self.im_err = self.ax_err.imshow(np.zeros((64, 64), dtype=np.float32), cmap="magma", vmin=0.0, vmax=0.5)

        (self.line_mse,) = self.ax_curve.plot([], [], color="#38bdf8", linewidth=1.8, label="Epoch MSE")
        (self.line_fg,) = self.ax_curve.plot([], [], color="#fb923c", linewidth=1.8, label="Foreground Err")
        self.ax_curve.legend(
            loc="upper right",
            facecolor="#111827",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
            fontsize=7.5,
        )

        self.term_text = self.ax_term.text(
            0.03,
            0.96,
            "",
            transform=self.ax_term.transAxes,
            va="top",
            ha="left",
            family="monospace",
            fontsize=7.6,
            color="#86efac",
            clip_on=True,
        )

        self.epochs = []
        self.mse_hist = []
        self.fg_hist = []
        self.lines = [
            f"Samples: {dataset_size} | Batch: {batch_size} | Model: {model_name}",
            "================================================",
        ]

    def update(self, epoch, total_epochs, metrics, visuals, delay=0.05):
        target_img, pred_img, err_map = visuals
        self.epochs.append(epoch)
        self.mse_hist.append(metrics["mse"])
        self.fg_hist.append(metrics["fg"])

        self.im_in.set_data(target_img)
        self.im_rec.set_data(pred_img)
        self.im_err.set_data(err_map)
        self.im_err.set_clim(0.0, max(0.05, float(err_map.max())))

        self.line_mse.set_data(self.epochs, self.mse_hist)
        self.line_fg.set_data(self.epochs, self.fg_hist)
        self.ax_curve.set_xlim(1, max(2, total_epochs))
        y_top = max(max(self.mse_hist), max(self.fg_hist), 0.02) * 1.15
        self.ax_curve.set_ylim(0.0, y_top)

        self.ax_in.set_title(f"Target (Epoch {epoch})", color="#e2e8f0", fontsize=9)
        self.ax_rec.set_title("DreamNet Reconstruction", color="#e2e8f0", fontsize=9)
        self.ax_err.set_title("Abs Error Map", color="#e2e8f0", fontsize=9)

        log_line = (
            f"Epoch {epoch:02d}/{total_epochs:02d} | MSE:{metrics['mse']:.5f} | "
            f"fg:{metrics['fg']:.4f} bg:{metrics['bg']:.4f} | PSNR:{metrics['psnr']:.1f}dB"
        )
        self.lines.append(log_line)
        self.lines = self.lines[-12:]

        kf_x, kf_y = metrics["kf_pos"]
        collapsed = metrics["collapsed"]
        footer = (
            "------------------------------------------------\n"
            f"Batches/Epoch : {metrics['batches']}\n"
            f"Kalman Pos    : ({kf_x:5.1f}, {kf_y:5.1f})\n"
            f"Collapse      : {'YES (epoch ' + str(epoch) + ')' if collapsed else 'no collapse detected'}"
        )
        self.term_text.set_text("\n".join(self.lines) + "\n" + footer)
        plt.pause(delay)

    def show_user_probe(self, target_img, pred_img, err_map, mse_val, cx, cy, vx, vy):
        self.im_in.set_data(target_img)
        self.im_rec.set_data(pred_img)
        self.im_err.set_data(err_map)
        self.im_err.set_clim(0.0, max(0.05, float(err_map.max())))

        self.ax_in.set_title(f"User Input ({cx:.0f},{cy:.0f})", color="#38bdf8", fontsize=9)
        self.ax_rec.set_title("DreamNet Prediction", color="#38bdf8", fontsize=9)
        self.ax_err.set_title("Probe Error Map", color="#38bdf8", fontsize=9)

        self.lines.append(f"[PROBE] pos=({cx:.1f},{cy:.1f}) vel=({vx:.1f},{vy:.1f}) MSE:{mse_val:.5f}")
        self.lines = self.lines[-12:]
        self.term_text.set_text("\n".join(self.lines))
        plt.pause(0.05)

    def show_dream_rollout_step(self, step_info, horizon, delay=0.18):
        step_num = step_info["step"]
        cx = step_info["x"]
        cy = step_info["y"]
        mse_val = step_info["mse"]

        self.im_in.set_data(step_info["gt"])
        self.im_rec.set_data(step_info["dream"])
        self.im_err.set_data(step_info["err"])
        self.im_err.set_clim(0.0, max(0.05, float(step_info["err"].max())))

        self.ax_in.set_title(f"Ref Frame t+{step_num}/{horizon}", color="#c084fc", fontsize=9)
        self.ax_rec.set_title(f"DreamNet t+{step_num}/{horizon}", color="#c084fc", fontsize=9)
        self.ax_err.set_title(f"Dream Err t+{step_num}", color="#c084fc", fontsize=9)

        self.lines.append(f"[DREAM +{step_num:02d}/{horizon:02d}] ref=({cx:4.1f},{cy:4.1f}) MSE:{mse_val:.5f}")
        self.lines = self.lines[-12:]
        self.term_text.set_text("\n".join(self.lines))
        plt.pause(delay)

    def finish(self):
        plt.ioff()
        plt.show()