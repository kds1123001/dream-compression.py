import inspect
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import simpy
import models


def instantiate_dream_net(device):
    net_cls = getattr(models, "DreamNet")
    sig = inspect.signature(net_cls.__init__)
    kwargs = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if name in ("latent_dim", "z_dim", "hidden_dim"):
            kwargs[name] = 32 if param.default is inspect._empty else param.default
        elif name in ("in_channels", "channels"):
            kwargs[name] = 3 if param.default is inspect._empty else param.default
        elif name in ("decoder_type", "decoder"):
            kwargs[name] = "transpose" if param.default is inspect._empty else param.default
    return net_cls(**kwargs).to(device)


def instantiate_kalman():
    kf_cls = getattr(models, "KalmanFilter2D", None)
    if kf_cls is None:
        return None
    try:
        return kf_cls()
    except TypeError:
        return None


def build_pendulum_dataset(num_samples=96, seq_len=5, size=64):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    all_seqs = []
    all_centers = []

    for i in range(num_samples):
        t0 = i * 0.45
        frames = []
        last_center = (32.0, 32.0)
        for k in range(seq_len):
            tk = t0 + k * 0.35
            theta = 0.85 * np.sin(0.28 * tk)
            cx = 32.0 + 18.0 * np.sin(theta)
            cy = 14.0 + 24.0 * np.cos(theta)
            last_center = (cx, cy)

            bg = np.full((size, size, 3), 0.12, dtype=np.float32)
            bg[:, :, 2] = 0.18 + 0.04 * np.sin(0.2 * xx)

            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            bob = np.exp(-((dist / 4.2) ** 2))
            bg[:, :, 0] = np.clip(bg[:, :, 0] + 0.85 * bob, 0.0, 1.0)
            bg[:, :, 1] = np.clip(bg[:, :, 1] + 0.45 * bob, 0.0, 1.0)
            frames.append(bg)

        all_seqs.append(np.stack(frames, axis=0))
        all_centers.append(last_center)

    seq_tensor = torch.from_numpy(np.stack(all_seqs, axis=0)).permute(0, 1, 4, 2, 3)
    center_tensor = torch.tensor(all_centers, dtype=torch.float32)
    return TensorDataset(seq_tensor, center_tensor)


def forward_dream_net(model, seq_tensor):
    try:
        out = model(seq_tensor)
    except Exception:
        out = model(seq_tensor[:, -1])

    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.ndim == 5:
        out = out[:, -1]
    return torch.clamp(out, 0.0, 1.0)


def epoch_train_process(env, model, optimizer, loader, kf, device, state, axes, visuals, num_epochs=15):
    ax_in, ax_rec, ax_err, ax_curve = axes
    im_in, im_rec, im_err, line_mse, line_fg = visuals
    term_text = state["term_text"]
    yy, xx = np.mgrid[0:64, 0:64]

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_mse = 0.0
        total_fg = 0.0
        total_bg = 0.0
        num_batches = 0

        last_target = None
        last_pred = None
        last_err = None
        last_center = (32.0, 32.0)

        for seq_batch, center_batch in loader:
            seq_batch = seq_batch.to(device)
            target_batch = seq_batch[:, -1]

            optimizer.zero_grad()
            pred_batch = forward_dream_net(model, seq_batch)

            diff = (pred_batch - target_batch) ** 2
            motion_weight = 1.0 + 8.0 * (torch.abs(target_batch - seq_batch[:, -2]) > 0.05).float()
            loss = (diff * motion_weight).mean()
            loss.backward()
            optimizer.step()

            batch_mse = float(F.mse_loss(pred_batch, target_batch).item())
            total_mse += batch_mse
            num_batches += 1

            t_np = target_batch[0].permute(1, 2, 0).detach().cpu().numpy()
            p_np = pred_batch[0].permute(1, 2, 0).detach().cpu().numpy()
            e_map = np.mean(np.abs(t_np - p_np), axis=-1)
            cx, cy = float(center_batch[0, 0].item()), float(center_batch[0, 1].item())

            fg_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (6.0 ** 2)
            total_fg += float(e_map[fg_mask].mean())
            total_bg += float(e_map[~fg_mask].mean())

            last_target = t_np
            last_pred = p_np
            last_err = e_map
            last_center = (cx, cy)

        avg_mse = total_mse / max(num_batches, 1)
        avg_fg = total_fg / max(num_batches, 1)
        avg_bg = total_bg / max(num_batches, 1)
        psnr = 10.0 * np.log10(1.0 / max(avg_mse, 1e-8))

        cx, cy = last_center
        if kf is not None:
            try:
                if hasattr(kf, "predict") and hasattr(kf, "update"):
                    kf.predict()
                    kf_out = kf.update(np.array([cx, cy], dtype=np.float32))
                else:
                    kf_out = kf(np.array([cx, cy], dtype=np.float32))
                kf_x, kf_y = float(kf_out[0]), float(kf_out[1])
            except Exception:
                kf_x, kf_y = cx, cy
        else:
            kf_x, kf_y = cx, cy

        collapsed = (avg_fg / max(avg_bg, 1e-6)) > 2.5 and epoch >= 4

        state["epochs"].append(epoch)
        state["mse_hist"].append(avg_mse)
        state["fg_hist"].append(avg_fg)

        im_in.set_data(last_target)
        im_rec.set_data(last_pred)
        im_err.set_data(last_err)
        im_err.set_clim(0.0, max(0.05, float(last_err.max())))

        line_mse.set_data(state["epochs"], state["mse_hist"])
        line_fg.set_data(state["epochs"], state["fg_hist"])
        ax_curve.set_xlim(1, max(2, num_epochs))
        y_top = max(max(state["mse_hist"]), max(state["fg_hist"]), 0.02) * 1.15
        ax_curve.set_ylim(0.0, y_top)

        ax_in.set_title(f"Target (Epoch {epoch})", color="#e2e8f0", fontsize=9)
        ax_rec.set_title("DreamNet Reconstruction", color="#e2e8f0", fontsize=9)
        ax_err.set_title("Abs Error Map", color="#e2e8f0", fontsize=9)

        log_line = (
            f"Epoch {epoch:02d}/{num_epochs:02d} | MSE:{avg_mse:.5f} | "
            f"fg:{avg_fg:.4f} bg:{avg_bg:.4f} | PSNR:{psnr:.1f}dB"
        )
        state["lines"].append(log_line)
        state["lines"] = state["lines"][-12:]

        footer = (
            "------------------------------------------------\n"
            f"Batches/Epoch : {num_batches}\n"
            f"Kalman Pos    : ({kf_x:5.1f}, {kf_y:5.1f})\n"
            f"Collapse      : {'YES (epoch ' + str(epoch) + ')' if collapsed else 'no collapse detected'}"
        )
        term_text.set_text("\n".join(state["lines"]) + "\n" + footer)

        plt.pause(0.05)
        yield env.timeout(1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = instantiate_dream_net(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    dataset = build_pendulum_dataset(num_samples=96, seq_len=5, size=64)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    kf = instantiate_kalman()

    plt.ion()
    fig = plt.figure(figsize=(14.0, 6.4), facecolor="#0b1020")

    ax_in = fig.add_axes([0.03, 0.44, 0.17, 0.46])
    ax_rec = fig.add_axes([0.22, 0.44, 0.17, 0.46])
    ax_err = fig.add_axes([0.41, 0.44, 0.17, 0.46])
    ax_curve = fig.add_axes([0.05, 0.10, 0.51, 0.25], facecolor="#0f172a")
    ax_term = fig.add_axes([0.61, 0.10, 0.36, 0.80], facecolor="#0f172a")

    for ax in (ax_in, ax_rec, ax_err):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax_curve.tick_params(colors="#94a3b8", labelsize=8)
    ax_curve.set_xlabel("Epoch", color="#cbd5e1", fontsize=8)
    ax_curve.set_ylabel("Loss", color="#cbd5e1", fontsize=8)
    ax_curve.grid(color="#334155", alpha=0.4, linewidth=0.5)
    for spine in ax_curve.spines.values():
        spine.set_color("#475569")

    ax_term.set_xticks([])
    ax_term.set_yticks([])
    for spine in ax_term.spines.values():
        spine.set_color("#475569")
    ax_term.set_title(f"DreamNet Epoch Training ({device})", color="#e2e8f0", fontsize=9.5, loc="left", pad=8)

    blank = np.zeros((64, 64, 3), dtype=np.float32)
    im_in = ax_in.imshow(blank)
    im_rec = ax_rec.imshow(blank)
    im_err = ax_err.imshow(np.zeros((64, 64), dtype=np.float32), cmap="magma", vmin=0.0, vmax=0.5)

    (line_mse,) = ax_curve.plot([], [], color="#38bdf8", linewidth=1.8, label="Epoch MSE")
    (line_fg,) = ax_curve.plot([], [], color="#fb923c", linewidth=1.8, label="Foreground Err")
    ax_curve.legend(loc="upper right", facecolor="#111827", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

    term_text = ax_term.text(
        0.03,
        0.96,
        "",
        transform=ax_term.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=7.6,
        color="#86efac",
        clip_on=True,
    )

    state = {
        "epochs": [],
        "mse_hist": [],
        "fg_hist": [],
        "term_text": term_text,
        "lines": [
            f"Dataset: 96 sequences | Batch: 16 | Model: {model.__class__.__name__}",
            "================================================",
        ],
    }

    env = simpy.Environment()
    env.process(
        epoch_train_process(
            env,
            model,
            optimizer,
            loader,
            kf,
            device,
            state,
            (ax_in, ax_rec, ax_err, ax_curve),
            (im_in, im_rec, im_err, line_mse, line_fg),
            num_epochs=15,
        )
    )
    env.run(until=16)

    torch.save(model.state_dict(), "dreamnet_trained.pt")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
