import inspect
import numpy as np
import torch
import torch.nn.functional as F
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
    model = net_cls(**kwargs).to(device)
    model.eval()
    return model


def instantiate_kalman():
    kf_cls = getattr(models, "KalmanFilter2D", None)
    if kf_cls is None:
        return None
    try:
        return kf_cls()
    except TypeError:
        return None


def make_pendulum_sequence(t, seq_len=5, size=64):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    frames = []
    centers = []
    for k in range(seq_len):
        tk = t + k * 0.35
        theta = 0.85 * np.sin(0.28 * tk)
        cx = 32.0 + 18.0 * np.sin(theta)
        cy = 14.0 + 24.0 * np.cos(theta)
        centers.append((cx, cy))

        bg = np.full((size, size, 3), 0.12, dtype=np.float32)
        bg[:, :, 2] = 0.18 + 0.04 * np.sin(0.2 * xx)

        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bob = np.exp(-((dist / 4.2) ** 2))
        bg[:, :, 0] = np.clip(bg[:, :, 0] + 0.85 * bob, 0.0, 1.0)
        bg[:, :, 1] = np.clip(bg[:, :, 1] + 0.45 * bob, 0.0, 1.0)
        frames.append(bg)

    arr = np.stack(frames, axis=0)
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).unsqueeze(0)
    return tensor, arr, centers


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


def sim_process(env, model, kf, device, state, axes, images, term_text, max_steps=30):
    ax_in, ax_rec, ax_err = axes
    im_in, im_rec, im_err = images

    while env.now <= max_steps:
        step = int(env.now)
        seq_tensor, arr_frames, centers = make_pendulum_sequence(env.now, seq_len=5, size=64)
        seq_tensor = seq_tensor.to(device)
        target_tensor = seq_tensor[:, -1]

        with torch.no_grad():
            pred_tensor = forward_dream_net(model, seq_tensor)
            loss_val = F.mse_loss(pred_tensor, target_tensor).item()

        target_np = target_tensor[0].permute(1, 2, 0).cpu().numpy()
        pred_np = pred_tensor[0].permute(1, 2, 0).cpu().numpy()
        err_map = np.mean(np.abs(target_np - pred_np), axis=-1)

        cx, cy = centers[-1]
        yy, xx = np.mgrid[0:64, 0:64]
        fg_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (6.0 ** 2)
        fg_err = float(err_map[fg_mask].mean()) if np.any(fg_mask) else float(err_map.mean())
        bg_err = float(err_map[~fg_mask].mean()) if np.any(~fg_mask) else float(err_map.mean())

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

        collapsed = (fg_err / max(bg_err, 1e-6)) > 2.5 and step >= 5

        im_in.set_data(target_np)
        im_rec.set_data(pred_np)
        im_err.set_data(err_map)
        im_err.set_clim(0.0, max(0.05, float(err_map.max())))

        ax_in.set_title(f"Real Input (t={step})", color="#e2e8f0", fontsize=9)
        ax_rec.set_title("DreamNet Output", color="#e2e8f0", fontsize=9)
        ax_err.set_title("Abs Pixel Error", color="#e2e8f0", fontsize=9)

        line = (
            f"t={step:02d}/{max_steps:02d} | MSE:{loss_val:.5f} | "
            f"fg:{fg_err:.4f} bg:{bg_err:.4f}"
        )
        state["lines"].append(line)
        state["lines"] = state["lines"][-12:]

        footer = (
            "------------------------------------------\n"
            f"Target pos : ({cx:5.1f}, {cy:5.1f})\n"
            f"Kalman pos : ({kf_x:5.1f}, {kf_y:5.1f})\n"
            f"Status     : {'COLLAPSE' if collapsed else 'OK'}"
        )
        term_text.set_text("\n".join(state["lines"]) + "\n" + footer)

        plt.pause(0.06)
        yield env.timeout(1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = instantiate_dream_net(device)
    kf = instantiate_kalman()

    plt.ion()
    fig = plt.figure(figsize=(13.5, 5.2), facecolor="#0b1020")

    ax_in = fig.add_axes([0.03, 0.18, 0.18, 0.64])
    ax_rec = fig.add_axes([0.23, 0.18, 0.18, 0.64])
    ax_err = fig.add_axes([0.43, 0.18, 0.18, 0.64])
    ax_term = fig.add_axes([0.64, 0.14, 0.33, 0.72], facecolor="#0f172a")

    for ax in (ax_in, ax_rec, ax_err):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax_term.set_xticks([])
    ax_term.set_yticks([])
    for spine in ax_term.spines.values():
        spine.set_color("#475569")
    ax_term.set_title(f"Live DreamNet Telemetry ({device})", color="#e2e8f0", fontsize=9.5, loc="left", pad=8)

    blank = np.zeros((64, 64, 3), dtype=np.float32)
    im_in = ax_in.imshow(blank)
    im_rec = ax_rec.imshow(blank)
    im_err = ax_err.imshow(np.zeros((64, 64), dtype=np.float32), cmap="magma", vmin=0.0, vmax=0.5)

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
        clip_on=True,
    )

    state = {
        "lines": [
            f"Loaded {model.__class__.__name__} from models.py",
            "==========================================",
        ]
    }

    env = simpy.Environment()
    env.process(
        sim_process(
            env,
            model,
            kf,
            device,
            state,
            (ax_in, ax_rec, ax_err),
            (im_in, im_rec, im_err),
            term_text,
            max_steps=30,
        )
    )
    env.run(until=31)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()
