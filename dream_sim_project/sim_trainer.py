import inspect
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import models


def instantiate_dream_net(device, checkpoint_path="", load_existing=False):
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
    if load_existing and checkpoint_path and os.path.isfile(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    return model


def instantiate_kalman():
    kf_cls = getattr(models, "KalmanFilter2D", None)
    if kf_cls is None:
        return None
    try:
        return kf_cls()
    except TypeError:
        return None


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


def evaluate_user_probe(model, seq_tensor, device):
    model.eval()
    seq_tensor = seq_tensor.to(device)
    target_tensor = seq_tensor[:, -1]
    with torch.no_grad():
        pred_tensor = forward_dream_net(model, seq_tensor)
        mse_val = float(F.mse_loss(pred_tensor, target_tensor).item())

    target_np = target_tensor[0].permute(1, 2, 0).cpu().numpy()
    pred_np = pred_tensor[0].permute(1, 2, 0).cpu().numpy()
    err_map = np.mean(np.abs(target_np - pred_np), axis=-1)
    return target_np, pred_np, err_map, mse_val


def rollout_future_dreams(model, init_seq_tensor, cx, cy, vx, vy, horizon, device):
    """Autoregressively roll DreamNet forward `horizon` steps using its own predicted frames."""
    model.eval()
    window = init_seq_tensor.to(device).clone()
    size = window.shape[-1]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    rollout_steps = []
    cur_x = float(cx)
    cur_y = float(cy)

    with torch.no_grad():
        for step_idx in range(1, horizon + 1):
            cur_x = float(np.clip(cur_x + vx, 4.0, size - 5.0))
            cur_y = float(np.clip(cur_y + vy, 4.0, size - 5.0))

            bg = np.full((size, size, 3), 0.12, dtype=np.float32)
            bg[:, :, 2] = 0.18 + 0.04 * np.sin(0.2 * xx)
            dist = np.sqrt((xx - cur_x) ** 2 + (yy - cur_y) ** 2)
            bob = np.exp(-((dist / 4.2) ** 2))
            bg[:, :, 0] = np.clip(bg[:, :, 0] + 0.85 * bob, 0.0, 1.0)
            bg[:, :, 1] = np.clip(bg[:, :, 1] + 0.45 * bob, 0.0, 1.0)

            gt_frame = torch.from_numpy(bg).permute(2, 0, 1).unsqueeze(0).to(device)
            dream_frame = forward_dream_net(model, window)
            step_mse = float(F.mse_loss(dream_frame, gt_frame).item())

            gt_np = gt_frame[0].permute(1, 2, 0).cpu().numpy()
            dream_np = dream_frame[0].permute(1, 2, 0).cpu().numpy()
            err_map = np.mean(np.abs(gt_np - dream_np), axis=-1)

            rollout_steps.append({
                "step": step_idx,
                "x": cur_x,
                "y": cur_y,
                "mse": step_mse,
                "gt": gt_np,
                "dream": dream_np,
                "err": err_map,
            })

            next_in = dream_frame.unsqueeze(1)
            window = torch.cat([window[:, 1:], next_in], dim=1)

    return rollout_steps


def simpy_epoch_runner(env, model, optimizer, loader, kf, device, dashboard, cfg):
    yy, xx = np.mgrid[0:cfg.image_size, 0:cfg.image_size]

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_mse = 0.0
        total_fg = 0.0
        total_bg = 0.0
        num_batches = 0

        last_target = None
        last_pred = None
        last_err = None
        last_center = (cfg.image_size / 2.0, cfg.image_size / 2.0)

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

            total_mse += float(F.mse_loss(pred_batch, target_batch).item())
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
        metrics = {
            "mse": avg_mse,
            "fg": avg_fg,
            "bg": avg_bg,
            "psnr": psnr,
            "batches": num_batches,
            "kf_pos": (kf_x, kf_y),
            "collapsed": collapsed,
        }
        dashboard.update(epoch, cfg.epochs, metrics, (last_target, last_pred, last_err), delay=cfg.step_delay)
        yield env.timeout(1)