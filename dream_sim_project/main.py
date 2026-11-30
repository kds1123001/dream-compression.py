import csv
from datetime import datetime
import os
import simpy
import torch
from sim_config import SimRunConfig
from sim_data import get_dataloader, make_single_user_sequence
from sim_trainer import (
    instantiate_dream_net,
    instantiate_kalman,
    simpy_epoch_runner,
    evaluate_user_probe,
    rollout_future_dreams,
)
from sim_visualizer import TrainingDashboard


def prompt_int(label, default):
    raw = input(f"{label} [{default}]: ").strip()
    return int(raw) if raw else default


def prompt_float(label, default):
    raw = input(f"{label} [{default}]: ").strip()
    return float(raw) if raw else default


def prompt_str(label, default):
    raw = input(f"{label} [{default}]: ").strip()
    return raw if raw else default


def prompt_bool(label, default=False):
    hint = "Y/n" if default else "y/N"
    raw = input(f"{label} ({hint}): ").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes", "1", "true")


def save_rollout_csv(steps, cx, cy, vx, vy, horizon, csv_path):
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    timestamp = datetime.now().isoformat(timespec="seconds")
    fieldnames = [
        "timestamp",
        "step",
        "horizon",
        "start_x",
        "start_y",
        "vx",
        "vy",
        "ref_x",
        "ref_y",
        "mse",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for step_info in steps:
            writer.writerow({
                "timestamp": timestamp,
                "step": step_info["step"],
                "horizon": horizon,
                "start_x": cx,
                "start_y": cy,
                "vx": vx,
                "vy": vy,
                "ref_x": round(float(step_info["x"]), 4),
                "ref_y": round(float(step_info["y"]), 4),
                "mse": float(step_info["mse"]),
            })
    return csv_path


def collect_user_config():
    print("\n=== DreamNet User Input Setup ===")
    mode = prompt_str("Dataset mode ('pendulum', 'npy', or 'repo')", "pendulum").lower()
    custom_path = ""
    num_samples = 96
    if mode == "npy":
        custom_path = prompt_str("Path to .npy sequence file", "sequences.npy")
    elif mode == "repo":
        pass
    else:
        mode = "pendulum"
        num_samples = prompt_int("Number of synthetic sequences", 96)

    epochs = prompt_int("Training epochs", 15)
    batch_size = prompt_int("Batch size", 16)
    learning_rate = prompt_float("Learning rate", 0.002)
    checkpoint_path = prompt_str("Checkpoint path", "dreamnet_trained.pt")
    load_existing = prompt_bool("Load existing checkpoint before training?", False)

    return SimRunConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_samples=num_samples,
        dataset_mode=mode,
        custom_data_path=custom_path,
        checkpoint_path=checkpoint_path,
        load_existing=load_existing,
    )


def interactive_command_loop(model, optimizer, loader, kf, device, dashboard, cfg):
    while True:
        print("\n=== Interactive Control Menu ===")
        print("1. Train more epochs")
        print("2. Test custom position & velocity input (DreamNet probe)")
        print("3. Multi-step future dream rollout (autoregressive prediction + CSV log)")
        print("4. Save checkpoint")
        print("5. Exit and keep plot open")
        choice = input("Select action [1-5]: ").strip()

        if choice == "1":
            extra_epochs = prompt_int("How many additional epochs?", 10)
            new_lr = prompt_float("Learning rate", cfg.learning_rate)
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr
            cfg.epochs = extra_epochs
            env = simpy.Environment()
            env.process(simpy_epoch_runner(env, model, optimizer, loader, kf, device, dashboard, cfg))
            env.run(until=extra_epochs + 1)

        elif choice == "2":
            cx = prompt_float("Target X (0-63)", 32.0)
            cy = prompt_float("Target Y (0-63)", 32.0)
            vx = prompt_float("Velocity dX per frame", 1.5)
            vy = prompt_float("Velocity dY per frame", -1.0)
            seq_tensor = make_single_user_sequence(cx, cy, vx, vy, seq_len=cfg.seq_len, size=cfg.image_size)
            target_np, pred_np, err_map, mse_val = evaluate_user_probe(model, seq_tensor, device)
            dashboard.show_user_probe(target_np, pred_np, err_map, mse_val, cx, cy, vx, vy)
            print(f"Probe MSE at ({cx}, {cy}): {mse_val:.6f}")

        elif choice == "3":
            cx = prompt_float("Start X (0-63)", 32.0)
            cy = prompt_float("Start Y (0-63)", 24.0)
            vx = prompt_float("Velocity dX per frame", 1.5)
            vy = prompt_float("Velocity dY per frame", 0.5)
            horizon = prompt_int("Future dream steps (horizon)", 8)
            frame_delay = prompt_float("Playback delay per step (sec)", 0.2)
            default_csv = os.path.join(
                "rollout_logs",
                f"rollout_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            )
            csv_path = prompt_str("CSV log path", default_csv)

            init_seq = make_single_user_sequence(cx, cy, vx, vy, seq_len=cfg.seq_len, size=cfg.image_size)
            steps = rollout_future_dreams(model, init_seq, cx, cy, vx, vy, horizon, device)
            for step_info in steps:
                dashboard.show_dream_rollout_step(step_info, horizon, delay=frame_delay)
                print(
                    f"  t+{step_info['step']:02d}/{horizon:02d} | "
                    f"ref=({step_info['x']:5.1f}, {step_info['y']:5.1f}) | "
                    f"MSE={step_info['mse']:.6f}"
                )

            saved_path = save_rollout_csv(steps, cx, cy, vx, vy, horizon, csv_path)
            print(f"Saved rollout metrics CSV to {saved_path}")

        elif choice == "4":
            save_path = prompt_str("Save checkpoint to", cfg.checkpoint_path)
            torch.save(model.state_dict(), save_path)
            print(f"Saved weights to {save_path}")

        elif choice == "5":
            break


def main():
    cfg = collect_user_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader, dataset_size = get_dataloader(cfg)
    model = instantiate_dream_net(
        device,
        checkpoint_path=cfg.checkpoint_path,
        load_existing=cfg.load_existing,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    kf = instantiate_kalman()

    dashboard = TrainingDashboard(
        device=device,
        model_name=model.__class__.__name__,
        dataset_size=dataset_size,
        batch_size=cfg.batch_size,
    )

    if cfg.epochs > 0:
        env = simpy.Environment()
        env.process(simpy_epoch_runner(env, model, optimizer, loader, kf, device, dashboard, cfg))
        env.run(until=cfg.epochs + 1)
        torch.save(model.state_dict(), cfg.checkpoint_path)
        print(f"Saved trained weights to {cfg.checkpoint_path}")

    interactive_command_loop(model, optimizer, loader, kf, device, dashboard, cfg)
    dashboard.finish()


if __name__ == "__main__":
    main()