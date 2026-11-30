import simpy
import torch
from sim_config import SimRunConfig
from sim_data import get_dataloader, make_single_user_sequence
from sim_trainer import (
    instantiate_dream_net,
    instantiate_kalman,
    simpy_epoch_runner,
    evaluate_user_probe,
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
        print("3. Save checkpoint")
        print("4. Exit and keep plot open")
        choice = input("Select action [1-4]: ").strip()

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
            save_path = prompt_str("Save checkpoint to", cfg.checkpoint_path)
            torch.save(model.state_dict(), save_path)
            print(f"Saved weights to {save_path}")

        elif choice == "4":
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
