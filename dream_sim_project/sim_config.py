from dataclasses import dataclass

@dataclass
class SimRunConfig:
    epochs: int = 15
    batch_size: int = 16
    learning_rate: float = 2e-3
    num_samples: int = 96
    seq_len: int = 5
    image_size: int = 64
    dataset_mode: str = "pendulum"
    custom_data_path: str = ""
    checkpoint_path: str = "dreamnet_trained.pt"
    load_existing: bool = False
    step_delay: float = 0.05
