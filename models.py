import numpy as np
import torch
import torch.nn as nn


class KalmanFilter2D:
    def __init__(self):
        self.x = np.array([[0.0], [0.0], [0.0], [0.0]], dtype=float)
        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        self.P = np.eye(4, dtype=float) * 1000.0
        self.R = np.eye(2, dtype=float) * 5.0
        self.Q = np.eye(4, dtype=float) * 0.1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        z_vec = np.asarray(z, dtype=float).reshape(2, 1)
        y = z_vec - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # K = P H^T S^{-1}  =>  K^T = S^{-1} (P H^T)^T
        K_T = np.linalg.solve(S, (self.P @ self.H.T).T)
        K = K_T.T
        self.x = self.x + K @ y
        self.P = (np.eye(4, dtype=float) - K @ self.H) @ self.P

    def track_sequence(self, positions):
        tracked = []
        for pos in positions:
            self.predict()
            self.update(pos)
            tracked.append((float(self.x[0, 0]), float(self.x[1, 0])))
        return tracked


class Encoder(nn.Module):
    def __init__(self, latent_size, frame_size=64, in_channels=3):
        super().__init__()
        self.frame_size = frame_size
        self.encoded_hw = frame_size // 4
        self.conv1 = nn.Conv2d(in_channels, 32, 4, 2, 1)
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)
        self.act = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * self.encoded_hw * self.encoded_hw, latent_size)

    def forward(self, x):
        if x.shape[-2] != self.frame_size or x.shape[-1] != self.frame_size:
            raise ValueError(
                f"Expected spatial size ({self.frame_size}, {self.frame_size}), got ({x.shape[-2]}, {x.shape[-1]})"
            )
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.flatten(x)
        return self.fc(x)


class TransposeDecoder(nn.Module):
    def __init__(self, latent_size, frame_size=64):
        super().__init__()
        self.encoded_hw = frame_size // 4
        self.fc = nn.Linear(latent_size, 64 * self.encoded_hw * self.encoded_hw)
        self.deconv1 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.deconv2 = nn.ConvTranspose2d(32, 3, 4, 2, 1)
        self.act = nn.ReLU()
        self.out_act = nn.Sigmoid()

    def forward(self, z):
        x = self.fc(z).view(-1, 64, self.encoded_hw, self.encoded_hw)
        x = self.act(self.deconv1(x))
        return self.out_act(self.deconv2(x))


class UpsampleDecoder(nn.Module):
    def __init__(self, latent_size, frame_size=64):
        super().__init__()
        self.encoded_hw = frame_size // 4
        self.fc = nn.Linear(latent_size, 64 * self.encoded_hw * self.encoded_hw)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv1 = nn.Conv2d(64, 32, 3, 1, 1)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv2 = nn.Conv2d(32, 3, 3, 1, 1)
        self.act = nn.ReLU()
        self.out_act = nn.Sigmoid()

    def forward(self, z):
        x = self.fc(z).view(-1, 64, self.encoded_hw, self.encoded_hw)
        x = self.act(self.conv1(self.up1(x)))
        return self.out_act(self.conv2(self.up2(x)))


class DeepUpsampleDecoder(nn.Module):
    def __init__(self, latent_size, frame_size=64):
        super().__init__()
        self.encoded_hw = frame_size // 4
        self.fc = nn.Linear(latent_size, 64 * self.encoded_hw * self.encoded_hw)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv1a = nn.Conv2d(64, 48, 3, 1, 1)
        self.conv1b = nn.Conv2d(48, 32, 3, 1, 1)
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv2a = nn.Conv2d(32, 16, 3, 1, 1)
        self.conv2b = nn.Conv2d(16, 3, 3, 1, 1)
        self.norm1 = nn.GroupNorm(8, 48)
        self.norm2 = nn.GroupNorm(4, 16)
        self.act = nn.ReLU()
        self.out_act = nn.Sigmoid()

    def forward(self, z):
        x = self.fc(z).view(-1, 64, self.encoded_hw, self.encoded_hw)
        x = self.up1(x)
        x = self.act(self.norm1(self.conv1a(x)))
        x = self.act(self.conv1b(x))
        x = self.up2(x)
        x = self.act(self.norm2(self.conv2a(x)))
        return self.out_act(self.conv2b(x))


DECODER_REGISTRY = {
    "transpose": TransposeDecoder,
    "upsample": UpsampleDecoder,
    "deep_upsample": DeepUpsampleDecoder,
}


class DreamNet(nn.Module):
    def __init__(self, latent_size=2, decoder_variant="transpose", frame_size=64):
        super().__init__()
        if decoder_variant not in DECODER_REGISTRY:
            raise ValueError(
                f"Unknown decoder_variant '{decoder_variant}'. Options: {list(DECODER_REGISTRY)}"
            )
        if frame_size % 4 != 0:
            raise ValueError("frame_size must be divisible by 4")
        if latent_size <= 0:
            raise ValueError("latent_size must be positive")
        self.latent_size = latent_size
        self.decoder_variant = decoder_variant
        self.frame_size = frame_size
        self.encoder = Encoder(latent_size, frame_size)
        self.lstm = nn.LSTM(latent_size, latent_size, batch_first=True)
        self.decoder = DECODER_REGISTRY[decoder_variant](latent_size, frame_size)

    def _encode_latent_seq(self, x):
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input (B, T, C, H, W), got shape {tuple(x.shape)}")
        _, T, _, _, _ = x.shape
        if T == 0:
            raise ValueError("Sequence length T must be at least 1")
        latent = [self.encoder(x[:, t]) for t in range(T)]
        latent_seq = torch.stack(latent, dim=1)
        output, _ = self.lstm(latent_seq)
        return output[:, -1]

    def forward(self, x):
        predicted = self._encode_latent_seq(x)
        return self.decoder(predicted)

    def encode_sequence(self, x):
        return self._encode_latent_seq(x)


def build_model(config, device):
    model = DreamNet(
        latent_size=config.latent_size,
        decoder_variant=config.decoder_variant,
        frame_size=config.frame_size,
    )
    return model.to(device)
