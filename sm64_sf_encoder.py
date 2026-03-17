"""
Custom Sample Factory encoder for SM64 RL.
Handles Dict observation space with 'image' (4,84,84 uint8) and 'state' (14-float vector).
Mirrors the CnnStateExtractor from the SB3 setup.
"""

import torch
import torch.nn as nn
from sample_factory.algo.utils.torch_utils import calc_num_elements
from sample_factory.model.encoder import Encoder
from sample_factory.utils.typing import Config, ObsSpace


class SM64Encoder(Encoder):
    """
    CNN for image observations + MLP for state vector, concatenated.
    Output: 576-dim vector (512 from CNN + 64 from MLP).
    """

    def __init__(self, cfg: Config, obs_space: ObsSpace):
        super().__init__(cfg)

        img_shape = obs_space["image"].shape  # (4, 84, 84)
        in_channels = img_shape[0]

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
        )
        self.conv_out_size = calc_num_elements(self.conv, img_shape)
        self.img_fc = nn.Sequential(
            nn.Linear(self.conv_out_size, 512),
            nn.ReLU(),
        )

        state_dim = obs_space["state"].shape[0]  # 14
        self.state_fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.encoder_out_size = 512 + 64  # 576

    def forward(self, obs_dict):
        img = obs_dict["image"].float() / 255.0
        state = obs_dict["state"]

        x_img = self.conv(img)
        x_img = x_img.contiguous().view(-1, self.conv_out_size)
        x_img = self.img_fc(x_img)

        x_state = self.state_fc(state)

        return torch.cat([x_img, x_state], dim=1)

    def get_out_size(self) -> int:
        return self.encoder_out_size


def make_sm64_encoder(cfg: Config, obs_space: ObsSpace) -> Encoder:
    """Factory function required by Sample Factory's encoder registration."""
    return SM64Encoder(cfg, obs_space)
