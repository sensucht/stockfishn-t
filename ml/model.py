"""PyTorch Value Network that scores a (12, 8, 8) encoded chess board."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChessValueNet(nn.Module):
    """Lightweight CNN mapping a board tensor to an evaluation in [-1, 1]."""

    def __init__(self):
        super().__init__()
        # keeps the 8x8 board size through padding = 1
        self.conv1 = nn.Conv2d(
            in_channels=12, out_channels=32, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=3, padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels=64, out_channels=64, kernel_size=3, padding=1
        )

        # fully connected head: flattens 64 * 8 * 8 = 4096 features into 1 scalar
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs a forward pass on a batch of boards of shape (B, 12, 8, 8)."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # flattens everything except batch dimension
        x = torch.flatten(x, start_dim=1)

        x = F.relu(self.fc1(x))
        # tanh squashes the output into [-1.0, 1.0]
        return torch.tanh(self.fc2(x))


if __name__ == "__main__":
    model = ChessValueNet()
    # fake batch of 4 starting-like boards
    dummy_input = torch.rand(((4, 12, 8, 8)), dtype=torch.float32)
    output = model(dummy_input)
    print("Output shape:", output.shape)  # should be torch.Size([4, 1])
    print("Sample scores:\n", output)  # values between -1 and 1
