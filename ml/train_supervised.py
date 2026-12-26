"""Supervised pre-training loop for ChessValueNet using Stockfish centipawn labels."""

import csv
import math
import chess
import torch
import torch.nn as nn
from torch.utils import data
from torch.utils.data import DataLoader, Dataset
from engine.encoding import boardToTensor
from ml.model import ChessValueNet


class ChessDataset(Dataset):
    """Loads (FEN, centipawn) rows from CSV and yields (tensor, target) pairs."""

    def __init__(self, csvPath: str, maxSamples: int = 50_000):
        self.samples: list[tuple[str, float]] = []

        with open(csvPath, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i > maxSamples:
                    break
                fen = row["FEN"]
                cp = float(row["Analysis"])
                self.samples.append((fen, cp))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        fen, cp = self.samples[idx]
        board = chess.Board(fen)

        # convert side-to-move score to White-perspective score
        if board.turn == chess.BLACK:
            cp = -cp

        # squash centipawns into [-1.0, 1.0] to match the model's tanh output
        # (cp / 400.0 puts a 4-pawn advantage near ~0.76)
        target = math.tanh(cp / 400.0)

        x = boardToTensor(board)
        y = torch.tensor([target], dtype=torch.float32)
        return x, y


def train(
    csvPath: str = "data/fen_analysis.csv",
    savePath: str = "checkpoints/v1Supervised.pth",
    maxSamples: int = 50_000,
    batchSize: int = 128,
    epochs: int = 5,
    lr: float = 1e-3,
):
    device = torch.device("cpu")
    print(f"Training on: {device}")

    dataset = ChessDataset(csvPath, maxSamples=maxSamples)
    loader = DataLoader(dataset, batch_size=batchSize, shuffle=True)

    model = ChessValueNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        totalLoss = 0.0

        for x, y in loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            totalLoss += loss.item() * x.size(0)

        avgLoss = totalLoss / len(dataset)
        print(f"Epoch {epoch}/{epochs} | MSE Loss: {avgLoss: .4f}")

    torch.save(model.state_dict(), savePath)
    print(f"Saved checkpoint to {savePath}")


if __name__ == "__main__":
    train()
