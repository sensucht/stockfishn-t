"""Wraps a trained ChessValueNet checkpoint as an eval_fn for MinimaxBot."""

import chess
import torch
from engine.encoding import boardToTensor
from ml.model import ChessValueNet


def makennEvaluator(
    checkpointPath: str = "checkpoints/v1Supervised.pth",
    device: str = "cpu",
):
    """Loads a saved model and returns a function mapping chess.Board -> float."""
    model = ChessValueNet().to(device)
    model.load_state_dict(torch.load(checkpointPath, map_location=device))
    model.eval()  # disables training-only behavior

    def evaluate(board: chess.Board) -> float:
        if board.is_checkmate():
            return -9999.0 if board.turn == chess.WHITE else 9999.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0

        # add batch dimensions (12, 8, 8) - > (1, 12, 8, 8)
        tensor = boardToTensor(board).unsqueeze(0).to(device)

        with torch.no_grad():
            return float(model(tensor).item())

    return evaluate
