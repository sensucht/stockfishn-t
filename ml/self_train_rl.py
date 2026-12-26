"""RL self-play fine-tuning loop for ChessValueNet."""

import random
import chess
import torch
import torch.nn as nn
from bot.baselines import MinimaxBot
from engine.encoding import boardToTensor
from ml.model import ChessValueNet


def makeEvalfn(model: ChessValueNet, device: torch.device):
    """Wraps the live PyTorch model for use inside MinimaxBot."""

    def evaluate(board: chess.Board):
        if board.is_checkmate():
            return -9999.0 if board.turn == chess.WHITE else 9999.0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0.0

        tensor = boardToTensor(board).unsqueeze(0).to(device)
        with torch.no_grad():
            return float(model(tensor).item())

    return evaluate


def playSelf(
    bot: MinimaxBot,
    epsilon: float = 0.15,
    maxMoves: int = 100,
) -> tuple[list[torch.Tensor], float]:
    """Plays one game against itself with epsilon-greedy exploration.

    Returns:
        states: List of (12, 8, 8) board tensors visited during the game.
        outcome: +1.0 (White win), -1.0 (Black win), or 0.0 (Draw).
    """
    board = chess.Board()
    states: list[torch.Tensor] = []

    while not board.is_game_over() and board.fullmove_number <= maxMoves:
        states.append(boardToTensor(board))

        if random.random() < epsilon:
            move = random.choice(list(board.legal_moves))
        else:
            move = bot.selectMove(board)

        if move is None:
            break
        board.push(move)

    result = board.result() if board.is_game_over() else "1/2-1/2"
    if result == "1-0":
        outcome = 1.0
    elif result == "0-1":
        outcome = -1.0
    else:
        outcome = 0.0

    return states, outcome


def fineTune(
    loadPath: str = "checkpoints/v1Supervised.pth",
    savePath: str = "checkpoints/v2SelfPlay.pth",
    iterations: int = 10,
    gamesPerIt: int = 5,
    depth: int = 1,
    lr: float = 1e-4,
):
    # force CPU
    device = torch.device("cpu")

    model = ChessValueNet().to(device)
    model.load_state_dict(torch.load(loadPath, map_location=device))

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for it in range(1, iterations + 1):
        model.eval()
        bot = MinimaxBot(depth=depth, eval_fn=makeEvalfn(model, device))

        batchStates: list[torch.Tensor] = []
        batchTargets: list[float] = []
        outcomes = {1.0: 0, -1.0: 0, 0.0: 0}

        for _ in range(gamesPerIt):
            states, outcome = playSelf(bot, epsilon=0.15)
            outcomes[outcome] += 1
            batchStates.extend(states)
            batchTargets.extend([outcome] * len(states))

        # train on the batch of self-play positions collected in this iteration
        model.train()
        x = torch.stack(batchStates).to(device)
        y = torch.tensor(batchTargets, dtype=torch.float32).unsqueeze(1).to(device)

        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        print(
            f"Iter {it}/{iterations} | Positions: {len(batchStates):4d} | "
            f"W:{outcomes[1.0]} B:{outcomes[-1.0]} D:{outcomes[0.0]} | "
            f"Loss: {loss.item():.4f}"
        )

        torch.save(model.state_dict(), savePath)
        print(f"Saved fine-tuned checkpoint to {savePath}!")


if __name__ == "__main__":
    fineTune()
