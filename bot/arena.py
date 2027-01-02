"""Headless match runner for benchmarking chess bots against each other."""

import random
import time
import chess
from bot.baselines import MinimaxBot
from bot.ml_agent import makennEvaluator


def playGame(whiteBot, blackBot, randomOpeningPlies: int = 2, maxMoves: int = 150):
    """Plays a single game and returns the PGN result ('1-0', '0-1', or '1/2-1/2') along with move times for black and white.

    Games exceeding maxMoves are adjudicated as draws to avoid infinite shuffling
    between weak bots.
    """
    board = chess.Board()

    # adds a couple of random opening plies so the dumb ahh bots don't replay the exact same game
    for _ in range(randomOpeningPlies):
        if board.is_game_over():
            break
        board.push(random.choice(list(board.legal_moves)))

    timesWhite, timesBlack = [], []

    while not board.is_game_over() and board.fullmove_number <= maxMoves:
        bot = whiteBot if board.turn == chess.WHITE else blackBot
        start = time.perf_counter()
        move = bot.selectMove(board)
        elapsed = time.perf_counter() - start

        if board.turn == chess.WHITE:
            timesWhite.append(elapsed)
        elif board.turn == chess.BLACK:
            timesBlack.append(elapsed)

        if move is None:
            break
        board.push(move)

    result = board.result(claim_draw=True) if board.is_game_over() else "1/2-1/2"
    return result, timesWhite, timesBlack


def runMatch(nameA: str, botA, nameB: str, botB, games: int = 10):
    """Plays `games` games between A and B, swapping colors every game."""
    winsA = winsB = draws = 0
    allTimesA, allTimesB = [], []

    print(f"==={nameA} vs {nameB} ({games} game) ===")
    for i in range(games):
        aIsWhite = i % 2 == 0
        whiteBot, blackBot = (botA, botB) if aIsWhite else (botB, botA)

        result, tW, tB = playGame(whiteBot, blackBot, randomOpeningPlies=2)

        if aIsWhite:
            allTimesA.extend(tW)
            allTimesB.extend(tB)
            if result == "1-0":
                winsA += 1
            elif result == "0-1":
                winsB += 1
            else:
                draws += 1
        else:
            allTimesA.extend(tB)
            allTimesB.extend(tW)
            if result == "1-0":
                winsB += 1
            elif result == "0-1":
                winsA += 1
            else:
                draws += 1

        side = "W" if aIsWhite else "B"
        print(f"  Game {i + 1:2d} ({nameA}={side}): {result} ")

    avgA = sum(allTimesA) / len(allTimesA) if allTimesA else 0.0
    avgB = sum(allTimesB) / len(allTimesB) if allTimesB else 0.0
    scoreA = (winsA + 0.5 * draws) / games * 100

    print(f"\nResults: {nameA} {winsA}W - {draws}D - {winsB}L ({scoreA:.1f}% score)")
    print(f"Avg move time -> {nameA}: {avgA:.3f}s | {nameB}: {avgB:.3f}s\n")


if __name__ == "__main__":
    random.seed(42)

    v1D2 = MinimaxBot(depth=2, eval_fn=makennEvaluator("checkpoints/v1Supervised.pth"))
    v1D3 = MinimaxBot(depth=3, eval_fn=makennEvaluator("checkpoints/v1Supervised.pth"))

    runMatch("v1_D3", v1D3, "v1_D2", v1D2, games=6)
