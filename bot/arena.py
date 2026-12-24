"""Headless match runner for benchmarking chess bots against each other."""

import chess
from bot.baselines import MinimaxBot, RandomBot


def playGame(whiteBot, blackBot, maxMoves: int = 150) -> str:
    """Plays a single game and returns the PGN result ('1-0', '0-1', or '1/2-1/2').

    Games exceeding maxMoves are adjudicated as draws to avoid infinite shuffling
    between weak bots.
    """
    board = chess.Board()
    while not board.is_game_over() and board.fullmove_number <= maxMoves:
        bot = whiteBot if board.turn == chess.WHITE else blackBot
        move = bot.selectMove(board)
        board.push(move)

        if board.is_game_over():
            return board.result()  # "1-0", "0-1", or "1/2-1/2"
    return "1/2-1/2"


if __name__ == "__main__":
    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    white = MinimaxBot(depth=2)
    black = RandomBot()

    for _ in range(10):
        res = playGame(white, black)
        results[res] += 1
    print("Minimax(White) vs Random(Black):", results)
