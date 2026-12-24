"""Baseline (non-ML) chess bots used as benchmarks to evaluate trained models."""

import random
import chess

# we give mathematical value for pieces based in importance
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def evaluateMaterial(board: chess.Board) -> float:
    """Positive: white advantage, Negative: black advantage"""
    if board.is_checkmate():
        # side to move is the one that got checkmate'd
        return -9999.0 if board.turn == chess.WHITE else 9999.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    score = 0.0
    for piece_type, value in PIECE_VALUES.items():
        score += len(board.pieces(piece_type, chess.WHITE)) * value
        score -= len(board.pieces(piece_type, chess.BLACK)) * value
    return score


class RandomBot:
    """Picks a random legal move (sanity check baseline)"""

    def selectMove(self, board: chess.Board) -> chess.Move:
        return random.choice(list(board.legal_moves))


class MinimaxBot:
    """Searches ahead with Minimax and Alpha-Beta pruning using a pluggable evaluator.

    Args:
        depth: Number of half-moves (plies) to search ahead.
        eval_fn: Function mapping a chess.Board to a float score
            (swap out for the PyTorch value network after training!!!).
    """

    def __init__(self, depth: int = 2, eval_fn=evaluateMaterial):
        self.depth = depth
        self.eval_fn = eval_fn

    def _minimax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
    ) -> float:
        """Recursively evaluates the best achievable score for the current side.

        Alpha tracks White's best guaranteed score; beta tracks Black's.
        Branches where beta <= alpha cannot affect the final choice and are pruned.
        """
        if depth == 0 or board.is_game_over():
            return self.eval_fn(board)

        if maximizing:
            maxEval = float("-inf")
            for move in board.legal_moves:
                board.push(move)
                val = self._minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                maxEval = min(maxEval, val)
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return maxEval
        else:
            minEval = float("inf")
            for move in board.legal_moves:
                board.push(move)
                val = self._minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                minEval = min(minEval, val)
                beta = min(beta, val)
                if beta <= alpha:
                    break
            return minEval

    def selectMove(self, board: chess.Board) -> chess.Move | None:
        """Returns the best legal move for the side to move, or None if game is over."""
        maximizing = board.turn == chess.WHITE
        bestMove = None
        bestVal = float("-inf") if maximizing else float("inf")

        for move in board.legal_moves:
            board.push(move)
            val = self._minimax(
                board,
                self.depth - 1,
                float("-inf"),
                float("inf"),
                not maximizing,
            )
            board.pop()

            if (maximizing and val > bestVal) or (not maximizing and val < bestVal):
                bestVal, bestMove = val, move

        return bestMove
