"""Baseline (non-ML) chess bots used as benchmarks to evaluate trained models."""

from typing import Hashable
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

# transposition table entry flags
TT_EXACT = 0
TT_LOWERBOUND = 1
TT_UPPERBOUND = 2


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

    Includes MVV-LVA move ordering and a Zobrist-keyed transposition table.

    Args:
        depth: Number of half-moves (plies) to search ahead.
        eval_fn: Function mapping a chess.Board to a float score
            (swap out for the PyTorch value network after training!!!).
    """

    def __init__(self, depth: int = 2, eval_fn=evaluateMaterial):
        self.depth = depth
        self.eval_fn = eval_fn
        self.tt: dict[
            Hashable, tuple[int, float, int]
        ] = {}  # {zobrist_key: (depth, score, flag)}

    def _scoreMove(self, board: chess.Board, move: chess.Move) -> int:
        """Heuristic score for move ordering (higher = searched first)."""
        score = 0

        if board.is_capture(move):
            if board.is_en_passant(move):
                victimVal = PIECE_VALUES[chess.PAWN]
            else:
                victim = board.piece_at(move.to_square)
                victimVal = PIECE_VALUES[victim.piece_type] if victim else 0
            attacker = board.piece_at(move.from_square)
            attackerVal = PIECE_VALUES[attacker.piece_type] if attacker else 0
            # MVV-LVA: prefer capturing high-value pieces with low-value pieces
            score += 1000 + (victimVal * 10 - attackerVal)
        if move.promotion:
            score += 900 + PIECE_VALUES.get(move.promotion, 0)
        if board.gives_check(move):
            score += 500

        return score

    def _orderedMoves(self, board: chess.Board) -> list[chess.Move]:
        moves = list(board.legal_moves)
        moves.sort(key=lambda m: self._scoreMove(board, m), reverse=True)
        return moves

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
        alphaOrig = alpha
        key = board._transposition_key()

        ttEntry = self.tt.get(key)
        if ttEntry is not None:
            ttDepth, ttVal, ttFlag = ttEntry
            if ttDepth >= depth:
                if ttFlag == TT_EXACT:
                    return ttVal
                elif ttFlag == TT_LOWERBOUND:
                    alpha = max(alpha, ttVal)
                elif ttFlag == TT_UPPERBOUND:
                    beta = min(beta, ttVal)

                if alpha >= beta:
                    return ttVal
        if depth == 0 or board.is_game_over():
            val = self.eval_fn(board)
            self.tt[key] = (depth, val, TT_EXACT)
            return val

        moves = self._orderedMoves(board)

        if maximizing:
            bestVal = float("-inf")
            for move in moves:
                board.push(move)
                val = self._minimax(board, depth - 1, alpha, beta, False)
                board.pop()
                if val > bestVal:
                    bestVal = val
                alpha = max(alpha, val)
                if beta <= alpha:
                    break
        else:
            bestVal = float("inf")
            for move in moves:
                board.push(move)
                val = self._minimax(board, depth - 1, alpha, beta, True)
                board.pop()
                if val < bestVal:
                    bestVal = val
                beta = min(beta, val)
                if beta <= alpha:
                    break

        # store result with appropriate bound flag
        if bestVal <= alphaOrig:
            flag = TT_UPPERBOUND
        elif bestVal >= beta:
            flag = TT_LOWERBOUND
        else:
            flag = TT_EXACT
        self.tt[key] = (depth, bestVal, flag)
        return bestVal

    def selectMove(self, board: chess.Board) -> chess.Move | None:
        """Returns the best legal move for the side to move, or None if game is over."""
        # keep memory bounded during sessions
        if len(self.tt) > 100_000:
            self.tt.clear()

        maximizing = board.turn == chess.WHITE
        bestMove = None
        bestVal = float("-inf") if maximizing else float("inf")
        alpha = float("-inf")
        beta = float("inf")

        for move in self._orderedMoves(board):
            board.push(move)
            val = self._minimax(
                board,
                self.depth - 1,
                float("-inf"),
                float("inf"),
                not maximizing,
            )
            board.pop()

            if maximizing:
                if val > bestVal:
                    bestVal, bestMove = val, move
                alpha = max(alpha, val)
            else:
                if val < bestVal:
                    bestVal, bestMove = val, move
                beta = min(beta, val)

        return bestMove
