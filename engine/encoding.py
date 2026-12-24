import chess
import torch

# maps each piece (type, color) to a channel index inside 0..11
PIECE_TO_CHANNEL = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


def boardToTensor(board: chess.Board) -> torch.Tensor:
    """Converts a python-chess Board into a (12, 8, 8) float32 sensor"""
    tensor = torch.zeros((12, 8, 8), dtype=torch.float32)

    for square, piece in board.piece_map().items():
        channel = PIECE_TO_CHANNEL[(piece.piece_type, piece.color)]
        row = chess.square_rank(square)  # 0 (rank 1) to 8 (rank 8)
        col = chess.square_file(square)  # 0 (file a) to 7 (file h)
        tensor[channel, row, col] = 1.0

    return tensor
