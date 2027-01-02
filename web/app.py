"""FastAPI backend serving the 2D chess UI and the trained RL bot."""

import chess
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from bot.baselines import MinimaxBot
from bot.ml_agent import makennEvaluator

app = FastAPI(title="Stockfishn't API")

# load trained RL checkpoints before startup
nnEval = makennEvaluator(
    "checkpoints/v1Supervised.pth"
)  # v1 is currently better (probs due to small sample size and depth) than v2, so we keep this up as the default
bot = MinimaxBot(depth=4, eval_fn=nnEval)

app.mount("/static", StaticFiles(directory="web/static"), name="static")


class MoveRequest(BaseModel):
    fen: str


@app.get("/")
def serveIndex():
    return FileResponse("web/static/index.html")


@app.post("/move")
def getBotMove(req: MoveRequest):
    board = chess.Board(req.fen)
    if board.is_game_over():
        return {"move": None, "eval": nnEval(board), "game_over": True}

    # Score every legal move with nnEval (1-ply lookahead)
    scored_moves = []
    for m in board.legal_moves:
        board.push(m)
        scored_moves.append((m.uci(), nnEval(board)))
        board.pop()

    # Black wants the LOWEST eval if nnEval is from White's perspective;
    # change reverse=False if nnEval is from the side-to-move perspective.
    scored_moves.sort(key=lambda x: x[1], reverse=board.turn == chess.WHITE)
    print(f"Top 3 raw evals ({'White' if board.turn else 'Black'} to move):")
    for uci, score in scored_moves[:3]:
        print(f"  {uci}: {score:.4f}")

    move = bot.selectMove(board)
    if move is None:
        return {"move": None, "eval": nnEval(board), "game_over": True}

    print(f"Minimax chose: {move.uci()}\n")
    board.push(move)
    return {
        "move": move.uci(),
        "eval": round(nnEval(board), 3),
        "game_over": board.is_game_over(),
    }
