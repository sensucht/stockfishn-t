const game = new Chess();
const statusEl = document.getElementById("status");
let board = null;
let waitingForBot = false;

function updateStatus(evalScore = null) {
  if (game.in_checkmate()) {
    statusEl.textContent = game.turn() === "w" ? "Checkmate — Bot wins!" : "Checkmate — You win!";
  } else if (game.in_draw()) {
    statusEl.textContent = "Draw!";
  } else {
    const turnText = game.turn() === "w" ? "Your turn (White)" : "Bot is thinking...";
    const evalText = evalScore !== null ? ` | Eval: ${evalScore}` : "";
    statusEl.textContent = turnText + evalText;
  }
}

async function makeBotMove() {
  if (game.game_over()) {
    updateStatus();
    return;
  }

  waitingForBot = true;
  updateStatus();

  const res = await fetch("/move", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fen: game.fen() }),
  });
  const data = await res.json();

  if (data.move) {
    game.move({
      from: data.move.slice(0, 2),
      to: data.move.slice(2, 4),
      promotion: data.move.length === 5 ? data.move[4] : "q",
    });
    board.position(game.fen());
  }

  waitingForBot = false;
  updateStatus(data.eval);
}

function onDragStart(source, piece) {
  if (waitingForBot || game.game_over() || piece.search(/^b/) !== -1) {
    return false;
  }
}

function onDrop(source, target) {
  const move = game.move({ from: source, to: target, promotion: "q" });
  if (move === null) return "snapback";

  window.setTimeout(makeBotMove, 150);
}

function onSnapEnd() {
  board.position(game.fen());
}

board = Chessboard("board", {
  draggable: true,
  position: "start",
  pieceTheme: "https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png",
  onDragStart,
  onDrop,
  onSnapEnd,
});

document.getElementById("resetBtn").addEventListener("click", () => {
  game.reset();
  board.start();
  waitingForBot = false;
  updateStatus();
});
