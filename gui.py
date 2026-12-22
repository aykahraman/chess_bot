"""
ARAYÜZ: MODELE KARŞI TARAYICIDA OYNA

Bu dosya bilgisayarında küçük bir web sunucusu çalıştırır:
  - Tarayıcı tahtayı gösterir (gui.html). Taşına tıklarsın, sonra gideceği kareye tıklarsın.
  - Her hamleden sonra tarayıcı o ana kadarki bütün hamleleri bu sunucuya gönderir.
  - Sunucu modeli ekran kartında çalıştırır, modelin hamlesini ve en olası 5 hamlesini geri yollar.

Kurulum:   pip install flask
Çalıştır:  python gui.py      (tarayıcı kendiliğinden açılır, açılmazsa: http://127.0.0.1:5000)
Kapatmak:  terminalde Ctrl + C
"""
import os
import threading
import webbrowser

import chess
import torch
from flask import Flask, abort, jsonify, request, send_file

from model import softmax
from play import ENDINGS, sample
from test import load_model
from tokenizer import CONTEXT_LENGTH, encode
from train import BEST_PATH, pick_device
from vocab import id_to_move, move_to_id

PORT = 5000
TOP_MOVES = 5            # arayüzde gösterilecek "modelin düşündüğü" hamle sayısı
HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui.html")

app = Flask(__name__)
device = pick_device()
model = load_model(BEST_PATH, device)


# ---------------------------------------------------------------------------
# MODELİN HAMLESİ (play.py'deki choose_move ile aynı, ek olarak ilk 5 hamleyi de döndürür)
# ---------------------------------------------------------------------------
@torch.no_grad()
def think(board, moves, temperature):
    ids = encode(moves)[-CONTEXT_LENGTH:]                     # <bos> + hamleler
    logits = model(torch.tensor([ids], device=device))[0, -1] # son konumun puanları: (1971,)

    legal_ids = [move_to_id[m.uci()] for m in board.legal_moves]
    # Maskeden önce: model olasılığın ne kadarını yasal OLMAYAN hamlelere vermiş?
    illegal_share = 1 - float(softmax(logits)[legal_ids].sum())

    mask = torch.full_like(logits, float("-inf"))             # yasal olmayanlar: -sonsuz
    mask[legal_ids] = 0
    logits = logits + mask
    probs = softmax(logits)                                   # yasal hamleler arasında olasılıklar

    if temperature == 0:
        index = int(logits.argmax())
    else:
        index = sample(softmax(logits / temperature))

    top = torch.topk(probs, min(TOP_MOVES, len(legal_ids)))
    thoughts = []
    for p, i in zip(top.values, top.indices):
        uci = id_to_move[int(i)]
        thoughts.append({"uci": uci, "san": board.san(chess.Move.from_uci(uci)), "p": float(p)})

    move = chess.Move.from_uci(id_to_move[index])
    return {
        "uci": move.uci(),
        "san": board.san(move),
        "p": float(probs[index]),
        "thoughts": thoughts,
        "illegal_share": illegal_share,
    }


# ---------------------------------------------------------------------------
# TAHTAYI TARAYICININ ANLAYACAĞI ŞEKLE ÇEVİR
# ---------------------------------------------------------------------------
def result_text(board):
    outcome = board.outcome(claim_draw=True)
    if outcome.winner is None:
        winner = "Berabere"
    else:
        winner = "Beyaz kazandı" if outcome.winner == chess.WHITE else "Siyah kazandı"
    return f"{winner} ({ENDINGS.get(outcome.termination, outcome.termination.name)})"


def describe(board):
    """Tarayıcının tahtayı çizmesi için gereken her şey."""
    san, replay = [], chess.Board()
    for move in board.move_stack:                 # hamleleri e4, Nf3 gibi yazıya çevir
        san.append(replay.san(move))
        replay.push(move)

    game_over = board.is_game_over(claim_draw=True)
    return {
        "moves": [m.uci() for m in board.move_stack],                         # ["e2e4", "e7e5", ...]
        "san": san,                                                           # ["e4", "e5", ...]
        "pieces": {chess.square_name(sq): p.symbol()                          # {"e1": "K", "e8": "k", ...}
                   for sq, p in board.piece_map().items()},
        "legal": [m.uci() for m in board.legal_moves],                        # şu an yapılabilecek hamleler
        "turn": "w" if board.turn == chess.WHITE else "b",
        "check": chess.square_name(board.king(board.turn)) if board.is_check() else None,
        "game_over": game_over,
        "result": result_text(board) if game_over else None,
    }


# ---------------------------------------------------------------------------
# SUNUCU
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return send_file(HTML_PATH)


@app.post("/api/position")
def position():
    """Tarayıcı gönderir: {"moves": [...], "model_moves": true/false, "temperature": 0.5}
    Sunucu tahtayı bu hamlelerle baştan kurar, istenirse modele bir hamle yaptırır."""
    data = request.get_json()
    board = chess.Board()
    for uci in data["moves"]:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            abort(400, f"Geçersiz hamle: {uci}")
        if not board.is_legal(move):
            abort(400, f"Yasal olmayan hamle: {uci}")
        board.push(move)

    answer = {"model": None}
    if data.get("model_moves") and not board.is_game_over(claim_draw=True):
        temperature = float(data.get("temperature", 0.5))
        answer["model"] = think(board, [m.uci() for m in board.move_stack], temperature)
        board.push_uci(answer["model"]["uci"])

    answer.update(describe(board))
    return jsonify(answer)


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    print(f"\nArayüz: {url}   (kapatmak için Ctrl + C)\n")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()   # 1 sn sonra tarayıcıyı aç
    app.run(host="127.0.0.1", port=PORT)
