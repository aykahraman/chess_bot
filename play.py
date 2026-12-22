"""
6. ADIM: MODELE KARŞI OYNA

Sen hamleni yazarsın, model cevap verir. Model her seferinde:
  1. Şimdiye kadarki bütün hamleleri numaralara çevirir       (tokenizer.py: encode)
  2. Sonraki hamle için her tokena bir puan verir             (model.py)
  3. Yasal olmayan hamlelerin puanını -sonsuz yapar           (python-chess hangi hamlelerin yasal olduğunu söyler)
  4. Puanları sıcaklığa böler ve olasılığa çevirir            (model.py: softmax)
  5. Olasılıklara göre bir hamle seçer                         (sample)

Hamleleri  e4, Nf3, O-O, exd5  gibi ya da  e2e4  gibi yazabilirsin.
Çıkmak için:  çık

Çalıştır:  python play.py
"""
import chess
import torch

from model import softmax
from test import load_model
from tokenizer import CONTEXT_LENGTH, encode
from train import BEST_PATH, pick_device
from vocab import id_to_move, move_to_id

# --- AYARLAR ---
TEMPERATURE = 0.5    # 0: hep en olası hamle | 1: modelin olasılıkları aynen | 1'den büyük: daha rastgele

# Oyun neden bitti?
ENDINGS = {
    chess.Termination.CHECKMATE: "mat",
    chess.Termination.STALEMATE: "pat",
    chess.Termination.INSUFFICIENT_MATERIAL: "mat edecek taş kalmadı",
    chess.Termination.THREEFOLD_REPETITION: "aynı pozisyon 3 kez tekrarlandı",
    chess.Termination.FIFTY_MOVES: "50 hamle kuralı",
    chess.Termination.FIVEFOLD_REPETITION: "aynı pozisyon 5 kez tekrarlandı",
    chess.Termination.SEVENTYFIVE_MOVES: "75 hamle kuralı",
}


# ---------------------------------------------------------------------------
# MODELİN HAMLESİ
# ---------------------------------------------------------------------------
def sample(probs):
    """Olasılıklara göre rastgele bir sıra numarası seçer.

    probs = [0.5, 0.3, 0.2]  ->  birikimli toplam = [0.5, 0.8, 1.0]
    0 ile 1 arasında rastgele bir sayı çek, örneğin r = 0.65.
    Birikimli toplamda r'den küçük kaç sayı var? 1 tane (0.5) -> 1. sıra seçilir.
    r 0-0.5 arasına düşerse 0., 0.5-0.8 arasına düşerse 1., 0.8-1 arasına düşerse 2. sıra.
    Yani her sıra, olasılığı kadar şansla seçilir.
    """
    cumulative = torch.cumsum(probs, dim=0)
    r = torch.rand(1, device=probs.device)
    index = int((cumulative < r).sum())
    return min(index, len(probs) - 1)        # yuvarlama hatasına karşı


@torch.no_grad()
def choose_move(model, board, moves, device):
    """Model bu pozisyonda hangi hamleyi oynar? (hamle, modelin ona verdiği olasılık)"""
    ids = encode(moves)[-CONTEXT_LENGTH:]                 # <bos> + hamleler (model en fazla 256 token görebilir)
    logits = model(torch.tensor([ids], device=device))    # (1, T, 1971)
    logits = logits[0, -1]                                # son konumun puanları: (1971,)

    # Yasal olmayan hamleleri kapat: puanları -sonsuz -> e^(-sonsuz) = 0 -> olasılıkları 0
    legal_ids = [move_to_id[m.uci()] for m in board.legal_moves]
    mask = torch.full_like(logits, float("-inf"))
    mask[legal_ids] = 0
    logits = logits + mask

    if TEMPERATURE == 0:
        index = int(logits.argmax())                      # en yüksek puanlı hamle
    else:
        index = sample(softmax(logits / TEMPERATURE))     # sıcaklık: puanları böl, sonra olasılık

    probability = float(softmax(logits)[index])           # yasal hamleler arasında modelin olasılığı (sıcaklıksız)
    return chess.Move.from_uci(id_to_move[index]), probability


# ---------------------------------------------------------------------------
# SENİN HAMLEN
# ---------------------------------------------------------------------------
def ask_move(board):
    """Hamleni sorar. Yasal bir hamle yazana kadar tekrar sorar. 'çık' yazarsan None döner."""
    while True:
        text = input("Senin hamlen: ").strip()
        if text.lower() in ("çık", "cik", "q"):
            return None
        for parse in (board.parse_san, board.parse_uci):   # önce e4/Nf3 gibi, olmazsa e2e4 gibi dene
            try:
                return parse(text)
            except ValueError:
                pass
        legal = " ".join(sorted(board.san(m) for m in board.legal_moves))
        print(f"  '{text}' yasal bir hamle değil. Yasal hamleler: {legal}")


# ---------------------------------------------------------------------------
# TAHTA VE SONUÇ
# ---------------------------------------------------------------------------
def print_board(board, flip):
    """Büyük harf beyaz, küçük harf siyah taşlar, nokta boş kare.
    K şah, Q vezir, R kale, B fil, N at, P piyon. Senin taşların hep altta."""
    rows = str(board).split("\n")              # 8 satır: 8. sıradan 1. sıraya
    ranks = list(range(8, 0, -1))
    files = "a b c d e f g h"
    if flip:                                    # siyahsan tahtayı çevir
        rows = [row[::-1] for row in reversed(rows)]
        ranks.reverse()
        files = files[::-1]
    print()
    for rank, row in zip(ranks, rows):
        print(f"  {rank}  {row}")
    print(f"\n     {files}\n")


def show_result(board):
    outcome = board.outcome(claim_draw=True)
    if outcome.winner is None:
        winner = "berabere"
    else:
        winner = "beyaz kazandı" if outcome.winner == chess.WHITE else "siyah kazandı"
    print(f"Oyun bitti: {winner} ({ENDINGS.get(outcome.termination, outcome.termination.name)})")


# ---------------------------------------------------------------------------
def main():
    device = pick_device()
    model = load_model(BEST_PATH, device)

    answer = input("Beyaz mı oynamak istersin, siyah mı? (b/s): ").strip().lower()
    my_color = chess.BLACK if answer.startswith("s") else chess.WHITE
    print(f"Sen {'beyazsın' if my_color == chess.WHITE else 'siyahsın'}. Sıcaklık: {TEMPERATURE}")

    board = chess.Board()
    moves = []                                  # oynanan hamleler, UCI ile: ["e2e4", "e7e5", ...]

    while not board.is_game_over(claim_draw=True):
        if board.turn == my_color:
            print_board(board, flip=my_color == chess.BLACK)
            move = ask_move(board)
            if move is None:
                print("Oyundan çıkıldı.")
                break
        else:
            move, probability = choose_move(model, board, moves, device)
            print(f"Model: {board.san(move)}   ({move.uci()}, modelin olasılığı %{100 * probability:.1f})")

        board.push(move)
        moves.append(move.uci())

    if board.is_game_over(claim_draw=True):
        print_board(board, flip=my_color == chess.BLACK)
        show_result(board)

    if moves:
        # Lichess'te "Analiz tahtası"na yapıştırıp inceleyebilirsin
        print("\nMaç:", chess.Board().variation_san(board.move_stack))


if __name__ == "__main__":
    main()