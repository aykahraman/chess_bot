"""
5. ADIM: TEST

Eğitilmiş modeli (checkpoints/best.pt) hiç görmediği maçlarda sınar.

  1. Örnek tahminler : birkaç pozisyonda modelin en olası 5 hamlesi ve olasılıkları
  2. Test kaybı      : eğitimdeki kayıpla aynı ölçü, bu sefer hiç kullanılmamış maçlarda
  3. Doğruluk        : modelin 1. tahmini, maçta gerçekten oynanan hamle mi?
  4. Yasal hamle     : modelin 1. tahmini o pozisyonda kurallara uygun mu?

Hamle sayarken beyazın ve siyahın her hamlesi ayrı sayılır (e2e4 1., e7e5 2. hamle).

Çalıştır:  python test.py   (eğitim bittikten sonra)
"""
import math

import chess
import numpy as np
import torch

from model import ChessModel, Config, cross_entropy, softmax
from tokenizer import EOS_ID, PAD_ID, VAL_PATH, encode
from train import BEST_PATH, EVAL_GAMES, make_batch, pick_device
from vocab import id_to_move

# --- AYARLAR ---
TEST_GAMES = 1000        # kaç maçla test edilecek
TOP_K = 5                # "gerçek hamle modelin ilk 5 tahmini arasında mı?"
BATCH_SIZE = 32          # modele aynı anda verilen maç sayısı

# Oyunun bölümleri: (ad, ilk hamle, son hamle)
PHASES = [
    ("açılış    (1-20. hamle)", 1, 20),
    ("orta oyun (21-60. hamle)", 21, 60),
    ("geç oyun  (61+. hamle)", 61, 256),
]

# Örnek pozisyonlar: bu hamlelerden sonra model ne oynar?
EXAMPLES = [
    [],                                               # başlangıç pozisyonu
    ["e2e4"],                                         # 1. e4
    ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],         # İspanyol açılışı
    ["e2e4", "d7d5", "e4d5"],                         # İskandinav: piyon geri alınmalı
]


# ---------------------------------------------------------------------------
# MODELİ YÜKLE
# ---------------------------------------------------------------------------
def load_model(path, device):
    """Kaydedilen tabloları boş bir modelin içine koyar."""
    saved = torch.load(path, map_location=device)
    model = ChessModel(Config()).to(device)          # rastgele tablolarla yeni model
    model.load_state_dict(saved["model"])            # tabloları kaydedilenlerle değiştir
    print(f"Model: {path} (adım {saved['step']}, doğrulama kaybı {saved['best_val']:.3f})")
    return model


# ---------------------------------------------------------------------------
# 1. ÖRNEK TAHMİNLER
# ---------------------------------------------------------------------------
@torch.no_grad()
def next_move_probabilities(model, moves, device):
    """Verilen hamlelerden sonra sözlükteki her tokenın olasılığı: (1971,)"""
    ids = torch.tensor([encode(moves)], device=device)     # (1, T): <bos> + hamleler
    logits = model(ids)                                    # (1, T, 1971)
    return softmax(logits[0, -1])                          # son konumun puanları -> olasılık


def to_san(board, move):
    """e2e4 -> e4 gibi, insanların kullandığı yazım. Yasal değilse None."""
    if move.startswith("<"):                               # <pad>, <bos>, <eos> hamle değil
        return None
    move = chess.Move.from_uci(move)
    return board.san(move) if board.is_legal(move) else None


def show_examples(model, device):
    print("\n1) ÖRNEK TAHMİNLER")
    for moves in EXAMPLES:
        board = chess.Board()
        history = board.variation_san([chess.Move.from_uci(m) for m in moves]) or "başlangıç"
        for m in moves:
            board.push_uci(m)                              # pozisyonu kur

        probs = next_move_probabilities(model, moves, device)
        top = torch.topk(probs, TOP_K)                     # en büyük 5 olasılık
        print(f"\n  {history}  ->")
        for p, i in zip(top.values, top.indices):
            move = id_to_move[int(i)]
            san = to_san(board, move) or "YASAL DEĞİL"
            print(f"     {move:<7} {san:<12} {percent(float(p), 1):>6}")


# ---------------------------------------------------------------------------
# 2-4. TEST MAÇLARI
# ---------------------------------------------------------------------------
def is_legal(board, token_id):
    """Token o pozisyonda kurallara uygun bir hamle mi?"""
    move = id_to_move[int(token_id)]
    if move.startswith("<"):                               # özel tokenlar hamle değil
        return False
    return board.is_legal(chess.Move.from_uci(move))


def phase_index(move_number):
    for i, (_, first, last) in enumerate(PHASES):
        if first <= move_number <= last:
            return i


@torch.no_grad()
def test_games(model, games, device):
    """Her maçı hamle hamle oynatır, her pozisyonda modelin tahminini gerçek hamleyle karşılaştırır."""
    # Her bölüm için sayaçlar
    scores = [{"total": 0, "correct": 0, "in_top_k": 0, "legal": 0, "random": 0.0} for _ in PHASES]
    losses = []

    for start in range(0, len(games), BATCH_SIZE):
        x, y = make_batch(games[start:start + BATCH_SIZE], device)
        logits = model(x)                                              # (maç, T, 1971)
        losses.append(cross_entropy(logits, y).item())

        # En yüksek puanlı 5 token. Softmax sırayı değiştirmediği için puanlara bakmak yeterli.
        top = torch.topk(logits, TOP_K, dim=-1).indices.cpu().numpy()  # (maç, T, 5)
        y = y.cpu().numpy()                                            # (maç, T)

        for g in range(len(y)):                       # her maç
            board = chess.Board()                     # başlangıç pozisyonu
            for t in range(y.shape[1]):               # her hamle
                target = y[g, t]                      # gerçekte oynanan hamle
                if target in (EOS_ID, PAD_ID):        # maç bitti
                    break
                guess = top[g, t, 0]                  # modelin 1. tahmini

                s = scores[phase_index(t + 1)]
                s["total"] += 1
                s["correct"] += int(guess == target)
                s["in_top_k"] += int(target in top[g, t])
                s["legal"] += int(is_legal(board, guess))
                s["random"] += 1 / board.legal_moves.count()   # rastgele yasal hamle seçen biri

                board.push_uci(id_to_move[int(target)])        # gerçek hamleyi oyna, sonraki pozisyona geç

    return sum(losses) / len(losses), scores


def percent(a, b):
    """percent(1, 4) -> %25.0"""
    return f"%{100 * a / b:.1f}"


def show_results(loss, scores, n_games):
    print(f"\n2) TEST KAYBI ({n_games} maç)")
    print(f"   {loss:.3f}   (e^kayıp ≈ {math.exp(loss):.1f} hamle arasında kararsız gibi)")

    print("\n3-4) DOĞRULUK VE YASAL HAMLE")
    top_label = "ilk 5'te"
    print(f"   {'':<25} {'tahmin':>7} {'doğru':>7} {top_label:>8} {'yasal':>7} {'rastgele':>9}")

    total = {"total": 0, "correct": 0, "in_top_k": 0, "legal": 0, "random": 0.0}
    for (name, _, _), s in zip(PHASES, scores):
        if s["total"] == 0:
            continue
        for k in total:
            total[k] += s[k]
        print(f"   {name:<25} {s['total']:7d} {percent(s['correct'], s['total']):>7} "
              f"{percent(s['in_top_k'], s['total']):>8} {percent(s['legal'], s['total']):>7} "
              f"{percent(s['random'], s['total']):>9}")
    print(f"   {'toplam':<25} {total['total']:7d} {percent(total['correct'], total['total']):>7} "
          f"{percent(total['in_top_k'], total['total']):>8} {percent(total['legal'], total['total']):>7} "
          f"{percent(total['random'], total['total']):>9}")

    print("\n   doğru    : modelin 1. tahmini gerçekte oynanan hamle")
    print("   ilk 5'te : gerçek hamle modelin ilk 5 tahmini arasında")
    print("   yasal    : modelin 1. tahmini kurallara uygun")
    print("   rastgele : yasal hamlelerden rastgele seçen birinin doğru bilme ihtimali")


# ---------------------------------------------------------------------------
def main():
    device = pick_device()
    model = load_model(BEST_PATH, device)

    show_examples(model, device)

    # İlk EVAL_GAMES maç eğitimde best.pt'yi seçmek için kullanıldı.
    # Adil test için ondan sonraki, hiç kullanılmamış maçları al.
    val_data = np.load(VAL_PATH)
    games = val_data[EVAL_GAMES:EVAL_GAMES + TEST_GAMES]
    loss, scores = test_games(model, games, device)
    show_results(loss, scores, len(games))


if __name__ == "__main__":
    main()