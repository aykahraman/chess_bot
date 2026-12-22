"""
4. ADIM: EĞİTİM

Her adımda:
  1. batch    : eğitim verisinden rastgele maçlar al
  2. ileri    : model tahmin eder, kayıp hesaplanır          (bizim matematiğimiz, model.py)
  3. geri     : her ağırlığın gradyanı bulunur               (PyTorch: loss.backward())
  4. kırp     : aşırı büyük gradyanlar küçültülür             (bizim, optimizer.py)
  5. güncelle : AdamW ağırlıkları değiştirir                  (bizim, optimizer.py)

Ara ara doğrulama kaybı ölçülür ve model diske kaydedilir.
Ctrl + C ile durdurursan o ana kadarki model kaydedilir. Tekrar çalıştırınca kaldığı yerden devam eder.

Çalıştır:  python train.py
"""
import math
import os
import time

import numpy as np
import torch

from model import ChessModel, Config, cross_entropy
from optimizer import AdamW, clip_gradients, learning_rate
from tokenizer import PAD_ID, TRAIN_PATH, VAL_PATH

# --- AYARLAR ---
BATCH_SIZE = 32          # bir adımda kaç maç ("out of memory" alırsan 16 yap)
MAX_STEPS = 20_000       # toplam adım (32 x 20.000 = 640.000 maç, verinin yaklaşık 1,5 katı)
MAX_LR = 1e-3            # en yüksek öğrenme oranı
MIN_LR = 1e-4            # sondaki öğrenme oranı
WARMUP_STEPS = 300       # ısınma adımı
WEIGHT_DECAY = 0.1       # AdamW'nin λ'sı
GRAD_CLIP = 1.0          # gradyanların toplam büyüklüğü bunu aşarsa kırpılır
LOG_EVERY = 100          # kaç adımda bir ekrana yaz
EVAL_EVERY = 500         # kaç adımda bir doğrulama kaybını ölç ve kaydet
EVAL_GAMES = 2048        # doğrulama için kullanılacak maç sayısı (her seferinde aynı maçlar)
SEED = 1337

CHECKPOINT_DIR = "checkpoints"
LAST_PATH = os.path.join(CHECKPOINT_DIR, "last.pt")   # en son durum (devam etmek için)
BEST_PATH = os.path.join(CHECKPOINT_DIR, "best.pt")   # doğrulama kaybı en düşük olan model


# ---------------------------------------------------------------------------
# EKRAN KARTI
# ---------------------------------------------------------------------------
def pick_device():
    """RX 7600S'i adından bulur. Ekran kartı yoksa işlemciyi kullanır."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            if "RX" in torch.cuda.get_device_name(i):
                return torch.device(f"cuda:{i}")
        return torch.device("cuda:0")
    print("UYARI: ekran kartı bulunamadı, işlemci kullanılacak (çok yavaş)")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# VERİ
# ---------------------------------------------------------------------------
def make_batch(rows, device):
    """Tablodan seçilen maç satırlarını girdi ve hedefe çevirir.

    rows : (maç sayısı, 257), sonu <pad> dolu satırlar
    x    : her satırın son tokenı hariç hepsi        (girdi)
    y    : her satırın ilk tokenı hariç hepsi        (hedef: bir token kaydırılmış)
    En uzun maçtan sonraki boş sütunlar atılır, ekran kartı boşuna hesap yapmasın.
    """
    rows = torch.from_numpy(rows.astype(np.int64))
    length = int((rows != PAD_ID).sum(dim=1).max())
    rows = rows[:, :length]
    x, y = rows[:, :-1], rows[:, 1:]
    return x.to(device), y.to(device)


def random_batch(data, rng, device):
    """Eğitim verisinden rastgele BATCH_SIZE maç."""
    indices = rng.integers(0, len(data), size=BATCH_SIZE)
    return make_batch(data[indices], device)


@torch.no_grad()
def evaluate(model, val_data, device):
    """Doğrulama kaybı: modelin hiç görmediği maçlardaki ortalama kayıp."""
    losses = []
    for start in range(0, min(EVAL_GAMES, len(val_data)), BATCH_SIZE):
        x, y = make_batch(val_data[start:start + BATCH_SIZE], device)
        losses.append(cross_entropy(model(x), y).item())
    return sum(losses) / len(losses)


# ---------------------------------------------------------------------------
# KAYDETME
# ---------------------------------------------------------------------------
def config_dict():
    return {k: v for k, v in vars(Config).items() if not k.startswith("_")}


def save(path, model, optimizer, step, best_val):
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    torch.save({
        "model": model.state_dict(),          # bütün tablolar (5,3 milyon sayı)
        "optimizer": optimizer.state(),       # AdamW'nin m, v ve t'si
        "step": step,
        "best_val": best_val,
        "config": config_dict(),
    }, path)


def format_number(n):
    return f"{n:,}".replace(",", ".")


def format_time(seconds):
    minutes = int(seconds // 60)
    return f"{minutes // 60} sa {minutes % 60} dk" if minutes >= 60 else f"{minutes} dk {int(seconds % 60)} sn"


# ---------------------------------------------------------------------------
# EĞİTİM
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = pick_device()
    print("Cihaz:", device, torch.cuda.get_device_name(device) if device.type == "cuda" else "")

    train_data = np.load(TRAIN_PATH)
    val_data = np.load(VAL_PATH)
    print(f"Eğitim: {format_number(len(train_data))} maç, doğrulama: {format_number(len(val_data))} maç")

    model = ChessModel(Config()).to(device)
    optimizer = AdamW(model.parameters(), weight_decay=WEIGHT_DECAY)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parametre: {format_number(n_params)}")

    start_step, best_val = 0, float("inf")
    if os.path.exists(LAST_PATH):
        saved = torch.load(LAST_PATH, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state(saved["optimizer"])
        start_step, best_val = saved["step"], saved["best_val"]
        print(f"Kaldığı yerden devam: adım {start_step}, en iyi doğrulama kaybı {best_val:.3f}")
    else:
        print(f"Başlangıç doğrulama kaybı: {evaluate(model, val_data, device):.3f} (beklenen ≈ {math.log(Config.vocab_size):.2f})")

    print(f"\n{'adım':>6} {'kayıp':>7} {'öğr.oranı':>10} {'grad':>6} {'ms/adım':>8}   kalan süre")
    step = start_step
    recent_losses = []
    t0 = time.time()
    try:
        for step in range(start_step, MAX_STEPS):
            lr = learning_rate(step, MAX_LR, MIN_LR, WARMUP_STEPS, MAX_STEPS)

            x, y = random_batch(train_data, rng, device)          # 1. batch
            loss = cross_entropy(model(x), y)                     # 2. ileri geçiş ve kayıp
            optimizer.zero_grad()
            loss.backward()                                       # 3. geri yayılım: gradyanlar
            grad_norm = clip_gradients(optimizer.params, GRAD_CLIP)   # 4. kırp
            optimizer.step(lr)                                    # 5. AdamW ile güncelle

            recent_losses.append(loss.item())
            if (step + 1) % LOG_EVERY == 0:
                ms = (time.time() - t0) / LOG_EVERY * 1000
                remaining = (MAX_STEPS - step - 1) * ms / 1000
                avg = sum(recent_losses) / len(recent_losses)
                print(f"{step + 1:6d} {avg:7.3f} {lr:10.6f} {grad_norm:6.2f} {ms:8.0f}   {format_time(remaining)}")
                recent_losses, t0 = [], time.time()

            if (step + 1) % EVAL_EVERY == 0 or step + 1 == MAX_STEPS:
                val = evaluate(model, val_data, device)
                note = ""
                if val < best_val:
                    best_val = val
                    save(BEST_PATH, model, optimizer, step + 1, best_val)
                    note = "  <- en iyi, kaydedildi"
                save(LAST_PATH, model, optimizer, step + 1, best_val)
                print(f"       doğrulama kaybı: {val:.3f}{note}")
                t0 = time.time()

    except KeyboardInterrupt:
        save(LAST_PATH, model, optimizer, step, best_val)
        print(f"\nDurduruldu. Adım {step} kaydedildi: {LAST_PATH}. Tekrar çalıştırınca devam eder.")
        return

    print(f"\nEğitim bitti. En iyi doğrulama kaybı: {best_val:.3f}")
    print(f"Model: {BEST_PATH}")


if __name__ == "__main__":
    main()