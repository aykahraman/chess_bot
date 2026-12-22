"""
2. ADIM: TOKENIZER

1. kısım: encode / decode, yani hamleler ile numaralar arasındaki çevirmen.
   Başka dosyalar bunları  from tokenizer import encode, decode  diye kullanır.

2. kısım: "python tokenizer.py" ile çalışınca data/games.txt'teki bütün maçları
   numaralara çevirir, eğitim ve doğrulama diye ayırır, .npy dosyası olarak kaydeder.
"""
import os
import time

import numpy as np

from vocab import BOS, EOS, PAD, id_to_move, move_to_id

PAD_ID = move_to_id[PAD]   # 0: boşluk
BOS_ID = move_to_id[BOS]   # 1: maç başladı
EOS_ID = move_to_id[EOS]   # 2: maç bitti

# --- AYARLAR ---
CONTEXT_LENGTH = 256                 # modelin aynı anda gördüğü token sayısı
ROW_LENGTH = CONTEXT_LENGTH + 1      # +1: eğitimde girdi ile hedef bir token kaydırılacak
VAL_FRACTION = 0.05                  # doğrulamaya ayrılan pay (%5)
SEED = 42                            # karıştırma her çalıştırmada aynı çıksın diye

GAMES_PATH = os.path.join("data", "games.txt")
TRAIN_PATH = os.path.join("data", "train.npy")
VAL_PATH = os.path.join("data", "val.npy")


# ---------------------------------------------------------------------------
# 1. KISIM: ÇEVİRMEN
# ---------------------------------------------------------------------------
def encode(moves, add_bos=True, add_eos=False):
    """Hamleleri numaralara çevirir.

    encode("e2e4 e7e5")                    -> [1, 1034, 1209]
    encode(["e2e4", "e7e5"], add_eos=True) -> [1, 1034, 1209, 2]
    """
    if isinstance(moves, str):
        moves = moves.split()          # bölme kuralı: hamleler boşlukla ayrılmış

    ids = []
    for move in moves:
        if move not in move_to_id:
            raise ValueError(f"Sözlükte olmayan hamle: {move!r}")
        ids.append(move_to_id[move])

    if add_bos:
        ids = [BOS_ID] + ids           # model ilk hamleyi tahmin edebilsin diye
    if add_eos:
        ids = ids + [EOS_ID]           # maçın bittiğini öğrensin diye
    return ids


def decode(ids):
    """Numaraları hamlelere çevirir. Özel tokenlar da olduğu gibi çıkar.

    decode([1, 1034, 1209]) -> ["<bos>", "e2e4", "e7e5"]
    """
    return [id_to_move[int(i)] for i in ids]


# ---------------------------------------------------------------------------
# 2. KISIM: BÜTÜN MAÇLARI ÇEVİR VE KAYDET
# ---------------------------------------------------------------------------
def build_table(path):
    """Her satırı bir maç olan tablo kurar: <bos> hamleler <eos>, kalanı <pad>."""
    with open(path, encoding="utf-8") as f:
        n_games = sum(1 for _ in f)                  # önce kaç maç olduğunu say

    # Baştan <pad> (0) ile dolu tablo: satır = maç, sütun = token sırası
    table = np.full((n_games, ROW_LENGTH), PAD_ID, dtype=np.uint16)

    n_cut = 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            ids = encode(line, add_eos=True)
            if len(ids) > ROW_LENGTH:
                ids = ids[:ROW_LENGTH]               # uzun maçı kes; <eos> düşer, maç burada bitmedi
                n_cut += 1
            table[i, :len(ids)] = ids                # maçı satırın başına yaz
    return table, n_cut


def split(table):
    """Maçları karıştırır, %95 eğitim ve %5 doğrulama diye ayırır."""
    rng = np.random.default_rng(SEED)
    rng.shuffle(table)                               # satırların sırasını karıştır (yerinde)
    n_val = int(len(table) * VAL_FRACTION)
    return table[n_val:], table[:n_val]              # (eğitim, doğrulama)


def format_number(n):
    return f"{n:,}".replace(",", ".")


def megabytes(array):
    return f"{array.nbytes / 1024**2:.0f} MB"


if __name__ == "__main__":
    start_time = time.time()

    print(f"Okunuyor: {GAMES_PATH}")
    table, n_cut = build_table(GAMES_PATH)
    train, val = split(table)

    np.save(TRAIN_PATH, train)
    np.save(VAL_PATH, val)

    # --- ÖZET ---
    real_tokens = int((table != PAD_ID).sum())
    print("\n--- ÖZET ---")
    print(f"Maç sayısı      : {format_number(len(table))}")
    print(f"Kesilen maç     : {format_number(n_cut)} ({CONTEXT_LENGTH} tokeni aşanlar)")
    print(f"Eğitim          : {format_number(len(train))} maç, tablo {train.shape}, {megabytes(train)}")
    print(f"Doğrulama       : {format_number(len(val))} maç, tablo {val.shape}, {megabytes(val)}")
    print(f"Gerçek token    : {format_number(real_tokens)} (tablonun %{100 * real_tokens / table.size:.0f}'i, kalanı <pad>)")

    example = train[0]
    length = int((example != PAD_ID).sum())
    print(f"\nÖrnek satır (ilk 8 token): {example[:8].tolist()}")
    print(f"Hamle olarak             : {decode(example[:8])}")
    print(f"Bu maçta {length} token var, sonraki {ROW_LENGTH - length} hücre <pad>")
    print(f"\nSüre: {time.time() - start_time:.0f} sn")
    print(f"Kaydedildi: {TRAIN_PATH}, {VAL_PATH}")