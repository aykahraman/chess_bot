"""
1. ADIM: VERİ HAZIRLAMA

Lichess'in maç arşivini (.pgn.zst) okur, iyi maçları seçer, hamleleri UCI
biçimine çevirir ve her maçı tek satır olarak kaydeder.

Kullanım:
    python prepare_data.py data\\lichess_db_standard_rated_2013-01.pgn.zst
    python prepare_data.py dosya1.pgn.zst dosya2.pgn.zst     (birden fazla ay)
Girdi örneği:

[Event "Rated Blitz game"]
[WhiteElo "1950"]
[BlackElo "1900"]
[TimeControl "300+0"]
[Termination "Normal"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 ...

Çıktı (data\\games.txt), her satır bir maç:
    e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 ...
"""
import io
import os
import sys
import time
from collections import Counter

import chess.pgn
import zstandard

# --- AYARLAR ---
MIN_ELO = 1800             # iki oyuncunun da en az bu puanda olması gerekir
MIN_DURATION_SEC = 180     # tahmini süresi bundan kısa (bullet) maçlar atılır
MIN_MOVES = 20             # iki tarafın toplam hamlesi; daha kısa maçlar atılır
MAX_GAMES = 500_000        # bu kadar maç toplanınca durur
CONTEXT_LENGTH = 256       # 2. adımdaki bağlam uzunluğu (yalnızca özette kullanılıyor)
OUTPUT_PATH = os.path.join("data", "games.txt")


# ---------------------------------------------------------------------------
# 1) Dosyayı aç
# ---------------------------------------------------------------------------
def open_pgn(path):
    """Dosyayı metin olarak açar. .zst ise tamamını açmadan, okudukça açar."""
    if path.endswith(".zst"):
        raw_file = open(path, "rb")
        # Büyük arşivler geniş bir "pencere" ile sıkıştırılabiliyor, sınırı yükseltiyoruz
        decompressor = zstandard.ZstdDecompressor(max_window_size=2**31)
        return io.TextIOWrapper(decompressor.stream_reader(raw_file), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 2) Başlıklara bakarak maçı ele
# ---------------------------------------------------------------------------
def estimated_duration(time_control):
    """'300+3' -> 300 + 40*3 = 420 sn. Lichess maç türünü bu formülle belirler."""
    if time_control in ("-", "?", ""):    # yazışmalı maç: süre sınırı yok
        return None
    base, _, increment = time_control.partition("+")
    return int(base) + 40 * int(increment or 0)


def rejection_reason(headers):
    """Başlıklara bakar. Maç atılacaksa sebebini, tutulacaksa None döndürür."""
    if "FEN" in headers or headers.get("Variant", "Standard") != "Standard":
        return "başlangıç konumu farklı"
    if headers.get("Termination", "Normal") != "Normal":
        return "tahtada bitmemiş (süre, terk)"
    try:
        lowest_elo = min(int(headers["WhiteElo"]), int(headers["BlackElo"]))
    except (KeyError, ValueError):
        return "puan bilgisi yok"
    if lowest_elo < MIN_ELO:
        return f"bir oyuncu {MIN_ELO} altı"
    try:
        duration = estimated_duration(headers.get("TimeControl", "-"))
    except ValueError:
        return "süre bilgisi okunamadı"
    if duration is not None and duration < MIN_DURATION_SEC:
        return "bullet (çok hızlı)"
    return None


# ---------------------------------------------------------------------------
# 3) Maçı oku: python-chess bu sınıfın fonksiyonlarını okurken sırayla çağırır.
#    Fonksiyon adları python-chess'in beklediği adlar, değiştirilemez.
# ---------------------------------------------------------------------------
class GameReader(chess.pgn.BaseVisitor):

    def __init__(self):
        self.headers = {}
        self.moves = []
        self.reason = None          # None = maç tutulacak

    def visit_header(self, name, value):     # her başlık satırı için
        self.headers[name] = value

    def end_headers(self):                   # başlıklar bitti
        self.reason = rejection_reason(self.headers)
        if self.reason:
            return chess.pgn.SKIP            # uygun değil: hamleleri hiç okuma

    def begin_variation(self):               # yorumlardaki alternatif hamleler
        return chess.pgn.SKIP                # yalnızca oynanan hamleleri al

    def visit_move(self, board, move):       # her hamle için
        self.moves.append(move.uci())        # SAN -> UCI: "Nf3" -> "g1f3"

    def handle_error(self, error):           # kural dışı ya da okunamayan hamle
        self.reason = "bozuk hamle"

    def result(self):
        return self


# ---------------------------------------------------------------------------
# 4) Bütün dosyaları işle, tutulan maçları yaz
# ---------------------------------------------------------------------------
def format_number(n):
    return f"{n:,}".replace(",", ".")


def percent(part, total):
    return f"%{100 * part / total:.1f}".replace(".", ",") if total else "%0"


def main(paths):
    os.makedirs("data", exist_ok=True)
    rejected = Counter()    # sebep -> kaç maç
    lengths = []            # tutulan her maçın hamle sayısı
    games_read = 0
    start_time = time.time()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:
        try:
            for path in paths:
                if len(lengths) >= MAX_GAMES:
                    break
                print(f"Okunuyor: {path}")
                with open_pgn(path) as pgn_file:
                    while len(lengths) < MAX_GAMES:
                        game = chess.pgn.read_game(pgn_file, Visitor=GameReader)
                        if game is None:                       # dosya bitti
                            break
                        games_read += 1

                        if game.reason is None and len(game.moves) < MIN_MOVES:
                            game.reason = f"{MIN_MOVES} hamleden kısa"

                        if game.reason:
                            rejected[game.reason] += 1
                        else:
                            output_file.write(" ".join(game.moves) + "\n")
                            lengths.append(len(game.moves))

                        if games_read % 50_000 == 0:
                            speed = games_read / (time.time() - start_time)
                            print(f"  okunan {format_number(games_read)}  tutulan {format_number(len(lengths))}"
                                  f"  ({format_number(round(speed))} maç/sn)")
        except KeyboardInterrupt:
            print("\nDurduruldu. O ana kadar toplanan maçlar kaydedildi.")

    # --- ÖZET ---
    kept = len(lengths)
    print("\n--- ÖZET ---")
    print(f"Okunan maç   : {format_number(games_read)}")
    print(f"Tutulan maç  : {format_number(kept)} ({percent(kept, games_read)})")
    print("Atılan maçlar:")
    for reason, count in rejected.most_common():
        print(f"  {reason:<30}: {format_number(count):>9} ({percent(count, games_read)})")
    if kept:
        too_long = sum(n > CONTEXT_LENGTH for n in lengths)
        print(f"Hamle sayısı : ortalama {sum(lengths) / kept:.0f}, en uzun {max(lengths)}")
        print(f"{CONTEXT_LENGTH} hamleden uzun maç: {percent(too_long, kept)} (2. adımda kesilecek)")
        print(f"Toplam hamle : {format_number(sum(lengths))}")
    print(f"Süre         : {time.time() - start_time:.0f} sn")
    print(f"Kaydedildi   : {OUTPUT_PATH}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Kullanım: python prepare_data.py <dosya.pgn.zst> [başka dosyalar...]")
    main(sys.argv[1:])