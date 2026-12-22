"""
Sözlük: satrançta yazılabilecek bütün UCI hamleleri + özel tokenlar.

Hamleler kurallardan üretiliyor, elle yazılmıyor:
  - vezir gibi (düz ya da çapraz) hamleler : 1456
  - at gibi hamleler                       :  336
  - terfiler (22 hamle x 4 taş x 2 renk)   :  176
  Toplam                                   : 1968 hamle + 3 özel token = 1971
"""
FILES = "abcdefgh"   # sütunlar
RANKS = "12345678"   # sıralar

QUEEN_DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
KNIGHT_DIRECTIONS = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
PROMOTION_PIECES = "qrbn"   # vezir, kale, fil, at


def square_name(file, rank):
    """(4, 1) -> 'e2'"""
    return FILES[file] + RANKS[rank]


def on_board(file, rank):
    return 0 <= file < 8 and 0 <= rank < 8


def all_moves():
    moves = set()

    for file in range(8):
        for rank in range(8):
            start = square_name(file, rank)

            # Vezir gibi: düz ya da çapraz, 1-7 kare
            for d_file, d_rank in QUEEN_DIRECTIONS:
                for step in range(1, 8):
                    f, r = file + d_file * step, rank + d_rank * step
                    if not on_board(f, r):
                        break
                    moves.add(start + square_name(f, r))

            # At gibi
            for d_file, d_rank in KNIGHT_DIRECTIONS:
                f, r = file + d_file, rank + d_rank
                if on_board(f, r):
                    moves.add(start + square_name(f, r))

    # Terfiler: beyaz 7. sıradan 8.'ye, siyah 2. sıradan 1.'ye (düz ya da çapraz alarak)
    for from_rank, to_rank in [(6, 7), (1, 0)]:
        for file in range(8):
            for d_file in (-1, 0, 1):
                if 0 <= file + d_file < 8:
                    for piece in PROMOTION_PIECES:
                        moves.add(square_name(file, from_rank) + square_name(file + d_file, to_rank) + piece)

    return sorted(moves)


PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"   # boşluk, maç başladı, maç bitti
SPECIAL_TOKENS = [PAD, BOS, EOS]

VOCAB = SPECIAL_TOKENS + all_moves()
move_to_id = {move: i for i, move in enumerate(VOCAB)}
id_to_move = {i: move for i, move in enumerate(VOCAB)}


if __name__ == "__main__":
    print("Hamle sayısı :", len(VOCAB) - len(SPECIAL_TOKENS))
    print("Sözlük boyutu:", len(VOCAB))
    for move in [PAD, BOS, EOS, "a1h8", "e2e4", "d7d5", "g1f3", "e1g1", "e7e8q", "b2a1n"]:
        print(f"{move_to_id[move]:5d}  {move}")