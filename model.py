"""
3. ADIM: MODEL

Bütün matematik elle yazılıyor. PyTorch'tan yalnızca temel işlemleri kullanıyoruz:
toplama, çarpma, matris çarpımı (@), exp, sqrt, ortalama, satır seçme.
Hazır katmanlar (nn.Linear, nn.Embedding, nn.LayerNorm, softmax, gelu...) YOK.

Parça 1: embedding
"""
import torch
import torch.nn as nn

from tokenizer import CONTEXT_LENGTH
from vocab import VOCAB


# ---------------------------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------------------------
class Config:
    vocab_size = len(VOCAB)            # 1971: sözlükteki token sayısı
    context_length = CONTEXT_LENGTH    # 256: modelin görebildiği en fazla token
    d_model = 256                      # her tokenın vektör uzunluğu
    n_layers = 6                       # blok sayısı (sonraki parçalarda)
    n_heads = 8                        # dikkat başlığı sayısı (sonraki parçalarda)
    init_std = 0.02                    # başlangıçtaki rastgele sayıların yayılımı


def random_table(rows, cols, std):
    """Yardımcı araç: rows x cols boyutunda, ortalaması 0 ve yayılımı std olan
    rastgele sayılardan öğrenilecek bir tablo üretir. Bütün tablolar bununla kurulacak.

    nn.Parameter: PyTorch'a "bu sayılar öğrenilecek" diyen etiket.
    """
    return nn.Parameter(torch.randn(rows, cols) * std)


# ---------------------------------------------------------------------------
# MATEMATİK FONKSİYONLARI
# ---------------------------------------------------------------------------
def embedding(ids, token_embedding, position_embedding):
    """Token numaralarını vektörlere çevirir:  x_t = E[id_t] + P[t]

    ids                : (maç sayısı, token sayısı)
    token_embedding    : E, (sözlük boyutu, d_model)
    position_embedding : P, (bağlam uzunluğu, d_model)
    çıktı              : (maç sayısı, token sayısı, d_model)
    """
    n_tokens = ids.shape[1]
    token_vectors = token_embedding[ids]                # E[id_t]: her token kendi satırını alır
    position_vectors = position_embedding[:n_tokens]    # P[t]: konum 0, 1, 2, ... satırları
    return token_vectors + position_vectors             # ikisini topla


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
class ChessModel(nn.Module):

    def __init__(self, config):
        """Modelin öğrenilecek tablolarını (parametrelerini) oluşturur."""
        super().__init__()
        self.config = config
        # E: token embedding tablosu, 1971 x 256, her token için bir satır
        self.token_embedding = random_table(config.vocab_size, config.d_model, config.init_std)
        # P: konum embedding tablosu, 256 x 256, her konum için bir satır
        self.position_embedding = random_table(config.context_length, config.d_model, config.init_std)

    def forward(self, ids):
        """Verinin modelin içinden geçişi. Şimdilik yalnızca embedding.

        ids  : (maç sayısı, token sayısı)
        çıktı: (maç sayısı, token sayısı, d_model)
        """
        x = embedding(ids, self.token_embedding, self.position_embedding)
        return x


# ---------------------------------------------------------------------------
# DENEME: python model.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from tokenizer import encode

    config = Config()
    model = ChessModel(config)

    ids = torch.tensor([encode("e2e4 e7e5")])   # tek maç: <bos> e2e4 e7e5
    x = model(ids)

    print("Giren       :", ids.tolist())
    print("Giren boyut :", tuple(ids.shape), "-> 1 maç, 3 token")
    print("Çıkan boyut :", tuple(x.shape), "-> 1 maç, 3 token, her token için 256 sayı")
    print("\ne2e4'ün vektörü (ilk 5 sayı):", [round(v, 3) for v in x[0, 1, :5].tolist()])

    # Satır seçmek = one-hot vektörle matris çarpımı. İkisi aynı sonucu vermeli.
    one_hot = torch.zeros(3, config.vocab_size)
    one_hot[torch.arange(3), ids[0]] = 1                          # her satırda tek bir 1
    same = torch.allclose(one_hot @ model.token_embedding, model.token_embedding[ids[0]])
    print("one-hot @ E, satır seçmeyle aynı mı:", same)

    print("Parametre sayısı:", f"{sum(p.numel() for p in model.parameters()):,}".replace(",", "."))