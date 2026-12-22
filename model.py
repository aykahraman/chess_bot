"""
3. ADIM: MODEL

Bütün matematik elle yazılıyor. PyTorch'tan yalnızca temel işlemleri kullanıyoruz:
toplama, çarpma, matris çarpımı (@), exp, sqrt, ortalama, satır seçme.
Hazır katmanlar (nn.Linear, nn.Embedding, nn.LayerNorm, softmax, gelu...) YOK.

Parça 1: embedding
Parça 2: linear ve softmax
Parça 3: tek başlık dikkat
Parça 4: çok başlık dikkat
Parça 5: layer_norm ve gelu
Parça 6: MLP
Parça 7: blok
Parça 8: modelin tamamı
Parça 9: kayıp (cross-entropy) ve kontrol
"""
import math

import torch
import torch.nn as nn

from tokenizer import CONTEXT_LENGTH, PAD_ID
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


def zeros_vector(n):
    """n tane 0'dan oluşan, öğrenilecek bir vektör. Bias'lar ve β böyle başlar."""
    return nn.Parameter(torch.zeros(n))


def ones_vector(n):
    """n tane 1'den oluşan, öğrenilecek bir vektör. LayerNorm'un γ'sı böyle başlar."""
    return nn.Parameter(torch.ones(n))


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


def linear(x, W, b):
    """Katman:  y = x @ W + b

    Her çıktı sayısı, girdilerin ağırlıklı toplamı artı bir sabit (bias).
    x : (..., d_giriş)     W : (d_giriş, d_çıkış)     b : (d_çıkış)
    çıktı: (..., d_çıkış)
    """
    return x @ W + b


def softmax(z):
    """Puanları olasılığa çevirir (her satır ayrı, son boyut boyunca):

        p_i = e^(z_i) / (e^(z_1) + e^(z_2) + ... )

    Çıkan sayıların hepsi 0 ile 1 arasında ve her satırın toplamı 1.
    """
    z = z - z.max(dim=-1, keepdim=True).values    # en büyüğü çıkar: sonuç değişmez, taşma olmaz
    e = torch.exp(z)                              # e^z: hepsi pozitif olur
    return e / e.sum(dim=-1, keepdim=True)        # toplama böl: toplam 1 olur


def attention_head(q, k, v):
    """Tek başlık dikkat. Her token kendinden önceki tokenlara bakıp bilgi toplar.

    q, k, v : (..., token sayısı, d_h)   soru, anahtar, değer
    çıktı   : (..., token sayısı, d_h)   her token için toplanan bilgi
    weights : (..., token sayısı, token sayısı)   kim kime ne kadar baktı

    1. puanlar   : S = q @ kᵀ / √d_h
    2. maske     : gelecekteki tokenların puanı −∞
    3. ağırlıklar: A = softmax(S)
    4. çıktı     : A @ v
    """
    d_h = q.shape[-1]
    n_tokens = q.shape[-2]

    # 1. Puanlar: her tokenın sorusu, her tokenın anahtarıyla nokta çarpılır
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_h)        # (..., T, T)

    # 2. Maske: köşegenin üstü (gelecek) True olan bir tablo, oraları −∞ yap
    future = torch.triu(torch.ones(n_tokens, n_tokens, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))

    # 3. Ağırlıklar: her satırı olasılığa çevir (−∞ olanlar 0 olur)
    weights = softmax(scores)

    # 4. Çıktı: değerlerin ağırlıklı toplamı
    return weights @ v, weights


def multi_head_attention(x, W_Q, b_Q, W_K, b_K, W_V, b_V, W_O, b_O, n_heads):
    """Çok başlık dikkat: tek başlık dikkati n_heads kez, aynı anda yapar.

    x                : (maç sayısı, token sayısı, d)
    W_Q, W_K, W_V, W_O : (d, d)     b_Q, b_K, b_V, b_O : (d)
    çıktı            : (maç sayısı, token sayısı, d)

    1. Q, K, V   : her token kendi vektöründen soru, anahtar, değer üretir
    2. böl       : d sayıyı n_heads parçaya ayır (256 = 8 x 32)
    3. dikkat    : her başlık kendi parçasıyla tek başlık dikkat yapar
    4. birleştir : başlıkların çıktılarını yan yana koy (8 x 32 = 256)
    5. karıştır  : W_O ile başlıkların bulduklarını birbirine kat
    """
    n_games, n_tokens, d = x.shape
    d_h = d // n_heads                                   # başlık boyutu: 256 / 8 = 32

    # 1. Q, K, V
    q = linear(x, W_Q, b_Q)                              # (maç, T, d)
    k = linear(x, W_K, b_K)
    v = linear(x, W_V, b_V)

    # 2. Böl: son boyuttaki d sayıyı (n_heads x d_h) yap, başlık boyutunu öne al
    def split_heads(t):
        t = t.view(n_games, n_tokens, n_heads, d_h)      # (maç, T, başlık, d_h)
        return t.transpose(1, 2)                         # (maç, başlık, T, d_h)
    q, k, v = split_heads(q), split_heads(k), split_heads(v)

    # 3. Her başlık kendi dikkatini yapar, hepsi aynı anda
    out, _ = attention_head(q, k, v)                     # (maç, başlık, T, d_h)

    # 4. Birleştir: başlık boyutunu geri al, n_heads x d_h sayıyı yan yana koy
    out = out.transpose(1, 2).reshape(n_games, n_tokens, d)   # (maç, T, d)

    # 5. Karıştır
    return linear(out, W_O, b_O)


def layer_norm(x, gamma, beta, eps=1e-5):
    """Her tokenın vektörünü aynı ölçeğe getirir (son boyut boyunca, her token ayrı).

    μ  = ortalama(x)
    σ² = ortalama((x − μ)²)          varyans: yayılımın karesi
    x̂  = (x − μ) / √(σ² + ε)         ortalama 0, yayılım 1
    y  = γ · x̂ + β                   öğrenilen ölçek (γ) ve kayma (β)

    x : (..., d)     gamma, beta : (d)     çıktı : (..., d)
    ε : sıfıra bölmeyi önleyen çok küçük bir sayı
    """
    mean = x.mean(dim=-1, keepdim=True)                     # μ
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)      # σ²
    x_hat = (x - mean) / torch.sqrt(var + eps)              # x̂
    return gamma * x_hat + beta                             # y


def gelu(x):
    """GELU(x) = x · Φ(x)

    Φ(x): normal dağılımdan gelen rastgele bir sayının x'ten küçük olma olasılığı.
          Φ(x) = 0.5 · (1 + erf(x / √2))     (erf: "hata fonksiyonu", bilinen bir matematik fonksiyonu)

    Büyük pozitif x neredeyse tamamen geçer (Φ ≈ 1), büyük negatif x neredeyse hiç geçmez (Φ ≈ 0).
    """
    phi = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))       # Φ(x)
    return x * phi


def mlp(x, W1, b1, W2, b2):
    """Her tokenın vektörünü kendi başına işler (tokenlar arasında bilgi alışverişi yok).

    h = GELU(x @ W1 + b1)     genişlet ve bük   (..., d)   -> (..., 4d)
    y = h @ W2 + b2           geri daralt       (..., 4d)  -> (..., d)

    W1 : (d, 4d)   b1 : (4d)   W2 : (4d, d)   b2 : (d)
    """
    h = gelu(linear(x, W1, b1))
    return linear(h, W2, b2)


def cross_entropy(logits, targets, ignore_id=PAD_ID):
    """Kayıp: modelin ne kadar yanıldığını ölçen tek bir sayı.

    Her konum için:  kayıp = −log(p_doğru)
        p_doğru: modelin DOĞRU tokena verdiği olasılık (softmax'tan)
    <pad> hedefleri sayılmaz, kalan konumların kaybının ortalaması alınır.

    logits  : (..., V)   modelin puanları
    targets : (...)      doğru tokenların numaraları
    """
    # log(softmax(z)) = z − log(e^z1 + e^z2 + ...)   (en büyüğü çıkarmak yine taşmayı önler)
    z = logits - logits.max(dim=-1, keepdim=True).values
    log_probs = z - torch.log(torch.exp(z).sum(dim=-1, keepdim=True))       # (..., V)

    # Her konumda doğru tokenın log olasılığını seç (embedding'deki satır seçme gibi)
    correct = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)      # (...)

    # <pad> olmayan konumların ortalaması
    real = targets != ignore_id
    return -(correct * real).sum() / real.sum()


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """Bir Transformer bloğu. Kendi öğrenilecek tablolarını saklar, matematik fonksiyonlarını çağırır.

    x = x + dikkat(layer_norm₁(x))
    x = x + mlp(layer_norm₂(x))
    """

    def __init__(self, config):
        super().__init__()
        d, std = config.d_model, config.init_std
        self.n_heads = config.n_heads

        # LayerNorm 1 (dikkatten önce): γ, β
        self.ln1_gamma, self.ln1_beta = ones_vector(d), zeros_vector(d)

        # Çok başlık dikkat: W_Q, W_K, W_V, W_O ve bias'ları
        self.W_Q, self.b_Q = random_table(d, d, std), zeros_vector(d)
        self.W_K, self.b_K = random_table(d, d, std), zeros_vector(d)
        self.W_V, self.b_V = random_table(d, d, std), zeros_vector(d)
        self.W_O, self.b_O = random_table(d, d, std), zeros_vector(d)

        # LayerNorm 2 (MLP'den önce): γ, β
        self.ln2_gamma, self.ln2_beta = ones_vector(d), zeros_vector(d)

        # MLP: 256 -> 1024 -> 256
        self.W1, self.b1 = random_table(d, 4 * d, std), zeros_vector(4 * d)
        self.W2, self.b2 = random_table(4 * d, d, std), zeros_vector(d)

    def forward(self, x):
        """x: (maç sayısı, token sayısı, d) -> aynı boyut"""
        # 1. Dikkat: tokenlar geçmişten bilgi toplar, sonuç x'in üstüne EKLENİR
        a = layer_norm(x, self.ln1_gamma, self.ln1_beta)
        x = x + multi_head_attention(a, self.W_Q, self.b_Q, self.W_K, self.b_K,
                                     self.W_V, self.b_V, self.W_O, self.b_O, self.n_heads)

        # 2. MLP: her token kendi başına işlenir, sonuç x'in üstüne EKLENİR
        b = layer_norm(x, self.ln2_gamma, self.ln2_beta)
        x = x + mlp(b, self.W1, self.b1, self.W2, self.b2)
        return x


class ChessModel(nn.Module):
    """Satranç modelinin tamamı.

    token numaraları
      -> embedding                 (maç, T)        -> (maç, T, 256)
      -> 6 blok                    (maç, T, 256)   -> (maç, T, 256)
      -> son layer_norm            (maç, T, 256)   -> (maç, T, 256)
      -> çıkış: x @ Eᵀ             (maç, T, 256)   -> (maç, T, 1971)   her konumda her hamleye bir puan
    """

    def __init__(self, config):
        """Modelin öğrenilecek bütün tablolarını oluşturur."""
        super().__init__()
        self.config = config
        d = config.d_model
        # E: token embedding tablosu, 1971 x 256 (çıkışta da kullanılacak)
        self.token_embedding = random_table(config.vocab_size, d, config.init_std)
        # P: konum embedding tablosu, 256 x 256
        self.position_embedding = random_table(config.context_length, d, config.init_std)
        # 6 blok, her birinin kendi tabloları var
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        # Son LayerNorm: γ, β
        self.final_gamma, self.final_beta = ones_vector(d), zeros_vector(d)

    def forward(self, ids):
        """ids   : token numaraları, (maç sayısı, token sayısı)
        çıktı : logitler (puanlar), (maç sayısı, token sayısı, 1971)

        t. konumun puanları, (t+1). konuma hangi tokenın geleceğinin tahmini.
        """
        n_tokens = ids.shape[1]
        if n_tokens > self.config.context_length:
            raise ValueError(f"En fazla {self.config.context_length} token verilebilir, {n_tokens} verildi")

        x = embedding(ids, self.token_embedding, self.position_embedding)   # (maç, T, 256)
        for block in self.blocks:                                          # 6 kez
            x = block(x)                                                   # (maç, T, 256)
        x = layer_norm(x, self.final_gamma, self.final_beta)              # (maç, T, 256)

        # Çıkış: son vektörü her hamlenin embedding'iyle nokta çarp (ne kadar benziyor?)
        logits = x @ self.token_embedding.T                                # (maç, T, 1971)
        return logits


# ---------------------------------------------------------------------------
# DENEME: python model.py
# ---------------------------------------------------------------------------
def demo_embedding():
    from tokenizer import encode

    config = Config()
    model = ChessModel(config)

    ids = torch.tensor([encode("e2e4 e7e5")])   # tek maç: <bos> e2e4 e7e5
    x = embedding(ids, model.token_embedding, model.position_embedding)

    print("=== EMBEDDING ===")
    print("Giren       :", ids.tolist())
    print("Giren boyut :", tuple(ids.shape), "-> 1 maç, 3 token")
    print("Çıkan boyut :", tuple(x.shape), "-> 1 maç, 3 token, her token için 256 sayı")
    print("e2e4'ün vektörü (ilk 5 sayı):", [round(v, 3) for v in x[0, 1, :5].tolist()])

    # Satır seçmek = one-hot vektörle matris çarpımı. İkisi aynı sonucu vermeli.
    one_hot = torch.zeros(3, config.vocab_size)
    one_hot[torch.arange(3), ids[0]] = 1                          # her satırda tek bir 1
    same = torch.allclose(one_hot @ model.token_embedding, model.token_embedding[ids[0]])
    print("one-hot @ E, satır seçmeyle aynı mı:", same)
    n_params = model.token_embedding.numel() + model.position_embedding.numel()
    print("Parametre sayısı (E + P):", f"{n_params:,}".replace(",", "."))


def demo_linear():
    print("\n=== LINEAR ===")
    # Küçük örnek: embedding'den çıkan 3 token, her biri 4 sayı
    x = torch.tensor([[0.5, 0.2, 0.2, 0.1],     # <bos>, 0. sıra
                      [1.0, 0.0, 0.6, 0.1],     # e2e4,  1. sıra
                      [0.2, 1.1, 0.1, 0.7]])    # e7e5,  2. sıra
    # W: 4 x 2, her sütun bir çıktının ağırlıkları
    W = torch.tensor([[0.5, -1.0],
                      [2.0, 0.3],
                      [1.0, 0.5],
                      [-2.0, 1.0]])
    b = torch.tensor([0.1, 0.0])                # her çıktının sabiti
    y = linear(x, W, b)

    print("Giren boyut:", tuple(x.shape), "-> 3 token, 4 sayı")
    print("Çıkan boyut:", tuple(y.shape), "-> 3 token, 2 sayı")
    for name, row_in, row_out in zip(["<bos>", "e2e4", "e7e5"], x, y):
        print(f"  {name:<5}: {[round(v, 2) for v in row_in.tolist()]} -> {[round(v, 2) for v in row_out.tolist()]}")

    # e2e4'ün 1. çıktısını elle hesapla: ağırlıklı toplam + sabit
    by_hand = 1.0 * 0.5 + 0.0 * 2.0 + 0.6 * 1.0 + 0.1 * (-2.0) + 0.1
    print("e2e4, 1. çıktı elle:", round(by_hand, 2), "| linear:", round(y[1, 0].item(), 2))


def demo_softmax():
    print("\n=== SOFTMAX ===")
    z = torch.tensor([2.0, 1.5, 0.5])
    p = softmax(z)
    print("puanlar      :", z.tolist())
    print("olasılıklar  :", [round(v, 3) for v in p.tolist()])
    print("toplam       :", round(p.sum().item(), 6))
    print("PyTorch'un hazır softmax'ıyla aynı mı:", torch.allclose(p, torch.softmax(z, dim=-1)))

    big = torch.tensor([1000.0, 999.0])
    naive = torch.exp(big) / torch.exp(big).sum()  # en büyüğü çıkarmadan
    print("çok büyük puanlar  :", big.tolist())
    print("en büyüğü çıkarmadan:", naive.tolist(), "<- e^1000 hesaplanamıyor")
    print("bizim softmax      :", [round(v, 3) for v in softmax(big).tolist()])


def demo_attention():
    print("\n=== TEK BAŞLIK DİKKAT ===")
    # 3 token, her başlık 2 sayı. Modelde bunlar linear ile hesaplanacak:
    # q = linear(x, W_Q, b_Q), k = linear(x, W_K, b_K), v = linear(x, W_V, b_V)
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # soru
    k = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])   # anahtar
    v = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])   # değer
    out, weights = attention_head(q, k, v)

    def show(name, table):
        print(name)
        for row in table:
            print("   ", [round(x, 2) for x in row.tolist()])

    show("Q:", q)
    show("K:", k)
    show("V:", v)
    show("1. puanlar S = Q @ Kᵀ / √2:", q @ k.T / math.sqrt(2))
    show("3. ağırlıklar (maske + softmax), her satır bir token:", weights)
    show("4. çıktı = ağırlıklar @ V:", out)

    # Gerçek boyutta kontrol: 1 maç, 5 token, başlık boyutu 32
    q, k, v = torch.randn(3, 1, 5, 32).unbind(0)
    out, weights = attention_head(q, k, v)
    print("Gerçek boyut: çıktı", tuple(out.shape), "| ağırlık", tuple(weights.shape))
    print("Gelecekteki ağırlıkların hepsi 0 mı:", bool((weights[0].triu(diagonal=1) == 0).all()))
    print("Her satırın toplamı 1 mi:", torch.allclose(weights.sum(-1), torch.ones(1, 5)))


def demo_multi_head():
    print("\n=== ÇOK BAŞLIK DİKKAT ===")
    # Küçük örnek: embedding'deki 3 token, her biri 4 sayı, 2 başlık (her başlık 2 sayı)
    x = torch.tensor([[[0.5, 0.2, 0.2, 0.1],     # <bos>
                       [1.0, 0.0, 0.6, 0.1],     # e2e4
                       [0.2, 1.1, 0.1, 0.7]]])   # e7e5
    I, zero = torch.eye(4), torch.zeros(4)       # birim matris: x @ I = x (sayılar değişmesin diye)
    out = multi_head_attention(x, I, zero, I, zero, I, zero, I, zero, n_heads=2)

    # Aynı şeyi elle yap: 1. başlık ilk 2 sayıyı, 2. başlık son 2 sayıyı kullanır
    part1, part2 = x[0, :, :2], x[0, :, 2:]
    out1, w1 = attention_head(part1, part1, part1)
    out2, w2 = attention_head(part2, part2, part2)

    def show(name, table):
        print(name)
        for row in table:
            print("   ", [round(val, 2) for val in row.tolist()])

    show("1. başlığın gördüğü (ilk 2 sayı):", part1)
    show("2. başlığın gördüğü (son 2 sayı):", part2)
    show("1. başlığın ağırlıkları:", w1)
    show("2. başlığın ağırlıkları:", w2)
    show("Birleşmiş çıktı (1. başlık | 2. başlık):", out[0])
    same = torch.allclose(out[0], torch.cat([out1, out2], dim=-1))
    print("Elle hesapla aynı mı:", same)

    # Gerçek boyutta: 1 maç, 3 token, d = 256, 8 başlık
    d, std = 256, 0.02
    tables = [torch.randn(d, d) * std if i % 2 == 0 else torch.zeros(d) for i in range(8)]
    x = torch.randn(1, 3, d)
    out = multi_head_attention(x, *tables, n_heads=8)
    n_params = sum(t.numel() for t in tables)
    print("Gerçek boyut: giren", tuple(x.shape), "-> çıkan", tuple(out.shape))
    print("Parametre (W_Q, W_K, W_V, W_O ve bias'lar):", f"{n_params:,}".replace(",", "."))


def demo_layer_norm():
    print("\n=== LAYER NORM ===")
    gamma, beta = torch.ones(4), torch.zeros(4)     # başlangıç değerleri: ölçek 1, kayma 0
    for x in (torch.tensor([2.0, 4.0, 6.0, 8.0]), torch.tensor([200.0, 400.0, 600.0, 800.0])):
        y = layer_norm(x, gamma, beta)
        print(f"giren {x.tolist()}")
        print(f"   ortalama {x.mean().item():g}, yayılım {x.std(unbiased=False).item():.2f}")
        print(f"   çıkan {[round(v, 2) for v in y.tolist()]}  (ortalama {y.mean().item():.1f}, yayılım {y.std(unbiased=False).item():.2f})")

    x = torch.tensor([2.0, 4.0, 6.0, 8.0])
    y = layer_norm(x, torch.full((4,), 2.0), torch.full((4,), 1.0))
    print("γ = 2, β = 1 olursa:", [round(v, 2) for v in y.tolist()], "<- önce 2 ile çarp, sonra 1 ekle")
    builtin = torch.nn.functional.layer_norm(x, (4,))
    print("PyTorch'un hazır layer_norm'uyla aynı mı:", torch.allclose(layer_norm(x, gamma, beta), builtin))


def demo_gelu():
    print("\n=== GELU ===")
    x = torch.tensor([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])
    phi = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
    print(f"{'x':>6} {'Φ(x)':>7} {'GELU':>7} {'ReLU':>6}")
    for xi, pi, gi in zip(x.tolist(), phi.tolist(), gelu(x).tolist()):
        print(f"{xi:6.1f} {pi:7.3f} {gi:7.3f} {max(0.0, xi):6.1f}")
    builtin = torch.nn.functional.gelu(x)
    print("PyTorch'un hazır gelu'suyla aynı mı:", torch.allclose(gelu(x), builtin, atol=1e-6))


def demo_mlp():
    print("\n=== MLP ===")
    # Küçük örnek: e2e4'ün 4 sayısı -> 3 sayıya genişlet ve bük -> 4 sayıya geri daralt
    x = torch.tensor([1.0, 0.0, 0.6, 0.1])
    W1 = torch.tensor([[1.0, -1.0, 0.5],
                       [0.0, 1.0, 0.0],
                       [1.0, 0.0, -2.0],
                       [0.0, 2.0, 1.0]])
    W2 = torch.tensor([[1.0, 0.0, 0.5, 0.0],
                       [0.0, 1.0, 0.0, 1.0],
                       [1.0, 1.0, 0.0, 0.0]])
    b1, b2 = torch.zeros(3), torch.zeros(4)

    step1 = linear(x, W1, b1)
    step2 = gelu(step1)
    step3 = linear(step2, W2, b2)
    r = lambda t: [round(v, 3) for v in t.tolist()]
    print("giren            :", r(x))
    print("1. x @ W1 + b1   :", r(step1), "<- 3 sayı")
    print("2. GELU          :", r(step2), "<- pozitif çoğunlukla geçti, negatifler küçüldü")
    print("3. h @ W2 + b2   :", r(step3), "<- yine 4 sayı")
    print("mlp() ile aynı mı:", torch.allclose(step3, mlp(x, W1, b1, W2, b2)))

    # Gerçek boyutta: 256 -> 1024 -> 256
    d, std = 256, 0.02
    W1, b1 = torch.randn(d, 4 * d) * std, torch.zeros(4 * d)
    W2, b2 = torch.randn(4 * d, d) * std, torch.zeros(d)
    x = torch.randn(1, 3, d)
    out = mlp(x, W1, b1, W2, b2)
    print("Gerçek boyut: giren", tuple(x.shape), "-> içeride", tuple(linear(x, W1, b1).shape), "-> çıkan", tuple(out.shape))

    # Her token kendi başına işleniyor mu? Tokenları tek tek verip karşılaştır.
    one_by_one = torch.stack([mlp(x[:, t], W1, b1, W2, b2) for t in range(3)], dim=1)
    print("Tokenları tek tek işlemekle aynı mı:", torch.allclose(out, one_by_one, atol=1e-6))
    n_params = sum(t.numel() for t in (W1, b1, W2, b2))
    print("Parametre (W1, b1, W2, b2):", f"{n_params:,}".replace(",", "."))


def demo_block():
    print("\n=== BLOK ===")
    torch.manual_seed(0)
    block = Block(Config())
    x = torch.randn(1, 3, 256)            # 1 maç, 3 token, 256 sayı
    out = block(x)

    print("Giren boyut:", tuple(x.shape), "-> çıkan boyut:", tuple(out.shape))
    change = (out - x).abs().mean().item()
    print(f"Giren sayıların ortalama büyüklüğü: {x.abs().mean().item():.3f}")
    print(f"Bloğun eklediği değişiklik        : {change:.3f}  <- başta ağırlıklar küçük, değişiklik de küçük")

    # Gelecek etkiliyor mu? Son tokenı değiştir, önceki tokenların çıktısı aynı kalmalı.
    x2 = x.clone()
    x2[:, 2] = torch.randn(256)
    out2 = block(x2)
    print("Son token değişince önceki 2 tokenın çıktısı aynı mı:", torch.allclose(out[:, :2], out2[:, :2]))
    print("Son tokenın kendi çıktısı değişti mi              :", not torch.allclose(out[:, 2], out2[:, 2]))

    n_params = sum(p.numel() for p in block.parameters())
    print("Bloğun parametre sayısı:", f"{n_params:,}".replace(",", "."))
    for name, p in block.named_parameters():
        shape = " x ".join(str(n) for n in p.shape)
        count = f"{p.numel():,}".replace(",", ".")
        print(f"   {name:<10} {shape:<12} {count:>8}")


def demo_model():
    print("\n=== MODELİN TAMAMI ===")
    from tokenizer import decode, encode
    torch.manual_seed(0)
    model = ChessModel(Config())

    ids = torch.tensor([encode("e2e4 e7e5")])    # <bos> e2e4 e7e5
    logits = model(ids)
    print("Giren       :", ids.tolist(), "->", tuple(ids.shape))
    print("Çıkan logit :", tuple(logits.shape), "-> 3 konum, her konumda 1971 hamleye bir puan")

    # Son konum: <bos> e2e4 e7e5'ten sonra beyazın 2. hamlesi ne olur?
    probs = softmax(logits[0, -1])
    top = probs.topk(5)
    print("Beyazın 2. hamlesi için en yüksek 5 olasılık (eğitilmemiş model):")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"   {decode([i])[0]:<6} %{100 * p:.3f}")
    print(f"Hepsi eşit olsaydı her biri: %{100 / 1971:.3f}   <- model henüz hiçbir şey bilmiyor")

    def count(params):
        return f"{sum(p.numel() for p in params):,}".replace(",", ".")
    print("Parametreler:")
    print("   token embedding (E):", count([model.token_embedding]))
    print("   konum embedding (P):", count([model.position_embedding]))
    print("   6 blok             :", count(model.blocks.parameters()))
    print("   son layer_norm     :", count([model.final_gamma, model.final_beta]))
    print("   TOPLAM             :", count(model.parameters()))


def demo_loss():
    print("\n=== KAYIP (CROSS-ENTROPY) ===")
    print("−log(p): doğru tokena verilen olasılığa göre ceza")
    for p, label in ((1.0, "1"), (0.9, "0.9"), (0.5, "0.5"), (0.1, "0.1"), (1 / 1971, "1/1971"), (0.0001, "0.0001")):
        print(f"   p = {label:<7} -> kayıp {max(0.0, -math.log(p)):.2f}")

    import os
    import numpy as np
    from tokenizer import TRAIN_PATH, decode
    if not os.path.exists(TRAIN_PATH):
        print(f"{TRAIN_PATH} bulunamadı, önce tokenizer.py'yi çalıştır")
        return

    torch.manual_seed(0)
    model = ChessModel(Config())

    # Eğitim verisinden 8 maç al, en uzun maçtan sonraki boş sütunları at
    rows = torch.from_numpy(np.load(TRAIN_PATH)[:8].astype(np.int64))   # numaralar tam sayı olmalı
    length = int((rows != PAD_ID).sum(dim=1).max())
    rows = rows[:, :length]
    x, y = rows[:, :-1], rows[:, 1:]          # girdi ve bir token kaydırılmış hedef
    print(f"\n8 maç: girdi {tuple(x.shape)}, hedef {tuple(y.shape)}")

    with torch.no_grad():                     # yalnızca hesap, eğitim yok
        logits = model(x)
        loss = cross_entropy(logits, y)

    # İlk maçın ilk 4 konumu: model doğru cevaba ne olasılık verdi?
    probs = softmax(logits[0])
    print("1. maçın ilk 4 konumu:")
    for t in range(4):
        target = y[0, t].item()
        p = probs[t, target].item()
        print(f"   gördüğü son token {decode([x[0, t]])[0]:<6} doğru cevap {decode([target])[0]:<6}"
              f" p = %{100 * p:.3f}  kayıp {-math.log(p):.2f}")

    real = (y != PAD_ID).sum().item()
    print(f"Kayba katılan konum: {real} (geri kalan {y.numel() - real} konum <pad>, sayılmadı)")
    print(f"Ortalama kayıp     : {loss.item():.3f}")
    print(f"Beklenen (ln 1971) : {math.log(1971):.3f}")
    builtin = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=PAD_ID)
    print("PyTorch'un hazır cross_entropy'siyle aynı mı:", torch.allclose(loss, builtin))


if __name__ == "__main__":
    demo_embedding()
    demo_linear()
    demo_softmax()
    demo_attention()
    demo_multi_head()
    demo_layer_norm()
    demo_gelu()
    demo_mlp()
    demo_block()
    demo_model()
    demo_loss()