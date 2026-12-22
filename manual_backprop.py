"""
GERİ YAYILIMI ELLE YAZMAK

Küçük bir zincir:  x -> linear1 -> gelu -> linear2 -> cross_entropy
(modelimizdeki MLP'nin aynısı, sonuna kayıp eklenmiş hali)

Her işlemin "geri" fonksiyonunu elle yazıyoruz. Sonra gradyanları
PyTorch'un otomatik hesabıyla karşılaştırıyoruz. En sonda elle bulduğumuz
gradyanlarla küçük bir eğitim yapıp kaybın düştüğünü görüyoruz.

Çalıştır:  python manual_backprop.py
"""
import math

import torch

from model import cross_entropy, gelu, linear, softmax
from tokenizer import PAD_ID


# ---------------------------------------------------------------------------
# GERİ FONKSİYONLARI
# Her biri: "çıkışın gradyanı" gelir -> "girişlerin gradyanı" gider (zincir kuralı)
# ---------------------------------------------------------------------------
def cross_entropy_backward(logits, targets, ignore_id=PAD_ID):
    """kayıp = ortalama(−log p_doğru) için kaybın logitlere göre gradyanı:

        dKayıp/dz = (softmax(z) − one_hot(doğru)) / N

    one_hot(doğru): doğru tokenın yerinde 1, diğer yerlerde 0
    N: kayba katılan (<pad> olmayan) konum sayısı
    """
    p = softmax(logits)                                        # (N, V)
    one_hot = torch.zeros_like(p)
    one_hot[torch.arange(len(targets)), targets] = 1.0
    real = (targets != ignore_id).float().unsqueeze(-1)        # <pad> konumları 0
    return (p - one_hot) * real / real.sum()


def linear_backward(x, W, grad_out):
    """y = x @ W + b için, gelen gradyan grad_out = dKayıp/dy ise:

        dW = xᵀ @ grad_out           her ağırlık: girişi × çıkışın gradyanı
        db = grad_out'un satır toplamı
        dx = grad_out @ Wᵀ           bir önceki katmana aktarılacak gradyan
    """
    dW = x.T @ grad_out
    db = grad_out.sum(dim=0)
    dx = grad_out @ W.T
    return dW, db, dx


def gelu_backward(x, grad_out):
    """GELU(x) = x · Φ(x) için türev:

        d/dx GELU(x) = Φ(x) + x · φ(x)
        Φ(x): çan eğrisinin x'e kadarki alanı,  φ(x) = e^(−x²/2) / √(2π): çan eğrisinin x'teki yüksekliği

    Zincir kuralı: gelen gradyan bu eğimle çarpılır.
    """
    cdf = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))          # Φ(x)
    pdf = torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)      # φ(x)
    return grad_out * (cdf + x * pdf)


# ---------------------------------------------------------------------------
# İLERİ VE GERİ: bütün zincir
# ---------------------------------------------------------------------------
def forward(x, W1, b1, W2, b2, targets):
    """İleri geçiş. Geri geçiş için ara sonuçları da saklar."""
    pre = linear(x, W1, b1)          # 1. linear1
    h = gelu(pre)                    # 2. gelu
    logits = linear(h, W2, b2)       # 3. linear2
    loss = cross_entropy(logits, targets)   # 4. kayıp
    saved = (x, pre, h, logits)
    return loss, saved


def backward(saved, W1, W2, targets):
    """Geri yayılım: kayıptan başlayıp zinciri geriye doğru dolaşır."""
    x, pre, h, logits = saved
    d_logits = cross_entropy_backward(logits, targets)     # 4. kayıp      -> logitler
    dW2, db2, d_h = linear_backward(h, W2, d_logits)       # 3. linear2    -> W2, b2, h
    d_pre = gelu_backward(pre, d_h)                        # 2. gelu       -> pre
    dW1, db1, _ = linear_backward(x, W1, d_pre)            # 1. linear1    -> W1, b1
    return dW1, db1, dW2, db2


# ---------------------------------------------------------------------------
# DENEMELER
# ---------------------------------------------------------------------------
def demo_one_number():
    print("=== TEK SAYILIK MODEL: y = w × 2, kayıp = (y − 6)² ===")
    w = 1.0
    y = w * 2
    d_loss_d_y = 2 * (y - 6)          # kaybın y'ye göre eğimi
    d_y_d_w = 2                       # y'nin w'ye göre eğimi
    by_hand = d_y_d_w * d_loss_d_y    # zincir kuralı
    print(f"y'nin kayba etkisi: {d_loss_d_y}, w'nin y'ye etkisi: {d_y_d_w}, çarpım: {by_hand}")

    w_t = torch.tensor(1.0, requires_grad=True)
    loss = (w_t * 2 - 6) ** 2
    loss.backward()
    print(f"Elle: {by_hand}   PyTorch: {w_t.grad.item()}")


def demo_cross_entropy_gradient():
    print("\n=== KAYBIN LOGİTLERE GÖRE GRADYANI ===")
    logits = torch.tensor([[0.0, 1.8, 1.1]])       # 3 tokenlık küçük bir sözlük
    target = torch.tensor([2])                      # doğru cevap: 2 numaralı token
    p = softmax(logits)[0]
    g = cross_entropy_backward(logits, target)[0]
    print("olasılıklar      :", [round(v, 2) for v in p.tolist()])
    print("doğru cevap      : 2 numaralı token (numaralar 0, 1, 2)")
    print("gradyan p − 1/0  :", [round(v, 2) for v in g.tolist()])
    print("-> pozitif gradyan: o puanı DÜŞÜR (yanlış tokenlar), negatif: ARTIR (doğru token)")


def demo_check_against_pytorch():
    print("\n=== ELLE YAZILAN GERİ YAYILIM, PYTORCH'LA AYNI MI? ===")
    torch.manual_seed(0)
    x = torch.randn(3, 4)                     # 3 konum, 4 sayı
    targets = torch.tensor([1, 3, 4])         # sözlük: 5 token (0 = <pad>, hedef olarak kullanılmıyor)
    W1, b1 = torch.randn(4, 8) * 0.5, torch.zeros(8)
    W2, b2 = torch.randn(8, 5) * 0.5, torch.zeros(5)

    # Elle
    loss, saved = forward(x, W1, b1, W2, b2, targets)
    grads_by_hand = backward(saved, W1, W2, targets)

    # PyTorch (otomatik)
    params = [t.clone().requires_grad_(True) for t in (W1, b1, W2, b2)]
    loss_auto, _ = forward(x, *params, targets)
    loss_auto.backward()

    print(f"kayıp: {loss.item():.4f}")
    for name, mine, p in zip(["W1", "b1", "W2", "b2"], grads_by_hand, params):
        diff = (mine - p.grad).abs().max().item()
        print(f"   {name}: boyut {tuple(mine.shape)}, en büyük fark {diff:.1e}, aynı mı: {torch.allclose(mine, p.grad, atol=1e-6)}")


def demo_training_by_hand():
    print("\n=== ELLE BULUNAN GRADYANLARLA EĞİTİM ===")
    torch.manual_seed(0)
    x = torch.randn(3, 4)
    targets = torch.tensor([1, 3, 4])
    W1, b1 = torch.randn(4, 8) * 0.5, torch.zeros(8)
    W2, b2 = torch.randn(8, 5) * 0.5, torch.zeros(5)
    learning_rate = 0.5

    for step in range(101):
        loss, saved = forward(x, W1, b1, W2, b2, targets)
        dW1, db1, dW2, db2 = backward(saved, W1, W2, targets)
        # Gradyan inişi: her sayı gradyanının tersi yönünde küçük bir adım atar
        W1 = W1 - learning_rate * dW1
        b1 = b1 - learning_rate * db1
        W2 = W2 - learning_rate * dW2
        b2 = b2 - learning_rate * db2
        if step % 20 == 0:
            probs = softmax(saved[3])[torch.arange(3), targets]
            print(f"   adım {step:3d}: kayıp {loss.item():.3f}, doğru cevaplara verilen olasılık "
                  f"{[round(v, 2) for v in probs.tolist()]}")


if __name__ == "__main__":
    demo_one_number()
    demo_cross_entropy_gradient()
    demo_check_against_pytorch()
    demo_training_by_hand()