"""
4. ADIM: EĞİTİMİN MATEMATİĞİ (güncelleme kuralı)

- adamw: gradyanlarla ağırlıkları güncelleyen kural (elle yazıldı)
- clip_gradients: çok büyük gradyanları kırpar
- learning_rate: öğrenme oranının eğitim boyunca nasıl değişeceği

Çalıştır:  python optimizer.py   (bizim AdamW'yi PyTorch'unkiyle karşılaştırır)
"""
import math

import torch


# ---------------------------------------------------------------------------
# ADAMW
# ---------------------------------------------------------------------------
class AdamW:
    """Her ağırlık w için, her adımda (t: adım numarası, g: gradyan):

        m  = β1 · m + (1 − β1) · g          1. yönün ortalaması (momentum)
        v  = β2 · v + (1 − β2) · g²         2. büyüklüğün ortalaması
        m̂  = m / (1 − β1^t)                 3. başlangıç düzeltmesi
        v̂  = v / (1 − β2^t)
        w  = w − öğrenme_oranı · ( m̂ / (√v̂ + ε)  +  λ · w )

    λ (ağırlık küçültme) yalnızca matrislere uygulanır, vektörlere (bias, γ, β) uygulanmaz.
    """

    def __init__(self, params, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1):
        self.params = [p for p in params]
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]   # her ağırlık için bir m
        self.v = [torch.zeros_like(p) for p in self.params]   # her ağırlık için bir v
        self.t = 0                                            # kaçıncı adım

    def zero_grad(self):
        """Bir önceki adımın gradyanlarını sil (PyTorch gradyanları üst üste ekler)."""
        for p in self.params:
            p.grad = None

    @torch.no_grad()     # güncelleme bir hesap değil, eğitilecek bir şey değil: kayda alınmasın
    def step(self, lr):
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for w, m, v in zip(self.params, self.m, self.v):
            if w.grad is None:
                continue
            g = w.grad
            m.copy_(b1 * m + (1 - b1) * g)                       # 1.
            v.copy_(b2 * v + (1 - b2) * g * g)                   # 2.
            m_hat = m / (1 - b1 ** self.t)                       # 3.
            v_hat = v / (1 - b2 ** self.t)
            decay = self.weight_decay if w.dim() >= 2 else 0.0   # yalnızca matrisler
            w.copy_(w - lr * (m_hat / (v_hat.sqrt() + self.eps) + decay * w))

    def state(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state(self, state):
        for mine, saved in zip(self.m, state["m"]):
            mine.copy_(saved)
        for mine, saved in zip(self.v, state["v"]):
            mine.copy_(saved)
        self.t = state["t"]


# ---------------------------------------------------------------------------
# GRADYAN KIRPMA
# ---------------------------------------------------------------------------
@torch.no_grad()
def clip_gradients(params, max_norm):
    """Bütün gradyanların toplam büyüklüğü max_norm'u aşarsa hepsini aynı oranda küçültür.

        toplam = √(her gradyan sayısının karesinin toplamı)
        toplam > max_norm ise: her gradyan × (max_norm / toplam)

    Yön değişmez, yalnızca adım boyu sınırlanır. Arada bir gelen aşırı büyük bir gradyan
    eğitimi bozmasın diye.
    """
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g * g).sum() for g in grads))
    if total > max_norm:
        for g in grads:
            g.mul_(max_norm / total)
    return total.item()


# ---------------------------------------------------------------------------
# ÖĞRENME ORANI PLANI
# ---------------------------------------------------------------------------
def learning_rate(step, max_lr, min_lr, warmup_steps, total_steps):
    """1. Isınma: ilk warmup_steps adımda 0'dan max_lr'ye doğrusal yüksel
       2. Azalma: sonra kosinüs eğrisiyle max_lr'den min_lr'ye yavaşça in

    Başta model rastgele, büyük adımlar onu savurur: yavaş başla.
    Sonda model iyi bir yere yakın: küçük adımlarla ince ayar yap.
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))   # 0 -> 1
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# DENEME: python optimizer.py
# ---------------------------------------------------------------------------
def demo_adamw_vs_pytorch():
    print("=== BİZİM ADAMW, PYTORCH'UNKİYLE AYNI MI? ===")
    torch.manual_seed(0)
    W0, b0 = torch.randn(5, 3), torch.randn(3)
    x, target = torch.randn(4, 5), torch.randn(4, 3)

    def run(make_step):
        W = W0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        step = make_step(W, b)
        for _ in range(20):                        # 20 adım
            loss = ((x @ W + b - target) ** 2).mean()
            W.grad = b.grad = None
            loss.backward()
            step()
        return W.detach(), b.detach()

    def ours(W, b):
        opt = AdamW([W, b], weight_decay=0.1)
        return lambda: opt.step(lr=0.01)

    def pytorch(W, b):
        opt = torch.optim.AdamW([{"params": [W], "weight_decay": 0.1},
                                 {"params": [b], "weight_decay": 0.0}], lr=0.01)
        return opt.step

    W1, b1 = run(ours)
    W2, b2 = run(pytorch)
    print(f"20 adım sonra W aynı mı: {torch.allclose(W1, W2, atol=1e-6)}, en büyük fark {(W1 - W2).abs().max().item():.1e}")
    print(f"20 adım sonra b aynı mı: {torch.allclose(b1, b2, atol=1e-6)}, en büyük fark {(b1 - b2).abs().max().item():.1e}")


def demo_first_step():
    print("\n=== İLK ADIM: GRADYANLARI ÇOK FARKLI İKİ SAYI ===")
    a = torch.tensor([1.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)
    a.grad, b.grad = torch.tensor([100.0]), torch.tensor([0.01])
    opt = AdamW([a, b], weight_decay=0.0)
    opt.step(lr=0.001)
    print(f"a (gradyan 100)  : 1 -> {a.item():.4f}   düz gradyan inişi olsaydı: {1 - 0.001 * 100:.4f}")
    print(f"b (gradyan 0.01) : 1 -> {b.item():.4f}   düz gradyan inişi olsaydı: {1 - 0.001 * 0.01:.5f}")


def demo_clip():
    print("\n=== GRADYAN KIRPMA ===")
    p = torch.zeros(2, requires_grad=True)
    p.grad = torch.tensor([3.0, 4.0])            # büyüklük √(9 + 16) = 5
    total = clip_gradients([p], max_norm=1.0)
    print(f"gradyan [3, 4], büyüklük {total:.1f} -> kırpıldı: {[round(v, 2) for v in p.grad.tolist()]} (büyüklük 1, yön aynı)")


def demo_schedule():
    print("\n=== ÖĞRENME ORANI PLANI (10.000 adım) ===")
    for step in (0, 100, 199, 200, 2500, 5000, 7500, 9999):
        lr = learning_rate(step, max_lr=1e-3, min_lr=1e-4, warmup_steps=200, total_steps=10_000)
        print(f"   adım {step:5d}: {lr:.6f}")


if __name__ == "__main__":
    demo_adamw_vs_pytorch()
    demo_first_step()
    demo_clip()
    demo_schedule()