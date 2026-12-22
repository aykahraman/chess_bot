# Chessbot: Sıfırdan Satranç Dil Modeli

Lichess maçlarıyla eğitilmiş, GPT benzeri bir **sonraki hamle tahmin modeli**. Model, o ana kadar oynanan hamlelere bakarak sıradaki hamleyi tahmin ediyor. Bir dil modelinin sonraki kelimeyi tahmin etmesiyle aynı mantık, yalnızca kelimelerin yerinde hamleler var.

Projenin amacı, işin matematiğini öğrenmek. Bu yüzden modelin bütün matematiği (embedding, linear, softmax, attention, layer norm, GELU, MLP, cross-entropy) ve AdamW optimizer'ı yalnızca temel tensör işlemleriyle elle yazıldı. `nn.Linear`, `nn.Embedding`, `F.softmax` gibi hazır katmanlar kullanılmadı.

Model pekiştirmeli öğrenmeyle (reinforcement learning) eğitilmedi. Kendi kendine oynamıyor, insanların maçlarından öğreniyor.

## Sonuçlar

| | |
|---|---|
| Parametre sayısı | 5.309.184 |
| Eğitim verisi | 432.194 maç (Lichess, Ocak 2016) |
| Eğitim | 20.000 adım, 32 maçlık batch'ler, AMD Radeon RX 7600S |
| Başlangıç doğrulama kaybı | 7,647 (rastgele tahmin: ln 1971 ≈ 7,59) |
| Son doğrulama kaybı | **2,348** |

Kayıp 2,348 demek, model gerçekte oynanan hamleye kabaca %10 olasılık veriyor demek (e^−2,348 ≈ 0,096). Başka bir deyişle, her hamlede yaklaşık 10 hamle arasında kararsız kalmış gibi davranıyor. Başlangıçta 1.971 hamle arasında kararsızdı.

Doğrulama kaybının eğitim boyunca değişimi:

| Adım | 0 | 500 | 2.000 | 5.000 | 7.500 | 19.500 | 20.000 |
|---|---|---|---|---|---|---|---|
| Doğrulama kaybı | 7,647 | 4,566 | 3,452 | 3,006 | 2,795 | 2,351 | 2,348 |

Eğitim kaybı (2,287) ile doğrulama kaybı (2,348) birbirine çok yakın, yani model maçları ezberlemedi.

## Adımlar ve dosyalar

| Adım | Dosya | Ne yapıyor |
|---|---|---|
| 1. Veri | `prepare_data.py` | Lichess maçlarını okur, filtreler, `data/games.txt`'e her satıra bir maç olacak şekilde yazar |
| | `visitor_demo.py` | python-chess'in maçları nasıl okuduğunu gösteren küçük örnek |
| 2. Tokenizer | `vocab.py` | 1.968 hamlelik sözlüğü ve 3 özel tokenı oluşturur |
| | `tokenizer.py` | Hamleleri numaralara çevirir (`encode` / `decode`), eğitim ve doğrulama verisini `.npy` olarak kaydeder |
| 3. Model | `model.py` | Bütün matematik fonksiyonları ve model. `python model.py` her parçayı küçük sayılarla gösterir |
| | `manual_backprop.py` | `linear`, `gelu` ve `cross_entropy` için elle yazılmış geri yayılım, PyTorch ile karşılaştırma |
| 4. Eğitim | `optimizer.py` | Elle yazılmış AdamW, gradyan kırpma ve öğrenme oranı takvimi |
| | `train.py` | Eğitim döngüsü, doğrulama, kaydetme ve kaldığı yerden devam etme |
| 5. Test | `test.py` | Modeli hiç görmediği maçlarda sınar: doğruluk, ilk 5'te olma oranı, yasal hamle oranı |
| 6. Oynama | `play.py` | Terminalde modele karşı oyna |
| | `gui.py`, `gui.html` | Tarayıcıda, tıklanabilir bir tahtada modele karşı oyna |

## Kurulum

Windows, Python 3.12 ve AMD Radeon RX 7600S ile denendi.

```
python -m venv .venv
.venv\Scripts\activate

pip install numpy chess zstandard flask
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1102]==2.15.0+rocm10.2.0"
```

PyTorch'un ROCm sürümü AMD ekran kartlarında da `torch.cuda` adıyla çalışıyor. Bu laptopta `cuda:0` işlemcinin içindeki grafik birimi, RX 7600S ise `cuda:1`. Kod ekran kartını adındaki "RX" ifadesinden buluyor. NVIDIA ekran kartı olanlar normal PyTorch kurulumunu kullanabilir.

## Çalıştırma

```
# 1. Veriyi indir ve hazırla
curl.exe -L -o data\lichess_db_standard_rated_2016-01.pgn.zst https://database.lichess.org/standard/lichess_db_standard_rated_2016-01.pgn.zst
python prepare_data.py data\lichess_db_standard_rated_2016-01.pgn.zst

# 2. Maçları numaralara çevir
python tokenizer.py

# 3. Matematik fonksiyonlarını küçük örneklerle gör (isteğe bağlı)
python model.py
python manual_backprop.py
python optimizer.py

# 4. Eğit (Ctrl + C ile durdurursan kaldığı yerden devam eder)
python train.py

# 5. Test et
python test.py

# 6. Oyna
python play.py
python gui.py
```

## 1. Veri

Kaynak: [Lichess açık veritabanı](https://database.lichess.org/) (CC0), Ocak 2016'daki 4.770.357 maç.

Yalnızca kaliteli ve tahtada bitmiş maçlar tutuldu:

- İki oyuncunun da puanı en az 1800
- Maç tahtada bitmiş (süre bitmesi ya da oyunu yarıda bırakma değil)
- Bullet değil: tahmini süre (başlangıç süresi + 40 × artış) en az 3 dakika
- En az 20 hamle
- Normal satranç (başka varyantlar ve özel başlangıç pozisyonları hariç)

Filtreyi 454.941 maç geçti. Bunların %95'i (432.194) eğitime, %5'i (22.747) doğrulamaya ayrıldı.

## 2. Tokenizer

Her hamle UCI biçiminde tek bir token: başlangıç karesi + hedef karesi, piyon terfisinde de taşın harfi (`e2e4`, `g1f3`, `e1g1` rok, `e7e8q` terfi).

Sözlükte satrançta mümkün olan bütün hamleler var. Taşın türüne bakılmıyor, yalnızca karelere bakılıyor:

| | Sayı |
|---|---|
| Vezir gibi hareketler (yatay, dikey, çapraz) | 1.456 |
| At hareketleri | 336 |
| Piyon terfileri | 176 |
| Özel tokenlar: `<pad>`, `<bos>` (maç başladı), `<eos>` (maç bitti) | 3 |
| **Toplam** | **1.971** |

Örnek: `encode("e2e4 e7e5")` → `[1, 1034, 1209]`.

Her maç `<bos> hamleler <eos>` şeklinde 257 uzunluğunda bir satıra yazılıyor, kalan yerler `<pad>` ile dolduruluyor. Eğitimde girdi ile hedef arasında bir tokenlık kayma var: model 256 token görüyor ve her konumda bir sonrakini tahmin ediyor.

## 3. Model

GPT tarzı, pre-LayerNorm bir transformer:

```
token numaraları                  (maç, T)
 -> embedding (token + konum)     (maç, T, 256)
 -> 6 blok:
      x = x + attention(layer_norm(x))     8 başlık, geleceği görmeyi engelleyen maske
      x = x + mlp(layer_norm(x))           256 -> 1024 -> 256, GELU
 -> son layer_norm                (maç, T, 256)
 -> x @ Eᵀ                        (maç, T, 1971)   her hamleye bir puan
```

| Ayar | Değer |
|---|---|
| Vektör uzunluğu (d_model) | 256 |
| Blok sayısı | 6 |
| Dikkat başlığı | 8 (her biri 32 boyutlu) |
| MLP ara boyutu | 1.024 |
| Bağlam uzunluğu | 256 token |
| Başlangıç ağırlıkları | Ortalama 0, standart sapma 0,02 |

Çıkışta ayrı bir tablo yerine token embedding tablosu (E) tekrar kullanılıyor (weight tying).

Parametreler:

| Parça | Parametre |
|---|---|
| Token embedding (1971 × 256) | 504.576 |
| Konum embedding (256 × 256) | 65.536 |
| 6 blok × 789.760 | 4.738.560 |
| Son layer norm | 512 |
| **Toplam** | **5.309.184** |

Elle yazılan fonksiyonlar:

| Fonksiyon | Formül |
|---|---|
| `linear` | x @ W + b |
| `softmax` | e^(zᵢ − max) / Σ e^(zⱼ − max) |
| `attention_head` | softmax(Q Kᵀ / √32 + maske) V |
| `layer_norm` | γ · (x − ortalama) / √(varyans + 10⁻⁵) + β |
| `gelu` | x · Φ(x) = x · ½ (1 + erf(x / √2)) |
| `cross_entropy` | −ortalama(ln p(doğru hamle)), `<pad>` hesaba katılmıyor |

## 4. Eğitim

Gradyanları eğitim sırasında PyTorch'un autograd'ı hesaplıyor. Geri yayılımın matematiğini göstermek için `linear`, `gelu` ve `cross_entropy`'nin geri yayılımı `manual_backprop.py`'de elle de yazıldı ve PyTorch'un sonuçlarıyla karşılaştırıldı (fark ≈ 3·10⁻⁸).

Güncellemeyi elle yazılmış AdamW yapıyor:

| Ayar | Değer |
|---|---|
| Batch | 32 maç |
| Adım | 20.000 |
| Öğrenme oranı | 300 adım ısınma ile 0,001'e çıkıyor, sonra kosinüs eğrisiyle 0,0001'e iniyor |
| AdamW | β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸, ağırlık azaltma 0,1 (yalnızca 2 boyutlu tablolarda) |
| Gradyan kırpma | Toplam büyüklük en fazla 1,0 |

Her 500 adımda bir, doğrulama maçlarının ilk 2.048'inde kayıp ölçülüyor. Kayıp o ana kadarki en düşük değerse model `checkpoints/best.pt` olarak kaydediliyor. `checkpoints/last.pt` ise kaldığı yerden devam etmek için kullanılıyor.

## 5. Test

`test.py`, `best.pt`'yi seçerken kullanılmamış 1.000 doğrulama maçında şunları ölçüyor:

- **Test kaybı**
- **Doğruluk:** Modelin 1. tahmini, maçta gerçekten oynanan hamle mi?
- **İlk 5'te:** Gerçek hamle modelin ilk 5 tahmini arasında mı?
- **Yasal hamle oranı:** Modelin 1. tahmini kurallara uygun mu? Modele kurallar verilmedi, yalnızca maçlardan öğrendi.

Sonuçlar açılış, orta oyun ve geç oyun olarak ayrı ayrı gösteriliyor. Karşılaştırma için yasal hamlelerden rastgele seçim yapan birinin doğru bilme oranı da veriliyor.

## 6. Oynama

Model her hamlesinde şunları yapıyor:

1. O ana kadarki hamleleri numaralara çeviriyor.
2. Sonraki hamle için her tokena bir puan veriyor.
3. python-chess'ten aldığı yasal hamle listesine göre, yasal olmayan hamlelerin puanını −sonsuz yapıyor. Böylece olasılıkları 0 oluyor.
4. Puanları **sıcaklığa** bölüp softmax ile olasılığa çeviriyor. Sıcaklık 0 olursa her zaman en olası hamleyi seçiyor, 1 olursa modelin kendi olasılıklarını kullanıyor, daha büyük olursa daha rastgele oynuyor.
5. Bu olasılıklara göre bir hamle seçiyor.

Tarayıcı arayüzünde (`gui.py`) modelin en olası 5 hamlesi ve olasılığın ne kadarını yasal olmayan hamlelere verdiği de gösteriliyor.

## Notlar

- **Ekran kartı ısınması:** Eğitim sırasında ekran kartı 90 °C'ye çıktı ve zaman zaman yavaşladı. Laptopun iyi havalanması, fanın Turbo/Performans modunda olması ve şarj kablosunun takılı olması önerilir.
- **Uyku modu:** Bilgisayar uykudan uyanınca eğitim 3 kat yavaşladı. Eğitimi Ctrl + C ile durdurup tekrar başlatmak sorunu çözdü. Uzun eğitimlerden önce uyku modunu kapatmak iyi olur: `powercfg /change standby-timeout-ac 0`
- **Bellek:** 64 maçlık batch yaklaşık 5,4 GB ara değer gerektiriyordu. 8 GB'lık ekran kartında pay bırakmak için 32 kullanıldı (yaklaşık 2,9 GB).