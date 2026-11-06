# pid-vs-agent

Van de Vusse ceketli CSTR'de (Engell-Klatt parametreleri) PID ile yapay zekâ ajanı destekli kontrolün enerji verimliliği açısından karşılaştırılması.

**Aşama 1:** reaktör modeli, kararlı durum haritaları ve enerji optimizasyonu.
**Aşama 2:** PID ile T kontrolü, bozucu senaryoları ve güvenli payın ölçülmesi.
**Aşama 3a:** PID'in üstünde denetleyici katmanı (güvenlik katmanı, kayıt sistemi) ve kural tabanlı denetleyici.

- Durumlar: cA, cB, cC, cD [mol/L], T, TK [°C]
- Girdiler: F/V [1/sa], Q̇K [kJ/sa]
- Parametreler: `config/vandevusse_engell_klatt.toml`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_open_loop.py   # CSV + PNG -> results/open_loop/
pytest tests/
```

## Enerji metriği ve varsayımları

Üretim hızı `P = F/V · VR · cB` [mol B/sa]. Optimizasyon her iki aşamada da şu kısıtlar altında yapılır: `P ≥ P_nom` ve `Q̇K ≤ −pay`. Paylar `config/*.toml` dosyasındaki `[energy_opt]` bölümünde tanımlı.

| Aşama | Betik | Metrik |
|---|---|---|
| 1c (kayıt) | `scripts/run_energy_opt.py` | `E = |Q̇K| / P`, besleme ön ısıtması **hariç** |
| 1d (güncel) | `scripts/run_energy_opt_preheat.py` | `E = (Q_pre + |Q̇K|) / P`, `Q_pre = F·ρ·Cp·(T0 − T_ortam)·(1 − ε)` |

Aşama 1d'nin parametreleri:
- `T_ortam`: besleme giriş sıcaklığı, varsayılan 20 °C.
- `ε`: ısı geri kazanım oranı. Örneğin bir besleme/ürün eşanjörüyle ön ısıtma ısısının ne kadarının geri kazanıldığını gösterir.
- Her ikisi de TOML'daki `[energy]` bölümünde. Taranan ε değerleri `[energy_opt].epsilons` altında.

Aşama 1d'de `Q_pre/P = ρ·Cp·(T0 − T_ortam)·(1 − ε) / cB` olur. Yani ön ısıtma payı debiden bağımsızdır ve cB'yi en yüksek yapan işletme bu payı en aza indirir.

Aşama 1c sonuçları, ön ısıtma hariç tutulduğunda optimumun F/V üst sınırına kaçtığını gösteren bir kayıt olarak saklanıyor.

Varsayımlar:
- Aşama 1c'de besleme ön ısıtması hesaba katılmaz; T0 = 104,9 °C sabit bir sınır koşulu kabul edilir. Ön ısıtmanın dışarıda bırakılması yüksek debili işletmeyi olduğundan daha verimli gösterir. Nominal noktada ön ısıtma yaklaşık 34 000 kJ/sa, yani |Q̇K|'nin yaklaşık 30 katıdır.
- Ön ısıtmanın bedeli, kaynağından bağımsız olarak ceket ısısıyla aynı ağırlıkta sayılır.
- Soğutma ortamının pompalanması, karıştırma gücü ve B'yi tepkimeye girmemiş A'dan ayırmanın maliyeti hiçbir aşamada hesaba katılmaz.
- Isıtma (Q̇K > 0) girdi sınırları gereği yasaktır.

## Aşama 2 — PID ile sıcaklık kontrolü

```bash
python scripts/run_pid_identify.py   # basamak testleri + FOPDT/SOPDT, tüm noktalar   -> results/pid/
python scripts/run_pid_diagnose.py   # bozucu kanal tanısı (eğitim tohumları)          -> results/pid/diagnosis/
python scripts/run_pid_tune.py       # tek PID ayarı (eğitim tohumları)                 -> results/pid/pid_params.json
python scripts/run_pid_eval.py       # test tohumları, güvenli pay                      -> results/pid/eval/
```

Betikler bu sırayla çalıştırılmalı: `run_pid_tune.py` için `design_model.json`, `run_pid_eval.py` için `pid_params.json` gerekir.

**Döngü:**
- T, Q̇K ile kontrol edilir; F/V çalışma noktasında sabit tutulur.
- Ayrık PID: örnekleme süresi Ts = 10 s, ölçümler arasında Q̇K sabit (sıfır dereceli tutucu).
- Türev terimi ölçüm üzerinden ve Td/N filtresiyle hesaplanır. Seçilen ayar sonunda PI olduğu için türev terimi kullanılmıyor.
- Anti-windup geri hesaplamayla yapılır (Tt = Ti).
- Q̇K sınırları: üstte 0, altta κ(t)·Q̇K_min.
- T ölçümünde σ = 0,1 °C Gauss gürültüsü var.
- Benzetim 1 s adımlı RK4 ile yapılıyor; LSODA ile karşılaştırıldığında fark < 10⁻⁶.

**Tanılama:**
- Q̇K'ya ±500 kJ/sa'lik basamaklar verildi; 3 eğitim tohumu ve iki yönün verisine ortak uydurma yapıldı.
- Plandaki ±200 kJ/sa'lik basamakta sinyal/gürültü oranı yetersizdi.
- Nominalde FOPDT: K = 2,80·10⁻³ °C/(kJ/sa), τ = 323 s, θ = 43 s.
- Nominalde SOPDT: τ1 = 306 s, τ2 = 51 s, θ ≈ 0.
- Aşama 1d optimumlarının kazancı nominalden %17–22 düşük.

**Ayar:**
- Tek bir PID kullanılıyor ve Aşama 3'teki ajan da aynı PID'i kullanacak.
- SIMC kuralları, nominal tasarım modeliyle uygulandı. Tek ayar parametresi τc/θ, yalnızca eğitim tohumlarıyla ve normal sınıfta seçildi.
- Ölçüt: J = ort.|e| + λ·(üst + alt doyum oranı).
- Seçim kuralı göreli minimax: J / (o noktadaki en iyi J) oranının en kötüsü küçültülür.
- Düz minimax, en küçük paylı noktanın doyumunu azaltmak için PID'i giderek yavaşlatıyordu; bu yüzden göreli kural kullanıldı.
- Kararlı durumda Q̇K'nın tam sınırda olduğu nokta (pay_0) minimax'a dahil edilmedi.
- Sonuç: SIMC-PI, τc/θ = 2, Kc = 805 (kJ/sa)/°C, Ti = 323 s.
- SOPDT-PID ailesi elendi: θ ≈ 0 olduğu için kazançlar aşırı yüksek çıkıyordu (Kc ~10⁴).

**Bozucu sınıfları** (TOML: `[disturbances]`; tohumlu ve kanallar birbirinden bağımsız akışlarla üretiliyor):
- **normal:**
  - T0: OU (σ = 0,5 °C) + göreli basamaklar (yeni seviye = eski + U(−1, 1) °C); toplam zarf ±2,5 °C ile sınırlı.
  - cA0: OU (%1) + basamaklar (±%5).
  - κ: dalgalanma aralığı [0,7; 1,0].
- **arıza:** Normal bozuculara ek olarak her koşuda tek bir olay. Olay türü eşit olasılıkla seçilir:
  - Soğutma kaybı: κ ∈ [0,1; 0,5], 10–30 dk.
  - Ön ısıtıcı arızası: T0'da 3–5 °C ani düşüş, 30–60 dk.
- **Tohumlar:** eğitim 1000–1009, test 2000–2029; iki küme birbiriyle kesişmiyor.

**Başarı ölçütleri:**
- Normal sınıf: maks |e| ≤ 1 °C ve toplam doyum ≤ %1. Test başarısı ≥ %95 olan nokta güvenli sayılır.
- Arıza sınıfı: maks |e| ≤ 5 °C.

**Sonuçlar** (test tohumları, ε = 0,8):
- **Güvenli noktalar:** nominal (%97), pay_1500 (%97), pay_1750 ve pay_2000 (%100).
- **Güvenli olmayanlar:** pay_1250 (%87) ve pay_1000 (%73). Güvenli pay sınırı 1250 ile 1500 arasında.
- **Başarısızlık nedeni:** Normal sınıftaki başarısızlıkların hepsi üst sınırda (Q̇K = 0) doyumdan geliyor.
- **Belirleyici büyüklük:** Payın kendisi değil, T0 cinsinden payı `−Q̇K0 / (ρ·Cp·VR·F/V)`.
  - Bu, payın beslemedeki kaç °C'lik düşüşü karşılayabileceğini gösterir.
  - Güvenli eşik yaklaşık 2,8 °C, yani T0 zarfının biraz üstü.
  - Nominal noktanın (F/V = 14,19) pay_1250'den daha güvenli çıkması bununla açıklanıyor.
- **Enerji:** En küçük güvenli optimum pay_1500'ün enerjisi E = 52,2 kJ/mol B, nominalinki 51,0.
  - Yani güvenlik payı istendiğinde Aşama 1d'nin enerji avantajı kayboluyor.
  - Buna karşılık üretim %31 daha yüksek.
- **Arıza sınıfı:**
  - Soğutma kaybı: her noktada %100 başarı.
  - Ön ısıtıcı arızası: pay ≤ 500'de başarısız; pay ≥ 1000'de ve nominalde %100.
  - Büyük paylarda soğutma kaybı alt sınır doyumunu artırıyor: pay_2000'de %2,1.
- **İstatistik:** 30 test tohumuyla 29/30 başarının %95 Wilson güven aralığı [0,83; 0,99].

## Aşama 3a — denetleyici katmanı ve kural tabanlı denetleyici

```bash
python scripts/run_supervisor_tune_rules.py         # kural ayarı (eğitim tohumları)
python scripts/run_supervisor_eval.py               # sabit PID / hold / kural, test tohumları, eşleştirilmiş GA
python scripts/run_supervisor_guard_sensitivity.py  # koruma eşiği duyarlılığı
```

**Katmanlar:** denetleyici → güvenlik katmanı → rampa (değişim hızı limitleri) → Aşama 2 PID → reaktör. Denetleyici T_sp ve F/V hedeflerini ayarlar.

**Karar zamanı:**
- Periyodik: her 10 dakikada bir.
- Olay tetiklemeli; olaylar arasında en az 2 dk bekleme süresi var. Tetikleyiciler:
  - Gözlenen pay < koruma eşiği
  - Uzun süreli doyum
  - Büyük sapma
  - T0'da ani sıçrama

**Gözlem:**
- Ölçülen T, TK ve T0 (gürültülü), uygulanan Q̇K, F/V ve T_sp.
- PID doyum bayrakları.
- 2, 10 ve 30 dakikalık trendler.
- Model tabanlı aday tablosu: nominal cA0 ile hesaplanan P̂, Ê ve tahmini pay.
- cA0, κ ve konsantrasyonlar gözleme girmez.

**°C cinsinden pay:**
- Tanım: pay_°C = −Q̇K / (ρ·Cp·VR·F/V).
- Besleme sıcaklığıyla 1:1 kayar: pay_°C(T0) = pay_°C,nom + ΔT0.
- Denetleyicinin izlediği "ray", her pay_°C için E'yi en küçük yapan işletme noktalarından oluşur. 2,8 °C'de bu ray nominal noktayla çakışıyor; yani nominal kendi payı için zaten optimum. Enerji kazancı ancak payın uyarlamalı olarak küçültülmesiyle mümkün.

**Güvenlik katmanı:**
- Sınırlar: F/V ∈ [8; 20] 1/sa, T_sp ∈ [111; 117] °C.
- Değişim hızı: T_sp için 0,2 °C/dk, F/V için 0,5 (1/sa)/dk.
- Pay koruması (her zaman açık): tahmini pay ≥ `margin_guard_C`.
- Koşullu üretim koruması: P̂ ≥ P_nom. Güvenlik tetikleyicisi aktifken askıya alınır ve bu kayda geçer.

**Kayıt:**
- Koşu başına bir JSONL dosyası: başlık, her kararda gözlem, öneri, gerekçe, güvenlik sonucu ve uygulanan hedef; sonda özet.
- Kural ve hold logları `.gitignore`'da.
- LLM logları yeniden üretilemediği için sıkıştırılarak (`.jsonl.gz`) commit'lenir.

**Sonuçlar** (test tohumları, n = 30, farklar sabit PID'e göre eşleştirilmiş, %95 güven aralığıyla):

| Koruma eşiği | Kural, normal: başarı | ΔE [kJ/mol B] | ΔP | Ön ısıtıcı arızası: üst doyum (sabit PID %16,7) |
|---|---|---|---|---|
| 1,0 °C | %93 ✗ | −3,47 [−4,00; −2,93] | +18,7 | %4,2 |
| 1,5 °C (mevcut) | %93 ✗ | −2,96 [−3,49; −2,41] | +16,5 | %3,4 |
| 2,0 °C | %100 | −1,79 [−2,34; −1,23] | +12,8 | %2,0 |
| 2,5 °C | %100 | −0,53 [−1,08; +0,04] | +9,2 | %0,9 |

- **Başarısızlıkların kaynağı:** Hepsi doyumdan geliyor; maks |e| her durumda 1 °C'nin altında kalıyor.
- **Eşiği eğitim tohumları belirleyemiyor:** 10 eğitim tohumunda bütün kural adayları %100 başarı veriyor. Bu yüzden ayar en agresif hedefi (1,0 °C) seçiyor ve %5 düzeyindeki başarısızlıklar eğitimde görünmüyor.
- **Yukarıdaki tablo geliştirme testinde (2000–2029) hesaplandı;** eşik seçimi bu tabloya bakılarak yapılmadı. Seçim doğrulama tohumlarıyla yapıldı (aşağıda).

## Tohum kümeleri ve seçim süreci

| Küme | Tohumlar | n | Kullanım |
|---|---|---|---|
| Eğitim (`train`) | 1000–1009 | 10 | Ayar: PID tanılama/ayar, kural parametreleri; 3b'de hafızanın oluşturulması |
| Doğrulama (`val`) | 3000–3099 | 100 | Seçim: `margin_guard_C`; 3b'deki yapılandırma seçimleri |
| Geliştirme testi (`test`) | 2000–2029 | 30 | Aşama 2–3a değerlendirmeleri (geliştirme sırasında görüldü) |
| Final test (`final_test`) | 4000–4029 | 30 | Yalnızca final kıyasta bir kez; `run_supervisor_eval.py --seeds final_test --final` |

**Neden dört küme var:**
- **2000–2029 artık "geliştirme testi".** Bu tohumlar Aşama 2'de PID'in güvenli payını, Aşama 3a'da kural sonuçlarını ve eşik duyarlılığını görmek için kullanıldı. Hangi eşiğin güvenli olduğu bu kümede görüldükten sonra seçim burada yapılsaydı, test sonucu iyimser olurdu (test kümesi sızıntısı).
- **Doğrulama kümesi büyük.** Seçim, %95 başarı ölçütüne yakın oranları ayırt edebilmeli. 10 eğitim tohumunda bütün adaylar %100 başarı verdiği için ayrım yapılamıyordu; n = 100'de %95 Wilson güven aralığının genişliği yaklaşık ±5 puan.
- **Final test kümesi hiç kullanılmadı.** Ayarda, seçimde ve geliştirmede kullanılmadı; sabit PID, kural tabanlı denetleyici ve 3b ajanları yalnızca burada, bir kez karşılaştırılacak.
- **Kesişme yok.** Kümelerin kesişmediği hem `SeedSettings.assert_disjoint()` hem de bir testle denetleniyor.

**Eşik seçimi** (`python scripts/run_supervisor_select_guard.py`):
- Her eşik g ∈ {1,0; 1,5; 2,0; 2,5} için kural yalnızca eğitim tohumlarında ayarlandı.
- Normal sınıfta doğrulama başarısı ≥ %95 olan **en agresif eşik** seçildi: **`margin_guard_C` = 2,0 °C**.
- Eşik yapılandırmaya sabitlendi; "pay düşük" tetikleyicisinin eşiği de aynı değer. Aşama 3b de bu değeri kullanacak.

| Eşik | Doğrulamada kural başarısı (n = 100) | ΔE (sabit PID'e göre) [%95 GA] |
|---|---|---|
| 1,0 °C | 90/100 [0,83; 0,94] ✗ | −3,35 [−3,67; −3,02] |
| 1,5 °C | 91/100 [0,84; 0,95] ✗ | −2,91 [−3,23; −2,58] |
| **2,0 °C** | **100/100 [0,96; 1,00]** | **−1,75 [−2,08; −1,41]** |
| 2,5 °C | 100/100 | −0,47 [−0,81; −0,14] |

Aynı doğrulama tohumlarında sabit PID'in (nominal) başarısı 89/100 [0,81; 0,94]. Yani Aşama 2'de n = 30 ile "güvenli" (%97) bulunan nominal nokta, n = 100'de %95 ölçütünü sağlamıyor.

## API anahtarı (.env)

Sonraki aşamalardaki yapay zekâ ajanı, API anahtarını proje kökündeki `.env` dosyasından okuyacak. `.env` dosyası `.gitignore` içinde, bu yüzden **asla commit'lenmez**:

```bash
# .env
ANTHROPIC_API_KEY=...
```
