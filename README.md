# pid-vs-agent

Van de Vusse ceketli CSTR'de (Engell-Klatt parametreleri) PID ile yapay zekâ ajanı destekli kontrolün enerji verimliliği açısından karşılaştırılması.

**Aşama 1:** reaktör modeli, kararlı durum haritaları ve enerji optimizasyonu.
**Aşama 2:** PID ile T kontrolü, bozucu senaryoları ve güvenli payın ölçülmesi.
**Aşama 3a:** PID'in üstünde denetleyici katmanı (güvenlik katmanı, kayıt sistemi) ve kural tabanlı denetleyici.
**Aşama 3b:** aynı katmanda LLM ajanı (Claude Opus 5.5, `claude -p`); doğrulama ve final kıyas.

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

## Aşama 3b — LLM ajanı denetleyici

**Soru:** Kural tabanlı denetleyicinin yerine bir LLM ajanı konursa enerji verimliliği ve güvenlik nasıl değişir?

### Yöntem

**Adil kıyas:** LLM, kuralın yerine geçen tek bileşen. Değişen tek şey karar fonksiyonu; şunlar kuralla birebir aynı:
- Aşama 2 PID'i (`results/pid/pid_params.json`)
- güvenlik katmanı (`margin_guard_C` = 2,0 °C), rampa ve tetikleyiciler
- karar anları
- gözlem

**Model ve arka uç:**
- Claude Opus 5.5, effort `low`.
- Çağrılar Claude Code'un `claude -p` komutuyla, kullanıcının Claude planı üzerinden yapıldı; API anahtarı kullanılmadı.
- Her çağrı yalıtılmış: boş geçici dizin, araç yok (`--tools ""`), `--safe-mode` (CLAUDE.md, hafıza ve eklenti yok), oturum kaydı yok.
- Ajana ne gördüğü soruldu: proje dosyalarını, tohumları ve arıza bilgisini göremediği doğrulandı.

**Girdi ve çıktı:**
- **Sistem promptu (Türkçe):** süreç bilgisi, pay kimliği, güvenlik katmanının davranışı, sınırlar ve hafıza notları.
- **Kullanıcı mesajı:** her karar anındaki gözlem (JSON). Yuvarlanmış ve anahtarları sıralı olduğu için önbellek anahtarı deterministik.
- **Yanıt:** JSON şemasıyla zorlanıyor: `action` (hold/set), `F_V`, `T_sp` ve kısa bir gerekçe.

**Hata durumu:** Mevcut hedef korunur. Art arda 5 hatada koşu durur; LLM olmadan sessizce "hold" ile devam etmez.

**Hafıza:**
- `results/llm/memory.md`, `scripts/run_llm_build_memory.py` ile üretiliyor.
- Yalnızca eğitim tohumlarından ve LLM kullanmadan, deterministik olarak üretiliyor.
- İçeriği, kural (ve daha büyük hedefli kural varyantları) kararlarından sonraki 10 dakikanın sonuçlarını tahmini pay ve T0 eğimine göre özetleyen tablolar.

**Kayıt ve tekrarlanabilirlik:**
- Her karar log'a girer: gözlem, gerekçe, güvenlik sonucu, token, gecikme.
- Yanıt önbelleği ve LLM logları `.jsonl.gz` olarak commit'lendi.
- Önbellek sayesinde koşular API'siz yeniden oynatılabilir.
- Aynı tohumun normal ve arıza koşuları önbelleği paylaşıyor: arıza öncesindeki birebir aynı gözlemler aynı yanıtı alıyor.

**Bütçe nedeniyle daraltılan kapsam:**
- Plan kullanımı 5 saatlik pencerede yaklaşık 450–500 çağrıyla sınırlı.
- Yapılandırma val sonuçlarına bakılmadan sabitlendi: hafıza açık, effort low.
- Hafıza açık/kapalı kıyası yapılmadı.
- Val, 30 tohuma indirildi ve bir seçim için değil, final öncesi bağımsız bir kontrol olarak kullanıldı.
- Koşular parçalı ve kaldığı yerden sürebiliyor:
  - Çağrı tavanı `--llm-max-calls` ile konuyor.
  - İlerleme `progress.json`'a yazılıyor.
  - Yarım kalan tohumlar önbellekten birebir tekrar oynatılıyor.
  - Sahte istemciyle yapılan testte kesintili koşu, kesintisiz koşuyla aynı sonucu verdi.

**Değişkenlik:** Pilotta 2 eğitim tohumu önbelleksiz yeniden koşuldu. Aynı gözlemle verilen kararların yaklaşık 4'te 1'i bir ray adımı kadar farklı çıktı, ama koşu düzeyinde E farkı en fazla 0,03 kJ/mol B. Bu yüzden tohum başına tek LLM koşusu yeterli.

```bash
python scripts/run_llm_build_memory.py                                     # hafıza (train, LLM'siz)
python scripts/run_llm_val.py --llm-max-calls 200                          # val 3000–3029, normal sınıf
python scripts/run_llm_final.py --final --llm-max-calls 200                # final 4000–4029, normal + arıza
python scripts/run_llm_final.py --final --report-only                      # yalnız rapor (LLM çağrısı yok)
python scripts/run_llm_figures.py                                          # final grafikleri (LLM çağrısı yok)
```

### Doğrulama (val 3000–3029, normal sınıf, n = 30)

| | Başarı [%95 GA] | E [kJ/mol B] | ΔE, sabit PID'e göre [%95 GA] | ΔP |
|---|---|---|---|---|
| Sabit PID | 25/30 [0,66; 0,93] | 50,62 | — | — |
| Kural | 30/30 [0,89; 1,00] | 49,08 | −1,54 [−2,19; −0,90] | +11,5 |
| LLM | 30/30 [0,89; 1,00] | 50,60 | −0,03 [−0,72; +0,66] | +5,6 |

<sub>Kaynak: `results/supervisor/llm_val/mem_on/summary.txt`. 1.216 `claude -p` çağrısı, LLM hatası yok.</sub>

Sabit PID'in başarısız olduğu 5 tohumda pay tükeniyor ve E yapay olarak düşük çıkıyor. Bu tohumlar ortalamayı aşağı çekiyor. Sabit PID'in başarılı olduğu 25 tohumda fark şöyle:
- kural −1,99 [−2,66; −1,38]
- LLM −0,57 [−1,22; +0,05]

### Final kıyas (final_test 4000–4029, n = 30, tek sefer)

**Normal sınıf** (başarı: maks.|e| ≤ 1 °C ve doyum ≤ %1):

| | Başarı [%95 GA] | E | ΔE, sabit PID'e göre [%95 GA] | ΔP | maks.\|e\| | Hedef değişikliği / koşu | TV F/V |
|---|---|---|---|---|---|---|---|
| Sabit PID | 28/30 [0,79; 0,98] | 50,94 | — | — | 0,62 | 0 | 0 |
| Kural | 30/30 [0,89; 1,00] | 49,16 | **−1,78** [−2,42; −1,16] | +12,6 | 0,73 | 54,5 | 29,9 |
| LLM | 30/30 [0,89; 1,00] | 50,59 | **−0,34** [−0,96; +0,28] | +5,9 | 0,79 | 23,9 | 10,0 |

- LLM ile kuralın farkı: ΔE +1,44 [+1,28; +1,60].
- Sabit PID'in başarılı olduğu 28 tohumda: kural −1,97 [−2,60; −1,38], LLM −0,57 [−1,16; +0,01].

**Arıza sınıfı** (başarı: maks.|e| ≤ 5 °C; doyum ayrıca raporlanıyor):

| | Başarı | E | ΔE, sabit PID'e göre [%95 GA] | Üst doyum | maks.\|e\| |
|---|---|---|---|---|---|
| Sabit PID | 30/30 | 50,02 | — | %9,50 | 4,75 |
| Kural | 30/30 | 49,01 | **−1,01** [−1,65; −0,44] | %1,03 | 1,61 |
| LLM | 30/30 | 50,41 | **+0,39** [−0,19; +0,94] | **%0,57** | **1,28** |

- **Ön ısıtıcı arızası (n = 16):**
  - Üst doyum: sabit PID %17,2, kural %1,91, LLM %1,07.
  - LLM'in doyumu kuraldan anlamlı biçimde düşük: −0,84 puan [−1,39; −0,36].
  - Bunun bedeli enerji: LLM'in E'si sabit PID'e göre +0,80 [+0,09; +1,49] daha yüksek.
- **Soğutma kaybı (n = 14):** Üç denetleyici de rahat geçiyor. LLM'in E farkı −0,08 [−0,94; +0,76].

<sub>Kaynak: `results/supervisor/llm_final/summary.txt`, `runs.csv`. Toplam 1.705 `claude -p` çağrısı (7 oturum); tamamlanan 60 birimde LLM hatası yok. Bir oturumdaki plan limiti hataları, yarım kalıp baştan koşulan birimde kaldı.</sub>

**Grafikler** (`python scripts/run_llm_figures.py`, LLM çağrısı yok; ayrıntılı yorum `RESULTS.md` §5'te):

![Sabit PID'e göre enerji farkı](results/supervisor/llm_final/figures/energy_diff.png)

![Arıza sınıfında doyum ve maks.|e|](results/supervisor/llm_final/figures/fault_sat_err.png)

![Ön ısıtıcı arızasında enerji–güvenlik takası](results/supervisor/llm_final/figures/preheater_tradeoff.png)

### Bulgular

1. **Güvenlik:**
   - Kural da LLM de final testte 60/60 başarılı.
   - Nominal noktadaki sabit PID normal sınıfta 28/30'da kaldı (val'de 25/30, Aşama 3a'nın val'inde 89/100); %95 ölçütünü güvenilir biçimde sağlamıyor.
2. **Enerji (projenin ana sorusu):**
   - En iyi sonucu basit kural tabanlı denetleyici veriyor.
   - LLM ajanı sabit PID'e göre anlamlı bir enerji kazancı sağlamıyor ve kuraldan tutarlı biçimde yaklaşık 1,4 kJ/mol B daha fazla harcıyor.
   - Bu sonuç pilotta, val'de ve finalde aynı çıktı.
3. **Sebep — muhafazakâr strateji:**
   - LLM'in uyguladığı tahmini pay medyanı 2,5 °C; korumanın yaklaşık 0,5 °C üstünde. Kural ise korumaya yaslanıyor.
   - Güvenlik katmanı LLM'e nadiren müdahale etti: normal sınıfta 1.150 karardan 2'sinde, arıza sınıfında 1.305 karardan 25'inde.
   - Ajan, enerjiyi güvenlik marjına ve sakin işletmeye harcıyor.
4. **LLM'in güçlü yanları:**
   - Arızada en düşük doyumu ve en düşük maks.|e| değerini veriyor.
   - Hedefleri kuraldan yaklaşık 2,3 kat daha seyrek değiştiriyor; F/V'nin toplam değişimi yaklaşık üçte bir.
   - Gerekçelerinde ön ısıtıcı arızasını T0 düşüşünden kendi teşhis ediyor.
5. **Maliyet:**
   - Normal koşu başına yaklaşık 34 gerçek çağrı; arıza koşularında yaklaşık 12, çünkü arıza öncesi önbellekten geliyor.
   - Ortalama gecikme yaklaşık 6 s; 10 dakikalık karar aralığı için sorun değil.

### Sınırlar

- **Tek yapılandırma:** Tek model, tek effort düzeyi, tek prompt ve tek hafıza tasarımı test edildi. Daha agresif bir prompt ya da hafıza, kuralın enerji kazancına yaklaşabilir; burada denenmedi.
- **Sınırlı örneklem:** Bütçe nedeniyle val 30 tohuma indirildi ve yapılandırma seçimi yapılmadı. n = 30'da %95 başarı ölçütü dar ayrışıyor (Wilson GA alt sınırı 0,89).
- **Önbellek paylaşımı:** Arıza ve normal koşular önbelleği paylaşıyor. Arıza öncesi kararlar iki sınıfta aynı olduğu için iki sınıfın sonuçları bağımsız değil.
- **Yeniden üretilebilirlik:** LLM yanıtları deterministik değil. Sonuçlar commit'lenmiş önbellekten birebir yeniden oynatılabilir, ama yeni bir koşu kararları bir ray adımı kadar farklı verebilir (değişkenlik ölçümü yukarıda).
- **Model tabanlı tahmin:** Kural ve LLM aynı tahminciyi kullanıyor; tahminler nominal cA0 ile hesaplanıyor. Ayrıca LLM aday listesinde ray noktalarını görüyor. Sonuç bu bilgi düzeyi için geçerli.

## Tohum kümeleri ve seçim süreci

| Küme | Tohumlar | n | Kullanım |
|---|---|---|---|
| Eğitim (`train`) | 1000–1009 | 10 | Ayar: PID tanılama/ayar, kural parametreleri; 3b'de hafızanın oluşturulması |
| Doğrulama (`val`) | 3000–3099 | 100 | Seçim: `margin_guard_C`; 3b'de LLM için final öncesi kontrol (3000–3029, seçim yok) |
| Geliştirme testi (`test`) | 2000–2029 | 30 | Aşama 2–3a değerlendirmeleri (geliştirme sırasında görüldü) |
| Final test (`final_test`) | 4000–4029 | 30 | Yalnızca final kıyasta bir kez; `run_llm_final.py --final` (Aşama 3b) |

**Neden dört küme var:**
- **2000–2029 artık "geliştirme testi".** Bu tohumlar Aşama 2'de PID'in güvenli payını, Aşama 3a'da kural sonuçlarını ve eşik duyarlılığını görmek için kullanıldı. Hangi eşiğin güvenli olduğu bu kümede görüldükten sonra seçim burada yapılsaydı, test sonucu iyimser olurdu (test kümesi sızıntısı).
- **Doğrulama kümesi büyük.** Seçim, %95 başarı ölçütüne yakın oranları ayırt edebilmeli. 10 eğitim tohumunda bütün adaylar %100 başarı verdiği için ayrım yapılamıyordu; n = 100'de %95 Wilson güven aralığının genişliği yaklaşık ±5 puan.
- **Final test kümesi yalnızca son kıyasta kullanıldı.** Ayarda, seçimde ve geliştirmede kullanılmadı. Sabit PID, kural tabanlı denetleyici ve LLM ajanı burada, sabitlenmiş yapılandırmalarla bir kez karşılaştırıldı (Aşama 3b). Sonuçlara bakılarak hiçbir ayar değiştirilmedi.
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

## LLM erişimi

Aşama 3b'de Anthropic API anahtarı kullanılmadı. LLM çağrıları Claude Code'un `claude -p` komutuyla, kullanıcının Claude planı üzerinden yapıldı; bunun için `claude` CLI'ının kurulu ve oturumunun açık olması yeterli.

Arka uç değiştirilebilir. İleride bir API ya da yerel model (ör. Ollama) arka ucu eklenirse gizli bilgiler proje kökündeki `.env` dosyasında tutulmalı. `.env` dosyası `.gitignore` içinde, bu yüzden **asla commit'lenmez**.
