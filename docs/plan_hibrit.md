# Plan — Aşama 3c: hibrit denetleyici (kural varsayılan, arızada LLM danışman)

Durum: **taslak, onay bekliyor.** Bu aşamada kod yazılmadı, LLM çağrısı yapılmadı.

## 0. Amaç ve hipotezler

Aşama 3b'nin bulgusu:
- **Dengeli işletmede kural yeter.** Kural, LLM'den yaklaşık 1,4 kJ/mol B daha az enerji harcıyor.
- **LLM'in artısı ön ısıtıcı arızasında.** Kurala göre daha az doyum ve daha küçük en kötü sapma sağlıyor.
- **Bu artının kaynağı belli değil.** LLM'in avantajı yalnızca arızada daha büyük pay tutmasından da geliyor olabilir. Daha büyük hedefli bir kural da arızada düşük doyum veriyor; bu, eğitimdeki hafıza tablosunda görülüyor.

Hibrit denetleyici iki tarafın iyi yanını birleştirmeyi hedefliyor. Normal zamanda kural çalışır; bir arıza belirtisi görülünce LLM danışman olarak devreye girer.

Önceden kayda geçirilen hipotezler (test kümesine bakılmadan sabitlenir):

| | Hipotez | Ölçüt (test kümesi, eşleştirilmiş %95 GA) |
|---|---|---|
| H1 | Normal sınıfta hibrit, kurala göre enerjide **kötü değil** | ΔE(hibrit − kural) GA üst sınırı ≤ +0,3 kJ/mol B |
| H2 | Ön ısıtıcı arızasında hibrit, kuraldan **daha güvenli** | Δüst doyum(hibrit − kural) GA üst sınırı < 0 |
| H3 | Hibritin artısı **yalnızca "tespit + sabit pay artışı"ndan gelmiyor** | Ön ısıtıcı arızasında hibrit, Kontrol-B'ye göre doyumda ya da E'de anlamlı biçimde iyi |
| G | Güvenlik | Hibrit, her iki sınıfta başarı ≥ %95 (Wilson alt sınırı raporlanır) |

H3 projenin dürüstlüğü için kritik. Kontrol-B, LLM'siz bir karşılaştırma koludur: aynı arıza dedektörü alarm verince kuralın hedef payını sabit bir miktar artırır (bkz. §5). H3 reddedilirse sonuç şu olur: "LLM'e gerek yok; arızayı tespit edip payı büyütmek yeterli." Bu da geçerli ve değerli bir sonuç.

## 1. Arıza belirtisinin tanımı (dedektör)

### 1.1 Sinyaller

Dedektör, `Observation` ile aynı bilgi kısıtına tabidir: yalnızca ölçülebilir büyüklükleri kullanır. cA0, κ, tohum, arıza türü ve zaman bilgisi dedektöre de girmez. Aday sinyaller (pencereler: kısa 2 dk, orta 10 dk, uzun 30 dk):

| # | Sinyal | Tanım | Hedeflediği arıza | Normal sınıfta beklenen davranış |
|---|---|---|---|---|
| S1 | **T0 düşüşü** | ort. T0(kısa) − ort. T0(uzun) < −δ₁ | ön ısıtıcı (3–5 °C ani düşüş) | Basamak en fazla ±1 °C, OU σ 0,5 °C ve yavaş; δ₁ ≈ 1,8–2,2 °C güvenli olmalı |
| S2 | **T0 zarf dışı** | ort. T0(kısa) < T0_nom − (2,5 + δ₂) | ön ısıtıcı | Normal T0 zarfı ±2,5 °C (config); zarf altı normalde **imkânsız** (gürültü payı δ₂ ≈ 0,3) |
| S3 | **Alt doyum** | sat_lo_frac_short > a_lo | soğutma kaybı (κ 0,1–0,5) | Normal κ ≥ 0,7 → alt sınır ≤ −6.300 kJ/sa, işletme Q̇K ≈ −1.000; normalde alt doyum ≈ 0 |
| S4 | **Kalıcı üst doyum** | sat_hi_frac_mid > a_hi | her ikisi (pay tükenmesi) | Kural korumaya yaslandığı için normalde de ara sıra olabilir; yalnız destekleyici sinyal |
| S5 | **Kalıcı sapma** | \|ort. e(orta)\| > b | her ikisi | Rampa geçişlerinde kısa süreli e olabilir; orta pencere ile filtrelenir |
| S6 | **Tahmin–ölçüm uyumsuzluğu** | \|pay_gözlenen − pay_tahmini\| > m, orta pencere ortalaması | soğutma kaybı, büyük cA0 sapması | 3b hafızasında normal sınıfta da ~0,2–0,4 °C fark var (nominal cA0 varsayımı); eşik bunun üstünde |

**`margin_low` tetikleyicisi alarm için kullanılmaz.** Kural normal işletmede de korumaya yaslandığı için bu tetikleyici normal koşularda koşu başına onlarca kez ateşleniyor (3b: kural normalde ~50/koşu). Arıza belirtisi olarak hiçbir ayırt ediciliği yok.

### 1.2 Karar kuralı ve yanlış alarm / kaçırma dengesi

- **Alarm:** S1 ∨ S2 ∨ S3 ∨ (S4 ∧ S5) ∨ (S6 ∧ (S4 ∨ S5)). Güçlü tekil sinyaller (S1–S3) tek başına yeter; zayıf sinyaller ancak birlikte alarm üretir.
- **Kalıcılık filtresi:** Bir koşulun alarm üretmesi için ardışık en az *k* örnekte (Ts = 10 s) sağlanması gerekir; *k* ≈ 3–6, yani 30–60 s. Tek örneklik gürültü sıçramalarını eler.
- **Hedefler** (kalibrasyonda sağlanmalı, test kümesine bakmadan):
  - **Yanlış alarm:** normal sınıfta alarm veren koşu oranı ≤ %10 ve koşu başına ortalama alarm sayısı ≤ 0,15.
  - **Tespit:** ön ısıtıcı arızalarının ≥ %95'i başlangıçtan sonra ≤ 5 dk içinde tespit edilmeli.
  - **Soğutma kaybı:** yalnızca "işletmeyi etkileyen" olaylar hedeflenir. Bunlar, sabit PID ya da kural koşusunda o olay sırasında alt doyum veya |e| > 0,5 °C görülen olaylar. Görünmeyen soğutma kayıplarının (κ ≈ 0,5) tespiti gerekli değil; 3b'de de gözleme yansımadılar.
- **Denge seçimi:** Yanlış alarmın bedeli belli: gereksiz LLM çağrısı ve muhafazakâr işletmenin enerji kaybı (~1,4 kJ/mol B × alarm süresi oranı). Kaçırmanın bedeli doyum ve sapmadır. Öncelik kaçırmamaktır. Tespit hedefi tutturulduktan sonra yanlış alarm en aza indirilir.

### 1.3 Kalibrasyon yolu (LLM'siz, ücretsiz)

1. **Yer gerçeği etiketleri:** `DisturbanceProfile.fault` alanı (type, t_start, t_end). Bu bilgi **yalnızca çevrim dışı kalibrasyonda** kullanılır; hiçbir zaman gözleme ya da dedektöre girmez (bir test bunu denetleyecek).
2. **Veri:**
   - **Kural koşuları:** Deterministik ve ücretsiz. Dedektör her örnekte çalışmalı, ama loglar yalnızca karar anlarındaki gözlemleri içeriyor. Bu yüzden kalibrasyon log yerine kural koşularının yeniden simülasyonuyla yapılır. Koşular train (1000–1009) ve yeni kalibrasyon kümesi (§4) üzerinde, normal ve arıza sınıflarıyla yapılır.
   - **Mevcut 3b LLM logları:** pilot train arıza 1000–1002, val normal 3000–3029, final 4000–4029. Bunlar ek kontrol olarak kullanılır: LLM'in yarattığı işletme noktalarında (daha büyük pay) dedektör aynı davranıyor mu? Final logları artık "görülmüş" veridir ve yeni test kümesinden bağımsızdır, bu yüzden kalibrasyon için kullanılabilir. Bu kullanım belgelenir.
3. **Yöntem:** Eşik ızgarası taranır: δ₁, δ₂, a_lo, a_hi, b, m, k. Her nokta için yanlış alarm oranı, tespit oranı ve tespit gecikmesi hesaplanır (ROC benzeri tablo). Hedefleri sağlayan noktalar arasından en düşük yanlış alarm oranlı olan seçilir.
4. **Kalibrasyon sonuçları:** Yalnızca kalibrasyon kümesinde raporlanır. Eşikler config'e (`[hybrid]` bölümü) sabitlenir ve test kümesi koşulmadan önce commit'lenir.

## 2. LLM'in devreye girişi ve çıkışı

Danışmanın üç durumu var: **KAPALI** (kural tek başına), **AKTİF** (danışman önerileri uygulanıyor) ve **SOĞUMA** (kurala dönüş).

- **Giriş:** Kalıcılık filtresini geçen bir alarm durumu KAPALI'dan AKTİF'e geçirir. Geçişte LLM **hemen** çağrılır; bu bir olay kararı sayılır ve 2 dk'lık bekleme kuralı uygulanmaz.
- **AKTİF süresince çağrılar:** İki çağrı politikası düşünülüyor; çağrı yükleri §6'da.
  - **P1 (önerilen):** LLM şu anlarda çağrılır:
    - AKTİF'e giriş anı
    - her 10 dk'lık periyodik karar
    - yeni bir sinyal türünün ilk kez alarm vermesi (ör. S1'den sonra S4)

    Aradaki olay kararlarını kural, LLM'in son önerisiyle verir.
  - **P2:** AKTİF süresince her karar anında LLM çağrılır (3b ile aynı yoğunluk).
- **Çıkış ve histerezis:**
  - **AKTİF'ten SOĞUMA'ya:** Tüm alarm koşulları sürekli olarak en az T_temiz ≈ 10 dk temiz kalınca geçilir. Çıkış eşikleri giriş eşiklerinden gevşek değil, daha sıkıdır. Örneğin S1 için çıkış şartı ort. T0(kısa) − ort. T0(uzun) > −δ₁/2 olur; bu, açılıp kapanmayı önler.
  - **SOĞUMA:** Süresi T_soğuma ≈ 10 dk. Bu sürede LLM çağrılmaz. Kural, LLM'in son hedef payından kendi hedefine rampayla iner; adım başına en fazla 0,25 °C/2 dk. Bu sürede yeni bir alarm gelirse doğrudan AKTİF'e dönülür ve LLM çağrılır.
  - **SOĞUMA'dan KAPALI'ya:** Soğuma süresi dolunca geçilir.
- **Üst sınır:** Bir koşuda AKTİF kalınan toplam süre ve çağrı sayısı izlenir. Örneğin tek bir alarm olayında 15'ten fazla çağrı yapılırsa bu kayda geçer ve P1'e zorlanır. Bu bir bütçe ve kaçak koruması.
- **Yerleşim:** Tüm durum makinesi yeni bir `HybridSupervisor` içinde olur. Runner, güvenlik katmanı, rampa ve PID değişmez. Dedektörün her örnekte çalışabilmesi için runner'a küçük, geriye uyumlu bir "izleme" kancası gerekiyor. Bu kanca kullanılmadığında 3a/3b sonuçları birebir korunmalı; bunu bir test denetleyecek.

## 3. LLM'in rolü

### 3.1 Önerilen eylem alanı: hedef pay (A1)

AKTİF durumda LLM tek bir sayı önerir: **hedef pay c\*** [°C], izin verilen aralık [margin_guard_C, margin_guard_C + 2,0] = [2,0; 4,0]. İsteğe bağlı olarak "hold" (mevcut hedefi koru) ve kısa bir gerekçe de verebilir.

- **Kural bunu nasıl uygular:** Öneriyi alır, ölçülen T0'a göre ray noktasını seçer: c = c\* − (T0 − T0_nom). Kendi histerezisini ve güvenlik katmanını uygular. Kural değişmez; yalnızca hedef payı LLM'den gelir.
- **Sınırlama:**
  - Aralık dışındaki öneri kırpılır ve kayda geçer.
  - Ardışık iki öneri arasındaki değişim ≤ 1,0 °C olur, büyük sıçramalar engellenir.
  - Güvenlik katmanı her zaman en son söz sahibidir.
- **Neden A1:**
  - LLM'in katkısı tek bir sayıya iner. Bu yüzden Kontrol-B (sabit pay artışı) ile doğrudan, aynı eylem alanında karşılaştırılabilir ve H3 temiz test edilir.
  - Kural ile LLM'in birbirine karşı salınması zorlaşır.
  - Yanıt kısa olduğu için çağrı başına çıktı tokenı azalır.

### 3.2 Alternatif: serbest eylem (A2, 3b ile aynı)

LLM, 3b'deki gibi serbest (F/V, T_sp) önerir. Bu, 3b ile doğrudan karşılaştırılabilir, ama H3'ü bulanıklaştırır ve hibrit ile kural arasında daha fazla etkileşim riski taşır. **Önerim A1**; A2 ancak A1 sonuçları ilginç çıkarsa ek bir deney olarak düşünülmeli.

### 3.3 3b altyapısından yeniden kullanılanlar

| Bileşen | Yeniden kullanım |
|---|---|
| `ClaudeCLIBackend` (`claude -p`), yalıtım, ortam temizliği | Olduğu gibi |
| `LLMSupervisor` çağrı/yeniden deneme/hata → hold/`LLMUnavailable`/`max_calls` mantığı | Olduğu gibi; hibrit onu "danışman" olarak sarar |
| `ResponseCache` (gzip, iş parçacığı güvenli), `.jsonl.gz` loglar, `llm_log_stats` | Olduğu gibi. Prompt değiştiği için önbellek anahtarları yeni; 3b önbelleği isabet vermez |
| `run_llm_val.py` / `run_llm_final.py` parçalı, kaldığı yerden süren koşu yapısı | Yeni bir `run_hybrid_*.py` için şablon |
| Gözlem serileştirmesi (yuvarlama, sıralı anahtarlar), yasak alan testleri | Olduğu gibi; gözleme yalnızca dedektör durumu eklenir (§3.4) |
| Sistem promptu | **Yeni sürüm** (`PROMPT_VERSION = "3c-v1"`): görev "arıza sırasında hedef payı öner"; şema A1 |
| Hafıza | Yeniden üretilir: arıza olaylarında farklı hedef paylarla kuralın sonuçları (yalnız train + kalibrasyon kümesi) |

### 3.4 Gözleme eklenenler

Gözleme yalnızca dedektör durumu eklenir:
- hangi sinyaller aktif (S1–S6 bayrakları)
- alarmın kaç dakikadır sürdüğü
- LLM'in bir önceki önerisi

Tohum, zaman ve arıza türü yine yasak. Dedektörün "ön ısıtıcı arızası olabilir" gibi bir sınıflandırma yapması yok; LLM bunu sinyallerden kendisi çıkarır.

## 4. Tohumlar

Mevcut dört küme (train 1000–1009, test 2000–2029, val 3000–3099, final 4000–4029) **görülmüş** sayılır; yeni test için kullanılmaz. Yeni kümeler `[seeds]`'e eklenir. `SeedSettings.assert_disjoint()` ve test genişletilir.

| Küme | Tohumlar | n | Kullanım |
|---|---|---|---|
| `train` (mevcut) | 1000–1009 | 10 | Hafıza üretimi, LLM duman testi |
| `hybrid_calib` (yeni) | 5000–5059 | 60 | Dedektör eşikleri, Kontrol-B'nin pay artışı, hibrit parametreleri (T_temiz, T_soğuma, P1/P2); **LLM'siz** kalibrasyon + küçük bir LLM pilotu |
| `hybrid_test` (yeni) | 6000–6059 | 60 | **Tek sefer**, hipotez testi; `--final` benzeri bayrakla korunur |

- **Sınıflar:** Her iki kümede normal ve arıza sınıfı birlikte koşulur. Arıza türü eşit olasılıkla seçildiği için n = 60'ta her alt grupta yaklaşık 30 koşu olur. 3b'de alt gruplar 14 ve 16'ydı; bu, H2 ve H3 için güç sağlar.
- **Neden n = 60:** Hibritte LLM yalnızca alarm sırasında çağrılır, bu yüzden 3b'den çok daha ucuz. Büyük n'nin bedeli küçük, ama alt gruplardaki istatistiksel güç belirgin biçimde artar.

## 5. Karşılaştırma

Kollar (hepsi `hybrid_test` tohumlarında, normal ve arıza sınıfı, eşleştirilmiş):

| Kol | Tanım | LLM çağrısı |
|---|---|---|
| Sabit PID | Nominal, denetleyicisiz | yok |
| Kural | 3a (`rule_params.json`) | yok |
| **Kontrol-B** | Kural + aynı dedektör; alarm/AKTİF'te hedef pay sabit Δc kadar artırılır. Δc kalibrasyon kümesinde seçilir (ör. {0,5; 1,0; 1,5} °C); aynı soğuma mantığı uygulanır | yok |
| LLM (3b) | Aşama 3b yapılandırması, değiştirilmeden | çok (aşağıda) |
| **Hibrit** | Kural + dedektör + LLM danışman (A1, P1) | yalnız alarmda |

**Metrikler 3b ile aynı:**
- başarı (sınıfa özgü ölçüt), E, P, maks.|e|
- üst ve alt doyum
- hedef değişikliği sayısı, TV F/V ve TV T_sp
- güvenlik katmanı müdahaleleri

Hibrite özgü ek metrikler:
- tespit oranı ve gecikmesi (çevrim dışı yer gerçeğiyle)
- yanlış alarm/koşu
- AKTİF süre oranı
- çağrı/koşu, gecikme, LLM hatası

**Raporlama:**
- Sabit PID'e ve kurala göre eşleştirilmiş farklar (bootstrap %95 GA); başarı için Wilson.
- Arıza türü alt grupları ayrı.
- H1–H3 ve G için önceden tanımlı ölçütler (§0), test kümesi açılmadan sabitlenir.
- Grafikler `run_llm_figures.py` stilinde: sabit PID gri, kural mavi, LLM turuncu, yeni kollar için aynı paletten sırayla yeni renk.

**LLM (3b) kolunun bedeli:** 3b yapılandırması her karar anında çağrılır. 60 tohumda normal ve arıza sınıfı yaklaşık 60 × (34 + 12) ≈ **2.800 çağrı** tutar. Bu, deneyin geri kalanından pahalı. Seçenekler:
- **(a)** LLM-3b'yi `hybrid_test`'in ilk 30 tohumunda koşmak: yaklaşık 1.400 çağrı.
- **(b)** LLM-3b'yi yeniden koşmamak. 3b sonuçları final kümesinden **eşleştirilmemiş** ek bilgi olarak raporlanır; ana kıyas hibrit ile kural ve Kontrol-B arasında yapılır.
- **(c)** Tam 60 tohum.

**Önerim (a):** Eşleştirilmiş bir LLM-3b referansı sağlar ve bütçeyi makul tutar. Açık soru olarak §7'de.

## 6. Tahmini LLM çağrı sayısı ve 5 saatlik pencere

Varsayımlar:
- Bir pencerede güvenle yaklaşık 450 çağrı yapılabiliyor; 3b'de boş pencere başına ~500–540 ölçüldü.
- Ön ısıtıcı arızası 30–60 dk sürüyor, üstüne ~10 dk toparlanma ve 10 dk temizlik gerekiyor. AKTİF süre yaklaşık 50–80 dk.
- "İşletmeyi etkileyen" soğutma kaybı yaklaşık 20–40 dk AKTİF kalıyor ve arıza koşularının yarısından azında görülüyor.

| Kalem | P1 (önerilen) | P2 (her karar) |
|---|---|---|
| Ön ısıtıcı olayı başına çağrı | ~6–9 | ~20–30 |
| Görünür soğutma kaybı olayı başına | ~3–5 | ~8–15 |
| Yanlış alarm başına (normal sınıf) | ~2 | ~3–5 |
| `hybrid_test` hibrit, arıza (60 koşu) | ~300–400 | ~900–1.300 |
| `hybrid_test` hibrit, normal (60 koşu; ≤0,15 alarm/koşu) | ~20 | ~40 |
| LLM pilotu (train + `hybrid_calib` alt kümesi, P1 ayarı) | ~150 | ~300 |
| **Hibrit toplamı** | **~500–600** | **~1.250–1.650** |
| + LLM (3b) kolu, seçenek (a) | +~1.400 | +~1.400 |
| **Genel toplam** | **~1.900–2.000** | **~2.650–3.050** |
| **5 saatlik pencere (~450 çağrı)** | **~4–5** (yalnız hibrit: ~1–2) | **~6–7** (yalnız hibrit: ~3–4) |

Kalibrasyon, Kontrol-B, sabit PID ve kural LLM'siz yapılır; plan kotasına dokunmaz. Gerçek çağrı sayısı pilotta ölçülür ve bu tablo pilottan sonra güncellenir.

## 7. Riskler ve açık sorular

### Riskler

1. **Dedektör ayırt edemezse:** Normal sınıfta yanlış alarm çok olursa hibrit sık sık muhafazakâr moda geçer ve H1 (enerjide kötü değil) tutmayabilir. Kalibrasyonda yanlış alarm hedefi sağlanamazsa test öncesi durup yeniden plan yapılır.
2. **Görünmeyen soğutma kaybı:** κ ≈ 0,5 olan olaylar gözleme yansımıyor; tespit edilemezler. Bu bir eksiklik değil, ama "tespit oranı" bu ayrımla raporlanmalı.
3. **H3 reddedilebilir:** Kontrol-B, hibrit kadar iyi çıkabilir. Bu durumda LLM'in katma değeri yok demektir. Önceden kabul edilmiş geçerli bir sonuçtur; yine de raporlanır.
4. **Etkileşim/salınım:** Kural histerezisi, LLM hedefi ve soğuma rampası birbiriyle çakışabilir. Sahte istemciyle (ör. her çağrıda farklı uç değer veren bir LLM) kararlılık testleri yazılmalı.
5. **Yeni prompt:** Yeni prompt test edilmemiş bir yapılandırma. LLM aşırı muhafazakâr kalabilir, örneğin hep c\* = 4,0 önerebilir. Pilotta öneri dağılımına bakılır. Prompt yalnızca train ve kalibrasyon kümesinde ayarlanır.
6. **Plan kotası:** 5 saatlik ve haftalık limitler. Kaldığı yerden süren koşular ve `--llm-max-calls` tavanı bunu yönetir. Haftalık kota, 3b'den sonra daha az boşluk bırakmış olabilir.
7. **Yer gerçeği sızıntısı:** Arıza etiketleri yalnızca çevrim dışı metriklerde kullanılabilir. Gözlemde, dedektörde ve promptta olmadıklarını bir test denetlemeli.
8. **Runner değişikliği:** Dedektör için gereken izleme kancası 3a/3b sonuçlarını değiştirmemeli. Bunu kancasız koşuda bit düzeyinde eşitlik testi denetler.

### Açık sorular (sizin kararınız)

1. **Eylem alanı:** A1 (yalnızca hedef pay, önerim) mi, A2 (serbest F/V, T_sp) mi?
2. **Çağrı politikası:** P1 (giriş + 10 dk'da bir + yeni sinyal, önerim) mi, P2 (her karar) mi?
3. **LLM (3b) kolu:** (a) 30 tohum eşleştirilmiş (önerim), (b) yeniden koşmamak, (c) 60 tohum?
4. **n:** `hybrid_test` için 60 tohum yeterli mi? Bütçe izin verirse 90 tohum alt grup gücünü artırır.
5. **H1 eşiği:** Normal sınıfta "kötü değil" eşiği +0,3 kJ/mol B uygun mu?
6. **Kontrol-B'nin Δc'si:** Kalibrasyon kümesinde seçilecek. Aday aralık {0,5; 1,0; 1,5} °C uygun mu?
7. **Ollama:** Planlanan yerel model kolu bu deneye mi eklensin, sonra mı?

## 8. Aşamalar ve onay noktaları

| Adım | İçerik | LLM | Onay |
|---|---|---|---|
| 3c-0 | Bu plan; açık soruların yanıtlanması | — | **✔ sizden** |
| 3c-1 | Yeni tohum kümeleri; dedektör, durum makinesi, `HybridSupervisor`, Kontrol-B; runner izleme kancası; testler (sahte istemci, sızıntı, bit düzeyinde geriye uyumluluk) | yok | sonuçları gösteririm |
| 3c-2 | Dedektör kalibrasyonu (`hybrid_calib` + train + 3b logları, LLM'siz); ROC tablosu; eşikler ve Kontrol-B Δc seçimi; config'e sabitleme | yok | **✔ sizden**, eşikler test öncesi dondurulur |
| 3c-3 | Hibrit LLM pilotu (train + `hybrid_calib` alt kümesi, ~150 çağrı); öneri dağılımı ve çağrı sayısı; §6 tahmininin güncellenmesi | ~150 | **✔ sizden** |
| 3c-4 | `hybrid_test` (6000–6059), tüm kollar, tek sefer, kaldığı yerden süren koşu | ~500–2.000 | her pencere öncesi tavan sizden |
| 3c-5 | Raporlama: README/RESULTS.md bölümü ve grafikler; commit sizin onayınızla | yok | **✔ sizden** |

## 9. 3c-1 uygulama notları (2026-12-14)

Kararlar: eylem alanı **A1**, çağrı politikası **P1**. LLM-3b kolunun tohum sayısı **açık** (§5, §7).

**Uygulanan:**
- `[seeds]`'e `hybrid_calib` (5000–5059) ve `hybrid_test` (6000–6059) eklendi; kesişmezlik testle denetleniyor.
- `[hybrid]` config bölümü eklendi. `det_*` eşikleri ve `control_b_delta_C` şimdilik yer tutucu; 3c-2'de kalibre edilecek.
- `supervisor/detector.py`: S1–S6, kalıcılık, birleşim kuralı, çıkış histerezisi; çevrim dışı `detection_metrics`.
- `supervisor/hybrid.py`:
  - `HybridSupervisor`: KAPALI/AKTİF/SOĞUMA durum makinesi, A1 kırpma ve adım sınırı, P1 çağrıları.
  - `LLMAdvisor`: 3b çağrı altyapısı; şema `ADVICE_SCHEMA`, prompt sürümü `3c-v1`.
  - `FixedAdvisor`: Kontrol-B.
  - `build_hybrid`.
- `RuleSupervisor.decide_target`: kural artık dışarıdan verilen bir hedefle karar verebiliyor; kendi aritmetiği değişmedi.
- Runner'a isteğe bağlı kancalar eklendi: `attach`, `monitor`, `uses_index`, `run_extras`. Kancası olmayan denetleyicilerde eski kod yolu birebir korunuyor.
- `LLMSupervisor` artık şema, doğrulayıcı ve prompt sürümünü parametre olarak alıyor. Varsayılanlar 3b ile aynı; 3b önbelleğinin aynen yeniden oynatılabildiği bir testle denetleniyor.

**Doğrulama:**
- 13 yeni test (`tests/test_hybrid.py`), sahte danışmanla; LLM çağrısı yok. Toplam 74 test geçiyor.
- Commit'li 3a ve 3b sonuçları (eval_test CSV/PNG, llm_val ve llm_final özetleri) birebir yeniden üretildi.

**Uygulama sırasında düzeltilenler:**
1. **Çıkış kuralı:** İlk sürümde herhangi bir sinyalin sıkılaştırılmış eşiği tek başına "kirli" sayılıyordu. Tahmin–ölçüm uyumsuzluğu (S6) normalde de 0,2–0,4 °C olduğu için temizlik sayacı sürekli sıfırlanıyor, alarm hiç bitmiyordu. Artık çıkış, alarmla aynı birleşim kuralını kullanıyor: zayıf sinyal tek başına çıkışı engellemiyor.
2. **Soğuma başlangıcı:** Hiç öneri yokken (ör. tüm çağrılar hatalı) soğuma koruma eşiğinden başlıyordu. Artık doğrudan kuralın kendi hedefinden başlıyor.

**Ön gözlemler** (yalnızca train tohumları; yer tutucu eşiklerle; kalibrasyon değildir):
- Normal sınıfta 0 alarm. Ön ısıtıcı arızalarının 6/6'sı yaklaşık 2 dk'da tespit edildi. Soğutma kayıplarının (κ 0,15–0,31) 0/4'ü tespit edildi; gözleme yansımıyorlar.
- Ön ısıtıcı olayı başına AKTİF süre yaklaşık 65 dk, danışman çağrısı yaklaşık 9,5. §6 tahmini (6–9) biraz düşük kalmış. Hibritin kendi bütçesi yaklaşık 450–500 çağrı, yani 1 pencere civarı.
- **H2 için risk:** Kuralın train ön ısıtıcı arızalarındaki üst doyumunun yalnızca %9'u ilk 2 dk'da; %39'u 2–5 dk'da, %49'u 5–15 dk'da. Yani doyum çoğunlukla tespitten **sonra** oluşuyor. Buna rağmen Kontrol-B (+1 °C) doyumu kurala göre neredeyse hiç azaltmadı (%1,47'ye karşı %1,51).
  - Olası açıklama: T0 düştüğünde güvenlik katmanı payı zaten yükseltiyor. Darboğaz hedef pay değil, rampa hızları (T_sp 0,2 °C/dk, F/V 0,5 (1/sa)/dk). Daha büyük hedef geçişi hızlandırmıyor.
  - 3b LLM'inin arızadaki avantajı ise payı **önceden** büyük tutmasından geliyordu; tepkisel bir hibrit bunu taklit edemez.
  - 3c-2'de kalibrasyon kümesinde ayrıca incelenmeli. Seçenekler (karar sizin):
    - (a) H2'yi olduğu gibi test etmek (olumsuz sonuç da geçerli);
    - (b) daha büyük Δc ve LLM aralığını kalibrasyonda denemek;
    - (c) yalnız AKTİF'te farklı rampa hızlarına izin vermek. Bu güvenlik yapılandırmasını değiştirir, ayrı karar gerekir.

## 10. 3c-2 kalibrasyon sonuçları (2026-12-14; LLM çağrısı yok)

Karar: **H2 olduğu gibi test edilecek (a)**. 3b'nin güvenlik ayarları ve değişim hızları aynen korunuyor (c yok). Daha büyük Δc ve daha geniş LLM aralığı bu ayarlar içinde denenebilir (b).

- **Komut:** `python scripts/run_hybrid_calibrate.py`
- **Çıktılar:** `results/hybrid/calibration/` — `summary.txt`, `selection.json`, `detector_grid.csv`, `detector_feasible_top.csv`, `controlb.csv`, `controlb_runs.csv`
- **Tohumlar:** train 1000–1009 ve hybrid_calib 5000–5059 (n = 70), normal ve arıza sınıfı. Bu 70 arıza koşusunun 35'i ön ısıtıcı, 35'i soğutma kaybı; soğutma kayıplarından yalnızca **1'i** işletmeyi etkiliyor.

### Dedektör

2.187 eşik bileşimi tarandı; 1.296'sı kısıtları sağladı. Sinyaller güçlü biçimde ayrışıyor.

**Seçilen bileşim:**

| Parametre | Değer |
|---|---|
| det_T0_drop_C | 2,0 |
| det_T0_below_env_C | 0,6 |
| det_sat_lo_frac | 0,1 |
| det_sat_hi_frac | 0,3 |
| det_err_C | 0,7 |
| det_mismatch_C | 1,0 |
| det_persist_n | 9 (90 s) |

**Sonuçları:**
- Normal sınıfta yanlış alarm 0/70 koşu; arıza koşularında, arıza başlamadan önce de 0.
- Ön ısıtıcı arızalarının 35/35'i 5 dk içinde tespit edildi; gecikme ortalama 2,5 dk, en fazla 3 dk.
- İşletmeyi etkileyen tek soğutma kaybı tespit edildi.

**Seçim kuralının nihai sırası:**
1. en az yanlış alarm
2. en yüksek tespit (planın önceliği: kaçırmamak)
3. en yüksek soğutma tespiti
4. en tutucu eşikler
5. en kısa gecikme

**Seçim kuralı nasıl bu hale geldi:** Kural yalnızca kalibrasyon kümesine bakılarak iki kez düzeltildi; hybrid_test'e hiç bakılmadı. Düzeltmeler betikte belgelendi.
- İlk sürümde eşitlikler ızgara sırasıyla bozuluyordu. Bu, ~30 s kazanç için en duyarlı eşikleri seçiyordu.
- İkinci sürüm tutuculuğu tespitten önce koyuyordu. Bu, kısıt sınırına itiyordu: tespit 0,971'e düştü ve bir arıza 30 dk gecikmeyle yakalandı.

### Kontrol-B

Seçilen dedektörle kapalı çevrimde; ön ısıtıcı arızası, n = 35:

| Kol | Üst doyum | E | Hedef değişikliği/koşu |
|---|---|---|---|
| Sabit PID | %17,82 | 49,19 | 0 |
| Kural | %2,46 | 48,85 | 52,9 |
| Kontrol-B, Δc = 0,5 | %2,40 | 48,93 | 51,1 |
| Kontrol-B, Δc = 1,0 | %2,40 | 48,99 | 49,1 |
| Kontrol-B, Δc ≥ 2,0 | %2,40 | 49,22 | 48,1 |

- Normal sınıfta hiç alarm olmadığı için Kontrol-B kuralla aynı: E 49,10, başarı 70/70.
- **Seçilen: Δc\* = 0,5 °C.** Doyum Δc'den bağımsız olduğu için en küçük Δc seçildi.
- **LLM aralığı:** `advice_span_C` = max(2,0; Δc\* + 1,0) = **2,0**; yani [2,0; 4,0] °C, değişmedi.

### H2 ve H3 için önemli öngörü

Bu öngörü test öncesi, yalnız kalibrasyon verisine dayanıyor.

- Tepkisel pay artışı, ön ısıtıcı arızasında doyumu kurala göre yalnızca **~0,06 puan** azaltıyor.
- Δc ≥ 2'de sonuçlar birebir aynı: ray uç noktası ve değişim hızı sınırı bağlayıcı.
- A1'de LLM yalnızca bu aralıkta [2; 4] bir hedef pay seçebildiği için hibritin doyum kazancı büyük olasılıkla Kontrol-B ile aynı düzeyde kalacak; bu bir kanıt değil, güçlü bir beklenti.
- Bu yüzden **H2'nin (kurala göre anlamlı doyum azalması) ve H3'ün reddedilmesi muhtemel.**
- Sebep 3c-1'deki tanıyla aynı: 3b LLM'inin arızadaki avantajı payı **önceden** büyük tutmasından geliyordu; tepkisel bir danışman bunu güvenlik ayarları değişmeden taklit edemez.
- Bu, deneyin kendisi açısından değerli bir sonuç. Ama LLM pilotu (3c-3) ve testi (3c-4) için plan kotası harcamadan önce ayrıca karar verilmeli.

**Dondurma:** Henüz yapılmadı. Onay gelince `python scripts/run_hybrid_calibrate.py --write-config` seçilen değerleri config `[hybrid]` bölümüne yazar.

## 11. 3c-3 LLM pilotu (2026-12-14)

**Dondurma:**
- `run_hybrid_calibrate.py --write-config` ile config `[hybrid]` bölümüne şunlar yazıldı ve donduruldu:
  - dedektör eşikleri
  - Δc\* = 0,5 °C
  - advice_span_C = 2,0
- Dedektör birim testi artık eşikleri config'ten okuyor. 74 test geçiyor.

**Pilot kurulumu:**
- **Komut:** `python scripts/run_hybrid_pilot.py --llm-max-calls 150`
- **Çıktılar:** `results/hybrid/pilot/`, LLM logları `.jsonl.gz`, önbellek `results/llm/cache/hybrid_responses.jsonl.gz`. Proje kuralı gereği ikisi de commit'lenecek.
- **Tohumlar:** 14 ön ısıtıcı arızalı tohum: train'den 6, hybrid_calib'den ilk 8. Her biri arıza ve normal sınıfta koşuldu. Arıza türü yalnızca tohum seçiminde kullanıldı.
- **Yapılandırma:** Opus 5.5, effort low, hafıza yok.

**Çağrılar:**
- 119 `claude -p` çağrısı yapıldı, LLM hatası olmadı; ortalama gecikme 5,0 s.
- Arıza koşusu başına 8,5 çağrı: 14 giriş, 24 yeni sinyal, 81 periyodik. Normal sınıfta hiç çağrı olmadı (0 alarm).

**Tespit:** 14/14, ortalama 2,5 dk.

**Öneriler:**
- 80 "set", 39 "hold".
- Önerilen pay: medyan 3,0 °C, Ç1 2,5, Ç3 4,0. Dağılım: 2,0 → 12, 2,5 → 11, 3,0 → 22, 3,5 → 3, 4,0 → 32.
- Gerekçeler tutarlı: LLM T0 düşüşünü ve doyumu gerekçe gösterip payı 3–4 °C'ye çıkarıyor, T0 durulunca enerji için 2,0–2,5 °C'ye indiriyor.

**Sonuçlar (ön ısıtıcı, n = 14):**

| Kol | Başarı | E | Üst doyum | maks.\|e\| |
|---|---|---|---|---|
| Kural | 14/14 | 48,97 | %2,15 | 1,47 |
| Kontrol-B | 14/14 | 49,04 | %2,16 | 1,47 |
| Hibrit | 14/14 | 49,02 | %2,16 | 1,47 |

| Fark | ΔE | Δüst doyum |
|---|---|---|
| Hibrit − kural | +0,05 [+0,02; +0,09] | +0,00 [−0,06; +0,06] puan |
| Hibrit − Kontrol-B | −0,02 | 0,00 |

Normal sınıfta üç kol birebir aynı (E 49,15).

### Mekanizma

Hibrit neden etkisiz? Log incelemesinden (tohum 1002):
- LLM 4,0 °C istediğinde kural rayın ucunu seçiyor: nominal T0'da c = 5,0, yani `rail_c_max`.
- T0 3–4 °C düştüğü için bu noktanın ölçülen T0'daki payı yalnızca ~1–2 °C.
- Güvenlik katmanı öneriyi korumayı sağlayan en yakın noktaya taşıyor (`projected`). Uygulanan tahmini pay, hedef 3 de olsa 4 de olsa **~2,0 °C'de** kalıyor.

Yani A1'deki hedef pay, büyük T0 düşüşünde fiziksel olarak uygulanamıyor. Darboğaz rayın üst ucu ve izdüşüm. 3c-2'de Kontrol-B'nin Δc'den bağımsız çıkmasının açıklaması da bu.

Karşılaştırma için 3b'deki LLM, eylem alanı serbest olduğu için (A2) payı arızadan **önce** de büyük tutabiliyordu.

### Teste geçmeden önceki seçenekler (karar sizin)

- **(i) Testi olduğu gibi koşmak:** H1 büyük olasılıkla tutar (yanlış alarm yok). H2 ve H3 büyük olasılıkla reddedilir; mekanizma belgelenmiş durumda.
  - Bütçe: hibrit testte yaklaşık 30 ön ısıtıcı koşusu × 8,5 ≈ 260 çağrı, artı açık LLM-3b kolu.
- **(ii) Rayı uzatmak:** `rail_c_max` güvenlik ayarı değil, denetleyici rayının üst sınırı.
  - Kural kendi hedefleriyle (≤ 1,5 + ΔT0) rayın ucuna nadiren ulaşır. Yine de bu değişiklik 3a/3b ile kıyaslanabilirliği etkileyebilir; önce kural sonuçlarının değişmediği doğrulanmalı.
  - Sonra Kontrol-B kalibrasyonu yeniden yapılmalı (LLM'siz).
- **(iii) Hibrit deneyini burada kapatmak:** Bulgu pilot ve kalibrasyonla yeterince açık. Test kotası başka bir şeye (ör. Ollama) ayrılabilir.

## 12. 3c-4 hipotez testi sonuçları (2026-12-14/15)

Karar (i): test, dondurulmuş ayarlarla olduğu gibi koşuldu. `rail_c_max` değişmedi; LLM-3b kolu yok.

**Koşu:**
- Komut: `python scripts/run_hybrid_test.py --hybrid-test --llm-max-calls 300`
- Çıktılar: `results/hybrid/test/` — `summary.txt`, `hypotheses.json`, `runs.csv`, `baseline_runs.csv`, LLM logları
- Tohumlar: hybrid_test 6000–6059, n = 60, normal + arıza; tek sefer.
- İki oturum sürdü:
  - Birinci oturum: 217 çağrı; 5 saatlik limitte güvenle durdu. 90/120 birim bitmişti.
  - İkinci oturum: 68 çağrı; tüm birimler bitti.
- Kaydedilen 120 birimde LLM hatası 0. Limitte yarım kalan birim kaydedilmedi; ikinci oturumda yeniden koşuldu.
- Toplam 259 gerçek çağrı ve 16 önbellek isabeti.

**Hibrit davranışı:**
- Normal sınıf: hiç alarm ve hiç çağrı yok.
- Arıza sınıfı: koşu başına 0,57 alarm, 32 dk AKTİF, 4,6 danışman çağrısı.
- Tespit (çevrim dışı): ön ısıtıcı arızalarının 34/34'ü 5 dk içinde; arıza öncesinde yanlış alarm 0.
- Öneriler: 179 "set", 96 "hold". Önerilen pay medyanı 3,0 °C; 62 öneri üst sınırda (4,0 °C).

**Sonuçlar:**

| Sınıf | Kol | Başarı | E | Üst doyum | maks.\|e\| |
|---|---|---|---|---|---|
| Normal (n = 60) | Sabit PID | 56/60 | 50,96 | %0,74 | 0,68 |
| | Kural | 60/60 | 49,12 | %0,00 | 0,72 |
| | Kontrol-B | 60/60 | 49,12 | %0,00 | 0,72 |
| | Hibrit | 60/60 | 49,12 | %0,00 | 0,72 |
| Ön ısıtıcı (n = 34) | Sabit PID | 34/34 | 49,29 | %16,96 | 3,83 |
| | Kural | 34/34 | 48,90 | %1,45 | 1,57 |
| | Kontrol-B | 34/34 | 48,98 | %1,44 | 1,57 |
| | Hibrit | 34/34 | 48,97 | %1,41 | 1,57 |
| Soğutma kaybı (n = 26) | Kural = Kontrol-B = Hibrit | 26/26 | 49,13 | %0,00 | 0,64 |

**Önceden kayıtlı hipotezler:**

| Hipotez | Sonuç | Değer |
|---|---|---|
| H1: normal ΔE(hibrit − kural), GA üst ≤ +0,3 | **TUTTU** | 0,00 [0,00; 0,00]; hiç alarm olmadığı için hibrit kuralla birebir aynı |
| H2: ön ısıtıcı Δüst doyum(hibrit − kural), GA üst < 0 | **TUTMADI** | −0,03 [−0,09; +0,01] puan |
| H3: ön ısıtıcı hibrit − Kontrol-B, Δdoyum ya da ΔE GA üst < 0 | **TUTMADI** | doyum −0,02 [−0,07; 0,00], E −0,01 [−0,03; +0,02] |
| G: başarı ≥ %95 | **TUTTU** | normal 60/60 ve arıza 60/60; Wilson alt sınırı 0,94 |

**Yorum:**
- Sonuç, 3c-2 kalibrasyonu ve 3c-3 pilotundaki öngörüyle tutarlı.
- LLM büyük pay önerdi (medyan 3,0 °C), ama ön ısıtıcı arızasında bu pay uygulanamıyor: rayın üst ucu ve güvenlik katmanı izdüşümü, ölçülen T0'daki payı yaklaşık 2,0 °C'de tutuyor.
- Bu yüzden hibrit, ne kuraldan ne de LLM'siz Kontrol-B'den anlamlı biçimde ayrışıyor.
- Normal işletmede hibritin bedeli sıfır, arızada da E farkı küçük (+0,07).
- 3b'deki LLM avantajı (ön ısıtıcıda doyum %1,07'ye karşı kural %1,91) serbest eylem alanında payı **önceden** büyük tutmaktan geliyordu. Tepkisel bir danışman, aynı güvenlik ayarlarıyla bunu yeniden üretemiyor.
