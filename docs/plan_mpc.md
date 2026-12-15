# Plan — Aşama 4: ekonomik MPC (hedef seçen üst katman)

Durum: **kod ve testler aşaması.** Final koşular kullanıcı onayından sonra yapılacak. LLM çağrısı yok.

## 1. Amaç

Kural (3a), LLM ajanı (3b) ve hibrit (3c) ile aynı yere, PID'in üstündeki denetleyici katmanına klasik bir rakip koymak: **ekonomik model öngörülü kontrol (EMPC)**. MPC hedefleri (F/V, T_sp) bir modelle ileriye dönük optimize ederek seçer.

İki soru:
- **Q1:** Model tabanlı, ileriye bakan bir optimizasyon, basit kurala göre enerji/güvenlik dengesini iyileştirir mi?
- **Q2:** Durum ve giriş sıcaklığının EKF ile kestirilmesi, nominal (gözlemcisiz) kestirime göre fark yaratır mı?

## 2. Kıyaslanabilirlik (3a/3b/3c ile aynı tutulanlar)

- **Ortak bileşenler aynı:** Aynı PID (`pid_params.json`), aynı güvenlik katmanı (sınırlar, `margin_guard_C` = 2,0, üretim koruması, izdüşüm), aynı rampa (değişim hızları) ve aynı karar anları (10 dk periyodik ve olay tetiklemeli). MPC yalnızca karar fonksiyonunun yerine geçiyor. Runner'ın izleme kancasını yalnızca gözlemci için kullanıyor; hiçbir zaman zorunlu karar istemiyor.
- **Ölçüm kısıtı aynı:** MPC'nin ölçtüğü her şey diğer denetleyicilerinkiyle aynı. Kullandıkları: ölçülen T, TK, T0, uygulanan Q̇K ve F/V, PID doyumu. Kullanmadıkları: cA0, κ, konsantrasyonlar, tohum, arıza bilgisi.
- **Model:** Nominal model. `cstr.model.rhs_batch`, nominal cA0 ile ve κ = 1 kabulüyle (alt sınır Q̇K_min) kullanılıyor.
- **Metrikler aynı:** başarı (sınıfa özgü), E, P, maks.|e|, üst/alt doyum, hedef değişikliği sayısı, TV; eşleştirilmiş bootstrap %95 GA, başarı için Wilson.
- **Tohumlar:**
  - **3b final** 4000–4029 (n = 30): sabit PID, kural, LLM-3b (kayıtlı `llm_final/runs.csv`), MPC-nom, MPC-EKF.
  - **3c test** 6000–6059 (n = 60): sabit PID, kural, Kontrol-B, hibrit (kayıtlı `hybrid/test/runs.csv`), MPC-nom, MPC-EKF.
  - Her iki kümede normal ve arıza sınıfı.
  - Bu kümeler MPC için hiç görülmemiş veri. MPC ayarları bunlara bakılmadan sabitleniyor. Ön ayar ve duman testi yalnızca train (1000–1009) ve hybrid_calib (5000–5059) üzerinde yapılıyor.

## 3. Tasarım

**Karar değişkeni:** Hedef (F/V, T_sp). Ufuk boyunca sabit tutuluyor (tek hamle, "move blocking"), rampa ve PID bu hedefe doğru ilerliyor.

**Öngörü:** Her aday için PID + rampa + reaktör kapalı çevrimi, ufuk boyunca toplu (vektörize) simüle ediliyor. Bileşenler:
- `DiscretePID`, bumpless başlangıç: I, son uygulanan Q̇K ile tutarlı.
- `Ramp`.
- `rhs_batch` ile RK4.

Ufuk 30 dk; RK4 alt adımı 5 s, PID örneklemesi 10 s.

**Amaç (ekonomik):** Ufuk boyunca, uç maliyetle birlikte mol B başına enerji:

J = (∫(Q_pre + |Q̇K|) dt + τ·(Q_pre + |Q̇K|)_kd) / (∫P dt + τ·P_kd)

- kd: adayın tahmini kararlı durumu
- τ: uç ağırlık süresi (h), kısa ufkun uzun vadeli ekonomiyi kaçırmaması için
- Hedef değişimi için küçük bir hareket cezası var.
- "Hold" eşiği: iyileşme ε'dan küçükse mevcut hedef korunur. Kuralın histerezisine karşılık geliyor.

**Kısıtlar:**
1. **Sınırlar:** Güvenlik katmanının F/V ve T_sp aralığı.
2. **Güvenlik eşiği (sert):** Adayın kestirilen T0'daki tahmini kararlı durum payı ≥ `margin_guard_C`; ayrıca Q̇K ≥ Q̇K_min. Güvenlik katmanıyla aynı tanım, böylece MPC önerisi izdüşüme uğramıyor.
3. **Üretim:** P̂ ≥ P_nom. Bir güvenlik tetikleyicisi aktifken askıya alınıyor; güvenlik katmanıyla aynı.
4. **Dinamik (yumuşak, büyük ceza):** Ufuk boyunca öngörülen PID isteği üst sınırı aşmamalı (doyum yok) ve |T − T_sp| ≤ e_max. 3c'nin ana bulgusu doyumun **geçiş sırasında** oluştuğuydu; bu kısıt onu doğrudan hedefliyor.

**Arama:**
- Kaba ızgara (F/V 1,0; T_sp 0,5 adımla), ray noktaları ve mevcut hedef; önce kararlı durum kısıtlarıyla eleniyor.
- Kalanlar dinamik olarak simüle ediliyor.
- En iyinin çevresinde ince ızgara (0,25 / 0,1).
- Hiçbir aday dinamik kısıtları sağlamazsa en az ihlalli olan seçiliyor (cezalı amaç).

**Kestirim kolları:**
- **MPC-nom (gözlemcisiz):**
  - T, TK: son ölçüm.
  - T0: kısa pencere ortalaması (kural/tahminci ile aynı).
  - cA, cB: ölçülen T ve uygulanan F/V'de nominal kararlı durum (`steady_state_at_T`).
- **MPC-EKF:**
  - Genişletilmiş Kalman filtresi. Durum: [cA, cB, T, TK, T0]; T0 rastgele yürüyüş.
  - Ölçümler: T, TK, T0; gürültüler config'teki σ'lar.
  - Model: nominal (cA0 nominal).
  - Her örnekte (Ts = 10 s) runner'ın izleme kancasıyla ilerliyor; Jacobian sonlu farkla, kovaryans güncellemesi Joseph formunda.
  - MPC başlangıç durumu ve T0 kestirimi EKF'den geliyor.

## 4. Ön kayıtlı karşılaştırmalar (final koşularda raporlanacak)

| | Soru | Ölçüt |
|---|---|---|
| M1 | Normal sınıf: MPC enerjide kurala göre kötü değil | ΔE(MPC − kural) GA üst sınırı ≤ +0,3 kJ/mol B; üstünlük de raporlanır (GA üst < 0) |
| M2 | Ön ısıtıcı arızası: MPC kuraldan daha az doyuma giriyor | Δüst doyum(MPC − kural) GA üst < 0 |
| M3 | EKF kolu nom koluna göre fark yaratıyor | ΔE ve Δdoyum (EKF − nom), iki yönlü; GA 0'ı dışlıyorsa fark var |
| G | Güvenlik | Başarı ≥ %95, her iki sınıf (Wilson alt sınırı raporlanır) |

M1, M2 ve G, MPC kollarının her biri için ve her iki tohum kümesinde ayrı ayrı raporlanıyor. 3b-LLM ve hibrit ile eşleştirilmiş farklar bilgi amaçlı.

## 5. Adımlar

| Adım | İçerik | Durum |
|---|---|---|
| 4-0 | Bu plan | ✔ |
| 4-1 | `supervisor/estimator.py` (EKF), `supervisor/mpc.py` (öngörü, amaç, arama, iki kol), config `[mpc]`, runner izleme sinyallerine ham ölçümlerin eklenmesi (geriye uyumlu), testler | bu aşama |
| 4-2 | Duman ve zamanlama (train, LLM'siz); gerekirse yalnızca train + hybrid_calib üzerinde parametre düzeltmesi, sonra `[mpc]` dondurulur | sonra (onayla) |
| 4-3 | Final koşular: 3b final + 3c test kümeleri, `scripts/run_mpc_eval.py` (koruma bayrakları) | sonra (onayla) |
| 4-4 | Raporlama: RESULTS/README bölümü, grafikler | sonra |

## 6. Riskler

- **Hesap süresi:** Karar başına yüzlerce adayın 30 dk'lık kapalı çevrim simülasyonu yapılıyor. Vektörize edildi; zamanlama 4-2'de ölçülecek.
- **Model uyumsuzluğu:**
  - Nominal cA0 varsayımı yüzünden tahmini pay gerçek paydan sapabiliyor (3b'de gözlenen pay ~0,2–0,4 °C düşüktü).
  - Soğutma kaybı (κ) modelde yok.
  - Dinamik kısıt bu yüzden yumuşak.
- **Ekonomik MPC salınımı:** Hareket cezası ve hold eşiği ile sınırlanıyor; hedef değişikliği sayısı raporlanıyor.
- **EKF gözlenebilirliği:** cA ve cB yalnızca T/TK dinamiğinden ve nominal modelden çıkarılıyor; cA0 sapması yanlılık yaratabilir. T0 doğrudan ölçüldüğü için EKF kazancı esas olarak durum kestiriminde. Q2'nin cevabı küçük çıkabilir.
- **Aynı güvenlik katmanı:** 3c'deki mekanizma (rayın ucu, izdüşüm, değişim hızı) MPC için de geçerli. MPC, kural gibi korumaya yaslanabilir. Fark, dinamik kısıtın geçişte doyumu öngörüp **önceden** daha temkinli bir hedef seçebilmesinden gelebilir.

## 7. 4-2 ön ayar sonucu (2026-12-15; LLM çağrısı yok, final kümelerine dokunulmadı)

- **Komut:** `python scripts/run_mpc_tune.py --write-config`
- **Çıktılar:** `results/mpc/tuning/` (`summary.txt`, `grid.csv`, `runs.csv`, `selection.json`)
- **Tohumlar:** train + hybrid_calib (n = 70), normal ve arıza sınıfı
- **Izgara (MPC-nom):** `move_weight` ∈ {0,05; 0,2; 0,5} × `hold_eps` ∈ {0,02; 0,1}
- **Seçim kuralı:** önceden sabitlendi, değiştirilmedi. Sırasıyla:
  1. başarı ≥ %95
  2. en düşük normal E (±0,05)
  3. en düşük ön ısıtıcı üst doyumu (±0,05 puan)
  4. en az T_sp değişikliği

| Ayar (move_weight / hold_eps) | Başarı (n/a) | E normal | E arıza | Ön ısıtıcı üst doyum | Ön ısıtıcı maks.\|e\| | Hedef değişikliği/koşu | TV F/V | İzdüşüm |
|---|---|---|---|---|---|---|---|---|
| 0,05 / 0,02 | 70/70 | 49,07 | 48,95 | %2,24 | 1,55 | 56,3 | 24,7 | 0 |
| 0,05 / 0,10 | 70/70 | 49,07 | 48,95 | %2,26 | 1,55 | 55,1 | 24,2 | 0 |
| 0,20 / 0,02 | 70/70 | 49,07 | 48,95 | %2,24 | 1,55 | 54,8 | 22,6 | 0 |
| 0,20 / 0,10 | 70/70 | 49,08 | 48,95 | %2,24 | 1,55 | 54,0 | 22,2 | 0 |
| **0,50 / 0,02 (seçilen)** | 70/70 | **49,07** | 48,95 | **%2,27** | 1,53 | **53,6** | **20,0** | 0 |
| 0,50 / 0,10 | 70/70 | 49,08 | 48,95 | %2,29 | 1,53 | 53,1 | 19,5 | 0 |
| Kural (referans) | 70/70 | 49,10 | 48,97 | %2,46 | 1,55 | 56,4 | 31,8 | 71,9 |
| MPC-EKF (seçilen ayar, bilgi) | 70/70 | 49,19 | 49,08 | %1,92 | 1,42 | 52,3 | 20,0 | 25,7 |

**Dondurma:**
- **Seçilen:** `move_weight` = 0,5, `hold_eps` = 0,02.
- config `[mpc]` bölümüne yazıldı ve donduruldu; diğer `[mpc]` ve EKF ayarları 4-1'deki gibi kaldı.

**Gözlemler** (yalnızca kalibrasyon kümesinde; final için tahmin değil):
- **Ayarların etkisi küçük:** E farkı 0,01, doyum farkı 0,05 puan içinde.
- **Hareket cezası:** Toplam F/V oynamasını (TV) belirgin düşürüyor (24,7 → 20,0), hedef değişikliği sayısını ise az (56 → 54).
  - Sebep: Optimum pay eşiğine dayalı. Bu yüzden hedef, ölçülen T0'ı izlemek zorunda; kuralda da durum aynı.
- **MPC-nom ve kural:** Enerjide kuralla pratikte aynı (−0,03).
  - Ön ısıtıcı arızasında doyum biraz düşük (−0,2 puan); öngörülen doyum için konan dinamik kısıtın etkisi.
  - Güvenlik katmanı hiç izdüşüm yapmıyor; kuralda koşu başına ~72.
- **MPC-EKF:** Ön ısıtıcı doyumu daha düşük (%1,92), maks.|e| de (1,42).
  - Bedeli enerji: E +0,12.
  - Koşu başına ~26 izdüşüm var: EKF'nin T0 kestirimi, güvenlik katmanının kullandığı ölçüm ortalamasından farklı.
- **Sonraki adım:** 4-3 final koşuları onay bekliyor.

## 8. 4-3 final sonuçları (2026-12-15; dondurulmuş [mpc] ayarlarıyla, LLM çağrısı yok)

- **Komut:** `python scripts/run_mpc_eval.py --set final_test|hybrid_test --final`
- **Çıktılar:** `results/mpc/final_test/` ve `results/mpc/hybrid_test/` (`runs.csv`, `summary.txt`, `hypotheses.json`)
- **Karşılaştırma:** LLM-3b ve hibrit kayıtlı sonuçlardan, tohum tohum eşleştirildi.

### Önceden kayıtlı karşılaştırmalar

| | 4000–4029 (n = 30) | 6000–6059 (n = 60) |
|---|---|---|
| M1 MPC-nom (normal ΔE vs kural, GA üst ≤ +0,3) | TUTTU; üstün: −0,02 [−0,03; −0,00] | TUTTU; üstün: −0,02 [−0,03; −0,01] |
| M1 MPC-EKF | TUTTU: +0,11 [+0,09; +0,12] | TUTTU: +0,10 [+0,09; +0,11] |
| M2 MPC-nom (ön ısıtıcı Δüst doyum < 0) | TUTMADI: −0,13 [−0,33; +0,00] puan | TUTMADI: +0,05 [−0,07; +0,16] |
| M2 MPC-EKF | TUTTU: −0,38 [−0,79; −0,08] | TUTTU: −0,23 [−0,39; −0,09] |
| M3 (EKF − nom) | fark var: ΔE +0,12 [+0,11; +0,14], Δdoyum −0,25 [−0,61; −0,03] | fark var: ΔE +0,12 [+0,11; +0,13], Δdoyum −0,28 [−0,42; −0,14] |
| G (başarı ≥ %95) | TUTTU: 30/30 (iki kol, iki sınıf) | TUTTU: 60/60 |

### Ön ısıtıcı arızası

**4000–4029 (n = 16):**

| Kol | Üst doyum | maks.\|e\| |
|---|---|---|
| Sabit PID | %17,21 | 4,75 |
| Kural | %1,91 | 1,61 |
| LLM-3b | %1,07 | 1,28 |
| MPC-nom | %1,78 | 1,56 |
| MPC-EKF | %1,53 | 1,50 |

**6000–6059 (n = 34):**

| Kol | Üst doyum | maks.\|e\| |
|---|---|---|
| Sabit PID | %16,96 | 3,83 |
| Kural | %1,45 | 1,57 |
| Kontrol-B | %1,44 | 1,57 |
| Hibrit | %1,41 | 1,57 |
| MPC-nom | %1,49 | 1,49 |
| MPC-EKF | %1,22 | 1,37 |

### Normal sınıf E

| Kol | 4000–4029 | 6000–6059 |
|---|---|---|
| Sabit PID | 50,94 | 50,96 |
| Kural | 49,16 | 49,12 |
| LLM-3b | 50,59 | — |
| MPC-nom | 49,14 | 49,10 |
| MPC-EKF | 49,26 | 49,22 |

### Yorum

- **Enerji:** MPC-nom kural kadar iyi; istatistiksel üstünlüğü pratikte önemsiz (−0,02). İkisinin sabit PID'e göre ~1,8 kJ/mol B'lik kazancı, payın güvenlik eşiğine yaslanmasından geliyor.
- **Arıza güvenliği:** MPC-nom kuraldan ayrışmıyor. MPC-EKF iki kümede de ön ısıtıcı doyumunu ve en kötü sapmayı anlamlı biçimde azaltıyor.
  - Bedeli küçük: ~+0,12 kJ/mol B.
  - 6000 kümesinde hibritten de anlamlı biçimde iyi: Δdoyum −0,20 [−0,36; −0,05], ΔE +0,02 (anlamsız).
  - Bu, tepkisel danışman yerine model tabanlı kestirimle elde ediliyor.
- **LLM-3b:** Ön ısıtıcı doyumunda hâlâ en düşük değer onda. Ama MPC'ye göre ~1,1–1,4 kJ/mol B daha fazla enerji harcıyor.
- **Takas sırası:** kural ≈ MPC-nom (enerji) → MPC-EKF (küçük bedelle daha güvenli) → LLM-3b (en temkinli, en pahalı).

### Sınırlar

- Denetleyiciler arasındaki farklar küçük; ön ısıtıcı doyumunda puanın onda biri düzeyinde.
- 4000–4029 kümesi projede ikinci kez kullanılıyor; ilk kullanım 3b finali. MPC için görülmemiş veri.
