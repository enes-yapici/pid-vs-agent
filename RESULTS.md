# Sonuçlar — Van de Vusse CSTR: PID ile denetleyici destekli kontrol

Bütün sayılar `results/` altındaki CSV dosyalarından alındı. Her tablonun altında kaynak dosya belirtildi.

- **Birimler:** E [kJ/mol B], P [mol B/sa], Q̇K [kJ/sa], F/V [1/sa], sıcaklık [°C].
- **Aşama 2–3 senaryosu:** ε = 0,8, normal ve arıza bozucu sınıfları.
- **Tohum kümeleri:** eğitim 1000–1009, doğrulama 3000–3099 (n = 100), geliştirme testi 2000–2029 (n = 30), final test 4000–4029 (n = 30; henüz kullanılmadı). Tablolarda "test" geliştirme testi demek.
- **Güven aralıkları (GA):** %95; başarı için Wilson, farklar için eşleştirilmiş bootstrap.

---

## 1. Nominal doğrulama (Aşama 1)

Girdiler: F/V = 14,19 1/sa, Q̇K = −1113,5 kJ/sa, T0 = 104,9 °C. Benzetim 1 sa sürdü.

| | cA | cB | cC | cD | T | TK |
|---|---|---|---|---|---|---|
| Literatür (Klatt & Engell, 1998) | 2,14 | 1,09 | — | — | 114,2 | 112,9 |
| Benzetim, kararlı durumdan %5 sapmalı başlangıç | 2,1402 | 1,0903 | 1,1323 | 0,3686 | 114,19 | 112,91 |
| Benzetim, uzak başlangıç (cA = cA0, T = TK = T0) | 2,1402 | 1,0903 | 1,1323 | 0,3686 | 114,19 | 112,91 |

<sub>Kaynak: `results/open_loop/open_loop_nominal.csv`, `results/open_loop/open_loop_far_start.csv` (son satırlar)</sub>

- **Doğrulama:** Model literatürdeki kararlı durumu dört anlamlı basamağa kadar tekrar üretiyor.
- **Tek kararlı durum:** Biri yakından, biri uzaktan başlayan iki benzetim aynı noktaya yakınsıyor. Aşama 1b'de bu nominal girdilerde tek bir kararlı durum olduğu ve bunun kararlı olduğu gösterildi.

## 2. Enerji optimumu ve ısı geri kazanımı ε (Aşama 1c–1d)

Metrik: E = (Q_pre + |Q̇K|)/P. Kısıtlar: P ≥ P_nom ve Q̇K ≤ −pay. Tabloda her ε için nominal nokta ile iki optimum yan yana.

| ε | Nominal E (ön ısıtma payı) | Pay 0 optimumu: F/V, T → E | Pay 1000 optimumu: F/V, T → E | Pay 1000'de dönüşüm (nominal 0,580) |
|---|---|---|---|---|
| 0 | 226,2 (219,0) | 17,27; 116,7 → 218,3 | 15,87; 114,5 → 224,8 | 0,560 |
| 0,5 | 116,7 (109,5) | 17,27; 116,7 → 109,2 | 16,61; 114,4 → 115,2 | 0,550 |
| 0,8 | 51,0 (43,8) | 17,27; 116,7 → 43,7 | 18,42; 114,3 → 49,2 | 0,526 |
| Ön ısıtma hariç (1c) | 7,20 (—) | **35** (F/V üst sınırı); 114,0 → 0,0 | **35**; 112,7 → 3,19 | 0,366 |

<sub>Kaynak: `results/energy_opt_preheat/energy_opt_preheat_points.csv`, `results/energy_opt/energy_opt_points.csv`</sub>

- **Ön ısıtma hariç tutulunca (1c):** Optimum, debiyi F/V üst sınırına kadar artırıp dönüşümü 0,58'den 0,37'ye düşürerek kazanç sağlıyor. Bu, metrikteki eksik terimin bir yan ürünü.
- **Ön ısıtma dahil edilince (1d):** E'nin %86–100'ü ön ısıtmadan geliyor. Optimum yüksek cB bölgesine kayıyor ve nominale göre kazanç küçük: 1,4–7,8 kJ/mol B.
- **ε'nun etkisi:** ε büyüdükçe ceket ısısı öne çıkıyor ve büyük paylarda optimum yeniden daha yüksek debiye kayıyor.

## 3. PID güvenli pay tablosu (Aşama 2)

Tek bir SIMC-PI kullanıldı: Kc = 805 (kJ/sa)/°C, Ti = 323 s. Ayar yalnızca eğitim tohumlarıyla, göreli minimax kuralıyla yapıldı. Noktalar Aşama 1d'nin ε = 0,8 optimumları ve nominal.

**Başarı ölçütleri:**
- Normal sınıf: maks |e| ≤ 1 °C ve toplam doyum ≤ %1. Test başarısı ≥ %95 olan nokta güvenli sayılır.
- Arıza sınıfı: maks |e| ≤ 5 °C.

| Nokta | −Q̇K0 | F/V | Normal: başarı | Başarısızlık nedeni (doyum / ikisi birden) | Üst doyum | E | P | Ön ısıtıcı arızası: başarı |
|---|---|---|---|---|---|---|---|---|
| pay_0 | 0 | 17,27 | %0 | 12 / 18 | %51,4 | 44,6 | 189,1 | %41 |
| pay_500 | 500 | 17,87 | %43 | 9 / 8 | %13,8 | 46,6 | 195,0 | %76 |
| pay_1000 | 1000 | 18,42 | %73 | 7 / 1 | %4,2 | 49,3 | 199,4 | %100 |
| **nominal** | 1113 | 14,19 | **%97 ★** | 1 / 0 | %0,16 | **51,0** | 155,0 | %100 |
| pay_1250 | 1250 | 18,70 | %87 | 4 / 0 | %0,85 | 50,7 | 201,1 | %100 |
| **pay_1500** | 1500 | 18,98 | **%97 ★** | 1 / 0 | %0,11 | 52,2 | 202,7 | %100 |
| pay_2000 | 2000 | 19,56 | %100 ★ | 0 / 0 | %0 | 55,3 | 205,4 | %100 |

<sub>Kaynak: `results/pid/eval/summary.csv`. Yalnızca maks |e| nedeniyle başarısız olan normal koşu yok. pay_250 ve pay_1750 bu tabloya alınmadı, CSV'de var.</sub>

- **Doyum belirleyici:** Normal sınıftaki başarısızlıkların hepsi üst sınırda (Q̇K = 0) doyumdan geliyor.
- **Güvenliği F/V'ye bağlı °C cinsinden pay belirliyor.** Bu yüzden nominal nokta (F/V = 14,19), payı daha büyük olan pay_1250'den daha güvenli; güvenli eşik yaklaşık 2,8 °C (bkz. README).
- **Güvenlik payının bedeli:** En küçük güvenli optimum olan pay_1500, mol B başına nominalden daha fazla enerji harcıyor (52,2 vs 51,0), ama üretimi %31 daha yüksek.
- **Sonradan düzeltme:** Nominal noktadaki sabit PID, n = 100 doğrulama tohumunda yalnızca 89/100 [0,81; 0,94] başarı veriyor. Buradaki "güvenli" sonucu n = 30'a dayanıyor ve %95 ölçütü için sağlam değil (bkz. §4).

## 4. Kural tabanlı denetleyici kıyası (Aşama 3a)

Karşılaştırılan denetleyiciler:
- **Sabit PID:** nominal noktada denetleyicisiz.
- **Hold:** sabit hedef, yalnızca güvenlik katmanı.
- **Kural tabanlı:** T_sp ve F/V'yi °C-pay rayı üzerinde ayarlıyor.

**Koruma eşiği seçimi.** Kural her eşik için eğitim tohumlarında ayarlandı. Eşik, n = 100 doğrulama tohumunda normal sınıf başarısı ≥ %95 olan en agresif değer olarak seçildi.

| Koruma eşiği | Doğrulamada kural başarısı [%95 GA] | ΔE [%95 GA] | P | Ön ısıtıcı arızasında üst doyum |
|---|---|---|---|---|
| Sabit PID (referans) | 89/100 [0,81; 0,94] ✗ | — | 154,4 | — |
| 1,0 °C | 90/100 [0,83; 0,94] ✗ | −3,35 [−3,67; −3,02] | 172,2 | %4,9 |
| 1,5 °C | 91/100 [0,84; 0,95] ✗ | −2,91 [−3,23; −2,58] | 170,6 | %3,8 |
| **2,0 °C (seçilen)** | **100/100 [0,96; 1,00]** | **−1,75 [−2,08; −1,41]** | 166,7 | %2,1 |
| 2,5 °C | 100/100 [0,96; 1,00] | −0,47 [−0,81; −0,14] | 162,9 | %1,2 |

<sub>Kaynak: `results/supervisor/guard_selection/validation.csv`, `selection.json`. Seçilen eşikte kural parametreleri: hedef 1,0 °C, histerezis 0,5 °C.</sub>

**Geliştirme testinde kıyas** (koruma eşiği 2,0 °C; geliştirme testi n = 30):

| | Sabit PID | Hold | Kural tabanlı |
|---|---|---|---|
| Normal: başarı [%95 GA] | %97 [0,83; 0,99] | %100 [0,89; 1,00] | %100 [0,89; 1,00] |
| Normal: E (sabit PID'e göre fark [%95 GA]) | 50,98 | 51,64 (+0,66 [+0,39; +0,98]) | **49,19 (−1,79 [−2,34; −1,23])** |
| Normal: P | 155,0 | 155,1 | 167,8 (+12,8 [+10,3; +15,3]) |
| Normal: koşu başına hedef değişikliği (T_sp / F/V) | 0 / 0 | 2,6 / 1,9 | 51,8 / 52,2 |
| Ön ısıtıcı arızası: üst doyum | %16,7 | %0,69 | %2,0 (−14,7 puan [−17,3; −11,6]) |
| Ön ısıtıcı arızası: maks \|e\| | 3,72 | 1,45 | 1,53 |
| Ön ısıtıcı arızası: E / P | 49,3 / 155,6 | 53,6 / 148,6 | 49,0 / 160,4 |

<sub>Kaynak: `results/supervisor/eval_test/summary.csv`, `paired.csv`. Ön ısıtıcı arızası 17 koşu; doyum farkı toplam doyuma göre.</sub>

- **Daha agresif eşikler güvenli değil:** Eşik ≤ 1,5 °C olduğunda kural doğrulamada %95'in altında kalıyor; başarısızlıkların hepsi doyum kaynaklı. Bu eşikler geliştirme testinde de %93'te kalmıştı. 2,0 °C, ölçütü sağlayan en agresif eşik.
- **Seçilen eşikte kazanç:** Kural, sabit PID'e göre mol B başına enerjiyi yaklaşık %3,5 düşürüyor ve üretimi yaklaşık %8 artırıyor. Ön ısıtıcı arızasındaki doyumu da büyük ölçüde azaltıyor; bu arızada E farkının güven aralığı 0'ı kapsıyor.
- **Sabit PID'in kendisi de sınırda:** Doğrulamada 89/100 ile %95 ölçütünü kaçırıyor. Kural tabanlı denetleyicinin güvenlik avantajı bu yüzden yalnızca enerjiyle sınırlı değil.
- **Denetleyici çok hareketli:** Koşu başına yaklaşık 52 hedef değişikliği yapıyor. Aşama 3b'deki API çağrı sayısı ve maliyeti için bu önemli.
- **Final kıyas henüz yapılmadı:** Hiç kullanılmamış 4000–4029 tohumlarında, 3b ajanlarıyla birlikte bir kez yapılacak.
