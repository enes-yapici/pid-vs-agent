# Sonuçlar — Van de Vusse CSTR: PID ile denetleyici destekli kontrol

Bütün sayılar `results/` altındaki CSV dosyalarından alındı. Her tablonun altında kaynak dosya belirtildi.

- **Birimler:** E [kJ/mol B], P [mol B/sa], Q̇K [kJ/sa], F/V [1/sa], sıcaklık [°C].
- **Aşama 2–3 senaryosu:** ε = 0,8, normal ve arıza bozucu sınıfları.
- **Tohum kümeleri:** eğitim 1000–1009, doğrulama 3000–3099 (n = 100), geliştirme testi 2000–2029 (n = 30), final test 4000–4029 (n = 30; 3b final kıyası, Aşama 4'te MPC için yeniden), hibrit kalibrasyon 5000–5059 ve hibrit test 6000–6059 (n = 60; 3c testi ve Aşama 4 MPC kıyası). Tablolarda "test" geliştirme testi demek.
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
- **Final kıyas:** 4000–4029 tohumlarında, LLM ajanıyla birlikte bir kez yapıldı (bkz. §5).

## 5. LLM ajanı denetleyici (Aşama 3b)

**Ana mesaj: LLM ne zaman değer?**
- **Dengeli işletmede kural yeter.** Basit kural tabanlı denetleyici, LLM ajanından tutarlı biçimde daha az enerji harcıyor (yaklaşık 1,4 kJ/mol B). LLM ise sabit PID'e göre anlamlı bir enerji kazancı sağlamıyor.
- **LLM'in artısı arızada.** Ön ısıtıcı arızasında en düşük doyumu ve en küçük en kötü sapmayı LLM veriyor.
- **Bu artı enerjiyle ödeniyor.** LLM payı korumanın üstünde tutan muhafazakâr bir strateji izliyor. Daha büyük pay hedefli bir kural da benzer bir etki verebilir; bu final testte denenmedi.

**Kurulum:**
- LLM, kuralın yerine geçen tek bileşen; PID, güvenlik katmanı (`margin_guard_C` = 2,0 °C), rampa, tetikleyiciler, karar anları ve gözlem kuralla aynı.
- Model: Claude Opus 5.5, effort low; Claude Code'un `claude -p` komutuyla, yalıtılmış çağrılar.
- Hafıza açık: yalnızca eğitim tohumlarından üretilen deterministik notlar.
- Yapılandırma, val sonuçları görülmeden sabitlendi; final sonuçlarına bakılarak hiçbir ayar değiştirilmedi.
- Ayrıntılı yöntem README'de: Aşama 3b bölümü.

### 5.1 Doğrulama (val 3000–3029, normal sınıf, n = 30)

| | Başarı [%95 GA] | E | ΔE, sabit PID'e göre [%95 GA] | P |
|---|---|---|---|---|
| Sabit PID | 25/30 [0,66; 0,93] | 50,62 | — | 154,2 |
| Kural | 30/30 [0,89; 1,00] | 49,08 | −1,54 [−2,19; −0,90] | 165,7 |
| LLM | 30/30 [0,89; 1,00] | 50,60 | −0,03 [−0,72; +0,66] | 159,8 |

<sub>Kaynak: `results/supervisor/llm_val/mem_on/summary.txt`, `runs.csv`. Val, bütçe nedeniyle 30 tohuma indirildi ve seçim için değil, final öncesi kontrol olarak kullanıldı. 1.216 çağrı, LLM hatası yok.</sub>

Sabit PID'in başarısız olduğu 5 tohumda pay tükeniyor; bu tohumlarda E'si yapay olarak düşük çıkıyor. Bu 5 tohum çıkarıldığında, sabit PID'in başarılı olduğu 25 tohumda fark:
- kural: −1,99 [−2,66; −1,38]
- LLM: −0,57 [−1,22; +0,05]

### 5.2 Final kıyas (final_test 4000–4029, n = 30, tek sefer)

![Sabit PID'e göre enerji farkı](results/supervisor/llm_final/figures/energy_diff.png)

**Normal sınıf.** Başarı ölçütü: maks.|e| ≤ 1 °C ve doyum ≤ %1.

| | Başarı [%95 GA] | E | ΔE [%95 GA] | ΔP | maks.\|e\| | Hedef değişikliği / koşu | TV F/V |
|---|---|---|---|---|---|---|---|
| Sabit PID | 28/30 [0,79; 0,98] | 50,94 | — | — | 0,62 | 0 | 0 |
| Kural | 30/30 [0,89; 1,00] | 49,16 | **−1,78** [−2,42; −1,16] | +12,6 | 0,73 | 54,5 | 29,9 |
| LLM | 30/30 [0,89; 1,00] | 50,59 | **−0,34** [−0,96; +0,28] | +5,9 | 0,79 | 23,9 | 10,0 |

**Arıza sınıfı.** Başarı ölçütü: maks.|e| ≤ 5 °C. Üç denetleyici de 30/30 başarılı.

| | E | ΔE [%95 GA] | Üst doyum (ön ısıtıcı, n = 16) | maks.\|e\| en kötü (ön ısıtıcı) | ΔE ön ısıtıcı | ΔE soğutma kaybı (n = 14) |
|---|---|---|---|---|---|---|
| Sabit PID | 50,02 | — | %17,2 | 4,75 | — | — |
| Kural | 49,01 | **−1,01** [−1,65; −0,44] | %1,91 | 1,61 | −0,44 [−1,08; +0,17] | −1,67 [−2,66; −0,77] |
| LLM | 50,41 | **+0,39** [−0,19; +0,94] | **%1,07** | **1,28** | +0,80 [+0,09; +1,49] | −0,08 [−0,94; +0,76] |

![Arıza sınıfında doyum ve maks.|e|](results/supervisor/llm_final/figures/fault_sat_err.png)

![Ön ısıtıcı arızasında enerji–güvenlik takası](results/supervisor/llm_final/figures/preheater_tradeoff.png)

<sub>Kaynak: `results/supervisor/llm_final/summary.txt`, `runs.csv`. Grafiklerin sayıları `results/supervisor/llm_final/figures/final_table.csv` dosyasında; grafikler `python scripts/run_llm_figures.py` ile, LLM çağrısı yapılmadan üretildi. 1.368 gerçek çağrı hesaba girdi; kesilip baştan koşulan oturum dahil toplam 1.705 çağrı (7 oturum). Tamamlanan 60 birimde LLM hatası yok. ΔE'ler sabit PID'e göre, eşleştirilmiş.</sub>

**Ön ısıtıcı arızasında LLM ile kural arasındaki eşleştirilmiş farklar:**
- toplam doyum: −0,84 puan [−1,39; −0,36]
- E: +1,23 [+1,10; +1,37] kJ/mol B
- maks.|e| ortalaması: −0,03 [−0,13; +0,08]; ortalamada fark yok, yalnızca en kötü durum daha iyi.

### 5.3 Bulgular

1. **Güvenlik:**
   - Kural ve LLM, final testte iki sınıfta da 60/60 başarılı.
   - Nominal noktadaki sabit PID normal sınıfta 28/30 başarılı. Val'de 25/30, Aşama 3a'nın n = 100'lük val'inde 89/100'dü; yani %95 ölçütünü güvenilir biçimde sağlamıyor.
2. **Dengeli işletme (normal sınıf ve soğutma kaybı):**
   - Kural yaklaşık 1,7–1,8 kJ/mol B tasarruf ediyor ve üretimi yaklaşık %8 artırıyor.
   - LLM'in tasarrufu ise güven aralığı içinde sıfır.
   - Burada LLM'e gerek yok: daha basit, deterministik ve bedava olan kural daha iyi.
3. **Ön ısıtıcı arızası:**
   - LLM, kuraldan anlamlı biçimde daha az doyuma giriyor ve en kötü sapmayı 1,61'den 1,28 °C'ye indiriyor.
   - LLM, arızayı T0 düşüşünden gerekçesinde kendisi teşhis ediyor.
   - Bunun bedeli enerji: LLM bu arızada sabit PID'den bile daha fazla enerji harcıyor (+0,80).
4. **Sebep: muhafazakâr strateji.**
   - LLM'in uyguladığı tahmini pay medyanı 2,5 °C; koruma eşiği 2,0 °C. Kural ise korumaya yaslanıyor.
   - Güvenlik katmanı LLM'e nadiren müdahale etti: 2.455 karardan 27'sinde.
   - LLM hedefleri kuraldan yaklaşık 2,3 kat daha seyrek değiştiriyor ve F/V'yi yaklaşık üç kat daha az oynatıyor. Bu, daha sakin bir işletme sağlıyor.
5. **Maliyet:**
   - Koşu başına yaklaşık 34 çağrı (normal); arıza koşularında yaklaşık 12, çünkü arıza öncesi kararlar önbellekten geliyor.
   - Çağrı başına yaklaşık 6 s gecikme. 10 dakikalık karar aralığına sığıyor.
   - Final, hesaba giren 1.368 çağrı (kesilen oturum dahil toplam 1.705) ve yaklaşık 7 adet 5 saatlik plan penceresi sürdü.

**Pratik öneri:**
- Varsayılan denetleyici kural tabanlı olmalı.
- LLM'in değer kattığı yer, sürecin olağan dışına çıktığı anlar: arıza belirtileri (T0 sıçraması, uzun doyum). Burada LLM, temkinli bir ikinci görüş ya da olay tetiklemeli bir danışman olarak düşünülebilir.
- Bu hibrit düzen bu projede test edilmedi; bir sonraki adım olarak önerilir.

### 5.4 Sınırlar

- **Tek yapılandırma:** Tek model, tek effort düzeyi, tek prompt ve tek hafıza tasarımı test edildi; hafıza açık/kapalı kıyası yapılmadı. Prompt değişirse LLM'in agresifliği de değişebilir.
- **Adil alternatif test edilmedi:** LLM'in arızadaki artısının bir kısmı yalnızca daha büyük pay tutmasından gelebilir. Eğitim tohumlarındaki hafıza tablosunda (`results/llm/memory.md`), hedefi 2,5 ve 3,0 °C olan kural varyantları arıza sınıfında %0,8 ve %0,3 üst doyum, 50,3 ve 51,1 kJ/mol B enerji veriyor. Yani daha büyük hedefli bir kural da benzer bir güvenlik–enerji noktasına ulaşabilir. Bu varyantlar final testte koşulmadı.
- **Küçük n:** n = 30'da %95 başarı ölçütü dar ayrışıyor (Wilson alt sınırı 0,89). Alt gruplar küçük (14 ve 16).
- **Bağımlı sınıflar:** Aynı tohumun normal ve arıza koşuları yanıt önbelleğini paylaşıyor. Arıza öncesi kararlar iki sınıfta aynı olduğu için sınıflar bağımsız değil.
- **Yeniden üretilebilirlik:** LLM kararları deterministik değil. Commit'lenmiş önbellekle koşular birebir yeniden oynatılabilir. Yeni bir koşu kararları bir ray adımı kadar farklı verebilir, ama ölçülen koşu düzeyi E farkı ≤ 0,03 kJ/mol B.
- **Ortak bilgi düzeyi:** Kural ve LLM aynı model tabanlı tahminciyi (nominal cA0) ve aynı ray adaylarını görüyor. Sonuç bu bilgi düzeyi için geçerli.

## 6. Hibrit denetleyici (Aşama 3c)

**Kurgu:** Normal işletmede kural çalışıyor. Arıza dedektörü alarm verince LLM danışman devreye giriyor ve yalnızca hedef payı öneriyor (2–4 °C). Kontrol-B, LLM'siz karşılaştırma kolu: aynı dedektör alarm verince hedef payı sabit bir miktar artırıyor (Δc* = 0,5 °C).

Dedektör eşikleri ve Kontrol-B, train + hybrid_calib üzerinde (n = 70) LLM'siz kalibre edilip donduruldu. Bu kümede dedektör:
- normal sınıfta 0 yanlış alarm verdi;
- ön ısıtıcı arızalarının 35/35'ini ortalama 2,5 dk (en fazla 3 dk) içinde tespit etti.

**Hipotez testi** (hybrid_test 6000–6059, n = 60, tek sefer):

| Sınıf | Kol | Başarı | E | Üst doyum | maks.\|e\| |
|---|---|---|---|---|---|
| Normal | Sabit PID | 56/60 | 50,96 | %0,74 | 0,68 |
| | Kural / Kontrol-B / Hibrit | 60/60 | 49,12 | %0,00 | 0,72 |
| Ön ısıtıcı (n = 34) | Sabit PID | 34/34 | 49,29 | %16,96 | 3,83 |
| | Kural | 34/34 | 48,90 | %1,45 | 1,57 |
| | Kontrol-B | 34/34 | 48,98 | %1,44 | 1,57 |
| | Hibrit | 34/34 | 48,97 | %1,41 | 1,57 |
| Soğutma kaybı (n = 26) | Kural / Kontrol-B / Hibrit | 26/26 | 49,13 | %0,00 | 0,64 |

<sub>Kaynak: `results/hybrid/test/summary.txt`, `hypotheses.json`, `runs.csv`, `baseline_runs.csv`. 259 gerçek `claude -p` çağrısı hesaba girdi; yeniden denemeler dahil toplam 285 (iki oturum). Kaydedilen 120 birimde LLM hatası yok.</sub>

| Hipotez | Sonuç | Değer [%95 GA] |
|---|---|---|
| H1: normal ΔE(hibrit − kural) ≤ +0,3 | TUTTU | 0,00 [0,00; 0,00] |
| H2: ön ısıtıcı Δüst doyum(hibrit − kural) < 0 | TUTMADI | −0,03 [−0,09; +0,01] puan |
| H3: hibrit, Kontrol-B'den doyumda ya da E'de iyi | TUTMADI | doyum −0,02 [−0,07; 0,00], E −0,01 [−0,03; +0,02] |
| G: başarı ≥ %95 | TUTTU | 60/60, 60/60 |

- **Hibrit etkisiz kaldı.** LLM yüksek pay önerdi (medyan 3,0 °C; önerilerin 62'si 4,0 °C), ama büyük bir T0 düşüşünde bu öneri uygulanamıyor. Kural rayın ucunu seçiyor, güvenlik katmanı da noktayı koruma eşiğine taşıyor; uygulanan pay böylece yaklaşık 2 °C'de kalıyor.
- **Doyumu belirleyen geçiş süresi.** Doyumun büyük kısmı arızanın 2.–15. dakikalarında, yani tespitten sonra oluşuyor. Burada belirleyici olan, hedef payın büyüklüğü değil, rampa hızıyla sınırlanan geçiş süresi.
- **3b'deki avantajın kaynağı.** 3b LLM'inin arızadaki avantajı, payı arızadan önce büyük tutmasından geliyordu. Tepkisel bir danışman bunu üretemiyor.

## 7. Ekonomik MPC (Aşama 4)

**Kurgu:** MPC, kural ve LLM ile aynı üst katmanda hedef (F/V, T_sp) seçiyor.
- **Öngörü:** 30 dk; PID + rampa + nominal model kapalı çevrimi.
- **Amaç:** mol B başına enerji.
- **Kısıtlar:** pay ≥ 2 °C ve P ≥ P_nom sert kısıt; öngörülen doyum ve |e| yumuşak kısıt.
- **Kollar:** MPC-nom (ölçülen T0, nominal kestirim) ve MPC-EKF (durum ve T0 için genişletilmiş Kalman filtresi).
- **Ayar:** Hareket cezası train + hybrid_calib üzerinde seçilip donduruldu (0,5).

**Final kıyası:**

| | Kol | Normal E | Ön ısıtıcı üst doyum | Ön ısıtıcı maks.\|e\| | Başarı (normal) |
|---|---|---|---|---|---|
| **4000–4029** | Sabit PID | 50,94 | %17,21 | 4,75 | 28/30 |
| | Kural | 49,16 | %1,91 | 1,61 | 30/30 |
| | LLM-3b | 50,59 | %1,07 | 1,28 | 30/30 |
| | MPC-nom | 49,14 | %1,78 | 1,56 | 30/30 |
| | MPC-EKF | 49,26 | %1,53 | 1,50 | 30/30 |
| **6000–6059** | Sabit PID | 50,96 | %16,96 | 3,83 | 56/60 |
| | Kural | 49,12 | %1,45 | 1,57 | 60/60 |
| | Hibrit | 49,12 | %1,41 | 1,57 | 60/60 |
| | MPC-nom | 49,10 | %1,49 | 1,49 | 60/60 |
| | MPC-EKF | 49,22 | %1,22 | 1,37 | 60/60 |

<sub>Kaynak: `results/mpc/final_test/summary.txt`, `results/mpc/hybrid_test/summary.txt`, `hypotheses.json`. LLM-3b ve hibrit kayıtlı koşulardan, tohum tohum eşleştirildi.</sub>

| Karşılaştırma | 4000–4029 | 6000–6059 |
|---|---|---|
| M1 MPC-nom: normal ΔE vs kural ≤ +0,3 | TUTTU: −0,02 [−0,03; −0,00] (üstün) | TUTTU: −0,02 [−0,03; −0,01] (üstün) |
| M1 MPC-EKF | TUTTU: +0,11 [+0,09; +0,12] | TUTTU: +0,10 [+0,09; +0,11] |
| M2 MPC-nom: ön ısıtıcı Δüst doyum vs kural < 0 | TUTMADI: −0,13 [−0,33; +0,00] | TUTMADI: +0,05 [−0,07; +0,16] |
| M2 MPC-EKF | TUTTU: −0,38 [−0,79; −0,08] | TUTTU: −0,23 [−0,39; −0,09] |
| M3: EKF − nom | ΔE +0,12; Δdoyum −0,25 [−0,61; −0,03] | ΔE +0,12; Δdoyum −0,28 [−0,42; −0,14] |
| G: başarı ≥ %95 | TUTTU (30/30) | TUTTU (60/60) |

- **MPC-nom:** Enerjide kural kadar iyi. Aradaki fark istatistiksel olarak anlamlı ama pratikte önemsiz.
- **MPC-EKF:** Model tabanlı kestirimle ön ısıtıcı arızasında doyumu ve sapmayı anlamlı biçimde azaltıyor. Bedeli küçük: yaklaşık +0,12 kJ/mol B. Bu, kural ile LLM-3b arasındaki enerji farkının onda biri. 6000 kümesinde hibritten de iyi: Δdoyum −0,20 [−0,36; −0,05].
- **Sınırlar:**
  - Farklar mutlak olarak küçük: ön ısıtıcı doyumunda puanın onda biri düzeyinde.
  - 4000–4029 kümesi projede ikinci kez kullanıldı. MPC için görülmemiş veri; ayarlar bu kümeye bakılmadan donduruldu.

## 8. Animasyonlar

Tohum 4010'da (normal sınıf) ve 4011'de (arıza sınıfı, ön ısıtıcı) beş denetleyicinin GIF'leri `figures/` altında: sabit PID, kural, LLM-3b, MPC-nom, MPC-EKF. Her GIF, koşunun yeniden üretilmesiyle çizildi ve kayıtlı final metrikleriyle (E, doyum, maks.|e|, başarı) birebir doğrulandı. LLM-3b yalnızca önbellekten oynatıldı, yeni çağrı yapılmadı. Örnekler README'de.
