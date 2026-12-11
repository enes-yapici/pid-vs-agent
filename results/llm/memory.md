Kaynak: eğitim senaryoları (normal ve arıza sınıfı); ana kural tabanlı denetleyici: ölçülen T0'da hedef pay 1 °C, güvenlik tetikleyicisinde +0.5 °C, histerezis ±0.5 °C; pay koruması 2 °C olduğundan uygulanan tahmini pay pratikte korumanın hemen üstünde kalır. Sonuç tabloları ana kuralı ve daha büyük hedefli (2.5, 3, 3.5 °C) kural varyantlarını birlikte içerir.

Referans sonuçlar (eğitim senaryoları, koşu ortalamaları):

| denetleyici | sınıf | başarı | E [kJ/mol B] | P [mol B/sa] | üst doyum | alt doyum |
|---|---|---|---|---|---|---|
| sabit PID | normal | 80% | 50.29 | 154.6 | %0.77 | %0.00 |
| sabit PID | arıza | 100% | 49.33 | 154.5 | %12.44 | %0.00 |
| kural | normal | 100% | 48.98 | 165.9 | %0.00 | %0.00 |
| kural | arıza | 100% | 48.85 | 160.9 | %1.51 | %0.00 |
| kural, hedef 2.5 °C | normal | 100% | 50.70 | 159.2 | %0.00 | %0.00 |
| kural, hedef 2.5 °C | arıza | 100% | 50.32 | 155.2 | %0.81 | %0.00 |
| kural, hedef 3 °C | normal | 100% | 51.56 | 158.2 | %0.00 | %0.00 |
| kural, hedef 3 °C | arıza | 100% | 51.12 | 154.2 | %0.31 | %0.04 |
| kural, hedef 3.5 °C | normal | 100% | 52.65 | 157.4 | %0.00 | %0.00 |
| kural, hedef 3.5 °C | arıza | 100% | 52.12 | 153.4 | %0.11 | %0.97 |

Kural kararlarından sonra 10 dk içindeki sonuçlar. m̂: uygulanan hedefin ölçülen T0'daki tahmini payı [°C]; T0 eğimi orta pencereden (düşüyor < -0.03, yükseliyor > 0.03 °C/dk). P(üst doyum): ufukta en az bir adım Q̇K = 0 sınırında; p10(min pay): ufuktaki en küçük gözlenen payın 10. yüzdeliği; ort. gözlenen pay: ufuktaki gözlenen payın ortalaması (tahminle farkı, besleme bileşiminin nominalden sapması ve dinamikten gelir).

Sınıf: normal

| m̂ aralığı | T0 eğimi | n | P(üst doyum) | ort. üst doyum | P(alt doyum) | P(maks.|e| > 0,5) | ort. gözlenen pay | p10(min pay) |
|---|---|---|---|---|---|---|---|---|
| 2.0–2.2 | T0 düşüyor | 177 | 0.00 | %0.00 | 0.00 | 0.03 | 1.98 | 0.75 |
| 2.0–2.2 | T0 sabit | 404 | 0.00 | %0.00 | 0.00 | 0.01 | 1.84 | 0.65 |
| 2.0–2.2 | T0 yükseliyor | 193 | 0.00 | %0.00 | 0.00 | 0.00 | 1.71 | 0.43 |
| 2.2–2.5 | T0 düşüyor | 19 | 0.00 | %0.00 | 0.00 | 0.00 | 2.70 | 1.65 |
| 2.2–2.5 | T0 sabit | 18 | 0.00 | %0.00 | 0.00 | 0.00 | 2.59 | 1.58 |
| 2.2–2.5 | T0 yükseliyor | 4 | 0.00 | %0.00 | 0.00 | 0.00 | 2.44 | 1.49 |
| 2.5–3.0 | T0 düşüyor | 72 | 0.00 | %0.00 | 0.00 | 0.00 | 2.84 | 1.55 |
| 2.5–3.0 | T0 sabit | 161 | 0.00 | %0.00 | 0.00 | 0.02 | 2.80 | 1.48 |
| 2.5–3.0 | T0 yükseliyor | 63 | 0.00 | %0.00 | 0.00 | 0.03 | 2.75 | 1.40 |
| 3.0–3.5 | T0 düşüyor | 80 | 0.00 | %0.00 | 0.00 | 0.06 | 3.08 | 1.55 |
| 3.0–3.5 | T0 sabit | 156 | 0.00 | %0.00 | 0.00 | 0.01 | 2.95 | 1.47 |
| 3.0–3.5 | T0 yükseliyor | 78 | 0.00 | %0.00 | 0.00 | 0.03 | 2.89 | 1.29 |
| 3.5–∞ | T0 düşüyor | 30 | 0.00 | %0.00 | 0.00 | 0.17 | 3.51 | 1.75 |
| 3.5–∞ | T0 sabit | 73 | 0.00 | %0.00 | 0.00 | 0.03 | 3.55 | 1.96 |
| 3.5–∞ | T0 yükseliyor | 61 | 0.00 | %0.00 | 0.00 | 0.11 | 3.47 | 1.85 |

Sınıf: arıza

| m̂ aralığı | T0 eğimi | n | P(üst doyum) | ort. üst doyum | P(alt doyum) | P(maks.|e| > 0,5) | ort. gözlenen pay | p10(min pay) |
|---|---|---|---|---|---|---|---|---|
| 2.0–2.2 | T0 düşüyor | 308 | 0.17 | %4.90 | 0.00 | 0.23 | 1.78 | -0.00 |
| 2.0–2.2 | T0 sabit | 496 | 0.07 | %1.57 | 0.00 | 0.18 | 1.88 | 0.24 |
| 2.0–2.2 | T0 yükseliyor | 238 | 0.08 | %0.66 | 0.00 | 0.11 | 1.77 | 0.32 |
| 2.2–2.5 | T0 düşüyor | 16 | 0.00 | %0.00 | 0.00 | 0.00 | 2.64 | 1.62 |
| 2.2–2.5 | T0 sabit | 19 | 0.05 | %1.14 | 0.00 | 0.11 | 2.63 | 0.87 |
| 2.2–2.5 | T0 yükseliyor | 8 | 0.00 | %0.00 | 0.00 | 0.38 | 2.86 | 1.49 |
| 2.5–3.0 | T0 düşüyor | 76 | 0.03 | %1.03 | 0.00 | 0.11 | 2.62 | 1.30 |
| 2.5–3.0 | T0 sabit | 133 | 0.02 | %0.58 | 0.00 | 0.03 | 2.75 | 1.49 |
| 2.5–3.0 | T0 yükseliyor | 73 | 0.00 | %0.00 | 0.00 | 0.21 | 2.91 | 1.39 |
| 3.0–3.5 | T0 düşüyor | 83 | 0.05 | %0.72 | 0.00 | 0.16 | 2.93 | 1.30 |
| 3.0–3.5 | T0 sabit | 113 | 0.04 | %1.12 | 0.00 | 0.08 | 2.94 | 1.34 |
| 3.0–3.5 | T0 yükseliyor | 80 | 0.00 | %0.00 | 0.04 | 0.25 | 3.13 | 1.38 |
| 3.5–∞ | T0 düşüyor | 31 | 0.03 | %0.05 | 0.03 | 0.26 | 3.29 | 1.63 |
| 3.5–∞ | T0 sabit | 66 | 0.03 | %0.08 | 0.03 | 0.17 | 3.53 | 1.63 |
| 3.5–∞ | T0 yükseliyor | 81 | 0.00 | %0.00 | 0.17 | 0.27 | 3.57 | 2.01 |
