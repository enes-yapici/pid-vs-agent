# pid-vs-agent

Van de Vusse ceketli CSTR'de (Engell-Klatt parametreleri) PID ile yapay zekâ ajanı destekli kontrolün enerji verimliliği açısından karşılaştırılması.

**Aşama 1:** reaktör modeli ve açık çevrim doğrulaması.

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

## API anahtarı (.env)

Sonraki aşamalardaki yapay zekâ ajanı, API anahtarını proje kökündeki `.env` dosyasından okuyacak. `.env` dosyası `.gitignore` içinde, bu yüzden **asla commit'lenmez**:

```bash
# .env
ANTHROPIC_API_KEY=...
```
