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

Ürün başına enerji `E = |Q̇K| / P` [kJ/mol B], burada `P = F/V · VR · cB` [mol B/sa].
`python scripts/run_energy_opt.py` bu metriği şu kısıtlar altında en aza indirir: `P ≥ P_nom` ve `Q̇K ≤ −pay`. Paylar `config/*.toml` dosyasındaki `[energy_opt]` bölümünde tanımlı.

Varsayımlar:
- **Besleme ön ısıtması enerji hesabına dahil değildir.** Besleme sıcaklığı T0 = 104,9 °C sabit bir sınır koşulu kabul edilir. Beslemeyi bu sıcaklığa getirmek için harcanan ısı, `ρ·Cp·VR·F/V·(T0 − T_ortam)`, sayılmaz. Bu ısı F/V ile doğrusal arttığı için, dahil edilmemesi yüksek debili işletmeyi olduğundan daha verimli gösterir.
  - Kaba tahmin, T_ortam = 20 °C ile: nominal noktada ön ısıtma yaklaşık 34 000 kJ/sa, yani |Q̇K|'nin yaklaşık 30 katı.
- Yalnızca ceketten çekilen ısı yükü |Q̇K| sayılır. Soğutma ortamının pompalanması ve karıştırma gücü hesaba katılmaz. Ayrıca B'yi tepkimeye girmemiş A'dan ayırmanın maliyeti de hesaba katılmaz.
- Isıtma (Q̇K > 0) girdi sınırları gereği yasaktır. Soğutma ve ısıtma enerjisi aynı ağırlıkla sayılır.

## API anahtarı (.env)

Sonraki aşamalardaki yapay zekâ ajanı, API anahtarını proje kökündeki `.env` dosyasından okuyacak. `.env` dosyası `.gitignore` içinde, bu yüzden **asla commit'lenmez**:

```bash
# .env
ANTHROPIC_API_KEY=...
```
