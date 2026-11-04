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

## API anahtarı (.env)

Sonraki aşamalardaki yapay zekâ ajanı, API anahtarını proje kökündeki `.env` dosyasından okuyacak. `.env` dosyası `.gitignore` içinde, bu yüzden **asla commit'lenmez**:

```bash
# .env
ANTHROPIC_API_KEY=...
```
