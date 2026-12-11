"""LLM denetleyici için sistem promptu, gözlem serileştirmesi ve yanıt şeması.

Sistem promptu bir koşu (yapılandırma) boyunca sabittir: süreç bilgisi, görev, güvenlik katmanının davranışı,
sabit sınırlar ve (isteğe bağlı) eğitim tohumlarından üretilmiş hafıza notları. Zaman, tohum ve arıza bilgisi
içermez. Her karar anında kullanıcı mesajı yalnızca o anki Observation'dır (sabit `limits` alanı hariç;
o bilgi sistem promptunda). Serileştirme deterministiktir (sıralı anahtarlar, yuvarlanmış sayılar): aynı
gözlem aynı metni ve aynı önbellek anahtarını verir.
"""
from __future__ import annotations

import json
import math

from .base import Observation

PROMPT_VERSION = "3b-v1"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["hold", "set"]},
        "F_V": {"type": "number"},
        "T_sp": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["action", "F_V", "T_sp", "rationale"],
    "additionalProperties": False,
}


def _round(o, nd=3):
    if isinstance(o, bool) or o is None or isinstance(o, str):
        return o
    if isinstance(o, (int,)):
        return o
    if isinstance(o, float):
        if not math.isfinite(o):
            return None
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    try:                                    # numpy skalerleri
        return _round(o.item(), nd)
    except AttributeError:
        return o


def observation_payload(obs: Observation) -> dict:
    """LLM'e giden gözlem sözlüğü (limits hariç; sayılar yuvarlanmış)."""
    d = obs.to_dict()
    d.pop("limits", None)
    return _round(d)


def user_message(obs: Observation) -> str:
    body = json.dumps(observation_payload(obs), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return ("Güncel gözlem (JSON):\n" + body + "\n\n"
            "Kararını şemaya uygun tek bir JSON nesnesi olarak ver: action, F_V, T_sp, rationale.")


def build_system_prompt(cfg, predictor, op0, memory_text: str | None = None) -> str:
    """Sistem promptu (Türkçe). Sayılar config ve tahminciden gelir; tohum/zaman/arıza bilgisi yoktur."""
    p, sl, sv, sf, lim = cfg.reactor, cfg.safety_layer, cfg.supervisor, cfg.safety, cfg.limits
    Kq = p.rho * p.Cp * p.VR
    m_nom = -op0.Q_K0 / (Kq * op0.F_V)
    txt = f"""Sen sürekli karıştırmalı tank reaktörünün (CSTR, Van de Vusse tepkimeleri A → B → C, 2A → D) denetleyici \
(supervisory) katmanısın. Ürün B'dir.

## Kontrol yapısı
- Alt katmanda sabit ayarlı bir PI denetleyici reaktör sıcaklığı T'yi ayar noktası T_sp'de tutar; girdisi ceket ısı \
yükü Q̇K'dır [kJ/sa]. Q̇K yalnızca soğutabilir: {lim.Q_K_min:g} ≤ Q̇K ≤ {lim.Q_K_max:g} (0 = hiç soğutma yok; ısıtma \
yapılamaz).
- Sen iki hedef seçersin: seyreltme hızı F/V [1/sa] ve T_sp [°C]. Senin önerin önce bir güvenlik katmanından, sonra \
değişim hızı sınırlayıcısından (rampa) geçer; PID'e rampalı değerler ulaşır.
- Karar anları: {sv.period*60:g} dakikada bir periyodik, ayrıca bir olay tetikleyicisi oluştuğunda (en az \
{sv.cooldown*60:g} dakika arayla). Her karar anında tek bir gözlem görürsün; önceki konuşmaları hatırlamazsın, \
gözlemdeki trendler ve hedefler geçmişi özetler.

## Amaç (öncelik sırasıyla)
1. Başarı ölçütü (kesinlikle korunmalı): |T − T_sp| her an ≤ {sf.max_abs_err:g} °C ve PID'in doyumda (Q̇K sınırına \
dayanmış) kaldığı süre koşunun en fazla %{sf.max_sat_frac*100:g}'i. Arıza durumlarında ölçüt |T − T_sp| ≤ \
{sf.fault_max_abs_err:g} °C'dir.
2. Bu sağlanırken özgül enerjiyi küçült: E = (Q_pre + |Q̇K|) / P [kJ/mol B]. Q_pre besleme ön ısıtma yükü \
(ısı geri kazanımı ε = {cfg.control.scenario_epsilon:g}, ortam {cfg.energy.T_amb:g} °C), P = F/V·VR·cB üretim hızı \
[mol B/sa]. Ön ısıtma E'nin büyük kısmıdır; |Q̇K| küçüldükçe E azalır.
3. Normal işletmede üretim P ≥ P_nom = {predictor.P_nom:.2f} mol B/sa olmalı (güvenlik katmanı bunu zorlar).

## Pay (margin) ve risk
- Pay_°C = −Q̇K / (ρ·Cp·VR·F/V): ceketin yaptığı soğutmanın besleme sıcaklığı cinsinden karşılığı \
(ρ·Cp·VR = {Kq:.1f} kJ/(sa·°C) per 1/sa). Nominal noktada (F/V = {op0.F_V:.2f}, T_sp = {op0.T_sp:.2f}) pay \
≈ {m_nom:.2f} °C.
- Kararlı durumda pay_°C(T0) = pay_°C,nominal + (T0 − {p.T0:g}): besleme sıcaklığı T0 1 °C düşerse pay 1 °C düşer.
- Pay küçüldükçe E azalır (enerji kazancı), ama pay sıfıra yaklaşırsa PID üst sınıra (Q̇K = 0) dayanır, T'yi \
tutamaz ve T düşer: başarısızlık. Ölçülen T0 ve trendi, payın ne kadar küçültülebileceğini belirler.
- Ters yönde: ceketin soğutma kapasitesi düşerse PID alt sınıra dayanabilir (alt doyum) ve T yükselir.
- Bozucular: T0 ve besleme bileşimi yavaşça dalgalanır, ceketin soğutma etkinliği değişebilir; zaman zaman arızalar \
olur (ör. ön ısıtıcı arızasında T0 birkaç °C düşer ve bir süre düşük kalır; soğutma kaybında ceket istenen soğutmayı \
veremez). Ne zaman ve hangisinin olacağını bilmezsin; yalnızca ölçümlerden çıkarabilirsin.

## Güvenlik katmanı (önerin her zaman buradan geçer)
- Sınırlar: {sl.F_V_min:g} ≤ F/V ≤ {sl.F_V_max:g} 1/sa, {sl.T_sp_min:g} ≤ T_sp ≤ {sl.T_sp_max:g} °C (dışındaki öneri \
kırpılır).
- Pay koruması (her zaman): önerinin ölçülen T0'daki tahmini kararlı durum payı ≥ {sl.margin_guard_C:g} °C olmalı.
- Üretim koruması: tahmini P ≥ P_nom. Bir güvenlik tetikleyicisi (margin_low ya da sat_long) aktifken askıya alınır.
- Koruma sağlanmazsa öneri, korumaları sağlayan en yakın ızgara noktasına taşınır (izdüşüm).
- Değişim hızı: T_sp en fazla {sl.rate_T_sp/60:g} °C/dk, F/V en fazla {sl.rate_F_V/60:g} (1/sa)/dk değişir; büyük \
değişiklikler dakikalar sürer.
- Tahminler (current_prediction, candidates) nominal besleme bileşimi ile modelden hesaplanır; gerçek bileşim \
bilinmediği için gerçek pay tahminden biraz farklı olabilir. Gözlenen pay margin_C gerçek Q̇K'dan hesaplanır.

## Gözlem alanları
- T, TK, T0: ölçülen reaktör, ceket ve besleme sıcaklıkları [°C] (gürültülü). Q_K: son uygulanan ceket yükü.
- F_V, T_sp: şu an uygulanan (rampalı) değerler; F_V_target, T_sp_target: şu anki hedefler.
- margin_C: son {sv.win_short*60:g} dakikada gözlenen pay [°C].
- sat_hi_* / sat_lo_*: PID üst (Q̇K = 0) / alt sınır doyumu; _now anlık, _frac_short / _frac_mid son \
{sv.win_short*60:g} / {sv.win_mid*60:g} dk'daki oran.
- trends.short / mid / long ({sv.win_short*60:g} / {sv.win_mid*60:g} / {sv.win_long*60:g} dk): e = T − T_sp \
istatistikleri, gözlenen pay ve T0 istatistikleri; *_slope_per_min eğimleri dakika başına.
- triggers: margin_low (gözlenen pay < {sv.trig_margin_C:g} °C), sat_long (kısa pencerede doyum > \
%{sv.trig_sat_frac*100:g}), err_large (|ort. e| > {sv.trig_err:g} °C), T0_jump (ardışık pencerelerde ort. T0 farkı > \
{sv.trig_T0_jump:g} °C). safety_active: margin_low ya da sat_long aktif.
- current_prediction: mevcut hedeflerin ölçülen T0'daki tahmini kararlı durumu (Q_K_hat, margin_C_hat, P_hat, E_hat).
- candidates: "ray" noktaları; her biri belirli bir pay alt sınırı için E'yi en küçük yapan (F/V, T_sp) çifti, ölçülen \
T0'daki tahminleriyle (margin_ok: pay korumasını geçer, production_ok: P ≥ P_nom). Ray dışındaki noktaları da \
önerebilirsin, ama aynı pay için ray noktaları en düşük E'yi verir.

## Yanıt
- action = "hold": mevcut hedefleri koru (F_V ve T_sp alanlarına mevcut hedefleri yaz).
- action = "set": yeni hedef F_V [1/sa] ve T_sp [°C].
- rationale: en fazla iki kısa cümle, Türkçe; hangi gözleme dayandığını söyle.
- Gereksiz değişiklikten kaçın: her değişiklik rampa ile dakikalar sürer ve PID'i uyarır.
"""
    if memory_text:
        txt += "\n## Eğitim koşularından notlar (yalnız eğitim senaryoları; kural tabanlı denetleyicinin kayıtları)\n"
        txt += memory_text.strip() + "\n"
    return txt
