"""Hibrit denetleyici (Aşama 3c): kural varsayılan, arıza belirtisinde danışman. Plan: docs/plan_hibrit.md.

Kararlar (2026-12-14): eylem alanı A1 — danışman YALNIZ hedef pay c* [°C] önerir (ölçülen T0'daki tahmini kararlı
durum payı, kuralın target_C'si ile aynı anlam); çağrı politikası P1 — danışman AKTİF'e girişte, AKTİF iken her
periyodik (10 dk) kararda ve yeni bir sinyal türü kalıcılaşınca çağrılır. Aradaki kararları kural, son öneriyle verir.

Durum makinesi (tohum başına; runner'ın monitor kancasıyla her örnekte ilerler):
  KAPALI --alarm--> AKTİF --(sinyaller t_clean_min boyunca temiz)--> SOĞUMA --(t_cool_min)--> KAPALI
  SOĞUMA --alarm--> AKTİF (yeniden giriş; danışman çağrılır)
  SOĞUMA'da danışman çağrılmaz; hedef pay son öneriden kuralın kendi hedefine cool_rate_C_per_min ile iner
  (her cool_step_min'de zorunlu karar).
Danışmanlar:
  LLMAdvisor   : 3b altyapısı (claude -p arka ucu, önbellek, yeniden deneme, hata -> önceki öneriyi koru,
                 LLMUnavailable), kendi şeması ve prompt sürümü (3c-v1).
  FixedAdvisor : Kontrol-B — AKTİF'te her zaman c* = margin_guard_C + control_b_delta_C (LLM yok).
Güvenlik katmanı, rampa ve PID değişmez; kural aynı bant/ray mantığıyla öneriyi uygular.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .base import Decision, Observation, Supervisor
from .detector import SIGNALS, FaultDetector
from .llm_agent import LLMSupervisor
from .llm_prompt import observation_payload
from .logging import stable_hash
from .rule_based import RuleSupervisor

PROMPT_VERSION_HYBRID = "3c-v1"
OFF, ACTIVE, COOL = 0, 1, 2
STATE_NAME = {OFF: "kapalı", ACTIVE: "aktif", COOL: "soğuma"}

ADVICE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["hold", "set"]},
        "margin_C": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["action", "margin_C", "rationale"],
    "additionalProperties": False,
}


def validate_advice(data) -> tuple[dict | None, str | None]:
    if not isinstance(data, dict):
        return None, "yanıt JSON nesnesi değil"
    act = data.get("action")
    if act not in ("hold", "set"):
        return None, f"geçersiz action: {act!r}"
    out = {"action": act, "rationale": str(data.get("rationale", ""))[:600], "margin_C": None}
    v = data.get("margin_C")
    ok = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))
    if act == "set" and not ok:
        return None, f"geçersiz margin_C: {v!r}"
    if ok:
        out["margin_C"] = float(v)
    return out, None


def advisor_message(obs: Observation, det: dict) -> str:
    body = json.dumps({"observation": observation_payload(obs), "detector": det}, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=float)
    return ("Arıza dedektörü alarm durumunda. Güncel gözlem ve dedektör bilgisi (JSON):\n" + body + "\n\n"
            "Kararını şemaya uygun tek bir JSON nesnesi olarak ver: action, margin_C, rationale.")


def build_hybrid_system_prompt(cfg, predictor, op0, memory_text: str | None = None) -> str:
    p, sl, sv, hs, sf = cfg.reactor, cfg.safety_layer, cfg.supervisor, cfg.hybrid, cfg.safety
    lo, hi = sl.margin_guard_C, sl.margin_guard_C + hs.advice_span_C
    txt = f"""Sen sürekli karıştırmalı tank reaktörünün (CSTR, Van de Vusse tepkimeleri, ürün B) denetleyici katmanında bir \
DANIŞMANSIN. Normal işletmede kural tabanlı bir denetleyici çalışır; sen yalnızca bir arıza dedektörü alarm verdiğinde \
devreye girersin.

## Kontrol yapısı
- Alt katmanda sabit ayarlı bir PI denetleyici reaktör sıcaklığı T'yi ayar noktası T_sp'de tutar; girdisi ceket ısı \
yükü Q̇K'dır ve yalnızca soğutabilir ({cfg.limits.Q_K_min:g} ≤ Q̇K ≤ {cfg.limits.Q_K_max:g} kJ/sa).
- Kural tabanlı denetleyici F/V ve T_sp hedeflerini, istenen pay için en düşük enerjili işletme noktasından ("ray") \
seçer. Pay_°C = −Q̇K / (ρ·Cp·VR·F/V); kararlı durumda pay_°C(T0) = pay_°C,nominal + (T0 − {p.T0:g}).
- Kuralın kendi hedef payı küçüktür; güvenlik katmanı her zaman tahmini payı ≥ {sl.margin_guard_C:g} °C tutar. Bu \
yüzden normal işletmede pay yaklaşık {sl.margin_guard_C:g} °C'dir: enerji açısından iyi, ama ani bir bozucuya karşı \
az yedek bırakır.

## Senin görevin
- Alarm süresince kurala tek bir sayı önerirsin: hedef pay margin_C [°C] = önerilen işletme noktasının ölçülen T0'daki \
tahmini kararlı durum payı. İzin verilen aralık [{lo:g}; {hi:g}] °C; dışı kırpılır. Bir önceki önerinden en fazla \
{hs.advice_max_step_C:g} °C farklı olabilir (fazlası sınırlanır).
- Kural önerini kendi histerezisi ve ray mantığıyla uygular; güvenlik katmanı ve değişim hızı sınırları (T_sp \
{sl.rate_T_sp/60:g} °C/dk, F/V {sl.rate_F_V/60:g} (1/sa)/dk) her zaman geçerlidir.
- Takas: daha büyük pay, PID'in üst sınıra (Q̇K = 0, ısıtamaz) dayanma ve T'nin düşme riskini azaltır; ama özgül \
enerjiyi E = (Q_pre + |Q̇K|) / P [kJ/mol B] artırır. Amaç, arıza sırasında başarı ölçütünü (|T − T_sp| ≤ \
{sf.fault_max_abs_err:g} °C; mümkünse ≤ {sf.max_abs_err:g} °C ve doyumsuz) korurken payı gereğinden fazla büyütmemek.
- Alarm yanlış olabilir; dedektör yalnızca ölçümlere bakar. Ne tür bir arıza olduğunu bilmezsin, ölçümlerden çıkarırsın.
- Alarm bitince kural kendi hedefine kendiliğinden döner; bunu sen yönetmezsin.

## Dedektör sinyalleri (detector.signals: şu an kalıcı olanlar)
- T0_drop: besleme sıcaklığı kısa sürede belirgin düştü (son {sv.win_short*60:g} dk ortalaması, son {sv.win_long*60:g} \
dk ortalamasının {hs.det_T0_drop_C:g} °C'den fazla altında).
- T0_below_envelope: T0, normal dalgalanma zarfının (nominal ± {cfg.disturbances.T0_envelope:g} °C) altında.
- sat_lo: PID alt sınıra dayanıyor (ceket istenen soğutmayı veremiyor).
- sat_hi_persist: PID son {sv.win_mid*60:g} dk'da sık sık üst sınırda (Q̇K = 0).
- err_persist: son {sv.win_mid*60:g} dk'da ortalama |T − T_sp| büyük.
- margin_mismatch: gözlenen pay ile model tahmini arasında kalıcı fark (gerçek koşullar nominalden sapmış).
- Diğer alanlar: seen_signals (bu alarm olayında görülenler), alarm_minutes, previous_advice_C, rule_default_C, \
allowed_C, call_reason (entry | periodic | new_signal | reentry).
- Gözlem (observation) alanları kuralın gördükleriyle aynıdır: ölçülen T, TK, T0, Q_K, uygulanan/hedef F_V ve T_sp, \
gözlenen pay margin_C, doyum oranları, 2/10/30 dk trendleri, current_prediction ve ray adayları (candidates).

## Yanıt
- action = "set": margin_C'yi öner. action = "hold": önceki önerini koru (margin_C alanına önceki öneriyi ya da \
rule_default_C'yi yaz).
- rationale: en fazla iki kısa cümle, Türkçe; hangi sinyale/gözleme dayandığını söyle.
"""
    if memory_text:
        txt += "\n## Eğitim koşularından notlar\n" + memory_text.strip() + "\n"
    return txt


class LLMAdvisor(LLMSupervisor):
    """3b LLM çağrı altyapısı, A1 şeması ve 3c prompt sürümüyle."""
    name = "llm_advisor"

    def __init__(self, backend, system_prompt: str, **kw):
        super().__init__(backend, system_prompt, schema=ADVICE_SCHEMA, validate=validate_advice,
                         prompt_version=PROMPT_VERSION_HYBRID, **kw)

    def advise(self, obs: Observation, det: dict) -> dict:
        r, m = self.call_accounted(advisor_message(obs, det))
        if not r["ok"]:
            return dict(ok=False, action=None, margin_C=None, rationale="LLM hatası: önceki öneri korundu", llm=m)
        d = r["data"]
        return dict(ok=True, action=d["action"], margin_C=d["margin_C"], rationale=d["rationale"], llm=m)


class FixedAdvisor:
    """Kontrol-B: AKTİF'te sabit hedef pay (LLM yok)."""
    name = "control_b"

    def __init__(self, margin_C: float):
        self.margin_C = float(margin_C)
        self.concurrency = 1

    def config(self) -> dict:
        return {"name": self.name, "margin_C": self.margin_C}

    def advise(self, obs: Observation, det: dict) -> dict:
        return dict(ok=True, action="set", margin_C=self.margin_C, rationale=f"Kontrol-B: sabit {self.margin_C:g} °C",
                    llm=None)


class HybridSupervisor(Supervisor):
    uses_index = True

    def __init__(self, rule: RuleSupervisor, advisor, cfg, name: str | None = None):
        self.rule, self.advisor, self.cfg = rule, advisor, cfg
        self.hs, self.sl = cfg.hybrid, cfg.safety_layer
        self.name = name or ("hybrid" if isinstance(advisor, LLMAdvisor) else "control_b")
        self.det = FaultDetector(cfg.hybrid, cfg.reactor.T0, cfg.disturbances.T0_envelope)
        self.lo, self.hi = self.sl.margin_guard_C, self.sl.margin_guard_C + self.hs.advice_span_C
        self.k = 0

    def config(self) -> dict:
        hs = {k: getattr(self.hs, k) for k in self.hs.__dataclass_fields__}
        return {"name": self.name, "rule": self.rule.config(), "advisor": self.advisor.config(), "hybrid": hs,
                "hybrid_hash": stable_hash(hs)}

    # --- koşu başı ---------------------------------------------------------------------------
    def attach(self, n: int, Ts: float):
        self.n, self.Ts = n, Ts
        self.det.attach(n)
        self.period_n = int(round(self.cfg.supervisor.period / Ts))
        self.state = np.full(n, OFF)
        self.advice = [None] * n
        self.need, self.reason = np.zeros(n, bool), [""] * n
        self.seen = [set() for _ in range(n)]
        self.active_now = [set() for _ in range(n)]
        self.ep_start = np.zeros(n, int)
        self.clean_since = [None] * n
        self.cool_start, self.cool_from = np.zeros(n, int), np.zeros(n)
        self.last_cool_dec = np.zeros(n, int)
        self.ep_calls = np.zeros(n, int)
        self.st = [dict(n_alarm_events=0, active_steps=0, cool_steps=0, n_advice_calls=0, n_advice_errors=0,
                        n_advice_hold=0, n_advice_clipped=0, n_advice_step_limited=0, n_cap_skips=0,
                        alarm_on_k=[], alarm_off_k=[], signals_seen=set()) for _ in range(n)]

    # --- her örnek ----------------------------------------------------------------------------
    def monitor(self, k: int, sig: dict) -> np.ndarray:
        self.k = k
        alarm, P, dirty = self.det.update(sig)
        hs, dt_min = self.hs, self.Ts * 60.0
        force = np.zeros(self.n, bool)
        for i in range(self.n):
            now = {s for s in SIGNALS if P[s][i]}
            self.active_now[i] = now
            st = self.st[i]
            if self.state[i] == OFF:
                if alarm[i]:
                    self._enter(i, k, now, "entry")
                    force[i] = True
            elif self.state[i] == ACTIVE:
                st["active_steps"] += 1
                new = now - self.seen[i]
                if new:
                    self.seen[i] |= new
                    st["signals_seen"] |= new
                    if not self.need[i]:
                        self.need[i], self.reason[i] = True, "new_signal"
                        force[i] = True
                if alarm[i] or dirty[i]:
                    self.clean_since[i] = None
                elif self.clean_since[i] is None:
                    self.clean_since[i] = k
                elif (k - self.clean_since[i]) * dt_min >= hs.t_clean_min:
                    self.state[i] = COOL
                    self.cool_start[i] = k
                    # öneri yoksa (ör. tüm çağrılar hatalı) soğuma doğrudan kuralın kendi hedefinde olur
                    self.cool_from[i] = self.advice[i] if self.advice[i] is not None else -np.inf
                    st["alarm_off_k"].append(int(k))
                    self.need[i] = False
                    force[i] = True
            else:  # COOL
                st["cool_steps"] += 1
                if alarm[i]:
                    self._enter(i, k, now, "reentry")
                    force[i] = True
                elif (k - self.cool_start[i]) * dt_min >= hs.t_cool_min:
                    self.state[i] = OFF
                    self.advice[i] = None
                    force[i] = True
                elif (k - self.last_cool_dec[i]) * dt_min >= hs.cool_step_min:
                    force[i] = True
        return force

    def _enter(self, i, k, now, reason):
        st = self.st[i]
        self.state[i] = ACTIVE
        self.ep_start[i] = k
        self.seen[i] = set(now)
        st["signals_seen"] |= now
        self.clean_since[i] = None
        self.need[i], self.reason[i] = True, reason
        self.ep_calls[i] = 0
        st["n_alarm_events"] += 1
        st["alarm_on_k"].append(int(k))

    # --- kararlar -----------------------------------------------------------------------------
    def _cool_target(self, i, obs):
        mins = (self.k - self.cool_start[i]) * self.Ts * 60.0
        return max(self.rule.default_target(obs), self.cool_from[i] - self.hs.cool_rate_C_per_min * mins)

    def _wants_call(self, i) -> tuple[bool, str]:
        if self.state[i] != ACTIVE:
            return False, ""
        periodic = self.k % self.period_n == 0
        if self.need[i]:
            if self.ep_calls[i] >= self.hs.max_calls_per_episode and self.reason[i] == "new_signal" and not periodic:
                self.st[i]["n_cap_skips"] += 1
                self.need[i] = False
                return False, ""
            return True, self.reason[i]
        return (True, "periodic") if periodic else (False, "")

    def _det_info(self, i, obs, reason) -> dict:
        return dict(signals=sorted(self.active_now[i]), seen_signals=sorted(self.seen[i]),
                    alarm_minutes=round((self.k - self.ep_start[i]) * self.Ts * 60.0, 1),
                    previous_advice_C=None if self.advice[i] is None else round(self.advice[i], 3),
                    rule_default_C=round(self.rule.default_target(obs), 3), allowed_C=[self.lo, self.hi],
                    max_step_C=self.hs.advice_max_step_C, call_reason=reason)

    def _apply_advice(self, i, adv) -> dict:
        st, info = self.st[i], {}
        st["n_advice_calls"] += 1
        if not adv["ok"]:
            st["n_advice_errors"] += 1
            return info
        if adv["action"] == "hold":          # önceki öneri (girişte: kuralın kendi hedefi) korunur
            st["n_advice_hold"] += 1
            return info
        c = float(np.clip(adv["margin_C"], self.lo, self.hi))
        if c != adv["margin_C"]:
            st["n_advice_clipped"] += 1
            info["clipped_from"] = adv["margin_C"]
        if self.advice[i] is not None and abs(c - self.advice[i]) > self.hs.advice_max_step_C:
            c = self.advice[i] + math.copysign(self.hs.advice_max_step_C, c - self.advice[i])
            st["n_advice_step_limited"] += 1
            info["step_limited"] = True
        self.advice[i] = c
        return info

    def decide_batch(self, obs_list: list[Observation], idx: list[int] | None = None) -> list[Decision | None]:
        if idx is None:
            raise ValueError("HybridSupervisor parti içi konumlara (idx) ihtiyaç duyar")
        calls = [(j, i, r) for j, i in enumerate(idx) for w, r in [self._wants_call(i)] if w]
        advice = {}
        if calls:
            infos = [self._det_info(i, obs_list[j], r) for j, i, r in calls]
            args = [(obs_list[j], d) for (j, _, _), d in zip(calls, infos)]
            conc = max(1, int(getattr(self.advisor, "concurrency", 1)))
            if conc <= 1 or len(args) <= 1:
                res = [self.advisor.advise(o, d) for o, d in args]
            else:
                with ThreadPoolExecutor(max_workers=min(conc, len(args))) as ex:
                    res = list(ex.map(lambda a: self.advisor.advise(*a), args))
            for (j, i, r), d, a in zip(calls, infos, res):
                self.need[i] = False
                self.ep_calls[i] += 1
                extra = self._apply_advice(i, a)
                advice[i] = (r, a, extra)
        out = []
        for j, i in enumerate(idx):
            obs = obs_list[j]
            stt = self.state[i]
            if stt == ACTIVE:
                target = self.advice[i] if self.advice[i] is not None else self.rule.default_target(obs)
            elif stt == COOL:
                target = self._cool_target(i, obs)
                self.last_cool_dec[i] = self.k
            else:
                target = self.rule.default_target(obs)
            meta = {"hybrid": dict(state=STATE_NAME[stt], target_C=round(float(target), 4),
                                   signals=sorted(self.active_now[i]))}
            rationale = None
            if i in advice:
                r, a, extra = advice[i]
                meta["hybrid"].update(call_reason=r, advice_action=a["action"], advice_raw_C=a["margin_C"], **extra)
                rationale = a["rationale"]
                if a["llm"] is not None:
                    meta["llm"] = a["llm"]
            d = self.rule.decide_target(obs, target)
            if d is None:
                out.append(Decision(F_V=obs.F_V_target, T_sp=obs.T_sp_target, hold=True, meta=meta,
                                    rationale=rationale or f"kural bant içinde ({STATE_NAME[stt]})"))
            else:
                d.meta = {**d.meta, **meta}
                if rationale:
                    d.rationale = f"{rationale} | {d.rationale}"
                out.append(d)
        return out

    def decide(self, obs: Observation):  # pragma: no cover - runner her zaman decide_batch(idx=...) kullanır
        raise NotImplementedError("HybridSupervisor yalnız runner üzerinden (decide_batch, idx) kullanılır")

    # --- koşu sonu ----------------------------------------------------------------------------
    def run_extras(self, i: int) -> dict:
        st = self.st[i]
        dt_min = self.Ts * 60.0
        return dict(n_alarm_events=st["n_alarm_events"], active_min=st["active_steps"] * dt_min,
                    cool_min=st["cool_steps"] * dt_min, n_advice_calls=st["n_advice_calls"],
                    n_advice_errors=st["n_advice_errors"], n_advice_hold=st["n_advice_hold"],
                    n_advice_clipped=st["n_advice_clipped"], n_advice_step_limited=st["n_advice_step_limited"],
                    n_cap_skips=st["n_cap_skips"], alarm_on_k=list(st["alarm_on_k"]),
                    alarm_off_k=list(st["alarm_off_k"]), signals_seen=sorted(st["signals_seen"]))


def build_hybrid(cfg, predictor, op0, rule: RuleSupervisor, advisor: str = "llm", root=".", backend=None,
                 cache_mode: str | None = None, max_calls: int | None = None) -> HybridSupervisor:
    """advisor: "llm" (hibrit) | "fixed" (Kontrol-B, Δc = control_b_delta_C)."""
    from pathlib import Path

    from .llm_agent import make_backend
    from .logging import ResponseCache
    hs, s = cfg.hybrid, cfg.llm
    if advisor == "fixed":
        return HybridSupervisor(rule, FixedAdvisor(cfg.safety_layer.margin_guard_C + hs.control_b_delta_C), cfg)
    mem = None
    if hs.use_memory:
        mp = Path(root) / hs.memory_path
        if not mp.exists():
            raise FileNotFoundError(f"{mp} yok")
        mem = mp.read_text(encoding="utf-8")
    mode = s.cache_mode if cache_mode is None else cache_mode
    cache = None if mode == "off" else ResponseCache(Path(root) / hs.cache_path, mode)
    adv = LLMAdvisor(backend or make_backend(s), build_hybrid_system_prompt(cfg, predictor, op0, mem),
                     concurrency=s.concurrency, max_retries=s.max_retries, retry_wait_s=s.retry_wait_s,
                     max_consecutive_errors=s.max_consecutive_errors, cache=cache,
                     memory_hash=None if mem is None else stable_hash(mem), max_calls=max_calls)
    return HybridSupervisor(rule, adv, cfg)
