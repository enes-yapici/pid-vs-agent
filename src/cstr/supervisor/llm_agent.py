"""LLM denetleyici (Aşama 3b): Observation -> LLM -> Decision. Kural denetleyiciyle aynı arayüz.

Arka uçlar (`complete(system, user, schema) -> dict`):
  ClaudeCLIBackend : Claude Code'un `claude -p` komutu (kullanıcının Claude planı; API anahtarı yok).
                     Yalıtım: boş geçici çalışma dizini, araçsız (--tools ""), --safe-mode (CLAUDE.md, hafıza,
                     eklenti, kanca yok), --strict-mcp-config, oturum kaydı yok; üst Claude Code oturumunun
                     ortam değişkenleri temizlenir. Ajan proje dosyalarını ve tohum/arıza bilgisini göremez.
  CallableBackend  : testler için sahte istemci (fonksiyon sarmalayıcı; API çağrısı yok).
  (Ollama arka ucu daha sonra aynı arayüzle eklenecek.)

Yanıt sözlüğü (önbelleğe ve kayda giren biçim):
  {ok, data: {action, F_V, T_sp, rationale} | None, text, error, latency_s, usage, cost_usd, model}
Hata (zaman aşımı, sıfır olmayan çıkış, geçersiz JSON/şema) -> mevcut hedef korunur (Decision.hold) ve
meta.llm.error kayda geçer. Art arda `max_consecutive_errors` hatada LLMUnavailable fırlatılır: koşu,
LLM'siz sessizce "hold" ile sürmez.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .base import Decision, Observation, Supervisor
from .llm_prompt import PROMPT_VERSION, RESPONSE_SCHEMA, user_message
from .logging import ResponseCache, stable_hash


class LLMUnavailable(RuntimeError):
    """Arka uç art arda başarısız oldu (ör. plan kullanım sınırı, ağ yok)."""


# ---------------------------------------------------------------------------------------------
# yanıt ayrıştırma
# ---------------------------------------------------------------------------------------------
def extract_json(text: str) -> dict | None:
    """Metindeki ilk geçerli JSON nesnesi (``` blokları dahil)."""
    if not text:
        return None
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    cands = [m.group(1)] if m else []
    cands.append(text)
    for c in cands:
        try:
            o = json.loads(c)
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                o, _ = dec.raw_decode(text[i:])
                if isinstance(o, dict):
                    return o
            except json.JSONDecodeError:
                continue
    return None


def validate_action(data) -> tuple[dict | None, str | None]:
    """Şema denetimi (arka uç şemayı zorlasa da yeniden denetlenir)."""
    if not isinstance(data, dict):
        return None, "yanıt JSON nesnesi değil"
    act = data.get("action")
    if act not in ("hold", "set"):
        return None, f"geçersiz action: {act!r}"
    out = {"action": act, "rationale": str(data.get("rationale", ""))[:600]}
    for k in ("F_V", "T_sp"):
        v = data.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            if act == "hold":
                out[k] = None
                continue
            return None, f"geçersiz {k}: {v!r}"
        out[k] = float(v)
    return out, None


# ---------------------------------------------------------------------------------------------
# arka uçlar
# ---------------------------------------------------------------------------------------------
_ENV_DROP_PREFIXES = ("CLAUDE_CODE_", "CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT")
_ENV_KEEP = ("CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")


def _clean_env() -> dict:
    """Üst Claude Code oturumuna bağlanmayı önlemek için oturum değişkenlerini at (kimlik bilgileri kalır)."""
    return {k: v for k, v in os.environ.items()
            if k in _ENV_KEEP or not k.startswith(_ENV_DROP_PREFIXES)}


class ClaudeCLIBackend:
    name = "claude_cli"

    def __init__(self, model: str, effort: str = "low", timeout_s: float = 240.0, claude_bin: str = "claude",
                 workdir: str | None = None):
        self.model, self.effort, self.timeout_s, self.claude_bin = model, effort, timeout_s, claude_bin
        self.workdir = workdir or tempfile.mkdtemp(prefix="cstr_llm_")   # boş, proje dışı

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "effort": self.effort}

    def command(self, system: str, schema: dict) -> list[str]:
        return [self.claude_bin, "-p", "--output-format", "json", "--model", self.model, "--effort", self.effort,
                "--system-prompt", system, "--json-schema", json.dumps(schema, separators=(",", ":")),
                "--tools", "", "--safe-mode", "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence"]

    @staticmethod
    def parse_output(stdout: str, validate=validate_action) -> dict:
        """`claude -p --output-format json` çıktısı -> yanıt sözlüğü (latency hariç)."""
        try:
            obj = json.loads(stdout)
        except json.JSONDecodeError:
            obj = extract_json(stdout)
        if isinstance(obj, list):                       # bazı sürümler olay dizisi döndürür
            obj = next((o for o in reversed(obj) if isinstance(o, dict) and o.get("type") == "result"), None)
        if not isinstance(obj, dict):
            return dict(ok=False, data=None, text=stdout[-2000:], error="CLI çıktısı JSON değil", usage={},
                        cost_usd=None, model=None)
        text = obj.get("result") or ""
        mu = obj.get("modelUsage") or {}
        model = next(iter(mu), None) if isinstance(mu, dict) else None
        base = dict(text=text, usage=obj.get("usage") or {}, cost_usd=obj.get("total_cost_usd"), model=model,
                    duration_api_ms=obj.get("duration_api_ms"), num_turns=obj.get("num_turns"))
        if obj.get("is_error") or obj.get("subtype") not in (None, "success"):
            return dict(base, ok=False, data=None, error=f"CLI hatası: {obj.get('subtype')}: {text[:300]}")
        data = obj.get("structured_output")
        if data is None:
            data = extract_json(text)
        data, err = validate(data)
        return dict(base, ok=err is None, data=data, error=err)

    def complete(self, system: str, user: str, schema: dict, validate=validate_action) -> dict:
        t0 = time.monotonic()
        try:
            cp = subprocess.run(self.command(system, schema), input=user, capture_output=True, text=True,
                                timeout=self.timeout_s, cwd=self.workdir, env=_clean_env())
        except subprocess.TimeoutExpired:
            return dict(ok=False, data=None, text="", error=f"zaman aşımı ({self.timeout_s:g} s)",
                        latency_s=time.monotonic() - t0, usage={}, cost_usd=None, model=None)
        except OSError as e:
            return dict(ok=False, data=None, text="", error=f"CLI çalıştırılamadı: {e}",
                        latency_s=time.monotonic() - t0, usage={}, cost_usd=None, model=None)
        r = self.parse_output(cp.stdout, validate)
        if cp.returncode != 0 and r["ok"]:
            r.update(ok=False, error=f"çıkış kodu {cp.returncode}")
        if not r["ok"] and cp.stderr:
            r["stderr"] = cp.stderr[-1000:]
        r["latency_s"] = time.monotonic() - t0
        return r


class CallableBackend:
    """Sahte istemci: fn(system, user, schema) -> {action, F_V, T_sp, rationale} sözlüğü ya da istisna."""
    name = "fake"

    def __init__(self, fn, model: str = "fake"):
        self.fn, self.model, self.calls = fn, model, 0
        self._lock = threading.Lock()

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model}

    def complete(self, system: str, user: str, schema: dict, validate=validate_action) -> dict:
        with self._lock:
            self.calls += 1
        t0 = time.monotonic()
        try:
            raw = self.fn(system, user, schema)
        except Exception as e:  # noqa: BLE001 - sahte arka uç hataları
            return dict(ok=False, data=None, text="", error=f"{type(e).__name__}: {e}",
                        latency_s=time.monotonic() - t0, usage={}, cost_usd=None, model=self.model)
        data, err = validate(raw)
        return dict(ok=err is None, data=data, text=json.dumps(raw, default=str), error=err,
                    latency_s=time.monotonic() - t0, usage={}, cost_usd=0.0, model=self.model)


def make_backend(llm_settings):
    s = llm_settings
    if s.backend == "claude_cli":
        return ClaudeCLIBackend(s.model, s.effort, s.timeout_s, s.claude_bin)
    raise ValueError(f"bilinmeyen LLM arka ucu: {s.backend}")


# ---------------------------------------------------------------------------------------------
# denetleyici
# ---------------------------------------------------------------------------------------------
class LLMSupervisor(Supervisor):
    name = "llm"

    def __init__(self, backend, system_prompt: str, concurrency: int = 3, max_retries: int = 1,
                 retry_wait_s: float = 15.0, max_consecutive_errors: int = 5, cache: ResponseCache | None = None,
                 memory_hash: str | None = None, max_calls: int | None = None, schema: dict | None = None,
                 validate=None, prompt_version: str | None = None):
        self.backend, self.system = backend, system_prompt
        self.concurrency, self.max_retries, self.retry_wait_s = concurrency, max_retries, retry_wait_s
        self.max_consecutive_errors, self.cache, self.memory_hash = max_consecutive_errors, cache, memory_hash
        self._lock = threading.Lock()
        self._consec = 0
        self.max_calls, self._backend_calls = max_calls, 0     # max_calls: arka uç çağrı tavanı (deneme dahil)
        # 3b varsayılanları; alt sınıflar (ör. hibrit danışmanı) kendi şema/doğrulayıcı/prompt sürümünü verir.
        # Varsayılanlar değişmediği sürece 3b önbellek anahtarları da değişmez (testle denetlenir).
        self.schema = RESPONSE_SCHEMA if schema is None else schema
        self.validate = validate_action if validate is None else validate
        self.prompt_version = PROMPT_VERSION if prompt_version is None else prompt_version
        self.stats = dict(calls=0, cache_hits=0, errors=0, retries=0)

    def config(self) -> dict:
        return {"name": self.name, **self.backend.describe(), "prompt_version": self.prompt_version,
                "system_prompt_hash": stable_hash(self.system), "schema_hash": stable_hash(self.schema),
                "memory_hash": self.memory_hash}

    def _request(self, user: str) -> dict:
        return {**self.backend.describe(), "prompt_version": self.prompt_version, "system": stable_hash(self.system),
                "schema": stable_hash(self.schema), "user": user}

    def _call(self, user: str) -> tuple[dict, bool, int]:
        req = self._request(user)
        if self.cache is not None:
            hit = self.cache.get(req)
            if hit is not None:
                return hit, True, 0
            if self.cache.mode == "replay":
                return dict(ok=False, data=None, text="", error="replay: önbellekte yok", latency_s=0.0, usage={},
                            cost_usd=None, model=None), False, 0
        attempts, r = 0, None
        for attempts in range(1, self.max_retries + 2):
            with self._lock:
                if self.max_calls is not None and self._backend_calls >= self.max_calls:
                    raise LLMUnavailable(f"çağrı tavanı ({self.max_calls}) doldu; koşu durduruldu")
                self._backend_calls += 1
            r = self.backend.complete(self.system, user, self.schema, self.validate)
            if r["ok"]:
                break
            if attempts <= self.max_retries:
                with self._lock:
                    self.stats["retries"] += 1
                time.sleep(self.retry_wait_s)
        if r["ok"] and self.cache is not None:
            self.cache.put(req, r)
        return r, False, attempts

    def call_accounted(self, user: str) -> tuple[dict, dict]:
        """Önbellek + yeniden deneme + istatistik + art arda hata koruması; (yanıt, meta.llm) döndürür."""
        r, from_cache, attempts = self._call(user)
        with self._lock:
            self.stats["calls"] += int(not from_cache)
            self.stats["cache_hits"] += int(from_cache)
            if r["ok"]:
                self._consec = 0
            else:
                self.stats["errors"] += 1
                self._consec += 1
                if self._consec >= self.max_consecutive_errors:
                    raise LLMUnavailable(f"art arda {self._consec} LLM hatası; son hata: {r.get('error')}")
        m = dict(model=r.get("model"), latency_s=r.get("latency_s"), usage=r.get("usage"), cost_usd=r.get("cost_usd"),
                 from_cache=from_cache, attempts=attempts, error=r.get("error"),
                 action=(r.get("data") or {}).get("action"))
        if not r["ok"] and r.get("text"):
            m["text"] = r["text"][:500]
        return r, m

    def decide(self, obs: Observation) -> Decision:
        r, m = self.call_accounted(user_message(obs))
        meta = {"llm": m}
        if not r["ok"]:
            return Decision(F_V=obs.F_V_target, T_sp=obs.T_sp_target, rationale="LLM hatası: mevcut hedef korundu",
                            meta=meta, hold=True)
        d = r["data"]
        if d["action"] == "hold":
            return Decision(F_V=obs.F_V_target, T_sp=obs.T_sp_target, rationale=d["rationale"], meta=meta, hold=True)
        return Decision(F_V=d["F_V"], T_sp=d["T_sp"], rationale=d["rationale"], meta=meta)

    def decide_batch(self, obs_list: list[Observation]) -> list[Decision]:
        if self.concurrency <= 1 or len(obs_list) <= 1:
            return [self.decide(o) for o in obs_list]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(obs_list))) as ex:
            return list(ex.map(self.decide, obs_list))
