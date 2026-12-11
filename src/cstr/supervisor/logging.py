"""Kayıt sistemi: koşu başına JSONL (başlık + karar olayları) ve yanıt önbelleği (tekrar oynatma).

JSONL biçimi:
  1. satır: {"type": "header", ...}  -> tohum, sınıf, denetleyici, config hash'i, PID parametreleri, hafıza hash'i
  sonraki : {"type": "decision", ...} -> k, t_min, tetikleyiciler, gözlem, ham öneri, gerekçe, güvenlik sonucu,
                                         uygulanan hedef, (LLM) kullanım/gecikme/model
  son     : {"type": "summary", ...}   -> koşu sayaçları
ResponseCache: istek hash'i -> yanıt; LLM koşularını API'siz yeniden oynatmak için (3b).
Dosya adı .gz ile bitiyorsa gzip ile sıkıştırılarak yazılır/okunur (LLM logları böyle saklanır: yeniden
üretilemezler, asla .gitignore'a alınmazlar).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import threading
from pathlib import Path

import numpy as np


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=_default, ensure_ascii=False)
                          .encode()).hexdigest()[:16]


def _open(path, mode):
    path = Path(path)
    return gzip.open(path, mode + "t", encoding="utf-8") if path.suffix == ".gz" else open(path, mode,
                                                                                         encoding="utf-8")


def config_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class RunLogger:
    def __init__(self, header: dict):
        self.header = {"type": "header", **header}
        self.events: list[dict] = []

    def log_decision(self, **ev):
        self.events.append({"type": "decision", **ev})

    def write(self, path, summary: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _open(path, "w") as f:
            for rec in [self.header, *self.events] + ([{"type": "summary", **summary}] if summary else []):
                f.write(json.dumps(rec, default=_default, ensure_ascii=False) + "\n")


def read_log(path) -> dict:
    with _open(path, "r") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return dict(header=recs[0], decisions=[r for r in recs if r["type"] == "decision"],
                summary=next((r for r in recs if r["type"] == "summary"), None))


class ResponseCache:
    """İstek hash'i -> yanıt (JSONL, yalnız ekleme). mode: 'record' | 'replay' | 'off'.

    Dosya adı .gz ile bitiyorsa gzip ile yazılır (ekleme kipinde çok üyeli gzip; okurken tek akış gibi okunur).
    put() iş parçacığı güvenlidir (paralel LLM çağrıları)."""

    def __init__(self, path, mode: str = "record"):
        if mode not in ("record", "replay", "off"):
            raise ValueError(mode)
        self.path, self.mode = Path(path), mode
        self.data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists() and mode != "off":
            with _open(self.path, "r") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.data[rec["key"]] = rec["response"]

    @staticmethod
    def key(request: dict) -> str:
        return stable_hash(request)

    def get(self, request: dict):
        return self.data.get(self.key(request)) if self.mode in ("record", "replay") else None

    def put(self, request: dict, response: dict):
        if self.mode != "record":
            return
        k = self.key(request)
        line = json.dumps({"key": k, "response": response}, default=_default, ensure_ascii=False) + "\n"
        with self._lock:
            self.data[k] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _open(self.path, "a") as f:
                f.write(line)


def llm_log_stats(log_path) -> dict:
    """LLM koşusunun çağrı/hata/gecikme/token özetleri (karar loglarından)."""
    L = [d["meta"]["llm"] for d in read_log(log_path)["decisions"] if d.get("meta") and "llm" in d["meta"]]
    lat = np.array([m["latency_s"] for m in L if not m["from_cache"] and m["latency_s"] is not None], float)
    u = lambda k: sum(int((m.get("usage") or {}).get(k) or 0) for m in L if not m["from_cache"])  # noqa: E731
    return dict(llm_calls=sum(not m["from_cache"] for m in L), llm_cache_hits=sum(m["from_cache"] for m in L),
                llm_errors=sum(m["error"] is not None for m in L),
                llm_hold=sum(m.get("action") == "hold" for m in L), llm_set=sum(m.get("action") == "set" for m in L),
                llm_latency_mean_s=float(lat.mean()) if len(lat) else np.nan,
                llm_latency_p95_s=float(np.percentile(lat, 95)) if len(lat) else np.nan,
                llm_cost_usd=float(sum(m.get("cost_usd") or 0.0 for m in L if not m["from_cache"])),
                llm_in_tokens=u("input_tokens"), llm_cache_read_tokens=u("cache_read_input_tokens"),
                llm_out_tokens=u("output_tokens"))
