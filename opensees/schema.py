"""Lightweight schema helpers (no external deps)."""

def normalize_params(params):
    p = dict(params or {})
    p.setdefault("units", {"length": "mm", "force": "N", "stress": "MPa"})
    p.setdefault("analysis", {})
    p.setdefault("beam", {})
    p.setdefault("materials", {})
    p.setdefault("rebar", {"hogging": {}, "sagging": {}})
    p.setdefault("plate", {})
    return p
