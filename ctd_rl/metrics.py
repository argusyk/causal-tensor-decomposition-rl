"""
Метрики оцінювання зі статті:

  * TVDR (True Vulnerability Discovery Rate) — частка унікальних СПРАВЖНІХ
    причинних вразливостей, які агент послідовно експлуатує.
  * SCR (Spurious Correlation Rate) — частка позначених проблем, що НЕ
    відповідають справжнім причинним вразливостям (тобто декої).

Оцінювання базується на ВПОДОБАННЯХ навченої політики: вразливість/декой
вважається «позначеним» (flagged), якщо політика віддає дії-тригеру в
відповідному стані ймовірність помітно вищу за рівномірну. Такий критерій
прямо вимірює, чи концентрується агент на причинних тригерах, а не на
спурйозних кореляціях. Метод відтворюваний.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


def _flagged(agent, state: int, action: int, factor: float) -> bool:
    pref = agent.action_pref(state)
    thresh = factor / len(pref)
    return pref[action] >= thresh


def evaluate_agent(agent, env, factor: float = 1.6, n_eval: int = 30) -> Dict[str, float]:
    true_keys = env.scm.true_vuln_keys()
    decoy_keys = env.scm.decoy_keys()
    discovered = [k for k in true_keys if _flagged(agent, k[0], k[1], factor)]
    spurious = [k for k in decoy_keys if _flagged(agent, k[0], k[1], factor)]
    n_true = max(len(true_keys), 1)
    tvdr = len(discovered) / n_true
    total_flags = len(discovered) + len(spurious)
    scr = (len(spurious) / total_flags) if total_flags > 0 else 0.0
    return {"TVDR": tvdr, "SCR": scr,
            "n_discovered": len(discovered), "n_true": n_true,
            "flags_true": len(discovered), "flags_spurious": len(spurious)}


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, Tuple[float, float]]:
    out = {}
    for k in ("TVDR", "SCR"):
        vals = np.array([r[k] for r in rows]) * 100.0
        out[k] = (float(vals.mean()), float(vals.std()))
    return out
