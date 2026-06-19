"""
Оркестрація експериментів: навчання агентів, прогін по застосунках,
порівняльна таблиця та ablation-дослідження (як у Розділі 3 статті).
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .environment import WebAppEnv
from .agents import (PPOBaseline, DQNBaseline, InvariantRL, CTDRL)
from .metrics import evaluate_agent, aggregate


def train_agent(agent, n_episodes: int = 150) -> List[float]:
    """Навчання одного агента; повертає криву сумарної винагороди."""
    curve = []
    for ep in range(1, n_episodes + 1):
        _, total = agent.run_episode(train=True)
        agent.maybe_update_model(ep)
        curve.append(total)
    return curve


def make_agent(kind: str, env: WebAppEnv, seed: int):
    if kind == "PPO-Baseline":
        return PPOBaseline(env, seed=seed)
    if kind == "DQN-Baseline":
        return DQNBaseline(env, seed=seed)
    if kind == "Invariant-RL":
        return InvariantRL(env, seed=seed)
    if kind == "CTD-RL":
        return CTDRL(env, seed=seed)
    if kind == "CTD-RL NoCausal":
        return CTDRL(env, seed=seed, use_causal=False, use_sparse=True)
    if kind == "CTD-RL NoSparse":
        return CTDRL(env, seed=seed, use_causal=True, use_sparse=False)
    raise ValueError(kind)


def run_benchmark(
    methods: List[str],
    n_apps: int = 6,
    n_runs: int = 3,
    n_episodes: int = 150,
    n_eval: int = 30,
    base_seed: int = 100,
    env_kwargs: dict = None,
    verbose: bool = True,
) -> Dict[str, List[Dict]]:
    """
    Прогін бенчмарку: для кожного методу — n_apps застосунків × n_runs запусків.
    Повертає словник method -> список рядків метрик.
    """
    env_kwargs = env_kwargs or {}
    results: Dict[str, List[Dict]] = {m: [] for m in methods}
    for app in range(n_apps):
        env_seed = base_seed + app * 17
        for run in range(n_runs):
            for m in methods:
                env = WebAppEnv(seed=env_seed, **env_kwargs)
                agent = make_agent(m, env, seed=1000 + run * 31 + app)
                train_agent(agent, n_episodes=n_episodes)
                res = evaluate_agent(agent, env, n_eval=n_eval)
                res.update(method=m, app=app, run=run)
                results[m].append(res)
        if verbose:
            print(f"  застосунок {app + 1}/{n_apps} завершено")
    return results


def summary_table(results: Dict[str, List[Dict]]) -> List[Tuple[str, str, str]]:
    """Формує рядки (method, 'TVDR mean±std', 'SCR mean±std')."""
    rows = []
    for m, data in results.items():
        agg = aggregate(data)
        rows.append((m,
                     f"{agg['TVDR'][0]:.1f} ± {agg['TVDR'][1]:.1f}",
                     f"{agg['SCR'][0]:.1f} ± {agg['SCR'][1]:.1f}"))
    return rows
