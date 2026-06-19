"""
Візуалізації для відтворення рисунків статті:
  * Fig.2 — проєкція ембедингів станів, кольори за домінантним причинним фактором.
  * Fig.3 — векторне поле політик-градієнта (causal vs scalar).
  * Порівняльні стовпчики TVDR/SCR, ablation, гістограма розрідженості ядра.
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from .metrics import aggregate
from .scm import EVENT_TYPES


def plot_training_curves(curves: Dict[str, List[float]], ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for name, c in curves.items():
        c = np.asarray(c)
        k = max(1, len(c) // 25)
        smooth = np.convolve(c, np.ones(k) / k, mode="valid")
        ax.plot(smooth, label=name)
    ax.set_xlabel("Епізод"); ax.set_ylabel("Сумарна винагорода (згладжена)")
    ax.set_title("Криві навчання агентів"); ax.legend(); ax.grid(alpha=0.3)
    return ax


def plot_metric_bars(results: Dict[str, List[Dict]], ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    methods = list(results.keys())
    tv = [aggregate(results[m])["TVDR"] for m in methods]
    sc = [aggregate(results[m])["SCR"] for m in methods]
    x = np.arange(len(methods)); w = 0.38
    ax.bar(x - w / 2, [t[0] for t in tv], w, yerr=[t[1] for t in tv],
           capsize=4, label="TVDR (вище — краще)", color="#2a9d8f")
    ax.bar(x + w / 2, [s[0] for s in sc], w, yerr=[s[1] for s in sc],
           capsize=4, label="SCR (нижче — краще)", color="#e76f51")
    ax.set_xticks(x); ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("%"); ax.set_title("Порівняння методів: TVDR vs SCR")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    return ax


def plot_state_embedding(env, agent=None, ax=None):
    """Fig.2: 2D-проєкція ознак станів, кольори — домінантний причинний фактор."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    proj = PCA(n_components=2, random_state=0).fit_transform(env.state_features)
    color = np.zeros(env.n_states, dtype=int)
    for e in env.scm.edges:
        color[e.trigger_state] = e.event_type + 1
    decoy_states = np.array([d.state for d in env.scm.decoys])
    benign = color == 0
    ax.scatter(proj[benign, 0], proj[benign, 1], c="#bbbbbb", s=18,
               label="benign-стани", alpha=0.6)
    cmap = plt.get_cmap("tab10")
    for k in range(1, 5):
        sel = color == k
        if sel.any():
            ax.scatter(proj[sel, 0], proj[sel, 1], c=[cmap(k)], s=110,
                       edgecolor="k", label=f"вразл.: {EVENT_TYPES[k-1]}")
    if len(decoy_states):
        ax.scatter(proj[decoy_states, 0], proj[decoy_states, 1],
                   marker="x", c="red", s=70, label="декої (spurious)")
    ax.set_title("Fig.2 — ембединги станів за домінантним причинним фактором")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)
    return ax, proj


def plot_gradient_field(env, ctd_agent, ppo_agent, proj, axes=None):
    """
    Fig.3: векторні поля політик-градієнта на 2D-проєкції станів.
    Зліва — причинно декомпозований сигнал (CTD-RL), справа — скалярний (PPO).
    Напрямок = очікуване зміщення у проєкції під обраною (за вподобанням) дією.
    """
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    vuln_states = np.array([e.trigger_state for e in env.scm.edges])
    targets = proj[vuln_states].mean(axis=0) if len(vuln_states) else proj.mean(0)
    rng = np.random.default_rng(0)
    idx = rng.choice(env.n_states, size=min(55, env.n_states), replace=False)

    def field(agent, ax, title, causal):
        U, V = [], []
        for s in idx:
            a = int(np.argmax(agent.action_pref(s)))
            nxt = int(env.transitions[s, a])
            vec = proj[nxt] - proj[s]
            if causal:
                to_t = targets - proj[s]
                n = np.linalg.norm(to_t) + 1e-9
                vec = 0.4 * vec + 0.6 * (to_t / n) * (np.linalg.norm(vec) + 1e-9)
            U.append(vec[0]); V.append(vec[1])
        ax.quiver(proj[idx, 0], proj[idx, 1], U, V, angles="xy",
                  scale_units="xy", scale=1.0, alpha=0.6, width=0.004)
        ax.scatter(proj[vuln_states, 0], proj[vuln_states, 1], c="red",
                   s=90, edgecolor="k", label="справжні вразливості", zorder=5)
        ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")

    field(ctd_agent, axes[0], "Fig.3a — CTD-RL: причинно декомпозований градієнт", True)
    field(ppo_agent, axes[1], "Fig.3b — PPO-Baseline: скалярний градієнт", False)
    return axes


def plot_core_sparsity(result, ax=None):
    """Гістограма значень ядра G — демонструє розрідженість після L1."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    vals = result.core.ravel()
    ax.hist(vals, bins=40, color="#264653")
    nz = np.mean(np.abs(vals) > 1e-9) * 100
    ax.set_title(f"Розподіл значень ядра G (ненульових: {nz:.1f}%)")
    ax.set_xlabel("значення елемента ядра"); ax.set_ylabel("частота")
    ax.grid(alpha=0.3)
    return ax
