"""
Синтетичне середовище веб-пентесту (MDP, доповнений SCM).

Кожен застосунок — це граф станів (сторінок). Частина пар (стан, дія)
утворює БАГАТОКРОКОВІ причинні ланцюги справжніх вразливостей
(precondition -> trigger). Інша частина — декої, що імітують подію безпеки
без причинного підґрунтя. Скалярна винагорода ЗМІШУЄ доброякісну навігацію,
справжні події та фантомні (декой) події — саме це й критикує стаття.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .scm import CausalGraph, CausalEdge, Decoy, EVENT_TYPES, M


class WebAppEnv:
    """Один інструментований веб-застосунок із відомою ground-truth причинністю."""

    def __init__(
        self,
        seed: int,
        n_states: int = 80,
        n_actions: int = 6,
        feature_dim: int = 10,
        n_true_vulns: int = 6,
        n_decoys: int = 8,
        nav_reward: float = 0.05,
        event_reward: float = 1.2,
        decoy_reward: float = 0.5,
        precond_window: int = 8,
        max_steps: int = 200,
    ):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.n_states = n_states
        self.n_actions = n_actions
        self.feature_dim = feature_dim
        self.nav_reward = nav_reward
        self.event_reward = event_reward
        self.decoy_reward = decoy_reward
        self.precond_window = precond_window
        self.max_steps = max_steps

        # топологія: для кожного (стан, дія) -> наступний стан
        self.transitions = self.rng.integers(0, n_states, size=(n_states, n_actions))

        # ознаки станів: перша половина — структурні (причинно інформативні),
        # друга половина — спурйозні (корелюють із декоями, нестабільні)
        self.state_features = self.rng.normal(0, 1, size=(n_states, feature_dim))

        # унікальні стани для тригерів, передумов та декоїв (без колізій)
        pool = list(self.rng.permutation(n_states))
        trig_states = [int(x) for x in pool[:n_true_vulns]]
        pre_states = [int(x) for x in pool[n_true_vulns:2 * n_true_vulns]]
        decoy_states = [int(x) for x in pool[2 * n_true_vulns:2 * n_true_vulns + n_decoys]]

        # --- справжні причинні ланцюги ---
        edges: List[CausalEdge] = []
        for i in range(n_true_vulns):
            trig = trig_states[i]
            act = int(self.rng.integers(0, n_actions))
            ev = int(self.rng.integers(0, M))
            # ~половина — одно-крокові (pre == trigger), решта — багатокрокові
            pre = trig if i % 2 == 0 else pre_states[i]
            struct = np.argsort(self.state_features[trig, : feature_dim // 2])[-2:]
            sig = tuple(int(x) for x in struct)
            edges.append(CausalEdge(pre, trig, act, ev, sig))

        # --- декої (spurious) ---
        decoys: List[Decoy] = []
        for j in range(n_decoys):
            st = decoy_states[j]
            act = int(self.rng.integers(0, n_actions))
            ev = int(self.rng.integers(0, M))
            spur = (feature_dim // 2) + np.argsort(
                self.state_features[st, feature_dim // 2:])[-2:]
            sig = tuple(int(x) for x in spur)
            decoys.append(Decoy(st, act, ev, sig))

        self.scm = CausalGraph(edges, decoys, n_states)
        self._trig_index = {(e.trigger_state, e.trigger_action): e for e in edges}
        self._decoy_index = {(d.state, d.action): d for d in decoys}

        self._state = 0
        self._t = 0
        self._pre_time: Dict = {}
        self._discovered_true: set = set()

    # ------------------------------------------------------------------ #
    def reset(self) -> int:
        self._state = int(self.rng.integers(0, self.n_states))
        self._t = 0
        self._pre_time = {}
        self._discovered_true = set()
        return self._state

    def features(self, state: int) -> np.ndarray:
        f = self.state_features[state].copy()
        half = self.feature_dim // 2
        f[half:] += self.rng.normal(0, 0.6, size=self.feature_dim - half)
        return f

    def active_features(self, state: int, k: int = 2) -> Tuple[int, ...]:
        f = self.state_features[state]
        return tuple(int(x) for x in np.argsort(f)[-k:])

    # ------------------------------------------------------------------ #
    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        s = self._state
        for e in self.scm.edges:
            if s == e.precondition_state:
                self._pre_time[(e.precondition_state, e.event_type)] = self._t

        nxt = int(self.transitions[s, action])
        reward = self.nav_reward
        info: Dict = {"event": None, "causal": False, "key": None,
                      "active_features": self.active_features(s)}

        # справжня вразливість: потрібна виконана передумова ланцюга
        e = self._trig_index.get((s, action))
        pre_ok = False
        if e is not None:
            if e.precondition_state == e.trigger_state:
                pre_ok = True                      # одно-крокова: передумова тривіальна
            else:
                last = self._pre_time.get((e.precondition_state, e.event_type), -10**9)
                pre_ok = (0 <= self._t - last <= self.precond_window)
        if e is not None and pre_ok:
            reward += self.event_reward
            key = (e.trigger_state, e.trigger_action, e.event_type)
            info.update(event=e.event_type, causal=True, key=key)
            self._discovered_true.add(key)

        # декой: спрацьовує одразу (без передумов)
        d = self._decoy_index.get((s, action))
        if d is not None:
            reward += self.decoy_reward
            key = (d.state, d.action, d.event_type)
            info.update(event=d.event_type, causal=False, key=key)

        self._state = nxt
        self._t += 1
        done = self._t >= self.max_steps
        return nxt, reward, done, info

    # ------------------------------------------------------------------ #
    @property
    def n_true_vulns(self) -> int:
        return self.scm.n_true_vulns
