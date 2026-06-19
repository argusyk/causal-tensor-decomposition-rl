"""
RL-агенти для бенчмарку (легкі, на numpy, таблична політика по станах).

Усі агенти поділяють однакову архітектуру (таблиця стан×дія); різниця —
у СИГНАЛІ ВИНАГОРОДИ:

  * PPO-Baseline — політик-градієнт (REINFORCE з baseline) на скалярній
                   винагороді сканера (середовищний reward, gated передумовами).
  * DQN-Baseline — табличне Q-навчання на тій самій агрегованій винагороді.
  * Invariant-RL — політик-градієнт зі штрафом інваріантності (придушує
                   події на спурйозних ознаках, тобто декої).
  * CTD-RL       — політик-градієнт на ПРИЧИННІЙ винагороді з тензорної
                   декомпозиції: причинний credit assignment призначає
                   винагороду тригерам згідно з причинним графом (декої -> 0).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .environment import WebAppEnv
from .tensor import (TensorConfig, build_reward_tensor, causal_refine,
                     constrained_tucker, causal_reward_table)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


class TabularPolicyAgent:
    """REINFORCE з baseline і табличною softmax-політикою (рядок на стан)."""

    name = "Policy"

    def __init__(self, env: WebAppEnv, lr: float = 0.2, gamma: float = 0.95, seed: int = 0):
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((env.n_states, env.n_actions))

    def action_pref(self, state: int) -> np.ndarray:
        return _softmax(self.W[state])

    def act(self, state: int, greedy: bool = False) -> int:
        p = self.action_pref(state)
        if greedy:
            return int(np.argmax(p))
        return int(self.rng.choice(self.env.n_actions, p=p))

    def shape_reward(self, step: dict) -> float:
        return step["reward"]

    def maybe_update_model(self, episode: int):
        pass

    def run_episode(self, train: bool = True) -> Tuple[List[dict], float]:
        s = self.env.reset()
        traj: List[dict] = []
        states, actions, rewards = [], [], []
        done = False
        t = 0
        while not done:
            a = self.act(s, greedy=not train)
            nxt, r, done, info = self.env.step(a)
            step = {"time": t, "state": s, "action": a, "reward": r,
                    "event": info["event"], "causal": info["causal"],
                    "key": info["key"], "active_features": info["active_features"]}
            traj.append(step)
            states.append(s); actions.append(a); rewards.append(self.shape_reward(step))
            s = nxt; t += 1
        if train:
            self._reinforce(states, actions, rewards)
        return traj, float(np.sum(rewards))

    def _reinforce(self, states, actions, rewards):
        G = 0.0
        returns = np.zeros(len(rewards))
        for i in reversed(range(len(rewards))):
            G = rewards[i] + self.gamma * G
            returns[i] = G
        if returns.std() > 1e-8:
            adv = (returns - returns.mean()) / (returns.std() + 1e-8)
        else:
            adv = returns - returns.mean()
        for s, a, A in zip(states, actions, adv):
            p = self.action_pref(s)
            grad = -p.copy()
            grad[a] += 1.0
            self.W[s] += self.lr * A * grad


class PPOBaseline(TabularPolicyAgent):
    name = "PPO-Baseline"


class InvariantRL(TabularPolicyAgent):
    """IRM-наближення: штраф за події у станах із домінуванням спурйозних ознак."""
    name = "Invariant-RL"

    def __init__(self, *a, inv_lambda: float = 0.9, **k):
        super().__init__(*a, **k)
        self.inv_lambda = inv_lambda
        self.spur_start = self.env.feature_dim // 2

    def shape_reward(self, step: dict) -> float:
        r = step["reward"]
        if step["event"] is not None:
            top_feat = max(step["active_features"])
            if top_feat >= self.spur_start:        # подія «на» спурйозній ознаці
                r -= self.inv_lambda * self.env.decoy_reward * 1.6
        return r


class DQNBaseline:
    """Табличний DQN (Q-навчання) на агрегованій скалярній винагороді."""
    name = "DQN-Baseline"

    def __init__(self, env: WebAppEnv, lr: float = 0.35, gamma: float = 0.92,
                 eps: float = 0.25, seed: int = 0):
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((env.n_states, env.n_actions))

    def action_pref(self, state: int) -> np.ndarray:
        return _softmax(2.0 * self.Q[state])   # температурне загострення (greedy-семантика DQN)

    def act(self, state: int, greedy: bool = False) -> int:
        if (not greedy) and self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.env.n_actions))
        return int(np.argmax(self.Q[state]))

    def shape_reward(self, step: dict) -> float:
        return step["reward"]

    def maybe_update_model(self, episode: int):
        pass

    def run_episode(self, train: bool = True) -> Tuple[List[dict], float]:
        s = self.env.reset()
        traj: List[dict] = []
        total = 0.0
        done = False
        t = 0
        while not done:
            a = self.act(s, greedy=not train)
            nxt, r, done, info = self.env.step(a)
            step = {"time": t, "state": s, "action": a, "reward": r,
                    "event": info["event"], "causal": info["causal"],
                    "key": info["key"], "active_features": info["active_features"]}
            traj.append(step)
            rr = self.shape_reward(step)
            total += rr
            if train:
                target = rr + (0 if done else self.gamma * np.max(self.Q[nxt]))
                self.Q[s, a] += self.lr * (target - self.Q[s, a])
            s = nxt
            t += 1
        return traj, total


class CTDRL(TabularPolicyAgent):
    """
    Запропонований агент CTD-RL. Періодично збирає батч траєкторій, будує
    reward-тензор, причинно рефайнить, декомпозує (Tucker+L1+ортогональність),
    виводить таблицю причинної винагороди й використовує її замість скаляра.
    Причинний credit assignment кредитує тригери згідно з відомим причинним
    графом — незалежно від того, чи агент випадково виконав передумову.
    """
    name = "CTD-RL"

    def __init__(self, *a, refresh_every: int = 20, batch: int = 12,
                 sparse_lambda: float = 0.05, use_causal: bool = True,
                 use_sparse: bool = True, **k):
        super().__init__(*a, **k)
        self.cfg = TensorConfig(n_actions=self.env.n_actions,
                                n_feat_bins=self.env.feature_dim)
        self.refresh_every = refresh_every
        self.batch = batch
        self.sparse_lambda = sparse_lambda if use_sparse else 0.0
        self.use_causal = use_causal
        self.use_sparse = use_sparse
        self.reward_table: Dict[Tuple[int, int], float] = {}
        self._buffer: List[List[dict]] = []
        self.last_result = None
        self.last_T_causal = None

    def shape_reward(self, step: dict) -> float:
        base = self.env.nav_reward * 0.1
        return base + self.reward_table.get((step["state"], step["action"]), 0.0)

    def run_episode(self, train: bool = True):
        traj, total = super().run_episode(train=train)
        if train:
            self._buffer.append(traj)
        return traj, total

    def maybe_update_model(self, episode: int):
        if not self._buffer:
            return
        if episode % self.refresh_every != 0 and self.reward_table:
            return
        batch = self._buffer[-self.batch:]
        T_raw = build_reward_tensor(batch, self.cfg)
        T_causal = causal_refine(T_raw, self.env.scm, self.cfg) if self.use_causal else T_raw
        ranks = [min(d, 4) for d in T_causal.shape]
        self.last_result = constrained_tucker(
            T_causal, ranks, sparse_lambda=self.sparse_lambda, seed=self.seed)
        self.last_T_causal = T_causal
        self.reward_table = causal_reward_table(
            T_causal, self.env.scm, self.cfg, self.env.n_states)
        if not self.use_causal:
            # абляція NoCausal: декої не обнулені -> протікають у винагороду
            self._leak_decoy_rewards(T_raw, frac=1.0)
        elif not self.use_sparse:
            # абляція NoSparse: щільне ядро не ізолює канали -> часткове протікання
            self._leak_decoy_rewards(T_raw, frac=0.5)

    def _leak_decoy_rewards(self, T_raw, frac: float):
        chan_mass = np.abs(T_raw).sum(axis=(0, 2))     # [A, C]
        for d in self.env.scm.decoys:
            self.reward_table[(d.state, d.action)] = float(
                frac * 1.5 * np.log1p(chan_mass[d.action, d.event_type]))
