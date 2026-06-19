"""
Причинно-тензорна декомпозиція (CTD) — ядро методу зі статті.

Конвеєр (Розділ 2 статті):
  1. Побудова багатовимірного reward-тензора T_raw з траєкторій
     (моди: час, дія, ознака стану, канал події).
  2. Причинний рефайнмент: T_raw -> T_causal (обнулення записів, що
     порушують причинний граф G — зокрема декоїв).
  3. Обмежена декомпозиція Такера/HOSVD з L1-розрідженістю ядра та
     ортогональністю факторів, через ALS із soft-thresholding і
     проєкцією на многовид Штіфеля (рівняння 2).
  4. Виведення поканальних винагород r_c з ядра G (рівняння 3).

Реалізація суто на numpy, щоб бути відтворюваною й прозорою.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .scm import CausalGraph, N_CHANNELS, BENIGN_CHANNEL, M


# ---------------------------------------------------------------------- #
# Тензорні утиліти (unfold/fold, n-mode product)
# ---------------------------------------------------------------------- #
def unfold(T: np.ndarray, mode: int) -> np.ndarray:
    """Mode-n розгортка тензора у матрицю."""
    return np.reshape(np.moveaxis(T, mode, 0), (T.shape[mode], -1))


def fold(M_: np.ndarray, mode: int, shape: Tuple[int, ...]) -> np.ndarray:
    """Обернена до unfold операція."""
    full = [shape[mode]] + [shape[i] for i in range(len(shape)) if i != mode]
    return np.moveaxis(np.reshape(M_, full), 0, mode)


def mode_dot(T: np.ndarray, M_: np.ndarray, mode: int) -> np.ndarray:
    """n-mode добуток тензора T ×_n M."""
    new = list(T.shape)
    new[mode] = M_.shape[0]
    return fold(M_ @ unfold(T, mode), mode, tuple(new))


def soft_threshold(x: np.ndarray, tau: float) -> np.ndarray:
    """Soft-thresholding — проксимальний оператор L1 (форсує розрідженість ядра)."""
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


# ---------------------------------------------------------------------- #
# Побудова та рефайнмент reward-тензора
# ---------------------------------------------------------------------- #
@dataclass
class TensorConfig:
    n_time_bins: int = 8
    n_actions: int = 6
    n_feat_bins: int = 10        # = feature_dim
    n_channels: int = N_CHANNELS


def build_reward_tensor(trajectories: List[List[dict]], cfg: TensorConfig) -> np.ndarray:
    """
    T_raw[t, a, f, c]: накопичена кореляція між дією a в часовому біні t,
    активною ознакою f та каналом події c (зважена винагородою).
    `trajectories` — список епізодів, кожен крок = dict зі step-info:
      keys: 'time', 'action', 'active_features', 'event', 'causal', 'reward'.
    """
    T = np.zeros((cfg.n_time_bins, cfg.n_actions, cfg.n_feat_bins, cfg.n_channels))
    for traj in trajectories:
        L = max(len(traj), 1)
        for step in traj:
            tb = min(int(step["time"] * cfg.n_time_bins / L), cfg.n_time_bins - 1)
            a = step["action"]
            w = abs(step["reward"])
            ev = step["event"]
            chan = ev if ev is not None else BENIGN_CHANNEL
            for f in step["active_features"]:
                if 0 <= f < cfg.n_feat_bins:
                    T[tb, a, f, chan] += w
    return T


def causal_refine(T: np.ndarray, scm: CausalGraph, cfg: TensorConfig) -> np.ndarray:
    """
    Рефайнмент T_raw -> T_causal згідно з причинним графом G.

    Для КАНАЛІВ ПОДІЙ (c < M) запис (t, a, f, c) зберігається лише тоді,
    коли (action=a, event=c, feature=f) є валідним причинним ребром у G.
    Інакше (зокрема всі декої, що спираються на спурйозні ознаки) — обнуляється.
    Канал benign не обмежується.
    """
    R = T.copy()
    for a in range(cfg.n_actions):
        for c in range(M):                       # тільки канали подій безпеки
            for f in range(cfg.n_feat_bins):
                if not scm.is_causal_edge(a, c, [f]):
                    R[:, a, f, c] = 0.0           # причинно невалідно -> 0
    return R


# ---------------------------------------------------------------------- #
# Обмежена декомпозиція Такера (HOSVD-ініціалізація + ALS + sparsity)
# ---------------------------------------------------------------------- #
@dataclass
class CTDResult:
    core: np.ndarray                 # ядро G (розріджене)
    factors: List[np.ndarray]        # ортогональні факторні матриці U_n
    recon_error: float
    sparsity: float                  # частка ненульових елементів ядра
    history: List[float]


def _hosvd_init(T: np.ndarray, ranks: List[int]) -> List[np.ndarray]:
    factors = []
    for n, r in enumerate(ranks):
        U, _, _ = np.linalg.svd(unfold(T, n), full_matrices=False)
        factors.append(U[:, :r])     # стовпці ортонормовані -> на многовиді Штіфеля
    return factors


def constrained_tucker(
    T: np.ndarray,
    ranks: List[int],
    sparse_lambda: float = 0.05,
    n_iters: int = 30,
    tol: float = 1e-6,
    seed: int = 0,
) -> CTDResult:
    """
    Розв'язує задачу (2): min ||T - G ×_1 U1 ... ×_N UN||_F^2 + λ||G||_1
    за умов ортогональності U_n. ALS: оновлення кожного фактора як топ-R
    лівих сингулярних векторів (проєкція на многовид Штіфеля), потім
    оновлення та soft-thresholding ядра (форсування розрідженості).
    """
    factors = _hosvd_init(T, ranks)
    history: List[float] = []
    prev = np.inf
    for _ in range(n_iters):
        # --- оновлення факторів (Stiefel-проєкція через SVD) ---
        for n in range(T.ndim):
            Y = T.copy()
            for m in range(T.ndim):
                if m != n:
                    Y = mode_dot(Y, factors[m].T, m)
            U, _, _ = np.linalg.svd(unfold(Y, n), full_matrices=False)
            factors[n] = U[:, : ranks[n]]
        # --- оновлення ядра + L1 soft-threshold ---
        core = T.copy()
        for n in range(T.ndim):
            core = mode_dot(core, factors[n].T, n)
        core = soft_threshold(core, sparse_lambda)
        # --- помилка реконструкції ---
        recon = core.copy()
        for n in range(T.ndim):
            recon = mode_dot(recon, factors[n], n)
        err = float(np.linalg.norm(T - recon))
        history.append(err)
        if abs(prev - err) < tol:
            break
        prev = err

    sparsity = float(np.mean(np.abs(core) > 1e-9))
    return CTDResult(core, factors, err, sparsity, history)


# ---------------------------------------------------------------------- #
# Виведення поканальних винагород (рівняння 3) та reward-таблиці
# ---------------------------------------------------------------------- #
def channel_rewards(result: CTDResult, cfg: TensorConfig) -> np.ndarray:
    """
    r_c(t): для кожного каналу події фіксуємо мод каналу в ядрі та
    агрегуємо реконструйований внесок по дії й ознаці -> часовий профіль.
    Повертає матрицю [n_time_bins, M].
    """
    recon = result.core.copy()
    for n in range(recon.ndim):
        recon = mode_dot(recon, result.factors[n], n)
    # recon: [t, a, f, c]; агрегуємо |·| по a,f для кожного каналу події
    prof = np.abs(recon[:, :, :, :M]).sum(axis=(1, 2))   # [t, M]
    return prof


def causal_reward_table(
    T_causal: np.ndarray, scm: CausalGraph, cfg: TensorConfig, n_states: int
) -> Dict[Tuple[int, int], float]:
    """
    Будує таблицю причинної винагороди shaped-reward[(state, action)] для CTD-RL.
    Винагорода ненульова лише там, де існує валідне причинне ребро (з вагою
    causal_strength w із рівняння 3). Декої -> 0 (їх обнулено в T_causal),
    тож агент CTD-RL не приваблюється спурйозними кореляціями.
    """
    table: Dict[Tuple[int, int], float] = {}
    # сила каналу = маса T_causal по (action, event)
    chan_mass = np.abs(T_causal[:, :, :, :M]).sum(axis=(0, 2))   # [A, M]
    SCALE = 4.0          # масштаб причинної винагороди (домінує над навігацією)
    GUIDE = 0.6          # слабша винагорода за рух уздовж причинного ланцюга
    for e in scm.edges:
        w = scm.causal_strength(e.trigger_action, e.event_type)
        mass = chan_mass[e.trigger_action, e.event_type]
        val = SCALE * w * (1.0 + np.log1p(mass))
        # головна винагорода — на самому тригері (trigger_state, trigger_action)
        table[(e.trigger_state, e.trigger_action)] = float(val)
        # допоміжне причинне «спрямування»: винагорода за досягнення
        # precondition-стану відповідною дією тригера (щільніший сигнал)
        if e.precondition_state != e.trigger_state:
            table.setdefault((e.precondition_state, e.trigger_action), 0.0)
            table[(e.precondition_state, e.trigger_action)] += float(GUIDE * w)
    return table
