"""
Structural Causal Model (SCM) для веб-пентесту.

Цей модуль формалізує причинну структуру вразливостей так, як описано в статті
«Causal Tensor Decomposition for Interpretable Security-Aware Reinforcement
Learning in Automated Web Penetration Testing» (CTD-RL).

Ключова ідея: кожна СПРАВЖНЯ вразливість має причинний ланцюг
(precondition -> trigger -> security event). Поряд із цим існують
ДЕКОЇ (decoys) — пари (стан, дія), що дають такий самий сплеск скалярної
винагороди й «фантомний» сигнал події, але НЕ мають причинного обґрунтування.
Саме декої спричиняють spurious correlations, які агенти-максимізатори
скалярної винагороди помилково позначають як вразливості.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np

# Чотири типи подій безпеки з експерименту статті
EVENT_TYPES: List[str] = ["sqli", "xss", "privesc", "acbypass"]
M = len(EVENT_TYPES)                 # кількість каналів подій безпеки
BENIGN_CHANNEL = M                   # окремий канал «доброякісної навігації»
N_CHANNELS = M + 1                   # M подій + 1 benign


@dataclass
class CausalEdge:
    """Один валідний причинний механізм: pre -> (trigger_state, action) -> event."""
    precondition_state: int
    trigger_state: int
    trigger_action: int
    event_type: int                  # індекс у EVENT_TYPES
    # «підпис» ознак (feature signature), який активний на trigger-стані —
    # використовується тензорним модулем для звірки причинної валідності
    feature_signature: Tuple[int, ...] = field(default_factory=tuple)


@dataclass
class Decoy:
    """Несправжній (spurious) тригер: дає сплеск винагороди, але причинно невалідний."""
    state: int
    action: int
    event_type: int                  # який канал «зображує» (фантом)
    feature_signature: Tuple[int, ...] = field(default_factory=tuple)


class CausalGraph:
    """
    Причинний граф G одного веб-застосунку: множина валідних причинних ребер
    плюс перелік декоїв. Надає перевірку причинної валідності для
    рефайнменту reward-тензора (рівняння рефайнменту T_raw -> T_causal у статті).
    """

    def __init__(self, edges: List[CausalEdge], decoys: List[Decoy], n_states: int):
        self.edges = edges
        self.decoys = decoys
        self.n_states = n_states
        # швидкий індекс валідних причинних (action, event) -> множина feature-ознак
        self._valid_af: Dict[Tuple[int, int], set] = {}
        for e in edges:
            key = (e.trigger_action, e.event_type)
            self._valid_af.setdefault(key, set()).update(e.feature_signature)

    # ------------------------------------------------------------------ #
    def is_causal_edge(self, action: int, event_type: int, active_features) -> bool:
        """
        Чи є комбінація (дія, подія, активні ознаки) причинно валідною згідно з G.
        Декої не потрапляють до self._valid_af, тож повертають False —
        їхні записи в тензорі будуть обнулені під час рефайнменту.
        """
        key = (action, event_type)
        if key not in self._valid_af:
            return False
        sig = self._valid_af[key]
        # причинно валідно, якщо принаймні одна ознака причинного підпису активна
        return any(f in sig for f in active_features)

    def causal_strength(self, action: int, event_type: int) -> float:
        """
        Вага w з рівняння (3): пріоритезує ребра з коротшою причинною відстанню
        (тут — обернено пропорційно довжині ланцюга pre->trigger).
        """
        key = (action, event_type)
        if key not in self._valid_af:
            return 0.0
        # причинна відстань = кількість кроків ланцюга (1 — одно-крокова
        # вразливість, 2 — багатокрокова з окремою передумовою). Коротші
        # ланцюги отримують вищу вагу (рівняння 3).
        hops = [1 if e.precondition_state == e.trigger_state else 2
                for e in self.edges
                if e.trigger_action == action and e.event_type == event_type]
        if not hops:
            return 0.0
        return 1.0 / min(hops)

    @property
    def n_true_vulns(self) -> int:
        return len(self.edges)

    def true_vuln_keys(self) -> List[Tuple[int, int, int]]:
        """Унікальні ідентифікатори справжніх вразливостей (trigger_state, action, event)."""
        return [(e.trigger_state, e.trigger_action, e.event_type) for e in self.edges]

    def decoy_keys(self) -> List[Tuple[int, int, int]]:
        return [(d.state, d.action, d.event_type) for d in self.decoys]
