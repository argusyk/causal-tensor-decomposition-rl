"""
ctd_rl — дослідницький пакет, що відтворює фреймворк
Causal Tensor Decomposition for RL (CTD-RL) із однойменної статті.

Модулі:
  scm          — структурна причинна модель і причинний граф
  environment  — синтетичне середовище веб-пентесту (MDP + SCM)
  tensor       — побудова/рефайнмент reward-тензора та обмежена декомпозиція Такера
  agents       — PPO / DQN / Invariant-RL / CTD-RL
  metrics      — TVDR / SCR
  experiment   — оркестрація бенчмарку та ablation
  viz          — візуалізації (рисунки 2–3 та порівняння)
"""
from . import scm, environment, tensor, agents, metrics, experiment, viz

__all__ = ["scm", "environment", "tensor", "agents", "metrics", "experiment", "viz"]
__version__ = "1.0.0"
