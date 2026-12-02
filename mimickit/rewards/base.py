"""Reward term base classes (docs/t1/48 section 2.1). Only the bases for now: no term is migrated yet.

A term is a callable over a ``state`` (any object the Task passes: env, dict of tensors, ...) that returns a
tensor of shape [num_envs]. ``w`` is the weight; a term with ``w == 0`` contributes exactly 0 (and is skipped in
``Task.rewards`` so no work and no RNG is consumed).
"""
from abc import ABC, abstractmethod

import torch


class RewardTerm(ABC):
    def __init__(self, name, w=1.0):
        self.name = name
        self.w = w

    @abstractmethod
    def compute(self, state):
        """Unweighted term value, tensor [num_envs]."""

    def weighted(self, state):
        return self.w * self.compute(state)


class GaussianTerm(RewardTerm):
    """exp(-(err/sigma)^2); subclasses implement only ``error(state)``."""

    def __init__(self, name, w=1.0, sigma=1.0):
        super().__init__(name, w)
        self.sigma = sigma

    @abstractmethod
    def error(self, state):
        """Tensor [num_envs]."""

    def compute(self, state):
        e = self.error(state)
        return torch.exp(-torch.square(e / self.sigma))


class PenaltyTerm(RewardTerm):
    """-max(0, x - limit); subclasses implement only ``value(state)``."""

    def __init__(self, name, w=1.0, limit=0.0):
        super().__init__(name, w)
        self.limit = limit

    @abstractmethod
    def value(self, state):
        """Tensor [num_envs]."""

    def compute(self, state):
        return -torch.clamp(self.value(state) - self.limit, min=0.0)


class EventTerm(RewardTerm):
    """Paid once at the event; subclasses implement ``event(state) -> bool tensor [num_envs]``."""

    @abstractmethod
    def event(self, state):
        """Bool tensor [num_envs]."""

    def compute(self, state):
        return self.event(state).float()
