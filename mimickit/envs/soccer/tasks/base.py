"""Task base class (docs/t1/48 section 2.1). A Task owns one mode's obs block, reset, done rules, reward terms and diag."""
from abc import ABC, abstractmethod


class Task(ABC):
    # Reward terms, in the declaration order that the legacy code sums them (float sums are order sensitive).
    terms = ()

    @abstractmethod
    def obs_block(self):
        """Extra observation block for this task, or None when the actor obs is not changed."""

    @abstractmethod
    def reset(self, env_ids):
        """Per-episode reset of the task state. Must consume the RNG in the same order as the legacy code."""

    @abstractmethod
    def done(self, *args, **kwargs):
        """Done-rule hook(s) of the task."""

    def rewards(self, state=None):
        """dict name -> weighted term, summed in declaration order by ``total``. Zero-weight terms are skipped."""
        return {t.name: t.weighted(state) for t in self.terms if t.w != 0}

    @staticmethod
    def total(parts):
        """Sum of the dict values in insertion order (matches a manual left-to-right sum)."""
        out = None
        for v in parts.values():
            out = v if out is None else out + v
        return out

    @abstractmethod
    def diag(self, *args, **kwargs):
        """Diag log entries of the task."""

    @abstractmethod
    def active_mask(self):
        """Bool tensor [num_envs]: envs where this task is active."""
