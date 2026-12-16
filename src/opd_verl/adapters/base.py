"""Experiment adapters bind data and evaluation hooks, never the optimizer or OPD loss."""

from abc import ABC, abstractmethod

from omegaconf import DictConfig


class ExperimentAdapter(ABC):
    @abstractmethod
    def config_patch(self, config: DictConfig) -> dict:
        """Return native verl config fields (data paths/classes, prompt or logging settings).

        Called before final validation. Must not mutate config or write assets.
        For custom datasets use data.custom_cls; for external evaluation use a separate script.
        """

    def validate(self, config: DictConfig) -> None:
        """Optional read-only experiment checks; shared invariants are enforced afterwards."""
        return None


class NativeAdapter(ExperimentAdapter):
    """Pass through already prepared native verl datasets; no task reward or prompt rewriting."""

    def config_patch(self, config: DictConfig) -> dict:
        return {}
