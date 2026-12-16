import importlib

from .base import ExperimentAdapter, NativeAdapter

_REGISTRY: dict[str, type[ExperimentAdapter]] = {"native": NativeAdapter}


def register_adapter(name: str):
    def register(cls: type[ExperimentAdapter]):
        if not name or name in _REGISTRY:
            raise ValueError(f"Adapter name is empty or already registered: {name!r}")
        if not issubclass(cls, ExperimentAdapter):
            raise TypeError("Adapter must implement ExperimentAdapter")
        _REGISTRY[name] = cls
        return cls

    return register


def get_adapter(name: str, modules=()) -> ExperimentAdapter:
    for module in modules:
        importlib.import_module(module)
    if name not in _REGISTRY:
        raise ValueError(f"Unknown adapter {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
