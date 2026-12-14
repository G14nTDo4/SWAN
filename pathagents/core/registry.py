"""Generic pluggable component registry shared across Agents, Encoders, WSI Readers, and Datasets."""

from __future__ import annotations

from typing import Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Lightweight name -> class/callable registry with uniform decorator and factory APIs."""

    def __init__(self, kind: str, *, set_attr: Optional[str] = None):
        self.kind = kind
        self._set_attr = set_attr
        self._items: Dict[str, T] = {}

    @staticmethod
    def _norm(name: str) -> str:
        return name.lower().strip()

    def register(self, name: str) -> Callable[[T], T]:
        key = self._norm(name)

        def _decorator(obj: T) -> T:
            if self._set_attr is not None and isinstance(obj, type):
                setattr(obj, self._set_attr, key)
            self._items[key] = obj
            return obj

        return _decorator

    def get(self, name: str) -> T:
        key = self._norm(name)
        if key not in self._items:
            raise KeyError(f"Unknown {self.kind} '{name}'. Available: {self.list()}")
        return self._items[key]

    def create(self, name: str, *args, **kwargs):
        return self.get(name)(*args, **kwargs)

    def list(self) -> List[str]:
        return sorted(self._items.keys())

    def __contains__(self, name: str) -> bool:
        return self._norm(name) in self._items

    def __len__(self) -> int:
        return len(self._items)
