"""Tokenizer protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from kernel.identity import ModelName
from kernel.types import CanonicalRequest

__all__ = ["Tokenizer"]


@runtime_checkable
class Tokenizer(Protocol):
    name: str

    def count(self, request: CanonicalRequest, model: ModelName) -> int:
        """Return estimated input tokens. Cheap and network-free."""
        ...
