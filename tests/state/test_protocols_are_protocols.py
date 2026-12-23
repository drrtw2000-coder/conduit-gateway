import inspect
from typing import get_type_hints

from state import protocols


def test_every_exported_protocol_is_runtime_checkable() -> None:
    for name in protocols.__all__:
        obj = getattr(protocols, name)
        if inspect.isclass(obj) and hasattr(obj, "_is_runtime_protocol"):
            assert obj._is_runtime_protocol, f"{name} must be runtime_checkable"


def test_protocols_have_no_implementations() -> None:
    for name in protocols.__all__:
        obj = getattr(protocols, name)
        if not inspect.isclass(obj):
            continue
        for member_name, member in inspect.getmembers(obj):
            if member_name.startswith("_"):
                continue
            if member_name in {"__init__", "__subclasshook__"}:
                continue
            if inspect.isfunction(member):
                src = inspect.getsource(member)
                assert "..." in src, f"{name}.{member_name} should be ..."


def test_protocols_have_type_hints() -> None:
    for name in protocols.__all__:
        obj = getattr(protocols, name)
        if not inspect.isclass(obj):
            continue
        for member_name, member in inspect.getmembers(obj, inspect.isfunction):
            if member_name == "__init__":
                continue
            hints = get_type_hints(member)
            params = list(inspect.signature(member).parameters)
            for p in params:
                if p == "self":
                    continue
                assert p in hints, f"{name}.{member_name}({p}) missing type hint"
