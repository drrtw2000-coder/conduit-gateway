import pytest

from kernel.clock import duration
from kernel.errors import ErrorClass
from kernel.identity import ProviderName
from state.keys import InMemoryKeyVault, KeyState, ProviderKeyConfig


@pytest.fixture
def vault():
    return InMemoryKeyVault(
        {
            ProviderName("TestProv"): ProviderKeyConfig(
                provider=ProviderName("TestProv"),
                api_keys=("key1", "key2", "key3"),
            ),
            ProviderName("PublicProv"): ProviderKeyConfig(
                provider=ProviderName("PublicProv"),
                api_keys=(),
                public=True,
            ),
        }
    )


def test_pick_round_robin(vault):
    p = ProviderName("TestProv")
    idxs = [vault.pick(p).key_index for _ in range(6)]
    # With 3 keys, round-robin should cycle through
    assert idxs == [0, 1, 2, 0, 1, 2]


def test_pick_public_returns_none(vault):
    lease = vault.pick(ProviderName("PublicProv"))
    assert lease.api_key is None
    assert lease.key_index == 0


def test_report_success_reactivates(vault):
    p = ProviderName("TestProv")
    lease = vault.pick(p)
    vault.report(lease, ErrorClass.TIMEOUT, duration(10.0))
    # Timeout cools the key
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.COOLING.value

    # Report success
    vault.report(lease, None, None)
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.ACTIVE.value


def test_rate_limited_does_not_exhaust_key(vault):
    """Per-model RPM (e.g. free OpenRouter via Kilo) must not blackhole the provider."""
    p = ProviderName("TestProv")
    lease = vault.pick(p)
    vault.report(lease, ErrorClass.RATE_LIMITED, duration(30.0))
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.ACTIVE.value
    # Other keys still fully usable
    assert vault.usable_count(p) == 3


def test_auth_invalid_eventual_dead(vault):
    p = ProviderName("TestProv")
    lease = vault.pick(p)
    # First auth failure -> COOLING
    vault.report(lease, ErrorClass.AUTH_INVALID, None)
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.COOLING.value

    # Second auth failure -> DEAD
    vault.report(lease, ErrorClass.AUTH_INVALID, None)
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.DEAD.value


def test_usable_count_public(vault):
    assert vault.usable_count(ProviderName("PublicProv")) == 1


def test_usable_count_with_keys(vault):
    assert vault.usable_count(ProviderName("TestProv")) == 3


def test_capability_mismatch_ignored(vault):
    p = ProviderName("TestProv")
    lease = vault.pick(p)
    vault.report(lease, ErrorClass.CONTEXT_OVERFLOW, None)
    snap = vault.snapshot()
    assert snap[p][lease.key_index]["state"] == KeyState.ACTIVE.value


def test_pick_on_empty_provider():
    vault = InMemoryKeyVault({})
    lease = vault.pick(ProviderName("Nonexistent"))
    assert lease.api_key is None
    assert lease.key_index == 0
