import math
import time

import pytest

from kernel.clock import (
    deadline_in,
    duration,
    elapsed_since,
    now_mono,
    now_wall,
    remaining,
)

ELAPSED_MIN = 0.04
ELAPSED_MAX = 0.5


def test_monotonic_is_monotonic() -> None:
    a = now_mono()
    b = now_mono()
    assert b >= a


def test_deadline_in_advances() -> None:
    d = duration(0.1)
    deadline = deadline_in(d)
    assert float(deadline) > float(now_mono())


def test_remaining_decreases_over_time() -> None:
    deadline = deadline_in(duration(0.5))
    r1 = remaining(deadline)
    time.sleep(0.05)
    r2 = remaining(deadline)
    assert float(r2) < float(r1)


def test_remaining_negative_after_deadline() -> None:
    deadline = deadline_in(duration(-0.01))
    assert float(remaining(deadline)) <= 0.0


def test_elapsed_since() -> None:
    start = now_mono()
    time.sleep(0.05)
    e = elapsed_since(start)
    assert ELAPSED_MIN < float(e) < ELAPSED_MAX


def test_wall_time_is_positive() -> None:
    assert float(now_wall()) > 0.0


def test_duration_rejects_nan() -> None:
    with pytest.raises(ValueError):
        duration(math.nan)
