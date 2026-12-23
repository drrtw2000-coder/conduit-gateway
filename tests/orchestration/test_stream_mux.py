"""Tests for the stream multiplexer / think-filter."""

from orchestration.stream_mux import _ThinkFilter


def test_think_filter_basic():
    f = _ThinkFilter()
    assert f.feed("hello ") == "hello "
    assert f.feed("<think>secret") == ""
    assert f.feed(" reasoning</think> world") == " world"


def test_think_filter_partial_open_tag():
    f = _ThinkFilter()
    out1 = f.feed("hello <thi")
    # Partial open tag should be buffered
    assert out1 == "hello "
    out2 = f.feed("nk>hidden</think> end")
    assert out2 == " end"


def test_think_filter_case_insensitive():
    f = _ThinkFilter()
    assert f.feed("<Think>hidden</Think>visible") == "visible"


def test_think_filter_whitespace_in_tag():
    f = _ThinkFilter()
    assert f.feed("<think >hidden</ think>visible") == "visible"


def test_think_filter_forced_flush_on_overflow():
    f = _ThinkFilter()
    f.feed("<think>")
    huge = "x" * 100_000
    out = f.feed(huge)
    # Should have flushed at the 64k mark
    assert len(out) > 0


def test_think_filter_no_open_tag():
    f = _ThinkFilter()
    assert f.feed("plain content") == "plain content"
    assert f.flush() == ""
