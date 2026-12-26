"""Weighted tree contracts."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from math import inf, nan
from threading import Event
from unittest.mock import Mock

import pytest

from shared.progress.models import Stage
from shared.progress.reporter import HierarchicalProgressReporter


def test_propagates_only_to_ancestors() -> None:
    """Global and local subscribers receive different normalized values."""
    reporter = HierarchicalProgressReporter(
        [
            Stage("prepare", 5),
            Stage("transcribe", 70),
            Stage("speakers", 24, [Stage("load", 10), Stage("vad", 20), Stage("encode", 60), Stage("cluster", 10)]),
            Stage("output", 1),
        ],
        Mock(),
    )
    reporter.report(1, "prepare")
    reporter.child("transcribe").report(1)
    speakers = reporter.child("speakers")
    speakers.report(1, "load")
    speakers.report(1, "vad")
    total: list[float] = []
    branch: list[float] = []
    leaf: list[float] = []
    unrelated: list[float] = []
    reporter.subscribe(total.append)
    reporter.subscribe(branch.append, "speakers")
    speakers.subscribe(leaf.append, "encode")
    reporter.subscribe(unrelated.append, "output")
    reporter.report(0.5, "encode")
    assert leaf == [0.5]
    assert branch == [0.6]
    assert total == pytest.approx([0.894])
    assert unrelated == []
    with pytest.raises(KeyError):
        speakers.report(1, "output")


def test_deep_out_of_order_reports_have_no_implicit_offsets() -> None:
    """Unstarted siblings contribute zero at every depth."""
    tree = HierarchicalProgressReporter([Stage("a", 50), Stage("b", 50, [Stage("c", 100, [Stage("d", 100)])])], Mock())
    totals: list[float] = []
    tree.subscribe(totals.append)
    tree.child("b").child("d").report(0.5)
    tree.report(1, "a")
    tree.report(1, "d")
    assert totals == [0.25, 0.75, 1]


@pytest.mark.parametrize(
    "stages",
    [[], [Stage("x", 99)], [Stage("x", 100, [Stage("y", 101)])], [Stage("x", 50), Stage("y", 50, [Stage("x", 100)])]],
)
def test_rejects_invalid_trees(stages: list[Stage]) -> None:
    """Reject ambiguous IDs and incorrect totals before work begins."""
    with pytest.raises(ValueError, match=r"Duplicate|sum to 100"):
        HierarchicalProgressReporter(stages, Mock())


@pytest.mark.parametrize("value", [-1, 1.01, nan, inf])
def test_invalid_updates_leave_state_unchanged(value: float) -> None:
    """Only monotonic leaf measurements can propagate."""
    tree = HierarchicalProgressReporter([Stage("branch", 100, [Stage("leaf", 100)])], Mock())
    totals: list[float] = []
    tree.subscribe(totals.append)
    tree.report(0.3, "leaf")
    with pytest.raises(ValueError, match="fraction"):
        tree.report(value, "leaf")
    with pytest.raises(ValueError, match="leaf"):
        tree.report(1, "branch")
    assert totals == [0.3]


def test_repeated_and_stale_measurements_are_ignored() -> None:
    """The first zero is observable, but even reentrant duplicates are ignored."""
    tree = HierarchicalProgressReporter([Stage("work", 100)], Mock())
    leaf = tree.child("work")
    seen: list[float] = []
    totals: list[float] = []

    def echo(value: float) -> None:
        seen.append(value)
        if seen.count(value) == 1:
            leaf.report(value)

    leaf.subscribe(echo)
    tree.subscribe(totals.append)
    for value in (0, 0, 0.7, 0.6, 0.7, 1, 1, 0):
        tree.report(value, "work")
    assert seen == totals == [0, 0.7, 1]


def test_cancelled_observer_releases_delivery_queue() -> None:
    """Propagate cancellation without permanently blocking future updates."""
    tree = HierarchicalProgressReporter([Stage("work", 100)], Mock())
    leaf = tree.child("work")
    totals: list[float] = []
    leaf.subscribe(Mock(side_effect=[asyncio.CancelledError(), None]))
    tree.subscribe(totals.append)
    with pytest.raises(asyncio.CancelledError):
        leaf.report(0.5)
    assert totals == [0.5]
    tree.report(1, "work")
    assert totals == [0.5, 1]


def test_child_shares_notifications_even_if_logging_fails() -> None:
    """A child uses the supplied logger and cannot break root delivery."""
    logger = Mock()
    logger.exception.side_effect = RuntimeError("logger unavailable")
    tree = HierarchicalProgressReporter([Stage("branch", 100, [Stage("work", 100)])], logger)
    branch = tree.child("branch")
    leaf = branch.child("work")
    assert leaf is tree.child("work")
    error = RuntimeError("broken subscriber")
    branch.subscribe(Mock(side_effect=[error, None]))
    totals: list[float] = []
    tree.subscribe(totals.append)
    leaf.report(0.5)
    branch.report(1, "work")
    logger.exception.assert_called_once_with("Progress observer failed", exc_info=error)
    assert totals == [0.5, 1]


def test_observer_error_does_not_interrupt_delivery() -> None:
    """Both sibling subscribers and ancestors survive a failed callback."""
    logger = Mock()
    tree = HierarchicalProgressReporter([Stage("work", 100)], logger)
    updates: list[float] = []

    error = RuntimeError("observer unavailable")

    def fail(_: float) -> None:
        raise error

    tree.subscribe(fail, "work")
    tree.subscribe(updates.append, "work")
    tree.subscribe(updates.append)
    tree.report(0.5, "work")
    assert updates == [0.5, 0.5]
    logger.exception.assert_called_once_with("Progress observer failed", exc_info=error)
    assert error.__traceback__ is not None


def test_reentrant_update_preserves_original_root_value() -> None:
    """Nested reports queue behind the entire current path."""
    tree = HierarchicalProgressReporter([Stage("a", 50), Stage("b", 50)], Mock())
    totals: list[float] = []
    tree.subscribe(totals.append)
    tree.subscribe(lambda _: tree.report(1, "b"), "a")
    tree.report(1, "a")
    assert totals == [0.5, 1]


def test_slow_observer_does_not_lock_tree() -> None:
    """Another worker can publish while the first is in a callback."""
    tree = HierarchicalProgressReporter([Stage("a", 50), Stage("b", 50)], Mock())
    started, release = Event(), Event()
    totals: list[float] = []

    def slow(_: float) -> None:
        started.set()
        release.wait()

    tree.subscribe(slow, "a")
    tree.subscribe(totals.append)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tree.report, 1, "a")
        try:
            assert started.wait(timeout=2)
            pool.submit(tree.report, 1, "b").result(timeout=2)
        finally:
            release.set()
        first.result()
    assert totals == [0.5, 1]


def test_concurrent_siblings_notify_in_order() -> None:
    """Worker threads must not reorder or lose root notifications."""
    tree = HierarchicalProgressReporter([Stage(str(i), 10) for i in range(10)], Mock())
    totals: list[float] = []
    tree.subscribe(totals.append)

    def advance(i: int) -> None:
        for value in range(101):
            tree.report(value / 100, str(i))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(advance, range(10)))
    assert totals == sorted(totals)
    assert totals[-1] == 1
    assert len(totals) == 10 * 101
