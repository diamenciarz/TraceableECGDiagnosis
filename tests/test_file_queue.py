"""Per-file queue: different paths overlap, one path waits."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from ecgpipeline.atomic_io import append_text
from ecgpipeline.file_queue import file_access


def test_different_files_overlap(tmp_path: Path):
    first = tmp_path / "memory.json"
    second = tmp_path / "tasks.json"
    entered = [threading.Event(), threading.Event()]
    errors: list[BaseException] = []

    def work(index: int, path: Path) -> None:
        try:
            with file_access(path):
                entered[index].set()
                assert entered[1 - index].wait(2)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=work, args=(0, first)),
        threading.Thread(target=work, args=(1, second)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()
    assert errors == []


def test_same_file_waits_until_the_holder_leaves(tmp_path: Path):
    path = tmp_path / "execution_log.jsonl"
    path.write_text("", encoding="utf-8")
    release = threading.Event()
    holding = threading.Event()
    order: list[str] = []

    def first() -> None:
        with file_access(path):
            order.append("first-in")
            holding.set()
            assert release.wait(2)
            order.append("first-out")

    def second() -> None:
        assert holding.wait(2)
        order.append("second-waiting")
        with file_access(path):
            order.append("second-in")

    holder = threading.Thread(target=first)
    waiter = threading.Thread(target=second)
    holder.start()
    waiter.start()
    assert holding.wait(2)
    time.sleep(0.05)
    assert "second-in" not in order
    release.set()
    holder.join(2)
    waiter.join(2)
    assert not holder.is_alive()
    assert not waiter.is_alive()
    assert order.index("first-out") < order.index("second-in")


def test_same_thread_reenters(tmp_path: Path):
    path = tmp_path / "notes.json"
    with file_access(path):
        with file_access(path):
            path.write_text("ok", encoding="utf-8")
    assert path.read_text(encoding="utf-8") == "ok"


def test_overlapping_sets_do_not_deadlock(tmp_path: Path):
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"

    def run(paths: tuple[Path, Path]) -> None:
        for _ in range(40):
            with file_access(*paths):
                time.sleep(0.001)

    threads = [
        threading.Thread(target=run, args=((first, second),)),
        threading.Thread(target=run, args=((second, first),)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()


def test_directory_queues_a_child_file(tmp_path: Path):
    folder = tmp_path / "ecg_features"
    folder.mkdir()
    child = folder / "stemi.py"
    child.write_text("pass\n", encoding="utf-8")
    release = threading.Event()
    holding = threading.Event()
    announced = threading.Event()
    order: list[str] = []

    def hold() -> None:
        with file_access(folder):
            order.append("dir-in")
            holding.set()
            assert release.wait(2)
            order.append("dir-out")

    def wait_child() -> None:
        assert holding.wait(2)
        announced.set()
        with file_access(child):
            order.append("child-in")

    holder = threading.Thread(target=hold)
    waiter = threading.Thread(target=wait_child)
    holder.start()
    waiter.start()
    assert announced.wait(2)
    time.sleep(0.05)
    assert order == ["dir-in"]
    release.set()
    holder.join(2)
    waiter.join(2)
    assert not holder.is_alive()
    assert not waiter.is_alive()
    assert order == ["dir-in", "dir-out", "child-in"]


def test_appends_to_one_file_keep_both_lines(tmp_path: Path):
    path = tmp_path / "execution_log.jsonl"
    errors: list[BaseException] = []

    def add(text: str) -> None:
        try:
            for _ in range(30):
                append_text(path, text)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=add, args=("a",)),
        threading.Thread(target=add, args=("b",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3)
        assert not thread.is_alive()
    assert errors == []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert lines.count("a") == 30
    assert lines.count("b") == 30
