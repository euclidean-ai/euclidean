import subprocess

import pytest

from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.labels import fix_labels, rebase_labels, rebase_symbol

BASE_SYMBOLS = {
    "src/pkg/core.py::Command",
    "src/pkg/core.py::Command.main",
    "src/pkg/core.py::prompt",
    "src/pkg/core.py::<module>",
}


@pytest.mark.parametrize(
    "label, expected",
    [
        ("src/pkg/core.py::Command.main", "src/pkg/core.py::Command.main"),
        ("src/pkg/core.py::Command.helper", "src/pkg/core.py::Command"),
        ("src/pkg/core.py::prompt.prompt_func", "src/pkg/core.py::prompt"),
        ("src/pkg/core.py::_echo_aborted", None),
        ("src/pkg/core.py::<module>", None),
        ("src/pkg/new.py::thing", None),
    ],
)
def test_rebase_symbol(label, expected):
    assert rebase_symbol(label, BASE_SYMBOLS) == expected


def test_rebase_labels_keeps_order_dedupes_and_reports_drops():
    result = rebase_labels(
        files=["src/pkg/core.py", "src/pkg/new.py"],
        symbols=["src/pkg/core.py::_echo_aborted", "src/pkg/core.py::Command.helper",
                 "src/pkg/core.py::Command", "src/pkg/new.py::thing"],
        base_files={"src/pkg/core.py"},
        base_symbols=BASE_SYMBOLS,
    )
    assert result.files == ["src/pkg/core.py"]
    assert result.symbols == ["src/pkg/core.py::Command"]
    assert result.dropped == ["src/pkg/core.py::_echo_aborted", "src/pkg/new.py::thing"]


BEFORE = '''import os


class Command:
    def main(self):
        return 1


def prompt():
    return input()
'''

AFTER = '''import os
import sys

_ABORTED = "aborted"


class Command:
    def main(self):
        return 2

    def helper(self):
        return 3


def prompt():
    def prompt_func():
        return input()
    return prompt_func()
'''


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                           *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    path = tmp_path / "src" / "pkg" / "core.py"
    path.write_text(BEFORE, encoding="utf-8")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "before")
    path.write_text(AFTER, encoding="utf-8")
    git(tmp_path, "commit", "-q", "-am", "fix")
    return tmp_path


def test_fix_labels_score_the_parent_commit(repo):
    result = fix_labels(GitRepo(repo), "HEAD", ["src/pkg/core.py"])
    assert result.base_commit == git(repo, "rev-parse", "HEAD^")
    assert result.fix_commit == git(repo, "rev-parse", "HEAD")
    assert result.labels.files == ["src/pkg/core.py"]
    assert set(result.labels.symbols) == {"src/pkg/core.py::Command.main", "src/pkg/core.py::Command",
                                          "src/pkg/core.py::prompt"}
    assert result.labels.dropped == ["src/pkg/core.py::_ABORTED"]
