"""`poe check-full` prints help without running anything (issue #34), and runs its steps in order."""
import subprocess

import pytest

from deportation import check_full


class Ran(list):
    """The steps run, and the exit codes the next steps will have."""
    codes = [0, 0]


@pytest.fixture
def ran(monkeypatch):
    calls = Ran()
    calls.codes = [0, 0]

    def run(command, **kwargs):
        calls.append(command[-2:] if command[-1] == "repeat" else command[-1:])
        return subprocess.CompletedProcess(command, calls.codes.pop(0))

    monkeypatch.setattr(check_full.subprocess, "run", run)
    return calls


def test_help_prints_and_runs_no_step(ran, capsys):
    with pytest.raises(SystemExit) as stop:
        check_full.main(["--help"])
    assert stop.value.code == 0
    assert "snapshot repeat" in capsys.readouterr().out
    assert ran == []


def test_the_check_runs_before_the_snapshot_repeat(ran):
    assert check_full.main([]) == 0
    assert ran == [["check"], ["deportation.project_snapshot", "repeat"]]


def test_a_failed_check_stops_before_the_snapshot_repeat(ran, capsys):
    ran.codes[:] = [1, 0]
    assert check_full.main([]) == 1
    assert ran == [["check"]]
    assert "check exited with 1" in capsys.readouterr().err
