"""The publishing commands, run for real on a synthetic report that publishes to local folders.

Snapshots do not exercise publishing, so this is what says a change to it still works: each step goes
through `deportation.project_cli`, as its poe task does, in its own process, in a throwaway Git checkout
holding this project's package. It writes only to the temporary directory, and its processes cannot look
up other hosts (a push otherwise asks GitHub whether the reproduce script can be fetched).
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
REPORT = "analysis-test"
FILES = ("pyproject.toml", "poetry.lock", "jupytext.toml", "README.md", ".gitignore")
FOLDERS = ("deportation", "scripts")
CONFIG = f'''[reports.{REPORT}]
source = "test_report.py"
slug = "ANALYSIS-TEST"
title = "Test report"
input_root = ".."
input_sources = "data/input_sources.csv"
output_root = "../exports"
required_templates = []

[locations.official]
mode = "update"
report = "{REPORT}"
data = "data"

[locations.data]
mode = "update"
'''
NOTEBOOK = f'''# %% [markdown] tags=["report_internal"]
# A test report.

# %% tags=["parameters"]
PROJECT_ROOT = "."
INPUT_ROOT = None
OUTPUT_ROOT = None
TEMPLATE_NOTEBOOK_PATH = None
REPORT_CONFIG = "config/reports.toml"
REPORT_ID = "{REPORT}"
AUTOMATED_RUN = False
REPRODUCE_PUBLICATION = ""

# %%
from pathlib import Path

from civic_notebook_tools.authoring.report_display import markdown
from deportation.config import load_report, location_base
from deportation.read_inputs import ReadInputs
from deportation.report_adapter import ProjectInteractiveReport

project_root = Path(PROJECT_ROOT).resolve()
report = load_report(project_root, REPORT_CONFIG, REPORT_ID)
input_location = INPUT_ROOT or report.input_root
inputs = ReadInputs(location_base(project_root, input_location) / input_location, OUTPUT_ROOT)
total = sum(int(line) for line in inputs.file("data/counts.csv").read_text().split()[1:])
session = ProjectInteractiveReport(TEMPLATE_NOTEBOOK_PATH)

# %%
markdown(f"# Test report\\n\\nThe total is {{total}}.", "summary")

# %% tags=["report_internal"]
session.write(report, OUTPUT_ROOT)
'''
# Python imports `sitecustomize` at startup, so this reaches every process the commands start.
NO_NETWORK = '''import socket

_getaddrinfo = socket.getaddrinfo


def local_only(host, *args, **kwargs):
    if host not in (None, "localhost", "127.0.0.1", "::1"):
        raise socket.gaierror(f"the publishing test has no network: {host}")
    return _getaddrinfo(host, *args, **kwargs)


socket.getaddrinfo = local_only
'''


class Checkout:
    def __init__(self, base: Path):
        self.root, self.published, self.exports = base / "project", base / "published", base / "exports"
        for name in FILES:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / name, self.root / name)
        for name in FOLDERS:
            shutil.copytree(PROJECT / name, self.root / name, ignore=shutil.ignore_patterns("__pycache__"))
        self.write("config/reports.toml", CONFIG)
        self.write("test_report.py", NOTEBOOK)
        # The folders a person's own config names, in the untracked local file.
        self.write("config/reports.local.toml", f'[locations.official]\nurl = "{self.published / "report"}"\n'
                                                f'[locations.data]\nurl = "{self.published / "data"}"\n')
        counts = "count\n2\n3\n"
        (base / "data").mkdir()
        (base / "data/counts.csv").write_text(counts)
        (base / "data/input_sources.csv").write_text(
            "source_file,capture_basis,sha256\n"
            f"data/counts.csv,made by the test,{hashlib.sha256(counts.encode()).hexdigest()}\n")
        offline = base / "offline"
        offline.mkdir()
        (offline / "sitecustomize.py").write_text(NO_NETWORK)
        self.environment = {name: value for name, value in os.environ.items() if name != "NOTEBOOK_PROJECT_ROOT"}
        self.environment |= {"PYTHONPATH": os.pathsep.join((str(offline), str(self.root))),
                             "PYTHONDONTWRITEBYTECODE": "1"}
        for args in (("init", "-q"), ("add", "-A"), ("commit", "-qm", "start")):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                           cwd=self.root, check=True, capture_output=True)

    def write(self, name: str, text: str) -> None:
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(text)

    def run(self, *args: str, status: int = 0) -> str:
        done = subprocess.run([sys.executable, "-m", "deportation.project_cli", *args], cwd=self.root,
                              env=self.environment, capture_output=True, text=True, timeout=600)
        output = done.stdout + done.stderr
        assert done.returncode == status, f"{' '.join(args)} exited {done.returncode}:\n{output[-4000:]}"
        return output


@pytest.fixture
def checkout(tmp_path):
    return Checkout(tmp_path)


def test_a_published_run_can_be_checked_fetched_and_reproduced(checkout, tmp_path):
    checkout.run("execute", "--report", REPORT)
    checkout.run("data", "--report", REPORT, "push", "--yes")
    assert "could not be checked" in checkout.run("publications", "push", "--to", "official")  # no network
    checkout.run("publications", "verify", "--at", "official")

    pulled = tmp_path / "pulled"
    checkout.run("publications", "pull", "--from", "official", "--to", str(pulled))
    checkout.run("compare-exports", str(pulled), str(checkout.exports / REPORT))
    output = checkout.run("reproduce", "run", str(pulled))
    assert "Downloading the input data the publication names" in output
    assert "identical" in output

    # A published file changed behind the publication's back cannot be fetched as published.
    published = checkout.published / "report/ANALYSIS-TEST.md"
    published.write_text(published.read_text() + "extra\n")
    checkout.run("publications", "pull", "--from", "official", "--to", str(tmp_path / "again"), status=1)


def test_build_and_publish_then_reproduce_published(checkout):
    checkout.run("build-and-publish", "--to", "official", "--yes")
    assert "identical" in checkout.run("reproduce-published", "--from", "official")
