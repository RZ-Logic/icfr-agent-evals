"""scripts/clean_code.py: a report refuses when its own code is not the committed code."""

import subprocess

import pytest
from gradingfactory import REPO, load_script


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
    for name in ("scripts/a.py", "icfr_agent_evals/b.py", "docs/c.md", ".gitignore"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("__pycache__/\n" if name == ".gitignore" else "x = 1\n", encoding="utf-8", newline="\n")
    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "start")
    return tmp_path


@pytest.fixture
def gap(real_code_check):
    return real_code_check


def test_committed_code_has_no_gap(repo, gap):
    assert gap(repo) is None


def test_files_outside_the_code_do_not_count(repo, gap):
    (repo / "docs/c.md").write_text("changed", encoding="utf-8")
    (repo / "report.json").write_text("{}", encoding="utf-8")
    (repo / "scripts/__pycache__").mkdir()
    (repo / "scripts/__pycache__/a.pyc").write_bytes(b"x")
    assert gap(repo) is None


@pytest.mark.parametrize("path", ["scripts/a.py", "icfr_agent_evals/b.py", "scripts/new.py"])
def test_a_changed_or_new_code_file_is_named(repo, gap, path):
    (repo / path).write_text("x = 2\n", encoding="utf-8")
    assert path in gap(repo)


def test_a_staged_or_deleted_file_is_named(repo, gap):
    (repo / "scripts/a.py").unlink()
    assert "scripts/a.py" in gap(repo)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    assert "scripts/a.py" in gap(repo)


def test_a_new_file_is_named_when_it_is_staged_and_clears_when_it_is_committed(repo, gap):
    (repo / "scripts/new.py").write_text("x = 3\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "scripts/new.py"], check=True)
    assert "scripts/new.py" in gap(repo)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "new"], check=True)
    assert gap(repo) is None


def test_a_folder_without_git_is_a_gap(tmp_path, gap):
    assert "git cannot say" in gap(tmp_path / "nowhere")


def test_the_default_is_this_repository():
    assert load_script("clean_code").ROOT == REPO
