import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from answerable_rag.config import Settings
from evals.export import EvalExport

ROOT = Path(__file__).resolve().parents[1]


def test_default_invocation_deselects_ollama_marked_tests():
    cfg = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "-m 'not ollama'" in cfg and "ollama: live tests" in cfg


def test_socket_guard_blocks_ollama_port():
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="11434"):
            s.connect(("127.0.0.1", 11434))
    finally:
        s.close()


def test_no_test_hardcodes_a_connection_to_ollama():
    for path in (ROOT / "tests").glob("test_*.py"):
        if path.name == Path(__file__).name:
            continue
        assert "requests.get(" not in path.read_text(encoding="utf-8")
        assert not re.search(r"connect\(\(.*11434", path.read_text(encoding="utf-8"))


def test_ci_workflow_runs_offline_tests_and_web_checks():
    wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for needle in ("python -m pytest", "evals.run --fake", "npm run typecheck", "npm test", "npm run build"):
        assert needle in wf


def test_shipped_eval_json_matches_schema_and_is_consistent():
    doc = EvalExport.model_validate_json((ROOT / "web" / "public" / "eval.json").read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        rows = [r for r in doc.records if r.split == split]
        assert all((r.label == "unanswerable") == (r.category not in (None, "adversarial_doc")) for r in rows)
    if doc.records:
        assert doc.pr_curve and doc.operating_point is not None


def test_ts_vector_file_shared_with_web_tests():
    vec = json.loads((ROOT / "tests" / "vectors" / "metrics_vector.json").read_text(encoding="utf-8"))
    assert len(vec["rows"]) == 8 and len(vec["points"]) >= 4
    ts = (ROOT / "web" / "tests" / "metrics.test.ts").read_text(encoding="utf-8")
    assert "metrics_vector.json" in ts
    web_vec = json.loads((ROOT / "web" / "tests" / "metrics_vector.json").read_text(encoding="utf-8"))
    assert web_vec == vec


def test_env_example_covers_every_setting():
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in Settings.model_fields:
        assert f"AR_{name.upper()}=" in env, name
    assert "NEXT_PUBLIC_API_URL=" in env


def test_requirements_are_fully_pinned():
    lines = [x for x in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][\w.]*", x) for x in lines)


def test_fake_eval_cli_smoke():
    proc = subprocess.run([sys.executable, "-m", "evals.run", "--fake"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "[fake] dev" in proc.stdout and "[fake] test" in proc.stdout


# ---- README docs test -----------------------------------------------------------------
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_has_required_sections():
    for heading in ("What it does", "Quickstart", "Architecture", "Beyond the original", "Evaluation", "Limitations"):
        assert re.search(rf"^##+ .*{heading}", README, re.M), heading
    assert "Built with AI assistance." in README


def _quickstart_commands():
    section = README.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    cmds = []
    for block in re.findall(r"```(?:bash|sh|powershell)?\n(.*?)```", section, re.S):
        cmds += [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    return cmds


def test_quickstart_references_exist():
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    cmds = _quickstart_commands()
    assert cmds
    for cmd in cmds:
        if m := re.match(r"make (\S+)", cmd):
            assert re.search(rf"^{re.escape(m.group(1))}:", makefile, re.M), cmd
        if m := re.search(r"python -m ([\w.]+)", cmd):
            mod = m.group(1)
            if mod not in ("pytest", "uvicorn", "venv", "pip"):
                assert (ROOT / (mod.replace(".", "/") + ".py")).is_file(), cmd
        if m := re.search(r"-r (\S+)", cmd):
            assert (ROOT / m.group(1)).is_file(), cmd
        if cmd.startswith(".\\tasks.ps1") or "tasks.ps1" in cmd:
            assert (ROOT / "tasks.ps1").is_file()


def test_readme_relative_links_resolve():
    for target in re.findall(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", README):
        assert (ROOT / target.split("#")[0]).exists(), target
