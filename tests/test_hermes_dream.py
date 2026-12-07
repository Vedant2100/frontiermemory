import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

from frontier_memory import hermes_dream


class FakeAgent:
    hang = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.tools = [{"function": {"name": "skill_manage"}}]
        self.stopped = threading.Event()

    def interrupt(self, message=None, *, hard_cancel=False, tool_reason=None):
        self.stopped.set()

    def run_conversation(self, user_message, task_id):
        skill = Path(os.environ["HERMES_HOME"]) / "skills" / "demo"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\nbody\n")
        self.kwargs["step_callback"](1, [{"name": "read_file", "arguments": {}, "result": "x"}])
        if FakeAgent.hang:
            assert self.stopped.wait(10)
            return {"completed": False, "interrupted": True, "messages": [{"role": "user", "content": "p"}]}
        return {"completed": True, "messages": [{"role": "user", "content": "p"}]}


@pytest.fixture
def fake_hermes(monkeypatch):
    modules = {
        "agent": types.ModuleType("agent"),
        "agent.learn_prompt": types.SimpleNamespace(build_learn_prompt=lambda request: request),
        "gateway": types.ModuleType("gateway"),
        "gateway.session_context": types.SimpleNamespace(declare_stateless_channel=lambda: None),
        "hermes_constants": types.SimpleNamespace(parse_reasoning_effort=lambda effort: {"effort": effort}),
        "run_agent": types.SimpleNamespace(AIAgent=FakeAgent),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(FakeAgent, "hang", False)
    monkeypatch.setenv("HERMES_HOME", "")
    yield


def run(tmp_path, *extra):
    logs, out = tmp_path / "logs", tmp_path / "memory"
    code = hermes_dream.main(["--model", "openai/m", "--logs", str(logs), "--output", str(out), *extra])
    return code, logs, out, json.loads((logs / "hermes-result.json").read_text())


def test_rounds_are_logged_as_they_happen(tmp_path, fake_hermes):
    code, logs, out, meta = run(tmp_path)
    assert code == 0 and meta["ok"] and not meta.get("partial")
    rounds = [json.loads(line) for line in (logs / "rounds.jsonl").read_text().splitlines()]
    assert rounds[0]["round"][0]["name"] == "read_file"
    assert (out / "skills" / "demo" / "SKILL.md").exists()


def test_deadline_exports_skills_written_so_far(tmp_path, fake_hermes, monkeypatch):
    monkeypatch.setattr(FakeAgent, "hang", True)
    code, logs, out, meta = run(tmp_path, "--deadline-sec", "0.5")
    assert code == 0 and meta["ok"] and meta["partial"]
    assert (out / "skills" / "demo" / "SKILL.md").exists()


def test_base_url_override(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert hermes_dream.provider_route("openai/m")["base_url"] == "https://api.openai.com/v1"
    monkeypatch.setenv("FM_HERMES_BASE_URL", "http://127.0.0.1:11434/v1")
    assert hermes_dream.provider_route("openai/m")["base_url"] == "http://127.0.0.1:11434/v1"


def test_memory_index_routes_to_skills_within_budget(tmp_path):
    root = tmp_path / "skills"
    names = []
    for i in range(12):
        folder = root / f"group/s{i}"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: s{i}\ndescription: \"{'when the task asks for X ' * 20}\"\n---\nbody\n")
        names.append(Path(f"group/s{i}"))
    index = hermes_dream.routing_index(root, names)
    entries = index.strip().split("\n§\n")
    assert len(entries) == 12
    assert all(f'skill_view("s{i}")' in entries[i] for i in range(12))
    assert len(index) <= hermes_dream.MEMORY_CHAR_LIMIT


@pytest.mark.parametrize("count", [1, 9, 16, 21, 60, 400])
def test_memory_index_never_exceeds_budget(tmp_path, count):
    root = tmp_path / "skills"
    names = []
    for i in range(count):
        folder = root / f"group/skill-number-{i}"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(f"---\nname: skill-number-{i}\ndescription: \"{'Calendar MCP tasks: events, ACLs. ' * 6}\"\n---\nbody\n")
        names.append(Path(f"group/skill-number-{i}"))
    index = hermes_dream.routing_index(root, names)
    assert 0 < len(index) <= hermes_dream.MEMORY_CHAR_LIMIT
    assert 'skill_view("skill-number-0")' in index
