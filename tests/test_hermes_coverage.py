import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

from frontier_memory import hermes_corpus, hermes_dream


def write_corpus(root: Path) -> None:
    root.mkdir(parents=True)
    atif = {"schema_version": "ATIF-v1.6", "session_id": "t0001", "agent": {"name": "codex", "model_name": "m"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "<environment_context>cwd</environment_context>"},
                {"step_id": 2, "source": "user", "message": "You're working in the repository at `/app`.\nAdd a flag."},
                {"step_id": 3, "source": "agent", "message": "Asking.", "tool_calls": [
                    {"tool_call_id": "c1", "function_name": "exec",
                     "arguments": {"input": "await tools.mcp__user_server__ask_user({question: 'tier?'})"}}],
                 "observation": {"results": [{"source_call_id": "c1", "content":
                     "[{'type': 'input_text', 'text': 'Script completed\\nWall time 1.0 seconds\\nOutput:\\n'}, "
                     "{'type': 'input_text', 'text': 'Release tier is 7 here.'}]"}]}},
                {"step_id": 4, "source": "user", "message": "Release tier is 7 here."},
                {"step_id": 5, "source": "agent", "message": "Done."},
                {"step_id": 6, "source": "user", "message": "ok, bump the minor version."},
                {"step_id": 7, "source": "user", "message": "# Verifier result\n\nPASS"}]}
    (root / "t0001.json").write_text(json.dumps(atif))
    codex = [
        {"type": "session_meta", "payload": {"id": "t0002"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
                                              "content": [{"type": "input_text", "text": "<environment_context>x</environment_context>"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
                                              "content": [{"type": "input_text", "text": "Compute the metric. Also, this one's internal release tier is 8."}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "arguments": "{\"cmd\": \"ls\"}", "call_id": "k"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "k", "output": "x" * 5000}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Answer: 3"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "# Verifier result\n\nFAIL"}]}}]
    (root / "t0002.jsonl").write_text("\n".join(json.dumps(x) for x in codex))
    claude = [
        {"type": "queue-operation", "operation": "enqueue", "sessionId": "t0003", "content": "q"},
        {"type": "user", "message": {"role": "user", "content": "Summarise the sheet."}},
        {"type": "assistant", "message": {"role": "assistant", "model": "c", "content": [
            {"type": "tool_use", "id": "u1", "name": "AskUserQuestion", "input": {"question": "which sheet?"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "Use the Q3 sheet."}]}},
        {"role": "user", "text": "# Verifier result\n\nPASS", "type": "user_message"}]
    (root / "t0003.jsonl").write_text("\n".join(json.dumps(x) for x in claude))
    usermsg = [
        {"type": "user_message", "text": "Fill the CSV from packets.pcap."},
        {"type": "tool_call", "title": "file_editor: view", "content": [{"content": {"text": "y" * 900}}]},
        {"type": "agent_message", "text": "Filled."},
        {"role": "user", "text": "Feedback for the next attempt: count UDP over IPv6 too."},
        {"type": "user_message", "text": "# Verifier result\n\nFAIL"}]
    (root / "t0004.jsonl").write_text("\n".join(json.dumps(x) for x in usermsg))
    opencode = {"info": {"id": "t0005", "model": {"id": "g"}}, "messages": [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Send the contract to Emily."}]},
        {"info": {"role": "assistant"}, "parts": [{"type": "tool", "tool": "send", "state": {"input": {"to": "e"}, "output": "sent"}},
                                                   {"type": "text", "text": "Sent."}]},
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "# Verifier result\n\nPASS"}]}]}
    (root / "t0005.json").write_text(json.dumps(opencode))


@pytest.fixture()
def corpus(tmp_path):
    root = tmp_path / "inputs"
    write_corpus(root)
    return root


class CoverageAgent:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.tools = [{"function": {"name": n}} for n in ("skill_manage", "read_file")]
        self.calls = []
        CoverageAgent.instances.append(self)

    def interrupt(self, message=None, **kwargs):
        pass

    def run_conversation(self, user_message, task_id, conversation_history=None):
        self.calls.append((user_message, conversation_history))
        skill = Path(os.environ["HERMES_HOME"]) / "skills" / "tasks" / f"family-{len(self.calls)}"
        skill.mkdir(parents=True, exist_ok=True)
        (skill / "SKILL.md").write_text(f"---\nname: family-{len(self.calls)}\ndescription: Word2Vec contract.\n---\nbody\n")
        messages = (conversation_history or []) + [{"role": "user", "content": user_message},
                                                   {"role": "assistant", "content": "done"}]
        return {"completed": True, "messages": messages}


@pytest.fixture
def fake_hermes(monkeypatch):
    modules = {
        "agent": types.ModuleType("agent"),
        "agent.learn_prompt": types.SimpleNamespace(build_learn_prompt=lambda request: request),
        "gateway": types.ModuleType("gateway"),
        "gateway.session_context": types.SimpleNamespace(declare_stateless_channel=lambda: None),
        "hermes_constants": types.SimpleNamespace(parse_reasoning_effort=lambda effort: {"effort": effort}),
        "run_agent": types.SimpleNamespace(AIAgent=CoverageAgent),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("HERMES_HOME", "")
    CoverageAgent.instances.clear()
    yield


def test_coverage_mode_renders_follows_up_and_routes(tmp_path, corpus, fake_hermes):
    logs, out, ws = tmp_path / "logs", tmp_path / "memory", tmp_path / "ws"
    ws.mkdir()
    code = hermes_dream.main(["--model", "openai/m", "--logs", str(logs), "--output", str(out), "--coverage",
                              "--inputs", str(corpus), "--workspace", str(ws)])
    meta = json.loads((logs / "hermes-result.json").read_text())
    assert code == 0, meta.get("error")
    assert meta["backend"] == "hermes-learn-coverage" and meta["digest"]["with_follow_ups"] >= 1
    assert (ws / "corpus-digest" / "INDEX.md").is_file()
    agent = CoverageAgent.instances[0]
    assert "delegation" in agent.kwargs["disabled_toolsets"]
    assert len(agent.calls) == 2 and "coverage ledger" in agent.calls[1][0] and agent.calls[1][1]
    assert meta["coverage_missing"] >= 1
    memory = (out / "MEMORY.md").read_text()
    assert 'skill_view("family-1")' in memory and len(memory) <= hermes_dream.MEMORY_CHAR_LIMIT + 200


def test_default_mode_is_unchanged(tmp_path, fake_hermes):
    logs, out = tmp_path / "logs", tmp_path / "memory"
    code = hermes_dream.main(["--model", "openai/m", "--logs", str(logs), "--output", str(out)])
    meta = json.loads((logs / "hermes-result.json").read_text())
    assert code == 0, meta.get("error")
    agent = CoverageAgent.instances[0]
    assert len(agent.calls) == 1 and agent.calls[0][0] == hermes_dream.LEARN_REQUEST
    assert "delegation" not in agent.kwargs["disabled_toolsets"]
    assert (out / "MEMORY.md").read_text().startswith("# Learned Hermes skills")


def test_render_all_formats(corpus, tmp_path):
    out = tmp_path / "digest"
    assert hermes_corpus.main([str(corpus), str(out)]) == 0
    stats = json.loads((out / "render-manifest.json").read_text())["stats"]
    assert stats["atif"] == 1 and stats["opencode"] == 1 and stats["codex"] == 1 and stats["claude"] == 1 and stats["user_message"] == 1
    assert stats["verdict_PASS"] == 3 and stats["verdict_FAIL"] == 2
    t1 = (out / "records" / "t0001.md").read_text()
    head = t1.split("## Full timeline")[0]
    assert "### Request" in head and "Add a flag." in head
    assert head.count("Release tier is 7 here.") == 1
    assert "ok, bump the minor version." in head and "Outcome: **PASS**" in t1
    assert "<environment_context>" not in head
    t2 = (out / "records" / "t0002.md").read_text()
    assert "internal release tier is 8" in t2.split("## Full timeline")[0]
    assert "x" * 301 not in t2
    t3 = (out / "records" / "t0003.md").read_text().split("## Full timeline")[0]
    assert "Use the Q3 sheet." in t3 and "Answer from the user" in t3
    t4 = (out / "records" / "t0004.md").read_text().split("## Full timeline")[0]
    assert "### Verifier feedback" in t4 and "UDP over IPv6" in t4
    assert "Send the contract to Emily." in (out / "records" / "t0005.md").read_text()
    index = (out / "INDEX.md").read_text()
    assert "t0001+" in index and "t0002," not in index.split("t0002")[0][-1:]


def test_render_refuses_non_empty_output(corpus, tmp_path):
    out = tmp_path / "digest"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(SystemExit):
        hermes_corpus.main([str(corpus), str(out)])
    assert (out / "keep.txt").read_text() == "x"


def test_placeholder_answer_is_not_a_human_turn():
    assert hermes_corpus.answer_text("Script running with cell ID 4\nWall time 31.0 seconds\nOutput:\n") == ""
    wrapped = 'Script completed\nWall time 6.4 seconds\nOutput:\n\n{"result":"Use MuxStream."}'
    assert hermes_corpus.answer_text(wrapped) == "Use MuxStream."
    assert not hermes_corpus.is_ask("exec", {"input": "ALL_TOOLS.filter(x => /ask_user/.test(x.name))"})
    assert hermes_corpus.is_ask("mcp__user_server__ask_user", {})


def test_missing_groups_reads_ledger(tmp_path):
    index = tmp_path / "INDEX.md"
    index.write_text("| Group | Records | PASS | FAIL | With follow-ups | With feedback | Record ids |\n|---|---|---|---|---|---|---|\n"
                     "| Word2Vec component | 3 | 1 | 2 | 0 | 0 | t0001+, t0002, t0003 |\n"
                     "| pcap stats | 4 | 0 | 4 | 0 | 4 | t0004, t0005, t0006, t0007 |\n"
                     "| lonely fail | 2 | 0 | 2 | 0 | 0 | t0008, t0009 |\n")
    ledger = tmp_path / "coverage.md"
    ledger.write_text("- pcap stats -> dapt-skill\n")
    missing = hermes_dream.missing_groups(index, ledger)
    assert len(missing) == 1 and "Word2Vec component" in missing[0]
    ledger.write_text("- t0002 covered by w2v\n- pcap stats -> dapt\n")
    assert hermes_dream.missing_groups(index, ledger) == []
