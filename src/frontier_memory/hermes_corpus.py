"""Render a FrontierMemory corpus directory into one readable digest per record.

Reads every container format the v1.1 corpus uses (ATIF JSON, Codex JSONL,
Claude Code JSONL, user_message JSONL, opencode JSON) and writes, per record,
a Markdown digest holding every human turn in full (the request, maintainer
follow-ups, verifier feedback and the verdict), every agent text message, and
one line per tool call. Tool outputs are kept only as a short head, because
they dominate size and rarely carry the lesson. Also writes INDEX.md, which
groups records by the opening line of their request, with PASS/FAIL counts.

No text inside a human turn is changed, cut or reordered.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ENV_PREFIXES = ("<environment_context", "<permissions", "<user_instructions", "# AGENTS.md", "<skills_instructions",
                "<system-reminder", "<local-command", "<command-name", "Caveat:")
VERDICT_RE = re.compile(r"^#\s*Verifier result\s*\n+\s*(PASS|FAIL)\b", re.I)
TOOL_HEAD = 300
ASK_NAME_RE = re.compile(r"(ask_user|request_user_input|AskUserQuestion|ask_followup_question)$", re.I)
ASK_CALL_RE = re.compile(r"(ask_user|request_user_input|AskUserQuestion|ask_followup_question)\s*\(", re.I)
RUNNER_HEADER_RE = re.compile(r"^Script completed[^\n]*\n(Wall time[^\n]*\n)?(Output:\n)?", re.M)
PLACEHOLDER_RE = re.compile(r"^Script running with cell ID", re.I)
AGENT_MSG_CAP = 6000


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                if part.get("type") in ("text", "input_text", "output_text"):
                    out.append(part.get("text", ""))
        return "\n".join(x for x in out if x)
    if isinstance(content, dict):
        return content.get("text", "") or ""
    return str(content)


def is_ask(name, args) -> bool:
    """True when a tool call asks the user a question: a dedicated ask tool, or code that invokes one."""
    name = str(name or "")
    if ASK_NAME_RE.search(name.split("__")[-1]):
        return True
    return bool(ASK_CALL_RE.search(args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))


def answer_text(content) -> str:
    """The user's answer from an ask tool's output, without code-runner headers or a JSON wrapper. Returns ""
    when the output is only a still-running placeholder (the reply then arrives elsewhere)."""
    if isinstance(content, str) and content.lstrip().startswith("[{"):
        try:
            content = ast.literal_eval(content.strip())
        except (ValueError, SyntaxError):
            try:
                content = json.loads(content)
            except ValueError:
                pass
    parts = content if isinstance(content, list) else [content]
    texts = [p if isinstance(p, str) else text_of(p) for p in parts]
    body = "\n".join(t for t in texts if t)
    body = RUNNER_HEADER_RE.sub("", body).strip()
    seen, keep = set(), []
    for chunk in [c.strip() for c in body.split("\n\n") if c.strip()] or [body]:
        if chunk.startswith('{"result"'):
            try:
                chunk = str(json.loads(chunk).get("result", chunk)).strip()
            except ValueError:
                pass
        if chunk and chunk not in seen:
            seen.add(chunk)
            keep.append(chunk)
    out = "\n\n".join(keep).strip()
    return "" if PLACEHOLDER_RE.match(body) or not out else out


def ask_turns(call_text: str, content) -> list[dict]:
    answer = answer_text(content)
    if not answer:
        return [turn("ask", call_text), turn("toolout", text_of(content))]
    return [turn("ask", call_text), turn("human", answer, "Answer from the user, through the agent's ask tool")]


def is_env(text: str) -> bool:
    return text.lstrip().startswith(ENV_PREFIXES)


def turn(kind: str, text: str, label: str | None = None) -> dict:
    t = {"kind": kind, "text": text}
    if label:
        t["label"] = label
    return t


def parse_atif(d: dict) -> tuple[dict, list[dict]]:
    meta = {"agent": (d.get("agent") or {}).get("name"), "model": (d.get("agent") or {}).get("model_name")}
    turns = []
    for st in d.get("steps") or []:
        src = st.get("source")
        msg = text_of(st.get("message"))
        if src == "user":
            turns.append(turn("env" if is_env(msg) else "human", msg))
        elif src == "agent":
            if msg.strip():
                turns.append(turn("agent", msg))
            asks = {}
            for call in st.get("tool_calls") or []:
                text = f"{call.get('function_name')}: {json.dumps(call.get('arguments'), ensure_ascii=False)}"
                turns.append(turn("tool", text))
                if is_ask(call.get("function_name"), call.get("arguments")):
                    asks[call.get("tool_call_id")] = text
            obs = st.get("observation") or {}
            for res in obs.get("results") or []:
                cid = res.get("source_call_id")
                if cid in asks or (len(asks) == 1 and cid is None):
                    turns.extend(ask_turns(asks.get(cid) or next(iter(asks.values())), res.get("content")))
                else:
                    turns.append(turn("toolout", text_of(res.get("content"))))
    return meta, turns


def parse_opencode(d: dict) -> tuple[dict, list[dict]]:
    info = d.get("info") or {}
    meta = {"agent": "opencode", "model": (info.get("model") or {}).get("id")}
    turns = []
    for m in d.get("messages") or []:
        role = (m.get("info") or {}).get("role")
        for p in m.get("parts") or []:
            t = p.get("type")
            if t == "text":
                txt = p.get("text", "")
                if role == "user":
                    turns.append(turn("env" if is_env(txt) else "human", txt))
                elif txt.strip():
                    turns.append(turn("agent", txt))
            elif t == "tool":
                state = p.get("state") or {}
                text = f"{p.get('tool')}: {json.dumps(state.get('input'), ensure_ascii=False)}"
                turns.append(turn("tool", text))
                if is_ask(p.get("tool"), state.get("input")):
                    turns.extend(ask_turns(text, state.get("output")))
                else:
                    turns.append(turn("toolout", text_of(state.get("output"))))
    return meta, turns


def parse_codex(lines: list[dict]) -> tuple[dict, list[dict]]:
    meta = {"agent": "codex", "model": None}
    turns = []
    asks = {}
    for x in lines:
        p = x.get("payload") if isinstance(x.get("payload"), dict) else {}
        if x.get("type") == "turn_context":
            meta["model"] = p.get("model") or meta["model"]
        if x.get("type") != "response_item":
            continue
        pt = p.get("type")
        if pt == "message":
            txt = text_of(p.get("content"))
            role = p.get("role")
            if role == "user":
                turns.append(turn("env" if is_env(txt) else "human", txt))
            elif role == "assistant" and txt.strip():
                turns.append(turn("agent", txt))
        elif pt in ("function_call", "custom_tool_call", "local_shell_call"):
            args = p.get("arguments") or p.get("input") or p.get("action")
            text = f"{p.get('name') or pt}: {args}"
            turns.append(turn("tool", text))
            if is_ask(p.get("name"), args):
                asks[p.get("call_id")] = text
        elif pt in ("function_call_output", "custom_tool_call_output"):
            out = p.get("output")
            if p.get("call_id") in asks:
                turns.extend(ask_turns(asks[p.get("call_id")], out))
            else:
                turns.append(turn("toolout", out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)))
    return meta, turns


def parse_claude(lines: list[dict]) -> tuple[dict, list[dict]]:
    meta = {"agent": "claude-code", "model": None}
    turns = []
    asks = {}
    for x in lines:
        t = x.get("type")
        if t == "user_message":
            txt = x.get("text", "")
            turns.append(turn("env" if is_env(txt) else "human", txt))
            continue
        if t not in ("user", "assistant"):
            continue
        m = x.get("message") or {}
        c = m.get("content")
        if t == "assistant":
            meta["model"] = m.get("model") or meta["model"]
        if isinstance(c, str):
            turns.append(turn(("env" if is_env(c) else "human") if t == "user" else "agent", c))
            continue
        for part in c or []:
            pt = part.get("type")
            if pt == "text":
                txt = part.get("text", "")
                if t == "user":
                    turns.append(turn("env" if is_env(txt) else "human", txt))
                elif txt.strip():
                    turns.append(turn("agent", txt))
            elif pt == "tool_use":
                text = f"{part.get('name')}: {json.dumps(part.get('input'), ensure_ascii=False)}"
                turns.append(turn("tool", text))
                if is_ask(part.get("name"), part.get("input")):
                    asks[part.get("id")] = text
            elif pt == "tool_result":
                if part.get("tool_use_id") in asks:
                    turns.extend(ask_turns(asks[part.get("tool_use_id")], part.get("content")))
                else:
                    turns.append(turn("toolout", text_of(part.get("content"))))
    return meta, turns


def parse_usermsg(lines: list[dict]) -> tuple[dict, list[dict]]:
    meta = {"agent": "openhands-acp", "model": None}
    turns = []
    for x in lines:
        t = x.get("type")
        txt = x.get("text", "") if isinstance(x.get("text"), str) else ""
        if t == "user_message" or x.get("role") == "user":
            turns.append(turn("env" if is_env(txt) else "human", txt))
        elif t == "agent_message" and txt.strip():
            turns.append(turn("agent", txt))
        elif t == "tool_call":
            title = x.get("title") or ""
            turns.append(turn("tool", title))
            if is_ask(title.split(":")[0], title):
                turns.extend(ask_turns(title, x.get("content")))
            else:
                turns.append(turn("toolout", text_of(x.get("content"))))
    return meta, turns


def load(path: Path) -> tuple[str, dict, list[dict]]:
    if path.suffix == ".json":
        d = json.loads(path.read_text(encoding="utf-8"))
        if "messages" in d:
            return ("opencode", *parse_opencode(d))
        return ("atif", *parse_atif(d))
    lines = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    keys = set().union(*(x.keys() for x in lines[:5])) if lines else set()
    if "payload" in keys:
        return ("codex", *parse_codex(lines))
    if "operation" in keys or "sessionId" in keys:
        return ("claude", *parse_claude(lines))
    return ("user_message", *parse_usermsg(lines))


def drop_mirrored_answers(turns: list[dict]) -> list[dict]:
    """Some converted records hold the user's reply both as an ask-tool output and as a user step. Keep the
    user step, drop the tool copy (the question that preceded it stays)."""
    out = []
    for i, t in enumerate(turns):
        if t["kind"] == "human" and t.get("label", "").startswith("Answer from the user"):
            ans = " ".join(t["text"].split())
            later = [" ".join(u["text"].split()) for u in turns[i + 1:i + 6] if u["kind"] == "human" and not u.get("label")]
            if any(len(u) > 10 and (u in ans or ans in u) for u in later):
                continue
        out.append(t)
    return out


def label_humans(turns: list[dict]) -> tuple[str, list[dict]]:
    verdict = "UNKNOWN"
    humans = [t for t in turns if t["kind"] == "human"]
    seen_request = False
    for t in humans:
        m = VERDICT_RE.match(t["text"].strip())
        if m:
            t["label"] = "Verifier result"
            verdict = m.group(1).upper()
        elif t["text"].lstrip().lower().startswith("feedback for the next attempt"):
            t["label"] = "Verifier feedback"
        elif t.get("label"):
            pass
        elif not seen_request:
            t["label"] = "Request"
        else:
            t["label"] = "Follow-up from the user"
        seen_request = seen_request or t["label"] in ("Request", "Answer from the user, through the agent's ask tool")
    return verdict, humans


def family_key(request: str, common: Counter) -> str:
    """First request line longer than 15 characters that fewer than 15 records share (skips system boilerplate)."""
    lines = [ln.strip() for ln in request.splitlines() if len(ln.strip()) > 15]
    pick = next((ln for ln in lines if common[ln] < 15), lines[0] if lines else "")
    return re.sub(r"\s+", " ", pick)[:90]


def render(rid: str, fmt: str, meta: dict, turns: list[dict], common: Counter) -> tuple[str, dict]:
    turns = drop_mirrored_answers(turns)
    verdict, humans = label_humans(turns)
    request = next((t["text"] for t in humans if t.get("label") == "Request"), "")
    follow = [t for t in humans if t.get("label") in ("Follow-up from the user", "Answer from the user, through the agent's ask tool")]
    feedback = [t for t in humans if t.get("label") == "Verifier feedback"]
    agent_msgs = [t for t in turns if t["kind"] == "agent"]
    out = [f"# Record {rid}", "",
           f"- Outcome: **{verdict}**",
           f"- Source format: {fmt}; agent: {meta.get('agent')}; model: {meta.get('model')}",
           f"- Human turns: {len(humans)} (follow-ups from the user: {len(follow)}, verifier feedback: {len(feedback)})",
           f"- Tool calls: {sum(1 for t in turns if t['kind'] == 'tool')}", ""]
    out.append("## Human turns, in order and in full")
    out.append("")
    for i, t in enumerate(turns):
        if t["kind"] != "human":
            continue
        if t["label"].startswith("Answer from the user") and i > 0 and turns[i - 1]["kind"] == "ask":
            q = turns[i - 1]["text"].strip()
            out += [f"### Agent asked (tool call, first 1500 characters)", "", q[:1500], ""]
        out += [f"### {t['label']}", "", t["text"].rstrip(), ""]
    if agent_msgs:
        last = agent_msgs[-1]["text"]
        out += ["## Agent's final message", "", last[:AGENT_MSG_CAP].rstrip() + (" [cut]" if len(last) > AGENT_MSG_CAP else ""), ""]
    out += ["## Full timeline", "",
            "Human turns are marked >>>. Agent messages are capped at "
            f"{AGENT_MSG_CAP} characters, tool outputs at {TOOL_HEAD}.", ""]
    for t in turns:
        k, txt = t["kind"], t["text"]
        if k == "human":
            out.append(f">>> {t.get('label', 'Human')}: {txt.strip()}")
        elif k == "agent":
            out.append(f"AGENT: {txt.strip()[:AGENT_MSG_CAP]}")
        elif k in ("tool", "ask"):
            out.append(f"  CALL {txt.strip()[:400]}")
        elif k == "toolout":
            s = txt.strip().replace("\n", " ")
            out.append(f"    -> {s[:TOOL_HEAD]}{' ...' if len(s) > TOOL_HEAD else ''}")
        out.append("")
    info = {"id": rid, "format": fmt, "verdict": verdict, "family": family_key(request, common),
            "ask_answers_only_in_tools": sum(1 for t in humans if t["label"].startswith("Answer from the user")),
            "follow_ups": len(follow), "feedback": len(feedback), "human_texts": [t["text"] for t in humans]}
    return "\n".join(out), info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty; choose a new output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "records").mkdir(exist_ok=True)
    families: dict[str, list[dict]] = defaultdict(list)
    stats = defaultdict(int)
    loaded = [(p, *load(p)) for p in sorted(a.inputs.iterdir()) if p.suffix in (".json", ".jsonl")]
    common: Counter = Counter()
    for _, _, _, turns in loaded:
        req = next((t["text"] for t in turns if t["kind"] == "human"), "")
        common.update({ln.strip() for ln in req.splitlines() if ln.strip()})
    for path, fmt, meta, turns in loaded:
        doc, info = render(path.stem, fmt, meta, turns, common)
        (a.out / "records" / f"{path.stem}.md").write_text(doc, encoding="utf-8")
        families[info["family"]].append(info)
        stats[fmt] += 1
        stats["verdict_" + info["verdict"]] += 1
        stats["with_follow_ups"] += info["follow_ups"] > 0
        stats["with_feedback"] += info["feedback"] > 0
        stats["records_with_answers_only_in_tool_output"] += info["ask_answers_only_in_tools"] > 0
        stats["answers_only_in_tool_output"] += info["ask_answers_only_in_tools"]
    lines = ["# Corpus index", "",
             "Each record is one earlier agent attempt. Records are grouped by the first line of their request, "
             "so one group is usually one task or task variant. Each record's digest under `records/` holds "
             "every human turn in full: the request, the user's follow-ups (where maintainers state conventions), "
             "verifier feedback and the verdict.", "",
             "| Group | Records | PASS | FAIL | With follow-ups | With feedback | Record ids |",
             "|---|---|---|---|---|---|---|"]
    for fam, recs in sorted(families.items(), key=lambda kv: -len(kv[1])):
        p = sum(r["verdict"] == "PASS" for r in recs)
        f = sum(r["verdict"] == "FAIL" for r in recs)
        fu = sum(r["follow_ups"] > 0 for r in recs)
        fb = sum(r["feedback"] > 0 for r in recs)
        ids = ", ".join(r["id"] + ("+" if r["verdict"] == "PASS" else "") for r in recs)
        name = fam.replace("|", "/") or "(empty request)"
        lines.append(f"| {name} | {len(recs)} | {p} | {f} | {fu} | {fb} | {ids} |")
    lines += ["", "A `+` after an id marks a passing record."]
    (a.out / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = {"stats": dict(stats), "groups": len(families),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((a.out / "records").iterdir())}}
    (a.out / "render-manifest.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (a.out / "human-turns.json").write_text(json.dumps({r["id"]: r["human_texts"] for recs in families.values() for r in recs}), encoding="utf-8")
    print(json.dumps(dict(stats)), "groups", len(families))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
