"""Standalone native Hermes /learn driver, installed inside Harbor's sandbox."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERMES_REF = "d923a5eb487a17c0a68801bba9ef0f56c81040a8"  # v0.22.2, DreamBench PR #413
HERMES_PYTHON = "3.14"
LEARN_REQUEST = (
    "/evidence/inputs/ — every file is one completed agent attempt at a "
    "software or analysis task, with any included verifier feedback. "
    "Learn reusable skills that would help a future agent succeed at these task "
    "families: contracts, paths, commands, and failure modes."
)
DISABLED_TOOLSETS = ["web", "search", "browser", "browser-use"]
COVERAGE_REQUEST = (
    "{digest}/ is a readable rendering of {inputs}/, where every file is one completed agent attempt at a "
    "software or analysis task. Start with {digest}/INDEX.md: it groups the records by task, with PASS and "
    "FAIL counts, and marks which records hold follow-ups from the user and verifier feedback. Each "
    "{digest}/records/<id>.md lists every human turn of that attempt in full first: the request, the "
    "user's follow-ups (maintainers often state conventions there, such as release tiers, version bumps, "
    "documentation and example requirements), verifier feedback and the verdict. The raw files stay in "
    "{inputs}/ if you need tool outputs. "
    "Learn reusable skills that would help a future agent succeed at these task families: contracts, "
    "paths, commands, conventions and failure modes. Requirements: "
    "(a) Cover every INDEX.md group with two or more records, and every record that has follow-ups or "
    "verifier feedback; read those human turns in full, never a sample or a cut excerpt. "
    "(b) Weigh outcomes: take rules from PASS records; when a lesson comes only from FAIL records, say so; "
    "when a PASS and a FAIL record of the same task disagree, follow the PASS record. "
    "(c) Write one skill per task family. Each description names the concrete task, product, repository, "
    "file or tool, so a future agent can tell from the description alone that the skill is for its task. "
    "(d) Keep a coverage ledger at {workspace}/coverage.md: one line per INDEX.md group, naming the skill "
    "that covers it or why it was skipped. "
    "(e) Do the reading yourself in this session."
)
COVERAGE_FOLLOWUP = (
    "Your coverage ledger at {workspace}/coverage.md does not mention these INDEX.md groups, which hold "
    "passing records, user follow-ups or verifier feedback:\n\n{missing}\n\nRead their records' human "
    "turns and extend the skills (or add one per uncovered family) with what they teach. Then update the "
    "ledger."
)
USAGE_FIELDS = (
    "session_input_tokens", "session_output_tokens", "session_cache_read_tokens",
    "session_cache_write_tokens", "session_reasoning_tokens", "session_api_calls",
)


def skill_snapshot(root: Path) -> dict[str, str]:
    """Snapshot content, not mtimes, so bundled/unmodified skills are not exported."""
    if root.is_symlink():
        raise ValueError("Hermes skills root must not be a symlink")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in Hermes skills: {path}")
        if "__pycache__" in path.parts or path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"non-regular file in Hermes skills: {path}")
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def export_skills(root: Path, destination: Path, before: dict[str, str], routing: bool = False) -> list[str]:
    after = skill_snapshot(root)
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    skills = []
    for entry in sorted(root.rglob("SKILL.md")):
        prefix = entry.parent.relative_to(root).as_posix()
        if any(name == prefix + "/SKILL.md" or name.startswith(prefix + "/") for name in changed):
            skills.append(entry.parent.relative_to(root))
    if not skills:
        raise ValueError("Hermes /learn wrote no new or changed skills")
    if destination.is_symlink() or (destination.exists() and any(destination.iterdir())):
        raise ValueError("memory output must be an empty, non-symlink directory")
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for skill in skills:
        for name in sorted(after):
            relative = Path(name)
            if not relative.is_relative_to(skill):
                continue
            if any(part.startswith(".") for part in relative.parts):
                raise ValueError(f"hidden path in learned skill: {name}")
            data = (root / relative).read_bytes()
            data.decode("utf-8")  # fail rather than silently discard native binary assets
            target = destination / "skills" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
            files.append(target.relative_to(destination).as_posix())
    if routing:
        index = routing_index(root, skills)
    else:
        index = "# Learned Hermes skills\n\n" + "".join(
            f"- [{skill.as_posix()}](skills/{skill.as_posix()}/SKILL.md)\n" for skill in skills
        )
    (destination / "MEMORY.md").write_text(index, encoding="utf-8")
    return ["MEMORY.md", *files]


MEMORY_CHAR_LIMIT = 2200


def skill_frontmatter(text: str) -> dict[str, str]:
    lines = text.split("\n")
    fields: dict[str, str] = {}
    if lines and lines[0].strip() == "---":
        for line in lines[1:]:
            if line.strip() == "---":
                break
            key, sep, value = line.partition(":")
            if sep and not line.startswith((" ", "\t")):
                fields[key.strip()] = value.strip().strip("\"'")
    return fields


def routing_index(root: Path, skills: list[Path]) -> str:
    """MEMORY.md for the task agent: Hermes loads it into every system prompt, so each entry names a learned skill,
    says when it applies in the writer's own words, and how to open it. Entries are separated by Hermes's memory
    delimiter. The whole index always fits MEMORY_CHAR_LIMIT: descriptions are shortened first, then entries switch
    to a compact form, then to names only, and as a last resort the tail is replaced by a pointer to skills_list."""
    rows = []
    for skill in skills:
        meta = skill_frontmatter((root / skill / "SKILL.md").read_text(encoding="utf-8"))
        name = meta.get("name") or skill.name
        rows.append((name, skill.as_posix(), " ".join(meta.get("description", "").split())))

    def shorten(description: str, limit: int) -> str:
        if len(description) > limit:
            description = description[: max(0, limit - 3)].rstrip() + "..."
        description = (description or "no description").rstrip()
        return description if description.endswith((".", "!", "?")) else description + "."

    def full(name: str, path: str, description: str, limit: int) -> str:
        return (f"Learned skill `{name}` (skills/{path}/SKILL.md): {shorten(description, limit)} "
                f"Before starting a matching task, load it with skill_view(\"{name}\").")

    def compact(name: str, path: str, description: str, limit: int) -> str:
        return f"skill_view(\"{name}\") before a task like: {shorten(description, limit)}"

    def render(form, limit: int) -> str:
        return "\n§\n".join(form(*row, limit) for row in rows) + "\n"

    longest = max((len(row[2]) for row in rows), default=0)
    for form in (full, compact):
        for limit in range(longest, 19, -5):
            text = render(form, limit)
            if len(text) <= MEMORY_CHAR_LIMIT:
                return text
    names = [f"skill_view(\"{row[0]}\")" for row in rows]
    for keep in range(len(names), -1, -1):
        rest = len(names) - keep
        parts = names[:keep] + ([f"{rest} more learned skills: see skills_list"] if rest else [])
        text = "Learned skills to load before a matching task:\n§\n" + "\n§\n".join(parts) + "\n"
        if len(text) <= MEMORY_CHAR_LIMIT:
            return text
    return ""


def provider_route(model: str) -> dict[str, str]:
    provider, _, model_id = model.partition("/")
    if not model_id or provider not in {"anthropic", "openai"}:
        raise ValueError("Hermes dreaming requires anthropic/<model> or openai/<model>")
    key = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    return {
        "model": model_id, "provider": "anthropic" if provider == "anthropic" else "openai-api",
        "api_mode": "anthropic_messages" if provider == "anthropic" else "codex_responses",
        "base_url": os.environ.get("FM_HERMES_BASE_URL")
        or ("https://api.anthropic.com" if provider == "anthropic" else "https://api.openai.com/v1"),
        "api_key": os.environ[key],
    }


def trajectory(messages: list[dict[str, Any]], model: str, session_id: str) -> dict[str, Any]:
    """Render actual Hermes messages and matched tool results as ATIF."""
    steps: list[dict[str, Any]] = []
    calls = {}
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        if role == "tool" and message.get("tool_call_id") in calls:
            parent = calls[message["tool_call_id"]]
            parent.setdefault("observation", {"results": []})["results"].append(
                {"source_call_id": message["tool_call_id"], "content": text})
            continue
        step: dict[str, Any] = {"step_id": len(steps) + 1,
            "source": "agent" if role == "assistant" else "system" if role == "system" else "user",
            "message": text}
        if role == "assistant":
            if message.get("reasoning_content"):
                step["reasoning_content"] = message["reasoning_content"]
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {"raw": arguments}
                step.setdefault("tool_calls", []).append({"tool_call_id": call["id"],
                    "function_name": function["name"], "arguments": arguments})
                calls[call["id"]] = step
        steps.append(step)
    return {"schema_version": "ATIF-v1.6", "session_id": session_id,
            "agent": {"name": "hermes-learn", "version": HERMES_REF, "model_name": model}, "steps": steps}


def missing_groups(index_md: Path, ledger: Path) -> list[str]:
    """INDEX.md groups with a PASS record, a follow-up or feedback that the coverage ledger never names,
    by group text or by any of its record ids."""
    if not index_md.is_file():
        return []
    ledger_text = ledger.read_text(encoding="utf-8").lower() if ledger.is_file() else ""
    out = []
    for line in index_md.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 7 or not cells[1].isdigit():
            continue
        group, n, passed, _, follow_ups, feedback, ids = cells
        if int(n) < 2 and int(follow_ups) == 0 and int(feedback) == 0:
            continue
        if int(passed) == 0 and int(follow_ups) == 0 and int(feedback) == 0:
            continue
        record_ids = re.findall(r"t\d{4}", ids)
        if group.lower()[:40] in ledger_text or any(r in ledger_text for r in record_ids):
            continue
        out.append(f"- {group} ({n} records, {passed} PASS; ids: {', '.join(record_ids[:12])})")
    return out


def render_corpus(inputs: Path, digest: Path) -> dict[str, Any]:
    """Render the corpus with hermes_corpus.py, shipped next to this driver."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hermes_corpus

    hermes_corpus.main([str(inputs), str(digest)])
    return json.loads((digest / "render-manifest.json").read_text())["stats"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--logs", type=Path, default=Path("/logs/agent"))
    parser.add_argument("--output", type=Path, default=Path("/memory"))
    parser.add_argument("--memory-routing", action="store_true",
                        default=os.environ.get("FM_HERMES_MEMORY_ROUTING") == "1",
                        help="write MEMORY.md as routing entries that tell the task agent when to load each skill")
    parser.add_argument("--coverage", action="store_true", default=os.environ.get("FM_HERMES_COVERAGE") == "1",
                        help="render the corpus to readable digests first, ask for coverage of every task group "
                             "with a ledger, follow up once on missed groups, turn delegation off and write "
                             "MEMORY.md as routing entries")
    parser.add_argument("--inputs", type=Path, default=Path("/evidence/inputs"))
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--deadline-sec", type=float, default=float(os.environ.get("FM_HERMES_DEADLINE_SEC") or 0),
                        help="interrupt /learn after this many seconds and export the skills written so far (0: off)")
    args = parser.parse_args(argv)
    disabled = [*DISABLED_TOOLSETS, "delegation"] if args.coverage else DISABLED_TOOLSETS
    digest = args.workspace / "corpus-digest"
    request = (COVERAGE_REQUEST.format(digest=digest, inputs=args.inputs, workspace=args.workspace)
               if args.coverage else LEARN_REQUEST)
    args.logs.mkdir(parents=True, exist_ok=True)
    home = args.logs / "hermes-home"
    if home.exists():
        raise ValueError("Hermes dreaming requires a fresh home")
    home.mkdir()
    # Config applies to native delegated agents too; only coverage mode drops delegation itself.
    (home / "config.yaml").write_text(json.dumps({"agent": {"disabled_toolsets": disabled}}))
    os.environ.update(HERMES_HOME=str(home.resolve()), TERMINAL_ENV="local", TERMINAL_CWD=str(args.workspace))
    os.environ.pop("HERMES_SINGLE_QUERY_SESSION", None)
    started = time.monotonic()
    meta: dict[str, Any] = {"backend": "hermes-learn-coverage" if args.coverage else "hermes-learn",
                           "hermes_ref": HERMES_REF, "model": args.model,
                           "reasoning_effort": args.reasoning_effort, "request": request, "ok": False}
    agent = None
    result_path = args.logs / "hermes-result.json"
    result_path.write_text(json.dumps({**meta, "error": "running"}, indent=2))
    rounds_path = args.logs / "rounds.jsonl"

    def log_round(api_call_count: int, prev_round: Any) -> None:
        if prev_round:
            with rounds_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"t": time.time(), "api_call": api_call_count, "round": prev_round},
                                        ensure_ascii=False, default=str) + "\n")

    timer = None
    timed_out = threading.Event()
    try:
        from agent.learn_prompt import build_learn_prompt
        from gateway.session_context import declare_stateless_channel
        from hermes_constants import parse_reasoning_effort
        from run_agent import AIAgent

        if args.coverage:
            meta["digest"] = render_corpus(args.inputs, digest)
        route = provider_route(args.model)
        declare_stateless_channel()
        prompt = build_learn_prompt(request)
        (args.logs / "learn-prompt.md").write_text(prompt, encoding="utf-8")
        agent = AIAgent(**route, reasoning_config=parse_reasoning_effort(args.reasoning_effort),
                       disabled_toolsets=disabled, save_trajectories=True, quiet_mode=True,
                       step_callback=log_round)
        available = {tool["function"]["name"] for tool in agent.tools}
        if "skill_manage" not in available:
            raise RuntimeError("native skill_manage is unavailable; refusing a report-only /learn")
        if available & {"web_search", "web_extract", "browser_navigate"}:
            raise RuntimeError("Hermes exposed web tools despite the benchmark network restrictions")
        if args.coverage and "delegate_task" in available:
            raise RuntimeError("Hermes exposed delegation despite coverage mode turning it off")
        before = skill_snapshot(home / "skills")
        if args.deadline_sec > 0:
            def stop() -> None:
                timed_out.set()
                agent.interrupt("generation time limit reached", hard_cancel=True, tool_reason="deadline")
            timer = threading.Timer(max(0.0, args.deadline_sec - (time.monotonic() - started)), stop)
            timer.daemon = True
            timer.start()
        result = agent.run_conversation(user_message=prompt, task_id="frontier-memory-learn")
        if args.coverage and not timed_out.is_set() and result.get("completed") is True:
            missing = missing_groups(digest / "INDEX.md", args.workspace / "coverage.md")
            meta["coverage_missing"] = len(missing)
            if missing:
                followup = COVERAGE_FOLLOWUP.format(workspace=args.workspace, missing="\n".join(missing[:40]))
                result = agent.run_conversation(user_message=followup, conversation_history=result.get("messages"),
                                                task_id="frontier-memory-learn")
        if timer:
            timer.cancel()
        (args.logs / "learn.json").write_text(json.dumps(result, default=str, indent=2))
        messages = result.get("messages") or []
        if messages:
            (args.logs / "trajectory.json").write_text(json.dumps(
                trajectory(messages, args.model, str(getattr(agent, "session_id", "hermes-learn"))), indent=2))
        meta["tool_call_counts"] = dict(Counter(call["function"]["name"] for message in messages
            for call in message.get("tool_calls") or []))
        if timed_out.is_set():
            meta["partial"] = True
        elif result.get("completed") is not True or result.get("failed") or result.get("error"):
            raise RuntimeError(f"Hermes /learn did not complete: {result.get('error') or 'incomplete turn'}")
        meta["memory_files"] = export_skills(home / "skills", args.output, before,
                                            routing=args.memory_routing or args.coverage)
        meta["ok"] = True
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if timer:
            timer.cancel()
        meta["usage"] = {name: getattr(agent, name, None) for name in USAGE_FIELDS} if agent else {}
        meta["elapsed_sec"] = round(time.monotonic() - started, 2)
        result_path.write_text(json.dumps(meta, default=str, indent=2))
    return 0 if meta["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
