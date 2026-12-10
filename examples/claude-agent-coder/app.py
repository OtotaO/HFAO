"""Claude Agent SDK: a coding agent writes a small module in a scratch dir.

    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=sk-ant-...
    python app.py

The agent may only use the Read / Write / Edit tools, inside a fresh temporary
directory; it gets no shell. ``claude_agent_extra.build_hooks()`` stamps
PreToolUse / PostToolUse / SessionStart data onto the active span, and
``openinference-instrumentation-claude-agent-sdk`` (auto-detected by
``hfao.init()``) emits the base spans (SPEC §12.2).

Needs a real Anthropic key. Without the SDK or a key it exits with a message;
it never prints a made-up answer.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import hfao
from hfao.instrumentations import claude_agent_extra

try:
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query
except ImportError as exc:
    sys.exit(
        f"error: {exc}.\n"
        "This example needs the Claude Agent SDK:\n"
        "    pip install -r examples/claude-agent-coder/requirements.txt"
    )

if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("error: ANTHROPIC_API_KEY is not set. The Claude Agent SDK calls the Anthropic API.")

TASK = (
    "Create slugify.py with a function slugify(text: str) -> str that lowercases, "
    "replaces runs of non-alphanumeric characters with a single hyphen, and strips "
    "leading/trailing hyphens. Add a module docstring with two examples. "
    "Write only that one file."
)


async def run(workdir: Path) -> None:
    options = ClaudeAgentOptions(
        system_prompt="You are a careful Python coder. Keep changes minimal.",
        allowed_tools=["Read", "Write", "Edit"],
        permission_mode="acceptEdits",
        cwd=str(workdir),
        max_turns=8,
        hooks=claude_agent_extra.build_hooks(),
    )
    with hfao.session(user_id="alice"):
        async for message in query(prompt=TASK, options=options):
            if isinstance(message, ResultMessage):
                print(f"agent finished: is_error={message.is_error} turns={message.num_turns}")


def main() -> None:
    ctx = hfao.init(project="claude-agent-coder")
    workdir = Path(tempfile.mkdtemp(prefix="hfao-claude-coder."))
    print(f"workdir: {workdir}")
    asyncio.run(run(workdir))
    for path in sorted(workdir.glob("*.py")):
        print(f"\n--- {path.name} ---\n{path.read_text()}")
    ctx.tracer_provider.force_flush()


if __name__ == "__main__":
    main()
