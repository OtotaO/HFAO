"""OpenAI Agents SDK: a triage agent hands off to a specialist.

    pip install -r requirements.txt
    export OPENAI_API_KEY=sk-...
    python app.py "I was charged twice for my subscription."

``hfao.init()`` auto-instruments the SDK when
``openinference-instrumentation-openai-agents`` is installed, and
``HFAOTracingProcessor`` re-emits the SDK's own HandoffSpan / GuardrailSpan /
FunctionSpan / GenerationSpan tree as OTel spans (SPEC §12.2).

Needs a real OpenAI key. Without the SDK or a key it exits with a message; it
never prints a made-up answer.
"""

from __future__ import annotations

import os
import sys

import hfao
from hfao.instrumentations import openai_agents_extra

try:
    from agents import Agent, Runner, set_trace_processors
except ImportError as exc:
    sys.exit(
        f"error: {exc}.\n"
        "This example needs the OpenAI Agents SDK:\n"
        "    pip install -r examples/openai-agents-handoff/requirements.txt"
    )

if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("error: OPENAI_API_KEY is not set. The OpenAI Agents SDK calls the OpenAI API.")

DEFAULT_MESSAGE = "I was charged twice for my subscription."


def main() -> None:
    message = " ".join(sys.argv[1:]) or DEFAULT_MESSAGE

    ctx = hfao.init(project="openai-agents-handoff")
    set_trace_processors([openai_agents_extra.HFAOTracingProcessor()])

    billing = Agent(
        name="Billing",
        handoff_description="Handles charges, refunds, invoices and subscriptions.",
        instructions="You are the billing specialist. Resolve the issue in two sentences.",
    )
    support = Agent(
        name="Support",
        handoff_description="Handles bugs, errors and how-to questions.",
        instructions="You are the technical support specialist. Answer in two sentences.",
    )
    triage = Agent(
        name="Triage",
        instructions=(
            "Route the user to the right specialist. Hand off to Billing for anything "
            "about money, and to Support for anything technical. Do not answer yourself."
        ),
        handoffs=[billing, support],
    )

    with hfao.session(user_id="alice"):
        result = Runner.run_sync(triage, message)
    print(f"answered by: {result.last_agent.name}")
    print(result.final_output)
    ctx.tracer_provider.force_flush()


if __name__ == "__main__":
    main()
