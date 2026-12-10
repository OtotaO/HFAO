"""CrewAI research team: a researcher hands findings to a writer.

    pip install -r requirements.txt
    export OPENAI_API_KEY=sk-...
    python app.py "why do transformers use positional encodings?"

CrewAI is a Tier 2 integration (SPEC §16 Q-12): HFAO has no CrewAI-specific
code. The community ``openinference-instrumentation-crewai`` instrumentor
emits OpenInference spans and HFAO's generic normalizer ingests them. CrewAI
has no resume-from-checkpoint API, so counterfactual replay is unsupported
and causal edges for these traces carry ``replay_supported=False`` (§12.2).

Needs a real LLM key. Without CrewAI or a key it exits with a message; it
never prints a made-up answer.
"""

from __future__ import annotations

import os
import sys

import hfao

try:
    from crewai import Agent, Crew, Process, Task
    from openinference.instrumentation.crewai import CrewAIInstrumentor
except ImportError as exc:
    sys.exit(
        f"error: {exc}.\n"
        "This example needs CrewAI and its OpenInference instrumentor:\n"
        "    pip install -r examples/crewai-research-team/requirements.txt"
    )

if not os.environ.get("OPENAI_API_KEY"):
    sys.exit(
        "error: OPENAI_API_KEY is not set. CrewAI's default LLM is an OpenAI model.\n"
        "Export a key, or configure another provider via CrewAI's `llm=` argument."
    )

DEFAULT_TOPIC = "why do transformers use positional encodings?"


def main() -> None:
    topic = " ".join(sys.argv[1:]) or DEFAULT_TOPIC

    ctx = hfao.init(project="crewai-research-team")
    # hfao.init() does not auto-detect the CrewAI instrumentor today, so
    # install it explicitly on HFAO's tracer provider (SPEC §12.1 step 3).
    CrewAIInstrumentor().instrument(tracer_provider=ctx.tracer_provider)

    researcher = Agent(
        role="Researcher",
        goal="Collect the key facts needed to answer the question accurately.",
        backstory="A careful analyst who separates what is known from what is guessed.",
    )
    writer = Agent(
        role="Writer",
        goal="Turn the researcher's notes into a short, plain-language answer.",
        backstory="An editor who cuts anything the notes do not support.",
    )
    research = Task(
        description=f"List the 3-5 most important facts for answering: {topic}",
        expected_output="A bullet list of facts, each one sentence.",
        agent=researcher,
    )
    write = Task(
        description=f"Using only the research notes, answer in one paragraph: {topic}",
        expected_output="One paragraph, under 120 words.",
        agent=writer,
        context=[research],
    )
    crew = Crew(agents=[researcher, writer], tasks=[research, write], process=Process.sequential)

    with hfao.session(user_id="alice"):
        result = crew.kickoff()
    print(result)
    ctx.tracer_provider.force_flush()


if __name__ == "__main__":
    main()
