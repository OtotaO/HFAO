"""LangGraph RAG: retrieve from a tiny in-memory corpus, then generate.

    pip install -r requirements.txt
    export OPENAI_API_KEY=sk-...
    python app.py "How long does HFAO keep raw events?"

The retriever is a keyword scorer over four hard-coded passages (no embedding
key needed); the generate node calls a real chat model. The graph runs with a
checkpointer and a ``thread_id``; ``langgraph_extra`` maps that thread id onto
HFAO's ``session_id`` (SPEC §12.2).

Needs a real OpenAI key. Without LangGraph or a key it exits with a message;
it never prints a made-up answer.
"""

from __future__ import annotations

import os
import sys
from typing import TypedDict

import hfao
from hfao.instrumentations import langgraph_extra

try:
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:
    sys.exit(
        f"error: {exc}.\n"
        "This example needs LangGraph and langchain-openai:\n"
        "    pip install -r examples/langgraph-rag/requirements.txt"
    )

if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("error: OPENAI_API_KEY is not set. The generate node calls an OpenAI chat model.")

DEFAULT_QUESTION = "How long does HFAO keep raw events?"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

CORPUS = [
    "HFAO ingests OpenTelemetry GenAI and OpenInference spans over OTLP/HTTP on port 4318.",
    "HFAO stores hot-tier events in DuckDB for single-binary installs and ClickHouse for "
    "Docker or Kubernetes installs.",
    "HFAO retention is configured per project; the retention worker purges raw events "
    "older than the project's policy.",
    "HFAO causal attribution produces ranked hypotheses with a confidence score; they are "
    "decision support, not verdicts.",
]


class KeywordRetriever(BaseRetriever):
    """Rank passages by how many question words they share."""

    k: int = 2

    def _get_relevant_documents(self, query: str, *, run_manager: object) -> list[Document]:
        words = {w.strip("?.,").lower() for w in query.split() if len(w) > 3}
        ranked = sorted(CORPUS, key=lambda p: -sum(w in p.lower() for w in words))
        return [Document(page_content=p) for p in ranked[: self.k]]


class State(TypedDict, total=False):
    question: str
    context: list[str]
    answer: str


def build_graph():  # noqa: ANN201 — LangGraph's compiled-graph type is internal
    retriever = KeywordRetriever()
    llm = ChatOpenAI(model=MODEL, temperature=0)

    def retrieve(state: State) -> State:
        docs = retriever.invoke(state["question"])
        return {"context": [d.page_content for d in docs]}

    def generate(state: State) -> State:
        context = "\n".join(f"- {c}" for c in state["context"])
        reply = llm.invoke(
            "Answer the question using only the context. If the context does not "
            f"contain the answer, say so.\n\nContext:\n{context}\n\n"
            f"Question: {state['question']}"
        )
        return {"answer": str(reply.content)}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=InMemorySaver())


def main() -> None:
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION

    ctx = hfao.init(project="langgraph-rag")
    langgraph_extra.install()

    compiled = build_graph()
    thread_id = "thread-rag-demo"
    with langgraph_extra.using_thread(thread_id):
        result = compiled.invoke(
            {"question": question},
            config={"configurable": {"thread_id": thread_id}},
        )
    print("context:")
    for passage in result["context"]:
        print(f"  - {passage}")
    print(f"answer: {result['answer']}")
    ctx.tracer_provider.force_flush()


if __name__ == "__main__":
    main()
