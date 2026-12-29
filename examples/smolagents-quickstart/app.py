"""smolagents quickstart (SPEC §12.3).

    pip install -r requirements.txt
    export HF_TOKEN=hf_...            # or: hf auth login
    python app.py

Calls the Hugging Face Inference API through smolagents' ``InferenceClientModel`` and
needs a real token. Without smolagents or a token it exits with a message; it
never prints a made-up answer.

Spans are exported over OTLP/HTTP to ``$HFAO_BASE_URL/v1/traces`` (default
``http://localhost:4318``). smolagents has no resume API, so HFAO reports
``replay_supported=False`` for these traces (SPEC §12.2).
"""

import importlib
import importlib.util
import sys

import hfao

_INSTALL_HINT = (
    "This example needs smolagents with InferenceClientModel. Install the pinned set:\n"
    "    pip install -r examples/smolagents-quickstart/requirements.txt"
)
if importlib.util.find_spec("smolagents") is None:
    sys.exit(f"error: smolagents is not installed.\n{_INSTALL_HINT}")
if not hasattr(importlib.import_module("smolagents"), "InferenceClientModel"):
    sys.exit(
        "error: this smolagents release has no InferenceClientModel (added in "
        f"1.14).\n{_INSTALL_HINT}"
    )

from huggingface_hub import get_token  # noqa: E402 — after the preflight above
from smolagents import CodeAgent, InferenceClientModel  # noqa: E402

if not get_token():
    sys.exit(
        "error: no Hugging Face token found. InferenceClientModel calls the HF Inference API.\n"
        "Set HF_TOKEN (https://huggingface.co/settings/tokens) or run `hf auth login`."
    )

# ---- SPEC §12.3, verbatim ---------------------------------------------------
hfao.init(project="smol-demo")

agent = CodeAgent(model=InferenceClientModel(), tools=[])
with hfao.session(user_id="alice"):
    result = agent.run("What is the capital of France?")
    print(result)
