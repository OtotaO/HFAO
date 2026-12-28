"""§16 resolutions Q-49 (first owner), Q-50 (Space login) and Q-51 (judge SDKs)."""

from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from base64 import b64encode
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Thread
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from hfao.auth import users
from hfao.cli import app
from hfao.compute.causal.judge import select_judge, select_usable_judge
from hfao.compute.causal.pipeline import attribute_failure
from hfao.compute.eval.builtin import LLMJudgeEvaluator
from hfao.compute.eval.engine import EvalContext
from hfao.compute.monitor import LLMSQLGenerator
from hfao.compute.worker import WorkerSet
from hfao.config import HFAOConfig
from hfao.schema.events import Observation
from hfao.storage.control_plane import ControlPlane
from hfao.storage.duckdb_backend import DuckDBBackend
from typer.testing import CliRunner

REPO = Path(__file__).resolve().parents[2]
PASSWORD = "correct horse"


@pytest.fixture
def cli_dsn(control_dsn: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("HFAO_CONTROL_PLANE_DSN", control_dsn)
    monkeypatch.setenv("HFAO_DUCKDB_PATH", str(tmp_path / "hfao.duckdb"))
    monkeypatch.setenv("HFAO_BACKEND", "duckdb")
    monkeypatch.setenv("HFAO_PROJECT", "pa")
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.setenv("COLUMNS", "300")
    for name in ("HFAO_ADMIN_USER", "HFAO_ADMIN_PASSWORD_FILE"):
        monkeypatch.delenv(name, raising=False)
    return control_dsn


@pytest.fixture
def load_cockpit(cli_dsn: str) -> Iterator[Callable[[], Any]]:
    """Import the cockpit afresh: it reads the environment at import time."""

    def load() -> Any:
        sys.modules.pop("apps.cockpit.cockpit", None)
        return importlib.import_module("apps.cockpit.cockpit")

    yield load
    sys.modules.pop("apps.cockpit.cockpit", None)


@pytest.fixture
def control(cli_dsn: str) -> Iterator[ControlPlane]:
    cp = ControlPlane(cli_dsn)
    cp.init_schema()
    yield cp
    cp.close()


def _up(cockpit: Any, monkeypatch: pytest.MonkeyPatch, *args: str) -> tuple[Any, list[Any]]:
    """`hfao up` with only the cockpit started, and that one recorded."""
    launched: list[Any] = []
    monkeypatch.setattr(cockpit.demo, "launch", lambda **kw: launched.append(kw))
    monkeypatch.setattr("hfao.services.run_up", lambda _, **kw: kw["start_cockpit"](None))
    return CliRunner().invoke(app, ["up", *args]), launched


# --------------------------------------------------------------------------- #
# Q-49: the first owner, and --share
# --------------------------------------------------------------------------- #


def _admin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes, user: str = "root"
) -> Path:
    path = tmp_path / "admin-password"
    path.write_bytes(content)
    monkeypatch.setenv("HFAO_ADMIN_USER", user)
    monkeypatch.setenv("HFAO_ADMIN_PASSWORD_FILE", str(path))
    return path


@pytest.mark.parametrize("end", ["", "\n", "\r\n"])
def test_first_owner_is_created_before_the_loopback_rule(
    end: str,
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = _admin(monkeypatch, tmp_path, f"{PASSWORD}{end}".encode())
    cockpit = load_cockpit()
    res, launched = _up(cockpit, monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert callable(launched[0]["auth"])
    assert PASSWORD not in res.output + caplog.text
    assert users.authenticate(control, "root", PASSWORD)
    user, ws = control.get_user("root"), control.get_workspace_by_slug("default")
    assert user is not None and ws is not None
    assert (user["role"], user["workspace_id"]) == ("owner", ws["id"])
    [entry] = control.list_audit(ws["id"])
    assert (entry["action"], entry["target"]) == ("create_user", "root")

    # From then on neither variable has an effect, whatever they say.
    path.write_text("changed")
    assert _up(cockpit, monkeypatch, "--host", "0.0.0.0")[0].exit_code == 0
    assert users.authenticate(control, "root", PASSWORD)
    path.unlink()
    monkeypatch.setenv("HFAO_ADMIN_USER", "second")
    res, launched = _up(cockpit, monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert callable(launched[0]["auth"])
    assert control.get_user("second") is None


def test_first_owner_needs_an_empty_users_table(
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ws = control.create_workspace(slug="acme", name="Acme")["id"]
    users.create(control, username="vera", password="pw", workspace_id=ws, role="viewer")
    _admin(monkeypatch, tmp_path, b"other", user="vera")
    assert _up(load_cockpit(), monkeypatch)[0].exit_code == 0
    user = control.get_user("vera")
    assert user is not None and user["role"] == "viewer"
    assert users.authenticate(control, "vera", "pw")
    assert control.get_workspace_by_slug("default") is None


@pytest.mark.parametrize(
    ("content", "env", "message"),
    [
        (PASSWORD, {"HFAO_ADMIN_USER": ""}, "set both HFAO_ADMIN_USER and"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": ""}, "set both HFAO_ADMIN_USER and"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": "/no/such"}, "/no/such: No such file"),
        (PASSWORD, {"HFAO_ADMIN_PASSWORD_FILE": "/"}, "/: Is a directory"),
        ("\n", {}, "is empty"),
        ("caf\xe9", {}, "is not UTF-8 text"),
        (PASSWORD, {"HFAO_ADMIN_USER": "root "}, "surrounding spaces"),
    ],
)
def test_first_owner_problems_stop_the_start(
    content: str,
    env: dict[str, str],
    message: str,
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _admin(monkeypatch, tmp_path, content.encode("latin-1"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    res, launched = _up(load_cockpit(), monkeypatch)
    assert (res.exit_code, launched) == (1, [])
    assert "cannot create the first owner" in res.output
    assert message in res.output
    assert PASSWORD not in res.output
    assert not control.has_users()


def test_replicas_that_start_together_create_one_owner(control_dsn: str) -> None:
    barrier = Barrier(4)

    def start(i: int) -> bool:
        cp = ControlPlane(control_dsn)
        try:
            cp.init_schema()
            assert not cp.has_users()
            barrier.wait(10)
            return users.create_first_owner(cp, username=f"u{i}", password=f"pw{i}")
        finally:
            cp.close()

    with ThreadPoolExecutor(4) as pool:
        created = list(pool.map(start, range(4)))
    assert sorted(created) == [False, False, False, True]
    cp = ControlPlane(control_dsn)
    try:
        assert [cp.get_user(f"u{i}") is not None for i in range(4)] == created
        assert len(cp.list_workspaces()) == 1
    finally:
        cp.close()


def test_share_needs_a_user(
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cockpit = load_cockpit()
    res, launched = _up(cockpit, monkeypatch, "--share")
    assert (res.exit_code, launched) == (1, [])
    assert "--share" in res.output and "HFAO_ADMIN_USER" in res.output
    _admin(monkeypatch, tmp_path, b"pw")
    res, launched = _up(cockpit, monkeypatch, "--share")
    assert res.exit_code == 0, res.output
    assert launched[0]["share"] is True and callable(launched[0]["auth"])


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs the Docker CLI")
@pytest.mark.parametrize("overlay", [False, True])
def test_compose_passes_the_first_owner_only_when_set(overlay: bool, tmp_path: Path) -> None:
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    if "DOCKER_CONFIG" in os.environ:
        base["DOCKER_CONFIG"] = os.environ["DOCKER_CONFIG"]
    if subprocess.run(["docker", "compose", "version"], env=base, capture_output=True).returncode:
        pytest.skip("needs the Docker Compose plugin")
    files = ["-f", "docker-compose.yml"]
    if overlay:
        files += ["-f", "docker-compose.clickhouse.yml"]

    def config(**env: str) -> tuple[dict[str, Any], str]:
        res = subprocess.run(
            ["docker", "compose", *files, "config", "--format", "json"],
            cwd=REPO, env=base | env, capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        doc = json.loads(res.stdout)
        for name, service in doc["services"].items():
            assert ("HFAO_ADMIN_USER" in service.get("environment", {})) == (name == "cockpit")
        [secret] = doc["secrets"].values()
        assert doc["services"]["cockpit"]["secrets"][0]["source"] == "hfao_admin_password"
        return doc["services"]["cockpit"]["environment"], secret["file"]

    env, file = config()
    assert (env["HFAO_ADMIN_USER"], env["HFAO_ADMIN_PASSWORD_FILE"]) == ("", "")
    assert file == "/dev/null"
    # A bare file name is one next to the Compose file, not a volume.
    env, file = config(HFAO_ADMIN_USER="root", HFAO_ADMIN_PASSWORD_FILE="pw.txt")
    assert env["HFAO_ADMIN_USER"] == "root"
    assert env["HFAO_ADMIN_PASSWORD_FILE"] == "/run/secrets/hfao_admin_password"
    assert file == str(REPO / "pw.txt")


def test_chart_mounts_the_password_in_the_cockpit_only() -> None:
    chart = REPO / "helm" / "hfao"
    assert yaml.safe_load((chart / "values.yaml").read_text())["admin"] == {
        "user": "", "passwordSecretRef": "",
    }
    templates = {p.name: p.read_text() for p in (chart / "templates").iterdir()}
    using = {name for name, text in templates.items() if ".Values.admin." in text}
    assert using == {"cockpit-deployment.yaml", "NOTES.txt"}
    cockpit = templates["cockpit-deployment.yaml"]
    assert "secretName: {{ .Values.admin.passwordSecretRef }}" in cockpit
    assert "mountPath: /etc/hfao-admin\n" in cockpit
    assert "value: /etc/hfao-admin/admin-password\n" in cockpit


# --------------------------------------------------------------------------- #
# Q-50: signing in to a Space
# --------------------------------------------------------------------------- #


class _FakeHub:
    """Enough of Hugging Face's OpenID provider for Gradio's OAuth routes."""

    def __init__(self) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.username = ""
        self.nonce = ""

    def handle(self, url: str, path: str, _headers: Any, _body: bytes) -> Any:
        if path == "/.well-known/openid-configuration":
            return {
                "issuer": url,
                "authorization_endpoint": f"{url}/authorize",
                "token_endpoint": f"{url}/token",
                "jwks_uri": f"{url}/jwks",
                "id_token_signing_alg_values_supported": ["RS256"],
            }
        if path == "/jwks":
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
            return {"keys": [jwk | {"kid": "k", "alg": "RS256", "use": "sig"}]}
        assert path == "/token"
        now = int(time.time())
        claims = {
            "iss": url, "aud": "client", "sub": "1", "iat": now, "exp": now + 600,
            "nonce": self.nonce, "name": "Someone", "preferred_username": self.username,
            "profile": f"https://huggingface.co/{self.username}", "picture": "",
        }
        return {
            "access_token": "t", "token_type": "bearer", "expires_in": 600,
            "id_token": jwt.encode(claims, self.key, "RS256", headers={"kid": "k"}),
        }


@contextmanager
def _serving(handle: Callable[[str, str, Any, bytes], Any]) -> Iterator[str]:
    """An HTTP server on localhost that answers with ``handle``'s JSON."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            reply = json.dumps(handle(url, self.path, self.headers, body)).encode()
            refused = "wrong" in str(self.headers)
            self.send_response(401 if refused else 200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        do_POST = do_GET  # noqa: N815

        def log_message(self, *_: object) -> None: ...

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield url
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _space(
    monkeypatch: pytest.MonkeyPatch, author: str | None, provider: str = "http://127.0.0.1:9"
) -> None:
    monkeypatch.setenv("SYSTEM", "spaces")
    monkeypatch.setenv("SPACE_ID", "alice/hfao")
    monkeypatch.delenv("SPACE_AUTHOR_NAME", raising=False)
    if author is not None:
        monkeypatch.setenv("SPACE_AUTHOR_NAME", author)
    # What `hf_oauth: true` in the Space's README gives it; Gradio reads them once.
    for name, value in {
        "OAUTH_CLIENT_ID": "client", "OAUTH_CLIENT_SECRET": "secret",
        "OAUTH_SCOPES": "openid profile", "OPENID_PROVIDER_URL": provider,
    }.items():
        monkeypatch.setattr(f"gradio.oauth.{name}", value)


def _signed_in(username: str) -> None:
    """Handle the next calls as a request with this verified OAuth profile."""
    import gradio as gr
    from gradio.context import LocalContext
    from starlette.requests import Request

    userinfo = {"name": "", "preferred_username": username, "profile": "", "picture": ""}
    info = {"userinfo": userinfo, "expires_at": time.time() + 60}
    scope = {"type": "http", "headers": [], "session": {"oauth_info": info}}
    LocalContext.request.set(gr.Request(Request(scope)))


@pytest.fixture(autouse=True)
def _no_request() -> Iterator[None]:
    from gradio.context import LocalContext

    yield
    LocalContext.request.set(None)


def test_space_author_owns_it_after_a_real_oauth_round_trip(
    load_cockpit: Callable[[], Any], control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _FakeHub()
    with _serving(hub.handle) as provider:
        _space(monkeypatch, "alice", provider)
        cockpit = load_cockpit()
        cockpit.demo.launch(
            prevent_thread_lock=True, quiet=True, auth=cockpit.launch_auth(),
            server_name="127.0.0.1",
        )
        try:
            base = f"http://127.0.0.1:{cockpit.demo.server_port}"

            def sign_in(username: str) -> str:
                """The session cookie; httpx would not return it, as it is Secure."""
                start = httpx.get(f"{base}/login/huggingface")
                query = parse_qs(urlsplit(start.headers["location"]).query)
                hub.username, hub.nonce = username, query["nonce"][0]
                back = httpx.get(
                    query["redirect_uri"][0],
                    params={"code": "c", "state": query["state"][0]},
                    headers={"cookie": start.headers["set-cookie"].split(";")[0]},
                )
                return back.headers["set-cookie"].split(";")[0]

            def datasets(cookie: str = "", **extra: str) -> str:
                call = f"{base}/gradio_api/call/cockpit.read.datasets"
                headers = {"cookie": cookie, **extra}
                sent = httpx.post(call, json={"data": ["pa"]}, headers=headers)
                assert sent.status_code == 200, sent.text
                return httpx.get(f"{call}/{sent.json()['event_id']}", headers=headers).text

            assert "event: error" in datasets()
            mallory = sign_in("mallory")
            assert "event: error" in datasets(mallory)
            # Neither a header nor an unsigned cookie says who is asking.
            fake = {"oauth_info": {"userinfo": {"preferred_username": "alice"}}}
            forged = b64encode(json.dumps(fake).encode()).decode()
            for cookie in (mallory, f"session={forged}", f"session={forged}.x.y"):
                assert "event: error" in datasets(
                    cookie, **{"x-forwarded-user": "alice", "username": "alice"}
                )
            assert not control.has_users()

            assert "event: complete" in datasets(sign_in("alice"))
        finally:
            cockpit.demo.close()
    user, ws = control.get_user("alice"), control.get_workspace_by_slug("default")
    assert user is not None and ws is not None
    assert (user["role"], user["workspace_id"]) == ("owner", ws["id"])
    [entry] = control.list_audit(ws["id"])
    assert (entry["actor"], entry["action"]) == ("alice", "create_user")


@pytest.mark.parametrize(
    ("author", "username"),
    [("alice", "bob"), ("alice", "Alice"), ("acme-org", "alice"), (None, "alice"),
     (None, ""), ("", ""), ("", "alice")],
)
def test_other_accounts_need_a_row(
    author: str | None,
    username: str,
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _space(monkeypatch, author)
    cockpit = load_cockpit()
    _signed_in(username)
    with pytest.raises(cockpit.CockpitAuthError, match="is not a user"):
        cockpit.cockpit_datasets_list("pa")
    assert not control.has_users()


def test_space_author_with_a_row_keeps_it(
    load_cockpit: Callable[[], Any], control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = control.create_workspace(slug="acme", name="Acme")["id"]
    users.create(control, username="alice", password="pw", workspace_id=ws, role="viewer")
    _space(monkeypatch, "alice")
    cockpit = load_cockpit()
    _signed_in("alice")
    assert cockpit.cockpit_workspaces() == [("Acme (acme)", ws)]
    user = control.get_user("alice")
    assert user is not None and user["role"] == "viewer"


def test_space_author_means_nothing_outside_a_space(
    load_cockpit: Callable[[], Any], control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gradio as gr
    from gradio.context import LocalContext

    ws = control.create_workspace(slug="default", name="Default")["id"]
    users.create(control, username="bob", password="pw", workspace_id=ws, role="owner")
    monkeypatch.setenv("SPACE_AUTHOR_NAME", "alice")
    cockpit = load_cockpit()
    LocalContext.request.set(gr.Request(username="alice"))
    with pytest.raises(cockpit.CockpitAuthError, match="is not a user"):
        cockpit.cockpit_datasets_list("pa")


def test_requests_of_the_first_page_load_create_one_owner(
    load_cockpit: Callable[[], Any], control: ControlPlane, monkeypatch: pytest.MonkeyPatch
) -> None:
    _space(monkeypatch, "alice")
    cockpit = load_cockpit()
    barrier = Barrier(3)

    def load(_: int) -> Any:
        _signed_in("alice")
        barrier.wait(10)
        return cockpit.cockpit_workspaces()

    with ThreadPoolExecutor(3) as pool:
        loads = list(pool.map(load, range(3)))
    assert loads[0] == loads[1] == loads[2]
    [ws] = control.list_workspaces()
    assert len(control.list_audit(ws["id"])) == 1


def test_space_ignores_the_admin_variables(
    load_cockpit: Callable[[], Any],
    control: ControlPlane,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The row would let in the stranger who has that name on Hugging Face."""
    _space(monkeypatch, "alice")
    _admin(monkeypatch, tmp_path, b"pw", user="admin")
    res, launched = _up(load_cockpit(), monkeypatch, "--host", "0.0.0.0")
    assert res.exit_code == 0, res.output
    assert launched[0]["auth"] is None
    assert not control.has_users()


@pytest.mark.parametrize("missing", ["authlib", "itsdangerous"])
def test_space_without_the_extra_names_it(
    missing: str, load_cockpit: Callable[[], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)
    sys.modules.pop("apps.cockpit.cockpit", None)
    _space(monkeypatch, "alice")
    monkeypatch.setattr("hfao.services.run_up", lambda *_, **__: None)
    res = CliRunner().invoke(app, ["up"])
    assert res.exit_code == 1
    assert "hfao up: signing in with Hugging Face needs an extra" in res.output
    assert "pip install 'hfao[space]'" in res.output
    # Outside a Space nothing needs it.
    monkeypatch.delenv("SYSTEM")
    assert _up(load_cockpit(), monkeypatch)[0].exit_code == 0


# --------------------------------------------------------------------------- #
# Q-51: the judge SDKs
# --------------------------------------------------------------------------- #

PROVIDERS = ["anthropic", "openai"]


@pytest.fixture
def judge_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    """No provider is usable, whatever this machine is logged in to."""
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_", "HF_TOKEN", "HUGGING", "HFAO_JUDGE_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    return monkeypatch


class _FakeLLM:
    """Both providers' endpoints; keeps the last request."""

    def __init__(self, text: str | None) -> None:
        self.text = text  # None: the model refused
        self.stop: str | None = None  # why the answer ended, if not normally
        self.path = ""
        self.headers: Any = None
        self.body: dict[str, Any] = {}

    def handle(self, _url: str, path: str, headers: Any, body: bytes) -> Any:
        self.path, self.headers, self.body = path, headers, json.loads(body)
        if path == "/v1/messages":
            return {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
                "content": [{"type": "text", "text": self.text}] if self.text else [],
                "stop_reason": self.stop or ("end_turn" if self.text else "refusal"),
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        message = {"role": "assistant", "content": self.text}
        return {
            "id": "c", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "finish_reason": self.stop or "stop", "message": message}],
        }

    def check(self, provider: str, system: str, user: str) -> None:
        """The request is what the provider's API reference asks for."""
        if provider == "anthropic":
            assert self.path == "/v1/messages"
            # The SDK sent X-Api-Key up to 1.x and sends a bearer token since.
            assert "key" in (
                self.headers["x-api-key"], str(self.headers["authorization"])[len("Bearer "):]
            )
            assert self.headers["anthropic-version"]
            assert self.body["model"] == "claude-haiku-4-5"
            assert self.body["max_tokens"] > 0
            assert system in self.body["system"]
            [message] = self.body["messages"]
        else:
            assert self.path == "/v1/chat/completions"
            assert self.headers["authorization"] == "Bearer key"
            assert self.body["model"] == "gpt-4o-mini"
            assert self.body["response_format"] == {"type": "json_object"}
            first, message = self.body["messages"]
            assert first["role"] == "system" and system in first["content"]
            assert "JSON" in first["content"]  # JSON mode is refused without the word
        assert message["role"] == "user" and user in message["content"]


@contextmanager
def _provider(
    monkeypatch: pytest.MonkeyPatch, provider: str, text: str | None, key: str = "key"
) -> Iterator[_FakeLLM]:
    pytest.importorskip(provider)
    llm = _FakeLLM(text)
    with _serving(llm.handle) as url:
        monkeypatch.setenv("HFAO_JUDGE_PROVIDER", provider)
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", key)
        monkeypatch.setenv(
            f"{provider.upper()}_BASE_URL", url if provider == "anthropic" else f"{url}/v1"
        )
        yield llm


@pytest.fixture
def failed_trace(tmp_path: Path) -> Iterator[DuckDBBackend]:
    backend = DuckDBBackend(str(tmp_path / "judge.duckdb"))
    backend.init_schema()
    now = datetime.now(timezone.utc)
    backend.write_events([
        Observation(
            project_id="p1", trace_id="t1", observation_id="o1", type="TOOL", name="search",
            start_time=now, end_time=now, ingested_at=now, status="error",
            status_message="tool timeout",
        )
    ])
    yield backend
    backend.close()


def _attribute(backend: DuckDBBackend) -> Any:
    return attribute_failure(
        backend, project_id="p1", trace_id="t1", config=HFAOConfig.from_env()
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_judge_attributes_through_the_real_sdk(
    provider: str, judge_env: pytest.MonkeyPatch, failed_trace: DuckDBBackend
) -> None:
    hypothesis = {"observation_id": "o1", "confidence": 0.8, "reason": "it timed out"}
    with _provider(judge_env, provider, json.dumps({"hypotheses": [hypothesis]})) as llm:
        result = _attribute(failed_trace)
        llm.check(provider, "causal-attribution judge", "tool timeout")
    assert result.skipped_judge is False
    [edge] = [e for e in result.edges if e.method == "LLM_JUDGE"]
    assert (edge.target_observation_id, edge.confidence) == ("o1", 0.8)
    assert edge.evidence == "it timed out"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_rubric_judge_scores_through_the_real_sdk(
    provider: str, judge_env: pytest.MonkeyPatch
) -> None:
    with _provider(judge_env, provider, '{"value": 0.25, "reason": "curt"}') as llm:
        score = LLMJudgeEvaluator(rubric="Is it polite?")(EvalContext(input="hi", output="no"))
        llm.check(provider, "rubric", "Is it polite?")
    assert (score.value, score.comment) == (0.25, "curt")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_monitor_sql_through_the_real_sdk(
    provider: str, judge_env: pytest.MonkeyPatch
) -> None:
    reply = '{"sql": "SELECT 1 AS value"}'
    if provider == "anthropic":  # it has no JSON mode
        reply = f"```json\n{reply}\n```"
    with _provider(judge_env, provider, reply) as llm:
        sql = LLMSQLGenerator().generate(description="error rate", window="1h")
        llm.check(provider, "SELECT", "error rate")
    assert sql.sql == "SELECT 1 AS value"
    assert sql.backend.startswith("llm:")


def test_rejected_key_skips_the_judge(
    judge_env: pytest.MonkeyPatch, failed_trace: DuckDBBackend, caplog: pytest.LogCaptureFixture
) -> None:
    with _provider(judge_env, "anthropic", "{}", key="wrong"):
        assert _attribute(failed_trace).skipped_judge is True
    assert "stage3 judge failed" in caplog.text


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_refusal_is_not_a_verdict(
    provider: str, judge_env: pytest.MonkeyPatch, failed_trace: DuckDBBackend
) -> None:
    with _provider(judge_env, provider, None):
        assert _attribute(failed_trace).skipped_judge is True


@pytest.mark.parametrize(
    ("provider", "stop"),
    [("anthropic", "max_tokens"), ("openai", "length"), ("openai", "content_filter")],
)
def test_a_cut_off_answer_is_not_a_verdict(
    provider: str, stop: str, judge_env: pytest.MonkeyPatch, failed_trace: DuckDBBackend
) -> None:
    """The model was still writing: what it blamed earlier stays (Q-31)."""
    blamed = '{"hypotheses": [{"observation_id": "o1", "confidence": 0.7, "reason": "r"}'

    def stored() -> list[str]:
        edges = failed_trace.get_causal_edges("p1", "t1")
        return [e.target_observation_id for e in edges if e.method == "LLM_JUDGE"]

    with _provider(judge_env, provider, blamed + "]}") as llm:
        assert _attribute(failed_trace).skipped_judge is False
        assert stored() == ["o1"]
        for text in (blamed, blamed + "]}", '{"hypotheses": []}'):
            llm.text, llm.stop = text, stop
            assert _attribute(failed_trace).skipped_judge is True
            assert stored() == ["o1"]
        # Cut off, but the provider does not say so.
        llm.text, llm.stop = blamed, None
        assert _attribute(failed_trace).skipped_judge is True
        assert stored() == ["o1"]
        # A complete answer that blames nothing does count.
        llm.text = '{"hypotheses": []}'
        assert _attribute(failed_trace).skipped_judge is False
        assert stored() == []


def test_missing_sdk_is_logged_with_the_extra(
    judge_env: pytest.MonkeyPatch,
    failed_trace: DuckDBBackend,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for provider in PROVIDERS:
        judge_env.setitem(sys.modules, provider, None)
        judge_env.setenv(f"{provider.upper()}_API_KEY", "key")
    config = HFAOConfig.from_env()
    assert select_usable_judge(config) is None
    extra = "pip install 'hfao[judge]'"

    assert _attribute(failed_trace).skipped_judge is True
    assert "no judge provider is available (judge SDK 'anthropic'" in caplog.text
    assert extra in caplog.text
    caplog.clear()

    control = ControlPlane(f"sqlite:///{tmp_path / 'judge-control.db'}")
    control.init_schema()
    workers = WorkerSet(failed_trace, control, config)
    judge_env.setattr(workers, "_workers", workers._workers[:1])  # its start-up line is enough
    with caplog.at_level(logging.INFO, logger="hfao"):
        workers.start()
        workers.stop()
    control.close()
    assert "static edges only: judge SDK" in caplog.text and extra in caplog.text
    caplog.clear()

    assert LLMSQLGenerator().generate(description="errors", window="1h").sql
    assert extra in caplog.text
    score = LLMJudgeEvaluator(rubric="r")(EvalContext(input="i", output="o"))
    assert score.value is None and extra in str(score.comment)
    with pytest.raises(ImportError, match=r"hfao\[judge\]"):
        select_judge(config).attribute([], [])


def test_missing_key_is_not_blamed_on_the_sdk(
    judge_env: pytest.MonkeyPatch, failed_trace: DuckDBBackend, caplog: pytest.LogCaptureFixture
) -> None:
    for provider in PROVIDERS:
        pytest.importorskip(provider)
    assert _attribute(failed_trace).skipped_judge is True
    assert "ANTHROPIC_API_KEY is not set" in caplog.text
    assert "hfao[judge]" not in caplog.text


def test_lock_file_has_the_extras() -> None:
    lock = (REPO / "uv.lock").read_text()
    [provided] = [line for line in lock.splitlines() if line.startswith("provides-extras")]
    assert '"judge"' in provided and '"space"' in provided
    for name in (*PROVIDERS, "itsdangerous"):
        assert f'\nname = "{name}"\n' in lock
