"""Locating, configuring and importing a Noesis checkout -- lazily, and safely.

Every Noesis import in this repository happens through this module, and none of
them happens at import time. That is not a style preference. ``README.md`` and
``adapters/fixture/`` both claim that a fresh clone with no ``NOESIS_PATH``, no
API key and no database is fully green, and ``tests/test_ports_conformance.py``
enforces it by reloading the adapter packages with the variable removed. If
``import adapters.noesis`` reached for ``app.core.config`` at module scope, that
claim would be false and the standalone story would go with it.

So: ``import adapters.noesis`` touches nothing. ``build_domain()`` calls
:func:`configure`, which is the first line that can fail, and it fails naming
the missing thing.

Two properties of this module are load-bearing beyond convenience.

**Production Supabase must never be reachable.** ``services/backend/.env`` in a
developer checkout holds the *production* project URL, and
``app.core.supabase_client`` builds its client at module import from
``settings``. A value set after that import has no effect at all. So
:func:`configure` writes the loopback URL and the local service-role key into
``os.environ`` *before* any ``app.*`` module is imported, then asserts the
result resolves to loopback, then loads the rest of ``.env`` in non-override
mode so the local values win over the file. The assertion has no override flag
-- see :func:`assert_local_only`. This adapter reads and writes rows; a
synthetic row in the production project would be indistinguishable from a real
user's.

**Configuration is once-per-process and it is checked.** ``configure`` records
what it applied and refuses a second call that would change the Supabase target,
because by then the client object already exists and a silent no-op would leave
the caller believing it had switched databases.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from urllib.parse import urlparse

#: The env var that points at a Noesis checkout. Nothing else in this repo reads
#: it; ``scripts/build_fixtures.py`` reads it too but runs standalone.
ENV_VAR = "NOESIS_PATH"

#: Local Supabase, as ``supabase start`` exposes it. The REST gateway is what
#: ``app.core.supabase_client`` talks to; the raw Postgres URL is here only so
#: error messages and :func:`local_db_url` can name it, and so a caller doing
#: bulk ingestion can bypass PostgREST for a 1,881-row copy.
LOCAL_SUPABASE_URL = "http://127.0.0.1:54321"
LOCAL_DB_URL = "postgresql://postgres:postgres@127.0.0.1:54322/postgres"

#: The service-role JWT that ``supabase start`` mints for every local stack. It
#: is a published constant of the Supabase CLI, identical on every developer
#: machine, and signed by the equally published local JWT secret -- it grants
#: nothing anywhere except a loopback container. Overridable via
#: ``SUPABASE_LOCAL_SERVICE_ROLE_KEY`` for a stack started with a custom secret.
LOCAL_SERVICE_ROLE_KEY = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJpc3MiOiJzdXBhYmFzZS1kZW1vIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImV4cCI6MTk4MzgxMjk5Nn0."
    "EGIM96RAZx35lJzdJsyH-qQwv8Hdp7fsn3W0YpN81IU"
)

#: Hosts :func:`assert_local_only` will accept. ``kong`` and
#: ``host.docker.internal`` are the in-container spellings of the same loopback
#: stack; the list is copied from Noesis's own ``scripts/eval/e2e_latency.py``
#: so the two agree on what "local" means.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "kong", "host.docker.internal"})

#: Parser services, as ``infra/docker-compose.yml`` publishes them. Set with
#: ``setdefault``, so an operator who exports a different endpoint keeps it.
_LOCAL_GROBID_URL = "http://localhost:8070"
_LOCAL_DOCLING_URL = "http://localhost:5001"


class NoesisUnavailable(RuntimeError):
    """Noesis is missing, misconfigured, or pointed somewhere unsafe.

    Distinct from ``ports.ToolError``: a ``ToolError`` is shown to the model as
    a prompt it can recover from, and there is no recovery a model can perform
    for "the checkout is not there". This one is for the operator, so it names
    the path or the variable rather than suggesting a next tool call.
    """


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoesisPaths:
    """The subset of the Noesis tree this adapter reads.

    Layout knowledge lives here rather than being spelled out at four call
    sites, because it is the thing most likely to drift when Noesis moves a
    directory: one broken property then names itself instead of producing four
    separate ``FileNotFoundError``\\ s in unrelated modules.
    """

    root: Path

    @property
    def backend(self) -> Path:
        return self.root / "services" / "backend"

    @property
    def backend_env(self) -> Path:
        return self.backend / ".env"

    @property
    def eval_dir(self) -> Path:
        return self.root / "scripts" / "eval"

    @property
    def openreview_dir(self) -> Path:
        """Manuscript PDFs, by OpenReview id. The input to ``DraftPort``."""
        return self.eval_dir / "openreview" / "ICLR.cc_2024_Conference"

    @property
    def corpora_dir(self) -> Path:
        """Resolved reference PDFs, one directory per manuscript."""
        return self.eval_dir / "corpora"

    def manuscript_pdf(self, draft_id: str) -> Path:
        return self.openreview_dir / f"{draft_id}.pdf"

    def require(self) -> "NoesisPaths":
        """Fail now, naming the first missing directory, rather than later."""
        for label, path in (
            ("Noesis checkout root", self.root),
            ("backend package", self.backend / "app"),
            ("eval directory", self.eval_dir),
        ):
            if not path.exists():
                raise NoesisUnavailable(
                    f"{label} not found at {path}. {ENV_VAR} is set to "
                    f"{self.root}; it must point at the root of a Noesis checkout."
                )
        return self


def noesis_root() -> Path:
    """Resolve ``NOESIS_PATH`` or say exactly what is missing."""
    raw = os.environ.get(ENV_VAR)
    if not raw:
        raise NoesisUnavailable(
            f"{ENV_VAR} is unset. The Noesis-backed adapter needs a Noesis "
            f"checkout; the fixture adapter (adapters.fixture) needs nothing and "
            f"is what a fresh clone runs against. Set "
            f"{ENV_VAR}=/path/to/noesis to use this one."
        )
    return Path(raw).expanduser().resolve()


def paths() -> NoesisPaths:
    return NoesisPaths(noesis_root()).require()


def available() -> bool:
    """True when ``build_domain`` has a chance of succeeding. Never raises.

    Used by test skip conditions so that a missing checkout is a skip and a
    *broken* checkout is still a failure -- ``configure`` will raise for the
    second case, which is the honest outcome.
    """
    try:
        paths()
    except NoesisUnavailable:
        return False
    return True


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def assert_local_only(url: str) -> None:
    """Refuse anything but loopback. No override flag, deliberately.

    Copied in behaviour from ``scripts/eval/e2e_latency.py::assert_local_only``
    so both projects fail on the same inputs. A flag to disable it would be used
    exactly once, at 2am, against production.
    """
    host = (urlparse(url).hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise NoesisUnavailable(
            f"REFUSING TO RUN: SUPABASE_URL host is {host!r}, which is not "
            f"loopback. This adapter reads and writes Supabase rows and must "
            f"only ever see the local stack ({LOCAL_SUPABASE_URL}). "
            f"Start it with `supabase start` in the Noesis checkout."
        )


def local_db_url() -> str:
    """The loopback Postgres URL, asserted local before it is handed out."""
    url = os.environ.get("NOESIS_LOCAL_DB_URL", LOCAL_DB_URL)
    host = (urlparse(url).hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise NoesisUnavailable(
            f"REFUSING TO RUN: database host {host!r} is not loopback ({url})."
        )
    return url


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

#: What the last successful :func:`configure` applied. Not a "did we run" bool:
#: the interesting failure is a *second* call asking for a different database
#: after ``app.core.supabase_client`` has already bound the first one.
_configured: dict[str, str] | None = None


def configure(*, parser: str | None = None) -> dict[str, str]:
    """Point the Noesis backend at the local stack and make it importable.

    Ordering is the whole content of this function:

    1. Local Supabase URL and key into ``os.environ``. Must precede any
       ``app.*`` import, because ``app.core.supabase_client`` constructs its
       client at module scope and a later assignment is inert.
    2. Parser endpoints, with ``setdefault`` so an explicit export wins.
    3. ``assert_local_only``, before anything can connect.
    4. ``services/backend/.env`` in **non-override** mode, which is where
       ``OPENAI_API_KEY`` comes from. Non-override is what stops the production
       ``SUPABASE_URL`` in that file from undoing step 1. Note that Noesis's own
       ``Settings`` declares ``env_file=".env"`` *relative to the process
       working directory*, so it only finds this file when the process happens
       to be running inside ``services/backend`` -- loading it explicitly here
       is not belt-and-braces, it is the only thing that works from this repo.
    5. ``services/backend`` onto ``sys.path``.

    Returns the applied Supabase settings for logging. Idempotent; raises if
    called twice with a different target.
    """
    global _configured

    root = paths()
    target = {
        "SUPABASE_URL": os.environ.get("SUPABASE_LOCAL_URL", LOCAL_SUPABASE_URL),
        "SUPABASE_SERVICE_ROLE_KEY": os.environ.get(
            "SUPABASE_LOCAL_SERVICE_ROLE_KEY", LOCAL_SERVICE_ROLE_KEY
        ),
    }
    assert_local_only(target["SUPABASE_URL"])

    if _configured is not None:
        if _configured["SUPABASE_URL"] != target["SUPABASE_URL"]:
            raise NoesisUnavailable(
                f"Supabase target already bound to {_configured['SUPABASE_URL']} "
                f"and cannot be changed to {target['SUPABASE_URL']} in this "
                f"process: app.core.supabase_client built its client at import. "
                f"Start a new process."
            )
        return dict(_configured)

    os.environ["SUPABASE_URL"] = target["SUPABASE_URL"]
    os.environ["SUPABASE_SERVICE_ROLE_KEY"] = target["SUPABASE_SERVICE_ROLE_KEY"]
    os.environ["SUPABASE_ANON_KEY"] = target["SUPABASE_SERVICE_ROLE_KEY"]
    os.environ.setdefault("GROBID_URL", _LOCAL_GROBID_URL)
    os.environ.setdefault("DOCLING_URL", _LOCAL_DOCLING_URL)
    if parser is not None:
        os.environ["PDF_PARSER"] = parser

    assert_local_only(os.environ["SUPABASE_URL"])
    _load_backend_env(root.backend_env)

    backend = str(root.backend)
    if backend not in sys.path:
        sys.path.insert(0, backend)

    _configured = dict(target)
    return dict(_configured)


def _load_backend_env(path: Path) -> list[str]:
    """Merge ``services/backend/.env`` into the environment, never overriding.

    Returns the variable *names* it set and never the values, so a caller can
    log what happened without printing a credential. Parsed here with a six-line
    reader rather than via ``python-dotenv`` because that package is a Noesis
    dependency and this function has to run before ``sys.path`` is arranged.
    """
    if not path.is_file():
        return []
    applied: list[str] = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if not key or os.environ.get(key):
            continue
        os.environ[key] = value
        applied.append(key)
    return applied


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------


def noesis_module(dotted: str) -> ModuleType:
    """Import a Noesis module, configuring first, with a readable failure.

    The bare ``ImportError`` from a missing backend dependency names a
    third-party package and not the thing an operator has to fix, so it is
    re-raised as ``NoesisUnavailable`` with the install command attached.
    """
    configure()
    import importlib

    try:
        return importlib.import_module(dotted)
    except ImportError as exc:
        raise NoesisUnavailable(
            f"could not import {dotted!r} from the Noesis backend at "
            f"{paths().backend}: {exc}. Install its requirements "
            f"(pip install -r services/backend/requirements.txt)."
        ) from exc


def openai_key_present() -> bool:
    """Whether an embedding or judge call could be made at all. Never raises."""
    try:
        configure()
    except NoesisUnavailable:
        return False
    return bool(os.environ.get("OPENAI_API_KEY"))
