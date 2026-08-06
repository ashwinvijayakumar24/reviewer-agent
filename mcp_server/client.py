"""A stdio client for :mod:`mcp_server`: launch it, speak to it, shut it down.

Two callers, one shape. The integration tests need a *real* subprocess speaking
*real* JSON-RPC over pipes -- an in-process client would test the handlers and
skip the protocol, which is the only part of this build that is new. The
benchmark, later, needs the same thing from synchronous code.

So: an async core (``session``) that is a plain context manager over the SDK's
``Client``, and a synchronous façade (:class:`HarnessMCPClient`) that owns one
background thread with one event loop and one long-lived task holding the
connection open.

The thread is not decoration. ``stdio_client`` is built on anyio task groups,
and a task group must be exited by the task that entered it. Opening the
connection in one coroutine and closing it in another -- which is what a naive
``asyncio.run_coroutine_threadsafe`` façade does -- tears down a cancel scope
from the wrong task and fails at teardown, intermittently, only under load. One
task owns the whole session lifetime and work is fed to it over a queue; that is
the one arrangement where the failure cannot happen.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping, Sequence

import mcp_types as types
from mcp import Client, StdioServerParameters, stdio_client

__all__ = ["DEFAULT_TIMEOUT_S", "HarnessMCPClient", "server_command", "session"]

REPO_ROOT = Path(__file__).resolve().parent.parent

#: Per-call ceiling in the sync façade. Generous: the fixture adapter answers in
#: milliseconds, and the number exists to turn a hung server into a failed test
#: rather than a hung suite.
DEFAULT_TIMEOUT_S = 60.0


def server_command(
    *,
    draft_id: str | None = None,
    adapter: str = "fixture",
    descriptions: str | None = None,
    python: str | None = None,
) -> list[str]:
    """The argv that starts the server. Kept here so tests and callers agree."""
    argv = [python or sys.executable, "-m", "mcp_server", "--adapter", adapter]
    if draft_id is not None:
        argv += ["--draft-id", draft_id]
    if descriptions is not None:
        argv += ["--descriptions", descriptions]
    return argv


def _parameters(argv: Sequence[str], env: Mapping[str, str] | None) -> StdioServerParameters:
    # PYTHONPATH rather than a required editable install: the subprocess has to
    # find `harness` and `mcp_server`, and a test that only passes after
    # `pip install -e .` is a test that fails on a fresh clone.
    merged = dict(env or {})
    existing = merged.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    merged["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), existing) if p)
    return StdioServerParameters(command=argv[0], args=list(argv[1:]), env=merged, cwd=str(REPO_ROOT))


@contextlib.asynccontextmanager
async def session(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    errlog: Any = subprocess.DEVNULL,
) -> AsyncIterator[Client]:
    """Spawn the server and yield a connected, initialized ``Client``.

    ``errlog`` defaults to ``DEVNULL`` because the server's stderr is the
    operator channel (``NoesisUnavailable`` lands there) and interleaving it into
    a test runner's output makes a passing run look like a failing one. Pass
    ``sys.stderr`` when debugging a handshake.
    """
    params = _parameters(argv or server_command(), env)
    # ``stdio_client(...)`` is handed to ``Client`` unentered. It satisfies the
    # SDK's ``Transport`` protocol -- an async context manager yielding a
    # (read, write) stream pair -- and ``Client`` enters it itself. Entering it
    # here and passing the streams is the obvious-looking mistake; ``Client``
    # then tries to ``__aenter__`` a tuple.
    async with Client(stdio_client(params, errlog=errlog)) as client:
        yield client


class HarnessMCPClient:
    """Synchronous façade over :func:`session`. One instance, one subprocess.

    ``with HarnessMCPClient() as mcp: mcp.list_tools()``. Every method blocks and
    returns the SDK's own result object -- no re-wrapping, because a test that
    asserts on this project's re-wrapping of ``CallToolResult`` is not asserting
    anything about MCP.
    """

    def __init__(
        self,
        argv: Sequence[str] | None = None,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        errlog: Any = subprocess.DEVNULL,
    ) -> None:
        self._argv = list(argv or server_command())
        self._env = dict(env or {})
        self._timeout = timeout
        self._errlog = errlog
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._queue: asyncio.Queue[Any] | None = None
        self._ready: concurrent.futures.Future[None] = concurrent.futures.Future()

    # -- lifecycle ----------------------------------------------------------

    def __enter__(self) -> "HarnessMCPClient":
        self._thread = threading.Thread(target=self._run, name="mcp-stdio", daemon=True)
        self._thread.start()
        self._ready.result(timeout=self._timeout)
        return self

    def __exit__(self, *_exc: object) -> None:
        loop, queue = self._loop, self._queue
        if loop is not None and queue is not None:
            loop.call_soon_threadsafe(queue.put_nowait, None)
        if self._thread is not None:
            self._thread.join(timeout=self._timeout)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        finally:
            loop.close()

    async def _serve(self) -> None:
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._queue = queue
        try:
            async with session(self._argv, env=self._env, errlog=self._errlog) as client:
                self._ready.set_result(None)
                while True:
                    item = await queue.get()
                    if item is None:
                        return
                    work, future = item
                    try:
                        future.set_result(await work(client))
                    except Exception as exc:  # noqa: BLE001 -- relayed to the caller's thread
                        future.set_exception(exc)
        except Exception as exc:  # noqa: BLE001 -- a spawn/handshake failure must not hang __enter__
            if not self._ready.done():
                self._ready.set_exception(exc)
            else:
                raise

    def _submit(self, work: Callable[[Client], Awaitable[Any]]) -> Any:
        if self._loop is None or self._queue is None:  # pragma: no cover - misuse
            raise RuntimeError("HarnessMCPClient must be used as a context manager")
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (work, future))
        return future.result(timeout=self._timeout)

    # -- the six verbs ------------------------------------------------------

    def list_tools(self) -> types.ListToolsResult:
        return self._submit(lambda client: client.list_tools())

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> types.CallToolResult:
        return self._submit(lambda client: client.call_tool(name, dict(arguments or {})))

    def list_resources(self) -> types.ListResourcesResult:
        return self._submit(lambda client: client.list_resources())

    def read_resource(self, uri: str) -> types.ReadResourceResult:
        return self._submit(lambda client: client.read_resource(uri))

    def list_prompts(self) -> types.ListPromptsResult:
        return self._submit(lambda client: client.list_prompts())

    def get_prompt(self, name: str, arguments: Mapping[str, str] | None = None) -> types.GetPromptResult:
        return self._submit(lambda client: client.get_prompt(name, dict(arguments or {})))

    # -- what the server said about itself ----------------------------------

    def server_info(self) -> types.Implementation | None:
        return self._submit(lambda client: _identity(client.server_info))

    def server_capabilities(self) -> types.ServerCapabilities:
        return self._submit(lambda client: _identity(client.server_capabilities))


async def _identity(value: Any) -> Any:
    """Let a plain property ride the same queue as the async calls."""
    return value
