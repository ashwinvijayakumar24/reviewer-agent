"""The harness's read-only tools, exposed over the Model Context Protocol.

``mcp_server.server`` builds the server, ``mcp_server.client`` speaks to it over
stdio, and ``python -m mcp_server`` runs it.

Nothing is imported eagerly. Both submodules import the ``mcp`` SDK, which is an
optional extra (``pip install -e ".[mcp]"``), and ``mcp_server.server`` reaches
for an adapter -- possibly the Noesis-backed one -- when it builds a domain.
Neither cost belongs in ``import mcp_server``. The PEP 562 ``__getattr__`` below
is the same device ``adapters/noesis/__init__.py`` uses for the same reason:
names stay resolvable, resolution stays deferred, and a bare import on a machine
with no SDK and no ``NOESIS_PATH`` costs nothing and raises nothing.
``tests/test_mcp_server.py::test_package_imports_without_the_sdk_or_noesis``
pins that.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_DRAFT_ID",
    "EXCLUDED_TOOLS",
    "HarnessMCPClient",
    "PROFILE_URI_TEMPLATE",
    "REVIEW_PROMPT_NAME",
    "SERVER_NAME",
    "build_server",
    "build_toolbox",
    "harness_name",
    "mcp_tools",
    "serve_stdio",
    "session",
    "wire_name",
]

_SERVER_NAMES = frozenset(
    {
        "DEFAULT_DRAFT_ID",
        "EXCLUDED_TOOLS",
        "PROFILE_URI_TEMPLATE",
        "REVIEW_PROMPT_NAME",
        "SERVER_NAME",
        "build_server",
        "build_toolbox",
        "harness_name",
        "mcp_tools",
        "serve_stdio",
        "wire_name",
    }
)

_CLIENT_NAMES = frozenset({"HarnessMCPClient", "session"})


def __getattr__(name: str):
    if name in _SERVER_NAMES:
        from . import server

        return getattr(server, name)
    if name in _CLIENT_NAMES:
        from . import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
