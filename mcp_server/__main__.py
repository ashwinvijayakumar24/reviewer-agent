"""``python -m mcp_server`` -- serve the five read-only tools over stdio.

Everything is decided before the first byte of protocol is written. Binding the
domain at startup means a broken Noesis checkout is a non-zero exit with a
sentence on stderr, read by the operator who ran the command, rather than a
server that accepts a connection and then fails every tool call with something a
model will dutifully try to recover from. ``NoesisUnavailable`` is not a
``ToolError`` and this is where that distinction is spent.
"""

from __future__ import annotations

import argparse
import asyncio
import sys


def build_parser() -> argparse.ArgumentParser:
    from mcp_server.server import DEFAULT_DRAFT_ID

    parser = argparse.ArgumentParser(
        prog="python -m mcp_server",
        description="Serve the reviewer harness's five read-only tools over MCP (stdio).",
    )
    parser.add_argument(
        "--draft-id",
        default=DEFAULT_DRAFT_ID,
        help=f"manuscript to bind this server to (default: {DEFAULT_DRAFT_ID})",
    )
    parser.add_argument(
        "--adapter",
        choices=("auto", "fixture", "noesis"),
        default="auto",
        help="domain to bind: auto uses Noesis when NOESIS_PATH resolves, else the "
        "committed fixture bundle (default: auto)",
    )
    parser.add_argument(
        "--descriptions",
        choices=("v1", "v2"),
        default="v2",
        help="tool description set: v1 terse, v2 states cost and failure modes (default: v2)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from adapters.noesis.runtime import NoesisUnavailable
    from mcp_server.server import build_server, build_toolbox, serve_stdio

    try:
        toolbox = build_toolbox(
            args.draft_id, adapter=args.adapter, descriptions=args.descriptions
        )
    except NoesisUnavailable as exc:
        print(f"mcp_server: {exc}", file=sys.stderr)
        return 2

    asyncio.run(serve_stdio(build_server(toolbox)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
