"""Run the MCP server over stdio: `python -m triage.mcp_server` (see docs/mcp.md)."""

from __future__ import annotations

import logging
import os

from triage.mcp_server.backends import real_deps
from triage.mcp_server.labels import ROOT
from triage.mcp_server.server import build_server


def main() -> None:
    logging.basicConfig(level=logging.INFO)  # stderr only: stdout carries the protocol
    os.chdir(ROOT)  # data and .env are found whatever folder the client started us from
    build_server(real_deps()).run("stdio")


if __name__ == "__main__":
    main()
