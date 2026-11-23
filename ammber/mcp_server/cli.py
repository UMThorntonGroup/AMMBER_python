"""
The ammber-mcp command: runs the ammber MCP server over stdio.
"""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ammber-mcp",
        description="Run the ammber MCP server over stdio. Files are read and written "
                    "only inside the workspace root.",
    )
    parser.add_argument("--root", default=".",
                        help="workspace root (default: the current directory)")
    parser.add_argument("--max-points-per-system", type=int, default=None,
                        help="cap on site-fraction points computed by one sample_system call")
    parser.add_argument("--max-points-held", type=int, default=None,
                        help="cap on sampled points held in memory at once")
    args = parser.parse_args(argv)

    try:
        import mcp  # noqa: F401
    except ModuleNotFoundError:
        sys.exit("ammber-mcp needs the MCP SDK: pip install 'ammber[mcp]'")
    from .server import Limits, build_server

    defaults = Limits()
    limits = Limits(
        max_points_per_system=args.max_points_per_system or defaults.max_points_per_system,
        max_points_held=args.max_points_held or defaults.max_points_held,
    )
    try:
        server = build_server(args.root, limits)
    except ValueError as exc:
        sys.exit(f"ammber-mcp: {exc}")
    server.run("stdio")


if __name__ == "__main__":
    main()
