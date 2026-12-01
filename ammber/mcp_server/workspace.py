"""
The workspace: the one directory tree the server may read from and write to.
"""

from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError


class Workspace:
    """
    Resolves user-supplied paths against a root directory and refuses any path
    that ends up outside it (including through symlinks or "..").
    """

    def __init__(self, root):
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"workspace root {str(root)!r} is not a directory")
        self.root = root

    def resolve(self, path):
        """Absolute, symlink-free path for `path` (relative paths are taken from the root)."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.root / p
        p = p.resolve()
        if not p.is_relative_to(self.root):
            raise ToolError(
                f"{path!r} is outside the workspace root {str(self.root)!r}; "
                "use a path inside it (relative paths are taken from the root)"
            )
        return p

    def input_file(self, path, suffixes, max_bytes):
        """
        Resolve an existing file to read, checking its suffix (case-insensitive)
        and size.
        """
        p = self.resolve(path)
        if not p.exists():
            raise ToolError(f"{self.display(p)!r} does not exist in the workspace")
        if not p.is_file():
            raise ToolError(f"{self.display(p)!r} is not a file")
        if p.suffix.lower() not in suffixes:
            raise ToolError(
                f"{self.display(p)!r} has suffix {p.suffix!r}; expected one of {sorted(suffixes)}"
            )
        size = p.stat().st_size
        if size > max_bytes:
            raise ToolError(
                f"{self.display(p)!r} is {size / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.1f} MB"
            )
        return p

    def output_file(self, path, suffixes):
        """
        Resolve a file to write, checking its suffix (case-insensitive) and that
        its directory exists. The file itself may or may not exist.
        """
        p = self.resolve(path)
        if p.suffix.lower() not in suffixes:
            raise ToolError(
                f"{self.display(p)!r} has suffix {p.suffix!r}; expected one of {sorted(suffixes)}"
            )
        if not p.parent.is_dir():
            raise ToolError(f"the directory {self.display(p.parent)!r} does not exist in the workspace")
        if p.exists() and not p.is_file():
            raise ToolError(f"{self.display(p)!r} exists and is not a file")
        return p

    def display(self, p):
        """Path relative to the root, for messages and results."""
        return Path(p).relative_to(self.root).as_posix()
