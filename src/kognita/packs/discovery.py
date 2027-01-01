"""Discover installed control data without executing entry points."""
from importlib import metadata
from pathlib import Path
import re

from kognita.packs.catalog import (
    PACK_NAMES, PackError, content_hash, default_managed_root, default_user_root, read_pack_files,
)
from kognita.packs.scope import read_domain


def installed_controls(*, user_root=None, managed_root=None):
    """Return paths and observed hashes for review only. Never activate on discovery."""
    reserved = {name.casefold() for name in PACK_NAMES}
    for directory in (user_root or default_user_root(), managed_root or default_managed_root()):
        root = Path(directory)
        if root.is_dir():
            reserved.update(p.name.casefold() for p in root.iterdir() if p.is_dir())
    result = {}
    for entry in metadata.entry_points(group="kognita.control_packs"):
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", entry.name)
                or entry.name.casefold() in reserved):
            raise PackError("Duplicate, shadowed or invalid installed control name")
        reserved.add(entry.name.casefold())
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", entry.value, re.ASCII):
            raise PackError("Expected dotted data directory")
        dist = entry.dist
        if dist is None or not dist.files:
            raise PackError("Missing distribution inventory")
        relative = Path(*entry.value.split("."))
        base = Path(dist.locate_file("")).resolve()
        root = base / relative
        if root.resolve() != root or not root.is_dir():
            raise PackError("Unsafe or missing control directory")
        owned = {p.as_posix() for p in dist.files}
        actual = set()
        for path in root.rglob("*"):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise PackError("Unsafe installed control file")
            if path.is_file():
                if (path.relative_to(base).as_posix() not in owned
                        or (path != root / "pack.toml" and path.suffix not in (".yaml", ".yml"))):
                    raise PackError("Expected distribution-owned data files")
                actual.add(path.relative_to(root).as_posix())
        files = read_pack_files(root)
        if set(files) != actual:
            raise PackError("Unexpected installed control data")
        digest = content_hash(files)
        if read_domain(root, expect=digest).pack.name != entry.name:
            raise PackError("Installed control name does not match manifest")
        result[entry.name] = (root, digest)
    return result
