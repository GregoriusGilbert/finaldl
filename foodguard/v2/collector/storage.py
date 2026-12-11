"""V2 path checks. Writes outside the V2 root, including V1 dataset paths, are refused."""

from pathlib import Path

from foodguard.v2.collector.config import PROTECTED_RELATIVE_PATHS, V2_SUBDIRECTORIES


class PathIsolationError(ValueError):
    """A path would leave the V2 root or land on a V1 artifact."""


def _contains(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def assert_v2_root(project_root: Path, v2_root: Path) -> Path:
    """Accept data/v2 inside the project, or a root completely outside the project."""
    project = project_root.resolve()
    root = v2_root.resolve()
    for relative in PROTECTED_RELATIVE_PATHS:
        protected = (project / relative).resolve()
        if root == protected or _contains(protected, root):
            raise PathIsolationError(f"V2 root is inside protected path {relative}.")
    default_root = (project / "data" / "v2").resolve()
    if root == default_root or _contains(default_root, root):
        return root
    if _contains(project, root):
        raise PathIsolationError("V2 root must be data/v2 or a directory outside the project.")
    return root


def resolve_v2_path(project_root: Path, v2_root: Path, relative: str) -> Path:
    root = assert_v2_root(project_root, v2_root)
    if not relative or Path(relative).is_absolute():
        raise PathIsolationError("V2 relative paths must stay inside the V2 root.")
    candidate = (root / relative).resolve()
    if not _contains(root, candidate):
        raise PathIsolationError("Path escapes the V2 root.")
    return candidate


def ensure_v2_tree(project_root: Path, v2_root: Path) -> Path:
    root = assert_v2_root(project_root, v2_root)
    root.mkdir(parents=True, exist_ok=True)
    for name in V2_SUBDIRECTORIES:
        (root / name).mkdir(exist_ok=True)
    return root


def write_bytes(project_root: Path, v2_root: Path, relative: str, payload: bytes) -> Path:
    target = resolve_v2_path(project_root, v2_root, relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return target
