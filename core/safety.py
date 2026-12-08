"""Risk classification and filesystem boundary enforcement."""

from enum import Enum
import os
from pathlib import Path, PureWindowsPath


class RiskClassification(str, Enum):
    SAFE = "SAFE"
    CONFIRM = "CONFIRM"
    BLOCKED = "BLOCKED"


class SafetyViolation(ValueError):
    """Raised when an operation violates the configured safety boundary."""


def _is_within(path: Path, parent: Path) -> bool:
    try:
        common = os.path.commonpath((str(path), str(parent)))
    except ValueError:
        return False
    return os.path.normcase(common) == os.path.normcase(str(parent))


def _paths_overlap(first: Path, second: Path) -> bool:
    return _is_within(first, second) or _is_within(second, first)


def _default_protected_paths() -> set[Path]:
    protected: set[Path] = {
        Path.home() / ".ssh",
        Path.home() / ".gnupg",
        Path.home() / ".aws",
        Path.home() / ".azure",
        Path.home() / ".kube",
    }
    for variable in (
        "WINDIR",
        "SYSTEMROOT",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMDATA",
    ):
        value = os.environ.get(variable)
        if value:
            protected.add(Path(value))
    for path in ("/etc", "/usr", "/bin", "/sbin", "/boot", "/dev", "/proc",
                 "/sys", "/root", "/var"):
        candidate = Path(path)
        if candidate.exists():
            protected.add(candidate)
    return {path.expanduser().resolve() for path in protected}


class SafetyEngine:
    """Restrict paths to one dedicated workspace and protect system locations."""

    def __init__(
        self,
        workspace: Path | str,
        protected_paths: set[Path] | None = None,
    ) -> None:
        configured_workspace = Path(workspace).expanduser()
        if configured_workspace.is_symlink():
            raise SafetyViolation("The workspace cannot be a symbolic link.")
        self.workspace = configured_workspace.resolve()
        self.protected_paths = _default_protected_paths()
        if protected_paths:
            self.protected_paths.update(
                Path(path).expanduser().resolve() for path in protected_paths
            )
        if any(_paths_overlap(self.workspace, path) for path in self.protected_paths):
            raise SafetyViolation("The configured workspace overlaps a protected directory.")
        self.workspace.mkdir(parents=True, exist_ok=True)

    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a relative path and reject traversal, symlinks, and protected paths."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise SafetyViolation("A relative workspace path is required.")
        path = Path(relative_path)
        windows_path = PureWindowsPath(relative_path)
        if (
            path.is_absolute()
            or path.root
            or path.drive
            or windows_path.is_absolute()
            or windows_path.root
            or windows_path.drive
        ):
            raise SafetyViolation("Absolute paths are not allowed.")
        if any(part == ".." for part in path.parts) or any(
            part == ".." for part in windows_path.parts
        ):
            raise SafetyViolation("Directory traversal is not allowed.")

        current = self.workspace
        for part in path.parts:
            if part in {"", "."}:
                continue
            current = current / part
            if current.is_symlink():
                raise SafetyViolation("Symbolic links are not allowed.")

        resolved = (self.workspace / path).resolve()
        if not _is_within(resolved, self.workspace):
            raise SafetyViolation("Path is outside the workspace.")
        if any(_is_within(resolved, protected) for protected in self.protected_paths):
            raise SafetyViolation("Path is protected.")
        return resolved
