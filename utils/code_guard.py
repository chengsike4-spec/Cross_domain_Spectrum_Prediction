from pathlib import Path
from typing import List, Sequence


def _is_code_file(path: Path) -> bool:
    return path.suffix in {".py"}


def assert_no_forbidden_token(
    root_dir: str,
    skip_dirs: Sequence[str] = ("outputs", "runs", "__pycache__", ".git", ".idea"),
) -> None:
    """
    Fail fast if legacy post-processing token appears in code files.
    """
    root = Path(root_dir).resolve()
    token = "ca" + "lib"
    hits: List[Path] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in set(skip_dirs) for part in rel_parts):
            continue
        if not _is_code_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1")
        if token in text.lower():
            hits.append(path)

    if hits:
        listed = "\n".join(str(p) for p in sorted(hits))
        raise RuntimeError("Forbidden legacy token found in code files:\n" + listed)

