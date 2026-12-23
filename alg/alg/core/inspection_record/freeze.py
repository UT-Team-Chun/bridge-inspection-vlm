"""Freezing a pre-registered analysis: the project code an entry file runs, and the check of it.

A pre-registration is made final by a ``final.json`` (``infra/onprem-k8s/make_final.py``) that holds the
document's sha256, the sha256 of every project file the analysis runs and of the data files it
fixes. A gate that only checks the files the record happens to list passes silently when one was
left out; ``check_final`` instead derives the files from the entry file's imports (the project
packages ``alg``, ``gateways`` and ``cgm_ml``, and the sandbox's ``s_*`` scripts), followed through
every project module, and refuses unless each one is in the record with the same sha256, as are
the document and the named data files. Standard library only, so that ``make_final.py`` can use it
outside the project's environments.
"""

import ast
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

PACKAGES = {
    "alg": "alg/alg",
    "gateways": "backend/packages/gateways/gateways",
    "cgm_ml": "ml/src/cgm_ml",
}
SANDBOX = "alg/sandbox/ryota"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(name: str, repo: Path) -> Path | None:
    """Return the project file of module ``name`` (a module file or a package's __init__)."""
    parts = name.split(".")
    if parts[0] in PACKAGES:
        base = repo / PACKAGES[parts[0]]
        target = base.joinpath(*parts[1:]) if len(parts) > 1 else base
        for candidate in (target.with_suffix(".py"), target / "__init__.py"):
            if candidate.is_file():
                return candidate
        return None
    if len(parts) == 1 and name.startswith("s_"):
        candidate = repo / SANDBOX / f"{name}.py"
        return candidate if candidate.is_file() else None
    return None


def imported(path: Path) -> set[str]:
    """Absolute module names a file imports (``from a.b import c`` gives ``a.b`` and ``a.b.c``)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def closure(entries: Iterable[Path], repo: Path) -> list[str]:
    """Return the entry files and every project module they import, recursively, repo-relative.

    Each module's parent packages' ``__init__.py`` are included.
    """
    seen: set[Path] = set()
    todo = [Path(e).resolve() for e in entries]
    root = repo.resolve()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for name in imported(path):
            parts = name.split(".")
            for k in range(1, len(parts) + 1):
                found = resolve(".".join(parts[:k]), root)
                if found is not None and found.resolve() not in seen:
                    todo.append(found.resolve())
    return sorted(str(p.relative_to(root)) for p in seen)


def check_final(
    final_path: Path,
    repo: Path,
    entries: Iterable[Path],
    data: Iterable[str] = (),
    files: Iterable[str] = (),
) -> dict[str, object]:
    """Refuse (SystemExit) unless the final record fixes the analysis as it is now.

    The record must name the pre-registration, every file of the entries' closure, every other
    pinned file the caller runs with (``files``: configurations, job scripts, lock files of the
    third-party versions) and every data path, each with its current sha256.
    """
    if not final_path.is_file():
        msg = f"refused: no {final_path}; the pre-registration is not final"
        raise SystemExit(msg)
    final = json.loads(final_path.read_text(encoding="utf-8"))
    document = repo / final["preregistration"]
    if final.get("sha256") != _sha256(document):
        msg = "refused: the pre-registration differs from the version made final"
        raise SystemExit(msg)
    pinned = final.get("code_sha256", {})
    for rel in [*closure(entries, repo), *files]:
        if rel not in pinned:
            msg = f"refused: {rel} runs here but the final record does not pin it"
            raise SystemExit(msg)
        if pinned[rel] != _sha256(repo / rel):
            msg = f"refused: {rel} differs from the code made final"
            raise SystemExit(msg)
    fixed = final.get("data_sha256", {})
    for rel in data:
        if rel not in fixed:
            msg = f"refused: the final record does not fix {rel}"
            raise SystemExit(msg)
        if not (repo / rel).is_file() or fixed[rel] != _sha256(repo / rel):
            msg = f"refused: {rel} differs from the data made final"
            raise SystemExit(msg)
    return final
