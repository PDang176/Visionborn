"""macOS only: make faiss-cpu share torch's OpenMP runtime, so both can load in one process.

The macOS pip wheels of faiss-cpu and torch each bundle their own copy of LLVM's libomp.dylib.
With both loaded (scripts/02a_build_indices.py, the foundation identifiers, the sandbox) the
second copy aborts the process with "OMP: Error #15 ... libomp.dylib already initialized", and
the suggested KMP_DUPLICATE_LIB_OK=TRUE workaround deadlocks the two runtimes instead.

ensure_single_libomp() replaces faiss's copy with a symlink to torch's, so only one runtime is
ever loaded. pip can't run post-install steps, so src/__init__.py calls this on every import:
it repairs a fresh venv (or one where pip just reinstalled faiss-cpu) once, and afterwards is
a quick check. It must run before faiss is first imported. Windows and Linux are untouched.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Optional


def _package_dir(name: str) -> Optional[Path]:
    """Folder of an installed top-level package, found without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def ensure_single_libomp() -> None:
    if sys.platform != "darwin":
        return
    faiss_dir, torch_dir = _package_dir("faiss"), _package_dir("torch")
    if faiss_dir is None or torch_dir is None:
        return  # Only a clash when both are installed

    faiss_omp = faiss_dir / ".dylibs" / "libomp.dylib"
    torch_omp = torch_dir / "lib" / "libomp.dylib"
    if faiss_omp.is_symlink() or not faiss_omp.is_file() or not torch_omp.is_file():
        return  # Already linked, or a faiss/torch build that doesn't bundle its own copy

    target = os.path.relpath(torch_omp, faiss_omp.parent)
    backup = faiss_omp.with_name("libomp.dylib.bak")
    tmp = faiss_omp.with_name(f"libomp.dylib.{os.getpid()}.tmp")
    try:
        # Keep faiss's original for undoing (delete the link, rename .bak back). os.replace
        # swaps in the link atomically, so parallel processes never see the file missing.
        if not backup.exists():
            try:
                os.link(faiss_omp, backup)
            except FileExistsError:
                pass
        os.symlink(target, tmp)
        os.replace(tmp, faiss_omp)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        warnings.warn(
            f"Could not link faiss's OpenMP runtime to torch's ({exc}). Importing faiss and torch "
            f"in the same process will abort with 'OMP: Error #15'. Fix by hand with:\n"
            f"  mv '{faiss_omp}' '{backup}' && ln -s '{target}' '{faiss_omp}'",
            RuntimeWarning,
            stacklevel=2,
        )
