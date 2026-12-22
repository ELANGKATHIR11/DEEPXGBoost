"""Cross-platform build helper for DEEPXGBoost's C++17 _core library."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "deepxgboost" / "_core.cpp"
EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
OUT = ROOT / "src" / "deepxgboost" / f"_core{EXT}"


def build() -> Path:
    if not SRC.exists():
        raise FileNotFoundError(f"Missing C++ source: {SRC}")

    # Prefer ziglang if installed in the active Python env
    try:
        import ziglang  # noqa: F401

        cmd = [sys.executable, "-m", "ziglang", "c++", "-O3", "-std=c++17", "-shared", str(SRC), "-o", str(OUT)]
        if sys.platform != "win32":
            cmd.extend(["-fPIC", "-pthread"])
        subprocess.run(cmd, check=True)
        return OUT
    except ImportError:
        pass

    # Fallback to system C++ compiler (g++ / clang++)
    for compiler in ("g++", "clang++"):
        exe = shutil.which(compiler)
        if exe:
            cmd = [exe, "-O3", "-std=c++17", "-shared", "-fPIC", "-pthread", str(SRC), "-o", str(OUT)]
            subprocess.run(cmd, check=True)
            return OUT

    raise RuntimeError("No C++17 compiler found. Install 'ziglang' (pip install ziglang) or g++/clang++.")


if __name__ == "__main__":
    out_path = build()
    print(f"Built C++17 core: {out_path}")
