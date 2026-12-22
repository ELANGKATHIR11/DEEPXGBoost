"""Build configuration for DEEPXGBoost's native C++17 extension."""

from __future__ import annotations

import sys
from setuptools import Extension, setup

if sys.platform == "win32":
    compile_args = ["/O2", "/std:c++17", "/EHsc"]
    link_args: list[str] = []
else:
    compile_args = ["-O3", "-std=c++17", "-pthread"]
    link_args = ["-pthread"]

ext_modules = [
    Extension(
        name="deepxgboost._core",
        sources=["src/deepxgboost/_core.cpp"],
        language="c++",
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )
]

setup(ext_modules=ext_modules)
