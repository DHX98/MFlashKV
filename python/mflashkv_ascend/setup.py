from __future__ import annotations

import os
from pathlib import Path

import pybind11
from setuptools import Extension, find_packages, setup

ROOT = Path(__file__).resolve().parent
MFLASHKV_ROOT = Path(os.environ.get("MFLASHKV_ROOT", str(ROOT.parent.parent))).resolve()
ASCEND_HOME = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))

ext_modules = [
    Extension(
        "mflashkv_ascend._ext",
        sources=["csrc/mflashkv_ext.cpp"],
        include_dirs=[
            pybind11.get_include(),
            str(ROOT / "csrc"),
            str(MFLASHKV_ROOT / "include"),
            str(ASCEND_HOME / "include"),
        ],
        library_dirs=[
            str(MFLASHKV_ROOT / "build" / "ascend"),
            str(MFLASHKV_ROOT / "build"),
            str(ASCEND_HOME / "lib64"),
            str(ASCEND_HOME / "aarch64-linux" / "lib64"),
        ],
        libraries=["mflashkv_ascend", "ascendcl", "rt", "pthread"],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3", "-fPIC", "-Wall", "-Wextra"],
    )
]

setup(
    name="mflashkv-ascend",
    version="0.2.0",
    packages=find_packages(),
    ext_modules=ext_modules,
)
