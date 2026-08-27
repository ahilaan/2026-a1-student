"""
Build script for the compiled C++ core (submission/cpp/*) behind the
required Python entrypoints in submission/retrieve.py. See
docs/SUBMISSION_INTERFACE.md, "Compiled extensions", and
IR_A1_PLAN_README.md, Section 2.2-2.3, for why this exists and how it's
wired in.

Run manually with:
    python setup.py build_ext --inplace

The Dockerfile runs exactly this during `docker build` (network still
available then), never inside build_index() (which is timed as the
index-build-time efficiency metric at grading time).
"""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "submission._core",
        sorted([
            "submission/cpp/bindings.cpp",
            "submission/cpp/analyzer.cpp",
            "submission/cpp/porter_stemmer.cpp",
            "submission/cpp/index.cpp",
            "submission/cpp/boolean.cpp",
            "submission/cpp/vsm.cpp",
            "submission/cpp/bm25.cpp",
            "submission/cpp/custom_scorer.cpp",
        ]),
        cxx_std=17,
    ),
]

setup(
    name="submission_core",
    version="0.1.0",
    description="Compiled C++ core for the A1 sparse-retrieval submission",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
