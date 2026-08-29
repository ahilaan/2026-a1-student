"""
Build script for the compiled C++ core (cpp/*) behind the required
Python entrypoints in retrieve.py. See ../docs/SUBMISSION_INTERFACE.md,
"Compiled extensions" ("Provide submission/setup.py... run python
setup.py build_ext --inplace from inside submission/") for why this
exists and how it's wired in.

Run manually with (from inside this directory):
    cd submission
    python setup.py build_ext --inplace

The student Dockerfile, CI conformance workflow, and course staff's
grading image all run exactly this command, with this file's directory
as the working directory, during image build (network still available
then) — never inside build_index() (which is timed as the
index-build-time efficiency metric at grading time). Source paths and
the extension name below are relative to *this* file's location for
that reason: "cpp/..." and "_core", not "submission/cpp/..." and
"submission._core".
"""
import platform

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# index.cpp's build_from_path() runs its per-document tokenize/stem/
# accumulate work on a small fixed pool of std::thread workers. On
# Linux/macOS that needs -pthread at compile and link; MSVC gets threads
# from the standard library with no extra flag.
_thread_args = [] if platform.system() == "Windows" else ["-pthread"]

ext_modules = [
    Pybind11Extension(
        "_core",
        sorted([
            "cpp/bindings.cpp",
            "cpp/analyzer.cpp",
            "cpp/porter_stemmer.cpp",
            "cpp/index.cpp",
            "cpp/boolean.cpp",
            "cpp/vsm.cpp",
            "cpp/bm25.cpp",
            "cpp/custom_scorer.cpp",
        ]),
        cxx_std=17,
        extra_compile_args=list(_thread_args),
        extra_link_args=list(_thread_args),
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
