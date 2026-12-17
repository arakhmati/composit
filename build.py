import glob
import os
import shutil
from tempfile import TemporaryDirectory

from setuptools.command.build_ext import build_ext
from setuptools.dist import Distribution
from setuptools import Extension

pyimmer = Extension(
    name="pyimmer",
    define_macros=[],
    sources=glob.glob("src/extensions/pyimmer/*.cpp"),
    include_dirs=["vendor/immer/"],
    libraries=[],
    library_dirs=[],
    extra_compile_args=["/O2", "/std:c++latest", "/Zc:__cplusplus"] if os.name == "nt" else ["-O3", "-std=c++26"],
)

ext_modules = [pyimmer]


def build():
    # The experimental extension is not used by composit itself.
    enabled = os.environ.get("COMPOSIT_BUILD_PYIMMER", "0" if os.name == "nt" else "1")
    if enabled == "0":
        return
    if not os.path.isdir("vendor/immer/immer"):
        raise RuntimeError("Fetch vendor/immer first; see README, or set COMPOSIT_BUILD_PYIMMER=0")

    distribution = Distribution({"name": "extended", "ext_modules": ext_modules, "packages": []})

    cmd = build_ext(distribution)
    cmd.ensure_finalized()
    cmd.run()

    # Never truncate a library mapped by a running Python process. Publish a
    # complete file on the same filesystem so existing imports stay valid.
    for output in cmd.get_outputs():
        relative_extension = os.path.relpath(output, cmd.build_lib)
        with TemporaryDirectory(dir=os.path.dirname(relative_extension) or ".") as staging:
            staged = shutil.copy(output, staging)
            os.replace(staged, relative_extension)


if __name__ == "__main__":
    build()
