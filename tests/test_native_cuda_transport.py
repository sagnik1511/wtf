"""CPU oracle checks native CUDA transport without claiming GPU validation."""

import os
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

from _build_support import configure_compiler

ROOT = Path(__file__).resolve().parents[1]


def compiler_flags():
    """Resolve the optional C++17 compiler without invoking CUDA tools."""
    configure_compiler()
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        raise unittest.SkipTest("A C++17 compiler is required for the CPU oracle")
    flags = [
        "-std=c++17",
        "-pthread",
        "-O2",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fno-builtin-pow",
        "-I",
        str(ROOT / "wtf/native/core"),
    ]
    return compiler, flags


def build_oracle(directory):
    """Build only the explicit test ABI; callers must inspect actual_cuda=False."""
    compiler, flags = compiler_flags()
    directory = Path(directory)
    library = directory / (
        "cuda_oracle.dylib" if sys.platform == "darwin" else "cuda_oracle.so"
    )
    command = (
        compiler
        + flags
        + [
            "-shared",
            "-fPIC",
            str(ROOT / "tests/native_cuda_oracle.cpp"),
            "-o",
            str(library),
        ]
    )
    subprocess.run(command, check=True, capture_output=True, text=True)
    return library, compiler, flags


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "POSIX optional transport")
class NativeCudaTransportTests(unittest.TestCase):
    """Validate ABI loading, ownership, reductions, invalidation and memory bounds."""

    def test_cpu_oracle_transport_has_no_cuda_runtime_dependency(self):
        """Run a native harness; the result explicitly identifies itself as CPU only."""
        with tempfile.TemporaryDirectory(prefix="wtf-native-cuda-") as directory:
            library, compiler, flags = build_oracle(directory)
            executable = Path(directory) / "transport"
            command = (
                compiler
                + flags
                + [
                    str(ROOT / "tests/native_cuda_transport.cpp"),
                    str(ROOT / "wtf/native/core/cuda_backend.cpp"),
                    "-o",
                    str(executable),
                ]
            )
            if sys.platform == "linux":
                command.append("-ldl")
            subprocess.run(command, check=True, capture_output=True, text=True)
            completed = subprocess.run(
                [str(executable), str(library)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("PASS CPU oracle", completed.stdout)


@unittest.skipUnless(sys.platform in ("linux", "darwin"), "POSIX C++ toolchain")
class NativeCudaKernelHostEmulationTests(unittest.TestCase):
    """Exercise actual kernel indexing/math with CPU launches, never a GPU claim."""

    def test_actual_kernel_bodies_match_reference_in_host_emulation(self):
        """Bounded rewriting changes three launch sites, leaving math bodies intact."""
        source = (ROOT / "wtf/native/_cuda_dense.h").read_text(encoding="utf-8")
        launch = re.compile(
            r"\b(dense_(?:forward_layer|hidden_delta|reduce_gradient)<R>)\s*<<<(.*?)>>>\s*\(",
            re.DOTALL,
        )
        matches = list(launch.finditer(source))
        self.assertEqual(len(matches), 3)
        self.assertEqual(
            {match.group(1).split("<", 1)[0] for match in matches},
            {"dense_forward_layer", "dense_hidden_delta", "dense_reduce_gradient"},
        )
        rewritten, count = launch.subn(r"cpu_launch(\1, \2, ", source)
        self.assertEqual(count, 3)
        self.assertNotIn("<<<", rewritten)
        self.assertNotIn(">>>", rewritten)
        compiler, flags = compiler_flags()
        with tempfile.TemporaryDirectory(
            prefix="wtf-cuda-host-emulation-"
        ) as directory:
            header = Path(directory) / "emulated_cuda_dense.h"
            header.write_text(rewritten, encoding="utf-8")
            executable = Path(directory) / "kernel_emulation"
            command = (
                compiler
                + flags
                + [
                    "-I",
                    str(ROOT / "wtf/native"),
                    f'-DWTF_CUDA_EMULATED_HEADER="{header}"',
                    str(ROOT / "tests/native_cuda_kernel_emulation.cpp"),
                    "-o",
                    str(executable),
                ]
            )
            subprocess.run(command, check=True, capture_output=True, text=True)
            completed = subprocess.run(
                [str(executable)], check=True, capture_output=True, text=True
            )
            self.assertIn("PASS host kernel emulation", completed.stdout)
