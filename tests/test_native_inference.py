"""Exact no-tape native inference with bounded temporary allocation work."""

# The regression builds a standalone native probe; fixture names describe its phases.
# pylint: disable=missing-class-docstring,missing-function-docstring

import json
import os
import shlex
import sys
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from _build_support import configure_compiler

ROOT = Path(__file__).resolve().parents[1]
PROBE = r"""
#include "wtf/native/core/dense.hpp"
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>

static bool counting = false;
static std::size_t allocations = 0, bytes = 0;
void *operator new(std::size_t size) {
    if (counting) { ++allocations; bytes += size; }
    if (void *p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
using namespace wtfcore;
DenseNetwork make_network(const std::vector<std::size_t> &sizes) {
    DenseNetwork network;
    for (std::size_t i = 1; i < sizes.size(); ++i) {
        DenseLayer layer;
        layer.inputs = sizes[i - 1];
        layer.weights.resize(sizes[i - 1] * sizes[i]);
        layer.bias.resize(sizes[i]);
        for (std::size_t j = 0; j < layer.weights.size(); ++j)
            layer.weights[j] = float((int(j % 23) - 11) * .017);
        for (std::size_t j = 0; j < layer.bias.size(); ++j)
            layer.bias[j] = j % 2 ? -.0f : float((int(j % 5) - 2) * .031);
        network.layers.push_back(std::move(layer));
    }
    return network;
}
bool same(const std::vector<double> &left, const std::vector<double> &right) {
    return left.size() == right.size() &&
           (left.empty() || std::memcmp(left.data(), right.data(),
                                       left.size() * sizeof(double)) == 0);
}
int main() {
    std::size_t cases = 0;
    for (const auto &shape : std::vector<std::vector<std::size_t>>{
             {20, 4}, {32, 17, 4}, {128, 64, 32, 16, 4}, {9, 3, 21, 5, 12}}) {
        auto network = make_network(shape);
        for (int variation = 0; variation < 6; ++variation) {
            std::vector<double> observation(shape[0]);
            for (std::size_t i = 0; i < observation.size(); ++i) {
                double value = std::sin(i * .137 + variation * .39);
                observation[i] = variation == 0 ? (i % 2 ? -.0 : .0)
                                     : variation == 5 ? value * 1e12 : value;
            }
            auto before = network.checkpoint();
            const auto reference = network.forward(observation).back();
            if (!same(reference, network.predict(observation))) return 1;
            ++cases;
            for (std::size_t start = 0; start <= shape.back(); ++start) {
                std::size_t stop = std::min(shape.back(), start + 2);
                DenseNetwork::Tape tape;
                network.forward_into(observation, tape, start, stop);
                if (!same(tape.back(), network.predict_range(observation,
                                                             start, stop)))
                    return 2;
                ++cases;
            }
            if (!same({reference.back()}, {network.value(observation)})) return 3;
            if (!equivalent(before, network.checkpoint())) return 4;
        }
    }
    auto network = make_network({128, 64, 32, 16, 4});
    std::vector<double> observation(128, .25);
    allocations = bytes = 0;
    counting = true;
    auto reference_tape = network.forward(observation);
    std::vector<double> reference = reference_tape.back();
    counting = false;
    auto full_count = allocations, full_bytes = bytes;
    allocations = bytes = 0;
    counting = true;
    auto prediction = network.predict(observation);
    counting = false;
    auto lean_count = allocations, lean_bytes = bytes;
    if (!same(reference, prediction)) return 5;
    if (!(lean_count < full_count && lean_bytes < full_bytes)) return 6;
    bool empty_rejected = false, input_rejected = false, range_rejected = false;
    try { DenseNetwork{}.predict({}); }
    catch (const std::runtime_error &) { empty_rejected = true; }
    try { network.predict({}); }
    catch (const std::runtime_error &) { input_rejected = true; }
    try { network.predict_range(observation, 3, 2); }
    catch (const std::runtime_error &) { range_rejected = true; }
    if (!(empty_rejected && input_rejected && range_rejected)) return 7;
    std::cout << "{\"exact_cases\":" << cases
              << ",\"full_allocations\":" << full_count
              << ",\"lean_allocations\":" << lean_count
              << ",\"full_allocated_bytes\":" << full_bytes
              << ",\"lean_allocated_bytes\":" << lean_bytes << "}\n";
}
"""


@unittest.skipUnless(sys.platform in ("darwin", "linux"), "POSIX C++ allocation probe")
class NativeInferenceTests(unittest.TestCase):
    def test_rolling_prediction_matches_tapes_and_uses_less_allocation(self):
        with patch.dict(os.environ):
            configure_compiler()
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            if shutil.which(compiler[0]) is None:
                self.skipTest("C++ compiler unavailable")
            command = compiler + [
                "-std=c++17",
                "-O2",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-I",
                str(ROOT),
            ]
            if sys.platform == "darwin" and os.environ.get("SDKROOT"):
                command += ["-isysroot", os.environ["SDKROOT"]]
            with tempfile.TemporaryDirectory(prefix="wtf-native-inference-") as folder:
                source = Path(folder) / "inference.cpp"
                program = Path(folder) / "inference"
                source.write_text(PROBE)
                built = subprocess.run(
                    command + [str(source), "-o", str(program)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(0, built.returncode, built.stderr)
                completed = subprocess.run(
                    [str(program)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(0, completed.returncode, completed.stderr)
                report = json.loads(completed.stdout)
                self.assertGreater(report["exact_cases"], 100)
                self.assertLess(report["lean_allocations"], report["full_allocations"])
                self.assertLess(
                    report["lean_allocated_bytes"], report["full_allocated_bytes"]
                )
