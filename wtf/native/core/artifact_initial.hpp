#pragma once
#include "value.hpp"
#include <filesystem>
namespace wtfcore {
// Startup-only archive resolution; model bytes never pass through Python.
Value load_initial_models_native(const Value &config,
                                 const std::filesystem::path &root);
} // namespace wtfcore
