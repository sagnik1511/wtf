#pragma once
#include "observation_layout.hpp"
#include "world.hpp"
#include <functional>
namespace wtfcore {
std::vector<std::string> gep_scene_names(const Value &config);
std::vector<double> encode_gep_scene(
    World &world, const Value &animal, const Value &config,
    const std::vector<double> &basis, const ObservationLayout &layout,
    const std::function<bool(int, int)> &visible,
    const std::function<int(int, int)> &occupant,
    const std::function<bool(int)> &selected,
    const std::function<bool(const Value &)> &eligible, int sight_limit);
} // namespace wtfcore
