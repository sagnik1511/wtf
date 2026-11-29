#pragma once
#include "world.hpp"
namespace wtfcore {
void vision_defaults(Value &config);
Value begin_approach_progress(World &world,
                              const std::map<int, std::string> &actions);
void finish_approach_progress(World &world, const Value &before,
                              WorldStep &result);
void advance_scent(World &world, const Value &dead);
} // namespace wtfcore
