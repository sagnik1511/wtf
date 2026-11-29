#pragma once
#include "world.hpp"
namespace wtfcore {
void vision_defaults(Value &config);
void advance_scent(World &world, const Value &dead);
} // namespace wtfcore
