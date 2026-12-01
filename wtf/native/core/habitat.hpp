#pragma once
#include "value.hpp"
namespace wtfcore {
inline std::string habitat_mode(const Value &spec) {
    return spec.get("habitat").text("mode", "land");
}
inline bool habitat_suitable(const Value &spec, double depth) {
    auto mode = habitat_mode(spec);
    return mode == "flying" || (depth != 0) == (mode == "aquatic");
}
inline double habitat_movement_multiplier(const Value &spec) {
    return spec.get("habitat").num("movement_energy_multiplier",
                                   habitat_mode(spec) == "flying" ? 1.5 : 1.0);
}
} // namespace wtfcore
