#pragma once
#include "world.hpp"
namespace wtfcore {
inline bool eats_resources(const Value &spec) {
    return spec.get("feeding").flag("resources",
                                    spec.text("diet") == "resource" ||
                                        spec.text("diet") == "omnivore");
}
inline bool can_hunt(const Value &spec, const std::string &target_name,
                     const Value &target, bool physical = false) {
    if (spec.contains("feeding"))
        return spec.at("feeding").get("prey").contains(target_name);
    return target.text("diet") == "resource" &&
           (physical || spec.text("diet") == "prey");
}
inline bool is_threat(const Value &spec, const std::string &target_name,
                      const Value &target) {
    if (spec.contains("feeding")) {
        const auto &threats = spec.at("feeding").get("threats");
        if (threats.null())
            return false;
        for (const auto &entry : threats.items())
            if (entry.str() == target_name)
                return true;
        return false;
    }
    return spec.text("diet") == "resource" && target.text("diet") == "prey";
}
inline bool resource_allowed(const World &world, const Value &animal, int x,
                             int y) {
    const auto &spec = world.species(animal);
    if (!eats_resources(spec))
        return false;
    if (!spec.contains("habitat"))
        return true;
    auto mode = spec.at("habitat").text("mode", "land");
    return mode == "flying" || (world.depth(x, y) != 0) == (mode == "aquatic");
}
inline Value resource_conversion(const World &world, const Value &animal) {
    const auto &rules = world.species(animal).get("feeding");
    return rules.contains("resource_energy_per_unit")
               ? rules.at("resource_energy_per_unit")
               : (world.body(animal).contains("energy_per_food_unit")
                      ? world.body(animal).at("energy_per_food_unit")
                      : Value(0));
}
inline Value kill_energy(const World &world, const Value &animal,
                         const std::string &target) {
    const auto &rules =
        world.species(animal).get("feeding").get("prey").get(target);
    return rules.contains("energy_per_kill")
               ? rules.at("energy_per_kill")
               : (world.body(animal).contains("energy_per_kill")
                      ? world.body(animal).at("energy_per_kill")
                      : Value(0));
}
inline double feeding_reward_multiplier(const Value &spec,
                                        const std::string &target = "") {
    const auto &rules = spec.get("feeding");
    return target.empty()
               ? rules.num("resource_reward_multiplier", 1)
               : rules.get("prey").get(target).num("reward_multiplier", 1);
}
} // namespace wtfcore
