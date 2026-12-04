#pragma once
#include "observation_layout.hpp"
#include "value.hpp"
namespace wtfcore {
inline void competition_defaults(Value &config) {
    for (auto &entry : config["species"].fields()) {
        auto &spec = entry.second;
        if (spec.contains("competition") &&
            !std::holds_alternative<Value::ObjectPtr>(
                spec.at("competition").data))
            throw std::runtime_error("competition must be an object");
        Value rules = spec.contains("competition") ? spec.at("competition")
                                                   : Value::object();
        for (const auto &field : rules.fields()) {
            const auto &key = field.first;
            if (key == "enabled" || key == "food" || key == "blocked_path" ||
                key == "aggression") {
                if (!std::holds_alternative<bool>(field.second.data))
                    throw std::runtime_error("competition." + key +
                                             " must be boolean");
            } else if (key == "damage" || key == "energy_cost") {
                const auto &data = field.second.data;
                bool numeric = std::holds_alternative<double>(data) ||
                               std::holds_alternative<std::int64_t>(data) ||
                               std::holds_alternative<std::uint64_t>(data);
                if (!numeric || !std::isfinite(field.second.number()) ||
                    field.second.number() < 0 || field.second.number() > 10000)
                    throw std::runtime_error(
                        "competition." + key +
                        " must be a number between 0 and 10000");
            } else if (key == "mode") {
                if (field.second.str() != "challenge" &&
                    field.second.str() != "preference")
                    throw std::runtime_error("Unknown competition mode");
            } else if (key == "preference_threshold" ||
                       key == "score_temperature") {
                const auto &data = field.second.data;
                bool numeric = std::holds_alternative<double>(data) ||
                               std::holds_alternative<std::int64_t>(data) ||
                               std::holds_alternative<std::uint64_t>(data);
                if (!numeric)
                    throw std::runtime_error(
                        "Preference competition parameters must be numbers");
                double x = field.second.number();
                if (!std::isfinite(x) ||
                    x < (key == "score_temperature" ? 0.000001 : 0.0) ||
                    x > (key == "score_temperature" ? 1000.0 : 1.0))
                    throw std::runtime_error(
                        "Invalid preference competition parameter");
            } else
                throw std::runtime_error("Unknown competition field: " + key);
        }
        if (rules.text("mode", "challenge") == "preference") {
            if (rules.flag("aggression", false))
                throw std::runtime_error(
                    "Preference contests forbid aggression-only fights");
            for (const auto &action : spec.at("allowed_actions").items())
                if (action.str() == "challenge")
                    throw std::runtime_error(
                        "Preference contests replace the challenge action");
        } else if (rules.contains("preference_threshold") ||
                   rules.contains("score_temperature")) {
            throw std::runtime_error(
                "Preference parameters require preference mode");
        }
        if (!rules.contains("enabled"))
            rules["enabled"] = true;
        spec["competition"] = rules;
        if (!rules.flag("enabled"))
            continue;
        if (!rules.contains("damage"))
            rules["damage"] = 5.0;
        if (!rules.contains("energy_cost"))
            rules["energy_cost"] = 1.0;
        for (const auto &key : {"food", "blocked_path", "aggression"})
            if (!rules.contains(key))
                rules[key] = !(std::string(key) == "aggression" &&
                               rules.text("mode") == "preference");
        spec["competition"] = rules;
        if (rules.text("mode") == "preference")
            continue;
        Value old_actions = spec.at("allowed_actions");
        bool present = false;
        for (const auto &action : old_actions.items())
            present |= action.str() == "challenge";
        if (present)
            continue;
        Value actions = old_actions;
        actions.push("challenge");
        spec["allowed_actions"] = actions;
        auto &brain = config["brains"][spec.text("brain")];
        if (brain.integer("observation_version", 1) >= 7 &&
            brain.contains("observation_actions") &&
            equivalent(brain.at("observation_actions"), old_actions))
            brain["observation_actions"] = actions;
    }
    // Derive only referenced compact templates, then validate the final menus.
    // This pass also covers disabled species without rewriting captured
    // restores.
    for (auto &entry : config["brains"].fields()) {
        auto &brain = entry.second;
        if (brain.integer("observation_version", 1) < 7)
            continue;
        Value menu;
        for (const auto &species : config.at("species").fields()) {
            const auto &spec = species.second;
            if (spec.text("brain") != entry.first)
                continue;
            if (menu.null())
                menu = spec.at("allowed_actions");
            else if (!equivalent(menu, spec.at("allowed_actions")))
                throw std::runtime_error(
                    "V7 templates shared across species require identical "
                    "ordered allowed_actions");
        }
        if (menu.null()) {
            if (!brain.contains("observation_actions")) {
                Value canonical = Value::array();
                for (const auto &action : canonical_actions())
                    canonical.push(action);
                brain["observation_actions"] = canonical;
            }
            continue;
        }
        if (!brain.contains("observation_actions"))
            brain["observation_actions"] = menu;
        else if (!equivalent(brain.at("observation_actions"), menu))
            throw std::runtime_error("observation_actions must match the "
                                     "species ordered allowed_actions");
    }
}
} // namespace wtfcore
