#include "artifact_recording.hpp"
#include "artifact_codec.hpp"
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
namespace wtfcore {
namespace {
using Path = std::filesystem::path;
const std::vector<std::string> animal_fields = {"id",
                                                "species",
                                                "x",
                                                "y",
                                                "heading",
                                                "energy",
                                                "health",
                                                "age",
                                                "last_action",
                                                "last_reward",
                                                "parent_id",
                                                "generation",
                                                "last_reproduced_age",
                                                "kills",
                                                "energy_gained",
                                                "statistics_since_age",
                                                "reproduction_due_age",
                                                "mutated",
                                                "mutation_count",
                                                "mutation_weights",
                                                "sex",
                                                "second_parent_id",
                                                "drift_x",
                                                "drift_y",
                                                "mating_intent_until_tick",
                                                "last_mating_failure"};
const std::vector<std::string> resource_fields = {"x", "y", "quantity"};
Value strings(const std::vector<std::string> &input) {
    Value out = Value::array();
    for (const auto &s : input)
        out.push(s);
    return out;
}
bool mapping(const Value &v) {
    return std::holds_alternative<Value::ObjectPtr>(v.data);
}
bool same(const Value &a, const Value &b) {
    if (a.null() || b.null())
        return a.null() && b.null();
    if (a.is_array() || b.is_array()) {
        if (!a.is_array() || !b.is_array() || a.array_size() != b.array_size())
            return false;
        for (std::size_t i = 0; i < a.array_size(); ++i)
            if (!same(a.array_value(i), b.array_value(i)))
                return false;
        return true;
    }
    if (mapping(a) || mapping(b)) {
        if (!mapping(a) || !mapping(b) ||
            a.fields().size() != b.fields().size())
            return false;
        for (const auto &[key, value] : a.fields())
            if (!b.contains(key) || !same(value, b.at(key)))
                return false;
        return true;
    }
    if (a.integer() || b.integer()) {
        if (!a.integer() || !b.integer())
            return false;
        auto signed_a = std::get_if<std::int64_t>(&a.data);
        auto signed_b = std::get_if<std::int64_t>(&b.data);
        if (signed_a && signed_b)
            return *signed_a == *signed_b;
        if (!signed_a && !signed_b)
            return std::get<std::uint64_t>(a.data) ==
                   std::get<std::uint64_t>(b.data);
        if (signed_a)
            return *signed_a >= 0 && static_cast<std::uint64_t>(*signed_a) ==
                                         std::get<std::uint64_t>(b.data);
        return *signed_b >= 0 && std::get<std::uint64_t>(a.data) ==
                                     static_cast<std::uint64_t>(*signed_b);
    }
    if (std::holds_alternative<double>(a.data) ||
        std::holds_alternative<double>(b.data)) {
        if (!std::holds_alternative<double>(a.data) ||
            !std::holds_alternative<double>(b.data))
            return false;
        double x = a.number(), y = b.number();
        return x == y && (x != 0 || std::signbit(x) == std::signbit(y));
    }
    return a.data.index() == b.data.index() && equivalent(a, b);
}
Value map_delta(const Value &old, const Value &current,
                const std::set<std::string> &excluded = {}) {
    Value changed = Value::object(), removed = Value::array(),
          result = Value::object();
    for (const auto &[key, value] : current.fields())
        if (!excluded.count(key) &&
            (!old.contains(key) || !same(old.at(key), value)))
            changed[key] = value;
    for (const auto &[key, value] : old.fields()) {
        (void)value;
        if (!excluded.count(key) && !current.contains(key))
            removed.push(key);
    }
    if (!changed.fields().empty())
        result["set"] = changed;
    if (!removed.items().empty())
        result["drop"] = removed;
    return result;
}
std::string identity(const Value &r, bool animal) {
    return animal ? std::to_string(r.at("id").i64())
                  : std::to_string(r.at("x").i64()) + ":" +
                        std::to_string(r.at("y").i64());
}
Value entity_key(const Value &r, bool animal) {
    return animal ? r.at("id") : array({r.at("x"), r.at("y")});
}
Value entities(const Value &old, const Value &current,
               const std::vector<std::string> &fields, bool animals) {
    std::map<std::string, const Value *> previous, now;
    std::vector<std::string> old_order, new_order;
    for (const auto &v : old.items()) {
        auto k = identity(v, animals);
        if (!previous.emplace(k, &v).second)
            throw std::runtime_error("Duplicate replay entity key");
        old_order.push_back(k);
    }
    for (const auto &v : current.items()) {
        auto k = identity(v, animals);
        if (!now.emplace(k, &v).second)
            throw std::runtime_error("Duplicate replay entity key");
        new_order.push_back(k);
    }
    Value add = Value::array(), replace = Value::array(),
          update = Value::array(), drop = Value::array(),
          result = Value::object();
    for (const auto &k : new_order) {
        const auto &r = *now.at(k);
        auto found = previous.find(k);
        if (found == previous.end()) {
            add.push(r);
            continue;
        }
        const auto &prior = *found->second;
        if (same(prior, r))
            continue;
        bool replace_record = prior.fields().size() != r.fields().size();
        for (const auto &[name, v] : r.fields()) {
            (void)v;
            replace_record |=
                !prior.contains(name) ||
                std::find(fields.begin(), fields.end(), name) == fields.end();
        }
        if (replace_record) {
            replace.push(r);
            continue;
        }
        std::uint64_t mask = 0;
        Value values = Value::array();
        for (std::size_t i = 0; i < fields.size(); ++i)
            if (r.contains(fields[i]) &&
                !same(prior.at(fields[i]), r.at(fields[i]))) {
                mask |= std::uint64_t(1) << i;
                values.push(r.at(fields[i]));
            }
        update.push(array({entity_key(r, animals), Value(mask), values}));
    }
    std::vector<std::string> expected;
    for (const auto &k : old_order)
        if (now.count(k))
            expected.push_back(k);
        else
            drop.push(entity_key(*previous.at(k), animals));
    for (const auto &k : new_order)
        if (!previous.count(k))
            expected.push_back(k);
    if (!add.items().empty())
        result["add"] = add;
    if (!replace.items().empty())
        result["replace"] = replace;
    if (!update.items().empty())
        result["update"] = update;
    if (!drop.items().empty())
        result["drop"] = drop;
    if (new_order != expected) {
        Value order = Value::array();
        for (const auto &k : new_order)
            order.push(entity_key(*now.at(k), animals));
        result["order"] = order;
    }
    return result;
}
std::string padded(int n, int width) {
    std::ostringstream s;
    s << std::setfill('0') << std::setw(width) << n;
    return s.str();
}
Value prepared(Session &s, bool diagnostics, bool activations) {
    Value frame = s.snapshot(diagnostics, activations);
    for (auto key : {"width", "height", "resource_capacity",
                     "aquatic_resources", "obstacles"})
        frame.erase(key);
    if (frame.contains("diagnostics"))
        for (auto &[key, row] : frame["diagnostics"].fields()) {
            (void)key;
            row["tick"] = frame.at("tick");
        }
    return frame;
}
} // namespace
Value replay_delta_header() {
    return object({{"codec", "wtf-delta-v1"},
                   {"animal_fields", strings(animal_fields)},
                   {"resource_fields", strings(resource_fields)}});
}
Value replay_delta(const Value &old, const Value &frame) {
    if (old.null())
        return frame;
    std::set<std::string> excluded;
    for (auto kind : {"animals", "resources"})
        if (old.get(kind).is_array() && frame.get(kind).is_array())
            excluded.insert(kind);
    if (mapping(old.get("metrics")) && mapping(frame.get("metrics")))
        excluded.insert("metrics");
    Value result = map_delta(old, frame, excluded);
    if (excluded.count("metrics")) {
        Value p = map_delta(old.at("metrics"), frame.at("metrics"));
        if (!p.fields().empty())
            result["metrics"] = p;
    }
    for (auto kind : {"animals", "resources"})
        if (excluded.count(kind)) {
            Value p = entities(old.at(kind), frame.at(kind),
                               std::string(kind) == "animals" ? animal_fields
                                                              : resource_fields,
                               std::string(kind) == "animals");
            if (!p.fields().empty())
                result[kind] = p;
        }
    return result;
}
struct ArtifactRecorder::Impl {
    Path folder;
    Value config, options, manifest, previous;
    std::unique_ptr<artifact::OutputFile> output;
    std::unique_ptr<artifact::RecordWriter> binary;
    int run_slot = -1, frames = 0, last_tick = -1;
    bool closed = false;
    Impl(const Path &root, const Value &c, const std::string &mode,
         const Value &o)
        : folder(root / "playback"), config(c), options(o),
          manifest(object({{"recording_version", 1},
                           {"name", c.at("name")},
                           {"mode", mode},
                           {"status", "writing"},
                           {"config", c},
                           {"recording", o},
                           {"storage_compression", o.at("compression")},
                           {"storage_format", o.at("encoding")},
                           {"runs", Value::array()}})) {
        if (o.text("encoding") != "binary" && o.text("encoding") != "delta" &&
            o.text("encoding") != "snapshot")
            throw std::runtime_error("Invalid recording encoding");
        if (o.text("compression") != "xz" && o.text("compression") != "gzip" &&
            o.text("compression") != "none")
            throw std::runtime_error("Invalid recording compression");
        if (o.integer("frames_per_chunk", 64) < 1 ||
            o.integer("frame_every_steps", 1) < 1 ||
            o.integer("diagnostics_every_steps", 10) < 0 ||
            o.integer("record_last_episodes", -1) < -1 ||
            o.integer("compression_level", 6) < 0 ||
            o.integer("compression_level", 6) > 9)
            throw std::runtime_error(
                "Invalid recording cadence or compression level");
        if (!std::filesystem::create_directory(folder))
            throw std::runtime_error("Playback directory already exists");
        publish();
    }
    Value &run() { return manifest["runs"].items().at(run_slot); }
    void publish() {
        artifact::write_json(folder / "recording.json", manifest);
    }
    void open_chunk() {
        bool bin = options.text("encoding") == "binary";
        auto name = "run_" + padded(run().integer("run"), 4) + "_chunk_" +
                    padded(run().integer("chunk_count"), 6) +
                    (bin ? ".bin" : ".json");
        auto compression = options.text("compression");
        if (compression == "xz")
            name += ".xz";
        else if (compression == "gzip")
            name += ".gz";
        auto path = folder / name;
        if (std::filesystem::exists(path))
            throw std::runtime_error("Replay chunk already exists");
        output = std::make_unique<artifact::OutputFile>(
            path, options.integer("compression_level", 6), true);
        frames = 0;
        previous = Value();
        if (bin) {
            binary = std::make_unique<artifact::RecordWriter>(*output);
            binary->write(
                object({{"kind", "replay"}, {"delta", replay_delta_header()}}));
        } else if (options.text("encoding") == "delta") {
            auto text = artifact::json(replay_delta_header());
            text.pop_back();
            output->write(text + ",\"frames\":[");
        } else
            output->write("[");
    }
    void commit() {
        if (!output)
            return;
        if (binary)
            binary->write(object({{"kind", "replay_end"}, {"frames", frames}}));
        else
            output->write(options.text("encoding") == "delta" ? "]}\n" : "]\n");
        binary.reset();
        output->close();
        output.reset();
        previous = Value();
        run()["chunk_count"] = run().integer("chunk_count") + 1;
        run()["frame_count"] = run().integer("frame_count") + frames;
        run()["last_tick"] = last_tick;
        publish();
    }
    void capture(const Value &frame) {
        if (run_slot < 0 || frame.integer("tick") == last_tick)
            return;
        if (!output)
            open_chunk();
        Value packet = options.text("encoding") != "snapshot"
                           ? replay_delta(previous, frame)
                           : frame;
        if (binary)
            binary->write(packet);
        else {
            if (frames)
                output->write(",\n");
            output->write(artifact::json(packet));
        }
        previous = frame;
        ++frames;
        last_tick = frame.integer("tick");
        if (frames >= options.integer("frames_per_chunk", 64))
            commit();
    }
};
ArtifactRecorder::ArtifactRecorder(const Path &folder, const Value &config,
                                   const std::string &mode,
                                   const Value &options)
    : impl_(std::make_unique<Impl>(folder, config, mode, options)) {}
ArtifactRecorder::~ArtifactRecorder() {
    if (impl_ && !impl_->closed) {
        try {
            close(false);
        } catch (...) {
        }
    }
}
bool ArtifactRecorder::active() const { return impl_->run_slot >= 0; }
bool ArtifactRecorder::begin_run(Session &s) {
    end_run();
    auto meta = s.metadata();
    int total = meta.at("config").at("experiment").integer("runs"),
        last = impl_->options.integer("record_last_episodes", -1),
        index = meta.integer("run_index");
    if (last != -1 && index + 1 <= total - std::min(total, last))
        return false;
    Value initialized = Value::object();
    for (const auto &[name, groups] : meta.at("run_initial_models").fields())
        for (const auto &[sex, model] : groups.fields())
            initialized[name][sex] = model.at("provenance");
    auto &w = s.world();
    impl_->manifest["runs"].push(
        object({{"run", index + 1},
                {"seed", w.state.at("seed")},
                {"brain_precision", meta.at("brain_precision")},
                {"obstacles", w.frame.at("obstacles")},
                {"chunk_count", 0},
                {"frame_count", 0},
                {"first_tick", w.tick()},
                {"last_tick", w.tick()},
                {"complete", s.finished()},
                {"initialized_from", initialized}}));
    impl_->run_slot = int(impl_->manifest.at("runs").array_size()) - 1;
    impl_->last_tick = -1;
    impl_->publish();
    capture(prepared(s,
                     impl_->options.integer("diagnostics_every_steps", 10) > 0,
                     impl_->options.flag("record_activations", true)));
    return true;
}
void ArtifactRecorder::capture(const Value &frame) { impl_->capture(frame); }
void ArtifactRecorder::end_run(Session *s) {
    if (!active())
        return;
    if (s) {
        if (s->world().tick() != impl_->last_tick)
            capture(prepared(
                *s, impl_->options.integer("diagnostics_every_steps", 10) > 0,
                impl_->options.flag("record_activations", true)));
        impl_->run()["complete"] = s->finished();
    }
    impl_->commit();
    impl_->publish();
    impl_->run_slot = -1;
}
void ArtifactRecorder::close(bool completed) {
    if (impl_->closed)
        return;
    end_run();
    impl_->manifest["status"] = completed ? "complete" : "interrupted";
    impl_->publish();
    impl_->closed = true;
}
} // namespace wtfcore
