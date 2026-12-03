#pragma once
#include "champions.hpp"
#include "controller.hpp"
#include "cuda_backend.hpp"
#include "world.hpp"
#include <array>
#include <fstream>
#include <functional>
#include <memory>
namespace wtfcore {
class Session {
    std::shared_ptr<CudaBackend> cuda_backend_;
    bool profile_ = false;
    std::array<double, 8> phase_seconds_{};
    Value state_;
    std::map<std::string, std::shared_ptr<GEPMemory>> gep_knowledge_;
    Value gep_knowledge_state() const;
    World world_;
    Champions champions_;
    std::map<int, std::unique_ptr<Controller>> brains_;
    std::map<int, Value> signatures_;
    std::map<int, std::pair<std::int64_t, Value>> model_cache_;
    Value model_state(int id);
    std::map<int, std::vector<double>> observations_;
    Value last_record_;
    bool finished_ = false;
    std::int64_t retired_ = 0;
    Value inherited_;
    std::int64_t capture_index_ = 1;
    int last_capture_ = 0, last_diagnostic_ = 0;
    void step();
    void finish_early_stopping();
    Value run_owned(int steps, const std::string &path, const Value &options,
                    const std::function<void(const Value &)> &sink);
    void refresh_context(
        const std::map<std::string, std::vector<double>> *contexts = nullptr);

  public:
    explicit Session(const Value &payload);
    void set_training_device(const Value &options);
    Value training_device_status() const;
    std::shared_ptr<CudaBackend> training_backend() const {
        return cuda_backend_;
    }
    void inherit_training_backend(const Session &other) {
        cuda_backend_ = other.cuda_backend_;
    }
    Value run(int steps, const std::string &capture_path, const Value &options);
    Value run_capture(int steps, const Value &options,
                      const std::function<void(const Value &)> &sink);
    // Native-only COW metadata view; never materialize this for batch
    // reporting.
    Value metadata() const;
    void configure_recording(const Value &recording, bool freeze);
    void load_consequences(const Value &state);
    World &world() { return world_; }
    Value champion_entries() const { return champions_.entries(); }
    void set_champion_artifacts(Value artifacts) {
        state_["champion_artifacts"] = std::move(artifacts);
    }
    bool finished() const { return finished_; }
    Value checkpoint_metadata();
    void visit_brains(
        const std::function<void(const std::string &, const Value &)> &sink);
    Value checkpoint();
    Value observations() const;
    Value snapshot(bool diagnostics = false, bool activations = false);
    std::int64_t updates() const;
};
void write_json(std::ostream &stream, const Value &value);
} // namespace wtfcore
