#pragma once
#include "observation_layout.hpp"
#include <memory>
#include <set>
namespace wtfcore {
struct GEPMatch {
    double distance = 0, similarity = 0, weight = 0, mean_return = 0,
           significance = 0;
    std::int64_t count = 0;
};
class GEPMemory {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit GEPMemory(const Value &config, int capacity = -1,
                       const Value &state = Value{});
    ~GEPMemory();
    GEPMemory(GEPMemory &&) noexcept;
    GEPMemory &operator=(GEPMemory &&) noexcept;
    void add(const std::vector<double> &state, const std::string &action,
             double outcome, const std::string &owner = "");
    void merge(const GEPMemory &other);
    Value checkpoint() const;
    std::vector<GEPMatch>
    neighbors(const std::vector<double> &state, const std::string &action,
              const std::set<std::string> &exclude = {}) const;
    std::vector<double> compact(const std::vector<double> &observation) const;
    const std::vector<std::string> &names() const;
    std::set<std::string> owners() const;
    std::size_t size() const;
};
class GEPPolicy {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit GEPPolicy(const Value &state);
    ~GEPPolicy();
    GEPPolicy(GEPPolicy &&) noexcept;
    GEPPolicy &operator=(GEPPolicy &&) noexcept;
    std::string choose(const std::vector<double> &observation,
                       bool training = true, bool random_baseline = false);
    void learn(const std::vector<double> &observation,
               const std::string &action, double reward,
               const std::vector<double> *next, bool terminated,
               bool truncated);
    Value checkpoint();
    Value model_state();
    Value diagnostics(const std::vector<double> &observation,
                      bool activations = false);
    std::int64_t updates() const;
    void use_world_inputs();
    Value rng_state() const;
    void set_context(const Value &context);
    void set_shared(std::shared_ptr<GEPMemory> memory,
                    const std::string &owner);
    std::shared_ptr<GEPMemory> shared_memory() const;
    Value take_shared_updates();
    void publish_shared_updates(GEPMemory &memory);
    std::string trial_action(const std::vector<double> &observation,
                             Random &rng, Value &memory,
                             const Value &context = Value{},
                             std::vector<double> *preferences = nullptr);
};
Value make_gep_state(const Value &config,
                     const std::vector<std::string> &actions, const Value &rng,
                     const Value &training_rng);
Value merge_gep_parameters(const Value &config, const Value &left,
                           const Value &right);
} // namespace wtfcore
