#pragma once
#include "dense.hpp"
#include "observation_layout.hpp"
namespace wtfcore {
// Only immutable layout metadata is shared. Each controller owns learned
// arrays.
class LateAdapter {
  public:
    using Vector = std::vector<double>;
    using Gradient = std::vector<Vector>;
    DenseNetwork network;

  private:
    Value config_, moment_layout_, variance_layout_;
    std::shared_ptr<const ObservationLayout> layout_;
    std::vector<std::string> actions_;
    std::vector<std::vector<std::size_t>> offsets_;
    std::vector<float> moment_w_, moment_b_, variance_w_, variance_b_;
    std::int64_t updates_ = 0;
    std::size_t features_ = 0, ready_ = 0;
    double bound_ = 2;

  public:
    LateAdapter(const Value &config, const Value &state,
                const std::vector<std::string> &actions)
        : network(state.at("network")), config_(config),
          moment_layout_(state.at("moments")),
          variance_layout_(state.at("variances")),
          layout_(shared_observation_layout(config)), actions_(actions),
          updates_(state.at("updates").i64()) {
        const auto &l = *layout_;
        if (l.version != 7 || !config.flag("consequence_observation") ||
            l.actions != actions || updates_ < 0)
            throw std::runtime_error("Invalid late consequence contract");
        bound_ = config.at("late_consequence").num("max_adjustment", 2.0);
        if (!std::isfinite(bound_) || bound_ <= 0 || bound_ > 10)
            throw std::runtime_error("Invalid late consequence bound");
        const auto scope = config.text("consequence_scope", "context");
        for (std::size_t i = 0; i < actions.size(); ++i) {
            std::vector<std::size_t> offsets;
            if (!config.get("social_observation").null())
                offsets.push_back(l.physical_width +
                                  4 * action_group(actions[i]));
            for (std::size_t block = 0;
                 block < std::size_t(scope == "both" ? 2 : 1); ++block)
                offsets.push_back(l.consequence_start +
                                  4 * (block * actions.size() + i));
            offsets_.push_back(std::move(offsets));
        }
        features_ = offsets_.at(0).size() * 12;
        ready_ = l.index("Self ready");
        if (network.layers.size() != 1 ||
            network.layers[0].inputs != features_ ||
            network.layers[0].bias.size() != actions.size())
            throw std::runtime_error("Invalid late consequence shape");
        for (auto x : network.layers[0].bias)
            if (x != 0)
                throw std::runtime_error(
                    "Late consequence bias must remain zero");
        moment_w_ = dense_floats(moment_layout_.items().at(0).at("weights"));
        moment_b_ = dense_floats(moment_layout_.items().at(0).at("bias"));
        variance_w_ =
            dense_floats(variance_layout_.items().at(0).at("weights"));
        variance_b_ = dense_floats(variance_layout_.items().at(0).at("bias"));
        for (auto *v : {&moment_w_, &variance_w_})
            if (v->size() != network.layers[0].weights.size())
                throw std::runtime_error("Invalid late optimizer shape");
        for (auto *v : {&moment_b_, &variance_b_})
            if (v->size() != actions.size())
                throw std::runtime_error("Invalid late optimizer bias shape");
        for (auto x : network.layers[0].weights)
            if (!std::isfinite(x))
                throw std::runtime_error("Non-finite late consequence weight");
        for (auto *v : {&moment_w_, &moment_b_})
            for (auto x : *v)
                if (!std::isfinite(x))
                    throw std::runtime_error("Invalid late optimizer moment");
        for (auto *v : {&variance_w_, &variance_b_})
            for (auto x : *v)
                if (!std::isfinite(x) || x < 0)
                    throw std::runtime_error("Invalid late optimizer variance");
        // Biases are deliberately not part of the residual function or its
        // gradient. Nonzero moments would nevertheless move them at the next
        // Adam update.
        for (auto *v : {&moment_b_, &variance_b_})
            for (auto x : *v)
                if (x != 0)
                    throw std::runtime_error(
                        "Late bias optimizer state must remain zero");
    }
    std::size_t physical_width() const { return layout_->physical_width; }
    std::size_t observation_width() const { return layout_->width(); }
    Vector physical(const Vector &obs) const {
        if (obs.size() < observation_width())
            throw std::runtime_error("Invalid late observation width");
        return Vector(obs.begin(), obs.begin() + physical_width());
    }
    std::vector<Vector> feature_rows(const Vector &obs) const {
        const double needs[] = {1.0, std::fmax(0.0, 1 - obs.at(0)),
                                std::fmax(0.0, 1 - obs.at(1)), obs.at(ready_)};
        std::vector<Vector> out;
        out.reserve(actions_.size());
        for (const auto &offsets : offsets_) {
            Vector row;
            row.reserve(features_);
            for (auto offset : offsets)
                for (std::size_t outcome = 1; outcome < 4; ++outcome)
                    for (double need : needs)
                        row.push_back(obs.at(offset) *
                                      obs.at(offset + outcome) * need);
            out.push_back(std::move(row));
        }
        return out;
    }
    Vector residuals(const Vector &obs) const {
        auto rows = feature_rows(obs);
        Vector out(actions_.size());
        const auto &w = network.layers[0].weights;
        for (std::size_t i = 0; i < out.size(); ++i) {
            Sum sum;
            for (std::size_t j = 0; j < features_; ++j)
                sum.add(double(w[i * features_ + j]) * rows[i][j]);
            out[i] = bound_ * std::tanh(sum.result());
        }
        return out;
    }
    Vector adjusted(Vector out, const Vector &obs,
                    std::size_t multiplicity = 1) const {
        if (!multiplicity || out.size() < actions_.size() * multiplicity)
            throw std::runtime_error("Invalid late output width");
        const auto residual = residuals(obs);
        for (std::size_t i = 0; i < actions_.size(); ++i)
            for (std::size_t q = 0; q < multiplicity; ++q)
                out[i * multiplicity + q] += residual[i];
        return out;
    }
    Gradient zeros() const {
        return {Vector(network.layers[0].weights.size()),
                Vector(actions_.size())};
    }
    void accumulate(const Vector &obs, const Vector &derivative,
                    Gradient &gradient, std::size_t multiplicity = 1) const {
        auto rows = feature_rows(obs);
        const auto &w = network.layers[0].weights;
        for (std::size_t i = 0; i < actions_.size(); ++i) {
            Sum sum;
            for (std::size_t j = 0; j < features_; ++j)
                sum.add(double(w[i * features_ + j]) * rows[i][j]);
            double value = std::tanh(sum.result());
            Sum derivative_sum;
            for (std::size_t q = 0; q < multiplicity; ++q)
                derivative_sum.add(derivative.at(i * multiplicity + q));
            double scale =
                derivative_sum.result() * bound_ * (1 - value * value);
            for (std::size_t j = 0; j < features_; ++j)
                gradient[0][i * features_ + j] += scale * rows[i][j];
        }
    }
    void apply(const Gradient &gradient, std::size_t count) {
        if (!count || gradient.size() != 2 ||
            gradient[0].size() != moment_w_.size() ||
            gradient[1].size() != moment_b_.size())
            throw std::runtime_error("Invalid late gradient shape");
        Sum sum;
        bool first_bias = network.layers[0].bias_first;
        for (std::size_t block : {first_bias ? 1U : 0U, first_bias ? 0U : 1U})
            for (double x : gradient[block])
                sum.add(std::pow(x / double(count), 2.0));
        double norm = std::sqrt(sum.result());
        double scale =
            std::fmin(1.0, config_.num("max_grad_norm", 1.0) / (norm + 1e-12)) /
            count;
        if (updates_ == std::numeric_limits<std::int64_t>::max())
            throw std::runtime_error(
                "Late optimizer counter capacity exceeded");
        ++updates_;
        const double c1 = 1 - std::pow(.9, double(updates_));
        const double c2 = 1 - std::pow(.999, double(updates_));
        auto step = [&](std::vector<float> &p, std::vector<float> &m,
                        std::vector<float> &v, const Vector &g) {
            for (std::size_t i = 0; i < p.size(); ++i) {
                double d = g[i] * scale;
                m[i] = float(.9 * double(m[i]) + .1 * d);
                v[i] = float(.999 * double(v[i]) + .001 * d * d);
                p[i] =
                    float(double(p[i]) -
                          config_.num("learning_rate") * (double(m[i]) / c1) /
                              (std::sqrt(double(v[i]) / c2) + 1e-8));
            }
        };
        step(network.layers[0].weights, moment_w_, variance_w_, gradient[0]);
        step(network.layers[0].bias, moment_b_, variance_b_, gradient[1]);
    }
    Value checkpoint() const {
        auto moments = moment_layout_, variances = variance_layout_;
        moments.items()[0]["weights"] = Value::float_array(moment_w_);
        moments.items()[0]["bias"] = Value::float_array(moment_b_);
        variances.items()[0]["weights"] = Value::float_array(variance_w_);
        variances.items()[0]["bias"] = Value::float_array(variance_b_);
        return object({{"network", network.checkpoint()},
                       {"moments", moments},
                       {"variances", variances},
                       {"updates", updates_}});
    }
    Vector parameters() const { return network.parameters(); }
    void set_parameters(const Vector &v) { network.set_parameters(v); }
    Vector tangent(const Vector &obs, const Vector &direction) const {
        auto rows = feature_rows(obs);
        const auto &weights = network.layers[0].weights;
        const std::size_t start =
            network.layers[0].bias_first ? actions_.size() : 0;
        if (direction.size() != weights.size() + actions_.size())
            throw std::runtime_error("Invalid late tangent width");
        Vector out(actions_.size());
        for (std::size_t i = 0; i < out.size(); ++i) {
            Sum value, derivative;
            for (std::size_t j = 0; j < features_; ++j) {
                const auto index = i * features_ + j;
                value.add(double(weights[index]) * rows[i][j]);
                derivative.add(direction[start + index] * rows[i][j]);
            }
            const double t = std::tanh(value.result());
            out[i] = bound_ * (1 - t * t) * derivative.result();
        }
        return out;
    }
};
} // namespace wtfcore
