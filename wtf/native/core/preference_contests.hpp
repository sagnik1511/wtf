#pragma once
#include "controller.hpp"
#include "world.hpp"
namespace wtfcore {
bool preference_enabled(const Value &spec);
std::vector<double> preference_scores(const std::vector<double> &scores,
                                      bool probabilities, double temperature,
                                      const std::vector<bool> &mask = {});
std::vector<double> decision_preferences(Controller &brain,
                                         const std::vector<double> &observation,
                                         double temperature,
                                         bool random_baseline = false);
class PreferenceContests {
    World &world_;
    const std::map<int, std::string> &actions_;
    const std::map<int, double> &scores_;
    std::set<int> engaged_, handled_;
    std::vector<std::pair<int, CellPosition>> destinations_;
    int fight(int left, int right, Value &events, const std::string &kind);
    int winner(std::vector<int> ids, Value &events, const std::string &kind);
    bool yield(int mover, int resident, CellPosition destination, Value &events,
               std::map<CellPosition, int> &positions,
               std::set<CellPosition> &occupied);

  public:
    std::set<int> deaths;
    PreferenceContests(World &world, const std::map<int, std::string> &actions,
                       const std::map<int, double> &scores);
    std::vector<int> claimants(const std::vector<int> &ids, Value &events);
    std::vector<int> finish(Value &events);
};
} // namespace wtfcore
