#pragma once

#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "ai_factory.hpp"
#include "chess.hpp"

namespace training {

struct DenseReward {
    double materialDelta = 0.0;
    double mobilityDelta = 0.0;
    double centerControlDelta = 0.0;
    double repetitionPenalty = 0.0;
    double terminal = 0.0;
    double pawnBonus = 0.0;
    double total = 0.0;
};

class IDenseRewardModel {
public:
    virtual ~IDenseRewardModel() = default;
    virtual DenseReward evaluate(const chess::Game& before,
                                 const chess::Game& after,
                                 chess::Side side,
                                 std::optional<chess::Side> winner,
                                 int sameStateVisits) const = 0;
};

class DenseRewardModel : public IDenseRewardModel {
public:
    DenseReward evaluate(const chess::Game& before,
                         const chess::Game& after,
                         chess::Side side,
                         std::optional<chess::Side> winner,
                         int sameStateVisits) const override;
};

struct PrioritizedReplayItem {
    ai::Sample sample;
    double priority = 0.0;
};

class IPrioritizedReplayBuffer {
public:
    virtual ~IPrioritizedReplayBuffer() = default;
    virtual void push(const ai::Sample& sample, double priority) = 0;
    virtual std::vector<PrioritizedReplayItem> sampleTop(std::size_t count) const = 0;
    virtual std::size_t size() const = 0;
};

class PrioritizedReplayBuffer : public IPrioritizedReplayBuffer {
public:
    explicit PrioritizedReplayBuffer(std::size_t cap);

    void push(const ai::Sample& sample, double priority) override;
    std::vector<PrioritizedReplayItem> sampleTop(std::size_t count) const override;
    std::size_t size() const override;

private:
    std::size_t capacity_;
    std::vector<PrioritizedReplayItem> items_;
};

enum class CurriculumPhase {
    EndgameFocus,
    MidgameFocus,
    FullGame
};

class ICurriculumScheduler {
public:
    virtual ~ICurriculumScheduler() = default;
    virtual CurriculumPhase phaseForEpisode(int episodeIndex) const = 0;
    virtual void prepareGame(chess::Game& game, CurriculumPhase phase, std::mt19937& rng) const = 0;
};

class ThreePhaseCurriculum : public ICurriculumScheduler {
public:
    CurriculumPhase phaseForEpisode(int episodeIndex) const override;
    void prepareGame(chess::Game& game, CurriculumPhase phase, std::mt19937& rng) const override;
};

struct LeagueModelStats {
    ai::AgentKind kind = ai::AgentKind::Random;
    std::string label;
    double elo = 1200.0;
    int wins = 0;
    int draws = 0;
    int losses = 0;
    int games = 0;
    double avgPly = 0.0;
    double avgScore = 0.0;
    double legalMoveRate = 1.0;
};

struct LeagueGenerationReport {
    int generation = 0;
    std::vector<LeagueModelStats> stats;
    std::string championLabel;
    int totalGames = 0;
    std::size_t replaySize = 0;
};

struct LeagueConfig {
    int gamesPerPair = 4;
    int maxPlyPerGame = 500;
    int threadCount = 4;
    std::size_t replayCapacity = 20000;
    std::vector<ai::AgentKind> population = {
        ai::AgentKind::BoardCompute,
        ai::AgentKind::Hybrid,
        ai::AgentKind::QLearning,
        ai::AgentKind::Material
    };
};

class ILeagueTrainer {
public:
    virtual ~ILeagueTrainer() = default;
    virtual LeagueGenerationReport runGeneration(int generation, const LeagueConfig& cfg) = 0;
};

class LeagueTrainer : public ILeagueTrainer {
public:
    LeagueTrainer(std::string modelsDir, std::string trainingDir);
    LeagueGenerationReport runGeneration(int generation, const LeagueConfig& cfg) override;

private:
    std::string modelsDir_;
    std::string trainingDir_;
};

} // namespace training

