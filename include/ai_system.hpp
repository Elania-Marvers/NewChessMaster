// Author: Elie Renneson
// AI layer: clean interface + starter implementations + training traces.

#pragma once

#include <functional>
#include <fstream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "chess.hpp"

namespace ai {

// ---------------------------------------------------------------------------
// Generic trace object
// ---------------------------------------------------------------------------

/**
 * @brief Single transition stored during self-play or game play.
 */
struct Sample {
    std::string stateBefore; //!< serialized state key before action
    std::string move;       //!< action (algebraic)
    std::string stateAfter; //!< serialized state key after action
    double reward = 0.0;    //!< scalar reinforcement signal
};

/**
 * @brief Validation result for a board transition proposal.
 */
struct TransitionValidation {
    bool valid = false;
    std::string reason;
    std::optional<chess::Move> inferredMove;
};

// ---------------------------------------------------------------------------
// Generic fixed-size logger
// ---------------------------------------------------------------------------

/**
 * @brief Minimal in-memory ring-ish logger for one-shot dumps.
 *
 * It stores recent transitions and can emit/save JSON arrays for offline
 * analysis or dataset export.
 */
template <typename T>
class RingBuffer {
public:
    /**
     * @brief Append one element.
     */
    void push(const T& value) { data_.push_back(value); }

    /**
     * @brief Extract all elements and clear the buffer.
     */
    std::vector<T> takeAll() {
        auto out = data_;
        data_.clear();
        return out;
    }

    /**
     * @brief Serialize all elements with callback.
     *
     * @param toJsonField Function building one JSON object string.
     */
    std::string toJson(const std::function<std::string(const T&)>& toJsonField) const {
        std::string out = "[\n";
        for (size_t i = 0; i < data_.size(); ++i) {
            out += toJsonField(data_[i]);
            if (i + 1 < data_.size()) {
                out += ',';
            }
            out += '\n';
        }
        out += ']';
        return out;
    }

    /**
     * @brief Save current payload into a JSON file.
     */
    bool saveToFile(const std::string& path, const std::function<std::string(const T&)>& toJsonField) const {
        std::ofstream out(path);
        if (!out) {
            return false;
        }
        out << toJson(toJsonField);
        return static_cast<bool>(out);
    }

    /**
     * @brief Clear buffer.
     */
    void clear() { data_.clear(); }

private:
    std::vector<T> data_;
};

// ---------------------------------------------------------------------------
// AI contract
// ---------------------------------------------------------------------------

/**
 * @brief Public interface implemented by every AI strategy.
 */
class IAIPlayer {
public:
    virtual ~IAIPlayer() = default;

    /**
     * @brief Human-readable class name.
     */
    virtual std::string name() const = 0;

    /**
     * @brief Marks start of a new episode. Useful to clear traces.
     */
    virtual void onEpisodeStart(chess::Side side) = 0;

    /**
     * @brief Selects one move from legal candidates.
     *
     * @param game current game snapshot
     * @param legalMoves pre-filtered legal moves for this side
     * @param side actor side
     */
    virtual std::optional<chess::Move> selectMove(
        const chess::Game& game,
        const std::vector<chess::Move>& legalMoves,
        chess::Side side) = 0;

    /**
     * @brief Observer callback after the owning AI has moved.
     */
    virtual void onOwnMovePlayed(const chess::Board& before,
                                const chess::Move& move,
                                const chess::Board& after,
                                chess::Side side) = 0;

    /**
     * @brief Observer callback at terminal state.
     */
    virtual void onGameFinished(std::optional<chess::Side> winner,
                                int plyCount,
                                const chess::Board& finalBoard) = 0;

    /**
     * @brief Persist internal model when available.
     */
    virtual void saveModel(const std::string& path) const = 0;

    /**
     * @brief Load internal model when available.
     */
    virtual bool loadModel(const std::string& path) = 0;

    /**
     * @brief Drain and clear episode traces.
     */
    virtual std::vector<Sample> drainEpisode() = 0;
};

// ---------------------------------------------------------------------------
// Random baseline
// ---------------------------------------------------------------------------

/**
 * @brief Pure random strategy for debugging and smoke tests.
 */
class RandomAgent : public IAIPlayer {
public:
    explicit RandomAgent(unsigned seed = std::random_device{}());

    std::string name() const override;
    void onEpisodeStart(chess::Side side) override;
    std::optional<chess::Move> selectMove(const chess::Game& game,
                                          const std::vector<chess::Move>& legalMoves,
                                          chess::Side side) override;
    void onOwnMovePlayed(const chess::Board& before,
                         const chess::Move& move,
                         const chess::Board& after,
                         chess::Side side) override;
    void onGameFinished(std::optional<chess::Side> winner,
                        int plyCount,
                        const chess::Board& finalBoard) override;
    void saveModel(const std::string& path) const override;
    bool loadModel(const std::string& path) override;
    std::vector<Sample> drainEpisode() override;

private:
    std::mt19937 rng_;
    std::optional<chess::Side> side_;
    RingBuffer<Sample> episode_;
};

// ---------------------------------------------------------------------------
// Material heuristic
// ---------------------------------------------------------------------------

/**
 * @brief Greedy strategy by captured material value.
 */
class MaterialAgent : public IAIPlayer {
public:
    explicit MaterialAgent(unsigned seed = std::random_device{}());

    std::string name() const override;
    void onEpisodeStart(chess::Side side) override;
    std::optional<chess::Move> selectMove(const chess::Game& game,
                                          const std::vector<chess::Move>& legalMoves,
                                          chess::Side side) override;
    void onOwnMovePlayed(const chess::Board& before,
                         const chess::Move& move,
                         const chess::Board& after,
                         chess::Side side) override;
    void onGameFinished(std::optional<chess::Side> winner,
                        int plyCount,
                        const chess::Board& finalBoard) override;
    void saveModel(const std::string& path) const override;
    bool loadModel(const std::string& path) override;
    std::vector<Sample> drainEpisode() override;

private:
    int pieceValue(chess::PieceKind kind) const;

    std::mt19937 rng_;
    std::optional<chess::Side> side_;
    RingBuffer<Sample> episode_;
};

// ---------------------------------------------------------------------------
// Q-learning starter
// ---------------------------------------------------------------------------

/**
 * @brief Minimal tabular Q-learning implementation.
 *
 * This is intentionally lightweight and designed for later extension.
 */
class QLearningAgent : public IAIPlayer {
public:
    struct Config {
        double alpha = 0.18;
        double gamma = 0.985;
        double epsilon = 0.12;
        double epsilonMin = 0.01;
        double epsilonDecay = 0.9992;
    };

    explicit QLearningAgent(unsigned seed = std::random_device{}());
    QLearningAgent(const Config& cfg, unsigned seed);

    std::string name() const override;
    void onEpisodeStart(chess::Side side) override;
    std::optional<chess::Move> selectMove(const chess::Game& game,
                                          const std::vector<chess::Move>& legalMoves,
                                          chess::Side side) override;
    void onOwnMovePlayed(const chess::Board& before,
                         const chess::Move& move,
                         const chess::Board& after,
                         chess::Side side) override;
    void onGameFinished(std::optional<chess::Side> winner,
                        int plyCount,
                        const chess::Board& finalBoard) override;
    void saveModel(const std::string& path) const override;
    bool loadModel(const std::string& path) override;
    std::vector<Sample> drainEpisode() override;

    /**
     * @brief Readable epsilon for monitoring decay.
     */
    double epsilon() const;

private:
    using QState = std::unordered_map<std::string, double>;

    /**
     * @brief Returns Q(state, action) or 0 if unseen.
     */
    double qValue(const std::string& state, const std::string& action) const;

    /**
     * @brief Standard 1-step Q update.
     */
    void updateQ(const std::string& state,
                 const std::string& action,
                 double reward,
                 const std::string& nextState);

    /**
     * @brief Converts legal move to deterministic string key.
     */
    std::string actionKey(const chess::Move& move) const;

    /**
     * @brief Parses lightweight JSON file created by saveModel().
     */
    static void parseQEntries(const std::string& payload,
                             std::unordered_map<std::string, QState>& out);

    Config cfg_;
    mutable std::mt19937 rng_;
    std::optional<chess::Side> side_;

    std::unordered_map<std::string, QState> qtable_;
    RingBuffer<Sample> episode_;

    struct StepRecord {
        std::string state;
        std::string action;
        std::string nextState;
        double immediateReward = 0.0;
    };
    std::vector<StepRecord> trajectory_;
    std::unordered_map<std::string, std::unordered_map<std::string, int>> actionVisits_;
};

/**
 * @brief Checks if "after" can be reached from "before" with one legal move.
 *
 * This is useful for "board in / board out" models to verify outputs and
 * detect impossible transitions.
 */
TransitionValidation validateBoardTransition(const chess::Board& before,
                                             const chess::Board& after,
                                             chess::Side sideToMove);

/**
 * @brief Mixed strategy agent:
 * - random exploration burst
 * - material heuristic bias
 * - Q-learning exploitation
 */
class HybridExplorationAgent : public IAIPlayer {
public:
    struct Config {
        double randomBurst = 0.20;
        double materialBias = 0.25;
    };

    explicit HybridExplorationAgent(unsigned seed = std::random_device{}());
    HybridExplorationAgent(const Config& cfg, unsigned seed);

    std::string name() const override;
    void onEpisodeStart(chess::Side side) override;
    std::optional<chess::Move> selectMove(const chess::Game& game,
                                          const std::vector<chess::Move>& legalMoves,
                                          chess::Side side) override;
    void onOwnMovePlayed(const chess::Board& before,
                         const chess::Move& move,
                         const chess::Board& after,
                         chess::Side side) override;
    void onGameFinished(std::optional<chess::Side> winner,
                        int plyCount,
                        const chess::Board& finalBoard) override;
    void saveModel(const std::string& path) const override;
    bool loadModel(const std::string& path) override;
    std::vector<Sample> drainEpisode() override;
    double epsilon() const;

private:
    Config cfg_;
    std::mt19937 rng_;
    RandomAgent random_;
    MaterialAgent material_;
    QLearningAgent qlearn_;
};

/**
 * @brief Board-compute agent.
 *
 * It encodes the full board, proposes a move from a small network-like
 * parameter vector, validates legality/anti-cheat, and retries with regenerated
 * networks until a legal move is found.
 */
class BoardComputeAgent : public IAIPlayer {
public:
    struct Config {
        int maxRetries = 36;
        double mutationScale = 0.35;
        double exploreRate = 0.10;
        double alpha = 0.16;
        double gamma = 0.985;
    };

    explicit BoardComputeAgent(unsigned seed = std::random_device{}());
    BoardComputeAgent(const Config& cfg, unsigned seed);

    std::string name() const override;
    void onEpisodeStart(chess::Side side) override;
    std::optional<chess::Move> selectMove(const chess::Game& game,
                                          const std::vector<chess::Move>& legalMoves,
                                          chess::Side side) override;
    void onOwnMovePlayed(const chess::Board& before,
                         const chess::Move& move,
                         const chess::Board& after,
                         chess::Side side) override;
    void onGameFinished(std::optional<chess::Side> winner,
                        int plyCount,
                        const chess::Board& finalBoard) override;
    void saveModel(const std::string& path) const override;
    bool loadModel(const std::string& path) override;
    std::vector<Sample> drainEpisode() override;
    std::size_t memoryEntryCount() const;
    /**
     * @brief Enable/disable broader exploration and deeper candidate probing.
     */
    void setAggressiveExploration(bool enabled);
    /**
     * @brief Returns true when aggressive exploration profile is active.
     */
    bool aggressiveExplorationEnabled() const;

private:
    std::vector<double> encodeBoard(const chess::Board& board, chess::Side side) const;
    chess::Move proposeMoveFromNetwork(const std::vector<double>& input) const;
    double moveScoreFromNetwork(const std::vector<double>& input, const chess::Move& move) const;
    std::string actionKey(const chess::Move& move) const;
    bool isMoveLegal(const chess::Move& m, const std::vector<chess::Move>& legalMoves) const;
    void regenerateNetwork();
    void persistSnapshot(double qualityScore, int plyCount) const;
    void reinforceTrajectory(double terminalReward);

    Config cfg_;
    mutable std::mt19937 rng_;
    std::optional<chess::Side> side_;
    std::vector<double> fromWeights_;
    std::vector<double> toWeights_;
    RingBuffer<Sample> episode_;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> memoryScores_;
    struct DecisionRecord {
        std::string state;
        std::string action;
        double immediateReward = 0.0;
    };
    std::vector<DecisionRecord> trajectory_;
    int acceptedMoves_ = 0;
    int episodeAcceptedMoves_ = 0;
    bool aggressiveExploration_ = false;
};

/**
 * @brief One persisted training game summary.
 */
struct EpisodeRecord {
    int gameId = 0;
    int plyCount = 0;
    std::string result;
    int whitePawns = 0;
    int blackPawns = 0;
    double whiteScore = 0.0;
    double blackScore = 0.0;
    std::string finalState;
};

/**
 * @brief Append one game summary line to disk (JSONL).
 */
bool appendEpisodeRecordJsonl(const std::string& path, const EpisodeRecord& record);

/**
 * @brief Append transition samples to disk (JSONL), tagged by game id.
 */
bool appendSamplesJsonl(const std::string& path, int gameId, const std::vector<Sample>& samples);

/**
 * @brief Merge existing board-compute snapshots into one averaged model.
 */
bool mergeBoardComputeNetworksCsv(const std::string& snapshotsPath, const std::string& outputModelPath);

/**
 * @brief Weighted merge where snapshot first column is used as weight.
 */
bool mergeBoardComputeNetworksWeightedCsv(const std::string& snapshotsPath, const std::string& outputModelPath);

} // namespace ai
