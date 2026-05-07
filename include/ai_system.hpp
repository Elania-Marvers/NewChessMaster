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
    virtual void onGameFinished(std::optional<chess::Side> winner, int plyCount) = 0;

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
    void onGameFinished(std::optional<chess::Side> winner, int plyCount) override;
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
    void onGameFinished(std::optional<chess::Side> winner, int plyCount) override;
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
        double alpha = 0.15;
        double gamma = 0.95;
        double epsilon = 0.18;
        double epsilonMin = 0.02;
        double epsilonDecay = 0.995;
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
    void onGameFinished(std::optional<chess::Side> winner, int plyCount) override;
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
    };
    std::vector<StepRecord> trajectory_;
};

} // namespace ai
