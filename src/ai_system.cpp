#include "ai_system.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace ai {

namespace {

/**
 * @brief Escapes quotes and control characters for tiny JSON dumps.
 */
std::string escapeJson(const std::string& input) {
    std::string out;
    for (char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

/**
 * @brief Converts algebraic file/rank pair from 0-based row/col.
 */
std::string toAlgebraicSquare(const chess::Vec2<int>& square) {
    if (square.row < 0 || square.row >= 8 || square.col < 0 || square.col >= 8) {
        return "";
    }
    return std::string{static_cast<char>('a' + square.col), static_cast<char>('8' - square.row)};
}

} // namespace

// ---------------------------------------------------------------------------
// RandomAgent
// ---------------------------------------------------------------------------

RandomAgent::RandomAgent(unsigned seed)
    : rng_(seed) {}

/**
 * @brief Returns readable strategy name.
 */
std::string RandomAgent::name() const {
    return "RandomAgent";
}

/**
 * @brief Clears episode cache at episode start.
 */
void RandomAgent::onEpisodeStart(chess::Side side) {
    side_ = side;
    episode_.clear();
}

/**
 * @brief Picks any legal move uniformly.
 */
std::optional<chess::Move> RandomAgent::selectMove(const chess::Game&,
                                                  const std::vector<chess::Move>& legalMoves,
                                                  chess::Side) {
    if (legalMoves.empty()) {
        return std::nullopt;
    }

    std::uniform_int_distribution<size_t> randomPick(0, legalMoves.size() - 1);
    return legalMoves[randomPick(rng_)];
}

/**
 * @brief Stores transition sample for offline replay/inspection.
 */
void RandomAgent::onOwnMovePlayed(const chess::Board& before,
                                  const chess::Move& move,
                                  const chess::Board& after,
                                  chess::Side side) {
    episode_.push({before.toStateKey(side), before.moveToAlgebraic(move), after.toStateKey(chess::opposite(side)), 0.0});
}

/**
 * @brief No-op baseline behavior for reward assignment.
 */
void RandomAgent::onGameFinished(std::optional<chess::Side> winner, int plyCount) {
    (void)winner;
    (void)plyCount;
}

/**
 * @brief No model file to write.
 */
void RandomAgent::saveModel(const std::string&) const {}

/**
 * @brief No model file to read.
 */
bool RandomAgent::loadModel(const std::string&) {
    return false;
}

/**
 * @brief Drain transitions after one episode.
 */
std::vector<Sample> RandomAgent::drainEpisode() {
    return episode_.takeAll();
}

// ---------------------------------------------------------------------------
// MaterialAgent
// ---------------------------------------------------------------------------

MaterialAgent::MaterialAgent(unsigned seed)
    : rng_(seed) {}

/**
 * @brief Returns readable strategy name.
 */
std::string MaterialAgent::name() const {
    return "MaterialAgent";
}

/**
 * @brief Resets history at episode start.
 */
void MaterialAgent::onEpisodeStart(chess::Side side) {
    side_ = side;
    episode_.clear();
}

/**
 * @brief Piece values in centipawn-like units.
 */
int MaterialAgent::pieceValue(chess::PieceKind kind) const {
    switch (kind) {
        case chess::PieceKind::Pawn: return 100;
        case chess::PieceKind::Knight: return 320;
        case chess::PieceKind::Bishop: return 330;
        case chess::PieceKind::Rook: return 500;
        case chess::PieceKind::Queen: return 900;
        case chess::PieceKind::King: return 20000;
    }
    return 0;
}

/**
 * @brief Greedy by captured material. Ties are broken randomly.
 */
std::optional<chess::Move> MaterialAgent::selectMove(const chess::Game& game,
                                                    const std::vector<chess::Move>& legalMoves,
                                                    chess::Side side) {
    (void)game;
    (void)side;

    if (legalMoves.empty()) {
        return std::nullopt;
    }

    int bestScore = std::numeric_limits<int>::min();
    std::vector<chess::Move> bestMoves;

    const auto& board = game.board();
    for (const auto& move : legalMoves) {
        int score = 0;
        const auto target = board.pieceAt(move.to);
        if (target.has_value()) {
            score = pieceValue(target->kind);
        }

        if (score > bestScore) {
            bestScore = score;
            bestMoves = {move};
        } else if (score == bestScore) {
            bestMoves.push_back(move);
        }
    }

    std::uniform_int_distribution<size_t> randomPick(0, bestMoves.size() - 1);
    return bestMoves[randomPick(rng_)];
}

/**
 * @brief Stores transition sample.
 */
void MaterialAgent::onOwnMovePlayed(const chess::Board& before,
                                   const chess::Move& move,
                                   const chess::Board& after,
                                   chess::Side side) {
    episode_.push({before.toStateKey(side), before.moveToAlgebraic(move), after.toStateKey(chess::opposite(side)), 0.0});
}

/**
 * @brief No-op reward handling (placeholder for future heuristics).
 */
void MaterialAgent::onGameFinished(std::optional<chess::Side> winner, int plyCount) {
    (void)winner;
    (void)plyCount;
}

/**
 * @brief No model file to write.
 */
void MaterialAgent::saveModel(const std::string&) const {}

/**
 * @brief No model file to read.
 */
bool MaterialAgent::loadModel(const std::string&) {
    return false;
}

/**
 * @brief Drain transitions after one episode.
 */
std::vector<Sample> MaterialAgent::drainEpisode() {
    return episode_.takeAll();
}

// ---------------------------------------------------------------------------
// QLearningAgent
// ---------------------------------------------------------------------------

/**
 * @brief Default constructor using a default config.
 */
QLearningAgent::QLearningAgent(unsigned seed)
    : QLearningAgent(Config{}, seed) {}

/**
 * @brief Constructor with explicit config and seed.
 */
QLearningAgent::QLearningAgent(const Config& cfg, unsigned seed)
    : cfg_(cfg), rng_(seed) {}

std::string QLearningAgent::name() const {
    return "QLearningAgent";
}

/**
 * @brief Starts a fresh RL episode.
 */
void QLearningAgent::onEpisodeStart(chess::Side side) {
    side_ = side;
    episode_.clear();
    trajectory_.clear();
}

/**
 * @brief Returns Q(state, action) with default 0 for unseen pair.
 */
double QLearningAgent::qValue(const std::string& state, const std::string& action) const {
    const auto stateIt = qtable_.find(state);
    if (stateIt == qtable_.end()) {
        return 0.0;
    }

    const auto actionIt = stateIt->second.find(action);
    if (actionIt == stateIt->second.end()) {
        return 0.0;
    }

    return actionIt->second;
}

/**
 * @brief Deterministic move key used in Q-table indexing.
 */
std::string QLearningAgent::actionKey(const chess::Move& move) const {
    return toAlgebraicSquare(move.from) + toAlgebraicSquare(move.to);
}

/**
 * @brief Standard Q-learning update rule.
 */
void QLearningAgent::updateQ(const std::string& state,
                            const std::string& action,
                            double reward,
                            const std::string& nextState) {
    double bestFuture = 0.0;
    const auto nextIt = qtable_.find(nextState);
    if (nextIt != qtable_.end()) {
        for (const auto& kv : nextIt->second) {
            if (kv.second > bestFuture) {
                bestFuture = kv.second;
            }
        }
    }

    const double oldValue = qValue(state, action);
    const double target = reward + cfg_.gamma * bestFuture;
    qtable_[state][action] = oldValue + cfg_.alpha * (target - oldValue);
}

/**
 * @brief Picks epsilon-greedy action.
 */
std::optional<chess::Move> QLearningAgent::selectMove(const chess::Game& game,
                                                     const std::vector<chess::Move>& legalMoves,
                                                     chess::Side side) {
    if (legalMoves.empty()) {
        return std::nullopt;
    }

    const auto state = game.board().toStateKey(side);

    std::uniform_real_distribution<double> exploreRoll(0.0, 1.0);
    const bool explore = exploreRoll(rng_) < cfg_.epsilon;
    if (explore) {
        std::uniform_int_distribution<size_t> randomPick(0, legalMoves.size() - 1);
        return legalMoves[randomPick(rng_)];
    }

    double best = -1e12;
    std::vector<chess::Move> bestMoves;
    for (const auto& move : legalMoves) {
        const auto score = qValue(state, actionKey(move));
        if (score > best) {
            best = score;
            bestMoves = {move};
        } else if (score == best) {
            bestMoves.push_back(move);
        }
    }

    std::uniform_int_distribution<size_t> randomPick(0, bestMoves.size() - 1);
    return bestMoves[randomPick(rng_)];
}

/**
 * @brief Logs transition and keep trajectory for bootstrap updates.
 */
void QLearningAgent::onOwnMovePlayed(const chess::Board& before,
                                     const chess::Move& move,
                                     const chess::Board& after,
                                     chess::Side side) {
    const auto beforeState = before.toStateKey(side);
    const auto afterState = after.toStateKey(chess::opposite(side));

    trajectory_.push_back({beforeState, actionKey(move), afterState});
    episode_.push({beforeState, before.moveToAlgebraic(move), afterState, 0.0});
}

/**
 * @brief Applies terminal reward, updates Q table and decays epsilon.
 */
void QLearningAgent::onGameFinished(std::optional<chess::Side> winner, int plyCount) {
    (void)plyCount;

    if (!side_.has_value()) {
        trajectory_.clear();
        return;
    }

    double terminalReward = 0.0;
    if (winner.has_value()) {
        terminalReward = (*winner == *side_) ? 1.0 : -1.0;
    }

    double reward = terminalReward;
    for (auto it = trajectory_.rbegin(); it != trajectory_.rend(); ++it) {
        updateQ(it->state, it->action, reward, it->nextState);
        reward *= cfg_.gamma;
    }

    trajectory_.clear();
    cfg_.epsilon = std::max(cfg_.epsilonMin, cfg_.epsilon * cfg_.epsilonDecay);
}

/**
 * @brief Persist model in a simple readable JSON format.
 */
void QLearningAgent::saveModel(const std::string& path) const {
    std::ofstream out(path);
    if (!out) {
        return;
    }

    out << "{\n";
    out << "  \"cfg\": {\n";
    out << "    \"alpha\": " << cfg_.alpha << ",\n";
    out << "    \"gamma\": " << cfg_.gamma << ",\n";
    out << "    \"epsilon\": " << cfg_.epsilon << ",\n";
    out << "    \"epsilonMin\": " << cfg_.epsilonMin << ",\n";
    out << "    \"epsilonDecay\": " << cfg_.epsilonDecay << "\n";
    out << "  },\n";
    out << "  \"qtable\": {\n";

    bool firstState = true;
    for (const auto& [state, stateMap] : qtable_) {
        if (!firstState) {
            out << ",\n";
        }
        firstState = false;

        out << "    \"" << escapeJson(state) << "\": {\n";
        bool firstAction = true;
        for (const auto& [action, value] : stateMap) {
            if (!firstAction) {
                out << ",\n";
            }
            firstAction = false;
            out << "      \"" << escapeJson(action) << "\": " << value;
        }
        out << "\n    }";
    }

    out << "\n  }\n";
    out << "}\n";
}

/**
 * @brief Parses custom JSON structure produced by saveModel().
 */
bool QLearningAgent::loadModel(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }

    const std::string payload((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    parseQEntries(payload, qtable_);
    return true;
}

/**
 * @brief Drain episode samples for persistence.
 */
std::vector<Sample> QLearningAgent::drainEpisode() {
    return episode_.takeAll();
}

/**
 * @brief Current epsilon, useful for UI and logs.
 */
double QLearningAgent::epsilon() const {
    return cfg_.epsilon;
}

/**
 * @brief Parse small map-like JSON fragment "state"->"action":value.
 */
void QLearningAgent::parseQEntries(const std::string& payload,
                                  std::unordered_map<std::string, QState>& out) {
    out.clear();

    const size_t tablePos = payload.find("\"qtable\"");
    if (tablePos == std::string::npos) {
        return;
    }

    size_t stateCursor = payload.find('{', tablePos);
    if (stateCursor == std::string::npos) {
        return;
    }
    ++stateCursor;

    while (stateCursor < payload.size()) {
        const size_t stateStart = payload.find('"', stateCursor);
        if (stateStart == std::string::npos) {
            break;
        }
        const size_t stateEnd = payload.find('"', stateStart + 1);
        if (stateEnd == std::string::npos) {
            break;
        }

        const std::string stateKey = payload.substr(stateStart + 1, stateEnd - stateStart - 1);
        const size_t actionOpen = payload.find('{', stateEnd);
        if (actionOpen == std::string::npos) {
            break;
        }
        const size_t actionClose = payload.find('}', actionOpen);
        if (actionClose == std::string::npos) {
            break;
        }

        const auto block = payload.substr(actionOpen + 1, actionClose - actionOpen - 1);
        std::stringstream values(block);
        std::string token;
        while (std::getline(values, token, ',')) {
            const auto keyStart = token.find('"');
            if (keyStart == std::string::npos) {
                continue;
            }
            const auto keyEnd = token.find('"', keyStart + 1);
            if (keyEnd == std::string::npos) {
                continue;
            }
            const auto colon = token.find(':', keyEnd);
            if (colon == std::string::npos) {
                continue;
            }

            const std::string action = token.substr(keyStart + 1, keyEnd - keyStart - 1);
            const double value = std::stod(token.substr(colon + 1));
            out[stateKey][action] = value;
        }

        stateCursor = actionClose + 1;
    }
}

} // namespace ai
