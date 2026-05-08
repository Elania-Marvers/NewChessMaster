#include "ai_system.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <numeric>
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

int countPawns(const chess::Board& board, chess::Side side) {
    int total = 0;
    for (const auto& row : board.grid()) {
        for (const auto& cell : row) {
            if (cell.has_value() && cell->side == side && cell->kind == chess::PieceKind::Pawn) {
                ++total;
            }
        }
    }
    return total;
}

int pieceValue(chess::PieceKind kind) {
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

int boardMaterial(const chess::Board& board, chess::Side side) {
    int total = 0;
    for (const auto& row : board.grid()) {
        for (const auto& cell : row) {
            if (cell.has_value() && cell->side == side) {
                total += pieceValue(cell->kind);
            }
        }
    }
    return total;
}

double immediateRewardForMove(const chess::Board& before,
                              const chess::Move& move,
                              const chess::Board& after,
                              chess::Side side) {
    const auto opp = chess::opposite(side);
    const int matBefore = boardMaterial(before, side) - boardMaterial(before, opp);
    const int matAfter = boardMaterial(after, side) - boardMaterial(after, opp);
    const int matDelta = matAfter - matBefore;

    double reward = 0.004 * static_cast<double>(matDelta);
    const auto movedAfter = after.pieceAt(move.to);
    if (movedAfter.has_value() && movedAfter->kind == chess::PieceKind::Pawn) {
        reward += 0.02;
    }
    if (movedAfter.has_value() && movedAfter->kind == chess::PieceKind::Queen) {
        const auto movedBefore = before.pieceAt(move.from);
        if (movedBefore.has_value() && movedBefore->kind == chess::PieceKind::Pawn) {
            reward += 0.35; // Promotion bonus.
        }
    }
    if ((move.to.row == 3 || move.to.row == 4) && (move.to.col == 3 || move.to.col == 4)) {
        reward += 0.03; // Center control hint.
    }
    return reward;
}

bool squareIsCapturableNext(const chess::Game& position, const chess::Vec2<int>& square, chess::Side attacker) {
    const auto legal = position.allLegalMoves(attacker);
    for (const auto& m : legal) {
        if (m.to == square) {
            return true;
        }
    }
    return false;
}

double tacticalMoveBias(const chess::Game& game, const chess::Move& move, chess::Side side) {
    const auto beforePiece = game.board().pieceAt(move.from);
    if (!beforePiece.has_value()) {
        return 0.0;
    }

    double bias = 0.0;
    const auto captured = game.board().pieceAt(move.to);
    if (captured.has_value() && captured->side != side) {
        bias += static_cast<double>(pieceValue(captured->kind)) * 0.018;
    }

    chess::Game sim = game;
    if (!sim.play(move)) {
        return -10.0;
    }

    const auto movedAfter = sim.board().pieceAt(move.to);
    if (movedAfter.has_value() && movedAfter->kind == chess::PieceKind::Queen) {
        if (beforePiece->kind == chess::PieceKind::Pawn) {
            bias += 7.0; // Pawn promotion.
        }
    }

    if (squareIsCapturableNext(sim, move.to, chess::opposite(side))) {
        bias -= static_cast<double>(pieceValue(beforePiece->kind)) * 0.0085;
    }

    if (sim.isInCheck(chess::opposite(side))) {
        bias += 1.5;
    }

    // Prefer positions where opponent has fewer options.
    const int oppMobility = static_cast<int>(sim.allLegalMoves(chess::opposite(side)).size());
    bias += std::max(0, 28 - oppMobility) * 0.03;
    return bias;
}

std::optional<chess::Side> winnerFromOutcome(const chess::Game& game) {
    if (game.outcome() == chess::Game::Outcome::WhiteWin) {
        return chess::Side::White;
    }
    if (game.outcome() == chess::Game::Outcome::BlackWin) {
        return chess::Side::Black;
    }
    return std::nullopt;
}

double onePlyLookaheadBias(const chess::Game& game,
                           const chess::Move& move,
                           chess::Side side,
                           int maxOpponentSamples) {
    chess::Game sim = game;
    if (!sim.play(move)) {
        return -18.0;
    }

    if (sim.isFinished()) {
        const auto winner = winnerFromOutcome(sim);
        if (winner.has_value()) {
            return (*winner == side) ? 18.0 : -18.0;
        }
        return -2.2; // Draws are acceptable but not exciting.
    }

    const auto opponent = chess::opposite(side);
    const auto oppMoves = sim.allLegalMoves(opponent);
    if (oppMoves.empty()) {
        return sim.isInCheck(opponent) ? 15.0 : 2.5;
    }

    int biggestRecapture = 0;
    const int inspectCount = std::max(1, std::min<int>(maxOpponentSamples, static_cast<int>(oppMoves.size())));
    const double stride = static_cast<double>(oppMoves.size()) / static_cast<double>(inspectCount);
    for (int i = 0; i < inspectCount; ++i) {
        const std::size_t sampledIndex = std::min<std::size_t>(
            static_cast<std::size_t>(std::floor(i * stride)),
            oppMoves.size() - 1
        );
        const auto& oppMove = oppMoves[sampledIndex];
        const auto captured = sim.board().pieceAt(oppMove.to);
        if (captured.has_value() && captured->side == side) {
            biggestRecapture = std::max(biggestRecapture, pieceValue(captured->kind));
        }
    }

    double bias = 0.0;
    if (sim.isInCheck(opponent)) {
        bias += 1.45;
    }
    const int oppMobility = static_cast<int>(oppMoves.size());
    bias += std::max(0, 24 - oppMobility) * 0.055;
    bias -= static_cast<double>(biggestRecapture) * 0.0034;
    return bias;
}

int pieceNobility(chess::PieceKind kind) {
    switch (kind) {
        case chess::PieceKind::Pawn: return 1;
        case chess::PieceKind::Knight: return 3;
        case chess::PieceKind::Bishop: return 3;
        case chess::PieceKind::Rook: return 5;
        case chess::PieceKind::Queen: return 9;
        case chess::PieceKind::King: return 0;
    }
    return 0;
}

int boardNobility(const chess::Board& board, chess::Side side) {
    int total = 0;
    for (const auto& row : board.grid()) {
        for (const auto& cell : row) {
            if (cell.has_value() && cell->side == side) {
                total += pieceNobility(cell->kind);
            }
        }
    }
    return total;
}

double paceBonus(int plyCount) {
    if (plyCount < 250) return 120.0;
    if (plyCount < 500) return 70.0;
    if (plyCount < 750) return 24.0;
    if (plyCount < 1000) return -25.0;
    return -95.0;
}

double winnerTempoBonus(bool won, int plyCount) {
    if (!won) {
        return 0.0;
    }
    if (plyCount < 250) return 460.0;
    if (plyCount < 500) return 280.0;
    if (plyCount < 750) return 140.0;
    if (plyCount < 1000) return 35.0;
    return -180.0;
}

double rawMatchQualityScore(std::optional<chess::Side> winner,
                            chess::Side self,
                            const chess::Board& finalBoard,
                            int plyCount) {
    const bool won = winner.has_value() && *winner == self;
    const bool lost = winner.has_value() && *winner != self;
    const auto opp = chess::opposite(self);

    double base = -120.0;
    if (won) {
        base = 1180.0;
    } else if (lost) {
        base = -1120.0;
    }

    const int materialLead = boardMaterial(finalBoard, self) - boardMaterial(finalBoard, opp);
    const int nobilityLead = boardNobility(finalBoard, self) - boardNobility(finalBoard, opp);
    const int pawnLead = countPawns(finalBoard, self) - countPawns(finalBoard, opp);
    const double pieceAdvantage = 0.34 * static_cast<double>(materialLead) +
                                  17.0 * static_cast<double>(nobilityLead) +
                                  11.0 * static_cast<double>(pawnLead);

    const double tempo = paceBonus(plyCount) + winnerTempoBonus(won, plyCount);
    double drawPenalty = 0.0;
    if (!winner.has_value()) {
        drawPenalty = 90.0 + 0.18 * static_cast<double>(std::max(0, materialLead));
    }
    return base + pieceAdvantage + tempo - drawPenalty;
}

double learningTerminalScore(std::optional<chess::Side> winner,
                             chess::Side self,
                             const chess::Board& finalBoard,
                             int plyCount) {
    if (!winner.has_value()) {
        const auto opp = chess::opposite(self);
        const int lead = boardMaterial(finalBoard, self) - boardMaterial(finalBoard, opp);
        // Draws should not be attractive, especially when materially ahead.
        return -1.1 - 0.0018 * static_cast<double>(std::max(0, lead));
    }

    const double raw = rawMatchQualityScore(winner, self, finalBoard, plyCount);
    // Stronger separation between win/loss to aggressively favor conversion.
    return std::clamp(raw / 210.0, -12.0, 12.0);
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
void RandomAgent::onGameFinished(std::optional<chess::Side> winner,
                                 int plyCount,
                                 const chess::Board& finalBoard) {
    (void)winner;
    (void)plyCount;
    (void)finalBoard;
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
void MaterialAgent::onGameFinished(std::optional<chess::Side> winner,
                                   int plyCount,
                                   const chess::Board& finalBoard) {
    (void)winner;
    (void)plyCount;
    (void)finalBoard;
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
    auto& stateVisits = actionVisits_[state];

    std::vector<std::pair<chess::Move, double>> scored;
    scored.reserve(legalMoves.size());
    int totalVisits = 0;
    for (const auto& m : legalMoves) {
        totalVisits += stateVisits[actionKey(m)];
    }
    const double visitLog = std::log(static_cast<double>(totalVisits) + 2.0);
    for (const auto& move : legalMoves) {
        const std::string key = actionKey(move);
        const int visits = stateVisits[key];
        const double q = qValue(state, key);
        const double tactical = tacticalMoveBias(game, move, side);
        const double ucb = 0.22 * std::sqrt(visitLog / static_cast<double>(visits + 1));
        scored.push_back({move, q + 0.11 * tactical + ucb});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

    std::uniform_real_distribution<double> exploreRoll(0.0, 1.0);
    const bool explore = exploreRoll(rng_) < cfg_.epsilon;
    if (explore) {
        const std::size_t topK = std::max<std::size_t>(1, scored.size() / 3);
        std::uniform_int_distribution<std::size_t> randomPick(0, topK - 1);
        const auto choice = scored[randomPick(rng_)].first;
        ++stateVisits[actionKey(choice)];
        return choice;
    }

    const auto choice = scored.front().first;
    ++stateVisits[actionKey(choice)];
    return choice;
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
    const double immediate = immediateRewardForMove(before, move, after, side);

    trajectory_.push_back({beforeState, actionKey(move), afterState, immediate});
    episode_.push({beforeState, before.moveToAlgebraic(move), afterState, immediate});
}

/**
 * @brief Applies terminal reward, updates Q table and decays epsilon.
 */
void QLearningAgent::onGameFinished(std::optional<chess::Side> winner,
                                    int plyCount,
                                    const chess::Board& finalBoard) {
    if (!side_.has_value()) {
        trajectory_.clear();
        return;
    }

    const double terminalReward = learningTerminalScore(winner, *side_, finalBoard, plyCount);

    double bootstrapped = terminalReward;
    for (auto it = trajectory_.rbegin(); it != trajectory_.rend(); ++it) {
        const double shapedReward = it->immediateReward + cfg_.gamma * bootstrapped;
        updateQ(it->state, it->action, shapedReward, it->nextState);
        bootstrapped = shapedReward;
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

TransitionValidation validateBoardTransition(const chess::Board& before,
                                             const chess::Board& after,
                                             chess::Side sideToMove) {
    chess::Game checker;
    checker.board() = before;
    checker.setTurn(sideToMove);

    const auto legal = checker.allLegalMoves(sideToMove);
    if (legal.empty()) {
        return {false, "no legal move from input board", std::nullopt};
    }

    for (const auto& move : legal) {
        chess::Game sim = checker;
        if (!sim.play(move)) {
            continue;
        }
        if (sim.board().grid() == after.grid()) {
            return {true, "ok", move};
        }
    }

    return {false, "output board is not reachable in one legal move", std::nullopt};
}

HybridExplorationAgent::HybridExplorationAgent(unsigned seed)
    : HybridExplorationAgent(Config{}, seed) {}

HybridExplorationAgent::HybridExplorationAgent(const Config& cfg, unsigned seed)
    : cfg_(cfg),
      rng_(seed),
      random_(seed + 11u),
      material_(seed + 23u),
      qlearn_(seed + 47u) {}

std::string HybridExplorationAgent::name() const {
    return "HybridExplorationAgent";
}

void HybridExplorationAgent::onEpisodeStart(chess::Side side) {
    random_.onEpisodeStart(side);
    material_.onEpisodeStart(side);
    qlearn_.onEpisodeStart(side);
}

std::optional<chess::Move> HybridExplorationAgent::selectMove(const chess::Game& game,
                                                               const std::vector<chess::Move>& legalMoves,
                                                               chess::Side side) {
    if (legalMoves.empty()) {
        return std::nullopt;
    }

    std::uniform_real_distribution<double> roll(0.0, 1.0);
    const double r = roll(rng_);
    if (r < cfg_.randomBurst) {
        return random_.selectMove(game, legalMoves, side);
    }
    if (r < cfg_.randomBurst + cfg_.materialBias) {
        return material_.selectMove(game, legalMoves, side);
    }
    return qlearn_.selectMove(game, legalMoves, side);
}

void HybridExplorationAgent::onOwnMovePlayed(const chess::Board& before,
                                             const chess::Move& move,
                                             const chess::Board& after,
                                             chess::Side side) {
    // Always feed Q-learning with the executed move, even if selected by another policy.
    qlearn_.onOwnMovePlayed(before, move, after, side);
}

void HybridExplorationAgent::onGameFinished(std::optional<chess::Side> winner,
                                            int plyCount,
                                            const chess::Board& finalBoard) {
    qlearn_.onGameFinished(winner, plyCount, finalBoard);
}

void HybridExplorationAgent::saveModel(const std::string& path) const {
    qlearn_.saveModel(path);
}

bool HybridExplorationAgent::loadModel(const std::string& path) {
    return qlearn_.loadModel(path);
}

std::vector<Sample> HybridExplorationAgent::drainEpisode() {
    return qlearn_.drainEpisode();
}

double HybridExplorationAgent::epsilon() const {
    return qlearn_.epsilon();
}

BoardComputeAgent::BoardComputeAgent(unsigned seed)
    : BoardComputeAgent(Config{}, seed) {}

BoardComputeAgent::BoardComputeAgent(const Config& cfg, unsigned seed)
    : cfg_(cfg), rng_(seed), fromWeights_(64, 0.0), toWeights_(64, 0.0) {
    regenerateNetwork();
}

std::string BoardComputeAgent::name() const {
    return "BoardComputeAgent";
}

void BoardComputeAgent::onEpisodeStart(chess::Side side) {
    side_ = side;
    episode_.clear();
    trajectory_.clear();
    episodeAcceptedMoves_ = 0;
}

std::vector<double> BoardComputeAgent::encodeBoard(const chess::Board& board, chess::Side side) const {
    std::vector<double> out;
    out.reserve(64);
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 8; ++col) {
            const auto piece = board.pieceAt({row, col});
            if (!piece.has_value()) {
                out.push_back(0.0);
                continue;
            }
            double v = 0.0;
            switch (piece->kind) {
                case chess::PieceKind::Pawn: v = 1.0; break;
                case chess::PieceKind::Knight: v = 2.0; break;
                case chess::PieceKind::Bishop: v = 3.0; break;
                case chess::PieceKind::Rook: v = 4.0; break;
                case chess::PieceKind::Queen: v = 5.0; break;
                case chess::PieceKind::King: v = 6.0; break;
            }
            out.push_back(piece->side == side ? v : -v);
        }
    }
    return out;
}

chess::Move BoardComputeAgent::proposeMoveFromNetwork(const std::vector<double>& input) const {
    auto scoreOne = [&](const std::vector<double>& w) {
        std::vector<double> s(64, 0.0);
        for (int i = 0; i < 64; ++i) {
            s[i] = input[i] * w[i];
        }
        return s;
    };

    auto fromFuture = std::async(std::launch::async, scoreOne, fromWeights_);
    auto toScores = scoreOne(toWeights_);
    auto fromScores = fromFuture.get();

    const auto fromIdx = static_cast<int>(std::distance(fromScores.begin(),
        std::max_element(fromScores.begin(), fromScores.end())));
    const auto toIdx = static_cast<int>(std::distance(toScores.begin(),
        std::max_element(toScores.begin(), toScores.end())));

    const chess::Vec2<int> from{fromIdx / 8, fromIdx % 8};
    const chess::Vec2<int> to{toIdx / 8, toIdx % 8};
    return {from, to};
}

double BoardComputeAgent::moveScoreFromNetwork(const std::vector<double>& input, const chess::Move& move) const {
    const int fromIdx = move.from.row * 8 + move.from.col;
    const int toIdx = move.to.row * 8 + move.to.col;
    if (fromIdx < 0 || fromIdx >= 64 || toIdx < 0 || toIdx >= 64) {
        return -1e12;
    }
    return input[fromIdx] * fromWeights_[fromIdx] + input[toIdx] * toWeights_[toIdx];
}

std::string BoardComputeAgent::actionKey(const chess::Move& move) const {
    return toAlgebraicSquare(move.from) + toAlgebraicSquare(move.to);
}

bool BoardComputeAgent::isMoveLegal(const chess::Move& m, const std::vector<chess::Move>& legalMoves) const {
    return std::find(legalMoves.begin(), legalMoves.end(), m) != legalMoves.end();
}

void BoardComputeAgent::regenerateNetwork() {
    std::normal_distribution<double> noise(0.0, cfg_.mutationScale);
    for (auto& w : fromWeights_) {
        w = noise(rng_);
    }
    for (auto& w : toWeights_) {
        w = noise(rng_);
    }
}

std::optional<chess::Move> BoardComputeAgent::selectMove(const chess::Game& game,
                                                          const std::vector<chess::Move>& legalMoves,
                                                          chess::Side side) {
    if (legalMoves.empty()) {
        return std::nullopt;
    }

    const auto input = encodeBoard(game.board(), side);
    const std::string state = game.board().toStateKey(side);
    const auto memoryForState = memoryScores_.find(state);
    const auto memoryScore = [&](const chess::Move& move) {
        if (memoryForState == memoryScores_.end()) {
            return 0.0;
        }
        const auto it = memoryForState->second.find(actionKey(move));
        return (it == memoryForState->second.end()) ? 0.0 : it->second;
    };

    std::vector<std::pair<chess::Move, double>> scored;
    scored.reserve(legalMoves.size());
    std::normal_distribution<double> noise(0.0, aggressiveExploration_ ? 0.26 : 0.09);
    for (const auto& move : legalMoves) {
        const double net = moveScoreFromNetwork(input, move);
        const double mem = memoryScore(move);
        const double tactical = tacticalMoveBias(game, move, side);
        scored.push_back({move, mem + net + 0.9 * tactical + noise(rng_)});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

    const std::size_t lookaheadCount = aggressiveExploration_
                                           ? std::min<std::size_t>(12, scored.size())
                                           : std::min<std::size_t>(5, scored.size());
    const double lookaheadWeight = aggressiveExploration_ ? 1.45 : 0.65;
    const int opponentSamples = aggressiveExploration_ ? 14 : 8;
    for (std::size_t i = 0; i < lookaheadCount; ++i) {
        const double lookahead = onePlyLookaheadBias(game, scored[i].first, side, opponentSamples);
        scored[i].second += lookaheadWeight * lookahead;
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.second > b.second; });

    std::uniform_real_distribution<double> exploreRoll(0.0, 1.0);
    const double exploreBase = cfg_.exploreRate + (aggressiveExploration_ ? 0.22 : 0.0);
    const double dynamicExplore = std::clamp(
        exploreBase * std::exp(-0.00010 * acceptedMoves_),
        aggressiveExploration_ ? 0.08 : 0.035,
        aggressiveExploration_ ? 0.78 : 0.52
    );
    const std::size_t topK = aggressiveExploration_
                                 ? std::max<std::size_t>(3, static_cast<std::size_t>(std::ceil(scored.size() * 0.78)))
                                 : std::max<std::size_t>(1, scored.size() / 2);
    const std::size_t boundedTopK = std::min(topK, scored.size());

    const auto pickWeightedFromTop = [&](std::size_t count) {
        const std::size_t n = std::min(count, scored.size());
        if (n == 0) {
            return scored.front().first;
        }
        const double best = scored.front().second;
        std::vector<double> weights(n, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double delta = std::clamp(scored[i].second - best, -40.0, 6.0);
            weights[i] = std::exp(0.22 * delta) + 0.0005;
        }
        std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
        return scored[pick(rng_)].first;
    };

    if (exploreRoll(rng_) < dynamicExplore) {
        return pickWeightedFromTop(boundedTopK);
    }

    const int maxAttempts = aggressiveExploration_
                                ? std::max(cfg_.maxRetries, static_cast<int>(boundedTopK * 3))
                                : cfg_.maxRetries;
    for (int attempt = 0; attempt < maxAttempts; ++attempt) {
        const auto& candidate = scored[static_cast<std::size_t>(attempt) % boundedTopK].first;
        chess::Game sim = game;
        if (!sim.play(candidate)) {
            regenerateNetwork();
            continue;
        }
        const auto validation = validateBoardTransition(game.board(), sim.board(), side);
        if (!validation.valid) {
            regenerateNetwork();
            continue;
        }
        return candidate;
    }

    return pickWeightedFromTop(boundedTopK);
}

void BoardComputeAgent::persistSnapshot(double qualityScore, int plyCount) const {
    std::filesystem::create_directories("models");
    std::ofstream out("models/board_compute_snapshots.csv", std::ios::app);
    if (!out) {
        return;
    }

    out << qualityScore << "," << episodeAcceptedMoves_ << "," << acceptedMoves_ << "," << plyCount;
    for (double w : fromWeights_) out << "," << w;
    for (double w : toWeights_) out << "," << w;
    out << "\n";
}

void BoardComputeAgent::onOwnMovePlayed(const chess::Board& before,
                                        const chess::Move& move,
                                        const chess::Board& after,
                                        chess::Side side) {
    const auto beforeState = before.toStateKey(side);
    const auto action = actionKey(move);
    const auto afterState = after.toStateKey(chess::opposite(side));
    const double immediate = immediateRewardForMove(before, move, after, side);
    episode_.push({beforeState, before.moveToAlgebraic(move), afterState, immediate});
    trajectory_.push_back({beforeState, action, immediate});
    ++acceptedMoves_;
    ++episodeAcceptedMoves_;
}

void BoardComputeAgent::reinforceTrajectory(double terminalReward) {
    double bootstrapped = terminalReward;
    for (auto it = trajectory_.rbegin(); it != trajectory_.rend(); ++it) {
        const double reward = it->immediateReward + cfg_.gamma * bootstrapped;
        double& q = memoryScores_[it->state][it->action];
        q += cfg_.alpha * (reward - q);

        if (it->action.size() == 4) {
            const int fromCol = static_cast<int>(it->action[0] - 'a');
            const int fromRow = static_cast<int>('8' - it->action[1]);
            const int toCol = static_cast<int>(it->action[2] - 'a');
            const int toRow = static_cast<int>('8' - it->action[3]);
            const int fromIdx = fromRow * 8 + fromCol;
            const int toIdx = toRow * 8 + toCol;
            if (fromIdx >= 0 && fromIdx < 64 && toIdx >= 0 && toIdx < 64) {
                fromWeights_[fromIdx] += 0.02 * reward;
                toWeights_[toIdx] += 0.02 * reward;
            }
        }

        bootstrapped = reward;
    }
}

void BoardComputeAgent::onGameFinished(std::optional<chess::Side> winner,
                                       int plyCount,
                                       const chess::Board& finalBoard) {
    if (!side_.has_value()) {
        trajectory_.clear();
        return;
    }
    const double reward = learningTerminalScore(winner, *side_, finalBoard, plyCount);
    const double qualityScore = rawMatchQualityScore(winner, *side_, finalBoard, plyCount);
    reinforceTrajectory(reward);
    persistSnapshot(qualityScore, plyCount);
    trajectory_.clear();
}

void BoardComputeAgent::saveModel(const std::string& path) const {
    std::ofstream out(path);
    if (!out) {
        return;
    }
    for (size_t i = 0; i < fromWeights_.size(); ++i) {
        if (i) out << ",";
        out << fromWeights_[i];
    }
    out << "\n";
    for (size_t i = 0; i < toWeights_.size(); ++i) {
        if (i) out << ",";
        out << toWeights_[i];
    }
    out << "\n";
    out << "#memory\n";
    for (const auto& [state, actions] : memoryScores_) {
        for (const auto& [action, value] : actions) {
            out << state << "\t" << action << "\t" << value << "\n";
        }
    }
}

bool BoardComputeAgent::loadModel(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    auto parseLine = [](const std::string& line) {
        std::vector<double> out;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) out.push_back(std::stod(tok));
        }
        return out;
    };
    std::string l1;
    std::string l2;
    if (!std::getline(in, l1) || !std::getline(in, l2)) {
        return false;
    }
    auto fw = parseLine(l1);
    auto tw = parseLine(l2);
    if (fw.size() != 64 || tw.size() != 64) {
        return false;
    }
    fromWeights_ = std::move(fw);
    toWeights_ = std::move(tw);
    memoryScores_.clear();
    std::string marker;
    if (!std::getline(in, marker)) {
        return true;
    }
    if (marker != "#memory") {
        return true;
    }
    std::string row;
    while (std::getline(in, row)) {
        if (row.empty()) {
            continue;
        }
        std::stringstream ss(row);
        std::string state;
        std::string action;
        std::string valueText;
        if (!std::getline(ss, state, '\t') ||
            !std::getline(ss, action, '\t') ||
            !std::getline(ss, valueText)) {
            continue;
        }
        memoryScores_[state][action] = std::stod(valueText);
    }
    return true;
}

std::vector<Sample> BoardComputeAgent::drainEpisode() {
    return episode_.takeAll();
}

std::size_t BoardComputeAgent::memoryEntryCount() const {
    std::size_t total = 0;
    for (const auto& [state, actions] : memoryScores_) {
        (void)state;
        total += actions.size();
    }
    return total;
}

void BoardComputeAgent::setAggressiveExploration(bool enabled) {
    aggressiveExploration_ = enabled;
}

bool BoardComputeAgent::aggressiveExplorationEnabled() const {
    return aggressiveExploration_;
}

namespace {

struct SnapshotRow {
    double qualityScore = 0.0;
    double episodeAccepted = 0.0;
    double lifetimeAccepted = 0.0;
    double plyCount = 0.0;
    std::vector<double> fromWeights;
    std::vector<double> toWeights;
};

bool parseSnapshotRow(const std::string& line, SnapshotRow& out) {
    std::stringstream ss(line);
    std::string token;
    std::vector<double> values;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            continue;
        }
        try {
            values.push_back(std::stod(token));
        } catch (...) {
            return false;
        }
    }

    if (values.size() < (1 + 64 + 64)) {
        return false;
    }

    const std::size_t weightStart = values.size() - 128;
    if (weightStart == 0) {
        return false;
    }

    out.qualityScore = values[0];
    out.episodeAccepted = (weightStart > 1) ? values[1] : values[0];
    out.lifetimeAccepted = (weightStart > 2) ? values[2] : out.episodeAccepted;
    out.plyCount = (weightStart > 3) ? values[3] : 0.0;

    out.fromWeights.assign(values.begin() + static_cast<long>(weightStart),
                           values.begin() + static_cast<long>(weightStart + 64));
    out.toWeights.assign(values.begin() + static_cast<long>(weightStart + 64),
                         values.begin() + static_cast<long>(weightStart + 128));
    return out.fromWeights.size() == 64 && out.toWeights.size() == 64;
}

std::vector<SnapshotRow> loadSnapshotRows(const std::string& snapshotsPath) {
    std::ifstream in(snapshotsPath);
    if (!in) {
        return {};
    }

    std::vector<SnapshotRow> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        SnapshotRow row;
        if (parseSnapshotRow(line, row)) {
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

bool writeSnapshotRows(const std::string& snapshotsPath, const std::vector<SnapshotRow>& rows) {
    std::ofstream out(snapshotsPath);
    if (!out) {
        return false;
    }

    for (const auto& row : rows) {
        out << row.qualityScore << "," << row.episodeAccepted << "," << row.lifetimeAccepted << "," << row.plyCount;
        for (double w : row.fromWeights) {
            out << "," << w;
        }
        for (double w : row.toWeights) {
            out << "," << w;
        }
        out << "\n";
    }
    return static_cast<bool>(out);
}

bool writeMergedModel(const std::string& outputModelPath,
                      const std::vector<double>& fromWeights,
                      const std::vector<double>& toWeights) {
    std::ofstream out(outputModelPath);
    if (!out) {
        return false;
    }
    for (int i = 0; i < 64; ++i) {
        if (i) out << ",";
        out << fromWeights[static_cast<std::size_t>(i)];
    }
    out << "\n";
    for (int i = 0; i < 64; ++i) {
        if (i) out << ",";
        out << toWeights[static_cast<std::size_t>(i)];
    }
    out << "\n";
    return true;
}

} // namespace

bool mergeBoardComputeNetworksCsv(const std::string& snapshotsPath, const std::string& outputModelPath) {
    const auto rows = loadSnapshotRows(snapshotsPath);
    if (rows.empty()) {
        return false;
    }

    std::vector<double> accFrom(64, 0.0);
    std::vector<double> accTo(64, 0.0);
    for (const auto& row : rows) {
        for (int i = 0; i < 64; ++i) {
            accFrom[static_cast<std::size_t>(i)] += row.fromWeights[static_cast<std::size_t>(i)];
            accTo[static_cast<std::size_t>(i)] += row.toWeights[static_cast<std::size_t>(i)];
        }
    }

    const double count = static_cast<double>(rows.size());
    for (int i = 0; i < 64; ++i) {
        accFrom[static_cast<std::size_t>(i)] /= count;
        accTo[static_cast<std::size_t>(i)] /= count;
    }
    return writeMergedModel(outputModelPath, accFrom, accTo);
}

bool mergeBoardComputeNetworksWeightedCsv(const std::string& snapshotsPath, const std::string& outputModelPath) {
    auto rows = loadSnapshotRows(snapshotsPath);
    if (rows.empty()) {
        return false;
    }

    std::sort(rows.begin(), rows.end(), [](const SnapshotRow& a, const SnapshotRow& b) {
        if (a.qualityScore != b.qualityScore) {
            return a.qualityScore > b.qualityScore;
        }
        if (a.episodeAccepted != b.episodeAccepted) {
            return a.episodeAccepted > b.episodeAccepted;
        }
        return a.lifetimeAccepted > b.lifetimeAccepted;
    });

    std::size_t keepCount = rows.size();
    if (rows.size() > 24) {
        keepCount = std::max<std::size_t>(24, static_cast<std::size_t>(std::ceil(rows.size() * 0.35)));
        keepCount = std::min<std::size_t>(keepCount, 1500);
        keepCount = std::min<std::size_t>(keepCount, rows.size());
    }
    rows.resize(keepCount);

    std::vector<double> accFrom(64, 0.0);
    std::vector<double> accTo(64, 0.0);
    double totalWeight = 0.0;

    for (const auto& row : rows) {
        double weight = std::max(1.0, row.qualityScore);
        weight += 0.25 * std::max(0.0, row.episodeAccepted);
        weight += 0.02 * std::max(0.0, row.lifetimeAccepted);

        if (row.plyCount > 0.0) {
            if (row.plyCount < 250.0) {
                weight *= 1.22;
            } else if (row.plyCount < 500.0) {
                weight *= 1.12;
            } else if (row.plyCount > 1000.0) {
                weight *= 0.82;
            }
        }

        totalWeight += weight;
        for (int i = 0; i < 64; ++i) {
            accFrom[static_cast<std::size_t>(i)] += weight * row.fromWeights[static_cast<std::size_t>(i)];
            accTo[static_cast<std::size_t>(i)] += weight * row.toWeights[static_cast<std::size_t>(i)];
        }
    }

    if (totalWeight <= 0.0) {
        return false;
    }

    for (int i = 0; i < 64; ++i) {
        accFrom[static_cast<std::size_t>(i)] /= totalWeight;
        accTo[static_cast<std::size_t>(i)] /= totalWeight;
    }

    if (!writeMergedModel(outputModelPath, accFrom, accTo)) {
        return false;
    }

    // Keep only best-performing snapshots to save disk space and avoid merging weak models.
    return writeSnapshotRows(snapshotsPath, rows);
}

bool appendEpisodeRecordJsonl(const std::string& path, const EpisodeRecord& record) {
    std::ofstream out(path, std::ios::app);
    if (!out) {
        return false;
    }

    out << "{\"game_id\":" << record.gameId
        << ",\"ply_count\":" << record.plyCount
        << ",\"result\":\"" << escapeJson(record.result) << "\""
        << ",\"white_pawns\":" << record.whitePawns
        << ",\"black_pawns\":" << record.blackPawns
        << ",\"white_score\":" << record.whiteScore
        << ",\"black_score\":" << record.blackScore
        << ",\"final_state\":\"" << escapeJson(record.finalState) << "\"}\n";
    return static_cast<bool>(out);
}

bool appendSamplesJsonl(const std::string& path, int gameId, const std::vector<Sample>& samples) {
    std::ofstream out(path, std::ios::app);
    if (!out) {
        return false;
    }

    for (const auto& s : samples) {
        out << "{\"game_id\":" << gameId
            << ",\"state_before\":\"" << escapeJson(s.stateBefore) << "\""
            << ",\"move\":\"" << escapeJson(s.move) << "\""
            << ",\"state_after\":\"" << escapeJson(s.stateAfter) << "\""
            << ",\"reward\":" << s.reward
            << "}\n";
    }
    return static_cast<bool>(out);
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
