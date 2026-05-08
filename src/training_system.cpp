#include "training_system.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "ai_system.hpp"
#include "thread_pool.hpp"

namespace training {

namespace {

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

int materialScore(const chess::Board& board, chess::Side side) {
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

int centerControl(const chess::Board& board, chess::Side side) {
    const std::array<chess::Vec2<int>, 4> centers{{{3, 3}, {3, 4}, {4, 3}, {4, 4}}};
    int score = 0;
    for (const auto& sq : centers) {
        const auto piece = board.pieceAt(sq);
        if (piece.has_value() && piece->side == side) {
            ++score;
        }
    }
    return score;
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

double terminalScore(std::optional<chess::Side> winner,
                     chess::Side side,
                     const chess::Board& finalBoard,
                     int plyCount) {
    const auto opp = chess::opposite(side);
    double base = -120.0;
    const bool won = winner.has_value() && *winner == side;
    const bool lost = winner.has_value() && *winner != side;
    if (won) {
        base = 1180.0;
    } else if (lost) {
        base = -1120.0;
    }

    const int materialLead = materialScore(finalBoard, side) - materialScore(finalBoard, opp);
    const int nobilityLead = boardNobility(finalBoard, side) - boardNobility(finalBoard, opp);
    const int pawnLead = countPawns(finalBoard, side) - countPawns(finalBoard, opp);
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

struct MatchOutput {
    int gameId = 0;
    int whiteModel = 0;
    int blackModel = 0;
    std::optional<chess::Side> winner;
    int ply = 0;
    int legalSelections = 0;
    int illegalSelections = 0;
    double whiteScore = 0.0;
    double blackScore = 0.0;
    int whitePawns = 0;
    int blackPawns = 0;
    std::string finalState;
    std::vector<ai::Sample> whiteSamples;
    std::vector<ai::Sample> blackSamples;
};

} // namespace

DenseReward DenseRewardModel::evaluate(const chess::Game& before,
                                       const chess::Game& after,
                                       chess::Side side,
                                       std::optional<chess::Side> winner,
                                       int sameStateVisits) const {
    const auto opp = chess::opposite(side);
    DenseReward out;

    const int materialBefore = materialScore(before.board(), side) - materialScore(before.board(), opp);
    const int materialAfter = materialScore(after.board(), side) - materialScore(after.board(), opp);
    out.materialDelta = 0.0008 * static_cast<double>(materialAfter - materialBefore);

    const int mobilityBefore = static_cast<int>(before.allLegalMoves(side).size()) -
                               static_cast<int>(before.allLegalMoves(opp).size());
    const int mobilityAfter = static_cast<int>(after.allLegalMoves(side).size()) -
                              static_cast<int>(after.allLegalMoves(opp).size());
    out.mobilityDelta = 0.01 * static_cast<double>(mobilityAfter - mobilityBefore);

    const int centerBefore = centerControl(before.board(), side) - centerControl(before.board(), opp);
    const int centerAfter = centerControl(after.board(), side) - centerControl(after.board(), opp);
    out.centerControlDelta = 0.025 * static_cast<double>(centerAfter - centerBefore);

    out.repetitionPenalty = (sameStateVisits > 1) ? (-0.03 * static_cast<double>(sameStateVisits - 1)) : 0.0;

    if (after.isFinished()) {
        if (winner.has_value()) {
            out.terminal = (*winner == side) ? 3.2 : -3.2;
            out.pawnBonus = 0.08 * static_cast<double>(countPawns(after.board(), side));
        } else {
            const int lead = materialScore(after.board(), side) - materialScore(after.board(), opp);
            out.terminal = -0.7 - 0.0008 * static_cast<double>(std::max(0, lead));
            out.pawnBonus = 0.0;
        }
    }

    const double moveCost = -0.0025; // Slight pressure to convert advantages faster.
    out.total = out.materialDelta + out.mobilityDelta + out.centerControlDelta +
                out.repetitionPenalty + out.terminal + out.pawnBonus + moveCost;
    return out;
}

PrioritizedReplayBuffer::PrioritizedReplayBuffer(std::size_t cap)
    : capacity_(std::max<std::size_t>(1, cap)) {}

void PrioritizedReplayBuffer::push(const ai::Sample& sample, double priority) {
    PrioritizedReplayItem item{sample, std::max(0.0, priority)};
    if (items_.size() < capacity_) {
        items_.push_back(std::move(item));
        return;
    }
    auto minIt = std::min_element(items_.begin(), items_.end(),
                                  [](const auto& a, const auto& b) { return a.priority < b.priority; });
    if (minIt != items_.end() && item.priority > minIt->priority) {
        *minIt = std::move(item);
    }
}

std::vector<PrioritizedReplayItem> PrioritizedReplayBuffer::sampleTop(std::size_t count) const {
    std::vector<PrioritizedReplayItem> out = items_;
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.priority > b.priority; });
    if (out.size() > count) {
        out.resize(count);
    }
    return out;
}

std::size_t PrioritizedReplayBuffer::size() const {
    return items_.size();
}

CurriculumPhase ThreePhaseCurriculum::phaseForEpisode(int episodeIndex) const {
    if (episodeIndex < 200) {
        return CurriculumPhase::EndgameFocus;
    }
    if (episodeIndex < 700) {
        return CurriculumPhase::MidgameFocus;
    }
    return CurriculumPhase::FullGame;
}

void ThreePhaseCurriculum::prepareGame(chess::Game& game, CurriculumPhase phase, std::mt19937& rng) const {
    game.reset();

    int warmupMin = 0;
    int warmupMax = 2;
    if (phase == CurriculumPhase::MidgameFocus) {
        warmupMin = 10;
        warmupMax = 18;
    } else if (phase == CurriculumPhase::EndgameFocus) {
        warmupMin = 26;
        warmupMax = 40;
    }

    std::uniform_int_distribution<int> warmupDist(warmupMin, warmupMax);
    const int warmup = warmupDist(rng);

    for (int i = 0; i < warmup && !game.isFinished(); ++i) {
        const auto legal = game.allLegalMoves(game.turn());
        if (legal.empty()) {
            break;
        }

        // Prefer captures in late curriculum phase to reach tactical / endgame positions faster.
        std::vector<chess::Move> captures;
        for (const auto& m : legal) {
            if (game.board().pieceAt(m.to).has_value()) {
                captures.push_back(m);
            }
        }

        const auto& pool = captures.empty() ? legal : captures;
        std::uniform_int_distribution<std::size_t> pick(0, pool.size() - 1);
        game.play(pool[pick(rng)]);
    }
}

LeagueTrainer::LeagueTrainer(std::string modelsDir, std::string trainingDir)
    : modelsDir_(std::move(modelsDir)),
      trainingDir_(std::move(trainingDir)) {}

LeagueGenerationReport LeagueTrainer::runGeneration(int generation, const LeagueConfig& cfg) {
    LeagueGenerationReport report;
    report.generation = generation;

    std::filesystem::create_directories(modelsDir_);
    std::filesystem::create_directories(trainingDir_);

    if (cfg.population.size() < 2) {
        return report;
    }

    std::vector<LeagueModelStats> stats(cfg.population.size());
    for (std::size_t i = 0; i < cfg.population.size(); ++i) {
        stats[i].kind = cfg.population[i];
        stats[i].label = ai::agentKindLabel(cfg.population[i]) + "_" + std::to_string(i);
    }

    DenseRewardModel rewardModel;
    ThreePhaseCurriculum curriculum;
    PrioritizedReplayBuffer replay(cfg.replayCapacity);
    const auto modelPathFor = [&](ai::AgentKind kind, chess::Side side) {
        const std::string sideKey = (side == chess::Side::White) ? "white" : "black";
        switch (kind) {
            case ai::AgentKind::QLearning:
            case ai::AgentKind::Hybrid:
                return modelsDir_ + "/qtable_" + sideKey + ".json";
            case ai::AgentKind::BoardCompute:
                return modelsDir_ + "/board_compute_" + sideKey + ".model";
            case ai::AgentKind::Random:
            case ai::AgentKind::Material:
                break;
        }
        return std::string{};
    };

    auto playOneMatch = [&](int gameId, int whiteModel, int blackModel, unsigned seed) -> MatchOutput {
        MatchOutput out;
        out.gameId = gameId;
        out.whiteModel = whiteModel;
        out.blackModel = blackModel;

        std::mt19937 rng(seed);
        auto white = ai::createAgent(cfg.population[whiteModel], seed + 101u);
        auto black = ai::createAgent(cfg.population[blackModel], seed + 203u);
        const std::string whiteModelPath = modelPathFor(cfg.population[whiteModel], chess::Side::White);
        const std::string blackModelPath = modelPathFor(cfg.population[blackModel], chess::Side::Black);
        if (!whiteModelPath.empty()) {
            (void)white->loadModel(whiteModelPath);
        }
        if (!blackModelPath.empty()) {
            (void)black->loadModel(blackModelPath);
        }
        white->onEpisodeStart(chess::Side::White);
        black->onEpisodeStart(chess::Side::Black);

        chess::Game game;
        const auto phase = curriculum.phaseForEpisode(gameId);
        curriculum.prepareGame(game, phase, rng);

        std::unordered_map<std::string, int> stateVisits;
        int ply = 0;
        while (!game.isFinished() && ply < cfg.maxPlyPerGame) {
            const auto side = game.turn();
            const auto legalMoves = game.allLegalMoves(side);
            if (legalMoves.empty()) {
                break;
            }

            auto& actor = (side == chess::Side::White) ? *white : *black;
            auto selected = actor.selectMove(game, legalMoves, side);

            chess::Move chosen{};
            bool legalSelection = false;
            if (selected.has_value() &&
                std::find(legalMoves.begin(), legalMoves.end(), *selected) != legalMoves.end()) {
                chosen = *selected;
                legalSelection = true;
            } else {
                std::uniform_int_distribution<std::size_t> fallbackPick(0, legalMoves.size() - 1);
                chosen = legalMoves[fallbackPick(rng)];
            }

            if (legalSelection) {
                ++out.legalSelections;
            } else {
                ++out.illegalSelections;
            }

            const chess::Game before = game;
            const auto beforeBoard = game.board();
            if (!game.play(chosen)) {
                ++out.illegalSelections;
                std::uniform_int_distribution<std::size_t> fallbackPick(0, legalMoves.size() - 1);
                const auto safe = legalMoves[fallbackPick(rng)];
                if (!game.play(safe)) {
                    break;
                }
                chosen = safe;
            }

            const auto validation = ai::validateBoardTransition(beforeBoard, game.board(), side);
            if (!validation.valid) {
                ++out.illegalSelections;
            }

            const auto afterBoard = game.board();
            actor.onOwnMovePlayed(beforeBoard, chosen, afterBoard, side);

            const std::string stateKey = game.board().toStateKey(game.turn());
            const int visits = ++stateVisits[stateKey];
            const auto winner = winnerFromOutcome(game);
            const DenseReward reward = rewardModel.evaluate(before, game, side, winner, visits);
            if (side == chess::Side::White) {
                out.whiteScore += reward.total;
            } else {
                out.blackScore += reward.total;
            }

            ++ply;
        }

        out.ply = ply;
        out.winner = winnerFromOutcome(game);
        out.whitePawns = countPawns(game.board(), chess::Side::White);
        out.blackPawns = countPawns(game.board(), chess::Side::Black);
        out.whiteScore += terminalScore(out.winner, chess::Side::White, game.board(), ply);
        out.blackScore += terminalScore(out.winner, chess::Side::Black, game.board(), ply);
        out.finalState = game.board().toStateKey(game.turn());

        white->onGameFinished(out.winner, ply, game.board());
        black->onGameFinished(out.winner, ply, game.board());

        out.whiteSamples = white->drainEpisode();
        out.blackSamples = black->drainEpisode();

        const double normW = out.whiteScore / std::max(1, ply);
        const double normB = out.blackScore / std::max(1, ply);
        for (auto& s : out.whiteSamples) {
            s.reward = normW;
        }
        for (auto& s : out.blackSamples) {
            s.reward = normB;
        }

        return out;
    };

    core::ThreadPool pool(static_cast<std::size_t>(std::max(1, cfg.threadCount)));
    std::vector<std::future<MatchOutput>> futures;
    int nextGameId = generation * 100000;

    for (std::size_t i = 0; i < cfg.population.size(); ++i) {
        for (std::size_t j = i + 1; j < cfg.population.size(); ++j) {
            for (int round = 0; round < cfg.gamesPerPair; ++round) {
                const bool flip = (round % 2) == 1;
                const int whiteIdx = flip ? static_cast<int>(j) : static_cast<int>(i);
                const int blackIdx = flip ? static_cast<int>(i) : static_cast<int>(j);
                const unsigned seed = static_cast<unsigned>(nextGameId * 17 + round * 97 + 13);
                futures.push_back(pool.enqueue(playOneMatch, nextGameId++, whiteIdx, blackIdx, seed));
            }
        }
    }

    std::vector<double> sumPly(stats.size(), 0.0);
    std::vector<double> sumScore(stats.size(), 0.0);
    std::vector<int> sumLegal(stats.size(), 0);
    std::vector<int> sumIllegal(stats.size(), 0);

    for (auto& fut : futures) {
        const MatchOutput m = fut.get();
        ++report.totalGames;

        auto eloUpdate = [&](int a, int b, double scoreA) {
            const double expectedA = 1.0 / (1.0 + std::pow(10.0, (stats[b].elo - stats[a].elo) / 400.0));
            constexpr double k = 24.0;
            stats[a].elo += k * (scoreA - expectedA);
            stats[b].elo += k * ((1.0 - scoreA) - (1.0 - expectedA));
        };

        double scoreWhite = 0.5;
        if (m.winner.has_value()) {
            scoreWhite = (*m.winner == chess::Side::White) ? 1.0 : 0.0;
        }
        eloUpdate(m.whiteModel, m.blackModel, scoreWhite);

        auto applyResult = [&](int idx, bool win, bool draw, int ply, double score, int legal, int illegal) {
            ++stats[idx].games;
            if (win) {
                ++stats[idx].wins;
            } else if (draw) {
                ++stats[idx].draws;
            } else {
                ++stats[idx].losses;
            }
            sumPly[idx] += ply;
            sumScore[idx] += score;
            sumLegal[idx] += legal;
            sumIllegal[idx] += illegal;
        };

        const bool draw = !m.winner.has_value();
        applyResult(m.whiteModel, m.winner == chess::Side::White, draw, m.ply, m.whiteScore, m.legalSelections, m.illegalSelections);
        applyResult(m.blackModel, m.winner == chess::Side::Black, draw, m.ply, m.blackScore, m.legalSelections, m.illegalSelections);

        const std::string result = m.winner.has_value()
                                       ? (*m.winner == chess::Side::White ? "white_win" : "black_win")
                                       : "draw";
        ai::EpisodeRecord rec{
            m.gameId,
            m.ply,
            result,
            m.whitePawns,
            m.blackPawns,
            m.whiteScore,
            m.blackScore,
            m.finalState
        };
        ai::appendEpisodeRecordJsonl(trainingDir_ + "/league_episodes.jsonl", rec);

        std::vector<ai::Sample> merged;
        merged.reserve(m.whiteSamples.size() + m.blackSamples.size());
        merged.insert(merged.end(), m.whiteSamples.begin(), m.whiteSamples.end());
        merged.insert(merged.end(), m.blackSamples.begin(), m.blackSamples.end());
        ai::appendSamplesJsonl(trainingDir_ + "/league_transitions.jsonl", m.gameId, merged);

        for (const auto& s : merged) {
            replay.push(s, std::abs(s.reward) + 0.0001);
        }
    }

    for (std::size_t i = 0; i < stats.size(); ++i) {
        if (stats[i].games > 0) {
            stats[i].avgPly = sumPly[i] / static_cast<double>(stats[i].games);
            stats[i].avgScore = sumScore[i] / static_cast<double>(stats[i].games);
            const int denom = std::max(1, sumLegal[i] + sumIllegal[i]);
            stats[i].legalMoveRate = static_cast<double>(sumLegal[i]) / static_cast<double>(denom);
        }
    }

    auto champIt = std::max_element(stats.begin(), stats.end(),
                                    [](const auto& a, const auto& b) { return a.elo < b.elo; });
    if (champIt != stats.end()) {
        report.championLabel = champIt->label;
    }

    // Weighted merge gives more influence to snapshots with higher accepted-move count.
    ai::mergeBoardComputeNetworksWeightedCsv(modelsDir_ + "/board_compute_snapshots.csv",
                                             modelsDir_ + "/board_compute_merged_weighted.model");

    // Persist strict metrics for this generation.
    {
        std::ofstream out(trainingDir_ + "/league_generation_" + std::to_string(generation) + ".json");
        if (out) {
            out << "{\n";
            out << "  \"generation\": " << generation << ",\n";
            out << "  \"total_games\": " << report.totalGames << ",\n";
            out << "  \"champion\": \"" << report.championLabel << "\",\n";
            out << "  \"models\": [\n";
            for (std::size_t i = 0; i < stats.size(); ++i) {
                const auto& s = stats[i];
                out << "    {\"label\":\"" << s.label
                    << "\",\"kind\":\"" << ai::agentKindLabel(s.kind)
                    << "\",\"elo\":" << s.elo
                    << ",\"wins\":" << s.wins
                    << ",\"draws\":" << s.draws
                    << ",\"losses\":" << s.losses
                    << ",\"games\":" << s.games
                    << ",\"avg_ply\":" << s.avgPly
                    << ",\"avg_score\":" << s.avgScore
                    << ",\"legal_rate\":" << s.legalMoveRate << "}";
                if (i + 1 < stats.size()) {
                    out << ",";
                }
                out << "\n";
            }
            out << "  ]\n";
            out << "}\n";
        }
    }

    // Persist top replay transitions (prioritized) for difficult-position replay.
    {
        const auto top = replay.sampleTop(3000);
        std::ofstream out(trainingDir_ + "/league_replay_top_" + std::to_string(generation) + ".jsonl");
        if (out) {
            for (const auto& item : top) {
                out << "{\"priority\":" << item.priority
                    << ",\"state_before\":\"" << item.sample.stateBefore
                    << "\",\"move\":\"" << item.sample.move
                    << "\",\"state_after\":\"" << item.sample.stateAfter
                    << "\",\"reward\":" << item.sample.reward << "}\n";
            }
        }
    }

    report.stats = stats;
    report.replaySize = replay.size();
    return report;
}

} // namespace training
