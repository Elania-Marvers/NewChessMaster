#pragma once

#include <memory>
#include <random>
#include <string>

#include "ai_system.hpp"

namespace ai {

enum class AgentKind {
    Random = 0,
    Material = 1,
    QLearning = 2,
    Hybrid = 3,
    BoardCompute = 4
};

std::string agentKindLabel(AgentKind kind);
std::unique_ptr<IAIPlayer> createAgent(AgentKind kind, unsigned seed = std::random_device{}());

/**
 * @brief Returns epsilon when the model exposes one, otherwise -1.
 */
double readableEpsilon(const IAIPlayer& agent);

} // namespace ai

