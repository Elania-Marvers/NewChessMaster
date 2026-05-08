#include "ai_factory.hpp"

namespace ai {

std::string agentKindLabel(AgentKind kind) {
    switch (kind) {
        case AgentKind::Random: return "Random";
        case AgentKind::Material: return "Material";
        case AgentKind::QLearning: return "QLearning";
        case AgentKind::Hybrid: return "Hybrid";
        case AgentKind::BoardCompute: return "BoardCompute";
    }
    return "Unknown";
}

std::unique_ptr<IAIPlayer> createAgent(AgentKind kind, unsigned seed) {
    switch (kind) {
        case AgentKind::Random: return std::make_unique<RandomAgent>(seed);
        case AgentKind::Material: return std::make_unique<MaterialAgent>(seed);
        case AgentKind::QLearning: return std::make_unique<QLearningAgent>(seed);
        case AgentKind::Hybrid: return std::make_unique<HybridExplorationAgent>(seed);
        case AgentKind::BoardCompute: return std::make_unique<BoardComputeAgent>(seed);
    }
    return std::make_unique<RandomAgent>(seed);
}

double readableEpsilon(const IAIPlayer& agent) {
    if (const auto* q = dynamic_cast<const QLearningAgent*>(&agent)) {
        return q->epsilon();
    }
    if (const auto* h = dynamic_cast<const HybridExplorationAgent*>(&agent)) {
        return h->epsilon();
    }
    return -1.0;
}

} // namespace ai

