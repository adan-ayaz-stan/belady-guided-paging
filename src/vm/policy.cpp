#include "vm/policy.hpp"

#include "vm/policy_ai.hpp"
#include "vm/policy_belady.hpp"
#include "vm/policy_clock.hpp"
#include "vm/policy_fifo.hpp"
#include "vm/policy_lru.hpp"

namespace belady {

bool parse_policy_kind(const std::string& name, PolicyKind& out) noexcept {
    if (name == "fifo") {
        out = PolicyKind::FIFO;
        return true;
    }
    if (name == "lru") {
        out = PolicyKind::LRU;
        return true;
    }
    if (name == "clock") {
        out = PolicyKind::CLOCK;
        return true;
    }
    if (name == "belady") {
        out = PolicyKind::BELADY;
        return true;
    }
    if (name == "ai_linear") {
        out = PolicyKind::AI_LINEAR;
        return true;
    }
    if (name == "ai_tree") {
        out = PolicyKind::AI_TREE;
        return true;
    }
    return false;
}

const char* policy_kind_name(PolicyKind kind) noexcept {
    switch (kind) {
        case PolicyKind::FIFO:      return "fifo";
        case PolicyKind::LRU:       return "lru";
        case PolicyKind::CLOCK:     return "clock";
        case PolicyKind::BELADY:    return "belady";
        case PolicyKind::AI_LINEAR: return "ai_linear";
        case PolicyKind::AI_TREE:   return "ai_tree";
    }
    return "unknown";
}

std::unique_ptr<ReplacementPolicy> create_policy(PolicyKind kind, bool measure_latency) {
    switch (kind) {
        case PolicyKind::FIFO:
            return std::make_unique<PolicyFIFO>();
        case PolicyKind::LRU:
            return std::make_unique<PolicyLRU>();
        case PolicyKind::CLOCK:
            return std::make_unique<PolicyCLOCK>();
        case PolicyKind::BELADY:
            return std::make_unique<PolicyBelady>();
        case PolicyKind::AI_LINEAR:
            return std::make_unique<PolicyAI>(PREDICTOR_BACKEND_LINEAR, measure_latency);
        case PolicyKind::AI_TREE:
            return std::make_unique<PolicyAI>(PREDICTOR_BACKEND_TREE, measure_latency);
    }
    return nullptr;
}

} // namespace belady
