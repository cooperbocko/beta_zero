#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <variant>
#include <vector>

template <typename Game>
class MCTS {
    public:
        static constexpr uint32_t NULL_NODE = std::numeric_limits<uint32_t>::max();
        static constexpr int NUM_ACTIONS = Game::NUM_ACTIONS;

        struct Node {
            Game state {};
            bool is_expanded = false;
            int32_t visits = 0;
            float t_action_value = 0.0f;
            float prior = 0.0f;
            std::array<uint32_t, NUM_ACTIONS> children {};
            Node() { children.fill(NULL_NODE); }

            float q_value() const {
                if (visits == 0) {
                    return 0.0f;
                }

                return t_action_value / visits;
            }
        };

        struct PendingLeaf {
            std::array<uint32_t, Game::MAX_DEPTH + 1> path {};
            uint16_t depth = 0;
            bool is_terminal = false;
            bool is_cycle = false;
        };

        explicit MCTS(float c_puct = 1.5f, float temp = 1.0f, size_t reserve_nodes = 16384):
            c_puct_(c_puct), temp_(temp) {
                pool_.reserve(reserve_nodes);
        }

        uint32_t reset(const Game& root_state) {
            pool_.clear();
            pool_.emplace_back();
            pool_[0].state = root_state;
            return 0;
        }

        PendingLeaf select_leaf() {
            
        }

    private:
        float c_puct_;
        float temp_;
        std::vector<Node> pool_;
};