#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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

                return t_action_value / static_cast<float>(visits);
            }
        };

        struct PendingLeaf {
            std::array<uint32_t, Game::MAX_DEPTH + 1> path {};
            uint16_t depth = 0;
            bool is_terminal = false;
        };

        explicit MCTS(float c_puct = 1.5f, float temp = 1.0f, int n_iterations = 100, size_t reserve_nodes = 16384):
            c_puct_(c_puct), temp_(temp), n_iterations_(n_iterations) {
                pool_.reserve(reserve_nodes);
        }

        uint32_t reset(const Game& root_state) {
            pool_.clear();
            pool_.emplace_back();
            pool_[0].state = root_state;
            return 0;
        }

        void select() {
            leaf_.depth = 0;
            uint32_t curr = 0;

            while (pool_[curr].is_expanded && !pool_[curr].state.is_terminal()) {
                leaf_.path[leaf_.depth] = curr;
                ++leaf_.depth;
                curr = select_child(curr);
            }

            leaf_.path[leaf_.depth] = curr;
            leaf_.is_terminal = pool_[curr].state.is_terminal();
        }

        template <typename EvalFn>
        void search(const Game& root_state, EvalFn&& eval) {
            reset(root_state);
            std::array<float, Game::STATE_SIZE> state_buffer{};
            std::array<float, NUM_ACTIONS> prior_buffer{};
            float value = 0.0f;

            for (int i = 0; i < n_iterations_; ++i) {
                select();
                const uint32_t leaf_index = leaf_.path[leaf_.depth];
                if (leaf_.is_terminal) {
                    value = pool_[leaf_index].state.get_reward();
                } else {
                    pool_[leaf_index].state.get_state(state_buffer.data());
                    eval(state_buffer.data(), prior_buffer.data(), value);
                    expand_node(leaf_index, prior_buffer.data());
                }
                backpropagate(value);
            }
        }

        // Add under public: in MCTS
        std::array<int32_t, NUM_ACTIONS> get_root_visits() const {
            std::array<int32_t, NUM_ACTIONS> counts{};
            if (pool_.empty()) return counts;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (pool_[0].children[i] != NULL_NODE) {
                    counts[i] = pool_[pool_[0].children[i]].visits;
                }
            }
            return counts;
        }
    private:
        float c_puct_;
        float temp_;
        int n_iterations_;
        std::vector<Node> pool_;
        PendingLeaf leaf_;

        uint32_t select_child(uint32_t parent_index) const {
            const Node& parent = pool_[parent_index];
            const float sqrt_parent_visits = std::sqrt(static_cast<float>(parent.visits));
            uint32_t best_child = NULL_NODE;
            float best_score = -std::numeric_limits<float>::infinity();

            for (int i = 0; i < NUM_ACTIONS; ++i) {
                const uint32_t child_index = parent.children[i];
                if (child_index == NULL_NODE) {
                    continue;
                }

                const Node& child = pool_[child_index];
                const float q = parent.state.current_player() == child.state.current_player() ? child.q_value() : -child.q_value();
                const float u = c_puct_ * child.prior * (sqrt_parent_visits / (1.0f + static_cast<float>(child.visits)));
                const float score = q + u;
                if (score > best_score) {
                    best_score = score;
                    best_child = child_index;
                }
            }
            return best_child;
        }

        void expand_node(uint32_t node_index, const float* priors) {
            const auto legal = pool_[node_index].state.get_legal_moves();

            float prior_sum = 0.0f;
            int legal_count = 0;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (legal[i]) {
                    ++legal_count;
                    prior_sum += std::max(0.0f, priors[i]);
                }
            }

            const size_t base_index = pool_.size();
            pool_.resize((base_index + legal_count));

            int offset = 0;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (!legal[i]) {
                    continue;
                }

                const uint32_t child_index = static_cast<uint32_t>(base_index + offset);
                ++offset;
                pool_[node_index].children[i] = child_index;

                Node& child = pool_[child_index];
                child.state = pool_[node_index].state;
                child.state.step(i);
                child.prior = (prior_sum > 0.0f) ? (std::max(0.0f, priors[i]) / prior_sum) : (1.0f / static_cast<float>(legal_count));
            }
            pool_[node_index].is_expanded = true;
        }

        void backpropagate(float value) {
            float curr_value = value;
            for (int i = leaf_.depth; i >= 0; --i) {
                Node& n = pool_[leaf_.path[i]];
                n.visits += 1;
                n.t_action_value += curr_value;

                if (i - 1 >= 0) {
                    const Node& parent = pool_[leaf_.path[i-1]];
                    if (n.state.current_player() != parent.state.current_player()) {
                        curr_value = -curr_value;
                    }
                }
            }
        }
};
