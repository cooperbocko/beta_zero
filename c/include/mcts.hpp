#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <vector>
#include <random>

template <typename Game>
class MCTS {
    public:
        static constexpr int NUM_ACTIONS = Game::NUM_ACTIONS;

        struct MoveResult {
            std::array<float, NUM_ACTIONS> policy{};
            int action = 0;
        };

        explicit MCTS(float c_puct = 1.5f, float temp = 1.0f, int n_iterations = 100, uint32_t seed = std::random_device{}(), size_t reserve_nodes = 16384):
            c_puct_(c_puct), temp_(temp), n_iterations_(n_iterations), rng_(seed) {
                pool_.reserve(reserve_nodes);
        }

        bool step_select() {
            select();
            return !leaf_.is_terminal;
        }

        void step_expand(const float* priors) {
            const uint32_t leaf_index = leaf_.path[leaf_.depth];
            expand_node(leaf_index, priors);
        }

        void step_backpropagate(float value) {
            backpropagate(value);
        }

        MoveResult get_move() {
            return select_move();
        }

        float get_leaf_reward() const {
            const uint32_t leaf_index = leaf_.path[leaf_.depth];
            return pool_[leaf_index].state.get_reward();
        }

        void get_state(float* state_buffer) const {
            const uint32_t leaf_index = leaf_.path[leaf_.depth];
            pool_[leaf_index].state.get_state(state_buffer);
        }

        void reset(const Game& root_state) {
            pool_.clear();
            pool_.emplace_back();
            root_ = 0;
            pool_[root_].state = root_state;
        }

        void set_temp(float temp) {
            temp_ = temp;
        }

        std::array<int32_t, NUM_ACTIONS> get_root_visits() const {
            std::array<int32_t, NUM_ACTIONS> counts{};
            if (pool_.empty()) return counts;

            const Node& parent = pool_[root_];
            const uint32_t end = parent.first_child + parent.n_children;
            for (uint32_t c = parent.first_child; c < end; ++c) {
                counts[pool_[c].action] = pool_[c].visits;
            }
            return counts;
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

    private:
        static constexpr uint32_t NULL_NODE = std::numeric_limits<uint32_t>::max();

        struct Node {
            Game state {};
            uint32_t first_child = NULL_NODE;
            float t_action_value = 0.0f;
            float prior = 0.0f;
            int32_t visits = 0;
            uint16_t n_children = 0;
            uint16_t action = 0;
            bool is_expanded = false;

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

        void select() {
            leaf_.depth = 0;
            uint32_t curr = root_;

            while (pool_[curr].is_expanded && !pool_[curr].state.is_terminal()) {
                leaf_.path[leaf_.depth] = curr;
                ++leaf_.depth;
                curr = select_child(curr);
            }

            leaf_.path[leaf_.depth] = curr;
            leaf_.is_terminal = pool_[curr].state.is_terminal();
        }

        uint32_t select_child(uint32_t parent_index) const {
            const Node& parent = pool_[parent_index];
            const float sqrt_parent_visits = std::sqrt(static_cast<float>(parent.visits));
            uint32_t best_child = NULL_NODE;
            float best_score = -std::numeric_limits<float>::infinity();

            const uint32_t end = parent.first_child + parent.n_children;
            for (uint32_t child_index = parent.first_child; child_index < end; child_index++) {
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

            const uint32_t base_index = static_cast<uint32_t>(pool_.size());
            pool_.resize((base_index + legal_count));
            pool_[node_index].first_child = base_index;
            pool_[node_index].n_children = static_cast<uint16_t>(legal_count);

            int offset = 0;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (!legal[i]) {
                    continue;
                }

                Node& child = pool_[static_cast<uint32_t>(base_index + offset)];
                ++offset;
                child.state = pool_[node_index].state;
                child.state.step(i);
                child.action = static_cast<uint16_t>(i);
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

        MoveResult select_move() {
            std::array<int32_t, NUM_ACTIONS> visits = get_root_visits();
            MoveResult res;

            int32_t t_visits = 0;
            int best_action = 0;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                t_visits += visits[i];
                if (visits[i] > visits[best_action]) {
                    best_action = i;
                }
            }
            if (t_visits > 0) {
                const float inv_total = 1.0f / static_cast<float>(t_visits);
                for (int i = 0; i < NUM_ACTIONS; ++i) {
                    res.policy[i] = static_cast<float>(visits[i]) * inv_total;
                }
            } else {
                res.action = best_action;
                return res;
            }

            if (temp_ <= 1e-3f) {
                res.action = best_action;
                return res;
            }

            const float inv_temp = 1.0f / temp_;
            std::array<float, NUM_ACTIONS> weights{};
            float weight_sum = 0.0f;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (visits[i] > 0) {
                    weights[i] = std::pow(static_cast<float>(visits[i]), inv_temp);
                    weight_sum += weights[i];
                }
            }

            std::uniform_real_distribution<float> dist(0.0f, weight_sum);
            const float r = dist(rng_);
            float cumulative = 0.0f;
            for (int i = 0; i < NUM_ACTIONS; ++i) {
                if (weights[i] > 0.0f) {
                    cumulative += weights[i];
                    if (r < cumulative) {
                        res.action = i;
                        return res;
                    }
                }
            }
            for (int i = NUM_ACTIONS - 1; i >= 0; --i) {
                if (weights[i] > 0.0f) {
                    res.action = i;
                    return res;
                }
            }
            return res;
        }

        uint32_t root_ = 0;
        float c_puct_;
        float temp_;
        int n_iterations_;
        std::mt19937 rng_;
        std::vector<Node> pool_;
        PendingLeaf leaf_;
};
