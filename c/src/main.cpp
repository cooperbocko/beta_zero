#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>

#include "mcts.hpp"
#include "tictactoe.hpp"  // Adjust header paths to match your project
#include "connect4.hpp"

template <typename Game>
void print_result(const std::string& label, const MCTS<Game>& mcts,
                  const typename MCTS<Game>::MoveResult& res) {
    const auto visits = mcts.get_root_visits();
    std::cout << label << " -> visits: [ ";
    for (int a = 0; a < Game::NUM_ACTIONS; ++a) {
        std::cout << visits[a] << " ";
    }
    std::cout << "] | best: " << res.action << "\n";
}

// Uniform policy + zero value evaluator (isolates tree search & terminal backpropagation)
template <typename Game>
void uniform_eval(const float* /*state*/, float* out_priors, float& out_value) {
    constexpr float p = 1.0f / static_cast<float>(Game::NUM_ACTIONS);
    std::fill_n(out_priors, Game::NUM_ACTIONS, p);
    out_value = 0.0f;
}

// Exercises the decoupled step_* API (mirrors how batched Python/nanobind will drive MCTS)
template <typename Game, typename EvalFn>
void stepped_search(MCTS<Game>& mcts, const Game& root_state, int n_iterations, EvalFn&& eval) {
    mcts.reset(root_state);
    std::array<float, Game::STATE_SIZE> state_buffer{};
    std::array<float, Game::NUM_ACTIONS> prior_buffer{};
    float value = 0.0f;

    for (int i = 0; i < n_iterations; ++i) {
        if (mcts.step_select()) {
            mcts.get_state(state_buffer.data());
            eval(state_buffer.data(), prior_buffer.data(), value);
            mcts.step_expand(prior_buffer.data());
            mcts.step_backpropagate(value);
        } else {
            mcts.step_backpropagate(mcts.get_leaf_reward());
        }
    }
}

void test_tictactoe() {
    std::cout << "=== Testing Tic-Tac-Toe ===\n";
    constexpr int kSims = 400;
    MCTS<TicTacToe> mcts(/*c_puct=*/1.5f, /*temp=*/0.0f, /*n_iterations=*/kSims, /*seed=*/42);

    // 1. Win-in-1 test (using search): X plays (0, 1), O plays (3, 4) -> X must pick 2
    TicTacToe win_state;
    win_state.step(0);  // X
    win_state.step(3);  // O
    win_state.step(1);  // X
    win_state.step(4);  // O
    mcts.search(win_state, uniform_eval<TicTacToe>);
    auto res = mcts.get_move();
    print_result("TTT Win-in-1 (expect 2)", mcts, res);
    assert(res.action == 2);

    // Verify raw training policy sums to 1.0 even when temp_ == 0.0f
    const float policy_sum = std::accumulate(res.policy.begin(), res.policy.end(), 0.0f);
    assert(std::abs(policy_sum - 1.0f) < 1e-5f);

    // 2. Forced block test (using decoupled step_* API): X plays (0, 8), O plays (3, 4) -> X must block at 5
    TicTacToe block_state;
    block_state.step(0);  // X
    block_state.step(3);  // O
    block_state.step(8);  // X
    block_state.step(4);  // O
    stepped_search(mcts, block_state, kSims, uniform_eval<TicTacToe>);
    res = mcts.get_move();
    print_result("TTT Block-in-1 stepped (expect 5)", mcts, res);
    assert(res.action == 5);

    // 3. Full self-play game with temperature schedule (tau = 1.0 early, tau = 0.0 late)
    TicTacToe game;
    int moves = 0;
    while (!game.is_terminal()) {
        mcts.set_temp(moves < 4 ? 1.0f : 0.0f);
        mcts.search(game, uniform_eval<TicTacToe>);
        game.step(mcts.get_move().action);
        ++moves;
    }
    std::cout << "TTT full game finished in " << moves
              << " moves | terminal reward: " << game.get_reward() << "\n\n";
}

void test_connect4() {
    std::cout << "=== Testing Connect 4 ===\n";
    constexpr int kSims = 2000;
    MCTS<Connect4> mcts(
        /*c_puct=*/1.5f,
        /*temp=*/0.0f,
        /*n_iterations=*/kSims,
        /*seed=*/42,
        /*reserve_nodes=*/65536
    );

    // 1. Win-in-1 test: P1 stacks cols 0, 1, 2 on bottom row; P2 stacks col 6 -> P1 must pick col 3
    Connect4 win_state;
    win_state.step(0);  // P1
    win_state.step(6);  // P2
    win_state.step(1);  // P1
    win_state.step(6);  // P2
    win_state.step(2);  // P1
    win_state.step(6);  // P2
    mcts.search(win_state, uniform_eval<Connect4>);
    auto res = mcts.get_move();
    print_result("C4 Win-in-1 (expect 3)", mcts, res);
    assert(res.action == 3);

    // 2. Forced block test (decoupled step_* API): P2 has cols 0, 1, 2 on bottom row -> P1 must block at col 3
    Connect4 block_state;
    block_state.step(6);  // P1
    block_state.step(0);  // P2
    block_state.step(6);  // P1
    block_state.step(1);  // P2
    block_state.step(5);  // P1
    block_state.step(2);  // P2
    stepped_search(mcts, block_state, kSims, uniform_eval<Connect4>);
    res = mcts.get_move();
    print_result("C4 Block-in-1 stepped (expect 3)", mcts, res);
    assert(res.action == 3);

    // 3. Full self-play game + simulation throughput benchmark
    Connect4 game;
    int moves = 0;
    int total_sims = 0;
    const auto t0 = std::chrono::steady_clock::now();

    while (!game.is_terminal()) {
        mcts.set_temp(moves < 8 ? 1.0f : 0.0f);
        mcts.search(game, uniform_eval<Connect4>);
        game.step(mcts.get_move().action);
        ++moves;
        total_sims += kSims;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    const double sims_per_sec = static_cast<double>(total_sims) / elapsed_sec;

    std::cout << "C4 full game finished in " << moves << " moves"
              << " | total sims: " << total_sims
              << " | time: " << elapsed_sec << "s"
              << " (" << static_cast<int>(sims_per_sec) << " sims/sec)\n";
}

int main() {
    test_tictactoe();
    test_connect4();
    std::cout << "\nAll MCTS checks passed.\n";
    return 0;
}