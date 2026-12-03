#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>

#include "mcts.hpp"
#include "tictactoe.hpp"  // Adjust header paths to match your project
#include "connect4.hpp"

template <typename Game>
int best_action(const MCTS<Game>& mcts) {
    const auto visits = mcts.get_root_visits();
    return static_cast<int>(
        std::distance(visits.begin(), std::max_element(visits.begin(), visits.end()))
    );
}

template <typename Game>
void print_visits(const std::string& label, const MCTS<Game>& mcts) {
    const auto visits = mcts.get_root_visits();
    std::cout << label << " -> visits: [ ";
    for (int a = 0; a < Game::NUM_ACTIONS; ++a) {
        std::cout << visits[a] << " ";
    }
    std::cout << "] | best: " << best_action(mcts) << "\n";
}

// Uniform policy + zero value evaluator (isolates tree search & terminal backpropagation)
template <typename Game>
void uniform_eval(const float* /*state*/, float* out_priors, float& out_value) {
    constexpr float p = 1.0f / static_cast<float>(Game::NUM_ACTIONS);
    std::fill_n(out_priors, Game::NUM_ACTIONS, p);
    out_value = 0.0f;
}

void test_tictactoe() {
    std::cout << "=== Testing Tic-Tac-Toe ===\n";
    MCTS<TicTacToe> mcts(/*c_puct=*/1.5f, /*temp=*/1.0f, /*n_iterations=*/400);

    // 1. Win-in-1 test: X plays (0, 1), O plays (3, 4) -> X must pick 2
    TicTacToe win_state;
    win_state.step(0);  // X
    win_state.step(3);  // O
    win_state.step(1);  // X
    win_state.step(4);  // O
    mcts.search(win_state, uniform_eval<TicTacToe>);
    print_visits("TTT Win-in-1 (expect 2)", mcts);
    assert(best_action(mcts) == 2);

    // 2. Forced block test: X plays (0, 8), O plays (3, 4) -> X must block at 5
    TicTacToe block_state;
    block_state.step(0);  // X
    block_state.step(3);  // O
    block_state.step(8);  // X
    block_state.step(4);  // O
    mcts.search(block_state, uniform_eval<TicTacToe>);
    print_visits("TTT Block-in-1 (expect 5)", mcts);
    assert(best_action(mcts) == 5);

    // 3. Full self-play game
    TicTacToe game;
    int moves = 0;
    while (!game.is_terminal()) {
        mcts.search(game, uniform_eval<TicTacToe>);
        game.step(best_action(mcts));
        ++moves;
    }
    std::cout << "TTT full game finished in " << moves
              << " moves | terminal reward: " << game.get_reward() << "\n\n";
}

void test_connect4() {
    std::cout << "=== Testing Connect 4 ===\n";
    constexpr int kSims = 2000;
    MCTS<Connect4> mcts(/*c_puct=*/1.5f, /*temp=*/1.0f, /*n_iterations=*/kSims, /*reserve_nodes=*/65536);

    // 1. Win-in-1 test: P1 stacks cols 0, 1, 2 on bottom row; P2 stacks col 6 -> P1 must pick col 3
    Connect4 win_state;
    win_state.step(0);  // P1
    win_state.step(6);  // P2
    win_state.step(1);  // P1
    win_state.step(6);  // P2
    win_state.step(2);  // P1
    win_state.step(6);  // P2
    mcts.search(win_state, uniform_eval<Connect4>);
    print_visits("C4 Win-in-1 (expect 3)", mcts);
    assert(best_action(mcts) == 3);

    // 2. Forced block test: P2 has cols 0, 1, 2 on bottom row -> P1 must block at col 3
    Connect4 block_state;
    block_state.step(6);  // P1
    block_state.step(0);  // P2
    block_state.step(6);  // P1
    block_state.step(1);  // P2
    block_state.step(5);  // P1
    block_state.step(2);  // P2
    mcts.search(block_state, uniform_eval<Connect4>);
    print_visits("C4 Block-in-1 (expect 3)", mcts);
    assert(best_action(mcts) == 3);

    // 3. Full self-play game + simulation throughput benchmark
    Connect4 game;
    int moves = 0;
    int total_sims = 0;
    const auto t0 = std::chrono::steady_clock::now();

    while (!game.is_terminal()) {
        mcts.search(game, uniform_eval<Connect4>);
        game.step(best_action(mcts));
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