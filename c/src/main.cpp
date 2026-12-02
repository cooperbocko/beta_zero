#include "connect4.hpp"
#include "tictactoe.hpp"

#include <chrono>
#include <iostream>
#include <random>
#include <string_view>

template <typename Game>
void benchmark_game(std::string_view name, int num_games) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(0, Game::NUM_ACTIONS - 1);

    int p1_wins = 0;
    int p2_wins = 0;
    int draws = 0;

    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < num_games; ++i) {
        Game game;
        while (!game.is_terminal()) {
            const auto legal = game.get_legal_moves();
            int action = dist(rng);
            while (!legal[action]) {
                action = (action + 1) % Game::NUM_ACTIONS;
            }
            game.step(action);
        }

        const int8_t w = game.winner();
        if (w == 1) {
            ++p1_wins;
        } else if (w == -1) {
            ++p2_wins;
        } else {
            ++draws;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "[" << name << "] Simulated " << num_games << " games in "
              << elapsed_ms << " ms\n"
              << "  P1: " << p1_wins << " | P2: " << p2_wins
              << " | Draws: " << draws << "\n\n";
}

int main() {
    constexpr int NUM_GAMES = 1'000'000;

    benchmark_game<TicTacToe>("TicTacToe", NUM_GAMES);
    benchmark_game<Connect4>("Connect4", NUM_GAMES);

    return 0;
}