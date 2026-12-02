#include "tictactoe.hpp"
#include <chrono>
#include <iostream>
#include <random>

int main() {
    std::mt19937 rng(42);
    constexpr int NUM_GAMES = 1'000'000;
    int p1_wins = 0, p2_wins = 0, draws = 0;

    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < NUM_GAMES; ++i) {
        TicTacToe game;
        while (!game.is_terminal()) {
            auto legal = game.get_legal_moves();
            int action = rng() % 9;
            while (!legal[action]) {
                action = (action + 1) % 9; 
            }
            game.step(action);
        }

        if (game.winner() == 1) ++p1_wins;
        else if (game.winner() == -1) ++p2_wins;
        else ++draws;
    }

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    std::cout << "Simulated " << NUM_GAMES << " games in " << ms << " ms\n";
    std::cout << "P1: " << p1_wins << " | P2: " << p2_wins << " | Draws: " << draws << "\n";
    return 0;
}