#include "tictactoe.hpp"
#include <array>
#include <cassert>

namespace {
    constexpr std::array<std::array<int, 3>, 8> WIN_LINES {{
        {0, 1, 2}, {3, 4, 5}, {6, 7, 8},
        {0, 3, 6}, {1, 4, 7}, {2, 5, 8},
        {0, 4, 8}, {6, 4, 2}
    }};
}

void TicTacToe::step(int action) {
    assert(action >= 0 && action < NUM_ACTIONS);
    assert(board_[action] == 0 && !is_terminal());

    board_[action] = current_player_;
    ++moves_played_;

    if (moves_played_ >= 5 and check_win(current_player_)) {
        winner_ = current_player_;
    }
    current_player_ = -current_player_;
}

bool TicTacToe::check_win(int8_t player) const {
    for (const auto& line : WIN_LINES) {
        if (board_[line[0]] == player && board_[line[1]] == player && board_[line[2]] == player) {
            return true;
        }
    }
    return false;
}

std::array<bool, TicTacToe::NUM_ACTIONS> TicTacToe::get_legal_moves() const {
    std::array<bool, NUM_ACTIONS> legal{};
    if (is_terminal()) {
        return legal;
    }

    for (int i = 0; i < NUM_ACTIONS; ++i) {
        legal[i] = (board_[i] == 0);
    }
    return legal;
}

void TicTacToe::get_state(float* buffer) const {
    const int8_t c = current_player_;
    const int8_t o = -current_player_;

    for (int i = 0; i < NUM_ACTIONS; ++i) {
        buffer[i] = (board_[i] == c) ? 1 : 0;
        buffer[i + BOARD_SIZE] = (board_[i] == o) ? 1 : 0;
    }
}

bool TicTacToe::is_terminal() const {
    return winner_ != 0 || moves_played_ == BOARD_SIZE;
}