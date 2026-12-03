#include "connect4.hpp"
#include <array>
#include <cassert>
#include <cstdint>

void Connect4::step(int action) {
    assert(action >= 0 && action < NUM_ACTIONS);
    assert(!is_terminal());
    assert((mask_ & (UINT64_C(1) << (action * 7 + (ROWS - 1)))) == 0);

    position_ ^= mask_;
    mask_ |= (UINT64_C(1) << action * 7) + mask_;
    ++moves_played_;

    if (moves_played_ >= 7 && check_win(mask_ ^ position_)) {
        winner_ = current_player_;
    }
    current_player_ = -current_player_;
}

bool Connect4::check_win(uint64_t board) const {
    // vertical
    uint64_t m = board & (board > 1);
    if (m & (m >> 2)) return true;
    // horizontal
    m = board & (board >> COLS);
    if (m & (m >> COLS * 2)) return true;
    // down diag
    m = board & (board >> (COLS - 1));
    if (m & (m >> ((COLS - 1) * 2))) return true;
    // up diag
    m = board & (board >> (COLS + 1));
    if (m & (m >> ((COLS + 1) * 2))) return true;

    return false;
}

std::array<bool, Connect4::NUM_ACTIONS> Connect4::get_legal_moves() const {
    std::array<bool, NUM_ACTIONS> legal {};
    if (is_terminal()) {
        return legal;
    }

    for (int i = 0; i < COLS; ++i) {
        legal[i] = (mask_ & (UINT64_C(1) << (i * 7 + (ROWS - 1)))) == 0;
    }
    return legal;
}

bool Connect4::is_terminal() const {
    return winner_ != 0 || moves_played_ == (ROWS * COLS);
}

float Connect4::get_reward() const {
    assert(!is_terminal());
    if (winner_ == 0) {
        return 0.0f;
    }
    return -1.0f;
}