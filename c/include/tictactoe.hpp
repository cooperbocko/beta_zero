#pragma once

#include <array>
#include <cstdint>

class TicTacToe {
    public:
        static constexpr int BOARD_SIZE = 9;
        static constexpr int NUM_ACTIONS = 9;

        TicTacToe() = default;
        void step(int action);
        std::array<bool, NUM_ACTIONS> get_legal_moves() const;
        bool is_terminal() const;
        void get_state(float* buffer) const;
        int8_t current_player() const { return current_player_; }
        int8_t winner() const { return winner_; }
    
    private:
        bool check_win(int8_t player) const;

        std::array<int8_t, BOARD_SIZE> board_{};
        int8_t current_player_ = 1;
        int8_t winner_ = 0;
        uint8_t moves_played_ = 0;
};