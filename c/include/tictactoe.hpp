#pragma once

#include <array>
#include <cstdint>

class TicTacToe {
    public:
        static constexpr int BOARD_SIZE = 9;
        static constexpr int NUM_ACTIONS = 9;
        static constexpr int MAX_DEPTH = 9;
        static constexpr int STATE_SIZE = 9 * 2;

        TicTacToe() = default;
        void step(int action);
        std::array<bool, NUM_ACTIONS> get_legal_moves() const;
        bool is_terminal() const;
        void get_state(float* buffer) const;
        float get_reward() const;
        
        int8_t current_player() const { return current_player_; }
        int8_t winner() const { return winner_; }

        template<typename T>
        void get_state(T* buffer) const {
            const int8_t c = current_player_;
            const int8_t o = -current_player_;

            for (int i = 0; i < NUM_ACTIONS; ++i) {
                buffer[i] = (board_[i] == c) ? T{1} : T{0};
                buffer[i + BOARD_SIZE] = (board_[i] == o) ? T{1} : T{0};
            }
        }
    
    private:
        bool check_win(int8_t player) const;

        std::array<int8_t, BOARD_SIZE> board_{};
        int8_t current_player_ = 1;
        int8_t winner_ = 0;
        uint8_t moves_played_ = 0;
};