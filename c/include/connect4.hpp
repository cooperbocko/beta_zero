#pragma once

#include <array>
#include <cstdint>

class Connect4 {
    public:
        static constexpr int ROWS = 6;
        static constexpr int COLS = 7;
        static constexpr int BOARD_SIZE = 6 * 7;
        static constexpr int NUM_ACTIONS = 7;
        static constexpr int MAX_DEPTH = 6 * 7;
        static constexpr int STATE_SIZE = 6 * 7 * 2;

        Connect4() = default;

        void step(int action);
        std::array<bool, NUM_ACTIONS> get_legal_moves() const;
        bool is_terminal() const;
        void get_state(int* buffer) const;
        float get_reward() const;

        int8_t current_player() const { return current_player_; }
        int8_t winner() const { return winner_; }

        template <typename T>
        void get_state(T* buffer) const {
            const uint64_t p = position_;
            const uint64_t o = position_ ^ mask_;

            for (int i = 0; i < ROWS; ++i) {
                const int row = (ROWS - 1) - i;
                for (int j = 0; j < COLS; ++j) {
                    const uint64_t bit = UINT64_C(1) << (j * COLS + row);
                    const int index = i * COLS + j;
                    buffer[index] = (p & bit) ? T{1} : T{0};
                    buffer[BOARD_SIZE + index] = (o & bit) ? T{1} : T{0};
                }
            }
        }

    private:
        bool check_win(uint64_t board) const;

        uint64_t position_ = 0;
        uint64_t mask_ = 0;
        int8_t current_player_ = 1;
        int8_t winner_ = 0;
        uint8_t moves_played_ = 0;
};