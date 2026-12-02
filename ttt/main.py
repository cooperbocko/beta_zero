import random
import time
from game import Outcome
from ttt.tictactoe import TicTacToe



def main() -> None:
    rng = random.Random(42)
    num_games = 1_000_000
    p1_wins = 0
    p2_wins = 0
    draws = 0

    start = time.perf_counter()

    for _ in range(num_games):
        game = TicTacToe()
        running = True
        while running:
            valid = game.get_valid_moves()
            action = rng.randrange(9)
            while not valid[action]:
                action = (action + 1) % 9
            running = game.step(action)

        if game.outcome == Outcome.WIN_1:
            p1_wins += 1
        elif game.outcome == Outcome.WIN_2:
            p2_wins += 1
        else:
            draws += 1

    elapsed_ms = (time.perf_counter() - start) * 1000.0

    print(f"Simulated {num_games} games in {elapsed_ms:.2f} ms")
    print(f"P1: {p1_wins} | P2: {p2_wins} | Draws: {draws}")


if __name__ == "__main__":
    main()