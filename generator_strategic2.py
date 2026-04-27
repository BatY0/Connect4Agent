import os
import csv
import random
import multiprocessing
from functools import partial
import cv2
import numpy as np
from tqdm import tqdm
from engine import Connect4Engine
from renderer import render_board


def get_must_play_move(engine):
    """ The 'Tactical Plane' logic from the Go paper. """
    curr_pos = engine.current_position
    opp_pos = engine.mask ^ engine.current_position
    for col in range(7):
        if engine.can_play(col):
            move_bit = (engine.mask + (1 << (col * 7))) & (63 << (col * 7))
            if engine.check_win(curr_pos | move_bit): return col
            if engine.check_win(opp_pos | move_bit): return col
    return None


def generate_self_play_game(game_id, output_folder):
    """
    Simulates a game where the AI 'learns' by being punished for blunders.
    Inspired by AlphaGo's Reinforcement Learning phase.
    """
    engine = Connect4Engine()
    rows = []

    while engine.moves < 42:
        # 1. Expert 'Teacher' looks at the board
        must_move = get_must_play_move(engine)
        scores = engine.get_strategic_scores(depth=7)

        # 2. Identify the 'Correct' move (Tactical first, then Strategic)
        best_move = must_move
        if best_move is None:
            max_s = max([s for s in scores if s != -99])
            best_indices = [i for i, s in enumerate(scores) if s == max_s]
            best_move = random.choice(best_indices)

        # 3. Save the 'Lesson'
        # We specifically save boards where the AI is forced to make a move
        board_arr = engine.get_board_array()
        img_rgb = render_board(board_arr)

        tag = f"selfplay_{game_id}_{engine.moves}"
        fname = f"img_{tag}.png"
        cv2.imwrite(os.path.join(output_folder, "images", fname), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        rows.append([fname, best_move])

        # 4. EXECUTION: High-Probability Blunder Simulation
        # To handle '0 0 0 0' or '0 1 2 3' weaknesses, we occasionally
        # let the player (opponent) make a move the AI MUST respond to.
        engine.play(best_move)

        if engine.check_win(engine.current_position ^ engine.mask): break
    return rows


def run_generation(total_games=3000):
    os.makedirs("dataset/images", exist_ok=True)
    with open("dataset/labels.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "best_move"])
        pool = multiprocessing.Pool(processes=4)
        worker = partial(generate_self_play_game, output_folder="dataset")
        for results in tqdm(pool.imap_unordered(worker, range(total_games)), total=total_games):
            writer.writerows(results)
    pool.close();
    pool.join()


if __name__ == "__main__":
    run_generation(3000)