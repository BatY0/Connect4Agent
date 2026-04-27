import os
import csv
import random
import multiprocessing
from functools import partial
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from engine import Connect4Engine
from renderer import render_board


def get_must_play_move(engine):
    curr_pos = int(engine.current_position)
    opp_pos = int(engine.mask ^ engine.current_position)
    for col in range(7):
        if engine.can_play(col):
            move_bit = (int(engine.mask) + (1 << (col * 7))) & (63 << (col * 7))
            if engine.check_win(curr_pos | move_bit): return col
            if engine.check_win(opp_pos | move_bit): return col
    return None


def generate_diagonal_trap(game_id, output_folder, starting_offset):
    """
    Creates diagonal threats (stairs) propped up by random filler pieces.
    """
    engine = Connect4Engine()
    rows = []

    # 1. Randomly decide diagonal direction: / (True) or \ (False)
    is_positive_slope = random.choice([True, False])

    # 2. Pick a starting point that allows for a 4-in-a-row
    if is_positive_slope:
        start_col = random.randint(0, 3)
        start_row = random.randint(0, 2)
        cols = [start_col, start_col + 1, start_col + 2, start_col + 3]
        row_indices = [start_row, start_row + 1, start_row + 2, start_row + 3]
    else:
        start_col = random.randint(3, 6)
        start_row = random.randint(0, 2)
        cols = [start_col, start_col - 1, start_col - 2, start_col - 3]
        row_indices = [start_row, start_row + 1, start_row + 2, start_row + 3]

    # 3. Prop up the diagonal: Fill all slots below the diagonal pieces
    # Otherwise, the pieces would "fall" to the bottom.
    for i in range(3):  # We place 3 pieces first
        c, r = cols[i], row_indices[i]
        # Fill everything below row r in column c
        for fill_r in range(r + 1):
            bit = 1 << (c * 7 + fill_r)
            engine.mask |= bit
            if fill_r == r:
                engine.current_position |= bit  # This is the diagonal piece (Opponent Red)
            else:
                if random.random() > 0.5: engine.current_position |= bit  # Random filler

    # 4. Fill below the 4th slot (the empty slot the AI must block)
    target_c, target_r = cols[3], row_indices[3]
    for fill_r in range(target_r):
        bit = 1 << (target_c * 7 + fill_r)
        engine.mask |= bit
        if random.random() > 0.5: engine.current_position |= bit

    # Set turn to AI
    engine.moves = 11

    # 5. Find the required block
    must_move = get_must_play_move(engine)

    if must_move is not None and engine.can_play(must_move):
        board_arr = engine.get_board_array()
        img_rgb = render_board(board_arr)

        unique_id = starting_offset + game_id
        tag = f"d_trap_{unique_id}"

        fname = f"img_{tag}.png"
        cv2.imwrite(os.path.join(output_folder, "images", fname), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        rows.append([fname, must_move])

        # Symmetry (Flipping a / diagonal makes a \ diagonal)
        img_flip = cv2.flip(img_rgb, 1)
        fname_flip = f"img_{tag}_flip.png"
        cv2.imwrite(os.path.join(output_folder, "images", fname_flip), cv2.cvtColor(img_flip, cv2.COLOR_RGB2BGR))
        rows.append([fname_flip, 6 - must_move])

    return rows


if __name__ == "__main__":
    output_folder = "dataset"
    csv_path = os.path.join(output_folder, "labels.csv")

    os.makedirs(os.path.join(output_folder, "images"), exist_ok=True)
    starting_offset = len(os.listdir(os.path.join(output_folder, "images")))

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        num_traps = 5000  # Generate a solid block of diagonal data
        print(f"Generating {num_traps * 2} Diagonal Stress Samples...")

        pool = multiprocessing.Pool(processes=multiprocessing.cpu_count() - 1)
        worker = partial(generate_diagonal_trap, output_folder=output_folder, starting_offset=starting_offset)

        for results in tqdm(pool.imap_unordered(worker, range(num_traps)), total=num_traps):
            if results: writer.writerows(results)

    pool.close();
    pool.join()
    print(f"Done! labels.csv updated.")