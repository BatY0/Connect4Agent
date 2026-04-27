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


def get_tactical_or_best(engine, depth=7):
    """ Expert solver logic to label the frames correctly. """
    curr_pos = int(engine.current_position)
    opp_pos = int(engine.mask ^ engine.current_position)
    for col in range(7):
        if engine.can_play(col):
            move_bit = (int(engine.mask) + (1 << (col * 7))) & (63 << (col * 7))
            if engine.check_win(curr_pos | move_bit): return col
            if engine.check_win(opp_pos | move_bit): return col

    scores = engine.get_strategic_scores(depth=depth)
    max_s = max([s for s in scores if s != -99])
    best_indices = [i for i, s in enumerate(scores) if s == max_s]
    for preferred in [3, 2, 4, 1, 5, 0, 6]:
        if preferred in best_indices: return preferred
    return best_indices[0]


def generate_horizontal_biased_game(game_id, output_folder, offset):
    engine = Connect4Engine()
    rows = []

    while engine.moves < 42:
        is_ai_turn = (engine.moves % 2 != 0)

        # Label the board with the EXPERT move
        best_move = get_tactical_or_best(engine)

        board_arr = engine.get_board_array()
        img_rgb = render_board(board_arr)

        # Use 'h_game' tag for easy filtering during hardening
        tag = f"h_game_{offset + game_id}_{engine.moves}"

        # Original
        fname = f"img_{tag}.png"
        cv2.imwrite(os.path.join(output_folder, "images", fname), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        rows.append([fname, best_move])

        # Symmetry Augmentation (x2 photos per move)
        img_flip = cv2.flip(img_rgb, 1)
        fname_flip = f"img_{tag}_flip.png"
        cv2.imwrite(os.path.join(output_folder, "images", fname_flip), cv2.cvtColor(img_flip, cv2.COLOR_RGB2BGR))
        rows.append([fname_flip, 6 - best_move])

        # GAMEPLAY LOGIC
        if is_ai_turn:
            engine.play(best_move)
        else:
            # OPPONENT: High bias toward horizontal connections
            # 50% chance to try to expand horizontally, 50% random/strategic
            if random.random() < 0.5:
                valid = [c for c in range(7) if engine.can_play(c)]
                # Heuristic: Pick a move that has a neighbor on the bottom row
                horizontal_moves = [c for c in valid if (c > 0 and (engine.mask & (1 << ((c - 1) * 7)))) or (
                            c < 6 and (engine.mask & (1 << ((c + 1) * 7))))]
                engine.play(random.choice(horizontal_moves) if horizontal_moves else random.choice(valid))
            else:
                engine.play(get_tactical_or_best(engine, depth=4))

        if engine.check_win(engine.mask ^ engine.current_position): break

    return rows


if __name__ == "__main__":
    output_folder = "dataset"
    os.makedirs(os.path.join(output_folder, "images"), exist_ok=True)
    csv_path = os.path.join(output_folder, "labels.csv")

    # Calculate offset based on current file count
    try:
        offset = len(os.listdir(os.path.join(output_folder, "images")))
    except:
        offset = 0

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)

        # 500 games * ~25 moves * 2 (flip) = ~25,000 photos
        num_games = 500
        print(f"Generating ~20,000 images from {num_games} horizontal-biased games...")

        # Determine CPU count for parallel processing
        num_cores = max(1, multiprocessing.cpu_count() - 1)
        pool = multiprocessing.Pool(processes=num_cores)
        worker = partial(generate_horizontal_biased_game, output_folder=output_folder, offset=offset)

        total_rows = 0
        for game_results in tqdm(pool.imap_unordered(worker, range(num_games)), total=num_games):
            if game_results:
                writer.writerows(game_results)
                total_rows += len(game_results)

    pool.close();
    pool.join()
    print(f"\nSuccess! Added {total_rows} new images to {csv_path}.")