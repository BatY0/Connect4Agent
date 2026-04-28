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
    """
    Detects if there is an immediate win or an immediate block required.
    """
    curr_pos = engine.current_position
    opp_pos = engine.mask ^ engine.current_position
    for col in range(7):
        if engine.can_play(col):
            # Find the bit where the piece would land
            move_bit = (engine.mask + (1 << (col * 7))) & (63 << (col * 7))
            if engine.check_win(curr_pos | move_bit): return col
            if engine.check_win(opp_pos | move_bit): return col
    return None


def get_best_strategic_move(scores):
    valid = [s for s in scores if s != -99]
    if not valid: return None
    max_s = max(valid)
    best_indices = [i for i, s in enumerate(scores) if s == max_s]
    for move in [3, 2, 4, 1, 5, 0, 6]:
        if move in best_indices: return move
    return best_indices[0]


def generate_mixed_game(game_id, output_folder):
    engine = Connect4Engine()
    rows = []
    # Decide game type: 0=Strategic, 1=Blunder/Tactical, 2=Random/Messy
    game_type = random.choices([0, 1, 2], weights=[40, 40, 20])[0]

    while engine.moves < 42:
        # Check for immediate tactical threats FIRST
        must_move = get_must_play_move(engine)
        scores = engine.get_strategic_scores(depth=6)

        # Save every state where a tactical block is required OR every 2nd strategic move
        should_save = (must_move is not None) or (engine.moves % 2 == 0)

        if should_save:
            board_arr = engine.get_board_array()
            # If tactical threat exists, that is the ONLY correct move
            best_move = must_move if must_move is not None else get_best_strategic_move(scores)

            prefix = "tactical" if must_move is not None else "strat"
            tag = f"{prefix}_{game_id}_{engine.moves}"

            img_rgb = render_board(board_arr)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            fname = f"img_{tag}.png"
            cv2.imwrite(os.path.join(output_folder, "images", fname), img_bgr)
            rows.append([fname, best_move])

            # Flip for symmetry
            img_flip = cv2.flip(img_bgr, 1)
            fname_flip = f"img_{tag}_flip.png"
            cv2.imwrite(os.path.join(output_folder, "images", fname_flip), img_flip)
            rows.append([fname_flip, 6 - best_move])

        # Move execution based on game type
        if must_move is not None:
            engine.play(must_move)
        elif game_type == 0:  # Strategic
            engine.play(get_best_strategic_move(scores))
        elif game_type == 1:  # Blunder (50% chance to play wrong to create threats)
            if random.random() < 0.5:
                valid_cols = [c for c in range(7) if engine.can_play(c)]
                engine.play(random.choice(valid_cols))
            else:
                engine.play(get_best_strategic_move(scores))
        else:  # Random/Messy
            valid_cols = [c for c in range(7) if engine.can_play(c)]
            engine.play(random.choice(valid_cols))

        if engine.check_win(engine.current_position ^ engine.mask): break
    return rows


def run_generation(total_games=3000):
    os.makedirs("dataset/images", exist_ok=True)
    csv_path = "dataset/labels.csv"

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "best_move"])
        pool = multiprocessing.Pool(processes=4)
        worker = partial(generate_mixed_game, output_folder="dataset")

        for results in tqdm(pool.imap_unordered(worker, range(total_games)), total=total_games):
            writer.writerows(results)
    pool.close()
    pool.join()


if __name__ == "__main__":
    run_generation(5000)