import torch
import numpy as np
import cv2
import os
import argparse
from torchvision import transforms
from PIL import Image

# Core project files
from utils import Connect4VisionModel
from engine import Connect4Engine
from renderer import render_board

# --- CONFIGURATION ---
DEFAULT_RL_MODEL_PATH = "models/best_connect4_model_rl_solver.pth"
DEFAULT_HARDENED_MODEL_PATH = "models/best_connect4_model_hardened.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_NAME = "Connect 4: Grandmaster Vision (Pure AI)"
DISPLAY_SIZE = 600

# --- GLOBAL STATE FOR MOUSE ---
clicked_column = -1


def mouse_callback(event, x, y, flags, param):
    global clicked_column
    if event == cv2.EVENT_LBUTTONDOWN:
        col = int(x / (DISPLAY_SIZE / 7))
        if 0 <= col <= 6:
            clicked_column = int(col)


def resolve_model_path(user_path=None):
    if user_path:
        return user_path
    if os.path.exists(DEFAULT_RL_MODEL_PATH):
        return DEFAULT_RL_MODEL_PATH
    return DEFAULT_HARDENED_MODEL_PATH


def load_model(model_path):
    model = Connect4VisionModel().to(DEVICE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} not found. Please train the model first.")
    try:
        try:
            checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        except TypeError:
            # Older PyTorch versions do not support the weights_only argument.
            checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint)
        model.eval()
        print(f"Success: AI Model loaded from {model_path}")
        print("Mode: PURE VISION + TEST-TIME AUGMENTATION (TTA)")
        return model
    except Exception as exc:
        raise RuntimeError(f"Error loading model: {exc}") from exc

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def play(model):
    global clicked_column
    engine = Connect4Engine()

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    print("\n" + "=" * 45)
    print(" CONNECT 4: STRATEGIC VISION AI (TTA ENABLED)")
    print(" AI looks at the board and its mirror for consensus.")
    print(" - Click to move | Press ESC to quit")
    print("=" * 45)

    while True:
        # 1. Prepare Display
        board_arr = engine.get_board_array()
        img_rgb = render_board(board_arr)

        display_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        display_img = cv2.resize(display_img, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)


        cv2.imshow(WINDOW_NAME, display_img)

        # 2. Check for End Game
        if engine.moves > 0 and engine.check_win(int(engine.mask ^ engine.current_position)):
            winner = "AI (Yellow)" if engine.moves % 2 == 0 else "Player (Red)"
            print(f"\n*** GAME OVER: {winner} WINS! ***")
            cv2.waitKey(0)
            break

        if engine.moves == 42:
            print("\n*** DRAW! ***")
            cv2.waitKey(0)
            break

        # 3. Handle Input
        key = cv2.waitKey(10) & 0xFF
        if key == 27: break

        target_col = -1
        if ord('0') <= key <= ord('6'):
            target_col = int(key - ord('0'))
        elif clicked_column != -1:
            target_col = clicked_column
            clicked_column = -1

            # 4. Process Move
        if target_col != -1:
            if engine.can_play(target_col):
                # --- PLAYER MOVE ---
                engine.play(target_col)

                if engine.check_win(int(engine.mask ^ engine.current_position)):
                    continue

                # --- AI TURN (PURE VISION + TTA) ---
                current_board_img = render_board(engine.get_board_array())

                with torch.no_grad():
                    # View 1: Original Board
                    img_orig = Image.fromarray(current_board_img)
                    input_orig = transform(img_orig).unsqueeze(0).to(DEVICE)
                    out_orig = model(input_orig)
                    probs_orig = torch.softmax(out_orig, dim=1).cpu().numpy()[0]

                    # View 2: Mirrored Board (Test-Time Augmentation)
                    # This fixes "one-sided" bias in the model
                    img_mirror = Image.fromarray(cv2.flip(current_board_img, 1))
                    input_mirror = transform(img_mirror).unsqueeze(0).to(DEVICE)
                    out_mirror = model(input_mirror)
                    probs_mirror = torch.softmax(out_mirror, dim=1).cpu().numpy()[0]

                    # Reverse mirrored probabilities back to original orientation
                    probs_mirror_corrected = probs_mirror[::-1]

                    # Consolidate views for better accuracy
                    final_probs = (probs_orig + probs_mirror_corrected) / 2.0

                    # Mask invalid columns
                    for c in range(7):
                        if not engine.can_play(c):
                            final_probs[c] = -1.0

                    move = int(np.argmax(final_probs))

                print(f"AI Consensus: Column {move} (Confidence: {final_probs[move]:.2f})")
                engine.play(move)
            else:
                print(f"Column {target_col} is full!")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Connect4 against the trained model.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Checkpoint path. Defaults to RL model if available, otherwise hardened model.",
    )
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path)
    ai_model = load_model(model_path)
    play(ai_model)