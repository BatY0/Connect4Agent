import argparse
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from engine import Connect4Engine
from renderer import render_board
from utils import Connect4VisionModel


MODEL_INIT_PATH = "models/best_connect4_model_hardened.pth"
MODEL_BASELINE_PATH = "models/best_connect4_model_hardened.pth"
MODEL_OUTPUT_PATH = "models/best_connect4_model_rl_solver.pth"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def board_to_tensor(engine: Connect4Engine, transform, device: torch.device) -> torch.Tensor:
    board_img = render_board(engine.get_board_array())
    image = Image.fromarray(board_img)
    return transform(image).unsqueeze(0).to(device)


def get_legal_mask(engine: Connect4Engine, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(7, dtype=torch.bool, device=device)
    for col in range(7):
        mask[col] = engine.can_play(col)
    return mask


def get_must_play_move(engine: Connect4Engine):
    curr_pos = engine.current_position
    opp_pos = engine.mask ^ engine.current_position
    for col in range(7):
        if engine.can_play(col):
            move_bit = (engine.mask + (1 << (col * 7))) & (63 << (col * 7))
            if engine.check_win(curr_pos | move_bit):
                return col
            if engine.check_win(opp_pos | move_bit):
                return col
    return None


def get_best_strategic_move(scores):
    valid = [s for s in scores if s != -99]
    if not valid:
        return None
    max_s = max(valid)
    best_indices = [i for i, s in enumerate(scores) if s == max_s]
    for move in [3, 2, 4, 1, 5, 0, 6]:
        if move in best_indices:
            return move
    return best_indices[0]


def masked_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    masked = logits.clone()
    masked[~legal_mask] = -1e9
    return masked


def sample_action(masked_policy_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = torch.softmax(masked_policy_logits, dim=-1)
    dist = torch.distributions.Categorical(probs=probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    entropy = dist.entropy()
    return action, log_prob, entropy


def policy_move(
    model: Connect4VisionModel,
    engine: Connect4Engine,
    transform,
    device: torch.device,
) -> int:
    with torch.no_grad():
        inp = board_to_tensor(engine, transform, device)
        logits = model(inp).squeeze(0)
        legal_mask = get_legal_mask(engine, device)
        masked = masked_logits(logits, legal_mask)
        return int(torch.argmax(masked).item())


def get_solver_scores_cached(
    engine: Connect4Engine,
    depth: int,
    cache: dict,
):
    key = (engine.current_position, engine.mask, engine.moves, depth)
    if key not in cache:
        cache[key] = engine.get_strategic_scores(depth=depth)
    return cache[key]


def choose_hybrid_depth(
    engine: Connect4Engine,
    student_probs: torch.Tensor,
    legal_mask: torch.Tensor,
    args,
) -> int:
    if engine.moves >= args.hybrid_late_move_threshold:
        return args.hybrid_deep_depth

    legal_probs = student_probs[legal_mask]
    if legal_probs.numel() >= 2:
        top2 = torch.topk(legal_probs, k=2).values
        margin = float(top2[0] - top2[1])
        if margin < args.hybrid_uncertainty_margin:
            return args.hybrid_deep_depth

    if random.random() < args.hybrid_deep_probability:
        return args.hybrid_deep_depth

    return args.hybrid_fast_depth


def build_teacher_distribution(
    engine: Connect4Engine,
    depth: int,
    cache: dict,
    device: torch.device,
    temperature: float,
) -> torch.Tensor:
    must_move = get_must_play_move(engine)
    if must_move is not None:
        teacher = torch.zeros(7, dtype=torch.float32, device=device)
        teacher[must_move] = 1.0
        return teacher

    scores = get_solver_scores_cached(engine, depth, cache)
    legal_cols = [c for c in range(7) if engine.can_play(c)]
    if not legal_cols:
        return torch.full((7,), 1.0 / 7.0, dtype=torch.float32, device=device)

    legal_scores = torch.tensor(
        [scores[c] for c in legal_cols],
        dtype=torch.float32,
        device=device,
    )
    scaled = legal_scores / max(temperature, 1e-3)
    legal_probs = torch.softmax(scaled, dim=0)
    teacher = torch.zeros(7, dtype=torch.float32, device=device)
    for idx, col in enumerate(legal_cols):
        teacher[col] = legal_probs[idx]
    return teacher


@dataclass
class StepRecord:
    actor: int
    log_prob: torch.Tensor
    entropy: torch.Tensor
    solver_ce: torch.Tensor


def evaluate_vs_baseline(
    model: Connect4VisionModel,
    baseline_model: Connect4VisionModel,
    transform,
    device: torch.device,
    games: int,
) -> dict:
    wins = draws = losses = 0
    for game_idx in range(games):
        engine = Connect4Engine()
        rl_starts = (game_idx % 2 == 0)
        while True:
            actor = engine.moves % 2
            rl_turn = (actor == 0 and rl_starts) or (actor == 1 and not rl_starts)
            if rl_turn:
                move = policy_move(model, engine, transform, device)
            else:
                move = policy_move(baseline_model, engine, transform, device)
            engine.play(move)

            just_played = (engine.moves - 1) % 2
            if engine.check_win(int(engine.mask ^ engine.current_position)):
                rl_won = (just_played == 0 and rl_starts) or (just_played == 1 and not rl_starts)
                if rl_won:
                    wins += 1
                else:
                    losses += 1
                break
            if engine.moves == 42:
                draws += 1
                break
    total = max(games, 1)
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / total,
    }


def evaluate_vs_engine(
    model: Connect4VisionModel,
    transform,
    device: torch.device,
    games: int,
    depth: int,
) -> dict:
    wins = draws = losses = 0
    for game_idx in range(games):
        engine = Connect4Engine()
        rl_starts = (game_idx % 2 == 0)
        while True:
            actor = engine.moves % 2
            rl_turn = (actor == 0 and rl_starts) or (actor == 1 and not rl_starts)

            if rl_turn:
                move = policy_move(model, engine, transform, device)
            else:
                must_move = get_must_play_move(engine)
                if must_move is not None:
                    move = must_move
                else:
                    scores = engine.get_strategic_scores(depth=depth)
                    move = get_best_strategic_move(scores)

            engine.play(move)
            just_played = (engine.moves - 1) % 2

            if engine.check_win(int(engine.mask ^ engine.current_position)):
                rl_won = (just_played == 0 and rl_starts) or (just_played == 1 and not rl_starts)
                if rl_won:
                    wins += 1
                else:
                    losses += 1
                break
            if engine.moves == 42:
                draws += 1
                break
    total = max(games, 1)
    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / total,
    }


def run_episode(
    model: Connect4VisionModel,
    transform,
    device: torch.device,
    solver_cache: dict,
    solver_temperature: float,
    args,
) -> tuple[list[StepRecord], float, int]:
    model.train()
    engine = Connect4Engine()
    records = []
    illegal_attempts = 0

    while True:
        actor = engine.moves % 2
        inp = board_to_tensor(engine, transform, device)
        logits = model(inp).squeeze(0)

        legal_mask = get_legal_mask(engine, device)
        masked = masked_logits(logits, legal_mask)
        action, log_prob, entropy = sample_action(masked)
        action_idx = int(action.item())

        if not engine.can_play(action_idx):
            illegal_attempts += 1
            legal_idx = torch.nonzero(legal_mask).squeeze(-1)
            action_idx = int(legal_idx[torch.randint(0, legal_idx.numel(), (1,)).item()].item())

        student_probs = torch.softmax(masked, dim=-1)
        if args.solver_mode == "hybrid":
            teacher_depth = choose_hybrid_depth(
                engine=engine,
                student_probs=student_probs,
                legal_mask=legal_mask,
                args=args,
            )
        elif args.solver_mode == "deep":
            teacher_depth = args.hybrid_deep_depth
        else:
            teacher_depth = args.hybrid_fast_depth

        teacher_dist = build_teacher_distribution(
            engine=engine,
            depth=teacher_depth,
            cache=solver_cache,
            device=device,
            temperature=solver_temperature,
        )
        student_log_probs = torch.log_softmax(masked, dim=-1)
        solver_ce = -(teacher_dist * student_log_probs).sum()

        records.append(
            StepRecord(
                actor=actor,
                log_prob=log_prob,
                entropy=entropy,
                solver_ce=solver_ce,
            )
        )

        engine.play(action_idx)
        if engine.check_win(int(engine.mask ^ engine.current_position)) or engine.moves == 42:
            break

    if engine.moves == 42 and not engine.check_win(int(engine.mask ^ engine.current_position)):
        winner = None
    else:
        winner = (engine.moves - 1) % 2

    step_count = len(records)
    total_records = max(step_count, 1)
    illegal_rate = illegal_attempts / total_records

    if winner is None:
        rewards = [0.0 for _ in records]
    else:
        rewards = [1.0 if rec.actor == winner else -1.0 for rec in records]

    total_pg = torch.stack([-rec.log_prob * reward for rec, reward in zip(records, rewards)]).mean()
    total_solver = torch.stack([rec.solver_ce for rec in records]).mean()
    total_entropy = torch.stack([rec.entropy for rec in records]).mean()

    return [StepRecord(-1, total_pg, total_entropy, total_solver)], illegal_rate, step_count


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = get_transform()

    model = Connect4VisionModel().to(device)
    if not os.path.exists(args.init_model):
        raise FileNotFoundError(f"Initial model not found: {args.init_model}")
    try:
        checkpoint = torch.load(args.init_model, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(args.init_model, map_location=device)
    model.load_state_dict(checkpoint)
    print(f"Loaded init checkpoint: {args.init_model}")

    baseline_model = Connect4VisionModel().to(device)
    try:
        baseline_checkpoint = torch.load(args.baseline_model, map_location=device, weights_only=False)
    except TypeError:
        baseline_checkpoint = torch.load(args.baseline_model, map_location=device)
    baseline_model.load_state_dict(baseline_checkpoint)
    baseline_model.eval()
    print(f"Loaded baseline checkpoint: {args.baseline_model}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_time = time.time()
    max_seconds = int(args.time_budget_hours * 3600)
    decisions = 0
    updates = 0
    best_metric = -1.0
    solver_cache = {}

    while time.time() - start_time < max_seconds:
        progress = min((time.time() - start_time) / max_seconds, 1.0)
        if progress < 0.6:
            args.hybrid_fast_depth = args.depth_start
        else:
            args.hybrid_fast_depth = args.depth_end

        # Anneal from solver-heavy to RL-heavy.
        solver_weight = args.w_solver_start + progress * (args.w_solver_end - args.w_solver_start)
        pg_weight = args.w_pg_start + progress * (args.w_pg_end - args.w_pg_start)

        batch_pg = []
        batch_solver = []
        batch_entropy = []
        illegal_rates = []
        batch_steps = 0

        while batch_steps < args.decisions_per_update and (time.time() - start_time < max_seconds):
            episode_records, illegal_rate, step_count = run_episode(
                model=model,
                transform=transform,
                device=device,
                solver_cache=solver_cache,
                solver_temperature=args.solver_temperature,
                args=args,
            )
            # run_episode returns one aggregate record holder with:
            # log_prob -> policy gradient loss aggregate
            # entropy -> entropy aggregate
            # solver_ce -> solver CE aggregate
            rec = episode_records[0]
            batch_pg.append(rec.log_prob)
            batch_solver.append(rec.solver_ce)
            batch_entropy.append(rec.entropy)
            illegal_rates.append(illegal_rate)

            batch_steps += step_count
            decisions += step_count

        if not batch_pg:
            break

        loss_pg = torch.stack(batch_pg).mean()
        loss_solver = torch.stack(batch_solver).mean()
        entropy_bonus = torch.stack(batch_entropy).mean()
        total_loss = pg_weight * loss_pg + solver_weight * loss_solver - args.w_ent * entropy_bonus

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        updates += 1

        if updates % args.log_interval == 0:
            mean_illegal = float(np.mean(illegal_rates)) if illegal_rates else 0.0
            elapsed = time.time() - start_time
            print(
                f"[Update {updates}] decisions={decisions} mode={args.solver_mode} "
                f"fast_depth={args.hybrid_fast_depth} deep_depth={args.hybrid_deep_depth} "
                f"loss={total_loss.item():.4f} pg={loss_pg.item():.4f} solver={loss_solver.item():.4f} "
                f"entropy={entropy_bonus.item():.4f} illegal_rate={mean_illegal:.6f} elapsed_min={elapsed/60:.1f}"
            )

        if updates % args.eval_interval == 0:
            model.eval()
            vs_baseline = evaluate_vs_baseline(
                model=model,
                baseline_model=baseline_model,
                transform=transform,
                device=device,
                games=args.eval_games,
            )
            vs_engine = evaluate_vs_engine(
                model=model,
                transform=transform,
                device=device,
                games=args.eval_games,
                depth=args.eval_engine_depth,
            )

            metric = 0.6 * vs_baseline["win_rate"] + 0.4 * vs_engine["win_rate"]
            print(
                f"[Eval {updates}] "
                f"vs_baseline win/draw/loss={vs_baseline['wins']}/{vs_baseline['draws']}/{vs_baseline['losses']} "
                f"vs_engine win/draw/loss={vs_engine['wins']}/{vs_engine['draws']}/{vs_engine['losses']} "
                f"metric={metric:.4f}"
            )

            if metric > best_metric:
                best_metric = metric
                os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
                torch.save(model.state_dict(), args.output_model)
                print(f"Saved new best RL model to {args.output_model} (metric={metric:.4f})")

            model.train()

    if best_metric < 0:
        os.makedirs(os.path.dirname(args.output_model), exist_ok=True)
        torch.save(model.state_dict(), args.output_model)
        print("No scheduled evaluation occurred; saved final model snapshot.")

    print("RL solver-guided fine-tuning complete.")


def parse_args():
    parser = argparse.ArgumentParser(description="Solver-guided RL fine-tuning for Connect4 vision model.")
    parser.add_argument("--init-model", type=str, default=MODEL_INIT_PATH)
    parser.add_argument("--baseline-model", type=str, default=MODEL_BASELINE_PATH)
    parser.add_argument("--output-model", type=str, default=MODEL_OUTPUT_PATH)
    parser.add_argument("--time-budget-hours", type=float, default=11.5)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth-start", type=int, default=4)
    parser.add_argument("--depth-end", type=int, default=6)
    parser.add_argument("--solver-temperature", type=float, default=2.0)
    parser.add_argument("--w-pg-start", type=float, default=1.0)
    parser.add_argument("--w-pg-end", type=float, default=1.4)
    parser.add_argument("--w-solver-start", type=float, default=1.5)
    parser.add_argument("--w-solver-end", type=float, default=0.8)
    parser.add_argument("--w-ent", type=float, default=0.01)
    parser.add_argument("--decisions-per-update", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=15)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--eval-engine-depth", type=int, default=5)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--solver-mode",
        type=str,
        choices=["fast", "hybrid", "deep"],
        default="hybrid",
        help="Teacher mode: fast depth only, hybrid selective deepening, or deep depth only.",
    )
    parser.add_argument(
        "--hybrid-fast-depth",
        type=int,
        default=4,
        help="Fast teacher depth used for most states.",
    )
    parser.add_argument(
        "--hybrid-deep-depth",
        type=int,
        default=7,
        help="Deep teacher depth for late/uncertain sampled states.",
    )
    parser.add_argument(
        "--hybrid-late-move-threshold",
        type=int,
        default=18,
        help="Use deep depth when moves >= this threshold.",
    )
    parser.add_argument(
        "--hybrid-uncertainty-margin",
        type=float,
        default=0.08,
        help="Use deep depth when top-2 policy probability margin is below this value.",
    )
    parser.add_argument(
        "--hybrid-deep-probability",
        type=float,
        default=0.15,
        help="Random fraction of states to send to deep teacher for extra coverage.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
