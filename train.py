"""Train one DDQN initialization in a clean SUMO environment."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np

from simulation import MODELS, INITS, Environment, create_agent


VALIDATION_SEEDS = range(8001, 8006)
RADAR_COUNTS = ("generated", "completed", "remaining", "collision_vehicle_events", "teleport_events")


def _write_log(path, rows):
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _checkpoint(path, agent, run, history):
    """Store radar replay transitions, both networks, Adam and the random stream."""
    tmp = path.with_suffix(".tmp.npz")
    arrays = {f"{name}{i}": value for name in ("params", "target", "m", "v")
              for i, value in enumerate(getattr(agent, name))}
    for i, column in enumerate(zip(*agent.memory)):
        arrays[f"replay{i}"] = np.asarray(column)
    np.savez(tmp, run=run, history=json.dumps(history, default=float), steps=agent.steps,
             rng=json.dumps(agent.rng.bit_generator.state), **arrays)
    tmp.replace(path)


def _restore(path, agent, run):
    with np.load(path, allow_pickle=False) as data:
        if data["run"].item() != run:
            raise ValueError("Resume requires the same model, initialization and episode budget")
        for name in ("params", "target", "m", "v"):
            for i, value in enumerate(getattr(agent, name)):
                value[:] = data[f"{name}{i}"]
        agent.steps = int(data["steps"].item())
        agent.rng.bit_generator.state = json.loads(data["rng"].item())
        if "replay0" in data:
            agent.memory.extend(zip(*(data[f"replay{i}"] for i in range(6))))
        return json.loads(data["history"].item())


def train(model, init, output_dir, episodes=500, *, resume=False, stop_after=None):
    """Train to the specified budget. A partial run keeps the full exploration schedule."""
    if model not in MODELS or init not in INITS:
        raise ValueError("Unknown model or initialization")
    limit = episodes if stop_after is None else stop_after
    if not 1 <= limit <= episodes <= 6001:
        raise ValueError("Require 1 <= stop-after <= episodes <= 6001 to avoid validation seeds")
    radar = model.startswith("radar_")
    root = Path(output_dir).resolve()
    log, weights, state = root / "training.csv", root / "best.npz", root / "resume.npz"
    run = json.dumps([model, init, episodes])
    agent = create_agent(model, init)
    if resume:
        if not radar or not state.is_file():
            raise ValueError("Resume requires an interrupted radar run with resume.npz")
        history = _restore(state, agent, run)
        if len(history) >= limit:
            raise ValueError("Resume must continue beyond the saved episode")
    else:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Choose a new or empty output directory: {root}")
        log.touch(exist_ok=False)
        history = []
    best = min((r["selection_objective"] for r in history if r["selection_objective"] != ""),
               default=float("inf"))
    if best < float("inf") and not weights.is_file():
        raise FileNotFoundError("The selected weights are missing from the interrupted run")

    def average(values):
        return sum(values) / len(values) if model == "baseline" else mean(values)

    with Environment(model, profile="clean") as env:
        for index in range(len(history), limit):
            episode, seed = index + 1, 2000 + index
            epsilon = max(.03, 1 - .97 * index / (episodes * .7))
            score, _ = env.run(agent, seed, epsilon=epsilon, training=True,
                               amp=.1 + .1 * (index % 3) / 2)
            row = dict(episode=episode, seed=seed, epsilon=epsilon, reward=score["reward"],
                       mean_delay_s=score["mean_delay_s"], mean_stops=score["mean_stops"],
                       huber_loss=score["mean_huber_loss"], validation_delay_s="",
                       validation_stops="", selection_objective="")
            if radar:
                row.update({k: score[k] for k in RADAR_COUNTS})
            if episode % 10 == 0 or episode == episodes:
                scores = [env.run(agent, s)[0] for s in VALIDATION_SEEDS]
                delay = average([s["mean_delay_s"] for s in scores])
                stops = average([s["mean_stops"] for s in scores])
                objective = delay + 4 * stops
                row.update(validation_delay_s=delay, validation_stops=stops, selection_objective=objective)
                if objective < best:
                    tmp = weights.with_suffix(".tmp.npz")
                    agent.save(tmp)
                    tmp.replace(weights)
                    best = objective
                print(f"{model} r{init} {episode}/{episodes} validation={objective:.6f}", flush=True)
            history.append(row)
            if radar and episode < episodes and (episode % 5 == 0 or episode == limit):
                _checkpoint(state, agent, run, history)
            _write_log(log, history)
    if radar and limit == episodes:
        state.unlink(missing_ok=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--init-seed", type=int, choices=INITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty directory for this run")
    parser.add_argument("--episodes", type=int, default=500, help="Exploration and training budget (default 500)")
    parser.add_argument("--stop-after", type=int, help="Stop early without changing the exploration schedule")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted radar run")
    args = parser.parse_args()
    try:
        train(args.model, args.init_seed, args.output_dir, args.episodes,
              resume=args.resume, stop_after=args.stop_after)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
