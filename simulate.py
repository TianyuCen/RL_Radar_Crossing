"""Run a frozen DDQN policy on a five-stage SUMO traffic scenario."""
import argparse
import json
from pathlib import Path

from simulation import Environment, INITS, MODELS, RADAR_RANGES, WEIGHTS, create_agent, sensor


def simulate(model, init=42, seed=11000, profile=None, weights=None):
    if profile is None:
        profile = "normal" if model in RADAR_RANGES else "clean"
    agent = create_agent(model, init)
    agent.load(weights or WEIGHTS / model / f"seed_{init}.npz")
    with Environment(model, profile) as env:
        score, stages = env.run(agent, seed, record=True)
    return dict(profile=profile, init_seed=init, overall=score, stages=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--init-seed", type=int, choices=INITS, default=42)
    parser.add_argument("--seed", type=int, default=11000, help="Traffic seed (test set 11000 to 11019)")
    parser.add_argument("--profile", choices=sensor.PROFILES,
                        help="Defaults to normal for radar and clean for ideal trajectories")
    parser.add_argument("--weights", type=Path, help="Override the bundled weights with a trained best.npz")
    args = parser.parse_args()
    try:
        result = simulate(args.model, args.init_seed, args.seed, args.profile, args.weights)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
