# Adaptive Signal Control at an Isolated Intersection Using Millimeter-Wave Radar Tracks

At a four-phase intersection simulated in SUMO, a Double Deep Q-Network (Double DQN, or DDQN) decides every 5 seconds whether to keep the current green phase or switch to the next one. This repository includes four model variants, 24 pretrained checkpoints, and a complete simulation environment for comparing signal control using ideal vehicle trajectories and anonymous radar tracks.

## Quick Start

Tested on 64-bit Windows with Python 3.12 and SUMO 1.28.0. The simulator generates the road network and traffic demand automatically, so no additional data downloads are needed.

```bash
git clone https://github.com/TianyuCen/RL_Radar_Crossing.git
cd RL_Radar_Crossing
conda create -n rl_radar python=3.12 -y
conda activate rl_radar
python -m pip install -r requirements.txt
python simulate.py radar_150m --init-seed 42 --seed 11000 --profile normal
```

The simulator prints JSON to the terminal. `overall` summarizes the full run, and `stages` gives the results for each of the five traffic demand stages. In this example, 1,137 vehicles complete their trips with a mean system delay (`overall.mean_delay_s`) of approximately **23.921 seconds per vehicle**.

## Models and Observations

| Model argument | Input dimensions | Observations and control |
| --- | ---: | --- |
| `baseline` | 297 | Uses vehicle counts and mean speeds by lane and distance bin, along with lane-level queue lengths and waiting times. |
| `improved` | 129 | Groups vehicles by signal phase relative to the current phase and uses estimated arrival times, action masking, and semi-Markov returns. |
| `radar_150m` | 129 | Builds the phase-level state from anonymous radar tracks within 150 m upstream of the stop line. |
| `radar_30m` | 129 | Limits observations to 30 m upstream and is trained separately to isolate the effect of sensing range. |

The first two models use ideal vehicle trajectories from SUMO and support only the `clean` profile. Both radar models reconstruct vehicle states using cross-frame data association, longitudinal Kalman filtering, and soft lane assignment. The available profiles are `clean` (noise-free), `normal` (default), and `stress` (stress test). Even under `clean`, the radar models reconstruct tracks from anonymous measurements.

## Training and Validation

Each training run uses one model and one initialization seed. Choose from `42`, `43`, `44`, `72`, `73`, and `74`. Use a new or empty directory for the training outputs.

```bash
python train.py radar_150m --init-seed 42 --output-dir runs/radar_150m_42
```

By default, training runs for 500 episodes under the `clean` profile with traffic seeds `2000–2499`. Every 10 episodes, the trainer evaluates the model on five independent traffic scenarios with seeds `8001–8005`. It selects the checkpoint that minimizes **mean system delay + 4 × mean stops per vehicle**. The trainer writes the training log to `training.csv` and saves the best weights to `best.npz`.

After training, run a simulation with the new weights under the `normal` radar profile.

```bash
python simulate.py radar_150m --weights runs/radar_150m_42/best.npz --seed 11000 --profile normal
```

Both radar models support resuming interrupted training. If the output directory contains `resume.npz`, append `--resume` to the original training command to continue.

## License

[Apache License 2.0](LICENSE)
