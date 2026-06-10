# Autonomous Driving with Reinforcement Learning in CARLA

An autonomous driving agent trained with **PPO (Proximal Policy Optimization)** inside the [CARLA 0.9.15](https://carla.org/) simulator. The agent learns to navigate from point A to point B while staying in lane, obeying speed limits, and avoiding collisions. Observations come from a semantic segmentation camera processed by a Variational Autoencoder (VAE).

---

## System Architecture

```
Semantic camera (80×160 px)
        ↓
   VAE Encoder  →  latent vector (95-D)
        ↓
  PPO Policy    →  [throttle, steering]
        ↓
   CARLA Simulator
```

### Key Components

| File | Description |
|---|---|
| `RL/RL/CarEnv.py` | Custom Gym environment interfacing with CARLA |
| `RL/RL/Encoder.py` | Variational Autoencoder (PyTorch) for feature extraction |
| `RL/RL/Train.ipynb` | Training pipeline using Stable-Baselines3 |
| `RL/RL/Tests.ipynb` | Agent evaluation notebook |

---

## Driving Environment (`CarEnv.py`)

- **Vehicle:** Tesla Model 3
- **Map:** CARLA Town02
- **Route:** `(-103.6, 46.4)` → `(99.6, -6.4)`
- **Observation:** semantic RGB image 80×160
- **Actions:** continuous — `throttle ∈ [0, 1]` and `steering ∈ [-1, 1]`

### Reward Function

| Event | Reward |
|---|---|
| Following route with good alignment | +proportional to angle cosine |
| Optimal speed (~30 km/h) | positive |
| Speed > 30 km/h | proportional penalty |
| Lateral deviation from route | proportional penalty |
| Collision | -100 (episode ends) |
| Reaching destination | final reward |

---

## VAE Encoder (`Encoder.py`)

A 4-layer convolutional network that compresses `80×160×3` images into a **95-dimensional latent vector**. Trained separately as a pre-training step before RL training.

---

## Training

### PPO Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 5e-5 |
| n_steps | 10,000 |
| Batch size | 32 |
| Gamma | 0.99 |
| Policy | MlpPolicy with VAEFeaturesExtractor |

Training is logged with **TensorBoard** (66 runs saved in `RL/RL/logs_ppo_carla/`).

---

## Requirements

### Software

- CARLA Simulator **0.9.15** — [download here](https://github.com/carla-simulator/carla/releases/tag/0.9.15)
- Python 3.7 or 3.8 (recommended for CARLA API compatibility)
- CUDA (optional, for GPU training)

### Python Dependencies

```bash
pip install stable-baselines3 torch torchvision tensorboard gym numpy opencv-python
```

The CARLA Python client is installed from the package bundled with the simulator:

```bash
pip install carla==0.9.15
# or from the .egg file in CARLA/PythonAPI/carla/dist/
```

---

## Usage

### 1. Start the CARLA simulator

```bash
./CarlaUE4.exe -windowed -ResX=400 -ResY=300
```

### 2. Train the agent

Open and run `RL/RL/Train.ipynb`. Make sure CARLA is running on `localhost:2000`.

### 3. Evaluate the agent

Open and run `RL/RL/Tests.ipynb`. Loads the trained model and runs 5 test episodes with a deterministic policy.

### 4. View training metrics

```bash
tensorboard --logdir RL/RL/logs_ppo_carla/
```

---

## Results

Training logs (66 runs) are available in `RL/RL/logs_ppo_carla/`. Representative evaluation results:

| Episode | Steps | Total Reward |
|---|---|---|
| 1 | 418 | 1271 |
| 2 | 340 | 1054 |
| 3 | 390 | 1180 |

> Trained model weights (`var_encoder_model.pth` and `ppo_carla_vae.zip`) are not included in the repo due to file size. Train from scratch following the steps above to reproduce them.

---

## Repository Structure

```
.
├── RL/
│   └── RL/
│       ├── CarEnv.py              # CARLA-Gym environment
│       ├── Encoder.py             # Variational Autoencoder
│       ├── Train.ipynb            # PPO training
│       ├── Tests.ipynb            # Evaluation
│       └── logs_ppo_carla/        # TensorBoard logs (66 runs)
├── .gitignore
└── README.md
```
