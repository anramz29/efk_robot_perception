# EKF Robot Perception

A 2D Extended Kalman Filter (EKF) localization system implemented in C++. A simulated differential-drive robot navigates among known point landmarks and uses range-bearing measurements to estimate its pose (x, y, θ) over time.

## Overview

The robot moves in a circle through a known map of 5 landmarks. At each timestep, it receives noisy odometry and range-bearing sensor readings. The EKF fuses these to maintain a running estimate of the robot's pose.

**Landmarks (known map):**

| ID | x   | y   |
|----|-----|-----|
| 0  |  1  |  1  |
| 1  |  2  |  4  |
| 2  | -3  |  4  |
| 3  | -1  | -2  |
| 4  |  4  | -4  |

**Simulation parameters:**
- Start pose: (0, 0, 20°)
- 200 timesteps, dt = 0.1 s
- v = 1.0 m/s, ω = 0.3 rad/s (circular trajectory)

**Noise model:**

| Source      | Param         | Sigma | Variance |
|-------------|---------------|-------|----------|
| Velocity    | σ_v           | 0.1   | 0.01     |
| Angular vel | σ_ω           | 0.05  | 0.0025   |
| Range       | σ_r           | 0.2   | 0.04     |
| Bearing     | σ_b           | 0.1   | 0.01     |

Q = diag(0.01, 0.0025), R = diag(0.04, 0.01)

## Prerequisites

- CMake >= 3.16
- C++17 compiler (clang++ on Apple Silicon)
- Eigen3
- Python + Jupyter (for data generation and visualization)


## Build

```bash
mkdir build && cd build
cmake ..
make
```

## Run

```bash
./build/ekf_localization
```

Output is logged to `data/ekf_output.csv` (estimated pose vs. ground truth). Open `data/generate_data.ipynb` to regenerate the dataset or plot results.

## Project Structure

```
efk_robot_perception/
├── CMakeLists.txt
├── src/
│   └── main.cpp          # EKF implementation
├── data/
│   ├── generate_data.ipynb   # Dataset generation + results visualization
│   ├── ground_truth.csv      # t, v_meas, omega_meas, true_x, true_y, true_theta
│   └── measurements.csv      # t, lm_id, range, bearing (437 rows)
└── build/                    # gitingored
```

## Data Format

**ground_truth.csv** (200 rows):
```
t, v_meas, omega_meas, true_x, true_y, true_theta
```

**measurements.csv** (437 rows — not every landmark is visible every step):
```
t, lm_id, range, bearing
```

## EKF Algorithm

### Predict
```
x' = f(x, u)          — motion model (bicycle/unicycle kinematics)
F  = ∂f/∂x            — Jacobian of motion model
P' = F·P·Fᵀ + Q       — covariance propagation
```

### Update (per landmark measurement)
```
h(x', lm)             — expected range and bearing to landmark
H  = ∂h/∂x            — Jacobian of measurement model (2×3)
y  = z - h(x')        — innovation
S  = H·P'·Hᵀ + R      — innovation covariance
K  = P'·Hᵀ·S⁻¹        — Kalman gain
x'' = x' + K·y        — updated state
P'' = (I - K·H)·P'    — updated covariance
```

## Implementation Status

- [x] CSV data loaders (`GroundTruthRow`, `MeasurementRow`)
- [x] Motion model `f(x, u)`
- [x] Motion Jacobian `F`
- [x] Covariance prediction `P'`
- [x] `predict()` function
- [ ] Measurement model `h(x, lm)` → range, bearing
- [ ] Measurement Jacobian `H` (2×3)
- [ ] EKF update step
- [ ] Main timestep loop
- [ ] Output logging to `data/ekf_output.csv`
- [ ] Results visualization in Jupyter notebook
