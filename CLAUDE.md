# CLAUDE.md — EKF Robot Perception

## What this project is

2D EKF localization in C++. A simulated differential-drive robot moves through a known landmark map and estimates its pose (x, y, θ) by fusing noisy odometry with range-bearing sensor measurements.

Stack: C++17, Eigen3, CMake, macOS Apple Silicon.

**Learning goal:** The user is learning both the math behind EKF and C++ simultaneously. Build one logical piece at a time — don't implement multiple steps in a single response. Explain the math behind each piece before or alongside the code.

## Build and run

```bash
# From project root
mkdir build && cd build
cmake ..
make
./ekf_localization
```

Data files are referenced by absolute path in `main()` — update if you move the repo.

## File layout

```
src/main.cpp          — all EKF code (single-file for now)
data/ground_truth.csv — 200 rows: t, v_meas, omega_meas, true_x, true_y, true_theta
data/measurements.csv — 437 rows: t, lm_id, range, bearing
data/generate_data.ipynb — generates the CSVs and will plot ekf_output.csv
CMakeLists.txt
```

## What is already implemented (src/main.cpp)

### Data structures
- `GroundTruthRow` — holds one row of ground_truth.csv
- `MeasurementRow` — holds one row of measurements.csv
- `PredictResult`  — bundles `state` (Vector3d) and `covariance` (Matrix3d)

### Functions
- `loadGroundTruth(filepath)` → `vector<GroundTruthRow>`
- `loadMeasurements(filepath)` → `vector<MeasurementRow>`
- `motionModel(state, v, omega, dt)` → `Vector3d`
  - x' = x + v·dt·cos(θ)
  - y' = y + v·dt·sin(θ)
  - θ' = θ + ω·dt
- `computeF(state, v, dt)` → `Matrix3d` — Jacobian of motion model
  ```
  [ 1,  0,  -v·dt·sin(θ) ]
  [ 0,  1,   v·dt·cos(θ) ]
  [ 0,  0,   1            ]
  ```
- `computeP(F, P, Q)` → `Matrix3d` — F·P·Fᵀ + Q
- `predict(state, P, v, omega, dt, Q)` → `PredictResult`

## What needs to be built next

Work in `src/main.cpp` unless otherwise noted.

### 1. Measurement model `h(x, lm)` → `Vector2d`

Given predicted state `x'` and a landmark position `(lx, ly)`:
```
dx = lx - x'[0]
dy = ly - x'[1]
range   = sqrt(dx² + dy²)
bearing = atan2(dy, dx) - x'[2]   ← normalize to [-π, π]
```

### 2. Measurement Jacobian `H` → `Matrix<double, 2, 3>`

Partial derivatives of h with respect to (x, y, θ):
```
     d/dx          d/dy         d/dθ
[ -dx/r        -dy/r          0  ]   ← d(range)/d(state)
[  dy/r²       -dx/r²        -1  ]   ← d(bearing)/d(state)
```
where `r = range`, `dx` and `dy` as above.

### 3. EKF update step

```
y  = z - h(x')          ← innovation; normalize y[1] to [-π, π]
S  = H·P'·Hᵀ + R        ← innovation covariance (2×2)
K  = P'·Hᵀ·S⁻¹          ← Kalman gain (3×2)
x'' = x' + K·y          ← updated state; normalize x''[2] to [-π, π]
P'' = (I₃ - K·H)·P'     ← updated covariance
```

Return an `UpdateResult` struct (or reuse `PredictResult`) with updated state and covariance.

### 4. Main timestep loop

```
for each timestep t in ground_truth:
    result = predict(state, P, v_meas, omega_meas, dt, Q)
    state  = result.state
    P      = result.covariance

    for each measurement row where row.t == t:
        lm = landmarks[row.lm_id]
        z  = Vector2d(row.range, row.bearing)
        // run update step, update state and P in place

    log t, state[0], state[1], state[2], true_x, true_y, true_theta
```

### 5. Output logging

Write `data/ekf_output.csv` with header:
```
t,est_x,est_y,est_theta,true_x,true_y,true_theta
```

Open `data/generate_data.ipynb` to plot the results.

## Noise / filter constants

```cpp
// Landmarks (0-indexed)
const vector<Vector2d> landmarks = {
    {1,1}, {2,4}, {-3,4}, {-1,-2}, {4,-4}
};

const double dt = 0.1;

// Process noise Q (3×3 — only v and omega entries matter; theta row/col = 0)
// Simplest correct form for this unicycle model:
Matrix3d Q = Matrix3d::Zero();
Q(0,0) = 0.01;    // sigma_v²
Q(1,1) = 0.0025;  // sigma_omega²

// Measurement noise R (2×2)
Matrix2d R;
R << 0.04, 0,
     0,    0.01;
```

## Angle normalization helper

Always normalize angles to [-π, π] after computing bearings and after updating θ:
```cpp
double normalizeAngle(double a) {
    while (a >  M_PI) a -= 2*M_PI;
    while (a < -M_PI) a += 2*M_PI;
    return a;
}
```

## Style conventions

- Eigen types only — no raw arrays for math.
- Single-file implementation in `src/main.cpp` for now.
- No comments explaining what the math is (it's in the README); only add one if something non-obvious is happening.
- Data file paths are hardcoded absolute paths in `main()`.
