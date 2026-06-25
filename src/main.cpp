#include <iostream>
#include <Eigen/Dense>

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct GroundTruthRow {
    int t;
    double v_meas;
    double omega_meas;
    double true_x;
    double true_y;
    double true_theta;
};

struct MeasurementRow {
    int t;
    int lm_id;
    double range;
    double bearing;
};

std::vector<GroundTruthRow> loadGroundTruth(const std::string& filepath) {
    std::vector<GroundTruthRow> data;
    std::ifstream file(filepath);
    std::string line;

    std::getline(file, line); // skip header row

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string token;
        GroundTruthRow row;

        std::getline(ss, token, ','); row.t           = std::stoi(token);
        std::getline(ss, token, ','); row.v_meas      = std::stod(token);
        std::getline(ss, token, ','); row.omega_meas  = std::stod(token);
        std::getline(ss, token, ','); row.true_x      = std::stod(token);
        std::getline(ss, token, ','); row.true_y      = std::stod(token);
        std::getline(ss, token, ','); row.true_theta  = std::stod(token);

        data.push_back(row);
    }
    return data;
}

std::vector<MeasurementRow> loadMeasurements(const std::string& filepath) {
    std::vector<MeasurementRow> data;
    std::ifstream file(filepath);
    std::string line;

    std::getline(file, line); // skip header row

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string token;
        MeasurementRow row;

        std::getline(ss, token, ','); row.t       = std::stoi(token);
        std::getline(ss, token, ','); row.lm_id   = std::stoi(token);
        std::getline(ss, token, ','); row.range   = std::stod(token);
        std::getline(ss, token, ','); row.bearing = std::stod(token);

        data.push_back(row);
    }
    return data;
}


// --------- Predict Steps for EFK --------------
struct PredictResult{
    Eigen::Vector3d state;
    Eigen::Matrix3d covariance;
};

Eigen::Vector3d motionModel(Eigen::Vector3d state, double v, double omega, double dt){
    // Motion model: propagates the state forward one timestep
    // x'     = x + v·dt·cos(θ)
    // y'     = y + v·dt·sin(θ)
    // theta' = theta + omega·dt

    double x        = state[0];
    double y        = state[1];
    double theta    = state[2];

    double x_new     = x + v * dt * std::cos(theta);
    double y_new     = y + v * dt * std::sin(theta);
    double theta_new = theta + omega * dt; 

    Eigen::Vector3d result;
    result << x_new, y_new, theta_new;

    return result;
}

Eigen::Matrix3d computeF(Eigen::Vector3d state, double v, double dt){
    // F is the Jacobian of the motion model with respect to the state
    // each row is one output (x', y', theta') and each column is one input (x, y, theta)
    //
    //          d/dx    d/dy       d/dtheta
    // x'   [    1       0    -v·dt·sin(θ) ]
    // y'   [    0       1     v·dt·cos(θ) ]
    // θ'   [    0       0         1       ]

    Eigen::Matrix3d F;
    F << 1, 0, -v * dt * std::sin(state[2]),
         0, 1,  v * dt * std::cos(state[2]),
         0, 0,                            1;
    
    return F;
}

Eigen::Matrix3d computeP(Eigen::Matrix3d F, Eigen::Matrix3d P, Eigen::Matrix3d Q){
    // Propagate covariance forward through the linearized motion model
    // P' = F · P · Fᵀ + Q
    // F  = Jacobian of motion model (how uncertainty transforms through motion)
    // Q  = process noise (uncertainty added by the motion itself)
    return F * P * F.transpose() + Q;
}

PredictResult predict(Eigen::Vector3d state, Eigen::Matrix3d P, double v, 
                        double omega, double dt, Eigen::Matrix3d Q){

    // x' = f(x, u)  — propagate state forward
    Eigen::Vector3d x_prime = motionModel(state, v, omega, dt);
    
    // F = Jacobian of motion model at current state
    Eigen::Matrix3d F       = computeF(state, v, dt);
    
    // P' = F·P·Fᵀ + Q  — propagate covariance forward
    Eigen::Matrix3d P_prime = computeP(F, P, Q);

    return PredictResult{x_prime, P_prime};
}


// ---------- Update Steps ----------------
double normalizeAngle(double a){
    // if a is greater than M_PI we subratict a full lap and vice versa 
    while (a > M_PI) a -= 2 * M_PI;
    while (a < -M_PI) a += 2 * M_PI;
    return a;
}

Eigen::Vector2d measurementModel(Eigen::Vector3d state, Eigen::Vector2d landmark){
    // land mark minus state as dx/dy should point from the robot to the landmark
    double dx = landmark[0] - state[0];
    double dy = landmark[1] - state[1];

    // now we get our range (straight line distance)
    double range = std::sqrt(dx*dx + dy*dy);

    //     landmark (lx, ly)
    //     *
    //     |  ↖ bearing (angle)
    //  dy |
    //     |
    //     +--------→  robot (x, y, θ)
    //          dx
    double bearing = normalizeAngle(std::atan2(dy, dx) - state[2]);

    // append the results and return
    Eigen::Vector2d z_hat;
    z_hat << range, bearing;
    return z_hat;
}

Eigen::Matrix<double, 2, 3> computeH(Eigen::Vector3d state, Eigen::Vector2d landmark) {
    // same dx, dy, and r as measurementModel
    double dx = landmark[0] - state[0];
    double dy = landmark[1] - state[1];
    double r  = std::sqrt(dx*dx + dy*dy);

    Eigen::Matrix<double, 2, 3> H;
    //          d/dx      d/dy     d/dθ
    // range  [ -dx/r    -dy/r      0  ]
    // bear   [  dy/r²  -dx/r²     -1  ]
    // note in cpp elvaluates from left to right so we need () to not cancel out
    H << -dx/r, -dy/r, 0,
         dy/(r*r), -dx/(r*r), -1;

    return H;
}

struct UpdateResult {
    Eigen::Vector3d state;
    Eigen::Matrix3d covariance;
};

UpdateResult update(Eigen::Vector3d state, Eigen::Matrix3d P,
    Eigen::Vector2d z, Eigen::Vector2d landmark,
    Eigen::Matrix2d R) {

    // h(x') — what the sensor should read given the predicted state
    Eigen::Vector2d z_hat = measurementModel(state, landmark);
    // H = ∂h/∂x — how sensitive each measurement is to small changes in state
    Eigen::Matrix<double, 2, 3> H = computeH(state, landmark);

    // y = z - h(x') — innovation: difference between what we saw and what we expected
    Eigen::Vector2d y = z - z_hat;
    y[1] = normalizeAngle(y[1]);    // bearing wraps around ±π

    // S = H·P·Hᵀ + R — innovation covariance: uncertainty in the innovation
    //     H·P·Hᵀ maps state uncertainty into measurement space
    //     R adds the sensor's own noise on top
    Eigen::Matrix2d S = H * P * H.transpose() + R;

    // K = P·Hᵀ·S⁻¹ — Kalman gain (3×2): how much to trust the sensor vs the prediction
    //     large K → trust sensor more, small K → trust prediction more
    Eigen::Matrix<double, 3, 2> K = P * H.transpose() * S.inverse();

    // x'' = x' + K·y — nudge the state toward what the sensor saw, scaled by K
    Eigen::Vector3d x_new = state + K * y;
    x_new[2] = normalizeAngle(x_new[2]);    // keep θ wrapped around ±π

    // P'' = (I - K·H)·P — covariance shrinks because the sensor gave us information
    Eigen::Matrix3d P_new = (Eigen::Matrix3d::Identity() - K * H) * P;

    return UpdateResult{x_new, P_new};
}

int main() {
    auto groundTruth  = loadGroundTruth("/Users/adrian/efk_robot_perception/data/ground_truth.csv");
    auto measurements = loadMeasurements("/Users/adrian/efk_robot_perception/data/measurements.csv");

    // known landmark positions (0-indexed)
    std::vector<Eigen::Vector2d> landmarks = {
        {1,1}, {2,4}, {-3,4}, {-1,-2}, {4,-4}
    };

    // initial state and covariance
    Eigen::Vector3d state;
    state << 0, 0, 20.0 * M_PI / 180.0;    // (0, 0, 20°) converted to radians
    Eigen::Matrix3d P = Eigen::Matrix3d::Identity();

    // process noise Q and measurement noise R
    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    Q(0,0) = 0.1*0.1;      // sigma_v²
    Q(1,1) = 0.05* 0.05;      // sigma_omega²

    Eigen::Matrix2d R;
    // R is a diagonal matrix of the two noise variances
    R << 0.04, 0,
         0, 0.01;

    const double dt = 0.1;

    for (const auto& row : groundTruth) {

        // --- predict ---
        auto pred = predict(state, P, row.v_meas,row.omega_meas, dt, Q);
        state = pred.state;
        P     = pred.covariance;

        // --- update: one u timestep ---
        for (const auto& meas : measurements) {
            if (meas.t != row.t) continue;

            // create our Z vector
            // Z is the actual sesonr reading for this measurement
            Eigen::Vector2d z;
            z << meas.range, meas.bearing;

            // get all the landmarks with our range
            Eigen::Vector2d lm = landmarks[meas.lm_id];

            auto upd = update(state, P, z, lm, R);
            state = upd.state;
            P     = upd.covariance;
        }
        // --- log ---
        std::cout << row.t    << ","
                  << state[0] << "," << state[1] << "," << state[2] << ","
                  << row.true_x << "," << row.true_y << "," << row.true_theta
                  << "\n";
    
    }

    return 0;
}