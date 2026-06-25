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



int main() {
    auto groundTruth = loadGroundTruth("/Users/adrian/efk_robot_perception/data/ground_truth.csv");
    auto measurements  = loadMeasurements("/Users/adrian/efk_robot_perception/data/measurements.csv");

    std::cout << "Loaded " << groundTruth.size()  << " ground truth rows" << std::endl;
    std::cout << "Loaded " << measurements.size() << " measurements"       << std::endl;

    return 0;

}