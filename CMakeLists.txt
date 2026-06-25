cmake_minimum_required(VERSION 3.16)
project(ekf_localization)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen
find_package(Eigen3 REQUIRED)

# Main executable
add_executable(ekf_localization
    src/main.cpp
)

target_link_libraries(ekf_localization
    Eigen3::Eigen
)
