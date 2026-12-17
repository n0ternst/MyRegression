cmake_minimum_required(VERSION 3.16)
project(RegressionLib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(regression_lib STATIC
    src/Optimizer.cpp
    src/Regularizer.cpp
    src/Models.cpp
    src/Metrics.cpp
    src/DataUtils.cpp
)

target_include_directories(regression_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(app src/main.cpp)
target_link_libraries(app PRIVATE regression_lib)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(unit_tests tests/tests.cpp)
target_link_libraries(unit_tests PRIVATE regression_lib GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(unit_tests)