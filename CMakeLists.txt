cmake_minimum_required(VERSION 3.16)
project(xgboost_enhanced CXX)

# ── Standard ─────────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ── Compiler flags ─────────────────────────────────────────────────────────
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(
    -Wall -Wextra -Wpedantic
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Release>:-ffast-math>
    $<$<CONFIG:Debug>:-g>
    $<$<CONFIG:Debug>:-O0>)
elseif(MSVC)
  add_compile_options(/W4 /WX /permissive-)
  add_compile_definitions(NOMINMAX)
endif()

# ── OpenMP ────────────────────────────────────────────────────────────────────
option(USE_OPENMP "Enable OpenMP multi-threading" ON)
if(USE_OPENMP)
  find_package(OpenMP QUIET)
endif()

# ── CUDA (optional, P4-5) ─────────────────────────────────────────────────────
option(USE_CUDA "Enable CUDA GPU histogram" OFF)
if(USE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(CMAKE_CUDA_STANDARD 14)
    add_compile_definitions(XGB_USE_CUDA)
    message(STATUS "CUDA toolkit found — GPU histogram enabled")
  else()
    set(USE_CUDA OFF)
    message(STATUS "CUDA not found — falling back to CPU")
  endif()
endif()

include_directories(${CMAKE_SOURCE_DIR}/include)

# ═══════════════════════════════════════════════════════════════════════════════
#  Core library sources
# ═══════════════════════════════════════════════════════════════════════════════
set(LIB_SOURCES
    # High-level facade (single-import API)
    src/xgboost_enhanced.cpp
    # Core
    src/core/config.cpp
    src/core/types.cpp
    # Data
    src/data/dmatrix.cpp
    src/data/data_loader.cpp
    src/data/csc_matrix.cpp
    src/data/column_block.cpp
    src/data/external_memory_dmatrix.cpp
    # Objectives
    src/objective/loss_function.cpp
    src/objective/squared_error.cpp
    src/objective/logistic_loss.cpp
    src/objective/multi_softmax.cpp
    src/objective/tweedie_regression.cpp
    src/objective/lambda_mart.cpp
    # Metrics
    src/metric/metric.cpp
    src/metric/auc.cpp
    # Tree
    src/tree/tree_node.cpp
    src/tree/histogram_builder.cpp
    src/tree/split_evaluator.cpp
    src/tree/decision_tree.cpp
    src/tree/leaf_wise_builder.cpp
    # Booster
    src/booster/gradient_booster.cpp
    src/booster/trainer.cpp
    src/booster/trainer_v2.cpp
    src/booster/feature_importance.cpp
    # Callbacks
    src/callback/callback.cpp
    # Explainability
    src/explain/tree_shap.cpp
    # Predictor / Utils
    src/predictor/predictor.cpp
    src/utils/csv_reader.cpp
    src/utils/logger.cpp
    src/utils/binary_serializer.cpp   # P4-7
    # GPU histogram (CPU fallback always compiled)
    src/cuda/gpu_hist_builder.cpp     # P4-5
)

# CUDA kernel (only when CUDA available)
if(USE_CUDA AND CUDAToolkit_FOUND)
  list(APPEND LIB_SOURCES src/cuda/gpu_hist_kernel.cu)
endif()

add_library(xgb_core STATIC ${LIB_SOURCES})
target_include_directories(xgb_core PUBLIC ${CMAKE_SOURCE_DIR}/include)

if(OpenMP_CXX_FOUND AND USE_OPENMP)
  target_link_libraries(xgb_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(xgb_core PUBLIC XGB_USE_OPENMP)
endif()

# ── Executables ───────────────────────────────────────────────────────────────
add_executable(xgb_simple main_simple.cpp)
target_link_libraries(xgb_simple PRIVATE xgb_core)

# ── Install ───────────────────────────────────────────────────────────────────
install(TARGETS xgb_core ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include/xgboost_enhanced)

# ── Summary ───────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "xgboost_enhanced configuration:")
message(STATUS "  Build type  : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ std     : ${CMAKE_CXX_STANDARD}")
message(STATUS "  OpenMP      : ${OpenMP_CXX_FOUND}")
message(STATUS "  CUDA        : ${USE_CUDA}")
message(STATUS "")