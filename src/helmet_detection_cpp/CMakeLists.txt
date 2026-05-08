cmake_minimum_required(VERSION 3.8)
project(helmet_detection_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(OpenCV REQUIRED)

# Find SQLite3
find_package(PkgConfig REQUIRED)
pkg_check_modules(SQLITE3 REQUIRED sqlite3)

# TensorRT paths - adjust these based on your installation
set(TENSORRT_ROOT /usr/src/tensorrt)
set(TENSORRT_INCLUDE_DIRS ${TENSORRT_ROOT}/include)
set(TENSORRT_LIBRARY_DIRS ${TENSORRT_ROOT}/lib)

# Find TensorRT libraries
find_library(NVINFER_LIB nvinfer HINTS ${TENSORRT_LIBRARY_DIRS})
find_library(NVONNXPARSER_LIB nvonnxparser HINTS ${TENSORRT_LIBRARY_DIRS})
find_library(NVPARSERS_LIB nvparsers HINTS ${TENSORRT_LIBRARY_DIRS})

# CUDA
find_package(CUDA REQUIRED)

# 启用CUDA的独立编译
set(CUDA_SEPARABLE_COMPILATION ON)
set(CUDA_ARCHITECTURES 75)  # 根据你的GPU架构调整（75 for Turing, 80 for Ampere）

# 设置CUDA编译标准
set(CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_75,code=sm_75")

# Include directories
include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${TENSORRT_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${CUDA_INCLUDE_DIRS}
)

# Source files
set(SOURCE_FILES
  src/iou_utils.cpp
  src/tracker.cpp
  src/trt_infer.cpp
  src/face_infer.cpp
  src/helmet_detection_node.cpp
  src/main.cpp
)

# CUDA source files
set(CUDA_SOURCE_FILES
  src/keep_ratio_resize.cu
)

# 设置CUDA编译选项
set(CUDA_SEPARABLE_COMPILATION ON)
set(CUDA_ARCHITECTURES 75)  # 根据你的GPU架构调整（75 for Turing, 80 for Ampere）

# 编译CUDA文件
cuda_add_library(keep_ratio_resize_lib
  ${CUDA_SOURCE_FILES}
)

# Create executable
add_executable(helmet_detection_node ${SOURCE_FILES})

# Link libraries
target_link_libraries(helmet_detection_node
  keep_ratio_resize_lib
  ${OpenCV_LIBS}
  ${CUDA_LIBRARIES}
  ${NVINFER_LIB}
  ${NVONNXPARSER_LIB}
  ${NVPARSERS_LIB}
  ${SQLITE3_LIBRARIES}
  rclcpp::rclcpp
  sensor_msgs::sensor_msgs__rosidl_typesupport_cpp
  std_msgs::std_msgs__rosidl_typesupport_cpp
  cv_bridge::cv_bridge
)

# Ament dependencies
ament_target_dependencies(helmet_detection_node
  rclcpp
  sensor_msgs
  std_msgs
  cv_bridge
  OpenCV
)

# Install targets
install(TARGETS
  helmet_detection_node
  DESTINATION lib/${PROJECT_NAME}
)

# Install launch files
install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

# Install Python scripts
# 不再直接安装Python脚本，而是创建一个shell包装器

# 创建一个包装器脚本来运行Python节点
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/violation_alert_node_wrapper.sh
  ${CMAKE_CURRENT_BINARY_DIR}/violation_alert_node
  @ONLY
)

install(PROGRAMS
  ${CMAKE_CURRENT_BINARY_DIR}/violation_alert_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()