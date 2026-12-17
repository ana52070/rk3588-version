cmake_minimum_required(VERSION 3.16)

project(rk3588_vision
    VERSION 0.1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


# ============================================================
# FFmpeg / RGA
# ============================================================

find_package(PkgConfig REQUIRED)

pkg_check_modules(
    FFMPEG
    REQUIRED
    IMPORTED_TARGET
    libavformat
    libavcodec
    libavutil
)

pkg_check_modules(
    RGA
    REQUIRED
    IMPORTED_TARGET
    librga
)


# ============================================================
# Rockchip MPP
# ============================================================

find_path(
    MPP_INCLUDE_DIR
    NAMES rk_mpi.h
    PATHS
        /usr/include/rockchip
)

find_library(
    MPP_LIBRARY
    NAMES rockchip_mpp
    PATHS
        /usr/lib/aarch64-linux-gnu
)

if(NOT MPP_INCLUDE_DIR)
    message(FATAL_ERROR "Rockchip MPP header rk_mpi.h not found")
endif()

if(NOT MPP_LIBRARY)
    message(FATAL_ERROR "Rockchip MPP library not found")
endif()


# ============================================================
# RKNN Runtime
# ============================================================

set(
    RKNN_ROOT
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rknpu2
)

set(
    RKNN_INCLUDE_DIR
    ${RKNN_ROOT}/include
)

set(
    RKNN_LIBRARY
    ${RKNN_ROOT}/Linux/aarch64/librknnrt.so
)

if(NOT EXISTS "${RKNN_INCLUDE_DIR}/rknn_api.h")
    message(FATAL_ERROR
        "RKNN header not found: ${RKNN_INCLUDE_DIR}/rknn_api.h"
    )
endif()

if(NOT EXISTS "${RKNN_LIBRARY}")
    message(FATAL_ERROR
        "RKNN runtime library not found: ${RKNN_LIBRARY}"
    )
endif()

# 让 build 目录下的程序运行时能找到 librknnrt.so。
set(
    CMAKE_BUILD_RPATH
    ${RKNN_ROOT}/Linux/aarch64
)


# ============================================================
# Opencv
# ============================================================
find_path(OPENCV_INCLUDE_DIR
    opencv2/core.hpp
    PATH_SUFFIXES opencv4
    REQUIRED
)

find_library(OPENCV_CORE_LIB opencv_core REQUIRED)
find_library(OPENCV_IMGPROC_LIB opencv_imgproc REQUIRED)
find_library(OPENCV_IMGCODECS_LIB opencv_imgcodecs REQUIRED)

add_library(rkvision_visualization STATIC
    src/visualization/detection_visualizer.cpp
)

target_include_directories(rkvision_visualization
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OPENCV_INCLUDE_DIR}
)

target_link_libraries(rkvision_visualization
    PUBLIC
        rkvision
    PRIVATE
        ${OPENCV_CORE_LIB}
        ${OPENCV_IMGPROC_LIB}
        ${OPENCV_IMGCODECS_LIB}
)



# ============================================================
# Dependency information
# ============================================================

message(STATUS "MPP include:  ${MPP_INCLUDE_DIR}")
message(STATUS "MPP library:  ${MPP_LIBRARY}")
message(STATUS "RKNN include: ${RKNN_INCLUDE_DIR}")
message(STATUS "RKNN library: ${RKNN_LIBRARY}")


# ============================================================
# rkvision library
# ============================================================

add_library(rkvision
    src/media/ffmpeg_rtsp_source.cpp
    src/decoder/mpp_decoder.cpp
    src/image/rga_preprocessor.cpp
    src/inference/rknn_runtime.cpp
    src/inference/yolo/yolo_model_inspector.cpp
    src/inference/yolo/yolov11_adapter.cpp
    src/inference/yolo/yolov26_adapter.cpp
    src/media/ffmpeg_file_source.cpp
    src/inference/yolo/yolo_postprocessor.cpp
    src/inference/yolo/yolo_detector.cpp
    src/pipeline/realtime_vision_pipeline.cpp
)

target_include_directories(rkvision
    PUBLIC
        # 对应 #include "rkvision/xxx.h"
        ${CMAKE_CURRENT_SOURCE_DIR}/include

    PRIVATE
        # 对应 #include <rk_mpi.h>
        ${MPP_INCLUDE_DIR}

        # 对应 #include <rknn_api.h>
        ${RKNN_INCLUDE_DIR}
)

target_link_libraries(rkvision
    PUBLIC
        PkgConfig::FFMPEG
        PkgConfig::RGA
        ${MPP_LIBRARY}
        ${RKNN_LIBRARY}
)


# ============================================================
# Main application
# ============================================================

add_executable(rk3588_vision
    src/main.cpp
)

target_link_libraries(rk3588_vision
    PRIVATE
        rkvision
)


# ============================================================
# Tests
# ============================================================

add_executable(test_rtsp
    tests/test_rtsp.cpp
)

target_link_libraries(test_rtsp
    PRIVATE
        rkvision
)


add_executable(test_dump_h264
    tests/test_dump_h264.cpp
)

target_link_libraries(test_dump_h264
    PRIVATE
        rkvision
)


add_executable(test_mpp
    tests/test_mpp.cpp
)

target_link_libraries(test_mpp
    PRIVATE
        rkvision
)


add_executable(test_rga
    tests/test_rga.cpp
)

target_link_libraries(test_rga
    PRIVATE
        rkvision
)


add_executable(test_letterbox
    tests/test_letterbox.cpp
)

target_link_libraries(test_letterbox
    PRIVATE
        rkvision
)


add_executable(test_rknn_info
    tests/test_rknn_info.cpp
)

target_link_libraries(test_rknn_info
    PRIVATE
        rkvision
)


add_executable(test_yolo_profile
    tests/test_yolo_profile.cpp
)

target_link_libraries(test_yolo_profile
    PRIVATE
        rkvision
)


add_executable(test_rknn_run
    tests/test_rknn_run.cpp
)

target_link_libraries(test_rknn_run
    PRIVATE
        rkvision
)


add_executable(test_yolov11_decode
    tests/test_yolov11_decode.cpp
)

target_link_libraries(test_yolov11_decode
    PRIVATE
        rkvision
)


add_executable(test_file_mpp
    tests/test_file_mpp.cpp
)

target_link_libraries(test_file_mpp
    PRIVATE
        rkvision
)


add_executable(test_yolo_detector
    tests/test_yolo_detector.cpp
)

target_link_libraries(test_yolo_detector
    PRIVATE
    rkvision
    rkvision_visualization
)



add_executable(test_rtsp_yolo_detector
    tests/test_rtsp_yolo_detector.cpp
)

target_link_libraries(test_rtsp_yolo_detector
    PRIVATE
        rkvision
)


add_executable(test_rknn_zero_copy_input
    tests/test_rknn_zero_copy_input.cpp
)

target_link_libraries(test_rknn_zero_copy_input
    PRIVATE
        rkvision
)


add_executable(test_rknn_rga_zero_copy
    tests/test_rknn_rga_zero_copy.cpp
)

target_link_libraries(test_rknn_rga_zero_copy
    PRIVATE
        rkvision
)


add_executable(test_yolo_zero_copy_detector
    tests/test_yolo_zero_copy_detector.cpp
)

target_link_libraries(test_yolo_zero_copy_detector
    PRIVATE
        rkvision
)


add_executable(test_rknn_zero_copy_io_bind
    tests/test_rknn_zero_copy_io_bind.cpp
)

target_link_libraries(test_rknn_zero_copy_io_bind
    PRIVATE
        rkvision
)


add_executable(test_rknn_full_zero_copy_ab
    tests/test_rknn_full_zero_copy_ab.cpp
)

target_link_libraries(test_rknn_full_zero_copy_ab
    PRIVATE
        rkvision
)


add_executable(test_rtsp_latest_frame_detector
    tests/test_rtsp_latest_frame_detector.cpp
)

target_link_libraries(test_rtsp_latest_frame_detector
    PRIVATE
        rkvision
)


add_executable(test_realtime_pipeline
    tests/test_realtime_pipeline.cpp
)

target_link_libraries(test_realtime_pipeline
    PRIVATE
        rkvision
)


add_executable(test_multi_realtime_pipeline
    tests/test_multi_realtime_pipeline.cpp
)

target_link_libraries(test_multi_realtime_pipeline
    PRIVATE
        rkvision
)


add_executable(test_multi_realtime_window
    tests/test_multi_realtime_window.cpp
)

target_link_libraries(test_multi_realtime_window
    PRIVATE
        rkvision
)


add_executable(test_multi_rtsp_mpp
    tests/test_multi_rtsp_mpp.cpp
)

target_link_libraries(test_multi_rtsp_mpp
    PRIVATE
        rkvision
)


add_executable(test_system_capacity
    tests/test_system_capacity.cpp
)

target_link_libraries(test_system_capacity
    PRIVATE
        rkvision
)


# ============================================================
# YOLO26 单图验证（板端）
# ============================================================

add_executable(test_yolo26_image
    tests/test_yolo26_image.cpp
)

target_link_libraries(test_yolo26_image
    PRIVATE
        rkvision
        rkvision_visualization
)
