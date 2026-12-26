# Copyright (c) 2026 whosails
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

cmake_minimum_required(VERSION 3.20)
project(ScanICPCore VERSION 1.0.0 LANGUAGES CXX)

# Only the C++17 standard library is used; there is no third-party code.
option(SCANICP_BUILD_TESTS "Build the tests and the command-line test tools" ON)
option(SCANICP_BUILD_EXAMPLES "Build the scanicp_align example" ON)

add_library(scanicp_core STATIC src/scanalign.cpp src/coarse.cpp src/global.cpp)
add_library(ScanICP::core ALIAS scanicp_core)
target_include_directories(scanicp_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(scanicp_core PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(scanicp_core PRIVATE Threads::Threads)

if(SCANICP_BUILD_TESTS)
    # Generated shapes only, no files needed: ctest --test-dir build -C Release
    enable_testing()
    add_executable(scanicp_self_test test/self_test.cpp)
    target_link_libraries(scanicp_self_test PRIVATE scanicp_core)
    target_compile_features(scanicp_self_test PRIVATE cxx_std_17)
    foreach(group pairs clouds coarse global invalid measurements)
        add_test(NAME ${group} COMMAND scanicp_self_test ${group})
    endforeach()
    # Tools that work on your own files.
    add_executable(scanicp_test test/scanalign_test.cpp)
    target_link_libraries(scanicp_test PRIVATE scanicp_core)
    target_compile_features(scanicp_test PRIVATE cxx_std_17)
    add_executable(scanicp_global_check test/global_check.cpp)
    target_link_libraries(scanicp_global_check PRIVATE scanicp_core)
    target_compile_features(scanicp_global_check PRIVATE cxx_std_17)
endif()

if(SCANICP_BUILD_EXAMPLES)
    add_executable(scanicp_align examples/align.cpp)
    target_link_libraries(scanicp_align PRIVATE scanicp_core)
    target_compile_features(scanicp_align PRIVATE cxx_std_17)
endif()
