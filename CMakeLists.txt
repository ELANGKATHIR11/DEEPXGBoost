cmake_minimum_required(VERSION 3.16)
project(deepxgboost_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

add_library(_core SHARED src/deepxgboost/_core.cpp)
target_link_libraries(_core PRIVATE Threads::Threads)

set_target_properties(_core PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/deepxgboost"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/src/deepxgboost"
)

if(MSVC)
    target_compile_options(_core PRIVATE /O2 /W3)
else()
    target_compile_options(_core PRIVATE -O3 -Wall -Wextra)
endif()
