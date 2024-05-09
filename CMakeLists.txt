cmake_minimum_required(VERSION 3.20)
project(volaris LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)
find_package(HDF5 REQUIRED COMPONENTS C HL)

add_library(volaris INTERFACE)

target_include_directories(volaris INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<$<PLATFORM_ID:Darwin>:$<BUILD_INTERFACE:/opt/homebrew/opt/libomp/include>>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT APPLE)
    target_compile_options(volaris INTERFACE -stdlib=libc++)
    target_link_options(volaris INTERFACE -stdlib=libc++)
endif()

if(MSVC)
    target_compile_options(volaris INTERFACE
        $<$<CONFIG:Debug>:/W4 /utf-8>
        $<$<CONFIG:Release>:/O2 /arch:AVX2 /utf-8>
    )
else()
    target_compile_options(volaris INTERFACE
        $<$<CONFIG:Debug>:-g -Wall -Wextra -Wpedantic>
        $<$<CONFIG:Release>:-O3 -march=native>
    )
endif()

include(CheckIPOSupported)
check_ipo_supported(
    RESULT lto_supported
    OUTPUT lto_error
    LANGUAGES CXX
)
if(lto_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
else()
    message(WARNING "LTO not supported:\n${lto_error}")
endif()

target_link_libraries(volaris INTERFACE
    OpenMP::OpenMP_CXX
    hdf5::hdf5
    hdf5::hdf5_hl
)

if(UNIX AND NOT APPLE AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_link_libraries(volaris INTERFACE m)
endif()

file(GLOB SOURCES src/*.cpp)
foreach(SOURCE ${SOURCES})
    get_filename_component(NAME ${SOURCE} NAME_WE)
    add_executable(${NAME} ${SOURCE})
    target_link_libraries(${NAME} PRIVATE volaris)
endforeach()
