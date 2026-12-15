cmake_minimum_required(VERSION 3.20)
project(volaris LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CheckCXXCompilerFlag)
include(CheckIPOSupported)

if(APPLE)
    list(PREPEND CMAKE_PREFIX_PATH "/opt/homebrew/opt/libomp")
endif()

find_package(OpenMP)
find_package(HDF5 COMPONENTS C HL)

add_library(volaris INTERFACE)
target_compile_features(volaris INTERFACE cxx_std_23)

target_include_directories(volaris INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT APPLE AND NOT WIN32)
    target_compile_options(volaris INTERFACE -stdlib=libc++)
    target_link_options(volaris INTERFACE -stdlib=libc++)
endif()

if(MSVC)
    target_compile_options(volaris INTERFACE
        /utf-8
        "$<$<CONFIG:Debug>:/W4>"
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|i[3-6]86")
        target_compile_options(volaris INTERFACE
            "$<$<CONFIG:Release>:/arch:AVX2>"
        )
    endif()
else()
    target_compile_options(volaris INTERFACE
        "$<$<CONFIG:Debug>:-Wall;-Wextra;-Wpedantic>"
    )
    check_cxx_compiler_flag("-march=native" COMPILER_SUPPORTS_MARCH_NATIVE)
    if(COMPILER_SUPPORTS_MARCH_NATIVE)
        target_compile_options(volaris INTERFACE
            "$<$<CONFIG:Release>:-march=native>"
        )
    endif()
endif()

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

if(OpenMP_CXX_FOUND)
    target_link_libraries(volaris INTERFACE OpenMP::OpenMP_CXX)
    target_include_directories(volaris INTERFACE
        $<$<PLATFORM_ID:Darwin>:$<BUILD_INTERFACE:/opt/homebrew/opt/libomp/include>>
    )
endif()

if(HDF5_FOUND)
    target_link_libraries(volaris INTERFACE hdf5::hdf5 hdf5::hdf5_hl)
endif()

file(GLOB SOURCES CONFIGURE_DEPENDS src/*.cpp)
foreach(SOURCE ${SOURCES})
    get_filename_component(NAME ${SOURCE} NAME_WE)
    add_executable(${NAME} ${SOURCE})
    target_link_libraries(${NAME} PRIVATE volaris)
endforeach()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
