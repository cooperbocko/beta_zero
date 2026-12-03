cmake_minimum_required(VERSION 3.20)
project(c LANGUAGES CXX)

# 1. Enforce standard C++20 across macOS and Windows
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 2. Generate compile_commands.json for clangd in VS Code
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 3. Default to Release mode for fast MCTS simulations
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# 4. Build your game implementations as a reusable static library
add_library(games STATIC
    src/tictactoe.cpp
    src/connect4.cpp
)

# 5. Expose the include/ directory to 'games' and anything that links to it
target_include_directories(games PUBLIC include)

# 6. Enable strict warnings and aggressive CPU optimizations
if(MSVC)
    target_compile_options(games PRIVATE /W4 /O2)
else()
    target_compile_options(games PRIVATE -Wall -Wextra -O3 -march=native)
endif()

# 7. Build a standalone executable to test games and benchmark MCTS
add_executable(run_bench
    src/main.cpp
    include/mcts.hpp
    include/tictactoe.hpp
    include/connect4.hpp
)

# 8. Link the executable against your 'games' library
target_link_libraries(run_bench PRIVATE games)