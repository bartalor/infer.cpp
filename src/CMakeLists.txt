add_library(infer_core STATIC tensor.cpp)

target_include_directories(infer_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_compile_options(infer_core PRIVATE -Wall -Wextra -Wpedantic)