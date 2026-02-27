add_executable(tests test_main.cpp)

target_include_directories(tests PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(tests PRIVATE doctest::doctest)
