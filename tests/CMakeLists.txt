add_executable(tests
    test_main.cpp
    test_tensor.cpp
)

target_link_libraries(tests PRIVATE
    infer_core
    doctest::doctest
)