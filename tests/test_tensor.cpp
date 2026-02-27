#include <doctest/doctest.h>
#include "infer/tensor.hpp"

using infer::Tensor;

TEST_CASE("Tensor: numel and ndim") {
    Tensor t({2, 3, 4});
    CHECK(t.numel() == 24);
    CHECK(t.ndim() == 3);
}

TEST_CASE("Tensor: shape") {
    Tensor t({2, 3});
    CHECK(t.shape()[0] == 2);
    CHECK(t.shape()[1] == 3);
}

TEST_CASE("Tensor: row-major strides") {
    Tensor t({2, 3, 4});
    // stride[0] = 3*4=12, stride[1] = 4, stride[2] = 1
    CHECK(t.strides()[0] == 12);
    CHECK(t.strides()[1] == 4);
    CHECK(t.strides()[2] == 1);
}

TEST_CASE("Tensor: 1D strides") {
    Tensor t({5});
    CHECK(t.strides()[0] == 1);
}

TEST_CASE("Tensor: zero-initialized by default") {
    Tensor t({3, 3});
    for (size_t i = 0; i < t.numel(); ++i)
        CHECK(t.data()[i] == 0.0f);
}

TEST_CASE("Tensor: fill constructor") {
    Tensor t({2, 2}, 3.14f);
    for (size_t i = 0; i < t.numel(); ++i)
        CHECK(t.data()[i] == doctest::Approx(3.14f));
}

TEST_CASE("Tensor: element read/write via at()") {
    Tensor t({3, 4});
    t.at(1, 2) = 7.0f;
    CHECK(t.at(1, 2) == 7.0f);
    // flat offset must be 1*4 + 2*1 = 6
    CHECK(t.data()[6] == 7.0f);
}
