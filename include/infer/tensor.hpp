#pragma once

#include <cassert>
#include <numeric>
#include <vector>

namespace infer {

class Tensor {
public:
    // Zero-initialized tensor with the given shape.
    explicit Tensor(std::vector<size_t> shape);

    // Tensor filled with a constant value.
    Tensor(std::vector<size_t> shape, float fill);

    // Multi-index element access. Usage: t.at(i, j, k)
    template <typename... Idx>
    float& at(Idx... indices) {
        assert(sizeof...(indices) == ndim());
        return data_[offset_of(indices...)];
    }

    template <typename... Idx>
    float at(Idx... indices) const {
        assert(sizeof...(indices) == ndim());
        return data_[offset_of(indices...)];
    }

    float*       data()       { return data_.data(); }
    const float* data() const { return data_.data(); }

    size_t numel() const { return data_.size(); }
    size_t ndim()  const { return shape_.size(); }

    const std::vector<size_t>& shape()   const { return shape_; }
    const std::vector<size_t>& strides() const { return strides_; }

private:
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
    std::vector<float>  data_;

    // Converts a variadic multi-index to a flat buffer offset.
    template <typename... Idx>
    size_t offset_of(Idx... indices) const {
        size_t idx_arr[] = {static_cast<size_t>(indices)...};
        size_t offset = 0;
        for (size_t i = 0; i < ndim(); ++i)
            offset += idx_arr[i] * strides_[i];
        return offset;
    }

    static std::vector<size_t> compute_strides(const std::vector<size_t>& shape);
};

} // namespace infer