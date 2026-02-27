#include "infer/tensor.hpp"

namespace infer {

static size_t numel_from_shape(const std::vector<size_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>{});
}

Tensor::Tensor(std::vector<size_t> shape)
    : shape_(std::move(shape))
    , strides_(compute_strides(shape_))
    , data_(numel_from_shape(shape_), 0.0f)
{}

Tensor::Tensor(std::vector<size_t> shape, float fill)
    : shape_(std::move(shape))
    , strides_(compute_strides(shape_))
    , data_(numel_from_shape(shape_), fill)
{}

std::vector<size_t> Tensor::compute_strides(const std::vector<size_t>& shape) {
    std::vector<size_t> strides(shape.size());
    if (shape.empty()) return strides;
    strides.back() = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];
    return strides;
}

} // namespace infer