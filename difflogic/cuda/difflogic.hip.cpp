#include <pybind11/numpy.h>
#include <torch/extension.h>
#include <vector>


namespace py = pybind11;

torch::Tensor logic_layer_hip_forward(
    torch::Tensor x,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor w
);
torch::Tensor logic_layer_hip_backward_w(
    torch::Tensor x,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor grad_y
);
torch::Tensor logic_layer_hip_backward_x(
    torch::Tensor x,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor w,
    torch::Tensor grad_y,
    torch::Tensor given_x_indices_of_y_start,
    torch::Tensor given_x_indices_of_y
);
torch::Tensor logic_layer_hip_eval(
    torch::Tensor x,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor w
);
std::tuple<torch::Tensor, int> tensor_packbits_hip(
    torch::Tensor t,
    const int bit_count
);
torch::Tensor groupbitsum(
    torch::Tensor b,
    const int pad_len,
    const int k
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "forward",
        [](torch::Tensor x, torch::Tensor a, torch::Tensor b, torch::Tensor w) {
            return logic_layer_hip_forward(x, a, b, w);
        },
        "logic layer forward (HIP)");
    m.def(
        "backward_w", [](torch::Tensor x, torch::Tensor a, torch::Tensor b, torch::Tensor grad_y) {
            return logic_layer_hip_backward_w(x, a, b, grad_y);
        },
        "logic layer backward w (HIP)");
    m.def(
        "backward_x",
        [](torch::Tensor x, torch::Tensor a, torch::Tensor b, torch::Tensor w, torch::Tensor grad_y, torch::Tensor given_x_indices_of_y_start, torch::Tensor given_x_indices_of_y) {
            return logic_layer_hip_backward_x(x, a, b, w, grad_y, given_x_indices_of_y_start, given_x_indices_of_y);
        },
        "logic layer backward x (HIP)");
    m.def(
        "eval",
        [](torch::Tensor x, torch::Tensor a, torch::Tensor b, torch::Tensor w) {
            return logic_layer_hip_eval(x, a, b, w);
        },
        "logic layer eval (HIP)");
    m.def(
        "tensor_packbits_hip",
        [](torch::Tensor t, const int bit_count) {
            return tensor_packbits_hip(t, bit_count);
        },
        "ltensor_packbits_hip (HIP)");
    m.def(
        "groupbitsum",
        [](torch::Tensor b, const int pad_len, const unsigned int k) {
            if (b.size(0) % k != 0) {
                throw py::value_error("in_dim (" + std::to_string(b.size(0)) + ") has to be divisible by k (" + std::to_string(k) + ") but it is not");
            }
            return groupbitsum(b, pad_len, k);
        },
        "groupbitsum (HIP)");
}
