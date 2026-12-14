#include <torch/extension.h>

namespace fused {
std::vector<at::Tensor> residual_ln_fwd(const at::Tensor& x, const at::Tensor& h, const at::Tensor& w,
                                        const c10::optional<at::Tensor>& b, double eps, at::ScalarType y_dtype,
                                        int64_t impl);
std::vector<at::Tensor> residual_ln_bwd(const at::Tensor& dy, const c10::optional<at::Tensor>& gx,
                                        const at::Tensor& xo, const at::Tensor& mean, const at::Tensor& rstd,
                                        const at::Tensor& w, bool has_bias, at::ScalarType h_dtype, int64_t impl);
at::Tensor bias_gelu_fwd_op(const at::Tensor& h, const at::Tensor& b, int64_t impl);
std::vector<at::Tensor> bias_gelu_bwd_op(const at::Tensor& dy, const at::Tensor& h, const at::Tensor& b, int64_t impl);
}  // namespace fused

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("residual_ln_fwd", &fused::residual_ln_fwd, "fused residual add + LayerNorm forward",
          py::arg("x"), py::arg("h"), py::arg("weight"), py::arg("bias"), py::arg("eps"), py::arg("y_dtype"),
          py::arg("impl") = 0);
    m.def("residual_ln_bwd", &fused::residual_ln_bwd, "fused residual add + LayerNorm backward",
          py::arg("dy"), py::arg("grad_x_out"), py::arg("x_out"), py::arg("mean"), py::arg("rstd"),
          py::arg("weight"), py::arg("has_bias"), py::arg("h_dtype"), py::arg("impl") = 0);
    m.def("bias_gelu_fwd", &fused::bias_gelu_fwd_op, "fused bias + exact GELU forward",
          py::arg("h"), py::arg("bias"), py::arg("impl") = 0);
    m.def("bias_gelu_bwd", &fused::bias_gelu_bwd_op, "fused GELU backward + bias grad",
          py::arg("dy"), py::arg("h"), py::arg("bias"), py::arg("impl") = 0);
}
