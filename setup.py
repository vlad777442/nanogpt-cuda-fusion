import os

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

setup(
    name="fused_ops",
    version="0.1.0",
    packages=find_packages(include=["fused_ops"]),
    ext_modules=[
        CUDAExtension(
            name="fused_ops._C",
            sources=["csrc/bindings.cpp", "csrc/residual_layernorm.cu", "csrc/bias_gelu.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": ["-O3", "-std=c++20", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
