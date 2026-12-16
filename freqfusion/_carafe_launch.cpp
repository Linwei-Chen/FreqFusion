// 在当前 PyTorch 流上启动已编译的 Triton 内核，省去逐次分派和反向的 Python 回调。
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/utils/pybind.h>

namespace {

using at::Tensor;
using torch::autograd::AutogradContext;
using Variables = torch::autograd::variable_list;
using Plan = std::vector<int64_t>;

// 每个内核的配置依次是函数句柄、块数、每块线程数、动态共享内存字节数。
constexpr size_t kFields = 4;

void launch(const int64_t* config, const Tensor& a, const Tensor& b, const Tensor& out) {
    // 自动求导可能在新线程中第一次调用驱动，先确保当前设备的上下文已激活。
    CUcontext context;
    TORCH_CHECK(cuCtxGetCurrent(&context) == CUDA_SUCCESS, "Cannot query CUDA context");
    if (!context) {
        C10_CUDA_CHECK(cudaFree(nullptr));
    }
    auto stream = c10::cuda::getCurrentCUDAStream(a.get_device()).stream();
    auto fn = reinterpret_cast<CUfunction>(config[0]);
    void *left = a.data_ptr(), *right = b.data_ptr(), *result = out.data_ptr();
    // 固定三个张量参数。部分 Triton 版本还会为临时存储保留指针。
    void* scratch = nullptr;
    void* args[] = {&left, &right, &result, &scratch, &scratch};
    auto status = cuLaunchKernel(fn, config[1], 1, 1, config[2], 1, 1, config[3],
                                 stream, args, nullptr);
    TORCH_CHECK(status == CUDA_SUCCESS, "CARAFE CUDA launch failed (", int(status), ")");
}

Tensor forward_kernel(const Tensor& x, const Tensor& masks, const Plan& plan) {
    c10::cuda::CUDAGuard guard(x.device());
    auto y = x.new_empty({x.size(0), x.size(1), masks.size(2), masks.size(3)});
    launch(plan.data(), x, masks, y);
    return y;
}

class Carafe : public torch::autograd::Function<Carafe> {
public:
    static Tensor forward(AutogradContext* ctx, Tensor x, Tensor masks, const Plan& plan) {
        ctx->save_for_backward({x, masks});
        ctx->saved_data["plan"] = plan;
        return forward_kernel(x, masks, plan);
    }

    static Variables backward(AutogradContext* ctx, Variables grads) {
        auto saved = ctx->get_saved_variables();
        const auto& x = saved[0];
        const auto& masks = saved[1];
        auto plan = ctx->saved_data.at("plan").toIntVector();
        c10::cuda::CUDAGuard guard(x.device());
        auto dy = grads[0].contiguous();
        // 带偏移的切片可能连续但地址没有对齐，预编译的内核按 16 字节对齐读取。
        if (reinterpret_cast<uintptr_t>(dy.data_ptr()) % 16 != 0) {
            dy = dy.clone();
        }
        Tensor dx, dm;
        // PyTorch 1.11 的 C++ AutogradContext 还没有 needs_input_grad。
        if (x.requires_grad()) {
            dx = x.new_empty(x.sizes());
            launch(plan.data() + kFields, dy, masks, dx);
        }
        if (masks.requires_grad()) {
            dm = masks.new_empty(masks.sizes());
            launch(plan.data() + 2 * kFields, dy, x, dm);
        }
        return {dx, dm, Tensor()};
    }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("make", [](const Plan& plan) {
        TORCH_CHECK(plan.size() == kFields || plan.size() == 3 * kFields);
        return pybind11::cpp_function([plan](Tensor x, Tensor masks) {
            if (at::GradMode::is_enabled() && (x.requires_grad() || masks.requires_grad())) {
                TORCH_CHECK(plan.size() == 3 * kFields, "CARAFE backward was not compiled");
                return Carafe::apply(x, masks, plan);
            }
            return forward_kernel(x, masks, plan);
        });
    });
}
