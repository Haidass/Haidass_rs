// Resident BF16 linear weights. No Python runtime or external metallib.
#include <mlx/mlx.h>
#include <mutex>
#include <cstring>
#include <cstdio>

namespace mx = mlx::core;
namespace {
std::mutex lock;
template <typename Fn> bool checked(Fn fn) noexcept {
    try {
        std::lock_guard<std::mutex> guard(lock);
        fn();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "MLX: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "MLX: unknown exception\n");
    }
    return false;
}
}

extern "C" void* iro_weight(const uint16_t* data, int n, int k) noexcept {
    mx::array* value = nullptr;
    checked([&] {
        mx::set_default_device(mx::Device::gpu);
        // Construct a copy. Reinterpret raw BF16 bits without numeric conversion.
        auto w = mx::view(mx::array(data, {n, k}, mx::uint16), mx::bfloat16);
        mx::eval(w);
        value = new mx::array(std::move(w));
    });
    return value;
}

extern "C" void iro_free(mx::array* w) noexcept {
    checked([&] { delete w; });
}

extern "C" bool iro_linear(const mx::array* w, const float* x, float* y, int m) noexcept {
    return checked([&] {
        auto a = mx::astype(mx::array(x, {m, w->shape(1)}, mx::float32), mx::bfloat16);
        auto result = mx::astype(mx::matmul(a, mx::transpose(*w)), mx::float32);
        mx::eval(result);
        if (!result.flags().row_contiguous || result.size() != size_t(m) * w->shape(0))
            throw std::runtime_error("unexpected linear output layout");
        std::memcpy(y, result.data<float>(), result.size() * sizeof(float));
    });
}
