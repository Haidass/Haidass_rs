// Apple Silicon backend. MLX owns all tensors and KV state. Sampling and GGUF
// decoding stay in Rust, so both backends use exactly the same voice format.
#include <mlx/mlx.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>

namespace mx = mlx::core;
using mx::array;
using std::string;

namespace {
template <typename F>
const char* checked(F fn) noexcept {
    static thread_local char message[2048];
    try {
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(message, sizeof(message), "%s", e.what());
        return message;
    } catch (...) {
        return "Unknown MLX exception";
    }
}

void copy_result(const array& a, float* dst, size_t len) {
    if (a.size() != len || a.dtype() != mx::float32 || !a.flags().row_contiguous)
        throw std::runtime_error("Invalid MLX output layout");
    std::memcpy(dst, a.data<float>(), len * sizeof(float));
}

struct Model {
    int hd;
    float theta, eps;
    int window;  // nonzero for the speech codec, which has no cross-chunk KV
    int pos = 0;
    std::unordered_map<string, array> weights;
    std::vector<array> cache;


    const array& w(const string& key) const { return weights.at(key); }

    array linear(const array& x, const string& key) const {
        const auto& weight = w(key);
        if (weight.dtype() == mx::uint32) {
            const auto& scales = w(key + ".scales");
            return mx::quantized_matmul(x, weight, scales, w(key + ".biases"), true,
                                        32, weight.shape(1) / scales.shape(1));
        }
        auto y = mx::matmul(x, mx::transpose(weight));
        auto bias = weights.find(key + ".bias");
        return bias == weights.end() ? y : y + bias->second;
    }

    array transformer(array x) {
        const int n = x.shape(0);
        std::optional<array> mask;
        if (window && n > window) {
            auto t = mx::arange(n);
            auto d = mx::expand_dims(t, 1) - t;
            mask = mx::logical_and(d >= 0, d < window);
        }
        const string mode = mask ? "array" : n > 1 ? "causal" : "";
        for (size_t i = 0; ; ++i) {
            auto p = std::to_string(i) + ".";
            if (!weights.contains(p + "norm")) break;
            auto norm = mx::fast::rms_norm(x, w(p + "norm"), eps);
            auto project = [&](const string& name) {
                auto a = mx::reshape(linear(norm, p + name), {1, n, -1, hd});
                if (name != "v" && !window)
                    a = mx::fast::rms_norm(a, w(p + name + "_norm"), eps);
                a = mx::transpose(a, {0, 2, 1, 3});
                return name == "v" ? a : mx::fast::rope(a, hd, false, theta, 1.f, pos);
            };
            auto q = project("q"), k = project("k"), v = project("v");
            if (!window) {
                if (pos) {
                    k = mx::concatenate({cache.at(2*i), k}, 2);
                    v = mx::concatenate({cache.at(2*i+1), v}, 2);
                    cache[2*i] = k;
                    cache[2*i+1] = v;
                } else {
                    cache.push_back(k);
                    cache.push_back(v);
                }
            }
            auto attn = mx::fast::scaled_dot_product_attention(
                q, k, v, 1.f / std::sqrt(float(hd)), mode, mask);
            auto out = linear(mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {n, -1}), p + "o");
            x = x + (window ? out * w(p + "attn_scale") : out);
            norm = mx::fast::rms_norm(x, w(p + "ffn_norm"), eps);
            auto gate = linear(norm, p + "gate");
            auto down = linear((gate * mx::sigmoid(gate)) * linear(norm, p + "up"), p + "down");
            x = x + (window ? down * w(p + "ffn_scale") : down);
        }
        if (!window) {
            pos += n;
            x = mx::slice(x, {n-1, 0}, {n, x.shape(1)});
        }
        return mx::fast::rms_norm(x, w("norm"), eps);
    }

    // Audio tensors use [batch, time, channels]. GGUF kernels are [out, in, k]
    // or [in, out, k] for transposed convolutions.
    array conv(const array& x, const string& key, int dilation = 1, int groups = 1) const {
        auto kernel = mx::transpose(w(key), {0, 2, 1});
        int left = (kernel.shape(1) - 1) * dilation;
        auto padded = left ? mx::pad(x, {1}, {left}, {0}, array(0.f)) : x;
        return mx::conv1d(padded, kernel, 1, 0, dilation, groups) + w(key + ".bias");
    }

    array upsample(const array& x, const string& key, int stride) const {
        // Direct overlap-add avoids materializing the large zero-interleaved
        // activation used by a generic transposed convolution.
        const auto& kernel = w(key);
        const int n = x.shape(1), channels = kernel.shape(1), k = kernel.shape(2);
        auto z = mx::matmul(x, mx::reshape(kernel, {kernel.shape(0), -1}));
        z = mx::transpose(mx::reshape(z, {n, channels, k}), {0, 2, 1});
        if (k == 2 * stride) {
            auto parts = mx::split(z, 2, 1);
            auto previous = mx::slice(parts[1], {0, 0, 0}, {n - 1, stride, channels});
            z = parts[0] + mx::pad(previous, {0}, {1}, {0}, array(0.f));
        } else if (k != stride) {
            throw std::runtime_error("Unsupported codec upsampling stride");
        }
        return mx::reshape(z, {1, n * stride, channels}) + w(key + ".bias");
    }

    array snake(const array& x, const string& key) const {
        auto s = mx::sin(mx::exp(w(key + ".a")) * x);
        return x + s * s / (mx::exp(w(key + ".b")) + 1e-9f);
    }

    array decode(const array& ct) {
        auto x = conv(mx::expand_dims(mx::transpose(ct), 0), "pre");
        x = transformer(linear(mx::squeeze(x, 0), "in"));
        x = mx::expand_dims(linear(x, "out"), 0);
        for (int i = 0; i < 2; ++i) {
            auto p = "up" + std::to_string(i) + ".";
            x = upsample(x, p + "conv", w(p + "conv").shape(2));
            auto y = conv(x, p + "dw", 1, x.shape(2));
            y = mx::fast::layer_norm(y, w(p + "norm"), w(p + "norm.bias"), 1e-6f);
            y = linear(y, p + "pw1");
            y = 0.5f * y * (1.f + mx::erf(y * float(M_SQRT1_2)));
            x = x + linear(y, p + "pw2") * w(p + "gamma");
        }
        // Bound the final 24 kHz activations even for a full 250-frame chunk.
        // The causal DAC needs 20 latent steps of history: work backwards from
        // its final 7-tap conv, adding 6*(1+3+9) for each residual stack and
        // one overlapping input per transposed conv, then the initial 7 taps.
        constexpr int block = 128, context = 20, hop = 8 * 5 * 4 * 3;
        mx::eval(x);
        std::vector<array> audio;
        for (int start = 0; start < x.shape(1); start += block) {
            int begin = std::max(0, start - context), end = std::min(start + block, x.shape(1));
            auto y = dac(mx::slice(x, {0, begin, 0}, {1, end, x.shape(2)}));
            y = mx::slice(y, {0, (start - begin) * hop, 0}, y.shape());
            mx::eval(y);
            audio.push_back(y);
        }
        return mx::concatenate(audio, 1);
    }

    array dac(array x) {
        x = conv(x, "dec_pre");
        int i = 0;
        for (int stride : {8, 5, 4, 3}) {
            auto p = "dac" + std::to_string(i++);
            x = upsample(snake(x, p), p + ".conv", stride);
            for (int dilation : {1, 3, 9}) {
                auto r = p + "." + std::to_string(dilation);
                auto y = conv(snake(x, r + ".act1"), r + ".conv1", dilation);
                x = x + conv(snake(y, r + ".act2"), r + ".conv2");
                mx::eval(x);
            }
        }
        return mx::clip(conv(snake(x, "post"), "post"), array(-1.f), array(1.f));
    }
};
} // namespace

extern "C" const char* ha_mlx_create(Model** out, int hd, float theta, float eps, int window) {
    return checked([&] {
        mx::set_default_device(mx::Device::gpu);
        mx::set_cache_limit(128 * 1024 * 1024);
        *out = new Model{hd, theta, eps, window};
    });
}
extern "C" void ha_mlx_reset(Model* model) {
    model->cache.clear();
    model->pos = 0;
}
extern "C" void ha_mlx_free(Model* model) { delete model; }

extern "C" const char* ha_mlx_weight(Model* model, const char* key, const float* data,
                                     const int* shape, int rank) {
    return checked([&] {
        model->weights.emplace(key, array(data, mx::Shape(shape, shape + rank), mx::float32));
    });
}

extern "C" const char* ha_mlx_quantized(Model* model, const char* key, const uint32_t* data,
                                        const float* scales, const float* biases,
                                        int rows, int cols, int bits) {
    return checked([&] {
        model->weights.emplace(key, array(data, {rows, cols / 32 * bits}));
        model->weights.emplace(string(key) + ".scales", array(scales, {rows, cols / 32}));
        model->weights.emplace(string(key) + ".biases", array(biases, {rows, cols / 32}));
    });
}

extern "C" const char* ha_mlx_forward(Model* model, int head, const float* data, int n, int dim,
                                      float* hidden, size_t h_len, float* out, size_t len) {
    return checked([&] {
        auto x = array(data, {n, dim}, mx::float32);
        if (model->window) {
            auto audio = mx::contiguous(model->decode(x));
            mx::eval(audio);
            copy_result(audio, out, len);
            return;
        }
        if (model->weights.contains("mtp")) x = model->linear(x, "mtp");
        auto h = model->transformer(x);
        auto logits = mx::contiguous(mx::astype(
            model->linear(h, "head" + std::to_string(head)), mx::float32));
        if (h_len) {
            auto last = mx::contiguous(mx::astype(h, mx::float32));
            mx::eval(last, logits);
            copy_result(last, hidden, h_len);
        } else {
            mx::eval(logits);
        }
        copy_result(logits, out, len);
    });
}
