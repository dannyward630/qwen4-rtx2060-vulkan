#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

static std::vector<float> run(ggml_backend_t backend, int slots, bool kda, bool direct) {
    constexpr int head_size = 128;
    constexpr int heads = 32;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({2 * 1024 * 1024, nullptr, true}), ggml_free);
    if (!ctx) {
        throw std::runtime_error("could not allocate the graph");
    }
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_size, heads, 1, slots);
    auto * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_size, heads, 1, slots);
    auto * v = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, head_size, heads, 1, slots);
    auto * g = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, kda ? head_size : 1, heads, 1, slots);
    auto * beta = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, heads, 1, slots);
    auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, head_size, head_size, heads, slots);
    auto * state_input = direct ? state : ggml_cast(ctx.get(), state, GGML_TYPE_F32);
    auto * output = ggml_gated_delta_net(ctx.get(), q, k, v, g, beta, state_input, 1);
    if (direct) {
        output->op_params[3] = 1;
    }
    auto * graph = ggml_new_graph_custom(ctx.get(), 64, false);
    ggml_build_forward_expand(graph, output);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> storage(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!storage) {
        throw std::runtime_error("could not allocate Vulkan tensors");
    }
    std::mt19937 random(137);
    std::uniform_real_distribution<float> rand(-0.1f, 0.1f);
    for (auto * input : {q, k, v, g, beta}) {
        std::vector<float> values(ggml_nelements(input));
        for (auto & value : values) {
            const float draw = rand(random);
            value = input == g ? -std::abs(draw) : input == beta ? 0.5f + draw : draw;
        }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    }
    std::vector<ggml_fp16_t> initial(ggml_nelements(state));
    for (auto & value : initial) {
        value = ggml_fp32_to_fp16(rand(random));
    }
    ggml_backend_tensor_set(state, initial.data(), 0, ggml_nbytes(state));

    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), output) ||
        ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("GDN dispatch failed");
    }
    std::vector<float> result(ggml_nelements(output));
    const size_t activation_count = head_size * heads * slots;
    const size_t state_count = initial.size();
    if (direct) {
        ggml_backend_tensor_get(output, result.data(), 0, activation_count * sizeof(float));
        ggml_backend_tensor_get(state, initial.data(), 0, state_count * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < state_count; ++i) {
            result[activation_count + i] = ggml_fp16_to_fp32(initial[i]);
        }
    } else {
        ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
        for (size_t i = activation_count; i < result.size(); ++i) {
            result[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(result[i]));
        }
    }
    return result;
}

int main() {
    try {
        ggml_backend_load_all_from_path(".");
        auto * device = ggml_backend_dev_by_name("Vulkan0");
        if (!device) {
            throw std::runtime_error("Vulkan0 is unavailable");
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(device, nullptr), ggml_backend_free);
        if (!backend) {
            throw std::runtime_error("Vulkan initialization failed");
        }
        bool passed = true;
        for (int slots : {1, 32, 36}) {
            for (bool kda : {false, true}) {
                const auto control = run(backend.get(), slots, kda, false);
                const auto candidate = run(backend.get(), slots, kda, true);
                size_t exact = 0;
                double sum = 0.0;
                double reference_squared = 0.0;
                float max_abs = 0.0f;
                for (size_t i = 0; i < control.size(); i++) {
                    const double diff = double(candidate[i]) - double(control[i]);
                    exact += control[i] == candidate[i];
                    sum += diff * diff;
                    reference_squared += double(control[i]) * double(control[i]);
                    max_abs = std::max(max_abs, std::abs(float(diff)));
                }
                const double nmse = sum / reference_squared;
                const bool ok = nmse <= 1e-12 && max_abs <= 1e-6f;
                std::printf("slots=%d kda=%d: %s exact=%zu/%zu nmse=%.12g max_abs=%.12g\n",
                            slots, int(kda), ok ? "OK" : "FAIL", exact, control.size(), nmse, max_abs);
                std::fflush(stdout);
                passed &= ok;
            }
        }
        return passed ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
