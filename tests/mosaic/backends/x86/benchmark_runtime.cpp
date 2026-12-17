// Run warmed CPU forwards in C++. Materialize validation copies only after
// stopping the clock. One helper library serves every model and thread count.
#include <torch/script.h>
#include <torch/library.h>

#include <chrono>
#include <cstring>
#include <tuple>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::tuple<std::vector<at::Tensor>, std::vector<double>> measure_torch(
    const std::string& path, const std::vector<at::Tensor>& tensors,
    int64_t warmups, int64_t repeats) {
  c10::InferenceMode guard;
  auto model = torch::jit::load(path, at::kCPU);
  model.eval();
  std::vector<at::Tensor> outputs;
  std::vector<double> times;
  for (int64_t i = -warmups; i < repeats; ++i) {
    // Module::forward consumes its vector. Wrap the existing tensors before timing.
    std::vector<torch::jit::IValue> inputs(tensors.begin(), tensors.end());
    const auto start = Clock::now();
    const auto result = model.forward(std::move(inputs));
    const auto ms = elapsed_ms(start);
    if (i < 0) continue;
    times.push_back(ms);
    if (result.isTuple()) {
      // Transformers returns (hidden states,) or separate start/end logits.
      const auto& items = result.toTupleRef().elements();
      TORCH_CHECK(items.size() == 1 || items.size() == 2, "Unexpected model output");
      if (items.size() == 2) {
        outputs.push_back(at::stack({items[0].toTensor(), items[1].toTensor()}, -1));
      } else {
        outputs.push_back(items[0].toTensor().clone());
      }
    } else {
      outputs.push_back(result.toTensor().clone());
    }
  }
  return {std::move(outputs), std::move(times)};
}
}  // namespace

TORCH_LIBRARY(mosaic_benchmark, m) {
  m.def("measure_torch", &measure_torch);
}

extern "C" void measure_sonic(void* entry, void* arena, const void* const* inputs,
                              const void* const* weights, void* const* outputs, void* pool,
                              std::size_t output_bytes, unsigned char* snapshots,
                              int64_t warmups, int64_t repeats, double* times) {
  using Forward = void (*)(void*, const void* const*, const void* const*, void* const*, void*);
  const auto forward = reinterpret_cast<Forward>(entry);
  for (int64_t i = -warmups; i < repeats; ++i) {
    const auto start = Clock::now();
    forward(arena, inputs, weights, outputs, pool);
    const auto ms = elapsed_ms(start);
    if (i < 0) continue;
    times[i] = ms;
    std::memcpy(snapshots + i * output_bytes, outputs[0], output_bytes);
  }
}
