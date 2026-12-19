// Exercise the firmware helpers on the host, replacing only the DRAM transfers.
#include <sonic/blackhole_cache.hpp>

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace sonic::blackhole;
using namespace sonic::blackhole::cache;

struct Storage {
  unsigned char data[sizeof(Slot)];

  void read(unsigned offset, void* destination, unsigned bytes) const {
    assert(offset + bytes <= sizeof(data));
    std::memcpy(destination, data + offset, bytes);
  }

  void write(unsigned offset, const void* source, unsigned bytes) {
    assert(offset + bytes <= sizeof(data));
    std::memcpy(data + offset, source, bytes);
  }
};

int main(int argc, char** argv) {
  // Empty and fully masked blocks contribute no numerator or mass.
  OnlineSoftmax state;
  state.reset();
  const float masked = -__builtin_inff();
  float empty[] = {masked, masked};
  assert(state.update(empty, 2) == 0 && state.inverse() == 0);
  assert(empty[0] == 0 && empty[1] == 0);
  float scores[] = {-1000, masked, -1000};
  assert(state.update(scores, 3) == 0 && state.mass == 2);
  assert(scores[0] == 1 && scores[1] == 0 && scores[2] == 1);
  float later[] = {1000};
  assert(state.update(later, 1) == 0 && state.mass == 1 && later[0] == 1);
  assert(state.update(nullptr, 0) == 1 && state.maximum == 1000);

  assert(argc == 3);
  std::FILE* input = std::fopen(argv[1], "rb");
  std::FILE* output = std::fopen(argv[2], "wb");
  assert(input && output);
  auto load = [&](auto& x) {
    if (std::fread(&x, sizeof(x), 1, input) != 1) std::exit(1);
  };
  auto save = [&](auto& x) {
    if (std::fwrite(&x, sizeof(x), 1, output) != 1) std::exit(1);
  };

  static Storage storage;
  float bias[window][width], gain[width], sinks[2], pooled[2][width];
  load(bias);
  load(gain);
  load(sinks);
  for (unsigned pos = 0; pos < 2 * window + 1; ++pos) {
    // Fresh scratch for every token. Only the slot survives between calls.
    Compressor compressor{};
    float kv[width], query[2 * width];
    load(kv);
    load(compressor.value);
    load(compressor.gate);
    load(query);
    normalize(kv, width);
    Rotary(pos).apply(kv);
    storage.write(ring + (pos % window) * row_bytes, kv, row_bytes);
    compressor.append(storage, pos, bias[pos % window]);
    if ((pos + 1) % window == 0) {
      const unsigned group = pos / window;
      compressor.finish(pooled[group], gain, pos);
      storage.write(compressed + group * row_bytes, pooled[group], row_bytes);
    }
    Attention<2>{}.run(storage, pos, query, sinks);
    save(query);
  }
  save(pooled);
  std::fclose(input);
  return std::fclose(output);
}
