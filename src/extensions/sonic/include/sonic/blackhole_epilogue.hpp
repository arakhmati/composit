#pragma once

namespace sonic::blackhole {

// h consecutive 8-by-nc strips, including any inactive rows of the
// last tile. Only the product's final write clips those rows.
extern "C" void bh_conv_epilogue(float* sums, const float* params, unsigned nc, bool relu, unsigned h);

struct ConvEpilogue {
  // Reuse the first RHS panel once the last depth slice is consumed.
  float* params;

  // Store the actual panel width contiguously, even on a partial
  // column block. All four parameter rows stay 64-byte aligned.
  template <class IO>
  void load(IO& io, unsigned mean, unsigned inverse, unsigned gain, unsigned bias, unsigned col, unsigned nc) {
    io.read(mean + col * 4, params, nc * 4);
    io.read(inverse + col * 4, params + nc, nc * 4);
    io.read(gain + col * 4, params + 2 * nc, nc * 4);
    io.read(bias + col * 4, params + 3 * nc, nc * 4);
  }

  void apply(float* sums, unsigned nc, bool relu, unsigned h) const {
    bh_conv_epilogue(sums, params, nc, relu, h);
  }
};

}  // namespace sonic::blackhole
