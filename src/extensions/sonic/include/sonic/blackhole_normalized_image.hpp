#pragma once

#include "blackhole_epilogue.hpp"
#include "blackhole_image.hpp"

namespace sonic::blackhole {

// Execute at the end of a whole output block. The packer has completed
// the final K slice, so its first filter panel can hold all four channel
// vectors. This adds no private SRAM to the convolution workspace.
template <class Image>
struct NormalizedImage : Image {
  template <class IO, class... Args>
  void convolution(IO& io, unsigned mean, unsigned inverse, unsigned gain, unsigned bias, bool relu,
                   Args... args) {
    static_assert(Image::columns <= 128 && 4 * Image::columns <= sizeof(this->rhs[0]) / sizeof(float));
    auto finish = [&](float* sums, unsigned col, unsigned nc, unsigned strips) {
      ConvEpilogue epilogue{this->rhs[0]};
      epilogue.load(io, mean, inverse, gain, bias, col, nc);
      epilogue.apply(sums, nc, relu, strips);
    };
    Image::convolution(io, args..., 0, ~0u, finish);
  }
};

}  // namespace sonic::blackhole
