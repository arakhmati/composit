#pragma once

#include "blackhole_epilogue.hpp"
#include "blackhole_harts.hpp"
#include "blackhole_image.hpp"
#include "blackhole_io.hpp"
#include "blackhole_split.hpp"

asm(".equ SONIC_SPLIT, 1");

namespace sonic::blackhole {

// A resident, packed convolution. NCRISC gathers the activations. BRISC
// stages the filters and writes results. TRISC0, TRISC1 and TRISC2 own
// unpack, matrix arithmetic and pack, respectively.
// One set of operand banks can fill while the other is being consumed.
struct alignas(64) ConvStream {
  static constexpr unsigned rows = 64, columns = 128, depth = 128;
  struct Geometry {
    unsigned mean, inverse, gain, bias, relu, input, weight, output;
    unsigned batch, h, w, channels, oh, ow, oc, kh, kw, sh, sw, ph, pw;
    unsigned block_rows, block_columns;
    Image::Divisors divisors{oh, ow, kw * channels};
  };
  const Geometry* shape;
  unsigned index, workers, reciprocal, pitch;
  struct Peers {
    unsigned short coords[130];
    consteval Peers() {
      for (unsigned i = 0; i < 130; ++i) coords[i] = grid::coord(i);
    }
  };
  const float* local;
  float* arena;

  // One writer per sequence number. Release a slot only after draining
  // all accesses to it. A producer may already be one sequence ahead.
  struct Signal {
    volatile unsigned value;
    void publish(unsigned n) {
      harts::fence();
      value = n;
    }
    void wait(unsigned n) const {
      while (value < n) harts::pause();
      harts::fence();
    }
  };
  Signal activations, filters, consumed, computed, packed, normalized, stored, finished[4];

  struct alignas(64) Operands {
    float lhs[rows * depth], rhs[columns * depth];
  } inputs[2];
  struct alignas(64) Result {
    float sums[rows * columns], norm[columns * 4];
  } outputs[2];

  // Each issuing hart owns a different NoC0 command buffer and transaction
  // ID. The address planner guarantees aligned SRAM for both endpoints.
  struct Port {
    const ConvStream& stream;
    volatile unsigned* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    volatile unsigned* cmd;
    unsigned id, tile;
    Port(const ConvStream& s, unsigned port)
        : stream(s), cmd(noc + port * (0x800 / 4)), id(port), tile(noc[0x148 / 4] & 0xfff) {
      cmd[1] = 0;
      cmd[4] = 0;
      cmd[6] = port << 10;
    }
    template <bool Write>
    void copy(unsigned address, const float* ptr, unsigned bytes) {
      unsigned offset = address - DeviceIO::sram_base;
      unsigned data = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
      while (bytes) {
        const unsigned page = offset >> 12, inside = offset & 4095;
        // ceil(2^24 / cores) is exact for every 16-bit page number:
        // rounding error < 1/256, less than the smallest nonzero fraction.
        const unsigned group = (page * stream.reciprocal) >> 24;
        static constexpr Peers peers;
        const unsigned owner = peers.coords[page - group * stream.workers];
        const unsigned remote = reinterpret_cast<__UINTPTR_TYPE__>(stream.arena) + group * 4096 + inside;
        const unsigned n = Image::smaller(bytes, 4096 - inside);
        cmd[0] = Write ? data : remote;
        cmd[2] = Write ? tile : owner;
        cmd[3] = Write ? remote : data;
        cmd[5] = Write ? owner : tile;
        cmd[7] = Write ? 0x12 : 0x2090;
        cmd[8] = n;
        cmd[16] = 1;
        while (cmd[16]) {}
        bytes -= n;
        offset += n;
        data += n;
      }
    }
    void read(unsigned address, float* dest, unsigned bytes) { copy<false>(address, dest, bytes); }
    void drain() {
      while (noc[0x240 / 4 + id] & 255) {}
      harts::fence();
    }
  };

  template <class Visit>
  void blocks(const Visit& visit) {
    Image::visit_blocks(shape->batch * shape->oh * shape->ow, shape->oc, shape->block_rows, shape->block_columns,
                        index, workers, visit);
  }

  void gather() {
    const auto& s = *shape;
    Port port(*this, 1);
    const unsigned k = s.kh * s.kw * s.channels;
    unsigned seq = 0;
    blocks([&](unsigned row, unsigned, unsigned nr, unsigned) {
      for (unsigned start = 0; start < k; start += depth) {
        if (seq >= 2) consumed.wait(seq - 1);
        auto* lhs = inputs[seq & 1].lhs;
        const unsigned count = Image::smaller(depth, k - start);
        for (unsigned r = 0; r < nr; r += 8)
          Image::load_rows(port, lhs + r * pitch, s.input, s.h, s.w, s.channels, s.oh, s.ow,
                           s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, row + r, Image::smaller(8, nr - r),
                           start, count, pitch, s.divisors);
        // No inactive row can contribute to a live result. Initialize
        // the padding in the last strip before unpacking it.
        for (unsigned r = nr; r % 8; ++r)
          for (unsigned i = 0; i < count; ++i) lhs[r * pitch + i] = 0;
        port.drain();
        activations.publish(++seq);
      }
    });
  }

  template <unsigned Pipe>
  void compute() {
    const auto& s = *shape;
    unsigned seq = 0, block = 0;
    const unsigned k = s.kh * s.kw * s.channels;
    blocks([&](unsigned, unsigned col, unsigned nr, unsigned nc) {
      auto& result = outputs[block & 1];
      if constexpr (Pipe == 2)
        if (block >= 2) stored.wait(block - 1);
      for (unsigned start = 0; start < k; start += depth) {
        const unsigned tiles = Image::smaller(depth, k - start) / 16;
        if constexpr (Pipe == 0) {
          auto& buf = inputs[seq & 1];
          activations.wait(++seq);
          filters.wait(seq);
          const float* filter = local ? local + col * k + start * 16 : buf.rhs;
          for (unsigned r = 0; r < nr; r += 8)
            bh_split_unpack(buf.lhs + r * pitch, filter, tiles, pitch, nc, local ? k : depth);
          consumed.publish(seq);
        } else if constexpr (Pipe == 1) {
          for (unsigned r = 0; r < nr; r += 8) bh_split_math(tiles, nc);
          DeviceIO::mma(((nr + 7) / 8) * (nc / 16) * tiles);
        } else {
          for (unsigned r = 0; r < nr; r += 8) bh_split_pack(result.sums + r * nc, start != 0, nc);
        }
      }
      // BatchNorm needs both the packer and the destination registers.
      // Hold the next block until TRISC0 has restored the matrix layout.
      ++block;
      if constexpr (Pipe == 0) {
        computed.wait(block);
        packed.wait(block);
        bh_conv_epilogue(result.sums, result.norm, nc, s.relu, (nr + 7) / 8);
        normalized.publish(block);
      } else {
        (Pipe == 1 ? computed : packed).publish(block);
        normalized.wait(block);
      }
    });
  }

  [[noreturn]] void worker(unsigned role) {
    harts::fence();
    if (role == 0) compute<0>();
    else if (role == 1) compute<1>();
    else if (role == 2) compute<2>();
    else gather();
    finished[role].publish(1);
    for (;;) harts::pause();
  }

  template <class IO>
  void run(IO& io, const Geometry& job, unsigned worker, unsigned count) {
    shape = &job;
    index = worker;
    workers = count;
    arena = io.arena;
    local = io.local_rhs;
    pitch = Image::input_pitch(job.channels, job.kh, job.kw, job.sh, job.sw, job.ph, job.pw);
    reciprocal = ((1u << 24) + count - 1) / count;
    for (auto& signal : finished) signal.value = 0;
    activations.value = 0;
    filters.value = 0;
    consumed.value = 0;
    computed.value = 0;
    packed.value = 0;
    normalized.value = 0;
    stored.value = 0;
    bh_split_init();
    harts::start();
    Port port(*this, 0);
    unsigned block = 0, seq = 0;
    const unsigned k = job.kh * job.kw * job.channels;
    // Keep a completed block in the other output slot until its successor
    // is underway. The packer cannot wrap to it until the write drains.
    unsigned prev_row = 0, prev_col = 0, prev_nr = 0, prev_nc = 0;
    auto store = [&] {
      if (!block) return;
      normalized.wait(block);
      auto* sums = outputs[(block - 1) & 1].sums;
      const unsigned out = job.output + (prev_row * job.oc + prev_col) * 4;
      if (prev_nc == job.oc) port.copy<true>(out, sums, prev_nr * prev_nc * 4);
      else for (unsigned r = 0; r < prev_nr; ++r)
        port.copy<true>(out + r * job.oc * 4, sums + r * prev_nc, prev_nc * 4);
      port.drain();
      stored.publish(block);
    };
    blocks([&](unsigned row, unsigned col, unsigned nr, unsigned nc) {
      ConvEpilogue{outputs[block & 1].norm}.load(port, job.mean, job.inverse, job.gain, job.bias, col, nc);
      for (unsigned start = 0; start < k; start += depth) {
        if (!local) {
          if (seq >= 2) consumed.wait(seq - 1);
          auto* rhs = inputs[seq & 1].rhs;
          const unsigned count = Image::smaller(depth, k - start);
          for (unsigned j = 0; j < nc; j += 16)
            port.read(job.weight + ((col + j) * k + start * 16) * 4, rhs + j * depth, count * 64);
        }
        port.drain();
        filters.publish(++seq);
        if (start == 0) store();
      }
      ++block;
      prev_row = row;
      prev_col = col;
      prev_nr = nr;
      prev_nc = nc;
    });
    store();
    for (auto& signal : finished) signal.wait(1);
    harts::stop();
  }
};

}  // namespace sonic::blackhole
