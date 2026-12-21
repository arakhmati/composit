#pragma once

#include "blackhole_epilogue.hpp"
#include "blackhole_harts.hpp"
#include "blackhole_image.hpp"
#include "blackhole_io.hpp"
#include "blackhole_split.hpp"
#include "blackhole_stream_layout.hpp"

asm(".equ SONIC_SPLIT, 1");

namespace sonic::blackhole {

// A resident, packed convolution. NCRISC gathers the activations. BRISC
// stages the filters and writes results. TRISC0, TRISC1 and TRISC2 own
// unpack, matrix arithmetic and pack, respectively.
// One set of operand banks can fill while the other is being consumed.
struct alignas(64) ConvStream : StreamLayout {
  struct Geometry {
    unsigned mean, inverse, gain, bias, relu, input, weight, output;
    unsigned batch, h, w, channels, oh, ow, oc, kh, kw, sh, sw, ph, pw;
    unsigned block_rows, block_columns;
    unsigned defer_stores, cut_strips, channel_teams;  // Zero cut_strips selects a rectangular partition.
    unsigned retain_words, consume_words;
    Image::Divisors divisors{oh, ow, kw * channels};
    bool shift = shift_window(channel_teams, channels, kh, kw, sh, sw, ph, pw);
    unsigned input_pitch = shift ? channels : StreamLayout::input_pitch(block_rows, channels, kh, kw);
  };
  const Geometry* shape;
  unsigned index, workers, reciprocal;
  unsigned first_row, end_row, first_col, team_channels;
  const float* local;
  float* arena;

  // One writer per sequence number. The producer announces acceptance
  // by the NIU. The consumer checks completion before touching the slot.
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
  Signal activations, filters, consumed, released, computed, packed, normalized, stored;
  Signal issued, finished[4];

  struct alignas(64) Operands {
    float words[lhs_words + columns * depth];
    float* rhs() { return words + lhs_words; }
  } inputs[2];
  alignas(64) float sums[output_tiles * 128];
  alignas(64) float norm[2][columns * 4];
  static_assert(output_tiles * 128 >= 2 * rows * columns);

  // BRISC and NCRISC own independent NoC0 command buffers. Give each
  // operand and result bank its own transaction ID so waiting for one
  // never drains traffic for the next. No additional L1 is required.
  struct Port {
    static volatile unsigned* registers() { return reinterpret_cast<volatile unsigned*>(0xffb20000); }
    const ConvStream& stream;
    volatile unsigned* cmd;
    unsigned tile;
    Port(const ConvStream& s, unsigned port)
        : stream(s), cmd(registers() + port * (0x800 / 4)), tile(registers()[0x148 / 4] & 0xfff) {
      cmd[1] = 0;
      cmd[4] = 0;
    }
    void select(unsigned id) { cmd[6] = id << 10; }
    template <bool Write>
    void copy(unsigned address, const float* ptr, unsigned bytes) {
      unsigned offset = address - DeviceIO::sram_base;
      unsigned data = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
      while (bytes) {
        const unsigned page = offset >> 12, inside = offset & 4095;
        // ceil(2^24 / cores) is exact for every 16-bit page number:
        // rounding error < 1/256, less than the smallest nonzero fraction.
        const unsigned group = (page * stream.reciprocal) >> 24;
        const unsigned owner = grid::tile(page - group * stream.workers);
        const unsigned remote = reinterpret_cast<__UINTPTR_TYPE__>(stream.arena) + group * 4096 + inside;
        const unsigned n = Image::smaller(bytes, 4096 - inside);
        cmd[0] = Write ? data : remote;
        cmd[2] = Write ? tile : owner;
        cmd[3] = Write ? remote : data;
        cmd[5] = Write ? owner : tile;
        cmd[7] = Write ? 0x12 : 0x2090;
        cmd[8] = n;
        cmd[16] = 1;
        // Read back CMD_CTRL for every request before reprogramming
        // the initiator or publishing the sequence to another hart.
        while (cmd[16]) {}
        bytes -= n;
        offset += n;
        data += n;
      }
    }
    void read(unsigned address, float* dest, unsigned bytes) { copy<false>(address, dest, bytes); }
    static void wait(unsigned id) {
      while (registers()[0x240 / 4 + id] & 255) {}
      harts::fence();
    }
  };

  template <class Visit>
  void blocks(const Visit& visit) {
    if (!shape->cut_strips) {
      // Each worker owns exactly one rectangle. Both extents were
      // checked against its operand banks by the compiler.
      visit(first_row, first_col, end_row - first_row, team_channels);
      return;
    }
    if (shape->retain_words || shape->consume_words) {
      // Keep complete eight-pixel strips on the same worker in both
      // convolutions, regardless of each stream's block dimensions.
      for (unsigned row = first_row; row < end_row; row += shape->block_rows)
        for (unsigned col = 0; col < shape->oc; col += shape->block_columns)
          visit(row, col, Image::smaller(shape->block_rows, end_row - row),
                Image::smaller(shape->block_columns, shape->oc - col));
      return;
    }
    if (shape->channel_teams > 1) {
      for (unsigned row = first_row; row < end_row; row += shape->block_rows)
        visit(row, first_col, Image::smaller(shape->block_rows, end_row - row), team_channels);
      return;
    }
    Image::visit_blocks(shape->batch * shape->oh * shape->ow, shape->oc, shape->block_rows, shape->block_columns,
                        index, workers, visit, shape->cut_strips);
  }

  // NCRISC and TRISC0 walk the same blocks. Only a complete kernel
  // can stay in one bank across adjacent output column panels.
  struct ActivationRows {
    unsigned first{}, count{};
    bool reuse(unsigned row, unsigned nr) {
      if (row == first && nr == count) return true;
      first = row;
      count = nr;
      return false;
    }
  };

  // Keep three successive horizontal taps in one bank. After TRISC0
  // releases the previous tap, NCRISC only has to repair row ends.
  float* activation(unsigned group) {
    if (shape->shift) return inputs[(group / 3) & 1].words + (group % 3) * shape->channels;
    return inputs[group & 1].words;
  }

  // A team owns at most 128 channels. Keep its four vectors clear of
  // the halo that extends into the otherwise idle RHS slots.
  float* parameters() { return shape->shift ? norm[0] : inputs[0].rhs(); }

  template <unsigned Channels>
  static void shift_rows(Port& port, float* dest, const Geometry& s, unsigned pixel, unsigned count, unsigned tap) {
    const unsigned dy = tap / 3, dx = tap % 3;
    while (count) {
      const auto row = s.divisors.quotient(pixel, s.w, s.divisors.columns);
      const auto x = pixel - row * s.w;
      const auto y = row - s.divisors.quotient(row, s.h, s.divisors.rows) * s.h;
      const auto n = Image::smaller(count, s.w - x);
      // The left tap initializes each run, with zeroes on the left
      // edge. The center and right taps shift the base one pixel each,
      // preserving n-1 valid slots even across image and strip cuts.
      const unsigned first = dx ? n - 1 : x == 0;
      if (y + dy - 1 >= s.h || x + n + dx > s.w + 1) {
        Image::zero_aligned(dest + first * Channels, (n - first) * Channels);
      } else {
        const unsigned source = pixel + dy * s.w - s.w + dx - 1 + first;
        if (first < n) port.read(s.input + source * Channels * 4, dest + first * Channels, (n - first) * Channels * 4);
      }
      if (!dx && !x) Image::zero_aligned(dest, Channels);
      pixel += n;
      dest += n * Channels;
      count -= n;
    }
  }

  void gather() {
    const auto& s = *shape;
    if (s.consume_words) return;
    Port port(*this, 1);
    const unsigned k = s.kh * s.kw * s.channels;
    unsigned seq = 0;
    const unsigned pitch = s.input_pitch;
    ActivationRows previous;
    blocks([&](unsigned row, unsigned, unsigned nr, unsigned) {
      if (pitch == k && previous.reuse(row, nr)) return;
      for (unsigned start = 0; start < k; start += pitch) {
        if (s.shift && seq % 3) released.wait(seq);
        else if (seq >= 2) released.wait(seq - 1);
        port.select(lhs_id(seq));
        auto* lhs = activation(seq);
        const unsigned count = Image::smaller(pitch, k - start);
        if (s.shift) {
          if (s.channels == 128) shift_rows<128>(port, lhs, s, row, nr, start / 128);
          else shift_rows<256>(port, lhs, s, row, nr, start / 256);
        } else if (Image::pointwise(s.kh, s.kw, s.sh, s.sw, s.ph, s.pw)) {
          Image::load_rows(port, lhs, s.input, s.h, s.w, s.channels, s.oh, s.ow,
                           s.kh, s.kw, s.sh, s.sw, s.ph, s.pw, row, nr, start, count, pitch, s.divisors);
        } else {
          for (unsigned r = 0; r < nr; r += 8)
            Image::gather<true>(port, lhs + r * pitch, s.input, s.h, s.w, s.channels, s.oh, s.ow,
                          s.kw, s.sh, s.sw, s.ph, s.pw, row + r, Image::smaller(8, nr - r),
                          start, count, s.divisors, pitch);
        }
        // No inactive row can contribute to a live result. Initialize
        // the padding in the last strip before unpacking it.
        for (unsigned r = nr; r % 8; ++r)
          Image::zero_aligned(lhs + r * pitch, count);
        activations.publish(++seq);
      }
    });
  }

  template <unsigned Pipe>
  void compute() {
    const auto& s = *shape;
    unsigned seq = 0, group = 0, block = 0;
    unsigned cursor = s.retain_words ? output_tiles * 128 - s.retain_words : 0;
    const unsigned k = s.kh * s.kw * s.channels;
    ActivationRows previous;
    blocks([&](unsigned row, unsigned col, unsigned nr, unsigned nc) {
      if constexpr (Pipe == 0) {
        // Keep a complete group until a different row interval starts.
        // The producer has a second bank for prefetching that interval.
        if (!s.consume_words && s.input_pitch == k && !previous.reuse(row, nr)) {
          if (block) released.publish(++group);
          activations.wait(group + 1);
          Port::wait(lhs_id(group));
        }
      }
      if constexpr (Pipe == 2) {
        if (!s.defer_stores && block >= 2) {
          stored.wait(block - 1);
          Port::wait(out_id(block));
        }
      }
      const unsigned strips = (nr + 7) / 8;
      auto* result = sums + (s.defer_stores ? cursor : (block & 1) * rows * columns);
      cursor += strips * 8 * nc;
      unsigned offset = 0;
      for (unsigned start = 0; start < k; start += depth) {
        const unsigned tiles = Image::smaller(depth, k - start) / 16;
        if constexpr (Pipe == 0) {
          if (s.input_pitch != k && !offset) {
            activations.wait(group + 1);
            Port::wait(lhs_id(group));
          }
          if (!local) {
            filters.wait(seq + 1);
            Port::wait(rhs_id(seq));
          }
          const float* filter = local ? local + (col - first_col) * k + start * 16 : inputs[seq & 1].rhs();
          // A retained row spans the complete pointwise reduction and
          // never uses an activation signal or a gather transaction.
          const float* lhs = s.consume_words ? sums + (output_tiles * 128 - s.consume_words) + (row - first_row) * k
                                             : activation(group) + offset;
          bh_split_unpack(lhs, filter, tiles, s.input_pitch, nc, local ? k : depth, strips);
          if (!local) consumed.publish(++seq);
          offset += depth;
          if (s.input_pitch != k && (offset >= s.input_pitch || start + depth >= k)) {
            released.publish(++group);
            offset = 0;
          }
        } else if constexpr (Pipe == 1) {
          bh_split_math(tiles, nc, strips);
          DeviceIO::mma(strips * (nc / 16) * tiles);
        } else {
          bh_split_pack(result, start != 0, nc, strips);
        }
      }
      // BatchNorm needs both the packer and the destination registers.
      // Hold the next block until TRISC0 has restored the matrix layout.
      ++block;
      if constexpr (Pipe == 0) {
        computed.wait(block);
        packed.wait(block);
        const float* params = local ? parameters() + (col - first_col) : norm[(block - 1) & 1];
        bh_conv_epilogue(result, params, nc, s.relu, strips, local ? team_channels : nc);
        normalized.publish(block);
      } else {
        (Pipe == 1 ? computed : packed).publish(block);
        normalized.wait(block);
      }
    });
  }

  // Share the reset and semaphore initialization across consecutive
  // convolutions. Only BRISC can publish a job. The mailbox is outside
  // the per-job signals so no worker can see a partially reset schedule.
  void launch() {
    issued.value = 0;
    for (auto& signal : finished) signal.value = 0;
    harts::start();
  }

  [[noreturn]] void worker(unsigned role) {
    for (unsigned epoch = 1;; ++epoch) {
      issued.wait(epoch);
      if (role == 0) compute<0>();
      else if (role == 1) compute<1>();
      else if (role == 2) compute<2>();
      else gather();
      finished[role].publish(epoch);
    }
  }

  template <class IO>
  void run(IO& io, const Geometry& job, unsigned worker, unsigned count, grid::Grid& grid) {
    shape = &job;
    index = worker;
    workers = count;
    team_channels = job.oc;
    first_col = 0;
    if (!job.cut_strips) {
      const unsigned pixels = job.batch * job.oh * job.ow;
      const unsigned bands = (pixels + job.block_rows - 1) / job.block_rows;
      const unsigned team = count / bands;
      const auto rows = Image::split((pixels + 7) / 8, index / team, bands);
      const auto columns = Image::split(job.oc / 16, index % team, team);
      first_row = rows.first * 8;
      end_row = Image::smaller(pixels, rows.last * 8);
      first_col = columns.first * 16;
      team_channels = (columns.last - columns.first) * 16;
    } else if (job.channel_teams > 1 || job.retain_words || job.consume_words) {
      const ChannelTeam team(index, count, job.channel_teams);
      team_channels /= job.channel_teams;
      first_col = team.id * team_channels;
      const unsigned pixels = job.batch * job.oh * job.ow;
      const auto part = Image::split((pixels + 7) / 8, index - team.first, team.end - team.first);
      first_row = part.first * 8;
      end_row = Image::smaller(pixels, part.last * 8);
    }
    arena = io.arena;
    local = io.local_rhs;
    reciprocal = ((1u << 24) + count - 1) / count;
    activations.value = 0;
    filters.value = 0;
    consumed.value = 0;
    released.value = 0;
    computed.value = 0;
    packed.value = 0;
    normalized.value = 0;
    stored.value = 0;
    Port port(*this, 0);
    if (local) {
      // With a replicated filter, stage the normalization vectors once.
      port.select(rhs_id(0));
      ConvEpilogue{parameters()}.load(port, job.mean, job.inverse, job.gain, job.bias, first_col, team_channels);
      Port::wait(rhs_id(0));
    }
    const unsigned epoch = issued.value + 1;
    issued.publish(epoch);
    unsigned block = 0, seq = 0;
    const unsigned k = job.kh * job.kw * job.channels;
    unsigned writes = 0;
    auto store = [&](const float* data, unsigned row, unsigned col, unsigned nr, unsigned nc) {
      // Each ID carries at most 64 rows crossing at most one page
      // boundary each. TRISC2 retires streaming stores on slot reuse.
      // Deferred blocks use unique locations, so BRISC retires the
      // old ID before reusing it.
      const auto id = out_id(writes);
      if (job.defer_stores && writes >= 2) Port::wait(id);
      port.select(id);
      ++writes;
      const unsigned out = job.output + (row * job.oc + col) * 4;
      if (nc == job.oc) port.copy<true>(out, data, nr * nc * 4);
      else for (unsigned r = 0; r < nr; ++r)
        port.copy<true>(out + r * job.oc * 4, data + r * nc, nc * 4);
    };
    // Writes can proceed while BRISC is already staging another filter.
    unsigned prev_row = 0, prev_col = 0, prev_nr = 0, prev_nc = 0;
    auto store_previous = [&] {
      if (job.defer_stores || !block) return;
      normalized.wait(block);
      store(sums + ((block - 1) & 1) * rows * columns, prev_row, prev_col, prev_nr, prev_nc);
      stored.publish(block);
    };
    blocks([&](unsigned row, unsigned col, unsigned nr, unsigned nc) {
      if (local) {
        store_previous();
      } else {
        // Deferred results never wrap, but the two parameter banks do.
        if (job.defer_stores && block >= 2) normalized.wait(block - 1);
        for (unsigned start = 0; start < k; start += depth) {
          if (seq >= 2) consumed.wait(seq - 1);
          port.select(rhs_id(seq));
          // The first slice's completion covers the four normalization
          // reads as well. At most eight panels touch three pages each.
          if (start == 0)
            ConvEpilogue{norm[block & 1]}.load(port, job.mean, job.inverse, job.gain, job.bias, col, nc);
          auto* rhs = inputs[seq & 1].rhs();
          const unsigned count = Image::smaller(depth, k - start);
          for (unsigned j = 0; j < nc; j += 16)
            port.read(job.weight + ((col + j) * k + start * 16) * 4, rhs + j * depth, count * 64);
          filters.publish(++seq);
          if (start == 0) store_previous();
        }
      }
      ++block;
      prev_row = row;
      prev_col = col;
      prev_nr = nr;
      prev_nc = nc;
    });
    store_previous();
    for (const auto& signal : finished) signal.wait(epoch);
    if (job.defer_stores && !job.retain_words) {
      // All workers finish reading before the stores compete for NoC bandwidth.
      port.select(0);
      grid.barrier();
      unsigned cursor = 0;
      blocks([&](unsigned row, unsigned col, unsigned nr, unsigned nc) {
        store(sums + cursor, row, col, nr, nc);
        cursor += ((nr + 7) / 8) * 8 * nc;
      });
    }
    // Grid signaling and ordinary DeviceIO both assume ID zero.
    if (writes) Port::wait(out_id(0));
    if (writes > 1) Port::wait(out_id(1));
    port.select(0);
  }
};

}  // namespace sonic::blackhole
