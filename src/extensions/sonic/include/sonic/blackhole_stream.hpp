#pragma once

#include "blackhole_epilogue.hpp"
#ifdef SONIC_BFP8_ACTIVATIONS
#include "blackhole_bfp_act.hpp"
#endif
#include "blackhole_harts.hpp"
#include "blackhole_image.hpp"
#include "blackhole_io.hpp"
#include "blackhole_split.hpp"
#include "blackhole_sram_port.hpp"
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
    bool tiled_input{}, tiled_output{}, sampled_input{}, replicated{};
#ifdef SONIC_BFP8_WEIGHTS
    unsigned bfp_depth{};  // K extent of one packed panel group.
#endif
    Image::Divisors divisors{oh, ow, kw * channels};
    bool shift = (channel_teams > 1 || (replicated && channels == 64)) &&
                 shift_window(channels, kh, kw, sh, sw, ph, pw, oc / channel_teams);
    bool vertical = shift && replicated && vertical_window(channels, sw, w, block_rows);
    // Insert one zero between adjacent rows. The unpacker skips
    // this element without changing strip count, K order or output layout.
    bool halo = vertical && !tiled_input && !sampled_input &&
                halo_window(channels, h, w, batch * oh * ow, block_rows, oc / channel_teams);
    bool staged = shift && staged_filter(channels, sw, block_columns);
    bool strided_halo = staged && !tiled_input && !sampled_input && staged_halo(h, w, batch * oh * ow, block_rows);
    unsigned input_pitch = shift ? channels : StreamLayout::input_pitch(block_rows, channels, kh, kw, tiled_input);
    unsigned unpack_pitch = shift ? channels * sw : input_pitch;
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

  static constexpr unsigned bank_words = lhs_words + columns * depth;
  alignas(64) float inputs[2 * bank_words];
  alignas(64) float sums[output_tiles * 128];
  alignas(64) float norm[2][columns * 4];
  static_assert(output_tiles * 128 >= 2 * rows * columns);

  using Port = SramPort<ConvStream>;

  template <class Visit>
  void blocks(const Visit& visit) {
    if (!shape->cut_strips) {
      // Each worker owns exactly one rectangle. Both extents were
      // checked against its operand banks by the compiler.
      visit(first_row, first_col, end_row - first_row, team_channels);
      return;
    }
    if (shape->retain_words || shape->consume_words || shape->cut_strips == spatial_cut) {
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

  float* bank(unsigned seq) { return inputs + (seq & 1) * bank_words; }

  float* filter_slot(unsigned seq) {
    if (shape->staged) return sums + output_tiles * 128 - (1 + (seq & 1)) * staged_columns * depth;
    return bank(seq) + lhs_words;
  }

  // Shift the activation base after each horizontal tap. A staged
  // filter leaves both operand banks available as one large window.
  float* activation(unsigned group) {
    if (shape->halo)
      return inputs + (group % 9 / 3 * (shape->w + 1) + group % 3) * shape->channels;
    if (!shape->shift) return bank(group);
    if (shape->vertical) return inputs + (group % 9 / 3 * shape->w + group % 3) * shape->channels;
    auto* start = shape->staged ? inputs : bank(group / 3);
    return start + (group % 3) * shape->channels;
  }

  // A team owns at most 128 channels. Keep its four vectors clear of
  // the halo that extends into the otherwise idle RHS slots.
  float* parameters() { return shape->shift ? norm[0] : filter_slot(0); }

  // Use the gather's transaction ID for long padding runs. Reading
  // immutable, aligned local zeros lets NCRISC start the next request
  // without executing a store for every word. A short edge stays scalar.
  static void pad(Port& port, float* dest, unsigned count) {
    alignas(64) static constexpr float zeros[512]{};
    if (count < 512) return Image::zero_aligned(dest, count);
    while (count) {
      const unsigned n = Image::smaller(count, 512);
      port.read_local(zeros, dest, n * 4);
      dest += n;
      count -= n;
    }
  }

  template <unsigned Step>
  static void shift_rows(Port& port, float* dest, const Geometry& s, unsigned pixel, unsigned count, unsigned tap) {
    const unsigned dy = tap / 3, dx = tap % 3;
    const unsigned channels = s.channels;
    while (count) {
      const auto row = s.divisors.quotient(pixel, s.ow, s.divisors.columns);
      const auto x = pixel - row * s.ow;
      const auto batch = s.divisors.quotient(row, s.oh, s.divisors.rows);
      const auto y = (row - batch * s.oh) * Step + dy - 1;
      const auto n = Image::smaller(count, s.ow - x);
      // At stride two load the interleaved left and center taps in
      // one run. Every subsequent shift only repairs its last pixel.
      const auto span = Step == 2 && dx == 0 ? n * Step : (n - 1) * Step + 1;
      const unsigned first = dx ? span - 1 : x == 0;
      if (y >= s.h || x * Step + span + dx > s.w + 1) {
        pad(port, dest + first * channels, (span - first) * channels);
      } else {
        const unsigned source = (batch * s.h + y) * s.w + x * Step + dx - 1 + first;
        // The previous right tap at (row+1, x-2) is the current left
        // tap at (row, x). Keep the interior only when that complete
        // run belonged to this block and to the same image. Repair
        // both leading pixels, which can cross the previous row seam.
        const bool reuse = s.vertical && dy && !dx && count >= s.ow + n && row - batch * s.oh + 1 < s.oh;
        const auto end = reuse ? Image::smaller(span, x < 2 ? 2 - x : 0) : span;
        if (first < end)
          port.read(s.input + source * channels * 4, dest + first * channels, (end - first) * channels * 4);
      }
      if (!dx && !x) pad(port, dest, channels);
      pixel += n;
      dest += n * Step * channels;
      count -= n;
    }
  }

  // The left and right halo of consecutive rows share a single zero.
  // The vertical halos and final zero fit in the two operand banks.
  void halo_rows(Port& port, const Geometry& s, unsigned pixel, unsigned count, unsigned seq) {
    static_assert(((halo_seams(7) - 1) * 8 + 1) * 512 <= 2 * bank_words);
    static_assert(((halo_seams(14) - 1) * 15 + 1) * 256 <= 2 * bank_words);
    const auto first = pixel / s.w;
    const auto rows = (pixel % s.w + count + s.w - 1) / s.w;
    const auto dy = seq % 9 / 3;
    // Rotate requests across teams so the readers start on different
    // SRAM owners. The destination and the unpack order stay fixed.
    auto r = (first_col / 16) % rows;
    for (unsigned n = 0; n < rows; ++n, r = r + 1 == rows ? 0 : r + 1) {
      auto* dest = inputs + ((r + dy) * (s.w + 1) + 1) * s.channels;
      const auto source = first + r + dy - 1;
      // A shift reuses interior rows. Repair only the new bottom row
      // and the rows where the window crosses a batch boundary.
      constexpr unsigned words = 7 * 512;  // Also 14 * 256, by halo_window().
      if ((!dy && (first + r) % s.h == 0) || (dy == 2 && (first + r) % s.h == s.h - 1))
        pad(port, dest, words);
      else if (!dy || r + 1 == rows || (dy == 1 && source % s.h == s.h - 1))
        port.read(s.input + source * words * 4, dest, words * 4);
    }
  }

  // Stage all three horizontal taps at once. Each row holds a left
  // zero, fourteen input pixels and a slot that REPLAY skips. The
  // stride-two unpacker advances two pixels at a time. A staged job
  // has one block per worker. The seven-strip blocks come first,
  // aligned on a row boundary. Shorter blocks cover at most eight rows.
  void staged_rows(Port& port, const Geometry& s, unsigned pixel, unsigned count, unsigned dy) {
    static_assert(8 * 16 * 512 <= 2 * bank_words);
    const auto first = pixel / 7;
    const auto rows = (pixel % 7 + count + 6) / 7;
    // Each of eight rows needs up to 14 local zero requests or 8
    // striped reads, plus one seam, below the 8-bit counter limit.
    if (!dy)
      for (unsigned r = 0; r < rows; ++r) pad(port, inputs + 16 * r * 512, 512);
    for (unsigned r = 0; r < rows; ++r) {
      auto* dest = inputs + (16 * r + 1) * 512;
      const unsigned source = (first + r) * 2 + dy - 1;
      if (!dy && (first + r) % 7 == 0) pad(port, dest, 14 * 512);
      else port.read(s.input + source * 14 * 512 * 4, dest, 14 * 512 * 4);
    }
  }

  static unsigned sample_pixel(const Geometry& s, unsigned pixel) {
    const auto y = s.divisors.quotient(pixel, s.ow, s.divisors.columns);
    const auto batch = s.divisors.quotient(y, s.oh, s.divisors.rows);
    const auto x = pixel - y * s.ow;
    return (batch * s.h + (y - batch * s.oh) * s.sh) * s.w + x * s.sw;
  }

  // Each panel is [BHW, depth]. Bring whole 8x128 tiles directly
  // into the unpacker's buffer, preserving the original K order.
  static void gather_tiles(Port& port, float* dest, const Geometry& s, unsigned row, unsigned nr,
                           unsigned start, unsigned count, const float* sampled = nullptr) {
    const unsigned pixels = s.batch * s.h * s.w;
    for (unsigned k = start; k < start + count; k += depth) {
      const unsigned panel = s.input + k * pixels * 4;
      if (sampled) {
        const unsigned offset = k * (s.batch * s.oh * s.ow) + row * depth;
        port.copy<false>(DeviceIO::sram_base + offset * 4, dest, nr * depth * 4, sampled);
      } else if (s.sh == 1 && s.sw == 1) {
        port.read(panel + row * depth * 4, dest, nr * depth * 4);
      } else {
        for (unsigned j = 0; j < nr; ++j)
          port.read(panel + sample_pixel(s, row + j) * depth * 4, dest + j * depth, depth * 4);
      }
      for (unsigned r = nr; r % 8; ++r) Image::zero_aligned(dest + r * depth, depth);
      dest += ((nr + 7) & ~7u) * depth;
    }
  }

  // Each worker gathers at most sixteen aligned pages (128 reads).
  // Publish the dense panel only after every page owner has finished.
  void sample_input(Port& port, const Geometry& s, grid::Grid& grid) {
    const unsigned pixels = s.batch * s.oh * s.ow;
    port.select(6);
    auto* dest = filter_slot(1);
    for (unsigned page = index; page < pixels / 8 * (s.channels / depth); page += workers) {
      if (s.tiled_input) {
        const unsigned panel = page / (pixels / 8);
        gather_tiles(port, dest, s, page * 8 - panel * pixels, 8, panel * depth, depth);
      } else {
        constexpr unsigned words = 2 * depth;
        static_assert(rows * words <= lhs_words && 4 * words * sizeof(float) == DeviceIO::sram_stripe);
        for (unsigned j = 0; j < 4; ++j)
          port.read(s.input + sample_pixel(s, page * 4 + j) * words * 4, dest + j * words, words * 4);
      }
      dest += 8 * depth;
    }
    Port::wait(6);
    port.select(0);
    grid.barrier();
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
      if (s.halo || s.strided_halo) {
        for (unsigned dy = 0; dy < 3; ++dy) {
          released.wait(seq);
          port.select(lhs_id(seq));
          if (s.strided_halo) staged_rows(port, s, row, nr, dy);
          else halo_rows(port, s, row, nr, seq);
          // All three horizontal taps use the same input window.
          seq += 3;
          activations.publish(seq);
        }
        return;
      }
      for (unsigned start = 0; start < k; start += pitch) {
        // The stride-two center samples are interleaved with the
        // left samples. Their final pixel also fits before the next
        // run, so publish both without waiting for a row-end repair.
        if (s.shift && s.sw == 2 && seq % 3 == 1) {
          activations.publish(++seq);
          continue;
        }
        // The stride-two center reads only odd pixels. The
        // right tap repairs even pixels and reuses the left tap's
        // transaction ID, so it only needs the left reader to finish.
        if (s.shift && s.sw == 2 && seq % 3 == 2) released.wait(seq - 1);
        else if (s.shift && (s.vertical || s.staged || seq % 3)) released.wait(seq);
        else if (seq >= 2) released.wait(seq - 1);
        port.select(lhs_id(seq));
        auto* lhs = activation(seq);
        const unsigned count = Image::smaller(pitch, k - start);
        if (s.tiled_input) {
          gather_tiles(port, lhs, s, row, nr, start, count, s.sampled_input ? filter_slot(1) : nullptr);
          activations.publish(++seq);
          continue;
        }
        if (s.sampled_input) {
          port.copy<false>(DeviceIO::sram_base + row * pitch * 4, lhs, nr * pitch * 4, filter_slot(1));
        } else if (s.shift) {
          if (s.sw == 1) shift_rows<1>(port, lhs, s, row, nr, seq % 9);
          else shift_rows<2>(port, lhs, s, row, nr, seq % 9);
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
          Image::zero_aligned(lhs + r * s.unpack_pitch, s.shift && seq % 3 == 0 ? s.unpack_pitch : count);
        activations.publish(++seq);
      }
    });
  }

  template <unsigned Pipe>
  void compute() {
    const auto& s = *shape;
    unsigned seq = 0, group = 0, block = 0;
    if constexpr (Pipe == 0) {
      if (s.halo) filters.wait(1);
    }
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
      // A local filter and one SrcA group preserve K order across
      // slices. TRISC0 can feed the complete contiguous activation
      // group. Math and pack keep the original FP32 reduction order.
      // A tiled input changes row layout at each depth boundary.
#ifdef SONIC_BFP8_WEIGHTS
      const unsigned span = Pipe == 0 ? s.bfp_depth : depth;
#else
      const unsigned span = Pipe == 0 && local && !s.tiled_input && nc <= 64 ? s.input_pitch : depth;
#endif
      unsigned offset = 0;
      for (unsigned start = 0, slice = 0; start < k; start += span, ++slice) {
        const unsigned tiles = Image::smaller(span, k - start) / 16;
        if constexpr (Pipe == 0) {
          if (s.input_pitch != k && !offset) {
            activations.wait(group + 1);
            Port::wait(lhs_id(group));
          }
          if (!local) {
            filters.wait(seq + 1);
            Port::wait(rhs_id(seq));
          }
#ifdef SONIC_BFP8_WEIGHTS
          // Each group of 64 FP32 words occupies 17 packed words.
          const unsigned filter_offset = ((col - first_col) * k + start * nc) / 64 * 17;
#else
          const unsigned filter_offset = (col - first_col) * k + start * 16;
#endif
          const float* filter = local ? local + filter_offset : filter_slot(seq);
          // A retained row spans the complete pointwise reduction and
          // never uses an activation signal or a gather transaction.
          const float* lhs = s.consume_words ? sums + (output_tiles * 128 - s.consume_words) + (row - first_row) * k
                                             : activation(group) + offset * (s.tiled_input ? strips * 8 : 1);
          // A single column tile never advances Z to another panel.
          // Its complete K can exceed the eight-bit stride field.
          const auto pitch = s.tiled_input ? depth : s.unpack_pitch;
          // The high half carries a halo row width and initial column.
          // A zero high half selects ordinary dense rows.
          const auto x = s.halo || s.strided_halo ? row % s.ow : 0;
          const auto layout = s.halo || s.strided_halo ? pitch | (x << 16) | (s.ow << 24) : pitch;
#ifdef SONIC_BFP8_WEIGHTS
          bh_split_unpack_bfp8(lhs + x * s.unpack_pitch, filter, tiles, layout, nc, tiles * 16, strips, slice);
#else
          bh_split_unpack(lhs + x * s.unpack_pitch, filter, tiles, layout, nc, local && nc > 16 ? k : span, strips, slice);
#endif
          if (!local) consumed.publish(++seq);
          offset += span;
          if (s.input_pitch != k && (offset >= s.input_pitch || start + span >= k)) {
            released.publish(++group);
            offset = 0;
          }
        } else if constexpr (Pipe == 1) {
          bh_split_math(tiles, nc, strips, slice);
          DeviceIO::mma(strips * (nc / 16) * tiles);
        } else {
          bh_split_pack(result, start != 0, nc, strips, slice);
        }
      }
      // BatchNorm needs both the packer and the destination registers.
      // Hold the next block until TRISC0 has restored the matrix layout.
      ++block;
      if constexpr (Pipe == 0) {
        computed.wait(block);
        packed.wait(block);
        const float* params = local ? parameters() + (col - first_col) : norm[(block - 1) & 1];
#ifdef SONIC_BFP8_ACTIVATIONS
        // The next gather still reads 32-bit rows. Pack the final values
        // from Dst once, then expand the rounded groups in place.
        bh_conv_epilogue_bfp8(result, params, nc, s.relu, strips, local ? team_channels : nc);
        bh_expand_bfp8(result, result, strips * (nc / 16));
#else
        bh_conv_epilogue(result, params, nc, s.relu, strips, local ? team_channels : nc);
#endif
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
    } else if (job.channel_teams > 1 || job.retain_words || job.consume_words || job.cut_strips == spatial_cut) {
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
    if (job.sampled_input) sample_input(port, job, grid);
    if (local) {
      // With a replicated filter, stage the normalization vectors once.
      port.select(rhs_id(0));
      ConvEpilogue{parameters()}.load(port, job.mean, job.inverse, job.gain, job.bias, first_col, team_channels);
      Port::wait(rhs_id(0));
    }
    const unsigned epoch = issued.value + 1;
    issued.publish(epoch);
    // The filter is local. BRISC can initialize the shared zeros
    // while NCRISC fetches the nonoverlapping rows of image data.
    if (job.halo) {
      for (unsigned r = 0; r < halo_seams(job.w); ++r)
        Image::zero_aligned(inputs + r * (job.w + 1) * job.channels, job.channels);
      filters.publish(1);
    }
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
      if (job.tiled_output) {
        const unsigned words = col * (job.batch * job.oh * job.ow) + row * depth;
        port.copy<true>(job.output + words * 4, data, nr * depth * 4);
      } else if (nc == job.oc) port.copy<true>(out, data, nr * nc * 4);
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
          // A staged 3x3 window fills both activation banks. Limit the
          // competing filter stream to one outstanding slice while the
          // matrix and pack harts continue on the previous operands.
          const unsigned ahead = job.staged ? 1 : 2;
          if (seq >= ahead) consumed.wait(seq - ahead + 1);
          port.select(rhs_id(seq));
          // The first slice's completion covers the four normalization
          // reads as well. At most eight panels touch three pages each.
          if (start == 0)
            ConvEpilogue{norm[block & 1]}.load(port, job.mean, job.inverse, job.gain, job.bias, col, nc);
          auto* rhs = filter_slot(seq);
          const unsigned count = Image::smaller(depth, k - start);
#ifdef SONIC_BFP8_WEIGHTS
          port.read(job.weight + (col * k + start * nc) / 16 * 17, rhs, count * nc / 16 * 17);
#else
          for (unsigned j = 0; j < nc; j += 16)
            port.read(job.weight + ((col + j) * k + start * 16) * 4, rhs + j * depth, count * 64);
#endif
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
