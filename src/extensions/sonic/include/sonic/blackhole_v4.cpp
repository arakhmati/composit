// Freestanding BRISC program for DeepSeek-V4-Pro layer 0, prefill and decode.
// All linear projections run through the Tensix matrix unit. BRISC handles
// normalization, nonlinearities, reduction and dispatch to the projections.
#include "blackhole_pipeline.hpp"
#include "blackhole_v4_cost.hpp"
#include "blackhole_cache.hpp"

namespace sonic::blackhole {
constexpr unsigned hidden = 7168, intermediate = 3072, experts = 384;
constexpr unsigned streams = 4 * hidden, heads = 128, head_dim = 512;
constexpr unsigned groups = 16, q_rank = 1536, o_rank = 1024;
constexpr unsigned banks = sizeof(dram_coords) / sizeof(unsigned), bank_limit = 0xff000000;
constexpr unsigned matrix_bytes = hidden * intermediate * 4;
constexpr unsigned expert_bytes = matrix_bytes * 3;
constexpr unsigned expert_stride = expert_bytes / banks;
constexpr unsigned weights_base = 0xc0000000;
constexpr unsigned expert_base = 0x10000;
constexpr unsigned memory_base = 0x10000;
constexpr unsigned done = memory_base - 4;
static_assert(expert_base % noc::max_transfer == 0 && weights_base % noc::max_transfer == 0);

// Reserve fixed addresses for all experts below the dense region. Search
// the Blackhole topologies shipped by ttsim, accounting for every bank.
consteval unsigned minimum_chips() {
  constexpr unsigned configurations[] = {1, 2, 4, 32};
  for (auto count : configurations) {
    if (experts % count == 0 && experts / count <= (weights_base - expert_base) / expert_stride) return count;
  }
  return 0;
}
constexpr unsigned chips = minimum_chips();
static_assert(chips, "No supported Blackhole topology fits the routed experts");
constexpr unsigned per_chip = experts / chips;
static_assert(heads % groups == 0 && groups % chips == 0, "Each chip must own whole attention groups");
constexpr unsigned heads_per_chip = heads / chips, groups_per_chip = groups / chips;
constexpr unsigned group_width = (heads / groups) * head_dim;
constexpr unsigned all_chips = (1u << chips) - 1;

// A physical Tensix tile holds eight token rows. An incomplete batch
// stores only real residuals, KV entries and network payloads. A single
// row retains the broadcast matvec path without any DRAM spill.
constexpr unsigned batch_size = 8;
#ifdef SONIC_GALAXY
constexpr unsigned cores = 130;
#else
constexpr unsigned cores = 120;
#endif

namespace plans {
using Plan = ProjectionPlan<cores, batch_size>;
constexpr auto query = Plan::pair(hidden, q_rank, head_dim);
constexpr Plan q_a = query.producer, kv = query.consumer;
constexpr Plan q_b(q_rank, heads_per_chip * head_dim);
constexpr Plan o_a(group_width, o_rank);
constexpr Plan o_b(groups_per_chip * o_rank, hidden);
constexpr Plan router(hidden, experts);
constexpr auto expert = Plan::pair(hidden, intermediate, intermediate);
constexpr Plan gate = expert.producer, up = expert.consumer;
constexpr Plan down(intermediate, hidden);
constexpr Plan mhc(streams, 32);
}  // namespace plans

// Lay out the same address interval in every bank. The packed FP32
// matrix consists of N/16 consecutive strips, each with its entire K.
// A bank boundary always falls between complete 16 KiB NoC reads.
struct Matrix {
  unsigned offset, k, n, workers;
  bool resident;
  constexpr unsigned stripe() const { return k * n * sizeof(float) / banks; }
  constexpr Matrix next(unsigned index) const {
    // The final routed slot and every dense allocation are checked at
    // compile time before narrowing a DRAM address to 32 bits.
    if consteval {
      if (offset + 1ull * index * stripe() > bank_limit) __builtin_trap();
    }
    return {offset + index * stripe(), k, n, workers, resident};
  }
};

template <const plans::Plan& plan>
constexpr Matrix matrix(unsigned offset) {
  constexpr unsigned K = plan.k, N = plan.n;
  static_assert(noc::max_transfer == 16384 && K && N && K % 256 == 0 && N % 16 == 0);
  static_assert(4ull * K * N <= bank_limit && 4ull * K * N % (banks * noc::max_transfer) == 0);
  return {offset, K, N, plan.selected.workers, plan.resident};
}

// q_b partitions output columns by head. o_a keeps whole groups local,
// and o_b partitions input rows so only the hidden-width sum crosses chips.
constexpr auto q_a = matrix<plans::q_a>(weights_base);
constexpr auto q_b = matrix<plans::q_b>(q_a.next(1).offset);
constexpr auto kv = matrix<plans::kv>(q_b.next(1).offset);
constexpr auto o_a = matrix<plans::o_a>(kv.next(1).offset);
constexpr auto o_b = matrix<plans::o_b>(o_a.next(groups_per_chip).offset);
constexpr auto router = matrix<plans::router>(o_b.next(1).offset);
constexpr auto shared = matrix<plans::gate>(router.next(1).offset);
constexpr auto attn_fn = matrix<plans::mhc>(shared.next(3).offset), ffn_fn = attn_fn.next(1);
constexpr auto compress_kv = matrix<plans::kv>(ffn_fn.next(1).offset), compress_gate = compress_kv.next(1);
// Raw bias rows and the cache remain local to bank 2.
constexpr auto compress_bias_offset = compress_gate.next(1).offset;
static_assert(cache::bank < banks && head_dim == cache::width);
static_assert(compress_bias_offset >= weights_base &&
              compress_bias_offset + 4ull * cache::window * head_dim <= cache::base,
              "Dense projection overlaps the KV cache");

constexpr Matrix expert(unsigned id) {
  return matrix<plans::gate>(expert_base + (id % per_chip) * expert_stride);
}
static_assert(expert(per_chip - 1).next(3).offset <= weights_base);
static_assert(expert_stride == 3 * shared.stripe());

// Stock Blackhole x4 has no direct 0 -> 2 link. The order is topological:
// dispatch from the root outwards, then reduce over the same ports in reverse.
static_assert(chips == 4);
using pipeline::Edge;
#ifdef SONIC_GALAXY
// The smallest complete sharded layer also fits the first four adjacent
// chips of a Galaxy. Their physical port numbers differ from QuietBox.
[[gnu::section(".routes"), gnu::used]] constexpr Edge routes[] = {
    pipeline::galaxy[0], pipeline::galaxy[1], pipeline::galaxy[2]};
#else
[[gnu::section(".routes"), gnu::used]] constexpr Edge routes[] = {
    pipeline::quietbox[0], pipeline::quietbox[1], {0, 2, 3, 5}};
#endif

// Each phase uses each port once per direction. Check the launch order and
// counter capacity at compile time so the firmware never waits on itself.
constexpr unsigned max_links = 2;
consteval bool valid_tree() {
  unsigned ports[chips]{}, degree[chips]{};
  unsigned reached = 1;
  auto reserve = [&](unsigned chip, unsigned port) {
    if (port >= 12 || (ports[chip] & (1u << port))) return false;
    ports[chip] |= 1u << port;
    return ++degree[chip] <= max_links;
  };
  for (auto [parent, tx, child, rx] : routes) {
    if (parent >= chips || child >= chips || !(reached & (1u << parent)) || (reached & (1u << child))) return false;
    if (!reserve(parent, tx) || !reserve(child, rx)) return false;
    reached |= 1u << child;
  }
  return reached == all_chips;
}
static_assert(valid_tree());

static_assert(cache::base + 1ull * cache::max_requests * sizeof(cache::Slot) <= bank_limit);

struct Token {
  unsigned ids[6], slot, position;
  bool completes_group() const { return (position + 1) % cache::window == 0; }
};
static_assert(sizeof(Token) == 32);

// Each packet reserves room for a variable-length trailer (padding + ticket).
struct alignas(64) Context {
  float data[batch_size * (q_rank + 2 * head_dim)];
  unsigned trailer[4];
  float* latent(unsigned row) { return data + row * (q_rank + head_dim); }
  float* key(unsigned row) { return latent(row) + q_rank; }
  float* group(unsigned rows, unsigned index) {
    return data + rows * (q_rank + head_dim) + index * head_dim;
  }
};
struct alignas(64) Dispatch {
  struct Row {
    float input[hidden], scores[6];
  } rows[batch_size];
  unsigned trailer[4];
};
struct alignas(64) Partial {
  float values[batch_size][hidden];
  unsigned trailer[4];
};

struct Preparation {
  float normalized[batch_size * streams], projected[batch_size * 32];
};
struct Heads {
  Context context;
  float queries[batch_size * heads_per_chip * head_dim];
  union {
    struct {
      float hidden_rows[batch_size * hidden], latent[batch_size * q_rank];
      float keys[batch_size * head_dim], values[batch_size * head_dim], gates[batch_size * head_dim];
      cache::Compressor compressor;
    } input;
    struct {
      float row[heads_per_chip * head_dim];
      cache::Attention<heads_per_chip> attention;
    } attend;
    struct {
      float grouped[batch_size * groups_per_chip * o_rank], projected[batch_size * hidden];
    } output;
  };
};
struct Experts {
  Partial partial;
  // Pack the expert input once per chip. The reduction reuses that
  // space after the last local expert has consumed it.
  union {
    float input[batch_size * hidden];
    Partial scratch;
  };
  float projected[batch_size * hidden], gate[batch_size * intermediate], up[batch_size * intermediate];
};

// The controller streams through its residual array. Each active row of a
// multirow batch lives in the same array on a different projection worker.
constexpr unsigned residual_first_core = 1;
static_assert(residual_first_core + batch_size <= cores);

// Persistent parameters and gates survive all three phases. The large
// temporary banks share L1 only across disjoint sublayer lifetimes.
struct alignas(64) Memory {
  unsigned phase, count, generation, compression;
  Token tokens[batch_size];
  float compress_norm[head_dim];
  float attn_base[24], attn_scale[3], ffn_base[24], ffn_scale[3];
  float attn_norm[hidden], ffn_norm[hidden], q_norm[q_rank], kv_norm[head_dim], sinks[heads_per_chip];
  float gates[batch_size][20];
  alignas(64) float residual[streams];
  alignas(64) float panel[4096];
  union {
    Dispatch dispatch;
    Partial branch;
  };
  union alignas(64) {
    Preparation prep;
    Heads heads;
    Experts moe;
    struct {
      float input[batch_size * hidden], logits[batch_size * experts];
    } router;
  };

  grid::Grid grid;
  Projection<cores> projection;

  unsigned lanes() const { return count == 1 ? 1 : batch_size; }
};
static_assert(memory_base + sizeof(Memory) <= 1536 * 1024 - 16384);

// Read by the host from the ELF. The exact same offsets drive device code.
struct Entry {
  char name[24];
  unsigned value;
};
#define FIELD(name) {#name, memory_base + __builtin_offsetof(Memory, name)}
#define MATRIX(name) {#name "_offset", name.offset}, {#name "_stripe", name.stripe()}
// The host extracts .layout separately and never installs it in L1. Cycle
// estimates can exceed 32 bits when callers override the default rates.
#define CYCLES(key, value) {key, unsigned(value)}, {key "+", unsigned((value) >> 32)}
#define MODE(key, base, cost) \
    CYCLES(key "base", base.estimated_cycles), CYCLES(key "cycles", cost.estimated_cycles), \
    {key "noc", cost.noc_bytes}, {key "busy", cost.busiest_noc_bytes}, {key "sync", cost.sync_events}, \
    CYCLES(key "noc_cycles", cost.noc_cycles), CYCLES(key "sync_cycles", cost.sync_cycles)
#define PROJECTION(name) \
    {#name ".k", plans::name.k}, {#name ".n", plans::name.n}, {#name ".resident", plans::name.resident}, \
    {#name ".baseline_workers", plans::name.baseline.workers}, {#name ".workers", plans::name.selected.workers}, \
    {#name ".mma", plans::name.selected.single.mma}, {#name ".max_mma", plans::name.selected.single.max_mma_per_core}, \
    {#name ".dram", plans::name.selected.single.dram_read_bytes}, \
    {#name ".bank", plans::name.selected.single.busiest_bank_bytes}, \
    CYCLES(#name ".compute_cycles", plans::name.selected.single.compute_cycles), \
    CYCLES(#name ".dram_cycles", plans::name.selected.single.dram_cycles), \
    MODE(#name ".s.", plans::name.baseline.single, plans::name.selected.single), \
    MODE(#name ".b.", plans::name.baseline.batch, plans::name.selected.batch)
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {
    {"chips", chips}, {"per_chip", per_chip}, {"done", done}, {"l1_bytes", memory_base + sizeof(Memory) + 16384},
    {"max_requests", cache::max_requests}, {"max_length", cache::max_length}, {"window", cache::window},
    {"cache_bank", cache::bank}, {"cache_base", cache::base}, {"slot_bytes", sizeof(cache::Slot)},
    MATRIX(compress_kv), MATRIX(compress_gate), FIELD(compress_norm),
    {"compress_bias", cache::bank}, {"compress_bias_offset", compress_bias_offset},
    {"heads_per_chip", heads_per_chip}, {"groups_per_chip", groups_per_chip},
    {"expert_base", expert_base}, {"expert_bytes", expert_bytes}, {"expert_stride", expert_stride}, {"banks", banks},
    {"cores", cores}, {"grid_address", memory_base + __builtin_offsetof(Memory, grid)},
    {"batch_size", batch_size}, {"residual_first_core", residual_first_core},
    FIELD(phase), FIELD(count), FIELD(tokens), FIELD(residual), FIELD(dispatch),
    {"partial", memory_base + __builtin_offsetof(Memory, moe.partial)},
    {"scratch", memory_base + __builtin_offsetof(Memory, moe.scratch)},
    FIELD(attn_norm), FIELD(attn_base), FIELD(attn_scale), FIELD(ffn_norm), FIELD(ffn_base), FIELD(ffn_scale),
    FIELD(q_norm), FIELD(kv_norm), FIELD(sinks), MATRIX(q_a), MATRIX(q_b), MATRIX(kv), MATRIX(o_a),
    MATRIX(o_b), MATRIX(router), MATRIX(attn_fn), MATRIX(ffn_fn), MATRIX(shared),
    PROJECTION(q_a), PROJECTION(q_b), PROJECTION(kv), PROJECTION(o_a), PROJECTION(o_b),
    PROJECTION(router), PROJECTION(gate), PROJECTION(up), PROJECTION(down), PROJECTION(mhc)};
#undef PROJECTION
#undef MODE
#undef CYCLES
#undef FIELD
#undef MATRIX

#ifdef SONIC_PROFILE
static_assert(banks == Profile::banks && max_links == Profile::max_links);
#endif

// A slot is addressed directly by BRISC. The host never moves cache entries.
// Reusing a slot at position zero makes the previous request's rows invisible.
struct Storage {
  unsigned base;
  void mma(unsigned count) {
#ifdef SONIC_PROFILE
    auto& p = *reinterpret_cast<volatile Profile*>(0x40);
    p.mma = p.mma + count;
#endif
  }
  template <bool write>
  static void copy(unsigned address, void* data, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += noc::max_transfer) {
      const unsigned size = bytes - i < noc::max_transfer ? bytes - i : noc::max_transfer;
      noc::transfer<write>(dram_coord(cache::bank), reinterpret_cast<unsigned>(data) + i, address + i, size);
#ifdef SONIC_PROFILE
      auto& p = *reinterpret_cast<volatile Profile*>(0x40);
      auto& requests = write ? p.dram_writes : p.dram_reads;
      auto& count = write ? p.dram_write_bytes_per_bank[cache::bank] : p.dram_read_bytes_per_bank[cache::bank];
      requests = requests + 1;
      count = count + size;
#endif
    }
  }
  void read(unsigned offset, void* data, unsigned bytes) { copy<false>(base + offset, data, bytes); }
  void write(unsigned offset, void* data, unsigned bytes) { copy<true>(base + offset, data, bytes); }
};

inline void project(Memory& s, const float* x, Matrix w, float* y) {
  // A zero count also supports a controller-only launch without a grid.
  s.projection.run(s.grid.count ? s.grid.count : 1, s.lanes(), x, w, y, s.panel);
}

// Packed matrices are [columns / 16, lanes, 16]. Keep intermediate
// projections in that layout until a per-token operation needs a row.
inline void pack(float* matrix, unsigned lanes, unsigned row, const float* data, unsigned width) {
  for (unsigned i = 0; i < width; i += 16)
    for (unsigned j = 0; j < 16; ++j) matrix[i * lanes + row * 16 + j] = data[i + j];
}

inline void unpack(const float* matrix, unsigned lanes, unsigned row, float* data, unsigned width) {
  for (unsigned i = 0; i < width; i += 16)
    for (unsigned j = 0; j < 16; ++j) data[i + j] = matrix[i * lanes + row * 16 + j];
}

// Clear unused lanes before the first projection of each chain. Partial
// tiles must never interpret stale L1 data as floating-point operands.
inline void pad(const Memory& s, float* matrix, unsigned width) {
  if (s.count == s.lanes()) return;
  for (unsigned i = 0; i < width; i += 16)
    for (unsigned j = 16 * s.count; j < 16 * batch_size; ++j) matrix[i * batch_size + j] = 0;
}

inline void pack_hidden(Memory& s, float* matrix) {
  pad(s, matrix, hidden);
  for (unsigned row = 0; row < s.count; ++row)
    pack(matrix, s.lanes(), row, s.dispatch.rows[row].input, hidden);
}

template <bool write>
inline void residual(Memory& s, unsigned row) {
  // Activation and panel storage are disjoint from every worker's residual
  // array. The SRAM persists across projections and their BRISC resets.
  if (s.count > 1)
    Projection<cores>::copy<write>(reinterpret_cast<unsigned>(s.residual), sizeof(s.residual),
                                  residual_first_core + row);
}

// Prepare all rows together, streaming the four residual vectors of one
// token at a time. The two small mHC matrices also use shared weight reads.
void prepare(Memory& s, bool ffn) {
  for (unsigned row = 0; row < s.count; ++row) {
    residual<false>(s, row);
    if (ffn) {
      expand(s.residual, s.branch.values[row], s.gates[row]);
      residual<true>(s, row);
    }
    if (s.count == 1) {
      for (unsigned j = 0; j < streams; ++j) s.prep.normalized[j] = s.residual[j];
      normalize(s.prep.normalized, streams);
    } else {
      normalize(s.residual, streams);
      pack(s.prep.normalized, s.lanes(), row, s.residual, streams);
    }
  }
  pad(s, s.prep.normalized, streams);
  project(s, s.prep.normalized, ffn ? ffn_fn : attn_fn, s.prep.projected);
  for (unsigned row = 0; row < s.count; ++row) {
    residual<false>(s, row);
    float projected[32];
    unpack(s.prep.projected, s.lanes(), row, projected, 32);
    auto* input = s.dispatch.rows[row].input;
    collapse(s.residual, projected, ffn ? s.ffn_base : s.attn_base, ffn ? s.ffn_scale : s.attn_scale,
             s.gates[row], input);
    normalize(input, hidden, ffn ? s.ffn_norm : s.attn_norm);
  }
}

using ethernet::Mailbox;

template <bool send, Mailbox slot, class Packet>
void exchange(Memory& s, unsigned port, Packet& packet, unsigned payload) {
  ethernet::exchange<send, slot>(port, packet, payload, s.generation);
#ifdef SONIC_PROFILE
  auto& links = reinterpret_cast<volatile Profile*>(0x40)->links;
  if constexpr (send) {
    auto& link = links[links[0].tx != 0];
    link.tx = port + 1;
    link.payload = payload;
    link.bytes = ethernet::packet_bytes(payload);
  } else {
    links[links[0].rx != 0].rx = port + 1;
  }
#endif
}

template <Mailbox slot, class Packet>
void broadcast(Memory& s, unsigned chip, unsigned active, Packet& packet, unsigned payload) {
  for (const auto edge : routes) {
    if (!(active & (1u << edge.child))) continue;
    if (chip == edge.parent) exchange<true, slot>(s, edge.parent_port, packet, payload);
    if (chip == edge.child) exchange<false, slot>(s, edge.child_port, packet, payload);
  }
}

template <Mailbox slot>
void reduce(Memory& s, unsigned chip, unsigned active, Partial& total) {
  const unsigned bytes = s.count * hidden * sizeof(float);
  for (unsigned i = chips - 1; i-- > 0;) {
    const auto edge = routes[i];
    if (!(active & (1u << edge.child))) continue;
    if (chip == edge.child) exchange<true, slot>(s, edge.child_port, total, bytes);
    if (chip == edge.parent) {
      exchange<false, slot>(s, edge.parent_port, s.moe.scratch, bytes);
      for (unsigned row = 0; row < s.count; ++row)
        for (unsigned j = 0; j < hidden; ++j) total.values[row][j] += s.moe.scratch.values[row][j];
    }
  }
}

inline Storage storage_for(const Token& token) {
  return Storage{cache::base + token.slot * sizeof(cache::Slot)};
}

void attention_input(Memory& s) {
  prepare(s, false);
  auto& input = s.heads.input;
  auto& context = s.heads.context;
  pack_hidden(s, input.hidden_rows);
  project(s, input.hidden_rows, q_a, input.latent);
  // All following projections read the same immutable activation, and
  // their worker sets are subsets of the query projection's worker set.
  project(s, input.hidden_rows, kv, input.keys);
  if (s.compression) {
    project(s, input.hidden_rows, compress_kv, input.values);
    project(s, input.hidden_rows, compress_gate, input.gates);
  }
  unsigned groups_ready = 0;
  for (unsigned row = 0; row < s.count; ++row) {
    const auto& token = s.tokens[row];
    unpack(input.latent, s.lanes(), row, context.latent(row), q_rank);
    normalize(context.latent(row), q_rank, s.q_norm);
    unpack(input.keys, s.lanes(), row, context.key(row), head_dim);
    normalize(context.key(row), head_dim, s.kv_norm);
    Rotary(token.position).apply(context.key(row));
    if (s.compression) {
      auto storage = storage_for(token);
      auto& pool = input.compressor;
      unpack(input.values, s.lanes(), row, pool.value, head_dim);
      unpack(input.gates, s.lanes(), row, pool.gate, head_dim);
      Storage::copy<false>(compress_bias_offset + token.position % cache::window * cache::row_bytes,
                           s.panel, cache::row_bytes);
      pool.append(storage, token.position, s.panel);
      if (token.completes_group()) pool.finish(context.group(s.count, groups_ready++), s.compress_norm, token.position);
    }
  }
}

void run_heads(Memory& s, unsigned chip) {
  if (chip == 0) attention_input(s);
  auto& heads = s.heads;
  auto& context = heads.context;
  unsigned completed = 0;
  for (unsigned i = 0; i < s.count; ++i) completed += s.tokens[i].completes_group();
  const unsigned payload = (s.count * (q_rank + head_dim) + completed * head_dim) * sizeof(float);
  broadcast<Mailbox::attention_input>(s, chip, all_chips, context, payload);
  for (unsigned row = 0; row < s.count; ++row)
    pack(heads.input.latent, s.lanes(), row, context.latent(row), q_rank);
  pad(s, heads.input.latent, q_rank);
  project(s, heads.input.latent, q_b, heads.queries);

  // Commit one KV row just before its attention. A later position in the
  // same batch must not evict a key still needed by an earlier position.
  unsigned group = 0;
  for (unsigned row = 0; row < s.count; ++row) {
    const auto& token = s.tokens[row];
    const unsigned pos = token.position;
    auto storage = storage_for(token);
    if (s.generation != 0) {
      storage.write(cache::ring + pos % cache::window * cache::row_bytes, context.key(row), cache::row_bytes);
      if (token.completes_group())
        storage.write(cache::compressed + pos / cache::window * cache::row_bytes,
                      context.group(s.count, group++), cache::row_bytes);
    }
    auto* q = heads.attend.row;
    unpack(heads.queries, s.lanes(), row, q, heads_per_chip * head_dim);
    if (pos == 0) attend(q, context.key(row), s.sinks);
    else heads.attend.attention.run(storage, pos, q, s.sinks);
    pack(heads.queries, s.lanes(), row, q, heads_per_chip * head_dim);
  }
  auto& out = heads.output;
  for (unsigned i = 0; i < groups_per_chip; ++i)
    project(s, heads.queries + i * group_width * s.lanes(), o_a.next(i), out.grouped + i * o_rank * s.lanes());
  project(s, out.grouped, o_b, out.projected);
  for (unsigned row = 0; row < s.count; ++row)
    unpack(out.projected, s.lanes(), row, s.branch.values[row], hidden);
  reduce<Mailbox::attention_sum>(s, chip, all_chips, s.branch);
}

void attention_and_router(Memory& s, unsigned chip) {
  run_heads(s, chip);
  if (chip != 0) return;
  prepare(s, true);
  pack_hidden(s, s.router.input);
  project(s, s.router.input, router, s.router.logits);
  for (unsigned row = 0; row < s.count; ++row) {
    float logits[experts];
    unpack(s.router.logits, s.lanes(), row, logits, experts);
    auto& scores = s.dispatch.rows[row].scores;
    float sum = 0;
    for (unsigned i = 0; i < 6; ++i) sum += scores[i] = sqrt_softplus(logits[s.tokens[row].ids[i]]);
    const float factor = 2.5f * reciprocal(sum + 1.e-20f);
    for (auto& score : scores) score *= factor;
  }
}

// Run the shared expert once and each distinct selected expert once.
// Rows stay in their original lanes. Only the rows selecting this expert
// consume its output, with their own router weight.
void swiglu(Memory& s, unsigned id) {
  auto& work = s.moe;
  const Matrix gate = id == experts ? shared : expert(id);
  unsigned selected[batch_size];
  for (unsigned row = 0; row < s.count; ++row) {
    unsigned i = 0;
    if (id != experts)
      while (i < 6 && s.tokens[row].ids[i] != id) ++i;
    selected[row] = i;
  }
  project(s, work.input, gate, work.gate);
  project(s, work.input, matrix<plans::up>(gate.next(1).offset), work.up);
  for (unsigned row = 0; row < s.count; ++row) {
    if (selected[row] == 6) continue;
    for (unsigned i = row * 16; i < intermediate * s.lanes(); i += s.lanes() * 16) {
      for (unsigned j = i; j < i + 16; ++j) {
        const float g = work.gate[j] > 10 ? 10 : work.gate[j];
        const float u = work.up[j] > 10 ? 10 : work.up[j] < -10 ? -10 : work.up[j];
        work.gate[j] = g * sigmoid(g) * u;
      }
    }
  }
  project(s, work.gate, matrix<plans::down>(gate.next(2).offset), work.projected);
  for (unsigned row = 0; row < s.count; ++row) {
    if (selected[row] == 6) continue;
    const float weight = id == experts ? 1.f : s.dispatch.rows[row].scores[selected[row]];
    for (unsigned i = 0; i < hidden; i += 16)
      for (unsigned j = 0; j < 16; ++j)
        work.partial.values[row][i + j] += weight * work.projected[i * s.lanes() + row * 16 + j];
  }
}

void run_experts(Memory& s, unsigned chip) {
  unsigned active = 1;
  unsigned seen[(per_chip + 31) / 32]{};
  for (unsigned row = 0; row < s.count; ++row) {
    for (unsigned id : s.tokens[row].ids) {
      const unsigned owner = id / per_chip;
      active |= 1u << owner;
      const unsigned index = id % per_chip, bit = 1u << (index % 32);
      if (owner == chip) seen[index / 32] |= bit;
    }
  }
  for (unsigned i = chips - 1; i-- > 0;) {
    const auto edge = routes[i];
    if (active & (1u << edge.child)) active |= 1u << edge.parent;
  }
  if (!(active & (1u << chip))) return;
  broadcast<Mailbox::expert_input>(s, chip, active, s.dispatch, s.count * sizeof(Dispatch::Row));
  for (unsigned row = 0; row < s.count; ++row)
    for (auto& value : s.moe.partial.values[row]) value = 0;
  pack_hidden(s, s.moe.input);
  if (chip == 0) swiglu(s, experts);
  // Use a fixed accumulation order independent of the other requests.
  for (unsigned i = 0; i < per_chip; ++i)
    if (seen[i / 32] & (1u << (i % 32))) swiglu(s, chip * per_chip + i);
  reduce<Mailbox::expert_sum>(s, chip, active, s.moe.partial);
}

extern "C" void block() {
  auto& s = *reinterpret_cast<Memory*>(memory_base);
  if (s.grid.index) return s.projection.worker(s.grid.index, s.panel);
  if (s.phase < chips) {
    attention_and_router(s, s.phase);
  } else if (s.phase < 2 * chips) {
    run_experts(s, s.phase - chips);
  } else {
    for (unsigned row = 0; row < s.count; ++row) {
      residual<false>(s, row);
      expand(s.residual, s.moe.partial.values[row], s.gates[row]);
      residual<true>(s, row);
    }
  }
  *reinterpret_cast<volatile unsigned*>(done) = 1;
}
}  // namespace sonic::blackhole
