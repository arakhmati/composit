"""Compile the warm folded model without a simulator or RISC-V toolchain."""

import os
import subprocess

from extensions.sonic import INCLUDE_DIR


def test_folded_cost():
    source = """
#define SONIC_BF16_INPUT 1
#define SONIC_BFP8_WEIGHTS 1
#define SONIC_BFP8_FOLDED 1
#include <sonic/blackhole_folded_cost.hpp>
#include <sonic/blackhole_folded_noc.hpp>
using namespace sonic::blackhole;
using namespace sonic::blackhole::folded_cost;

// All NoC1 column broadcasts run from the highest logical Y down to
// the first worker in the same team, with no overlapping intervals.
static_assert([] consteval {
    for (const unsigned teams : {1u, 2u, 4u, 8u, 16u}) {
        const FilterColumns<120> layout(teams);
        unsigned first = 0;
        for (unsigned worker = 0; worker < 120; ++worker) {
            if (!layout.copies[worker]) continue;
            if (worker + 1 - first != layout.copies[worker]) return false;
            if (worker / 10 != first / 10 || worker * teams / 120 != first * teams / 120) return false;
            first = worker + 1;
        }
        if (first != 120) return false;
    }
    return true;
}());
// The final eight workers of an eight-image 28x28 pass are idle.
static_assert(folded_peer_blocks(8, 8 * 28 * 28, 3, 1, 128, 128) == 112);
static_assert(folded_peer_blocks(16, 16 * 28 * 28, 3, 1, 128, 128) == 224);
static_assert(!FilterColumns<120>::selected(1, 69632));
static_assert(!FilterColumns<120>::push(1, 69632));
static_assert(FilterColumns<120>::push(1, 156672));
static_assert(!FilterColumns<120>::push(4, 156672));
static_assert(FilterColumns<120>::selected(4, 69632));
static_assert([] consteval {
    folded_noc::Bytes bytes;
    bytes.broadcast_filter(8, 313344);
    return bytes.noc1 == 120 * 313344 && bytes.multicast == 104 * 313344 &&
           bytes.noc1 - bytes.copies_saved == 32 * 313344;
}());

// Exercise the producer/consumer handoff independently of a model.
struct Filters {
    static constexpr int size = 8;
    struct Action {
        bool stream, local_residual;
        int replica_for;
        unsigned replica_bytes;
    };
    Action actions[size]{};
    bool skip[size]{};
    constexpr bool barrier_after(int i) const { return i != 6; }
};
constexpr auto filters = [] consteval {
    Filters plan;
    for (auto& action : plan.actions) action = {true, false, -1, folded_alternate_bytes};
    plan.skip[1] = true;
    plan.actions[3].replica_bytes++;
    plan.actions[4].replica_bytes++;
    plan.actions[5] = {false, true, 6, 0};
    return folded_filters(plan);
}();
static_assert(filters.op[0].next == 2 && filters.op[2].alternate);
static_assert(filters.op[2].next == 3 && !filters.op[3].alternate);
static_assert(filters.op[3].next == -1); // large filter cannot fit in the spare bank
static_assert(filters.op[5].next == -1 && filters.op[6].direct); // the residual already has a prefetch
static_assert(filters.op[6].next == -1); // peer reads need a producer barrier

constexpr Rates hifi2{8, 1, 48, 32, 20, 32, 128, 100, 2};
static_assert([] consteval {
    folded_noc::Traffic<1> traffic{};
    folded_noc::Bytes bytes{};
    bytes.replica(3840);
    bytes.replica(7680, 3840);
    bytes.outputs = 100;
    traffic.warm.add(bytes, 2);
    if (traffic.warm.total() != 23240 || traffic.warm.noc1 != 15360) return false;
    IssueRoofline r{};
    r.cores = 120;
    traffic.issue(r, traffic.warm.total() + 3840, hifi2);
    return r.noc_cycles == 8 && r.noc0_cycles == 4 && r.noc1_cycles == 4;
}());
static_assert(calibrated(hifi2, 2, 120));
static_assert(!calibrated(hifi2, 3, 120));
static_assert(!calibrated(hifi2, 2, 130));
static_assert(!calibrated(Rates{}, 2, 120));
static_assert(!calibrated(Rates{8, 1, 48, 16, 20, 32, 128, 100, 2}, 2, 120));

// At 14x14 the 1024 -> 256 projection can double the local output
// width. It reads half as many input panels in one pass over the batch.
constexpr Convolution narrow{3584, 1024, 64, 64, 0, 1, 1, 2, 0, 69632, false, true, false};
constexpr Convolution wide{4096, 1024, 128, 128, 0, 1, 1, 1, 0, 139264, false, true, false};
static_assert(wide.cycles() < narrow.cycles());
static_assert(wide.cycles() > 20000 && wide.cycles() < 26000);
static_assert(narrow.cycles() > 28000 && narrow.cycles() < 36000);
static_assert([] consteval {
    auto partial = wide;
    partial.partial_tiles = 8;
    return partial.cycles() > wide.cycles();
}());

// The next filter can fit under a long residual but extends a short one.
static_assert(residual(840, 34816, 4) == residual(840, 0, 0));
static_assert(residual(216, 139264, 2) > residual(216, 69632, 4));
static_assert(seed_cycles(156672, 10) > seed_cycles(69632, 10));
static_assert(classifier(256, 2048, 1000, 2) < 17000);
static_assert(classifier(256, 2048, 1000, 2) > classifier(128, 2048, 1000, 1));

// A 3x3 convolution in the 14x14 stage. The issue floor
// remains two cycles per MMA when dispatch uses a single-face MOP.
constexpr Convolution spatial{8064, 256, 64, 64, 48, 9, 1, 1, 52, 156672, false, true, false};
static_assert(spatial.cycles() >= 2 * spatial.peak_mma);
static_assert(spatial.cycles() < 42000);
static_assert(spatial.cycles(Profile::pipeline) >= 2 * spatial.peak_mma);
static_assert(spatial.cycles(Profile::pipeline) < spatial.cycles());
static_assert(wide.cycles(Profile::pipeline) < narrow.cycles(Profile::pipeline));
static_assert([] consteval {
    auto ready = spatial;
    ready.prepared = true;
    auto producer = wide;
    producer.handoff_chunks = ready.source_chunks;
    const auto profile = Profile::pipeline;
    return ready.cycles(profile) >= 2 * ready.peak_mma && ready.cycles(profile) < spatial.cycles(profile) &&
           producer.cycles(profile) > wide.cycles(profile) &&
           ready.cycles(profile) + producer.cycles(profile) < spatial.cycles(profile) + wide.cycles(profile);
}());
static_assert(residual(112, 139264, 8, Profile::pipeline) == 4240);
static_assert(seed_cycles(69632, 10, Profile::pipeline) == 2206);
static_assert(classifier(256, 2048, 1000, 2, Profile::pipeline) == 10807);

// The packed stream shares one 8x16 input between two column blocks.
// Local sampling sends only the chosen pixels. Shared chunks omit padding bytes.
using folded_noc::Stream;
constexpr auto row = Stream{16,56,56,64,56,1,1,256,128,1,false}.traffic();
constexpr auto sample = Stream{16,56,56,256,28,1,2,128,128,4,false}.traffic();
static_assert(row.activations == 16 * 56 * 56 * 64 / 128 * 144);
static_assert(row.outputs == 0 && row.biases == 120 * 2 * 144);
static_assert(!sample.outputs);
constexpr auto local = Stream{16,56,56,256,56,1,1,64,64,1,false}.traffic();
static_assert(!local.activations && local.outputs == row.activations);
constexpr auto tiny = Stream{8,56,56,256,56,1,1,64,64,1,false}.traffic();
static_assert(tiny.activations == 2 * row.activations && tiny.outputs == row.activations / 2);
static_assert(sample.assembly == 3608576 && sample.sync == 2 * folded_noc::barrier);
static_assert(Stream{16,28,28,512,14,1,2,128,128,8,false}.traffic().assembly == 1803264);
static_assert(Stream{16,14,14,1024,7,1,2,128,128,16,false}.traffic().assembly == 3622464);

// A direct block must be readable at the same offset that the
// producer packed. Check every owner and each uneven team boundary.
static_assert([] consteval {
    for (const auto layout : {ResidualLayout(16 * 56 * 56, 256), ResidualLayout(16 * 28 * 28, 512)}) {
        for (unsigned team = 0; team < layout.teams; ++team) {
            unsigned block = 0;
            for (unsigned rank = 0; rank < layout.members; ++rank) {
                const auto owner = team * layout.members + rank;
                const auto count = layout.owned(owner);
                for (unsigned at = 0; at < count; at += 8 * layout.panels, ++block) {
                    const auto first = layout.locate(block, team * layout.panels);
                    const auto last = layout.locate(block, (team + 1) * layout.panels - 1);
                    if (first.owner != owner || last.owner != owner || first.chunk != at ||
                        last.chunk + 8 != at + layout.panels * 8) return false;
                }
            }
            if (block != layout.blocks) return false;
        }
    }
    return true;
}());

// BF16 spatial windows include padded edge rows. The paired stem reads
// each input once, then exchanges RGB halos and max-pooling halos.
constexpr auto down = Stream{16,56,56,128,28,3,2,128,128,1,false}.traffic();
static_assert(down.assembly == 13082176 && down.gathers == 19721216);
static_assert(down.sync == 2 * folded_noc::barrier);
// The two single-team windows split at complete output rows.
static_assert(BfpHalo::Stripe<56>::aligned() && BfpHalo::Stripe<28>::aligned());
static_assert(BfpHalo::Stripe<56>::payload() == 8146944);
static_assert(BfpHalo::Stripe<28>::payload() == 4939776);
static_assert(BfpHalo::Stripe<28>::owner(415) == 103 && BfpHalo::Stripe<28>::owner(416) == 104);
static_assert(BfpHalo::Stripe<56>::owner(447) == 55 && BfpHalo::Stripe<56>::owner(448) == 56);
static_assert(folded_handoff(16, 1, 1, true) && folded_prepared(16, 3));
static_assert(!folded_handoff(8, 1, 1, true) && !folded_prepared(8, 3));
static_assert(!folded_handoff(16, 1, 2, false) && !folded_handoff(16, 1, 1, false));
static_assert([] consteval {
    auto producer = Stream{16,56,56,256,56,1,1,128,128,1,false}.traffic();
    auto consumer = down;
    folded_noc::handoff(producer, consumer);
    return !producer.outputs && producer.assembly == 13082176 && !consumer.assembly &&
           consumer.sync == folded_noc::barrier && consumer.gathers == 19721216;
}());
static_assert([] consteval {
    // The shared zero row and column separate images in a panel.
    const BfpHalo halo(BfpHalo::Destination{7, 7, 16, 512}, 120);
    for (unsigned i = 0; i < 16 * 7 * 7; ++i) {
        const auto [x, y, pos] = halo.locate(i);
        if (x != i % 7 || y != i / 7 % 7 || pos != i / 49 * 64 + (y + 1) * 8 + x + 1) return false;
    }
    return true;
}());
static_assert([] consteval {
    for (unsigned count : {0u, 1u, 8u, 17u, 216u, 422u}) {
        for (unsigned index : {0u, 1u}) {
            const auto a = BfpHalo::half(count, index, index);
            const auto b = BfpHalo::half(count, index, 1 - index);
            if (a.first || a.last % 8 || a.last != b.first || b.last != count || b.first > count) return false;
        }
    }
    return true;
}());
static_assert([] consteval {
    folded_noc::Bytes stem, pool;
    folded_noc::stem(stem, pool, 16);
    return stem.total() == 7868912 && pool.total() == 8130232;
}());

"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )
