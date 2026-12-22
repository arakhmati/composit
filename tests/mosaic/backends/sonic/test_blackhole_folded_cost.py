"""Compile the warm folded model without a simulator or RISC-V toolchain."""

import os
import subprocess

from extensions.sonic import INCLUDE_DIR


def test_folded_cost():
    source = """
#include <sonic/blackhole_folded_cost.hpp>
using namespace sonic::blackhole;
using namespace sonic::blackhole::folded_cost;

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
static_assert(filters.op[5].next == -1); // the residual already has a prefetch
static_assert(filters.op[6].next == -1); // peer reads need a producer barrier

constexpr Rates hifi2{8, 1, 48, 32, 20, 32, 128, 100, 2};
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
static_assert(residual(112, 139264, 8, Profile::pipeline) == 4740);
static_assert(seed_cycles(69632, 10, Profile::pipeline) == 2206);
static_assert(classifier(256, 2048, 1000, 2, Profile::pipeline) == 14391);
"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )
