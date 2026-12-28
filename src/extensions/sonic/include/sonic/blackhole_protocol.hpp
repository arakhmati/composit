#pragma once

// Shared by the host cost model and freestanding BRISC packet loop.
namespace sonic::blackhole::pipeline {
constexpr unsigned chunk_bytes = 8192, window = 32;
}  // namespace sonic::blackhole::pipeline
