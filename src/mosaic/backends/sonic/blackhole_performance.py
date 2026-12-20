"""Validate compiler inputs. C++ constant evaluation performs the search and all scoring."""

from collections.abc import Mapping

# Order matches sonic::blackhole::Rates. Values represent cycles, bytes/cycle or a percentage.
_DEFAULTS = dict(
    mma_cycles=16,
    scalar_cycles=1,
    dram_bytes_per_cycle=48,
    noc_bytes_per_cycle=32,
    ethernet_bytes_per_cycle=20,
    sync_cycles=32,
    ack_cycles=128,
    firmware_percent=100,
)


def rates(overrides=None):
    result = _DEFAULTS.copy()
    if overrides is None:
        return result
    if not isinstance(overrides, Mapping):
        raise TypeError("performance_model must be a mapping of Blackhole rates")
    for key, value in overrides.items():
        if key not in result:
            raise ValueError(f"Unknown Blackhole rate {key!r}")
        minimum = 0 if key in ("sync_cycles", "ack_cycles", "firmware_percent") else 1
        if type(value) is not int or not minimum <= value < 2**32:
            raise ValueError(f"{key} must be an integer in [{minimum}, 2**32)")
        result[key] = value
    return result


def cpp_rates(overrides):
    return "sonic::blackhole::Rates{" + ",".join(f"{v}u" for v in rates(overrides).values()) + "}"
