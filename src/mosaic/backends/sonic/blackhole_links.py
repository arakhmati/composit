"""Read the link information published by Blackhole Ethernet firmware."""

from struct import pack, unpack_from


def ethernet_peer(device, chip, port) -> tuple[int, int, bool]:
    """Return peer chip, peer port and whether the link crosses boards after ERISC boot."""
    if chip not in device._bars or not 0 <= port < 12:
        raise ValueError(f"Invalid Blackhole Ethernet endpoint {chip}:{port}")

    # BAR0 windows 0 and 1 serve the Tensix tile. Use window 2 for Ethernet SRAM.
    bar = device._bars[chip][0]
    coord = (20 + port) | (25 << 6)
    for i, word in enumerate((0, coord << 11, 0)):
        device._wr(bar + 0x1FC00000 + 2 * 12 + 4 * i, pack("<I", word), 4)

    # boot_results_t in https://github.com/tenstorrent/ttsim/blob/v1.19.0/fw/eth/bh_eth_fw.c
    boot = device._read(bar + (2 << 21) + 0x7CC00, 0x400)
    postcode, status, training = unpack_from("<III", boot)
    if status != 1:
        raise RuntimeError(f"Ethernet link is down on {chip}:{port}")
    if postcode != 0xC0DEA000 or training != 2 or not unpack_from("<I", boot, 0x204)[0]:
        raise RuntimeError(f"Ethernet firmware is not ready on {chip}:{port}")

    # ttsim assigns one-based ASIC IDs in BAR address order. Compare both
    # halves of the board ID, including the serial number on multi-board systems.
    chips = sorted(device._bars, key=device._bars.get)

    def endpoint(offset):
        eth_id, board, high, low = unpack_from("<2xBx8s8xII", boot, offset)
        if high or not 1 <= low <= len(chips) or eth_id >= 12:
            raise RuntimeError(f"Invalid Ethernet metadata on {chip}:{port}")
        return chips[low - 1], eth_id, board

    local, channel, board = endpoint(0x3C0)
    if (local, channel) != (chip, port):
        raise RuntimeError(f"Unexpected Ethernet endpoint {local}:{channel} on {chip}:{port}")
    peer, remote_port, remote_board = endpoint(0x3E0)
    return peer, remote_port, board != remote_board
