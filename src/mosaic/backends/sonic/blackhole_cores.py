"""Launch BRISC firmware across the translated Blackhole Tensix grid."""

from struct import Struct, pack

from .ttsim import Device, _ALL_CORES, _BRISC, _RESET_OFFSET, _buffer, _check_l1, _check_program

_GRID = Struct("<II56x")  # Grid in blackhole_grid.hpp, including fresh barrier counters.
_TLB = 0x1FC00000
_WINDOW = 1 << 21


def coordinates(chips):
    """Enabled NoC0 coordinates in the same column-major order as Grid."""
    # Translation puts harvested columns last. Keep the original (2, 2)
    # controller at index 0 and append the extra Galaxy column at the end.
    columns = (2, 1, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14)
    if chips in (8, 32, 64):
        columns += (15,)
    return tuple((x, y) for x in columns for y in range(2, 12))


class CoreDevice(Device):
    """Keep BAR0 windows 0/1 on the controller and window 2 for Ethernet.

    Windows 3/4 select any other core's L1 and reset registers. Retargeting
    one pair works even on Galaxy, where two windows per core would exceed
    the available 202 mappings. No clock steps run between host accesses.
    """

    def __init__(self, library, chips):
        super().__init__(library, chips)
        self.cores = coordinates(chips)
        self._selected = {}

    def _map_chip(self, slot):
        chip = len(self._bars)
        super()._map_chip(slot)
        bar = self._bars[chip][0]
        self._selected[chip] = None
        for window, base in ((3, 0), (4, 0xFFA00000)):
            entry = bar + _TLB + 12 * window
            self._wr(entry, pack("<I", base >> 21), 4)
            self._wr(entry + 8, bytes(4), 4)

    def _core_bar(self, chip, core):
        bar = self._bars[chip][0]
        if core == 0:
            return bar
        if not 0 < core < len(self.cores):
            raise ValueError("Invalid Tensix core index")
        if self._selected[chip] != core:
            x, y = self.cores[core]
            target = pack("<I", (x | (y << 6)) << 11)
            for window in (3, 4):
                self._wr(bar + _TLB + 12 * window + 4, target, 4)
            self._selected[chip] = core
        return bar + 3 * _WINDOW

    def write_l1(self, chip, address, data, core=0):
        buffer, size = _buffer(data)
        _check_l1(address, size)
        self._wr(self._core_bar(chip, core) + address, buffer, size)

    def read_l1(self, chip, address, size, core=0):
        _check_l1(address, size)
        return self._read(self._core_bar(chip, core) + address, size)

    def _workers(self, count):
        if type(count) is not int or not 1 <= count <= len(self.cores):
            raise ValueError(f"Expected 1 to {len(self.cores)} Tensix cores per chip")
        return range(count)

    def broadcast_l1(self, chip, address, data, count):
        """Install the same metadata on every participating core."""
        buffer, size = _buffer(data)
        _check_l1(address, size)
        for core in self._workers(count):
            self._wr(self._core_bar(chip, core) + address, buffer, size)

    def start_cores(self, chip, program, done_address, grid_address, count, *, leader_only=False, reuse_program=False):
        """Install the program on every core, releasing the controller last.

        The controller signals completion after the firmware's final barrier.
        For leader_only launches the controller drives worker resets via NoC.
        A session may reuse the same image after every worker has finished.
        """
        buffer, size = _buffer(program)
        _check_program(size, done_address)
        _check_l1(grid_address, _GRID.size)
        if grid_address % 64 or grid_address < done_address + 4:
            raise ValueError("Expected a 64-byte-aligned Grid after the completion word")
        for core in reversed(self._workers(count)):
            bar = self._core_bar(chip, core)
            reset = bar + _RESET_OFFSET
            self._wr(reset, pack("<I", _ALL_CORES), 4)
            self._read(reset, 4)
            if not reuse_program:
                self._wr(bar, buffer, size)
            self._wr(bar + grid_address, _GRID.pack(core, count), _GRID.size)
            self._wr(bar + done_address, bytes(4), 4)
            self._read(bar + done_address, 4)
            if not leader_only or core == 0:
                self._wr(reset, pack("<I", _ALL_CORES & ~_BRISC), 4)
        self._done[chip] = done_address
