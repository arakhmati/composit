#pragma once

#include <array>
#include <cstdint>
#include <string>

// Blackhole instruction layout: ttsim/data/bh/tensix_isa.json.
// BRISC pushes these words through the .ttinsn macro (rotate left by two).
namespace sonic::blackhole::isa {
using word = std::uint32_t;

consteval word encode(word opcode, word fields) { return (opcode << 24) | fields; }

consteval word unpacr(bool lhs, word mode, bool flip = true) {
  return encode(0x42, (word(lhs) << 23) | (mode << 15) | (1 << 7) | (word(flip) << 6) | 1);
}

consteval word mvmul(bool broadcast, bool last) {
  // Address modes 1 and 2 advance and reset TF32 fidelity respectively.
  // Release the two input banks only on the fourth phase.
  const word release = last ? 3 : 0;
  const word mode = last ? 2 : 1;
  return encode(0x26, (release << 22) | (word(broadcast) << 19) | (mode << 14));
}

consteval word pacr(bool single_row, bool last) {
  const word mode = last ? 2 : 1;
  return encode(0x41, (mode << 15) | (word(single_row) << 8) | word(last));
}

consteval word setadcxx(word mask, word count) {
  return encode(0x5e, (mask << 21) | ((count - 1) << 10));
}

// Each kernel supplies BRISC control flow and memory addresses. Generate
// the shared instruction sequences once, entirely on the host at compile time.
consteval auto generate() {
  std::string text;
  auto begin = [&](const char* name) {
    text += ".macro ";
    text += name;
    text += '\n';
  };
  auto end = [&] { text += ".endm\n"; };
  auto issue = [&](const char* name, word bits, const char* extra = "") {
    text += "    .ttinsn 0x";
    for (int shift = 28; shift >= 0; shift -= 4)
      text += "0123456789abcdef"[(bits >> shift) & 15];
    text += extra;
    text += "  # ";
    text += name;
    text += '\n';
  };
  begin("bh_tensix_init");
  issue("ZEROSRC both banks", encode(0x11, 7));
  auto setc16 = [&](word reg, word value) consteval { issue("SETC16", encode(0xb2, (reg << 16) | value)); };
  setc16(5, 4);  // Unpack RHS to SrcA.
  for (word mode = 0; mode < 3; ++mode) {
    setc16(12 + mode, 0);  // Hold both source rows and the destination row.
    setc16(28 + mode, mode == 1 ? 1 << 13 : mode == 2 ? 1 << 15 : 0);
  }
  setc16(38, 4);       // Advance packer by four rows.
  setc16(39, 1 << 5);  // Reset packer row.
  issue("SETADCXX RHS", setadcxx(1, 16 * 16));
  issue("SETADCXX LHS", setadcxx(2, 8 * 16));
  issue("SETADCXX packer", setadcxx(4, 16));
  issue("SETRWC reset all row counters and fidelity", encode(0x37, 15));
  end();

  begin("bh_sync mask");
  issue("STALLWAIT scalar unit", encode(0xa2, 32 << 15), "|\\mask");
  issue("SETGPR GPR63 low half", encode(0x45, (1 << 8) | (63 << 1)));
  end();
  begin("bh_zero");
  issue("ZEROACC", encode(0x10, 3 << 19));
  end();
  begin("bh_reset_panel");
  issue("SETADC reset RHS Z", encode(0x50, (1 << 21) | (2 << 18)));
  issue("SETADC reset LHS Y", encode(0x50, (2 << 21) | (1 << 18)));
  end();
  for (bool panel : {false, true}) {
    begin(panel ? "bh_unpack_panel" : "bh_unpack_tile");
    // A streamed panel advances the RHS Z and LHS Y counters after each tile.
    issue("UNPACR RHS", unpacr(false, panel ? 1 : 0));
    issue("UNPACR LHS", unpacr(true, panel ? 4 : 0));
    end();
  }
  begin("bh_unpack_rows");
  issue("UNPACR RHS", unpacr(false, 0));
  // With YDim=1 the two Z counters step one L1 row and one SrcB row.
  // Publish the bank to the matrix unit only after all eight rows.
  for (unsigned row = 0; row < 7; ++row)
    issue("UNPACR LHS row", unpacr(true, 1 | (1 << 4), false));
  issue("UNPACR LHS final row", unpacr(true, 0));
  issue("SETADCZW reset both LHS Z counters", encode(0x54, (2 << 21) | (1 << 2) | 1));
  end();
  for (bool single : {false, true}) {
    begin(single ? "bh_lhs1" : "bh_lhs8");
    issue("SETADCXX LHS", setadcxx(2, single ? 16 : 8 * 16));
    end();
    begin(single ? "bh_mma1" : "bh_mma8");
    for (word phase = 0; phase < 4; ++phase)
      issue("MVMUL", mvmul(single, phase == 3));
    end();
    begin(single ? "bh_pack1" : "bh_pack8");
    issue("STALLWAIT packer for matrix unit", encode(0xa2, (4 << 15) | 16));
    if (!single) issue("PACR rows 0..3", pacr(false, false));
    issue(single ? "PACR row 0" : "PACR rows 4..7", pacr(single, true));
    end();
  }
  return text;
}

inline constexpr auto assembly = [] consteval {
  std::array<char, generate().size() + 1> result{};
  generate().copy(result.data(), result.size() - 1);
  return result;
}();
}  // namespace sonic::blackhole::isa
