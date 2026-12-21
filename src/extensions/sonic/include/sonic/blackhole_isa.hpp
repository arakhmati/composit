#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "blackhole_vector_isa.hpp"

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
  // Release both input banks on the last selected phase.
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
consteval auto generate(unsigned phases = 4) {
  if (phases < 1 || phases > 4) __builtin_trap();
  std::string text = ".equ SONIC_FIDELITY_PHASES, ";
  text += char('0' + phases);
  text += '\n';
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
  auto setc16 = [&](word reg, word value) consteval { issue("SETC16", encode(0xb2, (reg << 16) | value)); };
  auto math_modes = [&] consteval {
    setc16(5, 4);  // Unpack RHS to SrcA.
    for (word mode = 0; mode < 3; ++mode) {
      setc16(12 + mode, 0);  // Hold both source rows and the destination row.
      setc16(28 + mode, mode == 1 ? 1 << 13 : mode == 2 ? 1 << 15 : 0);
    }
  };
  auto pack_modes = [&] consteval {
    setc16(37, 1 | (1 << 6));   // Step Dst and L1 by one row.
    setc16(40, (1 << 5) | (1 << 11));  // Reset both row counters.
    setc16(38, 4);       // Advance packer by four rows.
    setc16(39, 1 << 5);  // Reset packer row.
  };
  begin("bh_tensix_init");
  issue("ZEROSRC both banks", encode(0x11, 7));
  math_modes();
  pack_modes();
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
  // One panel step unpacks a 16x16 RHS, steps through eight 16-word
  // LHS rows, resets both LHS Z counters and issues the selected phases.
  const word row_step = 1 + 8 + 1 + phases;
  begin("bh_record_rows");
  issue("REPLAY record and execute", encode(0x04, (row_step << 4) | 3));
  end();
  begin("bh_replay_rows");
  issue("REPLAY next K tile", encode(0x04, row_step << 4));
  end();
  // A broadcast row only needs two unpacks before MVMUL.
  const word broadcast_step = 2 + phases;
  begin("bh_record_row");
  issue("REPLAY record and execute", encode(0x04, (broadcast_step << 4) | 3));
  end();
  begin("bh_replay_row");
  issue("REPLAY next K tile", encode(0x04, broadcast_step << 4));
  end();
  begin("bh_unpack_rows");
  issue("UNPACR RHS advance Z", unpacr(false, 1));
  // The two Z counters step one L1 row and one SrcB row. Publish
  // the bank and advance the input Y counter only on the last row.
  for (unsigned row = 0; row < 7; ++row)
    issue("UNPACR LHS row", unpacr(true, 1 | (1 << 4), false));
  issue("UNPACR LHS final row advance Y", unpacr(true, 4));
  issue("SETADCZW reset both LHS Z counters", encode(0x54, (2 << 21) | (1 << 2) | 1));
  end();
  for (bool single : {false, true}) {
    begin(single ? "bh_lhs1" : "bh_lhs8");
    issue("SETADCXX LHS", setadcxx(2, single ? 16 : 8 * 16));
    end();
    begin(single ? "bh_mma1" : "bh_mma8");
    for (word phase = 0; phase < phases; ++phase)
      issue("MVMUL", mvmul(single, phase + 1 == phases));
    end();
    begin(single ? "bh_pack1" : "bh_pack8");
    issue("STALLWAIT packer for matrix unit", encode(0xa2, (4 << 15) | 16));
    if (!single) issue("PACR rows 0..3", pacr(false, false));
    issue(single ? "PACR row 0" : "PACR rows 4..7", pacr(single, true));
    end();
  }

  // Last on every row forces PACR to recompute the L1 destination
  // from the current Y counter. Mode 3 resets both Y counters.
  begin("bh_pack_rows");
  issue("STALLWAIT packer for matrix unit", encode(0xa2, (4 << 15) | 16));
  for (word row = 0; row < 8; ++row)
    issue("PACR one row", encode(0x41, ((row == 7 ? 3u : 0u) << 15) | (1 << 8) | 1));
  end();

  // REPLAY slots [0, row_step) hold one K step. Keep the strided pack
  // in the following slots so a column only needs one pack command.
  constexpr word pack_step = 1 + 8;
  begin("bh_record_pack");
  issue("REPLAY record strided pack", encode(0x04, (row_step << 14) | (pack_step << 4) | 3));
  end();
  begin("bh_replay_pack");
  issue("REPLAY strided pack", encode(0x04, (row_step << 14) | (pack_step << 4)));
  end();
  begin("bh_panel_stride");
  setc16(40, (1 << 5) | (1 << 11) | (1 << 14));  // Reset pack Y and increment L1 Z.
  end();
  begin("bh_panel_next");
  issue("STALLWAIT matrix for pack", encode(0xa2, (64 << 15) | 8));
  issue("SETADC reset LHS Y", encode(0x50, (2 << 21) | (1 << 18)));
  end();
  begin("bh_panel_end");
  issue("SETADC reset pack L1 Z", encode(0x50, (4 << 21) | (1 << 20) | (2 << 18)));
  setc16(40, (1 << 5) | (1 << 11));
  end();

  // The three-pipe convolution stream issues from each TRISC directly.
  // Math address modes and packer counters are local to the issuing pipe.
  begin("bh_math_setup");
  // Stream math visits every eight-row Dst block before advancing
  // fidelity. Mode 0 advances through the panel. Modes 1 and 2 rewind
  // both rows and respectively step or clear the fidelity counter.
  setc16(5, 4);
  setc16(12, 8 << 8);
  setc16(28, 8);
  setc16(13, 1 << 15);
  setc16(29, (1 << 13) | (1 << 11));
  setc16(14, 1 << 15);
  setc16(30, (1 << 15) | (1 << 11));
  issue("SETRWC reset all row counters and fidelity", encode(0x37, 15));
  end();
  begin("bh_pack_setup");
  pack_modes();
  issue("SETADCXX packer", setadcxx(4, 16));
  end();
  begin("bh_reset_lhs_y");
  issue("SETADC reset LHS Y", encode(0x50, (2 << 21) | (1 << 18)));
  end();
  // Keep up to 64 rows of one depth tile together in one SrcB bank.
  // Replay [0,8) for each intermediate strip and [1,10) for the
  // final strip, publishing only after its last row has arrived.
  begin("bh_record_unpack");
  issue("REPLAY record LHS panel", encode(0x04, (10 << 4) | 1));
  for (word row = 0; row < 8; ++row)
    issue("UNPACR LHS row", unpacr(true, 1 | (1 << 4), false));
  issue("UNPACR publish SrcB and advance L1 Z", unpacr(true, 1));
  issue("SETADCZW reset SrcB Z", encode(0x54, (2 << 21) | (1 << 2)));
  end();
  begin("bh_unpack_filter");
  issue("UNPACR RHS advance Z", unpacr(false, 1));
  end();
  begin("bh_replay_unpack");
  issue("REPLAY LHS strip", encode(0x04, 8 << 4));
  end();
  begin("bh_replay_unpack_last");
  issue("REPLAY last LHS strip", encode(0x04, (1 << 14) | (9 << 4)));
  end();
  begin("bh_unpack_next_k");
  issue("SETADCZW reset L1 Z", encode(0x54, (2 << 21) | 1));
  issue("INCADCXY increment L1 Y", encode(0x52, (2 << 21) | (1 << 9)));
  end();

  // Select the trailing 1..8 entries of each phase. Intermediate
  // phases keep both sources. Only the final phase releases them.
  begin("bh_record_mma");
  issue("REPLAY record panel", encode(0x04, (16 << 4) | 1));
  for (bool last : {false, true}) {
    for (word strip = 0; strip < 7; ++strip)
      issue("MVMUL advance SrcB and Dst", encode(0x26, 0));
    issue("MVMUL rewind panel", mvmul(false, last));
  }
  end();
  begin("bh_record_pack_strip");
  issue("REPLAY record intermediate rows", encode(0x04, (8 << 4) | 1));
  for (word row = 0; row < 8; ++row) issue("PACR advance row", encode(0x41, (1 << 8) | 1));
  issue("REPLAY record final rows", encode(0x04, (row_step << 14) | (pack_step << 4) | 1));
  end();
  begin("bh_replay_pack_strip");
  issue("REPLAY intermediate rows", encode(0x04, 8 << 4));
  end();

  constexpr word dst = 1 << 2;  // Semaphore 0, one credit for a ready Dst column.
  constexpr word block_all = 0x1ff << 15;
  constexpr word block_semaphore = 2 << 15;
  begin("bh_dst_init");
  issue("SEMINIT maximum 1, initially empty", encode(0xa3, (1 << 20) | dst));
  end();
  begin("bh_dst_wait_free");
  issue("SEMWAIT while full", encode(0xa6, block_all | dst | 2));
  end();
  begin("bh_dst_publish");
  issue("STALLWAIT semaphore for matrix unit", encode(0xa2, block_semaphore | 16));
  issue("SEMPOST", encode(0xa4, dst));
  end();
  begin("bh_dst_wait_ready");
  issue("SEMWAIT while empty", encode(0xa6, block_all | dst | 1));
  end();
  begin("bh_dst_release");
  issue("STALLWAIT semaphore for pack", encode(0xa2, block_semaphore | 8));
  issue("SEMGET", encode(0xa5, dst));
  end();

  begin("bh_vector_setup");
  setc16(15, 0);  // Address mode 3 holds SrcA and SrcB.
  setc16(31, 4);  // Step Dst by four rows for every 64 FP32 values.
  setc16(5, 0);  // Address Dst, not SrcA's four groups of 16 rows.
  end();
  begin("bh_vector_restore");
  issue("SETRWC reset Dst", encode(0x37, 4));
  setc16(31, 0);
  setc16(5, 4);
  issue("SETADCXX RHS", setadcxx(1, 256));
  end();
  begin("bh_vector_unpack");
  issue("UNPACR FP32 directly to Dst", unpacr(false, 0, false));
  end();
  begin("bh_vector_wait_unpack");
  issue("STALLWAIT SFPU for unpacker 0", encode(0xa2, (256 << 15) | 2));
  end();
  begin("bh_vector_wait_math");
  issue("STALLWAIT packer for SFPU", encode(0xa2, (0x1c4 << 15) | (1 << 11)));
  end();
  begin("bh_vector_pack");
  for (word i = 0; i < 8; ++i) issue("PACR four FP32 rows", pacr(false, i == 7));
  end();
  begin("bh_epilogue_broadcast");
  // A parameter occupies one L1 row. Advance only Dst Z (row)
  // until the eighth copy, then advance L1 Z and Dst Y (vector).
  constexpr word copy = 8 + 1;
  issue("REPLAY record and execute", encode(0x04, (copy << 4) | 3));
  for (word i = 0; i < 7; ++i) issue("UNPACR duplicate row", unpacr(false, 1 << 4, false));
  issue("UNPACR advance to next parameter", unpacr(false, (1 << 6) | 1, false));
  issue("SETADCZW reset Dst Z", encode(0x54, (1 << 21) | (1 << 2)));
  for (word i = 0; i < 3; ++i) issue("REPLAY parameter", encode(0x04, copy << 4));
  issue("SETADCZW reset L1 Z", encode(0x54, (1 << 21) | 1));
  issue("SETADCXY reset Dst Y", encode(0x51, (1 << 21) | (1 << 3)));
  end();
  begin("bh_epilogue_next");
  issue("SETRWC reset Dst", encode(0x37, 4));
  end();
  begin("bh_epilogue_pack");
  for (word i = 0; i < 16; ++i) issue("PACR four FP32 rows", pacr(false, i == 15));
  end();
  vector_instructions(begin, end, issue, encode);
  return text;
}

template <unsigned Phases>
inline constexpr auto assembly_for = [] consteval {
  std::array<char, generate(Phases).size() + 1> result{};
  generate(Phases).copy(result.data(), result.size() - 1);
  return result;
}();
}  // namespace sonic::blackhole::isa
