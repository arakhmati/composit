# Blackhole BRISC firmware macros. Keep t0/t1/t2 as the configuration,
# Tensix register file and NoC0 bases after bh_init. t3-t6 are scratch.
# Instruction fields and register descriptions
# https://github.com/tenstorrent/ttsim/tree/v1.19.0/data/bh
# https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/BabyRISCV/PushTensixInstruction.md
# https://github.com/tenstorrent/tt-lab/tree/main/src/fw (tensix.rs, mesh.rs)

# Rotate the Tensix word left by two bits to push it to T0 from BRISC.
.macro .ttinsn word
    .4byte (((\word) << 2) & 0xffffffff) | ((\word) >> 30)
.endm

# Optional Sonic counters in the existing boot reservation, skipped by
# the entry jump. Loading the image resets them on each chip and phase.
# Link records hold 1-based RX/TX ports, TX payload and TX packet bytes.
.macro bh_profile_header
.ifdef SONIC_PROFILE
    .ascii "SNC2"
    .byte SONIC_FIDELITY_PHASES
    .org 0x40
    .zero 152            # 19 uint64 counters, see blackhole_profile.py
    .zero 32             # two 16-byte link records starting at 0xd8
    .zero 8              # TX acknowledgement counts per link at 0xf8
    .org 0x100
.endif
.endm

# BRISC is RV32. Accumulate the carry so a streamed matrix can exceed 4 GiB.
.macro bh_count offset, amount
    lw t3, (\offset)(zero)
    li t4, \amount
    add t4, t4, t3
    sw t4, (\offset)(zero)
    sltu t5, t4, t3
    lw t6, (\offset + 4)(zero)
    add t6, t6, t5
    sw t6, (\offset + 4)(zero)
.endm

.macro bh_cfg index, value
    li t3, \value
    sw t3, (4 * \index)(t0)
.endm

.macro bh_init
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb20000
    sw zero, 0x04(t2)    # Source address high bits
    sw zero, 0x10(t2)    # Destination address high bits
    sw zero, 0x18(t2)    # Transaction ID 0

    bh_cfg 1,  0x20880000    # TF32 SrcA/SrcB and FP32 accumulator
    bh_cfg 2,  0
    bh_cfg 12, 0x00400000    # Pack source stride, 16 floats per row
    bh_cfg 18, 1             # Read 32-bit Dst
    bh_cfg 20, 0
    bh_cfg 24, 0xffff
    bh_cfg 28, 0x100
    bh_cfg 70, 1             # FP32 output
    bh_cfg 71, 0             # Overwrite output in L1

    bh_cfg 50, 0x100         # Unpacker 0 destination addressing
    bh_cfg 56, 0x00100000
    bh_cfg 59, 0x100
    bh_cfg 64, 0x00100010    # Uncompressed FP32, 16 x 16 RHS into SrcA
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4             # Unpack to TF32
    bh_cfg 73, 3
    bh_cfg 84, 0x00400040    # Compensate for the four-row destination offset
    bh_cfg 86, 0x00100010
    bh_cfg 112, 0x00800010   # Uncompressed FP32, 128 LHS values into SrcB
    bh_cfg 113, 1
    bh_cfg 120, 4            # Unpack to TF32
    bh_cfg 121, 3

    bh_tensix_init
.endm

# Nonposted transfers share command buffer 0. Wait for command acceptance
# before polling the number of outstanding NoC requests for ID 0.
.macro bh_transfer src, dst, coord, bytes, control
    sw \src, 0(t2)
    sw \dst, 12(t2)
    lw t3, 0x148(t2)      # This tile's logical NoC0 coordinate
    slli t3, t3, 20
    srli t3, t3, 20
    li t4, \coord
    .if \control == 0x12
        sw t3, 8(t2)
        sw t4, 20(t2)
    .else
        sw t4, 8(t2)
        sw t3, 20(t2)
    .endif
    li t3, \control
    sw t3, 28(t2)
    li t3, \bytes
    sw t3, 32(t2)
    li t3, 1
    sw t3, 64(t2)
7:  lw t3, 64(t2)
    bnez t3, 7b
8:  lw t3, 0x240(t2)
    andi t3, t3, 255
    bnez t3, 8b
.endm

.macro bh_load dram_reg, noc_coord, l1_reg, bytes
    bh_transfer \dram_reg, \l1_reg, \noc_coord, \bytes, 0x2090
.ifdef SONIC_PROFILE
    .if (\noc_coord == A_NOC) || (\noc_coord == B_NOC)
        bh_count 72, 1
        .if \noc_coord == A_NOC
            bh_count (88+8*A_BANK), \bytes
        .else
            bh_count (88+8*B_BANK), \bytes
        .endif
    .endif
.endif
.endm

.macro bh_store l1_reg, noc_coord, dram_reg, bytes
    bh_transfer \l1_reg, \dram_reg, \noc_coord, \bytes, 0x12
.ifdef SONIC_PROFILE
    .if \noc_coord == C_NOC
        bh_count 80, 1
        bh_count (152+8*C_BANK), \bytes
    .endif
.endif
.endm

# Clear GPR63 and confirm the write reached the scalar unit. Its subsequent
# SETGPR cannot execute until STALLWAIT releases it.
.macro bh_wait mask, trisc=0
    sw zero, 252(t1)
7:  lw t3, 252(t1)
    bnez t3, 7b
    bh_sync \mask
    .if \trisc
        # TRISC's PC-buffer load blocks until the FIFO drains. Confirm
        # SETGPR below before handing the operand or result back to L1.
        li t4, 0xffe80000
        lw t4, 4(t4)
        fence iorw, iorw
    .endif
8:  lw t3, 252(t1)
    beqz t3, 8b
.endm

# Each unpacker base is measured in 16-byte units, excluding one header.
.macro bh_operands lhs_l1_reg, rhs_l1_reg
    srli t3, \lhs_l1_reg, 4
    addi t3, t3, -1
    sw t3, 496(t0)        # Config 124, SrcB
    srli t3, \rhs_l1_reg, 4
    addi t3, t3, -1
    sw t3, 304(t0)        # Config 76, SrcA
.endm

.macro bh_matmul lhs_l1_reg, rhs_l1_reg, count=1
    bh_operands \lhs_l1_reg, \rhs_l1_reg
    bh_unpack_tile
    bh_mma8
    bh_wait 0x10          # Matrix unit finished, both inputs reusable
.ifdef SONIC_PROFILE
    .if \count
        bh_count 64, 1    # one complete four-phase tile MMA
    .endif
.endif
.endm

.macro bh_pack out_l1
    bh_cfg 69, ((\out_l1) / 16 - 1)
    bh_pack8
    bh_wait 0x08          # Packer finished, output ready in L1
.endm

.macro bh_pack_address out_l1_reg
    srli t3, \out_l1_reg, 4
    addi t3, t3, -1
    sw t3, 276(t0)
.endm

.macro bh_pack_reg out_l1_reg
    bh_pack_address \out_l1_reg
    bh_pack8
    bh_wait 0x08
.endm
