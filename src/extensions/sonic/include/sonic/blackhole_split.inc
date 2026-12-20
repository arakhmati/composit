.ifdef SONIC_SPLIT
# One output panel, dispatched in parallel on the three TRISCs. No shared
# instruction queue: each hart pushes into its own pipe and REPLAY buffer.
.section .text
.option norvc
.global bh_split_init
.type bh_split_init, @function
bh_split_init:
    li t1, 0xffe00000
    bh_dst_init
    bh_wait 16
    ret
.size bh_split_init, .-bh_split_init

# TRISC0 owns both unpackers. The unpackers wait for a free Src bank
# automatically. Unpack may run ahead of math by up to two K tiles.
.global bh_split_unpack
.type bh_split_unpack, @function
bh_split_unpack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_lhs1
    bh_cfg 59, 64
    bh_cfg 112, 0x00100010
    srli t3, a3, 4
    sw t3, 452(t0)
    bh_operands a0, a1
    srli a5, a5, 4         # Padded RHS depth in K tiles
    li a1, 0x50280000       # SETADC RHS Z
    li a0, 0xffe40000
    addi a3, a2, -1
    bh_record_unpack
    bh_unpack_rows
    beqz a3, .Lunpacked_column
.Lunpack_depth:
    bh_replay_unpack
    addi a3, a3, -1
    bnez a3, .Lunpack_depth
.Lunpacked_column:
    addi a4, a4, -16
    beqz a4, .Lunpacked
    bh_reset_lhs_y
    add a1, a1, a5
    sw a1, 0(a0)
    mv a3, a2
    j .Lunpack_depth
.Lunpacked:
    bh_wait 6              # Both unpackers have finished reading L1
    bh_reset_panel
    bh_lhs8
    bh_cfg 59, 0x100
    bh_cfg 112, 0x00800010
    bh_cfg 113, 1
    ret
.size bh_split_unpack, .-bh_split_unpack

# TRISC1 owns the matrix unit. The last phase releases both Src banks.
# Do not zero the accumulator until the packer has read the previous tile.
.global bh_split_math
.type bh_split_math, @function
bh_split_math:
    li t1, 0xffe00000
    bh_math_setup
    bh_dst_wait_free
    bh_zero
    bh_record_mma
    bh_mma8
    addi a2, a0, -1
    beqz a2, .Lmath_column
.Lmath_depth:
    bh_replay_mma
    addi a2, a2, -1
    bnez a2, .Lmath_depth
.Lmath_column:
    bh_dst_publish
    addi a1, a1, -16
    beqz a1, .Lmath_done
    bh_dst_wait_free
    bh_zero
    mv a2, a0
    j .Lmath_depth
.Lmath_done:
    bh_wait 16
    ret
.size bh_split_math, .-bh_split_math

# TRISC2 owns the packer. One semaphore credit represents one 8x16
# accumulator. Return the credit only after the packer drains to L1.
.global bh_split_pack
.type bh_split_pack, @function
bh_split_pack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_pack_setup
    slli t3, a1, 19
    sw t3, 284(t0)
    bh_pack_address a0
    slli t3, a2, 18
    sw t3, 56(t0)
    bh_cfg 15, 64
    bh_panel_stride
    bh_dst_wait_ready
    bh_record_pack
    bh_pack_rows
    j .Lpacked_column
.Lpack_column:
    bh_dst_wait_ready
    bh_replay_pack
.Lpacked_column:
    bh_dst_release
    addi a2, a2, -16
    bnez a2, .Lpack_column
    bh_wait 8
    bh_panel_end
    sw zero, 60(t0)
    sw zero, 56(t0)
    sw zero, 284(t0)
    ret
.size bh_split_pack, .-bh_split_pack
.endif
