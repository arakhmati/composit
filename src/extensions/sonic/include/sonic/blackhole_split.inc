.ifdef SONIC_SPLIT
# One K slice for an entire block, dispatched in parallel on the three TRISCs. No shared
# instruction queue: each hart pushes into its own pipe and REPLAY buffer.
.section .text
.option norvc

# Disable TRISC gathering while loading REPLAY without execution.
# Restore the original CSR before entering the dispatch loop.
.macro bh_record_begin
    .option push
    .option arch,+zicsr
    li t3, 0x40000
    csrrs t4, 0x7c0, t3
.endm
.macro bh_record_end
    csrw 0x7c0, t4
    .option pop
    fence iorw, iorw
.endm

.global bh_split_init
.type bh_split_init, @function
bh_split_init:
    li t1, 0xffe00000
    bh_dst_init
    bh_wait 16
    ret
.size bh_split_init, .-bh_split_init

# TRISC0 owns both unpackers. The unpackers wait for a free Src bank
# automatically. Each RHS serves all strips at the same K.
# Jump into the last strips entries of each unrolled REPLAY sequence.
# The C++ block geometry guarantees one to eight four-byte entries.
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
    srli a5, a5, 4
    li a1, 0x50280000       # SETADC RHS Z, increment once per column
    li a0, 0xffe40000
    bh_record_begin
    bh_record_unpack
    bh_record_end
    la t5, .Lunpack_entry_end
    slli t3, a6, 2
    sub t5, t5, t3
.Lunpack_column:
    mv a3, a2
.Lunpack_k:
    bh_unpack_filter
    jr t5
    .rept 7
    bh_replay_unpack
    .endr
    bh_replay_unpack_last
.Lunpack_entry_end:
    bh_unpack_next_k
    addi a3, a3, -1
    bnez a3, .Lunpack_k
    addi a4, a4, -16
    beqz a4, .Lunpacked
    bh_reset_lhs_y
    add a1, a1, a5
    sw a1, 0(a0)
    j .Lunpack_column
.Lunpacked:
    bh_wait 6              # Both unpackers have finished reading L1
    bh_reset_panel
    bh_lhs8
    bh_cfg 59, 0x100
    bh_cfg 112, 0x00800010
    bh_cfg 113, 1
    ret
.size bh_split_unpack, .-bh_split_unpack

# TRISC1 owns the matrix unit. The last strip releases both Src banks.
# Do not zero the accumulator until the packer has read the previous tile.
.global bh_split_math
.type bh_split_math, @function
bh_split_math:
    li t1, 0xffe00000
    bh_math_setup
    bh_record_begin
    bh_record_mma
    bh_record_end
    # Each REPLAY walks every active strip at a single fidelity.
    # The final phase uses the second eight-word sequence.
    li t5, 8
    sub t5, t5, a2
    slli t5, t5, 14
    slli t3, a2, 4
    or t5, t5, t3
    li t3, 0x04000000
    or t5, t5, t3
    li t6, 0x20000
    add t6, t6, t5
    li t4, 0xffe40000
.Lmath_column:
    bh_dst_wait_free
    bh_zero
    mv a3, a0
.Lmath_k:
    .rept SONIC_FIDELITY_PHASES - 1
    sw t5, 0(t4)
    .endr
    sw t6, 0(t4)
    addi a3, a3, -1
    bnez a3, .Lmath_k
    bh_dst_publish
    addi a1, a1, -16
    bnez a1, .Lmath_column
    bh_wait 16
    ret
.size bh_split_math, .-bh_split_math

# TRISC2 owns the packer. One semaphore credit covers an entire
# column of up to 64 rows. Return the credit only after the packer drains to L1.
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
    bh_record_begin
    bh_record_pack_strip
    bh_pack_rows
    bh_record_end
    la t5, .Lpack_entry_end
    slli t3, a3, 2
    sub t5, t5, t3
    addi t5, t5, 4
.Lpack_column:
    bh_dst_wait_ready
    jr t5
    .rept 7
    bh_replay_pack_strip
    .endr
.Lpack_entry_end:
    bh_replay_pack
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
