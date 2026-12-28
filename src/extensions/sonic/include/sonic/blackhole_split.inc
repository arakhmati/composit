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

# Type-1 MOP: outer and inner trip counts, optional prologue and two
# epilogue ops, inner body and alternate last op for final/nonfinal outer.
.macro bh_mop_config
    li t3, 0x02000000
    sw t3, 8(t2)
    sw t3, 12(t2)
    sw t3, 16(t2)
    sw t3, 24(t2)
.endm

# MOP words are unrotated. Select a suffix [end - count, end)
# of a REPLAY sequence without patching the instructions themselves.
.macro bh_mop_suffix end, count
    li t3, 0x04000000 | (\end << 14)
    slli t4, \count, 14
    sub t3, t3, t4
    slli t4, \count, 4
    or t3, t3, t4
.endm

# Select up to four consecutive panels per group.
.macro bh_group panels
    li t6, 4
    bgeu \panels, t6, 1f
    mv t6, \panels
1:  sub \panels, \panels, t6
.endm

.ifdef SONIC_BFP8_WEIGHTS
# X = 256 elements per face, Y = depth / 16, Z = panels in this group.
# The unpacker skips X*Y*Z/16 exponent bytes to locate the mantissas.
.macro bh_bfp8_group panels
    li t3, 4
    bgeu \panels, t3, 1f
    mv t3, \panels
1:  slli t3, t3, 16
    sub t3, t3, a5
    sw t3, 260(t0)
.endm

.global bh_split_unpack_bfp8
.type bh_split_unpack_bfp8, @function
bh_split_unpack_bfp8:
    srli a5, a5, 4
    neg a5, a5               # Negative K tile count selects grouped BFP8_B
.size bh_split_unpack_bfp8, .-bh_split_unpack_bfp8
.endif

# TRISC0 owns both unpackers. The hardware alternates the two banks
# of each source. Each RHS group serves all strips at the same K.
.global bh_split_unpack
.type bh_split_unpack, @function
bh_split_unpack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
.ifdef SONIC_STEM_POOL
    # bh_operands supplies the aligned base. Odd rows in the sliding
    # RGB stem use the same 16 values starting two words later.
    andi t3, a0, 8
    beqz t3, .Ldense_lhs
    bh_lhs1_shifted
    j .Lconfigured_lhs
.Ldense_lhs:
.endif
    bh_lhs1
.Lconfigured_lhs:
    bh_cfg 59, 64
    bh_cfg 112, 0x00100010
    slli t3, a3, 16          # Low half is the row pitch in FP32 words
    srli t3, t3, 20
    sw t3, 452(t0)
.ifdef SONIC_BFP8_WEIGHTS
    bgez a5, .Lfp32_rhs
    bh_cfg 57, 256           # SrcA Z stride in bytes of unpack output format
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016    # BFP8_B with shared exponents
    bh_cfg 72, 6             # Matching output format, inferred by MVMUL
    srli t4, a4, 4
    bh_bfp8_group t4
    j .Lrhs_ready
.Lfp32_rhs:
.endif
    bh_cfg 57, 1024
    bh_cfg 86, 0x01000100
    srli t3, a5, 4
    li t4, 4 << 16           # Four RHS panels per W step
    or t3, t3, t4
    sw t3, 260(t0)
.Lrhs_ready:
    bh_operands a0, a1
    srli a4, a4, 4
    sw a2, 0(t2)             # K trip count may shrink on the last slice
    beqz a7, .Lrecord_unpack
    bh_group a4
    beqz a4, .Lrun_unpack    # Only one group, already configured
    beq a4, t6, .Lrun_unpack # Two full groups, same configuration
    add a4, a4, t6
    j .Lunpack_group         # Last slice ended with a short group
.Lrecord_unpack:
    srli a3, a3, 16          # High half selects the halo width and column
    bnez a3, .Lrecord_halo
    bh_record_begin
    bh_record_unpack
    bh_record_end
    bh_mop_config
    # End every K iteration with the final LHS strip and counter reset.
    li t3, 0x04028080        # Publish SrcB [10,18)
    sw t3, 12(t2)
    li t3, 0x54600005        # SETADCZW reset both operands' L1 and Src Z
    sw t3, 16(t2)
.Lunpack_group:
    bh_group a4
    # Interleave the two unpackers at a ratio of eight or sixteen
    # LHS rows per panel. A partial group can have any other ratio.
    slli t4, t6, 1
    beq a6, t6, .Linterleave
    bne a6, t4, .Lseparate
.Linterleave:
    sw t6, 4(t2)
    li t3, 0x02000000
    sw t3, 8(t2)
    sw t3, 24(t2)
    li t3, 0x04024010        # Publish SrcA [9,10)
    sw t3, 28(t2)
    sw t3, 32(t2)
    li t3, 0x04000090        # Load each RHS alongside eight LHS rows
    sw t3, 20(t2)
    beq a6, t6, .Lrun_unpack
    sw t3, 24(t2)
    li t3, 0x04004080        # Extra eight LHS rows before each pair
    sw t3, 20(t2)
    j .Lrun_unpack
.Lseparate:
    li t3, 0x04004080        # One LHS strip [1,9)
    sw t3, 20(t2)
    sw a6, 4(t2)             # One inner iteration per strip
    li t3, 0x02000000
    sw t3, 24(t2)
    # Keep the first RHS in the prologue. Overlap any final RHS
    # with up to 15 LHS rows to hide its 16-beat transfer.
    bh_mop_suffix 22, t6     # RHS REPLAY [22-group,22)
    li t4, 0x02000000        # Nothing extra before the last strip
    addi t5, t6, -1
    beqz t5, .Ltail
    addi t3, t3, -16         # Omit one word from the prologue
    sltiu t5, a6, 3
    bnez t5, .Lshort_tail
    # Append a strip straddling the two interleaved sequences.
    addi t5, a6, -1
    sw t5, 4(t2)
    li t4, 0x04020090        # One LHS, final RHS, seven LHS [8,17)
    j .Ltail
.Lshort_tail:
    li t4, 0x04024010        # Publish SrcA [9,10)
.Ltail:
    sw t3, 8(t2)
    sw t4, 28(t2)
    sw t4, 32(t2)
    j .Lrun_unpack
.Lrecord_halo:
    bh_record_begin
    bh_record_halo
    bh_record_end
    bh_mop_config
    bh_mop_suffix 29, a4     # One or two RHS panels [27,29)
    sw t3, 8(t2)
    li t3, 0x04074010        # Final LHS row [29,30)
    sw t3, 12(t2)
    li t3, 0x54600005        # Reset L1 and Src Z
    sw t3, 16(t2)
    # Start at 14 - width + column. A full REPLAY crosses one
    # horizontal seam regardless of the starting column.
.ifdef SONIC_BFP8_WEIGHTS
    mv a0, a5                # The width borrows the RHS format selector
.endif
    srli a5, a3, 8
    andi a3, a3, 255
    li t3, 14
    sub t3, t3, a5
    add a3, a3, t3
    slli a3, a3, 14
    li t3, 0x04000000
    add a3, a3, t3
    slli t3, a5, 4
    add t3, a3, t3
    sw t3, 20(t2)
    slli t3, a6, 3
    addi t3, t3, -2          # Reserve both the tail and the publish
    divu t5, t3, a5
    remu t3, t3, a5
    addi t5, t5, 1
    sw t5, 4(t2)
    addi t3, t3, 1
    slli t3, t3, 4
    add t3, t3, a3
    sw t3, 28(t2)
    sw t3, 32(t2)
.ifdef SONIC_BFP8_WEIGHTS
    mv a5, a0
.endif
    li a4, 0
.Lrun_unpack:
    bh_run_mop
    bh_reset_unpack_y
    beqz a4, .Lunpacked
.ifdef SONIC_BFP8_WEIGHTS
    bgez a5, .Lstep_w
    # A new exponent prefix requires a new base. Drain the previous
    # reads before reprogramming the unpacker and keep W at zero.
    bh_wait 6, 1
    li t3, 4 * 272
    mul t3, t3, a5
    sub a1, a1, t3
    srli t3, a1, 4
    addi t3, t3, -1
    sw t3, 304(t0)
    bh_bfp8_group a4
    j .Lnext_group
.Lstep_w:
.endif
    bh_next_rhs_group
.Lnext_group:
    bltu a4, t6, .Lunpack_group
    sub a4, a4, t6
    j .Lrun_unpack           # Reuse the MOP for another full group
.Lunpacked:
    bh_reset_rhs_group
    bh_wait 6, 1             # Both unpackers have finished reading L1
    bh_lhs8
.ifdef SONIC_BFP8_WEIGHTS
    bgez a5, .Lrestore_rhs
    bh_cfg 64, 0x00100010
    bh_cfg 72, 4
.Lrestore_rhs:
.endif
    bh_cfg 57, 0
    bh_cfg 65, 0x00010010
    bh_cfg 86, 0x00100010
    bh_cfg 59, 0x100
    bh_cfg 112, 0x00800010
    bh_cfg 113, 1
    ret
.size bh_split_unpack, .-bh_split_unpack

# TRISC1 walks phase, column and strip inside one MOP per K tile.
# Only the last strip of the last column and phase releases the banks.
.global bh_split_math
.type bh_split_math, @function
bh_split_math:
    li t1, 0xffe00000
    li t2, 0xffb80000
    bnez a3, .Lmath_ready
    bh_math_setup
    bh_record_begin
    bh_record_mma
    bh_record_end
    bh_mop_config
    li t3, SONIC_FIDELITY_PHASES
    sw t3, 0(t2)
    bh_mop_suffix 8, a2      # Step fidelity [8-strips,8)
    sw t3, 32(t2)
    li t4, 0x20000
    add t3, t3, t4           # Release [16-strips,16)
    sw t3, 28(t2)
    add t3, t3, t4           # Next column [24-strips,24)
    sw t3, 20(t2)
    # Alternate Dst halves between slices of a single-group block.
.Lmath_ready:
    sltiu a4, a1, 65
    and a4, a4, a3
    srli a1, a1, 4
.Lmath_group:
    bh_group a1
    sw t6, 4(t2)
    bnez a4, .Lmath_high
    bh_math_low
    j .Lmath_entry
.Lmath_high:
    bh_math_high
.Lmath_entry:
    mv a3, a0
.Lmath_k:
    bh_run_mop
    addi a3, a3, -1
    bnez a3, .Lmath_k
    bnez a4, .Lpublish_high
    bh_publish_low
    j .Lmath_next
.Lpublish_high:
    bh_publish_high
.Lmath_next:
    xori a4, a4, 1
    bnez a1, .Lmath_group
    bh_wait 16, 1
    ret
.size bh_split_math, .-bh_split_math

# TRISC2 packs the entire group in one MOP. Dst is column-major by
# 16-wide panel. Each panel's rows are strided on the way to L1.
.global bh_split_pack
.type bh_split_pack, @function
bh_split_pack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    slli t3, a1, 19
    sw t3, 284(t0)
    bh_pack_address a0
    slli t3, a2, 18
    sw t3, 56(t0)
    bh_cfg 15, 64
    bh_panel_stride
    bnez a4, .Lpack_ready
    bh_pack_setup
    bh_record_begin
    bh_record_pack_strip
    bh_record_end
    bh_mop_config
    sw a3, 4(t2)
    li t3, 0x04000080        # Next strip
    sw t3, 20(t2)
    li t3, 0x04020080        # Next column
    sw t3, 32(t2)
    li t3, 0x04040080        # Final column
    sw t3, 28(t2)
.Lpack_ready:
    sltiu t3, a2, 65
    and a4, a4, t3
    srli a2, a2, 4
.Lpack_group:
    bh_group a2
    sw t6, 0(t2)
    bnez a4, .Lpack_high
    bh_pack_low
    bh_run_mop
    bh_release_low
    j .Lpack_next
.Lpack_high:
    bh_pack_high
    bh_run_mop
    bh_release_high
.Lpack_next:
    xori a4, a4, 1
    bnez a2, .Lpack_group
    bh_wait 8, 1
    bh_panel_end
    sw zero, 60(t0)
    sw zero, 56(t0)
    sw zero, 284(t0)
    ret
.size bh_split_pack, .-bh_split_pack
.endif
