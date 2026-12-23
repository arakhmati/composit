.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_WEIGHTS
.section .text
.option norvc

# One 8x16 tile through unpacker 1. The BFP8_B exponent prefix restarts
# after every 128 mantissas, so stream bases in 16-byte units through
# GPR0. STALLWAIT protects WRCFG from the preceding ADDDMAREG on BH.
# This ADDDMAREG also separates WRCFG from the consuming UNPACR.
.macro bh_dot_strip publish
    .ttinsn 0xa2400001      # STALLWAIT configuration unit for scalar unit
    .ttinsn 0xb000007c      # WRCFG GPR0 -> SrcB base (cfg124)
    .ttinsn 0x58000040      # ADDDMAREG GPR0 += GPR1 (nine 16-byte units)
    .if \publish
    .ttinsn 0x428000c1      # Publish SrcB
    .else
    .ttinsn 0x42880081      # Advance SrcB Z only
    .endif
.endm

# Both input formats share the same REPLAY layout: four RHS commands
# ending in publish, two non-final RHS commands, one LHS strip, then
# one final RHS and one final LHS strip. A strip is four commands for
# BFP8_B or eight individual pixel reads for BF16 with step 2.
.macro bh_dot_schedule strips, extra, width
    # Fit one or two strips per panel into the inner MOP loop. Put
    # unmatched panels and a possible odd strip into the prologue.
    bltu t6, \strips, .Ldot_many\@
    sw \strips, 4(t2)
    beq t6, \strips, .Ldot_equal\@
    sub \extra, t6, \strips
    bh_mop_suffix 3, \extra
    sw t3, 8(t2)
.Ldot_equal\@:
    li t3, 0x04000000 | (5 << 14) | ((\width + 1) << 4)
    sw t3, 20(t2)
    j .Ldot_last\@
.Ldot_many\@:
    slli t3, t6, 1
    bltu t3, \strips, .Ldot_wide\@
    srli t3, \strips, 1
    sw t3, 4(t2)
    sub \extra, t6, t3
    beqz \extra, .Ldot_pairs\@
    andi t3, \strips, 1
    beqz t3, .Ldot_even_strips\@
    addi \extra, \extra, \width
    bh_mop_suffix (6 + \width), \extra
    j .Ldot_prefix\@
.Ldot_even_strips\@:
    bh_mop_suffix 3, \extra
.Ldot_prefix\@:
    sw t3, 8(t2)
.Ldot_pairs\@:
    li t3, 0x04000000 | (6 << 14) | (\width << 4)
    sw t3, 20(t2)
    li t3, 0x04000000 | (5 << 14) | ((\width + 1) << 4)
    sw t3, 24(t2)
.Ldot_last\@:
    li t3, 0x04000000 | ((6 + \width) << 14) | ((\width + 1) << 4)
    j .Ldot_set_last\@
.Ldot_wide\@:
    # More than two strips per panel: load SrcA up front.
    bh_mop_suffix 4, t6
    sw t3, 8(t2)
    sw \strips, 4(t2)
    li t3, 0x04000000 | (6 << 14) | (\width << 4)
    sw t3, 20(t2)
    li t3, 0x04000000 | ((7 + \width) << 14) | (\width << 4)
.Ldot_set_last\@:
    sw t3, 28(t2)
    sw t3, 32(t2)
.endm

.global bh_bfp_dot_unpack
.type bh_bfp_dot_unpack, @function
bh_bfp_dot_unpack:
    li a6, 0
.global bh_bfp_dot_stream
.type bh_bfp_dot_stream, @function
bh_bfp_dot_stream:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    srli a0, a0, 4
    addi a0, a0, -1
    srli a1, a1, 4
    addi a1, a1, -1
    srli a3, a3, 4          # Panels of 16 columns
    li t3, 9
    sw t3, 4(t1)
    bh_cfg 57, 256
    bh_cfg 59, 128
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016
    bh_cfg 72, 6
    bh_cfg 112, 0x00800016
    bh_cfg 120, 6
    bnez a6, .Ldot_loaded
    bh_record_begin
    .ttinsn 0x040000f1      # REPLAY [0,15)
    .rept 3
    .ttinsn 0x42088081      # RHS advance both Z counters
    .endr
    .ttinsn 0x420200c1      # Publish SrcA, advance K
    .rept 2
    .ttinsn 0x42088081
    .endr
    bh_dot_strip 0
    .ttinsn 0x420200c1
    bh_dot_strip 1
    bh_record_end
.Ldot_loaded:
    li t3, 0x54600005       # Reset both operands' Z after each K tile
    sw t3, 12(t2)
    li t3, 0x02000000
    sw t3, 16(t2)
.Ldot_slice:
    mv a6, a2
    bleu a2, a5, 1f
    mv a6, a5
1:
    sw a6, 0(t2)
    mv a7, a3
.Ldot_group:
    bh_group a7
    slli t3, t6, 16
    or t3, t3, a6
    sw t3, 260(t0)          # X=256, Y=tiles in slice, Z=panels
    sw a1, 304(t0)
    sw a0, 0(t1)            # Reuse LHS for each group
    li t3, 0x02000000
    sw t3, 8(t2)
    sw t3, 24(t2)
    bh_dot_schedule a4, t5, 4
    li t3, 16
    bne a3, t3, .Ldot_common
    # A 256-column block has one K slice and four groups. Advance
    # across consecutive weight groups and reuse the whole LHS slice.
    sw a0, 16(t1)
    sw zero, 20(t1)
    sw a1, 8(t1)
    li t3, 68
    mul t3, a6, t3
    sw t3, 12(t1)
    bh_run_mop
    bh_reset_unpack_y
    li a7, 3
.Ldot_extra:
    .ttinsn 0x58000144      # GPR0 = GPR4 + GPR5
    .ttinsn 0x580020c2      # GPR2 += GPR3
    .ttinsn 0xa2400001
    .ttinsn 0xb002004c      # WRCFG GPR2 -> SrcA base
    .ttinsn 0x02000000
    bh_run_mop
    bh_reset_unpack_y
    addi a7, a7, -1
    bnez a7, .Ldot_extra
    j .Ldot_drain
.Ldot_common:
    # For uniform RHS groups the MOP and unpack descriptors are
    # invariant. Advance both bases in the Tensix stream so later
    # slices can be queued before the previous reads finish.
    beq a3, t6, .Ldot_even
    bne a7, t6, .Ldot_single
.Ldot_even:
    beq a2, a6, .Ldot_first
    remu t3, a2, a6
    bnez t3, .Ldot_single
.Ldot_first:
    bh_run_mop
    bh_reset_unpack_y
    sub a2, a2, a6
    or t3, a2, a7
    beqz t3, .Ldot_drain
    mul t3, t6, a6
    slli t4, t3, 4
    add t3, t3, t4
    sw a1, 8(t1)            # GPR2 = RHS base
    sw t3, 12(t1)           # GPR3 = RHS stride
    beqz a7, .Ldot_next
    sw a0, 16(t1)           # GPR4 = start of current LHS slice
    sw zero, 20(t1)
    mul t3, a6, a4
    slli t4, t3, 3
    add t3, t3, t4
    sw t3, 24(t1)           # GPR6 = LHS slice stride
.Ldot_upper:
    .ttinsn 0x58000144      # GPR0 = GPR4 + GPR5, rewind LHS
    .ttinsn 0x580020c2      # GPR2 += GPR3
    .ttinsn 0xa2400001
    .ttinsn 0xb002004c      # WRCFG GPR2 -> SrcA base
    .ttinsn 0x58004184      # GPR4 += GPR6
    bh_run_mop
    bh_reset_unpack_y
    beqz a2, .Ldot_drain
.Ldot_next:
    .ttinsn 0x580020c2
    .ttinsn 0xa2400001
    .ttinsn 0xb002004c
    .ttinsn 0x02000000      # Delay WRCFG consumer by one instruction
    bh_run_mop
    bh_reset_unpack_y
    sub a2, a2, a6
    bnez a7, .Ldot_upper
    bnez a2, .Ldot_next
.Ldot_drain:
    bh_wait 6, 1
    j .Ldot_end
.Ldot_single:
    bh_run_mop
    bh_reset_unpack_y
    bh_wait 6, 1            # Finish both L1 reads before updating bases
    mul t3, a6, t6
    add a1, a1, t3
    slli t3, t3, 4
    add a1, a1, t3          # 17 units per RHS 16x16
    bnez a7, .Ldot_group
    sub a2, a2, a6
    beqz a2, .Ldot_end
    mul t3, a6, a4
    add a0, a0, t3
    slli t3, t3, 3
    add a0, a0, t3          # Nine units per LHS 8x16
    j .Ldot_slice
.Ldot_end:
    bh_cfg 57, 0
    bh_cfg 59, 0x100
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    bh_cfg 86, 0x00100010
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_bfp_dot_stream, .-bh_bfp_dot_stream
.size bh_bfp_dot_unpack, .-bh_bfp_dot_unpack

# Both BF16 paths use one SrcA REPLAY suffix per K iteration.
# Dense BF16 can publish the whole SrcB bank with just one UNPACR.
.global bh_bf16_dot_unpack
.type bh_bf16_dot_unpack, @function
bh_bf16_dot_unpack:
    slli a6, a4, 3          # Pixels in a 16-channel panel
    li a7, 0                # Contiguous K slices instead of nine pointers
    j .Lbf16_setup
.size bh_bf16_dot_unpack, .-bh_bf16_dot_unpack

# One sampled panel stream, with the same pointer-array convention as
# the nine-tap path. A negative step selects a single contiguous stream.
.global bh_bf16_sample_unpack
.type bh_bf16_sample_unpack, @function
bh_bf16_sample_unpack:
    lw a0, 0(a0)
    neg a7, a7
    j .Lbf16_setup
.size bh_bf16_sample_unpack, .-bh_bf16_sample_unpack

.global bh_bf16_spatial_unpack
.type bh_bf16_spatial_unpack, @function
bh_bf16_spatial_unpack:
.Lbf16_setup:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    srli a3, a3, 4
    srli a1, a1, 4
    addi a1, a1, -1
    bh_cfg 57, 256
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016
    bh_cfg 72, 6
    bh_cfg 120, 5
    bh_mop_config
    andi t3, a7, 1
    bnez t3, .Lbf16_dense
    bnez a7, .Lbf16_strided
.Lbf16_dense:

    # SETADCXX X=0..strips*128-1, Y stride = panel_pixels * 16.
    li t3, 0x5e3ffc00
    slli t4, a4, 17
    add t3, t3, t4
    li t4, 0xffe40000
    sw t3, 0(t4)
    slli t3, a6, 20
    ori t3, t3, 0x15
    sw t3, 448(t0)
    bh_record_begin
    .ttinsn 0x04000041      # [0,4) RHS
    .rept 3
    .ttinsn 0x42088081
    .endr
    .ttinsn 0x420200c1
    bh_record_end
    li t3, 1
    sw t3, 4(t2)
    li t3, 0x428200c1       # Publish all strips and advance SrcB Y
    sw t3, 8(t2)
    li t3, 0x54200005       # Reset SrcA Z
    sw t3, 12(t2)
    j .Lbf16_ready
.Lbf16_strided:
    # SrcB Y walks pixels two at a time, Z advances to the next
    # channel panel only after the final pixel in the strip group.
    bh_lhs1
    bh_cfg 59, 32
    bh_cfg 112, 0x00100015
    sw a6, 452(t0)
    bh_record_begin
    .ttinsn 0x040001a1      # [0,26)
    .rept 3
    .ttinsn 0x42088081
    .endr
    .ttinsn 0x420200c1
    .rept 2
    .ttinsn 0x42088081
    .endr
    .rept 8
    .ttinsn 0x428c0081
    .endr
    .ttinsn 0x420200c1      # [14,23) final panel and strip
    .rept 7
    .ttinsn 0x428c0081      # L1 Y += 2, SrcB Z += 1
    .endr
    .ttinsn 0x428080c1      # Publish SrcB and advance L1 Z
    .ttinsn 0x54200005      # Reset both RHS Z counters
    .ttinsn 0x54400004      # Reset SrcB Z
    .ttinsn 0x51400002      # Reset LHS Y
    bh_record_end
    li t3, 0x0405c030       # [23,26) counter resets
    sw t3, 12(t2)
.Lbf16_ready:
    # Stage a common MOP for equal-sized groups. No per-tap drain:
    # base addresses are updated in program order by the Tensix pipe.
    mv t5, a4
    li a4, 9
    bgtz a7, .Lbf16_groups
    divu a4, a2, a5
    remu t3, a2, a5
    bnez t3, .Lbf16_partial
    li t3, 32
    bgtu a4, t3, .Lbf16_partial
.Lbf16_groups:
    li t6, 4
    bleu a3, t6, 1f
    andi t3, a3, 3
    bnez t3, .Lbf16_partial
    j 2f
1:  mv t6, a3
2:  andi t4, a7, 1
    bnez t4, .Lbf16_dense_rhs
    bnez a7, 1f
.Lbf16_dense_rhs:
    bh_mop_suffix 4, t6
    sw t3, 20(t2)
    sw t3, 28(t2)
    sw t3, 32(t2)
    j 2f
1:  bh_dot_schedule t5, a2, 8
2:
    sw a5, 0(t2)
    slli t3, t6, 16
    or t3, t3, a5
    sw t3, 260(t0)
    mul t3, t6, a5
    slli t4, t3, 4
    add t3, t3, t4
    sw a1, 0(t1)            # GPR0 = RHS base
    sw t3, 4(t1)            # GPR1 = 17 units per 16x16 tile
    mul a6, a6, a5
    slli a6, a6, 5          # Byte stride between BF16 dot slices
    mv t5, a4
    addi t4, t1, 16         # GPR4 onwards, one LHS base per slice
.Lbf16_bases:
    blez a7, 1f
    lw t3, 0(a0)
    addi a0, a0, 4
    j 2f
1:  mv t3, a0
    add a0, a0, a6
2:  srli t3, t3, 4
    addi t3, t3, -1
    sw t3, 0(t4)
    addi t4, t4, 4
    addi t5, t5, -1
    bnez t5, .Lbf16_bases
    li t3, 0xb004007c       # WRCFG GPR4 -> SrcB base
    li t4, 0xffe40000
    li t5, 1 << 16
.Lbf16_run:
    sw t3, 0(t4)
    mv a7, a3
.Lbf16_more:
    .ttinsn 0xa2400001      # Wait for previous ADDDMAREG
    .ttinsn 0xb000004c      # WRCFG GPR0 -> SrcA base
    .ttinsn 0x58000040      # Advance GPR0 by one RHS group
    bh_run_mop
    bh_reset_unpack_y
    .ttinsn 0x54400001      # Reset LHS Z for step 2
    sub a7, a7, t6
    bnez a7, .Lbf16_more
    add t3, t3, t5
    addi a4, a4, -1
    bnez a4, .Lbf16_run
    bh_wait 6, 1
    j .Lbf16_end

.Lbf16_partial:
    andi t3, a7, 1
    bnez t3, .Lbf16_tail_rhs
    beqz a7, .Lbf16_tail_rhs
    sw t5, 4(t2)
    li t3, 0x04018080       # [6,14) eight strided pixels
    sw t3, 20(t2)
    li t3, 0x0403c080       # [15,23) final strip
    j 1f
.Lbf16_tail_rhs:
    li t3, 0x428200c1
    sw t3, 20(t2)
1:  sw t3, 28(t2)
    sw t3, 32(t2)
    # A short second group or final K slice changes the exponent
    # prefix length. Reconfigure the descriptor between groups.
    li a4, 0
    blez a7, .Lbf16_slice
    mv a4, a0
    addi a6, a0, 36
.Lbf16_tap:
    lw a0, 0(a4)
    addi a4, a4, 4
.Lbf16_slice:
    srli t3, a0, 4
    addi t3, t3, -1
    sw t3, 496(t0)
    mv a7, a3
    mv t5, a2
    bleu a2, a5, 1f
    mv t5, a5
1:  sw t5, 0(t2)
.Lbf16_group:
    bh_group a7
    bh_mop_suffix 4, t6
    sw t3, 8(t2)
    slli t3, t6, 16
    or t3, t3, t5
    sw t3, 260(t0)
    sw a1, 304(t0)
    bh_run_mop
    bh_reset_unpack_y
    .ttinsn 0x54400001
    bh_wait 6, 1
    mul t3, t5, t6
    slli t4, t3, 4
    add a1, a1, t3
    add a1, a1, t4
    bnez a7, .Lbf16_group
    bnez a4, .Lbf16_next_tap
    sub a2, a2, t5
    mul t3, t5, a6
    slli t3, t3, 5
    add a0, a0, t3
    bnez a2, .Lbf16_slice
    j .Lbf16_end
.Lbf16_next_tap:
    # caller provides exactly nine pointers
    bltu a4, a6, .Lbf16_tap
.Lbf16_end:
    bh_lhs8
    bh_cfg 113, 1
    j .Ldot_end
.size bh_bf16_spatial_unpack, .-bh_bf16_spatial_unpack

# Encode a run of up to 55 normal pixels with one or two REPLAYs.
.macro bh_win_run n, first, second
    li \first, 0x02000000
    mv \second, \first
    beqz \n, 2f
    li t3, 28
    bleu \n, t3, 1f
    li \second, 0x040101c0
    addi \n, \n, -28
1:  li \first, 0x04010000
    slli \n, \n, 4
    add \first, \first, \n
2:
.endm

# Each invocation takes up to t6 rows from the mask in t3. The MOP
# count is encoded as rows minus one. Any unused groups stay NOPs.
.macro bh_win_part part
    bltu a4, t6, 1f
    or \part, t3, t4
    sub a4, a4, t6
    srl t3, t3, t6
    j 2f
1:  slli a4, a4, 16
    or \part, t3, a4
    li t3, 0x01000000
    or \part, \part, t3
    j .Lwin_config
2:
.endm

# One contiguous 56-pixel row per 16-channel face. The four
# faces of each tap use the same strides and form one REPLAY.
.global bh_bf16_row56_unpack
.type bh_bf16_row56_unpack, @function
bh_bf16_row56_unpack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 57, 256
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016
    bh_cfg 65, 0x00040004
    bh_cfg 72, 6
    slli a2, a2, 20         # L1 Y advances one full panel
    ori a2, a2, 0x15
    sw a2, 448(t0)
    bh_cfg 120, 5
    .ttinsn (0x5e400000 | (895 << 10))
    srli a0, a0, 4
    srli a1, a1, 4
    addi a0, a0, -1
    addi a1, a1, -1
    sw a0, 0(t1)
    sw a1, 8(t1)
    li t3, 2                # One 16-channel BF16 pixel
    sw t3, 4(t1)
    li t3, 272              # 16 BFP8_B weight tiles per tap
    sw t3, 12(t1)
    li t3, 110              # Next row, two pixels back
    sw t3, 16(t1)
    bh_record_begin
    .ttinsn 0x04000191      # Four 6-word faces and a Y reset
    .rept 4
        .ttinsn 0x428200c1
        .rept 3
            .ttinsn 0x42088081
        .endr
        .ttinsn 0x420200c1
        .ttinsn 0x54600005
    .endr
    bh_reset_unpack_y
    bh_record_end
    .rept 3
        .irp step, 1, 1, 4
            .ttinsn 0xa2400001
            .ttinsn 0xb000007c
            .ttinsn 0xb002004c
            .ttinsn (0x58000000 | (\step << 6))
            .ttinsn 0x580020c2
            .ttinsn 0x04000190
        .endr
    .endr
    bh_wait 6, 1
    j .Lbf16_end
.size bh_bf16_row56_unpack, .-bh_bf16_row56_unpack

# Negative tile count selects groups of four K tiles. Each group spans
# all nine taps. Both entry points use the same window and MOP schedules.
.global bh_bf16_grouped_unpack
.type bh_bf16_grouped_unpack, @function
bh_bf16_grouped_unpack:
    neg a2, a2
.size bh_bf16_grouped_unpack, .-bh_bf16_grouped_unpack

.global bh_bf16_window_unpack
.type bh_bf16_window_unpack, @function
bh_bf16_window_unpack:
    addi sp, sp, -48
    sw s0, 0(sp)
    sw s1, 4(sp)
    sw s2, 8(sp)
    sw s3, 12(sp)
    sw s4, 16(sp)
    sw s5, 20(sp)
    sw s6, 24(sp)
    sw s7, 28(sp)
    sw s8, 32(sp)
    sw s9, 36(sp)
    sw s10, 40(sp)
    sw s11, 44(sp)
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    li s0, 0xffe40000
    bh_cfg 57, 256
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016
    bh_cfg 72, 6
    bh_cfg 120, 5
    srli t5, a6, 16
    andi a6, a6, 255
    li t3, 1
    bne t5, t3, .Lwin_regular
    li t3, 7
    bne a4, t3, .Lwin_regular
    # Seven strips can cover complete rows at strides of one. Check
    # the starting column and image seam before taking the short path.
    li t3, 7
    beq a6, t3, 1f
    li t3, 56
    beq a6, t3, 1f
    li t4, 28
    beq a6, t4, 1f
    li t4, 14
    bne a6, t4, .Lwin_regular
    # A 14x14 image lasts 3.5 blocks. In every second image
    # the first full block begins two rows in, at pixel 28.
    li t3, 28
1:  remu t4, a7, t3
    bnez t4, .Lwin_regular
    # Command slots not used by the aligned rows keep their NOPs.
    # The final UNPACR in the common K loop publishes SrcB.
    li s2, 0x02000000
    mv s3, s2
    mv s4, s2
    mv s5, s2
    mv s8, s2
    mv s9, s2
    mv s10, s2
    mv s6, s2
    mv s7, s2
    divu t3, a7, a6
    sub t6, a6, t3
    li t3, 7
    beq a6, t3, .Lwin7
    li t3, 14
    beq a6, t3, .Lwin14
    # One row at width 56 or two at width 28.
    li t3, 0x5e3ffc00
    slli t4, a6, 14
    add t3, t3, t4
    sw t3, 0(s0)
    slli t3, a6, 5
    sw t3, 236(t0)          # SrcB Z stride, one row
    addi t3, a6, 1
    slli t3, t3, 20
    ori t3, t3, 0x15
    sw t3, 448(t0)          # L1 Y stride includes the pad pixel
    li t3, 28
    bne a6, t3, .Lwin_config
    li s2, 0x428a0081
    j .Lwin_config
.Lwin14:
    # Blackhole's four-row BF16 bursts must start at aligned SrcB
    # rows. For each pair, load 14 pixels, two singles and another
    # 12 pixels. Y counts one input pixel and Z counts five.
    bh_cfg 112, 0x00100015
    bh_cfg 113, 5
    bh_cfg 59, 32
    bh_record_begin
    .ttinsn 0x04000101      # Record both 14-pixel pairs
    .ttinsn 0x5e437c00      # SETADCXX 14 pixels
    .ttinsn 0x42818081
    .ttinsn 0x5058000e      # SETADC SrcB row 14
    .ttinsn 0x5e403c00      # SETADCXX one pixel
    .ttinsn 0x428a0081
    .ttinsn 0x428a0081
    .ttinsn 0x5e42fc00      # SETADCXX 12 pixels
    .ttinsn 0x42870081
    .ttinsn 0x5058001c      # SETADC SrcB row 28
    .ttinsn 0x5e437c00      # SETADCXX 14 pixels
    .ttinsn 0x42818081
    .ttinsn 0x5058002a      # SETADC SrcB row 42
    .ttinsn 0x5e403c00      # SETADCXX one pixel
    .ttinsn 0x428a0081
    .ttinsn 0x428a0081
    .ttinsn 0x5e42fc00      # SETADCXX 12 pixels
    bh_record_end
    li s2, 0x04000090      # First two rows
    li s4, 0x04024070      # Last two rows without publish
    li t3, 2
    bne t6, t3, .Lwin_config
    li s3, 0x554000c0      # Skip 15 pixels between images
    j .Lwin_config
.Lwin7:
    # Four rows fill 28 pixels. Each row unpacks zero to three
    # singles until the SrcB position is a multiple of four, then
    # issues a single burst for the remainder. Both Z steps of two
    # in L1 and Y steps of one can span the row and its pad.
    bh_cfg 112, 0x00100015
    bh_cfg 113, 4
    bh_cfg 59, 32
    bh_record_begin
    .ttinsn 0x04000151      # Record four 7-pixel rows
    .ttinsn 0x5e41bc00      # SETADCXX seven pixels
    .ttinsn 0x42990081
    .ttinsn 0x55404000      # Step SrcB Z by four
    .ttinsn 0x5e403c00      # SETADCXX one pixel
    .ttinsn 0x428a0081
    .ttinsn 0x5e417c00      # SETADCXX six pixels
    .ttinsn 0x42968081
    .ttinsn 0x55404000      # Step SrcB Z by four
    .ttinsn 0x5e403c00      # SETADCXX one pixel
    .ttinsn 0x428a0081
    .ttinsn 0x428a0081
    .ttinsn 0x5e413c00      # SETADCXX five pixels
    .ttinsn 0x428c8081
    .ttinsn 0x55404000      # Step SrcB Z by four
    .ttinsn 0x5e403c00      # SETADCXX one pixel
    .ttinsn 0x428a0081
    .ttinsn 0x428a0081
    .ttinsn 0x428a0081
    .ttinsn 0x5e40fc00      # SETADCXX four pixels
    .ttinsn 0x42828081
    .ttinsn 0x55404000      # Step SrcB Z by four
    bh_record_end
    # Reuse the 21-word sequence twice. Omit the last UNPACR
    # and INCADCZW in the second half so the common publish reads
    # the final four pixels. Split the appropriate REPLAY at the
    # image seam to skip eight more input pixels.
    li s2, 0x04000150
    li s5, 0x04000130
    addi t3, t6, -1
    andi t3, t3, 3
    slli t3, t3, 3
    li t4, 0x150e0803       # Prefix lengths after rows 1..4
    srl t3, t4, t3
    andi t3, t3, 255
    slli t4, t3, 4
    li t5, 0x04000000
    add t5, t5, t4
    slli t3, t3, 14
    sub t3, t3, t4
    li t4, 4
    bgtu t6, t4, 1f
    beq t6, t4, 2f
    add s4, s2, t3
    mv s2, t5
2:  li s3, 0x55400080
    j .Lwin_config
1:  add s9, s5, t3
    mv s5, t5
    li s8, 0x55400080
    j .Lwin_config
.Lwin_regular:
    bh_lhs1
    bh_cfg 59, 32
    bh_cfg 112, 0x00100015
    add t3, a6, t5
    sw t3, 452(t0)          # LHS Z stride = width + step (in pixels)
    addi t5, t5, -1
    srl a6, a6, t5          # Output width
    slli a4, a4, 3          # Total output pixels
    li t6, 0x428a0081       # Normal step: L1 Y += 1, SrcB Z += 1
    li s4, 0x428c0081       # Row seam: Y += 2
    li s1, 0x428c8081       # Image seam: Y += 2, Z += 1
    beqz t5, 1f
    mv t6, s4               # Stride 2: Y += 2
    mv s4, s1               # Row seam: Y += 2, Z += 1
    li s1, 0x428b0081       # Image seam: Y += 1, Z += 2
1:
    mv s11, s4              # Regular seam even when the first crosses images
    # Record one run of ordinary LHS pixels in slots [4,32).
    bh_record_begin
    .ttinsn 0x040101c1
    .rept 28
    sw t6, 0(s0)
    .endr
    bh_record_end
    # First partial row, full interior rows, trailing partial row.
    # The very last pixel is always a single publish instruction.
    divu t5, a7, a6
    remu t3, a7, a6
    sub t6, a6, t3
    sub t5, a6, t5          # Rows to end of image
    li s5, 0x02000000
    mv s6, s5
    mv s7, s5
    mv s8, s5
    mv s9, s5
    mv s10, s5
    bgtu a4, t6, .Lwin_seam
    mv s4, s5
    addi a4, a4, -1
    bh_win_run a4, s2, s3
    j .Lwin_config
.Lwin_seam:
    sub a4, a4, t6
    addi t6, t6, -1
    bh_win_run t6, s2, s3
    addi t5, t5, -1
    bnez t5, 1f
    mv s4, s1
    mv t5, a6
1:  addi a4, a4, -1
    remu t6, a4, a6
    divu a4, a4, a6
    bh_win_run t6, s6, s7
    beqz a4, .Lwin_config
    # Template 0 issues ow-1 normal pixels then either a row seam
    # or an image seam according to one bit of the MOP mask per row.
    addi a4, a4, -1
    li t3, 28
    bgtu a6, t3, .Lwin_wide
    addi t5, t5, -1
    li t3, 1
    sll t3, t3, t5
    sll t4, t3, a6
    or t3, t3, t4
    slli t3, t3, 16
    srli t3, t3, 16
    mv t6, t3
    li t3, 1
    sw t3, 4(t2)
    li t3, 0x0400fff0
    slli t4, a6, 4
    add t3, t3, t4
    sw t3, 12(t2)
    sw t3, 28(t2)
    sw s11, 8(t2)
    sw s1, 32(t2)
    # Split the interior into groups of 7..28 pixels. Interleave
    # each group with one RHS panel to overlap SrcA and SrcB.
    mv t3, t6
    li t6, 1
    li t4, 0x01000000
    li t5, 7
    bne a6, t5, 1f
    li t6, 2
    li t4, 0x01010000
1:  bh_win_part s5
    bh_win_part s8
    bh_win_part s9
    bh_win_part s10
    j .Lwin_config
.Lwin_wide:
    # A 56-pixel row can occur at most once between the partial rows.
    li s5, 0x01000000
    li t3, 2
    sw t3, 4(t2)
    li t3, 0x040101c0
    sw t3, 12(t2)
    addi t3, t3, -16
    sw t3, 16(t2)
    mv t3, s11
    addi t5, t5, -1
    bnez t5, 1f
    mv t3, s1
1:  sw t3, 20(t2)
    li t3, 0x02000000
    sw t3, 24(t2)
.Lwin_config:
    # GPR0 is the LHS K cursor. Reload it from GPR4..12 for each
    # tap and each SrcA group. GPR2 advances through packed filters.
    slli a5, a5, 1
    sw a5, 4(t1)
    li s11, 1
    bgez a2, 1f
    neg s11, a2
    srli s11, s11, 2
    li a2, 4
    slli t3, a5, 2
    sw t3, 68(t1)           # GPR17 = distance to next 64-channel slice
1:  srli a1, a1, 4
    addi a1, a1, -1
    sw a1, 8(t1)
    sw zero, 52(t1)         # GPR13 = LHS slice offset
    addi a4, t1, 16
    addi a5, t1, 52
.Lwin_base:
    lw t3, 0(a0)
    srli t3, t3, 4
    addi t3, t3, -1
    sw t3, 0(a4)
    addi a0, a0, 4
    addi a4, a4, 4
    bne a4, a5, .Lwin_base
    srli a3, a3, 4
    bh_group a3
    mv a0, t6
    slli t3, t6, 16
    or t3, t3, a2
    sw t3, 56(t1)
    mul t3, t6, a2
    li t4, 17
    mul t3, t3, t4
    sw t3, 12(t1)
    # For a single group, a1 can flag narrow output rows.
    li a1, 28
    sltu a1, a6, a1
    beqz a3, .Lwin_begin
    mv a1, a3
    slli t3, a3, 16
    or t3, t3, a2
    sw t3, 60(t1)
    mul t3, a3, a2
    li t4, 17
    mul t3, t3, t4
    sw t3, 64(t1)
.Lwin_begin:
    li a4, 0x58000344       # GPR0 = GPR4 + GPR13 (slice offset)
    li a5, 0x5800034d
.Lwin_tap:
    mv s1, a0
    .ttinsn 0xb00e0041      # WRCFG first group descriptor
    li a6, 0x580020c2       # Advance by first group bytes / 16
    mv a7, a3
.Lwin_group:
    # Publish SrcA on the last of up to four commands. Keep the rest
    # as NOPs to preserve the order of the interleaved LHS commands.
    li t3, 0x02000000
    mv t4, t3
    mv t5, t3
    mv t6, s1
    li s1, 0x420200c1
    addi t6, t6, -1
    beqz t6, 1f
    mv t3, s1
    li s1, 0x42088081
    addi t6, t6, -1
    beqz t6, 1f
    mv t4, t3
    mv t3, s1
    addi t6, t6, -1
    beqz t6, 1f
    mv t5, t4
    mv t4, s1
1:
    # A short row fits a second partial or an interior row before
    # the next SrcA face. Interleave these commands once per window.
    bnez a3, .Lwin_reuse
    beqz a1, .Lwin_reuse
    mv t6, t3
    mv t3, s3
    mv s3, s4
    mv s4, s5
    mv s5, s8
    mv s8, s9
    mv s9, t5
    mv t5, t4
    mv t4, t6
.Lwin_reuse:
    sw a4, 0(s0)
    .ttinsn 0xa2400001
    .ttinsn 0xb002004c
    sw a6, 0(s0)
    mv t6, a2
.Lwin_k:
    .ttinsn 0xa2400001
    .ttinsn 0xb000007c
    .ttinsn 0x58000040
    sw s1, 0(s0)
    sw s2, 0(s0)
    sw t3, 0(s0)
    sw s3, 0(s0)
    sw s4, 0(s0)
    sw t4, 0(s0)
    sw s5, 0(s0)
    sw t5, 0(s0)
    sw s8, 0(s0)
    sw s9, 0(s0)
    sw s10, 0(s0)
    sw s6, 0(s0)
    sw s7, 0(s0)
    .ttinsn 0x428000c1      # Final pixel, publish SrcB
    .ttinsn 0x54600005      # Reset both Z counters
    .ttinsn 0x50440000      # Reset LHS Y
    addi t6, t6, -1
    bnez t6, .Lwin_k
    bh_reset_unpack_y
    beqz a7, .Lwin_next
    li a7, 0
    mv s1, a1
    .ttinsn 0xb00f0041
    li a6, 0x58002402       # GPR2 += GPR16
    j .Lwin_group
.Lwin_next:
    addi a4, a4, 1
    bne a4, a5, .Lwin_more
    addi s11, s11, -1
    beqz s11, .Lwin_done
    .ttinsn 0x5800d44d      # GPR13 += GPR17. RHS now points at the next slice.
    li a4, 0x58000344
.Lwin_more:
    # With one SrcA group, all taps share the descriptor and commands.
    beqz a3, .Lwin_reuse
    j .Lwin_tap
.Lwin_done:
    bh_wait 6, 1
    lw s0, 0(sp)
    lw s1, 4(sp)
    lw s2, 8(sp)
    lw s3, 12(sp)
    lw s4, 16(sp)
    lw s5, 20(sp)
    lw s6, 24(sp)
    lw s7, 28(sp)
    lw s8, 32(sp)
    lw s9, 36(sp)
    lw s10, 40(sp)
    lw s11, 44(sp)
    addi sp, sp, 48
    j .Lbf16_end
.size bh_bf16_window_unpack, .-bh_bf16_window_unpack
.endif
.endif
