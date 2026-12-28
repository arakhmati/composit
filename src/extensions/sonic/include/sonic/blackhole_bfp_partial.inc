.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_WEIGHTS
.section .text
.option norvc

# Include after blackhole_bfp_reduce.inc for the shared MOP macros.
# a0 tiles, a1 columns, a2 strips, a3 physical slice width, a4 TTNN
# partial width, a5 aligned output. Both widths count 16-channel faces.
.macro bh_partial_math_function name, step, stream
.global \name
.type \name, @function
\name:
    li a6, 0
.global \stream
.type \stream, @function
\stream:
    addi sp, sp, -32
    sw s0, 0(sp)
    sw s1, 4(sp)
    sw s2, 8(sp)
    sw s3, 12(sp)
    sw s4, 16(sp)
    sw s5, 20(sp)
    sw s6, 24(sp)
    sw s7, 28(sp)
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    li a7, 0xffe80000
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00200000
    bh_cfg 18, 0
    bh_cfg 70, 0x551         # BF16 Dst through the BF16 L1 accumulator
    .ttinsn 0x5e803c00       # PACR reads one 16-element row
    .ttinsn 0xb2260004       # Step Dst four rows
    .ttinsn 0xb2270020       # Reset Dst after the final PACR
    bh_reduce_setup \step, a6

    # Each physical slice supplies the low 64 columns followed by any
    # remaining panels. Dst holds both halves across slice boundaries.
    srli a1, a1, 4
    bh_group a1
    mv a6, t6
    bnez a1, 1f
    mv a3, a0                # Single group sees uninterrupted K
1:  li s0, 0                 # First accumulation overwrites scratch
    mv s1, a4                # K left before the next L1 boundary
    li s7, 0
.Lpartial_slice\@:
    mv s2, a3
    bleu a3, a0, 1f
    mv s2, a0
1:  sub a0, a0, s2
    li s6, 0
    mv t6, a6
    .ttinsn 0xb2010000
.Lpartial_group\@:
    # Drain the MOP expander only when changing its inner trip count.
    beq t6, s7, 1f
    sw zero, 8(a7)
    lw t3, 8(a7)
    andi t3, t3, 0
    sw t6, 4(t2)
    mv s7, t6
1:  mv s3, s2                # Tiles remaining in this source group
    mv s4, s1                # Tiles remaining in the active partial
    mv s5, s0                # Packer L1 accumulation flag
.Lpartial_segment\@:
    bne s4, a4, .Lpartial_reuse\@
    bnez s6, 1f
    .ttinsn 0x10100000
    j .Lpartial_reuse\@
1:  .ttinsn 0x10100001
.Lpartial_reuse\@:
    # Stop at whichever boundary comes first. A partial can span
    # several slices and a single slice can contain multiple partials.
    mv t6, s3
    bleu s3, s4, 1f
    mv t6, s4
1:  sub s3, s3, t6
    sub s4, s4, t6
    bh_reduce_k t6, \step
    beqz s4, .Lpartial_pack\@
    bnez a0, .Lpartial_next_group\@
.Lpartial_pack\@:

    # Pack the active group contiguously, preserving the 16-column
    # panel and strip order required by the final broadcast bias.
    sw s5, 284(t0)
    mv t6, a5
    beqz s6, 1f
    slli t3, a2, 10          # Skip four panels of 256 bytes per strip
    add t6, t6, t3
    .ttinsn 0x50840200
1:  bh_pack_address t6
    mul t3, a2, s7
    slli t3, t3, 3           # Two PACRs per 8x16 strip
    la t4, .Lpartial_done\@
    sub t4, t4, t3
    .ttinsn 0xa2020010
    jr t4
    .rept 63
    .ttinsn 0x41008000
    .endr
    .ttinsn 0x41010001
.Lpartial_done\@:
    bh_wait 8, 1
    li s5, 0x80000           # Subsequent partials accumulate in L1
    mv s4, a4
    bnez s3, .Lpartial_segment\@
.Lpartial_next_group\@:
    bnez s6, .Lpartial_next_slice\@
    beqz a1, .Lpartial_next_slice\@
    li s6, 1
    mv t6, a1
    .ttinsn 0xb2010200
    j .Lpartial_group\@
.Lpartial_next_slice\@:
    mv s1, s4
    mv s0, s5
    bnez a0, .Lpartial_slice\@
    .ttinsn 0xb2010000
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 70, 1
    bh_cfg 71, 0
    lw s0, 0(sp)
    lw s1, 4(sp)
    lw s2, 8(sp)
    lw s3, 12(sp)
    lw s4, 16(sp)
    lw s5, 20(sp)
    lw s6, 24(sp)
    lw s7, 28(sp)
    addi sp, sp, 32
    ret
.size \stream, .-\stream
.size \name, .-\name
.endm

bh_partial_math_function bh_partial_math, BH_REDUCE_STEP, bh_partial_stream
.ifdef SONIC_BFP8_FOLDED
bh_partial_math_function bh_partial_math_k16, 1, bh_partial_stream_k16
.endif

.endif
.endif
