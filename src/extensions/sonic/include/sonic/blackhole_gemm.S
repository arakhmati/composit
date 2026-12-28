
# Specialize traversal and memory access at assembly time. The cached panel
# is stationary across the inner loop. Both input streams advance along K.
.if B_OUTER
    .equ OUTER_NOC, B_NOC
    .equ INNER_NOC, A_NOC
    .equ OUTER_L1, B_L1
    .equ INNER_L1, A_L1
.else
    .equ OUTER_NOC, A_NOC
    .equ INNER_NOC, B_NOC
    .equ OUTER_L1, A_L1
    .equ INNER_L1, B_L1
.endif

.macro bh_prefetch dram, coord, l1, bytes
    li s6, \l1
    # A NoC request transfers up to 16 KiB.
    .if \bytes >= 16384
        li a0, \bytes / 16384
        li a1, 16384
6:
        bh_load \dram, \coord, s6, 16384
        add \dram, \dram, a1
        add s6, s6, a1
        addi a0, a0, -1
        bnez a0, 6b
    .endif
    .if \bytes % 16384
        bh_load \dram, \coord, s6, (\bytes % 16384)
        li a1, \bytes % 16384
        add \dram, \dram, a1
    .endif
.endm

.section .text
.option norvc
.global _start
_start:
    j .Lboot
    .org 0x20                    # keep the low firmware scratch words clear
    bh_profile_header
.Lboot:
    bh_init
    li s0, OUTER_TILES
    li s3, DRAM_BASE             # outer operand panel
    li s5, DRAM_BASE             # output tile, on a separate bank
.if INNER_BYTES
    li s4, DRAM_BASE
    bh_prefetch s4, INNER_NOC, INNER_L1, INNER_BYTES
.endif
.Louter:
    li s7, INNER_L1
    li s1, INNER_TILES
    li s4, DRAM_BASE             # inner operand, one sequential pass per panel
.if PANEL_BYTES
    bh_prefetch s3, OUTER_NOC, OUTER_L1, PANEL_BYTES
.endif
.Linner:
    li s2, K_TILES
    li s6, OUTER_L1
    bh_zero
.Ldepth:
.if !PANEL_BYTES
    bh_load s3, OUTER_NOC, s6, OUTER_STEP
    addi s3, s3, OUTER_STEP
.endif
.if !INNER_BYTES
    bh_load s4, INNER_NOC, s7, INNER_STEP
    addi s4, s4, INNER_STEP
.endif
.if B_OUTER
    bh_matmul s7, s6
.else
    bh_matmul s6, s7
.endif
.if PANEL_BYTES
    addi s6, s6, OUTER_STEP
.endif
.if INNER_BYTES
    addi s7, s7, INNER_STEP
.endif
    addi s2, s2, -1
    bnez s2, .Ldepth
    bh_pack C_L1
    li a0, C_L1
    bh_store a0, C_NOC, s5, C_STEP
    addi s5, s5, C_STEP
    addi s1, s1, -1
.if !PANEL_BYTES
    # Only rewind when another output tile needs the same panel.
    beqz s1, .Lnext
    li a0, OUTER_STEP * K_TILES
    sub s3, s3, a0
    j .Linner
.Lnext:
.else
    bnez s1, .Linner
.endif
    addi s0, s0, -1
    bnez s0, .Louter
    li a0, DONE
    li a1, 1
    sw a1, 0(a0)
.Lidle:
    j .Lidle
