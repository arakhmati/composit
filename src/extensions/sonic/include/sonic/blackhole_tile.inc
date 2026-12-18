
# Compute one 8x16 result tile from L1. The caller counts completed
# tiles once per projection. a3 is the positive number of K tiles.
.section .text
.option norvc
.global bh_tile
.type bh_tile, @function
bh_tile:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_zero
.Ltile_depth:
    bh_matmul a0, a1, 0
    addi a0, a0, 512
    addi a1, a1, 1024
    addi a3, a3, -1
    bnez a3, .Ltile_depth
    bh_pack_reg a2
    ret
.size bh_tile, .-bh_tile
