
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

.ifdef SONIC_ROW_INPUT
# Row-major LHS. The descriptor's X dimension is the input pitch in
# floats (a4), while SETADCXX requests only 16 floats from each row.
.global bh_tile_rows
.type bh_tile_rows, @function
bh_tile_rows:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_lhs1
    bh_cfg 59, 64            # SrcB channel 1 Z stride, in bytes
    slli t3, a4, 16
    ori t3, t3, 0x10         # Uncompressed FP32
    sw t3, 448(t0)           # Config 112, LHS row pitch
    slli t3, a5, 19          # Pack_L1_Acc adds this FP32 slice in L1
    sw t3, 284(t0)           # Config 71, packer context 0
    bh_zero
.Lrow_depth:
    bh_matmul a0, a1, 0, 1
    addi a0, a0, 64
    addi a1, a1, 1024
    addi a3, a3, -1
    bnez a3, .Lrow_depth
    bh_pack_reg a2
    sw zero, 284(t0)         # Restore overwrite mode after the pack completes
    # Restore the contiguous LHS configuration for the next tile kernel.
    bh_lhs8
    bh_cfg 59, 0x100
    bh_cfg 112, 0x00800010
    ret
.size bh_tile_rows, .-bh_tile_rows
.endif
