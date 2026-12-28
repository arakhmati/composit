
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

.ifdef SONIC_PATCH_ZERO
# A zeroed accumulator is reusable across the entire padding run.
# Keep L1 accumulation disabled. Wait before changing the pack address.
.global bh_zero_tiles
.type bh_zero_tiles, @function
bh_zero_tiles:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_zero
.Lzero_tiles:
    bh_pack_reg a0
    addi a0, a0, 512
    addi a1, a1, -1
    bnez a1, .Lzero_tiles
    ret
.size bh_zero_tiles, .-bh_zero_tiles
.endif

.ifdef SONIC_ROW_INPUT
# Describe a row-major LHS as [8, pitch/16, 16]. Z steps through
# the eight rows and Y steps along K. Both input bases stay fixed.
.global bh_tile_rows
.type bh_tile_rows, @function
bh_tile_rows:
    li a7, 0                 # Just one output tile, even for a wider stride
.size bh_tile_rows, .-bh_tile_rows

.global bh_tile_panel
.type bh_tile_panel, @function
bh_tile_panel:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_lhs1
    bh_cfg 59, 64            # SrcB channel 1 Z stride, in bytes
    bh_cfg 112, 0x00100010   # Uncompressed FP32, 16 words per K tile
    srli t3, a4, 4
    sw t3, 452(t0)           # Config 113, YDim = pitch / 16
    slli t3, a5, 19          # Pack_L1_Acc adds this FP32 slice in L1
    sw t3, 284(t0)           # Config 71, packer context 0
    bh_zero
    bh_operands a0, a1
    # The last MVMUL phase releases both input banks. Alternate banks
    # let the unpackers start the next tile without a BRISC round trip.
    addi a4, a3, -1          # Keep the original depth across output columns
    bh_record_rows
    bh_unpack_rows
    bh_mma8
    beqz a4, .Lrow_pack
.Lrow_depth:
    bh_replay_rows
    addi a4, a4, -1
    bnez a4, .Lrow_depth
.Lrow_pack:
    bh_pack_address a2
    li t3, 16
    beq a6, t3, .Lcontiguous
    # A wider panel receives each 16-word result directly at its final
    # column. Ystride is in bytes in the high half of config 14.
    slli t3, a6, 18
    sw t3, 56(t0)
    bh_cfg 15, 64            # Zstride selects the next 16-column tile
    bh_panel_stride
    bh_record_pack
    bh_pack_rows
    beqz a7, .Lpanel_done
    srli a7, a7, 4           # RHS panel stride in units of 16x16
    li a1, 0x50280000        # SETADC RHS Z, immediate updated per column
    li a2, 0xffe40000        # Tensix instruction aperture
.Lcolumn:
    bh_panel_next
    add a1, a1, a7
    sw a1, 0(a2)
    bh_zero
    mv a4, a3
.Lcolumn_depth:
    bh_replay_rows
    addi a4, a4, -1
    bnez a4, .Lcolumn_depth
    bh_replay_pack
    addi a6, a6, -16
    li t3, 16
    bne a6, t3, .Lcolumn
.Lpanel_done:
    bh_wait 8
    bh_panel_end
    sw zero, 60(t0)
    sw zero, 56(t0)
    j .Lrestore
.Lcontiguous:
    bh_pack8
    bh_wait 8
.Lrestore:
    sw zero, 284(t0)         # Restore overwrite mode after the pack completes
    bh_reset_panel
    bh_lhs8
    bh_cfg 59, 0x100
    bh_cfg 112, 0x00800010
    bh_cfg 113, 1
    ret
.size bh_tile_panel, .-bh_tile_panel

.ifdef SONIC_BROADCAST_LHS
# [1,K] × [K,16]. MVMUL broadcasts one LHS row. No dummy rows
# need initialization, unpacking, or storage between depth slices.
.global bh_tile_row
.type bh_tile_row, @function
bh_tile_row:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_lhs1
    bh_cfg 112, 0x00100010
    slli t3, a4, 19          # Pack_L1_Acc for later K slices
    sw t3, 284(t0)
    bh_zero
    bh_operands a0, a1
    bh_record_row
    bh_unpack_panel
    bh_mma1
    addi a3, a3, -1
    beqz a3, .Lbroadcast_pack
.Lbroadcast_depth:
    bh_replay_row
    addi a3, a3, -1
    bnez a3, .Lbroadcast_depth
.Lbroadcast_pack:
    bh_pack_address a2
    bh_pack1
    bh_wait 8
    j .Lrestore
.size bh_tile_row, .-bh_tile_row
.endif
.endif
