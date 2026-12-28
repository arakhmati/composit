
# y = x @ W for K a multiple of 256 and N a multiple of 16. The two entry points are
# specialized at assembly time for one broadcast row or eight independent rows.
# a0 = x[K/16, rows, 16] in L1, a1 = W[N/16, K/16, 16, 16] in DRAM,
# a2 = pointer to starting DRAM NoC0 coordinate, a3 = y[N/16, rows, 16] in L1,
# a4 = K, a5 = N, a6 = 16 KiB L1 scratch, a7 = per-bank [begin, end).
# All buffers contain FP32 and are 64-byte aligned. Call bh_init once first.
# The matrix unit reads TF32, accumulates in FP32 and shares SrcA across all rows.
# https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/MVMUL.md
.section .text
.option norvc
.macro bh_projection name, rows
.global \name
.type \name, @function
\name:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb20000
    lw t3, 0(a2)
    sw t3, 8(t2)             # Read from the selected DRAM endpoint
    lw t3, 0x148(t2)
    slli t3, t3, 20
    srli t3, t3, 20
    sw t3, 20(t2)            # Return to this tile
    li t3, 0x2090
    sw t3, 28(t2)            # Nonposted NoC read on VC 1
    sw a6, 12(t2)
    srli t3, a6, 4
    addi t3, t3, -1
    sw t3, 304(t0)           # SrcA reads the weight panel
.if \rows == 1
    bh_cfg 112, 0x00100010   # SrcB row of 16 FP32 inputs
    bh_lhs1
.endif
    slli a4, a4, 6           # K * 16 floats per output block
    mv a6, a2                # Next coordinates follow in physical bank order
    lw t4, 0(a7)             # First byte of a stripe
    lw t6, 4(a7)             # End of a stripe

.Lmv_output\@:
    mv a7, a4
    mv a2, a0
    bh_zero
    srli t3, a3, 4
    addi t3, t3, -1
    sw t3, 276(t0)           # FP32 pack destination

.Lmv_panel\@:
    # All bank boundaries are 16 KiB aligned. A switch may happen
    # mid-strip for the narrow mHC matrices. Keep the accumulator live.
    bne a1, t6, .Lmv_load\@
    addi a6, a6, 4
    lw t3, 0(a6)
    sw t3, 8(t2)
    mv a1, t4
.Lmv_load\@:
    li t5, 16384
    sw a1, 0(t2)
    sw t5, 32(t2)
    li t3, 1
    sw t3, 64(t2)
    add a1, a1, t5
    sub a7, a7, t5
    srli t3, a2, 4
    addi t3, t3, -1
    sw t3, 496(t0)           # SrcB reads corresponding part of x
.if \rows == 1
    srli t3, t5, 4           # 16 activations per 16x16 weight tile
.else
    srli t3, t5, 1           # 128 activations per 16x16 weight tile
.endif
    add a2, a2, t3
    bh_reset_panel
7:  lw t3, 64(t2)
    bnez t3, 7b
8:  lw t3, 0x240(t2)
    andi t3, t3, 255
    bnez t3, 8b

.Lmv_depth\@:
    bh_unpack_panel
    bh_mma\rows
    addi t5, t5, -1024
    bnez t5, .Lmv_depth\@
    beqz a7, .Lmv_pack\@
    bh_wait 0x10             # Matrix unit has consumed the scratch panel
    j .Lmv_panel\@

.Lmv_pack\@:
    bh_pack\rows
    bh_wait 0x08
    addi a3, a3, (64 * \rows)
    addi a5, a5, -16
    bnez a5, .Lmv_output\@
.if \rows == 1
    bh_cfg 112, 0x00800010
    bh_lhs8
.endif
    bh_reset_panel
    ret
.size \name, .-\name
.endm

bh_projection bh_matvec, 1
bh_projection bh_batch, 8
