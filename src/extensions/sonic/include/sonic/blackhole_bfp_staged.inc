.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = output, a1 = bias, a2 = channels, a3 = ReLU, a4 = strips,
# a5 = partial. Only the staged path consumes Dst semaphores.
.global bh_partial_bias
.type bh_partial_bias, @function
bh_partial_bias:
    li a6, 16                   # Each BF16 chunk occupies 16 x 16 B
    j .Lstaged_setup
.size bh_partial_bias, .-bh_partial_bias

.global bh_staged_bias
.type bh_staged_bias, @function
bh_staged_bias:
    li a6, 9                    # Each BFP8_B chunk occupies 9 x 16 B
.Lstaged_setup:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00100000
    bh_cfg 15, 144
    bh_cfg 18, 0
    bh_cfg 68, 0x10000
    bh_cfg 70, 0x661
    .ttinsn 0x5e803c00          # Pack all 16 channels
    .ttinsn 0xb2260004          # First PACR steps Dst by four rows
    .ttinsn 0xb2274004          # Second also advances L1 Z one chunk
    srli a2, a2, 4              # Panels of sixteen channels
    li t3, 16
    beq a6, t3, .Lstaged_bf16
    # Capture each signed 8x16 chunk in its own exponent section.
    # The two halves of Dst may contain different panel counts.
    sw zero, 8(t0)              # Never clamp the pre-bias sum
    bh_pack_address a5
    bh_mop_config
    sw a4, 4(t2)
    li t3, 0x41008000
    sw t3, 20(t2)               # Rows 0..3
    li t3, 0x41010001
    sw t3, 24(t2)               # Rows 4..7, advance L1 Z
    sw t3, 28(t2)
    sw t3, 32(t2)
    mv a7, a2
    bh_group a7
    sw t6, 0(t2)
    bh_pack_low
    bh_run_mop
    bh_release_low
    beqz a7, .Lstaged_signed
    beq a7, t6, 1f
    li t4, 0xffe80000
    sw zero, 8(t4)
    lw t3, 8(t4)
    andi t3, t3, 0
    sw a7, 0(t2)                # Short upper group
1:  .ttinsn 0xa6ff8009          # SEMWAIT high while empty
    .ttinsn 0x50840200          # High Dst starts at row 512
    bh_run_mop
    bh_release_high
.Lstaged_signed:
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    bh_wait 8, 1
    bh_cfg 64, 0x00800016       # SrcA from signed BFP8_B
    bh_cfg 72, 6
    j .Lstaged_common
.Lstaged_bf16:
    bh_cfg 64, 0x00800015       # SrcA from BF16 partials
    bh_cfg 72, 5

.Lstaged_common:
    # Publish all bias rows once on SrcB at eight-row intervals.
    bh_lhs1
    .ttinsn 0x5e21fc00
    bh_cfg 65, 1
    bh_cfg 112, 0x00100016
    bh_cfg 120, 6
    bh_cfg 59, 128
    srli t3, a1, 4
    addi t3, t3, -1
    sw t3, 496(t0)
    la t3, .Lstaged_bias_loaded
    slli t4, a2, 2
    sub t3, t3, t4
    jr t3
    .rept 7
        .ttinsn 0x42888081
    .endr
    .ttinsn 0x428000c1
.Lstaged_bias_loaded:
    .ttinsn 0x54400005
    .ttinsn 0xb20c0000
    .ttinsn 0xb21c0008
    .ttinsn 0xb20d0800
    .ttinsn 0xb21d0008
    .ttinsn 0x3700000f
    .ttinsn 0xb2010000
    srli t3, a5, 4
    addi t3, t3, -1
    sw t3, 304(t0)
    sw zero, 0(t1)
    sw a6, 4(t1)
    # MOP runs panels x strips. Keep the bias bank live for every
    # chunk, advancing its row after the final strip of each panel.
    bh_record_begin
    .ttinsn 0x040000e1
    .irp add, 0x28500000, 0x28504000
        .ttinsn 0x58000040       # GPR0 += chunk stride in 16-byte units
        .ttinsn 0x420000c1       # UNPACR one partial into SrcA
        .ttinsn \add             # ELWADD, release SrcA, retain SrcB
        .ttinsn 0xb000005c       # WRCFG GPR0 -> SrcA L1 offset
        bh_pack8
    .endr
    bh_record_end
    bh_mop_config
    sw a2, 0(t2)
    sw a4, 4(t2)
    li t3, 0x04000070
    sw t3, 20(t2)
    li t3, 0x0401c070
    sw t3, 28(t2)
    sw t3, 32(t2)
    bh_pack_address a0
    slli a3, a3, 2
    sw a3, 8(t0)                # ReLU only on the final pack
    bh_run_mop
    .ttinsn 0x36800000          # Release SrcB only
    .ttinsn 0x3700000f
    .ttinsn 0xb20d0000
    .ttinsn 0xb21d2000
    .ttinsn 0xb21c0000
    .ttinsn 0xb2270020
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    .ttinsn 0x5e23fc00
    bh_lhs8
    bh_wait 24, 1
    bh_cfg 1, 0x20880000
    bh_cfg 2, 0
    bh_cfg 12, 0x00400000
    bh_cfg 15, 0
    bh_cfg 18, 1
    bh_cfg 68, 0
    bh_cfg 70, 1
    bh_cfg 59, 256
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    bh_cfg 92, 0
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_staged_bias, .-bh_staged_bias
.endif
.endif
