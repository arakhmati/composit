.ifdef SONIC_STEM_FOLDED
.section .text
.option norvc

# Quantize each 116-pixel folded row into two overlapping BFP8_B
# panels. A 56-pixel output needs three more taps. Round up to 60
# pixels for PACR, i.e. 64 exponent bytes and 960 mantissas.
.global bh_stem_quantize
.type bh_stem_quantize, @function
bh_stem_quantize:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00100000
    bh_cfg 18, 0
    bh_cfg 64, 0x00100015
    bh_cfg 72, 5
    bh_cfg 73, 0x13
    bh_cfg 68, 0x40000
    bh_cfg 70, 0x661
    .ttinsn 0xb2050000
    .ttinsn (0x5e200000 | (959 << 10))
    srli a0, a0, 4
    srli a1, a1, 4
    addi a0, a0, -1
    addi a1, a1, -1
.Lstem_quantize:
    .irp stride, 112, 120
        sw a0, 304(t0)
        sw a1, 276(t0)
        bh_vector_unpack
        .ttinsn 0xa2020002
        .rept 14
            .ttinsn 0x41008000
        .endr
        .ttinsn 0x41010001
        bh_wait 8, 1
        addi a0, a0, \stride
        addi a1, a1, 64
    .endr
    addi a2, a2, -1
    bnez a2, .Lstem_quantize
    .ttinsn 0xb2050004
    .ttinsn 0x5e23fc00
    bh_cfg 73, 3
    bh_cfg 68, 0
    bh_cfg 70, 1
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 64, 0x00100010
    bh_cfg 72, 4
    ret
.size bh_stem_quantize, .-bh_stem_quantize

# Each SrcB bank gets 56 folded pixels in a single contiguous
# unpack. Move the horizontal start by one 16-lane group per K,
# advancing to the next paired row after each four windows.
.global bh_stem_unpack
.type bh_stem_unpack, @function
bh_stem_unpack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 112, 0x03c00016
    bh_cfg 120, 6
    bh_cfg 57, 256
    bh_cfg 86, 0x01000100
    bh_cfg 64, 0x00100016
    bh_cfg 72, 6
    bh_cfg 65, 0x00040010
    srli a0, a0, 4
    srli a1, a1, 4
    addi a0, a0, -1
    addi a1, a1, -1
    sw a1, 304(t0)
    sw a0, 0(t1)
    li t3, 128
    sw t3, 4(t1)
    bh_record_begin
    .ttinsn 0x04000051
    .rept 3
        .ttinsn 0x42088081
    .endr
    .ttinsn 0x420200c1
    .ttinsn 0x54200005
    bh_record_end
    .rept 4
        .ttinsn 0xa2400001
        .ttinsn 0xb000007c
        .ttinsn 0x58000040
        .irp x, 0, 16, 32, 48
            .ttinsn (0x5e400000 | ((895 + \x) << 10) | \x)
            .ttinsn 0x428000c1
            .ttinsn 0x04000050
        .endr
    .endr
    bh_reset_unpack_y
    bh_wait 6, 1
    bh_lhs8
    bh_cfg 64, 0x00100010
    bh_cfg 72, 4
    bh_cfg 57, 0
    bh_cfg 65, 0x00010010
    bh_cfg 86, 0x00100010
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_stem_unpack, .-bh_stem_unpack

# Decode packed [4,7,144B] into local BF16 [56,64] for the SFPU pooler.
# Each 8x16 strip starts a fresh exponent prefix. Copy directly to
# BF16 Dst, then stride 128 bytes between pixels and 32 between panels.
.global bh_stem_expand
.type bh_stem_expand, @function
bh_stem_expand:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 112, 0x00800016
    bh_cfg 120, 6
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00200000
    bh_cfg 18, 0
    bh_cfg 70, 0x551
    bh_cfg 14, (128 << 16)
    bh_cfg 15, 32
    bh_panel_stride
    bh_pack_address a1
    srli a0, a0, 4
    addi a0, a0, -1
    sw a0, 0(t1)
    li t3, 9                 # Stride in 16-byte units
    sw t3, 4(t1)
    bh_record_begin
    .ttinsn 0x04000121      # Record [0,18)
    .ttinsn 0xa2400001      # Wait for previous ADDDMAREG
    .ttinsn 0xb000007c      # WRCFG GPR0 -> SrcB base
    .ttinsn 0x58000040      # GPR0 += GPR1
    .ttinsn 0x428000c1      # UNPACR, publish SrcB
    .ttinsn 0xa2200008      # Wait for previous pack before overwriting Dst
    .ttinsn 0x13002000
    .ttinsn 0x13082004
    .ttinsn 0x36800000      # Release SrcB
    .ttinsn 0xa2020010      # Wait for MOVB2D before packing
    .rept 8
        .ttinsn 0x41000101
    .endr
    .ttinsn 0x51800002      # Reset Dst Y
    bh_record_end
    .rept 4
        .rept 6
            .ttinsn 0x04000120
        .endr
        .ttinsn 0x04000100  # Seventh strip, omit last PACR and reset
        .ttinsn 0x41018101  # Reset both Y counters and advance L1 Z
    .endr
    bh_wait 8, 1
    bh_panel_end
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 70, 1
    sw zero, 56(t0)
    sw zero, 60(t0)
    ret
.size bh_stem_expand, .-bh_stem_expand
.endif
