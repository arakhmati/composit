.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = 49 contiguous 8x16 BFP8_B chunks for eight images
# a1 = BF16 pooling matrix, a2 = one BFP8_B chunk of means
.global bh_avg_bfp8
.type bh_avg_bfp8, @function
bh_avg_bfp8:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 64, 0x00800016    # BFP8_B activations in SrcA
    bh_cfg 65, 1
    bh_cfg 72, 6
    bh_cfg 112, 0x00800015   # BF16 coefficients in SrcB
    bh_cfg 120, 0x25         # Allow four-row bursts for aligned coefficients
    bh_cfg 1, 0x0aac0000     # BFP8_B, BF16, BF16 Dst
    bh_cfg 12, 0x00100000    # 16 BFP8_B values per Dst row
    bh_cfg 18, 0
    bh_cfg 68, 0x10000       # One 16-byte exponent section
    # BFP8_B pack. Override default unpack throttling (bit 3) so SrcA
    # can receive a single row at an arbitrary offset without losing data.
    bh_cfg 70, 0x669
    bh_operands a1, a0
    .ttinsn 0x4500097a       # GPR61 = chunk stride in 16-byte units
    .ttinsn 0x4500007b
    .ttinsn 0x45000078       # GPR60 = current chunk offset
    .ttinsn 0x45000079
    bh_zero

    # Match TTNN's reduction order. Each image starts a fresh 16-pixel
    # group because BF16 rounding happens after each MVMUL. Image i
    # starts i rows into its first chunk. Concatenate 8-i, 8 and i rows
    # directly in SrcA, advancing by two whole chunks per group.
    .irp i, 0, 1, 2, 3, 4, 5, 6, 7
        .if \i == 0
            .ttinsn 0x040000d3  # REPLAY 13 instructions, aligned first image
        .else
            .ttinsn 0x04000103  # REPLAY 16 instructions, three reads
        .endif
        .ttinsn (0x5e21fc00 | (16 * \i))  # SETADCXX [16*i,128)
        .ttinsn 0x50340000                # Start at row zero in SrcA
        .ttinsn 0x42000081
        .ttinsn (0x58000000 | (60 << 12) | (61 << 6) | 60)
        .ttinsn 0x428200c1                # Publish SrcB, step L1 Y
        .ttinsn 0x5e21fc00                # Full middle chunk
        .ttinsn (0x50340000 | (8 - \i))
        .ttinsn 0xb03c005c                # WRCFG GPR60 -> unpacker 0 offset
        .ttinsn (0x58000000 | (60 << 12) | (61 << 6) | 60)
        .if \i == 0
            .ttinsn 0x420000c1
            .ttinsn 0xa2400001            # Wait for ADDDMAREG
            .ttinsn 0xb03c005c
        .else
            .ttinsn 0x42000081
            .ttinsn (0x5e200000 | ((16 * \i - 1) << 10))
            .ttinsn 0xa2400001
            .ttinsn 0xb03c005c
            .ttinsn (0x50340000 | (16 - \i))
            .ttinsn 0x420000c1            # Publish all 16 rows
        .endif
        .ttinsn 0x26c08000                # LoFi MVMUL releases both banks
        .rept 2                           # 3 * 16 = 48 pixels per image
            .if \i == 0
                .ttinsn 0x040000d0
            .else
                .ttinsn 0x04000100
            .endif
        .endr
    .endr

    # Pixel 48 for image i is row i of chunk 6*(i+1). Gather these
    # eight rows into one last tile and multiply by the diagonal scale.
    .ttinsn 0x43000021                    # Clear unused rows in SrcA
    .ttinsn 0x428200c1
    .irp i, 0, 1, 2, 3, 4, 5, 6, 7
        .ttinsn (0x45000078 | ((\i + 1) * 6 * 9 << 8))
        .ttinsn (0x5e200000 | ((16 * \i + 15) << 10) | (16 * \i))
        .ttinsn 0xa2400001
        .ttinsn 0xb03c005c
        .ttinsn (0x50340000 | \i)
        .if \i == 7
            .ttinsn 0x420000c1
        .else
            .ttinsn 0x42000081
        .endif
    .endr
    .ttinsn 0x26c08000
    .ttinsn 0x50340000       # Reset unpacker 0 destination Y
    bh_pack_reg a2
    .ttinsn 0x50440000       # Reset unpacker 1 L1 Y
    .ttinsn 0x5e23fc00
    sw zero, 368(t0)
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    sw zero, 272(t0)
    bh_cfg 70, 1
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    ret
.size bh_avg_bfp8, .-bh_avg_bfp8
.endif
