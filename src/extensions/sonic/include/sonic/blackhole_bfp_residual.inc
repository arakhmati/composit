.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0, a1 = BFP8_B inputs, a2 = BFP8_B output, a3 = 8x16 chunks.
# Both unpackers consume the whole chunk before ELWADD can release
# their banks. PACR can therefore replace either input in place.
.global bh_residual_bfp8
.type bh_residual_bfp8, @function
bh_residual_bfp8:
    beqz a3, .Lresidual_return
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 64, 0x00800016  # SrcA: 128 BFP8_B elements
    bh_cfg 65, 1
    bh_cfg 72, 6
    bh_cfg 112, 0x00800016 # SrcB: same layout
    bh_cfg 120, 6
    .ttinsn 0x5e21fc00     # SETADCXX 128 values on unpacker 0
    bh_cfg 1, 0x0acc0000   # Two BFP8_B operands, BF16 Dst, no FP32 accumulation
    bh_cfg 2, 4            # Apply ReLU in the packer
    bh_cfg 12, 0x00100000   # 16 BFP8_B values per Dst row
    bh_cfg 15, 144         # Pack L1 Z stride: 16 exponent bytes + 128 mantissas
    bh_cfg 18, 0           # Read 16-bit Dst
    bh_cfg 68, 0x10000
    bh_cfg 70, 0x661        # Round to six mantissa bits before choosing the shared exponent
    .ttinsn 0xb2274004     # PACR mode 2 steps Dst Y by four and L1 Z by one
    .ttinsn 0xb21c0008     # ELWADD advances Dst by eight rows
    .ttinsn 0x4500097a     # GPR61 = chunk stride in 16-byte units
    .ttinsn 0x4500007b
    .irp p, a0, a1, a2
        srli \p, \p, 4
        addi \p, \p, -1
    .endr

# Drain once per 1024 Dst rows. The two independent input bases
# share a single offset because each chunk starts a new exponent section.
.Lresidual_block:
    .ttinsn 0x45000078     # GPR60 = offset to next chunk
    .ttinsn 0x45000079
    li a4, 128
    bgeu a3, a4, 1f
    mv a4, a3
1:  sub a3, a3, a4
    sw a0, 304(t0)
    sw a1, 496(t0)
    sw a2, 276(t0)

    .ttinsn 0x04000093     # REPLAY record and execute nine instructions
    .ttinsn (0x58000000 | (60 << 12) | (61 << 6) | 60) # ADDDMAREG GPR60 += GPR61
    bh_unpack_tile
    .ttinsn 0x28c00000     # ELWADD releases both banks, overwrites Dst
    .ttinsn 0xb03c005c     # WRCFG GPR60 -> unpacker 0 offset
    .ttinsn 0xb03c008c     # WRCFG GPR60 -> unpacker 1 offset
    bh_pack8
    j 2f
1:  .ttinsn 0x04000090
2:  addi a4, a4, -1
    bnez a4, 1b
    bh_wait 8
    .ttinsn 0x3700000f     # Reset matrix counters
    .ttinsn 0x51800002     # Reset pack Dst Y
    .ttinsn 0x54800004     # Reset pack L1 Z
    sw zero, 368(t0)       # Reset both unpacker offsets
    sw zero, 560(t0)
    addi a0, a0, 1152      # 128 * 144 / 16
    addi a1, a1, 1152
    addi a2, a2, 1152
    bnez a3, .Lresidual_block

    .ttinsn 0xb2270020
    .ttinsn 0xb21c0000
    .ttinsn 0x5e23fc00
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    sw zero, 272(t0)
    bh_cfg 70, 1
    bh_cfg 1, 0x20880000
    sw zero, 8(t0)
    bh_cfg 12, 0x00400000
    sw zero, 60(t0)
    bh_cfg 18, 1
.Lresidual_return:
    ret
.size bh_residual_bfp8, .-bh_residual_bfp8
.endif
