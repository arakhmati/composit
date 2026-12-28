.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# TRISC0 takes over BF16 Dst after the complete K reduction. a0 = output,
# a1 = packed bias, a2 = channels, a3 = ReLU, a4 = strips per panel.
.global bh_bias_bfp8
.type bh_bias_bfp8, @function
bh_bias_bfp8:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_lhs1
    bh_cfg 72, 6            # Implied BFP8_B format for the zero SrcA bank
    bh_cfg 112, 0x00100016  # 16 BFP8_B channels per SrcB input row
    bh_cfg 59, 128          # Each row starts on an 8-row ELWADD boundary
    bh_cfg 120, 6
    srli t3, a1, 4
    addi t3, t3, -1
    sw t3, 496(t0)
    .ttinsn 0x43000121      # UNPACR_NOP clear SrcA and publish it once
    la t3, .Lbias_ready
    srli t4, a2, 2          # One UNPACR per 16 channels
    sub t3, t3, t4
    jr t3
    .rept 7
        .ttinsn 0x42888081  # UNPACR next bias, advance L1 and SrcB Z
    .endr
    .ttinsn 0x428000c1      # Publish the complete SrcB bank
.Lbias_ready:
    .ttinsn 0x54400005      # SETADCZW reset both SrcB Z counters
    .ttinsn 0xb20c0000      # Mode 0 holds both inputs
    .ttinsn 0xb21c0008      # Advance Dst eight rows on every ELWADD
    .ttinsn 0xb20d0800      # Mode 1 also advances SrcB to the next bias
    .ttinsn 0xb21d0008
    .ttinsn 0x3700000f      # SETRWC reset all row counters and fidelity
    .ttinsn 0xb2010000      # Low BF16 Dst starts at row 0
    .ttinsn 0x5e803c00      # Pack all 16 channels
    .ttinsn 0xb2260004      # PACR mode 1 advances Dst by four rows
    .ttinsn 0xb2274004      # Mode 2 also advances L1 Z one chunk
    slli a3, a3, 2
    sw a3, 8(t0)            # Apply ZERO_RELU before choosing the shared exponent
    bh_cfg 12, 0x00100000   # 16 BFP8_B values per Dst row
    bh_cfg 15, 144
    bh_cfg 18, 0            # Read 16-bit Dst
    bh_cfg 68, 0x10000      # One 16-byte exponent section per chunk
    bh_cfg 70, 0x661        # Round to six mantissa bits before choosing the shared exponent
    bh_pack_address a0

    srli a2, a2, 4
    la a6, .Lbias_added
    slli t4, a4, 2          # One ELWADD per strip
    sub a6, a6, t4
    slli a4, a4, 3          # Two PACRs per strip
    li a7, 0
    bh_pack_low
.Lbias_group:
    la t5, .Lbias_packed
    li a5, 4
    bgeu a2, a5, 1f
    mv a5, a2
1:  sub a2, a2, a5
.Lbias_column:
    sub t5, t5, a4
    jr a6
    .rept 7
        .ttinsn 0x28300000  # Dst += zero + broadcast(SrcB row)
    .endr
    .ttinsn 0x28304000      # Last strip of this 16-channel panel
.Lbias_added:
    addi a5, a5, -1
    bnez a5, .Lbias_column
    .ttinsn 0xa2020010      # STALLWAIT packer for matrix unit
    jr t5
    .rept 32
        .ttinsn 0x41008000
        .ttinsn 0x41010001
    .endr
.Lbias_packed:
    beqz a2, .Lbias_done
    # Let low-half PACR drain while the matrix unit adds the high biases.
    li a7, 1
    .ttinsn 0xa6ff8009      # SEMWAIT high half while empty
    .ttinsn 0x50840200      # High BF16 Dst starts at row 512
    .ttinsn 0xb2010200
    .ttinsn 0x37000004      # Reset Dst, retain SrcB row and output Z
    j .Lbias_group
.Lbias_done:
    bh_release_low
    beqz a7, 1f
    bh_release_high
1:  .ttinsn 0x36c00000      # CLEARDVALID release both bias operands
    .ttinsn 0x3700000f
    .ttinsn 0xb2010000
    .ttinsn 0xb20d0000
    .ttinsn 0xb21d2000
    .ttinsn 0xb21c0000
    .ttinsn 0xb2270020
    .ttinsn 0x51800002      # Reset pack Dst Y
    .ttinsn 0x54800004      # Reset pack L1 Z
    bh_lhs8
    bh_wait 24, 1
    bh_cfg 1, 0x20880000    # Restore TF32 inputs and FP32 accumulation
    bh_cfg 2, 0
    bh_cfg 12, 0x00400000
    bh_cfg 15, 0
    bh_cfg 18, 1
    bh_cfg 68, 0
    bh_cfg 70, 1
    bh_cfg 72, 4
    bh_cfg 59, 256
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_bias_bfp8, .-bh_bias_bfp8
.endif
