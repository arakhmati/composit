.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = BFP8_B inputs, a1 = BF16 weights, a2 = BF16 bias row,
# a3 = BFP8_B output, a4 = number of 16-channel K chunks.
.global bh_bfp_fc
.type bh_bfp_fc, @function
bh_bfp_fc:
    addi sp, sp, -256        # One aligned 8x16 BF16 partial in L1
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 1, 0x0acc0000     # BF16 Dst, implied operand formats
    bh_cfg 64, 0x02000015    # SrcA 32x16 BF16
    bh_cfg 65, 1
    bh_cfg 72, 5
    bh_cfg 112, 0x00800016   # SrcB 8x16 BFP8_B
    bh_cfg 120, 6
    bh_cfg 12, 0x00200000    # Pack stride of 16 BF16 values
    bh_cfg 18, 0
    bh_cfg 59, 128
    bh_cfg 70, 0x551         # BF16 Dst to BF16
    bh_pack_address sp
    bh_operands a0, a1
    .ttinsn 0xb20c0810       # Advance A and B by one 16-wide K face
    .ttinsn 0xb20d8080       # Reset both after the first phase
    .ttinsn 0xb20e8080       # Reset both after the last phase
    .ttinsn 0x5e27fc00       # 512 elements on SrcA

    # Independent unpacker offsets in 16-byte units. SrcB has a fresh
    # exponent header every 16 K values. SrcA spans two K faces.
    sw zero, 0(t1)
    li t3, 9
    sw t3, 4(t1)
    sw zero, 8(t1)
    li t3, 64
    sw t3, 12(t1)
    li a5, 2                 # Two 32-wide tiles per TTNN inner block
    li a6, 0                 # First pack overwrites the partial
    bh_zero
    beqz a4, .Lfc_partial
    bltu a4, a5, .Lfc_odd

    # Match HiFi2's phase order within a 32-wide K tile. Rounding to
    # BF16 after each MVMUL makes the ordering visible in the logits.
    .ttinsn 0x04000103       # REPLAY record and execute 16 instructions
    .ttinsn 0x58000040       # ADDDMAREG GPR0 += GPR1
    .ttinsn 0x580020c2       # ADDDMAREG GPR2 += GPR3
    .ttinsn 0x42880081       # First LHS strip
    .ttinsn 0xa2400001       # STALLWAIT WRCFG for ADDDMAREG
    .ttinsn 0xb000008c       # WRCFG GPR0 -> SrcB offset
    .ttinsn 0x420000c1       # Publish both RHS faces
    .ttinsn 0x428000c1       # Publish both LHS faces
    .ttinsn 0x58000040
    .ttinsn 0x54400005       # Reset SrcB Z
    .ttinsn 0xa2400001
    .ttinsn 0xb002005c       # WRCFG GPR2 -> SrcA offset
    .ttinsn 0xb000008c
    .ttinsn 0x26000000       # HiFi2 phase 0 on both faces
    .ttinsn 0x26004000
    .ttinsn 0x26000000       # Phase 1 on both faces
    .ttinsn 0x26c08000
    j .Lfc_next
.Lfc_pair:
    .ttinsn 0x04000100
.Lfc_next:
    addi a4, a4, -2
    addi a5, a5, -1
    beqz a4, .Lfc_partial
    bnez a5, .Lfc_continue

    # Accumulate independent K=64 BF16 sums through the L1 packer.
    bh_pack8
    bnez a6, 1f
    bh_wait 8
    bh_cfg 71, 0x80000
    li a6, 1
1:  .ttinsn 0xa2200008       # STALLWAIT matrix for pack
    bh_zero
    li a5, 2
.Lfc_continue:
    li t3, 1
    bne a4, t3, .Lfc_pair
.Lfc_odd:
    # One remaining 16-wide K face.
    bh_wait 16
    .ttinsn 0x5e23fc00
    bh_cfg 64, 0x01000015
    bh_unpack_tile
    .ttinsn 0x26004000
    .ttinsn 0x26c08000
.Lfc_partial:
    bh_pack8
    bh_wait 8

    # Bias is added only after the final L1 accumulation.
    sw zero, 368(t0)
    sw zero, 560(t0)
    .ttinsn 0xb20c0000
    .ttinsn 0xb20d0000
    .ttinsn 0xb20e0000
    bh_cfg 71, 0
    bh_cfg 68, 0x10000       # One 16-byte exponent section
    bh_cfg 12, 0x00100000    # Six mantissa bits before shared-exponent rounding
    bh_cfg 70, 0x661         # TTNN uses BFP8_B at both packer stages
    bh_cfg 64, 0x00800015
    .ttinsn 0x5e21fc00
    bh_lhs1
    bh_cfg 112, 0x00100015   # SrcB 16 BF16 biases
    bh_cfg 120, 5
    bh_operands a2, sp
    bh_unpack_tile
    .ttinsn 0x28d00000       # Dst = sum + broadcast(SrcB row), release both
    bh_pack_reg a3

    .ttinsn 0x5e23fc00
    bh_lhs8
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 59, 256
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 68, 0
    bh_cfg 70, 1
    bh_cfg 72, 4
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    addi sp, sp, 256
    ret
.size bh_bfp_fc, .-bh_bfp_fc
.endif
