.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = source, a1 = destination, a2 = count of 8x16 chunks.
# Each descriptor has one 128-element row. The BFP8_B exponent
# section occupies the first 16 bytes, with one exponent per 16 lanes.
.macro bh_expand_entry name, format, src_units, dst_units, pack
.global \name
.type \name, @function
\name:
    li a3, \src_units
    li a4, \dst_units
    li a5, 0x00800010 | \format
    li a6, \pack
    j .Lexpand_chunks
.size \name, .-\name
.endm
    bh_expand_entry bh_expand_bfp8,   6,  9, 32, 1
    bh_expand_entry bh_expand_bf16,   5, 16, 32, 1
    bh_expand_entry bh_bfp8_to_bf16,  6,  9, 16, 0x51

.Lexpand_chunks:
    beqz a2, .Lexpanded
    li t0, 0xffef0000
    li t1, 0xffe00000
    sw a5, 448(t0)           # Unpacker 1 descriptor
    andi a5, a5, 15
    sw a5, 480(t0)           # Preserve the input format in SrcB
    sw a6, 280(t0)           # FP32 Dst to FP32 or BF16
    # Walk backwards so the larger output can overwrite its own input.
    # Both addresses are in 16-byte units with an implicit one-unit bias.
    srli a0, a0, 4
    srli a1, a1, 4
    addi a0, a0, -1
    addi a1, a1, -1
    mul t3, a2, a3
    mul t4, a2, a4
    add a0, a0, t3
    add a1, a1, t4
.Lexpand_next:
    sub a0, a0, a3
    sub a1, a1, a4
    sw a0, 496(t0)
    sw a1, 276(t0)
    .ttinsn 0x428000c1      # UNPACR publish SrcB
    .ttinsn 0x13002000      # MOVB2D rows 0..3 into 32-bit Dst
    .ttinsn 0x13082004      # MOVB2D rows 4..7
    .ttinsn 0x36800000      # CLEARDVALID release SrcB only
    bh_pack8
    bh_wait 8
    addi a2, a2, -1
    bnez a2, .Lexpand_next
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    bh_cfg 70, 1
.Lexpanded:
    ret
.endif

.ifdef SONIC_BFP8_FOLDED
# Expand private 8x16 chunks to BF16 rows in an unused input bank.
# The source and destination are disjoint. Advance the packer and
# unpacker in a single REPLAY and drain only after the final chunk.
.global bh_halo_expand
.type bh_halo_expand, @function
bh_halo_expand:
    beqz a2, .Lhalo_done
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 112, 0x00800016
    bh_cfg 120, 6
    bh_cfg 70, 0x51
    bh_cfg 15, 256
    .ttinsn 0xb2260004     # Step Dst Y by four
    .ttinsn 0xb2274004     # Advance L1 Z after second pack
    bh_pack_address a1
    srli a0, a0, 4
    addi a0, a0, -1
    sw a0, 0(t1)
    li t3, 9
    sw t3, 4(t1)
    .ttinsn 0x040000c3     # Record and execute twelve instructions
    .ttinsn 0xa2400001
    .ttinsn 0xb000007c     # GPR0 -> unpacker 1 base
    .ttinsn 0x58000040     # Step by nine 16-byte units
    .ttinsn 0x428000c1     # UNPACR publish SrcB
    .ttinsn 0xa2200008     # Preserve Dst until preceding pack completes
    .ttinsn 0x13002000
    .ttinsn 0x13082004
    .ttinsn 0x36800000     # Release SrcB
    bh_pack8
    .ttinsn 0x51800002     # Reset Dst Y
    j 2f
1:  .ttinsn 0x040000c0
2:  addi a2, a2, -1
    bnez a2, 1b
    .ifdef SONIC_SPLIT
    bh_wait 8, 1
    .else
    bh_wait 8
    .endif
    .ttinsn 0x54800004     # Reset L1 Z
    .ttinsn 0xb2270020
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    bh_cfg 70, 1
    sw zero, 60(t0)
.Lhalo_done:
    ret
.size bh_halo_expand, .-bh_halo_expand
.endif
