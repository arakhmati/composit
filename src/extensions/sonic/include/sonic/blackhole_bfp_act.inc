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
    # BFP8_B mantissas already fit BF16. The packer can copy
    # BF16 Dst directly instead of converting a wider accumulator.
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00200000
    bh_cfg 18, 0
    bh_cfg 70, 0x551
    bh_cfg 15, 256
    .ttinsn 0xb2260004     # Step Dst Y by four
    .ttinsn 0xb2274004     # Advance L1 Z after second pack
    bh_pack_address a1
    srli a0, a0, 4
    addi a0, a0, -1
    sw a0, 0(t1)
    li t3, 9
    sw t3, 4(t1)
    # Successive chunks occupy disjoint Dst rows. Interlock only
    # at a batch boundary before reusing the first chunk's rows.
    .ttinsn 0xb21c0004     # MOVB2D advances Dst by four rows
    .ttinsn 0x37000004
    # Two chunks share one pack barrier. An odd leading chunk
    # runs instructions 7..16, skipping the second pair of PACRs.
    .ifdef SONIC_SPLIT
    bh_record_begin
    .endif
    .ttinsn 0x04000131
    .rept 2
        .ttinsn 0xa2400001
        .ttinsn 0xb000007c     # GPR0 -> unpacker 1 base
        .ttinsn 0x58000040     # Step by nine 16-byte units
        .ttinsn 0x428000c1     # UNPACR publish SrcB
        .ttinsn 0x13002000
        .ttinsn 0x13082000
        .ttinsn 0x36800000
    .endr
    bh_pack8
    .ttinsn 0x41008000
    .ttinsn 0x41010001
    .ifdef SONIC_SPLIT
    bh_record_end
    .endif
    andi a3, a2, 1
    beqz a3, 1f
    .ttinsn 0x0401c0a0
1:  srli a2, a2, 1
    andi a3, a2, 15
    srli a2, a2, 4
    beqz a3, 4f
    j 3f
2:  li a3, 16
    addi a2, a2, -1
3:  .ttinsn 0x04000130
    addi a3, a3, -1
    bnez a3, 3b
4:  .ttinsn 0x51800002     # Reset pack Dst Y
    .ttinsn 0xa2200008
    .ttinsn 0x37000004     # Rewind matrix Dst
    bnez a2, 2b
    .ttinsn 0xb21c0000
    .ifdef SONIC_SPLIT
    bh_wait 8, 1
    .else
    bh_wait 8
    .endif
    .ttinsn 0x54800004     # Reset L1 Z
    .ttinsn 0xb2270020
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 70, 1
    sw zero, 60(t0)
.Lhalo_done:
    ret
.size bh_halo_expand, .-bh_halo_expand
.endif
