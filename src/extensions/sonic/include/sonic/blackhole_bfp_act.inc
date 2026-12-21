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
