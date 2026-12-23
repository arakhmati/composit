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

    .ttinsn 0x040000a3     # REPLAY record and execute ten instructions
    .ttinsn (0x58000000 | (60 << 12) | (61 << 6) | 60) # ADDDMAREG GPR60 += GPR61
    bh_unpack_tile
    .ttinsn 0x28c00000     # ELWADD releases both banks, overwrites Dst
    .ttinsn 0xa2400001     # Wait for ADDDMAREG before WRCFG
    .ttinsn 0xb03c005c     # WRCFG GPR60 -> unpacker 0 offset
    .ttinsn 0xb03c008c     # WRCFG GPR60 -> unpacker 1 offset
    bh_pack8
    j 2f
1:  .ttinsn 0x040000a0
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

.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# Keep the convolution TRISCs alive over a residual. The two readers
# advance independently, paced by source bank validity. The math pipe
# and packer exchange alternating 64-chunk Dst halves via semaphores.
# a0 is the local base, a1 the positive number of contiguous chunks.
.macro residual_setup
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    srli a0, a0, 4
    addi a0, a0, -1
    bh_mop_config
    li t3, 1
    sw t3, 0(t2)
    li t3, 64
    sw t3, 4(t2)
.endm
.macro residual_mop command
    li t3, \command
    sw t3, 20(t2)
    sw t3, 28(t2)
    sw t3, 32(t2)
.endm
# MOP expansion can overlap execution. Only wait for the expander
# when reconfiguring the inner trip count for a short final half.
.macro residual_tail
    li t3, 64
    bgeu a1, t3, 1f
    li t4, 0xffe80000
    sw zero, 8(t4)
    lw t3, 8(t4)
    andi t3, t3, 0
    sw a1, 4(t2)
1:  addi a1, a1, -64
.endm

.global bh_add_read
.type bh_add_read, @function
bh_add_read:
    residual_setup
    bh_cfg 64, 0x00800016
    bh_cfg 65, 1
    bh_cfg 72, 6
    .ttinsn 0x5e21fc00
    sw a0, 304(t0)
    sw zero, 0(t1)
    li t3, 9
    sw t3, 4(t1)
    bh_record_begin
    .ttinsn 0x04000041
    .ttinsn 0x58000040       # GPR0 += 144 / 16
    .ttinsn 0x420000c1       # Read current chunk and publish SrcA
    .ttinsn 0xa2400001       # Wait for ADDDMAREG before WRCFG
    .ttinsn 0xb000005c       # Next SrcA offset
    bh_record_end
    residual_mop 0x04000040
.Ladd_read:
    residual_tail
    bh_run_mop
    bgtz a1, .Ladd_read
    .ttinsn 0x5e23fc00
    bh_wait 2, 1
    sw zero, 368(t0)
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    ret
.size bh_add_read, .-bh_add_read

.global bh_add_math
.type bh_add_math, @function
bh_add_math:
    residual_setup
    bh_cfg 112, 0x00800016
    bh_cfg 120, 6
    bh_cfg 1, 0x0acc0000
    sw a0, 496(t0)
    sw zero, 8(t1)
    li t3, 9
    sw t3, 12(t1)
    .ttinsn 0xb2050004       # Select SrcA using the read counter
    .ttinsn 0xb20c0000       # New banks begin at row zero
    .ttinsn 0xb21c0008       # ELWADD advances Dst by eight rows
    .ttinsn 0x3700000f
    bh_record_begin
    .ttinsn 0x04000051
    .ttinsn 0x580020c2       # GPR2 += 144 / 16
    .ttinsn 0x428000c1       # Publish SrcB
    .ttinsn 0x28c00000       # ELWADD releases both source banks
    .ttinsn 0xa2400001       # Wait for ADDDMAREG before WRCFG
    .ttinsn 0xb002008c       # Next SrcB offset
    bh_record_end
    residual_mop 0x04000050
.Ladd_math:
    residual_tail
    .ttinsn 0xa6ff8006       # Wait for low half to be free
    .ttinsn 0xb2010000       # Overwrite Dst without clearing
    .ttinsn 0x37000004
    bh_run_mop
    bh_publish_low
    blez a1, .Ladd_done
    residual_tail
    .ttinsn 0xa6ff800a       # Wait for high half to be free
    .ttinsn 0xb2010200       # High half starts at row 512
    .ttinsn 0x37000004
    bh_run_mop
    bh_publish_high
    bgtz a1, .Ladd_math
.Ladd_done:
    .ttinsn 0xb2010000
    .ttinsn 0x3700000f
    .ttinsn 0xb21c0000
    bh_wait 20, 1
    sw zero, 560(t0)
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_add_math, .-bh_add_math

.global bh_add_pack
.type bh_add_pack, @function
bh_add_pack:
    residual_setup
    bh_cfg 2, 4             # ReLU on the summed BF16 values
    bh_cfg 12, 0x00100000
    bh_cfg 15, 144          # Advance L1 Z once per 8x16 output
    bh_cfg 18, 0
    bh_cfg 68, 0x10000
    bh_cfg 70, 0x661
    .ttinsn 0x5e803c00
    .ttinsn 0xb2260004
    .ttinsn 0xb2274004
    li t3, 0x41008000
    sw t3, 20(t2)
    li t3, 0x41010001
    sw t3, 24(t2)
    sw t3, 28(t2)
    sw t3, 32(t2)
    sw a0, 276(t0)
.Ladd_pack:
    residual_tail
    bh_pack_low
    bh_run_mop
    bh_release_low
    blez a1, .Ladd_packed
    residual_tail
    .ttinsn 0xa6ff8009       # Wait for high half to be ready
    .ttinsn 0x50840200       # Read from Dst row 512
    bh_run_mop
    bh_release_high
    bgtz a1, .Ladd_pack
.Ladd_packed:
    .ttinsn 0xb2270020
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    bh_wait 8, 1
    # Only the packer knows when the last BF16 Dst read has drained.
    bh_cfg 1, 0x20880000
    bh_cfg 2, 0
    bh_cfg 12, 0x00400000
    bh_cfg 15, 0
    bh_cfg 18, 1
    bh_cfg 68, 0
    bh_cfg 70, 1
    ret
.size bh_add_pack, .-bh_add_pack
.endif
.endif
