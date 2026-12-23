.ifdef SONIC_VECTOR
.section .text
.option norvc
.global bh_add
.global bh_sub
.global bh_mul
.global bh_affine
.global bh_normalize_affine
.global bh_add_relu
.global bh_affine_relu
.global bh_normalize_affine_relu

# Common register layout: a0 = lhs and output, a1 = rhs, a2 = count.
# t5 is the optional third operand; a3 and a4 hold gain and bias for
# normalization. All inputs live in L1 above the boot reservation.
.ifdef SONIC_ADD_GELU
.global bh_add_gelu
bh_add_gelu:
    la t4, .Lvector_add_gelu
    j .Lbinary
.endif
.ifdef SONIC_AFFINE_SILU
.global bh_affine_silu
bh_affine_silu:
    la t4, .Lvector_affine_silu
    mv t5, a2
    mv a2, a3
    li a4, 0
    j .Lvector
.endif
bh_add:
    la t4, .Lvector_add
    j .Lbinary
bh_add_relu:
    la t4, .Lvector_add_relu
    j .Lbinary
bh_sub:
    la t4, .Lvector_sub
    j .Lbinary
bh_mul:
    bh_vector_negative_zero
    la t4, .Lvector_mul
.Lbinary:
    li t5, 0
    j .Lvector
.macro bh_affine_entry suffix
bh_affine\suffix:
    bh_vector_negative_zero
    la t4, .Lvector_affine\suffix
    mv t5, a2
    mv a2, a3
    li a4, 0
    j .Lvector
bh_normalize_affine\suffix:
    bh_vector_negative_zero
    la t4, .Lvector_normalize_affine\suffix
    mv t5, a2
    mv a2, a5
.endm
    bh_affine_entry _relu
    j .Lvector
    bh_affine_entry
.Lvector:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x13         # Unpacker 0 writes FP32 to Dst, never flips SrcA
    bh_vector_setup
    la t3, .Lcount_end
    srli t6, a2, 3          # Two instructions per size entry
    sub t3, t3, t6
    jr t3
    .irp count, 512, 448, 384, 320, 256, 192, 128, 64
        .ttinsn (0x5e200000 | ((\count - 1) << 10))   # SETADCXX unpacker 0
        j .Lcount_end
    .endr

.macro bh_operand reg, row
    bh_wait 2               # Wait before BRISC rewrites the unpacker address
    bh_cfg 84, ((\row + 4) * 16)
    srli t3, \reg, 4
    addi t3, t3, -1
    sw t3, 304(t0)
    bh_vector_unpack
.endm

.Lcount_end:
    srli t3, a0, 4
    addi t3, t3, -1
    sw t3, 304(t0)
    sw t3, 276(t0)          # PACR writes back to lhs
    bh_vector_unpack
    bh_operand a1, 32
    beqz t5, .Lcompute
    bh_operand t5, 64
    beqz a4, .Lcompute
    bh_operand a3, 96
    bh_operand a4, 128
.Lcompute:
    bh_vector_wait_unpack
    srli t6, a2, 4          # Four bytes per group of 64 values
    jr t4

# Execute the recorded group once, then issue count / 64 - 1 replays.
.macro bh_compute op, relu=0
.Lvector_\op:
    bh_vector_\op
    la t3, .Lreplayed\@+4
    sub t3, t3, t6
    jr t3
    .rept 7
        bh_repeat_\op
    .endr
.Lreplayed\@:
    .if \relu
        bh_vector_end_relu
    .endif
    j .Lpack
.endm

    bh_compute add
    bh_compute sub
    bh_compute mul
    bh_compute affine
    bh_compute normalize_affine
    bh_compute add_relu, 1
    bh_compute affine_relu, 1
    bh_compute normalize_affine_relu, 1

# The nonlinear functions exceed the 32-instruction REPLAY buffer.
# Use a single counted loop, advancing Dst by 64 floats per iteration.
.macro bh_activation op
.Lvector_\op:
    bh_vector_activation_setup
    srli t3, a2, 6
1:  bh_vector_\op
    addi t3, t3, -1
    bnez t3, 1b
    bh_vector_end_relu
    j .Lpack
.endm
.ifdef SONIC_ADD_GELU
    bh_activation add_gelu
.endif
.ifdef SONIC_AFFINE_SILU
    bh_activation affine_silu
.endif
.Lpack:
    bh_vector_wait_math
    la t3, .Lpack_end
    sub t3, t3, t6          # One PACR per 64 values
    jr t3
    bh_vector_pack
.Lpack_end:
    bh_wait 8
    bh_cfg 84, 0x00400040
    bh_cfg 73, 3
    bh_vector_restore
    ret

.ifdef SONIC_RESIDUAL_LOCAL
# Local 4 KiB pages. a0 and a1 point at the operands and a2 at
# the output. Use 64 Dst rows per operand and record a single
# 64-element add + ReLU group for all pages owned by this worker.
.global bh_residual_local
.type bh_residual_local, @function
bh_residual_local:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x33         # Both unpacker contexts write FP32 to Dst
    bh_vector_setup
    bh_cfg 84, 0x04400040   # Contexts 0 and 1 start 64 rows apart
    bh_cfg 57, 16384        # Unpack Dst Z selects 256-row half
    bh_cfg 13, 16384        # Pack Dst Z selects the same half
    li a7, 0
    .irp ptr, a0, a1, a2
        srli \ptr, \ptr, 4
        addi \ptr, \ptr, -1
    .endr
    li a4, 1
    la a5, .Lresidual_replayed
    la a6, .Lresidual_packed
    .ttinsn (0x5e200000 | ((1024 - 1) << 10))
    li t6, 64
.Lresidual_count:
    li t3, 1024
    bgeu a3, t3, .Lresidual_unpack
    # Final partial page. Two instructions per count and one
    # REPLAY and PACR per 64 elements, as in the vector kernel.
    la t3, .Lresidual_unpack
    srli t6, a3, 3
    sub t3, t3, t6
    srli t6, t6, 1
    jr t3
    .irp count, 960, 896, 832, 768, 704, 640, 576, 512, 448, 384, 320, 256, 192, 128, 64
        .ttinsn (0x5e200000 | ((\count - 1) << 10))
        j .Lresidual_unpack
    .endr
.Lresidual_unpack:
    # Prime the first page or read a short tail without overfetch.
    sw a0, 304(t0)
    sw a1, 308(t0)
    bh_vector_unpack
    .ttinsn 0xb2290001      # SETC16 context 1
    bh_vector_unpack
    .ttinsn 0xb2290000      # SETC16 context 0
    bh_wait 2
.Lresidual_page:
    sw a2, 276(t0)
    beqz a7, .Lresidual_lower
    .ttinsn 0xb2010100      # SETC16 math Dst offset = 256
    .ttinsn 0x54800041      # SETADCZW pack upper half
    .ttinsn 0x54200004      # SETADCZW unpack lower half
    j .Lresidual_ready
.Lresidual_lower:
    .ttinsn 0xb2010000      # SETC16 math Dst offset = 0
    .ttinsn 0x54800001      # SETADCZW pack lower half
    .ttinsn 0x54201004      # SETADCZW unpack upper half
.Lresidual_ready:
    # Overlap the next page's two reads with the current SFPU body
    # and pack, respectively. Each targets the opposite half of Dst.
    li t3, 2048
    sltu t3, a3, t3
    bnez t3, .Lresidual_math
    addi t4, a0, 256
    addi t5, a1, 256
    sw t4, 304(t0)
    sw t5, 308(t0)
    bh_vector_unpack
.Lresidual_math:
    sub t4, a5, t6
    sub t5, a6, t6
    beqz a4, .Lresidual_repeat
    bh_vector_residual
    li a4, 0
    addi t4, t4, 4          # Recording executed the first group
.Lresidual_repeat:
    jr t4
    .rept 16
        bh_repeat_residual
    .endr
.Lresidual_replayed:
    bnez t3, .Lresidual_pack
    .ttinsn 0xb2290001      # SETC16 context 1
    bh_vector_unpack
    .ttinsn 0xb2290000      # SETC16 context 0
.Lresidual_pack:
    bh_vector_wait_math
    jr t5
    bh_epilogue_pack
.Lresidual_packed:
    bh_wait 10              # Both the pack and the next read must finish
    bh_epilogue_next
    addi a0, a0, 256
    addi a1, a1, 256
    addi a2, a2, 256
    addi a3, a3, -1024
    xori a7, a7, 1
    li t3, 1024
    bge a3, t3, .Lresidual_page
    bgtz a3, .Lresidual_count
    .ttinsn 0xb2010000      # SETC16 reset math Dst offset
    .ttinsn 0x54800001      # SETADCZW reset pack Dst Z
    .ttinsn 0x54200004      # SETADCZW reset unpack Dst Z
    sw zero, 52(t0)
    sw zero, 228(t0)
    bh_vector_end_relu
    bh_cfg 84, 0x00400040
    bh_cfg 73, 3
    bh_vector_restore
    ret
.size bh_residual_local, .-bh_residual_local
.endif

.ifdef SONIC_EPILOGUE
# a0 = sums, a1 = four packed parameter vectors, a2 = nc (16..128),
# a3 = ReLU, a4 = strips, a5 = parameter pitch in words. Reserve 64 Dst
# rows each for sums, means, prepared inverses, gains and biases.
.ifdef SONIC_BFP8_ACTIVATIONS
.global bh_conv_epilogue_bfp8
.type bh_conv_epilogue_bfp8, @function
bh_conv_epilogue_bfp8:
    # Choose a different store sequence after the same SFPU operations.
    la a6, .Lepilogue_compressed
    j .Lepilogue_start
.size bh_conv_epilogue_bfp8, .-bh_conv_epilogue_bfp8
.endif

.macro bh_epilogue_target dest
    la t5, \dest
.ifdef SONIC_BFP8_ACTIVATIONS
    beqz a6, 1f
    mv a7, t5               # Return to the usual narrow or wide continuation
    mv t5, a6               # Reuse the same two-PACR-per-chunk suffix offset
1:
.endif
.endm

.global bh_conv_epilogue
.type bh_conv_epilogue, @function
bh_conv_epilogue:
.ifdef SONIC_BFP8_ACTIVATIONS
    li a6, 0
.Lepilogue_start:
.endif
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x33         # Context 0 broadcasts parameters, 1 streams sums
    bh_vector_setup
    bh_vector_negative_zero
    bh_cfg 56, 0x10000000   # Dst Y stride = 64 rows of FP32
    slli t3, a2, 2
    sw t3, 228(t0)          # Dst Z stride = nc floats
    srli t3, a5, 4
    sw t3, 260(t0)          # L1 Z stride in groups of 16 floats
    bh_cfg 84, 0x00400440   # Dst rows 64 and 0
    slli t3, a2, 19
    ori t3, t3, 16
    sw t3, 344(t0)          # L1 Y strides 16 and 8*nc floats
    srli a0, a0, 4
    addi a0, a0, -1
    sw a0, 308(t0)
    sw a0, 276(t0)
.ifdef SONIC_BFP8_ACTIVATIONS
    beqz a6, 1f
    bh_cfg 15, 144          # L1 stride = one BFP8_B chunk
    bh_cfg 68, 0x10000      # One 16-byte exponent section per chunk
    bh_cfg 70, 0x61
    .ttinsn 0xb2274004      # PACR mode 2 advances Dst Y and L1 Z
    .ttinsn 0xb2284020      # Mode 3 resets Dst Y at the end of a group
    j .Lepilogue_params
1:
.endif
    slli t3, a2, 5
    sw t3, 60(t0)           # L1 pack Z stride = 8*nc floats
    .ttinsn 0xb2274020      # SETC16 PACR mode 2 resets Dst Y and advances L1 Z
.Lepilogue_params:
    srli t3, a1, 4
    addi t3, t3, -1
    sw t3, 304(t0)
    srli t6, a2, 1          # Two instructions per width or nc/8 groups
    la t3, .Lparams
    sub t3, t3, t6
    jr t3
    .irp width, 128, 112, 96, 80, 64, 48, 32, 16
        .ttinsn (0x5e200000 | ((\width - 1) << 10))
        j .Lparams
    .endr
.Lparams:
    andi t3, a2, 63
    beqz t3, .Lwide
    li t3, 32
    beq a2, t3, .Lwide
    bh_epilogue_broadcast
    .ttinsn 0xb2290001      # SETC16 use unpack context 1
    la t3, .Lsums
    sub t3, t3, t6
    jr t3
    .irp width, 128, 112, 96, 80, 64, 48, 32, 16
        .ttinsn (0x5e200000 | ((8 * \width - 1) << 10))
        j .Lsums
    .endr
.Lsums:
    bh_epilogue_target .Lpacked
    sub t5, t5, t6
    beqz a3, .Lplain
    la a5, .Lfirst_relu
    la t4, .Ldone_relu
    j .Lrecord
.Lplain:
    la a5, .Lfirst
    la t4, .Ldone
.Lrecord:
    sub t4, t4, t6
.Lstrip:
    .ttinsn 0x42020081      # UNPACR directly to Dst and increment L1 Y
    bh_vector_wait_unpack
    jr a5

# Record just once per block. The recording also computes group zero,
# so skip one REPLAY on the first strip only.
.macro bh_epilogue_body suffix
.Lfirst\suffix:
    bh_vector_epilogue\suffix
    mv a5, t4
    addi t3, t4, 4
    jr t3
    .rept 16
        bh_repeat_epilogue\suffix
    .endr
.Ldone\suffix:
    bh_vector_wait_math
    jr t5
.endm
    bh_epilogue_body _relu
    bh_epilogue_body
    bh_epilogue_pack
.Lpacked:
    addi a4, a4, -1
    beqz a4, .Lepilogue_done
    .ttinsn 0xa2040008      # STALLWAIT unpack for pack
    bh_epilogue_next
    j .Lstrip
# For 32, 64 or 128 channels a row repeats exactly every 128 words.
# Place 128 words of each parameter above up to four strips of sums.
# Use the same four SFPU groups for every width and every strip count.
.Lwide:
    bh_cfg 84, 0x00401040   # Dst sums at row 0, parameters at 256
    slli t3, a2, 21
    sw t3, 224(t0)          # Dst Y stride = 8*nc floats
.ifdef SONIC_BFP8_ACTIVATIONS
    bnez a6, 1f             # Compressed output keeps the 144-byte stride
.endif
    slli t3, a2, 7
    sw t3, 60(t0)           # Advance the output by four strips
1:  .ttinsn 0xb21f0010      # SETC16 address mode 3 steps 16 Dst rows
    .irp width, 32, 64, 128
        .if \width != 128
            li t3, \width
            bne a2, t3, 1f
        .endif
        .rept 4
            .rept (128 / \width - 1)
                .ttinsn 0x42080081  # UNPACR duplicate, step Dst Z
            .endr
            .ttinsn 0x42088081      # UNPACR next parameter, step L1 and Dst Z
        .endr
        .ttinsn (0x5e200000 | ((8 * \width - 1) << 10))
        j .Lwide_record
1:
    .endr
.Lwide_record:
    .ttinsn 0x54200005      # SETADCZW reset both Z counters
    .ttinsn 0xb2290001      # SETC16 context 1
    li a5, 0                # No SFPU recording yet
.Lwide_block:
    li t3, 4
    bgeu a4, t3, .Lwide_count
    mv t3, a4
.Lwide_count:
    sub a4, a4, t3
    slli t4, t3, 2
    la t5, .Lwide_sums
    sub t5, t5, t4
    jr t5
    .rept 4
        .ttinsn 0x42220081  # UNPACR step L1 and Dst Y
    .endr
.Lwide_sums:
    .ttinsn 0x51200008      # SETADCXY rewind Dst Y
    bh_vector_wait_unpack
    mul t3, a2, t3
    srli t3, t3, 3          # One replay per 256 words per lane group
    slli t4, t3, 2
    bh_epilogue_target .Lwide_packed
    sub t5, t5, t4

    # Record while executing group zero on the first pass. This is
    # safe with TRISC instruction gathering enabled and on BRISC.
    bh_epilogue_next
    .ttinsn 0xb2010000
    bh_epilogue_load_params
    bnez a5, .Lwide_repeat
    beqz a3, .Lwide_plain
    bh_epilogue_rows_relu
    la a5, .Lrows_relu_end
    j .Lwide_first
.Lwide_plain:
    bh_epilogue_rows
    la a5, .Lrows_end
.Lwide_first:
    sub t4, a5, t3
    jalr t6, 4(t4)
    j .Lwide_more
.Lwide_repeat:
    sub t4, a5, t3
    jalr t6, t4
.Lwide_more:
    .irp offset, 2, 4, 6
        bh_epilogue_next
        .ttinsn (0xb2010000 | \offset)
        bh_epilogue_load_params
        jalr t6, t4
    .endr
    bh_vector_wait_math
    jr t5
    .rept 16
        bh_repeat_rows_relu
    .endr
.Lrows_relu_end:
    jr t6
    .rept 16
        bh_repeat_rows
    .endr
.Lrows_end:
    jr t6
    .rept 48
        .ttinsn 0x41008000
    .endr
    bh_epilogue_pack
.Lwide_packed:
    beqz a4, .Lepilogue_done
    .ttinsn 0xa2040008      # STALLWAIT unpack for pack
    j .Lwide_block
.Lepilogue_done:
    .ttinsn 0xb2010000      # SETC16 reset math Dst offset
    bh_wait 8
    .ttinsn 0x54800004      # SETADCZW reset pack L1 Z
    .ttinsn 0xb2270020      # SETC16 restore PACR mode 2
.ifdef SONIC_BFP8_ACTIVATIONS
    beqz a6, 1f
    .ttinsn 0xb2280820      # Restore PACR mode 3
    sw zero, 272(t0)
    bh_cfg 70, 1
1:
.endif
    sw zero, 60(t0)
    .ttinsn 0xb2290000      # SETC16 restore unpack context 0
    .ttinsn 0x51200002      # SETADCXY reset L1 Y
    bh_vector_end_relu
    bh_cfg 56, 0x00100000
    sw zero, 228(t0)
    bh_cfg 65, 0x00010010
    bh_cfg 84, 0x00400040
    bh_cfg 86, 0x00100010
    bh_cfg 73, 3
    bh_vector_restore
    ret
.size bh_conv_epilogue, .-bh_conv_epilogue

.ifdef SONIC_BFP8_ACTIVATIONS
    # Up to four 8x128 strips. The last chunk also resets Dst Y.
    .rept 31
        .ttinsn 0x41008000
        .ttinsn 0x41010001
    .endr
    .ttinsn 0x41008000
    .ttinsn 0x41018001
.Lepilogue_compressed:
    jr a7
.endif
.endif
.endif

.ifdef SONIC_POOL
.section .text
.option norvc
# The normal kernel takes one contiguous input/output strip. The stem
# passes three independent L1 row pointers, an output and a strip count.
.macro bh_pool_kernel name, stem
.global \name
.type \name, @function
\name:
    li t0, 0xffef0000
    li t1, 0xffe00000
    .if \stem
        bh_cfg 73, 0x33     # Unpack both contexts directly to Dst
    .else
        bh_cfg 73, 0x13
    .endif
    bh_vector_setup
    .set pool_wait, 8       # Drain the packer
    .set pool_pitch, 36     # Nine 64-channel pixels in Dst
    .if \stem
    .ifdef SONIC_STEM_FOLDED
        .set pool_wait, 10  # Also drain the prefetched strip
        .set pool_pitch, 60 # Fifteen BF16 pixels produce seven outputs
    .endif
    .endif
    .ttinsn (0x5e200000 | ((pool_pitch * 16 - 1) << 10))
    .if \stem
        # Address units are 16 bytes. Keep unpack, SFPU and pack
        # configured across all strips in this output row.
        .irp ptr, a0, a1, a2, a3
            srli \ptr, \ptr, 4
            addi \ptr, \ptr, -1
        .endr
    .ifdef SONIC_STEM_FOLDED
        # Unpack directly to BF16 Dst and pack without conversion.
        bh_cfg 1, 0x0aaa0000
        bh_cfg 12, 0x00200000
        bh_cfg 18, 0
        bh_cfg 64, 0x00100015
        bh_cfg 72, 5
        bh_cfg 70, 0x551
        bh_cfg 14, (1792 << 16)   # 56 pixels of 16 BF16 channels
        bh_cfg 15, 32
        bh_pack_setup
        # Use opposite halves of BF16 Dst for the current seven
        # outputs and the three 15-pixel rows of the next window.
        bh_cfg 56, ((pool_pitch * 32) << 16)
        bh_cfg 57, 16384        # Unpack Dst Z selects the 512-row half
        bh_cfg 13, 16384        # Pack Dst Z selects the other half
        sw a0, 0(t1)
        sw a1, 4(t1)
        sw a2, 8(t1)
        bh_stem_pool_load 0
        bh_stem_pool_load 1
        bh_stem_pool_load 2
        bh_wait 2
        li a5, 0
.Lpool_row:
        .irp ptr, a0, a1, a2
            addi \ptr, \ptr, 112
        .endr
        sw a0, 0(t1)
        sw a1, 4(t1)
        sw a2, 8(t1)
        sw a3, 276(t0)
        beqz a5, 1f
        .ttinsn 0xb2010200      # SFPU and pack consume the upper half
        .ttinsn 0x54800041
        .ttinsn 0x54200004      # Unpack into the lower half
        j 2f
1:      .ttinsn 0xb2010000      # SFPU and pack consume the lower half
        .ttinsn 0x54800001
        .ttinsn 0x54201004      # Unpack into the upper half
2:      xori a5, a5, 1
    .else
.Lpool_row:
        bh_cfg 84, (0x00400040 + (pool_pitch << 20))
        sw a0, 304(t0)
        sw a1, 308(t0)
        sw a3, 276(t0)
        bh_vector_unpack
        .ttinsn 0xb2290001     # Switch to the center row
        bh_vector_unpack
        .ttinsn 0xb2290000     # Return to context 0 for the lower row
        bh_wait 2
        bh_cfg 84, ((2 * pool_pitch + 4) * 16)
        sw a2, 304(t0)
        bh_vector_unpack
    .endif
    .else
        srli t4, a0, 4
        addi t4, t4, -1
        sw t4, 304(t0)
        sw t4, 276(t0)         # Pack results over the consumed input rows
        bh_vector_unpack
        .irp row, 36, 72
            bh_wait 2
            bh_cfg 84, ((\row + 4) * 16)
            addi t4, t4, 144
            sw t4, 304(t0)
            bh_vector_unpack
        .endr
    .endif
    bh_vector_wait_unpack
    .if \stem
    .ifdef SONIC_BFP8_ACTIVATIONS
        .ifdef SONIC_STEM_FOLDED
        bh_pool_bfp8_strip 2, 7 # BF16 Dst
        .else
        bh_pool_bfp8_strip 4    # FP32 Dst
        .endif
    .else
        bh_pool_relu_strip
    .endif
    .else
        bh_pool_strip
    .endif
    bh_vector_end_relu
    bh_vector_wait_math
.ifdef SONIC_STEM_FOLDED
    .if \stem
        bh_stem_pool_pack
    .else
        bh_pool_pack
    .endif
.else
    bh_pool_pack
.endif
    bh_wait pool_wait
    .if \stem
    .ifdef SONIC_STEM_FOLDED
        .ttinsn 0x50980000   # Reset pack L1 Z
        addi a3, a3, 14      # Seven pixels in the first BF16 panel
    .else
        .irp ptr, a0, a1, a2
            addi \ptr, \ptr, 128 # Eight FP32 pixels
        .endr
        addi a3, a3, 64      # Advance output by four FP32 pixels
    .endif
        addi a4, a4, -1
        bnez a4, .Lpool_row
    .ifdef SONIC_STEM_FOLDED
        .ttinsn 0xb2010000
        .ttinsn 0x54800001
        .ttinsn 0x54200004
        .ttinsn 0x50340000      # Reset unpack Dst Y
        bh_cfg 56, 0x00100000
        sw zero, 228(t0)
        sw zero, 52(t0)
        bh_cfg 1, 0x20880000
        bh_cfg 12, 0x00400000
        bh_cfg 18, 1
        bh_cfg 64, 0x00100010
        bh_cfg 72, 4
        bh_cfg 70, 1
        sw zero, 56(t0)
        sw zero, 60(t0)
        .ttinsn 0xb2260004   # Restore PACR mode 1
    .endif
    .endif
    bh_cfg 84, 0x00400040
    bh_cfg 73, 3
    bh_vector_restore
    ret
.size \name, .-\name
.endm
    bh_pool_kernel bh_max_pool, 0
.ifdef SONIC_STEM_POOL
    bh_pool_kernel bh_pool_rows, 1
.endif
.endif
