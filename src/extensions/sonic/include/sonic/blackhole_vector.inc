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
    bh_cfg 73, 0x13
    bh_vector_setup
    .irp ptr, a0, a1, a2
        srli \ptr, \ptr, 4
        addi \ptr, \ptr, -1
    .endr
    li a4, 1
    la a5, .Lresidual_replayed
    la a6, .Lresidual_packed
    .ttinsn (0x5e200000 | ((1024 - 1) << 10))
    li t6, 64
.Lresidual_page:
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
    bh_cfg 84, 0x00400040
    sw a0, 304(t0)
    sw a2, 276(t0)
    bh_vector_unpack
    bh_wait 2
    bh_cfg 84, (68 * 16)
    sw a1, 304(t0)
    bh_vector_unpack
    bh_vector_wait_unpack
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
    bh_vector_wait_math
    jr t5
    bh_epilogue_pack
.Lresidual_packed:
    bh_wait 8
    bh_epilogue_next
    addi a0, a0, 256
    addi a1, a1, 256
    addi a2, a2, 256
    addi a3, a3, -1024
    bgtz a3, .Lresidual_page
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
.global bh_conv_epilogue
.type bh_conv_epilogue, @function
bh_conv_epilogue:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x13
    bh_vector_setup
    bh_vector_negative_zero
    bh_cfg 56, 0x10000000   # Dst Y stride = 64 rows of FP32
    slli t3, a2, 2
    sw t3, 228(t0)          # Dst Z stride = nc floats
    srli t3, a5, 4
    sw t3, 260(t0)          # L1 Z stride in groups of 16 floats
    bh_cfg 84, (68 * 16)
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
    bh_epilogue_broadcast
    bh_wait 2
    bh_cfg 56, 0x00100000
    sw zero, 228(t0)
    bh_cfg 65, 0x00010010
    bh_cfg 84, 0x00400040
    la t3, .Lsums
    sub t3, t3, t6
    jr t3
    .irp width, 128, 112, 96, 80, 64, 48, 32, 16
        .ttinsn (0x5e200000 | ((8 * \width - 1) << 10))
        j .Lsums
    .endr
.Lsums:
    srli a0, a0, 4
    addi a0, a0, -1
    slli a2, a2, 1          # strip stride in 16-byte units
    la t5, .Lpacked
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
    sw a0, 304(t0)
    sw a0, 276(t0)
    bh_vector_unpack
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
    bh_wait 8
    bh_epilogue_next
    add a0, a0, a2
    addi a4, a4, -1
    bnez a4, .Lstrip
    bh_vector_end_relu
    bh_cfg 73, 3
    bh_vector_restore
    ret
.size bh_conv_epilogue, .-bh_conv_epilogue
.endif
.endif

.ifdef SONIC_POOL
.section .text
.option norvc
# The normal kernel takes one contiguous input/output strip. The stem
# passes three independent L1 row pointers and a separate output.
.macro bh_pool_kernel name, stem
.global \name
.type \name, @function
\name:
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x13         # Unpack FP32 directly to Dst
    bh_vector_setup
    .ttinsn (0x5e200000 | ((576 - 1) << 10))  # Nine 64-channel pixels
    srli t4, a0, 4
    addi t4, t4, -1
    sw t4, 304(t0)
    .if \stem
        srli t3, a3, 4
        addi t3, t3, -1
        sw t3, 276(t0)
    .else
        sw t4, 276(t0)      # Pack results over the consumed input rows
    .endif
    bh_vector_unpack
    .irp row, 36, 72
        bh_wait 2
        bh_cfg 84, ((\row + 4) * 16)
        .if \stem
            srli t4, a1, 4
            addi t4, t4, -1
            mv a1, a2
        .else
            addi t4, t4, 144
        .endif
        sw t4, 304(t0)
        bh_vector_unpack
    .endr
    bh_vector_wait_unpack
    .if \stem
        bh_pool_relu_strip
    .else
        bh_pool_strip
    .endif
    bh_vector_end_relu
    bh_vector_wait_math
    bh_pool_pack
    bh_wait 8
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
