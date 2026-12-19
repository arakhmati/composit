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
.endif
