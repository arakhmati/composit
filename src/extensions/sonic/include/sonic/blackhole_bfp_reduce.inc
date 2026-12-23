.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_WEIGHTS
.section .text
.option norvc

# A short upper group needs a different MOP inner count. Wait only for
# expansion, not execution, before changing the MOP configuration.
.macro bh_reduce_panels panels
    beq a1, a6, 1f
    sw zero, 8(a7)
    lw t3, 8(a7)
    andi t3, t3, 0
    sw \panels, 4(t2)
1:
.endm

# Shared by the live-Dst and L1-partial loops. The paired path visits
# both faces of a K=32 tile before advancing the phase. The single-face
# path completes all phases on each K=16 face.
.set BH_REDUCE_STEP, 1
.ifdef SONIC_BFP8_FOLDED
.if SONIC_FIDELITY_PHASES == 2
.set BH_REDUCE_STEP, 2
.endif
.endif

.macro bh_reduce_setup step, resume=zero
    beqz \resume, .Lnew_mma\@
    .ttinsn 0x3700000f
    j .Lreplay_ready\@
.Lnew_mma\@:
    bh_math_setup
.if \step == 2
    .ttinsn 0xb21d0800      # Restore Dst after face 0, retain fidelity
    .ttinsn 0xb21e2800      # Advance fidelity after face 1
.endif
    bh_record_begin
.if \step == 2
    # Replay up to eight strips, switching both source banks after
    # each face. Only the last panel switches banks.
    .ttinsn 0x04000181
    .irp last, 0x26c04000, 0x26c08000, 0x2600c000
        .rept 7
        .ttinsn 0x26000000
        .endr
        .ttinsn \last
    .endr
.else
    bh_record_mma
.endif
    bh_record_end
.Lreplay_ready\@:
    bh_mop_config
    li t3, SONIC_FIDELITY_PHASES
    sw t3, 0(t2)
    bh_mop_suffix 8, a2
    sw t3, 32(t2)            # End of nonfinal outer iteration
    li t4, 0x20000
    add t3, t3, t4
    sw t3, 28(t2)            # End of final outer iteration
    add t3, t3, t4
    sw t3, 20(t2)            # Next column
.endm

.macro bh_reduce_k count, step
1:
.if \step == 2
    .ttinsn 0xb2070003      # Flip banks without clearing data-valid
    bh_run_mop             # Phase 0 on both K faces
    .ttinsn 0xb2070000      # Return banks to unpack as consumed
    bh_run_mop             # Phase 1 on both K faces
    .ttinsn 0x37000008      # Reset fidelity
.else
    bh_run_mop
.endif
    addi \count, \count, -\step
    bnez \count, 1b
.endm

# a0 = total K tiles, a1 = columns, a2 = strips, a3 = K tiles per slice.
.macro bh_bfp_reduce_math_function name, step, stream=0
.global \name
.type \name, @function
\name:
    li a4, 0
.if \stream
.global bh_bfp_reduce_stream
.type bh_bfp_reduce_stream, @function
bh_bfp_reduce_stream:
.endif
    li t0, 0xffef0000
    bh_cfg 1, 0x0acc0000    # BF16 accumulator, implied source formats
    li t1, 0xffe00000
    li t2, 0xffb80000
    li a7, 0xffe80000
    bh_reduce_setup \step, a4
    srli a1, a1, 4
    bh_group a1
    mv a6, t6
    sw a6, 4(t2)
    bh_math_low
.if \step == 1
    li t3, 12
    bne a1, t3, .Lreduce_normal\@
    # Four SrcA groups of four panels. Keep two adjacent groups in
    # each Dst half, starting the second at strips * 4 * 8 rows.
    li t6, 0xffe40000
    li t4, 0xb2010000
    slli t3, a2, 5
    or t4, t4, t3
    mv a5, a0
    bh_reduce_k a5, 1
    sw t4, 0(t6)
    mv a5, a0
    bh_reduce_k a5, 1
    bh_publish_low
    .ttinsn 0xa6ff800a
    .ttinsn 0x10100001
    .ttinsn 0xb2010200
    mv a5, a0
    bh_reduce_k a5, 1
    addi t4, t4, 512
    sw t4, 0(t6)
    bh_reduce_k a0, 1
    bh_publish_high
    j .Lreduce_done\@
.Lreduce_normal\@:
.endif
    bnez a1, .Lreduce_two\@
    # A single SrcA group sees uninterrupted K across all slices.
    bh_reduce_k a0, \step
    bh_publish_low
    j .Lreduce_done\@
.Lreduce_two\@:
    .ttinsn 0xa6ff800a      # SEMWAIT high while full
    .ttinsn 0x10100001      # ZEROACC high half once
    j .Lreduce_slice\@
.Lreduce_more\@:
    bh_reduce_panels a6
.Lreduce_slice\@:
    mv a4, a3
    bgeu a0, a3, 1f
    mv a4, a0
1:  sub a0, a0, a4
    .ttinsn 0xb2010000      # SETC16 Dst row 0, retain prior low sums
    mv a5, a4
    bh_reduce_k a5, \step
    bnez a0, .Lreduce_upper\@
    bh_publish_low
.Lreduce_upper\@:
    bh_reduce_panels a1
    .ttinsn 0xb2010200      # SETC16 Dst row 512, retain prior high sums
    bh_reduce_k a4, \step
    bnez a0, .Lreduce_more\@
    bh_publish_high
.Lreduce_done\@:
    bh_wait 16, 1
    ret
.if \stream
.size bh_bfp_reduce_stream, .-bh_bfp_reduce_stream
.endif
.size \name, .-\name
.endm

bh_bfp_reduce_math_function bh_bfp_reduce_math, BH_REDUCE_STEP
.ifdef SONIC_BFP8_FOLDED
bh_bfp_reduce_math_function bh_bfp_reduce_math_k16, 1, 1
.endif


# TRISC2 widens the final BF16 sum to FP32 in L1 once per output.
# a0 = result, a1 = columns, a2 = strips.
.global bh_bfp_reduce_pack
.type bh_bfp_reduce_pack, @function
bh_bfp_reduce_pack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    bh_cfg 12, 0x00200000  # Source stride of sixteen BF16 values
    bh_cfg 18, 0
    bh_cfg 70, 0x501       # BF16 Dst to FP32
    bh_pack_address a0
    slli t3, a1, 18
    sw t3, 56(t0)
    bh_cfg 15, 64
    bh_panel_stride
    bh_pack_setup
    bh_record_begin
    bh_record_pack_strip
    bh_record_end
    bh_mop_config
    sw a2, 4(t2)
    li t3, 0x04000080
    sw t3, 20(t2)           # Next strip
    li t3, 0x04020080
    sw t3, 32(t2)           # Next column
    li t3, 0x04040080
    sw t3, 28(t2)           # Last column
    srli a1, a1, 4
    bh_group a1
    sw t6, 0(t2)
    bh_pack_low
    bh_run_mop
    bh_release_low
    beqz a1, .Lreduce_packed
    li a7, 0xffe80000
    sw zero, 8(a7)
    lw t3, 8(a7)
    andi t3, t3, 0
    sw a1, 0(t2)
    .ttinsn 0xa6ff8009      # SEMWAIT high while empty
    .ttinsn 0x50840200      # SETADC pack Dst Y = 512
    bh_run_mop
    bh_release_high
.Lreduce_packed:
    bh_wait 8, 1
    bh_panel_end
    sw zero, 60(t0)
    sw zero, 56(t0)
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 70, 1
    bh_cfg 1, 0x20880000
    ret
.size bh_bfp_reduce_pack, .-bh_bfp_reduce_pack
.endif
.endif
