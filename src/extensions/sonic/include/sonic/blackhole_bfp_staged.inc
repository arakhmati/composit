.ifdef SONIC_SPLIT
.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = output, a1 = bias, a2 = channels, a3 = ReLU, a4 = strips,
# a5 = partial. Only the signed capture consumes Dst semaphores.
# On projections with a free TRISC2, capture and bias run on different
# threads. A negative a3 stops after capture. Otherwise a6 selects
# signed capture plus bias (0), BF16 bias (1), or signed bias (2).
.global bh_staged_capture
.type bh_staged_capture, @function
bh_staged_capture:
    mv a5, a0
    mv a4, a2
    mv a2, a1
    li a3, -1
    j bh_staged_bias
.size bh_staged_capture, .-bh_staged_capture

.global bh_staged_finish
.type bh_staged_finish, @function
bh_staged_finish:
    li a6, 2
    j .Lstaged_setup
.size bh_staged_finish, .-bh_staged_finish

.global bh_partial_bias
.type bh_partial_bias, @function
bh_partial_bias:
    li a6, 1                    # BF16 partials already in L1
    j .Lstaged_setup
.size bh_partial_bias, .-bh_partial_bias

.ifdef SONIC_STEM_FOLDED
# The paired stem consumes a whole biased panel in one unpack.
.global bh_stem_bias
.type bh_stem_bias, @function
bh_stem_bias:
    mv a5, a2
    li a2, 64
    li a3, 2                    # Stem pack layout, with ReLU
    li a4, 7
    j bh_staged_bias
.size bh_stem_bias, .-bh_stem_bias
.endif

.global bh_staged_bias
.type bh_staged_bias, @function
bh_staged_bias:
    li a6, 0                    # First capture signed BFP8_B
.Lstaged_setup:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    # During capture, TRISC1 owns the shared math format until
    # both halves have been published. Pack address modes are local
    # to each issuing thread, so the second thread sets them again.
    bltz a3, 1f
    bh_cfg 1, 0x0acc0000
1:  bh_cfg 12, 0x00100000
    bh_cfg 15, 144
    bh_cfg 18, 0
    bh_cfg 68, 0x10000
    bh_cfg 70, 0x661
    .ttinsn 0x5e803c00          # Pack all 16 channels
    .ttinsn 0xb2260004          # First PACR steps Dst by four rows
    .ttinsn 0xb2274004          # Second also advances L1 Z one chunk
    srli a2, a2, 4              # Panels of sixteen channels
    li t3, 2
    beq a6, t3, .Lstaged_post
    bnez a6, .Lstaged_bf16
    # One exponent section spans both halves of Dst. Each eight-row
    # strip contributes eight exponents, rounded up to 16 bytes once.
    # Keep the tile open until the final PACR in the last active half.
    sw zero, 8(t0)              # Never clamp the pre-bias sum
    mul a6, a2, a4
    addi t3, a6, 1
    srli t3, t3, 1
    slli t3, t3, 16
    sw t3, 272(t0)              # Exp_section_size in 16-byte units
    bh_pack_address a5
    bh_mop_config
    sw a4, 4(t2)
    li t3, 0x41008000
    sw t3, 20(t2)               # Continue packing four rows at a time
    sw t3, 24(t2)
    sw t3, 32(t2)
    mv a7, a2
    bh_group a7
    # With four groups, each Dst half holds eight panels.
    li t4, 12
    bne a7, t4, 1f
    li a7, 8
    li t6, 8
1:
    seqz t4, a7                 # Set Last here only for a single half
    add t4, t4, t3
    sw t4, 28(t2)
    sw t6, 0(t2)
    bh_pack_low
    bh_run_mop
    bh_release_low
    beqz a7, .Lstaged_signed
    addi t5, t3, 1              # High half must end the tile
    li t4, 0xffe80000
    sw zero, 8(t4)
    lw t3, 8(t4)
    andi t3, t3, 0
    sw a7, 0(t2)                # Upper group may be shorter
    sw t5, 28(t2)
    .ttinsn 0xa6ff8009          # SEMWAIT high while empty
    .ttinsn 0x50840200          # High Dst starts at row 512
    bh_run_mop
    bh_release_high
.Lstaged_signed:
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    bh_wait 8, 1
    bgez a3, 1f
    ret
1:  bh_cfg 68, 0x10000
.Lstaged_post:
    bh_cfg 64, 0x00800016       # SrcA from signed BFP8_B
    bh_cfg 72, 6
    j .Lstaged_common
.Lstaged_bf16:
    bh_cfg 64, 0x00800015       # SrcA from BF16 partials
    bh_cfg 72, 5

.Lstaged_common:
    # SrcA consumes a full panel (strips x 8 x 16) per UNPACR.
    # Match the X dimension to the transfer and advance Y by panel.
    slli t4, a4, 7
    slli t3, t4, 16
    or t3, t3, t4
    sw t3, 344(t0)
    sw a2, 260(t0)
    slli t3, t4, 10
    li t4, 0x5e1ffc00           # SETADCXX count minus one
    add t3, t3, t4
    li t4, 0xffe40000
    sw t3, 0(t4)
    # Publish all bias rows once on SrcB at eight-row intervals.
    bh_lhs1
    bh_cfg 112, 0x00100016
    bh_cfg 120, 6
    bh_cfg 59, 128
    srli t3, a1, 4
    addi t3, t3, -1
    sw t3, 496(t0)
    # Paired 128-column blocks use both SrcB banks. Each bank
    # reads its own header and eight adjacent bias rows.
    li a7, 8
    bleu a2, a7, .Lstaged_one_bias
    .rept 7
        .ttinsn 0x42888081
    .endr
    .ttinsn 0x428000c1
    .ttinsn 0x54400005
    bh_wait 4, 1
    srli t3, a1, 4
    addi t3, t3, 8              # Second record, 9 units after first
    sw t3, 496(t0)
    j .Lstaged_rows
.Lstaged_one_bias:
    mv a7, a2
    la t3, .Lstaged_bias_loaded
    slli t4, a2, 2
    sub t3, t3, t4
    jr t3
.Lstaged_rows:
    .rept 7
        .ttinsn 0x42888081
    .endr
    .ttinsn 0x428000c1
.Lstaged_bias_loaded:
    .ttinsn 0x54400005
    .ttinsn 0xb20c0008          # Next eight SrcA rows, retain bias
    .ttinsn 0xb21c0008
    .ttinsn 0xb20d0880          # Rewind SrcA, step to next bias
    .ttinsn 0xb21d0008
    bltz a6, .Lbmath_replay    # Wait for the sums before resetting matrix counters
    .ttinsn 0x3700000f
    .ttinsn 0xb2010000
    srli t3, a5, 4
    addi t3, t3, -1
    sw t3, 304(t0)

    # MOP runs panels x strips. Read the 16-column panel once and
    # release SrcA after the last strip. A single STALLWAIT per panel
    # protects the REPLAY of two PACRs per strip into the final layout.
    # Mode 3 shares one 16-byte-aligned exponent section across
    # all strips of a panel. Pack the entire panel before setting Last.
    li t3, 3
    bne a3, t3, 1f
    addi t3, a4, 1
    srli t3, t3, 1
    slli t4, t3, 16
    sw t4, 272(t0)
    slli t4, t3, 4
    slli t3, a4, 7
    add t3, t3, t4
    sw t3, 60(t0)
    bh_record_begin
    .ttinsn 0x04000101
    .rept 15
        .ttinsn 0x41008000
    .endr
    .ttinsn 0x41010001
    bh_record_end
    j .Lstaged_replay
1:
.ifdef SONIC_STEM_FOLDED
    li t3, 2
    bne a3, t3, .Lstaged_strips
    # Seven strips share 56 exponents rounded up to 64 bytes.
    # Fourteen PACRs produce the 896 mantissas before advancing Z.
    li a3, 1
    bh_cfg 15, 960
    bh_cfg 68, 0x40000
    bh_record_begin
    .ttinsn 0x040000e1
    .rept 13
        .ttinsn 0x41008000
    .endr
    .ttinsn 0x41010001
    bh_record_end
    j .Lstaged_replay
.Lstaged_strips:
.endif
    bh_record_begin
    .ttinsn 0x04000101
    .rept 8
        .ttinsn 0x41008000      # PACR rows 0..3
        .ttinsn 0x41010001      # PACR rows 4..7 and advance
    .endr
    bh_record_end
.Lstaged_replay:
    bh_mop_config
    sw a7, 0(t2)
    sw a4, 4(t2)
    li t3, 0x420200c1           # UNPACR SrcA, advance Y
    sw t3, 8(t2)
    li t3, 0x28100000           # ELWADD, keep both source banks
    sw t3, 20(t2)
    li t3, 0x28504000           # Release SrcA, advance bias
    sw t3, 28(t2)
    sw t3, 32(t2)
    li t3, 0xa2020010           # STALLWAIT packer for matrix
    sw t3, 12(t2)
    slli t3, a4, 5
    li t4, 0x04000000
    or t3, t3, t4
    li t4, 3
    bne a3, t4, 1f
    li a3, 1
    slli t5, a4, 1
    bh_mop_suffix 16, t5
1:  sw t3, 16(t2)
    bh_pack_address a0
    slli a3, a3, 2
    sw a3, 8(t0)                # ReLU only on the final pack
    bh_run_mop
    beq a2, a7, .Lstaged_done
    .ttinsn 0x36800000          # Select the second bias bank
    .ttinsn 0x37000002          # Rewind its row counter, retain Dst
    bh_run_mop
.Lstaged_done:
    bh_reset_unpack_y
    .ttinsn 0x36800000          # Release SrcB only
    .ttinsn 0x3700000f
    .ttinsn 0xb20c0000
    .ttinsn 0xb20d0000
    .ttinsn 0xb21d2000
    .ttinsn 0xb21c0000
    .ttinsn 0xb2270020
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    .ttinsn 0x5e23fc00
    bh_lhs8
    bh_wait 24, 1
    bh_cfg 1, 0x20880000
    bh_cfg 2, 0
    bh_cfg 12, 0x00400000
    bh_cfg 15, 0
    bh_cfg 18, 1
    bh_cfg 68, 0
    bh_cfg 70, 1
.Lstaged_reset_inputs:
    bh_cfg 59, 256
    bh_cfg 64, 0x00100010
    bh_cfg 65, 0x00010010
    bh_cfg 72, 4
    bh_cfg 86, 0x00100010
    bh_cfg 92, 0
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    ret
.size bh_staged_bias, .-bh_staged_bias

# TRISC0 may prepare the new bias while the last MVMULs are still
# running. Keep the matrix counters and shared format unchanged
# until the producer has drained every partial or signed pack.
.global bh_bias_math
.type bh_bias_math, @function
bh_bias_math:
    mv t5, a5                  # Producer signal
    mv t6, a6                  # Expected value
    mv a5, a0                  # Sums
    mv a0, a7                  # Keep unpack descriptors for the next block
    mv a7, a4
    mv a4, a3
    li a6, -1                  # Split the final pack from the bias math
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    srli a2, a2, 4
    bnez a7, .Lstaged_bf16
    j .Lstaged_post
.Lbmath_replay:
    .ttinsn 0xb2010000
    srli t3, a5, 4
    addi t3, t3, -1
    sw t3, 304(t0)

    bh_mop_config
    sw a7, 0(t2)
    sw a4, 4(t2)
    li t3, 0x420200c1           # UNPACR SrcA, advance Y
    sw t3, 8(t2)
    li t3, 0x28100000           # ELWADD, keep both source banks
    sw t3, 20(t2)
    li t3, 0x28504000           # Release SrcA, advance bias
    sw t3, 28(t2)
    sw t3, 32(t2)
    lw t3, 0(t5)
    bgeu t3, t6, 2f
1:  .word 0x0100000f
    lw t3, 0(t5)
    bltu t3, t6, 1b
2:  fence iorw, iorw
    bh_cfg 1, 0x0acc0000
    .ttinsn 0x3700000f
    bh_run_mop
    beq a2, a7, .Lbmath_done
    .ttinsn 0x36800000
    .ttinsn 0x37000002
    bh_run_mop
.Lbmath_done:
    # One credit covers all populated rows, including both halves
    # for a full 256-column block. There is no per-panel pack stall.
    bh_publish_low
    bh_reset_unpack_y
    .ttinsn 0x36800000          # Release SrcB only
    .ttinsn 0x3700000f
    .ttinsn 0xb20c0000
    .ttinsn 0xb20d0000
    .ttinsn 0xb21d2000
    .ttinsn 0xb21c0000
    .ttinsn 0x5e23fc00
    bh_lhs8
    bh_wait 22, 1
    beqz a0, .Lstaged_reset_inputs
    ret

.size bh_bias_math, .-bh_bias_math
# TRISC1 drains the entire tile in one MOP while TRISC0 starts the
# next input. Restore the global format only on the last block.
.global bh_bias_pack
.type bh_bias_pack, @function
bh_bias_pack:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    bh_cfg 12, 0x00100000
    bh_cfg 15, 144
    bh_cfg 18, 0
    bh_cfg 68, 0x10000
    bh_cfg 70, 0x661
    .ttinsn 0x5e803c00
    .ttinsn 0xb2260004
    .ttinsn 0xb2274004
    bh_pack_address a0
    slli a3, a3, 2
    sw a3, 8(t0)
    srli a1, a1, 4
    bh_mop_config
    sw a1, 0(t2)
    sw a2, 4(t2)
    li t3, 0x41008000
    sw t3, 20(t2)
    li t3, 0x41010001
    sw t3, 24(t2)
    sw t3, 28(t2)
    sw t3, 32(t2)
    bh_pack_low
    bh_run_mop
    bh_release_low
    .ttinsn 0xb2270020
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    bh_wait 8, 1
    bh_cfg 2, 0
    bnez a4, .Lbpack_keep
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 15, 0
    bh_cfg 18, 1
    bh_cfg 68, 0
    bh_cfg 70, 1
.Lbpack_keep:
    ret
.size bh_bias_pack, .-bh_bias_pack


# One UNPACR expands an entire rounded panel. A nested MOP visits
# panels x strips. Two MOVB2Ds advance eight rows and the last one
# rewinds SrcB. Hold Dst until the whole panel can be packed to BF16.
.global bh_stage_expand
.type bh_stage_expand, @function
bh_stage_expand:
    li t0, 0xffef0000
    li t1, 0xffe00000
    li t2, 0xffb80000
    bh_cfg 1, 0x0acc0000
    bh_cfg 12, 0x00200000
    bh_cfg 18, 0
    bh_cfg 70, 0x551
    bh_cfg 15, 256
    bh_cfg 120, 6
    slli t3, a3, 23             # 128 elements per strip
    ori t3, t3, 0x16
    sw t3, 448(t0)
    slli t3, a3, 17
    li t4, 0x5e3ffc00
    add t3, t3, t4
    li t4, 0xffe40000
    sw t3, 0(t4)
    .ttinsn 0xb20c0400          # Advance SrcB and Dst by four
    .ttinsn 0xb21c0004
    .ttinsn 0xb20d8000          # Last MOVB2D resets SrcB only
    .ttinsn 0xb21d0004
    .ttinsn 0x3700000f
    .ttinsn 0xb2260004
    .ttinsn 0xb2274004
    bh_pack_address a1
    srli a0, a0, 4
    addi a0, a0, -1
    sw a0, 0(t1)
    addi t3, a3, 1
    srli t3, t3, 1
    slli t4, a3, 3
    add t3, t3, t4
    sw t3, 4(t1)
    bh_record_begin
    .ttinsn 0x04000161
    .ttinsn 0xa2400001
    .ttinsn 0xb000007c
    .ttinsn 0x58000040
    .ttinsn 0x428000c1
    .ttinsn 0x36800000
    .ttinsn 0xa2020010
    .rept 8
        .ttinsn 0x41008000
        .ttinsn 0x41010001
    .endr
    bh_record_end
    sw a2, 0(t2)
    sw a3, 4(t2)
    li t3, 0x04000040           # Set panel base, increment it, unpack
    sw t3, 8(t2)
    li t3, 0x04010020           # Release SrcB and wait for Dst
    sw t3, 12(t2)
    slli t3, a3, 5
    li t4, 0x04018000           # Two PACRs per strip
    or t3, t3, t4
    sw t3, 16(t2)
    li t3, 0x13002000
    sw t3, 20(t2)
    sw t3, 24(t2)
    li t3, 0x13006000
    sw t3, 28(t2)
    sw t3, 32(t2)
    bh_run_mop
    .ttinsn 0x51800002
    .ttinsn 0x54800004
    .ttinsn 0x3700000f
    .ttinsn 0xb20c0000
    .ttinsn 0xb21c0000
    .ttinsn 0xb20d0000
    .ttinsn 0xb21d2000
    .ttinsn 0xb2270020
    bh_lhs8
    bh_wait 24, 1
    bh_cfg 112, 0x00800010
    bh_cfg 120, 4
    bh_cfg 1, 0x20880000
    bh_cfg 12, 0x00400000
    bh_cfg 18, 1
    bh_cfg 70, 1
    sw zero, 60(t0)
    ret
.size bh_stage_expand, .-bh_stage_expand
.endif
.endif
