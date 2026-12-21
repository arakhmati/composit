.ifdef SONIC_BFP8_ACTIVATIONS
.section .text
.option norvc

# a0 = FP32 source, a1 = BFP8_B destination, a2 = count of 8x16 chunks.
# Read forwards so the smaller output can overwrite its own input.
.global bh_compress_bfp8
.type bh_compress_bfp8, @function
bh_compress_bfp8:
    beqz a2, .Lbfp_return
    li t0, 0xffef0000
    li t1, 0xffe00000
    bh_cfg 73, 0x13         # Unpacker 0 writes FP32 directly to Dst
    bh_cfg 68, 0x10000      # One 16-byte exponent section per chunk
    bh_cfg 70, 0x61         # FP32 Dst to BFP8_B
    .ttinsn 0xb2050000      # SETC16 address Dst without wrapping at 64 rows
    srli a0, a0, 4
    addi a0, a0, -1
    srli a1, a1, 4
    addi a1, a1, -1

    sltiu a3, a2, 4
    beqz a3, .Lbfp_stream

# For up to three chunks, avoid the group counters and their setup.
    .ttinsn 0x5e21fc00      # SETADCXX 128 FP32 values
.Lbfp_single:
    sw a0, 304(t0)
    sw a1, 276(t0)
    bh_vector_unpack
    .ttinsn 0xa2020002      # Wait for Dst before packing in place
    .ttinsn 0x41008000
    .ttinsn 0x41010001
    bh_wait 8
    addi a0, a0, 32
    addi a1, a1, 9
    addi a2, a2, -1
    bnez a2, .Lbfp_single
    j .Lbfp_restore

.Lbfp_stream:
    bh_cfg 56, 0x10000000   # Dst Y stride = 64 rows of 16 floats
    bh_cfg 86, 0x00100400   # L1 Y stride = 1024 floats in context 0
    bh_cfg 15, 144          # Pack L1 Z stride = one compressed chunk
    .ttinsn 0xb2274004      # PACR mode 2 steps Dst Y by four and L1 Z by one

# Fill at most 512 Dst rows before reusing them. Each UNPACR reads
# eight chunks except for a possible short final group.
.Lbfp_block:
    sw a0, 304(t0)
    sw a1, 276(t0)
    li a3, 64
    bgeu a2, a3, 1f
    mv a3, a2
1:  sub a2, a2, a3
    li a5, 0                # No previous group on the first iteration
    li a4, 8
    .ttinsn 0x5e2ffc00      # SETADCXX 1024 FP32 values
.Lbfp_group:
    bgeu a3, a4, .Lbfp_load
    mv a4, a3
    la t3, .Lbfp_load
    slli t4, a3, 3          # Two instructions per possible tail length
    sub t3, t3, t4
    jr t3
    .irp chunks, 7, 6, 5, 4, 3, 2, 1
        .ttinsn (0x5e200000 | ((128 * \chunks - 1) << 10))
        j .Lbfp_load
    .endr
.Lbfp_load:
    sub a3, a3, a4
    .ttinsn 0xa2040002      # Wait for the previous group to reach Dst
    .ttinsn 0x42220081      # UNPACR next group, step both Y counters
    beqz a5, .Lbfp_advance
    # Pack the previous group while unpacking into distinct Dst rows.
    .rept 8
        .ttinsn 0x41008000  # PACR four rows
        .ttinsn 0x41010001  # PACR four rows and close the chunk
    .endr
.Lbfp_advance:
    li a5, 1
    bnez a3, .Lbfp_group
    la t3, .Lbfp_done
    slli t4, a4, 3          # Two PACR instructions per remaining chunk
    sub t3, t3, t4
    .ttinsn 0xa2020002      # Wait for the final UNPACR
    jr t3
    .rept 8
        .ttinsn 0x41008000
        .ttinsn 0x41010001
    .endr
.Lbfp_done:
    bh_wait 8
    .ttinsn 0x5120000a      # SETADCXY reset unpack L1 and Dst Y
    .ttinsn 0x51800002      # SETADCXY reset pack Dst Y
    .ttinsn 0x54800004      # SETADCZW reset pack L1 Z
    beqz a2, .Lbfp_stream_end
    li t3, 2048             # 64 * 512 bytes in 16-byte units
    add a0, a0, t3
    addi a1, a1, 576        # 64 * 144 bytes in 16-byte units
    j .Lbfp_block
.Lbfp_stream_end:
    .ttinsn 0xb2270020      # Restore PACR mode 2
    bh_cfg 56, 0x00100000
    bh_cfg 86, 0x00100010
    sw zero, 60(t0)
.Lbfp_restore:
    .ttinsn 0xb2050004
    .ttinsn 0x5e23fc00      # SETADCXX 256-element RHS
    bh_cfg 73, 3
    sw zero, 272(t0)
    bh_cfg 70, 1
.Lbfp_return:
    ret
.size bh_compress_bfp8, .-bh_compress_bfp8
.endif
