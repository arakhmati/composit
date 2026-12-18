# Single-shot 8x16 @ 16x16 chain. A fresh Ethernet L1 mailbox holds a
# 512-byte result with a 16-byte ready trailer. One sender per channel.
# TXQ0 fields and ETH_TXQ_CMD_START_DATA are defined by ttsim v1.19.0
# data/bh/tile_regs.json and src/tile.cpp (eth_txq_regs_wr32).
.equ MAILBOX, 0x10000
.equ TXQ, 0xffb90000
.equ LINK_RECORD, 0xd8   # First link in bh_profile_header

# C is already in Ethernet SRAM. Reuse its L1 slot to write a 32-bit
# register through NoC0. The low four address bits must match.
.macro tx_reg offset, value
    li a0, C_L1 + (\offset & 15)
    li a1, TXQ + \offset
    li a2, \value
    sw a2, 0(a0)
    bh_store a0, TX_NOC, a1, 4
.endm

.section .text
.option norvc
.global _start
_start:
    j .Lboot
    .org 0x20
    bh_profile_header
.Lboot:
    bh_init
    li s0, A_L1
    li s1, B_L1
    li s2, DRAM_BASE
    bh_load s2, B_NOC, s1, 1024
.ifdef RX_NOC
    li s3, MAILBOX + C_STEP
.Lreceive:
    bh_load s3, RX_NOC, s0, 16
    lw a0, 0(s0)
    beqz a0, .Lreceive
    li s3, MAILBOX
    bh_load s3, RX_NOC, s0, C_STEP
.ifdef SONIC_PROFILE
    li a0, ((RX_NOC & 63) - 19)
    sw a0, (LINK_RECORD+0)(zero)
.endif
.else
    bh_load s2, A_NOC, s0, C_STEP
.endif
    bh_zero
    bh_matmul s0, s1
    bh_pack C_L1
    li s0, C_L1
    bh_store s0, C_NOC, s2, C_STEP
.ifdef TX_NOC
    li s3, MAILBOX
    bh_store s0, TX_NOC, s3, C_STEP
    li a0, 1
    sw a0, 0(s0)
    sw zero, 4(s0)
    sw zero, 8(s0)
    sw zero, 12(s0)
    addi s3, s3, C_STEP
    bh_store s0, TX_NOC, s3, 16
    tx_reg 0x14, MAILBOX
    tx_reg 0x18, (C_STEP+16)
    tx_reg 0x1c, MAILBOX
    tx_reg 0x04, 2
.ifdef SONIC_PROFILE
    li a0, ((TX_NOC & 63) - 19)
    sw a0, (LINK_RECORD+4)(zero)
    li a0, C_STEP
    sw a0, (LINK_RECORD+8)(zero)
    li a0, (C_STEP+16)
    sw a0, (LINK_RECORD+12)(zero)
.endif
.endif
    li a0, DONE
    li a1, 1
    sw a1, 0(a0)
.Lidle:
    j .Lidle
