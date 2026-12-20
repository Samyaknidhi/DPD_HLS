// =============================================================================
//  board_top.v -- hardware-in-the-loop wrapper for dpd_top (Basys3 / Arty A7)
//
//   PC (USB-UART, 1 Mbaud) <-> hil_bridge <-> 5 dual-port RAMs <-> dpd_top
//
//   The PC runs the analog models (DAC, PA, coupler, ADC) and the metrics; the
//   FPGA runs the complete digital DPD: QAM, RRC, predistorter, DUC, DDC and
//   the ILA estimator/solver.  See board/README.md.
//
//   LEDs: 0 heartbeat, 1 dpd_top running, 2 UART RX activity, 3 dpd_top idle
// =============================================================================
`timescale 1ns / 1ps

module board_top #(parameter CLKS_PER_BIT = 100) (
    input  wire       clk,          // 100 MHz
    input  wire       btn_rst,      // active-high reset button
    input  wire       uart_rx,      // from PC
    output wire       uart_tx,      // to PC
    output wire [3:0] led
);
    // ---------------- reset: power-on + button, synchronous
    reg [7:0] por = 8'hFF;
    reg       b0 = 1'b0, b1 = 1'b0;
    always @(posedge clk) begin
        b0 <= btn_rst; b1 <= b0;
        if (b1)            por <= 8'hFF;
        else if (por != 0) por <= por - 1'b1;
    end
    wire rst = (por != 0);

    // ---------------- bridge
    wire [2:0]  m_sel;
    wire [13:0] m_addr;
    wire        m_en, m_we;
    wire [31:0] m_wdata;
    reg  [31:0] m_rdata;
    wire [31:0] mode;
    wire [15:0] gain;
    wire        core_start, core_ready, core_done, core_idle, running;

    hil_bridge #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_bridge (
        .clk(clk), .rst(rst), .rx(uart_rx), .tx(uart_tx),
        .m_sel(m_sel), .m_addr(m_addr), .m_en(m_en), .m_we(m_we),
        .m_wdata(m_wdata), .m_rdata(m_rdata),
        .mode(mode), .gain(gain), .core_start(core_start),
        .core_ready(core_ready), .core_done(core_done), .running(running));

    // ---------------- dpd_top memory ports (ap_memory, word addressed)
    wire [7:0]  txb_addr;   wire txb_ce;                     wire [7:0]  txb_q;
    wire [13:0] dac_addr;   wire dac_ce, dac_we;  wire [15:0] dac_d;
    wire [13:0] adc_addr;   wire adc_ce;                     wire [15:0] adc_q;
    wire [4:0]  coef_addr;  wire coef_ce, coef_we; wire [31:0] coef_d;
    wire [1:0]  stat_addr;  wire stat_ce, stat_we; wire [31:0] stat_d;

    dpd_top u_dpd (
        .ap_clk(clk), .ap_rst(rst),
        .ap_start(core_start), .ap_done(core_done), .ap_idle(core_idle), .ap_ready(core_ready),
        .mode(mode), .tx_gain_V(gain),
        .tx_bytes_V_address0(txb_addr), .tx_bytes_V_ce0(txb_ce), .tx_bytes_V_q0(txb_q),
        .dac_out_V_address0(dac_addr),  .dac_out_V_ce0(dac_ce),  .dac_out_V_we0(dac_we),
        .dac_out_V_d0(dac_d),
        .adc_in_V_address0(adc_addr),   .adc_in_V_ce0(adc_ce),   .adc_in_V_q0(adc_q),
        .mon_coef_address0(coef_addr),  .mon_coef_ce0(coef_ce),  .mon_coef_we0(coef_we),
        .mon_coef_d0(coef_d),
        .mon_stat_address0(stat_addr),  .mon_stat_ce0(stat_ce),  .mon_stat_we0(stat_we),
        .mon_stat_d0(stat_d));

    // ---------------- memories (A: dpd_top, B: bridge)
    wire [7:0]  b_txb;  wire [15:0] b_dac, b_adc;  wire [31:0] b_coef, b_stat;
    wire [15:0] unused_dac, unused_coef, unused_stat;

    dpram #(.DW(8),  .AW(8))  m_txb  (.clk(clk),
        .a_en(txb_ce), .a_we(1'b0), .a_addr(txb_addr), .a_din(8'd0), .a_dout(txb_q),
        .b_en(m_en && m_sel == 3'd0), .b_we(m_we), .b_addr(m_addr[7:0]),
        .b_din(m_wdata[7:0]), .b_dout(b_txb));
    dpram #(.DW(16), .AW(14)) m_dac  (.clk(clk),
        .a_en(dac_ce), .a_we(dac_we), .a_addr(dac_addr), .a_din(dac_d), .a_dout(),
        .b_en(m_en && m_sel == 3'd1), .b_we(m_we), .b_addr(m_addr),
        .b_din(m_wdata[15:0]), .b_dout(b_dac));
    dpram #(.DW(16), .AW(14)) m_adc  (.clk(clk),
        .a_en(adc_ce), .a_we(1'b0), .a_addr(adc_addr), .a_din(16'd0), .a_dout(adc_q),
        .b_en(m_en && m_sel == 3'd2), .b_we(m_we), .b_addr(m_addr),
        .b_din(m_wdata[15:0]), .b_dout(b_adc));
    dpram #(.DW(32), .AW(5))  m_coef (.clk(clk),
        .a_en(coef_ce), .a_we(coef_we), .a_addr(coef_addr), .a_din(coef_d), .a_dout(),
        .b_en(m_en && m_sel == 3'd3), .b_we(m_we), .b_addr(m_addr[4:0]),
        .b_din(m_wdata), .b_dout(b_coef));
    dpram #(.DW(32), .AW(2))  m_stat (.clk(clk),
        .a_en(stat_ce), .a_we(stat_we), .a_addr(stat_addr), .a_din(stat_d), .a_dout(),
        .b_en(m_en && m_sel == 3'd4), .b_we(m_we), .b_addr(m_addr[1:0]),
        .b_din(m_wdata), .b_dout(b_stat));

    always @(*)
        case (m_sel)
            3'd0:    m_rdata = {24'd0, b_txb};
            3'd1:    m_rdata = {16'd0, b_dac};
            3'd2:    m_rdata = {16'd0, b_adc};
            3'd3:    m_rdata = b_coef;
            default: m_rdata = b_stat;
        endcase

    // ---------------- LEDs
    reg [26:0] hb = 0;
    reg [22:0] rx_led = 0;
    always @(posedge clk) begin
        hb <= hb + 1'b1;
        if (!uart_rx)          rx_led <= {23{1'b1}};
        else if (rx_led != 0)  rx_led <= rx_led - 1'b1;
    end
    assign led = {core_idle, (rx_led != 0), running, hb[26]};
endmodule
