// =============================================================================
//  dpd_top_stub.v -- behavioural stand-in for the HLS dpd_top (board build)
//  Same ports and ap_ctrl_hs / ap_memory timing (1-cycle RAM read latency).
//  Used only by tb_board.v to test the board logic (bridge, RAMs, handshake)
//  quickly; the real dpd_top RTL is verified by HLS C/RTL co-simulation.
//    mode 3 (RESET) : coef = {1.0f, 0, ...}, stat = {0, 1.0f, 0, 0}
//    mode 0/1 (TX)  : dac[i] = {~tx_bytes[i], tx_bytes[i]}, i < 256
//    mode 2 (ADAPT) : coef[i] = {16'h0, adc[i]} for i < 30
// =============================================================================
`timescale 1ns / 1ps

module dpd_top (
    input  wire        ap_clk,
    input  wire        ap_rst,
    input  wire        ap_start,
    output reg         ap_done,
    output wire        ap_idle,
    output reg         ap_ready,
    input  wire [31:0] mode,
    input  wire [15:0] tx_gain_V,
    output reg  [7:0]  tx_bytes_V_address0,
    output reg         tx_bytes_V_ce0,
    input  wire [7:0]  tx_bytes_V_q0,
    output reg  [13:0] dac_out_V_address0,
    output reg         dac_out_V_ce0,
    output reg         dac_out_V_we0,
    output reg  [15:0] dac_out_V_d0,
    output reg  [13:0] adc_in_V_address0,
    output reg         adc_in_V_ce0,
    input  wire [15:0] adc_in_V_q0,
    output reg  [4:0]  mon_coef_address0,
    output reg         mon_coef_ce0,
    output reg         mon_coef_we0,
    output reg  [31:0] mon_coef_d0,
    output reg  [1:0]  mon_stat_address0,
    output reg         mon_stat_ce0,
    output reg         mon_stat_we0,
    output reg  [31:0] mon_stat_d0
);
    localparam IDLE = 0, RST_C = 1, RST_S = 2, RD = 3, RDW = 4, WR = 5, FIN = 6;
    reg [2:0]  st = IDLE;
    reg [8:0]  i;
    reg [1:0]  m;
    assign ap_idle = (st == IDLE);

    always @(posedge ap_clk) begin
        ap_done <= 1'b0; ap_ready <= 1'b0;
        tx_bytes_V_ce0 <= 0; dac_out_V_ce0 <= 0; dac_out_V_we0 <= 0; adc_in_V_ce0 <= 0;
        mon_coef_ce0 <= 0; mon_coef_we0 <= 0; mon_stat_ce0 <= 0; mon_stat_we0 <= 0;
        if (ap_rst) st <= IDLE;
        else case (st)
        IDLE: if (ap_start) begin
                  m <= mode[1:0]; i <= 0; ap_ready <= 1'b1;
                  st <= (mode[1:0] == 2'd3) ? RST_C : RD;
              end
        RST_C: begin
                  mon_coef_ce0 <= 1; mon_coef_we0 <= 1; mon_coef_address0 <= i[4:0];
                  mon_coef_d0 <= (i == 0) ? 32'h3F800000 : 32'h0;
                  if (i == 29) begin i <= 0; st <= RST_S; end else i <= i + 1'b1;
              end
        RST_S: begin
                  mon_stat_ce0 <= 1; mon_stat_we0 <= 1; mon_stat_address0 <= i[1:0];
                  mon_stat_d0 <= (i == 1) ? 32'h3F800000 : 32'h0;
                  if (i == 3) st <= FIN; else i <= i + 1'b1;
              end
        RD:   begin                                    // issue read
                  if (m == 2'd2) begin adc_in_V_ce0 <= 1; adc_in_V_address0 <= i; end
                  else begin tx_bytes_V_ce0 <= 1; tx_bytes_V_address0 <= i[7:0]; end
                  st <= RDW;
              end
        RDW:  st <= WR;                                // RAM output valid next cycle
        WR:   begin
                  if (m == 2'd2) begin
                      mon_coef_ce0 <= 1; mon_coef_we0 <= 1; mon_coef_address0 <= i[4:0];
                      mon_coef_d0 <= {16'h0, adc_in_V_q0};
                  end else begin
                      dac_out_V_ce0 <= 1; dac_out_V_we0 <= 1; dac_out_V_address0 <= i;
                      dac_out_V_d0 <= {~tx_bytes_V_q0, tx_bytes_V_q0};
                  end
                  if ((m == 2'd2 && i == 29) || (m != 2'd2 && i == 255)) st <= FIN;
                  else begin i <= i + 1'b1; st <= RD; end
              end
        FIN:  begin ap_done <= 1'b1; st <= IDLE; end
        endcase
    end
endmodule
