// =============================================================================
//  hil_bridge.v -- UART command interpreter for hardware-in-the-loop testing
//
//  Protocol (all multi-byte fields little endian), PC -> board:
//    'P'                                   ping            -> "DPD1"
//    'W' sel addr[2] cnt[2] data...        write cnt words -> 'K'
//    'R' sel addr[2] cnt[2]                read cnt words  -> data...
//    'S' mode gain[2]                      run dpd_top     -> 'D' cycles[4]
//    anything else                                         -> '?'
//
//  Memories (sel : contents, bytes per word):
//    0 : tx_bytes (256 x 8 bit)    1 B      3 : mon_coef (30 x float)  4 B
//    1 : dac_out  (16384 x 16 bit) 2 B      4 : mon_stat (4 x float)   4 B
//    2 : adc_in   (16384 x 16 bit) 2 B
//  cycles = clock cycles from ap_start to ap_done (measured in hardware)
// =============================================================================
`timescale 1ns / 1ps

module hil_bridge #(parameter CLKS_PER_BIT = 100) (
    input  wire        clk,
    input  wire        rst,
    input  wire        rx,
    output wire        tx,
    // memory port (B side of the board memories)
    output reg  [2:0]  m_sel,
    output reg  [13:0] m_addr,
    output reg         m_en,
    output reg         m_we,
    output reg  [31:0] m_wdata,
    input  wire [31:0] m_rdata,      // valid 1 cycle after m_en
    // dpd_top control (ap_ctrl_hs)
    output reg  [31:0] mode,
    output reg  [15:0] gain,
    output reg         core_start,
    input  wire        core_ready,
    input  wire        core_done,
    output wire        running
);
    wire       rx_valid;
    wire [7:0] rx_data;
    reg        tx_start;
    reg  [7:0] tx_data;
    wire       tx_busy;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (.clk(clk), .rst(rst), .rx(rx),
                                                .valid(rx_valid), .data(rx_data));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (.clk(clk), .rst(rst), .start(tx_start),
                                                .data(tx_data), .tx(tx), .busy(tx_busy));

    localparam S_IDLE   = 4'd0,  S_HDR    = 4'd1,  S_WDATA  = 4'd2,  S_WWRITE = 4'd3,
               S_RISSUE = 4'd4,  S_RWAIT  = 4'd5,  S_RSEND  = 4'd6,  S_RUN    = 4'd7,
               S_SEND   = 4'd8,  S_TXW1   = 4'd9,  S_TXW2   = 4'd10;

    reg [3:0]  st = S_IDLE, ret;          // ret: state after a byte has been sent
    reg [7:0]  cmd;
    reg [2:0]  hcnt;                      // header bytes received
    reg [39:0] hdr;
    reg [15:0] cnt;                       // words left
    reg [13:0] addr;                      // next RAM address
    reg [2:0]  nb, bi;                    // bytes per word, byte index
    reg [31:0] wbuf;
    reg [39:0] sbuf;                      // reply buffer (sent LSB first)
    reg [2:0]  slen;
    reg [31:0] cyc;
    reg [1:0]  wait_n;

    assign running = (st == S_RUN);

    function [2:0] bytes_of(input [2:0] s);
        bytes_of = (s == 3'd0) ? 3'd1 : (s <= 3'd2) ? 3'd2 : 3'd4;
    endfunction

    always @(posedge clk) begin
        m_en     <= 1'b0;
        m_we     <= 1'b0;
        tx_start <= 1'b0;
        if (rst) begin
            st <= S_IDLE; core_start <= 1'b0; mode <= 32'd0; gain <= 16'd0;
        end else case (st)
        S_IDLE:
            if (rx_valid) begin
                cmd <= rx_data; hcnt <= 0; hdr <= 0;
                case (rx_data)
                    "P":             begin sbuf <= "1DPD"; slen <= 3'd4; st <= S_SEND; end
                    "W", "R", "S":   st <= S_HDR;
                    default:         begin sbuf <= "?";    slen <= 3'd1; st <= S_SEND; end
                endcase
            end
        S_HDR:
            if (rx_valid) begin
                hdr[hcnt * 8 +: 8] <= rx_data;
                hcnt <= hcnt + 1'b1;
                if ((cmd == "S" && hcnt == 3'd2) || (cmd != "S" && hcnt == 3'd4)) begin
                    if (cmd == "S") begin
                        mode       <= {24'd0, hdr[7:0]};
                        gain       <= {rx_data, hdr[15:8]};
                        core_start <= 1'b1;
                        cyc        <= 0;
                        st         <= S_RUN;
                    end else begin
                        m_sel  <= hdr[2:0];
                        addr   <= hdr[21:8];
                        cnt    <= {rx_data, hdr[31:24]};
                        nb     <= bytes_of(hdr[2:0]);
                        bi     <= 0;
                        wbuf   <= 0;
                        if ({rx_data, hdr[31:24]} == 16'd0) begin
                            sbuf <= (cmd == "W") ? "K" : 40'd0;
                            slen <= (cmd == "W") ? 3'd1 : 3'd0;
                            st   <= (cmd == "W") ? S_SEND : S_IDLE;
                        end else
                            st <= (cmd == "W") ? S_WDATA : S_RISSUE;
                    end
                end
            end
        // ---------------- write: collect nb bytes, then one RAM write
        S_WDATA:
            if (rx_valid) begin
                wbuf[bi * 8 +: 8] <= rx_data;
                if (bi == nb - 1) st <= S_WWRITE;
                else bi <= bi + 1'b1;
            end
        S_WWRITE: begin
            m_en <= 1'b1; m_we <= 1'b1; m_wdata <= wbuf;
            m_addr <= addr; addr <= addr + 1'b1;
            bi <= 0; wbuf <= 0;
            if (cnt == 16'd1) begin sbuf <= "K"; slen <= 3'd1; st <= S_SEND; end
            else st <= S_WDATA;
            cnt <= cnt - 1'b1;
        end
        // ---------------- read: one RAM read, then nb bytes out
        S_RISSUE: begin
            m_en <= 1'b1; m_addr <= addr; addr <= addr + 1'b1;
            wait_n <= 2'd2; st <= S_RWAIT;           // RAM reads 1 cycle after m_en
        end
        S_RWAIT:
            if (wait_n == 0) begin wbuf <= m_rdata; bi <= 0; st <= S_RSEND; end
            else wait_n <= wait_n - 1'b1;
        S_RSEND: begin
            tx_data <= wbuf[bi * 8 +: 8]; tx_start <= 1'b1;
            if (bi == nb - 1) begin
                ret <= (cnt == 16'd1) ? S_IDLE : S_RISSUE;
                cnt <= cnt - 1'b1;
            end else
                ret <= S_RSEND;
            bi <= bi + 1'b1;
            st <= S_TXW1;
        end
        // ---------------- run dpd_top (ap_ctrl_hs)
        S_RUN: begin
            cyc <= cyc + 1'b1;
            if (core_ready) core_start <= 1'b0;
            if (core_done) begin
                core_start <= 1'b0;
                sbuf <= {cyc + 1'b1, "D"}; slen <= 3'd5; st <= S_SEND;
            end
        end
        // ---------------- send slen bytes of sbuf, LSB first
        S_SEND:
            if (slen == 0) st <= S_IDLE;
            else begin
                tx_data <= sbuf[7:0]; tx_start <= 1'b1;
                sbuf <= sbuf >> 8; slen <= slen - 1'b1;
                ret <= S_SEND; st <= S_TXW1;
            end
        S_TXW1: st <= S_TXW2;                       // uart_tx raises busy this cycle
        S_TXW2: if (!tx_busy) st <= ret;
        default: st <= S_IDLE;
        endcase
    end
endmodule
