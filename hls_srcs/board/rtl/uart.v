// =============================================================================
//  uart.v -- 8N1 UART receiver / transmitter (CLKS_PER_BIT = f_clk / baud)
//            100 MHz / 1 Mbaud -> CLKS_PER_BIT = 100
// =============================================================================
`timescale 1ns / 1ps

module uart_rx #(parameter CLKS_PER_BIT = 100) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,
    output reg        valid,      // one-cycle pulse
    output reg  [7:0] data
);
    // 2-flop synchroniser (rx idles high)
    reg r0 = 1'b1, r1 = 1'b1;
    always @(posedge clk) begin r0 <= rx; r1 <= r0; end

    localparam IDLE = 2'd0, START = 2'd1, BITS = 2'd2, STOP = 2'd3;
    reg [1:0]  st  = IDLE;
    reg [15:0] cnt = 0;
    reg [2:0]  bit_i = 0;

    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            st <= IDLE; cnt <= 0; bit_i <= 0;
        end else case (st)
            IDLE:  if (!r1) begin st <= START; cnt <= 0; end
            START: if (cnt == CLKS_PER_BIT / 2 - 1) begin        // middle of start bit
                       if (!r1) begin st <= BITS; cnt <= 0; bit_i <= 0; end
                       else st <= IDLE;                         // glitch
                   end else cnt <= cnt + 1'b1;
            BITS:  if (cnt == CLKS_PER_BIT - 1) begin
                       cnt <= 0;
                       data <= {r1, data[7:1]};                 // LSB first
                       if (bit_i == 3'd7) st <= STOP;
                       bit_i <= bit_i + 1'b1;
                   end else cnt <= cnt + 1'b1;
            STOP:  if (cnt == CLKS_PER_BIT - 1) begin
                       st <= IDLE; cnt <= 0;
                       valid <= r1;                             // drop framing errors
                   end else cnt <= cnt + 1'b1;
        endcase
    end
endmodule

module uart_tx #(parameter CLKS_PER_BIT = 100) (
    input  wire       clk,
    input  wire       rst,
    input  wire       start,      // accepted when !busy
    input  wire [7:0] data,
    output reg        tx = 1'b1,
    output wire       busy
);
    reg [9:0]  sh  = 10'h3FF;
    reg [3:0]  n   = 0;          // bits left
    reg [15:0] cnt = 0;
    assign busy = (n != 0);

    always @(posedge clk) begin
        if (rst) begin
            tx <= 1'b1; n <= 0; cnt <= 0;
        end else if (n == 0) begin
            tx <= 1'b1;
            if (start) begin sh <= {1'b1, data, 1'b0}; n <= 4'd10; cnt <= 0; end
        end else begin
            tx <= sh[0];
            if (cnt == CLKS_PER_BIT - 1) begin
                cnt <= 0; sh <= {1'b1, sh[9:1]}; n <= n - 1'b1;
            end else cnt <= cnt + 1'b1;
        end
    end
endmodule
