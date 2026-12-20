// =============================================================================
//  dpram.v -- true dual-port block RAM, 1-cycle registered read on both ports
//             port A: dpd_top (ap_memory), port B: UART bridge
// =============================================================================
`timescale 1ns / 1ps

module dpram #(parameter DW = 16, parameter AW = 14) (
    input  wire          clk,
    input  wire          a_en,
    input  wire          a_we,
    input  wire [AW-1:0] a_addr,
    input  wire [DW-1:0] a_din,
    output reg  [DW-1:0] a_dout,
    input  wire          b_en,
    input  wire          b_we,
    input  wire [AW-1:0] b_addr,
    input  wire [DW-1:0] b_din,
    output reg  [DW-1:0] b_dout
);
    (* ram_style = "block" *) reg [DW-1:0] mem [0:(1 << AW) - 1];

    integer i;
    initial for (i = 0; i < (1 << AW); i = i + 1) mem[i] = {DW{1'b0}};

    always @(posedge clk)
        if (a_en) begin
            if (a_we) mem[a_addr] <= a_din;
            a_dout <= mem[a_addr];
        end

    always @(posedge clk)
        if (b_en) begin
            if (b_we) mem[b_addr] <= b_din;
            b_dout <= mem[b_addr];
        end
endmodule
