// =============================================================================
//  tb_board.v -- simulation of board_top through its UART
//   ping, RAM write/read-back, then runs of the core in RESET, TX and ADAPT mode
//   with full read-back.  The core is dpd_top_stub.v (behavioural, same ports
//   and handshake); the HLS dpd_top RTL itself is checked by C/RTL co-simulation.
//   Run: board/sim/run_sim.bat
// =============================================================================
`timescale 1ns / 1ps

module tb_board;
    localparam CPB = 100;                        // 1 Mbaud at 100 MHz
    localparam BIT = CPB * 10;                   // ns per UART bit

    reg  clk = 0, btn = 0, rx = 1;
    wire tx;
    wire [3:0] led;
    always #5 clk = ~clk;

    board_top #(.CLKS_PER_BIT(CPB)) dut (.clk(clk), .btn_rst(btn), .uart_rx(rx),
                                         .uart_tx(tx), .led(led));

    // ---------------- PC -> board
    task send(input [7:0] b);
        integer i;
        begin
            rx = 0; #(BIT);
            for (i = 0; i < 8; i = i + 1) begin rx = b[i]; #(BIT); end
            rx = 1; #(BIT);
        end
    endtask

    // ---------------- board -> PC (background receiver into a FIFO)
    reg [7:0] fifo [0:255];
    integer   wp = 0, rp = 0;
    always begin : rcv
        integer i; reg [7:0] b;
        @(negedge tx);
        #(BIT / 2);
        for (i = 0; i < 8; i = i + 1) begin #(BIT); b[i] = tx; end
        #(BIT);
        fifo[wp % 256] = b; wp = wp + 1;
    end
    task recv(output [7:0] b);
        begin
            while (rp == wp) #(BIT);
            b = fifo[rp % 256]; rp = rp + 1;
        end
    endtask

    integer errors = 0;
    task expect8(input [7:0] got, input [7:0] exp, input [8*24-1:0] what);
        if (got !== exp) begin
            errors = errors + 1;
            $display("  MISMATCH %0s: got %02h expected %02h", what, got, exp);
        end
    endtask

    task cmd_hdr(input [7:0] c, input [7:0] sel, input [15:0] addr, input [15:0] cnt);
        begin send(c); send(sel); send(addr[7:0]); send(addr[15:8]); send(cnt[7:0]); send(cnt[15:8]); end
    endtask

    reg [7:0] b;
    reg [31:0] w, cyc;
    integer i, k;
    initial begin
        #20000;                                  // power-on reset (255 cycles) must be over
        // 1. ping
        send("P");
        recv(b); expect8(b, "D", "ping0"); recv(b); expect8(b, "P", "ping1");
        recv(b); expect8(b, "D", "ping2"); recv(b); expect8(b, "1", "ping3");
        $display("[%0t] ping done", $time);

        // 2. write / read back: tx_bytes (1 B), dac (2 B), adc (2 B)
        cmd_hdr("W", 0, 16'd10, 16'd3);
        send(8'hA5); send(8'h3C); send(8'h7E);
        recv(b); expect8(b, "K", "W tx_bytes ack");
        cmd_hdr("R", 0, 16'd10, 16'd3);
        recv(b); expect8(b, 8'hA5, "tx_bytes[10]");
        recv(b); expect8(b, 8'h3C, "tx_bytes[11]");
        recv(b); expect8(b, 8'h7E, "tx_bytes[12]");

        cmd_hdr("W", 2, 16'd16383, 16'd1);
        send(8'h34); send(8'h92);
        recv(b); expect8(b, "K", "W adc ack");
        cmd_hdr("R", 2, 16'd16383, 16'd1);
        recv(b); expect8(b, 8'h34, "adc[16383] lo");
        recv(b); expect8(b, 8'h92, "adc[16383] hi");
        $display("[%0t] memory write/read-back done", $time);

        // 3. run dpd_top in MODE_RESET (3): writes identity coefficients
        send("S"); send(8'd3); send(8'h66); send(8'h66);
        recv(b); expect8(b, "D", "run done");
        for (k = 0; k < 4; k = k + 1) begin recv(b); cyc[k * 8 +: 8] = b; end
        $display("[%0t] dpd_top MODE_RESET finished in %0d cycles", $time, cyc);

        // 4. coefficients: w0 = 1.0f, w0 imag = 0, w1 = 0
        cmd_hdr("R", 3, 16'd0, 16'd3);
        for (i = 0; i < 3; i = i + 1) begin
            for (k = 0; k < 4; k = k + 1) begin recv(b); w[k * 8 +: 8] = b; end
            $display("  coef[%0d] = %08h", i, w);
            if (w !== ((i == 0) ? 32'h3F800000 : 32'h0)) errors = errors + 1;
        end
        // 5. status: delay 0, G = 1+0j, valid 0
        cmd_hdr("R", 4, 16'd0, 16'd4);
        for (i = 0; i < 4; i = i + 1) begin
            for (k = 0; k < 4; k = k + 1) begin recv(b); w[k * 8 +: 8] = b; end
            $display("  stat[%0d] = %08h", i, w);
            if (w !== ((i == 1) ? 32'h3F800000 : 32'h0)) errors = errors + 1;
        end

        // 6. TX run: 256 bytes in, dac[i] = {~b, b} out (stub), read back all 256
        cmd_hdr("W", 0, 16'd0, 16'd256);
        for (i = 0; i < 256; i = i + 1) send((i * 37 + 11) & 255);
        recv(b); expect8(b, "K", "W 256 bytes ack");
        send("S"); send(8'd1); send(8'h9A); send(8'h19);
        recv(b); expect8(b, "D", "TX run done");
        for (k = 0; k < 4; k = k + 1) begin recv(b); cyc[k * 8 +: 8] = b; end
        $display("[%0t] TX run finished in %0d cycles", $time, cyc);
        cmd_hdr("R", 1, 16'd0, 16'd256);
        for (i = 0; i < 256; i = i + 1) begin
            recv(b); expect8(b, (i * 37 + 11) & 255, "dac lo");
            recv(b); expect8(b, ~((i * 37 + 11) & 255), "dac hi");
        end
        // the mode / gain registers must have reached the core
        if (dut.mode !== 32'd1 || dut.gain !== 16'h199A) begin
            errors = errors + 1; $display("  MISMATCH mode/gain %h %h", dut.mode, dut.gain);
        end
        // 7. ADAPT run: 30 adc words in, coef[i] = adc[i] out (stub)
        cmd_hdr("W", 2, 16'd0, 16'd30);
        for (i = 0; i < 30; i = i + 1) begin send(i + 8'h40); send(8'h80 | i); end
        recv(b); expect8(b, "K", "W adc ack");
        send("S"); send(8'd2); send(8'h9A); send(8'h19);
        recv(b); expect8(b, "D", "ADAPT run done");
        for (k = 0; k < 4; k = k + 1) recv(b);
        cmd_hdr("R", 3, 16'd0, 16'd30);
        for (i = 0; i < 30; i = i + 1) begin
            for (k = 0; k < 4; k = k + 1) begin recv(b); w[k * 8 +: 8] = b; end
            if (w !== {16'h0, 8'h80 | i[7:0], i[7:0] + 8'h40}) begin
                errors = errors + 1; $display("  MISMATCH coef[%0d] = %08h", i, w);
            end
        end
        $display("[%0t] TX / ADAPT data paths checked", $time);

        // 8. unknown command
        send("x"); recv(b); expect8(b, "?", "unknown cmd");

        if (errors == 0) $display("*** BOARD SIMULATION PASSED ***");
        else             $display("*** BOARD SIMULATION FAILED: %0d errors ***", errors);
        $finish;
    end

    initial begin #100_000_000; $display("*** TIMEOUT ***"); $finish; end
endmodule
