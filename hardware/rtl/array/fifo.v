// Synchronous FIFO. dout always shows the oldest entry.
// Used as the Weight FIFO of the OS-V dataflow (paper Sec. IV-D), one per PE.
// A push when full or a pop when empty is an error and is reported in simulation.
`default_nettype none
module fifo #(
    parameter W     = 512,
    parameter DEPTH = 8           // a power of two
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         push,
    input  wire [W-1:0] din,
    input  wire         pop,
    output wire [W-1:0] dout,
    output wire         empty,
    output wire         full
);
    localparam AW = $clog2(DEPTH);
    reg [W-1:0]  mem [0:DEPTH-1];
    reg [AW:0]   wp, rp;
    assign empty = (wp == rp);
    assign full  = (wp[AW] != rp[AW]) && (wp[AW-1:0] == rp[AW-1:0]);
    assign dout  = mem[rp[AW-1:0]];
    always @(posedge clk) begin
        if (rst) begin
            wp <= 0;
            rp <= 0;
        end else begin
            if (push) begin
                mem[wp[AW-1:0]] <= din;
                wp <= wp + 1;
            end
            if (pop) rp <= rp + 1;
`ifndef SYNTHESIS
            if (push && full && !pop) $display("ERROR fifo %m: push when full");
            if (pop && empty)         $display("ERROR fifo %m: pop when empty");
`endif
        end
    end
endmodule
`default_nettype wire
