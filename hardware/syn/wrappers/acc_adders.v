// Synthesis-only wrapper: the arithmetic of one accumulator bank
// (hardware/rtl/array/accumulator.v) without its storage, which is an SRAM.
// NRAC FP32 adders: old (read from the bank, or +0) + din, registered.
`default_nettype none
module acc_adders #(
    parameter NRAC = 32
) (
    input  wire                clk,
    input  wire                first,
    input  wire                valid,
    input  wire [32*NRAC-1:0]  old,
    input  wire [32*NRAC-1:0]  din,
    output reg  [32*NRAC-1:0]  sum_q
);
    wire [32*NRAC-1:0] base = first ? {32*NRAC{1'b0}} : old;
    wire [32*NRAC-1:0] sum;
    genvar j;
    generate
        for (j = 0; j < NRAC; j = j + 1) begin : g_add
            fp_add #(.EW(8), .MW(23)) u_add (.a(base[32*j +: 32]), .b(din[32*j +: 32]), .y(sum[32*j +: 32]));
        end
    endgenerate
    always @(posedge clk) if (valid) sum_q <= sum;
endmodule
`default_nettype wire
