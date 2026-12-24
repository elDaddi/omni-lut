// Wrapper for synthesis only: the NRAC integer adders of one accumulator bank with
// INT_LUT = 1 (hardware/rtl/array/accumulator.v), without the storage.
//   sum_q <= (first ? 0 : old) + din
// The converters to FP32 are synthesized separately (fix_to_fp32).
`default_nettype none
module acc_adders_int #(
    parameter NRAC = 32,
    parameter AB   = 32
) (
    input  wire                clk,
    input  wire                first,
    input  wire                valid,
    input  wire [AB*NRAC-1:0]  old,
    input  wire [AB*NRAC-1:0]  din,
    output reg  [AB*NRAC-1:0]  sum_q
);
    wire [AB*NRAC-1:0] base = first ? {AB*NRAC{1'b0}} : old;
    wire [AB*NRAC-1:0] sum;
    genvar j;
    generate
        for (j = 0; j < NRAC; j = j + 1) begin : g_add
            assign sum[AB*j +: AB] = base[AB*j +: AB] + din[AB*j +: AB];
        end
    endgenerate
    always @(posedge clk) if (valid) sum_q <= sum;
endmodule
`default_nettype wire
