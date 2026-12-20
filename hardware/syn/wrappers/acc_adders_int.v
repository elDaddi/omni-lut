// E4 (extension), synthesis-only wrapper: the arithmetic of one accumulator
// bank with INT_LUT = 1 (hardware/rtl/array/accumulator.v g_int) without its
// storage: NRAC AB-bit integer adders, old (or 0) + din, registered.
// The int -> FP32 converters on the read side are synthesized separately
// (fix_to_fp32, one per output lane).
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
