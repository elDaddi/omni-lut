// Zero point sum for ZP_END = 1 (option, off by default; see lgu.v and lut_array.v).
//
//   Z = sum over all groups g of z_g,  z_g = sum of a_k * zp_k of group g (from the LGU)
//
// Z is one number per activation row (token) and the same for all outputs that share
// a scale set, so it is added up here once instead of inside every table.
//
// One stage per array row: an FP32 adder and a register.
//   WS     like the partial sums of a PE column: stage r adds the z of row r's LGU to
//          the sum of stage r-1 and passes it down; rows on other planes pass the sum on
//   OS-V   each stage accumulates in place, like a RAC; clr sets it to +0
//
// Inputs: valid, first, z of the row's LGU output; sum_in from the row above (WS).
// Output: sum, one cycle after valid.
`default_nettype none
module zp_chain (
    input  wire        clk,
    input  wire        mode_ws,
    input  wire        clr,
    input  wire        valid,
    input  wire        first,       // the LGU output is on plane 0, z is valid
    input  wire [15:0] z,
    input  wire [31:0] sum_in,
    output reg  [31:0] sum
);
    wire [31:0] base = mode_ws ? sum_in : sum;
    wire [31:0] z32, s;
    fp16_to_fp32 u_cvt (.a(z), .y(z32));
    fp_add #(.EW(8), .MW(23)) u_add (.a(base), .b(z32), .y(s));
    always @(posedge clk)
        if (clr)                sum <= 32'd0;
        else if (valid & first) sum <= s;
        else if (valid)         sum <= base;
endmodule
`default_nettype wire
