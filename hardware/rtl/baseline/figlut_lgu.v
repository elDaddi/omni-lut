// Baseline for synthesis only: FIGLUT's LUT generator (arXiv 2503.06862).
//
// Builds the 8-entry half-LUT of 4 raw FP16 activations with 14 adders and no
// multipliers (FIGLUT applies alpha after the lookup):
//   e[k] = s0*x0 + s1*x1 + s2*x2 + x3,   k = {s0,s1,s2}, 1 = +1
// Entry k is at bits [16k+15:16k]; the other 8 entries are the negations.
// Three registered adder levels, like the 3-stage Omni-LUT LGU (rtl/lut/lgu.v).
`default_nettype none
module figlut_lgu (
    input  wire         clk,
    input  wire         en,
    input  wire [63:0]  x,          // x0 at [15:0] ... x3 at [63:48]
    output reg  [127:0] e
);
    function [15:0] neg(input [15:0] v); neg = {~v[15], v[14:0]}; endfunction
    wire [15:0] x0 = x[15:0], x1 = x[31:16], x2 = x[47:32], x3 = x[63:48];

    // level 1: x3 +- x2, 2 adders
    wire [15:0] l1p, l1m;
    fp_add #(.EW(5), .MW(10)) a1p (.a(x3), .b(x2),      .y(l1p));
    fp_add #(.EW(5), .MW(10)) a1m (.a(x3), .b(neg(x2)), .y(l1m));
    reg  [15:0] r1 [0:1];
    reg  [15:0] x0_1, x1_1, x0_2;
    always @(posedge clk) if (en) begin
        r1[1] <= l1p; r1[0] <= l1m; x0_1 <= x0; x1_1 <= x1;
    end

    // level 2: ... +- x1, 4 adders, index {s1,s2}
    wire [15:0] l2 [0:3];
    reg  [15:0] r2 [0:3];
    genvar i;
    generate for (i = 0; i < 4; i = i + 1) begin : g2
        fp_add #(.EW(5), .MW(10)) a2 (.a(r1[i & 1]), .b((i >> 1) ? x1_1 : neg(x1_1)), .y(l2[i]));
    end endgenerate
    integer j;
    always @(posedge clk) if (en) begin
        for (j = 0; j < 4; j = j + 1) r2[j] <= l2[j];
        x0_2 <= x0_1;
    end

    // level 3: ... +- x0, 8 adders, index {s0,s1,s2}
    wire [15:0] l3 [0:7];
    generate for (i = 0; i < 8; i = i + 1) begin : g3
        fp_add #(.EW(5), .MW(10)) a3 (.a(r2[i & 3]), .b((i >> 2) ? x0_2 : neg(x0_2)), .y(l3[i]));
    end endgenerate
    always @(posedge clk) if (en)
        for (j = 0; j < 8; j = j + 1) e[16*j +: 16] <= l3[j];
endmodule
`default_nettype wire
