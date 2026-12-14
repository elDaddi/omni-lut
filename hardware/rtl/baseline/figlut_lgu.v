// FIGLUT baseline LUT generator (synthesis only), after FIGLUT (arXiv
// 2503.06862): builds the 8-entry half-LUT of 4 raw FP16 activations with
// adders only (14 FP16 adds, no multipliers; alpha is applied after the
// lookup). Entry {s0,s1,s2} = s0*x0 + s1*x1 + s2*x2 + x3 (s = +1/-1, bit 1 = +1),
// at e[16k+15:16k] with k = {s0,s1,s2}. The other 8 entries are the negations.
//
// Three adder levels (2, 4, 8 adds), each registered, like the 3-stage
// Omni-LUT LGU (hardware/rtl/lut/lgu.v), so both run at the same clock.
`default_nettype none
module figlut_lgu (
    input  wire         clk,
    input  wire         en,
    input  wire [63:0]  x,          // x0 at [15:0] ... x3 at [63:48]
    output reg  [127:0] e
);
    function [15:0] neg(input [15:0] v); neg = {~v[15], v[14:0]}; endfunction
    wire [15:0] x0 = x[15:0], x1 = x[31:16], x2 = x[47:32], x3 = x[63:48];

    // level 1: x3 +- x2                         (2 adds)
    wire [15:0] l1p, l1m;
    fp_add #(.EW(5), .MW(10)) a1p (.a(x3), .b(x2),      .y(l1p));
    fp_add #(.EW(5), .MW(10)) a1m (.a(x3), .b(neg(x2)), .y(l1m));
    reg  [15:0] r1 [0:1];
    reg  [15:0] x0_1, x1_1, x0_2;
    always @(posedge clk) if (en) begin
        r1[1] <= l1p; r1[0] <= l1m; x0_1 <= x0; x1_1 <= x1;
    end

    // level 2: (x3 +- x2) +- x1                 (4 adds), index {s1,s2}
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

    // level 3: ... +- x0                        (8 adds), index {s0,s1,s2}
    wire [15:0] l3 [0:7];
    generate for (i = 0; i < 8; i = i + 1) begin : g3
        fp_add #(.EW(5), .MW(10)) a3 (.a(r2[i & 3]), .b((i >> 2) ? x0_2 : neg(x0_2)), .y(l3[i]));
    end endgenerate
    always @(posedge clk) if (en)
        for (j = 0; j < 8; j = j + 1) e[16*j +: 16] <= l3[j];
endmodule
`default_nettype wire
