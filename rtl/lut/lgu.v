// Scale-aware LUT Generation Unit (LGU), paper Sec. IV-C, Fig. 8.
// RTL of omnilut/lut/lgu/lgu.py; bit-exact with it (FP16 LUT format).
//
// One input = one (4-element group, bit-plane) step for one activation row:
//   a[0..3]      FP16 activations of the group
//   alpha[0..3]  FP16 scaling factors of the 4 rows for this bit-plane
//   zp[0..3]     FP16 zero points of the 4 rows (used when first = 1)
//   first        1 on the group's first bit-plane (plane 0): also make z
// Packing: element j of a 4-vector is bits [16j+15:16j]; LUT entry k of the
// 8-entry half-LUT is bits [16k+15:16k].
//
// Two-stage pipeline, one step per cycle, latency 2:
//   stage 1, scaling:  c_j = a_j * alpha_j              4 FP16 multipliers
//                      t_j = a_j * zp_j                 4 FP16 multipliers (*)
//   stage 2, table:    p = c0 + c1, m = c0 - c1, P = c2 + c3, Q = c2 - c3
//                      e = [m-P, m-Q, m+Q, m+P, p-P, p-Q, p+Q, p+P]
//                      -> 6 adders + 6 subtractors, as in the paper
//                      z = (t0 + t1) + (t2 + t3)        3 FP16 adders (*)
// Half-LUT index k = (s1<<2)|(s2<<1)|s3 (1 = +): e[k] = c0 ±c1 ±c2 ±c3.
//
// (*) The paper says the LGU computes the zero-point dot product on the first
// bit-plane but not with which hardware. Here it has its own 4 multipliers
// and 3 adders, the same operation order as the golden model.
`default_nettype none
module lgu (
    input  wire         clk,
    input  wire         rst,
    input  wire         in_valid,
    input  wire         in_first,
    input  wire [63:0]  in_a,
    input  wire [63:0]  in_alpha,
    input  wire [63:0]  in_zp,
    output reg          out_valid,
    output reg          out_first,
    output reg  [127:0] out_lut,
    output reg  [15:0]  out_z
);
    // ---------------- stage 1: scaling ----------------
    wire [63:0] c_w, t_w;
    genvar j;
    generate
        for (j = 0; j < 4; j = j + 1) begin : g_scale
            fp_mul #(.EW(5), .MW(10)) u_c (.a(in_a[16*j +: 16]), .b(in_alpha[16*j +: 16]), .y(c_w[16*j +: 16]));
            fp_mul #(.EW(5), .MW(10)) u_t (.a(in_a[16*j +: 16]), .b(in_zp[16*j +: 16]),    .y(t_w[16*j +: 16]));
        end
    endgenerate

    reg        s1_valid, s1_first;
    reg [63:0] s1_c, s1_t;
    always @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0;
            s1_first <= 1'b0;
        end else begin
            s1_valid <= in_valid;
            s1_first <= in_first;
        end
        if (in_valid) begin
            s1_c <= c_w;
            s1_t <= in_first ? t_w : 64'd0;   // t only matters on plane 0
        end
    end

    // ---------------- stage 2: table generation ----------------
    wire [15:0] c0 = s1_c[15:0],  c1 = s1_c[31:16], c2 = s1_c[47:32], c3 = s1_c[63:48];
    wire [15:0] neg_c1 = {~c1[15], c1[14:0]};
    wire [15:0] neg_c3 = {~c3[15], c3[14:0]};
    wire [15:0] p, m, P, Q;
    fp_add #(.EW(5), .MW(10)) u_p (.a(c0), .b(c1),     .y(p));   // c0 + c1
    fp_add #(.EW(5), .MW(10)) u_m (.a(c0), .b(neg_c1), .y(m));   // c0 - c1
    fp_add #(.EW(5), .MW(10)) u_P (.a(c2), .b(c3),     .y(P));   // c2 + c3
    fp_add #(.EW(5), .MW(10)) u_Q (.a(c2), .b(neg_c3), .y(Q));   // c2 - c3
    wire [15:0] neg_P = {~P[15], P[14:0]};
    wire [15:0] neg_Q = {~Q[15], Q[14:0]};
    wire [127:0] e_w;
    fp_add #(.EW(5), .MW(10)) u_e0 (.a(m), .b(neg_P), .y(e_w[ 15:  0]));  // 000: m - P
    fp_add #(.EW(5), .MW(10)) u_e1 (.a(m), .b(neg_Q), .y(e_w[ 31: 16]));  // 001: m - Q
    fp_add #(.EW(5), .MW(10)) u_e2 (.a(m), .b(Q),     .y(e_w[ 47: 32]));  // 010: m + Q
    fp_add #(.EW(5), .MW(10)) u_e3 (.a(m), .b(P),     .y(e_w[ 63: 48]));  // 011: m + P
    fp_add #(.EW(5), .MW(10)) u_e4 (.a(p), .b(neg_P), .y(e_w[ 79: 64]));  // 100: p - P
    fp_add #(.EW(5), .MW(10)) u_e5 (.a(p), .b(neg_Q), .y(e_w[ 95: 80]));  // 101: p - Q
    fp_add #(.EW(5), .MW(10)) u_e6 (.a(p), .b(Q),     .y(e_w[111: 96]));  // 110: p + Q
    fp_add #(.EW(5), .MW(10)) u_e7 (.a(p), .b(P),     .y(e_w[127:112]));  // 111: p + P

    wire [15:0] z01, z23, z_w;
    fp_add #(.EW(5), .MW(10)) u_z01 (.a(s1_t[15:0]),  .b(s1_t[31:16]), .y(z01));
    fp_add #(.EW(5), .MW(10)) u_z23 (.a(s1_t[47:32]), .b(s1_t[63:48]), .y(z23));
    fp_add #(.EW(5), .MW(10)) u_z   (.a(z01),         .b(z23),         .y(z_w));

    always @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_first <= 1'b0;
        end else begin
            out_valid <= s1_valid;
            out_first <= s1_first;
        end
        if (s1_valid) begin
            out_lut <= e_w;
            out_z   <= s1_first ? z_w : 16'd0;
        end
    end
endmodule
`default_nettype wire
