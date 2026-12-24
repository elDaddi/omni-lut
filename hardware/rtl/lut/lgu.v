// LUT Generation Unit (LGU), paper Sec. IV-C, Fig. 8.
// Bit-exact with software/omnilut/lut/lgu/lgu.py.
//
// Builds the lookup table of one step (4 activations, one bit-plane). A new
// step can enter every cycle; its table comes out 3 cycles later.
//
// Inputs (FP16, element j at bits [16j+15:16j]):
//   in_a       4 activations a_j
//   in_alpha   4 scales alpha_j of this bit-plane
//   in_zp      4 zero points zp_j, used only when in_first = 1
//   in_first   1 on the group's first bit-plane (plane 0)
//
// Pipeline:
//   stage 1   c_j = a_j * alpha_j,  t_j = a_j * zp_j            8 multipliers
//   stage 2   half-LUT e[k] = c0 +- c1 +- c2 +- c3              6 adders, 6 subtractors
//             z = (t0 + t1) + (t2 + t3)                         3 adders
//   stage 3   plane 0 only: full table f[p] = (+-e) + z         16 adders
//
// Output (entry k at bits [16k+15:16k]):
//   out_first = 1   all 16 entries, z included; index = sign pattern {s0,s1,s2,s3}
//   out_first = 0   half-LUT in entries 0..7, index = {s1,s2,s3}; entries 8..15 = 0
// A sign bit of 1 means +1. The half-LUT holds the patterns with s0 = +1; the
// others are their negations, which the RAC forms by flipping the sign.
//
// The paper does not say which hardware computes z. Here it has its own
// 4 multipliers and 3 adders, plus the 16 adders of stage 3.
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
    output reg  [255:0] out_lut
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
            s1_t <= in_first ? t_w : 64'd0;   // t is used on plane 0 only
        end
    end

    // ---------------- stage 2: half-LUT and z ----------------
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

    reg         s2_valid, s2_first;
    reg [127:0] s2_e;
    reg [15:0]  s2_z;
    always @(posedge clk) begin
        if (rst) begin
            s2_valid <= 1'b0;
            s2_first <= 1'b0;
        end else begin
            s2_valid <= s1_valid;
            s2_first <= s1_first;
        end
        if (s1_valid) begin
            s2_e <= e_w;
            s2_z <= s1_first ? z_w : 16'd0;
        end
    end

    // ---------------- stage 3: full table with z (plane 0) ----------------
    wire [255:0] f_w;
    genvar q;
    generate
        for (q = 0; q < 16; q = q + 1) begin : g_fold
            localparam [2:0] IDX = (q >= 8) ? (q & 7) : (~q & 7);
            wire [15:0] ev = s2_e[16*IDX +: 16];
            wire [15:0] tv = (q >= 8) ? ev : {~ev[15], ev[14:0]};
            fp_add #(.EW(5), .MW(10)) u_f (.a(tv), .b(s2_z), .y(f_w[16*q +: 16]));
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_first <= 1'b0;
        end else begin
            out_valid <= s2_valid;
            out_first <= s2_first;
        end
        if (s2_valid)
            out_lut <= s2_first ? f_w : {128'd0, s2_e};
    end
endmodule
`default_nettype wire
