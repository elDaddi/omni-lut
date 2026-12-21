// Scale-aware LUT Generation Unit (LGU), paper Sec. IV-C, Fig. 8.
// RTL of software/omnilut/lut/lgu/lgu.py; bit-exact with it (FP16 LUT format).
//
// One input = one (4-element group, bit-plane) step for one activation row:
//   a[0..3]      FP16 activations of the group
//   alpha[0..3]  FP16 scaling factors of the 4 rows for this bit-plane
//   zp[0..3]     FP16 zero points of the 4 rows (used when first = 1)
//   first        1 on the group's first bit-plane (plane 0): also make z
// Packing: element j of a 4-vector is bits [16j+15:16j]; LUT entry k is
// bits [16k+15:16k] of out_lut (16 entries):
//   out_first = 1 (plane 0): full LUT with the zero point folded in,
//                            entry p (pattern s0s1s2s3) = t[p] + z
//   out_first = 0:           half-LUT e in entries 0..7, entries 8..15 = 0
// t[p] = e[p & 7] if s0 else -e[~p & 7]: the value a half-LUT read gives,
// so the RACs only read, as in the paper (bit-identical to adding z after
// the read; see software/omnilut/lut/lgu/lgu.py hw_table).
//
// Three-stage pipeline, one step per cycle, latency 3:
//   stage 1, scaling:  c_j = a_j * alpha_j              4 FP16 multipliers
//                      t_j = a_j * zp_j                 4 FP16 multipliers (*)
//   stage 2, table:    p = c0 + c1, m = c0 - c1, P = c2 + c3, Q = c2 - c3
//                      e = [m-P, m-Q, m+Q, m+P, p-P, p-Q, p+Q, p+P]
//                      -> 6 adders + 6 subtractors, as in the paper
//                      z = (t0 + t1) + (t2 + t3)        3 FP16 adders (*)
//   stage 3, z fold:   f[p] = t[p] + z                  16 FP16 adders (*)
// Half-LUT index k = (s1<<2)|(s2<<1)|s3 (1 = +): e[k] = c0 ±c1 ±c2 ±c3.
//
// (*) The paper says the LGU computes the zero-point dot product on the first
// bit-plane but not with which hardware. Here it has its own 4 multipliers,
// 3 adders and 16 fold adders, the same operation order as the golden model.
//
// ALPHA_MB (extension E10, off by default = 10 = full FP16 multipliers): the
// scales alpha are on an ALPHA_MB-bit mantissa grid (key alphas and value
// steps rounded by omnilut/quant/outliers.py round_mantissa), so the 4 scale
// multipliers c_j = a_j * alpha_j only use the top ALPHA_MB fraction bits of
// alpha: an 11 x (ALPHA_MB+1) shift-add instead of an 11 x 11 multiply
// (fp_mul BW). Bit-identical to the full LGU for on-grid alphas. The zero
// point multipliers stay full FP16 (E10 does not constrain zp).
//
// INT_LUT (extension E4, off by default = 0): fixed-point LUT entries for
// integer RACs (software/omnilut/lut/fixed.py, convert="products"). Stage 1 is
// unchanged; stage 2 converts the 4 scaled activations c_j and the 4 zero
// point products t_j to EB-bit integers on the grid 2^in_lsb (fp16_to_fix,
// round half even) and builds the half-LUT and z with integer adders (exact,
// EB-bit wrap); stage 3 folds z into the full table with 16 integer adders.
// out_lut entry k is then bits [EB*k+EB-1:EB*k]. in_lsb is the signed grid
// exponent of the activation row (fixed.choose_lsb); ignored when INT_LUT = 0.
// EB must be 16 when INT_LUT = 0 (FP16 entries).
//
// BFP_S (E3 follow-up option, off by default = 0; needs INT_LUT = 1): block
// floating point entries, one exponent per table (software/omnilut/lut/
// lut_formats.py, LutFormat("bfp", share="table")). in_lsb is then the row's
// floor grid (row rule for EB + BFP_S bits). Stage 2 finds the largest FP16
// exponent field E of the table's products (c_j, and t_j on plane 0; E = 0
// counts as 1), sets
//     lsb_t = clamp(E - 10 - EB + first, in_lsb, in_lsb + BFP_S)
// converts on 2^lsb_t, and out_shamt = lsb_t - in_lsb (0..BFP_S) goes with the
// table: the RACs shift each read entry left by it before the integer add.
//
// PREINV (extension E4 option, off by default = 0): the RACs read with the
// half-LUT index pre-inverted (fixed.preinv_pattern), so the plane-0 full
// table is stored in that order: f'[q] = (q >= 8 ? e[q & 7] : -e[q & 7]) + z.
`default_nettype none
module lgu #(
    parameter ALPHA_MB = 10,
    parameter INT_LUT  = 0,
    parameter EB       = 16,
    parameter PREINV   = 0,
    parameter BFP_S    = 0,
    parameter SHW      = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         in_valid,
    input  wire         in_first,
    input  wire [63:0]  in_a,
    input  wire [63:0]  in_alpha,
    input  wire [63:0]  in_zp,
    input  wire [7:0]   in_lsb,
    output reg          out_valid,
    output reg          out_first,
    output reg  [16*EB-1:0] out_lut,
    output wire [SHW-1:0]   out_shamt
);
    // ---------------- stage 1: scaling ----------------
    wire [63:0] c_w, t_w;
    genvar j, q, u;
    generate
        for (j = 0; j < 4; j = j + 1) begin : g_scale
            fp_mul #(.EW(5), .MW(10), .BW(ALPHA_MB)) u_c (.a(in_a[16*j +: 16]), .b(in_alpha[16*j +: 16]), .y(c_w[16*j +: 16]));
            fp_mul #(.EW(5), .MW(10)) u_t (.a(in_a[16*j +: 16]), .b(in_zp[16*j +: 16]),    .y(t_w[16*j +: 16]));
        end
    endgenerate

    reg        s1_valid, s1_first;
    reg [63:0] s1_c, s1_t;
    reg [7:0]  s1_lsb;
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
            s1_lsb <= in_lsb;
        end
    end

    generate if (INT_LUT == 0) begin : g_fp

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

    // ---------------- stage 3: fold z into the full table (plane 0) ----------------
    wire [255:0] f_w;
        for (q = 0; q < 16; q = q + 1) begin : g_fold
            localparam [2:0] IDX = (q >= 8 || PREINV != 0) ? (q & 7) : (~q & 7);
            wire [15:0] ev = s2_e[16*IDX +: 16];
            wire [15:0] tv = (q >= 8) ? ev : {~ev[15], ev[14:0]};
            fp_add #(.EW(5), .MW(10)) u_f (.a(tv), .b(s2_z), .y(f_w[16*q +: 16]));
        end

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
    end else begin : g_int
    // ---------------- E4 stage 2: convert, integer table ----------------
    wire [EB-1:0] ci [0:3];
    wire [EB-1:0] ti [0:3];
    wire [7:0]    cv_lsb;
    wire [SHW-1:0] shamt_w;
    if (BFP_S > 0) begin : g_bfp
        // largest exponent field of the 4 (8 on plane 0) products, 0 counted as 1
        wire [4:0] ex [0:7];
        for (u = 0; u < 4; u = u + 1) begin : g_ex
            wire [4:0] fc = s1_c[16*u+10 +: 5];
            wire [4:0] ft = s1_t[16*u+10 +: 5];       // s1_t = 0 off plane 0
            assign ex[u]     = (fc == 5'd0) ? 5'd1 : fc;
            assign ex[u + 4] = (ft == 5'd0) ? 5'd1 : ft;
        end
        wire [4:0] m01 = (ex[0] > ex[1]) ? ex[0] : ex[1];
        wire [4:0] m23 = (ex[2] > ex[3]) ? ex[2] : ex[3];
        wire [4:0] m45 = (ex[4] > ex[5]) ? ex[4] : ex[5];
        wire [4:0] m67 = (ex[6] > ex[7]) ? ex[6] : ex[7];
        wire [4:0] mc  = (m01 > m23) ? m01 : m23;
        wire [4:0] mt  = (m45 > m67) ? m45 : m67;
        wire [4:0] emax = (s1_first && mt > mc) ? mt : mc;
        wire signed [9:0] raw = $signed({5'd0, emax}) - 10'sd10 - EB + (s1_first ? 10'sd1 : 10'sd0);
        wire signed [9:0] d   = raw - $signed({{2{s1_lsb[7]}}, s1_lsb});
        localparam [SHW-1:0] SMAX = BFP_S;
        wire [SHW-1:0] dc = d[9] ? {SHW{1'b0}} : (d > BFP_S) ? SMAX : d[SHW-1:0];
        assign shamt_w = dc;
        assign cv_lsb  = s1_lsb + {{(8-SHW){1'b0}}, dc};
    end else begin : g_nobfp
        assign shamt_w = {SHW{1'b0}};
        assign cv_lsb  = s1_lsb;
    end
    for (u = 0; u < 4; u = u + 1) begin : g_cvt
        fp16_to_fix #(.EB(EB)) u_c (.a(s1_c[16*u +: 16]), .lsb(cv_lsb), .y(ci[u]));
        fp16_to_fix #(.EB(EB)) u_t (.a(s1_t[16*u +: 16]), .lsb(cv_lsb), .y(ti[u]));
    end
    wire [EB-1:0] p = ci[0] + ci[1], m = ci[0] - ci[1], P = ci[2] + ci[3], Q = ci[2] - ci[3];
    wire [8*EB-1:0] e_w = {p + P, p + Q, p - Q, p - P, m + P, m + Q, m - Q, m - P};  // entries 7..0
    wire [EB-1:0] z_w = (ti[0] + ti[1]) + (ti[2] + ti[3]);

    reg            s2_valid, s2_first;
    reg [8*EB-1:0] s2_e;
    reg [EB-1:0]   s2_z;
    reg [SHW-1:0]  s2_sh;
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
            s2_z <= s1_first ? z_w : {EB{1'b0}};
            s2_sh <= shamt_w;
        end
    end

    // ---------------- E4 stage 3: integer z fold ----------------
    wire [16*EB-1:0] f_w;
    for (q = 0; q < 16; q = q + 1) begin : g_fold
        localparam [2:0] IDX = (q >= 8 || PREINV != 0) ? (q & 7) : (~q & 7);
        wire [EB-1:0] ev = s2_e[EB*IDX +: EB];
        wire [EB-1:0] tv = (q >= 8) ? ev : (~ev + 1'b1);
        assign f_w[EB*q +: EB] = tv + s2_z;
    end

    always @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            out_first <= 1'b0;
        end else begin
            out_valid <= s2_valid;
            out_first <= s2_first;
        end
        if (s2_valid)
            out_lut <= s2_first ? f_w : {{8*EB{1'b0}}, s2_e};
    end
    if (BFP_S > 0) begin : g_shq
        reg [SHW-1:0] sh_q;
        always @(posedge clk) if (s2_valid) sh_q <= s2_sh;
        assign out_shamt = sh_q;
    end else begin : g_nosh_int
        assign out_shamt = {SHW{1'b0}};
    end
    end endgenerate
    generate if (INT_LUT == 0) begin : g_nosh
        assign out_shamt = {SHW{1'b0}};
    end endgenerate
endmodule
`default_nettype wire
