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
//
// Options, all off by default
//   INT_LUT = 1   integer LUT entries (extension E3, software/omnilut/lut/fixed.py).
//                 Stage 2 converts c_j and t_j to EB-bit integers on the grid
//                 2^in_lsb and builds the half-LUT and z with integer adders;
//                 stage 3 uses integer adders too. Entry k is at bits
//                 [EB*k+EB-1:EB*k]. in_lsb is the grid exponent of the activation
//                 row. With INT_LUT = 0, EB must be 16 and in_lsb is ignored.
//   PREINV = 1    the RACs read with an index that is already inverted for s0 = 0
//                 (fixed.preinv_pattern); the plane-0 table is stored in that order.
//   BFP_S > 0     block floating point, needs INT_LUT = 1: one exponent per table
//                 (software/omnilut/lut/lut_formats.py). Stage 2 finds the largest
//                 FP16 exponent field E of the products and uses the grid
//                   lsb_t = clamp(E - 10 - EB + first, in_lsb, in_lsb + BFP_S)
//                 out_shamt = lsb_t - in_lsb tells the RACs how far to shift each
//                 entry left. Studied, not used: it costs more than it saves.
//   ZP_END = 1    the zero point is not put into the table (needs INT_LUT = 0). Every plane
//                 has the half-LUT only, NE = 8 entries, and stage 3 with its 16 adders is
//                 gone, so the table comes out after 2 cycles. On plane 0 out_z holds
//                 z = (t0 + t1) + (t2 + t3); zp_chain.v adds the z of all groups and
//                 the array adds that sum once (lut_array.v).
//   ALPHA_MB < 10 the scales have only ALPHA_MB fraction bits, so the 4 scale
//                 multipliers are smaller (fp_mul BW). Studied, not used.
`default_nettype none
module lgu #(
    parameter ALPHA_MB = 10,
    parameter INT_LUT  = 0,
    parameter EB       = 16,
    parameter PREINV   = 0,
    parameter BFP_S    = 0,
    parameter ZP_END   = 0,
    parameter NE       = (ZP_END != 0) ? 8 : 16,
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
    output reg  [NE*EB-1:0] out_lut,
    output wire [15:0]      out_z,       // ZP_END: z of this group on plane 0, else 0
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
            if (ZP_END == 0)   s1_t <= in_first ? t_w : 64'd0;   // t is used on plane 0 only
            else if (in_first) s1_t <= t_w;                      // held on the other planes
            s1_lsb <= in_lsb;
        end
    end

    generate if (INT_LUT == 0) begin : g_fp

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

    if (ZP_END != 0) begin : g_zp_end
        reg [15:0] z_q;
        always @(posedge clk) begin
            if (rst) begin
                out_valid <= 1'b0;
                out_first <= 1'b0;
            end else begin
                out_valid <= s1_valid;
                out_first <= s1_first;
            end
            if (s1_valid) out_lut <= e_w;
            if (s1_valid & s1_first) z_q <= z_w;
        end
        assign out_z = z_q;
    end else begin : g_zp_fold
    assign out_z = 16'd0;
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
    end
    end else begin : g_int
    assign out_z = 16'd0;
    // ---------------- INT_LUT, stage 2: integers, half-LUT and z ----------------
    wire [EB-1:0] ci [0:3];
    wire [EB-1:0] ti [0:3];
    wire [7:0]    cv_lsb;
    wire [SHW-1:0] shamt_w;
    if (BFP_S > 0) begin : g_bfp
        // largest exponent field of the 4 products (8 on plane 0); 0 counts as 1
        wire [4:0] ex [0:7];
        for (u = 0; u < 4; u = u + 1) begin : g_ex
            wire [4:0] fc = s1_c[16*u+10 +: 5];
            wire [4:0] ft = s1_t[16*u+10 +: 5];       // s1_t = 0 except on plane 0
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

    // ---------------- INT_LUT, stage 3: full table with z ----------------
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
