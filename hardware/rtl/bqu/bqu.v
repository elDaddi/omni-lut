// BCQ Quantization Unit (BQU), paper Sec. IV-B, Fig. 5/6.
// RTL of software/omnilut/lut/golden_model/bqu.py; bit-exact with it.
//
// Quantizes one Key or Value head vector x (D channels, FP16) per cycle into
// BMAX bit-planes: x ~ zp + sum_i s_i alpha_i, s_i = +-1.
//
//   path = 0, Value: TSE (Token-Scale Estimator) per token
//       x_min, x_max   balanced pairwise comparison tree (ties keep the left operand)
//       zp    = (x_max + x_min) * 0.5
//       delta = (x_max - x_min) * fp16(1 / (2^bits - 1))
//       alpha_i = delta * 2^(bits-2-i) for i < bits, 0 otherwise
//   path = 1, Key: zp and alpha per channel from offline calibration, given
//       with the token (key_zp, key_alpha); alpha = 0 on planes a channel
//       does not have (AS-Bit)
//   BEA (BCQ Encoder Array), per channel, greedy residual:
//       r = x - zp;  for i: s_i = sign(r) (sign(+-0) = +1);  r = r - s_i alpha_i
//
// Every arithmetic step is one FP16 operation (fp_add / fp_mul, round to
// nearest even). Fully pipelined, one token per cycle, latency 4 + BMAX:
//   S1 min/max tree | S2 zp, delta | S3 alpha | S4 r = x - zp | S5.. one plane per stage
// Packing: channel c of x / key_zp at [16c+15:16c]; key_alpha of channel c,
// plane i at [16(c*BMAX+i)+15 : ...]; out_signs plane i at [D*i +: D], bit c =
// channel c, 1 = +1; out_alpha plane i at [16i+15:16i]. out_zp / out_alpha
// are the Value path's per-token parameters (0 on the Key path).
`default_nettype none
module bqu #(
    parameter D    = 128,         // head dimension, a power of two
    parameter BMAX = 4
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 in_valid,
    input  wire                 in_path,      // 0 = Value (TSE), 1 = Key (calibrated)
    input  wire [2:0]           in_bits,      // Value path bit width, 1..BMAX
    input  wire [16*D-1:0]      in_x,
    input  wire [16*D-1:0]      key_zp,
    input  wire [16*D*BMAX-1:0] key_alpha,
    output wire                 out_valid,
    output wire [D*BMAX-1:0]    out_signs,
    output wire [15:0]          out_zp,
    output wire [16*BMAX-1:0]   out_alpha
);
    localparam LG = $clog2(D);
    localparam NS = 4 + BMAX;                 // pipeline stages

    // FP16 a < b for non-NaN inputs, -0 == +0
    function lt16(input [15:0] a, input [15:0] b);
        begin
            if (a[14:0] == 0 && b[14:0] == 0) lt16 = 1'b0;
            else if (a[15] != b[15])          lt16 = a[15];
            else if (!a[15])                  lt16 = a[14:0] < b[14:0];
            else                              lt16 = a[14:0] > b[14:0];
        end
    endfunction

    // ---------------- pipeline registers carried along ----------------
    reg                 v    [1:NS];
    reg                 path [1:NS];
    reg [2:0]           bits [1:NS];
    reg [16*D-1:0]      x    [1:4];            // x until r is formed
    reg [16*D-1:0]      kzp  [1:3];
    reg [16*D*BMAX-1:0] kal  [1:NS-1];

    // ---------------- S1: min / max tree ----------------
    // level l holds D >> l values; level 0 is the input
    wire [16*D-1:0] mn [0:LG];
    wire [16*D-1:0] mx [0:LG];
    assign mn[0] = in_x;
    assign mx[0] = in_x;
    genvar l, t, c, i;
    generate
        for (l = 1; l <= LG; l = l + 1) begin : g_lvl
            for (t = 0; t < (D >> l); t = t + 1) begin : g_node
                wire [15:0] a0 = mn[l-1][16*(2*t) +: 16],   b0 = mn[l-1][16*(2*t+1) +: 16];
                wire [15:0] a1 = mx[l-1][16*(2*t) +: 16],   b1 = mx[l-1][16*(2*t+1) +: 16];
                assign mn[l][16*t +: 16] = lt16(b0, a0) ? b0 : a0;   // keep a unless b < a
                assign mx[l][16*t +: 16] = lt16(a1, b1) ? b1 : a1;   // keep a unless b > a
            end
            if ((D >> l) < D) begin : g_pad
                assign mn[l][16*D-1:16*(D >> l)] = 0;
                assign mx[l][16*D-1:16*(D >> l)] = 0;
            end
        end
    endgenerate
    reg [15:0] s1_min, s1_max;

    // ---------------- S2: zp, delta ----------------
    reg  [15:0] recip;
    wire [2:0] b1 = bits[1];
    always @* case (b1)
        3'd1: recip = 16'h3c00;     // 1
        3'd2: recip = 16'h3555;     // 1/3
        3'd3: recip = 16'h3092;     // 1/7
        3'd4: recip = 16'h2c44;     // 1/15
        default: recip = 16'h0000;
    endcase
    wire [15:0] sum_mm, dif_mm, zp_w, delta_w;
    fp_add #(5, 10) u_sum (.a(s1_max), .b(s1_min),                  .y(sum_mm));
    fp_add #(5, 10) u_dif (.a(s1_max), .b({~s1_min[15], s1_min[14:0]}), .y(dif_mm));
    fp_mul #(5, 10) u_zp  (.a(sum_mm), .b(16'h3800),                .y(zp_w));      // * 0.5
    fp_mul #(5, 10) u_dl  (.a(dif_mm), .b(recip),                   .y(delta_w));
    reg [15:0] s2_zp, s2_delta;

    // ---------------- S3: alpha_i = delta * 2^(bits-2-i) ----------------
    wire [16*BMAX-1:0] alpha_w;
    generate
        for (i = 0; i < BMAX; i = i + 1) begin : g_alpha
            // 2^e in FP16: exponent field e + 15, e = bits - 2 - i (>= -1 when used)
            wire [4:0]  ef  = bits[2] + 5'd13 - i;
            wire [15:0] p2  = {1'b0, ef, 10'd0};
            wire [15:0] y;
            fp_mul #(5, 10) u_m (.a(s2_delta), .b(p2), .y(y));
            assign alpha_w[16*i +: 16] = (i < bits[2]) ? y : 16'd0;
        end
    endgenerate
    reg [15:0]          s3_zp;
    reg [16*BMAX-1:0]   s3_alpha;

    // ---------------- S4: r = x - zp ----------------
    wire [16*D-1:0] r0_w;
    generate
        for (c = 0; c < D; c = c + 1) begin : g_r0
            wire [15:0] z = path[3] ? kzp[3][16*c +: 16] : s3_zp;
            fp_add #(5, 10) u_r0 (.a(x[3][16*c +: 16]), .b({~z[15], z[14:0]}), .y(r0_w[16*c +: 16]));
        end
    endgenerate
    reg [16*D-1:0]      r    [4:NS];           // residual entering plane stage
    reg [D*BMAX-1:0]    sg   [5:NS];           // signs decided so far
    reg [15:0]          vzp  [4:NS];           // Value-path parameters, carried to the output
    reg [16*BMAX-1:0]   val  [4:NS];

    // ---------------- S5..S(4+BMAX): one bit-plane per stage ----------------
    wire [16*D-1:0] r_next [0:BMAX-1];
    wire [D-1:0]    s_now  [0:BMAX-1];
    generate
        for (i = 0; i < BMAX; i = i + 1) begin : g_plane
            for (c = 0; c < D; c = c + 1) begin : g_ch
                wire [15:0] rc = r[4+i][16*c +: 16];
                wire        s  = (rc[14:0] == 0) | ~rc[15];          // sign(+-0) = +1
                wire [15:0] a  = path[4+i] ? kal[4+i][16*(c*BMAX + i) +: 16] : val[4+i][16*i +: 16];
                // r - s*alpha  =  r + (s ? -alpha : +alpha)
                fp_add #(5, 10) u_r (.a(rc), .b({a[15] ^ s, a[14:0]}), .y(r_next[i][16*c +: 16]));
                assign s_now[i][c] = s;
            end
        end
    endgenerate

    integer k;
    always @(posedge clk) begin
        // control pipeline
        v[1] <= rst ? 1'b0 : in_valid;
        for (k = 2; k <= NS; k = k + 1) v[k] <= rst ? 1'b0 : v[k-1];
        path[1] <= in_path;  bits[1] <= in_bits;
        for (k = 2; k <= NS; k = k + 1) begin path[k] <= path[k-1]; bits[k] <= bits[k-1]; end
        // data
        x[1] <= in_x;          x[2] <= x[1];      x[3] <= x[2];
        kzp[1] <= key_zp;      kzp[2] <= kzp[1];  kzp[3] <= kzp[2];
        kal[1] <= key_alpha;
        for (k = 2; k <= NS - 1; k = k + 1) kal[k] <= kal[k-1];
        // S1
        s1_min <= mn[LG][15:0];
        s1_max <= mx[LG][15:0];
        // S2
        s2_zp <= zp_w;  s2_delta <= delta_w;
        // S3
        s3_zp <= s2_zp; s3_alpha <= alpha_w;
        // S4
        r[4]   <= r0_w;
        vzp[4] <= path[3] ? 16'd0 : s3_zp;
        val[4] <= path[3] ? {16*BMAX{1'b0}} : s3_alpha;
        // plane stages
        for (k = 0; k < BMAX; k = k + 1) begin
            r[5+k]   <= r_next[k];
            vzp[5+k] <= vzp[4+k];
            val[5+k] <= val[4+k];
        end
        sg[5] <= {{D*(BMAX-1){1'b0}}, s_now[0]};
        for (k = 1; k < BMAX; k = k + 1)
            sg[5+k] <= sg[4+k] | ({{D*(BMAX-1){1'b0}}, s_now[k]} << (D*k));
    end

    assign out_valid = v[NS];
    assign out_signs = sg[NS];
    assign out_zp    = vzp[NS];
    assign out_alpha = val[NS];
endmodule
`default_nettype wire
