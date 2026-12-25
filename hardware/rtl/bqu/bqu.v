// Binary-coding Quantization Unit (BQU), paper Sec. IV-B, Fig. 6.
// Bit-exact with software/omnilut/lut/golden_model/bqu.py.
//
// Turns one Key or Value head vector x (D channels, FP16) into bit-planes:
//   x ~ zp + sum_i s_i * alpha_i,   s_i = +1 or -1
// One token enters per cycle. Every operation is one FP16 add or multiply.
//
// Value (in_path = 0): the Token-Scale Estimator (TSE) finds the parameters.
//   zp      = (x_max + x_min) * 0.5
//   delta   = (x_max - x_min) * fp16(1 / (2^bits - 1))
//   alpha_i = delta * 2^(bits-2-i) for i < bits, else 0
// Key (in_path = 1): zp and alpha per channel come from offline calibration
//   (alpha = 0 on planes a channel does not have, AS-Bit).
// Both: the BCQ Encoder Array (BEA) encodes every channel greedily.
//   r = x - zp;  for each plane i:  s_i = sign(r), sign(0) = +1;  r = r - s_i*alpha_i
//
// Pipeline, T = log2(D); latency T + 3 + BMAX cycles (15 for D = 128, BMAX = 5):
//   1 .. T            min / max tree, one level per stage
//   T+1               zp, delta
//   T+2               alpha
//   T+3               r = x - zp
//   T+4 .. T+3+BMAX   one bit-plane per stage
// Keys pass through the tree stages unchanged, so tokens stay in order.
//
// Key constants stay outside, in a buffer with one bank for zp and one per plane.
// Each stage asks for what it needs in the cycle it uses it:
//   key_req[0],   key_set[0 +: SW]          key_zp of set key_set
//   key_req[1+i], key_set[SW*(1+i) +: SW]   key_alpha, plane i, of set key_set
// in_set (for example the head) travels with the token, so tokens of different
// sets can follow each other directly.
//
// VEXT = 1 (extension E1, off by default): a Value token is written with
// in_planes planes (bits..BMAX), the most it will ever be read with (the sink's
// planes for a sink token, else those of the newest recent tier):
//   alpha_i = delta * 2^(bits-2-i) for i < in_planes
// so the extension planes continue the halving. Keys need no change: their
// extension planes are more calibrated alphas per channel. VEXT = 0: in_planes
// is not used.
//
// Bit order: channel c of in_x and key_zp at [16c +: 16]; key_alpha of channel c,
// plane i at [16(c*BMAX+i) +: 16]; out_signs of plane i at [D*i +: D], 1 = +1;
// out_alpha of plane i at [16i +: 16]. out_zp and out_alpha are 0 for Keys.
`default_nettype none
module bqu #(
    parameter D    = 128,         // head dimension, a power of two, at least 4
    parameter BMAX = 5,           // bit-planes: 4-bit Keys need 5 with AS-Bit
    parameter SW   = 5,           // width of the calibration set number
    parameter VEXT = 0            // 1 = Value extension planes (E1), see above
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 in_valid,
    input  wire                 in_path,      // 0 = Value, 1 = Key
    input  wire [2:0]           in_bits,      // Value bit width, 1..BMAX
    input  wire [3:0]           in_planes,    // VEXT: Value planes written, bits..BMAX
    input  wire [SW-1:0]        in_set,       // Key calibration set of this token
    input  wire [16*D-1:0]      in_x,
    output wire [BMAX:0]        key_req,      // stages that read Key constants in this cycle
    output wire [SW*(BMAX+1)-1:0] key_set,    // and the calibration set they read
    input  wire [16*D-1:0]      key_zp,
    input  wire [16*D*BMAX-1:0] key_alpha,
    output wire                 out_valid,
    output wire [D*BMAX-1:0]    out_signs,
    output wire [15:0]          out_zp,
    output wire [16*BMAX-1:0]   out_alpha
);
    localparam T  = $clog2(D);                // tree levels
    localparam NS = T + 3 + BMAX;             // pipeline stages

    // FP16 a < b (no NaN inputs; -0 equals +0)
    function lt16(input [15:0] a, input [15:0] b);
        begin
            if (a[14:0] == 0 && b[14:0] == 0) lt16 = 1'b0;
            else if (a[15] != b[15])          lt16 = a[15];
            else if (!a[15])                  lt16 = a[14:0] < b[14:0];
            else                              lt16 = a[14:0] > b[14:0];
        end
    endfunction

    // ---------------- registers that travel with the token ----------------
    reg                 v    [1:NS];
    reg                 path [1:NS];
    reg [2:0]           bits [1:NS];
    reg [16*D-1:0]      x    [1:T+2];          // needed until r = x - zp
    reg [SW-1:0]        set  [1:NS-1];
    reg [3:0]           pln  [1:T+1];          // VEXT: planes written

    // ---------------- stages 1..T: min / max tree ----------------
    // level l holds D >> l values; level 0 is the input
    wire [16*D-1:0] mn [0:T];
    wire [16*D-1:0] mx [0:T];
    assign mn[0] = in_x;
    assign mx[0] = in_x;
    genvar l, n, c, i;
    generate
        for (l = 1; l <= T; l = l + 1) begin : g_lvl
            reg [16*(D >> l)-1:0] mn_q, mx_q;
            for (n = 0; n < (D >> l); n = n + 1) begin : g_node
                wire [15:0] a0 = mn[l-1][16*(2*n) +: 16],   b0 = mn[l-1][16*(2*n+1) +: 16];
                wire [15:0] a1 = mx[l-1][16*(2*n) +: 16],   b1 = mx[l-1][16*(2*n+1) +: 16];
                always @(posedge clk) begin
                    mn_q[16*n +: 16] <= lt16(b0, a0) ? b0 : a0;      // on a tie keep a
                    mx_q[16*n +: 16] <= lt16(a1, b1) ? b1 : a1;      // on a tie keep a
                end
            end
            assign mn[l][16*(D >> l)-1:0] = mn_q;
            assign mx[l][16*(D >> l)-1:0] = mx_q;
            if ((D >> l) < D) begin : g_pad
                assign mn[l][16*D-1:16*(D >> l)] = 0;
                assign mx[l][16*D-1:16*(D >> l)] = 0;
            end
        end
    endgenerate
    wire [15:0] x_min = mn[T][15:0], x_max = mx[T][15:0];

    // ---------------- stage T+1: zp, delta ----------------
    reg  [15:0] recip;          // 1 / (2^bits - 1)
    wire [2:0] bt = bits[T];
    always @* case (bt)
        3'd1: recip = 16'h3c00;     // 1
        3'd2: recip = 16'h3555;     // 1/3
        3'd3: recip = 16'h3092;     // 1/7
        3'd5: recip = 16'h2821;     // 1/31
        3'd4: recip = 16'h2c44;     // 1/15
        default: recip = 16'h0000;
    endcase
    wire [15:0] sum_mm, dif_mm, zp_w, delta_w;
    fp_add #(5, 10) u_sum (.a(x_max), .b(x_min),                            .y(sum_mm));
    fp_add #(5, 10) u_dif (.a(x_max), .b({~x_min[15], x_min[14:0]}),        .y(dif_mm));
    fp_mul #(5, 10) u_zp  (.a(sum_mm), .b(16'h3800),                        .y(zp_w));      // * 0.5
    fp_mul #(5, 10) u_dl  (.a(dif_mm), .b(recip),                           .y(delta_w));
    reg [15:0] zd_zp, zd_delta;

    // ---------------- stage T+2: alpha_i = delta * 2^(bits-2-i) ----------------
    wire [16*BMAX-1:0] alpha_w;
    generate
        for (i = 0; i < BMAX; i = i + 1) begin : g_alpha
            // p2 = 2^(bits-2-i) as FP16 (exponent field = power + 15)
            wire [4:0]  ef  = bits[T+1] + 5'd13 - i;
            wire [15:0] p2  = {1'b0, ef, 10'd0};
            wire [15:0] y;
            fp_mul #(5, 10) u_m (.a(zd_delta), .b(p2), .y(y));
            assign alpha_w[16*i +: 16] = (i < ((VEXT != 0) ? pln[T+1] : {1'b0, bits[T+1]})) ? y : 16'd0;
        end
    endgenerate
    reg [15:0]          al_zp;
    reg [16*BMAX-1:0]   al_alpha;

    // ---------------- stage T+3: r = x - zp ----------------
    wire [16*D-1:0] r0_w;
    generate
        for (c = 0; c < D; c = c + 1) begin : g_r0
            wire [15:0] z = path[T+2] ? key_zp[16*c +: 16] : al_zp;
            fp_add #(5, 10) u_r0 (.a(x[T+2][16*c +: 16]), .b({~z[15], z[14:0]}), .y(r0_w[16*c +: 16]));
        end
    endgenerate
    reg [16*D-1:0]      r    [T+3:NS];           // residual
    reg [D*BMAX-1:0]    sg   [T+4:NS];           // signs decided so far
    reg [15:0]          vzp  [T+3:NS];           // Value parameters for the output
    reg [16*BMAX-1:0]   val  [T+3:NS];

    // ---------------- stages T+4..T+3+BMAX: one bit-plane per stage ----------------
    wire [16*D-1:0] r_next [0:BMAX-1];
    wire [D-1:0]    s_now  [0:BMAX-1];
    generate
        for (i = 0; i < BMAX; i = i + 1) begin : g_plane
            for (c = 0; c < D; c = c + 1) begin : g_ch
                wire [15:0] rc = r[T+3+i][16*c +: 16];
                wire        s  = (rc[14:0] == 0) | ~rc[15];          // sign(0) = +1
                wire [15:0] a  = path[T+3+i] ? key_alpha[16*(c*BMAX + i) +: 16] : val[T+3+i][16*i +: 16];
                // r - s*alpha: flip alpha's sign when s = +1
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
        x[1] <= in_x;
        for (k = 2; k <= T + 2; k = k + 1) x[k] <= x[k-1];
        pln[1] <= in_planes;
        for (k = 2; k <= T + 1; k = k + 1) pln[k] <= pln[k-1];
        set[1] <= in_set;
        for (k = 2; k <= NS - 1; k = k + 1) set[k] <= set[k-1];
        // zp, delta
        zd_zp <= zp_w;  zd_delta <= delta_w;
        // alpha
        al_zp <= zd_zp; al_alpha <= alpha_w;
        // r = x - zp
        r[T+3]   <= r0_w;
        vzp[T+3] <= path[T+2] ? 16'd0 : al_zp;
        val[T+3] <= path[T+2] ? {16*BMAX{1'b0}} : al_alpha;
        // plane stages
        for (k = 0; k < BMAX; k = k + 1) begin
            r[T+4+k]   <= r_next[k];
            vzp[T+4+k] <= vzp[T+3+k];
            val[T+4+k] <= val[T+3+k];
        end
        sg[T+4] <= {{D*(BMAX-1){1'b0}}, s_now[0]};
        for (k = 1; k < BMAX; k = k + 1)
            sg[T+4+k] <= sg[T+3+k] | ({{D*(BMAX-1){1'b0}}, s_now[k]} << (D*k));
    end

    generate
        for (i = 0; i <= BMAX; i = i + 1) begin : g_req      // register T+2 needs zp, register T+3+i needs plane i
            assign key_req[i]          = v[T+2+i] & path[T+2+i];
            assign key_set[SW*i +: SW] = set[T+2+i];
        end
    endgenerate
    assign out_valid = v[NS];
    assign out_signs = sg[NS];
    assign out_zp    = vzp[NS];
    assign out_alpha = val[NS];
endmodule
`default_nettype wire
