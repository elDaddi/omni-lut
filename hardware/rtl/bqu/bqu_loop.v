// BQU of extension E1 (elastic bit-planes): a second round through the same encoder
// stages. Same bits as bqu.v with VEXT = 1, but only S physical encoder stages for
// up to BMAX <= 2*S bit-planes. bqu.v is the version of the main design.
// E1 uses it with JOIN = 0, between bqu_feed.v and array/kv_writer_e1.v.
// Golden model: software/omnilut/lut/golden_model/bqu.py.
//
// Round 1 finds planes 0..S-1. A token with in_planes > S then goes back: the
// residual that leaves the last stage enters the first stage again, and round 2
// finds planes S..BMAX-1. A token with in_planes <= S makes one round, as in bqu.v.
//
// Schedule: a returning token takes the place of the token that would have
// entered S cycles after it, so in_ready is low for exactly that one cycle. Each
// token with two rounds costs one input cycle and nothing else.
//   latency, one round   T + 3 + S        T = log2(D)
//   latency, two rounds  T + 3 + 2*S
// Tokens can leave in a different order than they entered: use out_tag.
//
// in_planes: planes to write, for Keys INCLUDING the AS-Bit plane (Values: bits..BMAX).
//
// Key constants: as in bqu.v, but one bank per physical stage. Bank i holds plane i
// and plane S+i; key_second[i] is the extra address bit that selects between them.
//
// JOIN = 1: one output per token with all planes (the signs of round 1 travel
//   along in round 2). Sign bits of planes the token does not have mean nothing.
// JOIN = 0: one output per round, D*S signs: planes 0..S-1, and with
//   out_second = 1 planes S..BMAX-1. Fewer registers, but the writer has to
//   accept a token in two parts.
`default_nettype none
module bqu_loop #(
    parameter D    = 128,         // head dimension, a power of two, at least 4
    parameter BMAX = 9,           // most planes of a token: 8 for the sink + AS-Bit
    parameter S    = 5,           // physical encoder stages, BMAX/2 .. BMAX-1
    parameter SW   = 5,           // width of the calibration set number
    parameter TW   = 1,           // width of the token tag
    parameter JOIN = 1            // see above
) (
    input  wire                 clk,
    input  wire                 rst,
    output wire                 in_ready,     // low: a returning token takes this cycle
    input  wire                 in_valid,     // a token enters when in_valid & in_ready
    input  wire                 in_path,      // 0 = Value, 1 = Key
    input  wire [2:0]           in_bits,      // Value bit width, 1..5
    input  wire [3:0]           in_planes,    // planes to write, see above
    input  wire [SW-1:0]        in_set,       // Key calibration set of this token
    input  wire [TW-1:0]        in_tag,
    input  wire [16*D-1:0]      in_x,
    output wire [S:0]           key_req,      // [0] zp, [1+i] alpha bank of stage i
    output wire [S-1:0]         key_second,   // bank i: 0 = plane i, 1 = plane S+i
    output wire [SW*(S+1)-1:0]  key_set,
    input  wire [16*D-1:0]      key_zp,
    input  wire [16*D*S-1:0]    key_alpha,    // channel c, bank i at [16(c*S+i) +: 16]
    output wire                 out_valid,
    output wire                 out_second,
    output wire [TW-1:0]        out_tag,
    output wire [(JOIN ? D*BMAX : D*S)-1:0] out_signs,
    output wire [15:0]          out_zp,
    output wire [16*BMAX-1:0]   out_alpha
);
    localparam T  = $clog2(D);                // tree levels
    localparam F  = T + 3;                    // front stages, up to r = x - zp
    localparam NS = F + S;                    // physical pipeline stages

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
    reg [2:0]           bits [1:T+1];
    reg [16*D-1:0]      x    [1:T+2];          // needed until r = x - zp
    reg [SW-1:0]        set  [1:NS];
    reg [TW-1:0]        tag  [1:NS];
    reg                 two  [1:NS];           // this token needs two rounds
    reg                 sec  [F:NS];           // it is in its second round
    reg [3:0]           pln  [1:T+1];          // Value planes written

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
            assign alpha_w[16*i +: 16] = (i < (pln[T+1])) ? y : 16'd0;
        end
    endgenerate
    reg [15:0]          al_zp;
    reg [16*BMAX-1:0]   al_alpha;

    // ---------------- stage F: r = x - zp, or the residual that comes back ----------------
    wire [16*D-1:0] r0_w;
    generate
        for (c = 0; c < D; c = c + 1) begin : g_r0
            wire [15:0] z = path[T+2] ? key_zp[16*c +: 16] : al_zp;
            fp_add #(5, 10) u_r0 (.a(x[T+2][16*c +: 16]), .b({~z[15], z[14:0]}), .y(r0_w[16*c +: 16]));
        end
    endgenerate
    reg [16*D-1:0]      r    [F:NS-1];           // residual
    reg [D*S-1:0]       sg   [F+1:NS];           // signs of this round
    reg [15:0]          vzp  [F:NS];             // Value parameters for the output
    reg [16*BMAX-1:0]   val  [F:NS];

    // ---------------- stages F+1..F+S: one bit-plane per stage and round ----------------
    wire [16*D-1:0] r_next [0:S-1];
    wire [D-1:0]    s_now  [0:S-1];
    generate
        for (i = 0; i < S; i = i + 1) begin : g_plane
            wire [15:0] hi, va;
            if (S + i < BMAX) begin : g_hi
                assign hi = val[F+i][16*(S+i) +: 16];
            end else begin : g_no
                assign hi = 16'd0;                             // round 2 has no plane here
            end
            assign va = sec[F+i] ? hi : val[F+i][16*i +: 16];
            for (c = 0; c < D; c = c + 1) begin : g_ch
                wire [15:0] rc = r[F+i][16*c +: 16];
                wire        s  = (rc[14:0] == 0) | ~rc[15];          // sign(0) = +1
                wire [15:0] a  = path[F+i] ? key_alpha[16*(c*S + i) +: 16] : va;
                fp_add #(5, 10) u_r (.a(rc), .b({a[15] ^ s, a[14:0]}), .y(r_next[i][16*c +: 16]));
                assign s_now[i][c] = s;
            end
        end
    endgenerate

    // ---------------- control ----------------
    // slot[S] = a token with two rounds entered S cycles ago and now comes back.
    // At the last encoder stage (register NS-1) that token is seen as back.
    reg  [S:1] slot;
    assign in_ready = ~slot[S];
    wire take = in_valid & in_ready;
    wire back = v[NS-1] & two[NS-1] & ~sec[NS-1];

    integer k;
    always @(posedge clk) begin
        slot <= rst ? {S{1'b0}} : {slot[S-1:1], take & (in_planes > S)};
        v[1] <= rst ? 1'b0 : take;
        path[1] <= in_path;  set[1] <= in_set;  tag[1] <= in_tag;  two[1] <= in_planes > S;
        for (k = 2; k <= NS; k = k + 1) begin
            v[k] <= rst ? 1'b0 : v[k-1];
            path[k] <= path[k-1];  set[k] <= set[k-1];  tag[k] <= tag[k-1];  two[k] <= two[k-1];
        end
        for (k = F + 1; k <= NS; k = k + 1) sec[k] <= sec[k-1];
        bits[1] <= in_bits;
        for (k = 2; k <= T + 1; k = k + 1) bits[k] <= bits[k-1];
        x[1] <= in_x;
        for (k = 2; k <= T + 2; k = k + 1) x[k] <= x[k-1];
        pln[1] <= in_planes;
        for (k = 2; k <= T + 1; k = k + 1) pln[k] <= pln[k-1];
        zd_zp <= zp_w;  zd_delta <= delta_w;
        al_zp <= zd_zp; al_alpha <= alpha_w;
        r[F]   <= r0_w;
        vzp[F] <= path[T+2] ? 16'd0 : al_zp;
        val[F] <= path[T+2] ? {16*BMAX{1'b0}} : al_alpha;
        sec[F] <= 1'b0;
        if (back) begin                       // the front stage is empty in this cycle
            v[F]   <= ~rst;
            path[F] <= path[NS-1];  set[F] <= set[NS-1];  tag[F] <= tag[NS-1];  two[F] <= 1'b1;
            r[F]   <= r_next[S-1];
            vzp[F] <= vzp[NS-1];
            val[F] <= val[NS-1];
            sec[F] <= 1'b1;
        end
        for (k = 0; k < S; k = k + 1) begin
            if (k < S - 1) r[F+1+k] <= r_next[k];
            vzp[F+1+k] <= vzp[F+k];
            val[F+1+k] <= val[F+k];
        end
        sg[F+1] <= {{D*(S-1){1'b0}}, s_now[0]};
        for (k = 1; k < S; k = k + 1)
            sg[F+1+k] <= sg[F+k] | ({{D*(S-1){1'b0}}, s_now[k]} << (D*k));
    end

    generate
        assign key_req[0] = v[T+2] & path[T+2];
        assign key_set[0 +: SW] = set[T+2];
        for (i = 0; i < S; i = i + 1) begin : g_req
            assign key_req[1+i] = v[F+i] & path[F+i] & (~sec[F+i] | (S + i < BMAX));
            assign key_second[i] = sec[F+i];
            assign key_set[SW*(1+i) +: SW] = set[F+i];
        end
        if (JOIN != 0) begin : g_join
            // round 1's signs: caught when they come out of the last stage, one cycle
            // after the residual went back, then carried along
            reg [D*S-1:0] sg1 [F+1:NS];
            integer k1;
            always @(posedge clk) begin
                sg1[F+1] <= sg[NS];
                for (k1 = F + 2; k1 <= NS; k1 = k1 + 1) sg1[k1] <= sg1[k1-1];
            end
            assign out_valid = v[NS] & (sec[NS] | ~two[NS]);
            assign out_signs = sec[NS] ? {sg[NS][D*(BMAX-S)-1:0], sg1[NS]} : {{D*(BMAX-S){1'b0}}, sg[NS]};
        end else begin : g_two
            assign out_valid = v[NS];
            assign out_signs = sg[NS];
        end
    endgenerate
    assign out_second = sec[NS];
    assign out_tag    = tag[NS];
    assign out_zp     = vzp[NS];
    assign out_alpha  = val[NS];
endmodule
`default_nettype wire
