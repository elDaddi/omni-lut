// KV-cache write path for E1 (elastic bit-planes): stores the bit-planes of
// bqu_loop.v (JOIN = 0). kv_writer.v is the version of the main design.
//
// Why a second version. With E1 a token has up to 9 planes, and tokens differ. The
// BQU sends planes 0..S-1 of every token in order (round 1); planes S.. of a token
// that needs them follow S cycles later (round 2), so up to S-1 later tokens can
// come out in between. This writer takes both parts as they come. It is as wide as
// the one-round writer: round 2 uses the same permutation and the same write ports.
//
// The cache is addressed by (group, plane) and not by LUT step, because with E1 the
// step list changes from pass to pass while the stored planes stay.
//
// Key (path = 1), one write per part:
//   column kw_col, groups 0..KG-1, planes 0..S-1 (kw_half = 0) or S..2S-1 (kw_half = 1).
//   kw_pats [4*(g*S + i) +: 4] = signs of channels perm[4g] .. perm[4g+3] at plane i of
//   this half, first channel in the MSB. perm entries >= D are padding rows (sign +1).
//
// Value (path = 0):
//   pw_*: zp and scales of a token, written with its first part.
//   vw_*: signs of a group of 4 tokens, one plane per cycle: planes 0.. of the group,
//   then planes S.. if one of its tokens has them. As many planes as the longest token
//   of the group has. Tokens without a plane get sign +1 there (their scale is 0).
//   Port cycles of a group with P planes: P, or P + 1 if P > S. bqu_feed.v spaces the
//   groups so that a group is always written before its buffer is needed again.
//
// in_tag = {planes[3:0], position[2:0]} of the token, as bqu_feed.v makes it.
// Passes as in kv_writer.v: tok_rst starts a pass over tokens tok_start .. tok_end;
// start the next one when the BQU is empty and busy = 0.
`default_nettype none
module kv_writer_e1 #(
    parameter D  = 128,
    parameter S  = 5,             // planes per part (encoder stages of the BQU)
    parameter HI = 3,             // Value planes of round 2: 8 - S. 0 = no round 2
    parameter KG = 33,            // groups of 4 Key rows, padding included
    parameter PW_B = 5            // scales per parameter write (native planes)
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  tok_rst,
    input  wire [15:0]           tok_start,
    input  wire [15:0]           tok_end,
    output wire                  busy,
    input  wire                  path,
    input  wire [8*4*KG-1:0]     perm,          // Key row -> channel (calibration)
    // from the BQU
    input  wire                  in_valid,
    input  wire                  in_second,     // planes S.. of a token
    input  wire [6:0]            in_tag,
    input  wire [D*S-1:0]        in_signs,
    input  wire [15:0]           in_zp,
    input  wire [16*PW_B-1:0]    in_alpha,
    // to the cache
    output reg                   kw_en,
    output reg                   kw_half,
    output reg  [15:0]           kw_col,
    output reg  [4*KG*S-1:0]     kw_pats,
    output reg                   vw_en,
    output reg  [13:0]           vw_grp,
    output reg  [3:0]            vw_plane,
    output reg  [4*D-1:0]        vw_pats,
    output reg  [3:0]            vw_mask,       // bit 3 = first token of the group
    output reg                   pw_en,
    output reg  [15:0]           pw_row,
    output reg  [15:0]           pw_zp,
    output reg  [16*PW_B-1:0]    pw_alpha
);
    localparam HB = (HI > 0) ? HI : 1;

    reg [15:0]     tok;                // position of the next first part
    reg [1:0]      g0;                 // first token of this pass within the group
    // group being collected, first parts
    reg [D*S-1:0]  gbuf [0:2];
    reg [3:0]      gmax;               // most planes of its tokens so far
    reg [3:0]      gtwo;               // tokens with a second part
    reg            pend;               // the pass ended inside this group
    reg [1:0]      pj;
    // second parts
    reg [D*HB-1:0] hbuf [0:3];
    reg [3:0]      hgot;
    // group being written
    reg [D*S-1:0]  wbuf [0:3];
    reg [13:0]     wgrp;
    reg [3:0]      wmask, wmax, wtwo;
    reg [2:0]      wpl;                // plane within the part
    reg            wbusy, whalf;

    // Permuted Key patterns; the padding rows read a constant 1
    wire [4*KG*S-1:0] kp;
    genvar g, i, j;
    generate
        for (i = 0; i < S; i = i + 1) begin : g_kp
            wire [D-1:0] sp = in_signs[D*i +: D];
            for (g = 0; g < KG; g = g + 1) begin : g_g
                for (j = 0; j < 4; j = j + 1) begin : g_j
                    wire [7:0] ch = perm[8*(4*g + j) +: 8];
                    assign kp[4*(g*S + i) + 3 - j] = (ch >= D) | sp[ch[$clog2(D)-1:0]];
                end
            end
        end
    endgenerate

    // Value plane wpl of the group being written, first token in the MSB
    reg [4*D-1:0] vp;
    integer u, w, y;
    always @* begin
        vp = {4*D{1'b0}};
        for (u = 0; u < S; u = u + 1)
            for (w = 0; w < 4; w = w + 1)
                for (y = 0; y < D; y = y + 1)
                    vp[4*y + 3 - w] = vp[4*y + 3 - w] | ((wpl == u) & wbuf[w][D*u + y]);
    end

    // Position of a second part: at most S tokens back, so 3 bits are enough
    wire [2:0]  back  = tok[2:0] - in_tag[2:0];         // 1 .. S (+ gaps: tok stands still)
    wire [15:0] pos2  = tok - {13'd0, back};
    wire [3:0]  pl    = in_tag[6:3];
    wire        sec   = (HI > 0) & in_second;
    wire        first = in_valid & ~sec;
    wire        two   = (HI > 0) && (pl > S);
    wire [3:0]  bit_t = 4'b1000 >> tok[1:0];
    wire [3:0]  nmax  = (pl > gmax) ? pl : gmax;

    wire [3:0]  wn    = whalf ? wmax - S : (wmax > S) ? S : wmax;      // planes of this part
    wire        wlast = wbusy && ({1'b0, wpl} + 4'd1 >= wn);
    wire        hwait = (wtwo != 4'd0);                                // second parts still to write
    wire        hgo   = hwait && !wbusy && ((hgot & wtwo) == wtwo);
    assign busy = wbusy | pend | hwait | vw_en;

    integer t;
    always @(posedge clk) begin
        kw_en <= 1'b0; vw_en <= 1'b0; pw_en <= 1'b0;
        if (rst || tok_rst) begin
            tok <= rst ? 16'd0 : tok_start; g0 <= rst ? 2'd0 : tok_start[1:0];
            gmax <= 4'd0; gtwo <= 4'd0; pend <= 1'b0; hgot <= 4'd0;
            wbusy <= 1'b0; whalf <= 1'b0; wpl <= 3'd0; wtwo <= 4'd0;
        end else begin
            // ---- Value: write one plane of the group ----
            if (wbusy) begin
                vw_en    <= 1'b1;
                vw_grp   <= wgrp;
                vw_plane <= whalf ? S + {1'b0, wpl} : {1'b0, wpl};
                vw_mask  <= wmask;
                vw_pats  <= vp;
                wpl <= wpl + 3'd1;
                if (wlast) wbusy <= 1'b0;
            end
            // ---- Value: second parts of the group, when all are here ----
            if (HI > 0 && hgo) begin
                for (t = 0; t < 4; t = t + 1)
                    wbuf[t][D*HB-1:0] <= hbuf[t] | {D*HB{~wtwo[3-t]}};
                whalf <= 1'b1; wpl <= 3'd0; wbusy <= 1'b1; wtwo <= 4'd0;
                hgot <= 4'd0;
            end
            if (HI > 0 && in_valid && sec && !path) begin
                hbuf[in_tag[1:0]] <= in_signs[D*HB-1:0];
                hgot[2'd3 - in_tag[1:0]] <= 1'b1;               // also in the cycle of hgo: next group
            end
            // ---- Value: incomplete last group ----
            if (pend && !hwait && (!wbusy || wlast)) begin
                wbuf[0] <= gbuf[0];
                wbuf[1] <= (pj >= 2'd1) ? gbuf[1] : {D*S{1'b1}};
                wbuf[2] <= (pj >= 2'd2) ? gbuf[2] : {D*S{1'b1}};
                wbuf[3] <= {D*S{1'b1}};
                wmask <= 4'b1111 >> g0; wmax <= gmax; wtwo <= gtwo;
                wgrp <= (tok - 16'd1) >> 2;
                whalf <= 1'b0; wpl <= 3'd0; wbusy <= 1'b1; pend <= 1'b0;
            end
            // ---- first part of a token ----
            if (first) begin
                tok <= tok + 16'd1;
                if (!path) begin
                    pw_en <= 1'b1; pw_row <= tok; pw_zp <= in_zp; pw_alpha <= in_alpha;
                    if (tok[1:0] == 2'd3) begin
                        wbuf[0] <= gbuf[0]; wbuf[1] <= gbuf[1]; wbuf[2] <= gbuf[2];
                        wbuf[3] <= in_signs;
                        wmask <= 4'b1111 >> g0; wmax <= nmax; wtwo <= gtwo | (two ? bit_t : 4'd0);
                        wgrp <= tok >> 2;
                        whalf <= 1'b0; wpl <= 3'd0; wbusy <= 1'b1;
                        g0 <= 2'd0; gmax <= 4'd0; gtwo <= 4'd0;
                    end else begin
                        gbuf[tok[1:0]] <= in_signs;
                        gmax <= nmax; gtwo <= gtwo | (two ? bit_t : 4'd0);
                        if (tok == tok_end) begin pend <= 1'b1; pj <= tok[1:0]; end
                    end
                end
            end
            // ---- Key: one column, planes of this part ----
            if (in_valid && path) begin
                kw_en   <= 1'b1;
                kw_half <= sec;
                kw_col  <= sec ? pos2 : tok;
                kw_pats <= kp;
            end
        end
    end
endmodule
`default_nettype wire
