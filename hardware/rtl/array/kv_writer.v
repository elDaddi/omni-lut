// KV-cache write path: stores the BQU's bit-planes in the layout lut_core reads.
//
// Key (path = 1). Q*K^T uses W = K^T: rows = channels, columns = tokens.
//   Token t becomes column t, written in one cycle (kw_*). For step s = (group g,
//   plane i) the pattern holds the signs of channels perm[4g] .. perm[4g+3] at
//   plane i, first channel in the MSB. The Key zp and scales are calibration
//   constants and are loaded together with the step list.
//
// Value (path = 0). P*V uses W = V: rows = tokens, columns = channels.
//   A token's zp and scales are written at once (pw_*). Its signs wait until the
//   group of 4 tokens is complete; the group is then written one bit-plane per
//   cycle (vw_*), as step g*v_bits + i, while the next group fills. If the pass
//   ends inside a group, the group is written with sign +1 for the missing
//   tokens (their zp and scales are 0 in lut_core).
//
// Passes: tok_rst starts a pass over tokens tok_start .. tok_end. Prefill is one
//   pass over the prompt; every decode step is a pass of one token. A pass that
//   starts inside a group writes only its own pattern bits (vw_mask), so earlier
//   tokens keep theirs. Start the next pass when busy = 0.
//
// Loaded before use: kstep_g / kstep_i (Key step list, as in lut_core) and perm
// (packed row -> channel). Values have at most 4 planes, so a group is always
// written before the next one is complete.
`default_nettype none
module kv_writer #(
    parameter D = 128,
    parameter BMAX = 5,
    parameter KW_STEPS = 160      // D/4 groups x BMAX planes
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  tok_rst,
    input  wire [15:0]           tok_start,     // first and last token of the pass
    input  wire [15:0]           tok_end,
    output wire                  busy,
    input  wire                  path,          // 1 = Key, 0 = Value
    input  wire [15:0]           k_ns,          // number of Key steps
    input  wire [2:0]            v_bits,        // Value bit-planes
    // from the BQU
    input  wire                  in_valid,
    input  wire [D*BMAX-1:0]     in_signs,
    input  wire [15:0]           in_zp,
    input  wire [16*BMAX-1:0]    in_alpha,
    // to lut_core
    output reg                   kw_en,
    output reg  [15:0]           kw_col,
    output reg  [4*KW_STEPS-1:0] kw_pats,
    output reg                   vw_en,
    output reg  [15:0]           vw_step,
    output reg  [4*D-1:0]        vw_pats,
    output reg  [3:0]            vw_mask,       // bit 3 = first token of the group
    output reg                   pw_en,
    output reg  [15:0]           pw_row,
    output reg  [15:0]           pw_zp,
    output reg  [16*BMAX-1:0]    pw_alpha
);
    reg [15:0] kstep_g [0:KW_STEPS-1];
    reg [7:0]  kstep_i [0:KW_STEPS-1];
    reg [15:0] perm    [0:D-1];

    reg [15:0]        tok;
    reg [D*BMAX-1:0]  gbuf [0:2];      // tokens 0..2 of the group being filled
    reg [1:0]         g0;              // first token of this pass within the group
    reg               pend;            // an incomplete last group waits to be written
    reg [1:0]         pj;              // last token of that group
    reg [D*BMAX-1:0]  wbuf [0:3];      // group being written
    reg [3:0]         wmask;
    reg [15:0]        wgrp;            // index of that group
    reg [2:0]         wpl;             // next plane to write
    reg               wbusy;

    wire wlast = wbusy && (wpl + 3'd1 == v_bits);
    assign busy = wbusy | pend | vw_en;

    integer s, j, q, ch;
    always @(posedge clk) begin
        kw_en <= 0; vw_en <= 0; pw_en <= 0;
        if (rst || tok_rst) begin
            tok <= rst ? 16'd0 : tok_start; g0 <= rst ? 2'd0 : tok_start[1:0];
            wbusy <= 0; wpl <= 0; pend <= 0;
        end else begin
            // ---- Value: write one plane of the buffered group ----
            if (wbusy) begin
                vw_en   <= 1;
                vw_step <= wgrp * v_bits + wpl;
                vw_mask <= wmask;
                for (q = 0; q < D; q = q + 1)
                    vw_pats[4*q +: 4] <= {wbuf[0][D*wpl + q], wbuf[1][D*wpl + q],
                                          wbuf[2][D*wpl + q], wbuf[3][D*wpl + q]};
                if (wlast) wbusy <= 0;
                wpl <= wpl + 1;
            end
            // ---- Value: incomplete last group, copied once wbuf is free ----
            if (pend && (!wbusy || wlast)) begin
                wbuf[0] <= gbuf[0];
                wbuf[1] <= (pj >= 2'd1) ? gbuf[1] : {D*BMAX{1'b1}};
                wbuf[2] <= (pj >= 2'd2) ? gbuf[2] : {D*BMAX{1'b1}};
                wbuf[3] <= {D*BMAX{1'b1}};
                wmask <= 4'b1111 >> g0;
                wgrp <= (tok - 16'd1) >> 2; wpl <= 0; wbusy <= 1; pend <= 0;
            end
            // ---- new token from the BQU ----
            if (in_valid) begin
                tok <= tok + 1;
                if (path) begin
                    kw_en  <= 1;
                    kw_col <= tok;
                    kw_pats <= 0;
                    for (s = 0; s < KW_STEPS; s = s + 1)
                        if (s < k_ns)
                            for (j = 0; j < 4; j = j + 1) begin
                                ch = perm[4*kstep_g[s] + j];
                                kw_pats[4*s + 3 - j] <= in_signs[D*kstep_i[s] + ch];
                            end
                end else begin
                    pw_en <= 1; pw_row <= tok; pw_zp <= in_zp; pw_alpha <= in_alpha;
                    if (tok[1:0] == 2'd3) begin
                        wbuf[0] <= gbuf[0]; wbuf[1] <= gbuf[1]; wbuf[2] <= gbuf[2];
                        wbuf[3] <= in_signs;
                        wmask <= 4'b1111 >> g0;
                        wgrp <= tok >> 2; wpl <= 0; wbusy <= 1; g0 <= 0;
                    end else begin
                        gbuf[tok[1:0]] <= in_signs;
                        if (tok == tok_end) begin pend <= 1; pj <= tok[1:0]; end
                    end
                end
            end
        end
    end
endmodule
`default_nettype wire
