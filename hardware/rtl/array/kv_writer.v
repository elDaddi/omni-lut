// KV-cache write path (C3b): turns the BQU's per-token bit-planes into the
// layout the LUT array reads (lut_core's w_mem / alpha_mem / zp_mem).
//
// Key path (path = 1). The Key GEMM is Q·Kᵀ with W = Kᵀ: rows = channels
// (packed AS-Bit order), columns = tokens. Token t is column t. For every
// step s = (group g, plane i) of the Key step list the pattern is
//     {sign of channel perm[4g], perm[4g+1], perm[4g+2], perm[4g+3] at plane i}
// (first row = MSB); the whole column is written in one cycle (kw_*).
// Per-channel zp / alpha are calibration constants, loaded with the step list.
//
// Value path (path = 0). The Value GEMM is P·V with W = V: rows = tokens,
// columns = channels; step s = (group g of 4 tokens, plane i) = g*bits + i.
// Each token's zp and alphas are written at once (pw_*, row t); its signs
// wait in a 4-token buffer; when the 4th token of a group arrives the group
// goes to a second buffer and its bits planes are written, one row write per
// cycle (vw_*), while the next group fills. When the pass ends inside a group,
// the group is written with what it has: the missing tokens get sign +1 (and
// zp = alpha = 0 from lut_core), the golden model's padding.
//
// Tokens arrive in passes: tok_rst starts one, its tokens are tok_start ..
// tok_end. Prefill is one pass 0 .. T-1; every decode step is a pass of one
// token. A pass that starts inside a group writes only the pattern bits from its
// own first token on (vw_mask), so the earlier tokens stay as they are in the
// cache and nothing has to be kept here between passes (a decode step visits
// every head and layer before it returns to the same group).
// busy = 1 while value planes are still being written; start the next pass
// after it. Values have at most 4 planes, so 4 tokens leave time for a group.
//
// Config memories (loaded like lut_core's buffers): kstep_g / kstep_i (the
// Key step list, same as lut_core's), perm (packed row -> channel).
`default_nettype none
module kv_writer #(
    parameter D = 128,
    parameter BMAX = 5,
    parameter KW_STEPS = 160      // D/4 groups x BMAX planes
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  tok_rst,
    input  wire [15:0]           tok_start,     // first and last token of this pass
    input  wire [15:0]           tok_end,
    output wire                  busy,
    input  wire                  path,          // 1 = Key, 0 = Value
    input  wire [15:0]           k_ns,          // Key steps
    input  wire [2:0]            v_bits,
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
    reg [1:0]         g0;              // first token of this pass in that group
    reg               pend;            // the pass ended inside the group: write it as it is
    reg [1:0]         pj;              // ... its last token
    reg [D*BMAX-1:0]  wbuf [0:3];      // group being written
    reg [3:0]         wmask;
    reg [15:0]        wgrp;            // its group index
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
            // ---------- Value: write planes of the buffered group ----------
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
            // ---------- the pass ended inside a group: write it once the port is free ----------
            if (pend && (!wbusy || wlast)) begin
                wbuf[0] <= gbuf[0];
                wbuf[1] <= (pj >= 2'd1) ? gbuf[1] : {D*BMAX{1'b1}};
                wbuf[2] <= (pj >= 2'd2) ? gbuf[2] : {D*BMAX{1'b1}};
                wbuf[3] <= {D*BMAX{1'b1}};
                wmask <= 4'b1111 >> g0;
                wgrp <= (tok - 16'd1) >> 2; wpl <= 0; wbusy <= 1; pend <= 0;
            end
            // ---------- a new token from the BQU ----------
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
