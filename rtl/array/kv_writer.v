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
// cycle (vw_*), while the next group fills. The token count must be a
// multiple of 4 (the golden model pads the last group otherwise).
//
// Config memories (loaded like lut_core's buffers): kstep_g / kstep_i (the
// Key step list, same as lut_core's), perm (packed row -> channel).
// Tokens are counted from tok_rst.
`default_nettype none
module kv_writer #(
    parameter D = 64,
    parameter BMAX = 4,
    parameter KW_STEPS = 128
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  tok_rst,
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
    reg [D*BMAX-1:0]  wbuf [0:3];      // full group being written
    reg [15:0]        wgrp;            // its group index
    reg [2:0]         wpl;             // next plane to write
    reg               wbusy;

    integer s, j, q, ch;
    always @(posedge clk) begin
        kw_en <= 0; vw_en <= 0; pw_en <= 0;
        if (rst || tok_rst) begin
            tok <= 0; wbusy <= 0; wpl <= 0;
        end else begin
            // ---------- Value: write planes of the buffered group ----------
            if (wbusy) begin
                vw_en   <= 1;
                vw_step <= wgrp * v_bits + wpl;
                for (q = 0; q < D; q = q + 1)
                    vw_pats[4*q +: 4] <= {wbuf[0][D*wpl + q], wbuf[1][D*wpl + q],
                                          wbuf[2][D*wpl + q], wbuf[3][D*wpl + q]};
                if (wpl + 1 == v_bits) wbusy <= 0;
                wpl <= wpl + 1;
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
                        wgrp <= tok >> 2; wpl <= 0; wbusy <= 1;
                    end else
                        gbuf[tok[1:0]] <= in_signs;
                end
            end
        end
    end
endmodule
`default_nettype wire
