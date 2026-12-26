// E1 / E2 address generator (extension, not in the paper).
//
// Tiers by position, for cache length T (the query is token T-1, age = T-1-s):
//   code 0 sink     s < S
//   code 2+k recent age < W_k (k < nrec, windows ascending; the smallest wins)
//   code 1 old      everything else
// Combinational classifier (the comparators that give a token its plane
// offset, e.g. the BQU's is-sink bit and the planes it writes):
//   cls_tier = tier of cls_pos.
// Each tier is a position interval [lo, hi), computed from T with a few
// subtract / compare units:
//   sink [0, S'),  S' = min(S, T)
//   recent k: hi = max(S', T - W_{k-1}) (W_{-1} = 0), lo = min(hi, max(S', T - W_k))
//   old [S', max(S', T - W_max))
// The walker lists token positions, one per cycle, tier by tier in the
// static order ord[0..nord-1] (plane offset descending, ties by position:
// golden elastic_hw.tier_order), positions ascending inside a tier:
//   mode 0  MAIN pass of Q·Kᵀ: old tier only
//   mode 1  RING pass of Q·Kᵀ: every tier but old (the ring-buffer tokens)
//   mode 2  P·V row fetch: every tier, only tokens with keep_mem[s] = 1
//           (E2: skipped value rows are never addressed)
// keep_mem is written by the skip unit (loaded by the testbench here).
`default_nettype none
module e12_walk #(
    parameter TMAX = 4096
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [1:0]  mode,
    input  wire [15:0] T,
    input  wire [15:0] S,
    input  wire [1:0]  nrec,
    input  wire [47:0] W,            // W_k at [16k +: 16], ascending
    input  wire [14:0] ord,          // tier code of walk slot i at [3i +: 3]
    input  wire [2:0]  nord,
    input  wire [15:0] cls_pos,
    output wire [2:0]  cls_tier,
    output reg         out_valid,
    output reg  [15:0] out_pos,
    output reg  [2:0]  out_tier,
    output reg         done
);
    reg keep_mem [0:TMAX-1];

    function [15:0] sat_sub(input [15:0] a, input [15:0] b);
        sat_sub = (a > b) ? a - b : 16'd0;
    endfunction
    function [15:0] max16(input [15:0] a, input [15:0] b);
        max16 = (a > b) ? a : b;
    endfunction
    function [15:0] min16(input [15:0] a, input [15:0] b);
        min16 = (a < b) ? a : b;
    endfunction

    wire [15:0] Sp   = min16(S, T);
    wire [15:0] W0 = W[15:0], W1 = W[31:16], W2 = W[47:32];
    wire [15:0] Wmax = (nrec == 0) ? 16'd0 : (nrec == 1) ? W0 : (nrec == 2) ? W1 : W2;
    wire [15:0] r_hi [0:2];
    wire [15:0] r_lo [0:2];
    assign r_hi[0] = max16(Sp, T);
    assign r_hi[1] = max16(Sp, sat_sub(T, W0));
    assign r_hi[2] = max16(Sp, sat_sub(T, W1));
    assign r_lo[0] = min16(r_hi[0], max16(Sp, sat_sub(T, W0)));
    assign r_lo[1] = min16(r_hi[1], max16(Sp, sat_sub(T, W1)));
    assign r_lo[2] = min16(r_hi[2], max16(Sp, sat_sub(T, W2)));
    wire [15:0] o_hi = max16(Sp, sat_sub(T, Wmax));

    // classifier: comparators on the position
    wire [15:0] age = T - 16'd1 - cls_pos;
    assign cls_tier = (cls_pos < S)                ? 3'd0 :
                      (nrec > 0 && age < W0)       ? 3'd2 :
                      (nrec > 1 && age < W1)       ? 3'd3 :
                      (nrec > 2 && age < W2)       ? 3'd4 : 3'd1;

    function [31:0] interval(input [2:0] code);     // {lo, hi}
        case (code)
            3'd0: interval = {16'd0, Sp};
            3'd1: interval = {Sp, o_hi};
            3'd2: interval = {r_lo[0], r_hi[0]};
            3'd3: interval = {r_lo[1], r_hi[1]};
            default: interval = {r_lo[2], r_hi[2]};
        endcase
    endfunction

    reg        busy;
    reg [2:0]  slot;
    reg [15:0] pos, hi;
    reg [1:0]  md;
    wire [2:0] ordc [0:4];
    genvar gm;
    generate
        for (gm = 0; gm < 5; gm = gm + 1) begin : g_ordc
            assign ordc[gm] = ord[3*gm +: 3];
        end
    endgenerate
    wire [2:0] code = ordc[slot];
    wire use_tier = (md == 2'd0) ? (code == 3'd1) : (md == 2'd1) ? (code != 3'd1) : 1'b1;

    reg [31:0] iv;
    always @(posedge clk) begin
        out_valid <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
        end else if (start) begin
            busy <= 1'b1; md <= mode; slot <= 0;
            iv = interval(ord[2:0]);
            pos <= iv[31:16]; hi <= iv[15:0];
        end else if (busy) begin
            if (slot >= nord) begin
                busy <= 1'b0; done <= 1'b1;
            end else if (!use_tier || pos >= hi) begin
                slot <= slot + 1;
                iv = interval(ord[3*(slot+1) +: 3]);
                pos <= iv[31:16]; hi <= iv[15:0];
            end else begin
                if (md != 2'd2 || keep_mem[pos]) begin
                    out_valid <= 1'b1; out_pos <= pos; out_tier <= code;
                end
                pos <= pos + 1;
            end
        end
    end
endmodule
`default_nettype wire
