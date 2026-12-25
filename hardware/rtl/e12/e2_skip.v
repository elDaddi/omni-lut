// E2 skip unit (extension, not in the paper): decides which tokens' value
// rows are not fetched. One lane, one token per cycle; the simulator scales
// it to the VPU's softmax rate.
//
// Every token arrives with the segment sums of its Q·Kᵀ pass (in_segs, FP32,
// segment l at [32l +: 32]; see lut_core.v, E12) and its slot (pass + tier).
// Per slot, written through the cfg port (one slot per cycle; cfg_nj with it):
//   su[slot*J + j]     U of the slot's tier at tap plane n_j (from e2_bound)
//   slmap[slot*J + j]  which cumulative sum is the score after n_j planes
//   sjt[slot]          tap the tier is tested at (7 = never tested)
//   sL[slot]           index of the last segment (the full score)
//   nj                 number of tap planes
// Per token (combinational, FP32, in this order):
//   cum[0] = seg[0];  cum[l] = cum[l-1] + seg[l]
//   x_j = cum[slmap[j]];  lo_j = x_j - U_j;  up = x_jt + U_jt;  score = cum[sL]
// phase 0 (with the softmax max pass):  M_j = max(M_j, lo_j)  (strictly greater replaces)
// thr_go:                               th_j = M_j - tau   (reuses the lo_j adders)
// phase 1 (with the exp / sum pass):    keep = (jt == 7) | !(up < th_jt); out: keep, score
// clr sets M_j = -inf. Golden: software/omnilut/lut/golden_model/elastic_hw.py skip_unit.
`default_nettype none
module e2_skip #(
    parameter J     = 4,          // tap planes
    parameter NSEG  = 5,          // segments per token (J + 1)
    parameter NSLOT = 8
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 clr,
    input  wire                 phase,
    input  wire                 in_valid,
    input  wire [2:0]           in_slot,
    input  wire [32*NSEG-1:0]   in_segs,
    input  wire                 thr_go,
    input  wire [31:0]          tau,
    // configuration write: slot cfg_slot gets sL, sjt, slmap[0..J-1], su[0..J-1]; nj = cfg_nj
    input  wire                 cfg_we,
    input  wire [2:0]           cfg_slot,
    input  wire [2:0]           cfg_L,
    input  wire [2:0]           cfg_jt,
    input  wire [3*J-1:0]       cfg_lmap,
    input  wire [32*J-1:0]      cfg_u,
    input  wire [2:0]           cfg_nj,
    output reg                  out_valid,
    output reg                  out_keep,
    output reg  [31:0]          out_score,
    output wire [32*J-1:0]      m_flat,
    output wire [32*J-1:0]      th_flat
);
    reg [31:0] su    [0:NSLOT*J-1];
    reg [2:0]  slmap [0:NSLOT*J-1];
    reg [2:0]  sjt   [0:NSLOT-1];
    reg [2:0]  sL    [0:NSLOT-1];
    reg [2:0]  nj;

    reg [31:0] M  [0:J-1];
    reg [31:0] th [0:J-1];

    // FP32 a < b, non-NaN, -0 == +0
    function lt32(input [31:0] a, input [31:0] b);
        begin
            if (a[30:0] == 0 && b[30:0] == 0) lt32 = 1'b0;
            else if (a[31] != b[31])          lt32 = a[31];
            else if (!a[31])                  lt32 = a[30:0] < b[30:0];
            else                              lt32 = a[30:0] > b[30:0];
        end
    endfunction

    wire [31:0] cum [0:NSEG-1];
    assign cum[0] = in_segs[31:0];
    genvar l, j;
    generate
        for (l = 1; l < NSEG; l = l + 1) begin : g_cum
            fp_add #(.EW(8), .MW(23)) u_c (.a(cum[l-1]), .b(in_segs[32*l +: 32]), .y(cum[l]));
        end
    endgenerate

    wire [31:0] lo [0:J-1];
    generate
        for (j = 0; j < J; j = j + 1) begin : g_lo
            wire [31:0] xa = thr_go ? M[j] : cum[slmap[in_slot*J + j]];
            wire [31:0] xb = thr_go ? tau  : su[in_slot*J + j];
            fp_add #(.EW(8), .MW(23)) u_s (.a(xa), .b({~xb[31], xb[30:0]}), .y(lo[j]));
            assign m_flat[32*j +: 32]  = M[j];
            assign th_flat[32*j +: 32] = th[j];
        end
    endgenerate

    wire [2:0]  jt = sjt[in_slot];
    wire [1:0]  jj = jt[1:0];
    wire [31:0] up;
    fp_add #(.EW(8), .MW(23)) u_up (.a(cum[slmap[in_slot*J + jj]]), .b(su[in_slot*J + jj]), .y(up));

    integer i;
    always @(posedge clk) if (cfg_we) begin
        sL[cfg_slot]  <= cfg_L;
        sjt[cfg_slot] <= cfg_jt;
        nj <= cfg_nj;
        for (i = 0; i < J; i = i + 1) begin
            slmap[cfg_slot*J + i] <= cfg_lmap[3*i +: 3];
            su[cfg_slot*J + i]    <= cfg_u[32*i +: 32];
        end
    end
    always @(posedge clk) begin
        out_valid <= 1'b0;
        if (rst || clr) begin
            for (i = 0; i < J; i = i + 1) begin M[i] <= 32'hff800000; th[i] <= 32'd0; end
        end else if (thr_go) begin
            for (i = 0; i < J; i = i + 1) if (i < nj) th[i] <= lo[i];
        end else if (in_valid && !phase) begin
            for (i = 0; i < J; i = i + 1)
                if (i < nj && lt32(M[i], lo[i])) M[i] <= lo[i];
        end else if (in_valid && phase) begin
            out_valid <= 1'b1;
            out_keep  <= (jt == 3'd7) | !lt32(up, th[jj]);
            out_score <= cum[sL[in_slot]];
        end
    end
endmodule
`default_nettype wire
