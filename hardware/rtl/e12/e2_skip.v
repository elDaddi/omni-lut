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
// Per token, pipelined for 500 MHz (at most one FP32 add per cycle):
//   stages 1 .. NSEG-1:  cum[0] = seg[0];  cum[l] = cum[l-1] + seg[l]
//   stage NSEG:          x_j = cum[slmap[j]];  lo_j = x_j - U_j;  up = x_jt + U_jt;
//                        score = cum[sL]  (all J + 1 adders side by side)
//   stage NSEG+1:
//     phase 0 (with the softmax max pass):  M_j = max(M_j, lo_j)  (strictly greater replaces)
//     phase 1 (with the exp / sum pass):    keep = (jt == 7) | !(up < th_jt); out: keep, score
// thr_go enters the pipeline like a token; in stage NSEG it forms th_j = M_j - tau
// with the lo_j adders, so it must come at least 2 cycles after the last
// phase-0 token (M final). th is written NSEG - 1 cycles after thr_go; a phase-1
// token may follow thr_go on the next cycle. Outputs come NSEG + 1 cycles
// after their token, in order.
// clr sets M_j = -inf and empties the pipeline. Golden:
// software/omnilut/lut/golden_model/elastic_hw.py skip_unit.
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

    // ---- stages 1 .. NSEG-1: cumulative segment sums, one add per stage
    // pipe register l (1 .. NSEG-1) holds cum[0..l] and seg[l+1 ..] at [32*i +: 32]
    localparam PL = NSEG - 1;
    reg  [32*NSEG-1:0] pv  [1:PL];
    reg                pvl [1:PL];
    reg                pph [1:PL];
    reg                pth [1:PL];
    reg  [2:0]         psl [1:PL];
    reg  [NSLOT-1:0]   poh [1:PL];     // slot, one-hot (table read without a decoder)
    wire [32*NSEG-1:0] pin [0:PL-1];
    wire [31:0]        csum [1:PL];
    assign pin[0] = in_segs;
    genvar l, j;
    generate
        for (l = 1; l <= PL; l = l + 1) begin : g_cum
            if (l > 1) begin : g_n
                assign pin[l-1] = pv[l-1];
            end
            fp_add #(.EW(8), .MW(23)) u_c (.a(pin[l-1][32*(l-1) +: 32]), .b(pin[l-1][32*l +: 32]),
                                           .y(csum[l]));
        end
    endgenerate
    integer s;
    always @(posedge clk) begin
        for (s = 1; s <= PL; s = s + 1) begin
            pv[s] <= pin[s-1];
            pv[s][32*s +: 32] <= csum[s];
        end
        if (rst || clr) begin
            for (s = 1; s <= PL; s = s + 1) pvl[s] <= 1'b0;
            pth[1] <= 1'b0;
        end else begin
            pvl[1] <= in_valid; pth[1] <= thr_go;
            for (s = 2; s <= PL; s = s + 1) pvl[s] <= pvl[s-1];
        end
        pph[1] <= phase; psl[1] <= in_slot; poh[1] <= {{(NSLOT-1){1'b0}}, 1'b1} << in_slot;
        for (s = 2; s <= PL; s = s + 1) begin
            pph[s] <= pph[s-1]; psl[s] <= psl[s-1]; poh[s] <= poh[s-1];
            pth[s] <= (rst || clr) ? 1'b0 : pth[s-1];
        end
    end

    // the slot's configuration, read one stage early (AND-OR over the one-hot
    // slot, so no table read sits before the adders)
    wire [NSLOT-1:0] oh_e;
    generate
        if (PL > 1) begin : g_sle
            assign oh_e = poh[PL-1];
        end else begin : g_sle0
            assign oh_e = {{(NSLOT-1){1'b0}}, 1'b1} << in_slot;
        end
    endgenerate
    reg [31:0] c_su [0:J-1];
    reg [2:0]  c_lm [0:J-1];
    reg [2:0]  c_jt, c_L, c_lmt;
    reg [31:0] c_sut;
    reg [31:0] r_su [0:J-1];
    reg [2:0]  r_lm [0:J-1];
    reg [2:0]  r_jt, r_L;
    integer h, z;
    always @(*) begin
        for (h = 0; h < J; h = h + 1) begin r_su[h] = 32'd0; r_lm[h] = 3'd0; end
        r_jt = 3'd0; r_L = 3'd0;
        for (z = 0; z < NSLOT; z = z + 1)
            if (oh_e[z]) begin
                for (h = 0; h < J; h = h + 1) begin
                    r_su[h] = r_su[h] | su[z*J + h];
                    r_lm[h] = r_lm[h] | slmap[z*J + h];
                end
                r_jt = r_jt | sjt[z];
                r_L  = r_L | sL[z];
            end
    end
    always @(posedge clk) begin
        for (h = 0; h < J; h = h + 1) begin
            c_su[h] <= r_su[h];
            c_lm[h] <= r_lm[h];
        end
        c_jt  <= r_jt;
        c_L   <= r_L;
        c_lmt <= r_lm[r_jt[1:0]];
        c_sut <= r_su[r_jt[1:0]];
    end

    // ---- stage NSEG: lo_j, up, score
    wire [32*NSEG-1:0] cv  = pv[PL];
    wire               tg  = pth[PL];
    wire [31:0] cva [0:NSEG-1];
    genvar gm;
    generate
        for (gm = 0; gm < NSEG; gm = gm + 1) begin : g_cva
            assign cva[gm] = cv[32*gm +: 32];
        end
    endgenerate
    wire [31:0] lo [0:J-1];
    generate
        for (j = 0; j < J; j = j + 1) begin : g_lo
            wire [31:0] xa = tg ? M[j] : cva[c_lm[j]];
            wire [31:0] xb = tg ? tau  : c_su[j];
            fp_add #(.EW(8), .MW(23)) u_s (.a(xa), .b({~xb[31], xb[30:0]}), .y(lo[j]));
            assign m_flat[32*j +: 32]  = M[j];
            assign th_flat[32*j +: 32] = th[j];
        end
    endgenerate
    wire [2:0]  jt  = c_jt;
    wire [31:0] up;
    fp_add #(.EW(8), .MW(23)) u_up (.a(cva[c_lmt]), .b(c_sut), .y(up));

    reg [31:0] q_lo [0:J-1];
    reg [31:0] q_up, q_score;
    reg [2:0]  q_jt;
    reg        q_v, q_ph;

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
        q_v <= !(rst || clr) && pvl[PL] && !tg;
        q_ph <= pph[PL]; q_jt <= jt; q_up <= up; q_score <= cv[32*c_L +: 32];
        for (i = 0; i < J; i = i + 1) q_lo[i] <= lo[i];
    end

    // ---- stage NSEG+1: max / threshold / keep
    always @(posedge clk) begin
        out_valid <= 1'b0;
        if (rst || clr) begin
            for (i = 0; i < J; i = i + 1) begin M[i] <= 32'hff800000; th[i] <= 32'd0; end
        end else begin
            if (tg)
                for (i = 0; i < J; i = i + 1) if (i < nj) th[i] <= lo[i];
            if (q_v && !q_ph) begin
                for (i = 0; i < J; i = i + 1)
                    if (i < nj && lt32(M[i], q_lo[i])) M[i] <= q_lo[i];
            end else if (q_v && q_ph) begin
                out_valid <= 1'b1;
                out_keep  <= (q_jt == 3'd7) | !lt32(q_up, th[q_jt[1:0]]);
                out_score <= q_score;
            end
        end
    end
endmodule
`default_nettype wire
