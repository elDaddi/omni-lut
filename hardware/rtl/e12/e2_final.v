// E2 skip unit, final-score rule (extension, not in the paper; an alternative
// to e2_bound.v + e2_skip.v): a token's value row is not fetched when its full
// score is more than tau below the best score of the query,
//     keep = !(score < M - tau),   M = max score.
// Every key plane has been read by then, so no bound on unread planes, no
// partial scores and no per-tier configuration are needed.
//
// Up to LANES tokens per cycle, FP32 scores, beat by beat:
//   phase 0 (with the softmax max pass)       M = max over all lanes and beats
//   thr_go                                    th = M - tau
//   phase 1 (with the softmax exp / sum pass) out_keep per lane
// Pipeline: input register; phase 0 then goes through CL = log2(LANES) max
// levels, one comparator per stage, and into M. thr_go must come at least
// CL + 2 cycles after the last phase-0 beat (M final); the first phase-1 beat
// may follow it on the next cycle. out_* come 2 cycles after their beat.
// OWN_MAX = 0 leaves the max search out and takes M from the VPU, whose softmax
// finds the same maximum (ext_max, stable at thr_go).
// clr sets M = -inf. Golden: elastic_hw.py skip_unit_final.
`default_nettype none
module e2_final #(
    parameter LANES   = 32,       // power of 2
    parameter OWN_MAX = 1
) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  clr,
    input  wire                  phase,
    input  wire [LANES-1:0]      in_valid,
    input  wire [32*LANES-1:0]   in_score,
    input  wire                  thr_go,
    input  wire [31:0]           tau,
    input  wire [31:0]           ext_max,
    output reg  [LANES-1:0]      out_valid,
    output reg  [LANES-1:0]      out_keep,
    output wire [31:0]           m_out,
    output wire [31:0]           th_out
);
    localparam CL = $clog2(LANES);
    localparam [31:0] NINF = 32'hff800000;

    // FP32 a < b, non-NaN, -0 == +0
    function lt32(input [31:0] a, input [31:0] b);
        begin
            if (a[30:0] == 0 && b[30:0] == 0) lt32 = 1'b0;
            else if (a[31] != b[31])          lt32 = a[31];
            else if (!a[31])                  lt32 = a[30:0] < b[30:0];
            else                              lt32 = a[30:0] > b[30:0];
        end
    endfunction

    // input register
    reg [32*LANES-1:0] s_q;
    reg [LANES-1:0]    v_q;
    reg                ph_q;
    always @(posedge clk) begin
        s_q  <= in_score;
        ph_q <= phase;
        v_q  <= (rst || clr) ? {LANES{1'b0}} : in_valid;
    end

    wire [31:0] M;
    genvar l, i;
    generate
        if (OWN_MAX) begin : g_max
            // level l holds LANES >> l values; idle lanes enter as -inf
            for (l = 0; l <= CL; l = l + 1) begin : g_l
                wire [31:0] x [0:(LANES>>l)-1];
                wire        v;
                if (l == 0) begin : g_in
                    assign v = |v_q && !ph_q;
                    for (i = 0; i < LANES; i = i + 1) begin : g_i
                        assign x[i] = v_q[i] ? s_q[32*i +: 32] : NINF;
                    end
                end else begin : g_n
                    reg vr;
                    always @(posedge clk) vr <= !(rst || clr) && g_l[l-1].v;
                    assign v = vr;
                    for (i = 0; i < (LANES >> l); i = i + 1) begin : g_i
                        reg  [31:0] r;
                        wire [31:0] a = g_l[l-1].x[2*i], b = g_l[l-1].x[2*i+1];
                        always @(posedge clk) r <= lt32(a, b) ? b : a;
                        assign x[i] = r;
                    end
                end
            end
            reg [31:0] m_r;
            always @(posedge clk)
                if (rst || clr) m_r <= NINF;
                else if (g_l[CL].v && lt32(m_r, g_l[CL].x[0])) m_r <= g_l[CL].x[0];
            assign M = m_r;
        end else begin : g_ext
            assign M = ext_max;
        end
    endgenerate

    // threshold
    wire [31:0] th_w;
    reg  [31:0] th;
    fp_add #(.EW(8), .MW(23)) u_th (.a(M), .b({~tau[31], tau[30:0]}), .y(th_w));
    always @(posedge clk)
        if (rst) th <= NINF;
        else if (thr_go) th <= th_w;
    assign m_out  = M;
    assign th_out = th;

    // test
    integer k;
    always @(posedge clk)
        for (k = 0; k < LANES; k = k + 1) begin
            out_valid[k] <= !(rst || clr) && v_q[k] && ph_q;
            out_keep[k]  <= !lt32(s_q[32*k +: 32], th);
        end
endmodule
`default_nettype wire
