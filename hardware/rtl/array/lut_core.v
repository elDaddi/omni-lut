// LUT GEMM core: buffers, dataflow controller and PE array.
//
//   out[m, n] = sum_k a[m, k] * W[k, n]      W stored as binary-coding bit-planes
//
// Usage: fill the buffers, set the sizes, pulse start, wait for done, read the
// results.
//
// Sizes
//   M    tokens (rows of a)            Kp   reduction length, padded to a multiple of 4
//   N    outputs per token             B    bit-planes
//   NS   LUT steps                     NST  columns reserved per step in w_mem
//        (N, or the maximum number of tokens for a Key cache that still grows)
//   sets 0: all outputs share one scale set (all reported configurations)
//        1: every block of CN = COLS*NRAC outputs has its own set e = n / CN; in
//           OS-V row r then uses LGU r
//
// Buffers (same layout as hardware/scripts/export_test_vectors.py)
//   act_mem   [m*Kp + k]               activations, FP16
//   alpha_mem [(e*Kp + k)*B + i]       scale of row k, bit-plane i, FP16 (e = 0 if sets = 0)
//   zp_mem    [e*Kp + k]               zero point of row k, FP16
//   step_g/i  [s]                      group and bit-plane of step s
//   w_mem     [s*NST + n]              sign pattern {s0,s1,s2,s3} of column n at step s
//
// Results, with CTV = ceil(N / (ROWS*CN))
//   WS     rd_data, word ct*M + m:               out[m, ct*CN + q] in lane q
//   OS-V   rd_row,  word (m*CTV + ct)*NRAC + j:  out[m, (ct*ROWS + r)*CN + c*NRAC + j]
//                                                in lane r*COLS + c
//
// Dataflows
//   WS (mode_ws = 1, prefill): for every column tile ct (CN outputs) and fold f
//     (ROWS steps), load the weights, stream the M tokens, wait for the last
//     partial sums.
//   OS-V (mode_ws = 0, decode): for every token m and column tile ct (ROWS*CN
//     outputs), clear the partial sums, stream the NS steps, wait for the last
//     PE column, send the results out.
//   WS_OVERLAP = 1: the next fold's weights are written into a second register,
//     one row per cycle, while the current fold streams. A new fold then starts
//     every max(M, ROWS) cycles. OS-V is unchanged.
//
// Cycles from start to done, with F = ceil(NS / ROWS) and CTW = ceil(N / CN)
// (hardware/sim/rtl_timing.py, checked by hardware/scripts/run_latency_check.py)
//   WS                CTW*F*(2*ROWS + M + COLS + 8) + 3
//   WS, WS_OVERLAP    (CTW*F - 1)*max(M, ROWS) + M + 2*ROWS + 9      (ROWS > COLS + 2)
//   OS-V              M*CTV*(NS + NRAC + COLS + 5) + 3
//
// INT_LUT = 1 (extension E3): integer LUT entries and integer RACs, see lgu.v.
// lsb_mem[m] holds the grid exponent of activation row m (fixed.choose_lsb), and
// the result words are integers in units of 2^lsb_mem[m]. With PREINV = 1, w_mem
// holds the patterns made by fixed.preinv_pattern.
`default_nettype none
module lut_core #(
    parameter ROWS = 32,
    parameter COLS = 4,
    parameter NRAC = 32,
    parameter ACT_D   = 4096,
    parameter ALPHA_D = 2048,
    parameter K_D     = 512,
    parameter STEP_D  = 512,
    parameter W_D     = 1 << 19,
    parameter ACC_DEPTH = 256,
    parameter AW = 16,
    parameter KW_STEPS = 160,     // steps per Key column write (D/4 groups x 5 planes)
    parameter VW = 128,           // columns per Value row write (head dimension)
    parameter PW_B = 5,           // scales per parameter write
    parameter ALPHA_MB = 10,      // fraction bits of the scales, 10 = all, see lgu.v
    parameter INT_LUT = 0,        // 1 = integer LUT entries (extension E3), see lgu.v
    parameter EB = 16,            // LUT entry width, 16 when INT_LUT = 0
    parameter AB = 32,            // accumulator width with INT_LUT = 1
    parameter PREINV = 0,         // 1 = pre-inverted index
    parameter LSB_D = 1024,       // depth of lsb_mem (activation rows)
    parameter WS_OVERLAP = 0      // 1 = overlapped WS folds
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        mode_ws,
    input  wire [15:0] M, Kp, N, B, NS,
    input  wire [15:0] NST,
    input  wire        sets,
    output reg         busy,
    output reg         done,
    input  wire [AW-1:0]             rd_addr,
    output wire [32*NRAC*COLS-1:0]   rd_data,     // WS result word
    output wire [32*ROWS*COLS-1:0]   rd_row,      // OS-V result word
    // KV-cache write ports, driven by kv_writer; one write per port and cycle.
    // kw: Key column kw_col, all NS steps
    input  wire                      kw_en,
    input  wire [15:0]               kw_col,
    input  wire [4*KW_STEPS-1:0]     kw_pats,
    // vw: Value row segment of step vw_step; vw_mask selects the pattern bits
    //     (bit 3 = first token of the group)
    input  wire                      vw_en,
    input  wire [15:0]               vw_step,
    input  wire [4*VW-1:0]           vw_pats,
    input  wire [3:0]                vw_mask,
    // pw: zp and scales of row pw_row; the later rows of its group of 4 are set to 0
    input  wire                      pw_en,
    input  wire [15:0]               pw_row,
    input  wire [15:0]               pw_zp,
    input  wire [16*PW_B-1:0]        pw_alpha
);
    localparam CN = COLS * NRAC;

    // ---------------- buffers ----------------
    reg [15:0] act_mem   [0:ACT_D-1];
    reg [15:0] alpha_mem [0:ALPHA_D-1];
    reg [15:0] zp_mem    [0:K_D-1];
    reg [15:0] step_g    [0:STEP_D-1];
    reg [7:0]  step_i    [0:STEP_D-1];
    reg [3:0]  w_mem     [0:W_D-1];
    reg [7:0]  lsb_mem   [0:LSB_D-1];   // grid exponent of activation row m (INT_LUT)

    integer wq, pr;
    always @(posedge clk) begin
        if (kw_en)
            for (wq = 0; wq < KW_STEPS; wq = wq + 1)
                if (wq < NS) w_mem[wq*NST + kw_col] <= kw_pats[4*wq +: 4];
        if (vw_en)
            for (wq = 0; wq < VW; wq = wq + 1)
                if (wq < N) begin
                    if (vw_mask[3]) w_mem[vw_step*NST + wq][3] <= vw_pats[4*wq + 3];
                    if (vw_mask[2]) w_mem[vw_step*NST + wq][2] <= vw_pats[4*wq + 2];
                    if (vw_mask[1]) w_mem[vw_step*NST + wq][1] <= vw_pats[4*wq + 1];
                    if (vw_mask[0]) w_mem[vw_step*NST + wq][0] <= vw_pats[4*wq + 0];
                end
        if (pw_en) begin
            zp_mem[pw_row] <= pw_zp;
            for (wq = 0; wq < PW_B; wq = wq + 1)
                if (wq < B) alpha_mem[pw_row*B + wq] <= pw_alpha[16*wq +: 16];
            for (pr = 1; pr < 4; pr = pr + 1)
                if (pw_row[1:0] + pr < 4) begin
                    zp_mem[pw_row + pr] <= 16'd0;
                    for (wq = 0; wq < PW_B; wq = wq + 1)
                        if (wq < B) alpha_mem[(pw_row + pr)*B + wq] <= 16'd0;
                end
        end
    end

    // ---------------- controller state ----------------
    localparam S_IDLE = 0, S_WLOAD = 1, S_WSTREAM = 2, S_WWAIT = 3,
               S_OCLR = 4, S_OSTREAM = 5, S_OWAIT = 6, S_OSEND = 7,
               S_VRUN = 8, S_VWAIT = 9, S_VPRE = 10;             // WS with overlapped folds
    reg [3:0]  state;
    reg        fsm_done, done_d;   // done comes 2 cycles after fsm_done (control register, last write)
    reg [15:0] k;          // cycle within the current state
    reg [15:0] ct, f, m;   // column tile, fold, token
    reg        mode;       // latched mode_ws
    reg        own;        // latched sets

    wire [15:0] CTW = (N + CN - 1) / CN;               // WS column tiles
    wire [15:0] F   = (NS + ROWS - 1) / ROWS;          // WS folds
    wire [15:0] CTV = (N + ROWS*CN - 1) / (ROWS*CN);   // OS-V column tiles
    wire [15:0] VP  = (M > ROWS) ? M : ROWS;           // cycles per overlapped fold
    localparam integer VPRE = (ROWS > COLS + 2) ? ROWS - COLS - 2 : 0;  // cycles the first weight load starts early
    wire        vlast = (f + 1 >= F) && (ct + 1 >= CTW);

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; fsm_done <= 0;
            k <= 0; ct <= 0; f <= 0; m <= 0; mode <= 0; own <= 0;
        end else begin
            fsm_done <= 0;
            case (state)
            S_IDLE: if (start) begin
                mode <= mode_ws; own <= sets; k <= 0; ct <= 0; f <= 0; m <= 0;
                state <= !mode_ws ? S_OCLR : (WS_OVERLAP == 0) ? S_WLOAD : (VPRE > 0) ? S_VPRE : S_VRUN;
            end
            // ---- WS: load weights, stream tokens, wait ----
            S_WLOAD:   if (k == ROWS - 1) begin k <= 0; state <= S_WSTREAM; end else k <= k + 1;
            S_WSTREAM: if (k == M + ROWS - 2) begin k <= 0; state <= S_WWAIT; end else k <= k + 1;
            S_WWAIT:   if (k == COLS + 8) begin
                k <= 0;
                if (f + 1 < F) begin f <= f + 1; state <= S_WLOAD; end
                else if (ct + 1 < CTW) begin f <= 0; ct <= ct + 1; state <= S_WLOAD; end
                else begin fsm_done <= 1; state <= S_IDLE; end
            end else k <= k + 1;
            // ---- WS with overlapped folds: k = cycle within row 0's fold ----
            S_VPRE: if (k == VPRE - 1) begin k <= 0; state <= S_VRUN; end else k <= k + 1;
            S_VRUN: if (k == VP - 1 || (vlast && k == M - 1)) begin
                k <= 0;
                if (f + 1 < F) f <= f + 1;
                else if (ct + 1 < CTW) begin f <= 0; ct <= ct + 1; end
                else state <= S_VWAIT;
            end else k <= k + 1;
            S_VWAIT:   if (k == ROWS + COLS + 7) begin
                k <= 0; fsm_done <= 1; state <= S_IDLE;
            end else k <= k + 1;
            // ---- OS-V: clear, stream steps, wait, send results ----
            S_OCLR:    begin k <= 0; state <= S_OSTREAM; end
            S_OSTREAM: if (k == NS - 1) begin k <= 0; state <= S_OWAIT; end else k <= k + 1;
            S_OWAIT:   if (k == COLS + 3) begin k <= 0; state <= S_OSEND; end else k <= k + 1;
            S_OSEND:   if (k == NRAC - 1) begin
                k <= 0;
                if (ct + 1 < CTV) begin ct <= ct + 1; state <= S_OCLR; end
                else if (m + 1 < M) begin ct <= 0; m <= m + 1; state <= S_OCLR; end
                else begin fsm_done <= 1; state <= S_IDLE; end
            end else k <= k + 1;
            endcase
        end
    end

    always @(posedge clk) begin
        done_d <= rst ? 1'b0 : fsm_done;
        done   <= rst ? 1'b0 : done_d;
        if (rst || done_d) busy <= 0;
        else if (state == S_IDLE && start) busy <= 1;
    end

    // ---------------- datapath control ----------------
    // All control signals are registered: set from the state in cycle t, seen by
    // the array in cycle t+1.
    reg  [ROWS*COLS-1:0]       pe_en;
    reg  [ROWS-1:0]            lgu_valid, lgu_first, ws_pass;
    reg  [64*ROWS-1:0]         lgu_a, lgu_alpha, lgu_zp;
    reg  [8*ROWS-1:0]          lgu_lsb;
    reg                        w_load, fifo_push, acc_clr, acc_cnt_rst, acc_first;
    reg                        out_en;
    reg  [7:0]                 out_sel;
    reg  [4*CN-1:0]            w_top;
    reg  [4*CN*ROWS-1:0]       fifo_din;
    reg  [AW-1:0]              acc_base, out_addr;

    // WS_OVERLAP control.
    // Tokens: row r repeats row 0's (token, fold, tile) sequence r cycles later,
    //   using the shift registers vv, vt, vf, vc.
    // Weights: a fold's weights are written one row per cycle, starting COLS + 2
    //   cycles after the previous fold started (all PEs of row 0 have swapped by
    //   then). The first load starts VPRE cycles before row 0's stream.
    reg              vv [0:ROWS-1];            // row r has a token in this cycle
    reg [15:0]       vt [0:ROWS-1], vf [0:ROWS-1], vc [0:ROWS-1];
    reg [COLS:0]     vld_d;                    // delayed "fold started" pulses
    reg              vl_on;                    // weight load running
    reg [15:0]       vl_r, vl_f, vl_ct;        // row, fold and column tile being loaded
    reg [ROWS-1:0]   w_row_we, lgu_fold, lgu_pass;
    wire             v0     = (state == S_VRUN) && (k < M);
    wire             vstart = (state == S_VRUN) && (k == 0);
    wire             vfirst = (k == 0) && (f == 0) && (ct == 0)
                              && (state == ((VPRE > 0) ? S_VPRE : S_VRUN));
    wire [15:0]      vn_f   = (vl_f + 1 < F) ? vl_f + 16'd1 : 16'd0;
    wire [15:0]      vn_ct  = (vl_f + 1 < F) ? vl_ct : vl_ct + 16'd1;
    integer vr;
    always @(posedge clk) if (WS_OVERLAP != 0) begin
        for (vr = 1; vr < ROWS; vr = vr + 1) begin
            vv[vr] <= rst ? 1'b0 : (vr == 1) ? v0 : vv[vr-1];
            vt[vr] <= (vr == 1) ? k : vt[vr-1];
            vf[vr] <= (vr == 1) ? f : vf[vr-1];
            vc[vr] <= (vr == 1) ? ct : vc[vr-1];
        end
        vld_d <= rst ? 0 : {vld_d[COLS-1:0], vstart};
        if (rst) begin vl_on <= 0; vl_r <= 0; vl_f <= 0; vl_ct <= 0; end
        else if (vfirst) begin vl_on <= (ROWS > 1); vl_r <= 1; vl_f <= 0; vl_ct <= 0; end
        else if (vld_d[COLS]) begin vl_on <= 1; vl_r <= 0; vl_f <= vn_f; vl_ct <= vn_ct; end
        else if (vl_on) begin
            if (vl_r == ROWS - 1) vl_on <= 0;
            vl_r <= vl_r + 1;
        end
    end

    integer r, c, j, q, s, g, i, tok, n, sk;     // sk = first row of the scale set in use
    always @(posedge clk) begin
        pe_en <= 0; lgu_valid <= 0; lgu_first <= 0; ws_pass <= 0;
        lgu_a <= 0; lgu_alpha <= 0; lgu_zp <= 0; lgu_lsb <= 0;
        w_load <= 0; fifo_push <= 0; acc_clr <= 0; out_en <= 0; out_sel <= 0; out_addr <= 0; acc_cnt_rst <= 0; acc_first <= 0;
        w_top <= 0; fifo_din <= 0; acc_base <= 0;
        w_row_we <= 0; lgu_fold <= 0; lgu_pass <= 0;
        if (mode && WS_OVERLAP != 0) begin
            pe_en <= {ROWS*COLS{1'b1}};      // tiles overlap in time, so no PE is gated
        end else if (mode) begin
            // WS: enable the columns that hold outputs; rows without a step pass
            for (r = 0; r < ROWS; r = r + 1) begin
                ws_pass[r] <= (f*ROWS + r >= NS);
                for (c = 0; c < COLS; c = c + 1)
                    pe_en[r*COLS + c] <= (ct*CN + c*NRAC < N);
            end
            acc_base <= ct * M;
            acc_first <= (f == 0);
        end else begin
            for (r = 0; r < ROWS; r = r + 1)
                for (c = 0; c < COLS; c = c + 1)
                    pe_en[r*COLS + c] <= (ct*ROWS*CN + r*CN + c*NRAC < N);
        end
        case (state)
        S_WLOAD: begin
            // weights shift down, so the bottom row's step goes in first
            w_load <= 1;
            acc_cnt_rst <= (k == 0);
            s = f*ROWS + (ROWS - 1 - k);
            for (q = 0; q < CN; q = q + 1) begin
                n = ct*CN + q;
                w_top[4*q +: 4] <= (s < NS && n < N) ? w_mem[s*NST + n] : 4'd0;
            end
        end
        S_WSTREAM: begin
            for (r = 0; r < ROWS; r = r + 1) begin
                tok = k - r;
                s   = f*ROWS + r;
                if (tok >= 0 && tok < M) begin
                    lgu_valid[r] <= 1;
                    if (INT_LUT != 0) lgu_lsb[8*r +: 8] <= lsb_mem[tok];
                    if (s < NS) begin
                        g = step_g[s]; i = step_i[s];
                        lgu_first[r] <= (i == 0);
                        sk = own ? ct*Kp : 0;
                        for (j = 0; j < 4; j = j + 1) begin
                            lgu_a[64*r + 16*j +: 16] <= act_mem[tok*Kp + 4*g + j];
                            lgu_alpha[64*r + 16*j +: 16] <= alpha_mem[(sk + 4*g + j)*B + i];
                            lgu_zp[64*r + 16*j +: 16] <= zp_mem[sk + 4*g + j];
                        end
                    end
                end
            end
        end
        S_OCLR: begin
            acc_clr <= 1;
        end
        S_OSTREAM: begin
            g = step_g[k]; i = step_i[k];
            for (r = 0; r < ROWS; r = r + 1)
                if (r == 0 || (own && (ct*ROWS + r)*CN < N)) begin
                    sk = own ? (ct*ROWS + r)*Kp : 0;
                    lgu_valid[r] <= 1;
                    lgu_first[r] <= (i == 0);
                    if (INT_LUT != 0) lgu_lsb[8*r +: 8] <= lsb_mem[m];
                    for (j = 0; j < 4; j = j + 1) begin
                        lgu_a[64*r + 16*j +: 16] <= act_mem[m*Kp + 4*g + j];
                        lgu_alpha[64*r + 16*j +: 16] <= alpha_mem[(sk + 4*g + j)*B + i];
                        lgu_zp[64*r + 16*j +: 16] <= zp_mem[sk + 4*g + j];
                    end
                end
            fifo_push <= 1;
            for (q = 0; q < ROWS*CN; q = q + 1) begin
                n = ct*ROWS*CN + q;
                fifo_din[4*q +: 4] <= (n < N) ? w_mem[k*NST + n] : 4'd0;
            end
        end
        S_OSEND: begin
            out_en   <= 1;
            out_sel  <= k[7:0];
            out_addr <= (m*CTV + ct) * NRAC + k;
        end
        default: ;
        endcase
        if (WS_OVERLAP != 0 && mode) begin
            acc_cnt_rst <= vfirst;
            if (vfirst || vl_on) begin
                r = vfirst ? 0 : vl_r;
                s = vfirst ? 0 : vl_f*ROWS + vl_r;
                w_row_we[r] <= (vfirst || vl_ct < CTW);
                for (q = 0; q < CN; q = q + 1) begin
                    n = (vfirst ? 0 : vl_ct*CN) + q;
                    w_top[4*q +: 4] <= (s < NS && n < N) ? w_mem[s*NST + n] : 4'd0;
                end
            end
            for (r = 0; r < ROWS; r = r + 1)
                if (r == 0 ? v0 : vv[r]) begin
                    tok = (r == 0) ? k : vt[r];
                    s   = ((r == 0) ? f : vf[r])*ROWS + r;
                    lgu_valid[r] <= 1;
                    lgu_fold[r]  <= (tok == 0);
                    lgu_pass[r]  <= (s >= NS);
                    if (INT_LUT != 0) lgu_lsb[8*r +: 8] <= lsb_mem[tok];
                    if (s < NS) begin
                        g = step_g[s]; i = step_i[s];
                        lgu_first[r] <= (i == 0);
                        sk = !own ? 0 : ((r == 0) ? ct : vc[r])*Kp;
                        for (j = 0; j < 4; j = j + 1) begin
                            lgu_a[64*r + 16*j +: 16] <= act_mem[tok*Kp + 4*g + j];
                            lgu_alpha[64*r + 16*j +: 16] <= alpha_mem[(sk + 4*g + j)*B + i];
                            lgu_zp[64*r + 16*j +: 16] <= zp_mem[sk + 4*g + j];
                        end
                    end
                end
        end
    end

    wire [32*ROWS*COLS-1:0] row_data;
    lut_array #(.ROWS(ROWS), .COLS(COLS), .NRAC(NRAC), .ACC_DEPTH(ACC_DEPTH), .AW(AW),
                .ALPHA_MB(ALPHA_MB), .INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV),
                .WS_OVERLAP(WS_OVERLAP)) u_array (
        .clk(clk), .rst(rst), .mode_ws(mode), .own_lgu(own), .pe_en(pe_en),
        .lgu_valid(lgu_valid), .lgu_first(lgu_first),
        .lgu_a(lgu_a), .lgu_alpha(lgu_alpha), .lgu_zp(lgu_zp), .lgu_lsb(lgu_lsb),
        .w_load(w_load), .w_top(w_top), .ws_pass(ws_pass),
        .w_row_we(w_row_we), .lgu_fold(lgu_fold), .lgu_pass(lgu_pass),
        .seq_on(mode && WS_OVERLAP != 0), .seq_m(M), .seq_f(F),
        .fifo_push(fifo_push), .fifo_din(fifo_din),
        .acc_clr(acc_clr), .out_en(out_en), .out_sel(out_sel), .row_data(row_data),
        .acc_cnt_rst(acc_cnt_rst), .acc_base(acc_base), .acc_first(acc_first),
        .rd_addr(rd_addr), .rd_data(rd_data));

    // ---------------- OS-V output buffer ----------------
    reg [32*ROWS*COLS-1:0] out_mem [0:ACC_DEPTH-1];
    always @(posedge clk) if (out_en) out_mem[out_addr] <= row_data;
    assign rd_row = out_mem[rd_addr];
endmodule
`default_nettype wire
