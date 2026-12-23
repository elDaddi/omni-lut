// LUT GEMM core: buffers + dataflow controller + lut_array.
//
//   out[m, n] = sum_k a[m, k] W[k, n],   W as binary-coding bit-planes
//
// Buffers (filled by the host / testbench before start; same layout as the
// golden-model test vectors, see hardware/scripts/export_test_vectors.py):
//   act_mem   [m*Kp + k]      FP16 activations (padded, AS-Bit packed K)
//   alpha_mem [k*B + i]       FP16 scaling factor of row k, bit-plane i
//   zp_mem    [k]             FP16 zero point of row k
//   With sets = 1 (4-bit weights) every block of CN = COLS*NRAC outputs has its own
//   alpha and zp: set e = n / CN is stored at alpha_mem[(e*Kp + k)*B + i] and
//   zp_mem[e*Kp + k]. In WS a column tile is one set. In OS-V an array row is one
//   set, so row r builds its own LUTs in LGU r. With sets = 0 (Q·Kᵀ, P·V) all
//   outputs share set 0 and OS-V uses LGU 0 alone.
//   step_mem  [s]             {group, plane} of LUT step s (skipped steps omitted)
//   w_mem     [s*NST + n]     4-bit sign pattern s0s1s2s3 of column n at step s
//                             (NST = columns reserved per step: N, or the maximum
//                             number of tokens for a Key cache that still grows)
// The KV-cache write path (kv_writer, C3b) fills w_mem, alpha_mem and zp_mem
// through the write ports below (one write per port per cycle; w_mem is
// modelled as banked so that a whole column or a row segment goes in at once):
//   kw_en   Key column write:  w_mem[s*NST + kw_col] <= kw_pats[4s +: 4], all s < NS
//   vw_en   Value row write:   w_mem[vw_step*NST + q] <= vw_pats[4q +: 4], all q < VW,
//           only the pattern bits with vw_mask = 1 (bit 3 = first token of the group)
//   pw_en   per-row params:    zp_mem[pw_row] <= pw_zp; alpha_mem[pw_row*B + i] <= pw_alpha[16i +: 16], i < B;
//           the rows after pw_row in its group of 4 are set to 0 (padding until their token comes)
// WS results land in the accumulator (read port rd_addr / rd_data):
//   word ct*M + m                holds out[m, ct*CN + q] in lane q
// OS-V results land in the output buffer (rd_addr / rd_row), written by the row lines:
//   word (m*CTV + ct)*NRAC + j   holds out[m, (ct*ROWS + r)*CN + c*NRAC + j] in lane r*COLS + c
//   with CN = COLS*NRAC, CTV = ceil(N / (ROWS*CN)).
//
// mode_ws = 1, WS (prefill): for every column tile ct (CN outputs) and fold f
// (ROWS steps): load the fold's weights (ROWS cycles), stream the M tokens
// (M + ROWS - 1 cycles, row r one cycle behind row r-1), wait for the last
// partial sums to reach the accumulator. Fold f = 0 stores, later folds add.
// mode_ws = 0, OS-V (decode): for every token m and column tile ct
// (ROWS*CN outputs): clear the partial sums, stream the NS steps through
// LGU 0 (one per cycle) and the row FIFOs, wait for the last column, send the
// results out on the row lines (NRAC cycles).
//
// WS_OVERLAP = 1 (off by default) lets the WS folds overlap: the PEs hold the
// next fold's weights in a second register, written one row per cycle over a
// column bus while the current fold streams; the swap travels with the first
// LUT of the new fold. A new fold then starts every max(M, ROWS) cycles. This
// is the simulator's fold_pipelining. OS-V is unchanged.
//
// Cycles from start to done (checked by hardware/scripts/run_latency_check.py,
// same formulas in hardware/sim/rtl_timing.py):
//   WS                 CTW*F*(2*ROWS + M + COLS + 8) + 3
//   WS, WS_OVERLAP     (CTW*F - 1)*max(M, ROWS) + M + 2*ROWS + 9      (ROWS > COLS + 2)
//   OS-V               M*CTV*(NS + NRAC + COLS + 5) + 3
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
    parameter KW_STEPS = 160,     // steps per Key column write (max NS of a Key GEMM: D/4 groups x 5 planes)
    parameter VW = 128,           // columns per Value row write (head dim)
    parameter PW_B = 5,           // alphas per parameter write
    parameter ALPHA_MB = 10,      // E10 mantissa-limited scale multipliers (10 = off), see lgu.v
    parameter INT_LUT = 0,        // E4 integer LUT entries + integer RACs (0 = off): rd_data / rd_row
                                  // words are then AB-bit integers (x 2^lsb_mem[m]), see lut_array.v
    parameter EB = 16,
    parameter AB = 32,
    parameter PREINV = 0,         // E4 pre-inverted half-LUT index: w_mem holds fixed.preinv_pattern codes
    parameter LSB_D = 1024,       // E4: lsb_mem depth (activation rows; one grid for all scale sets)
    parameter WS_OVERLAP = 0      // overlapped WS folds (0 = off)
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
    // KV-cache write ports (idle when not used)
    input  wire                      kw_en,
    input  wire [15:0]               kw_col,
    input  wire [4*KW_STEPS-1:0]     kw_pats,
    input  wire                      vw_en,
    input  wire [15:0]               vw_step,
    input  wire [4*VW-1:0]           vw_pats,
    input  wire [3:0]                vw_mask,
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
    reg [7:0]  lsb_mem   [0:LSB_D-1];   // E4: grid exponent of activation row m (fixed.choose_lsb)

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
               S_VRUN = 8, S_VWAIT = 9, S_VPRE = 10;             // WS_OVERLAP
    reg [3:0]  state;
    reg        fsm_done, done_d;   // done = fsm_done + 2 cycles (control register + last write)
    reg [15:0] k;          // cycle within a phase
    reg [15:0] ct, f, m;   // column tile, fold, token
    reg        mode;       // latched mode_ws
    reg        own;        // latched sets

    wire [15:0] CTW = (N + CN - 1) / CN;               // WS column tiles
    wire [15:0] F   = (NS + ROWS - 1) / ROWS;          // WS folds
    wire [15:0] CTV = (N + ROWS*CN - 1) / (ROWS*CN);   // OS-V column tiles
    wire [15:0] VP  = (M > ROWS) ? M : ROWS;           // WS_OVERLAP: cycles per fold
    localparam integer VPRE = (ROWS > COLS + 2) ? ROWS - COLS - 2 : 0;  // first load's head start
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
            // ---- WS ----
            S_WLOAD:   if (k == ROWS - 1) begin k <= 0; state <= S_WSTREAM; end else k <= k + 1;
            S_WSTREAM: if (k == M + ROWS - 2) begin k <= 0; state <= S_WWAIT; end else k <= k + 1;
            S_WWAIT:   if (k == COLS + 8) begin
                k <= 0;
                if (f + 1 < F) begin f <= f + 1; state <= S_WLOAD; end
                else if (ct + 1 < CTW) begin f <= 0; ct <= ct + 1; state <= S_WLOAD; end
                else begin fsm_done <= 1; state <= S_IDLE; end
            end else k <= k + 1;
            // ---- WS, overlapped folds: k = cycle within row 0's fold ----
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
            // ---- OS-V ----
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
    // Registered: computed from the state in cycle t, seen by the array in
    // t+1. Every control signal gets the same delay, so the relative timing
    // above is unchanged. (Registered also keeps the simulator from making the
    // logic sensitive to every word of the big buffers.)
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

    // WS_OVERLAP control. Row r repeats row 0's (token, fold) sequence r cycles
    // later (vt / vf / vc / vv shift registers). Weight loads: fold x of the run is
    // written one row per cycle, starting COLS + 2 cycles after the fold before
    // it started, when row 0 has swapped in all columns. The first load keeps the
    // same distance to its fold and so starts VPRE cycles before row 0's stream.
    reg              vv [0:ROWS-1];
    reg [15:0]       vt [0:ROWS-1], vf [0:ROWS-1], vc [0:ROWS-1];
    reg [COLS:0]     vld_d;                    // delayed "fold started" pulses
    reg              vl_on;                    // weight load running
    reg [15:0]       vl_r, vl_f, vl_ct;        // ... row, fold, column tile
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
            pe_en <= {ROWS*COLS{1'b1}};      // tiles overlap in time: no column gating
        end else if (mode) begin
            // WS: columns of this tile that hold outputs; rows without a step pass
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
            // row r ends up with step f*ROWS + r: feed row ROWS-1's weights first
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

    // ---------------- OS-V output buffer, filled by the row output lines ----------------
    reg [32*ROWS*COLS-1:0] out_mem [0:ACC_DEPTH-1];
    always @(posedge clk) if (out_en) out_mem[out_addr] <= row_data;
    assign rd_row = out_mem[rd_addr];
endmodule
`default_nettype wire
