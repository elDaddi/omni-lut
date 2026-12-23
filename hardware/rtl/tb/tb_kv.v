// End to end (C3b): K and V tokens -> BQU -> kv_writer -> lut_core buffers,
// then Q·Kᵀ and P·V on the array, in OS-V and in WS, every output checked
// against the golden model (hardware/scripts/export_kv_vectors.py).
// The cache grows as in real use: T0 prompt tokens in one pass, then one token
// at a time up to T (decode). After every pass the attention products over all
// tokens so far are computed and checked in OS-V (after the first and last pass
// also in WS), also when the last group of 4 value tokens is not full.
// The buffers start as X, so a pattern bit, zp or alpha that was never written
// shows up as a mismatch. +steps=<n> stops after n decode steps.
//   vvp tb_kv +dir=results/test_vectors/kv/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_kv;
    parameter ROWS = 32, COLS = 4, NRAC = 32;
    parameter D = 128, BMAX = 5;
    localparam KW_STEPS = D/4*BMAX;
    localparam CN = COLS * NRAC;
    localparam MAXW = 1 << 16;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    // ---------------- BQU ----------------
    reg                  b_valid = 0, b_path = 0;
    reg  [2:0]           b_bits = 0;
    reg  [16*D-1:0]      b_x = 0;
    reg  [16*D-1:0]      kzp [0:0];
    reg  [16*D*BMAX-1:0] kal [0:0];
    wire                 q_valid;
    wire [D*BMAX-1:0]    q_signs;
    wire [15:0]          q_zp;
    wire [16*BMAX-1:0]   q_alpha;
    bqu #(.D(D), .BMAX(BMAX)) u_bqu (
        .clk(clk), .rst(rst), .in_valid(b_valid), .in_path(b_path), .in_bits(b_bits),
        .in_set(5'd0), .in_x(b_x), .key_req(), .key_set(), .key_zp(kzp[0]), .key_alpha(kal[0]),
        .out_valid(q_valid), .out_signs(q_signs), .out_zp(q_zp), .out_alpha(q_alpha));

    // ---------------- writer ----------------
    reg         tok_rst = 0, w_path = 0;
    reg  [15:0] k_ns = 0, tok_start = 0, tok_end = 0;
    reg  [2:0]  v_bits = 0;
    wire        kw_en, vw_en, pw_en, w_busy;
    wire [3:0]  vw_mask;
    wire [15:0] kw_col, vw_step, pw_row, pw_zp;
    wire [4*KW_STEPS-1:0] kw_pats;
    wire [4*D-1:0]     vw_pats;
    wire [16*BMAX-1:0] pw_alpha;
    kv_writer #(.D(D), .BMAX(BMAX), .KW_STEPS(KW_STEPS)) u_wr (
        .clk(clk), .rst(rst), .tok_rst(tok_rst), .tok_start(tok_start), .tok_end(tok_end), .busy(w_busy),
        .path(w_path), .k_ns(k_ns), .v_bits(v_bits),
        .in_valid(q_valid), .in_signs(q_signs), .in_zp(q_zp), .in_alpha(q_alpha),
        .kw_en(kw_en), .kw_col(kw_col), .kw_pats(kw_pats),
        .vw_en(vw_en), .vw_step(vw_step), .vw_pats(vw_pats), .vw_mask(vw_mask),
        .pw_en(pw_en), .pw_row(pw_row), .pw_zp(pw_zp), .pw_alpha(pw_alpha));

    // ---------------- core ----------------
    reg         start = 0, mode_ws = 0;
    reg  [15:0] M, Kp, N, B, NS, NST;
    wire        busy, done;
    reg  [15:0] rd_addr = 0;
    wire [32*CN-1:0] rd_data;
    wire [32*ROWS*COLS-1:0] rd_row;
    lut_core #(.ROWS(ROWS), .COLS(COLS), .NRAC(NRAC), .KW_STEPS(KW_STEPS), .VW(D), .PW_B(BMAX)) dut (
        .clk(clk), .rst(rst), .start(start), .mode_ws(mode_ws),
        .M(M), .Kp(Kp), .N(N), .B(B), .NS(NS), .NST(NST), .sets(1'b0), .busy(busy), .done(done),
        .rd_addr(rd_addr), .rd_data(rd_data), .rd_row(rd_row),
        .kw_en(kw_en), .kw_col(kw_col), .kw_pats(kw_pats),
        .vw_en(vw_en), .vw_step(vw_step), .vw_pats(vw_pats), .vw_mask(vw_mask),
        .pw_en(pw_en), .pw_row(pw_row), .pw_zp(pw_zp), .pw_alpha(pw_alpha));

    // ---------------- data ----------------
    reg [16*D-1:0] tok_m [0:1023];
    reg [31:0]     out_m [0:MAXW-1];
    reg [8*512-1:0] dir, sub, f;
    integer fd, rc, s, sg, si, NG, T, DD, BB, VB, MM, m, n, ct, r, lane, word, errors, total, cycles, CTV, pm, T0, T1, steps, t0, t;
    reg [31:0] got;

    task load_gemm(input [8*512-1:0] d, input integer which);   // which: 0 = qk, 1 = pv
        begin
            $sformat(f, "%0s/dims.txt", d);
            fd = $fopen(f, "r");
            rc = $fscanf(fd, "%d %d %d %d %d %d", M, Kp, N, B, NS, NG);
            $fclose(fd);
            $sformat(f, "%0s/steps.txt", d);
            fd = $fopen(f, "r");
            for (s = 0; s < NS; s = s + 1) begin
                rc = $fscanf(fd, "%d %d", sg, si);
                dut.step_g[s] = sg;  dut.step_i[s] = si;
                u_wr.kstep_g[s] = sg; u_wr.kstep_i[s] = si;
            end
            $fclose(fd);
            $sformat(f, "%0s/a.hex", d); $readmemh(f, dut.act_mem, 0, M*Kp-1);
            if (which == 0) begin            // Key calibration constants (packed rows)
                $sformat(f, "%0s/alpha.hex", d); $readmemh(f, dut.alpha_mem, 0, Kp*B-1);
                $sformat(f, "%0s/zp.hex", d);    $readmemh(f, dut.zp_mem, 0, Kp-1);
            end
        end
    endtask

    // one pass: tokens first .. last through the BQU into the cache
    task feed_tokens(input integer path, input integer bits, input integer first, input integer last);
        begin
            @(posedge clk);
            tok_rst <= 1; w_path <= path; k_ns <= NS; v_bits <= bits; tok_start <= first; tok_end <= last;
            @(posedge clk);
            tok_rst <= 0;
            for (t = first; t <= last; t = t + 1) begin
                b_valid <= 1; b_path <= path; b_bits <= bits; b_x <= tok_m[t];
                @(posedge clk);
            end
            b_valid <= 0;
            repeat ($clog2(D) + BMAX + 6) @(posedge clk);
            while (w_busy) @(posedge clk);
            repeat (2) @(posedge clk);
        end
    endtask

    task run_check(input [8*512-1:0] d, input integer ws, input [8*64-1:0] what);
        begin
            mode_ws = ws;
            if (ws) $sformat(f, "%0s/out_ws_r%0d.hex", d, ROWS);
            else    $sformat(f, "%0s/out.hex", d);
            $readmemh(f, out_m, 0, M*N-1);
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0;
            cycles = 1;
            while (!done) begin @(posedge clk); cycles = cycles + 1; end
            CTV = (N + ROWS*CN - 1) / (ROWS*CN);
            for (m = 0; m < M; m = m + 1)
                for (n = 0; n < N; n = n + 1) begin
                    if (ws) begin ct = n / CN; lane = n % CN; word = ct*M + m; end
                    else begin
                        ct = n / (ROWS*CN); r = (n % (ROWS*CN)) / CN;
                        word = (m*CTV + ct)*NRAC + n % NRAC;
                        lane = r*COLS + (n % CN) / NRAC;
                    end
                    rd_addr = word;
                    #1;
                    got = ws ? rd_data[32*lane +: 32] : rd_row[32*lane +: 32];
                    total = total + 1;
                    if (got !== out_m[m*N + n]) begin
                        errors = errors + 1;
                        if (errors <= 10)
                            $display("MISMATCH %0s %0s m=%0d n=%0d: got %h want %h",
                                     what, ws ? "WS" : "OS-V", m, n, got, out_m[m*N + n]);
                    end
                end
            $display("  %0s %0s, %0d tokens in the cache: %0d cycles", what, ws ? "WS" : "OS-V", t0, cycles);
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        $sformat(f, "%0s/dims.txt", dir);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        rc = $fscanf(fd, "%d %d %d %d %d %d", T, DD, BB, VB, MM, T0);
        $fclose(fd);
        if (DD != D || BB != BMAX) begin $display("FAIL: case D=%0d, tb D=%0d", DD, D); $finish; end
        $sformat(f, "%0s/key_zp.hex", dir);    $readmemh(f, kzp);
        $sformat(f, "%0s/key_alpha.hex", dir); $readmemh(f, kal);
        $sformat(f, "%0s/perm.txt", dir);
        fd = $fopen(f, "r");
        for (s = 0; s < D; s = s + 1) begin rc = $fscanf(fd, "%d", pm); u_wr.perm[s] = pm; end
        $fclose(fd);
        T1 = T;
        if ($value$plusargs("steps=%d", steps) && T0 + steps < T) T1 = T0 + steps;
        errors = 0; total = 0;
        repeat (3) @(posedge clk);
        rst <= 0;

        // ---- Keys: quantize into the Key cache, then Q·Kᵀ. Token t is column t, so
        //      each step keeps room for all T tokens (stride NST = T) ----
        $sformat(f, "%0s/k.hex", dir); $readmemh(f, tok_m, 0, T-1);
        for (t0 = T0; t0 <= T1; t0 = t0 + 1) begin
            $sformat(sub, "%0s/qk_%0d", dir, t0);
            load_gemm(sub, 0);
            NST = T;
            feed_tokens(1, 0, (t0 == T0) ? 0 : t0 - 1, t0 - 1);
            run_check(sub, 0, "QK");
            if (t0 == T0 || t0 == T1) run_check(sub, 1, "QK");
        end

        // ---- Values: quantize into the Value cache, then P·V. Token t is row t ----
        for (s = 0; s < T*D*BMAX; s = s + 1) dut.w_mem[s] = 4'bx;
        for (s = 0; s < T + 4; s = s + 1) dut.zp_mem[s] = 16'bx;
        for (s = 0; s < (T + 4)*BMAX; s = s + 1) dut.alpha_mem[s] = 16'bx;
        $sformat(f, "%0s/v.hex", dir); $readmemh(f, tok_m, 0, T-1);
        for (t0 = T0; t0 <= T1; t0 = t0 + 1) begin
            $sformat(sub, "%0s/pv_%0d", dir, t0);
            load_gemm(sub, 1);
            NST = N;
            feed_tokens(0, VB, (t0 == T0) ? 0 : t0 - 1, t0 - 1);
            run_check(sub, 0, "PV");
            if (t0 == T0 || t0 == T1) run_check(sub, 1, "PV");
        end

        if (errors == 0) $display("PASS kv %0s: BQU -> cache -> QK and PV, %0d outputs (OS-V + WS)", dir, total);
        else             $display("FAIL kv %0s: %0d of %0d outputs wrong", dir, errors, total);
        $finish;
    end
endmodule
`default_nettype wire
