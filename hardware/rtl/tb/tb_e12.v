// E1 / E2 decode hardware end to end against the golden model
// (software/omnilut/lut/golden_model/elastic_hw.py, vectors from
// hardware/scripts/export_e12_vectors.py), one query, one head:
//   1. Q·Kᵀ MAIN pass (old tokens) and RING pass (sink + recent tokens, per-lane
//      plane enables) on lut_core (E12 = 1, OS-V): every segment sum of every
//      lane, and the bound unit's U table
//   2. skip unit fed with the segment sums the core produced: maxima, thresholds,
//      every token's keep bit and score
//   3. address generator: main / ring lane lists, the P·V row list (kept tokens
//      only), the tier classifier on every position
//   4. P·V on lut_core with the value ladder (exponent-shifted extension alphas,
//      per-row plane counts) on the kept rows: every output
//   vvp tb_e12 +dir=results/test_vectors/e12/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_e12;
    parameter ROWS = 4, COLS = 2, NRAC = 8;
    localparam CN = COLS * NRAC;
    localparam TILE = ROWS * CN;
    localparam NT = 4, PMAX = 10, J = 4, NSEG = 5;
    localparam MAXW = 1 << 16;

    reg clk = 0, rst = 1, start = 0;
    always #5 clk = ~clk;
    reg  [15:0] M = 1, Kp, N, B, NS;
    wire busy, done;
    reg  [15:0] rd_addr = 0;
    wire [32*CN-1:0] rd_data;
    wire [32*ROWS*COLS-1:0] rd_row;
    lut_core #(.ROWS(ROWS), .COLS(COLS), .NRAC(NRAC), .E12(1), .NT(NT), .PMAX(PMAX)) dut (
        .clk(clk), .rst(rst), .start(start), .mode_ws(1'b0),
        .M(M), .Kp(Kp), .N(N), .B(B), .NS(NS), .NST(N), .sets(1'b0), .busy(busy), .done(done),
        .rd_addr(rd_addr), .rd_data(rd_data), .rd_row(rd_row),
        .kw_en(1'b0), .kw_col(16'd0), .kw_pats({4*160{1'b0}}),
        .vw_en(1'b0), .vw_step(16'd0), .vw_pats({4*128{1'b0}}), .vw_mask(4'd0),
        .pw_en(1'b0), .pw_row(16'd0), .pw_zp(16'd0), .pw_alpha(80'd0));

    // skip unit
    reg         sk_clr = 0, sk_phase = 0, sk_valid = 0, sk_thr = 0;
    reg  [2:0]  sk_slot = 0;
    reg  [32*NSEG-1:0] sk_segs = 0;
    reg  [31:0] tau = 0;
    reg         cfg_we = 0;
    reg  [2:0]  cfg_slot = 0, cfg_L = 0, cfg_jt = 0, cfg_nj = 0;
    reg  [3*J-1:0]  cfg_lmap = 0;
    reg  [32*J-1:0] cfg_u = 0;
    wire        sk_ov, sk_keep;
    wire [31:0] sk_score;
    wire [32*J-1:0] sk_m, sk_th;
    e2_skip #(.J(J), .NSEG(NSEG), .NSLOT(8)) sk (
        .clk(clk), .rst(rst), .clr(sk_clr), .phase(sk_phase), .in_valid(sk_valid),
        .in_slot(sk_slot), .in_segs(sk_segs), .thr_go(sk_thr), .tau(tau),
        .cfg_we(cfg_we), .cfg_slot(cfg_slot), .cfg_L(cfg_L), .cfg_jt(cfg_jt), .cfg_lmap(cfg_lmap),
        .cfg_u(cfg_u), .cfg_nj(cfg_nj),
        .out_valid(sk_ov), .out_keep(sk_keep), .out_score(sk_score), .m_flat(sk_m), .th_flat(sk_th));

    // address generator
    reg         wk_start = 0;
    reg  [1:0]  wk_mode = 0, nrec = 0;
    reg  [15:0] wT = 0, wS = 0, cls_pos = 0;
    reg  [47:0] wW = 0;
    reg  [14:0] word_ord = 0;
    reg  [2:0]  nord = 0;
    wire [2:0]  cls_tier, wk_tier;
    wire        wk_ov, wk_done;
    wire [15:0] wk_pos;
    e12_walk #(.TMAX(4096)) wk (
        .clk(clk), .rst(rst), .start(wk_start), .mode(wk_mode), .T(wT), .S(wS), .nrec(nrec),
        .W(wW), .ord(word_ord), .nord(nord), .cls_pos(cls_pos), .cls_tier(cls_tier),
        .out_valid(wk_ov), .out_pos(wk_pos), .out_tier(wk_tier), .done(wk_done));

    reg [31:0] exp32 [0:MAXW-1];
    reg [31:0] segbuf [0:1][0:MAXW-1];
    integer    pN [0:1], pNSEG [0:1];
    reg [8*512-1:0] dir, f;
    integer fd, rc, s, g, i, e, se, t, n, l, ct, r, lane, word, errors, total, cycles, bdone;
    integer Kq, Nq, Wq, NSq, NSEGq, nj, nslot, ntok, p, li, sl, kp, a0, a1, a2, a3, jj, vbq, cnt, T;
    reg [31:0] got, sc, u0, u1, u2, u3, mh, th;
    integer x0, x1, x2, x3, x4, x5, x6, x7, x8, x9;
    integer tp [0:4095], tl [0:4095], ts [0:4095], tk [0:4095];
    reg [31:0] tsc [0:4095];
    integer lst_p [0:4095], lst_t [0:4095], nl, k;
    reg [8*16-1:0] pre;

    always @(posedge clk) if (dut.bound_done) bdone = 1;

    task run_core;
        begin
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0;
            cycles = 1;
            while (!done) begin @(posedge clk); cycles = cycles + 1; end
        end
    endtask

    task qk_pass(input integer pi);
        begin
            pre = pi ? "ring_" : "main_";
            $sformat(f, "%0s/%0sdims.txt", dir, pre); fd = $fopen(f, "r");
            if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
            rc = $fscanf(fd, "%d %d %d %d %d", Kq, Nq, Wq, NSq, NSEGq); $fclose(fd);
            Kp = Kq; N = Nq; B = Wq; NS = NSq;
            pN[pi] = Nq; pNSEG[pi] = NSEGq;
            $sformat(f, "%0s/%0sa.hex", dir, pre);      $readmemh(f, dut.act_mem, 0, Kq-1);
            $sformat(f, "%0s/%0salpha.hex", dir, pre);  $readmemh(f, dut.alpha_mem, 0, Kq*Wq-1);
            $sformat(f, "%0s/%0szp.hex", dir, pre);     $readmemh(f, dut.zp_mem, 0, Kq-1);
            $sformat(f, "%0s/%0ssigns.hex", dir, pre);  $readmemh(f, dut.w_mem, 0, NSq*Nq-1);
            $sformat(f, "%0s/%0ssteps.txt", dir, pre);  fd = $fopen(f, "r");
            for (s = 0; s < NSq; s = s + 1) begin
                rc = $fscanf(fd, "%d %d %d %d", g, i, e, se);
                dut.step_g[s] = g; dut.step_i[s] = i; dut.step_e[s] = e; dut.step_seg[s] = se;
            end
            $fclose(fd);
            $sformat(f, "%0s/%0stiercum.txt", dir, pre); fd = $fopen(f, "r");
            for (s = 0; s <= NT; s = s + 1) begin rc = $fscanf(fd, "%d", e); dut.tier_cum[s] = e; end
            $fclose(fd);
            dut.nseg = NSEGq; dut.bound_en = 1; dut.vext = 0; dut.vb = 0;
            bdone = 0;
            run_core;
            for (s = 0; s < 40 && !bdone; s = s + 1) @(posedge clk);
            if (!bdone) begin errors = errors + 1; $display("MISMATCH %0s: bound unit not done", pre); end
            // every segment of every lane
            $sformat(f, "%0s/%0ssegs.hex", dir, pre); $readmemh(f, exp32, 0, NSEGq*Nq-1);
            for (l = 0; l < NSEGq; l = l + 1)
                for (n = 0; n < Nq; n = n + 1) begin
                    // OS-V output word ((ct*nseg + seg)*NRAC + j), lane = PE (n % TILE) / NRAC
                    ct = n / TILE; lane = (n % TILE) / NRAC; r = n % NRAC;
                    rd_addr = (ct*NSEGq + l)*NRAC + r;
                    #1;
                    got = rd_row[32*lane +: 32];
                    segbuf[pi][l*Nq + n] = got;
                    total = total + 1;
                    if (got !== exp32[l*Nq + n]) begin
                        errors = errors + 1;
                        if (errors <= 10) $display("MISMATCH %0sseg %0d lane %0d: got %h want %h", pre, l, n, got, exp32[l*Nq + n]);
                    end
                end
            // bound table
            $sformat(f, "%0s/%0su.hex", dir, pre); $readmemh(f, exp32, 0, NT*PMAX-1);
            for (t = 0; t < NT*PMAX; t = t + 1) begin
                got = dut.u_flat[32*t +: 32];
                total = total + 1;
                if (got !== exp32[t]) begin
                    errors = errors + 1;
                    if (errors <= 10) $display("MISMATCH %0sU[%0d][%0d]: got %h want %h", pre, t / PMAX, t % PMAX, got, exp32[t]);
                end
            end
            $display("  %0spass: N=%0d steps=%0d segments=%0d, %0d cycles", pre, Nq, NSq, NSEGq, cycles);
        end
    endtask

    task feed_tokens(input integer ph);
        begin
            sk_phase <= ph;
            for (t = 0; t < ntok; t = t + 1) begin
                @(posedge clk);
                sk_valid <= 1; sk_slot <= ts[t];
                for (l = 0; l < NSEG; l = l + 1)
                    sk_segs[32*l +: 32] <= (l < pNSEG[tp[t]]) ? segbuf[tp[t]][l*pN[tp[t]] + tl[t]] : 32'd0;
            end
            @(posedge clk); sk_valid <= 0;
            repeat (2) @(posedge clk);          // >= 2 cycles before thr_go (skip unit is pipelined)
        end
    endtask

    integer nout;
    always @(posedge clk) if (sk_ov) begin
        total = total + 1;
        if (sk_keep !== tk[nout][0] || sk_score !== tsc[nout]) begin
            errors = errors + 1;
            if (errors <= 10) $display("MISMATCH skip token %0d: keep %0d/%0d score %h/%h", nout, sk_keep, tk[nout], sk_score, tsc[nout]);
        end
        nout = nout + 1;
    end

    task walk(input integer md, input [8*16-1:0] fname);
        begin
            $sformat(f, "%0s/%0s", dir, fname); fd = $fopen(f, "r");
            nl = 0;
            rc = $fscanf(fd, "%d %d", a0, a1);
            while (rc == 2) begin lst_p[nl] = a0; lst_t[nl] = a1; nl = nl + 1; rc = $fscanf(fd, "%d %d", a0, a1); end
            $fclose(fd);
            k = 0;
            @(posedge clk); wk_mode <= md; wk_start <= 1;
            @(posedge clk); wk_start <= 0;
            while (!wk_done) begin
                @(posedge clk);
                if (wk_ov) begin
                    total = total + 1;
                    if (k >= nl || wk_pos !== lst_p[k] || wk_tier !== lst_t[k]) begin
                        errors = errors + 1;
                        if (errors <= 10) $display("MISMATCH walk mode %0d item %0d: got %0d/%0d", md, k, wk_pos, wk_tier);
                    end
                    k = k + 1;
                end
            end
            if (k != nl) begin errors = errors + 1; $display("MISMATCH walk mode %0d: %0d items, want %0d", md, k, nl); end
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        errors = 0; total = 0; nout = 0;
        repeat (3) @(posedge clk);
        rst <= 0;
        @(posedge clk);
        // ---------------- 1. Q·Kᵀ passes ----------------
        qk_pass(0);
        qk_pass(1);
        // ---------------- 2. skip unit ----------------
        $sformat(f, "%0s/skip_cfg.txt", dir); fd = $fopen(f, "r");
        rc = $fscanf(fd, "%d %h", nj, tau); $fclose(fd);
        $sformat(f, "%0s/skip_slots.txt", dir); fd = $fopen(f, "r");
        nslot = 0;
        rc = $fscanf(fd, "%d %d %d %d %d %d %h %h %h %h", a0, a1, x0, x1, x2, x3, u0, u1, u2, u3);
        while (rc == 10) begin
            @(posedge clk);
            cfg_we <= 1; cfg_slot <= nslot; cfg_nj <= nj; cfg_L <= a0; cfg_jt <= a1;
            cfg_lmap <= {x3[2:0], x2[2:0], x1[2:0], x0[2:0]};
            cfg_u <= {u3, u2, u1, u0};
            nslot = nslot + 1;
            rc = $fscanf(fd, "%d %d %d %d %d %d %h %h %h %h", a0, a1, x0, x1, x2, x3, u0, u1, u2, u3);
        end
        @(posedge clk); cfg_we <= 0;
        $fclose(fd);
        $sformat(f, "%0s/skip_tokens.txt", dir); fd = $fopen(f, "r");
        ntok = 0;
        rc = $fscanf(fd, "%d %d %d %d %h", p, li, sl, kp, sc);
        while (rc == 5) begin
            tp[ntok] = p; tl[ntok] = li; ts[ntok] = sl; tk[ntok] = kp; tsc[ntok] = sc;
            ntok = ntok + 1;
            rc = $fscanf(fd, "%d %d %d %d %h", p, li, sl, kp, sc);
        end
        $fclose(fd);
        T = ntok;
        @(posedge clk); sk_clr <= 1; @(posedge clk); sk_clr <= 0;
        feed_tokens(0);
        @(posedge clk); sk_thr <= 1; @(posedge clk); sk_thr <= 0;
        repeat (8) @(posedge clk);              // th through the pipeline
        $sformat(f, "%0s/skip_mth.txt", dir); fd = $fopen(f, "r");
        for (jj = 0; jj < nj; jj = jj + 1) begin
            rc = $fscanf(fd, "%h %h", mh, th);
            total = total + 2;
            if (sk_m[32*jj +: 32] !== mh || sk_th[32*jj +: 32] !== th) begin
                errors = errors + 1;
                $display("MISMATCH skip tap %0d: M %h/%h th %h/%h", jj, sk_m[32*jj +: 32], mh, sk_th[32*jj +: 32], th);
            end
        end
        $fclose(fd);
        feed_tokens(1);
        repeat (8) @(posedge clk);              // last outputs through the pipeline
        if (nout != ntok) begin errors = errors + 1; $display("MISMATCH skip: %0d outputs, want %0d", nout, ntok); end
        cnt = 0;
        for (t = 0; t < ntok; t = t + 1) cnt = cnt + tk[t];
        $display("  skip unit: %0d tokens, %0d kept, %0d value rows skipped", ntok, cnt, ntok - cnt);
        // ---------------- 3. address generator ----------------
        $sformat(f, "%0s/walk_cfg.txt", dir); fd = $fopen(f, "r");
        rc = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d %d %d", x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, a0, a1);
        $fclose(fd);
        wT = x0; wS = x1; nrec = x2; wW = {x5[15:0], x4[15:0], x3[15:0]};
        nord = x6; word_ord = {a1[2:0], a0[2:0], x9[2:0], x8[2:0], x7[2:0]};
        $sformat(f, "%0s/keep.txt", dir); $readmemb(f, wk.keep_mem, 0, T-1);
        $sformat(f, "%0s/cls.txt", dir); fd = $fopen(f, "r");
        for (t = 0; t < T; t = t + 1) begin
            rc = $fscanf(fd, "%d", a0);
            cls_pos = t; #1;
            total = total + 1;
            if (cls_tier !== a0) begin errors = errors + 1; if (errors <= 10) $display("MISMATCH classifier pos %0d: %0d want %0d", t, cls_tier, a0); end
        end
        $fclose(fd);
        walk(0, "walk_main.txt");
        walk(1, "walk_ring.txt");
        walk(2, "walk_pv.txt");
        // ---------------- 4. P·V on the kept rows ----------------
        $sformat(f, "%0s/pv_dims.txt", dir); fd = $fopen(f, "r");
        rc = $fscanf(fd, "%d %d %d %d %d", Kq, Nq, Wq, NSq, vbq); $fclose(fd);
        Kp = Kq; N = Nq; B = Wq; NS = NSq;
        $sformat(f, "%0s/pv_a.hex", dir);      $readmemh(f, dut.act_mem, 0, Kq-1);
        $sformat(f, "%0s/pv_alpha.hex", dir);  $readmemh(f, dut.alpha_mem, 0, Kq*Wq-1);
        $sformat(f, "%0s/pv_zp.hex", dir);     $readmemh(f, dut.zp_mem, 0, Kq-1);
        $sformat(f, "%0s/pv_signs.hex", dir);  $readmemh(f, dut.w_mem, 0, NSq*Nq-1);
        $sformat(f, "%0s/pv_planes.txt", dir); fd = $fopen(f, "r");
        for (s = 0; s < Kq; s = s + 1) begin rc = $fscanf(fd, "%d", e); dut.row_planes[s] = e; end
        $fclose(fd);
        $sformat(f, "%0s/pv_steps.txt", dir); fd = $fopen(f, "r");
        for (s = 0; s < NSq; s = s + 1) begin
            rc = $fscanf(fd, "%d %d", g, i);
            dut.step_g[s] = g; dut.step_i[s] = i; dut.step_e[s] = 1; dut.step_seg[s] = 0;
        end
        $fclose(fd);
        dut.tier_cum[0] = 0; dut.tier_cum[1] = 16'hffff;
        dut.nseg = 1; dut.bound_en = 0; dut.vext = 1; dut.vb = vbq;
        run_core;
        $sformat(f, "%0s/pv_out.hex", dir); $readmemh(f, exp32, 0, Nq-1);
        for (n = 0; n < Nq; n = n + 1) begin
            ct = n / TILE; lane = (n % TILE) / NRAC; r = n % NRAC;
            rd_addr = ct*NRAC + r;
            #1;
            got = rd_row[32*lane +: 32];
            total = total + 1;
            if (got !== exp32[n]) begin
                errors = errors + 1;
                if (errors <= 10) $display("MISMATCH pv out %0d: got %h want %h", n, got, exp32[n]);
            end
        end
        $display("  P.V: %0d kept rows (padded %0d), %0d steps, %0d cycles", ntok - (ntok - cnt), Kq, NSq, cycles);
        if (errors == 0) $display("PASS e12 %0s: %0d values checked", dir, total);
        else             $display("FAIL e12 %0s: %0d of %0d checks wrong", dir, errors, total);
        $finish;
    end
endmodule
`default_nettype wire
