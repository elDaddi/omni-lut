// E1 cache write path end to end:
//   K, V tokens -> bqu_feed -> bqu_loop (JOIN = 0) -> kv_writer_e1 -> cache
//   -> Q·Kᵀ (main and ring pass) and P·V on lut_core (E12 = 1), against the golden
//   model (vectors of hardware/scripts/export_e12_vectors.py).
//   vvp tb_e1_kv +dir=.../<case> +vdir=.../bqu_<case>_value +kdir=.../bqu_<case>_key [+pat=n] [+bad=n]
// The first T - 7 tokens arrive as a burst (prefill), the others one by one (decode),
// so groups of 4 start, stop and continue in the middle. Everything the array reads,
// signs, zero points and scales, comes from the cache. The cache starts as X, so a plane
// that was never written shows up in the results.
// +pat: 0 = planes of the policy, back to back;  1 = random planes, at least those of the
//       policy, back to back;  2 = as 1 with random idle cycles
// Negative controls, which must FAIL:
//   +bad=1  groups are not spaced (bqu_feed's Value rule off)
//   +bad=2  the writer takes a second part for the token that came out last
//   +bad=3  second parts are lost
`timescale 1ns/1ps
`default_nettype none
module tb_e1_kv;
    parameter D = 64, S = 5, BMAX = 9;
    parameter ROWS = 4, COLS = 2, NRAC = 8;
    localparam KG = D/4 + 4, PW_B = 5, NT = 4, MAXT = 512, MAXW = 1 << 16;
    localparam TILE = ROWS * COLS * NRAC;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    // ---------------- write path ----------------
    reg                  valid = 0, path = 0, tok_rst = 0;
    reg  [2:0]           vbits = 0;
    reg  [3:0]           planes = 0;
    reg  [15:0]          pos = 0, tok_start = 0, tok_end = 0;
    reg  [16*D-1:0]      x = 0, kzp;
    reg  [16*D*BMAX-1:0] kal;
    reg  [8*4*KG-1:0]    perm = {4*KG{8'hff}};
    integer              bad, pat;
    wire                 ready, go_f, wbusy, ov, os;
    wire [6:0]           tag, ot;
    bqu_feed #(.S(S)) u_feed (.clk(clk), .rst(rst), .pass_rst(tok_rst), .valid(valid),
        .path(path | (bad == 1)), .planes(planes), .pos(pos[2:0]), .bqu_ready(ready), .go(go_f), .tag(tag));
    wire [S:0]           kreq;
    wire [S-1:0]         ksec;
    wire [5*(S+1)-1:0]   kset;
    reg  [16*D*S-1:0]    ka;
    integer kc, ks, kq;
    always @* begin
        ka = {16*D*S{1'bx}};
        for (ks = 0; ks < S; ks = ks + 1) if (kreq[1+ks]) begin
            kq = ks + (ksec[ks] ? S : 0);
            for (kc = 0; kc < D; kc = kc + 1) ka[16*(kc*S + ks) +: 16] = kal[16*(kc*BMAX + kq) +: 16];
        end
    end
    wire [D*S-1:0]       osg;
    wire [15:0]          ozp;
    wire [16*BMAX-1:0]   oal;
    bqu_loop #(.D(D), .BMAX(BMAX), .S(S), .TW(7), .JOIN(0)) u_bqu (
        .clk(clk), .rst(rst), .in_ready(ready), .in_valid(go_f), .in_path(path), .in_bits(vbits),
        .in_planes(planes), .in_set(5'd0), .in_tag(tag), .in_x(x),
        .key_req(kreq), .key_second(ksec), .key_set(kset),
        .key_zp(kreq[0] ? kzp : {16*D{1'bx}}), .key_alpha(ka),
        .out_valid(ov), .out_second(os), .out_tag(ot), .out_signs(osg), .out_zp(ozp), .out_alpha(oal));
    wire                 kw_en, kw_half, vw_en, pw_en;
    wire [15:0]          kw_col, pw_row, pw_zp;
    wire [4*KG*S-1:0]    kw_pats;
    wire [13:0]          vw_grp;
    wire [3:0]           vw_plane, vw_mask;
    wire [4*D-1:0]       vw_pats;
    wire [16*PW_B-1:0]   pw_alpha;
    wire [6:0]           wtag = (bad == 2 && os) ? {ot[6:3], u_wr.tok[2:0] - 3'd1} : ot;
    kv_writer_e1 #(.D(D), .S(S), .HI(8 - S), .KG(KG), .PW_B(PW_B)) u_wr (
        .clk(clk), .rst(rst), .tok_rst(tok_rst), .tok_start(tok_start), .tok_end(tok_end), .busy(wbusy),
        .path(path), .perm(perm), .in_valid(ov & ~(bad == 3 && os)), .in_second(os), .in_tag(wtag),
        .in_signs(osg), .in_zp(ozp), .in_alpha(oal[16*PW_B-1:0]),
        .kw_en(kw_en), .kw_half(kw_half), .kw_col(kw_col), .kw_pats(kw_pats),
        .vw_en(vw_en), .vw_grp(vw_grp), .vw_plane(vw_plane), .vw_pats(vw_pats), .vw_mask(vw_mask),
        .pw_en(pw_en), .pw_row(pw_row), .pw_zp(pw_zp), .pw_alpha(pw_alpha));

    // ---------------- the cache, addressed by (group, plane) ----------------
    reg [3:0]         kcache [0:MAXT*KG*2*S-1];       // [(col*KG + g)*2S + plane]
    reg [4*D-1:0]     vcache [0:MAXT*4-1];            // [grp*16 + plane]
    reg [15:0]        zcache [0:MAXT-1];
    reg [16*PW_B-1:0] acache [0:MAXT-1];
    integer wg, wi, wq, nport;
    always @(posedge clk) begin
        if (kw_en) for (wg = 0; wg < KG; wg = wg + 1) for (wi = 0; wi < S; wi = wi + 1)
            kcache[(kw_col*KG + wg)*2*S + wi + (kw_half ? S : 0)] <= kw_pats[4*(wg*S + wi) +: 4];
        if (vw_en) for (wq = 0; wq < D; wq = wq + 1) for (wi = 0; wi < 4; wi = wi + 1)
            if (vw_mask[wi]) vcache[vw_grp*16 + vw_plane][4*wq + wi] <= vw_pats[4*wq + wi];
        if (pw_en) begin zcache[pw_row] <= pw_zp; acache[pw_row] <= pw_alpha; end
        if (vw_en | kw_en) nport = nport + 1;
    end

    // ---------------- array ----------------
    reg         start = 0;
    reg  [15:0] Kp = 0, N = 0, B = 0, NS = 0, rd_addr = 0;
    wire        busy, done;
    wire [32*COLS*NRAC-1:0] rd_data;
    wire [32*ROWS*COLS-1:0] rd_row;
    lut_core #(.ROWS(ROWS), .COLS(COLS), .NRAC(NRAC), .E12(1), .NT(NT), .PMAX(10)) dut (
        .clk(clk), .rst(rst), .start(start), .mode_ws(1'b0), .M(16'd1), .Kp(Kp), .N(N), .B(B), .NS(NS), .NST(N),
        .sets(1'b0), .busy(busy), .done(done), .rd_addr(rd_addr), .rd_data(rd_data), .rd_row(rd_row),
        .kw_en(1'b0), .kw_col(16'd0), .kw_pats({4*160{1'b0}}),
        .vw_en(1'b0), .vw_step(16'd0), .vw_pats({4*128{1'b0}}), .vw_mask(4'd0),
        .pw_en(1'b0), .pw_row(16'd0), .pw_zp(16'd0), .pw_alpha(80'd0));

    reg [16*D-1:0]    xk [0:MAXT-1], xv [0:MAXT-1];
    reg [15:0]        alq [0:D*BMAX-1];
    reg [31:0]        exp32 [0:MAXW-1];
    reg [8*512-1:0]   dir, f;
    reg [8*16-1:0]    pre, wl;
    integer pk [0:MAXT-1], pv [0:MAXT-1], lane_p [0:MAXT-1];
    integer fd, rc, T, DD, BK, BV, vb, t, g, i, e, se, s, n, c, q, r, l, a0, a1, NSEG, nl, seed, errors, total;
    integer cyc = 0, waits = 0, burstw = 0, nact;
    reg [31:0] got;
    reg [16*D*BMAX-1:0] klow;
    reg [D*BMAX-1:0]  sk [0:MAXT-1], sv [0:MAXT-1];    // golden signs, planes of the case
    integer           gv [0:MAXT-1];                   // Value planes the golden signs have
    always @(posedge clk) begin cyc <= cyc + 1; if (valid && !go_f) waits = waits + 1; end

    task ck(input ok);
        begin total = total + 1; if (!ok) errors = errors + 1; end
    endtask

    // tokens a..b of one path as one pass
    task pass(input p, input integer a, input integer b);
        begin
            @(negedge clk); path = p; tok_start = a; tok_end = b; tok_rst = 1; vbits = vb;
            @(negedge clk); tok_rst = 0;
            for (t = a; t <= b; t = t + 1) begin
                if (pat == 2) while ($unsigned($random(seed)) % 3 == 0) @(negedge clk);
                valid = 1; pos = t; planes = p ? pk[t] : pv[t]; x = p ? xk[t] : xv[t];
                #1; while (!go_f) begin @(negedge clk); #1; end
                @(negedge clk); valid = 0; x = {16*D{1'bx}};
            end
            repeat ($clog2(D) + 3 + 2*S + 2) @(negedge clk);
            i = 0;
            while (wbusy && i < 40) begin @(negedge clk); i = i + 1; end
            ck(!wbusy);
            repeat (2) @(negedge clk);
        end
    endtask

    task run_core;
        begin
            @(posedge clk); start <= 1; @(posedge clk); start <= 0;
            while (!done) @(posedge clk);
        end
    endtask

    task lanes;                                        // token of every lane / P·V row
        begin
            $sformat(f, "%0s/%0s", dir, wl); fd = $fopen(f, "r"); nl = 0;
            rc = $fscanf(fd, "%d %d", a0, a1);
            while (rc == 2) begin lane_p[nl] = a0; nl = nl + 1; rc = $fscanf(fd, "%d %d", a0, a1); end
            $fclose(fd);
        end
    endtask

    task qk(input integer ring);
        begin
            pre = ring ? "ring_" : "main_"; wl = ring ? "walk_ring.txt" : "walk_main.txt"; lanes;
            $sformat(f, "%0s/%0sdims.txt", dir, pre); fd = $fopen(f, "r");
            rc = $fscanf(fd, "%d %d %d %d %d", Kp, N, B, NS, NSEG); $fclose(fd);
            $sformat(f, "%0s/%0sa.hex", dir, pre);     $readmemh(f, dut.act_mem, 0, Kp-1);
            $sformat(f, "%0s/%0salpha.hex", dir, pre); $readmemh(f, dut.alpha_mem, 0, Kp*B-1);
            $sformat(f, "%0s/%0szp.hex", dir, pre);    $readmemh(f, dut.zp_mem, 0, Kp-1);
            $sformat(f, "%0s/%0stiercum.txt", dir, pre); fd = $fopen(f, "r");
            for (s = 0; s <= NT; s = s + 1) begin rc = $fscanf(fd, "%d", e); dut.tier_cum[s] = e; end
            $fclose(fd);
            $sformat(f, "%0s/%0ssteps.txt", dir, pre); fd = $fopen(f, "r");
            for (s = 0; s < NS; s = s + 1) begin
                rc = $fscanf(fd, "%d %d %d %d", g, i, e, se);
                dut.step_g[s] = g; dut.step_i[s] = i; dut.step_e[s] = e; dut.step_seg[s] = se;
                for (n = 0; n < N; n = n + 1)          // lanes that do not read this step get 0
                    dut.w_mem[s*N + n] = (n < dut.tier_cum[e]) ? kcache[(lane_p[n]*KG + g)*2*S + i] : 4'd0;
            end
            $fclose(fd);
            dut.nseg = NSEG; dut.bound_en = 1; dut.vext = 0; dut.vb = 0;
            run_core;
            $sformat(f, "%0s/%0ssegs.hex", dir, pre); $readmemh(f, exp32, 0, NSEG*N-1);
            for (l = 0; l < NSEG; l = l + 1) for (n = 0; n < N; n = n + 1) begin
                rd_addr = ((n / TILE)*NSEG + l)*NRAC + n % NRAC; #1;
                got = rd_row[32*((n % TILE) / NRAC) +: 32];
                if (got !== exp32[l*N + n] && errors < 5)
                    $display("MISMATCH %0s segment %0d token %0d: got %h want %h", pre, l, lane_p[n], got, exp32[l*N + n]);
                ck(got === exp32[l*N + n]);
            end
        end
    endtask

    task pvt;
        begin
            wl = "walk_pv.txt"; lanes;
            $sformat(f, "%0s/pv_dims.txt", dir); fd = $fopen(f, "r");
            rc = $fscanf(fd, "%d %d %d %d %d", Kp, N, B, NS, a0); $fclose(fd);
            $sformat(f, "%0s/pv_a.hex", dir); $readmemh(f, dut.act_mem, 0, Kp-1);
            $sformat(f, "%0s/pv_planes.txt", dir); fd = $fopen(f, "r");
            for (r = 0; r < Kp; r = r + 1) begin
                rc = $fscanf(fd, "%d", e); dut.row_planes[r] = e;
                dut.zp_mem[r] = (r < nl) ? zcache[lane_p[r]] : 16'd0;
                for (i = 0; i < B; i = i + 1)
                    dut.alpha_mem[r*B + i] = (r >= nl) ? 16'd0 : (i < vb) ? acache[lane_p[r]][16*i +: 16] : 16'hdead;
            end
            $fclose(fd);
            $sformat(f, "%0s/pv_steps.txt", dir); fd = $fopen(f, "r");
            for (s = 0; s < NS; s = s + 1) begin
                rc = $fscanf(fd, "%d %d", g, i);
                dut.step_g[s] = g; dut.step_i[s] = i; dut.step_e[s] = 1; dut.step_seg[s] = 0;
                for (n = 0; n < N; n = n + 1) for (q = 0; q < 4; q = q + 1) begin
                    r = 4*g + q;                       // rows without this plane have scale 0
                    dut.w_mem[s*N + n][3 - q] = (r >= nl || i >= dut.row_planes[r]) ? 1'b1
                        : vcache[(lane_p[r] / 4)*16 + i][4*n + 3 - lane_p[r] % 4];
                end
            end
            $fclose(fd);
            dut.tier_cum[0] = 0; dut.tier_cum[1] = 16'hffff;
            dut.nseg = 1; dut.bound_en = 0; dut.vext = 1; dut.vb = vb;
            run_core;
            $sformat(f, "%0s/pv_out.hex", dir); $readmemh(f, exp32, 0, N-1);
            for (n = 0; n < N; n = n + 1) begin
                rd_addr = (n / TILE)*NRAC + n % NRAC; #1;
                got = rd_row[32*((n % TILE) / NRAC) +: 32];
                if (got !== exp32[n] && errors < 5) $display("MISMATCH P.V output %0d: got %h want %h", n, got, exp32[n]);
                ck(got === exp32[n]);
            end
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        if (!$value$plusargs("bad=%d", bad)) bad = 0;
        if (!$value$plusargs("pat=%d", pat)) pat = 0;
        seed = 11 + pat; errors = 0; total = 0; nport = 0;
        // values: tokens, bits, planes; keys: tokens, calibration, planes, row order
        if (!$value$plusargs("vdir=%s", f)) begin $display("FAIL: give +vdir, +kdir"); $finish; end
        begin : load_v
            reg [8*512-1:0] vd, h;
            vd = f;
            $sformat(h, "%0s/dims.txt", vd); fd = $fopen(h, "r");
            rc = $fscanf(fd, "%d %d %d %d %d", T, DD, BV, a0, vb); $fclose(fd);
            if (DD != D) begin $display("FAIL: case has D=%0d", DD); $finish; end
            $sformat(h, "%0s/x.hex", vd); $readmemh(h, xv, 0, T-1);
            $sformat(h, "%0s/signs.hex", vd); $readmemh(h, sv, 0, T-1);
            $sformat(h, "%0s/planes.txt", vd); fd = $fopen(h, "r");
            for (t = 0; t < T; t = t + 1) rc = $fscanf(fd, "%d", pv[t]);
            $fclose(fd);
        end
        rc = $value$plusargs("kdir=%s", f);
        begin : load_k
            reg [8*512-1:0] kd, h;
            reg [16*D*BMAX-1:0] w1 [0:0];
            reg [16*D-1:0] z1 [0:0];
            kd = f;
            $sformat(h, "%0s/dims.txt", kd); fd = $fopen(h, "r");
            rc = $fscanf(fd, "%d %d %d", T, DD, BK); $fclose(fd);
            $sformat(h, "%0s/x.hex", kd); $readmemh(h, xk, 0, T-1);
            $sformat(h, "%0s/signs.hex", kd); $readmemh(h, sk, 0, T-1);
            $sformat(h, "%0s/key_zp.hex", kd); $readmemh(h, z1); kzp = z1[0];
            $sformat(h, "%0s/key_alpha.hex", kd); $readmemh(h, w1); klow = w1[0];
            kal = 0;
            for (c = 0; c < D; c = c + 1) for (i = 0; i < BK; i = i + 1)
                kal[16*(c*BMAX + i) +: 16] = klow[16*(c*BK + i) +: 16];
        end
        $sformat(f, "%0s/kv_kplanes.txt", dir); fd = $fopen(f, "r");
        for (t = 0; t < T; t = t + 1) rc = $fscanf(fd, "%d", pk[t]);
        $fclose(fd);
        $sformat(f, "%0s/kv_rows.txt", dir); fd = $fopen(f, "r");
        r = 0; rc = $fscanf(fd, "%d", a0);
        while (rc == 1) begin perm[8*r +: 8] = a0; r = r + 1; rc = $fscanf(fd, "%d", a0); end
        $fclose(fd);
        if (r > 4*KG) begin $display("FAIL: %0d Key rows", r); $finish; end
        for (t = 0; t < T; t = t + 1) gv[t] = pv[t];
        if (pat > 0) for (t = 0; t < T; t = t + 1) begin
            pk[t] = pk[t] + $unsigned($random(seed)) % (BMAX + 1 - pk[t]);
            pv[t] = pv[t] + $unsigned($random(seed)) % (8 + 1 - pv[t]);
        end
        nact = 0;
        for (t = 0; t < T; t = t + 1) nact = nact + (pk[t] > S) + (pv[t] > S);
        repeat (3) @(posedge clk);
        @(negedge clk) rst = 0;
        // ---------------- prefill burst, then decode ----------------
        pass(1, 0, T - 8);
        pass(0, 0, T - 8);
        burstw = waits;
        for (n = T - 7; n < T; n = n + 1) begin pass(1, n, n); pass(0, n, n); end
        // ---------------- the cache itself: every token, every plane it was written with ----------------
        for (t = 0; t < T; t = t + 1) begin
            for (r = 0; r < 4*KG; r = r + 1) if (perm[8*r +: 8] < D)
                for (i = 0; i < pk[t] && i < BK; i = i + 1)
                    ck(kcache[(t*KG + r/4)*2*S + i][3 - r%4] === sk[t][D*i + perm[8*r +: 8]]);
            for (i = 0; i < gv[t]; i = i + 1) for (c = 0; c < D; c = c + 1)
                ck(vcache[(t/4)*16 + i][4*c + 3 - t%4] === sv[t][D*i + c]);
        end
        if (errors > 0) $display("MISMATCH: %0d wrong bits in the cache", errors);
        // ---------------- what the array computes from the cache ----------------
        qk(0); qk(1); pvt;
        if (errors == 0) $display("PASS e1_kv %0s: %0d values checked, %0d tokens, %0d Key/Value vectors with two rounds, %0d waiting cycles in the burst", dir, total, T, nact, burstw);
        else             $display("FAIL e1_kv %0s: %0d of %0d checks wrong", dir, errors, total);
        $finish;
    end
endmodule
`default_nettype wire
