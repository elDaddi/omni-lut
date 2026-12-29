// Testbench: bqu_loop.v (encoder stages used twice) against bqu.v and the golden model.
//
// Two sources of tokens:
//   +dir=<case>  the vectors of tb_bqu.v, answers from the golden model
//   +rnd=<seed>  random Value and Key tokens mixed, answers from bqu.v (VEXT = 1),
//                which is run first on the same tokens
// +pat: planes per token.  0 = all planes of the case (every Key token needs two rounds)
//                          1 = the first token all planes, the others at most S
//                          2 = random, so one-round and two-round tokens are mixed
// The first half goes in back to back, the second half with idle cycles. Checked per token:
// the bit-planes it has, zp, alphas, its latency (one or two rounds), that it comes out
// exactly once, and that the back-to-back half takes one cycle per token plus one per
// two-round token. Unrequested Key constants and idle inputs are X.
// Negative controls, which must FAIL:
//   +bad=1  the constants of round 2 are read from the planes of round 1
//   +bad=2  the sender ignores in_ready
`timescale 1ns/1ps
`default_nettype none
module tb_bqu_loop;
    parameter D = 64;
    parameter BMAX = 9;
    parameter S = 5;
    parameter JOIN = 1;
    localparam SW = 5, TW = 10, MAXT = 1024;
    localparam F = $clog2(D) + 3;
    localparam OW = JOIN ? D*BMAX : D*S;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg                  in_valid = 0, ref_valid = 0, in_path = 0;
    reg  [2:0]           in_bits = 0;
    reg  [3:0]           in_planes = 0;
    reg  [16*D-1:0]      in_x = 0;
    reg  [SW-1:0]        in_set = 0;
    reg  [TW-1:0]        in_tag = 0;
    reg  [16*D-1:0]      kzp [0:31];
    reg  [16*D*BMAX-1:0] kal [0:31];
    integer bad;

    // ---------------- device under test and its Key constants ----------------
    wire                 in_ready, out_valid, out_second;
    wire [S:0]           key_req;
    wire [S-1:0]         key_second;
    wire [SW*(S+1)-1:0]  key_set;
    wire [16*D-1:0]      key_zp = key_req[0] ? kzp[key_set[0 +: SW]] : {16*D{1'bx}};
    reg  [16*D*S-1:0]    key_alpha;
    reg  [16*D*BMAX-1:0] kw;
    integer kp, kc, kq;
    always @* begin
        key_alpha = {16*D*S{1'bx}};
        for (kp = 0; kp < S; kp = kp + 1) if (key_req[1+kp]) begin
            kw = kal[key_set[SW*(1+kp) +: SW]];
            kq = kp + ((key_second[kp] && bad != 1) ? S : 0);
            for (kc = 0; kc < D; kc = kc + 1)
                key_alpha[16*(kc*S + kp) +: 16] = kw[16*(kc*BMAX + kq) +: 16];
        end
    end
    wire [TW-1:0]        out_tag;
    wire [OW-1:0]        out_signs;
    wire [15:0]          out_zp;
    wire [16*BMAX-1:0]   out_alpha;
    bqu_loop #(.D(D), .BMAX(BMAX), .S(S), .TW(TW), .JOIN(JOIN)) dut (
        .clk(clk), .rst(rst), .in_ready(in_ready), .in_valid(in_valid), .in_path(in_path), .in_bits(in_bits),
        .in_planes(in_planes), .in_set(in_set), .in_tag(in_tag), .in_x(in_x),
        .key_req(key_req), .key_second(key_second), .key_set(key_set), .key_zp(key_zp), .key_alpha(key_alpha),
        .out_valid(out_valid), .out_second(out_second), .out_tag(out_tag), .out_signs(out_signs),
        .out_zp(out_zp), .out_alpha(out_alpha));

    // ---------------- reference: bqu.v with one stage per plane ----------------
    wire [BMAX:0]        rq;
    wire [SW*(BMAX+1)-1:0] rs;
    reg  [16*D*BMAX-1:0] ra, rw;
    integer rp, rch;
    always @* begin
        ra = {16*D*BMAX{1'bx}};
        for (rp = 0; rp < BMAX; rp = rp + 1) if (rq[1+rp]) begin
            rw = kal[rs[SW*(1+rp) +: SW]];
            for (rch = 0; rch < D; rch = rch + 1) ra[16*(rch*BMAX+rp) +: 16] = rw[16*(rch*BMAX+rp) +: 16];
        end
    end
    wire                 rv;
    wire [D*BMAX-1:0]    rsg;
    wire [15:0]          rzp;
    wire [16*BMAX-1:0]   ral;
    bqu #(.D(D), .BMAX(BMAX), .VEXT(1)) refb (
        .clk(clk), .rst(rst), .in_valid(ref_valid), .in_path(in_path), .in_bits(in_bits), .in_planes(in_planes),
        .in_set(in_set), .in_x(ref_valid ? in_x : {16*D{1'b0}}), .key_req(rq), .key_set(rs),
        .key_zp(rq[0] ? kzp[rs[0 +: SW]] : {16*D{1'bx}}), .key_alpha(ra),
        .out_valid(rv), .out_signs(rsg), .out_zp(rzp), .out_alpha(ral));

    // ---------------- tokens and expected answers ----------------
    reg [16*D-1:0]    x_m     [0:MAXT-1];
    reg [D*BMAX-1:0]  sg_m    [0:MAXT-1];
    reg [15:0]        zp_m    [0:MAXT-1];
    reg [16*BMAX-1:0] alpha_m [0:MAXT-1];
    reg               path_m  [0:MAXT-1];
    integer bits_m [0:MAXT-1], set_m [0:MAXT-1], pl_m [0:MAXT-1], t_in [0:MAXT-1], got [0:MAXT-1];
    reg [8*512-1:0] dir, f;
    integer fd, rc, T, DD, BB, P, BITS, NSETS, t, g, i, c, seed, rnd, pat, n_out, n_ref, errors, cyc, two, t0, busy;

    function [15:0] rfp(input integer lo, input integer span, input sgn);   // random FP16
        reg [4:0] e;
        begin
            e = lo + $unsigned($random(seed)) % span;
            rfp = {sgn & ($random(seed) & 1'b1), e, 10'd0} | ($random(seed) & 16'h03ff);
        end
    endfunction

    initial begin
        if (!$value$plusargs("bad=%d", bad)) bad = 0;
        if (!$value$plusargs("pat=%d", pat)) pat = 0;
        seed = 7; errors = 0; n_out = 0; n_ref = 0; two = 0;
        rnd = $value$plusargs("rnd=%d", seed);
        if (rnd) begin
            dir = "random"; NSETS = 32;
            if (!$value$plusargs("n=%d", T)) T = 200;
            for (i = 0; i < NSETS; i = i + 1) for (c = 0; c < D; c = c + 1) begin
                kzp[i][16*c +: 16] = rfp(8, 7, 1'b1);
                for (g = 0; g < BMAX; g = g + 1) kal[i][16*(c*BMAX+g) +: 16] = rfp(14 - g, 2, 1'b0);
            end
            for (t = 0; t < T; t = t + 1) begin
                path_m[t] = $random(seed);
                bits_m[t] = 1 + $unsigned($random(seed)) % 5;
                set_m[t]  = $unsigned($random(seed)) % NSETS;
                pl_m[t]   = BMAX;
                for (c = 0; c < D; c = c + 1) x_m[t][16*c +: 16] = ($unsigned($random(seed)) % 20 == 0) ? 16'h0000 : rfp(8, 9, 1'b1);
            end
        end else begin
            if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case> or +rnd=<seed>"); $finish; end
            $sformat(f, "%0s/dims.txt", dir);
            fd = $fopen(f, "r");
            if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
            rc = $fscanf(fd, "%d %d %d %d %d %d", T, DD, BB, P, BITS, NSETS);
            $fclose(fd);
            if (DD != D || BB != BMAX) begin $display("FAIL: case has D=%0d BMAX=%0d", DD, BB); $finish; end
            $sformat(f, "%0s/x.hex", dir);         $readmemh(f, x_m, 0, T-1);
            $sformat(f, "%0s/signs.hex", dir);     $readmemh(f, sg_m, 0, T-1);
            $sformat(f, "%0s/zp.hex", dir);        $readmemh(f, zp_m, 0, T-1);
            $sformat(f, "%0s/alpha.hex", dir);     $readmemh(f, alpha_m, 0, T-1);
            $sformat(f, "%0s/key_zp.hex", dir);    $readmemh(f, kzp, 0, NSETS-1);
            $sformat(f, "%0s/key_alpha.hex", dir); $readmemh(f, kal, 0, NSETS-1);
            $sformat(f, "%0s/planes.txt", dir);
            fd = $fopen(f, "r");
            for (t = 0; t < T; t = t + 1) begin
                rc = $fscanf(fd, "%d", pl_m[t]);
                path_m[t] = P; bits_m[t] = BITS; set_m[t] = 0;
                if (P) pl_m[t] = BMAX;
            end
            $fclose(fd);
        end
        for (t = 0; t < T; t = t + 1) begin
            got[t] = 0;
            if (pat == 1 && t > 0 && pl_m[t] > S) pl_m[t] = S;
            if (pat == 2) pl_m[t] = 1 + $unsigned($random(seed)) % pl_m[t];
            if (pl_m[t] > S) two = two + 1;
        end
        repeat (2) @(posedge clk);
        rst <= 0;
        if (rnd) begin
            for (t = 0; t < T; t = t + 1) begin @(posedge clk); drive(t); ref_valid <= 1; end
            @(posedge clk); idle; ref_valid <= 0;
            repeat (F + BMAX + 4) @(posedge clk);
            if (n_ref != T) begin errors = errors + 1; $display("MISMATCH: reference gave %0d tokens", n_ref); end
        end
        // inputs change on the falling edge, so in_ready of the same cycle is known
        t0 = cyc; busy = 0;
        for (t = 0; t < T; t = t + 1) begin
            @(negedge clk);
            idle;
            while (!in_ready && bad != 2) begin @(negedge clk); if (t < T/2) busy = busy + 1; end
            drive(t); in_valid <= 1; in_tag <= t; t_in[t] = cyc;
            if (t >= T/2) for (g = 0; g < t % 4; g = g + 1) begin @(negedge clk); idle; end
        end
        @(negedge clk); idle;
        repeat (F + 2*S + 6) @(posedge clk);
        for (t = 0; t < T; t = t + 1) if (got[t] != ((JOIN || pl_m[t] <= S) ? 1 : 2)) begin
            errors = errors + 1;
            if (errors <= 5) $display("MISMATCH token %0d: came out %0d times", t, got[t]);
        end
        g = 0;
        for (t = 0; t + S < T/2; t = t + 1) if (pl_m[t] > S) g = g + 1;     // these return inside the busy half
        i = g;
        for (t = (T/2 > S ? T/2 - S : 0); t < T/2; t = t + 1) if (pl_m[t] > S) i = i + 1;
        if (busy < g || busy > i) begin
            errors = errors + 1; $display("MISMATCH: %0d waiting cycles, expected %0d to %0d", busy, g, i);
        end
        if (errors == 0) $display("PASS bqu_loop %0s: %0d tokens, %0d with two rounds, %0d waiting cycles in the first %0d tokens, D=%0d, planes %0d",
                                  dir, T, two, busy, T/2, D, BMAX);
        else             $display("FAIL bqu_loop %0s: %0d errors", dir, errors);
        $finish;
    end

    task drive(input integer k);
        begin
            in_path <= path_m[k]; in_bits <= bits_m[k]; in_x <= x_m[k]; in_set <= set_m[k]; in_planes <= pl_m[k];
        end
    endtask
    task idle;
        begin
            in_valid <= 0; in_path <= 1'bx; in_bits <= 3'bx; in_set <= {SW{1'bx}}; in_planes <= 4'bx;
            in_x <= {16*D{1'bx}}; in_tag <= {TW{1'bx}};
        end
    endtask

    initial cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    always @(negedge clk) if (!rst && rv) begin
        sg_m[n_ref] = rsg; zp_m[n_ref] = rzp; alpha_m[n_ref] = ral; n_ref = n_ref + 1;
    end

    integer o, p, first, last, lat;
    reg wrong;
    always @(negedge clk) if (!rst && out_valid !== 1'b0) begin
        o = out_tag; wrong = (^out_tag === 1'bx) || o >= T;
        if (!wrong) begin
            got[o] = got[o] + 1;
            first = (!JOIN && out_second) ? S : 0;
            last  = (!JOIN && !out_second && pl_m[o] > S) ? S : pl_m[o];
            for (p = first; p < last; p = p + 1) begin
                if (out_signs[D*(p - first) +: D] !== sg_m[o][D*p +: D]) wrong = 1;
                if (out_alpha[16*p +: 16] !== alpha_m[o][16*p +: 16]) wrong = 1;
            end
            if (out_zp !== zp_m[o]) wrong = 1;
            lat = F + ((JOIN ? pl_m[o] > S : out_second) ? 2*S : S);
            if (cyc - t_in[o] != lat) begin
                wrong = 1;
                if (errors < 5) $display("MISMATCH token %0d: latency %0d, want %0d", o, cyc - t_in[o], lat);
            end
        end
        if (wrong) begin
            errors = errors + 1;
            if (errors <= 5) $display("MISMATCH token %0d (%0d planes): wrong bits, scale, tag or latency", o, pl_m[o]);
        end
    end
endmodule
`default_nettype wire
