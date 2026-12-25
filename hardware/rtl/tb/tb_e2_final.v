// Testbench of e2_final.v: the scores of one decode step (vectors of
// hardware/scripts/export_e12_vectors.py) in beats of LANES tokens, the last one
// partly filled, with idle cycles between beats; maximum, threshold and keep
// bits must match the golden model bit for bit.
//   +dir=<case folder> with final_cfg.txt "T tau M th" and final_tokens.txt "keep score"
`timescale 1ns/1ps
`default_nettype none
module tb_e2_final;
    parameter LANES   = 32;
    parameter OWN_MAX = 1;
    localparam CL = $clog2(LANES);
    reg clk = 0, rst = 1, clr = 0, phase = 0, thr_go = 0;
    always #1 clk = ~clk;
    reg  [LANES-1:0]    iv = 0;
    reg  [32*LANES-1:0] sc = 0;
    reg  [31:0]         tau, gm, gth;
    wire [LANES-1:0]    ov, ok;
    wire [31:0]         m, th;
    e2_final #(.LANES(LANES), .OWN_MAX(OWN_MAX)) dut (.clk(clk), .rst(rst), .clr(clr), .phase(phase),
        .in_valid(iv), .in_score(sc), .thr_go(thr_go), .tau(tau), .ext_max(gm),
        .out_valid(ov), .out_keep(ok), .m_out(m), .th_out(th));

    reg [31:0] score [0:65535];
    reg        keep  [0:65535];
    reg [8*200-1:0] dir;
    integer f, r, T, t, i, p, got, err, rep;

    // outputs, in order
    always @(posedge clk) if (!rst)
        for (i = 0; i < LANES; i = i + 1) if (ov[i]) begin
            if (ok[i] !== keep[got]) err = err + 1;
            got = got + 1;
        end

    task beats(input ph);
        for (t = 0; t < T; t = t + LANES) begin
            @(negedge clk);
            phase = ph;
            for (p = 0; p < LANES; p = p + 1) begin
                iv[p] = (t + p < T);
                sc[32*p +: 32] = (t + p < T) ? score[t + p] : 32'h7f7fffff;  // must be ignored
            end
            if ((t / LANES) % 3 == 2) begin @(negedge clk); iv = 0; end
        end
    endtask

    initial begin
        got = 0; err = 0;
        if (!$value$plusargs("dir=%s", dir)) begin $display("ERROR: no +dir"); $finish; end
        f = $fopen({dir, "/final_cfg.txt"}, "r");
        if (f == 0) begin $display("ERROR: no vectors"); $finish; end
        r = $fscanf(f, "%d %h %h %h", T, tau, gm, gth); $fclose(f);
        f = $fopen({dir, "/final_tokens.txt"}, "r");
        for (t = 0; t < T; t = t + 1) r = $fscanf(f, "%d %h", keep[t], score[t]);
        $fclose(f);
        repeat (3) @(negedge clk);
        rst = 0;
        for (rep = 0; rep < 2; rep = rep + 1) begin      // twice: clr must forget the first query
            @(negedge clk); clr = 1; @(negedge clk); clr = 0;
            got = 0;
            beats(1'b0);
            @(negedge clk); iv = 0;
            repeat (CL + 1) @(negedge clk);
            thr_go = 1;
            fork beats(1'b1); begin @(posedge clk); #0.5 thr_go = 0; end join
            @(negedge clk); iv = 0;
            repeat (4) @(negedge clk);
            if (m !== gm || th !== gth) begin
                $display("MISMATCH M %h (%h) th %h (%h)", m, gm, th, gth); err = err + 1;
            end
            if (got != T) begin $display("MISMATCH %0d outputs of %0d", got, T); err = err + 1; end
        end
        if (err == 0) $display("PASS: %0d tokens, M, th and keep bits", T);
        else          $display("FAIL: %0d errors", err);
        $finish;
    end
endmodule
`default_nettype wire
