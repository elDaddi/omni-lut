// The whole LUT GEMM core (32x4 array, LGUs, FIFOs, accumulator, controller)
// against the golden model, in one dataflow:
//   vvp tb_core +dir=results/test_vectors/<case> +mode=ws     (prefill, WS)
//   vvp tb_core +dir=results/test_vectors/<case> +mode=osv    (decode, OS-V)
// WS results are compared with out_ws_r<ROWS>.hex (folded reduction order,
// golden.lut_gemm_folded with rows = ROWS), OS-V results with out.hex
// (sequential order, golden.lut_gemm). Prints the cycle count.
`timescale 1ns/1ps
`default_nettype none
module tb_core;
    parameter ROWS = 32, COLS = 4, NRAC = 32;
    parameter ALPHA_MB = 10;      // E10 (10 = off)
    parameter INT_LUT = 0;        // E4 (0 = off): +dir case from hardware/scripts/export_e4_vectors.py
    parameter EB = 16, AB = 32, PREINV = 0;
    parameter WS_OVERLAP = 0;     // overlapped WS folds, see lut_core.v
    parameter ACT_D = 4096, ALPHA_D = 2048, K_D = 512, STEP_D = 512, W_D = 1 << 19, ACC_DEPTH = 256;
    localparam CN = COLS * NRAC;
    localparam MAXW = 1 << 20;

    reg clk = 0, rst = 1, start = 0, mode_ws = 0;
    always #5 clk = ~clk;
    reg  [15:0] M, Kp, N, B, NS;
    wire busy, done;
    reg  [15:0] rd_addr = 0;
    wire [32*CN-1:0] rd_data;
    lut_core #(.ROWS(ROWS), .COLS(COLS), .NRAC(NRAC), .ALPHA_MB(ALPHA_MB),
              .INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV),
              .WS_OVERLAP(WS_OVERLAP), .ACT_D(ACT_D), .ALPHA_D(ALPHA_D), .K_D(K_D), .STEP_D(STEP_D),
              .W_D(W_D), .ACC_DEPTH(ACC_DEPTH)) dut (
        .clk(clk), .rst(rst), .start(start), .mode_ws(mode_ws),
        .M(M), .Kp(Kp), .N(N), .B(B), .NS(NS), .busy(busy), .done(done),
        .rd_addr(rd_addr), .rd_data(rd_data),
        .kw_en(1'b0), .kw_col(16'd0), .kw_pats({4*128{1'b0}}),
        .vw_en(1'b0), .vw_step(16'd0), .vw_pats({4*128{1'b0}}),
        .pw_en(1'b0), .pw_row(16'd0), .pw_zp(16'd0), .pw_alpha(64'd0));

    // Latency = clock edges from the one that samples start to the one that
    // samples done (a register, so every simulator counts the same).
    reg  [31:0] cyc = 0;
    always @(posedge clk) if (start) cyc <= 0; else if (busy && !done) cyc <= cyc + 1;

    reg [31:0] out_m [0:MAXW-1];
    reg [8*512-1:0] dir, f, mode_s;
    integer fd, rc, s, sg, si, NG, m, n, ct, r, lane, word, errors, cycles, CTV;
    reg [31:0] got;

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        if (!$value$plusargs("mode=%s", mode_s)) mode_s = "osv";
        mode_ws = (mode_s == "ws");
        $sformat(f, "%0s/dims.txt", dir);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        rc = $fscanf(fd, "%d %d %d %d %d %d", M, Kp, N, B, NS, NG);
        $fclose(fd);
        $sformat(f, "%0s/steps.txt", dir);
        fd = $fopen(f, "r");
        for (s = 0; s < NS; s = s + 1) begin
            rc = $fscanf(fd, "%d %d", sg, si);
            dut.step_g[s] = sg;
            dut.step_i[s] = si;
        end
        $fclose(fd);
        $sformat(f, "%0s/a.hex", dir);     $readmemh(f, dut.act_mem, 0, M*Kp-1);
        $sformat(f, "%0s/alpha.hex", dir); $readmemh(f, dut.alpha_mem, 0, Kp*B-1);
        $sformat(f, "%0s/zp.hex", dir);    $readmemh(f, dut.zp_mem, 0, Kp-1);
        $sformat(f, "%0s/signs.hex", dir); $readmemh(f, dut.w_mem, 0, NS*N-1);
        if (INT_LUT != 0) begin $sformat(f, "%0s/lsb.hex", dir); $readmemh(f, dut.lsb_mem, 0, M-1); end
        if (mode_ws) $sformat(f, "%0s/out_ws_r%0d.hex", dir, ROWS);
        else         $sformat(f, "%0s/out.hex", dir);
        $readmemh(f, out_m, 0, M*N-1);

        repeat (3) @(posedge clk);
        rst <= 0;
        @(posedge clk);
        start <= 1;
        @(posedge clk);
        start <= 0;
        while (!done) @(posedge clk);
        cycles = cyc + 1;

        errors = 0;
        CTV = (N + ROWS*CN - 1) / (ROWS*CN);
        for (m = 0; m < M; m = m + 1)
            for (n = 0; n < N; n = n + 1) begin
                if (mode_ws) begin
                    ct = n / CN;  lane = n % CN;
                    word = ct*M + m;
                end else begin
                    ct = n / (ROWS*CN);  r = (n % (ROWS*CN)) / CN;  lane = n % CN;
                    word = (m*CTV + ct)*ROWS + r;
                end
                rd_addr = word;
                #1;
                got = rd_data[32*lane +: 32];
                if (got !== out_m[m*N + n]) begin
                    errors = errors + 1;
                    if (errors <= 10)
                        $display("MISMATCH m=%0d n=%0d: got %h want %h", m, n, got, out_m[m*N + n]);
                end
            end
        if (errors == 0)
            $display("PASS core %0s %0s: M=%0d N=%0d steps=%0d, %0d outputs, %0d cycles",
                     mode_ws ? "WS" : "OS-V", dir, M, N, NS, 32'd1*M*N, cycles);
        else
            $display("FAIL core %0s %0s: %0d of %0d outputs wrong", mode_ws ? "WS" : "OS-V", dir, errors, 32'd1*M*N);
        $finish;
    end
endmodule
`default_nettype wire
