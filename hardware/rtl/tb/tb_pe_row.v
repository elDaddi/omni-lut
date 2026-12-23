// One row of the array against the golden model: the LGU feeding NPE PEs of
// NRAC RACs each (default 4 x 32 = 128 columns, one row of the 32x4 array).
// The LUT goes to all PEs at once (as in OS-V broadcast). Output column n is
// RAC n % NRAC of PE n / NRAC; columns >= N are unused.
//
// Two passes over every activation row m of the case:
//   OS-V: patterns from w_stream, accumulate in place; after every step all N
//         partial sums must equal acc.hex, and the end result out.hex.
//   WS:   patterns loaded into the weight registers, psum_in = the golden
//         partial sum of the previous step; after every step psum_out must
//         equal acc.hex (checks the WS read-add path step by step).
//   vvp tb_pe_row +dir=results/test_vectors/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_pe_row;
    parameter NRAC = 32;
    parameter NPE  = 4;
    parameter ALPHA_MB = 10;      // E10 (10 = off)
    parameter INT_LUT = 0;        // E4 (0 = off): +dir case from hardware/scripts/export_e4_vectors.py
    parameter EB = 16, AB = 32, PREINV = 0;
    parameter BFP_S = 0;          // E3 follow-up per-table exponent (0 = off): export_bfp_vectors.py
    localparam SHW = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1;
    localparam NC   = NRAC * NPE;
    localparam MAXW = 1 << 16;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    // ---------------- DUT: LGU + NPE PEs ----------------
    reg          in_valid = 0, in_first = 0;
    reg  [63:0]  in_a = 0, in_alpha = 0, in_zp = 0;
    reg  [7:0]   in_lsb = 0;
    wire         l_valid, l_first;
    wire [16*EB-1:0] l_lut;
    wire [SHW-1:0]   l_sh;
    lgu #(.ALPHA_MB(ALPHA_MB), .INT_LUT(INT_LUT), .EB(EB), .PREINV(PREINV), .BFP_S(BFP_S)) u_lgu (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
               .in_a(in_a), .in_alpha(in_alpha), .in_zp(in_zp), .in_lsb(in_lsb),
               .out_valid(l_valid), .out_first(l_first), .out_lut(l_lut), .out_shamt(l_sh));

    reg              mode_ws = 0, acc_clr = 0;
    reg  [4*NC-1:0]  pat_now, pat_next;     // patterns of the step in d4 / d3
    reg  [32*NC-1:0] psum_in;
    wire [32*NC-1:0] psum_out;
    reg              d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;   // step valid, delayed
    integer          s1, s2, s3, s4, s5;                       // step index, delayed

    genvar p;
    generate
        for (p = 0; p < NPE; p = p + 1) begin : g_pe
            pe #(.NRAC(NRAC), .INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV), .BFP_S(BFP_S)) u_pe (
                .clk(clk), .rst(rst), .mode_ws(mode_ws),
                .lut_load(l_valid), .lut_in(l_lut), .first_in(l_first), .shamt_in(l_sh), .shamt_out(),
                .lut_out(), .first_out(), .lut_valid_out(),
                .w_load(d3), .w_in(pat_next[4*NRAC*p +: 4*NRAC]), .w_out(),
                .w_stream(pat_now[4*NRAC*p +: 4*NRAC]),
                .rac_en(d4), .rac_pass(1'b0), .acc_clr(acc_clr),
                .psum_in(psum_in[32*NRAC*p +: 32*NRAC]),
                .psum_out(psum_out[32*NRAC*p +: 32*NRAC]),
                .out_en(1'b0), .out_sel(8'd0), .row_out());
        end
    endgenerate

    // ---------------- golden data ----------------
    reg [15:0] a_m [0:MAXW-1];
    reg [15:0] alpha_m [0:MAXW-1];
    reg [15:0] zp_m [0:MAXW-1];
    reg [3:0]  sg_m [0:MAXW-1];       // (step, n)
    reg [31:0] acc_m [0:4*MAXW-1];    // (step, m, n)
    reg [31:0] out_m [0:MAXW-1];      // (m, n)
    reg [7:0]  lsb_m [0:MAXW-1];      // E4: per m
    integer st_g [0:MAXW-1], st_i [0:MAXW-1];
    integer M, Kp, N, B, NS, NG;

    reg [8*512-1:0] dir, f;
    integer fd, rc, s, m, j, n, errors, checks, cur_m, pass;

    // tag pipeline, aligned with: d3 = LGU output, d4 = PE LUT register / rac_en,
    // d5 = accumulators updated
    reg [31:0] cur_s;
    always @(posedge clk) begin
        d1 <= in_valid; s1 <= cur_s;
        d2 <= d1;       s2 <= s1;
        d3 <= d2;       s3 <= s2;
        d4 <= d3;       s4 <= s3;
        d5 <= d4;       s5 <= s4;
    end
    // (recomputed on every clock edge, after the tags move; own loop variable)
    integer q;
    always @(s3 or s4 or cur_m or d3 or d4) begin
        pat_now = 0; pat_next = 0; psum_in = 0;
        for (q = 0; q < N; q = q + 1) begin
            pat_now[4*q +: 4]  = sg_m[s4*N + q];
            pat_next[4*q +: 4] = sg_m[s3*N + q];
            psum_in[32*q +: 32] = (s4 == 0) ? 32'd0 : acc_m[((s4-1)*M + cur_m)*N + q];
        end
    end

    // check the partial sums one cycle after each rac_en
    integer c;
    always @(negedge clk) if (!rst && d5) begin
        for (c = 0; c < N; c = c + 1) begin
            checks = checks + 1;
            if (psum_out[32*c +: 32] !== acc_m[(s5*M + cur_m)*N + c]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH %0s step %0d row %0d col %0d: got %h want %h",
                             mode_ws ? "WS" : "OS-V", s5, cur_m, c,
                             psum_out[32*c +: 32], acc_m[(s5*M + cur_m)*N + c]);
            end
        end
    end

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        $sformat(f, "%0s/dims.txt", dir);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        rc = $fscanf(fd, "%d %d %d %d %d %d", M, Kp, N, B, NS, NG);
        $fclose(fd);
        if (N > NC) begin $display("FAIL: N=%0d > %0d columns", N, NC); $finish; end
        $sformat(f, "%0s/steps.txt", dir);
        fd = $fopen(f, "r");
        for (s = 0; s < NS; s = s + 1) rc = $fscanf(fd, "%d %d", st_g[s], st_i[s]);
        $fclose(fd);
        $sformat(f, "%0s/a.hex", dir);     $readmemh(f, a_m, 0, M*Kp-1);
        $sformat(f, "%0s/alpha.hex", dir); $readmemh(f, alpha_m, 0, Kp*B-1);
        $sformat(f, "%0s/zp.hex", dir);    $readmemh(f, zp_m, 0, Kp-1);
        $sformat(f, "%0s/signs.hex", dir); $readmemh(f, sg_m, 0, NS*N-1);
        $sformat(f, "%0s/acc.hex", dir);   $readmemh(f, acc_m, 0, NS*M*N-1);
        $sformat(f, "%0s/out.hex", dir);   $readmemh(f, out_m, 0, M*N-1);
        if (INT_LUT != 0) begin $sformat(f, "%0s/lsb.hex", dir); $readmemh(f, lsb_m, 0, M-1); end
        errors = 0; checks = 0; cur_m = 0; cur_s = 0;
        repeat (2) @(posedge clk);
        rst <= 0;
        for (pass = 0; pass < 2; pass = pass + 1) begin
            mode_ws <= (pass == 1);
            for (m = 0; m < M; m = m + 1) begin
                @(posedge clk);
                cur_m   <= m;
                acc_clr <= 1;
                @(posedge clk);
                acc_clr <= 0;
                for (s = 0; s < NS; s = s + 1) begin      // one step per cycle
                    in_valid <= 1;
                    cur_s    <= s;
                    in_first <= (st_i[s] == 0);
                    in_lsb   <= (INT_LUT != 0) ? lsb_m[m] : 8'd0;
                    for (j = 0; j < 4; j = j + 1) begin
                        in_a[16*j +: 16]     <= a_m[m*Kp + 4*st_g[s] + j];
                        in_alpha[16*j +: 16] <= alpha_m[(4*st_g[s] + j)*B + st_i[s]];
                        in_zp[16*j +: 16]    <= zp_m[4*st_g[s] + j];
                    end
                    @(posedge clk);
                end
                in_valid <= 0;
                repeat (7) @(posedge clk);
                if (pass == 0)                                // OS-V end result
                    for (n = 0; n < N; n = n + 1) begin
                        checks = checks + 1;
                        if (psum_out[32*n +: 32] !== out_m[m*N + n]) begin
                            errors = errors + 1;
                            if (errors <= 10)
                                $display("MISMATCH out row %0d col %0d: got %h want %h",
                                         m, n, psum_out[32*n +: 32], out_m[m*N + n]);
                        end
                    end
            end
        end
        if (errors == 0) $display("PASS pe_row %0s: M=%0d N=%0d steps=%0d, %0d words checked (OS-V + WS)",
                                  dir, M, N, NS, checks);
        else             $display("FAIL pe_row %0s: %0d errors", dir, errors);
        $finish;
    end
endmodule
`default_nettype wire
