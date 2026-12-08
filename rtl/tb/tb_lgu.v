// LGU against the golden model: every (step, activation row) of one test
// vector case, one input per cycle, checking each half-LUT (lut.hex) and
// each zero-point term (z.hex) bit for bit.
//   vvp tb_lgu +dir=results/test_vectors/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_lgu;
    localparam MAXW = 1 << 16;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         in_valid = 0, in_first = 0;
    reg  [63:0] in_a = 0, in_alpha = 0, in_zp = 0;
    wire        out_valid, out_first;
    wire [127:0] out_lut;
    wire [15:0] out_z;
    lgu dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
             .in_a(in_a), .in_alpha(in_alpha), .in_zp(in_zp),
             .out_valid(out_valid), .out_first(out_first), .out_lut(out_lut), .out_z(out_z));

    // golden data
    reg [15:0] a_m [0:MAXW-1];      // M x Kp
    reg [15:0] alpha_m [0:MAXW-1];  // Kp x b
    reg [15:0] zp_m [0:MAXW-1];     // Kp
    reg [15:0] lut_m [0:8*MAXW-1];  // (step, m) x 8
    reg [15:0] z_m [0:MAXW-1];      // (group, m)
    integer st_g [0:MAXW-1], st_i [0:MAXW-1];
    integer M, Kp, N, B, NS, NG;

    reg [8*512-1:0] dir, f;
    integer fd, rc, s, m, j, n_out, n_z, errors, checks;

    task load_dims;
        begin
            $sformat(f, "%0s/dims.txt", dir);
            fd = $fopen(f, "r");
            if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
            rc = $fscanf(fd, "%d %d %d %d %d %d", M, Kp, N, B, NS, NG);
            $fclose(fd);
            $sformat(f, "%0s/steps.txt", dir);
            fd = $fopen(f, "r");
            for (s = 0; s < NS; s = s + 1) rc = $fscanf(fd, "%d %d", st_g[s], st_i[s]);
            $fclose(fd);
        end
    endtask

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        load_dims;
        $sformat(f, "%0s/a.hex", dir);     $readmemh(f, a_m, 0, M*Kp-1);
        $sformat(f, "%0s/alpha.hex", dir); $readmemh(f, alpha_m, 0, Kp*B-1);
        $sformat(f, "%0s/zp.hex", dir);    $readmemh(f, zp_m, 0, Kp-1);
        $sformat(f, "%0s/lut.hex", dir);   $readmemh(f, lut_m, 0, NS*M*8-1);
        $sformat(f, "%0s/z.hex", dir);     $readmemh(f, z_m, 0, NG*M-1);
        errors = 0; checks = 0; n_out = 0; n_z = 0;
        repeat (2) @(posedge clk);
        rst <= 0;
        // one input per cycle: step-major, then activation row
        for (s = 0; s < NS; s = s + 1)
            for (m = 0; m < M; m = m + 1) begin
                @(posedge clk);
                in_valid <= 1;
                in_first <= (st_i[s] == 0);
                for (j = 0; j < 4; j = j + 1) begin
                    in_a[16*j +: 16]     <= a_m[m*Kp + 4*st_g[s] + j];
                    in_alpha[16*j +: 16] <= alpha_m[(4*st_g[s] + j)*B + st_i[s]];
                    in_zp[16*j +: 16]    <= zp_m[4*st_g[s] + j];
                end
            end
        @(posedge clk);
        in_valid <= 0;
        repeat (4) @(posedge clk);
        if (n_out != NS*M) begin
            errors = errors + 1;
            $display("MISMATCH: %0d LUTs out, expected %0d", n_out, NS*M);
        end
        if (errors == 0) $display("PASS lgu %0s: %0d LUTs, %0d z terms, %0d words checked", dir, n_out, n_z, checks);
        else             $display("FAIL lgu %0s: %0d errors", dir, errors);
        $finish;
    end

    // checker: outputs come out in input order
    integer k;
    always @(posedge clk) if (!rst && out_valid) begin
        for (k = 0; k < 8; k = k + 1) begin
            checks = checks + 1;
            if (out_lut[16*k +: 16] !== lut_m[8*n_out + k]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH lut step %0d row %0d entry %0d: got %h want %h",
                             n_out / M, n_out % M, k, out_lut[16*k +: 16], lut_m[8*n_out + k]);
            end
        end
        if (out_first) begin
            checks = checks + 1;
            if (out_z !== z_m[n_z]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH z group-step %0d: got %h want %h", n_z, out_z, z_m[n_z]);
            end
            n_z = n_z + 1;
        end
        n_out = n_out + 1;
    end
endmodule
`default_nettype wire
