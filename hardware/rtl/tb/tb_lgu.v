// Testbench: LGU against the golden model.
//
// Feeds every (step, activation row) of one case, one per cycle, and compares
// all 16 entries of each output table with lut16.hex.
//   vvp tb_lgu +dir=results/test_vectors/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_lgu;
    localparam MAXW = 1 << 16;
    parameter ALPHA_MB = 10;      // fraction bits of the scales, 10 = all
    parameter INT_LUT = 0;        // 1 = integer LUT, vectors from export_e4_vectors.py
    parameter EB = 16, AB = 32, PREINV = 0;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         in_valid = 0, in_first = 0;
    reg  [63:0] in_a = 0, in_alpha = 0, in_zp = 0;
    reg  [7:0]  in_lsb = 0;
    wire        out_valid, out_first;
    wire [16*EB-1:0] out_lut;
    lgu #(.ALPHA_MB(ALPHA_MB), .INT_LUT(INT_LUT), .EB(EB), .PREINV(PREINV)) dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
             .in_a(in_a), .in_alpha(in_alpha), .in_zp(in_zp), .in_lsb(in_lsb),
             .out_valid(out_valid), .out_first(out_first), .out_lut(out_lut));

    // ---------------- golden data ----------------
    reg [15:0] a_m [0:MAXW-1];      // M x Kp
    reg [15:0] alpha_m [0:MAXW-1];  // Kp x b
    reg [15:0] zp_m [0:MAXW-1];     // Kp
    reg [EB-1:0] lut_m [0:16*MAXW-1]; // (step, m) x 16
    reg [7:0]  lsb_m [0:MAXW-1];    // grid exponent per activation row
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
        $sformat(f, "%0s/lut16.hex", dir); $readmemh(f, lut_m, 0, NS*M*16-1);
        if (INT_LUT != 0) begin $sformat(f, "%0s/lsb.hex", dir); $readmemh(f, lsb_m, 0, M-1); end
        errors = 0; checks = 0; n_out = 0; n_z = 0;
        repeat (2) @(posedge clk);
        rst <= 0;
        // for each step, all activation rows
        for (s = 0; s < NS; s = s + 1)
            for (m = 0; m < M; m = m + 1) begin
                @(posedge clk);
                in_valid <= 1;
                in_first <= (st_i[s] == 0);
                in_lsb   <= (INT_LUT != 0) ? lsb_m[m] : 8'd0;
                for (j = 0; j < 4; j = j + 1) begin
                    in_a[16*j +: 16]     <= a_m[m*Kp + 4*st_g[s] + j];
                    in_alpha[16*j +: 16] <= alpha_m[(4*st_g[s] + j)*B + st_i[s]];
                    in_zp[16*j +: 16]    <= zp_m[4*st_g[s] + j];
                end
            end
        @(posedge clk);
        in_valid <= 0;
        repeat (5) @(posedge clk);
        if (n_out != NS*M) begin
            errors = errors + 1;
            $display("MISMATCH: %0d LUTs out, expected %0d", n_out, NS*M);
        end
        if (n_z != NG*M) begin
            errors = errors + 1;
            $display("MISMATCH: %0d plane-0 LUTs out, expected %0d", n_z, NG*M);
        end
        if (errors == 0) $display("PASS lgu %0s: %0d LUTs (%0d with z folded), %0d words checked", dir, n_out, n_z, checks);
        else             $display("FAIL lgu %0s: %0d errors", dir, errors);
        $finish;
    end

    // ---------------- checker: tables come out in input order ----------------
    integer k;
    always @(posedge clk) if (!rst && out_valid) begin
        for (k = 0; k < 16; k = k + 1) begin
            checks = checks + 1;
            if (out_lut[EB*k +: EB] !== lut_m[16*n_out + k]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH lut step %0d row %0d entry %0d (first=%0d): got %h want %h",
                             n_out / M, n_out % M, k, out_first, out_lut[EB*k +: EB], lut_m[16*n_out + k]);
            end
        end
        if (out_first) n_z = n_z + 1;
        n_out = n_out + 1;
    end
endmodule
`default_nettype wire
