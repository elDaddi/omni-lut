// Testbench: fp16_to_fix and fix_to_fp32 against the golden model
// (software/omnilut/lut/fixed.py).
//   vvp tb_fix +dir=results/test_vectors/e4_conv
//
// fix_eb<EB>.txt: "a lsb y" per line, FP16 input and EB-bit integer result
// tofp.txt:       "acc lsb y" per line, 32-bit integer input and FP32 result
`timescale 1ns/1ps
`default_nettype none
module tb_fix;
    parameter EB = 16;
    localparam MAXN = 1 << 16;
    reg  [15:0] a;  reg [7:0] l1;  wire [EB-1:0] y1;
    reg  [31:0] acc; reg [7:0] l2; wire [31:0] y2;
    fp16_to_fix #(.EB(EB)) u1 (.a(a), .lsb(l1), .y(y1));
    fix_to_fp32 u2 (.acc(acc), .lsb(l2), .y(y2));
    reg [8*512-1:0] dir, f;
    integer fd, rc, n1, n2, err;
    reg [63:0] va, vl, vy;
    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        err = 0; n1 = 0; n2 = 0;
        $sformat(f, "%0s/fix_eb%0d.txt", dir, EB);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h\n", va, vl, vy);
            if (rc == 3) begin
                a = va[15:0]; l1 = vl[7:0]; #1;
                n1 = n1 + 1;
                if (y1 !== vy[EB-1:0]) begin
                    err = err + 1;
                    if (err <= 10) $display("MISMATCH fix a=%h lsb=%0d: got %h want %h", a, $signed(l1), y1, vy[EB-1:0]);
                end
            end
        end
        $fclose(fd);
        $sformat(f, "%0s/tofp.txt", dir);
        fd = $fopen(f, "r");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h %h %h\n", va, vl, vy);
            if (rc == 3) begin
                acc = va[31:0]; l2 = vl[7:0]; #1;
                n2 = n2 + 1;
                if (y2 !== vy[31:0]) begin
                    err = err + 1;
                    if (err <= 10) $display("MISMATCH tofp acc=%h lsb=%0d: got %h want %h", acc, $signed(l2), y2, vy[31:0]);
                end
            end
        end
        $fclose(fd);
        if (err == 0 && n1 > 0 && n2 > 0) $display("PASS fix EB=%0d: %0d fp16->fix, %0d fix->fp32", EB, n1, n2);
        else $display("FAIL fix EB=%0d: %0d errors (%0d, %0d checked)", EB, err, n1, n2);
        $finish;
    end
endmodule
`default_nettype wire
