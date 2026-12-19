// E10: the mantissa-limited multiplier fp_mul #(.BW(BW)) against the full
// FP16 multiplier (itself bit-exact vs PyTorch, tb_fp.v). b runs over EVERY
// FP16 pattern whose low 10-BW fraction bits are zero (all on-grid scales:
// normals, on-grid subnormal fields, zeros, inf, NaN); a over special values
// plus NA random patterns. Must agree bit for bit.
//   iverilog -Ptb_fp_mul_e10.BW=3 tb_fp_mul_e10.v fp_mul.v ; vvp a.out
`timescale 1ns/1ps
`default_nettype none
module tb_fp_mul_e10;
    parameter BW = 3;
    parameter NA = 4000;
    reg  [15:0] a, b;
    wire [15:0] y_e10, y_full;
    fp_mul #(.EW(5), .MW(10), .BW(BW)) u_e10  (.a(a), .b(b), .y(y_e10));
    fp_mul #(.EW(5), .MW(10))          u_full (.a(a), .b(b), .y(y_full));

    integer i, k, errors, checks, seed;
    reg [15:0] sa [0:15];
    initial begin
        sa[0] = 16'h0000; sa[1] = 16'h8000; sa[2] = 16'h0001; sa[3] = 16'h03ff;
        sa[4] = 16'h0400; sa[5] = 16'h3c00; sa[6] = 16'h3bff; sa[7] = 16'h7bff;
        sa[8] = 16'h7c00; sa[9] = 16'hfc00; sa[10] = 16'h7e00; sa[11] = 16'h3555;
        sa[12] = 16'h0200; sa[13] = 16'h07ff; sa[14] = 16'hc3ff; sa[15] = 16'h1234;
        errors = 0; checks = 0; seed = 1;
        for (k = 0; k < (1 << (6 + BW)); k = k + 1) begin
            b = {k[5+BW:0], {(10-BW){1'b0}}};
            for (i = 0; i < NA + 16; i = i + 1) begin
                a = (i < 16) ? sa[i] : $random(seed);
                #1;
                checks = checks + 1;
                if (y_e10 !== y_full) begin
                    errors = errors + 1;
                    if (errors <= 10) $display("MISMATCH a=%h b=%h e10=%h full=%h", a, b, y_e10, y_full);
                end
            end
        end
        if (errors == 0) $display("PASS fp_mul BW=%0d: %0d products (all %0d on-grid b) identical to the full FP16 multiplier", BW, checks, 1 << (6 + BW));
        else             $display("FAIL fp_mul BW=%0d: %0d of %0d differ", BW, errors, checks);
        $finish;
    end
endmodule
`default_nettype wire
