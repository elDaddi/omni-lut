// Checks one floating-point unit against results/test_vectors/fp/<unit>.hex.
// Compile with one of -DUNIT_FP16_ADD, -DUNIT_FP16_MUL, -DUNIT_FP32_ADD,
// -DUNIT_FP16_TO_FP32; pass the file with +vec=<path>.
// A NaN expected result accepts any NaN (the RTL returns one canonical NaN).
`timescale 1ns/1ps
`default_nettype none
module tb_fp;
`ifdef UNIT_FP32_ADD
    localparam W = 32, EW = 8, MW = 23, YW = 32;
`elsif UNIT_FP16_TO_FP32
    localparam W = 16, EW = 5, MW = 10, YW = 32;
`else
    localparam W = 16, EW = 5, MW = 10, YW = 16;
`endif
    reg  [W-1:0]  a, b;
    reg  [YW-1:0] want;
    wire [YW-1:0] got;

`ifdef UNIT_FP16_MUL
    fp_mul #(.EW(EW), .MW(MW)) dut (.a(a), .b(b), .y(got));
`elsif UNIT_FP16_TO_FP32
    fp16_to_fp32 dut (.a(a), .y(got));
`else
    fp_add #(.EW(EW), .MW(MW)) dut (.a(a), .b(b), .y(got));
`endif

    function is_nan(input [YW-1:0] x);
        if (YW == 16) is_nan = (x[14:10] == 5'h1f) && (x[9:0] != 0);
        else          is_nan = (x[30:23] == 8'hff) && (x[22:0] != 0);
    endfunction

    integer fd, rc, n, errors;
    reg [1023:0] path;
    initial begin
        if (!$value$plusargs("vec=%s", path)) begin
            $display("FAIL: give +vec=<file>");
            $finish;
        end
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("FAIL: cannot open %0s", path);
            $finish;
        end
        n = 0; errors = 0; b = 0;
        while (!$feof(fd)) begin
`ifdef UNIT_FP16_TO_FP32
            rc = $fscanf(fd, "%h %h\n", a, want);
            if (rc == 2) begin
`else
            rc = $fscanf(fd, "%h %h %h\n", a, b, want);
            if (rc == 3) begin
`endif
                #1;
                n = n + 1;
                if (!(got === want || (is_nan(want) && is_nan(got)))) begin
                    errors = errors + 1;
                    if (errors <= 10)
                        $display("MISMATCH a=%h b=%h got=%h want=%h", a, b, got, want);
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("PASS %0d vectors", n);
        else             $display("FAIL %0d of %0d vectors", errors, n);
        $finish;
    end
endmodule
`default_nettype wire
