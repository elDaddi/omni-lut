// BQU against the golden model (software/omnilut/lut/golden_model/bqu.py): streams
// the T tokens of one case, one per cycle, and checks every token's bit-planes
// and (Value path) zp and alpha bit for bit.
//   iverilog -Ptb_bqu.D=64 ...;  vvp tb_bqu +dir=results/test_vectors/bqu/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_bqu;
    parameter D = 64;
    parameter BMAX = 4;
    localparam MAXT = 1024;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg                  in_valid = 0, in_path = 0;
    reg  [2:0]           in_bits = 0;
    reg  [16*D-1:0]      in_x = 0;
    reg  [16*D-1:0]      kzp [0:0];
    reg  [16*D*BMAX-1:0] kal [0:0];
    wire                 out_valid;
    wire [D*BMAX-1:0]    out_signs;
    wire [15:0]          out_zp;
    wire [16*BMAX-1:0]   out_alpha;
    bqu #(.D(D), .BMAX(BMAX)) dut (
        .clk(clk), .rst(rst), .in_valid(in_valid), .in_path(in_path), .in_bits(in_bits),
        .in_x(in_x), .key_zp(kzp[0]), .key_alpha(kal[0]),
        .out_valid(out_valid), .out_signs(out_signs), .out_zp(out_zp), .out_alpha(out_alpha));

    reg [16*D-1:0]    x_m     [0:MAXT-1];
    reg [D*BMAX-1:0]  sg_m    [0:MAXT-1];
    reg [15:0]        zp_m    [0:MAXT-1];
    reg [16*BMAX-1:0] alpha_m [0:MAXT-1];
    reg [8*512-1:0] dir, f;
    integer fd, rc, T, DD, BB, P, BITS, t, n_out, errors;

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        $sformat(f, "%0s/dims.txt", dir);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        rc = $fscanf(fd, "%d %d %d %d %d", T, DD, BB, P, BITS);
        $fclose(fd);
        if (DD != D || BB != BMAX) begin
            $display("FAIL: case has D=%0d BMAX=%0d, testbench built for D=%0d BMAX=%0d", DD, BB, D, BMAX);
            $finish;
        end
        $sformat(f, "%0s/x.hex", dir);         $readmemh(f, x_m, 0, T-1);
        $sformat(f, "%0s/signs.hex", dir);     $readmemh(f, sg_m, 0, T-1);
        $sformat(f, "%0s/zp.hex", dir);        $readmemh(f, zp_m, 0, T-1);
        $sformat(f, "%0s/alpha.hex", dir);     $readmemh(f, alpha_m, 0, T-1);
        $sformat(f, "%0s/key_zp.hex", dir);    $readmemh(f, kzp);
        $sformat(f, "%0s/key_alpha.hex", dir); $readmemh(f, kal);
        errors = 0; n_out = 0;
        repeat (2) @(posedge clk);
        rst <= 0;
        for (t = 0; t < T; t = t + 1) begin
            @(posedge clk);
            in_valid <= 1; in_path <= P; in_bits <= BITS; in_x <= x_m[t];
        end
        @(posedge clk);
        in_valid <= 0;
        repeat (BMAX + 8) @(posedge clk);
        if (n_out != T) begin
            errors = errors + 1;
            $display("MISMATCH: %0d tokens out, expected %0d", n_out, T);
        end
        if (errors == 0) $display("PASS bqu %0s: %0d tokens, D=%0d, %0s path", dir, T, D, P ? "Key" : "Value");
        else             $display("FAIL bqu %0s: %0d errors", dir, errors);
        $finish;
    end

    always @(negedge clk) if (!rst && out_valid) begin
        if (out_signs !== sg_m[n_out] || out_zp !== zp_m[n_out] || out_alpha !== alpha_m[n_out]) begin
            errors = errors + 1;
            if (errors <= 5)
                $display("MISMATCH token %0d: signs got %h want %h | zp %h/%h | alpha %h/%h", n_out,
                         out_signs, sg_m[n_out], out_zp, zp_m[n_out], out_alpha, alpha_m[n_out]);
        end
        n_out = n_out + 1;
    end
endmodule
`default_nettype wire
