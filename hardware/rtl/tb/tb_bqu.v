// Testbench: BQU against the golden model.
//
// Streams the T tokens of one case and compares every token's bit-planes, zp and
// alpha, and its latency. The first half goes in back to back, the second half
// with idle cycles in between. Inputs are X when idle, and so are Key constants
// that no stage asked for, so a value used in the wrong stage shows up as a
// mismatch. Key cases can mix several calibration sets (set.txt).
//   iverilog -Ptb_bqu.D=64 ...
//   vvp tb_bqu +dir=results/test_vectors/bqu/<case>
`timescale 1ns/1ps
`default_nettype none
module tb_bqu;
    parameter D = 64;
    parameter BMAX = 5;
    parameter VEXT = 0;           // E1: Value planes per token from planes.txt
    localparam SW = 5;
    localparam MAXT = 1024;
    localparam LAT = $clog2(D) + 3 + BMAX;     // tree levels, zp/delta, alpha, r, bit-planes

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg                  in_valid = 0, in_path = 0;
    reg  [2:0]           in_bits = 0;
    reg  [3:0]           in_planes = 0;
    reg  [16*D-1:0]      in_x = 0;
    reg  [SW-1:0]        in_set = 0;
    wire [BMAX:0]        key_req;
    wire [SW*(BMAX+1)-1:0] key_set;
    reg  [16*D-1:0]      kzp [0:31];           // calibration buffer: one entry per set
    reg  [16*D*BMAX-1:0] kal [0:31];
    // each stage reads its own bank; not requested = X
    wire [16*D-1:0]      key_zp = key_req[0] ? kzp[key_set[0 +: SW]] : {16*D{1'bx}};
    reg  [16*D*BMAX-1:0] key_alpha, kw;
    integer kp, kc;
    always @* begin
        key_alpha = {16*D*BMAX{1'bx}};
        for (kp = 0; kp < BMAX; kp = kp + 1) if (key_req[1+kp]) begin
            kw = kal[key_set[SW*(1+kp) +: SW]];
            for (kc = 0; kc < D; kc = kc + 1)
                key_alpha[16*(kc*BMAX + kp) +: 16] = kw[16*(kc*BMAX + kp) +: 16];
        end
    end
    wire                 out_valid;
    wire [D*BMAX-1:0]    out_signs;
    wire [15:0]          out_zp;
    wire [16*BMAX-1:0]   out_alpha;
    bqu #(.D(D), .BMAX(BMAX), .VEXT(VEXT)) dut (
        .clk(clk), .rst(rst), .in_valid(in_valid), .in_path(in_path), .in_bits(in_bits), .in_planes(in_planes),
        .in_set(in_set), .in_x(in_x), .key_req(key_req), .key_set(key_set),
        .key_zp(key_zp), .key_alpha(key_alpha),
        .out_valid(out_valid), .out_signs(out_signs), .out_zp(out_zp), .out_alpha(out_alpha));

    reg [16*D-1:0]    x_m     [0:MAXT-1];
    reg [D*BMAX-1:0]  sg_m    [0:MAXT-1];
    reg [15:0]        zp_m    [0:MAXT-1];
    reg [16*BMAX-1:0] alpha_m [0:MAXT-1];
    reg [8*512-1:0] dir, f;
    integer fd, rc, T, DD, BB, P, BITS, NSETS, t, g, n_out, errors, cyc;
    integer t_in [0:MAXT-1];                   // cycle in which each token was sampled
    integer set_m [0:MAXT-1];
    integer pl_m  [0:MAXT-1];

    initial begin
        if (!$value$plusargs("dir=%s", dir)) begin $display("FAIL: give +dir=<case>"); $finish; end
        $sformat(f, "%0s/dims.txt", dir);
        fd = $fopen(f, "r");
        if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
        rc = $fscanf(fd, "%d %d %d %d %d %d", T, DD, BB, P, BITS, NSETS);
        $fclose(fd);
        if (DD != D || BB != BMAX) begin
            $display("FAIL: case has D=%0d BMAX=%0d, testbench built for D=%0d BMAX=%0d", DD, BB, D, BMAX);
            $finish;
        end
        $sformat(f, "%0s/x.hex", dir);         $readmemh(f, x_m, 0, T-1);
        $sformat(f, "%0s/signs.hex", dir);     $readmemh(f, sg_m, 0, T-1);
        $sformat(f, "%0s/zp.hex", dir);        $readmemh(f, zp_m, 0, T-1);
        $sformat(f, "%0s/alpha.hex", dir);     $readmemh(f, alpha_m, 0, T-1);
        $sformat(f, "%0s/key_zp.hex", dir);    $readmemh(f, kzp, 0, NSETS-1);
        $sformat(f, "%0s/key_alpha.hex", dir); $readmemh(f, kal, 0, NSETS-1);
        $sformat(f, "%0s/set.txt", dir);
        fd = $fopen(f, "r");
        for (t = 0; t < T; t = t + 1) rc = $fscanf(fd, "%d", set_m[t]);
        $fclose(fd);
        for (t = 0; t < T; t = t + 1) pl_m[t] = BITS;
        if (VEXT != 0) begin
            $sformat(f, "%0s/planes.txt", dir);
            fd = $fopen(f, "r");
            if (fd == 0) begin $display("FAIL: cannot open %0s", f); $finish; end
            for (t = 0; t < T; t = t + 1) rc = $fscanf(fd, "%d", pl_m[t]);
            $fclose(fd);
        end
        errors = 0; n_out = 0;
        repeat (2) @(posedge clk);
        rst <= 0;
        for (t = 0; t < T; t = t + 1) begin
            @(posedge clk);
            in_valid <= 1; in_path <= P; in_bits <= BITS; in_x <= x_m[t]; in_set <= set_m[t]; in_planes <= pl_m[t];
            t_in[t] = cyc + 1;
            if (t >= T/2) for (g = 0; g < t % 4; g = g + 1) begin @(posedge clk); idle; end
        end
        @(posedge clk);
        idle;
        repeat (LAT + 4) @(posedge clk);
        if (n_out != T) begin
            errors = errors + 1;
            $display("MISMATCH: %0d tokens out, expected %0d", n_out, T);
        end
        if (errors == 0) $display("PASS bqu %0s: %0d tokens, D=%0d, %0s path, latency %0d", dir, T, D, P ? "Key" : "Value", LAT);
        else             $display("FAIL bqu %0s: %0d errors", dir, errors);
        $finish;
    end

    task idle;
        begin
            in_valid <= 0; in_path <= 1'bx; in_bits <= 3'bx; in_set <= {SW{1'bx}}; in_planes <= 4'bx; in_x <= {16*D{1'bx}};
        end
    endtask

    initial cyc = 0;
    always @(posedge clk) cyc <= cyc + 1;

    always @(negedge clk) if (!rst && out_valid) begin
        if (cyc - t_in[n_out] != LAT) begin
            errors = errors + 1;
            if (errors <= 5) $display("MISMATCH token %0d: latency %0d, want %0d", n_out, cyc - t_in[n_out], LAT);
        end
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
