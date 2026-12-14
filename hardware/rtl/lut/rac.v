// Read-and-Accumulate (RAC) unit, paper Sec. IV-D, Fig. 9.
// RTL of software/omnilut/lut/pe_rac/pe_rac.py (lut_read + rac_accumulate).
//
// Combinational read of the shared LUT with this column's 4 sign bits
// pattern = s0 s1 s2 s3 (s0 = MSB = first row of the group, 1 = +1):
//   first (plane 0): v = f[pattern]   full 16-entry LUT, z already folded
//                                     in by the LGU (lgu.v stage 3)
//   else, half-LUT:  s0 = 1: v = e[k]          k = pattern[2:0]
//                    s0 = 0: v = -e[~k & 7]    (sign flip, exact)
// No adder in the read: the zero point costs nothing here.
// then one registered FP32 accumulate:
//   en:      acc <= base + fp32(v)        base = psum_in (WS) or acc (OS-V)
//   en+pass: acc <= psum_in               (no read: WS row without a step,
//                                          or OS-V drain down the psum chain)
//   clr:     acc <= +0
`default_nettype none
module rac (
    input  wire         clk,
    input  wire         clr,        // acc <= +0 (takes priority over en)
    input  wire         en,         // do one read-and-accumulate
    input  wire         pass,       // with en: acc <= psum_in
    input  wire         mode_ws,    // 1: base = psum_in (WS chain), 0: base = acc (OS-V)
    input  wire [255:0] lut,        // entry k at [16k+15:16k], see lgu.v
    input  wire         first,
    input  wire [3:0]   pattern,
    input  wire [31:0]  psum_in,
    output reg  [31:0]  acc
);
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [3:0] idx = first ? pattern : {1'b0, s0 ? k : ~k};
    wire [15:0] e   = lut[16*idx +: 16];
    wire        neg = ~first & ~s0;
    wire [15:0] v16 = {e[15] ^ neg, e[14:0]};
    wire [31:0] v32, sum;
    fp16_to_fp32 u_cvt (.a(v16), .y(v32));
    fp_add #(.EW(8), .MW(23)) u_acc (.a(mode_ws ? psum_in : acc), .b(v32), .y(sum));

    always @(posedge clk) begin
        if (clr)     acc <= 32'd0;
        else if (en) acc <= pass ? psum_in : sum;
    end
endmodule
`default_nettype wire
