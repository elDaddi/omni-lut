// y = a * 2^-k in FP16, round to nearest even (extension E1).
// The value ladder's extension planes use the last native alpha halved
// k times: an exponent decrement while the result stays normal, a right
// shift with RNE into the subnormal range otherwise. Equal to fp16(a * 2^-k)
// for every finite a (inf / NaN pass through). Combinational.
// Golden: software/omnilut/lut/golden_model/elastic_hw.py exp_shift.
`default_nettype none
module fp16_exp_shift (
    input  wire [15:0] a,
    input  wire [3:0]  k,
    output wire [15:0] y
);
    wire        s = a[15];
    wire [4:0]  e = a[14:10];
    wire [9:0]  f = a[9:0];
    wire [10:0] m = {e != 5'd0, f};
    // subnormal result: shift the 11-bit significand right by sh (>= 1)
    wire [4:0]  sh = (e == 5'd0) ? {1'b0, k} : ({1'b0, k} - e + 5'd1);
    wire [26:0] ext = {m, 16'd0} >> sh;
    wire [10:0] q   = ext[26:16];
    wire [15:0] rem = ext[15:0];
    wire        up  = rem[15] & ((rem[14:0] != 0) | q[0]);
    wire [10:0] r   = q + {10'd0, up};               // 0x400 = smallest normal, same encoding
    assign y = (e == 5'd31 || k == 4'd0) ? a :
               (e > {1'b0, k})            ? {s, e - {1'b0, k}, f} :
                                            {s, 4'd0, r};
endmodule
`default_nettype wire
