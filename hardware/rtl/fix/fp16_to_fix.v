// E4 (extension): FP16 -> signed fixed point on the grid 2^lsb.
//   y = round_half_even(a / 2^lsb) as an EB-bit two's complement integer
// RTL of software/omnilut/lut/fixed.py fix(). lsb is a signed 8-bit exponent
// chosen per activation row (fixed.choose_lsb) so that |y| < 2^(EB-1): no
// saturation logic (an out-of-range y wraps). Inf / NaN are not handled
// (the LGU never makes them from finite FP16 inputs in range).
// value = sig * 2^(ee - 25), sig = {exp != 0, frac}, ee = max(exp, 1)
// sh = ee - 25 - lsb: sh >= 0 -> sig << sh; sh < 0 -> sig >> -sh with RNE.
`default_nettype none
module fp16_to_fix #(
    parameter EB = 16
) (
    input  wire [15:0]        a,
    input  wire signed [7:0]  lsb,
    output wire [EB-1:0]      y
);
    wire        s    = a[15];
    wire [4:0]  ex   = a[14:10];
    wire [10:0] sig  = {ex != 5'd0, a[9:0]};
    wire signed [9:0] ee = (ex == 5'd0) ? 10'sd1 : {5'd0, ex};
    wire signed [9:0] sh = ee - 10'sd25 - {{2{lsb[7]}}, lsb};

    // left shift (sh >= 0), at most EB-1 useful positions
    wire [5:0]    shl = (sh > 10'sd63) ? 6'd63 : sh[5:0];
    wire [EB+10:0] up = {{EB{1'b0}}, sig} << shl;

    // right shift with round-half-even (sh < 0), r = -sh, r > 22 -> 0
    wire [9:0]  r    = -sh;
    wire [4:0]  rs   = (r > 10'd22) ? 5'd23 : r[4:0];
    wire [33:0] x    = {sig, 23'd0} >> rs;            // q = x[33:23], guard x[22], sticky x[21:0]
    wire [10:0] q    = x[33:23];
    wire        rnd  = x[22] & ((|x[21:0]) | q[0]);
    wire [11:0] dn   = {1'b0, q} + {11'd0, rnd};

    wire [EB-1:0] mag = sh[9] ? {{(EB > 12 ? EB-12 : 0){1'b0}}, dn[(EB > 12 ? 11 : EB-1):0]}
                              : up[EB-1:0];
    assign y = s ? (~mag + 1'b1) : mag;
endmodule
`default_nettype wire
