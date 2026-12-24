// FP16 to EB-bit two's complement integer on the grid 2^lsb. Combinational.
// Bit-exact with fix() in software/omnilut/lut/fixed.py.
//
//   y = a / 2^lsb, rounded to nearest even
//
// a = sig * 2^(ee - 25), so the significand is shifted by sh = ee - 25 - lsb:
// left if sh >= 0, right with rounding if sh < 0.
//
// lsb is chosen per activation row so that y fits in EB bits (fixed.choose_lsb);
// there is no saturation. Inf and NaN are not supported.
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

    // sh >= 0: left shift
    wire [5:0]    shl = (sh > 10'sd63) ? 6'd63 : sh[5:0];
    wire [EB+10:0] up = {{EB{1'b0}}, sig} << shl;

    // sh < 0: right shift by r = -sh with rounding; r > 22 gives 0
    wire [9:0]  r    = -sh;
    wire [4:0]  rs   = (r > 10'd22) ? 5'd23 : r[4:0];
    wire [33:0] x    = {sig, 23'd0} >> rs;            // result x[33:23], guard x[22], sticky x[21:0]
    wire [10:0] q    = x[33:23];
    wire        rnd  = x[22] & ((|x[21:0]) | q[0]);
    wire [11:0] dn   = {1'b0, q} + {11'd0, rnd};

    wire [EB-1:0] mag = sh[9] ? {{(EB > 12 ? EB-12 : 0){1'b0}}, dn[(EB > 12 ? 11 : EB-1):0]}
                              : up[EB-1:0];
    assign y = s ? (~mag + 1'b1) : mag;
endmodule
`default_nettype wire
