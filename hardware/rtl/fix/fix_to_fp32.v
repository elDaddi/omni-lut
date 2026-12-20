// E4 (extension): signed integer accumulator -> FP32, once per output.
//   y = round_half_even_fp32(acc * 2^lsb)
// RTL of software/omnilut/lut/fixed.py to_fp32(). acc is the AB-bit RAC /
// accumulator word sign-extended to 32 bits. Assumes a normal FP32 result
// (lsb from fixed.choose_lsb keeps it there); 0 -> +0.
`default_nettype none
module fix_to_fp32 (
    input  wire [31:0]        acc,
    input  wire signed [7:0]  lsb,
    output wire [31:0]        y
);
    wire        s   = acc[31];
    wire [31:0] mag = s ? (~acc + 1'b1) : acc;         // |acc| <= 2^31
    // leading-zero count
    reg  [5:0]  lz;
    integer i;
    always @* begin
        lz = 6'd32;
        for (i = 0; i < 32; i = i + 1)
            if (mag[i]) lz = 31 - i;
    end
    wire [31:0] nrm = mag << lz[4:0];                  // leading 1 at bit 31
    wire [22:0] man = nrm[30:8];
    wire        rnd = nrm[7] & ((|nrm[6:0]) | man[0]);
    wire [23:0] mr  = {1'b0, man} + {23'd0, rnd};      // carry -> mantissa 0, exponent + 1
    wire signed [9:0] e = 10'sd158 - {4'd0, lz} + {{2{lsb[7]}}, lsb} + {9'd0, mr[23]};  // 127 + 31 - lz + lsb
    assign y = (mag == 32'd0) ? 32'd0 : {s, e[7:0], mr[22:0]};
endmodule
`default_nettype wire
