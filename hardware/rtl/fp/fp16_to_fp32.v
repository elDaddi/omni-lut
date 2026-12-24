// FP16 to FP32 conversion. Combinational and exact: every FP16 value, also a
// subnormal one, is a normal FP32 value. NaN becomes the canonical quiet NaN.
`default_nettype none
module fp16_to_fp32 (
    input  wire [15:0] a,
    output reg  [31:0] y
);
    wire       s = a[15];
    wire [4:0] e = a[14:10];
    wire [9:0] f = a[9:0];
    reg  [9:0] fn;
    reg  [7:0] es;
    integer lz, i;
    always @* begin
        lz = 0;
        for (i = 0; i < 10; i = i + 1)
            if (f[i]) lz = 9 - i;                 // leading zeros of f
        fn = f << (lz + 1);                       // remove the leading one
        es = 112 - lz;                            // biased FP32 exponent of a subnormal
        if (e == 5'h1f)
            y = (f != 0) ? 32'h7fc00000 : {s, 8'hff, 23'd0};
        else if (e == 0 && f == 0)
            y = {s, 31'd0};
        else if (e == 0)                          // subnormal
            y = {s, es, fn, 13'd0};
        else
            y = {s, e + 8'd112, f, 13'd0};
    end
endmodule
`default_nettype wire
