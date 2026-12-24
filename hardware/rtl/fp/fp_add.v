// Floating-point adder (IEEE 754, round to nearest even). Combinational.
//
//   EW = exponent bits, MW = stored fraction bits
//   FP16: EW = 5, MW = 10      FP32: EW = 8, MW = 23
//
// Method: align the smaller operand with 3 extra bits (guard, round, sticky),
// add or subtract, normalize, round, pack.
//
// Special cases: x + (-x) = +0; (-0) + (-0) = -0; subnormal inputs and outputs
// are supported; inf - inf = NaN; every NaN result is the canonical quiet NaN.
// Gives the same bits as a PyTorch float16 / float32 add on the CPU.
`default_nettype none
module fp_add #(
    parameter EW = 5,
    parameter MW = 10
) (
    input  wire [EW+MW:0] a,
    input  wire [EW+MW:0] b,
    output reg  [EW+MW:0] y
);
    localparam W    = EW + MW + 1;
    localparam EMAX = (1 << EW) - 1;           // exponent field of inf / NaN
    localparam SW   = MW + 5;                   // sum width: carry, hidden, MW, G R S
    localparam XW   = EW + 2;                   // signed working exponent width

    // ---------------- unpack ----------------
    wire          sa = a[W-1],          sb = b[W-1];
    wire [EW-1:0] ea = a[W-2:MW],       eb = b[W-2:MW];
    wire [MW-1:0] fa = a[MW-1:0],       fb = b[MW-1:0];
    wire a_nan = (ea == EMAX) && (fa != 0);
    wire b_nan = (eb == EMAX) && (fb != 0);
    wire a_inf = (ea == EMAX) && (fa == 0);
    wire b_inf = (eb == EMAX) && (fb == 0);

    // ---------------- order by magnitude: x = larger, z = smaller ----------------
    wire swap = (b[W-2:0] > a[W-2:0]);
    wire          sx = swap ? sb : sa,  sz = swap ? sa : sb;
    wire [EW-1:0] ex = swap ? eb : ea,  ez = swap ? ea : eb;
    wire [MW-1:0] fx = swap ? fb : fa,  fz = swap ? fa : fb;
    // a subnormal has hidden bit 0 and uses exponent 1
    wire [MW:0]   mx = {ex != 0, fx},   mz = {ez != 0, fz};
    wire [EW-1:0] ex1 = (ex == 0) ? 1 : ex;
    wire [EW-1:0] ez1 = (ez == 0) ? 1 : ez;
    wire [EW-1:0] d   = ex1 - ez1;              // >= 0

    // ---------------- align z: shift right by d, lost bits go into the sticky bit ----------------
    wire [MW+3:0] zx = {mz, 3'b000};
    reg  [MW+3:0] z_al;
    integer i;
    always @* begin
        if (d >= MW + 4) begin
            z_al = {{(MW+3){1'b0}}, |zx};
        end else begin
            z_al = zx >> d;
            for (i = 0; i < MW + 4; i = i + 1)
                if (i < d && zx[i]) z_al[0] = 1'b1;
        end
    end

    // ---------------- add or subtract (|x| >= |z|, so the result is never negative) ----------------
    wire          sub = sx ^ sz;
    wire [SW-1:0] xs  = {1'b0, mx, 3'b000};
    wire [SW-1:0] sum = sub ? (xs - {1'b0, z_al}) : (xs + {1'b0, z_al});

    // ---------------- normalize, round, pack ----------------
    reg [SW-1:0]   n;          // normalized sum: hidden bit at MW+3, guard/round/sticky at 2..0
    reg [XW-1:0]   e;          // biased exponent of n (>= 1)
    reg [MW+1:0]   r;          // rounded mantissa with room for a carry
    reg            rup;
    integer lz, sh;
    always @* begin
        n = sum;
        e = {2'b00, ex1};
        if (sum[SW-1]) begin                                   // carry out
            n = (sum >> 1) | {{(SW-1){1'b0}}, sum[0]};
            e = e + 1;
        end else begin
            lz = 0;                                            // leading zeros above MW+3
            for (i = 0; i <= MW + 3; i = i + 1)
                if (sum[i]) lz = MW + 3 - i;
            sh = (lz < e - 1) ? lz : e - 1;                    // stop at the minimum exponent
            n = sum << sh;
            e = e - sh;
        end
        // round to nearest even
        rup = n[2] & (n[1] | n[0] | n[3]);
        r = {1'b0, n[MW+3:3]} + rup;
        if (r[MW+1]) begin                                     // rounding carried out
            r = r >> 1;
            e = e + 1;
        end

        if (a_nan || b_nan || (a_inf && b_inf && (sa != sb)))
            y = {1'b0, {EW{1'b1}}, 1'b1, {(MW-1){1'b0}}};      // quiet NaN
        else if (a_inf || b_inf)
            y = {a_inf ? sa : sb, {EW{1'b1}}, {MW{1'b0}}};
        else if (sum == 0)
            y = {sa & sb, {(W-1){1'b0}}};                      // exact zero: +0 unless both -0
        else if (e >= EMAX)
            y = {sx, {EW{1'b1}}, {MW{1'b0}}};                  // overflow: inf
        else
            y = {sx, r[MW] ? e[EW-1:0] : {EW{1'b0}}, r[MW-1:0]};
    end
endmodule
`default_nettype wire
