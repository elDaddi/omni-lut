// Floating-point multiplier (IEEE 754, round to nearest even). Combinational.
//
//   EW = exponent bits, MW = stored fraction bits (FP16: EW = 5, MW = 10)
//
// Method: multiply the significands exactly, move the leading one to the top,
// shift right again if the result is subnormal (lost bits go into the sticky
// bit), round, pack.
//
// Special cases: signed zeros; subnormal inputs and outputs are supported;
// inf * 0 = NaN; every NaN result is the canonical quiet NaN.
// Gives the same bits as a PyTorch float16 multiply on the CPU.
//
// BW < MW: use only the top BW fraction bits of b, which makes the product a
// smaller (MW+1) x (BW+1) multiply. The result equals the full multiplier when
// the unused low bits of b are 0, as for mantissa-limited scales
// (round_mantissa in software/omnilut/quant/outliers.py). Default BW = MW.
`default_nettype none
module fp_mul #(
    parameter EW = 5,
    parameter MW = 10,
    parameter BW = MW                   // fraction bits of b that are used, 1..MW
) (
    input  wire [EW+MW:0] a,
    input  wire [EW+MW:0] b,
    output reg  [EW+MW:0] y
);
    localparam W    = EW + MW + 1;
    localparam EMAX = (1 << EW) - 1;
    localparam BIAS = (1 << (EW - 1)) - 1;
    localparam PW   = 2 * MW + 2;               // product width

    wire          sa = a[W-1],          sb = b[W-1];
    wire [EW-1:0] ea = a[W-2:MW],       eb = b[W-2:MW];
    wire [MW-1:0] fa = a[MW-1:0],       fb0 = b[MW-1:0];
    wire [MW-1:0] fb;                   // fraction of b as used
    wire a_nan = (ea == EMAX) && (fa != 0);
    wire b_nan = (eb == EMAX) && (fb != 0);
    wire a_inf = (ea == EMAX) && (fa == 0);
    wire b_inf = (eb == EMAX) && (fb == 0);
    wire a_zero = (ea == 0) && (fa == 0);
    wire b_zero = (eb == 0) && (fb == 0);
    wire sy = sa ^ sb;

    wire [MW:0]   ma = {ea != 0, fa};
    wire [PW-1:0] p;                    // value = p * 2^(ea1 + eb1 - 2*BIAS - 2*MW)
    generate
        if (BW >= MW) begin : g_full    // full multiplier
            wire [MW:0] mb = {eb != 0, fb0};
            assign fb = fb0;
            assign p  = ma * mb;
        end else begin : g_e10          // (MW+1) x (BW+1) multiplier
            wire [BW:0]      mb = {eb != 0, fb0[MW-1 -: BW]};
            wire [MW+BW+1:0] pm = ma * mb;
            assign fb = {fb0[MW-1 -: BW], {(MW-BW){1'b0}}};
            assign p  = {pm, {(MW-BW){1'b0}}};
        end
    endgenerate

    reg  [PW-1:0] n;                    // product with its leading one at bit PW-1
    reg  [PW-1:0] t;
    reg  [MW+1:0] r;
    reg           g, rs, st, rup;
    reg  [EW-1:0] eo;
    integer e, lz, sh, i;               // e = biased exponent of n
    always @* begin
        lz = 0;
        for (i = 0; i < PW; i = i + 1)
            if (p[i]) lz = PW - 1 - i;
        n = p << lz;
        e = (ea == 0 ? 1 : ea) + (eb == 0 ? 1 : eb) - BIAS + 1 - lz;
        // subnormal result: shift right to the minimum exponent
        t = n;
        if (e < 1) begin
            sh = 1 - e;
            if (sh >= PW) begin
                t = {{(PW-1){1'b0}}, |n};
            end else begin
                t = n >> sh;
                for (i = 0; i < PW; i = i + 1)
                    if (i < sh && n[i]) t[0] = 1'b1;
            end
            e = 1;
        end
        // top MW+1 bits = mantissa, below them guard, round and sticky
        g   = t[PW-MW-2];
        rs  = t[PW-MW-3];
        st  = 1'b0;
        for (i = 0; i < PW - MW - 3; i = i + 1)
            if (t[i]) st = 1'b1;
        rup = g & (rs | st | t[PW-MW-1]);
        r   = {1'b0, t[PW-1:PW-MW-1]} + rup;
        if (r[MW+1]) begin
            r = r >> 1;
            e = e + 1;
        end
        eo = e;

        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero))
            y = {1'b0, {EW{1'b1}}, 1'b1, {(MW-1){1'b0}}};
        else if (a_inf || b_inf)
            y = {sy, {EW{1'b1}}, {MW{1'b0}}};
        else if (a_zero || b_zero)
            y = {sy, {(W-1){1'b0}}};
        else if (e >= EMAX)
            y = {sy, {EW{1'b1}}, {MW{1'b0}}};
        else
            y = {sy, r[MW] ? eo : {EW{1'b0}}, r[MW-1:0]};
    end
endmodule
`default_nettype wire
