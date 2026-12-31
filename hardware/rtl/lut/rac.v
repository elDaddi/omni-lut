// Read-and-Accumulate unit (RAC), paper Sec. IV-D, Fig. 9.
// Bit-exact with software/omnilut/lut/pe_rac/pe_rac.py.
//
// Reads one LUT entry with 4 sign bits and adds it to a partial sum, in one cycle.
//
//   read         first = 1 (plane 0): v = lut[pattern]   (z is already in the entry)
//                first = 0, s0 = 1:   v =  lut[k]        k = pattern[2:0]
//                first = 0, s0 = 0:   v = -lut[~k]       (sign flip)
//   accumulate   en:          acc <= base + v   base = psum_in (WS) or acc (OS-V)
//                en and pass: acc <= psum_in    (WS row without a step)
//                clr:         acc <= +0
//
// Options, all off by default
//   INT_LUT = 1   integer entries (extension E3, software/omnilut/lut/fixed.py): the
//                 accumulator is an AB-bit integer adder that wraps, and -v is
//                 formed as ~v plus a carry-in. acc and psum_in stay 32 bits wide,
//                 holding the sign-extended AB-bit sum.
//   PREINV = 1    the pattern's index bits are already inverted for s0 = 0
//   BFP_S > 0     shift the entry left by shamt before the add (see lgu.v)
`default_nettype none
module rac #(
    parameter INT_LUT = 0,
    parameter EB      = 16,
    parameter AB      = 32,
    parameter PREINV  = 0,
    parameter BFP_S   = 0,
    parameter NE      = 16,         // entries per table; 8 = half-LUT on every plane (ZP_END, see lgu.v)
    parameter SHW     = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1
) (
    input  wire         clk,
    input  wire         clr,        // set acc to +0 (wins over en)
    input  wire         en,         // read and accumulate
    input  wire         pass,       // with en: copy psum_in, no read
    input  wire         mode_ws,    // 1 = WS, 0 = OS-V
    input  wire [NE*EB-1:0] lut,        // NE entries of EB bits, see lgu.v
    input  wire         first,      // LUT of plane 0
    input  wire [3:0]   pattern,    // {s0, s1, s2, s3}, 1 = +1
    input  wire [SHW-1:0] shamt,    // left shift of the entry (BFP_S)
    input  wire [31:0]  psum_in,
    output reg  [31:0]  acc
);
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [2:0] kk  = (PREINV != 0) ? k : (s0 ? k : ~k);
    // 16:1 entry mux, written as an array because lut[EB*idx +: EB] would
    // synthesize to a shifter when EB is not a power of two
    wire [EB-1:0] ent [0:NE-1];
    genvar q;
    generate
        for (q = 0; q < NE; q = q + 1) begin : g_ent
            assign ent[q] = lut[EB*q +: EB];
        end
    endgenerate
    wire [EB-1:0] e;
    wire          neg;
    generate if (NE == 8) begin : g_half
        assign e   = ent[kk];
        assign neg = ~s0;                    // first is not used
    end else begin : g_full16
        wire [3:0] idx = first ? pattern : {1'b0, kk};
        assign e   = ent[idx];
        assign neg = ~first & ~s0;
    end endgenerate
    wire [31:0] base = mode_ws ? psum_in : acc;
    wire [31:0] sum;
    generate if (INT_LUT == 0) begin : g_fp
        wire [15:0] v16 = {e[15] ^ neg, e[14:0]};
        wire [31:0] v32;
        fp16_to_fp32 u_cvt (.a(v16), .y(v32));
        fp_add #(.EW(8), .MW(23)) u_acc (.a(base), .b(v32), .y(sum));
    end else begin : g_int
        wire [AB-1:0] ve0 = {{(AB-EB){e[EB-1]}}, e};
        wire [AB-1:0] ve  = (BFP_S > 0) ? (ve0 << shamt) : ve0;
        wire [AB-1:0] s  = base[AB-1:0] + (neg ? ~ve : ve) + {{(AB-1){1'b0}}, neg};
        if (AB < 32) begin : g_ext
            assign sum = {{(32-AB){s[AB-1]}}, s};
        end else begin : g_full
            assign sum = s;
        end
    end endgenerate

    always @(posedge clk) begin
        if (clr)     acc <= 32'd0;
        else if (en) acc <= pass ? psum_in : sum;
    end
endmodule
`default_nettype wire
