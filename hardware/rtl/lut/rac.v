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
//
// INT_LUT (extension E4, off by default = 0): the LUT holds EB-bit integer
// entries (lgu.v INT_LUT) and the accumulator is an AB-bit integer adder
// (wraps), software/omnilut/lut/fixed.py. The read negation -e is ~e plus the
// adder's carry-in, so there is no negator and no FP32 converter. acc /
// psum stay 32-bit words: the AB-bit sum sign-extended (AB <= 32).
// PREINV (E4 option, off by default = 0): patterns arrive with the half-LUT
// index pre-inverted (fixed.preinv_pattern), so idx = k with no inverters.
// BFP_S (E3 follow-up option, off by default = 0; needs INT_LUT = 1): the
// table carries a shift amount shamt (0..BFP_S, lgu.v) and the read entry is
// shifted left by it before the integer add (block floating point entries).
`default_nettype none
module rac #(
    parameter INT_LUT = 0,
    parameter EB      = 16,
    parameter AB      = 32,
    parameter PREINV  = 0,
    parameter BFP_S   = 0,
    parameter SHW     = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1
) (
    input  wire         clk,
    input  wire         clr,        // acc <= +0 (takes priority over en)
    input  wire         en,         // do one read-and-accumulate
    input  wire         pass,       // with en: acc <= psum_in
    input  wire         mode_ws,    // 1: base = psum_in (WS chain), 0: base = acc (OS-V)
    input  wire [16*EB-1:0] lut,        // entry k at [16k+15:16k], see lgu.v
    input  wire         first,
    input  wire [3:0]   pattern,
    input  wire [SHW-1:0] shamt,
    input  wire [31:0]  psum_in,
    output reg  [31:0]  acc
);
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [2:0] kk  = (PREINV != 0) ? k : (s0 ? k : ~k);
    wire [3:0] idx = first ? pattern : {1'b0, kk};
    // E4: 16:1 entry mux as an explicit array, so an EB that is not a power
    // of two is not synthesized as a shifter by EB*idx. The FP path keeps the
    // original expression (same netlist as before E4).
    wire [EB-1:0] ent [0:15];
    genvar q;
    generate
        for (q = 0; q < 16; q = q + 1) begin : g_ent
            assign ent[q] = lut[EB*q +: EB];
        end
    endgenerate
    wire [EB-1:0] e = (INT_LUT == 0) ? lut[16*idx +: 16] : ent[idx];
    wire        neg = ~first & ~s0;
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
