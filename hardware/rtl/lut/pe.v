// Hybrid WS / OS-V processing element, paper Sec. IV-D, Fig. 9(a).
//
// One PE = one LUT register shared by NRAC RAC units (FIGLUT-style; the
// simulator's 32x4 array with 4096 lookups/cycle implies NRAC = 32).
// RAC n owns output column n of the PE's tile.
//
//   lut_load      latch {lut_in, first_in} into the LUT register (16 FP16
//                 entries: full LUT with z on plane 0, else half-LUT, see lgu.v)
//                 (from an LGU for the first PE of a row, else from the PE on the left)
//   lut_out ...   the LUT register, passed on to the next PE of the row
//   lut_valid_out 1 while the LUT register holds a LUT loaded in the cycle
//                 before (the array uses it as rac_en and as the next PE's
//                 lut_load)
//   w_load        WS: latch w_in into the local weight register
//   w_out         the weight register, passed on to the next PE (WS)
//   mode_ws       1 = WS: patterns from the weight register, each RAC adds
//                     its read to psum_in and holds the result (psum_out)
//                 0 = OS-V: patterns from w_stream (the row's weight FIFO),
//                     each RAC accumulates in place
//   rac_en        do one read-and-accumulate with the current LUT register
//   rac_pass      with rac_en: every RAC copies psum_in (no read), see rac.v
//   acc_clr       set all accumulators to +0
//   out_en, out_sel, row_out   OS-V: put the result of RAC out_sel on the PE's
//                 lane of the row output line (0 when out_en = 0)
// Packing: column n uses pattern bits [4n+3:4n] and psum bits [32n+31:32n].
// Timing: lut_load in cycle t -> the LUT is usable by rac_en in cycle t+1
// -> the accumulators show the result in cycle t+2. The LGU builds the next
// LUT while the RACs read the current one, so one step per cycle.
//
// What happens between PEs (which PE forwards what, FIFOs, output lines)
// is the array's job (C2), not the PE's.
`default_nettype none
module pe #(
    parameter NRAC = 32,
    parameter INT_LUT = 0,        // E4 integer LUT / RAC (0 = off), see rac.v
    parameter EB = 16,            // LUT entry width (16 when INT_LUT = 0)
    parameter AB = 32,            // E4 accumulator width
    parameter PREINV = 0,         // E4 pre-inverted half-LUT index (0 = off)
    parameter BFP_S = 0,          // E3 follow-up: per-table shift 0..BFP_S (0 = off), see rac.v
    parameter SHW = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1,
    parameter WS_OVERLAP = 0      // WS fold overlap: double-buffered weight register (0 = off), see lut_core.v
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    input  wire               lut_load,
    input  wire [16*EB-1:0]   lut_in,
    input  wire               first_in,
    input  wire [SHW-1:0]     shamt_in,
    output wire [SHW-1:0]     shamt_out,
    output reg  [16*EB-1:0]   lut_out,
    output reg                first_out,
    output reg                lut_valid_out,
    input  wire               w_load,
    input  wire [4*NRAC-1:0]  w_in,
    output reg  [4*NRAC-1:0]  w_out,
    input  wire [4*NRAC-1:0]  w_stream,
    input  wire               rac_en,
    input  wire               rac_pass,
    input  wire               acc_clr,
    input  wire               fold_in,        // WS_OVERLAP: this LUT starts a new fold / its row has no step
    input  wire               pass_in,
    output wire               fold_out,
    output wire               pass_out,
    input  wire [32*NRAC-1:0] psum_in,
    output wire [32*NRAC-1:0] psum_out,
    input  wire               out_en,
    input  wire [7:0]         out_sel,
    output wire [31:0]        row_out
);
    localparam SELW = (NRAC > 1) ? $clog2(NRAC) : 1;
    assign row_out = out_en ? psum_out[32*out_sel[SELW-1:0] +: 32] : 32'd0;

    always @(posedge clk) begin
        if (rst) begin
            lut_out   <= {16*EB{1'b0}};
            first_out <= 1'b0;
            lut_valid_out <= 1'b0;
            w_out     <= {4*NRAC{1'b0}};
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin
                lut_out   <= lut_in;
                first_out <= first_in;
            end
            if (WS_OVERLAP == 0) begin
                if (w_load) w_out <= w_in;
            end else if (lut_load && fold_in)
                w_out <= w_next;             // swap together with the fold's first LUT
        end
    end

    // WS_OVERLAP: the next fold's weights wait in w_next while w_out is in use;
    // the fold / pass flags travel with the LUT from PE to PE.
    wire [4*NRAC-1:0] w_next;
    generate if (WS_OVERLAP != 0) begin : g_ovl
        reg [4*NRAC-1:0] w_next_q;
        reg              fold_q, pass_q;
        always @(posedge clk) begin
            if (w_load)   w_next_q <= w_in;
            if (rst) begin fold_q <= 1'b0; pass_q <= 1'b0; end
            else if (lut_load) begin fold_q <= fold_in; pass_q <= pass_in; end
        end
        assign w_next = w_next_q;
        assign fold_out = fold_q;
        assign pass_out = pass_q;
    end else begin : g_no_ovl
        assign w_next = {4*NRAC{1'b0}};
        assign fold_out = 1'b0;
        assign pass_out = 1'b0;
    end endgenerate

    generate if (BFP_S > 0) begin : g_sh
        reg [SHW-1:0] sh_q;
        always @(posedge clk) if (lut_load) sh_q <= shamt_in;
        assign shamt_out = sh_q;
    end else begin : g_nosh
        assign shamt_out = {SHW{1'b0}};
    end endgenerate

    wire [4*NRAC-1:0] pat = mode_ws ? w_out : w_stream;

    genvar n;
    generate
        for (n = 0; n < NRAC; n = n + 1) begin : g_rac
            rac #(.INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV), .BFP_S(BFP_S)) u_rac (
                .clk(clk), .clr(rst | acc_clr), .en(rac_en), .pass(rac_pass | (mode_ws & pass_out)), .mode_ws(mode_ws),
                .lut(lut_out), .first(first_out),
                .pattern(pat[4*n +: 4]), .shamt(shamt_out), .psum_in(psum_in[32*n +: 32]),
                .acc(psum_out[32*n +: 32]));
        end
    endgenerate
endmodule
`default_nettype wire
