// Processing element (PE), paper Sec. IV-D, Fig. 9(a).
//
// One LUT register shared by NRAC RACs. RAC n owns output column n of the PE:
// pattern bits [4n+3:4n] and partial-sum bits [32n+31:32n].
//
//   WS   (mode_ws = 1)   patterns come from the weight register w_out; each RAC
//                        adds its read to psum_in and passes the sum on
//   OS-V (mode_ws = 0)   patterns come from w_stream (the Weight FIFO) and are
//                        stored in w_out together with their LUT; each RAC
//                        accumulates in place
//
// LANE_EN = 1 (extension E1, decode only, off by default): lane_en[n] = 0 makes
// RAC n skip the step and keep its sum (its token does not have this bit-plane).
// rac_pass ignores it. LANE_EN = 0: the port is unused.
//
// Timing: lut_load in cycle t, rac_en in t+1, new partial sums visible in t+2.
// The next LUT can be loaded while the RACs read the current one, so the PE
// does one step per cycle. In both modes the RACs read registers only (lut_out,
// w_out), so the FIFO read is not in the same cycle as the FP32 addition.
//
// Options INT_LUT, EB, AB, PREINV and BFP_S: see lgu.v and rac.v.
`default_nettype none
module pe #(
    parameter NRAC = 32,
    parameter INT_LUT = 0,        // 1 = integer LUT entries (extension E3), see lgu.v
    parameter EB = 16,            // LUT entry width, 16 when INT_LUT = 0
    parameter AB = 32,            // accumulator width with INT_LUT = 1
    parameter PREINV = 0,         // 1 = pre-inverted index
    parameter BFP_S = 0,          // largest shift of a block floating point table, 0 = off
    parameter SHW = (BFP_S > 0) ? $clog2(BFP_S + 1) : 1,
    parameter WS_OVERLAP = 0,     // 1 = second weight register for overlapped WS folds, see lut_core.v
    parameter NE = 16,            // LUT entries, 8 with ZP_END (lgu.v)
    parameter LANE_EN = 0         // 1 = per-RAC enables (extension E1)
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    // LUT register, passed on to the PE on the right
    input  wire               lut_load,
    input  wire [NE*EB-1:0]   lut_in,
    input  wire               first_in,
    input  wire [SHW-1:0]     shamt_in,       // shift of this table (BFP_S)
    output wire [SHW-1:0]     shamt_out,
    output reg  [NE*EB-1:0]   lut_out,
    output reg                first_out,
    output reg                lut_valid_out,  // 1 in the cycle after lut_load
    // weight register; WS: passed on to the PE below
    input  wire               w_load,
    input  wire [4*NRAC-1:0]  w_in,
    output reg  [4*NRAC-1:0]  w_out,
    input  wire [4*NRAC-1:0]  w_stream,       // OS-V patterns, taken with lut_load
    // RAC control
    input  wire               rac_en,         // read and accumulate with the current LUT
    input  wire               rac_pass,       // with rac_en: copy psum_in, no read
    input  wire               acc_clr,        // set all partial sums to +0
    // WS_OVERLAP flags that travel with the LUT
    input  wire               fold_in,        // first LUT of a new fold: swap the weights
    input  wire               pass_in,        // this row has no step in the fold
    output wire               fold_out,
    output wire               pass_out,
    input  wire [32*NRAC-1:0] psum_in,
    output wire [32*NRAC-1:0] psum_out,
    // OS-V result output: partial sum of RAC out_sel, 0 when out_en = 0
    input  wire               out_en,
    input  wire [7:0]         out_sel,
    output wire [31:0]        row_out,
    input  wire [NRAC-1:0]    lane_en         // LANE_EN: RAC n reads only when lane_en[n] = 1
);
    localparam SELW = (NRAC > 1) ? $clog2(NRAC) : 1;
    assign row_out = out_en ? psum_out[32*out_sel[SELW-1:0] +: 32] : 32'd0;

    wire [4*NRAC-1:0] w_next;                // next fold's weights, see below
    always @(posedge clk) begin
        if (rst) begin
            lut_out   <= {NE*EB{1'b0}};
            first_out <= 1'b0;
            lut_valid_out <= 1'b0;
            w_out     <= {4*NRAC{1'b0}};
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin
                lut_out   <= lut_in;
                first_out <= (NE == 8) ? 1'b0 : first_in;
            end
            if (!mode_ws) begin
                if (lut_load) w_out <= w_stream;   // OS-V: patterns of this LUT's step
            end else if (WS_OVERLAP == 0) begin
                if (w_load) w_out <= w_in;
            end else if (lut_load && fold_in)
                w_out <= w_next;             // swap with the fold's first LUT
        end
    end

    // WS_OVERLAP: w_next holds the next fold's weights while w_out is in use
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

    genvar n;
    generate
        for (n = 0; n < NRAC; n = n + 1) begin : g_rac
            wire en_n = (LANE_EN != 0) ? rac_en & (lane_en[n] | mode_ws | rac_pass) : rac_en;
            rac #(.INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV), .BFP_S(BFP_S), .NE(NE)) u_rac (
                .clk(clk), .clr(rst | acc_clr), .en(en_n), .pass(rac_pass | (mode_ws & pass_out)), .mode_ws(mode_ws),
                .lut(lut_out), .first(first_out),
                .pattern(w_out[4*n +: 4]), .shamt(shamt_out), .psum_in(psum_in[32*n +: 32]),
                .acc(psum_out[32*n +: 32]));
        end
    endgenerate
endmodule
`default_nettype wire
