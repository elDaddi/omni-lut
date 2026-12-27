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
// Timing: lut_load in cycle t, rac_en in t+1, new partial sums visible in t+2.
// The next LUT can be loaded while the RACs read the current one, so the PE
// does one step per cycle. In both modes the RACs read registers only (lut_out,
// w_out), so the FIFO read is not in the same cycle as the FP32 addition.
`default_nettype none
module pe #(
    parameter NRAC = 32,
    parameter WS_OVERLAP = 0      // 1 = second weight register for overlapped WS folds, see lut_core.v
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    // LUT register, passed on to the PE on the right
    input  wire               lut_load,
    input  wire [255:0]       lut_in,
    input  wire               first_in,
    output reg  [255:0]       lut_out,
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
    output wire [31:0]        row_out
);
    localparam SELW = (NRAC > 1) ? $clog2(NRAC) : 1;
    assign row_out = out_en ? psum_out[32*out_sel[SELW-1:0] +: 32] : 32'd0;

    wire [4*NRAC-1:0] w_next;                // next fold's weights, see below
    always @(posedge clk) begin
        if (rst) begin
            lut_out   <= 256'd0;
            first_out <= 1'b0;
            lut_valid_out <= 1'b0;
            w_out     <= {4*NRAC{1'b0}};
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin
                lut_out   <= lut_in;
                first_out <= first_in;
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

    genvar n;
    generate
        for (n = 0; n < NRAC; n = n + 1) begin : g_rac
            rac u_rac (
                .clk(clk), .clr(rst | acc_clr), .en(rac_en), .pass(rac_pass | (mode_ws & pass_out)), .mode_ws(mode_ws),
                .lut(lut_out), .first(first_out),
                .pattern(w_out[4*n +: 4]), .psum_in(psum_in[32*n +: 32]),
                .acc(psum_out[32*n +: 32]));
        end
    endgenerate
endmodule
`default_nettype wire
