// Hybrid WS / OS-V processing element, paper Sec. IV-D, Fig. 9(a).
//
// One PE = one LUT register shared by NRAC RAC units (FIGLUT-style; the
// simulator's 32x4 array with 4096 lookups/cycle implies NRAC = 32).
// RAC n owns output column n of the PE's tile.
//
//   lut_load      latch {lut_in, z_in, first_in} into the LUT register
//                 (from the row's LGU, the previous PE, or the OS-V broadcast)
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
// Packing: column n uses pattern bits [4n+3:4n] and psum bits [32n+31:32n].
// Timing: lut_load in cycle t -> the LUT is usable by rac_en in cycle t+1
// -> the accumulators show the result in cycle t+2. The LGU builds the next
// LUT while the RACs read the current one, so one step per cycle.
//
// What happens between PEs (which PE forwards what, OS-V broadcast, FIFOs)
// is the array's job (C2), not the PE's.
`default_nettype none
module pe #(
    parameter NRAC = 32
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    input  wire               lut_load,
    input  wire [127:0]       lut_in,
    input  wire [15:0]        z_in,
    input  wire               first_in,
    output reg  [127:0]       lut_out,
    output reg  [15:0]        z_out,
    output reg                first_out,
    output reg                lut_valid_out,
    input  wire               w_load,
    input  wire [4*NRAC-1:0]  w_in,
    output reg  [4*NRAC-1:0]  w_out,
    input  wire [4*NRAC-1:0]  w_stream,
    input  wire               rac_en,
    input  wire               rac_pass,
    input  wire               acc_clr,
    input  wire [32*NRAC-1:0] psum_in,
    output wire [32*NRAC-1:0] psum_out
);
    always @(posedge clk) begin
        if (rst) begin
            lut_out   <= 128'd0;
            z_out     <= 16'd0;
            first_out <= 1'b0;
            lut_valid_out <= 1'b0;
            w_out     <= {4*NRAC{1'b0}};
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin
                lut_out   <= lut_in;
                z_out     <= z_in;
                first_out <= first_in;
            end
            if (w_load)
                w_out <= w_in;
        end
    end

    wire [4*NRAC-1:0] pat = mode_ws ? w_out : w_stream;

    genvar n;
    generate
        for (n = 0; n < NRAC; n = n + 1) begin : g_rac
            rac u_rac (
                .clk(clk), .clr(rst | acc_clr), .en(rac_en), .pass(rac_pass), .mode_ws(mode_ws),
                .lut(lut_out), .z(z_out), .first(first_out),
                .pattern(pat[4*n +: 4]), .psum_in(psum_in[32*n +: 32]),
                .acc(psum_out[32*n +: 32]));
        end
    endgenerate
endmodule
`default_nettype wire
