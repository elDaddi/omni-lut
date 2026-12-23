// E3 follow-up, synthesis only (cost reference, no golden RTL check): a RAC
// that reads mini-float LUT entries {sign, E exponent bits, M mantissa bits}
// (software/omnilut/lut/lut_formats.py LutFormat("mf")) and adds them into an
// AB-bit integer accumulator: value = sig << (max(E,1) - 1), sig = {E != 0, M},
// i.e. a per-entry shifter of up to 2^E - 2 positions in every RAC. Same read
// (16:1 mux, half-LUT sign flip) and acc register as rac.v INT_LUT.
`default_nettype none
module rac_mf #(
    parameter EW = 4,
    parameter MW = 3,
    parameter AB = 32
) (
    input  wire         clk,
    input  wire         clr,
    input  wire         en,
    input  wire         pass,
    input  wire         mode_ws,
    input  wire [16*(1+EW+MW)-1:0] lut,
    input  wire         first,
    input  wire [3:0]   pattern,
    input  wire [31:0]  psum_in,
    output reg  [31:0]  acc
);
    localparam W = 1 + EW + MW;
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [3:0] idx = first ? pattern : {1'b0, s0 ? k : ~k};
    wire [W-1:0] ent [0:15];
    genvar q;
    generate for (q = 0; q < 16; q = q + 1) begin : g_ent
        assign ent[q] = lut[W*q +: W];
    end endgenerate
    wire [W-1:0]  e   = ent[idx];
    wire          neg = (~first & ~s0) ^ e[W-1];
    wire [EW-1:0] ex  = e[MW +: EW];
    wire [MW:0]   sig = {ex != 0, e[MW-1:0]};
    wire [EW-1:0] sh  = (ex == 0) ? {EW{1'b0}} : ex - 1'b1;
    wire [AB-1:0] mag = {{(AB-MW-1){1'b0}}, sig} << sh;
    wire [31:0] base = mode_ws ? psum_in : acc;
    wire [AB-1:0] s  = base[AB-1:0] + (neg ? ~mag : mag) + {{(AB-1){1'b0}}, neg};
    wire [31:0] sum;
    generate if (AB < 32) begin : g_ext
        assign sum = {{(32-AB){s[AB-1]}}, s};
    end else begin : g_full
        assign sum = s;
    end endgenerate
    always @(posedge clk) begin
        if (clr)     acc <= 32'd0;
        else if (en) acc <= pass ? psum_in : sum;
    end
endmodule

// PE with a 16-entry mini-float LUT register and NRAC rac_mf (pe.v structure).
module pe_mf #(
    parameter NRAC = 32,
    parameter EW = 4,
    parameter MW = 3,
    parameter AB = 32
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    input  wire               lut_load,
    input  wire [16*(1+EW+MW)-1:0] lut_in,
    input  wire               first_in,
    output reg  [16*(1+EW+MW)-1:0] lut_out,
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
    output wire [32*NRAC-1:0] psum_out,
    input  wire               out_en,
    input  wire [7:0]         out_sel,
    output wire [31:0]        row_out
);
    localparam SELW = (NRAC > 1) ? $clog2(NRAC) : 1;
    assign row_out = out_en ? psum_out[32*out_sel[SELW-1:0] +: 32] : 32'd0;   // row output line, as in pe.v
    always @(posedge clk) begin
        if (rst) begin
            lut_out <= 0; first_out <= 1'b0; lut_valid_out <= 1'b0; w_out <= 0;
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin lut_out <= lut_in; first_out <= first_in; end
            if (w_load) w_out <= w_in;
        end
    end
    wire [4*NRAC-1:0] pat = mode_ws ? w_out : w_stream;
    genvar n;
    generate for (n = 0; n < NRAC; n = n + 1) begin : g_rac
        rac_mf #(.EW(EW), .MW(MW), .AB(AB)) u_rac (
            .clk(clk), .clr(rst | acc_clr), .en(rac_en), .pass(rac_pass), .mode_ws(mode_ws),
            .lut(lut_out), .first(first_out), .pattern(pat[4*n +: 4]),
            .psum_in(psum_in[32*n +: 32]), .acc(psum_out[32*n +: 32]));
    end endgenerate
endmodule
`default_nettype wire
