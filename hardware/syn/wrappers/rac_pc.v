// E3 follow-up, synthesis only (cost reference, no golden RTL check): integer
// RAC for magnitude-class row grids (software/omnilut/lut/lut_formats.py
// LutFormat("pclass")). Same read and EB-bit entries as rac.v INT_LUT, but NC
// AB-bit accumulators: a table arrives with its class tag cls and is added
// into acc[cls] (OS-V). Drain reads one accumulator at a time (drain_sel);
// the classes are converted and added in FP32 after the array. WS mode uses
// class 0 only (psum chain unchanged).
`default_nettype none
module rac_pc #(
    parameter EB = 16,
    parameter AB = 32,
    parameter NC = 2,
    parameter CW = (NC > 1) ? $clog2(NC) : 1
) (
    input  wire         clk,
    input  wire         clr,
    input  wire         en,
    input  wire         pass,
    input  wire         mode_ws,
    input  wire [16*EB-1:0] lut,
    input  wire         first,
    input  wire [3:0]   pattern,
    input  wire [CW-1:0] cls,
    input  wire [CW-1:0] drain_sel,
    input  wire [31:0]  psum_in,
    output wire [31:0]  acc
);
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [3:0] idx = first ? pattern : {1'b0, s0 ? k : ~k};
    wire [EB-1:0] ent [0:15];
    genvar q;
    generate for (q = 0; q < 16; q = q + 1) begin : g_ent
        assign ent[q] = lut[EB*q +: EB];
    end endgenerate
    wire [EB-1:0] e   = ent[idx];
    wire          neg = ~first & ~s0;
    reg  [AB-1:0] a [0:NC-1];
    wire [CW-1:0] c   = mode_ws ? {CW{1'b0}} : cls;
    wire [AB-1:0] base = mode_ws ? psum_in[AB-1:0] : a[c];
    wire [AB-1:0] ve  = {{(AB-EB){e[EB-1]}}, e};
    wire [AB-1:0] s   = base + (neg ? ~ve : ve) + {{(AB-1){1'b0}}, neg};
    integer i;
    always @(posedge clk) begin
        if (clr) begin
            for (i = 0; i < NC; i = i + 1) a[i] <= {AB{1'b0}};
        end else if (en) begin
            a[c] <= pass ? psum_in[AB-1:0] : s;
        end
    end
    wire [AB-1:0] o = a[drain_sel];
    generate if (AB < 32) begin : g_ext
        assign acc = {{(32-AB){o[AB-1]}}, o};
    end else begin : g_full
        assign acc = o;
    end endgenerate
endmodule

// PE with NRAC rac_pc; the class tag travels with the LUT (one per table).
module pe_pc #(
    parameter NRAC = 32,
    parameter EB = 16,
    parameter AB = 32,
    parameter NC = 2,
    parameter CW = (NC > 1) ? $clog2(NC) : 1
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               mode_ws,
    input  wire               lut_load,
    input  wire [16*EB-1:0]   lut_in,
    input  wire               first_in,
    input  wire [CW-1:0]      cls_in,
    input  wire [CW-1:0]      drain_sel,
    output reg  [16*EB-1:0]   lut_out,
    output reg                first_out,
    output reg  [CW-1:0]      cls_out,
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
            lut_out <= 0; first_out <= 1'b0; cls_out <= 0; lut_valid_out <= 1'b0; w_out <= 0;
        end else begin
            lut_valid_out <= lut_load;
            if (lut_load) begin lut_out <= lut_in; first_out <= first_in; cls_out <= cls_in; end
            if (w_load) w_out <= w_in;
        end
    end
    wire [4*NRAC-1:0] pat = mode_ws ? w_out : w_stream;
    genvar n;
    generate for (n = 0; n < NRAC; n = n + 1) begin : g_rac
        rac_pc #(.EB(EB), .AB(AB), .NC(NC)) u_rac (
            .clk(clk), .clr(rst | acc_clr), .en(rac_en), .pass(rac_pass), .mode_ws(mode_ws),
            .lut(lut_out), .first(first_out), .pattern(pat[4*n +: 4]), .cls(cls_out),
            .drain_sel(drain_sel), .psum_in(psum_in[32*n +: 32]), .acc(psum_out[32*n +: 32]));
    end endgenerate
endmodule
`default_nettype wire
