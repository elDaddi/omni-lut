// For synthesis only (cost estimate): finds the grid exponent of a row from the
// exponents alone, with small adders and comparators and no multiplier (rule
// "expb" in software/omnilut/lut/lut_formats.py). Studied, not used.
//
// Each cycle takes one group of 4 activations and the exponent fields of its scales
// and zero points, and computes e_j = E(a_j) + max(E(alpha_j,p), E(zp_j)). The
// result is lsb = min(lsb_bound, max(e_j over the row) + 3 - (EB - 2)).
`default_nettype none
module lsb_expb #(
    parameter EB = 16,
    parameter NP = 4
) (
    input  wire               clk,
    input  wire               start,       // first group of a row
    input  wire               en,
    input  wire [4*16-1:0]    a,           // 4 FP16 activations
    input  wire [4*NP*5-1:0]  ealpha,      // exponent fields of the plane scales
    input  wire [4*5-1:0]     ezp,         // exponent fields of the zero points
    input  wire signed [9:0]  lsb_bound,   // upper limit for lsb
    output wire signed [9:0]  lsb
);
    function [5:0] ef(input [4:0] f);       // exponent field, 0 counts as 1
        ef = (f == 5'd0) ? 6'd1 : {1'b0, f};
    endfunction
    reg [6:0] gmax;
    reg       gany;
    integer j, p;
    reg [4:0] w;
    reg [6:0] s;
    always @* begin
        gmax = 7'd0; gany = 1'b0;
        for (j = 0; j < 4; j = j + 1) begin
            w = ezp[5*j +: 5];
            for (p = 0; p < NP; p = p + 1)
                if (ealpha[5*(NP*j+p) +: 5] > w) w = ealpha[5*(NP*j+p) +: 5];
            s = ef(a[16*j+10 +: 5]) + ef(w);
            if (a[16*j +: 15] != 15'd0) begin
                gany = 1'b1;
                if (s > gmax) gmax = s;
            end
        end
    end
    reg [6:0] rmax;
    reg       rany;
    always @(posedge clk) begin
        if (en) begin
            if (start) begin rmax <= gmax; rany <= gany; end
            else begin
                if (gany && (!rany || gmax > rmax)) rmax <= gmax;
                rany <= rany | gany;
            end
        end
    end
    // rmax - 28 is the sum of the two unbiased exponents
    wire signed [9:0] le = $signed({3'b0, rmax}) - 10'sd28 + 10'sd3 - (EB - 2);
    assign lsb = (rany && le < lsb_bound) ? le : lsb_bound;
endmodule
`default_nettype wire
