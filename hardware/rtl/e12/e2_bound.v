// E2 bound unit (extension, not in the paper): what the key planes a token
// has not read yet can still add to its score.
//
// Fed from LGU 0 in the OS-V (decode) Q·Kᵀ pass, one step per cycle. For a
// step (group, plane i >= 1) the largest-magnitude LUT entry is
//     B = |entry at the sign pattern of c_j = a_j alpha_j| = sum_j |c_j|
// (pc = that pattern, from the sign bits of a_j and alpha_j): a 16:1 read of
// the half-LUT, no adder. B goes to FP32 and is accumulated per (tier, plane)
// for the e tiers that read the step (tiers are a prefix, see lut_core.v):
//     mag[t][i] += B          t < e
// fin then forms the suffix sums, top plane first, with the same NT adders:
//     u = +0;  for n = PMAX-1 .. 1:  u = mag[t][n] + u;  U[t][n] = u
// U[t][n] (n >= 1) is the bound after n planes. Golden:
// software/omnilut/lut/golden_model/elastic_hw.py qk_pass (mag, U).
// u_flat: U[t][n] at [32*(t*PMAX + n) +: 32] (n = 0 unused, +0).
`default_nettype none
module e2_bound #(
    parameter NT   = 4,
    parameter PMAX = 10
) (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   clr,
    input  wire                   valid,
    input  wire [3:0]             plane,
    input  wire [2:0]             e,
    input  wire [3:0]             pc,
    input  wire [255:0]           lut,
    input  wire                   fin,
    output reg                    done,
    output wire [32*NT*PMAX-1:0]  u_flat
);
    reg [31:0] mag [0:NT*PMAX-1];
    reg [31:0] U   [0:NT*PMAX-1];
    reg [31:0] uacc [0:NT-1];
    reg        busy;
    reg [3:0]  n;

    // B = |half-LUT read at pc| (plane >= 1: entries 0..7 hold the half-LUT)
    wire       s0  = pc[3];
    wire [2:0] kk  = s0 ? pc[2:0] : ~pc[2:0];
    wire [15:0] v  = lut[16*kk +: 16];
    wire [31:0] b32;
    fp16_to_fp32 u_cvt (.a({1'b0, v[14:0]}), .y(b32));

    wire [3:0] row = busy ? n : plane;
    wire [31:0] sum [0:NT-1];
    genvar t;
    generate
        for (t = 0; t < NT; t = t + 1) begin : g_add
            fp_add #(.EW(8), .MW(23)) u_add (.a(mag[t*PMAX + row]), .b(busy ? uacc[t] : b32),
                                             .y(sum[t]));
            genvar q;
            for (q = 0; q < PMAX; q = q + 1) begin : g_out
                assign u_flat[32*(t*PMAX + q) +: 32] = U[t*PMAX + q];
            end
        end
    endgenerate

    integer i, j;
    always @(posedge clk) begin
        done <= 1'b0;
        if (rst || clr) begin
            for (i = 0; i < NT*PMAX; i = i + 1) begin mag[i] <= 32'd0; U[i] <= 32'd0; end
            for (i = 0; i < NT; i = i + 1) uacc[i] <= 32'd0;
            busy <= 1'b0; n <= 0;
        end else if (busy) begin
            for (j = 0; j < NT; j = j + 1) begin
                U[j*PMAX + n] <= sum[j];
                uacc[j] <= sum[j];
            end
            if (n == 1) begin busy <= 1'b0; done <= 1'b1; end
            n <= n - 1;
        end else if (fin) begin
            busy <= 1'b1;
            n <= PMAX - 1;
            for (i = 0; i < NT; i = i + 1) uacc[i] <= 32'd0;
        end else if (valid && plane != 0) begin
            for (j = 0; j < NT; j = j + 1)
                if (j < e) mag[j*PMAX + plane] <= sum[j];
        end
    end
endmodule
`default_nettype wire
