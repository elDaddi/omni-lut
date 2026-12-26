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
// U[t][n] (n >= 1) is the bound after n planes.
// Pipelined for 500 MHz, at most one FP32 add per cycle:
//   1  LUT read, FP16 -> FP32 (register b)
//   2  acc[t] = (new plane ? +0 : acc[t]) + b, written to mag[t][plane]: the
//      steps come plane by plane (lut_core's step order), so the running sum
//      needs no read of mag. Tiers t >= e keep acc (+0 on a new plane).
//   fin: 1 register mag[t][n] -> m, 2 u = m + u, U[t][n] = u; n = PMAX-1 .. 1,
//      done PMAX cycles after fin. fin must come at least 2 cycles after the
//      last valid step. Golden:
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
    reg [31:0] acc [0:NT-1];       // running sum of the current plane (step phase), u (suffix phase)
    reg [31:0] mq  [0:NT-1];       // suffix phase: mag[t][n] read one cycle ahead
    reg        busy, sv;           // suffix phase; mq valid
    reg [3:0]  n, nq;

    // ---- stage 1: B = |half-LUT read at pc| (plane >= 1: entries 0..7 hold the half-LUT)
    wire       s0  = pc[3];
    wire [2:0] kk  = s0 ? pc[2:0] : ~pc[2:0];
    wire [15:0] ent [0:7];
    genvar gm;
    generate
        for (gm = 0; gm < 8; gm = gm + 1) begin : g_ent
            assign ent[gm] = lut[16*gm +: 16];
        end
    endgenerate
    wire [15:0] v  = ent[kk];
    wire [31:0] b32;
    fp16_to_fp32 u_cvt (.a({1'b0, v[14:0]}), .y(b32));
    reg  [31:0] b_q;
    reg  [3:0]  p_q;
    reg  [2:0]  e_q;
    reg         v_q, newp;         // newp: first step of its plane (acc starts at +0)
    reg  [3:0]  lastp;             // plane of the last step taken
    always @(posedge clk) begin
        v_q <= !(rst || clr) && valid && plane != 0;
        b_q <= b32; p_q <= plane; e_q <= e;
        newp <= (plane != lastp);
        if (rst || clr) lastp <= 4'd0;
        else if (valid && plane != 0) lastp <= plane;
    end

    // ---- stage 2 / suffix: one FP32 adder per tier, acc + (b or mag[t][n])
    wire        zacc = newp & ~busy;
    wire [31:0] sum [0:NT-1];
    genvar t;
    generate
        for (t = 0; t < NT; t = t + 1) begin : g_add
            wire [31:0] xa = zacc ? 32'd0 : acc[t];
            wire [31:0] xb = busy ? mq[t] : b_q;
            fp_add #(.EW(8), .MW(23)) u_add (.a(xa), .b(xb), .y(sum[t]));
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
            for (i = 0; i < NT; i = i + 1) acc[i] <= 32'd0;
            busy <= 1'b0; sv <= 1'b0; n <= 0; nq <= 0;
        end else if (busy) begin
            // read mag[t][n] into mq; add the one read last cycle
            for (j = 0; j < NT; j = j + 1) mq[j] <= mag[j*PMAX + n];
            nq <= n;
            sv <= (n != 0);
            if (n != 0) n <= n - 1;
            if (sv)
                for (j = 0; j < NT; j = j + 1) begin
                    U[j*PMAX + nq] <= sum[j];
                    acc[j] <= sum[j];
                end
            if (sv && nq == 1) begin busy <= 1'b0; done <= 1'b1; end
        end else if (fin) begin
            busy <= 1'b1; sv <= 1'b0;
            n <= PMAX - 1;
            for (i = 0; i < NT; i = i + 1) acc[i] <= 32'd0;
        end else if (v_q) begin
            for (j = 0; j < NT; j = j + 1)
                if (j < e_q) begin
                    acc[j] <= sum[j];
                    mag[j*PMAX + p_q] <= sum[j];
                end else if (newp)
                    acc[j] <= 32'd0;
        end
    end
endmodule
`default_nettype wire
