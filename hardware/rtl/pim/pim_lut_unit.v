// PIM study: per-bank lookup unit for in-bank Q.K^T with sign bit-plane keys.
// One 256-bit column read = 64 four-bit nibbles = 2 tokens x 32 groups of one
// bit-plane. Lane i looks up the half-LUT of group (i % GROUPS) at the current
// plane (8 entries, EB-bit integers as in E3/EB24), flips the sign when the
// nibble's top bit says so (~e + 1, the carry-in folded into the adder tree),
// and two adder trees add each token's 32 lookups into its AB-bit score.
// The LUT registers hold one head: GROUPS x PLANES x 8 entries.
// Area study only (synthesized with Yosys + ASAP7, no timing closure).
module pim_lut_unit #(parameter LANES = 64, GROUPS = 32, PLANES = 5, EB = 24, AB = 32) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    lut_we,
    input  wire [$clog2(GROUPS*PLANES*8)-1:0] lut_waddr,
    input  wire [EB-1:0]           lut_wdata,
    input  wire [$clog2(PLANES)-1:0] plane,
    input  wire                    valid,
    input  wire                    clear,
    input  wire [4*LANES-1:0]      nibbles,
    output reg  [AB-1:0]           score0,
    output reg  [AB-1:0]           score1
);
    // flat registers: entry k of group g at bits [(g*PLANES*8 + k)*EB +: EB]
    localparam PER = PLANES * 8;
    reg [GROUPS*PER*EB-1:0] lut;
    integer w;
    always @(posedge clk)
        if (lut_we)
            for (w = 0; w < GROUPS*PER; w = w + 1)
                if (lut_waddr == w) lut[w*EB +: EB] <= lut_wdata;

    localparam HALF = LANES / 2;
    wire signed [AB-1:0] v [0:LANES-1];
    genvar gi;
    generate for (gi = 0; gi < LANES; gi = gi + 1) begin : lk
        wire [3:0] nb = nibbles[4*gi +: 4];
        wire [2:0] idx = nb[3] ? ~nb[2:0] : nb[2:0];
        wire [PER*EB-1:0] tbl = lut[(gi % GROUPS)*PER*EB +: PER*EB];   // this lane's group
        wire [EB-1:0] e = tbl[(plane * 8 + idx) * EB +: EB];
        wire signed [AB-1:0] ex = {{(AB-EB){e[EB-1]}}, e};
        assign v[gi] = nb[3] ? -ex : ex;
    end endgenerate
    integer i;
    reg signed [AB-1:0] s0, s1;
    always @(*) begin
        s0 = 0; s1 = 0;
        for (i = 0; i < HALF; i = i + 1) begin
            s0 = s0 + v[i];
            s1 = s1 + v[HALF + i];
        end
    end
    always @(posedge clk) begin
        if (rst | clear) begin score0 <= 0; score1 <= 0; end
        else if (valid) begin score0 <= score0 + s0; score1 <= score1 + s1; end
    end
endmodule
