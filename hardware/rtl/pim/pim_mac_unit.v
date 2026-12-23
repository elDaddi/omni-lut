// PIM study baseline: per-bank MAC unit in the style of P3-LLM's PCU
// (arXiv 2511.06838): 4-bit key elements x FP8 (E4M3) query, fixed-point
// products, adder trees, 32-bit accumulation. One 256-bit column read =
// 64 nibbles = 2 tokens x 32 channels; the query (HD x 8 bit) is held in
// registers and lane i takes channel chunk*32 + (i % 32).
// Per-group scales are left out (favours the baseline).
// Area study only (synthesized with Yosys + ASAP7, no timing closure).
module pim_mac_unit #(parameter LANES = 64, HD = 128, AB = 32) (
    input  wire                    clk,
    input  wire                    rst,
    input  wire                    q_we,
    input  wire [$clog2(HD)-1:0]   q_waddr,
    input  wire [7:0]              q_wdata,
    input  wire [$clog2(HD/32)-1:0] chunk,
    input  wire                    valid,
    input  wire                    clear,
    input  wire [4*LANES-1:0]      nibbles,
    output reg  [AB-1:0]           score0,
    output reg  [AB-1:0]           score1
);
    reg [7:0] q [0:HD-1];
    always @(posedge clk) if (q_we) q[q_waddr] <= q_wdata;

    localparam HALF = LANES / 2;
    reg signed [AB-1:0] v [0:LANES-1];
    integer i;
    always @(*) begin
        for (i = 0; i < LANES; i = i + 1) begin : mac
            reg [7:0] qq;
            reg signed [3:0] w;
            reg [3:0] man;
            reg signed [8:0] p;
            reg signed [AB-1:0] ps;
            qq = q[chunk * 32 + (i % 32)];
            w = nibbles[4*i +: 4];
            man = {|qq[6:3], qq[2:0]};                // hidden bit (subnormal when exp = 0)
            p = $signed({1'b0, man}) * w;             // 4 x 4 -> signed 9 bit
            ps = $signed(p) <<< qq[6:3];              // align by the exponent (fixed point)
            v[i] = qq[7] ? -ps : ps;
        end
    end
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
