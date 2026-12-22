// Output accumulator below the PE array (paper Fig. 5 / Fig. 9).
// One bank per array column, each word = the NRAC partial sums of that
// column's PE (FP32). One write per bank per cycle:
//   valid[c]:  bank_c[addr_c] <= (first ? +0 : bank_c[addr_c]) + din_c
// with NRAC FP32 adders per bank. WS adds the folds of the reduction here;
// OS-V stores the drained tiles (first = 1).
// The address is base + a per-bank counter that counts the bank's writes
// since cnt_rst: counting up (WS: token index) or down from rows-1
// (OS-V drain: the bottom PE row sees the array rows in reverse order).
// WS_OVERLAP: folds follow each other without a gap and reach the banks at
// different times, so each bank keeps its own token and fold counters
// (seq_m tokens per fold, seq_f folds per column tile) instead of base / first.
// INT_LUT (extension E4, off by default = 0): the words are AB-bit integers
// (sign-extended to 32 bits) and the adders are AB-bit integer adders (wrap);
// conversion to FP32 is fix_to_fp32 on the read side (one per output lane).
`default_nettype none
module accumulator #(
    parameter INT_LUT = 0,
    parameter AB    = 32,
    parameter C     = 4,
    parameter NRAC  = 32,
    parameter ROWS  = 32,
    parameter DEPTH = 256,
    parameter AW    = 16,
    parameter WS_OVERLAP = 0
) (
    input  wire                 clk,
    input  wire                 cnt_rst,
    input  wire                 count_down,
    input  wire [AW-1:0]        base,
    input  wire                 first,
    input  wire                 seq_on,      // WS_OVERLAP: use the per-bank counters
    input  wire [15:0]          seq_m,
    input  wire [15:0]          seq_f,
    input  wire [C-1:0]         valid,
    input  wire [32*NRAC*C-1:0] din,
    input  wire [AW-1:0]        rd_addr,
    output wire [32*NRAC*C-1:0] rd_data
);
    genvar c, j;
    generate
        for (c = 0; c < C; c = c + 1) begin : g_bank
            reg [32*NRAC-1:0] bank [0:DEPTH-1];
            reg [AW-1:0]      cnt;
            wire              sq;             // bank runs its own fold sequence
            wire              sq_first;
            wire [AW-1:0]     sq_addr;
            if (WS_OVERLAP != 0) begin : g_seq
                reg [AW-1:0] sbase;
                reg [15:0]   stok, sfold;
                assign sq       = seq_on;
                assign sq_first = (sfold == 0);
                assign sq_addr  = sbase + stok;
                always @(posedge clk)
                    if (cnt_rst) begin sbase <= 0; stok <= 0; sfold <= 0; end
                    else if (valid[c]) begin
                        if (stok + 16'd1 == seq_m) begin
                            stok <= 0;
                            if (sfold + 16'd1 == seq_f) begin sfold <= 0; sbase <= sbase + seq_m; end
                            else sfold <= sfold + 16'd1;
                        end else stok <= stok + 16'd1;
                    end
            end else begin : g_no_seq
                assign sq = 1'b0;
                assign sq_first = 1'b0;
                assign sq_addr = {AW{1'b0}};
            end
            wire [AW-1:0]     addr = sq ? sq_addr : count_down ? base + (ROWS - 1) - cnt : base + cnt;
            wire [32*NRAC-1:0] old = (sq ? sq_first : first) ? {32*NRAC{1'b0}} : bank[addr];
            wire [32*NRAC-1:0] sum;
            for (j = 0; j < NRAC; j = j + 1) begin : g_add
                if (INT_LUT == 0) begin : g_fp
                    fp_add #(.EW(8), .MW(23)) u_add (.a(old[32*j +: 32]), .b(din[32*(NRAC*c + j) +: 32]),
                                                    .y(sum[32*j +: 32]));
                end else begin : g_int
                    wire [AB-1:0] s = old[32*j +: AB] + din[32*(NRAC*c + j) +: AB];
                    assign sum[32*j +: 32] = {{(33-AB){s[AB-1]}}, s[AB-2:0]};
                end
            end
            always @(posedge clk) begin
                if (cnt_rst) cnt <= 0;
                else if (valid[c]) cnt <= cnt + 1;
                if (valid[c] && !cnt_rst) bank[addr] <= sum;
            end
            assign rd_data[32*NRAC*c +: 32*NRAC] = bank[rd_addr];
        end
    endgenerate
endmodule
`default_nettype wire
