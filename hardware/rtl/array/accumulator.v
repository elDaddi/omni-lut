// Output accumulator below the PE array (paper Fig. 5 / Fig. 9).
// One bank per array column, each word = the NRAC partial sums of that
// column's PE (FP32). One write per bank per cycle:
//   valid[c]:  bank_c[addr_c] <= (first ? +0 : bank_c[addr_c]) + din_c
// with NRAC FP32 adders per bank. WS adds the folds of the reduction here;
// OS-V stores the drained tiles (first = 1).
// The address is base + a per-bank counter that counts the bank's writes
// since cnt_rst: counting up (WS: token index) or down from rows-1
// (OS-V drain: the bottom PE row sees the array rows in reverse order).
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
    parameter AW    = 16
) (
    input  wire                 clk,
    input  wire                 cnt_rst,
    input  wire                 count_down,
    input  wire [AW-1:0]        base,
    input  wire                 first,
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
            wire [AW-1:0]     addr = count_down ? base + (ROWS - 1) - cnt : base + cnt;
            wire [32*NRAC-1:0] old = first ? {32*NRAC{1'b0}} : bank[addr];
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
