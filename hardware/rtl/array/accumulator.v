// Output accumulator below the PE array (paper Fig. 5 and 9). WS only.
//
// Adds up the folds of a reduction. There is one bank per array column; a word
// holds the NRAC partial sums (FP32) of that column's bottom PE.
//
//   valid[c] = 1:   bank_c[addr] <= (first fold ? +0 : bank_c[addr]) + din_c
//
// Three stages, one sum per cycle: read the bank | add | write the bank. The
// registers old_q and sum_q keep the memory out of the adder's cycle. The new
// word can be read 3 cycles after valid; a token's next fold comes at least
// ROWS cycles later (lut_core.v), so ROWS must be 3 or more with WS_OVERLAP = 1.
//
// addr = base + number of writes since cnt_rst, which is the token index.
//
// WS_OVERLAP = 1: folds arrive without a gap and reach the banks at different
// times, so each bank counts tokens (seq_m per fold) and folds (seq_f per column
// tile) itself, instead of using base and first.
//
// OS-V does not use this module: its sums are complete inside the PEs.
//
// ext_on = 1 (ZP_END, OS-V, see lut_array.v): the adders form ext_a + ext_b instead,
// ext_sum comes 2 cycles later and no bank is written.
//
// INT_LUT = 1 (extension E3): the words are AB-bit integers, sign-extended to
// 32 bits, and the adders are integer adders that wrap. fix_to_fp32 converts the
// final sums on the read side.
`default_nettype none
module accumulator #(
    parameter INT_LUT = 0,
    parameter AB    = 32,
    parameter C     = 4,
    parameter NRAC  = 32,
    parameter DEPTH = 256,
    parameter AW    = 16,
    parameter WS_OVERLAP = 0
) (
    input  wire                 clk,
    input  wire                 cnt_rst,
    input  wire [AW-1:0]        base,
    input  wire                 first,
    input  wire                 seq_on,      // use the per-bank counters (WS_OVERLAP)
    input  wire [15:0]          seq_m,       // tokens per fold
    input  wire [15:0]          seq_f,       // folds per column tile
    input  wire [C-1:0]         valid,
    input  wire [32*NRAC*C-1:0] din,
    input  wire [AW-1:0]        rd_addr,
    output wire [32*NRAC*C-1:0] rd_data,
    input  wire                 ext_on,
    input  wire [32*NRAC*C-1:0] ext_a,
    input  wire [32*NRAC*C-1:0] ext_b,
    output wire [32*NRAC*C-1:0] ext_sum
);
    genvar c, j;
    generate
        for (c = 0; c < C; c = c + 1) begin : g_bank
            reg [32*NRAC-1:0] bank [0:DEPTH-1];
            reg [AW-1:0]      cnt;
            wire              sq;             // 1 = use this bank's own counters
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
            wire [AW-1:0]     addr = sq ? sq_addr : base + cnt;
            wire [32*NRAC-1:0] old = (sq ? sq_first : first) ? {32*NRAC{1'b0}} : bank[addr];
            wire [32*NRAC-1:0] sum;
            reg  [32*NRAC-1:0] old_q, din_q, sum_q;  // stage 1 -> 2, stage 2 -> 3
            reg  [AW-1:0]      addr_1, addr_2;
            reg                val_1 = 1'b0, val_2 = 1'b0;
            for (j = 0; j < NRAC; j = j + 1) begin : g_add
                if (INT_LUT == 0) begin : g_fp
                    fp_add #(.EW(8), .MW(23)) u_add (.a(old_q[32*j +: 32]), .b(din_q[32*j +: 32]),
                                                    .y(sum[32*j +: 32]));
                end else begin : g_int
                    wire [AB-1:0] s = old_q[32*j +: AB] + din_q[32*j +: AB];
                    assign sum[32*j +: 32] = {{(33-AB){s[AB-1]}}, s[AB-2:0]};
                end
            end
            always @(posedge clk) begin
                if (cnt_rst) cnt <= 0;
                else if (valid[c]) cnt <= cnt + 1;
                // stage 1: read
                val_1  <= valid[c] && !cnt_rst;
                addr_1 <= addr;
                old_q  <= ext_on ? ext_a[32*NRAC*c +: 32*NRAC] : old;
                din_q  <= ext_on ? ext_b[32*NRAC*c +: 32*NRAC] : din[32*NRAC*c +: 32*NRAC];
                // stage 2: add
                val_2  <= val_1;
                addr_2 <= addr_1;
                sum_q  <= sum;
                // stage 3: write
                if (val_2) bank[addr_2] <= sum_q;
            end
            assign rd_data[32*NRAC*c +: 32*NRAC] = bank[rd_addr];
            assign ext_sum[32*NRAC*c +: 32*NRAC] = sum_q;
        end
    endgenerate
endmodule
`default_nettype wire
