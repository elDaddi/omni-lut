// PE array (paper Sec. IV-D, Fig. 9): ROWS x COLS PEs with NRAC RACs each, one
// LGU per row, one Weight FIFO per PE, and the output accumulator.
// PE (r, c) is row r, column c. Its RAC j computes output c*NRAC + j of the row.
//
// WS (mode_ws = 1, prefill)
//   - Each row holds one step (a group of 4 elements at one bit-plane). Its
//     weights are shifted down the columns into the PEs (w_load, w_top).
//   - LGU r builds the LUT for row r. The LUT moves one PE to the right per cycle,
//     the partial sums move one PE down per cycle.
//   - A token enters row r one cycle after row r-1, so its partial sum meets its
//     next LUT. Row 0 starts from +0.
//   - A row without a step (last fold) passes the partial sum on (ws_pass).
//   - The bottom row feeds the accumulator, which adds the folds.
//
// OS-V (mode_ws = 0, decode)
//   - Only LGU 0 works. Its LUT enters the first PE of every row and moves one PE
//     to the right per cycle, so PE (r, c) runs c cycles behind PE (r, 0).
//   - Each PE takes its weights from its own part of the row's Weight FIFO when
//     the LUT arrives, and every RAC accumulates in place.
//   - Read-out: every row has its own output line, COLS FP32 lanes wide. With
//     out_en = 1 each PE drives the result of RAC out_sel, so a tile leaves in NRAC
//     cycles. The paper does not give the width of this line.
//   - Option own_lgu = 1: row r uses LGU r, for weights with one scale set per
//     COLS*NRAC outputs. Tested, but not used by the reported configurations.
//
// E12 = 1 (extensions E1/E2, decode only, off by default): every OS-V FIFO
// entry also carries the number of the PE's RACs that read the step (the first
// ones: RAC n reads iff n < count, pe LANE_EN), and LGU 0's output is
// brought out for the E2 bound unit (lgu0_valid, lgu0_lut). See lut_core.v.
//
// ZP_END = 1 (option, off by default): the zero point is added once at the end instead of
// inside the first plane's table (8 LUT entries on every plane, see lgu.v).
//   - zp_chain.v adds up z over the groups, one FP32 adder per row. In WS a small memory
//     (z_mem, one FP32 word per token) adds the folds, like the accumulator does.
//   - WS: the sum Z of a token enters its partial sums at the top of the PE columns
//     (instead of +0) in the last fold (seed_on, seed_addr). No extra addition.
//     The step list must be plane-major, so that Z is complete by then.
//   - OS-V: the read-out goes through the accumulator's adders, which are idle in OS-V and
//     add Z to every output: row_data comes 2 cycles after out_en.
//   - LUTs are one cycle earlier than below, the LGU has 2 stages.
//
// Timing: an LGU input in cycle t is in the LUT register of PE (r, 0) in t+4 and
// the partial sum is visible in t+5; add c cycles for PE (r, c).
`default_nettype none
module lut_array #(
    parameter ROWS  = 32,
    parameter COLS  = 4,
    parameter NRAC  = 32,
    parameter ACC_DEPTH = 256,
    parameter AW    = 16,
    parameter ALPHA_MB = 10,      // fraction bits of the scales, 10 = all, see lgu.v
    parameter INT_LUT = 0,        // 1 = integer LUT entries (extension E3), see lgu.v
    parameter EB = 16,            // LUT entry width, 16 when INT_LUT = 0
    parameter AB = 32,            // accumulator width with INT_LUT = 1
    parameter PREINV = 0,         // 1 = pre-inverted index, see lgu.v
    parameter WS_OVERLAP = 0,     // 1 = overlapped WS folds, see lut_core.v
    parameter E12 = 0,            // 1 = extensions E1/E2 (lane enables in the FIFO entries)
    parameter ZP_END = 0,         // 1 = zero point added at the end, see above
    parameter NE = (ZP_END != 0) ? 8 : 16      // LUT entries
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire                      mode_ws,
    input  wire                      own_lgu,      // OS-V: row r uses LGU r instead of LGU 0
    input  wire [ROWS*COLS-1:0]      pe_en,        // 0 = PE holds no outputs: no LUT load, no reads
    // LGU inputs, row r at bits [64r+63:64r]
    input  wire [ROWS-1:0]           lgu_valid,
    input  wire [ROWS-1:0]           lgu_first,
    input  wire [64*ROWS-1:0]        lgu_a,
    input  wire [64*ROWS-1:0]        lgu_alpha,
    input  wire [64*ROWS-1:0]        lgu_zp,
    input  wire [8*ROWS-1:0]         lgu_lsb,      // grid exponent of each row (INT_LUT)
    // WS weights, shifted down the columns
    input  wire                      w_load,
    input  wire [4*NRAC*COLS-1:0]    w_top,
    input  wire [ROWS-1:0]           ws_pass,
    // WS_OVERLAP only
    input  wire [ROWS-1:0]           w_row_we,     // write w_top into row r's next-fold register
    input  wire [ROWS-1:0]           lgu_fold,     // LUT starts a new fold
    input  wire [ROWS-1:0]           lgu_pass,     // row has no step in this fold
    input  wire                      seq_on,       // accumulator counters, see accumulator.v
    input  wire [15:0]               seq_m,
    input  wire [15:0]               seq_f,
    // OS-V Weight FIFOs: one entry holds the patterns of one step for all PEs
    input  wire                      fifo_push,
    //   E12: PE P's part is 4*NRAC pattern bits, then the lane count ($clog2(NRAC) + 1 bits)
    input  wire [(4*NRAC + ((E12 != 0) ? $clog2(NRAC) + 1 : 0))*COLS*ROWS-1:0] fifo_din,
    // ZP_END, WS: with row 0's LGU input, start this token's sums from z_mem[seed_addr]
    input  wire                      seed_on,
    input  wire [AW-1:0]             seed_addr,
    // clear the partial sums (OS-V)
    input  wire                      acc_clr,
    // OS-V output lines, lane r*COLS + c = PE (r, c)
    input  wire                      out_en,
    input  wire [7:0]                out_sel,
    output wire [32*ROWS*COLS-1:0]   row_data,
    // accumulator (WS)
    input  wire                      acc_cnt_rst,
    input  wire [AW-1:0]             acc_base,
    input  wire                      acc_first,
    input  wire [AW-1:0]             rd_addr,
    output wire [32*NRAC*COLS-1:0]   rd_data,
    // LGU 0 output (E12: E2 bound unit in lut_core)
    output wire                      lgu0_valid,
    output wire [NE*EB-1:0]          lgu0_lut
);
    localparam PW = 4 * NRAC;            // pattern bits per PE
    localparam CW = $clog2(NRAC) + 1;               // E12 lane count width
    localparam FW = PW + ((E12 != 0) ? CW : 0);     // FIFO entry per PE: patterns [+ lane count]
    localparam FD = (COLS > 4) ? 1 << $clog2(COLS + 4) : 8;   // Weight FIFO depth: PE column c holds up to 4 + c entries

    // Nets between PEs are arrays, not one wide bus: this simulates much faster.

    // ---------------- LGUs ----------------
    wire         l_valid [0:ROWS-1];
    wire         l_first [0:ROWS-1];
    wire [NE*EB-1:0] l_lut [0:ROWS-1];
    wire [15:0]  l_z [0:ROWS-1];
    genvar r, c;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_lgu
            lgu #(.ALPHA_MB(ALPHA_MB), .INT_LUT(INT_LUT), .EB(EB), .PREINV(PREINV), .ZP_END(ZP_END)) u_lgu (.clk(clk), .rst(rst),
                       .in_valid(lgu_valid[r]), .in_first(lgu_first[r]),
                       .in_a(lgu_a[64*r +: 64]), .in_alpha(lgu_alpha[64*r +: 64]),
                       .in_zp(lgu_zp[64*r +: 64]), .in_lsb(lgu_lsb[8*r +: 8]),
                       .out_valid(l_valid[r]), .out_first(l_first[r]),
                       .out_lut(l_lut[r]), .out_z(l_z[r]));
        end
    endgenerate

    assign lgu0_valid = l_valid[0];
    assign lgu0_lut   = l_lut[0];

    // WS_OVERLAP: delay the fold and pass flags by the LGU latency (3 cycles, 2 with ZP_END)
    localparam LL = (ZP_END != 0) ? 1 : 2;
    wire l_fold [0:ROWS-1];
    wire l_pass [0:ROWS-1];
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_flag
            if (WS_OVERLAP != 0) begin : g_on
                reg [2:0] fd, pd;
                always @(posedge clk) begin
                    fd <= {fd[1:0], lgu_fold[r]};
                    pd <= {pd[1:0], lgu_pass[r]};
                end
                assign l_fold[r] = fd[LL];
                assign l_pass[r] = pd[LL];
            end else begin : g_off
                assign l_fold[r] = 1'b0;
                assign l_pass[r] = 1'b0;
            end
        end
    endgenerate

    // ---------------- ZP_END: sum of the zero point terms ----------------
    wire [31:0] zc [0:ROWS-1];
    wire [32*COLS-1:0] seed_z;                 // starting value of the partial sums of column c
    generate if (ZP_END != 0) begin : g_zp
        for (r = 0; r < ROWS; r = r + 1) begin : g_chain
            wire [31:0] above;
            if (r == 0) begin : g_top assign above = 32'd0; end
            else begin : g_low assign above = zc[r-1]; end
            zp_chain u_z (.clk(clk), .mode_ws(mode_ws), .clr(rst | acc_clr), .valid(l_valid[r]),
                          .first(l_first[r]), .z(l_z[r]), .sum_in(above), .sum(zc[r]));
        end
        // folds: one FP32 word per token, same address and fold order as the accumulator
        reg          zb_v, s_on1, s_on2;
        reg  [31:0]  s_z;
        reg  [AW-1:0] s_ad;
        wire [31:0]  z_rd;
        always @(posedge clk) zb_v <= rst ? 1'b0 : (mode_ws & l_valid[ROWS-1]);
        accumulator #(.C(1), .NRAC(1), .DEPTH(ACC_DEPTH), .AW(AW), .WS_OVERLAP(WS_OVERLAP)) u_zmem (
            .clk(clk), .cnt_rst(acc_cnt_rst), .base(acc_base), .first(acc_first),
            .seq_on(seq_on), .seq_m(seq_m), .seq_f(seq_f), .valid(zb_v), .din(zc[ROWS-1]),
            .rd_addr(s_ad), .rd_data(z_rd), .ext_on(1'b0), .ext_a(32'd0), .ext_b(32'd0), .ext_sum());
        // seed_on comes with the LGU input; the LUT is in PE (0, c) 3 + c cycles later
        integer sc;
        always @(posedge clk) begin
            s_on1 <= seed_on;
            s_on2 <= s_on1;
            if (seed_on) s_ad <= seed_addr;
            if (s_on1)   s_z  <= z_rd;
        end
        // s_z is there with the LGU output; one more register per column
        reg [31:0] h_z [0:COLS-1];
        reg        h_on [0:COLS-1];
        always @(posedge clk)
            for (sc = 0; sc < COLS; sc = sc + 1) begin
                h_on[sc] <= (sc == 0) ? s_on2 : h_on[sc-1];
                if ((sc == 0) ? s_on2 : h_on[sc-1]) h_z[sc] <= (sc == 0) ? s_z : h_z[sc-1];
            end
        for (c = 0; c < COLS; c = c + 1) begin : g_seed
            assign seed_z[32*c +: 32] = h_on[c] ? h_z[c] : 32'd0;
        end
    end else begin : g_no_zp
        assign seed_z = {32*COLS{1'b0}};
        for (r = 0; r < ROWS; r = r + 1) begin : g_chain
            assign zc[r] = 32'd0;
        end
    end endgenerate

    // ---------------- PE grid (PE index P = r*COLS + c) ----------------
    wire [NE*EB-1:0]   p_lut   [0:ROWS*COLS-1];
    wire               p_first [0:ROWS*COLS-1];
    wire               p_valid [0:ROWS*COLS-1];
    wire               p_fold  [0:ROWS*COLS-1];
    wire               p_pass  [0:ROWS*COLS-1];
    wire [4*NRAC-1:0]  p_w     [0:ROWS*COLS-1];
    wire [32*NRAC-1:0] p_psum  [0:ROWS*COLS-1];
    wire [FW-1:0]      fifo_dout [0:ROWS*COLS-1];
    wire [32*ROWS*COLS-1:0] row_pe;            // read-out of the PEs
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_row
            for (c = 0; c < COLS; c = c + 1) begin : g_col
                localparam integer P  = r * COLS + c;
                localparam integer PL = (c == 0) ? P : P - 1;        // left neighbour
                localparam integer PU = (r == 0) ? P : P - COLS;     // neighbour above
                // LUT source: the PE on the left; for column 0 the row's own LGU (WS, own_lgu) or LGU 0
                wire         src_valid = (c != 0) ? p_valid[PL] : (mode_ws | own_lgu) ? l_valid[r] : l_valid[0];
                wire [NE*EB-1:0] src_lut = (c != 0) ? p_lut[PL] : (mode_ws | own_lgu) ? l_lut[r]   : l_lut[0];
                wire         src_first = (c != 0) ? p_first[PL] : (mode_ws | own_lgu) ? l_first[r] : l_first[0];
                wire         src_fold = (c == 0) ? l_fold[r] : p_fold[PL];
                wire         src_pass = (c == 0) ? l_pass[r] : p_pass[PL];
                wire         w_en     = (WS_OVERLAP != 0) ? w_row_we[r] : w_load;
                wire [4*NRAC-1:0]  w_src  = (WS_OVERLAP != 0 || r == 0) ? w_top[4*NRAC*c +: 4*NRAC] : p_w[PU];
                wire [32*NRAC-1:0] ps_src = (r == 0) ? {NRAC{seed_z[32*c +: 32]}} : p_psum[PU];
                // this PE's part of the row's Weight FIFO; the PE stores an entry in its
                // weight register in the cycle in which it loads the entry's LUT
                fifo #(.W(FW), .DEPTH(FD)) u_fifo (.clk(clk), .rst(rst),
                    .push(fifo_push & pe_en[P]), .din(fifo_din[FW*P +: FW]),
                    .pop(src_valid & pe_en[P] & ~mode_ws), .dout(fifo_dout[P]), .empty(), .full());
                wire [NRAC-1:0] l_en;
                if (E12 != 0) begin : g_len
                    genvar ln;
                    reg [CW-1:0] cnt_q;              // lane count of the step in the PE
                    always @(posedge clk) if (src_valid & pe_en[P] & ~mode_ws) cnt_q <= fifo_dout[P][PW +: CW];
                    for (ln = 0; ln < NRAC; ln = ln + 1) begin : g_ln
                        assign l_en[ln] = (ln < cnt_q);
                    end
                end else begin : g_nolen
                    assign l_en = {NRAC{1'b1}};
                end
                pe #(.NRAC(NRAC), .INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV),
                     .WS_OVERLAP(WS_OVERLAP), .NE(NE), .LANE_EN(E12 != 0)) u_pe (
                    .clk(clk), .rst(rst), .mode_ws(mode_ws),
                    .lut_load(src_valid & pe_en[P]), .lut_in(src_lut),
                    .first_in(src_first),
                    .lut_out(p_lut[P]),
                    .first_out(p_first[P]), .lut_valid_out(p_valid[P]),
                    .fold_in(src_fold), .pass_in(src_pass),
                    .fold_out(p_fold[P]), .pass_out(p_pass[P]),
                    .w_load(w_en), .w_in(w_src), .w_out(p_w[P]),
                    .w_stream(fifo_dout[P][PW-1:0]),
                    .rac_en(p_valid[P]),
                    .rac_pass(mode_ws & ws_pass[r]),
                    .acc_clr(acc_clr),
                    .psum_in(ps_src), .psum_out(p_psum[P]),
                    .out_en(out_en), .out_sel(out_sel), .row_out(row_pe[32*P +: 32]),
                    .lane_en(l_en));
            end
        end
    endgenerate

    // ---------------- bottom row -> accumulator ----------------
    reg  [COLS-1:0]          bot_v;      // bottom PE has a new partial sum (WS)
    wire [32*NRAC*COLS-1:0]  bot_psum;
    generate
        for (c = 0; c < COLS; c = c + 1) begin : g_bot
            always @(posedge clk) bot_v[c] <= rst ? 1'b0 : (mode_ws & p_valid[(ROWS-1)*COLS + c]);
            assign bot_psum[32*NRAC*c +: 32*NRAC] = p_psum[(ROWS-1)*COLS + c];
        end
    endgenerate
    // ZP_END: OS-V results + Z in the accumulator's adders (separate adders if it has too few)
    localparam AL = NRAC*COLS, RL = ROWS*COLS;
    wire [32*AL-1:0] ext_a, ext_b, ext_sum;
    wire             ext_on;
    wire [32*RL-1:0] z_lane;
    generate if (ZP_END != 0) begin : g_end
        for (r = 0; r < ROWS; r = r + 1) begin : g_zl
            assign z_lane[32*COLS*r +: 32*COLS] = {COLS{own_lgu ? zc[r] : zc[0]}};
        end
        if (AL >= RL) begin : g_share
            assign ext_on = out_en;
            assign ext_a  = row_pe;                // zero-extended
            assign ext_b  = z_lane;
            assign row_data = ext_sum[32*RL-1:0];
        end else begin : g_own                   // small test arrays only
            assign ext_on = 1'b0;
            assign ext_a = 0;
            assign ext_b = 0;
            for (r = 0; r < RL; r = r + 1) begin : g_ad
                reg  [31:0] ea, eb, es;
                wire [31:0] ew;
                fp_add #(.EW(8), .MW(23)) u_add (.a(ea), .b(eb), .y(ew));
                always @(posedge clk) begin ea <= z_lane[32*r +: 32]; eb <= row_pe[32*r +: 32]; es <= ew; end
                assign row_data[32*r +: 32] = es;
            end
        end
    end else begin : g_no_end
        assign z_lane = 0;
        assign ext_on = 1'b0;
        assign ext_a = 0;
        assign ext_b = 0;
        assign row_data = row_pe;
    end endgenerate
    accumulator #(.INT_LUT(INT_LUT), .AB(AB), .C(COLS), .NRAC(NRAC), .DEPTH(ACC_DEPTH), .AW(AW),
                  .WS_OVERLAP(WS_OVERLAP)) u_acc (
        .seq_on(seq_on), .seq_m(seq_m), .seq_f(seq_f),
        .clk(clk), .cnt_rst(acc_cnt_rst), .base(acc_base),
        .first(acc_first), .valid(bot_v),
        .din(bot_psum), .rd_addr(rd_addr), .rd_data(rd_data),
        .ext_on(ext_on), .ext_a(ext_a), .ext_b(ext_b), .ext_sum(ext_sum));
endmodule
`default_nettype wire
