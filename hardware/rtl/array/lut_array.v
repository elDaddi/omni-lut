// The ROWS x COLS LUT-based PE array with its LGUs, row Weight FIFOs and
// output accumulator (paper Sec. IV-D, Fig. 9; 32 x 4 PEs x 32 RACs).
//
// Row r has LGU r on its left and PEs (r, 0..COLS-1). PE (r, c) RAC j owns
// output lane c*NRAC + j of the array's tile.
//
// WS (mode_ws = 1, prefill). Every row holds one reduction step (a 4-element
// group at one bit-plane): its binary weights sit in the PEs' weight
// registers, loaded by shifting down the columns (w_load, w_top enters row 0).
// LGU r builds the LUT of (token, its step) and the LUT moves one PE to the
// right per cycle; partial sums move one PE down per cycle; tokens enter row
// r one cycle after row r-1, so a token's partial sum meets its next LUT.
// Row 0 starts from +0. A row without a step (last fold) passes the partial
// sum on (ws_pass). The bottom row's partial sums go to the accumulator,
// which adds the folds of the reduction.
//
// OS-V (mode_ws = 0, decode). Q·Kᵀ and P·V: only LGU 0 works and its LUT goes to
// the first PE of every row. Weight layers (own_lgu = 1): row r takes the LUT of
// its own LGU r, because the row's COLS*NRAC outputs have their own scale set.
// (This differs from the paper, which uses LGU 0 for every decode operation.)
// From the first PE the LUT moves one PE to the right per cycle, as in WS (paper
// Fig. 5 and 9), so PE (r, c) works on a step c cycles after PE (r, 0). Row r
// takes its binary weights from its own Weight FIFO (fifo_push / fifo_din, one
// entry = the COLS*NRAC patterns of the row per step). The FIFO is split by
// column; each part is popped when the LUT is in that column's PE, so the
// weights need no extra delay registers. Every RAC accumulates in place. The
// sums then leave on the row output lines: every PE row has its own line to
// the buffer (paper Fig. 5 and 9), COLS lanes of FP32 wide, and with out_en = 1
// each PE puts the result of its RAC out_sel on its lane. All rows send at the
// same time, so a tile leaves in NRAC cycles. The paper does not give the
// width of the line; this one moves ROWS*COLS results per cycle in total.
//
// pe_en gates PEs that hold no output columns (no LUT load, no reads).
// Timing: an LGU input in cycle t is in the PE (r, 0) LUT register in cycle
// t+4 (LGU 3 stages + LUT register), RAC result visible in cycle t+5; c cycles
// later in PE (r, c).
`default_nettype none
module lut_array #(
    parameter ROWS  = 32,
    parameter COLS  = 4,
    parameter NRAC  = 32,
    parameter ACC_DEPTH = 256,
    parameter AW    = 16,
    parameter ALPHA_MB = 10,      // E10 mantissa-limited scale multipliers (10 = off), see lgu.v
    parameter INT_LUT = 0,        // E4 integer LUT entries + integer RACs (0 = off), see lgu.v / rac.v
    parameter EB = 16,            // E4 LUT entry width (16 when INT_LUT = 0)
    parameter AB = 32,            // E4 accumulator width
    parameter PREINV = 0,         // E4 pre-inverted half-LUT index (0 = off)
    parameter WS_OVERLAP = 0      // WS folds overlap (0 = off), see lut_core.v
) (
    input  wire                      clk,
    input  wire                      rst,
    input  wire                      mode_ws,
    input  wire                      own_lgu,      // OS-V: every row uses its own LGU
    input  wire [ROWS*COLS-1:0]      pe_en,
    // LGU inputs, one set per row (row r at [64r+63:64r] etc.)
    input  wire [ROWS-1:0]           lgu_valid,
    input  wire [ROWS-1:0]           lgu_first,
    input  wire [64*ROWS-1:0]        lgu_a,
    input  wire [64*ROWS-1:0]        lgu_alpha,
    input  wire [64*ROWS-1:0]        lgu_zp,
    input  wire [8*ROWS-1:0]         lgu_lsb,      // E4 grid exponent per row (ignored when off)
    // WS weight load (shift down the columns)
    input  wire                      w_load,
    input  wire [4*NRAC*COLS-1:0]    w_top,
    input  wire [ROWS-1:0]           ws_pass,
    // WS_OVERLAP (ignored when off): w_row_we writes w_top into one row's
    // next-fold registers; lgu_fold / lgu_pass travel with the LUT
    input  wire [ROWS-1:0]           w_row_we,
    input  wire [ROWS-1:0]           lgu_fold,
    input  wire [ROWS-1:0]           lgu_pass,
    input  wire                      seq_on,
    input  wire [15:0]               seq_m,
    input  wire [15:0]               seq_f,
    // OS-V row Weight FIFOs
    input  wire                      fifo_push,
    input  wire [4*NRAC*COLS*ROWS-1:0] fifo_din,
    // partial sums
    input  wire                      acc_clr,
    // OS-V row output lines: lane r*COLS + c = PE (r, c)
    input  wire                      out_en,
    input  wire [7:0]                out_sel,
    output wire [32*ROWS*COLS-1:0]   row_data,
    // accumulator (WS)
    input  wire                      acc_cnt_rst,
    input  wire [AW-1:0]             acc_base,
    input  wire                      acc_first,
    input  wire [AW-1:0]             rd_addr,
    output wire [32*NRAC*COLS-1:0]   rd_data
);
    localparam PW = 4 * NRAC;            // pattern bits per PE
    localparam FD = (COLS > 4) ? 1 << $clog2(COLS + 4) : 8;   // Weight FIFO depth: 4 + c entries are in flight

    // Per-PE / per-row nets are net arrays, not one wide bus, so a change in
    // one PE does not wake up every reader of the bus in simulation.

    // ---------------- LGUs ----------------
    wire         l_valid [0:ROWS-1];
    wire         l_first [0:ROWS-1];
    wire [16*EB-1:0] l_lut [0:ROWS-1];
    genvar r, c;
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_lgu
            lgu #(.ALPHA_MB(ALPHA_MB), .INT_LUT(INT_LUT), .EB(EB), .PREINV(PREINV)) u_lgu (.clk(clk), .rst(rst),
                       .in_valid(lgu_valid[r]), .in_first(lgu_first[r]),
                       .in_a(lgu_a[64*r +: 64]), .in_alpha(lgu_alpha[64*r +: 64]),
                       .in_zp(lgu_zp[64*r +: 64]), .in_lsb(lgu_lsb[8*r +: 8]),
                       .out_valid(l_valid[r]), .out_first(l_first[r]),
                       .out_lut(l_lut[r]));
        end
    endgenerate

    // WS_OVERLAP: fold / pass flags delayed like the LUT (LGU latency = 3)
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
                assign l_fold[r] = fd[2];
                assign l_pass[r] = pd[2];
            end else begin : g_off
                assign l_fold[r] = 1'b0;
                assign l_pass[r] = 1'b0;
            end
        end
    endgenerate

    // ---------------- PE grid (PE index P = r*COLS + c) ----------------
    wire [16*EB-1:0]   p_lut   [0:ROWS*COLS-1];
    wire               p_first [0:ROWS*COLS-1];
    wire               p_valid [0:ROWS*COLS-1];
    wire               p_fold  [0:ROWS*COLS-1];
    wire               p_pass  [0:ROWS*COLS-1];
    wire [4*NRAC-1:0]  p_w     [0:ROWS*COLS-1];
    wire [32*NRAC-1:0] p_psum  [0:ROWS*COLS-1];
    wire [4*NRAC-1:0]  fifo_dout [0:ROWS*COLS-1];
    generate
        for (r = 0; r < ROWS; r = r + 1) begin : g_row
            for (c = 0; c < COLS; c = c + 1) begin : g_col
                localparam integer P  = r * COLS + c;
                localparam integer PL = (c == 0) ? P : P - 1;        // left neighbour
                localparam integer PU = (r == 0) ? P : P - COLS;     // neighbour above
                // LUT source: left neighbour; for c = 0 the row's LGU (WS, OS-V with own_lgu) or LGU 0
                wire         src_valid = (c != 0) ? p_valid[PL] : (mode_ws | own_lgu) ? l_valid[r] : l_valid[0];
                wire [16*EB-1:0] src_lut = (c != 0) ? p_lut[PL] : (mode_ws | own_lgu) ? l_lut[r]   : l_lut[0];
                wire         src_first = (c != 0) ? p_first[PL] : (mode_ws | own_lgu) ? l_first[r] : l_first[0];
                wire         src_fold = (c == 0) ? l_fold[r] : p_fold[PL];
                wire         src_pass = (c == 0) ? l_pass[r] : p_pass[PL];
                wire         w_en     = (WS_OVERLAP != 0) ? w_row_we[r] : w_load;
                wire [4*NRAC-1:0]  w_src  = (WS_OVERLAP != 0 || r == 0) ? w_top[4*NRAC*c +: 4*NRAC] : p_w[PU];
                wire [32*NRAC-1:0] ps_src = (r == 0) ? {32*NRAC{1'b0}} : p_psum[PU];
                // this PE's part of the row Weight FIFO (OS-V)
                fifo #(.W(PW), .DEPTH(FD)) u_fifo (.clk(clk), .rst(rst),
                    .push(fifo_push & pe_en[P]), .din(fifo_din[PW*P +: PW]),
                    .pop(p_valid[P] & ~mode_ws), .dout(fifo_dout[P]), .empty(), .full());
                pe #(.NRAC(NRAC), .INT_LUT(INT_LUT), .EB(EB), .AB(AB), .PREINV(PREINV),
                     .WS_OVERLAP(WS_OVERLAP)) u_pe (
                    .clk(clk), .rst(rst), .mode_ws(mode_ws),
                    .lut_load(src_valid & pe_en[P]), .lut_in(src_lut),
                    .first_in(src_first),
                    .lut_out(p_lut[P]),
                    .first_out(p_first[P]), .lut_valid_out(p_valid[P]),
                    .fold_in(src_fold), .pass_in(src_pass),
                    .fold_out(p_fold[P]), .pass_out(p_pass[P]),
                    .w_load(w_en), .w_in(w_src), .w_out(p_w[P]),
                    .w_stream(fifo_dout[P]),
                    .rac_en(p_valid[P]),
                    .rac_pass(mode_ws & ws_pass[r]),
                    .acc_clr(acc_clr),
                    .psum_in(ps_src), .psum_out(p_psum[P]),
                    .out_en(out_en), .out_sel(out_sel), .row_out(row_data[32*P +: 32]));
            end
        end
    endgenerate

    // ---------------- bottom row -> accumulator ----------------
    reg  [COLS-1:0]          bot_v;      // bottom PE updated in the previous cycle (WS)
    wire [32*NRAC*COLS-1:0]  bot_psum;
    generate
        for (c = 0; c < COLS; c = c + 1) begin : g_bot
            always @(posedge clk) bot_v[c] <= rst ? 1'b0 : (mode_ws & p_valid[(ROWS-1)*COLS + c]);
            assign bot_psum[32*NRAC*c +: 32*NRAC] = p_psum[(ROWS-1)*COLS + c];
        end
    endgenerate
    accumulator #(.INT_LUT(INT_LUT), .AB(AB), .C(COLS), .NRAC(NRAC), .DEPTH(ACC_DEPTH), .AW(AW),
                  .WS_OVERLAP(WS_OVERLAP)) u_acc (
        .seq_on(seq_on), .seq_m(seq_m), .seq_f(seq_f),
        .clk(clk), .cnt_rst(acc_cnt_rst), .base(acc_base),
        .first(acc_first), .valid(bot_v),
        .din(bot_psum), .rd_addr(rd_addr), .rd_data(rd_data));
endmodule
`default_nettype wire
