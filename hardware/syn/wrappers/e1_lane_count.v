// For synthesis only (cost estimate, extension E1): the lane counts that
// lut_core.v writes into the FIFO entries of one OS-V step, one per PE:
// count_P = clamp(tc - (tile_base + P*NRAC), 0, NRAC), tc = tier_cum[step_e[s]].
`default_nettype none
module e1_lane_count #(
    parameter NPE  = 128,
    parameter NRAC = 32
) (
    input  wire [15:0]                         tc,
    input  wire [15:0]                         tile_base,
    output wire [NPE*($clog2(NRAC)+1)-1:0]     cnt
);
    localparam CW = $clog2(NRAC) + 1;
    genvar p;
    generate
        for (p = 0; p < NPE; p = p + 1) begin : g_p
            wire [15:0] b = tile_base + p * NRAC;
            wire [15:0] d = tc - b;
            assign cnt[CW*p +: CW] = (tc <= b) ? 0 : (d >= NRAC) ? NRAC : d[CW-1:0];
        end
    endgenerate
endmodule
`default_nettype wire
