// For synthesis only (cost estimate, extension E1): what LANE_EN = 1 adds to one
// PE with its FIFO entry's lane count (lut_array.v): RAC n reads iff n < cnt,
// en_n = rac_en & ((n < cnt) | mode_ws | rac_pass).
`default_nettype none
module e1_lane_gate #(
    parameter NRAC = 32
) (
    input  wire                   rac_en,
    input  wire                   mode_ws,
    input  wire                   rac_pass,
    input  wire [$clog2(NRAC):0]  cnt,
    output wire [NRAC-1:0]        en
);
    genvar n;
    generate
        for (n = 0; n < NRAC; n = n + 1) begin : g_n
            assign en[n] = rac_en & ((n < cnt) | mode_ws | rac_pass);
        end
    endgenerate
endmodule
`default_nettype wire
