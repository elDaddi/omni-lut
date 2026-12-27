// Baseline for synthesis only: fpe_pe with a second weight register, which overlapped folds need.
// The next fold's weights shift down the column through w_out while w holds the fold in use.
//   load:  w_out <= w_in      swap:  w <= w_out      en: as in fpe_pe.v
`default_nettype none
module fpe_pe_overlap (
    input  wire        clk,
    input  wire        load,
    input  wire        swap,
    input  wire        en,
    input  wire [15:0] w_in,
    input  wire [15:0] a_in,
    input  wire [31:0] psum_in,
    output reg  [15:0] w_out,
    output reg  [15:0] a_out,
    output reg  [31:0] psum_out
);
    reg  [15:0] w;
    wire [15:0] p16;
    wire [31:0] p32, sum;
    fp_mul #(.EW(5), .MW(10)) u_mul (.a(a_in), .b(w), .y(p16));
    fp16_to_fp32 u_cvt (.a(p16), .y(p32));
    fp_add #(.EW(8), .MW(23)) u_acc (.a(psum_in), .b(p32), .y(sum));

    always @(posedge clk) begin
        if (load) w_out <= w_in;
        if (swap) w <= w_out;
        if (en) begin
            a_out    <= a_in;
            psum_out <= sum;
        end
    end
endmodule
`default_nettype wire
