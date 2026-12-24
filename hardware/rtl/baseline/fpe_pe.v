// Baseline for synthesis only: one PE of the 64x64 FP16 weight-stationary array
// (paper Sec. V-D), used for the FPE baseline and FIGLUT's attention backend
// (hardware/sim/fp_array.py).
//
//   load:  w <= w_in
//   en:    a_out    <= a_in                        activation to the next PE
//          psum_out <= psum_in + fp32(a_in * w)    partial sum to the next PE
//
// Uses the same FP units and FP32 accumulation as the Omni-LUT RAC, so the two
// can be compared. The product is rounded to FP16 before the FP32 add.
`default_nettype none
module fpe_pe (
    input  wire        clk,
    input  wire        load,
    input  wire        en,
    input  wire [15:0] w_in,
    input  wire [15:0] a_in,
    input  wire [31:0] psum_in,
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
        if (load) w <= w_in;
        if (en) begin
            a_out    <= a_in;
            psum_out <= sum;
        end
    end
endmodule
`default_nettype wire
