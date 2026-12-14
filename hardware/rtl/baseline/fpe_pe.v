// FPE baseline PE (synthesis only): one processing element of the 64x64 FP16
// weight-stationary systolic array the simulator uses for the FPE baseline and
// for FIGLUT's FP backend (hardware/sim/fp_array.py, paper Sec. V-D).
//
//   load:  w <= w_in                      (stationary FP16 weight)
//   en:    a_out    <= a_in               (activation moves east)
//          psum_out <= psum_in + fp32(a_in * w)   (partial sum moves south)
//
// Same FP blocks and the same FP32 accumulation as the Omni-LUT RAC
// (hardware/rtl/lut/rac.v), so both are priced the same way. The product is rounded
// to FP16 before the FP32 add (one extra rounding; irrelevant for area/power).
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
