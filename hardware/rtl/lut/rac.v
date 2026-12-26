// Read-and-Accumulate unit (RAC), paper Sec. IV-D, Fig. 9.
// Bit-exact with software/omnilut/lut/pe_rac/pe_rac.py.
//
// Reads one LUT entry with 4 sign bits and adds it to a partial sum, in one cycle.
//
//   read         first = 1 (plane 0): v = lut[pattern]   (z is already in the entry)
//                first = 0, s0 = 1:   v =  lut[k]        k = pattern[2:0]
//                first = 0, s0 = 0:   v = -lut[~k]       (sign flip)
//   accumulate   en:          acc <= base + v   base = psum_in (WS) or acc (OS-V)
//                en and pass: acc <= psum_in    (WS row without a step)
//                clr:         acc <= +0
`default_nettype none
module rac (
    input  wire         clk,
    input  wire         clr,        // set acc to +0 (wins over en)
    input  wire         en,         // read and accumulate
    input  wire         pass,       // with en: copy psum_in, no read
    input  wire         mode_ws,    // 1 = WS, 0 = OS-V
    input  wire [255:0] lut,        // 16 FP16 entries, see lgu.v
    input  wire         first,      // LUT of plane 0
    input  wire [3:0]   pattern,    // {s0, s1, s2, s3}, 1 = +1
    input  wire [31:0]  psum_in,
    output reg  [31:0]  acc
);
    wire       s0  = pattern[3];
    wire [2:0] k   = pattern[2:0];
    wire [3:0] idx = first ? pattern : {1'b0, s0 ? k : ~k};
    wire [15:0] ent [0:15];
    genvar gm;
    generate
        for (gm = 0; gm < 16; gm = gm + 1) begin : g_ent
            assign ent[gm] = lut[16*gm +: 16];
        end
    endgenerate
    wire [15:0] e   = ent[idx];
    wire        neg = ~first & ~s0;
    wire [15:0] v16 = {e[15] ^ neg, e[14:0]};
    wire [31:0] v32, sum;
    fp16_to_fp32 u_cvt (.a(v16), .y(v32));
    fp_add #(.EW(8), .MW(23)) u_acc (.a(mode_ws ? psum_in : acc), .b(v32), .y(sum));

    always @(posedge clk) begin
        if (clr)     acc <= 32'd0;
        else if (en) acc <= pass ? psum_in : sum;
    end
endmodule
`default_nettype wire
