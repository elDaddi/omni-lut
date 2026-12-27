// Prints what tb_core's array does in every clock cycle of an OS-V (decode) run,
// for PE 0 and its first RAC. Compiled next to tb_core as a second top module:
//   iverilog -s tb_core -s trace_core ...
// Used by hardware/scripts/worked_example.py --rtl. Simulation only.
//
// One line per cycle, counted from the cycle after start is sampled:
//   TRACE cycle state fifo_push lgu_in lgu_out pe_lut_valid out_en acc0
// The values are those of the registers just before the clock edge that ends the cycle.
`timescale 1ns/1ps
`default_nettype none
module trace_core;
    integer cyc = 0;
    always @(posedge tb_core.clk) begin
        if (tb_core.start) cyc = 0;
        else if (tb_core.busy) begin
            cyc = cyc + 1;
            $display("TRACE %0d %0d %0d %0d %0d %0d %0d %h", cyc, tb_core.dut.state,
                     tb_core.dut.fifo_push, tb_core.dut.lgu_valid[0],
                     tb_core.dut.u_array.l_valid[0], tb_core.dut.u_array.p_valid[0],
                     tb_core.dut.out_en, tb_core.dut.u_array.p_psum[0][31:0]);
        end
    end
endmodule
`default_nettype wire
