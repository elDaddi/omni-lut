// Decides when the next token may enter bqu_loop.v, so that nothing behind the
// encoder has to stop (extension E1). go = 1: the token enters in this cycle.
//
// A token waits
//   - when a token in its second round takes the first encoder stage (bqu_ready = 0);
//   - Values only: when it completes a group of 4 and the cache writer still needs
//     the write port for the group before. A group of P planes needs P cycles, or
//     P + 1 if P > S (kv_writer_e1.v). Groups of at most 4 planes never wait.
//
// All latencies behind this point are fixed, so spacing the inputs is enough: no
// signal comes back from the writer. While go = 0 the source holds the token.
`default_nettype none
module bqu_feed #(
    parameter S = 5
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        pass_rst,      // start of a pass (tok_rst of the writer)
    input  wire        valid,         // a token is waiting
    input  wire        path,          // 0 = Value, 1 = Key
    input  wire [3:0]  planes,        // planes to write, Keys including the AS-Bit
    input  wire [2:0]  pos,           // low bits of its position in the cache
    input  wire        bqu_ready,
    output wire        go,
    output wire [6:0]  tag            // for bqu_loop in_tag
);
    reg [3:0] left;                   // cycles until the next group may be complete
    reg [3:0] gmax;
    wire [3:0] nmax = (planes > gmax) ? planes : gmax;
    wire       gend = ~path & (pos[1:0] == 2'd3);
    assign go  = valid & bqu_ready & ~(gend & (left != 4'd0));
    assign tag = {planes, pos};
    always @(posedge clk) begin
        if (rst || pass_rst) begin
            left <= 4'd0; gmax <= 4'd0;
        end else begin
            if (left != 4'd0) left <= left - 4'd1;
            if (go && !path) begin
                gmax <= gend ? 4'd0 : nmax;
                if (gend) left <= (nmax > S) ? nmax : nmax - 4'd1;
            end
        end
    end
endmodule
`default_nettype wire
