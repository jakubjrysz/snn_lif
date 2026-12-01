module tb_snn_net_P8_ev_shift;

reg clk;
reg rst;
reg start;
reg clear;
wire busy;
wire done;
reg in_we;
reg [4:0] in_waddr;
reg [31:0] in_wdata;
wire [9:0] out_spk;
reg [3:0] cnt_sel;
wire [7:0] cnt_out;

initial begin
    $from_myhdl(
        clk,
        rst,
        start,
        clear,
        in_we,
        in_waddr,
        in_wdata,
        cnt_sel
    );
    $to_myhdl(
        busy,
        done,
        out_spk,
        cnt_out
    );
end

snn_net_P8_ev_shift dut(
    clk,
    rst,
    start,
    clear,
    busy,
    done,
    in_we,
    in_waddr,
    in_wdata,
    out_spk,
    cnt_sel,
    cnt_out
);

endmodule
