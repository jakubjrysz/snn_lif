module tb_lif_layer1_P8_ev_shift;

reg clk;
reg rst;
reg start;
reg clear;
wire busy;
wire done;
wire [4:0] in_raddr;
reg [31:0] in_rdata;
wire [127:0] out_spk;
reg w_we;
reg [2:0] w_lane;
reg [13:0] w_addr;
reg [7:0] w_data;

initial begin
    $from_myhdl(
        clk,
        rst,
        start,
        clear,
        in_rdata,
        w_we,
        w_lane,
        w_addr,
        w_data
    );
    $to_myhdl(
        busy,
        done,
        in_raddr,
        out_spk
    );
end

lif_layer1_P8_ev_shift dut(
    clk,
    rst,
    start,
    clear,
    busy,
    done,
    in_raddr,
    in_rdata,
    out_spk,
    w_we,
    w_lane,
    w_addr,
    w_data
);

endmodule
