// Weight-Stationary Processing Element (INT8 x INT8 -> INT32)
// Weights shift vertically north-to-south when weight_we is asserted.
// Activations flow west-to-east; partial sums flow north-to-south.

module pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Weight loading path (north -> south daisy chain)
    input  logic                     weight_we,
    input  logic signed [DATA_W-1:0] weight_in,
    output logic signed [DATA_W-1:0] weight_out,

    // Compute datapath
    input  logic                     en,
    input  logic signed [DATA_W-1:0] act_in,
    output logic signed [DATA_W-1:0] act_out,
    input  logic signed [ACC_W-1:0]  psum_in,
    output logic signed [ACC_W-1:0]  psum_out
);

    logic signed [DATA_W-1:0]   weight_reg;
    logic signed [2*DATA_W-1:0] prod;
    logic signed [ACC_W-1:0]    prod_ext;
    logic signed [ACC_W-1:0]    mac_res;

    assign weight_out = weight_reg;
    assign prod       = act_in * weight_reg;
    assign prod_ext   = {{(ACC_W - 2*DATA_W){prod[2*DATA_W-1]}}, prod};
    assign mac_res    = psum_in + prod_ext;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_reg <= '0;
            act_out    <= '0;
            psum_out   <= '0;
        end else begin
            if (weight_we) begin
                weight_reg <= weight_in;
            end
            if (en) begin
                act_out  <= act_in;
                psum_out <= mac_res;
            end
        end
    end

endmodule
