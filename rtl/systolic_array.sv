// Parameterized N x N Weight-Stationary Systolic Array with Input Skew & Output Deskew
//
// Interface convention (flat packed little-endian vectors for universal simulator/EDA support):
//   - weight_in[c*DATA_W +: DATA_W]: weight fed into column c from the north edge.
//     Assert weight_we for N cycles, feeding row (N-1) first down to row 0 so PE(r,c) holds W[r,c].
//   - act_in[r*DATA_W +: DATA_W]: activation lane r of the current input row A[m, :].
//     Row r is internally skewed by r cycles before entering PE(r, 0).
//   - psum_out[c*ACC_W +: ACC_W]: deskewed INT32 output column c of Y[m, :].
//     Column c is internally deskewed by (N-1-c) cycles so all N columns align with out_valid.
//   - Pipeline latency from (in_valid && en) to out_valid: exactly (2*N - 1) clock cycles.

module systolic_array #(
    parameter int N      = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Weight loading (N cycles, row N-1 first down to row 0)
    input  logic                    weight_we,
    input  logic [N*DATA_W-1:0]     weight_in,

    // Streaming activation input & aligned partial-sum output
    input  logic                    en,
    input  logic                    in_valid,
    input  logic [N*DATA_W-1:0]     act_in,

    output logic                    out_valid,
    output logic [N*ACC_W-1:0]      psum_out
);

    localparam int LATENCY = (2 * N) - 1;

    // Interconnect grids between PEs (south-edge weights & east-edge activations are intentionally unused)
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [DATA_W-1:0] w_grid    [0:N][0:N-1];
    logic signed [DATA_W-1:0] act_grid  [0:N-1][0:N];
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [ACC_W-1:0]  psum_grid [0:N][0:N-1];

    // Valid pipeline tracker (matches exact 2*N - 1 cycle array + skew/deskew latency)
    logic [LATENCY-1:0] valid_pipe;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= '0;
        end else if (en) begin
            if (LATENCY == 1) begin
                valid_pipe[0] <= in_valid;
            end else begin
                valid_pipe <= {valid_pipe[LATENCY-2:0], in_valid};
            end
        end
    end

    assign out_valid = valid_pipe[LATENCY-1];

    genvar r, c;
    generate
        // North boundary: unpack weight_in and tie top psum_in to 0
        for (c = 0; c < N; c = c + 1) begin : gen_north
            assign w_grid[0][c]    = signed'(weight_in[c*DATA_W +: DATA_W]);
            assign psum_grid[0][c] = '0;
        end

        // West boundary: triangular input skew registers (row r delayed by r cycles)
        for (r = 0; r < N; r = r + 1) begin : gen_skew
            logic signed [DATA_W-1:0] act_lane;
            assign act_lane = signed'(act_in[r*DATA_W +: DATA_W]);

            if (r == 0) begin : gen_skew_zero
                assign act_grid[0][0] = act_lane;
            end else begin : gen_skew_regs
                logic signed [DATA_W-1:0] skew_sr [0:r-1];

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int i = 0; i < r; i = i + 1) begin
                            skew_sr[i] <= '0;
                        end
                    end else if (en) begin
                        skew_sr[0] <= act_lane;
                        for (int i = 1; i < r; i = i + 1) begin
                            skew_sr[i] <= skew_sr[i-1];
                        end
                    end
                end

                assign act_grid[r][0] = skew_sr[r-1];
            end
        end

        // N x N PE Mesh
        for (r = 0; r < N; r = r + 1) begin : gen_row
            for (c = 0; c < N; c = c + 1) begin : gen_col
                pe #(
                    .DATA_W (DATA_W),
                    .ACC_W  (ACC_W)
                ) u_pe (
                    .clk        (clk),
                    .rst_n      (rst_n),
                    .weight_we  (weight_we),
                    .weight_in  (w_grid[r][c]),
                    .weight_out (w_grid[r+1][c]),
                    .en         (en),
                    .act_in     (act_grid[r][c]),
                    .act_out    (act_grid[r][c+1]),
                    .psum_in    (psum_grid[r][c]),
                    .psum_out   (psum_grid[r+1][c])
                );
            end
        end

        // South boundary: triangular output deskew registers (col c delayed by N-1-c cycles)
        for (c = 0; c < N; c = c + 1) begin : gen_deskew
            localparam int DESKEW_D = (N - 1) - c;

            if (DESKEW_D == 0) begin : gen_deskew_zero
                assign psum_out[c*ACC_W +: ACC_W] = psum_grid[N][c];
            end else begin : gen_deskew_regs
                logic signed [ACC_W-1:0] deskew_sr [0:DESKEW_D-1];

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int i = 0; i < DESKEW_D; i = i + 1) begin
                            deskew_sr[i] <= '0;
                        end
                    end else if (en) begin
                        deskew_sr[0] <= psum_grid[N][c];
                        for (int i = 1; i < DESKEW_D; i = i + 1) begin
                            deskew_sr[i] <= deskew_sr[i-1];
                        end
                    end
                end

                assign psum_out[c*ACC_W +: ACC_W] = deskew_sr[DESKEW_D-1];
            end
        end
    endgenerate

endmodule
