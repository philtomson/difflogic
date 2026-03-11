module mnist_bram_feeder (
    input wire clk,
    input wire rst,
    input wire start,                 // Pulse high to begin reading image from BRAM
    
    // Interface to BRAM (Memory containing the 28x28 1-bit image)
    // We assume BRAM is configured as 28 lines deep, 28 bits wide.
    output reg [4:0] bram_addr,       // Address to read from BRAM (0 to 27)
    input wire [27:0] bram_data_in,   // Data read from BRAM
    output reg bram_en,               // Enable BRAM read
    
    // Interface driving the `mnist_serial_wrapper`
    output reg [27:0] row_out,        
    output reg row_valid,             
    
    // Status flag
    output reg busy
);

    // State machine definition
    localparam STATE_IDLE = 2'd0;
    localparam STATE_READ = 2'd1;     // Wait 1 cycle for BRAM read latency
    localparam STATE_FEED = 2'd2;     // Send valid row to wrapper
    
    reg [1:0] state;

    always @(posedge clk) begin
        if (rst) begin
            bram_addr <= 5'd0;
            bram_en <= 1'b0;
            row_out <= 28'd0;
            row_valid <= 1'b0;
            busy <= 1'b0;
            state <= STATE_IDLE;
        end else begin
            // Default signals
            row_valid <= 1'b0;
            bram_en <= 1'b0;
            
            case (state)
                STATE_IDLE: begin
                    busy <= 1'b0;
                    bram_addr <= 5'd0;
                    if (start) begin
                        busy <= 1'b1;
                        bram_en <= 1'b1;        // Trigger read of Row 0
                        state <= STATE_READ;
                    end
                end
                
                STATE_READ: begin
                    // BRAM natively has 1 clock cycle of read latency. 
                    // So we wait here for the data to arrive at `bram_data_in` on the next edge.
                    state <= STATE_FEED;
                end
                
                STATE_FEED: begin
                    // The BRAM has provided the row data! Send it to the difflogic wrapper.
                    row_out <= bram_data_in;
                    row_valid <= 1'b1;
                    
                    if (bram_addr == 5'd27) begin
                        // We successfully fed the 28th row! We are done.
                        state <= STATE_IDLE;
                    end else begin
                        // Move to the next row
                        bram_addr <= bram_addr + 1'b1;
                        bram_en <= 1'b1; // Trigger read of the new row instantly
                        state <= STATE_READ;
                    end
                end
                
                default: state <= STATE_IDLE;
            endcase
        end
    end

endmodule
