module mnist_serial_wrapper (
    input wire clk,
    input wire rst,
    input wire [27:0] row_in,        // 28-bit row of pixels from MNIST
    input wire row_valid,            // Pulse high when a new row is ready
    output reg [3:0] prediction,     // 4-bit output prediction (Digit 0-9)
    output reg pred_valid            // Pulse high when prediction is fully calculated
);

    // 784-bit shift register to hold the entire 28x28 image state
    reg [783:0] image_buffer;
    
    // Counter to keep track of how many rows we have received
    reg [4:0] row_count; // 0 to 27
    
    // State flag to wait for combinational logic propagation
    reg wait_for_eval;
    
    // Internal wire from the core combinational logic
    wire [119:0] net_out;

    // Instantiate the massive 784-input combinational logic network
    mnist_net core_net (
        .inp(image_buffer),
        .out(net_out)
    );

    // Combinational ArgMax Block
    reg [3:0] best_class;
    reg [11:0] best_score;
    integer i;
    
    always @(*) begin
        best_score = net_out[11:0]; // Initialize with class 0
        best_class = 4'd0;
        
        for (i = 1; i < 10; i = i + 1) begin
            // net_out slice: [(i+1)*12 - 1 : i*12]
            if (net_out[i*12 +: 12] > best_score) begin
                best_score = net_out[i*12 +: 12];
                best_class = i[3:0];
            end
        end
    end

    // Sequential Controller Logic
    always @(posedge clk) begin
        if (rst) begin
            image_buffer <= 784'd0;
            row_count <= 5'd0;
            prediction <= 4'd0;
            pred_valid <= 1'b0;
            wait_for_eval <= 1'b0;
        end else begin
            pred_valid <= 1'b0; // Default to 0 unless we just finished
            
            // Wait state: wait 1 clock cycle for the massive combinational 
            // `core_net` and the new ArgMax block to settle
            if (wait_for_eval) begin
                prediction <= best_class; // Snap the 4-bit argmax output!
                pred_valid <= 1'b1;
                wait_for_eval <= 1'b0;
            end
            
            if (row_valid) begin
                // Shift the new 28-bit row into the buffer. 
                image_buffer <= {image_buffer[755:0], row_in};
                
                if (row_count == 5'd27) begin
                    // We just shifted in the 28th and final row (index 27)
                    row_count <= 5'd0;
                    wait_for_eval <= 1'b1;
                end else begin
                    row_count <= row_count + 1'b1;
                end
            end
        end
    end

endmodule
