#include <cstdio>    // C++ preprocessor directive that brings in the C-style standard input/output library; adapted from <stdio.h> and provides std streams and constants, and file I/O
#include <vector>    // C++ preprocessor directive that brings the Standard Library's dynamic array container
#include <utility>   // used for swap
#include <chrono>
#include <iostream>
#include <string>
#include <omp.h>
#include "cuda_check.h"
#include <cmath>
#include <xmmintrin.h>
#include <pmmintrin.h>

__global__ void heat_step(const float* oldGrid, float* newGrid, int N, float r) {
    // replaces the loop needed for the CPU due to each thread having its own coordinates
    int row = blockIdx.y * blockDim.y + threadIdx.y;    // every thread already has its own row
    int col = blockIdx.x * blockDim.x + threadIdx.x;    // every thread already has its own col

    if ((row >= 1 && row < (N - 1)) && (col >= 1 && col < (N - 1))) {
        float newVal = (oldGrid[N * row + col] + r * (oldGrid[N * row + col - N] +
                        oldGrid[N * row + col + N] + oldGrid[N * row + col - 1] + 
                        oldGrid[N * row + col + 1] - 4 * oldGrid[N * row + col]));
        newGrid[row * N + col] = newVal;
    }
} 

void run_cpu(std::vector<float>& u, std::vector<float>& u_new, int N, int steps, float r) {
    // treat extremely tiny (subnormal) numbers as 0, since they slow the CPU down                  
    #pragma omp parallel
    {
        _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
        _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
    }
    // time loop
    for (int s = 0; s < steps; s++) {                                                                                                           
        std::swap(u, u_new);      // swap u with u_new to save time, rather than copy                                 
        #pragma omp parallel for  // parallelizes the row loop in the time loop, which speeds it up for a big N, but slows for smaller N        
        for (int row = 1; row < N-1; row++) {      // only uses values except the edges, so row and col start at 1 and end right before 7 at 6. 
            for (int col = 1; col < N-1; col++)  {  // same as row                                                                              
                float newVal = (u[N * row + col] + r * (u[N * row + col - N] +                                                                  
                                u[N * row + col + N] + u[N * row + col - 1] +                                                                   
                                u[N * row + col + 1] - 4 * u[N * row + col]));      // calculates the newVal from array u with the formula      
                u_new[N * row + col] = newVal;    // sets the space in u_new with the newVal calculated in the formula                          
            }                                                                                                                                   
        }                                                                                                                                       
    }                                                                                                                                           
}

int main(int argc, char* argv[]) {
    
    int N = 8;                       // grid is N * N
    int steps = 10;
    bool validate = false;
    std::string processor("cpu");

    for (int i = 1; i < argc; i ++) {
        if (std::string(argv[i]) == ("--size") && i+1 < argc) {    // i + 1 < argc checks there is another value in the argv length, where argc is the length of argv
            N = std::stoi(argv[i+1]);     // std::stoi(argv[i+1]) converts the string value in argv into an int to be stored in N
            i++;   // increments pas the next step for the number and not the string
        }
        else if (std::string(argv[i]) == ("--impl") && i+1 < argc) {   // checks for --impl to implement the cpu, as well as an existing argument afterwards to set to processor
            processor = argv[i+1];
            i++;
        }
        else if (std::string(argv[i]) == ("--validate")) {
            validate = true;
        }
        else if (std::string(argv[i]) == ("--steps") && i+1 < argc) {
            steps = std::stoi(argv[i+1]);    // std::stoi(argv[i+1]) converts the string value in argv into an int to be stored in steps
            i++;   // increments past the next step for the number and not the string
        }
        else if ((std::string(argv[i]) == ("--size") || std::string(argv[i]) == ("--steps") || std::string(argv[i]) == ("--impl")))
        {
            fprintf(stderr, "Value is missing.\n");
            return 1;
        }
        else
        {
            fprintf(stderr, "Error with unknown value: %s\n", argv[i]);   // catches any typos or unknown values
            return 1;
        }
    }

    std::vector<float> u(N * N, 0.0f);     // every cell starts cold

    // Hot square in the center
    for (int row = N * 3 / 8; row < N * 5 / 8; row++)
        for (int col = N * 3 / 8; col < N * 5 / 8; col++)
            u[row * N + col] = 100.0f;

    // Creates the new grid
    std::vector<float> u_new = u;    // copies u into u_new, and = on vector copies all the data compared to Java
    const float r = 0.2f;            // creates r to be used in the formula

    // Stability check for r
    if (r > 0.25) {  
        fprintf(stderr, "r is greater than 0.25, so invalid r value: %.3f\n", r); 
        return 1;
    }

    double elapsed_ms = 0.0;

    if (processor != "cpu" && processor != "gpu") {
        fprintf(stderr, "Error, not a valid processor: %s\n", processor.c_str());
        return 1;                                                                
    }

    else if (processor == "cpu") {
        printf("Number of threads: %d\n", omp_get_max_threads());   // prints the number of CPU threads available, which is 24

        auto start = std::chrono::steady_clock::now();   // start of the timing for the time loop; time loop is the steps for-loop           
        run_cpu(u, u_new, N, steps, r);                                                     
        auto end = std::chrono::steady_clock::now();    // end of the timing for the time loop; time loop is the steps for-loop                            
        // Calculate the total duration of the time loop                                                                                                   
        std::chrono::duration<double, std::milli> duration = end - start;  
        elapsed_ms = duration.count();                
    }
    else {
        size_t bytes = N * N * sizeof(float);  // size of one grid

        // 1. Reserver GPU memory
        float* d_u = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u, bytes));
        float* d_u_new = nullptr;
        CUDA_CHECK(cudaMalloc(&d_u_new, bytes));

        // 2. Copy the starting grid to the GPU
        auto in_start = std::chrono::steady_clock::now();  // clock reading: in_start
        CUDA_CHECK(cudaMemcpy(d_u, u.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_new, u_new.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());  // wait for GPU
        auto in_end = std::chrono::steady_clock::now();  // clock reading: in_end

        // create the two events
        cudaEvent_t t_start, t_stop;
        CUDA_CHECK(cudaEventCreate(&t_start));
        CUDA_CHECK(cudaEventCreate(&t_stop));
        float ms = 0.0f;

        // record start
        CUDA_CHECK(cudaEventRecord(t_start));

        // 3. time loop
        dim3 threads(16, 16);
        dim3 blocks((N + 15) / 16, (N + 15) / 16);
        for (int s = 0; s < steps; s++) {
            heat_step<<<blocks, threads>>>(d_u, d_u_new, N, r);  // launch the heat_step kernel
            CUDA_CHECK(cudaGetLastError());                      // check if the launch worked
            std::swap(d_u, d_u_new);               
        }

        // record stop
        CUDA_CHECK(cudaEventRecord(t_stop));
        CUDA_CHECK(cudaEventSynchronize(t_stop));  // wait for the GPU
        
        // get the time and store it in elapsed_ms
        CUDA_CHECK(cudaEventElapsedTime(&ms, t_start, t_stop));
        elapsed_ms = ms;

        // destroy both events
        CUDA_CHECK(cudaEventDestroy(t_start));
        CUDA_CHECK(cudaEventDestroy(t_stop));

        CUDA_CHECK(cudaDeviceSynchronize());   // waits for the GPU until all steps are finished and then reports any errors
        // clock reading: out_start
        auto out_start = std::chrono::steady_clock::now();  // clock reading: out_start
        CUDA_CHECK(cudaMemcpy(u_new.data(), d_u, bytes, cudaMemcpyDeviceToHost));   // writes the new grid from the GPU to the CPU
        auto out_end = std::chrono::steady_clock::now();

        std::chrono::duration<double, std::milli> in = in_end - in_start;      // calculate time for in
        double in_time = in.count();                                           // count the time for in
        std::chrono::duration<double, std::milli> out = out_end - out_start;   // calculate time for out
        double out_time = out.count();
        double transfer_ms = in_time + out_time;
        printf("Transfer time: %.3f ms\n", transfer_ms);

        // 4. Give the memory back
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_u_new));

        if (validate) {
            // A. make cpu_result, a full copy of u
            std::vector<float> cpu_result = u;

            // B. run the CPU version, answer goes into cpu_result
            run_cpu(u, cpu_result, N, steps, r);

            // C. find the largest difference
            float max_diff = 0;
            for (int i = 0; i < (N * N); i++) {
                if (u_new[i] != cpu_result[i] && (std::fabs(u_new[i] - cpu_result[i]) > max_diff)) {
                    max_diff = std::fabs(u_new[i] - cpu_result[i]);
                }
            }

            // D. print it
            printf("Max difference: %.3e\n", max_diff);
        }
    }
    // Prints the new grid, as long as N is NOT greater than 16                   
    // Also prints the time loop, since there are 2 runs of the program if ran once with cpu and one with gpu             
    if (N <= 16) {                                                                             
        for (int row = 0; row < N; row++) {                                                    
            for (int col = 0; col < N; col++)                                                  
                printf("%6.1f", u_new[row * N + col]);                                         
            printf("\n");                                                                      
        }                                                                                      
    }       
    printf("Time Loop duration: %.3f ms\n", elapsed_ms);   
    return 0;                                                                                   
}