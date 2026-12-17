#include <cstdio>    // C++ preprocessor directive that brings in the C-style standard input/output library; adapted from <stdio.h> and provides std streams and constants, and file I/O
#include <vector>    // C++ preprocessor directive that brings the Standard Library's dynamic array container
#include <utility>   // used for swap

int main() {
    const int N = 8;                       // grid is N * N
    const int steps = 10;
    std::vector<float> u(N * N, 0.0f);     // every cell starts cold

    // Hot square in the center
    for (int row = N * 3 / 8; row < N * 5 / 8; row++)
        for (int col = N * 3 / 8; col < N * 5 / 8; col++)
            u[row * N + col] = 100.0f;

    // Creates the new grid
    std::vector<float> u_new = u;    // copies u into u_new, and = on vector copies all the data compared to Java
    const float r = 0.25f;            // creates r to be used in the formula
    
    // Stability check for r
    if (r > 0.25) {  
        fprintf(stderr, "r is greater than 0.25, so invalid r value: %6.3f\n", r); 
        return 1;
    }

    for (int s = 0; s < steps; s++) {
        std::swap(u, u_new);     // swap u with u_new to save time, rather than copy
        for (int row = 1; row < N-1; row++) {      // only uses values except the edges, so row and col start at 1 and end right before 7 at 6.            
            for (int col = 1; col < N-1; col++)  {  // same as row                                                                                         
                float newVal = (u[N * row + col] + r * (u[N * row + col - N] +                                                                             
                                u[N * row + col + N] + u[N * row + col - 1] +                                                                              
                                u[N * row + col + 1] - 4 * u[N * row + col]));      // calculates the newVal from array u with the formula                 
                u_new[N * row + col] = newVal;    // sets the space in u_new with the newVal calculated in the formula                                     
            }                                                                                                                                              
        }                                                                                                                                                  
    }   

    // Prints the new grid
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < N; col++)
            printf("%6.1f", u_new[row * N + col]);
        printf("\n");
    }
    return 0;
}