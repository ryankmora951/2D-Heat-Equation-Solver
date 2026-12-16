#include <cstdio>     // C++ preprocessor directive that supports the C standard input and output library
#include <vector>     // preprocessor directive that tells the compiler to import the standard library's std::vector containter to create and use resizable arrays

int main() {
    const int N = 8;                     // grid is N * N
    std::vector<float> u(N * N, 0.0f);   // every cell starts cold, is how you make a 1D array

    // hot square in the center
    for (int row = N * 3 / 8; row < N * 5 / 8; row++)
        for (int col = N * 3 / 8; col < N * 5 / 8; col++)
            u[N * row + col] = 100.0f;

    // print the grid
    for (int row = 0; row < N; row++) {
        printf("\n");
        for (int col = 0; col < N; col++)
            printf("%6.1f", u[N * row + col]);
    }
    printf("\n");
    return 0;
}