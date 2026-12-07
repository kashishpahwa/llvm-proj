#include <stdio.h>
#include <stdlib.h>

#define N 256

static double A[N][N];

__attribute__((noinline))
static void init_matrix_256(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            A[i][j] = (double)((-j % n) + 1) / (double)n;
        }
        for (int j = i + 1; j < n; j++) {
            A[i][j] = 0.0;
        }
        A[i][i] = 1.0 + (double)(i % 8) * 0.25;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i != j) A[i][j] *= 0.25;
        }
    }
}

__attribute__((noinline))
static void kernel_lu_256(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            for (int k = 0; k < j; k++) {
                A[i][j] -= A[i][k] * A[k][j];
            }
            A[i][j] /= A[j][j];
        }
        for (int j = i; j < n; j++) {
            for (int k = 0; k < i; k++) {
                A[i][j] -= A[i][k] * A[k][j];
            }
        }
    }
}

int main(void) {
    double checksum = 0.0;
    for (int rep = 0; rep < 20; rep++) {
        init_matrix_256(N);
        kernel_lu_256(N);
        for (int i = 0; i < N; i++) {
            checksum += A[i][i];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
