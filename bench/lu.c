#include <stdio.h>
#include <stdlib.h>

#define N 512

static double A[N][N];

__attribute__((noinline))
static void init_matrix(int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            A[i][j] = (double)((-j % n) + 1) / (double)n;
        }
        for (int j = i + 1; j < n; j++) {
            A[i][j] = 0.0;
        }
        A[i][i] = 1.0 + (double)(i % 8) * 0.25;
    }
    /* Make matrix diagonally dominant without changing structure */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i != j) {
                A[i][j] *= 0.25;
            }
        }
    }
}

__attribute__((noinline))
static void kernel_lu(int n) {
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
    for (int rep = 0; rep < 6; rep++) {
        init_matrix(N);
        kernel_lu(N);
        for (int i = 0; i < N; i++) {
            checksum += A[i][i];
            if (i + 1 < N) checksum += A[i + 1][i];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
