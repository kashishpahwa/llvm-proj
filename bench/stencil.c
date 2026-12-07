#include <stdio.h>
#include <stdint.h>

#define GRID 512
#define STEPS 120

static double cur[GRID][GRID];
static double nxt[GRID][GRID];

__attribute__((noinline))
static void kernel_stencil9(int n, int steps) {
    for (int s = 0; s < steps; s++) {
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                double center = cur[i][j] * 0.4;
                double orth = (cur[i - 1][j] + cur[i + 1][j] + cur[i][j - 1] + cur[i][j + 1]) * 0.1;
                double diag = (cur[i - 1][j - 1] + cur[i - 1][j + 1] + cur[i + 1][j - 1] + cur[i + 1][j + 1]) * 0.05;
                nxt[i][j] = center + orth + diag;
            }
        }
        for (int i = 1; i < n - 1; i++) {
            for (int j = 1; j < n - 1; j++) {
                cur[i][j] = nxt[i][j];
            }
        }
    }
}

int main(void) {
    for (int i = 0; i < GRID; i++) {
        for (int j = 0; j < GRID; j++) {
            cur[i][j] = (double)((i * 7 + j * 13) % 32) * 0.125;
            nxt[i][j] = cur[i][j];
        }
    }

    kernel_stencil9(GRID, STEPS);

    double checksum = 0.0;
    for (int i = 0; i < GRID; i++) {
        for (int j = 0; j < GRID; j++) {
            checksum += cur[i][j];
        }
    }
    printf("CHECKSUM: %.6f\n", checksum);
    return 0;
}
