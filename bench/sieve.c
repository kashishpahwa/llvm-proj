#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define LIMIT 2000000

static uint8_t is_comp[LIMIT + 1];

__attribute__((noinline))
static uint64_t run_sieve(int limit) {
    memset(is_comp, 0, (size_t)(limit + 1));
    for (int p = 2; p * p <= limit; p++) {
        if (!is_comp[p]) {
            for (int m = p * p; m <= limit; m += p) {
                is_comp[m] = 1;
            }
        }
    }
    uint64_t sum = 0;
    int prev = 2;
    for (int i = 3; i <= limit; i += 2) {
        if (!is_comp[i]) {
            sum += (uint64_t)(i - prev) * (uint64_t)(i & 255);
            prev = i;
        }
    }
    return sum;
}

int main(void) {
    uint64_t checksum = 0;
    for (int rep = 0; rep < 30; rep++) {
        checksum += run_sieve(LIMIT - rep * 17);
    }
    printf("CHECKSUM: %llu\n", (unsigned long long)checksum);
    return 0;
}
