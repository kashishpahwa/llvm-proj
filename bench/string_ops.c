#include <stdio.h>
#include <stdint.h>
#include <string.h>

#define TEXT_LEN 131072
#define PAT_LEN 7

static char text_buf[TEXT_LEN + 1];
static char scratch_buf[TEXT_LEN + 1];

__attribute__((noinline))
static uint64_t fnv1a_hash(const char *s, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

__attribute__((noinline))
static int count_pattern(const char *hay, int hlen, const char *pat, int plen) {
    int count = 0;
    for (int i = 0; i <= hlen - plen; i++) {
        int match = 1;
        for (int j = 0; j < plen; j++) {
            if (hay[i + j] != pat[j]) {
                match = 0;
                break;
            }
        }
        if (match) count++;
    }
    return count;
}

__attribute__((noinline))
static void transform_case(char *dst, const char *src, int len) {
    for (int i = 0; i < len; i++) {
        char c = src[i];
        if (c >= 'a' && c <= 'z') dst[i] = (char)(c - 'a' + 'A');
        else if (c >= 'A' && c <= 'Z') dst[i] = (char)(c - 'A' + 'a');
        else dst[i] = c;
    }
    dst[len] = '\0';
}

int main(void) {
    const char *alphabet = "abCdeFgH123abCde ";
    int alen = 17;
    for (int i = 0; i < TEXT_LEN; i++) {
        text_buf[i] = alphabet[(i * 7 + (i >> 3)) % alen];
    }
    text_buf[TEXT_LEN] = '\0';

    uint64_t checksum = 0;
    const char *pat1 = "abCdeFg";
    const char *pat2 = "ABcDEfG";

    for (int rep = 0; rep < 300; rep++) {
        int c1 = count_pattern(text_buf, TEXT_LEN, pat1, PAT_LEN);
        transform_case(scratch_buf, text_buf, TEXT_LEN);
        int c2 = count_pattern(scratch_buf, TEXT_LEN, pat2, PAT_LEN);
        uint64_t h = fnv1a_hash(scratch_buf, TEXT_LEN);
        checksum ^= h + (uint64_t)(c1 + c2 * 31) + (uint64_t)rep;
        text_buf[(rep * 131) % TEXT_LEN] = (char)('a' + (rep % 26));
    }

    printf("CHECKSUM: %llu\n", (unsigned long long)checksum);
    return 0;
}
