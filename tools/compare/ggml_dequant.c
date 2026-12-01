#include <ggml.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { BLOCKS = 4, VALUES_PER_BLOCK = 256, VALUES = BLOCKS * VALUES_PER_BLOCK };

struct fixture {
    enum ggml_type type;
    const char *name;
    size_t scale_offset;
    size_t scales;
    size_t scale_bytes;
};

static uint32_t next(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static int generate(const char *directory, struct fixture fixture) {
    const struct ggml_type_traits *traits = ggml_get_type_traits(fixture.type);
    if (traits->blck_size == 0 || traits->to_float == NULL ||
        VALUES % traits->blck_size != 0 ||
        fixture.scale_offset + fixture.scale_bytes * fixture.scales > traits->type_size) {
        fprintf(stderr, "unexpected ggml layout for %s\n", fixture.name);
        return 1;
    }

    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/%s.bin", directory, fixture.name);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "fixture output path is too long\n");
        return 1;
    }

    const size_t blocks = VALUES / traits->blck_size;
    const size_t edge_from = blocks > 4 ? blocks - 2 : 2;
    const size_t size = blocks * traits->type_size;
    uint8_t *packed = malloc(size);
    if (packed == NULL) {
        perror("malloc");
        return 1;
    }
    uint32_t state = UINT32_C(0x2545f491) ^ (uint32_t)fixture.type;
    for (size_t i = 0; i < blocks; i++) {
        uint8_t *block = packed + i * traits->type_size;
        for (size_t j = 0; j < traits->type_size; j++) {
            block[j] = (uint8_t)next(&state);
        }
        for (size_t j = 0; j < fixture.scales; j++) {
            if (fixture.scale_bytes == 1) {
                uint16_t random = (uint16_t)next(&state);
                uint8_t scale;
                if (i < edge_from) {
                    scale = (uint8_t)(120 + ((random >> 10) & 15));
                } else {
                    scale = i == edge_from ? 0 : 1;
                }
                block[fixture.scale_offset + j] = scale;
            } else {
                uint16_t scale = (uint16_t)next(&state);
                if (i < edge_from) {
                    unsigned exponent = 1 + ((scale >> 10) & 31) % 30;
                    scale = (scale & 0x03ff) | (exponent << 10) |
                            ((i ^ j) & 1 ? 0x8000 : 0);
                } else {
                    scale = (j == 0 ? 0x8000 : 0) | (i == edge_from ? 1 : 0);
                }
                block[fixture.scale_offset + 2 * j] = (uint8_t)scale;
                block[fixture.scale_offset + 2 * j + 1] = (uint8_t)(scale >> 8);
            }
        }
    }

    float *values = malloc(VALUES * sizeof(float));
    if (values == NULL) {
        perror("malloc");
        free(packed);
        return 1;
    }
    traits->to_float(packed, values, VALUES);
    for (size_t i = 0; i < VALUES; i++) {
        if (!isfinite(values[i])) {
            fprintf(stderr, "%s: non-finite output at %zu\n", fixture.name, i);
            free(values);
            free(packed);
            return 1;
        }
    }

    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        perror(path);
        free(values);
        free(packed);
        return 1;
    }
    int failed = fwrite(packed, size, 1, file) != 1 ||
                 fwrite(values, VALUES * sizeof(float), 1, file) != 1;
    free(values);
    free(packed);
    if (fclose(file) != 0 || failed) {
        perror(path);
        return 1;
    }
    printf("%s: %zu packed bytes + %zu FP32 bytes\n", path, size, VALUES * sizeof(float));
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s FIXTURE_DIRECTORY\n", argv[0]);
        return 1;
    }
    const uint16_t endian = 1;
    _Static_assert(sizeof(float) == 4, "fixtures require 32-bit float");
    if (*(const unsigned char *)&endian != 1) {
        fprintf(stderr, "fixture generation requires a little-endian ggml build\n");
        return 1;
    }

    const struct fixture fixtures[] = {
        {GGML_TYPE_Q3_K,    "q3_k",   108, 1, 2},
        {GGML_TYPE_Q4_K,    "q4_k",     0, 2, 2},
        {GGML_TYPE_Q5_K,    "q5_k",     0, 2, 2},
        {GGML_TYPE_Q6_K,    "q6_k",   208, 1, 2},
        {GGML_TYPE_IQ2_XXS, "iq2_xxs",  0, 1, 2},
        {GGML_TYPE_IQ2_XS,  "iq2_xs",   0, 1, 2},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs",  0, 1, 2},
        {GGML_TYPE_IQ3_S,   "iq3_s",    0, 1, 2},
        {GGML_TYPE_IQ2_S,   "iq2_s",    0, 1, 2},
        {GGML_TYPE_IQ4_XS,  "iq4_xs",   0, 1, 2},
        {GGML_TYPE_IQ1_S,   "iq1_s",    0, 1, 2},
        {GGML_TYPE_MXFP4,   "mxfp4",    0, 1, 1},
        {GGML_TYPE_Q2_0,    "q2_0",     0, 1, 2},
    };
    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++) {
        if (generate(argv[1], fixtures[i]) != 0) {
            return 1;
        }
    }
    return 0;
}
