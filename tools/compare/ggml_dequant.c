/* Generate the CPU dequantization fixtures against ggml's reference decoders. */
#include <ggml.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { BLOCKS = 4, VALUES_PER_BLOCK = 256 };

struct fixture {
    enum ggml_type type;
    const char *name;
    size_t scale_offset;
    size_t scales;
};

static uint32_t next(uint32_t *state) {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return *state;
}

static int generate(const char *directory, struct fixture fixture) {
    const struct ggml_type_traits *traits = ggml_get_type_traits(fixture.type);
    if (traits->blck_size != VALUES_PER_BLOCK || traits->to_float == NULL ||
        fixture.scale_offset + 2 * fixture.scales > traits->type_size) {
        fprintf(stderr, "unexpected ggml layout for %s\n", fixture.name);
        return 1;
    }

    char path[4096];
    int length = snprintf(path, sizeof(path), "%s/%s.bin", directory, fixture.name);
    if (length < 0 || (size_t)length >= sizeof(path)) {
        fprintf(stderr, "fixture output path is too long\n");
        return 1;
    }

    const size_t size = BLOCKS * traits->type_size;
    uint8_t *packed = malloc(size);
    if (packed == NULL) {
        perror("malloc");
        return 1;
    }
    uint32_t state = UINT32_C(0x2545f491) ^ (uint32_t)fixture.type;
    for (size_t i = 0; i < BLOCKS; i++) {
        uint8_t *block = packed + i * traits->type_size;
        for (size_t j = 0; j < traits->type_size; j++) {
            block[j] = (uint8_t)next(&state);
        }
        for (size_t j = 0; j < fixture.scales; j++) {
            /* Random finite normals, a subnormal, then signed zero. */
            uint16_t scale = (uint16_t)next(&state);
            if (i < 2) {
                unsigned exponent = 1 + ((scale >> 10) & 31) % 30;
                scale = (scale & 0x03ff) | (exponent << 10) |
                        ((i ^ j) & 1 ? 0x8000 : 0);
            } else {
                scale = (j == 0 ? 0x8000 : 0) | (i == 2 ? 1 : 0);
            }
            block[fixture.scale_offset + 2 * j] = (uint8_t)scale;
            block[fixture.scale_offset + 2 * j + 1] = (uint8_t)(scale >> 8);
        }
    }

    float values[BLOCKS * VALUES_PER_BLOCK];
    traits->to_float(packed, values, BLOCKS * VALUES_PER_BLOCK);
    for (size_t i = 0; i < BLOCKS * VALUES_PER_BLOCK; i++) {
        if (!isfinite(values[i])) {
            fprintf(stderr, "%s: non-finite output at %zu\n", fixture.name, i);
            free(packed);
            return 1;
        }
    }

    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        perror(path);
        free(packed);
        return 1;
    }
    int failed = fwrite(packed, size, 1, file) != 1 ||
                 fwrite(values, sizeof(values), 1, file) != 1;
    free(packed);
    if (fclose(file) != 0 || failed) {
        perror(path);
        return 1;
    }
    printf("%s: %zu packed bytes + %zu FP32 bytes\n", path, size, sizeof(values));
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
        {GGML_TYPE_Q3_K,    "q3_k",   108, 1},
        {GGML_TYPE_Q4_K,    "q4_k",     0, 2},
        {GGML_TYPE_Q5_K,    "q5_k",     0, 2},
        {GGML_TYPE_Q6_K,    "q6_k",   208, 1},
        {GGML_TYPE_IQ2_XXS, "iq2_xxs",  0, 1},
        {GGML_TYPE_IQ2_XS,  "iq2_xs",   0, 1},
        {GGML_TYPE_IQ3_XXS, "iq3_xxs",  0, 1},
        {GGML_TYPE_IQ3_S,   "iq3_s",    0, 1},
        {GGML_TYPE_IQ2_S,   "iq2_s",    0, 1},
        {GGML_TYPE_IQ4_XS,  "iq4_xs",   0, 1},
    };
    for (size_t i = 0; i < sizeof(fixtures) / sizeof(fixtures[0]); i++) {
        if (generate(argv[1], fixtures[i]) != 0) {
            return 1;
        }
    }
    return 0;
}
