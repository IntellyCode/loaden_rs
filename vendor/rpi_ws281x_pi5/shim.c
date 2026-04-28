// SPDX-License-Identifier: MIT
// Thin stable-ABI shim exposing a small API to Rust for driving WS2812 LEDs
// on Raspberry Pi 5 via the RP1 PIO peripheral.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "include/piolib.h"
#include "ws2812.pio.h"

typedef struct pi5_strip {
    PIO pio;
    uint sm;
    uint offset;
    int gpio;
    int sm_claimed;     /* 1 if sm is claimed */
    int prog_loaded;    /* 1 if program is loaded at offset */
    size_t count;        /* pixel count */
    uint32_t *buffer;    /* packed GRB bytes, padded to 4-byte multiple */
    size_t buffer_bytes; /* always a multiple of 4 */
} pi5_strip_t;

/* Returns pointer or NULL on failure. err_code (out) gets a libpiolib return
 * code (or -1 for a generic / allocation failure). */
pi5_strip_t *pi5_strip_init(int gpio, size_t count, int *err_code)
{
    int rc;

    pi5_strip_t *s = (pi5_strip_t *)calloc(1, sizeof(pi5_strip_t));
    if (!s) {
        if (err_code) *err_code = -1;
        return NULL;
    }

    rc = pio_init();
    if (rc) {
        if (err_code) *err_code = rc;
        free(s);
        return NULL;
    }

    s->pio = pio_open(0);
    if (PIO_IS_ERR(s->pio)) {
        if (err_code) *err_code = PIO_ERR_VAL(s->pio);
        s->pio = NULL;
        free(s);
        return NULL;
    }

    int sm_idx = pio_claim_unused_sm(s->pio, true);
    if (sm_idx < 0) {
        if (err_code) *err_code = -1;
        pio_close(s->pio);
        free(s);
        return NULL;
    }
    s->sm = (uint)sm_idx;
    s->sm_claimed = 1;

    uint off = pio_add_program(s->pio, &ws2812_program);
    if (off == PIO_ORIGIN_INVALID) {
        if (err_code) *err_code = -1;
        pio_sm_unclaim(s->pio, s->sm);
        pio_close(s->pio);
        free(s);
        return NULL;
    }
    s->offset = off;
    s->prog_loaded = 1;

    pio_sm_clear_fifos(s->pio, s->sm);
    ws2812_program_init(s->pio, s->sm, s->offset, (uint)gpio, 800000.0f, true);

    s->gpio = gpio;
    s->count = count;

    /* GRB = 3 bytes per pixel, padded up to next multiple of 4 */
    s->buffer_bytes = ((count * 3) + 3) & ~(size_t)3;
    s->buffer = (uint32_t *)calloc(1, s->buffer_bytes);
    if (!s->buffer) {
        if (err_code) *err_code = -1;
        pio_remove_program(s->pio, &ws2812_program, s->offset);
        pio_sm_unclaim(s->pio, s->sm);
        pio_close(s->pio);
        free(s);
        return NULL;
    }

    if (err_code) *err_code = 0;
    return s;
}

/* color is 0x00RRGGBB.  Writes GRB byte order into the internal buffer. */
void pi5_strip_set_pixel(pi5_strip_t *s, size_t index, uint32_t rgb)
{
    if (!s || index >= s->count) return;

    uint8_t r = (uint8_t)((rgb >> 16) & 0xff);
    uint8_t g = (uint8_t)((rgb >>  8) & 0xff);
    uint8_t b = (uint8_t)( rgb        & 0xff);

    uint8_t *bytes = (uint8_t *)s->buffer;
    bytes[index * 3 + 0] = g;
    bytes[index * 3 + 1] = r;
    bytes[index * 3 + 2] = b;
}

/* Render the buffer.  Returns 0 on success, nonzero on failure. */
int pi5_strip_render(pi5_strip_t *s)
{
    if (!s) return -1;

    size_t nwords = s->buffer_bytes / 4;

    /* Build a byteswapped copy so the RP1 DMA sends bytes in the right order. */
    uint32_t *bswapped = (uint32_t *)malloc(s->buffer_bytes);
    if (!bswapped) return -1;

    for (size_t i = 0; i < nwords; i++)
        bswapped[i] = __builtin_bswap32(s->buffer[i]);

    int rc = pio_sm_config_xfer(s->pio, s->sm, PIO_DIR_TO_SM,
                                (uint)s->buffer_bytes, 1);
    if (rc) {
        free(bswapped);
        return rc;
    }

    rc = pio_sm_xfer_data(s->pio, s->sm, PIO_DIR_TO_SM,
                          (uint)s->buffer_bytes, bswapped);
    free(bswapped);
    return rc;
}

/* Free all resources. */
void pi5_strip_fini(pi5_strip_t *s)
{
    if (!s) return;
    if (s->buffer) {
        free(s->buffer);
        s->buffer = NULL;
    }
    if (s->pio) {
        if (s->prog_loaded)
            pio_remove_program(s->pio, &ws2812_program, s->offset);
        if (s->sm_claimed)
            pio_sm_unclaim(s->pio, s->sm);
        pio_close(s->pio);
        s->pio = NULL;
    }
    free(s);
}
