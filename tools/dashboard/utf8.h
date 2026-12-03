#ifndef ANANKE_DASHBOARD_UTF8_H
#define ANANKE_DASHBOARD_UTF8_H

#include <stddef.h>

static int dashboard_utf8(const unsigned char *text, size_t length) {
    for (size_t i = 0; i < length;) {
        unsigned char c = text[i++];
        if (!c) return 0;
        if (c < 0x80) continue;
        unsigned code, minimum;
        size_t remaining;
        if (c >= 0xc2 && c <= 0xdf) { code = c & 0x1f; remaining = 1; minimum = 0x80; }
        else if (c >= 0xe0 && c <= 0xef) { code = c & 0x0f; remaining = 2; minimum = 0x800; }
        else if (c >= 0xf0 && c <= 0xf4) { code = c & 0x07; remaining = 3; minimum = 0x10000; }
        else return 0;
        if (remaining > length - i) return 0;
        while (remaining--) {
            unsigned char next = text[i++];
            if ((next & 0xc0) != 0x80) return 0;
            code = (code << 6) | (next & 0x3f);
        }
        if (code < minimum || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff)) return 0;
    }
    return 1;
}

#endif
