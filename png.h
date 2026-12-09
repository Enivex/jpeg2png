#ifndef JPEG2PNG_PNG_H
#define JPEG2PNG_PNG_H

#include "jpeg2png.h"
#include <stdio.h>

void write_png(FILE *out, unsigned w, unsigned h, unsigned bits,
               unsigned channels, struct coef *y, struct coef *cb,
               struct coef *cr);

#endif
