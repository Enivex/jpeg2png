#ifndef JPEG2PNG_JPEG_H
#define JPEG2PNG_JPEG_H

#include <stdint.h>
#include <stdio.h>

#include "jpeg2png.h"

struct jpeg {
  unsigned h;
  unsigned w;
  unsigned channels;
  struct coef coefs[3];
};

void read_jpeg(FILE *in, struct jpeg *jpeg);
void decode_coefficients(struct coef *coef);
#endif
