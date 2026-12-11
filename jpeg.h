#pragma once

#include "channel.h"
#include <stdio.h>

struct jpeg {
  unsigned h;
  unsigned w;
  unsigned nc;
  struct channel channels[3];
};

void read_jpeg(FILE *in, struct jpeg *jpeg);
void decode_coefficients(struct channel *channel);
