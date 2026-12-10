#pragma once

#include "jpeg2png.h"
#include <stdio.h>

void write_png(FILE *out, unsigned w, unsigned h, unsigned bits, unsigned nc,
               struct channel *y, struct channel *cb, struct channel *cr);
