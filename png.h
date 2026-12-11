#pragma once

#include "channel.h"
#include <stdio.h>

void write_png(FILE *out, unsigned w, unsigned h, bool sixteen_bits,
               unsigned nc, struct channel *y, struct channel *cb,
               struct channel *cr);
