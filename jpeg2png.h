#pragma once

#include "progressbar.h"
#include <stdint.h>

static constexpr unsigned block_side = 8;
static constexpr unsigned block_area = block_side * block_side;

struct channel {
  unsigned h;
  unsigned w;
  unsigned sub_y;              // Vertical subsampling factor
  unsigned sub_x;              // Horizontal subsampling factor
  int16_t *qdct;               // Quantized DCT coefficients
  float *samples;              // Unquantized samples (after IDCT)
  uint16_t qtable[block_area]; // Quantization table
};

extern struct progressbar *main_progressbar;
