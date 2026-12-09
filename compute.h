#ifndef JPEG2PNG_COMPUTE_H
#define JPEG2PNG_COMPUTE_H

#include "jpeg2png.h"
#include "logger.h"
#include "progressbar.h"
#include <stdint.h>

void compute(unsigned channels, struct coef coefs[channels], struct logger *log,
             struct progressbar *pb, float weight, float pweight[channels],
             unsigned iterations);

#endif
