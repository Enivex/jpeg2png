#ifndef JPEG2PNG_COMPUTE_H
#define JPEG2PNG_COMPUTE_H

#include "jpeg2png.h"
#include "logger.h"
#include "progressbar.h"
#include <stdint.h>

void compute(unsigned nchannel, struct coef coefs[nchannel], struct logger *log,
             struct progressbar *pb, float weight, float pweight[nchannel],
             unsigned iterations);

#endif
