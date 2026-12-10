#pragma once

#include "jpeg2png.h"
#include "logger.h"
#include "progressbar.h"
#include <stdint.h>

void compute(unsigned nc, struct channel channels[nc], struct logger *log,
             struct progressbar *pb, float weight, float pweight[nc],
             unsigned iterations);
