#pragma once

#include "channel.h"
#include "logger.h"
#include "progressbar.h"

void compute(unsigned nc, struct channel channels[nc], struct logger *log,
             struct progressbar *pb, float weight, float pweight[nc],
             unsigned iterations);
