#pragma once

#include <stdio.h>

struct logger {
  FILE *f;
  const char *filename;
  unsigned channel;
  unsigned iteration;
};

void logger_start(struct logger *log, FILE *csv_log);
void logger_log(struct logger *log, double objective, double prob_dist,
                double tv, double tv2);
