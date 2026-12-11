#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "jpeg2png.h"
#include "progressbar.h"
#include "utils.h"

// clean up line and print prefix
void die_message_start() {
  if (main_progressbar) {
    progressbar_clear(main_progressbar);
    main_progressbar = nullptr;
  }
  fprintf(stderr, "jpeg2png: ");
}

// abort program with a message
noreturn void die(const char *msg, ...) {
  die_message_start();
  va_list l;
  va_start(l, msg);
  vfprintf(stderr, msg, l);
  va_end(l);
  fprintf(stderr, "\n");
  exit(EXIT_FAILURE);
}

// abort program with a system message
noreturn void die_perror(const char *msg, ...) {
  die_message_start();
  va_list l;
  va_start(l, msg);
  vfprintf(stderr, msg, l);
  va_end(l);
  fprintf(stderr, ": ");
  perror(nullptr);
  exit(EXIT_FAILURE);
}

// see utils.h
clock_t start_timer(const char *name) {
  (void)name;
  return clock();
}

void stop_timer(clock_t t, const char *n) {
  clock_t diff = clock() - t;
  unsigned msec = (((double)diff / (double)CLOCKS_PER_SEC) * 1000.);
  printf("%s: %u ms\n", n, msec);
}

// compare image sized buffers, e.g. c and simd versions
void compare(const char *name, unsigned w, unsigned h, float *new, float *old) {
  static constexpr float epsilon = 1.e-6f;
  for (size_t y = 0; y < h; y++) {
    for (size_t x = 0; x < w; x++) {
      float new1 = *p(new, x, y, w, h);
      float old1 = *p(old, x, y, w, h);
      if (isnan(new1)) {
        die("%lu, %lu is NaN", (unsigned long)x, (unsigned long)y);
      } else if (fabsf(new1 - old1) / old1 > epsilon) {
        die("difference at %s %lu, %lu: %.9e, %.9e\n", name, (unsigned long)x,
            (unsigned long)y, new1, old1);
      }
    }
  }
}
