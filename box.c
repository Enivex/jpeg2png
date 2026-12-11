#include "box.h"
#include "utils.h"

// convert from 8x8 blocks to normal order
void unbox(float *restrict in, float *restrict out, unsigned w, unsigned h) {
  ASSUME((w & 7) == 0);
  ASSUME((h & 7) == 0);
  ASSUME_ALIGNED(in);
  ASSUME_ALIGNED(out);
  for (size_t block_y = 0; block_y < h / 8; block_y++) {
    for (size_t block_x = 0; block_x < w / 8; block_x++) {
      for (size_t in_y = 0; in_y < 8; in_y++) {
        for (size_t in_x = 0; in_x < 8; in_x++) {
          *p(out, block_x * 8 + in_x, block_y * 8 + in_y, w, h) = *in++;
        }
      }
    }
  }
}

// convert from normal order to 8x8 blocks
void box(float *restrict in, float *restrict out, unsigned w, unsigned h) {
  ASSUME((w & 7) == 0);
  ASSUME((h & 7) == 0);
  ASSUME_ALIGNED(in);
  ASSUME_ALIGNED(out);
  for (size_t block_y = 0; block_y < h / 8; block_y++) {
    for (size_t block_x = 0; block_x < w / 8; block_x++) {
      for (size_t in_y = 0; in_y < 8; in_y++) {
        for (size_t in_x = 0; in_x < 8; in_x++) {
          *out++ = *p(in, block_x * 8 + in_x, block_y * 8 + in_y, w, h);
        }
      }
    }
  }
}
