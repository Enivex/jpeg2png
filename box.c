#include "box.h"
#include "jpeg_block.h"
#include "utils.h"

// convert from 8x8 blocks to normal order
void unbox(float *restrict in, float *restrict out, unsigned w, unsigned h) {
  ASSUME(w % block_side == 0);
  ASSUME(h % block_side == 0);
  ASSUME_ALIGNED(in);
  ASSUME_ALIGNED(out);
  for (size_t block_y = 0; block_y < h / block_side; block_y++) {
    for (size_t block_x = 0; block_x < w / block_side; block_x++) {
      for (size_t in_y = 0; in_y < block_side; in_y++) {
        for (size_t in_x = 0; in_x < block_side; in_x++) {
          *p(out, idx_at(in_x, block_x, block_side),
             idx_at(in_y, block_y, block_side), w, h) = *in++;
        }
      }
    }
  }
}

// convert from normal order to 8x8 blocks
void box(float *restrict in, float *restrict out, unsigned w, unsigned h) {
  ASSUME(w % block_side == 0);
  ASSUME(h % block_side == 0);
  ASSUME_ALIGNED(in);
  ASSUME_ALIGNED(out);
  for (size_t block_y = 0; block_y < h / block_side; block_y++) {
    for (size_t block_x = 0; block_x < w / block_side; block_x++) {
      for (size_t in_y = 0; in_y < block_side; in_y++) {
        for (size_t in_x = 0; in_x < block_side; in_x++) {
          *out++ = *p(in, idx_at(in_x, block_x, block_side),
                      idx_at(in_y, block_y, block_side), w, h);
        }
      }
    }
  }
}
