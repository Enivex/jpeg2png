#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "box.h"
#include "compute.h"
#include "jpeg2png.h"
#include "logger.h"
#include "utils.h"

#include "ooura/dct.h"

static_assert(FLT_EVAL_METHOD == 0,
              "to preserve identical output please disable excess precision");

// working buffers for each component
struct buffer {
  float *dct;          // Unquantized DCT coefficients
  float *gradient;     // Gradient of the objective function
  float *delta[2];     // Forward differences in x and y directions. Used for
                       // something else in compute_projection
  float *samples;      // Unquantized samples
  float *prev_samples; // Unquantized samples from the previous iteration
};

// compute objective gradient for the distance of DCT coefficients from normal
// decoding N.B. destroys dct
POSSIBLY_UNUSED static double compute_step_prob_c(unsigned w, unsigned h,
                                                  float alpha,
                                                  struct channel *channel,
                                                  float *dct, float *gradient) {
  double prob_dist = 0.;
  unsigned block_w = channel->w / block_side;
  unsigned block_h = channel->h / block_side;
  for (size_t block_y = 0; block_y < block_h; block_y++) {
    for (size_t block_x = 0; block_x < block_w; block_x++) {
      size_t i = idx_at(block_x, block_y, block_w);
      float *dctb = &dct[i * block_area];
      for (size_t j = 0; j < block_area; j++) {
        dctb[j] -=
            (float)channel->qdct[idx_at(j, i, block_area)] * channel->qtable[j];
        prob_dist +=
            0.5 * sq_f(dctb[j] / channel->qtable[j]); // objective function
        dctb[j] = dctb[j] / sq_f((float)channel->qtable[j]); // derivative
      }
      idct8x8s(dctb);
      // unbox and possibly upsample derivative
      for (size_t in_y = 0; in_y < block_side; in_y++) {
        for (size_t in_x = 0; in_x < block_side; in_x++) {
          size_t j = idx_at(in_x, in_y, block_side);
          size_t cx = idx_at(in_x, block_x, block_side);
          size_t cy = idx_at(in_y, block_y, block_side);
          for (size_t sy = 0; sy < channel->sub_y; sy++) {
            for (size_t sx = 0; sx < channel->sub_x; sx++) {
              size_t y = idx_at(sy, cy, channel->sub_y);
              size_t x = idx_at(sx, cx, channel->sub_x);
              *p(gradient, x, y, w, h) += alpha * dctb[j];
            }
          }
        }
      }
    }
  }
  return alpha * prob_dist;
}

// compute objective gradient for TV for one pixel
static void compute_step_tv_inner_c(unsigned w, unsigned h, unsigned nc,
                                    struct buffer buffers[nc], unsigned x,
                                    unsigned y, double *tv) {
  float g_xs[3] = {0};
  float g_ys[3] = {0};
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    // forward difference x
    g_xs[c] = x >= w - 1 ? 0.
                         : *p(buffer->samples, x + 1, y, w, h) -
                               *p(buffer->samples, x, y, w, h);
    // forward difference y
    g_ys[c] = y >= h - 1 ? 0.
                         : *p(buffer->samples, x, y + 1, w, h) -
                               *p(buffer->samples, x, y, w, h);
  }
  // norm
  float g_norm = 0.;
  for (size_t c = 0; c < nc; c++) {
    g_norm += sq_f(g_xs[c]);
    g_norm += sq_f(g_ys[c]);
  }
  g_norm = sqrtf(g_norm);
  float alpha = 1. / sqrtf(nc);
  *tv += alpha * g_norm; // objective function
  // compute derivatives (see notes)
  for (size_t c = 0; c < nc; c++) {
    float g_x = g_xs[c];
    float g_y = g_ys[c];
    struct buffer *buffer = &buffers[c];
    if (g_norm != 0) {
      *p(buffer->gradient, x, y, w, h) += alpha * -(g_x + g_y) / g_norm;
      if (x < w - 1) {
        *p(buffer->gradient, x + 1, y, w, h) += alpha * g_x / g_norm;
      }
      if (y < h - 1) {
        *p(buffer->gradient, x, y + 1, w, h) += alpha * g_y / g_norm;
      }
    }
  }
  // store for use in tv2
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    *p(buffer->delta[0], x, y, w, h) = g_xs[c];
    *p(buffer->delta[1], x, y, w, h) = g_ys[c];
  }
}

// compute objective gradient for TV
static double compute_step_tv_c(unsigned w, unsigned h, unsigned nc,
                                struct buffer buffers[nc]) {
  double tv = 0.;
  ASSUME(nc <= 3);
  for (size_t y = 0; y < h; y++) {
    for (size_t x = 0; x < w; x++) {
      compute_step_tv_inner_c(w, h, nc, buffers, x, y, &tv);
    }
  }
  return tv;
}

// compute objective gradient for second order TGV for one pixel
static void compute_step_tv2_inner_c(unsigned w, unsigned h, unsigned nc,
                                     struct buffer buffers[nc], float alpha,
                                     unsigned x, unsigned y, double *tv2) {
  float g_xxs[3] = {0};
  float g_xy_syms[3] = {0};
  float g_yys[3] = {0};

  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];

    // backward difference x
    g_xxs[c] = x <= 0 ? 0.
                      : *p(buffer->delta[0], x, y, w, h) -
                            *p(buffer->delta[0], x - 1, y, w, h);
    // backward difference x
    float g_yx = x <= 0 ? 0.
                        : *p(buffer->delta[1], x, y, w, h) -
                              *p(buffer->delta[1], x - 1, y, w, h);
    // backward difference y
    float g_xy = y <= 0 ? 0.
                        : *p(buffer->delta[0], x, y, w, h) -
                              *p(buffer->delta[0], x, y - 1, w, h);
    // backward difference y
    g_yys[c] = y <= 0 ? 0.
                      : *p(buffer->delta[1], x, y, w, h) -
                            *p(buffer->delta[1], x, y - 1, w, h);
    // symmetrize
    g_xy_syms[c] = (g_xy + g_yx) / 2.;
  }
  // norm
  float g2_norm = 0.;
  for (size_t c = 0; c < nc; c++) {
    g2_norm += sq_f(g_xxs[c]) + 2 * sq_f(g_xy_syms[c]) + sq_f(g_yys[c]);
  }
  g2_norm = sqrtf(g2_norm);

  alpha = alpha * 1. / sqrtf(nc);
  *tv2 += alpha * g2_norm; // objective function

  // compute derivatives (see notes)
  if (g2_norm != 0.) {
    for (size_t c = 0; c < nc; c++) {
      float g_xx = g_xxs[c];
      float g_yy = g_yys[c];
      float g_xy_sym = g_xy_syms[c];
      struct buffer *buffer = &buffers[c];

      *p(buffer->gradient, x, y, w, h) +=
          alpha * (-(2 * g_xx + 2 * g_xy_sym + 2 * g_yy) / g2_norm);
      if (x > 0) {
        *p(buffer->gradient, x - 1, y, w, h) +=
            alpha * ((g_xy_sym + g_xx) / g2_norm);
      }
      if (x < w - 1) {
        *p(buffer->gradient, x + 1, y, w, h) +=
            alpha * ((g_xy_sym + g_xx) / g2_norm);
      }
      if (y > 0) {
        *p(buffer->gradient, x, y - 1, w, h) +=
            alpha * ((g_yy + g_xy_sym) / g2_norm);
      }
      if (y < h - 1) {
        *p(buffer->gradient, x, y + 1, w, h) +=
            alpha * ((g_yy + g_xy_sym) / g2_norm);
      }
      if (x < w - 1 && y > 0) {
        *p(buffer->gradient, x + 1, y - 1, w, h) +=
            alpha * ((-g_xy_sym) / g2_norm);
      }
      if (x > 0 && y < h - 1) {
        *p(buffer->gradient, x - 1, y + 1, w, h) +=
            alpha * ((-g_xy_sym) / g2_norm);
      }
    }
  }
}

// compute objective gradient for second order TGV
static double compute_step_tv2_c(unsigned w, unsigned h, unsigned nc,
                                 struct buffer buffers[nc], float alpha) {
  double tv2 = 0.;
  for (size_t y = 0; y < h; y++) {
    for (size_t x = 0; x < w; x++) {
      compute_step_tv2_inner_c(w, h, nc, buffers, alpha, x, y, &tv2);
    }
  }
  return tv2;
}

// compute Euclidean norm
static double compute_norm(unsigned w, unsigned h, float *data) {
  double norm = 0.;
  for (size_t i = 0; i < (size_t)h * w; i++) {
    norm += sq_f(data[i]);
  }
  return sqrtf(norm);
}

// make step in the direction of the objective gradient with distance step_size
static void compute_do_step(unsigned w, unsigned h, float *samples,
                            float *gradient, float step_size) {
  float norm = compute_norm(w, h, gradient);
  if (norm != 0.) {
    for (size_t i = 0; i < (size_t)h * w; i++) {
      samples[i] = samples[i] - step_size * (gradient[i] / norm);
    }
  }
}

#ifdef USE_SIMD
#include "compute_simd_step.c"
#endif

// compute objective gradient and make step
static double compute_step(unsigned w, unsigned h, unsigned nc,
                           struct channel channels[nc],
                           struct buffer buffers[nc], float step_size,
                           float weight, float pweight[nc],
                           struct logger *log) {
  float total_alpha = 0.;

  double prob_dist = 0.;
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    struct channel *channel = &channels[c];

    // initialize gradient
    for (size_t i = 0; i < (size_t)h * w; i++) {
      buffer->gradient[i] = 0.;
    }

    // DCT coefficent distance
    if (pweight[c] != 0.) {
      float p_alpha = pweight[c] * 2 * 255 * sqrtf(2);
      total_alpha += p_alpha;
      prob_dist += POSSIBLY_SIMD(compute_step_prob)(
          w, h, p_alpha, channel, buffer->dct, buffer->gradient);
    }
  }

  // TV
  total_alpha += nc;
  double tv = POSSIBLY_SIMD(compute_step_tv)(w, h, nc, buffers);

  // TGV second order
  double tv2 = 0.;
  if (weight != 0.) {
    float alpha = weight / sqrtf(4 / 2);
    total_alpha += alpha * nc;
    tv2 = POSSIBLY_SIMD(compute_step_tv2)(w, h, nc, buffers, alpha);
  }

  // do step
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    compute_do_step(w, h, buffer->samples, buffer->gradient, step_size);
  }

  // log objective values
  double objective = (tv + tv2 + prob_dist) / total_alpha;
  logger_log(log, objective, prob_dist, tv, tv2);

  return objective;
}

// initialize working buffers
static void buffer_init(unsigned w, unsigned h, struct channel *channel,
                        struct buffer *buffer) {
  float *dct = alloc_simd(sizeof(float) * channel->h * channel->w);
  size_t blocks = (size_t)(channel->h / block_side) * (channel->w / block_side);
  for (size_t i = 0; i < blocks; i++) {
    for (size_t j = 0; j < block_area; j++) {
      dct[idx_at(j, i, block_area)] =
          channel->qdct[idx_at(j, i, block_area)] * channel->qtable[j];
    }
  }
  buffer->dct = dct;

  for (size_t i = 0; i < 2; i++) {
    float *t = alloc_simd(sizeof(float) * h * w);
    buffer->delta[i] = t;
  }
  float *gradient = alloc_simd(sizeof(float) * h * w);
  buffer->gradient = gradient;

  float *samples = alloc_simd(sizeof(float) * h * w);
  for (size_t y = 0; y < h; y++) {
    for (size_t x = 0; x < w; x++) {
      size_t cy = min_u(y / channel->sub_y, channel->h - 1);
      size_t cx = min_u(x / channel->sub_x, channel->w - 1);
      *p(samples, x, y, w, h) =
          *p(channel->samples, cx, cy, channel->w, channel->h);
    }
  }
  buffer->samples = samples;
  free_simd(channel->samples);
  channel->samples = nullptr;

  float *prev_samples = alloc_simd(sizeof(float) * h * w);
  memcpy(prev_samples, samples, sizeof(float) * h * w);
  buffer->prev_samples = prev_samples;
}

// destroy working buffers, except the samples that are returned
static void buffer_destroy(struct buffer *buffer) {
  free_simd(buffer->dct);
  for (size_t i = 0; i < 2; i++) {
    free_simd(buffer->delta[i]);
  }
  free_simd(buffer->gradient);
  free_simd(buffer->prev_samples);
}

// clamp the DCT values to interval that quantizes to our jpg
POSSIBLY_UNUSED static void clamp_dct_c(struct channel *channel, float *boxed,
                                        size_t blocks) {
  for (size_t i = 0; i < blocks; i++) {
    for (size_t j = 0; j < block_area; j++) {
      float min =
          (channel->qdct[idx_at(j, i, block_area)] - 0.5f) * channel->qtable[j];
      float max =
          (channel->qdct[idx_at(j, i, block_area)] + 0.5f) * channel->qtable[j];
      boxed[idx_at(j, i, block_area)] =
          clamp_f(boxed[idx_at(j, i, block_area)], min, max);
    }
  }
}

// compute projection of data onto the feasible set defined by our jpg
static void compute_projection(unsigned w, unsigned h, struct buffer *buffer,
                               struct channel *channel) {
  size_t blocks = (size_t)(channel->h / block_side) * (channel->w / block_side);
  float *subsampled;
  float *boxed = buffer->delta[0];
  bool resample = !(channel->w == w && channel->h == h);

  if (resample) {
    subsampled = buffer->delta[1];
  } else {
    subsampled = buffer->samples;
  }

  // downsample and keep the difference
  // more formally, decompose each subsampling block in the direction of our
  // subsampling vector (a vector of ones)
  if (resample) {
    for (size_t cy = 0; cy < channel->h; cy++) {
      for (size_t cx = 0; cx < channel->w; cx++) {
        float mean = 0.;
        for (size_t sy = 0; sy < channel->sub_y; sy++) {
          for (size_t sx = 0; sx < channel->sub_x; sx++) {
            size_t y = idx_at(sy, cy, channel->sub_y);
            size_t x = idx_at(sx, cx, channel->sub_x);
            mean += *p(buffer->samples, x, y, w, h);
          }
        }
        mean /= channel->sub_x * channel->sub_y;
        *p(subsampled, cx, cy, channel->w, channel->h) = mean;
        for (size_t sy = 0; sy < channel->sub_y; sy++) {
          for (size_t sx = 0; sx < channel->sub_x; sx++) {
            size_t y = idx_at(sy, cy, channel->sub_y);
            size_t x = idx_at(sx, cx, channel->sub_x);
            *p(buffer->samples, x, y, w, h) -= mean;
          }
        }
      }
    }
  }

  // project onto our DCT box
  box(subsampled, boxed, channel->w, channel->h);

  for (size_t i = 0; i < blocks; i++) {
    dct8x8s(&boxed[i * block_area]);
  }

  POSSIBLY_SIMD(clamp_dct)(channel, boxed, blocks);

  memcpy(buffer->dct, boxed,
         channel->w * channel->h *
             sizeof(float)); // save a copy of the DCT values for step_prob

  for (size_t i = 0; i < blocks; i++) {
    idct8x8s(&boxed[i * block_area]);
  }

  unbox(boxed, subsampled, channel->w, channel->h);

  // add back the difference (orthogonal to our subsampling vector)
  if (resample) {
    for (size_t cy = 0; cy < channel->h; cy++) {
      for (size_t cx = 0; cx < channel->w; cx++) {
        float mean = *p(subsampled, cx, cy, channel->w, channel->h);
        for (size_t sy = 0; sy < channel->sub_y; sy++) {
          for (size_t sx = 0; sx < channel->sub_x; sx++) {
            size_t y = idx_at(sy, cy, channel->sub_y);
            size_t x = idx_at(sx, cx, channel->sub_x);
            *p(buffer->samples, x, y, w, h) += mean;
          }
        }
      }
    }
  }
}

// subgradient method with iteration steps
void compute(unsigned nc, struct channel channels[nc], struct logger *log,
             struct progressbar *pb, float weight, float pweight[nc],
             unsigned iterations) {
  assert(FLT_ROUNDS == 1);

  unsigned h = 0;
  unsigned w = 0;
  for (size_t c = 0; c < nc; c++) {
    struct channel *channel = &channels[c];
    w = max_u(w, channel->w * channel->sub_x);
    h = max_u(h, channel->h * channel->sub_y);
  }
  ASSUME(w % block_side == 0);
  ASSUME(h % block_side == 0);
  // working buffers per channel
  struct buffer *buffers = malloc(sizeof(*buffers) * nc);
  for (size_t c = 0; c < nc; c++) {
    buffer_init(w, h, &channels[c], &buffers[c]);
  }

  float radius = sqrtf((float)h * (float)w) / 2; // radius of [-0.5, 0.5]^(h*w)
  float t = 1;
  for (size_t i = 0; i < iterations; i++) {
    log->iteration = i;

    // FISTA
    float tnext = (1 + sqrtf(1 + 4 * sq_f(t))) / 2;
    float factor = (t - 1) / tnext;
    for (size_t c = 0; c < nc; c++) {
      struct buffer *buffer = &buffers[c];
      for (size_t j = 0; j < (size_t)h * w; j++) {
        buffer->prev_samples[j] =
            buffer->samples[j] +
            factor * (buffer->samples[j] - buffer->prev_samples[j]);
      }
      swap_f_ptr(&buffer->samples, &buffer->prev_samples);
    }
    t = tnext;

    // take a step
    compute_step(w, h, nc, channels, buffers, radius / sqrtf(1 + iterations),
                 weight, pweight, log);
    // project back onto feasible set
    for (size_t c = 0; c < nc; c++) {
      compute_projection(w, h, &buffers[c], &channels[c]);
    }
    if (pb) {
      progressbar_inc(pb);
    }
  }
  // return result
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    struct channel *channel = &channels[c];
    channel->samples = buffer->samples;
    buffer->samples = nullptr;
    channel->w = w;
    channel->h = h;
    buffer_destroy(buffer);
  }
  free(buffers);
}
