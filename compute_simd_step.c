#include "channel.h"
#include "utils.h"
#include <math.h>
#include <xmmintrin.h>

// SSE2, optimized versions of functions in compute.c
static inline __m128 sq_m128(__m128 x) { return x * x; }

static double compute_step_prob_simd(unsigned w, unsigned h, float alpha,
                                     struct channel *channel, float *dct,
                                     float *gradient) {
  double prob_dist = 0.;
  unsigned blocks_x = channel->w / block_side;
  unsigned blocks_y = channel->h / block_side;
  for (size_t block_y = 0; block_y < blocks_y; block_y++) {
    for (size_t block_x = 0; block_x < blocks_x; block_x++) {
      size_t i = idx_at(block_x, block_y, blocks_x);
      float *dctb = &dct[i * block_area];
      for (size_t j = 0; j < block_area; j += 4) {
        __m128 v_qdct = _mm_cvtpi16_ps(
            *(__m64 *)&(channel->qdct[idx_at(j, i, block_area)]));
        __m128 v_q = _mm_cvtpi16_ps(*(__m64 *)&(channel->qtable[j]));
        _mm_empty();

        __m128 v_dct = _mm_load_ps(&dctb[j]);
        v_dct = v_dct - v_qdct * v_q;
        __m128 dist = sq_m128(v_dct / v_q);
        prob_dist += dist[0];
        prob_dist += dist[1];
        prob_dist += dist[2];
        prob_dist += dist[3];
        v_dct = v_dct / sq_m128(v_q);
        _mm_store_ps(&dctb[j], v_dct);
      }
      idct8x8s(dctb);
      if (channel->sub_x > 1 || channel->sub_y > 1) {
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
      } else {
        __m128 malpha = _mm_set_ps1(alpha);
        for (size_t j = 0; j < block_area; j += 4) {
          size_t in_y = j / block_side;
          size_t in_x = j % block_side;
          size_t x = idx_at(in_x, block_x, block_side);
          size_t y = idx_at(in_y, block_y, block_side);
          __m128 obj = _mm_load_ps(p(gradient, x, y, w, h));
          __m128 dctb_j = _mm_load_ps(&dctb[j]);
          obj += malpha * dctb_j;
          _mm_store_ps(p(gradient, x, y, w, h), obj);
        }
      }
    }
  }
  return 0.5 * prob_dist;
}

static void compute_step_tv_inner_simd(unsigned w, unsigned h, unsigned nc,
                                       struct buffer buffers[nc], unsigned x,
                                       unsigned y, double *tv) {
  const __m128 minf = _mm_set_ps1(INFINITY);
  const __m128 mzero = _mm_set_ps1(0.);

  __m128 g_xs[3] = {0};
  __m128 g_ys[3] = {0};
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    __m128 here = _mm_load_ps(p(buffer->samples, x, y, w, h));
    // forward gradient x
    g_xs[c] = _mm_loadu_ps(p(buffer->samples, x + 1, y, w, h)) - here;
    // forward gradient y
    g_ys[c] = _mm_loadu_ps(p(buffer->samples, x, y + 1, w, h)) - here;
  }
  // norm
  __m128 g_norm = mzero;
  for (size_t c = 0; c < nc; c++) {
    g_norm += sq_m128(g_xs[c]);
    g_norm += sq_m128(g_ys[c]);
  }
  g_norm = _mm_sqrt_ps(g_norm);

  float alpha = 1. / sqrtf(nc);
  *tv += alpha * g_norm[0];
  *tv += alpha * g_norm[1];
  *tv += alpha * g_norm[2];
  *tv += alpha * g_norm[3];

  __m128 malpha = _mm_set_ps1(alpha);

  // set zeroes to infinity
  g_norm = _mm_or_ps(g_norm, _mm_and_ps(minf, _mm_cmpeq_ps(g_norm, mzero)));

  // compute derivatives
  for (size_t c = 0; c < nc; c++) {
    __m128 g_x = g_xs[c];
    __m128 g_y = g_ys[c];
    struct buffer *buffer = &buffers[c];

    // N.B. for numerical stability and same exact result as the c version,
    // we must calculate the objective gradient at x+1 before x
    {
      float *pobj_r = p(buffer->gradient, x + 1, y, w, h);
      __m128 obj_r = _mm_loadu_ps(pobj_r);
      obj_r += malpha * g_x / g_norm;
      _mm_storeu_ps(pobj_r, obj_r);
    }

    {
      float *pobj = p(buffer->gradient, x, y, w, h);
      __m128 obj = _mm_load_ps(pobj);
      obj += malpha * -(g_x + g_y) / g_norm;
      _mm_store_ps(pobj, obj);
    }

    {
      float *pobj_b = p(buffer->gradient, x, y + 1, w, h);
      __m128 obj_b = _mm_load_ps(pobj_b);
      obj_b += malpha * g_y / g_norm;
      _mm_store_ps(pobj_b, obj_b);
    }
  }
  // store
  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];
    _mm_store_ps(p(buffer->delta[0], x, y, w, h), g_xs[c]);
    _mm_store_ps(p(buffer->delta[1], x, y, w, h), g_ys[c]);
  }
}

static double compute_step_tv_simd(unsigned w, unsigned h, unsigned nc,
                                   struct buffer buffers[nc]) {
  if (w < 4) {
    return compute_step_tv_c(w, h, nc, buffers);
  }

  double tv = 0.;
  ASSUME(nc <= 3);
  for (size_t y = 0; y < h - 1; y++) {
    for (size_t x = 0; x < w - 4; x += 4) {
      compute_step_tv_inner_simd(w, h, nc, buffers, x, y, &tv);
    }
    for (size_t x = w - 4; x < w; x++) {
      compute_step_tv_inner_c(w, h, nc, buffers, x, y, &tv);
    }
  }
  for (size_t x = 0; x < w; x++) {
    compute_step_tv_inner_c(w, h, nc, buffers, x, h - 1, &tv);
  }
  return tv;
}

static void clamp_dct_simd(struct channel *channel, float *boxed,
                           size_t blocks) {
  __m128 mhalf = _mm_set_ps1(0.5);
  for (size_t i = 0; i < blocks; i++) {
    for (size_t j = 0; j < block_area; j += 4) {
      __m128 v_qdct =
          _mm_cvtpi16_ps(*(__m64 *)&(channel->qdct[idx_at(j, i, block_area)]));
      __m128 v_q = _mm_cvtpi16_ps(*(__m64 *)&(channel->qtable[j]));

      __m128 min = (v_qdct - mhalf) * v_q;
      __m128 max = (v_qdct + mhalf) * v_q;
      __m128 data = _mm_load_ps(&boxed[idx_at(j, i, block_area)]);
      data = _mm_max_ps(min, _mm_min_ps(max, data));
      _mm_store_ps(&boxed[idx_at(j, i, block_area)], data);
    }
  }
  _mm_empty();
}

static void compute_step_tv2_inner_simd(unsigned w, unsigned h, unsigned nc,
                                        struct buffer buffers[nc], float alpha,
                                        unsigned x, unsigned y, double *tv2) {
  __m128 g_xxs[3] = {0};
  __m128 g_xy_syms[3] = {0};
  __m128 g_yys[3] = {0};

  const __m128 mtwo = _mm_set_ps1(2.);
  const __m128 minf = _mm_set_ps1(INFINITY);
  const __m128 mzero = _mm_set_ps1(0.);

  __m128 malpha = _mm_set_ps1(alpha * 1. / sqrtf(nc));

  for (size_t c = 0; c < nc; c++) {
    struct buffer *buffer = &buffers[c];

    __m128 g_x = _mm_load_ps(p(buffer->delta[0], x, y, w, h));
    __m128 g_y = _mm_load_ps(p(buffer->delta[1], x, y, w, h));

    // backward x
    g_xxs[c] = g_x - _mm_loadu_ps(p(buffer->delta[0], x - 1, y, w, h));
    // backward x
    __m128 g_yx = g_y - _mm_loadu_ps(p(buffer->delta[1], x - 1, y, w, h));
    // backward y
    __m128 g_xy = g_x - _mm_load_ps(p(buffer->delta[0], x, y - 1, w, h));
    // backward y
    g_yys[c] = g_y - _mm_load_ps(p(buffer->delta[1], x, y - 1, w, h));
    // symmetrize
    g_xy_syms[c] = (g_xy + g_yx) / mtwo;
  }

  // norm
  __m128 g2_norm = mzero;
  for (size_t c = 0; c < nc; c++) {
    g2_norm +=
        sq_m128(g_xxs[c]) + mtwo * sq_m128(g_xy_syms[c]) + sq_m128(g_yys[c]);
  }
  g2_norm = _mm_sqrt_ps(g2_norm);

  __m128 alpha_norm = malpha * g2_norm;
  *tv2 += alpha_norm[0];
  *tv2 += alpha_norm[1];
  *tv2 += alpha_norm[2];
  *tv2 += alpha_norm[3];

  // set zeroes to infinity
  g2_norm = _mm_or_ps(g2_norm, _mm_and_ps(minf, _mm_cmpeq_ps(g2_norm, mzero)));

  for (size_t c = 0; c < nc; c++) {
    __m128 g_xx = g_xxs[c];
    __m128 g_yy = g_yys[c];
    __m128 g_xy_sym = g_xy_syms[c];
    struct buffer *buffer = &buffers[c];

    // N.B. for same exact result as the c version,
    // we must calculate the objective gradient from right to left
    {
      float *pobj_ur = p(buffer->gradient, x + 1, y - 1, w, h);
      __m128 obj_ur = _mm_loadu_ps(pobj_ur);
      obj_ur += malpha * ((-g_xy_sym) / g2_norm);
      _mm_storeu_ps(pobj_ur, obj_ur);
    }

    {
      float *pobj_r = p(buffer->gradient, x + 1, y, w, h);
      __m128 obj_r = _mm_loadu_ps(pobj_r);
      obj_r += malpha * ((g_xy_sym + g_xx) / g2_norm);
      _mm_storeu_ps(pobj_r, obj_r);
    }

    {
      float *pobj_u = p(buffer->gradient, x, y - 1, w, h);
      __m128 obj_u = _mm_load_ps(pobj_u);
      obj_u += malpha * ((g_yy + g_xy_sym) / g2_norm);
      _mm_store_ps(pobj_u, obj_u);
    }

    {
      float *pobj = p(buffer->gradient, x, y, w, h);
      __m128 obj = _mm_load_ps(pobj);
      obj +=
          malpha * (-(mtwo * g_xx + mtwo * g_xy_sym + mtwo * g_yy) / g2_norm);
      _mm_store_ps(pobj, obj);
    }

    {
      float *pobj_b = p(buffer->gradient, x, y + 1, w, h);
      __m128 obj_b = _mm_load_ps(pobj_b);
      obj_b += malpha * ((g_yy + g_xy_sym) / g2_norm);
      _mm_store_ps(pobj_b, obj_b);
    }

    {
      float *pobj_l = p(buffer->gradient, x - 1, y, w, h);
      __m128 obj_l = _mm_loadu_ps(pobj_l);
      obj_l += malpha * ((g_xy_sym + g_xx) / g2_norm);
      _mm_storeu_ps(pobj_l, obj_l);
    }

    {
      float *pobj_lb = p(buffer->gradient, x - 1, y + 1, w, h);
      __m128 obj_lb = _mm_loadu_ps(pobj_lb);
      obj_lb += malpha * ((-g_xy_sym) / g2_norm);
      _mm_storeu_ps(pobj_lb, obj_lb);
    }
  }
}

static double compute_step_tv2_simd(unsigned w, unsigned h, unsigned nc,
                                    struct buffer buffers[nc], float alpha) {
  if (w < block_side || h < 2) {
    return compute_step_tv2_c(w, h, nc, buffers, alpha);
  }

  double tv2 = 0.;
  for (size_t x = 0; x < w; x++) {
    compute_step_tv2_inner_c(w, h, nc, buffers, alpha, x, 0, &tv2);
  }
  for (size_t y = 1; y < h - 1; y++) {
    for (size_t x = 0; x < 4; x++) {
      compute_step_tv2_inner_c(w, h, nc, buffers, alpha, x, y, &tv2);
    }
    for (size_t x = 4; x < w - 4; x += 4) {
      compute_step_tv2_inner_simd(w, h, nc, buffers, alpha, x, y, &tv2);
    }
    for (size_t x = w - 4; x < w; x++) {
      compute_step_tv2_inner_c(w, h, nc, buffers, alpha, x, y, &tv2);
    }
  }
  for (size_t x = 0; x < w; x++) {
    compute_step_tv2_inner_c(w, h, nc, buffers, alpha, x, h - 1, &tv2);
  }
  return tv2;
}
