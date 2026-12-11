#pragma once

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdnoreturn.h>
#include <time.h>

void die_message_start();
noreturn void die(const char *msg, ...);
noreturn void die_perror(const char *msg, ...);
clock_t start_timer(const char *name);
void stop_timer(clock_t t, const char *n);
void compare(const char *name, unsigned w, unsigned h, float *new, float *old);

static inline unsigned min_u(unsigned a, unsigned b) { return (a < b) ? a : b; }
static inline float min_f(float a, float b) { return (a < b) ? a : b; }

static inline unsigned max_u(unsigned a, unsigned b) { return (a > b) ? a : b; }
static inline float max_f(float a, float b) { return (a > b) ? a : b; }

static inline float clamp_f(float x, float a, float b) {
  return min_f(max_f(x, a), b);
}

static inline unsigned u_round_f(float x) { return (unsigned)(x + 0.5f); }

static inline void swap_f_ptr(float **a, float **b) {
  float *tmp = *a;
  *a = *b;
  *b = tmp;
}

static inline float sq_f(float x) { return x * x; }

static inline unsigned ceil_div_u(unsigned x, unsigned y) {
  return x / y + (x % y != 0);
}

static inline size_t idx_at(size_t x, size_t y, size_t w) { return y * w + x; }

// choose simd version or not, as chosen by the make parameter
#ifdef USE_SIMD
#define POSSIBLY_SIMD(x) x##_simd
#else
#define POSSIBLY_SIMD(x) x##_c
#endif

// asserts
#if defined(NDEBUG) && defined(BUILTIN_UNREACHABLE)
#define ASSUME(x)                                                              \
  do {                                                                         \
    if (!(x)) {                                                                \
      __builtin_unreachable();                                                 \
    }                                                                          \
  } while (false)
#else
#define ASSUME(x) assert(x)
#endif
#if defined(NDEBUG) && defined(BUILTIN_ASSUME_ALIGNED)
#define ASSUME_ALIGNED(x) x = __builtin_assume_aligned(x, 16)
#else
#define ASSUME_ALIGNED(x) ASSUME((((uintptr_t)x) & 15) == 0)
#endif

// hide some warnings for some unused functions
#ifdef ATTRIBUTE_UNUSED
#define POSSIBLY_UNUSED __attribute__((unused))
#else
#define POSSIBLY_UNUSED
#endif

// timers for working on optimization
#define START_TIMER(n) clock_t macro_timer_##n = start_timer(#n);
#define STOP_TIMER(n) stop_timer(macro_timer_##n, #n);

// bounds check
static inline void check(unsigned x, unsigned y, unsigned w, unsigned h) {
  ASSUME(x < w);
  ASSUME(y < h);
  (void)x;
  (void)y;
  (void)w;
  (void)h;
}

// index image with bounds check
static inline float *p(float *in, unsigned x, unsigned y, unsigned w,
                       unsigned h) {
  check(x, y, w, h);
  return &in[idx_at(x, y, w)];
}

// allocate aligned buffer for simd
static inline void *alloc_simd(size_t n) {
#if defined(_WIN32)
  void *p = _aligned_malloc(n, 16);
#else
  void *p = aligned_alloc(16, n);
#endif
  if (!p) {
    die("allocation error");
  }
  ASSUME_ALIGNED(p);
  return p;
}

static inline void free_simd(void *p) {
#ifdef _WIN32
  _aligned_free(p);
#else
  free(p);
#endif
}
