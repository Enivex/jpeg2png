#include <png.h>
#include <stdio.h>
#include <stdlib.h>

#include "png.h"
#include "utils.h"

// png error handler
static noreturn void png_die(png_struct *png_ptr, const char *error_msg) {
  (void)png_ptr;
  die("libpng error: %s", error_msg);
}

// clamp to RGB range
static inline float clamp(float x) { return clamp_f(x, 0.f, 255.f); }

// write image to PNG file
void write_png(FILE *out, unsigned w, unsigned h, bool sixteen_bits,
               unsigned nc, struct channel *y, struct channel *cb,
               struct channel *cr) {
  // initialize png
  ASSUME(nc == 1 || nc == 3);

  int color_type = nc == 1 ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB;

  png_struct *png_ptr =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png_ptr) {
    die("could not initialize PNG write struct");
  }

  png_info *info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    die("Could not initialize PNG info struct");
  }

  void *error = png_get_error_ptr(png_ptr);
  png_set_error_fn(png_ptr, error, png_die, nullptr);
  png_init_io(png_ptr, out);
  png_set_IHDR(png_ptr, info_ptr, w, h, sixteen_bits ? 16 : 8, color_type,
               PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_BASE,
               PNG_FILTER_TYPE_BASE);
  png_write_info(png_ptr, info_ptr);

  unsigned bytes = sixteen_bits ? 2 : 1;
  png_byte *image_data = malloc(sizeof(png_byte) * h * w * nc * bytes);
  if (!image_data) {
    die("Could not allocate image data");
  }

  const float bitfactor = sixteen_bits ? 257.0f : 1.0f;

  // ITU-R BT.601 constants for YCbCr to RGB conversion
  static constexpr float Kr = 0.299f;
  static constexpr float Kb = 0.114f;
  static constexpr float Kg = 1.0f - Kr - Kb;

  // Coefficients for YCbCr to RGB conversion
  static constexpr float Cb = 2.0f * (1.0f - Kb);
  static constexpr float Cr = 2.0f * (1.0f - Kr);
  static constexpr float Cgb = (Cb * Kb) / Kg;
  static constexpr float Cgr = (Cr * Kr) / Kg;

  // write png lines
  for (size_t i = 0; i < h; i++) {
    for (size_t j = 0; j < w; j++) {
      float yi = *p(y->samples, j, i, y->w, y->h);

      unsigned r;
      unsigned g = 0;
      unsigned b = 0;

      if (nc == 1) {
        r = u_round_f(clamp(yi) * bitfactor);
      } else {
        float cbi = *p(cb->samples, j, i, cb->w, cb->h);
        float cri = *p(cr->samples, j, i, cr->w, cr->h);
        r = u_round_f(clamp(yi + Cr * cri) * bitfactor);
        g = u_round_f(clamp(yi - Cgb * cbi - Cgr * cri) * bitfactor);
        b = u_round_f(clamp(yi + Cb * cbi) * bitfactor);
      }

      // write to png line
      png_byte *here = &image_data[idx_at(j, i, w) * nc * bytes];
      if (!sixteen_bits) {
        here[0] = r & 0xFF;
        if (nc == 3) {
          here[1] = g & 0xFF;
          here[2] = b & 0xFF;
        }
      } else {
        here[0] = (r >> 8) & 0xFF;
        here[1] = r & 0xFF;
        if (nc == 3) {
          here[2] = (g >> 8) & 0xFF;
          here[3] = g & 0xFF;
          here[4] = (b >> 8) & 0xFF;
          here[5] = b & 0xFF;
        }
      }
    }
  }

  // pointers to png lines
  png_byte **rows = malloc(sizeof(*rows) * h);
  if (!rows) {
    die("allocation failure");
  }
  for (size_t i = 0; i < h; i++) {
    rows[i] = &image_data[i * w * nc * bytes];
  }
  // write
  png_write_image(png_ptr, rows);
  free(rows);
  png_write_end(png_ptr, info_ptr);
  free(image_data);
  png_destroy_write_struct(&png_ptr, &info_ptr);
}
