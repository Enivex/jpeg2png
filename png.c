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
static float clamp(float x) { return CLAMP(x, 0.f, 255.f); }
static unsigned uroundf(float x) { return (unsigned)(x + 0.5f); }

// write image to PNG file
void write_png(FILE *out, unsigned w, unsigned h, unsigned bits,
               unsigned channels, struct coef *y, struct coef *cb,
               struct coef *cr) {
  // initialize png
  ASSUME(bits == 8 || bits == 16);
  ASSUME(channels == 1 || channels == 3);

  unsigned bytes = bits / 8;

  int color_type = channels == 1 ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB;

  png_struct *png_ptr =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png_ptr) {
    die("could not initialize PNG write struct");
  }

  png_info *info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    die("could not initialize PNG info struct");
  }

  void *error = png_get_error_ptr(png_ptr);
  png_set_error_fn(png_ptr, error, png_die, nullptr);
  png_init_io(png_ptr, out);
  png_set_IHDR(png_ptr, info_ptr, w, h, bits, color_type, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_BASE, PNG_FILTER_TYPE_BASE);
  png_write_info(png_ptr, info_ptr);

  png_byte *image_data = malloc(sizeof(png_byte) * h * w * channels * bytes);
  if (!image_data) {
    die("could not allocate image data");
  }

  const float bitfactor = bits == 8 ? 1.0f : 257.0f;

  // ITU-R BT.601 constants for YCbCr to RGB conversion
  const float Kr = 0.299f;
  const float Kb = 0.114f;
  const float Kg = 1.0f - Kr - Kb;

  // Coefficients for YCbCr to RGB conversion
  const float Cb = 2.0f * (1.0f - Kb);
  const float Cr = 2.0f * (1.0f - Kr);
  const float Cgb = (Cb * Kb) / Kg;
  const float Cgr = (Cr * Kr) / Kg;

  // write png lines
  for (unsigned i = 0; i < h; i++) {
    for (unsigned j = 0; j < w; j++) {
      float yi = *p(y->fdata, j, i, y->w, y->h);

      unsigned r;
      unsigned g = 0;
      unsigned b = 0;

      if (channels == 1) {
        r = uroundf(clamp(yi) * bitfactor);
      } else {
        float cbi = *p(cb->fdata, j, i, cb->w, cb->h);
        float cri = *p(cr->fdata, j, i, cr->w, cr->h);
        r = uroundf(clamp(yi + Cr * cri) * bitfactor);
        g = uroundf(clamp(yi - Cgb * cbi - Cgr * cri) * bitfactor);
        b = uroundf(clamp(yi + Cb * cbi) * bitfactor);
      }

      // write to png line
      png_byte *here = &image_data[((size_t)i * w + j) * channels * bytes];
      if (bits == 8) {
        here[0] = r & 0xFF;
        if (channels == 3) {
          here[1] = g & 0xFF;
          here[2] = b & 0xFF;
        }
      } else {
        here[0] = (r >> 8) & 0xFF;
        here[1] = r & 0xFF;
        if (channels == 3) {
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
  for (unsigned i = 0; i < h; i++) {
    rows[i] = &image_data[(size_t)i * w * channels * bytes];
  }
  // write
  png_write_image(png_ptr, rows);
  free(rows);
  png_write_end(png_ptr, info_ptr);
  free(image_data);
  png_destroy_write_struct(&png_ptr, &info_ptr);
}
