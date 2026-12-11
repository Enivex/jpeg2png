#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

#include "jpeg.h"
#include "ooura/dct.h"
#include "utils.h"

// clean up progress bar when printing warnings
static void die_output_message(struct jpeg_common_struct *c) {
  die_message_start();
  char error_message[JMSG_LENGTH_MAX];
  c->err->format_message(c, error_message);
  fprintf(stderr, "libjpeg error: %s\n", error_message);
}

// read JPEG file DCT coefficients and quantization tables
void read_jpeg(FILE *in, struct jpeg *jpeg) {
  struct jpeg_decompress_struct d;
  struct jpeg_error_mgr jerr;
  d.err = jpeg_std_error(&jerr);
  d.err->output_message = die_output_message;
  jpeg_create_decompress(&d);
  jpeg_stdio_src(&d, in);
  jpeg_read_header(&d, true);

  jpeg->h = d.image_height;
  jpeg->w = d.image_width;

  if (d.num_components != 1 && d.num_components != 3) {
    die("only grayscale and 3 component jpegs are supported");
  }
  jpeg->nc = (unsigned)d.num_components;

  for (size_t c = 0; c < jpeg->nc; c++) {
    int i = d.comp_info[c].quant_tbl_no;
    if (i < 0 || i >= NUM_QUANT_TBLS) {
      die("weird jpeg: invalid quant_tbl_no");
    }
    JQUANT_TBL *t = d.quant_tbl_ptrs[i];
    if (!t) {
      die("weird jpeg: no quant table pointer");
    }
    for (size_t j = 0; j < block_area; j++) {
      if (t->quantval[j] == 0) {
        die("invalid quantization table");
      }
    }
    memcpy(&(jpeg->channels[c].qtable), t->quantval,
           sizeof(uint16_t) * block_area);
  }

  jvirt_barray_ptr *raw_qdct = jpeg_read_coefficients(&d);
  for (size_t c = 0; c < jpeg->nc; c++) {
    jpeg_component_info *i = &d.comp_info[c];

    unsigned h = i->height_in_blocks * block_side;
    unsigned w = i->width_in_blocks * block_side;

    struct channel *channel = &jpeg->channels[c];

    channel->w = w;
    channel->h = h;
    channel->sub_x = d.max_h_samp_factor / i->h_samp_factor;
    channel->sub_y = d.max_v_samp_factor / i->v_samp_factor;

    if (channel->h / block_side !=
        ceil_div_u(ceil_div_u(jpeg->h, channel->sub_y), block_side)) {
      die("jpeg invalid channel y size");
    }
    if (channel->w / block_side !=
        ceil_div_u(ceil_div_u(jpeg->w, channel->sub_x), block_side)) {
      die("jpeg invalid channel x size");
    }
    if (SIZE_MAX / channel->h / channel->w / channel->sub_y / channel->sub_x <
        6) {
      die("jpeg is too big to fit in memory");
    }
    int16_t *qdct = malloc(sizeof(*qdct) * h * w);
    if (!qdct) {
      die("could not allocate memory for quantized dct coefficients");
    }

    channel->qdct = qdct;

    for (size_t y = 0; y < h / block_side; y++) {
      JBLOCKARRAY b =
          d.mem->access_virt_barray((void *)&d, raw_qdct[c], y, 1, false);
      for (size_t x = 0; x < w / block_side; x++) {
        memcpy(qdct, b[0][x], block_area * sizeof(int16_t));
        qdct += block_area;
      }
    }
  }
  jpeg_destroy_decompress(&d);
}

// decode DCT coefficients into image data
void decode_coefficients(struct channel *channel) {
  channel->samples = alloc_simd(sizeof(float) * channel->h * channel->w);
  unsigned blocks = (channel->h / block_side) * (channel->w / block_side);
  for (size_t i = 0; i < blocks; i++) {
    for (size_t j = 0; j < block_area; j++) {
      channel->samples[i * block_area + j] =
          channel->qdct[i * block_area + j] * channel->qtable[j];
    }
    idct8x8s(&(channel->samples[i * block_area]));
  }
}
