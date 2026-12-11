#include "argparse/argparse.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "box.h"
#include "compute.h"
#include "fp_exceptions.h"
#include "jpeg.h"
#include "jpeg2png.h"
#include "logger.h"
#include "png.h"
#include "progressbar.h"
#include "utils.h"

#define JPEG2PNG_VERSION "1.01"
static constexpr float default_weight = 0.3f;
static constexpr float default_pweight = 0.001f;
static constexpr unsigned default_iterations = 50;

// decode a single JPEG file smoothly
void decode_file(const char *infile, const char *outfile,
                 unsigned iterations[3], float weights[3], float pweights[3],
                 unsigned png_bits, bool all_together, struct progressbar *pb,
                 struct logger *plog) {
  // decode jpg normally
  FILE *in = fopen(infile, "rb");
  if (!in) {
    die_perror("could not open input file `%s`", infile);
  }
  struct jpeg jpeg;
  read_jpeg(in, &jpeg);
  fclose(in);
  for (size_t c = 0; c < jpeg.nc; c++) {
    struct channel *channel = &jpeg.channels[c];
    decode_coefficients(channel);
  }
  for (size_t i = 0; i < jpeg.nc; i++) {
    struct channel *channel = &jpeg.channels[i];
    float *samples = alloc_simd(sizeof(float) * channel->h * channel->w);

    unbox(channel->samples, samples, channel->w, channel->h);
    free_simd(channel->samples);

    channel->samples = samples;
  }

  // smooth
  if (all_together) {
    plog->channel = jpeg.nc;
    compute(jpeg.nc, jpeg.channels, plog, pb, weights[0], pweights,
            iterations[0]);
  } else {
    struct logger log = *plog;
    for (size_t i = 0; i < jpeg.nc; i++) {
      log.channel = i;
      struct channel *channel = &jpeg.channels[i];
      compute(1, channel, &log, pb, weights[i], &pweights[i], iterations[i]);
    }
    if (jpeg.nc == 1 && pb) {
      progressbar_add(pb, iterations[1] + iterations[2]);
    }
  }

  // fixup luma range
  struct channel *luma = &jpeg.channels[0];
  for (size_t i = 0; i < (size_t)luma->h * luma->w; i++) {
    luma->samples[i] += 128.;
  }

  // write png
  FILE *out = fopen(outfile, "wb");
  if (!out) {
    die_perror("could not open output file `%s`", outfile);
  }
  write_png(out, jpeg.w, jpeg.h, png_bits, jpeg.nc, luma,
            jpeg.nc == 3 ? &jpeg.channels[1] : nullptr,
            jpeg.nc == 3 ? &jpeg.channels[2] : nullptr);
  fclose(out);

  // clean up
  for (size_t i = 0; i < jpeg.nc; i++) {
    free_simd(jpeg.channels[i].samples);
    free(jpeg.channels[i].qdct);
  }
}

struct progressbar *main_progressbar;

int main(int argc, const char **argv) {
  enable_fp_exceptions();

  int show_version = 0;
  int force = 0;
  int quiet = 0;
  int separate = 0;
  int sixteen_bits = 0;
  const char *outfile = nullptr;
  const char *csv_log_path = nullptr;
  const char *iterations_arg = nullptr;
  const char *pweight_arg = nullptr;
  const char *weight_arg = nullptr;
  const char *const usages[] = {"jpeg2png picture.jpg [options]", nullptr};
  char iterations_help[64];
  char pweight_help[64];
  char weight_help[64];
  snprintf(iterations_help, sizeof(iterations_help), "Iterations (Default: %u)",
           default_iterations);
  snprintf(pweight_help, sizeof(pweight_help),
           "Weight for DCT distance (Default: %g)", (double)default_pweight);
  snprintf(weight_help, sizeof(weight_help),
           "Weight for second-order variation (Default: %g)",
           (double)default_weight);
  struct argparse_option options[] = {
      OPT_STRING(
          'o', "output", &outfile,
          "Output file name (Default: Same as input with .png extension)",
          nullptr, 0, OPT_NONEG),
      OPT_BOOLEAN('f', "force", &force,
                  "Allow overwriting output when using the default name",
                  nullptr, 0, OPT_NONEG),
      OPT_BOOLEAN(0, "16bit", &sixteen_bits, "Output as 16-bit .png", nullptr,
                  0, OPT_NONEG),

      OPT_GROUP("Optimization options"),
      OPT_STRING('i', "iterations", &iterations_arg, iterations_help, nullptr,
                 0, OPT_NONEG),
      OPT_STRING('p', "probability-weight", &pweight_arg, pweight_help, nullptr,
                 0, OPT_NONEG),
      OPT_STRING('w', "second-order-weight", &weight_arg, weight_help, nullptr,
                 0, OPT_NONEG),
      OPT_BOOLEAN(0, "separate", &separate, "Optimize components separately",
                  nullptr, 0, OPT_NONEG),

      OPT_GROUP("Logging"),
      OPT_STRING(0, "csv", &csv_log_path, "Write log to this CSV file", nullptr,
                 0, OPT_NONEG),
      OPT_BOOLEAN('q', "quiet", &quiet, "Do not show progress bar", nullptr, 0,
                  OPT_NONEG),
      OPT_GROUP("Miscellaneous"),
      OPT_BOOLEAN('V', "version", &show_version, "Display version and exit",
                  nullptr, 0, OPT_NONEG),
      OPT_HELP(),
      OPT_END(),
  };
  struct argparse parser;
  argparse_init(&parser, options, usages, 0);
  int operand_count = argparse_parse(&parser, argc, argv);

  if (show_version) {
    printf("jpeg2png version " JPEG2PNG_VERSION " licensed GPLv3+\n");
    return EXIT_SUCCESS;
  }
  if (operand_count != 1) {
    argparse_usage(&parser);
    return EXIT_FAILURE;
  }

  bool all_together = !separate;

  const char *arg_string;
  float weights[3] = {default_weight, 0., 0.};
  if (weight_arg) {
    arg_string = weight_arg;
    int n =
        sscanf(arg_string, "%f,%f,%f", &weights[0], &weights[1], &weights[2]);
    if (n == 3) {
      if (all_together) {
        die("different weights are only possible when using separated "
            "components");
      }
    } else if (n == 1) {
      // ok
    } else {
      die("invalid weight");
    }
  }
  float pweights[3] = {default_pweight, default_pweight, default_pweight};
  if (pweight_arg) {
    arg_string = pweight_arg;
    int n = sscanf(arg_string, "%f,%f,%f", &pweights[0], &pweights[1],
                   &pweights[2]);
    if (n == 3) {
      // ok
    } else if (n == 1) {
      pweights[1] = pweights[0];
      pweights[2] = pweights[0];
    } else {
      die("invalid probability weight");
    }
  }
  unsigned iterations[3] = {default_iterations, default_iterations,
                            default_iterations};
  if (iterations_arg) {
    arg_string = iterations_arg;
    int n = sscanf(arg_string, "%u,%u,%u", &iterations[0], &iterations[1],
                   &iterations[2]);
    if (n == 3) {
      if (all_together) {
        die("different iteration counts are only possible when using separated "
            "components");
      }
    } else if (n == 1) {
      iterations[1] = iterations[0];
      iterations[2] = iterations[0];
    } else {
      die("invalid number of iterations");
    }
  }

  FILE *csv_log = nullptr;
  if (csv_log_path) {
    csv_log = fopen(csv_log_path, "wb");
    if (!csv_log) {
      die_perror("could not open csv log `%s`", csv_log_path);
    }
  }

  unsigned png_bits = sixteen_bits ? 16 : 8;

  // initialize logger
  struct logger log;
  logger_start(&log, csv_log);

  const char *infile = argv[0];
  char *default_outfile = nullptr;
  if (!outfile) {
    FILE *in = fopen(infile, "rb");
    if (!in) {
      die("could not open input file `%s`", infile);
    }
    fclose(in);

    size_t l = strlen(infile);
    size_t e = l;
    if (l >= 5 && memcmp(".jpeg", &infile[l - 5], 5) == 0) {
      e = l - 5;
    } else if (l >= 4 && memcmp(".jpg", &infile[l - 4], 4) == 0) {
      e = l - 4;
    }
    default_outfile = malloc(e + 4 + 1);
    if (!default_outfile) {
      die("could not allocate outfile");
    }
    memcpy(default_outfile, infile, e);
    memcpy(default_outfile + e, ".png", 5);
    outfile = default_outfile;

    if (!force) {
      // don't overwrite when not given -o or -f, racy
      FILE *out = fopen(outfile, "rb");
      if (out) {
        die("not overwriting output file `%s`", outfile);
      }
    }

    FILE *out = fopen(outfile, "wb");
    if (!out) {
      die("could not open output file `%s`", outfile);
    }
    fclose(out);
    remove(outfile);
  }

  // initialize progress bar
  struct progressbar pb;
  if (!quiet) {
    if (all_together) {
      progressbar_start(&pb, iterations[0]);
    } else {
      progressbar_start(&pb, iterations[0] + iterations[1] + iterations[2]);
    }
    main_progressbar = &pb;
  }

  // decode the input file smoothly
  log.filename = infile;
  decode_file(infile, outfile, iterations, weights, pweights, png_bits,
              all_together, quiet ? nullptr : &pb, &log);

  // clean up
  free(default_outfile);

  if (!quiet) {
    progressbar_clear(&pb);
    main_progressbar = nullptr;
  }

  if (csv_log) {
    fclose(csv_log);
  }
}
