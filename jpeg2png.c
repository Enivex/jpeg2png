#include "argparse/argparse.h"
#include <errno.h>
#include <limits.h>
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

static void optimize_jpeg(struct jpeg *jpeg, unsigned iterations,
                          float weight, float pweight,
                          struct progressbar *pb, struct logger *log) {
  for (size_t c = 0; c < jpeg->nc; c++) {
    struct channel *channel = &jpeg->channels[c];
    decode_coefficients(channel);
  }
  for (size_t i = 0; i < jpeg->nc; i++) {
    struct channel *channel = &jpeg->channels[i];
    float *samples = alloc_simd(sizeof(float) * channel->h * channel->w);

    unbox(channel->samples, samples, channel->w, channel->h);
    free_simd(channel->samples);

    channel->samples = samples;
  }

  log->channel = jpeg->nc;
  compute(jpeg->nc, jpeg->channels, log, pb, weight, pweight, iterations);

  struct channel *luma = &jpeg->channels[0];
  for (size_t i = 0; i < (size_t)luma->h * luma->w; i++) {
    luma->samples[i] += 128.;
  }
}

static void write_png_file(struct jpeg *jpeg, const char *outfile,
                           unsigned png_bits, bool force) {
  FILE *out = fopen(outfile, force ? "wb" : "wbx");
  if (!out) {
    if (!force && errno == EEXIST) {
      die("not overwriting output file `%s`", outfile);
    }
    die_perror("could not open output file `%s`", outfile);
  }
  write_png(out, jpeg->w, jpeg->h, png_bits, jpeg->nc, &jpeg->channels[0],
            jpeg->nc == 3 ? &jpeg->channels[1] : nullptr,
            jpeg->nc == 3 ? &jpeg->channels[2] : nullptr);
  if (fclose(out) != 0) {
    die_perror("could not close output file `%s`", outfile);
  }
}

// decode a single JPEG file smoothly
void decode_file(FILE *in, const char *outfile, unsigned iterations,
                 float weight, float pweight, unsigned png_bits, bool force,
                 struct progressbar *pb, struct logger *log) {
  struct jpeg jpeg;
  read_jpeg(in, &jpeg);
  if (fclose(in) != 0) {
    die_perror("could not close input file");
  }

  optimize_jpeg(&jpeg, iterations, weight, pweight, pb, log);
  write_png_file(&jpeg, outfile, png_bits, force);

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
          "Output file name (Default: Input name with .png extension; "
          "use --force to overwrite)",
          nullptr, 0, OPT_NONEG),
      OPT_BOOLEAN('f', "force", &force,
                  "Allow overwriting existing output files", nullptr, 0,
                  OPT_NONEG),
      OPT_BOOLEAN(0, "16bit", &sixteen_bits, "Output as 16-bit .png", nullptr,
                  0, OPT_NONEG),

      OPT_GROUP("Optimization options"),
      OPT_STRING('i', "iterations", &iterations_arg, iterations_help, nullptr,
                 0, OPT_NONEG),
      OPT_STRING('p', "probability-weight", &pweight_arg, pweight_help, nullptr,
                 0, OPT_NONEG),
      OPT_STRING('w', "second-order-weight", &weight_arg, weight_help, nullptr,
                 0, OPT_NONEG),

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

  float weight = default_weight;
  if (weight_arg) {
    char *end;
    errno = 0;
    weight = strtof(weight_arg, &end);
    if (errno == ERANGE || end == weight_arg || *end != '\0') {
      die("invalid weight");
    }
  }
  float pweight = default_pweight;
  if (pweight_arg) {
    char *end;
    errno = 0;
    pweight = strtof(pweight_arg, &end);
    if (errno == ERANGE || end == pweight_arg || *end != '\0') {
      die("invalid probability weight");
    }
  }
  unsigned iterations = default_iterations;
  if (iterations_arg) {
    if (iterations_arg[0] < '0' || iterations_arg[0] > '9') {
      die("invalid number of iterations");
    }
    char *end;
    errno = 0;
    unsigned long value = strtoul(iterations_arg, &end, 10);
    if (errno == ERANGE || end == iterations_arg || *end != '\0' ||
        value > UINT_MAX) {
      die("invalid number of iterations");
    }
    iterations = (unsigned)value;
  }

  const char *infile = argv[0];
  FILE *in = fopen(infile, "rb");
  if (!in) {
    die_perror("could not open input file `%s`", infile);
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

  char *default_outfile = nullptr;
  if (!outfile) {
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

  }
  if (!force) {
    // don't overwrite without -f, racy
    FILE *existing = fopen(outfile, "rb");
    if (existing) {
      fclose(existing);
      die("not overwriting output file `%s`", outfile);
    }
  }
  // initialize progress bar
  struct progressbar pb;
  if (!quiet) {
    progressbar_start(&pb, iterations);
    main_progressbar = &pb;
  }

  // decode the input file smoothly
  log.filename = infile;
  decode_file(in, outfile, iterations, weight, pweight, png_bits, force,
              quiet ? nullptr : &pb, &log);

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
