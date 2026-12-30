/* Read one public phantom frame at a time with the native OpenJPEG API. */
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <openjpeg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { side = 512, pixels = side * side };
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      fprintf(stderr, "decode check %d failed\n", __LINE__);                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// The decoder runs one worker on one component and one tile. Uncoded
// blocks have zero coefficients and may never reach the Tier 1 loop.
static int32_t indices[pixels];
static float products[pixels];
void observe_tier1(uint32_t width, uint32_t x, uint32_t y, int32_t index,
                   float product) {
  CHECK(width == side && x < side && y < side);
  indices[y * side + x] = index;
  products[y * side + x] = product;
}

static void decode(FILE *in, FILE *out, FILE *bands) {
  static unsigned char bytes[2 * 1024 * 1024];
  static int16_t words[pixels];
  uint64_t len;
  CHECK(fread(&len, sizeof(len), 1, in) == 1 && len && len <= sizeof(bytes));
  CHECK(fread(bytes, 1, (size_t)len, in) == len);
  FILE *tmp = fopen("frame.j2k", "wb");
  CHECK(tmp && fwrite(bytes, 1, (size_t)len, tmp) == len && fclose(tmp) == 0);

  opj_stream_t *stream =
      opj_stream_create_default_file_stream("frame.j2k", OPJ_TRUE);
  opj_codec_t *decoder = opj_create_decompress(OPJ_CODEC_J2K);
  opj_image_t *image = NULL;
  opj_dparameters_t options;
  opj_set_default_decoder_parameters(&options);
  CHECK(stream && decoder && opj_setup_decoder(decoder, &options));
  CHECK(opj_codec_set_threads(decoder, 1));
  CHECK(opj_read_header(stream, decoder, &image));
  CHECK(image && image->numcomps == 1 && image->comps->prec == 16 &&
        image->comps->sgnd && image->comps->w == side &&
        image->comps->h == side);
  if (bands) {
    memset(indices, 0, sizeof(indices));
    memset(products, 0, sizeof(products));
  }
  CHECK(opj_decode(decoder, stream, image) &&
        opj_end_decompress(decoder, stream));
  if (bands) {
    CHECK(fwrite(indices, sizeof(indices), 1, bands) == 1);
    CHECK(fwrite(products, sizeof(products), 1, bands) == 1);
  }
  for (int i = 0; i < pixels; ++i) {
    int32_t x = image->comps->data[i];
    CHECK(x >= INT16_MIN && x <= INT16_MAX);
    words[i] = (int16_t)x;
  }
  CHECK(fwrite(words, sizeof(*words), pixels, out) == pixels);
  opj_image_destroy(image);
  opj_stream_destroy(stream);
  opj_destroy_codec(decoder);
}

int main(int argc, char **argv) {
  CHECK((argc == 4 || argc == 5) && fegetround() == FE_TONEAREST);
  // (1 + 2^-23)(1 - 2^-23) - 1 is exactly -2^-46. A separately rounded
  // binary32 product instead becomes 1. Check both with runtime operands.
  volatile float a = 1.0f + FLT_EPSILON, b = 1.0f - FLT_EPSILON;
  CHECK(a * b - 1.0f == 0.0f);
  CHECK(fmaf(a, b, -1.0f) == -(FLT_EPSILON * FLT_EPSILON));
  int frames = atoi(argv[3]);
  CHECK(frames == 94 || frames == 409);
  FILE *in = fopen(argv[1], "rb");
  FILE *out = fopen(argv[2], "wb");
  FILE *bands = argc == 5 ? fopen(argv[4], "wb") : NULL;
  CHECK(in && out && (argc == 4 || bands));
  for (int i = 0; i < frames; ++i)
    decode(in, out, bands);
  CHECK(!bands || fclose(bands) == 0);
  CHECK(fgetc(in) == EOF && feof(in));
  CHECK(fclose(in) == 0 && fclose(out) == 0);
  CHECK(remove("frame.j2k") == 0);
  return EXIT_SUCCESS;
}
