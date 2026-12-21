#include "model.h"

int main(int, char **argv)
{
  glm_ocr::GlmOcr model;
  model.load_weights(argv[1]);
}
