#include "model.h"

int main(int, char **argv)
{
  glimmer::Glimmer model;
  model.load_weights(argv[1]);

  // TODO: implement inference for Muse-Glimmer-1.5.
}
