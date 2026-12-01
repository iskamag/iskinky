#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

unsigned char * ink_stbi_load_rgb_from_memory(
    const unsigned char * buf, int len, int * out_w, int * out_h
) {
    int comp = 0;
    return stbi_load_from_memory(buf, len, out_w, out_h, &comp, 3);
}

void ink_stbi_free(unsigned char * p) {
    stbi_image_free(p);
}

const char * ink_stbi_failure_reason(void) {
    return stbi_failure_reason();
}
