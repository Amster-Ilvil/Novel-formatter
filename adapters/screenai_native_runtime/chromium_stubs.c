/*
 * Minimal host stubs required by the standalone Chromium Screen AI library.
 * These symbols are requested by the ELF loader but are not used by OCR.
 */
void *unsupported_gzopen(const char *path, const char *mode) {
  (void)path;
  (void)mode;
  return 0;
}

int unsupported_gzread(void *file, void *buffer, unsigned int length) {
  (void)file;
  (void)buffer;
  (void)length;
  return 0;
}

int unsupported_gzclose(void *file) {
  (void)file;
  return 0;
}

void _ZN12threadlogger21EnableThreadedLoggingEi(int enabled) {
  (void)enabled;
}
