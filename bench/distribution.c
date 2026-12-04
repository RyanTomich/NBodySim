/* The evaluation runner reads the per-trajectory rebuild count from stderr. */
#define main distribution_main
#include "../src/benchmark.c"
#undef main

int main(int argc, char **argv)
{
    int status = distribution_main(argc, argv);
    if (status == 0 && argc >= 10) {
        long long runs = (long long)atoi(argv[4]) + atoi(argv[5]);
        if (runs > 0) fprintf(stderr, "rebuilds=%lld\n", n_rebuilds / runs);
    }
    return status;
}
