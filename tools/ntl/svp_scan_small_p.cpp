// svp_scan_small_p.cpp -- small-prime seed prescan for SVP Challenge bases.
// For dimension n the official generator draws a prime p in [2^(10n-1), 2^(10n)) from NTL's PRNG seeded with the
// challenge seed; p is the lattice determinant. This program regenerates only p for a range of seeds and prints those
// with p / 2^(10n-1) <= max_ratio (default 1.010): the seeds whose lattice is slightly smaller than average.
// Build against NTL 9.3.0 (the site's generator uses the pre-9.4 PRNG):
//   g++ -O3 -march=native svp_scan_small_p.cpp -I<ntl930>/include -L<ntl930>/lib -lntl -lgmp -lm -o svp_scan_small_p
// Usage: svp_scan_small_p <dim> <seed_start> <count> [max_ratio]
// SPDX-License-Identifier: GPL-2.0-or-later  (links the GPL-licensed NTL 9.3.0)

#include <iostream>
#include <iomanip>
#include <NTL/ZZ.h>
using namespace NTL;
using namespace std;

int main(int argc, char** argv) {
    if (argc < 4) {
        cerr << "Usage: svp_scan_small_p <dim> <seed_start> <count> [max_ratio]" << endl;
        return 1;
    }
    long n = atol(argv[1]);
    long s0 = atol(argv[2]);
    long cnt = atol(argv[3]);
    double max_ratio = (argc >= 5) ? atof(argv[4]) : 1.010;
    long bits = 10 * n;
    for (long s = s0; s < s0 + cnt; ++s) {
        SetSeed(ZZ(s));
        ZZ p;
        GenPrime(p, bits);
        ZZ top54 = p >> (bits - 54);
        double ratio = to_double(top54) / 9007199254740992.0; // 2^53 -> [1.0, 2.0)
        if (ratio <= max_ratio) {
            cout << s << " " << fixed << setprecision(8) << ratio << "\n";
        }
    }
    return 0;
}
