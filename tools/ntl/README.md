# tools/ntl

`svp_scan_small_p.cpp` is our seed prescanner (STRATEGY.md §2): it reproduces only the determinant prime of each challenge basis and ranks seeds by how small it is.

The official basis generator (`generate_random.cpp` + `tools.h`) is distributed by the SVP Challenge site and is not copied here. It must be compiled against **NTL 9.3.0** because the published bases depend on NTL's pre-9.4 pseudo-random generator; a modern NTL produces different matrices for the same seed. Our build (`svp_gen_ntl930`) was validated element for element (19,600 of 19,600 entries) against the official dimension-140, seed-0 example before use; `tools/fetch_lattice.py --verify-official-140` repeats that check against the online generator.
