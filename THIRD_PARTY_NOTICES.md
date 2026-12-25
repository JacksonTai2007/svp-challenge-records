# Third-party notices

| component | role here | license | source |
|---|---|---|---|
| G6K-GPU-Tensor (L. Ducas, M. Stevens, W. van Woerden) | the GPU sieve engine; our changes shipped as diffs in `patches/` (branch `python3`, commit `b974e22173ff928633777578e31f9074330ec4e4`) | no LICENSE file in the upstream repository (a fork of fplll/g6k, GPL-2.0); we redistribute no upstream files | https://github.com/WvanWoerden/G6K-GPU-Tensor |
| G6K, "The General Sieve Kernel" (fplll team) | base of G6K-GPU-Tensor | GPL-2.0 | https://github.com/fplll/g6k |
| fplll | LLL/BKZ library | LGPL-2.1-or-later | https://github.com/fplll/fplll |
| fpylll 0.6.4 | Python bindings used by the solver scripts | GPL-2.0-or-later | https://github.com/fplll/fpylll |
| NTL 9.3.0 (V. Shoup) | official challenge generator and our seed prescanner | GPL (NTL moved to LGPL only in 10.0.0) | https://libntl.org |
| parallel-hashmap | used by G6K-GPU-Tensor | Apache-2.0 | https://github.com/greg7mdp/parallel-hashmap |
| wstunnel v11.1.0 | ssh-over-WebSocket tunnel (downloaded at bootstrap, not vendored) | BSD-3-Clause | https://github.com/erebe/wstunnel |
| cloudflared | quick tunnel (downloaded at bootstrap, not vendored) | Apache-2.0 | https://github.com/cloudflare/cloudflared |
| SVP Challenge (TU Darmstadt) | the benchmark, generator and Hall of Fame | site terms | https://www.latticechallenge.org/svp-challenge/ |

Papers: M. R. Albrecht, L. Ducas, G. Herold, E. Kirshanova, E. W. Postlethwaite, M. Stevens, "The General Sieve Kernel and New Records in Lattice Reduction", Eurocrypt 2019.
L. Ducas, M. Stevens, W. van Woerden, "Advanced Lattice Sieving on GPUs, with Tensor Cores", Eurocrypt 2021.
