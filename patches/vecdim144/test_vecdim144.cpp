// test_vecdim144.cpp -- GPU-vs-CPU reference test for the VECDIM=144 kernel instantiation
// (and regression check for VECDIM=128/160) of G6K-GPU-Tensor's GPUStreamGeneral.
//
// What is tested (per sieving dimension n, synthetic Gaussian database, exact CPU reference):
//   R  : R_send_data/R_launch_kernel/R_receive_data  -> kernel_recompute_len / kernel_recompute_uid
//   B  : B_init + B_send_data/B_launch_kernel/B_receive_data (bgj1) -> kernel_reorder, kernel_bucketing
//   P  : P_send_data/P_launch_kernel/P_receive_data (triple=false and triple=true)
//        -> kernel_triple_sieve<VECDIM,false/true>, kernel_postprocess<VECDIM,false/true>
//        pair/triple sets are compared with a brute-force CPU search that reproduces the kernel's
//        (a-block, b-block) index structure, and every reported length is checked against the exact value.
//
// Build/run: see test_vecdim144.sh (links against cuda/GPUStreamGeneral.o built by `make -C kernel`).
// Usage:     ./test_vecdim144 [n1 n2 ...]      default: 128 132 140 144 150 (n > MAX_SIEVING_DIM are skipped)
// Exit code: number of failed checks (0 = all good).

#include <iostream>
#include <iomanip>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <random>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <functional>
#include <string>

#include "../cuda/GPUStreamGeneral.h"

namespace {

struct TestCtx {
    size_t n;
    size_t N;                 // database size (multiple of 128)
    size_t nr_centers;        // bucket centers for the B test (multiple of 32, <= 256)
    size_t bsize;             // bucket size for the P test (multiple of 128)
    size_t multi_bucket;
    std::vector<Entry> db;
    std::vector<CompressedEntry> cdb;
    std::vector<std::vector<float>> mu_R;    // n x n, row-major: yr[r] = sum_k mu_R[r][k] * x[k]
    std::vector<UidType> uid_coeffs;
    std::vector<std::vector<double>> yr;     // exact yr per db vector (double)
    std::vector<double> len;                 // exact |yr|^2
};

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cout << "    FAIL: " << what << std::endl;
    }
}

void compute_yr(TestCtx& c) {
    const size_t n = c.n;
    c.yr.assign(c.N, std::vector<double>(n, 0.));
    c.len.assign(c.N, 0.);
    for (size_t v = 0; v < c.N; ++v) {
        double l = 0.;
        for (size_t r = 0; r < n; ++r) {
            double s = 0.;
            for (size_t k = 0; k < n; ++k)
                s += double(c.mu_R[r][k]) * double(c.db[v].x[k]);
            c.yr[v][r] = s;
            l += s * s;
        }
        c.len[v] = l;
        c.db[v].len = l;
        c.cdb[v].len = float(l);
    }
}

UidType cpu_uid(const TestCtx& c, size_t v) {
    UidType u = 0;
    for (size_t k = 0; k < c.n; ++k)
        u += UidType(ZT(c.db[v].x[k])) * c.uid_coeffs[k];
    return u;
}

double ip(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.;
    for (size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
    return s;
}

// ------------------------------------------------------------------------------------------
TestCtx make_ctx(size_t n, unsigned seed) {
    TestCtx c;
    c.n = n;
    c.N = 8192;
    c.nr_centers = 512;   // 2 b-blocks of 256 in kernel_bucketing -> exercises the cross-block prefetch
    c.bsize = 4096;       // up to 15 b-blocks per a-block in kernel_triple_sieve
    c.multi_bucket = 4;
    c.db.resize(c.N);
    c.cdb.resize(c.N);

    std::mt19937_64 gen(seed);
    const float scale = 256.f;
    std::normal_distribution<double> gauss(0., scale);
    std::uniform_real_distribution<double> uni(-0.5, 0.5);

    // mu_R: upper triangular, unit-ish diagonal, small off-diagonal part -> |yr|^2 ~ 1
    const float cdiag = float(1. / (std::sqrt(double(n)) * scale));
    c.mu_R.assign(n, std::vector<float>(n, 0.f));
    for (size_t r = 0; r < n; ++r) {
        c.mu_R[r][r] = cdiag;
        for (size_t k = r + 1; k < n; ++k)
            c.mu_R[r][k] = float(0.05 * uni(gen)) * cdiag;
    }
    c.uid_coeffs.resize(n);
    for (size_t k = 0; k < n; ++k) c.uid_coeffs[k] = UidType(gen());

    for (size_t v = 0; v < c.N; ++v) {
        std::fill(c.db[v].x.begin(), c.db[v].x.end(), ZT(0));
        for (size_t k = 0; k < n; ++k) c.db[v].x[k] = ZT(std::lround(gauss(gen)));
        c.db[v].uid = 0;
        c.cdb[v].i = indextype(v);
        c.cdb[v].bucket_center_count = 0;
    }
    return c;
}

// Plant triples for the P test: center = db[0]; members are db[256 .. 256+bsize).
// For 'planted' members b = center - a (+ small noise) with <a, center> > 0.
// The kernel only compares a-rows in block [128*i, 128*i+128) against b-rows below 256*floor(128*i/256),
// so the planted a is put at bucket position 2048+p and its partner b at position p (< 2048).
void plant_triples(TestCtx& c, size_t planted, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::uniform_int_distribution<int> noise(-1, 1);
    const size_t base = 256;
    const size_t a_pos = 2048;
    // make sure <a, center> > 0 in the yr domain: flip a if needed (needs yr -> compute on the fly)
    std::vector<double> yr_c(c.n), yr_a(c.n);
    auto yr_of = [&](const Entry& e, std::vector<double>& out) {
        for (size_t r = 0; r < c.n; ++r) {
            double s = 0.;
            for (size_t k = 0; k < c.n; ++k) s += double(c.mu_R[r][k]) * double(e.x[k]);
            out[r] = s;
        }
    };
    yr_of(c.db[0], yr_c);
    for (size_t p = 0; p < planted; ++p) {
        Entry& a = c.db[base + a_pos + p];
        Entry& b = c.db[base + p];
        yr_of(a, yr_a);
        if (ip(yr_a, yr_c) < 0.)
            for (size_t k = 0; k < c.n; ++k) a.x[k] = ZT(-a.x[k]);
        for (size_t k = 0; k < c.n; ++k)
            b.x[k] = ZT(c.db[0].x[k] - a.x[k] + ZT(noise(gen)));
    }
}

// ------------------------------------------------------------------------------------------
// R test: recompute len + uid on the GPU for db[0..N)
void test_recompute(TestCtx& c, GPUStreamGeneral& gpu) {
    std::cout << "  [R] recompute len/uid for " << c.N << " vectors" << std::endl;
    // scramble the fields the GPU must restore
    for (size_t v = 0; v < c.N; ++v) { c.db[v].len = -1.; c.db[v].uid = 12345; }
    gpu.bind(c.db, c.cdb);
    const size_t chunk = 2048;
    for (size_t s = 0; s < c.N; s += chunk) {
        gpu.R_send_data(s, s + chunk);
        gpu.R_launch_kernel();
        gpu.R_receive_data(false);
    }
    gpu.R_receive_data(true);
    gpu.sync();

    size_t bad_len = 0, bad_uid = 0;
    double max_rel = 0.;
    for (size_t v = 0; v < c.N; ++v) {
        double rel = std::fabs(double(c.db[v].len) - c.len[v]) / std::max(1e-12, c.len[v]);
        max_rel = std::max(max_rel, rel);
        if (rel > 1e-4) ++bad_len;
        if (c.db[v].uid != cpu_uid(c, v)) ++bad_uid;
        c.db[v].len = c.len[v]; // restore exact values for the following tests
    }
    std::cout << "      max rel len error = " << std::scientific << std::setprecision(2) << max_rel
              << std::defaultfloat << ", bad len = " << bad_len << ", bad uid = " << bad_uid << std::endl;
    check(bad_len == 0, "recompute_len mismatch (coordinates beyond 32*floor(VECDIM/32) dropped?)");
    check(bad_uid == 0, "recompute_uid mismatch");
}

// ------------------------------------------------------------------------------------------
// B test: bgj1 bucketing of all N vectors into nr_centers buckets (centers = db[0..nr_centers))
struct BucketStore {
    std::vector<indextype> idx;
    std::vector<iptype> ips;
    std::vector<triple_bucket> buckets;
};

void test_bucketing(TestCtx& c, GPUStreamGeneral& gpu, BucketStore& store) {
    std::cout << "  [B] bgj1 bucketing: " << c.N << " vectors, " << c.nr_centers
              << " centers, multi_bucket=" << c.multi_bucket << std::endl;
    gpu.bind(c.db, c.cdb);
    std::vector<size_t> centers(c.nr_centers);
    for (size_t b = 0; b < c.nr_centers; ++b) centers[b] = b;
    std::vector<double> q; // unused for bgj1
    gpu.B_init(centers, 1234u, q, -1);

    const size_t max_per_bucket = c.N; // generous
    store.idx.assign(c.nr_centers * max_per_bucket, 0);
    store.ips.assign(c.nr_centers * max_per_bucket, __float2half(0.f));
    store.buckets.assign(c.nr_centers, triple_bucket());
    for (size_t b = 0; b < c.nr_centers; ++b) {
        store.buckets[b].indices = store.idx.data() + b * max_per_bucket;
        store.buckets[b].ips = store.ips.data() + b * max_per_bucket;
        store.buckets[b].size = 0;
        store.buckets[b].b_db_index = indextype(b);
        store.buckets[b].b_local_index = indextype(b);
        store.buckets[b].b_len = lentype(c.len[b]);
    }
    const size_t chunk = 4096;
    for (size_t s = 0; s < c.N; s += chunk) {
        gpu.B_send_data(s, s + chunk);
        gpu.B_launch_kernel();
        gpu.B_receive_data(store.buckets, max_per_bucket, false);
    }
    gpu.B_receive_data(store.buckets, max_per_bucket, true);
    gpu.sync();

    // CPU reference: normalized ips with every center
    std::vector<double> cnorm(c.nr_centers);
    for (size_t b = 0; b < c.nr_centers; ++b) cnorm[b] = std::sqrt(c.len[b]);

    size_t total = 0, bad_choice = 0, bad_ipval = 0, bad_sign = 0;
    double worst_ratio = 1.;
    std::vector<double> ips(c.nr_centers);
    std::map<indextype, std::vector<std::pair<size_t, float>>> chosen; // db index -> (center, gpu ip)
    for (size_t b = 0; b < c.nr_centers; ++b)
        for (size_t k = 0; k < store.buckets[b].size; ++k)
            chosen[store.buckets[b].indices[k]].push_back({b, __half2float(store.buckets[b].ips[k])});

    for (auto& kv : chosen) {
        const size_t v = kv.first;
        for (size_t b = 0; b < c.nr_centers; ++b) ips[b] = ip(c.yr[v], c.yr[b]) / cnorm[b];
        std::vector<double> absips(c.nr_centers);
        for (size_t b = 0; b < c.nr_centers; ++b) absips[b] = std::fabs(ips[b]);
        std::vector<double> sorted = absips;
        std::sort(sorted.begin(), sorted.end(), std::greater<double>());
        const double mh_th = sorted[c.multi_bucket - 1];
        for (auto& cb : kv.second) {
            ++total;
            const size_t b = cb.first;
            const double ratio = absips[b] / std::max(1e-9, mh_th);
            worst_ratio = std::min(worst_ratio, ratio);
            if (ratio < 0.97) ++bad_choice;
            if (std::fabs(double(cb.second) - ips[b]) > 0.02) ++bad_ipval;
            if ((cb.second > 0.f) != (ips[b] > 0.) && std::fabs(ips[b]) > 0.01) ++bad_sign;
        }
    }
    std::cout << "      assignments = " << total << " (expected ~" << (c.N - c.nr_centers) * c.multi_bucket + c.nr_centers * (c.multi_bucket - 1)
              << "), worst |ip|/|ip_MH| = " << std::fixed << std::setprecision(4) << worst_ratio << std::defaultfloat
              << ", bad choice = " << bad_choice << ", bad ip value = " << bad_ipval << ", bad sign = " << bad_sign << std::endl;
    check(total >= (c.N - c.nr_centers) * c.multi_bucket, "bucketing produced too few assignments");
    check(bad_choice == 0, "bucketing chose a center that is not among the multi_bucket best (fp16 tol 3%)");
    check(bad_ipval == 0, "bucketing ip value differs from exact ip by > 0.02");
    check(bad_sign == 0, "bucketing ip sign mismatch");
}

// ------------------------------------------------------------------------------------------
// P test: one synthetic bucket (center db[0], members db[256..256+bsize)) with exact ips.
void test_processing(TestCtx& c, GPUStreamGeneral& gpu, bool triple, double lenbound, bool bench) {
    std::cout << "  [P] pair" << (triple ? "+triple" : "") << " sieve kernel, bucket of " << c.bsize
              << " vectors, lenbound = " << std::fixed << std::setprecision(4) << lenbound << std::defaultfloat << std::endl;
    gpu.bind(c.db, c.cdb);
    const size_t base = 256;
    const size_t center = 0;
    const double cn = std::sqrt(c.len[center]);

    std::vector<indextype> idx(c.bsize);
    std::vector<iptype> ips(c.bsize);
    std::vector<double> ipd(c.bsize);
    std::map<indextype, size_t> pos; // db index -> bucket position
    for (size_t k = 0; k < c.bsize; ++k) {
        idx[k] = indextype(base + k);
        ipd[k] = ip(c.yr[base + k], c.yr[center]) / cn;
        ips[k] = __float2half(float(ipd[k]));
        pos[idx[k]] = k;
    }
    triple_bucket bucket;
    bucket.indices = idx.data();
    bucket.ips = ips.data();
    bucket.size = uint32_t(c.bsize);
    bucket.b_db_index = indextype(center);
    bucket.b_local_index = indextype(center);
    bucket.b_len = lentype(c.len[center]);

    queues queue;
    gpu.P_send_data(bucket, float(lenbound), 0.f);
    gpu.P_launch_kernel(0);
    gpu.P_receive_data(queue, false);
    gpu.P_receive_data(queue, true);
    gpu.sync();

    // ---- CPU reference with the kernel's block structure ----
    // a in [0,bsize): a_blk = 128*floor(a/128); b in [0, a_blk - a_blk%256)
    // sign-normalized vectors: a' = sgn(ip_a) * a  (what X_to_Xfloat_negate does; the half ip decides)
    std::vector<double> sgn(c.bsize);
    for (size_t k = 0; k < c.bsize; ++k) sgn[k] = (__half2float(ips[k]) > 0.f) ? 1. : -1.;
    const double eps = 0.02;
    std::map<std::pair<size_t, size_t>, double> pair_def, pair_loose, tri_def, tri_loose;
    std::vector<double> diff(c.n);
    for (size_t a = 0; a < c.bsize; ++a) {
        const size_t a_blk = (a / 128) * 128;
        const size_t b_end = a_blk - (a_blk % 256);
        for (size_t b = 0; b < b_end; ++b) {
            double lp = 0., lt = 0.;
            for (size_t k = 0; k < c.n; ++k) {
                const double ya = sgn[a] * c.yr[base + a][k];
                const double yb = sgn[b] * c.yr[base + b][k];
                const double dp = ya - yb;
                lp += dp * dp;
                if (triple) { const double dt = c.yr[center][k] - ya - yb; lt += dt * dt; }
            }
            if (lp < lenbound * (1. + eps)) { pair_loose[{a, b}] = lp; if (lp < lenbound * (1. - eps)) pair_def[{a, b}] = lp; }
            if (triple && lt < lenbound * (1. + eps)) { tri_loose[{a, b}] = lt; if (lt < lenbound * (1. - eps)) tri_def[{a, b}] = lt; }
        }
    }

    // ---- compare ----
    size_t gpu_pairs = queue.sieve_pairs.size(), gpu_tris = queue.sieve_triples.size();
    size_t bad_idx = 0, not_in_loose = 0, bad_len = 0, dup = 0;
    double max_len_err = 0.;
    std::set<std::pair<size_t, size_t>> seen_pairs, seen_tris;
    for (auto& p : queue.sieve_pairs) {
        auto i1 = pos.find(p.v[0]), i2 = pos.find(p.v[1]);
        if (i1 == pos.end() || i2 == pos.end()) { ++bad_idx; continue; }
        size_t a = std::max(i1->second, i2->second), b = std::min(i1->second, i2->second);
        if (!seen_pairs.insert({a, b}).second) ++dup;
        auto it = pair_loose.find({a, b});
        if (it == pair_loose.end()) { ++not_in_loose; continue; }
        // sign convention: p.sign==1 <=> a' - b' (same original sign), 0 <=> a' + b'
        const bool same = (sgn[a] == sgn[b]);
        if ((p.sign != 0) != same) ++bad_idx;
        const double err = std::fabs(double(p.len) - it->second) / std::max(1e-9, it->second);
        max_len_err = std::max(max_len_err, err);
        if (err > 1e-3) ++bad_len;
    }
    for (auto& t : queue.sieve_triples) {
        if (t.v[0] != indextype(center)) { ++bad_idx; continue; }
        auto i1 = pos.find(t.v[1]), i2 = pos.find(t.v[2]);
        if (i1 == pos.end() || i2 == pos.end()) { ++bad_idx; continue; }
        size_t a = std::max(i1->second, i2->second), b = std::min(i1->second, i2->second);
        if (!seen_tris.insert({a, b}).second) ++dup;
        auto it = tri_loose.find({a, b});
        if (it == tri_loose.end()) { ++not_in_loose; continue; }
        const double err = std::fabs(double(t.len) - it->second) / std::max(1e-9, it->second);
        max_len_err = std::max(max_len_err, err);
        if (err > 1e-3) ++bad_len;
    }
    size_t missing = 0;
    for (auto& kv : pair_def) if (!seen_pairs.count(kv.first)) ++missing;
    for (auto& kv : tri_def) if (!seen_tris.count(kv.first)) ++missing;

    std::cout << "      gpu pairs = " << gpu_pairs << " (cpu definite " << pair_def.size() << ", loose " << pair_loose.size() << ")";
    if (triple) std::cout << ", gpu triples = " << gpu_tris << " (cpu definite " << tri_def.size() << ", loose " << tri_loose.size() << ")";
    std::cout << std::endl;
    std::cout << "      missing definite = " << missing << ", not in loose set (garbage) = " << not_in_loose
              << ", bad index/sign = " << bad_idx << ", duplicates = " << dup
              << ", max rel len error = " << std::scientific << std::setprecision(2) << max_len_err << std::defaultfloat << std::endl;
    check(missing == 0, "GPU missed candidates that are clearly below lenbound");
    check(not_in_loose == 0, "GPU reported garbage candidates (not below lenbound*(1+eps))");
    check(bad_idx == 0, "GPU reported invalid indices / wrong sign encoding");
    check(dup == 0, "GPU reported duplicate candidates");
    check(bad_len == 0, "postprocess length differs from exact length by > 1e-3 (dropped coordinates?)");
    if (triple) check(gpu_tris > 0 && tri_def.size() > 0, "no triples found although triples were planted");
    check(pair_def.size() > 0, "CPU reference found no pairs; lenbound too small for this n");

    if (bench) {
        const int reps = 20;
        gpu.sync();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            queues q;
            gpu.P_send_data(bucket, float(lenbound), 0.f);
            gpu.P_launch_kernel(0);
            gpu.P_receive_data(q, false);
            gpu.P_receive_data(q, true);
        }
        gpu.sync();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
        std::cout << "      P pipeline (send+kernel+receive, incl. host memcpy) = " << std::fixed << std::setprecision(3)
                  << ms << " ms/bucket" << std::defaultfloat << std::endl;
    }
}

int run_dim(size_t n, bool bench) {
    const int fail_before = g_failures;
    const int vecdim = n_to_vecdim(uint32_t(n));
    std::cout << "=== n = " << n << "  (VECDIM = " << vecdim << ", MAX_SIEVING_DIM = " << MAX_SIEVING_DIM << ") ===" << std::endl;
    if (n > MAX_SIEVING_DIM) { std::cout << "  skipped: n > MAX_SIEVING_DIM" << std::endl; return 0; }

    TestCtx c = make_ctx(n, unsigned(1000 + n));
    plant_triples(c, 24, unsigned(77 + n));
    compute_yr(c);

    // lenbound so that random pairs pass with prob ~5e-5 (<a,b> ~ N(0,1/n), |a-b|^2 = 2-2<a,b>)
    const double lenbound = 2. - 2. * 3.9 / std::sqrt(double(n));

    const int device = 0;
    const size_t max_nr_buckets = 1024;
    global_dev_ptrs ptrs_pair, ptrs_tri;
    GPUStreamGeneral* gpu_pair = new GPUStreamGeneral(device, n, "bgj1", false, c.multi_bucket, max_nr_buckets, true, c.db, c.cdb, 0);
    gpu_pair->malloc(ptrs_pair);
    GPUStreamGeneral* gpu_tri = new GPUStreamGeneral(device, n, "bgj1", true, c.multi_bucket, max_nr_buckets, true, c.db, c.cdb, 0);
    gpu_tri->malloc(ptrs_tri);
    for (GPUStreamGeneral* g : {gpu_pair, gpu_tri}) {
        g->bind(c.db, c.cdb);
        g->global_init(c.mu_R, c.uid_coeffs);
    }

    test_recompute(c, *gpu_pair);
    BucketStore store;
    test_bucketing(c, *gpu_pair, store);
    // B_init on the triple stream too (its dev_B_float is needed by kernel_postprocess<..,true>)
    {
        std::vector<size_t> centers(c.nr_centers);
        for (size_t b = 0; b < c.nr_centers; ++b) centers[b] = b;
        std::vector<double> q;
        gpu_tri->B_init(centers, 1234u, q, -1);
    }
    test_processing(c, *gpu_pair, false, lenbound, bench);
    test_processing(c, *gpu_tri, true, lenbound, bench);

    for (GPUStreamGeneral* g : {gpu_pair, gpu_tri}) { g->bind(c.db, c.cdb); g->free(); delete g; }
    const int f = g_failures - fail_before;
    std::cout << "  => n = " << n << ": " << (f == 0 ? "PASS" : "FAIL") << " (" << f << " failed checks)" << std::endl;
    return f;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<size_t> dims;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") bench = true;
        else dims.push_back(size_t(std::atoi(argv[i])));
    }
    if (dims.empty()) dims = {128, 132, 140, 144, 150};
    for (size_t n : dims) run_dim(n, bench);
    std::cout << "TOTAL failed checks: " << g_failures << std::endl;
    return g_failures;
}
