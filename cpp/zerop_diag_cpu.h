#pragma once

#include "zerop_diag_index.h"
#include "zerop_feat55.h"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace zerop_diag_cpu {

struct Options {
    int diag_d = 512, diag_bits = 1, diag_w = 8, diag_tstride = 3, qstride = 2;
    int diag_null_n = 10000, top2 = 32;
    uint64_t diag_seed = 20261204;
    float tau = 2.5f;
    bool ternary = false, empirical = false, reverse = false, confidence = false;
    // Hamming kernel for target windows: 0 auto (AVX-512 VPOPCNTDQ when the running CPU has it,
    // else AVX2 when compiled, else scalar), 1 scalar, 2 AVX2, 3 AVX-512 VPOPCNTDQ.
    int popcount = 0;
    // Engine scheduling. Neither changes results.
    //   target_parallel: -1 auto (when queries < 2 x threads), 0 query-parallel, 1 target-parallel.
    //   null_reuse: score empirical-null targets from hits recorded during the null pass.
    int target_parallel = -1;
    bool null_reuse = true;
    std::string diag_load_index, diag_null_list;
};

// Work counters and per-phase seconds. Query-parallel runs sum thread-seconds over
// queries; target-parallel runs add wall seconds of each phase.
struct Stats {
    bool target_parallel = false;
    int threads = 1;
    double project_s = 0, null_s = 0, weights_s = 0, score_s = 0, rank_s = 0;
    uint64_t queries = 0, scanned = 0, replayed = 0, records = 0, record_fallbacks = 0;
    void add(const Stats& o) {
        project_s += o.project_s; null_s += o.null_s; weights_s += o.weights_s;
        score_s += o.score_s; rank_s += o.rank_s;
        queries += o.queries; scanned += o.scanned; replayed += o.replayed;
        records += o.records; record_fallbacks += o.record_fallbacks;
    }
};

inline double wall_seconds() {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// An exception cannot leave an OpenMP structured block.
class WorkerError {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::exception_ptr error;
public:
    template<class Fn>
    void run(Fn&& fn) {
        if (failed.load(std::memory_order_relaxed)) return;
        try { fn(); }
        catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    }
    void rethrow() const { if (error) std::rethrow_exception(error); }
};

class Projector {
    struct Mask { __m256i value; };
    std::vector<Mask> masks;
    int w, d;
    float inv_norm;
public:
    explicit Projector(const Options& opt)
        : masks(size_t(opt.diag_w) * 55 * (opt.diag_d / 8)), w(opt.diag_w), d(opt.diag_d),
          inv_norm(1.0f / std::sqrt(float(w * d))) {
        const auto signs = diag_make_sign_bits(opt.diag_seed, d);
        for (size_t block = 0; block < masks.size(); ++block) {
            const uint32_t bits = signs[block / 4] >> (8 * (block % 4));
            int32_t lanes[8];
            for (int i = 0; i < 8; ++i)
                lanes[i] = (bits & (1u << i)) ? INT32_MIN : 0;
            masks[block].value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes));
        }
    }

    void project(zerop_feat55::Rows rows, int length, int start, bool reverse,
                 const uint8_t* confidence, uint8_t* positive, uint8_t* negative) const {
        __m256 sums[64];
        const int blocks = d / 8;
        for (int b = 0; b < blocks; ++b) sums[b] = _mm256_setzero_ps();
        for (int r = 0; r < w && start + r < length; ++r) {
            const int pos = reverse ? length - 1 - start - r : start + r;
            for (int f = 0; f < 55; ++f) {
                float x = (int(rows.features[pos * 55 + f]) - 90) * rows.scales[pos];
                if (confidence && confidence[pos] != 255)
                    x *= confidence[pos] * (1.0f / 255.0f);
                const __m256 value = _mm256_set1_ps(x * inv_norm);
                const auto* mask = masks.data() + (r * 55 + f) * blocks;
                for (int b = 0; b < blocks; ++b)
                    sums[b] = _mm256_add_ps(sums[b], _mm256_xor_ps(value, _mm256_castsi256_ps(mask[b].value)));
            }
        }
        if (!negative) {
            for (int b = 0; b < blocks; ++b)
                positive[b] = uint8_t(_mm256_movemask_ps(_mm256_cmp_ps(sums[b], _mm256_setzero_ps(), _CMP_GE_OQ)));
            return;
        }
        float values[512];
        for (int b = 0; b < blocks; ++b) _mm256_storeu_ps(values + 8 * b, sums[b]);
        double sum2 = 0;
        for (int i = 0; i < d; ++i) sum2 += double(values[i]) * values[i];
        const double threshold = 0.6120 * std::sqrt(sum2 / d);
        for (int b = 0; b < blocks; ++b) {
            unsigned p = 0, n = 0;
            for (int i = 0; i < 8; ++i) {
                p |= unsigned(values[8 * b + i] > threshold) << i;
                n |= unsigned(values[8 * b + i] < -threshold) << i;
            }
            positive[b] = uint8_t(p);
            negative[b] = uint8_t(n);
        }
    }
};

inline int bit(const uint8_t* row, int col) {
    return (row[col / 8] >> (col % 8)) & 1;
}

inline uint64_t word(const uint8_t* row) {
    uint64_t x;
    std::memcpy(&x, row, sizeof(x));
    return x;
}

template<class DB>
void build(const DB& db, const Options& opt, const std::string& path) {
    if (db.hdr->dim != 55) throw std::runtime_error("diag requires 55D features");
    const auto ids = diag_select_null_domains(db, opt);
    if (ids.empty()) throw std::runtime_error("diag requires alignable targets");
    // The CPU engine never applies confidence to diag Stage-1, so it only writes DIAGIDX1.
    const bool coordinate = db.compact_features;
    const uint32_t version = diag_index_version(false, coordinate);
    const auto stamps = diag_db_stamps(db, coordinate);
    DiagIndexHeader h{};
    std::memcpy(h.magic, "DIAGIDX1", 8);
    h.version = version;
    h.header_bytes = sizeof(h);
    h.d = opt.diag_d;
    h.bits = 1;
    h.w = opt.diag_w;
    h.stride = opt.diag_tstride;
    h.seed = opt.diag_seed;
    h.null_n = opt.diag_null_n;
    h.null_blocks = DIAG_NULL_BLOCKS;
    h.targets = db.hdr->n_doms;
    h.alignable = db.hdr->n_alignable;
    h.null_targets = ids.size();
    h.boot_identity = diag_boot_identity();
    auto files = diag_db_files(db, coordinate);
    struct stat destination{};
    const bool exists = ::stat(path.c_str(), &destination) == 0;
    for (size_t i = 0; i < files.size(); ++i) {
        if (!files[i]) continue;
        h.db_stamp[i] = stamps[i];
        if (exists && stamps[i].dev == uint64_t(destination.st_dev) &&
            stamps[i].ino == uint64_t(destination.st_ino))
            throw std::runtime_error("DIAGIDX1 output aliases a target DB sidecar");
        h.db_checksum[i] = diag_checksum(files[i]->data, files[i]->size);
    }
    std::vector<DiagIndexTarget> meta(h.targets);
    for (size_t i = 0; i < meta.size(); ++i) {
        meta[i] = diag_index_target(db.doms[i], opt, h.windows, h.chunks);
        h.windows += meta[i].nwin;
        h.chunks += (meta[i].nwin + 15u) / 16u;
    }
    for (auto id : ids) h.null_windows += meta[id].nwin;
    diag_index_layout(h);
    h.checksum = diag_checksum(&h, offsetof(DiagIndexHeader, checksum));
    AtomicFileDraft draft(path);
    if (h.bytes > uint64_t(INT64_MAX) || ::ftruncate(draft.fd, off_t(h.bytes)) != 0)
        throw std::runtime_error("failed sizing DIAGIDX1");
    draft.write(&h, sizeof(h), 0);
    draft.write(meta.data(), meta.size() * sizeof(meta[0]), h.offsets[DI_META]);
    draft.write(ids.data(), ids.size() * sizeof(ids[0]), h.offsets[DI_NULL_IDS]);
    const size_t width = h.d / 8;
    const Projector projector(opt);
    WorkerError error;
    #pragma omp parallel
    {
        zerop_feat55::RowBuffer scratch;
        std::vector<uint8_t> codes;
        #pragma omp for schedule(dynamic, 8)
        for (size_t i = 0; i < meta.size(); ++i) {
            const auto& t = meta[i];
            if (!t.nwin) continue;
            error.run([&] {
                const auto rows = scratch.get(db, uint32_t(i));
                codes.resize(t.nwin * width);
                for (uint32_t j = 0; j < t.nwin; ++j)
                    projector.project(rows, t.length, j * h.stride, false, nullptr,
                                      codes.data() + j * width, nullptr);
                draft.write(codes.data(), codes.size(), h.offsets[DI_CODES] + t.window * width);
            });
        }
    }
    error.rethrow();

    decltype(db.f_meta) output;
    if (!output.open_map(draft.temp)) throw std::runtime_error("cannot map DIAGIDX1 during build");
    const auto* codes = output.data + h.offsets[DI_CODES];
    // Transpose sampled signs. The covariance of two ±1 columns follows from
    // their Hamming distance, so all sufficient statistics are exact integers.
    const size_t blocks = (h.null_windows + 63) / 64;
    std::vector<uint64_t> columns(h.d * blocks);
    size_t row = 0;
    for (auto id : ids) {
        const auto& t = meta[id];
        for (uint32_t j = 0; j < t.nwin; ++j, ++row) {
            const uint8_t* code = codes + (t.window + j) * width;
            for (uint32_t k = 0; k < h.d; ++k)
                columns[k * blocks + row / 64] |= uint64_t(bit(code, k)) << (row % 64);
        }
    }
    std::vector<double> mean(h.d), cov(h.d * h.d);
    const double inv = 1.0 / h.null_windows;
    for (uint32_t i = 0; i < h.d; ++i) {
        size_t count = 0;
        for (size_t k = 0; k < blocks; ++k) count += __builtin_popcountll(columns[i * blocks + k]);
        mean[i] = (2.0 * count - h.null_windows) * inv;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (uint32_t i = 0; i < h.d; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            size_t count = 0;
            for (size_t k = 0; k < blocks; ++k)
                count += __builtin_popcountll(columns[i * blocks + k] ^ columns[j * blocks + k]);
            cov[i * h.d + j] = cov[j * h.d + i] = (h.null_windows - 2.0 * count) * inv - mean[i] * mean[j];
        }
    }
    draft.write(mean.data(), mean.size() * sizeof(double), h.offsets[DI_MEAN]);
    draft.write(cov.data(), cov.size() * sizeof(double), h.offsets[DI_COV]);
    for (uint64_t pos = sizeof(h), checksum_pos = h.offsets[DI_CHECKSUMS];
         pos < h.offsets[DI_CHECKSUMS]; pos += DIAG_INDEX_BLOCK, checksum_pos += sizeof(uint64_t)) {
        const auto sum = diag_checksum(output.data + pos, std::min(DIAG_INDEX_BLOCK, h.offsets[DI_CHECKSUMS] - pos));
        draft.write(&sum, sizeof(sum), checksum_pos);
    }
    const auto after = diag_db_stamps(db, coordinate);
    if (std::memcmp(stamps.data(), after.data(), sizeof(stamps)) != 0)
        throw std::runtime_error("target DB changed while building DIAGIDX1");
    draft.publish();
    std::cerr << "DIAGIDX1 published " << h.targets << " targets, " << h.windows << " windows, " << h.bytes << " bytes\n";
}

// ---------------------------------------------------------------------------
// Query planes and weights
//
// A query level compares all B = D bits of every code. The positive plane is the 1-bit code;
// for ternary queries the active plane (positive | negative) masks the mismatch,
// (t ^ p) & a == (p & ~t) | (n & t).
struct Query {
    std::vector<uint8_t> positive, active;  // rows x B/8
    std::vector<float> weights;              // rows x (B + 1), valid below cutoff
    std::vector<int32_t> iweights;           // rows x (B + 1) fixed-point bin increments, 0 at h >= cutoff
    std::vector<int> cutoff, bound, active_bits;
    std::vector<int32_t> row_wmax;
    std::vector<uint64_t> histogram;         // rows x (B + 1) null counts, exact below bound (64-bit: no wrap)
    std::vector<uint8_t> confidence;
    int length = 0, qstride = 2;
    int32_t wmax = 0;
    size_t rows() const { return cutoff.size(); }
};

inline double inverse_tail(double p) {
    // The cutoffs only need a normal inverse on the nonnegative half.
    double lo = 0.0, hi = 10.0;
    for (int i = 0; i < 48; ++i) {
        const double mid = (lo + hi) * 0.5;
        if (0.5 * std::erfc(mid / std::sqrt(2.0)) > p) lo = mid;
        else hi = mid;
    }
    return (lo + hi) * 0.5;
}

// Empirical weights depend on the null counts only through the mid-p value
// (greater + equal/2 + 1/2) / (N + 1) = k / (2 (N + 1)) with k = 2 greater + equal + 1.
// Both expressions are exact in double, so a table over k reproduces the per-row bisection
// bit for bit. k >= limit means pval >= tail, where the weight loop stops.
struct WeightTable {
    std::vector<float> weight;
    uint64_t limit = 0, null_windows = 0;
    void build(uint64_t n, float tau) {
        null_windows = n;
        const double tail = 0.5 * std::erfc(double(tau) / std::sqrt(2.0));
        const auto pval = [&](uint64_t k) { return (0.5 * double(k)) / (double(n) + 1.0); };
        uint64_t lo = 1, hi = 2 * n + 2;  // pval(hi) > 1 >= tail
        while (lo < hi) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (pval(mid) >= tail) hi = mid;
            else lo = mid + 1;
        }
        limit = lo;
        weight.assign(limit, 0.0f);
        #pragma omp parallel for schedule(dynamic, 64)
        for (int64_t k = 1; k < int64_t(limit); ++k)
            weight[k] = float(std::lrint((inverse_tail(pval(uint64_t(k))) - tau) * 256.0));
    }
};

// ---------------------------------------------------------------------------
// Hamming kernels. Each calls hit(row, window, distance) for every pair whose distance is
// below cut[row]. Bins and histograms take integer additions, so the visiting order never
// changes a result.
enum class Kernel { scalar, avx2, avx512 };

template<int B, bool Ternary>
inline int distance(const uint8_t* p, const uint8_t* a, const uint8_t* t) {
    int h = 0;
    for (int k = 0; k < B / 8; k += 8) {
        uint64_t x = word(p + k) ^ word(t + k);
        if constexpr (Ternary) x &= word(a + k);
        h += __builtin_popcountll(x);
    }
    return h;
}

template<int B, int Stride, bool Ternary, class Hit>
void hits_scalar(const uint8_t* P, const uint8_t* A, const int* cut, size_t rows,
                 uint32_t nwin, const uint8_t* targets, Hit&& hit) {
    constexpr int width = B / 8;
    for (size_t i = 0; i < rows; ++i) {
        const int c = cut[i];
        if (!c) continue;
        const uint8_t* p = P + i * width;
        const uint8_t* a = Ternary ? A + i * width : nullptr;
        const uint8_t* t = targets;
        for (uint32_t j = 0; j < nwin; ++j, t += Stride) {
            const int h = distance<B, Ternary>(p, a, t);
            if (h < c) hit(i, j, h);
        }
    }
}

#if defined(__AVX2__)
constexpr bool avx2_compiled = true;

// Byte-wise popcount by nibble lookup (vpshufb).
inline __m256i popcount_bytes(__m256i x) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                         0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, low)),
                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
}

// Mismatches of one target window as four qword partial sums (each <= 128 for B <= 512).
template<int B, bool Ternary>
inline __m256i window_sad(const __m256i* p, const __m256i* a, const __m256i* t) {
    __m256i counts = _mm256_setzero_si256();
    for (int k = 0; k < B / 256; ++k) {
        __m256i x = _mm256_xor_si256(t[k], p[k]);
        if constexpr (Ternary) x = _mm256_and_si256(x, a[k]);
        counts = _mm256_add_epi8(counts, popcount_bytes(x));
    }
    return _mm256_sad_epu8(counts, _mm256_setzero_si256());
}

// Packs four windows' partials into 16-bit fields (field l = window l) and sums the four
// qword lanes; every qword then holds all four totals. Fields stay below 2^16 (<= 512).
// Shifts and adds keep the reduction off the shuffle port that the popcount already loads.
inline __m256i pack_totals(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    __m256i v = _mm256_or_si256(_mm256_or_si256(s0, _mm256_slli_epi64(s1, 16)),
                                _mm256_or_si256(_mm256_slli_epi64(s2, 32), _mm256_slli_epi64(s3, 48)));
    v = _mm256_add_epi64(v, _mm256_permute4x64_epi64(v, 0x4E));
    return _mm256_add_epi64(v, _mm256_shuffle_epi32(v, 0x4E));
}

// R query rows share each group of four target windows (B = 256 or 512).
template<int B, int Stride, bool Ternary, int R, class Hit>
void hits_avx2(const uint8_t* P, const uint8_t* A, const int* cut, size_t rows,
               uint32_t nwin, const uint8_t* targets, Hit&& hit) {
    static_assert(B % 256 == 0, "AVX2 window kernel needs whole 256-bit words");
    constexpr int width = B / 8, words = B / 256;
    for (size_t i = 0; i < rows; i += R) {
        const int nr = int(std::min<size_t>(R, rows - i));
        int c[R];
        bool any = false;
        for (int r = 0; r < R; ++r) {
            c[r] = r < nr ? cut[i + r] : 0;
            any |= c[r] > 0;
        }
        if (!any) continue;
        __m256i p[R][words], a[R][words], limit[R];
        for (int r = 0; r < R; ++r) {
            limit[r] = _mm256_set1_epi16(int16_t(c[r]));
            for (int k = 0; k < words; ++k) {
                if (r < nr) {
                    p[r][k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(P + (i + r) * width + 32 * k));
                    a[r][k] = Ternary ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + (i + r) * width + 32 * k))
                                      : _mm256_setzero_si256();
                } else {
                    p[r][k] = a[r][k] = _mm256_setzero_si256();
                }
            }
        }
        for (uint32_t j = 0; j < nwin; j += 4) {
            const uint32_t lanes = std::min<uint32_t>(4u, nwin - j);
            const int valid = 0x55 & ((1 << (2 * lanes)) - 1);
            const uint8_t* t = targets + size_t(j) * Stride;
            __m256i tv[4][words];
            for (uint32_t l = 0; l < 4; ++l)
                for (int k = 0; k < words; ++k)
                    tv[l][k] = l < lanes ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + l * Stride + 32 * k))
                                         : _mm256_setzero_si256();
            for (int r = 0; r < R; ++r) {
                const __m256i v = pack_totals(window_sad<B, Ternary>(p[r], a[r], tv[0]),
                                              window_sad<B, Ternary>(p[r], a[r], tv[1]),
                                              window_sad<B, Ternary>(p[r], a[r], tv[2]),
                                              window_sad<B, Ternary>(p[r], a[r], tv[3]));
                int mask = _mm256_movemask_epi8(_mm256_cmpgt_epi16(limit[r], v)) & valid;
                if (!mask) continue;
                const uint64_t totals = uint64_t(_mm_cvtsi128_si64(_mm256_castsi256_si128(v)));
                for (; mask; mask &= mask - 1) {
                    const int l = __builtin_ctz(unsigned(mask)) >> 1;
                    hit(i + r, j + l, int((totals >> (16 * l)) & 0xFFFF));
                }
            }
        }
    }
}

// B = 128: two target windows per register (windows j, j+1 in the low/high lanes).
template<int Stride, bool Ternary, class Hit>
void hits_avx2_128(const uint8_t* P, const uint8_t* A, const int* cut, size_t rows,
                   uint32_t nwin, const uint8_t* targets, Hit&& hit) {
    const auto load = [](const uint8_t* lo, const uint8_t* hi) {
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lo))),
                                       _mm_loadu_si128(reinterpret_cast<const __m128i*>(hi)), 1);
    };
    const uint32_t full = nwin & ~3u;
    for (size_t i = 0; i < rows; i += 2) {
        const int pair = i + 1 < rows ? 2 : 1;
        const int c[2] = {cut[i], pair == 2 ? cut[i + 1] : 0};
        if (!c[0] && !c[1]) continue;
        __m256i p[2], a[2], limit[2];
        for (int r = 0; r < 2; ++r) {
            limit[r] = _mm256_set1_epi64x(c[r]);
            if (r < pair) {
                p[r] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P + (i + r) * 16)));
                a[r] = Ternary ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(A + (i + r) * 16)))
                               : _mm256_setzero_si256();
            } else {
                p[r] = a[r] = _mm256_setzero_si256();
            }
        }
        for (uint32_t j = 0; j < full; j += 4) {
            const uint8_t* t = targets + size_t(j) * Stride;
            const __m256i x01 = load(t, t + Stride), x23 = load(t + 2 * Stride, t + 3 * Stride);
            for (int r = 0; r < pair; ++r) {
                __m256i y01 = _mm256_xor_si256(x01, p[r]), y23 = _mm256_xor_si256(x23, p[r]);
                if constexpr (Ternary) { y01 = _mm256_and_si256(y01, a[r]); y23 = _mm256_and_si256(y23, a[r]); }
                const __m256i s01 = _mm256_sad_epu8(popcount_bytes(y01), _mm256_setzero_si256());
                const __m256i s23 = _mm256_sad_epu8(popcount_bytes(y23), _mm256_setzero_si256());
                // Qwords: window j, j+2, j+1, j+3.
                const __m256i s = _mm256_add_epi64(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
                int mask = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit[r], s)));
                if (!mask) continue;
                alignas(32) uint64_t totals[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(totals), s);
                static constexpr int lane_window[4] = {0, 2, 1, 3};
                for (; mask; mask &= mask - 1) {
                    const int b = __builtin_ctz(unsigned(mask));
                    hit(i + r, j + lane_window[b], int(totals[b]));
                }
            }
        }
        if (full < nwin)
            for (int r = 0; r < pair; ++r)
                hits_scalar<128, Stride, Ternary>(P + (i + r) * 16, Ternary ? A + (i + r) * 16 : nullptr, c + r, 1, nwin - full,
                                                  targets + size_t(full) * Stride,
                                                  [&](size_t, uint32_t j, int h) { hit(i + r, full + j, h); });
    }
}
#else
constexpr bool avx2_compiled = false;
#endif

// AVX-512 VPOPCNTDQ kernel. It is compiled with a function target attribute, so the rest of
// this header (and the default -march=broadwell build) stays AVX2-only, and it runs only after
// a runtime CPUID check (cpu_has_avx512_vpopcntdq). Portable builds therefore use VPOPCNTDQ on
// Ice Lake / Sapphire Rapids / Zen 4 and never execute AVX-512 on AVX2-only CPUs. The no-AVX2
// fallback build (diag_noavx2_probe) stays scalar-only.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && defined(__AVX2__)
#define ZEROP_DIAG_AVX512_DISPATCH 1
#define ZEROP_DIAG_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vpopcntdq")))
constexpr bool avx512_compiled = true;
constexpr const char* avx512_popcount_name = "avx512_vpopcntdq";

inline bool cpu_has_avx512_vpopcntdq() {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vpopcntdq");
    }();
    return ok;
}

ZEROP_DIAG_AVX512_TARGET inline __m512i popcount_qwords(__m512i x) { return _mm512_popcnt_epi64(x); }

template<int Stride>
ZEROP_DIAG_AVX512_TARGET inline __m512i load256x2(const uint8_t* lo, const uint8_t* hi) {
    if constexpr (Stride == 32) { (void)hi; return _mm512_loadu_si512(lo); }
    else return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo))),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi)), 1);
}

template<bool Ternary>
ZEROP_DIAG_AVX512_TARGET inline __m512i masked_popcount(__m512i t, __m512i p, __m512i a) {
    // (t ^ p) & a as one ternary-logic op (truth table 0x28).
    return popcount_qwords(Ternary ? _mm512_ternarylogic_epi64(t, p, a, 0x28) : _mm512_xor_si512(t, p));
}

// Four target windows per step for B = 256 (two windows per register) or 512 (one).
template<int B, int Stride, bool Ternary, int R, class Hit>
ZEROP_DIAG_AVX512_TARGET void hits_avx512(const uint8_t* P, const uint8_t* A, const int* cut, size_t rows,
                 uint32_t nwin, const uint8_t* targets, Hit&& hit) {
    static_assert(B == 256 || B == 512, "AVX-512 kernel covers B = 256 and 512");
    constexpr int width = B / 8;
    const uint32_t full = nwin & ~3u;
    // Bit b of the B = 256 compare mask belongs to window lane_window[b].
    static constexpr int lane_window[4] = {0, 2, 1, 3};
    for (size_t i = 0; i < rows; i += R) {
        const int nr = int(std::min<size_t>(R, rows - i));
        int c[R];
        bool any = false;
        for (int r = 0; r < R; ++r) {
            c[r] = r < nr ? cut[i + r] : 0;
            any |= c[r] > 0;
        }
        if (!any) continue;
        __m512i p[R], a[R], limit[R];
        for (int r = 0; r < R; ++r) {
            limit[r] = _mm512_set1_epi64(c[r]);
            if (r >= nr) { p[r] = a[r] = _mm512_setzero_si512(); continue; }
            if constexpr (B == 256) {
                p[r] = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(P + (i + r) * width)));
                a[r] = Ternary ? _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(A + (i + r) * width)))
                               : _mm512_setzero_si512();
            } else {
                p[r] = _mm512_loadu_si512(P + (i + r) * width);
                a[r] = Ternary ? _mm512_loadu_si512(A + (i + r) * width) : _mm512_setzero_si512();
            }
        }
        for (uint32_t j = 0; j < full; j += 4) {
            const uint8_t* t = targets + size_t(j) * Stride;
            if constexpr (B == 256) {
                const __m512i t01 = load256x2<Stride>(t, t + Stride), t23 = load256x2<Stride>(t + 2 * Stride, t + 3 * Stride);
                for (int r = 0; r < nr; ++r) {
                    const __m512i x = masked_popcount<Ternary>(t01, p[r], a[r]);
                    const __m512i y = masked_popcount<Ternary>(t23, p[r], a[r]);
                    const __m512i s = _mm512_add_epi64(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y));
                    const __m512i u = _mm512_add_epi64(_mm512_shuffle_i64x2(s, s, _MM_SHUFFLE(2, 0, 2, 0)),
                                                       _mm512_shuffle_i64x2(s, s, _MM_SHUFFLE(3, 1, 3, 1)));
                    unsigned mask = _mm512_cmplt_epi64_mask(u, limit[r]) & 0xFu;
                    if (!mask) continue;
                    alignas(64) uint64_t totals[8];
                    _mm512_store_si512(totals, u);
                    for (; mask; mask &= mask - 1) {
                        const int b = __builtin_ctz(mask);
                        hit(i + r, j + lane_window[b], int(totals[b]));
                    }
                }
            } else {
                __m512i tv[4];
                for (int l = 0; l < 4; ++l) tv[l] = _mm512_loadu_si512(t + l * Stride);
                for (int r = 0; r < nr; ++r) {
                    __m512i v[4];
                    for (int l = 0; l < 4; ++l) v[l] = masked_popcount<Ternary>(tv[l], p[r], a[r]);
                    const __m512i s01 = _mm512_add_epi64(_mm512_unpacklo_epi64(v[0], v[1]), _mm512_unpackhi_epi64(v[0], v[1]));
                    const __m512i s23 = _mm512_add_epi64(_mm512_unpacklo_epi64(v[2], v[3]), _mm512_unpackhi_epi64(v[2], v[3]));
                    const __m512i u = _mm512_add_epi64(_mm512_shuffle_i64x2(s01, s23, _MM_SHUFFLE(2, 0, 2, 0)),
                                                       _mm512_shuffle_i64x2(s01, s23, _MM_SHUFFLE(3, 1, 3, 1)));
                    const __m512i w = _mm512_add_epi64(_mm512_shuffle_i64x2(u, u, _MM_SHUFFLE(2, 0, 2, 0)),
                                                       _mm512_shuffle_i64x2(u, u, _MM_SHUFFLE(3, 1, 3, 1)));
                    unsigned mask = _mm512_cmplt_epi64_mask(w, limit[r]) & 0xFu;
                    if (!mask) continue;
                    alignas(64) uint64_t totals[8];
                    _mm512_store_si512(totals, w);
                    for (; mask; mask &= mask - 1) {
                        const int l = __builtin_ctz(mask);
                        hit(i + r, j + l, int(totals[l]));
                    }
                }
            }
        }
        if (full < nwin)
            hits_scalar<B, Stride, Ternary>(P + i * width, Ternary ? A + i * width : nullptr, c, size_t(nr), nwin - full,
                                            targets + size_t(full) * Stride,
                                            [&](size_t r, uint32_t j, int h) { hit(i + r, full + j, h); });
    }
}
#else
constexpr bool avx512_compiled = false;
inline bool cpu_has_avx512_vpopcntdq() { return false; }
#endif

inline Kernel select_kernel(const Options& opt) {
    if (opt.popcount == 2 && !avx2_compiled)
        throw std::runtime_error("--diag-popcount avx2 requires a binary built with AVX2");
    if (opt.popcount == 3 && !avx512_compiled)
        throw std::runtime_error("--diag-popcount avx512 requires an x86-64 GCC/Clang build with AVX2");
    if (opt.popcount == 3 && !cpu_has_avx512_vpopcntdq())
        throw std::runtime_error("--diag-popcount avx512 requires a CPU with AVX-512F/BW/VL and "
                                 "avx512_vpopcntdq (Ice Lake, Sapphire Rapids, Zen 4 or newer)");
    if (opt.popcount == 1) return Kernel::scalar;
    if (opt.popcount == 2) return Kernel::avx2;
    if (opt.popcount == 3 || (avx512_compiled && cpu_has_avx512_vpopcntdq())) return Kernel::avx512;
    return avx2_compiled ? Kernel::avx2 : Kernel::scalar;
}

// Retained for callers that only ask whether a SIMD kernel scores the exact pass.
inline bool use_avx2(const Options& opt) {
    return select_kernel(opt) != Kernel::scalar;
}

inline const char* kernel_name(const Options& opt) {
    switch (select_kernel(opt)) {
#if defined(ZEROP_DIAG_AVX512_DISPATCH)
    case Kernel::avx512: return avx512_popcount_name;
#endif
    case Kernel::avx2: return "avx2_vpshufb_4way_qtile4_pack16";
    default: return "scalar_popcnt";
    }
}

template<int B, int Stride, bool Ternary, class Hit>
inline void visit_hits(Kernel kernel, const uint8_t* P, const uint8_t* A, const int* cut, size_t rows,
                       uint32_t nwin, const uint8_t* targets, Hit&& hit) {
#if defined(ZEROP_DIAG_AVX512_DISPATCH)
    if constexpr (B == 256 || B == 512)
        if (kernel == Kernel::avx512) {
            hits_avx512<B, Stride, Ternary, 4>(P, A, cut, rows, nwin, targets, hit);
            return;
        }
#endif
#if defined(__AVX2__)
    if (kernel != Kernel::scalar) {
        if constexpr (B % 256 == 0) {
            hits_avx2<B, Stride, Ternary, 4>(P, A, cut, rows, nwin, targets, hit);
            return;
        } else if constexpr (B == 128) {
            hits_avx2_128<Stride, Ternary>(P, A, cut, rows, nwin, targets, hit);
            return;
        }
    }
#endif
    (void)kernel;
    hits_scalar<B, Stride, Ternary>(P, A, cut, rows, nwin, targets, hit);
}

// ---------------------------------------------------------------------------
// Query preparation

// Projects rows [r0, r1) and keeps the first B bits of each code.
template<int D, int B, bool Ternary>
void project_rows(Query& q, int r0, int r1, zerop_feat55::Rows rows, const uint8_t* confidence,
                  const Projector& projector, bool reverse) {
    constexpr int width = B / 8;
    uint8_t pos[D / 8], neg[D / 8];
    for (int i = r0; i < r1; ++i) {
        projector.project(rows, q.length, i * q.qstride, reverse, confidence, pos, Ternary ? neg : nullptr);
        std::memcpy(q.positive.data() + size_t(i) * width, pos, width);
        int active = B;
        if constexpr (Ternary) {
            active = 0;
            for (int k = 0; k < width; ++k) {
                q.active[size_t(i) * width + k] = uint8_t(pos[k] | neg[k]);
                active += __builtin_popcount(unsigned(pos[k] | neg[k]));
            }
        }
        q.active_bits[i] = active;
        q.bound[i] = active + 1;
    }
}

template<int B>
void reset_query(Query& q, int length, int qstride, const Options& opt, const uint8_t* confidence, bool reverse) {
    const int rows = diag_window_count(length, opt.diag_w, qstride, length != 0);
    q.length = length;
    q.qstride = qstride;
    q.positive.resize(size_t(rows) * (B / 8));
    q.active.resize(opt.ternary ? size_t(rows) * (B / 8) : 0);
    q.weights.resize(size_t(rows) * (B + 1));
    q.iweights.resize(size_t(rows) * (B + 1));
    q.cutoff.assign(rows, 0);
    q.bound.assign(rows, 0);
    q.active_bits.assign(rows, 0);
    q.row_wmax.assign(rows, 0);
    if (opt.empirical) q.histogram.assign(size_t(rows) * (B + 1), 0);
    if (confidence) {
        q.confidence.resize(length);
        for (int i = 0; i < length; ++i) q.confidence[i] = confidence[reverse ? length - 1 - i : i];
    } else q.confidence.clear();
}

// Lowers bound to just past the first distance whose mid-p value reaches the tail. Counts
// from any subset of the null windows give a smaller p-value at every distance, so the bound
// never drops below the cutoff that the complete counts produce.
inline void tighten_bound(int& bound, const uint64_t* histogram, uint64_t limit) {
    uint64_t greater = 0;
    for (int h = 0; h < bound; ++h) {
        const uint64_t equal = histogram[h];
        if (2 * greater + equal + 1 >= limit) { bound = h + 1; return; }
        greater += equal;
    }
}

template<int B>
void store_fixed_point(Query& q, int i, const Options& opt) {
    const float* weight = q.weights.data() + size_t(i) * (B + 1);
    int32_t* fixed = q.iweights.data() + size_t(i) * (B + 1);
    int32_t wmax = 0;
    for (int h = 0; h < q.cutoff[i]; ++h) {
        fixed[h] = int32_t(std::lrintf(opt.empirical ? weight[h] : weight[h] * 256.0f));
        wmax = std::max(wmax, fixed[h]);
    }
    std::fill(fixed + q.cutoff[i], fixed + B + 1, 0);
    q.row_wmax[i] = wmax;
}

template<int B>
void empirical_rows(Query& q, int r0, int r1, const WeightTable& table, const Options& opt) {
    for (int i = r0; i < r1; ++i) {
        const uint64_t* histogram = q.histogram.data() + size_t(i) * (B + 1);
        float* weight = q.weights.data() + size_t(i) * (B + 1);
        uint64_t greater = 0;
        q.cutoff[i] = 0;
        for (int h = 0; h <= q.active_bits[i]; ++h) {
            const uint64_t equal = histogram[h];
            const uint64_t k = 2 * greater + equal + 1;
            if (k >= table.limit) break;
            const float w = table.weight[k];
            if (w <= 0) break;
            weight[h] = w;
            q.cutoff[i] = h + 1;
            greater += equal;
        }
        store_fixed_point<B>(q, i, opt);
    }
}

// Gaussian null from the stored mean and covariance, restricted to the first B dimensions.
template<int D, int B, bool Ternary, class Index>
void gaussian_rows(Query& q, int r0, int r1, const Index& index, const Options& opt) {
    constexpr int width = B / 8;
    for (int i = r0; i < r1; ++i) {
        const uint8_t* p = q.positive.data() + size_t(i) * width;
        const uint8_t* a = Ternary ? q.active.data() + size_t(i) * width : nullptr;
        float* weight = q.weights.data() + size_t(i) * (B + 1);
        const int active = q.active_bits[i];
        double values[B], mu = 0, var = 0;
        for (int j = 0; j < B; ++j)
            values[j] = Ternary ? (bit(a, j) ? 2 * bit(p, j) - 1 : 0) : 2 * bit(p, j) - 1;
        for (int j = 0; j < B; ++j) {
            mu += values[j] * index.mean()[j];
            double sum = 0;
            for (int k = 0; k < B; ++k)
                sum += index.covariance()[size_t(j) * D + k] * values[k];
            var += values[j] * sum;
        }
        const double sigma = std::sqrt(std::max(var, 1e-12));
        const bool precise = sigma < 1e-4 || std::abs(mu) > 1e4 * sigma;
        const double alpha = 1.0 / sigma;
        const float beta = float(mu / sigma + opt.tau);
        q.cutoff[i] = 0;
        for (int h = 0; h <= active; ++h) {
            const int dot = active - 2 * h;
            const float score = precise ? float((dot - mu) * alpha - opt.tau)
                                        : std::fma(float(alpha), float(dot), -beta);
            if (score <= 0) break;
            weight[h] = std::min(score, 1024.0f);
            q.cutoff[i] = h + 1;
        }
        store_fixed_point<B>(q, i, opt);
    }
}

// ---------------------------------------------------------------------------
// Null pass with hit records
//
// The null pass counts, for each query row, the null windows at distance h < bound[row] and
// records those pairs. Bounds start at active + 1 and tighten as counts accumulate, so the
// records hold every pair below the final cutoff. Replaying them scores a null target exactly
// as a scan would.
struct Record { uint16_t row, window, distance; };

struct RecordSet {
    std::vector<Record> records;
    std::vector<uint64_t> begin;  // per null ordinal, plus one end offset
    int row0 = 0, row1 = 0;
    bool complete = false;
};

constexpr size_t record_cap = size_t(1) << 25;  // 192 MiB of records per row range

struct NullLayout {
    std::vector<uint32_t> ids;       // null targets in index order
    std::vector<int32_t> ordinal;    // per target: null ordinal or -1
    uint64_t windows = 0;
};

template<int B, int Stride, bool Ternary>
void null_pass(Query& q, RecordSet& set, int r0, int r1, const NullLayout& null, const DiagIndexTarget* meta,
               const uint8_t* codes, const WeightTable& table, Kernel kernel, bool record) {
    constexpr int width = B / 8;
    set.row0 = r0;
    set.row1 = r1;
    set.records.clear();
    set.complete = record;
    if (record) set.begin.assign(null.ids.size() + 1, 0);
    if (r0 >= r1) return;
    const uint8_t* P = q.positive.data() + size_t(r0) * width;
    const uint8_t* A = Ternary ? q.active.data() + size_t(r0) * width : nullptr;
    uint64_t* histogram = q.histogram.data();
    int* bound = q.bound.data();
    uint64_t processed = 0, next = 512;
    for (size_t n = 0; n < null.ids.size(); ++n) {
        const auto& t = meta[null.ids[n]];
        const uint8_t* target = codes + t.window * Stride;
        if (set.complete) {
            set.begin[n] = set.records.size();
            // The cap is checked per hit: once full, recording stops at once (the histogram keeps
            // counting), so one long query/target pair can never grow the records past the cap.
            bool full = false;
            visit_hits<B, Stride, Ternary>(kernel, P, A, bound + r0, size_t(r1 - r0), t.nwin, target,
                [&](size_t i, uint32_t j, int h) {
                    ++histogram[(r0 + i) * (B + 1) + h];
                    if (set.records.size() < record_cap) set.records.push_back({uint16_t(r0 + i), uint16_t(j), uint16_t(h)});
                    else full = true;
                });
            if (full) {
                set.complete = false;
                set.records.clear();
                set.records.shrink_to_fit();
            }
        } else {
            visit_hits<B, Stride, Ternary>(kernel, P, A, bound + r0, size_t(r1 - r0), t.nwin, target,
                [&](size_t i, uint32_t, int h) { ++histogram[(r0 + i) * (B + 1) + h]; });
        }
        processed += t.nwin;
        if (processed >= next || n + 1 == null.ids.size()) {
            for (int i = r0; i < r1; ++i)
                tighten_bound(bound[i], histogram + size_t(i) * (B + 1), table.limit);
            next = processed + std::min<uint64_t>(std::max<uint64_t>(next, 512), 4096);
        }
    }
    if (set.complete) set.begin[null.ids.size()] = set.records.size();
}

// ---------------------------------------------------------------------------
// One query level in one direction.
template<int B>
struct Level {
    Query q;
    std::vector<RecordSet> sets;  // one per row range of the null pass
    int ranges = 0;
    bool replay = false;
    size_t records() const {
        size_t n = 0;
        for (int s = 0; s < ranges; ++s) n += sets[s].records.size();
        return n;
    }
};

// Row ranges aligned to the kernel's row tile.
inline void row_range(int rows, int ranges, int r, int& r0, int& r1) {
    const int groups = (rows + 3) / 4;
    r0 = std::min(rows, 4 * int(int64_t(groups) * r / ranges));
    r1 = std::min(rows, 4 * int(int64_t(groups) * (r + 1) / ranges));
}

inline int range_count(int rows, int threads) { return std::max(1, std::min(threads, (rows + 3) / 4)); }

// ---------------------------------------------------------------------------
// Target scoring

template<class Bin, int B, int Stride, bool Ternary>
int64_t score_bins(const Level<B>& level, uint32_t tid, const DiagIndexTarget& t, const uint8_t* target,
                   const NullLayout& null, const Options& opt, Kernel kernel, std::vector<Bin>& bins,
                   bool& replayed) {
    const Query& q = level.q;
    const int qextent = std::max(0, q.length - opt.diag_w);
    bins.assign(size_t(qextent) + t.extent + 1, 0);
    const bool conf = !q.confidence.empty();
    const auto hit = [&](size_t i, uint32_t j, int h) {
        int32_t w;
        const int start = int(i) * q.qstride;
        if (conf) {
            float wf = q.weights[i * (B + 1) + h];
            // Mapped target windows carry unit confidence in the GPU engine.
            const int len = std::min({opt.diag_w, q.length - start, int(t.length)});
            const int mass = std::accumulate(q.confidence.begin() + start,
                                             q.confidence.begin() + start + len, 0) * 255;
            const float fraction = float(mass) * (1.0f / (65025 * len));
            if (fraction < 1.0f - std::numeric_limits<float>::epsilon()) wf *= fraction;
            w = int32_t(std::lrintf(opt.empirical ? wf : wf * 256.0f));
        } else {
            w = q.iweights[i * (B + 1) + h];
        }
        bins[qextent - start + int(j) * opt.diag_tstride] += Bin(w);
    };
    const int32_t n = level.replay ? null.ordinal[tid] : -1;
    replayed = n >= 0;
    if (replayed) {
        for (int s = 0; s < level.ranges; ++s) {
            const auto& set = level.sets[s];
            for (uint64_t k = set.begin[n]; k < set.begin[n + 1]; ++k) {
                const Record& r = set.records[k];
                if (r.distance < q.cutoff[r.row]) hit(r.row, r.window, r.distance);
            }
        }
    } else {
        visit_hits<B, Stride, Ternary>(kernel, q.positive.data(), Ternary ? q.active.data() : nullptr,
                                       q.cutoff.data(), q.rows(), t.nwin, target, hit);
    }
    const auto first = std::max_element(bins.begin(), bins.end());
    if (!opt.top2 || !*first) return int64_t(*first);
    const int anchor = int(first - bins.begin());
    int64_t second = 0;
    const int end = std::min(int(bins.size()) - 1, anchor + opt.top2);
    for (int i = std::max(0, anchor - opt.top2); i <= end; ++i)
        if (i != anchor) second = std::max<int64_t>(second, int64_t(bins[i]));
    return int64_t(*first) + second;
}

struct Bins {
    std::vector<uint16_t> u16;
    std::vector<int32_t> i32;
    std::vector<int64_t> i64;
};

// Bins hold positive increments. Hits on one bin share i mod tstride and j mod qstride, so a
// bin collects at most min(ceil(rows / tstride), ceil(nwin / qstride)) of them; the narrowest
// type that holds wmax times that count is exact.
template<int B, int Stride, bool Ternary>
int64_t score_target(const Level<B>& level, uint32_t tid, const DiagIndexTarget& t, const uint8_t* codes,
                     const NullLayout& null, const Options& opt, Kernel kernel, Bins& bins,
                     bool& replayed) {
    const Query& q = level.q;
    const uint8_t* target = codes + t.window * Stride;
    const int64_t per_bin = std::min<int64_t>((int64_t(q.rows()) + opt.diag_tstride - 1) / opt.diag_tstride,
                                              (int64_t(t.nwin) + q.qstride - 1) / q.qstride);
    const int64_t bound = int64_t(q.wmax) * per_bin;
    if (bound <= 0xFFFF)
        return score_bins<uint16_t, B, Stride, Ternary>(level, tid, t, target, null, opt, kernel, bins.u16, replayed);
    if (bound <= INT32_MAX)
        return score_bins<int32_t, B, Stride, Ternary>(level, tid, t, target, null, opt, kernel, bins.i32, replayed);
    return score_bins<int64_t, B, Stride, Ternary>(level, tid, t, target, null, opt, kernel, bins.i64, replayed);
}

// ---------------------------------------------------------------------------
// Search

using Ranked = std::pair<float, uint32_t>;

inline bool better(const Ranked& a, const Ranked& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
}

inline void keep_top(std::vector<Ranked>& ranked, size_t cap) {
    if (ranked.size() >= 2 * cap) {
        std::nth_element(ranked.begin(), ranked.begin() + cap, ranked.end(), better);
        ranked.resize(cap);
    }
}

// Per-thread buffers.
struct Scratch {
    zerop_feat55::RowBuffer rows;
    Bins bins;
    std::vector<Ranked> ranked;
    Stats stats;
};

template<int D, bool Ternary, class DB, class Index>
class Searcher {
    static constexpr int width = D / 8;
    const DB& qdb;
    const DB& tdb;
    const Index& index;
    const Options& opt;
    const Kernel kernel;
    const Projector projector;
    const uint8_t* codes;
    const DiagIndexTarget* meta;
    NullLayout null;
    WeightTable table;

public:
    // Per-query state; one per thread when queries run in parallel, one in total otherwise.
    struct State {
        Level<D> exact[2];
        std::vector<Ranked> ranked;
        size_t cap = 0;
        int self = -1;
        bool skip = false;
        zerop_feat55::Rows rows{};
        const uint8_t* conf = nullptr;
        int length = 0;
    };

    Searcher(const DB& q, const DB& t, const Index& idx, const Options& o)
        : qdb(q), tdb(t), index(idx), opt(o), kernel(select_kernel(o)), projector(o),
          codes(idx.section(DI_CODES)), meta(idx.targets()) {
        if (opt.empirical) {
            null.ordinal.assign(tdb.hdr->n_doms, -1);
            null.ids.assign(index.null_ids(), index.null_ids() + index.hdr.null_targets);
            for (size_t i = 0; i < null.ids.size(); ++i) {
                null.ordinal[null.ids[i]] = int32_t(i);
                null.windows += meta[null.ids[i]].nwin;
            }
            table.build(null.windows, opt.tau);
        }
    }

    // ---- per-level phases (each runs on any subset of rows / targets) ----
    void level_reset(Level<D>& level, State& s, bool reverse, int ranges) {
        reset_query<D>(level.q, s.length, opt.qstride, opt, s.conf, reverse);
        level.ranges = opt.empirical ? range_count(int(level.q.rows()), ranges) : 0;
        if (int(level.sets.size()) < level.ranges) level.sets.resize(level.ranges);
        level.replay = false;
    }

    void level_project(Level<D>& level, const State& s, bool reverse, int r0, int r1) {
        project_rows<D, D, Ternary>(level.q, r0, r1, s.rows, s.conf, projector, reverse);
    }

    void level_null(Level<D>& level, int range) {
        int r0, r1;
        row_range(int(level.q.rows()), level.ranges, range, r0, r1);
        null_pass<D, width, Ternary>(level.q, level.sets[range], r0, r1, null, meta, codes, table, kernel, opt.null_reuse);
    }

    void level_weights(Level<D>& level, int r0, int r1) {
        if (opt.empirical) empirical_rows<D>(level.q, r0, r1, table, opt);
        else gaussian_rows<D, D, Ternary>(level.q, r0, r1, index, opt);
    }

    void level_finish(Level<D>& level, Stats& stats) {
        level.q.wmax = 0;
        for (auto w : level.q.row_wmax) level.q.wmax = std::max(level.q.wmax, w);
        level.replay = opt.empirical && opt.null_reuse && level.ranges > 0;
        for (int r = 0; r < level.ranges; ++r) level.replay &= level.sets[r].complete;
        if (opt.empirical && opt.null_reuse && !level.replay) ++stats.record_fallbacks;
        stats.records += level.records();
    }

    // Exact value of target tid (forward minus reverse).
    int64_t value(Level<D>* levels, uint32_t tid, Scratch& sc, uint64_t& scanned, uint64_t& replayed) {
        const auto& t = meta[tid];
        bool r = false;
        int64_t v = score_target<D, width, Ternary>(levels[0], tid, t, codes, null, opt, kernel, sc.bins, r);
        (r ? replayed : scanned) += 1;
        if (opt.reverse) {
            v -= score_target<D, width, Ternary>(levels[1], tid, t, codes, null, opt, kernel, sc.bins, r);
            (r ? replayed : scanned) += 1;
        }
        return v;
    }

    bool candidate(const State& s, uint32_t tid) const {
        return meta[tid].nwin && int(tid) != s.self;
    }

    void finish_ranking(State& s, std::vector<Ranked>& ranked, size_t keep) {
        const size_t count = std::min(keep, ranked.size());
        std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(), better);
        ranked.resize(count);
        s.ranked.swap(ranked);
    }

    void emit(State& s, bool threshold_set, float threshold, int min_k,
              std::vector<uint32_t>& cand, std::vector<float>& score) {
        cand.clear();
        score.clear();
        size_t count = std::min(s.cap, s.ranked.size());
        if (threshold_set) {
            size_t passing = 0;
            while (passing < count && s.ranked[passing].first >= threshold) ++passing;
            count = std::min(count, std::max(passing, size_t(min_k)));
        }
        cand.reserve(count);
        score.reserve(count);
        for (size_t j = 0; j < count; ++j) {
            cand.push_back(s.ranked[j].second);
            score.push_back(s.ranked[j].first);
        }
    }

    bool setup(State& s, Scratch& sc, uint32_t id, int self, size_t cap) {
        const auto& dom = qdb.doms[id];
        s.conf = opt.confidence && qdb.conf_u8 ? qdb.conf_u8 + dom.res_off : nullptr;
        s.rows = sc.rows.get(qdb, id);
        s.length = dom.L;
        s.self = self;
        s.cap = cap;
        s.ranked.clear();
        return cap > 0;
    }

    void prepare_level(Level<D>& level, State& s, bool reverse, Stats& st) {
        double t0 = wall_seconds();
        level_reset(level, s, reverse, 1);
        level_project(level, s, reverse, 0, int(level.q.rows()));
        double t1 = wall_seconds();
        if (opt.empirical) level_null(level, 0);
        double t2 = wall_seconds();
        level_weights(level, 0, int(level.q.rows()));
        level_finish(level, st);
        double t3 = wall_seconds();
        st.project_s += t1 - t0;
        st.null_s += t2 - t1;
        st.weights_s += t3 - t2;
    }

    // ---- query-parallel: one thread runs every phase of a query ----
    void run_query(State& s, Scratch& sc, uint32_t id, int self, size_t cap,
                   bool threshold_set, float threshold, int min_k,
                   std::vector<uint32_t>& cand, std::vector<float>& score) {
        Stats& st = sc.stats;
        if (!setup(s, sc, id, self, cap)) { cand.clear(); score.clear(); return; }
        const int dirs = opt.reverse ? 2 : 1;
        for (int d = 0; d < dirs; ++d) prepare_level(s.exact[d], s, d == 1, st);
        const double t1 = wall_seconds();
        sc.ranked.clear();
        for (uint32_t tid = 0; tid < tdb.hdr->n_doms; ++tid) {
            if (!candidate(s, tid)) continue;
            sc.ranked.emplace_back(float(value(s.exact, tid, sc, st.scanned, st.replayed)) * (1.0f / 256.0f), tid);
            keep_top(sc.ranked, cap);
        }
        const double t2 = wall_seconds();
        st.score_s += t2 - t1;
        finish_ranking(s, sc.ranked, cap);
        st.rank_s += wall_seconds() - t2;
        emit(s, threshold_set, threshold, min_k, cand, score);
        ++st.queries;
    }

    // ---- target-parallel: every thread works on each query in turn ----
    void run_team(const std::vector<uint32_t>& query_ids, const std::vector<int>& self_ids, size_t cap,
                  bool threshold_set, float threshold, int min_k,
                  std::vector<std::vector<uint32_t>>& candidates, std::vector<std::vector<float>>& scores,
                  std::vector<Scratch>& scratch, WorkerError& error, Stats& stats) {
        State s;
        double mark = 0;
        const int dirs = opt.reverse ? 2 : 1;
        const uint32_t n_doms = tdb.hdr->n_doms;
        const uint32_t chunk = std::max<uint32_t>(16, n_doms / (64 * uint32_t(std::max(1, stats.threads))));
        #pragma omp parallel
        {
#ifdef _OPENMP
            const int me = omp_get_thread_num(), team = omp_get_num_threads();
#else
            const int me = 0, team = 1;
#endif
            Scratch& sc = scratch[me];
            for (size_t qi = 0; qi < query_ids.size(); ++qi) {
                #pragma omp single
                {
                    error.run([&] {
                        mark = wall_seconds();
                        s.skip = !setup(s, sc, query_ids[qi], self_ids[qi], cap);
                        if (!s.skip)
                            for (int d = 0; d < dirs; ++d) level_reset(s.exact[d], s, d == 1, team);
                    });
                }
                if (s.skip) {
                    #pragma omp single
                    { candidates[qi].clear(); scores[qi].clear(); }
                    continue;
                }
                // Projection: rows of every direction.
                for (int d = 0; d < dirs; ++d) {
                    const int rows = int(s.exact[d].q.rows());
                    #pragma omp for schedule(static) nowait
                    for (int r = 0; r < rows; r += 4)
                        error.run([&] { level_project(s.exact[d], s, d == 1, r, std::min(rows, r + 4)); });
                }
                #pragma omp barrier
                #pragma omp single
                { const double now = wall_seconds(); stats.project_s += now - mark; mark = now; }
                if (opt.empirical) {
                    for (int d = 0; d < dirs; ++d) {
                        const int ranges = s.exact[d].ranges;
                        #pragma omp for schedule(dynamic, 1) nowait
                        for (int r = 0; r < ranges; ++r)
                            error.run([&] { level_null(s.exact[d], r); });
                    }
                    #pragma omp barrier
                    #pragma omp single
                    { const double now = wall_seconds(); stats.null_s += now - mark; mark = now; }
                }
                for (int d = 0; d < dirs; ++d) {
                    const int rows = int(s.exact[d].q.rows());
                    #pragma omp for schedule(dynamic, 4) nowait
                    for (int r = 0; r < rows; ++r)
                        error.run([&] { level_weights(s.exact[d], r, r + 1); });
                }
                #pragma omp barrier
                #pragma omp single
                {
                    error.run([&] {
                        for (int d = 0; d < dirs; ++d) level_finish(s.exact[d], stats);
                    });
                    const double now = wall_seconds();
                    stats.weights_s += now - mark;
                    mark = now;
                }
                sc.ranked.clear();
                #pragma omp for schedule(dynamic, 1)
                for (uint32_t c0 = 0; c0 < n_doms; c0 += chunk)
                    error.run([&] {
                        for (uint32_t tid = c0; tid < std::min(n_doms, c0 + chunk); ++tid) {
                            if (!candidate(s, tid)) continue;
                            sc.ranked.emplace_back(float(value(s.exact, tid, sc, sc.stats.scanned, sc.stats.replayed)) *
                                                   (1.0f / 256.0f), tid);
                            keep_top(sc.ranked, cap);
                        }
                    });
                // Each thread holds its best `cap`; the total order makes the merge exact.
                #pragma omp single
                {
                    double now = wall_seconds();
                    stats.score_s += now - mark;
                    mark = now;
                    error.run([&] {
                        std::vector<Ranked> all;
                        for (auto& x : scratch) {
                            const size_t n = std::min(cap, x.ranked.size());
                            std::nth_element(x.ranked.begin(), x.ranked.begin() + n, x.ranked.end(), better);
                            all.insert(all.end(), x.ranked.begin(), x.ranked.begin() + n);
                        }
                        finish_ranking(s, all, cap);
                        emit(s, threshold_set, threshold, min_k, candidates[qi], scores[qi]);
                    });
                    ++stats.queries;
                    now = wall_seconds();
                    stats.rank_s += now - mark;
                    mark = now;
                }
            }
        }
        for (auto& x : scratch) {
            stats.scanned += x.stats.scanned;
            stats.replayed += x.stats.replayed;
        }
    }

    void run(const std::vector<uint32_t>& query_ids, const std::vector<int>& self_ids, int topk,
             bool threshold_set, float threshold, int min_k, int max_k,
             std::vector<std::vector<uint32_t>>& candidates, std::vector<std::vector<float>>& scores, Stats* out) {
        const size_t cap = threshold_set
            ? (max_k > 0 ? size_t(max_k) : size_t(tdb.hdr->n_alignable))
            : std::min(size_t(topk), size_t(tdb.hdr->n_alignable));
        candidates.assign(query_ids.size(), {});
        scores.assign(query_ids.size(), {});
#ifdef _OPENMP
        const int threads = omp_get_max_threads();
#else
        const int threads = 1;
#endif
        Stats stats;
        stats.threads = threads;
        stats.target_parallel = opt.target_parallel == 1 ||
                                (opt.target_parallel < 0 && threads > 1 && query_ids.size() < size_t(2 * threads));
        std::vector<Scratch> scratch(threads);
        WorkerError error;
        if (stats.target_parallel) {
            run_team(query_ids, self_ids, cap, threshold_set, threshold, min_k, candidates, scores, scratch, error, stats);
        } else {
            #pragma omp parallel
            {
#ifdef _OPENMP
                Scratch& sc = scratch[omp_get_thread_num()];
#else
                Scratch& sc = scratch[0];
#endif
                State s;
                #pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < query_ids.size(); ++i)
                    error.run([&] {
                        run_query(s, sc, query_ids[i], self_ids[i], cap, threshold_set, threshold, min_k,
                                  candidates[i], scores[i]);
                    });
            }
            for (auto& x : scratch) stats.add(x.stats);
        }
        error.rethrow();
        if (out) *out = stats;
    }
};

template<int D, bool Ternary, class DB, class Index>
void search(const DB& qdb, const DB& tdb, const Index& index, const Options& opt,
            const std::vector<uint32_t>& query_ids, const std::vector<int>& self_ids,
            int topk, bool threshold_set, float threshold, int min_k, int max_k,
            std::vector<std::vector<uint32_t>>& candidates, std::vector<std::vector<float>>& scores,
            Stats* stats = nullptr) {
    (void)select_kernel(opt);  // rejects an unavailable --diag-popcount before any work
    Searcher<D, Ternary, DB, Index> searcher(qdb, tdb, index, opt);
    searcher.run(query_ids, self_ids, topk, threshold_set, threshold, min_k, max_k, candidates, scores, stats);
}

} // namespace zerop_diag_cpu
