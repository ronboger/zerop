#include <cstdint>
#include "zerop_diag_cpu.h"
// Compile-and-run check that the diag scorer builds without AVX2 (scalar popcount fallback)
// and that the scalar kernel, null pass and weights instantiate for both widths.
static_assert(!zerop_diag_cpu::avx2_compiled, "AVX2 path must be off");
static_assert(!zerop_diag_cpu::avx512_compiled, "AVX-512 path must be off");
namespace zerop_diag_cpu {
template void null_pass<256, 32, true>(Query&, RecordSet&, int, int, const NullLayout&, const DiagIndexTarget*,
                                       const uint8_t*, const WeightTable&, Kernel, bool);
template void null_pass<512, 64, false>(Query&, RecordSet&, int, int, const NullLayout&, const DiagIndexTarget*,
                                        const uint8_t*, const WeightTable&, Kernel, bool);
template int64_t score_target<256, 32, true>(const Level<256>&, uint32_t, const DiagIndexTarget&, const uint8_t*,
                                             const NullLayout&, const Options&, Kernel, Bins&, bool&);
template int64_t score_target<512, 64, false>(const Level<512>&, uint32_t, const DiagIndexTarget&, const uint8_t*,
                                              const NullLayout&, const Options&, Kernel, Bins&, bool&);
template void empirical_rows<256>(Query&, int, int, const WeightTable&, const Options&);
template void empirical_rows<512>(Query&, int, int, const WeightTable&, const Options&);
}
int main() {
    zerop_diag_cpu::Options o;
    bool threw2 = false, threw3 = false;
    o.popcount = 2;
    try { (void)zerop_diag_cpu::use_avx2(o); } catch (const std::exception&) { threw2 = true; }
    o.popcount = 3;
    try { (void)zerop_diag_cpu::select_kernel(o); } catch (const std::exception&) { threw3 = true; }
    o.popcount = 0;
    return (!zerop_diag_cpu::use_avx2(o) && threw2 && threw3) ? 0 : 1;
}
