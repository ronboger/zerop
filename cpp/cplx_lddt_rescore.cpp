// Fast OpenMP C++ complex-level lDDT computer for chain-to-chain assignments from a multimer report
// (14-column TSV in the Foldseek `createmultimerreport` format).
// License: MIT + No Claude & No AI Training (LicenseRef-MITNC-NoAI-1.0; see LICENSE). Independent implementation of CA-only lDDT (Mariani et al., Bioinformatics 2013):
// 15.0 A inclusion radius, per-pair score 0.25 * #{|dq - dt| < 0.5, 1, 2, 4 A}, per-residue
// normalization by the neighbor count over the full assembled multi-chain complex (captures both
// intra-chain fold lDDT and inter-chain interface lDDT).
//
// Inputs:
//   argv[1]: coords_mm_0p.bin (512 chains)
//   argv[2]: complex_chains.tsv (sid \t chain1,chain2,...)
//   argv[3]: aln_dump.tsv (sw_gotoh_mm_aln --dump-aln output with 0-based pairs in col 13)
//   argv[4]: report_path (createmultimerreport 14-col TSV)
//   argv[5]: out_lddt.tsv (line_idx \t q_lddt_ali \t t_lddt_ali \t q_lddt_cov \t t_lddt_cov \t n_ali)
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <atomic>
#include <algorithm>
#include <omp.h>

struct ChainCoords {
    int L = 0;
    std::vector<float> xyz; // 3*L
};

struct ComplexInfo {
    int totalL = 0;
    std::vector<float> xyz; // 3*totalL
    std::unordered_map<std::string, int> suffix_offset; // e.g. "A" -> residue offset in complex
    std::unordered_map<std::string, int> suffix_len;    // e.g. "A" -> residue length of chain
    std::vector<float> lddt_norm; // 1 / neighbor_count_within_15A over full complex
};

static void precompute_norm(ComplexInfo& C) {
    const float CUT2 = 15.0f * 15.0f;
    const int n = C.totalL;
    C.lddt_norm.assign(n, 0.0f);
    for (int i = 0; i < n; i++) {
        float xi = C.xyz[3*i], yi = C.xyz[3*i+1], zi = C.xyz[3*i+2];
        int cnt = 0;
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            float dx = xi - C.xyz[3*j], dy = yi - C.xyz[3*j+1], dz = zi - C.xyz[3*j+2];
            if (dx*dx + dy*dy + dz*dz < CUT2) cnt++;
        }
        C.lddt_norm[i] = cnt ? (1.0f / (float)cnt) : std::numeric_limits<float>::infinity();
    }
}

static void eval_dir_lddt(const std::vector<std::pair<int,int>>& path,
                          const ComplexInfo& Q, const ComplexInfo& T,
                          bool swap_dir, float& out_ali, float& out_cov) {
    const float CUTOFF = 15.0f;
    const int K = (int)path.size();
    if (K == 0) { out_ali = 0.0f; out_cov = 0.0f; return; }
    std::vector<float> red(K, 0.0f);
    for (int a = 0; a < K; a++) {
        int qi = swap_dir ? path[a].second : path[a].first;
        int ti = swap_dir ? path[a].first  : path[a].second;
        float xi = Q.xyz[3*qi], yi = Q.xyz[3*qi+1], zi = Q.xyz[3*qi+2];
        float txi = T.xyz[3*ti], tyi = T.xyz[3*ti+1], tzi = T.xyz[3*ti+2];
        for (int b = a + 1; b < K; b++) {
            int qj = swap_dir ? path[b].second : path[b].first;
            float dx = xi - Q.xyz[3*qj], dy = yi - Q.xyz[3*qj+1], dz = zi - Q.xyz[3*qj+2];
            float dq2 = dx*dx + dy*dy + dz*dz;
            if (dq2 >= CUTOFF * CUTOFF) continue;
            float dq = std::sqrt(dq2);
            int tj = swap_dir ? path[b].first : path[b].second;
            float ex = txi - T.xyz[3*tj], ey = tyi - T.xyz[3*tj+1], ez = tzi - T.xyz[3*tj+2];
            float dl = std::abs(dq - std::sqrt(ex*ex + ey*ey + ez*ez));
            float sc = 0.25f * ((dl < 0.5f) + (dl < 1.0f) + (dl < 2.0f) + (dl < 4.0f));
            red[a] += sc;
            red[b] += sc;
        }
    }
    double sum = 0.0;
    int cnt = 0;
    for (int a = 0; a < K; a++) {
        int qi = swap_dir ? path[a].second : path[a].first;
        float v = red[a] * Q.lddt_norm[qi];
        if (std::isfinite(v)) { sum += v; cnt++; }
    }
    out_ali = cnt ? (float)(sum / (double)cnt) : 0.0f;
    out_cov = (Q.totalL > 0) ? (float)(sum / (double)Q.totalL) : 0.0f;
}

static std::vector<std::string> split_char(const std::string& s, char delim) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = s.find(delim, start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: cplx_lddt_rescore <coords_bin> <complex_chains.tsv> <aln_dump.tsv> <report> <out.tsv>\n";
        return 1;
    }
    // 1. Load chain coords
    std::ifstream fc(argv[1], std::ios::binary);
    if (!fc.good()) { std::cerr << "Cannot open " << argv[1] << "\n"; return 1; }
    int n_doms = 0;
    fc.read((char*)&n_doms, sizeof(int));
    if (!fc || n_doms < 0) { std::cerr << "ERROR: invalid or truncated coords file " << argv[1] << "\n"; return 1; }
    std::unordered_map<std::string, ChainCoords> chains;
    for (int i = 0; i < n_doms; i++) {
        int nlen = 0;
        fc.read((char*)&nlen, sizeof(int));
        std::string name(nlen, ' ');
        fc.read(&name[0], nlen);
        int L = 0;
        fc.read((char*)&L, sizeof(int));
        ChainCoords cc;
        cc.L = L;
        cc.xyz.resize((size_t)L * 3);
        std::vector<float> cx(L), cy(L), cz(L);
        fc.read((char*)cx.data(), L * sizeof(float));
        fc.read((char*)cy.data(), L * sizeof(float));
        fc.read((char*)cz.data(), L * sizeof(float));
        for (int k = 0; k < L; k++) {
            cc.xyz[3*k] = cx[k];
            cc.xyz[3*k+1] = cy[k];
            cc.xyz[3*k+2] = cz[k];
        }
        fc.seekg(2 * L, std::ios::cur); // AA + 3Di
        chains[name] = std::move(cc);
    }

    // 2. Load complex -> chains and precompute complex norms in parallel
    std::vector<std::string> cplx_names;
    std::unordered_map<std::string, int> cplx_id;
    std::vector<ComplexInfo> cplx_vec;
    {
        std::ifstream fcc(argv[2]);
        if (!fcc.good()) { std::cerr << "Cannot open " << argv[2] << "\n"; return 1; }
        std::string line;
        while (std::getline(fcc, line)) {
            if (line.empty()) continue;
            auto cols = split_char(line, '\t');
            if (cols.size() < 2) continue;
            std::string sid = cols[0];
            auto chs = split_char(cols[1], ',');
            ComplexInfo ci;
            int off = 0;
            for (auto& ch_full : chs) {
                const auto& cc = chains.at(ch_full);
                // Extract chain suffix after last '_' (matches scoremultimer getlookupInfo!)
                size_t u = ch_full.find_last_of('_');
                std::string suf = (u == std::string::npos) ? ch_full : ch_full.substr(u + 1);
                ci.suffix_offset[suf] = off;
                ci.suffix_len[suf] = cc.L;
                ci.xyz.insert(ci.xyz.end(), cc.xyz.begin(), cc.xyz.end());
                off += cc.L;
            }
            ci.totalL = off;
            int idx = (int)cplx_vec.size();
            cplx_id[sid] = idx;
            cplx_names.push_back(sid);
            cplx_vec.push_back(std::move(ci));
        }
    }
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < (int)cplx_vec.size(); i++) {
        precompute_norm(cplx_vec[i]);
    }

    // 3. Load monomer 0-based pairs from aln_dump.tsv
    // Key: qchain + "\t" + tchain
    std::unordered_map<std::string, std::vector<std::pair<int,int>>> mono_pairs;
    mono_pairs.reserve(300000);
    {
        std::ifstream fa(argv[3]);
        if (!fa.good()) { std::cerr << "Cannot open " << argv[3] << "\n"; return 1; }
        std::string line;
        std::getline(fa, line); // header
        while (std::getline(fa, line)) {
            if (line.empty()) continue;
            auto cols = split_char(line, '\t');
            if (cols.size() < 14 || cols[13].empty()) continue;
            std::vector<std::pair<int,int>> vp;
            const std::string& ps = cols[13];
            size_t s = 0;
            while (s < ps.size()) {
                size_t comma = ps.find(',', s);
                size_t end = (comma == std::string::npos) ? ps.size() : comma;
                size_t colon = ps.find(':', s);
                if (colon != std::string::npos && colon < end) {
                    int a = std::stoi(ps.substr(s, colon - s));
                    int b = std::stoi(ps.substr(colon + 1, end - colon - 1));
                    vp.emplace_back(a, b);
                }
                if (comma == std::string::npos) break;
                s = comma + 1;
            }
            mono_pairs[cols[0] + "\t" + cols[1]] = std::move(vp);
        }
    }

    // 4. Read report lines
    struct RepRow {
        int qid = -1, tid = -1;
        std::vector<std::string> qchs, tchs;
    };
    std::vector<RepRow> rows;
    {
        std::ifstream fr(argv[4]);
        if (!fr.good()) { std::cerr << "Cannot open " << argv[4] << "\n"; return 1; }
        std::string line;
        while (std::getline(fr, line)) {
            if (line.empty()) continue;
            auto cols = split_char(line, '\t');
            RepRow rr;
            if (cols.size() >= 14) {
                auto iq = cplx_id.find(cols[0]);
                auto it = cplx_id.find(cols[1]);
                if (iq != cplx_id.end() && it != cplx_id.end()) {
                    rr.qid = iq->second;
                    rr.tid = it->second;
                    rr.qchs = split_char(cols[2], ',');
                    rr.tchs = split_char(cols[3], ',');
                }
            }
            rows.push_back(std::move(rr));
        }
    }

    int R = (int)rows.size();
    std::vector<float> q_ali(R, 0.0f), t_ali(R, 0.0f), q_cov(R, 0.0f), t_cov(R, 0.0f);
    std::vector<int> n_ali(R, 0);
    std::atomic<bool> bad_idx{false};
    std::string bad_msg;

    #pragma omp parallel for schedule(dynamic, 64)
    for (int r = 0; r < R; r++) {
        if (bad_idx.load(std::memory_order_relaxed)) continue;
        const auto& rr = rows[r];
        if (rr.qid < 0 || rr.tid < 0 || rr.qid == rr.tid) continue;
        const auto& Q = cplx_vec[rr.qid];
        const auto& T = cplx_vec[rr.tid];
        const std::string& qsid = cplx_names[rr.qid];
        const std::string& tsid = cplx_names[rr.tid];
        size_t m = std::min(rr.qchs.size(), rr.tchs.size());
        std::vector<std::pair<int,int>> cplx_path;
        for (size_t k = 0; k < m; k++) {
            auto oq = Q.suffix_offset.find(rr.qchs[k]);
            auto ot = T.suffix_offset.find(rr.tchs[k]);
            if (oq == Q.suffix_offset.end() || ot == T.suffix_offset.end()) continue;
            std::string key = qsid + "__" + rr.qchs[k] + "\t" + tsid + "__" + rr.tchs[k];
            auto mp_it = mono_pairs.find(key);
            if (mp_it == mono_pairs.end()) continue;
            int qoff = oq->second, toff = ot->second;
            int qlen = Q.suffix_len.at(rr.qchs[k]), tlen = T.suffix_len.at(rr.tchs[k]);
            for (const auto& pr : mp_it->second) {
                if (pr.first < 0 || pr.first >= qlen || pr.second < 0 || pr.second >= tlen) {
                    if (!bad_idx.exchange(true)) {
                        std::ostringstream oss;
                        oss << "ERROR: out-of-range alignment index (" << pr.first << ":" << pr.second
                            << ") for " << qsid << "__" << rr.qchs[k] << " (L=" << qlen << ") vs "
                            << tsid << "__" << rr.tchs[k] << " (L=" << tlen << ")\n";
                        bad_msg = oss.str();
                    }
                    break;
                }
                cplx_path.emplace_back(qoff + pr.first, toff + pr.second);
            }
            if (bad_idx.load(std::memory_order_relaxed)) break;
        }
        if (bad_idx.load(std::memory_order_relaxed)) continue;
        n_ali[r] = (int)cplx_path.size();
        if (!cplx_path.empty()) {
            eval_dir_lddt(cplx_path, Q, T, false, q_ali[r], q_cov[r]);
            eval_dir_lddt(cplx_path, T, Q, true,  t_ali[r], t_cov[r]);
        }
    }
    if (bad_idx.load()) {
        std::cerr << bad_msg;
        return 1;
    }

    std::ofstream fo(argv[5]);
    if (!fo.good()) { std::cerr << "Cannot write " << argv[5] << "\n"; return 1; }
    for (int r = 0; r < R; r++) {
        fo << r << "\t" << q_ali[r] << "\t" << t_ali[r] << "\t" << q_cov[r] << "\t" << t_cov[r] << "\t" << n_ali[r] << "\n";
    }
    fo.close();
    if (!fo) { std::cerr << "ERROR: write failure on " << argv[5] << "\n"; return 1; }
    return 0;
}
