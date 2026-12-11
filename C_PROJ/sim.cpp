// brew install eigen libomp
// clang++ -O3 -march=native -Xpreprocessor -fopenmp -lomp  -L/opt/homebrew/opt/libomp/lib  -I /opt/homebrew/include/eigen3 sim.cpp  -o sim
// clang++ -O3 -march=native -fopenmp similarity_cosine.cpp -I /path/to/eigen -o sim

// clang++ -std=c++20 -O3 -mcpu=native -mtune=native -flto -DNDEBUG -fno-exceptions -fno-rtti -fPIC -funroll-loops -fopenmp  -L/opt/homebrew/opt/libomp/lib  -I /opt/homebrew/include/eigen3 sim.cpp  -o sim

// for windows: cl /std:c++20 /O2 /GL /DNDEBUG /GR- /openmp /I"C:\Users\egeme\.conda\envs\py312\Library\include\eigen3" sim.cpp /Fe:sim.exe /link /LTCG
// usage ./sim TI.csv BEST_POS.csv 128 128 SIM.csv
//       ./sim TI.csv BEST_POS.csv 128 128 BENZ.csv\n";

/*
 
 The program:
 1. Reads feature data from TI.csv.
 2. Drops the first 6 columns.
 3. Reads binary class labels from the second column of BEST_POS.csv.
 4. Normalizes every feature row to unit length.
 5. Computes cosine similarity between each sample and all samples.
 6. Separates distances into:
     * same-class distances
     * different-class distances
 7. Computes summary statistics for each sample.
 8. Writes the result to CSV.
 
 Main output   : The main output is a CSV table with one row per input sample.
 Output columns: m,mean_same,mean_diff,med_same,med_diff,dmean(diff-same),dmed(diff-same),cohend,auc,TXN
 
Column              Meaning
m                   Sample index
mean_same           Mean cosine distance from sample m to samples with the same class
mean_diff           Mean cosine distance from sample m to samples with a different class
med_same            Median cosine distance to same-class samples
med_diff            Median cosine distance to different-class samples
dmean(diff-same)    mean_diff - mean_same
dmed(diff-same)     med_diff - med_same
cohend              Cohen’s d effect size between different-class and same-class distances
auc                 AUC-like separation score computed by Mann–Whitney ranking
TXN                 Transition label around class-change regions
 
 The intended interpretation is:
 * large mean_diff - mean_same means the sample is closer to its own class than to the other class;
 * large cohend means stronger class separation;
 * large auc means stronger distance-based separability;
 * TXN marks whether the sample is near a binary class transition.
 
Relative position               TXN value
two samples before transition   1
one sample before transition    2
boundary samples                3
one sample after transition     2
two samples after transition    1
 
 
cosine distance = 1 - cosine similarity
similarity = X[m] · X[n]
 
Cosine similarity       Interpretation
+1.0                    vectors are identical direction
+0.5                    moderately similar
 0.0                    orthogonal / unrelated direction
-0.5                    opposite tendency
-1.0                    fully opposite direction
 
 
distance = 1 - similarity

Cosine distance         Meaning
0.0                     identical direction
0.1                     extremely close
0.2                     very close
0.5                     moderately close
1.0                     orthogonal / neutral
1.5                     strongly different
2.0                     fully opposite
 
mean_same               Interpretation
0.00 – 0.15             very tight same-class neighborhood
0.15 – 0.35             good same-class similarity
0.35 – 0.70             moderate same-class similarity
0.70 – 1.00             weak same-class similarity
> 1.00                  same-class samples are often directionally different

mean_diff
0.00 – 0.30             dangerously close to opposite class
0.30 – 0.70             partial overlap with opposite class
0.70 – 1.00             reasonably separated
1.00 – 1.50             strongly separated
> 1.50                  almost opposite direction to opposite class
 
dmean
< 0.00                  bad; opposite class is closer than same class
0.00 – 0.05             no useful separation
0.05 – 0.15             weak separation
0.15 – 0.30             moderate separation
0.30 – 0.60             good separation
> 0.60                  very strong separation
 
med_same
< 0.20                  sample lies in a dense same-class cluster
0.20 – 0.50             acceptable same-class neighborhood
0.50 – 1.00             weak same-class cluster
> 1.00                  same-class structure is poor
 
med_diff
< 0.30                  opposite class is very close
0.30 – 0.70             classes overlap locally
0.70 – 1.00             moderate separation
1.00 – 1.50             strong separation
> 1.50                  very strong directional opposition
 
dmed
< 0.00                  bad local geometry
0.00 – 0.05             almost no median separation
0.05 – 0.15             weak
0.15 – 0.30             moderate
0.30 – 0.60             good
> 0.60                  very strong
 
cohend
< 0.00                  wrong separation direction
0.00 – 0.20             negligible
0.20 – 0.50             small
0.50 – 0.80             medium
0.80 – 1.20             large
1.20 – 2.00             very large
> 2.00                  extremely strong

auc
0.50                    no separation; random
0.55 – 0.60             very weak
0.60 – 0.70             weak/moderate
0.70 – 0.80             useful
0.80 – 0.90             strong
0.90 – 0.97             very strong
> 0.97                  almost perfectly separated
< 0.50                  inverted / problematic geometry
 */

#include <Eigen/Dense>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <omp.h>

static inline void trim_cr(std::string& s) { // Removes a trailing carriage return from Windows-style text lines.
    if (!s.empty() && s.back() == '\r') s.pop_back();
}

static bool parse_doubles_row(const std::string& line, const int nDROP, int nFeat, Eigen::RowVectorXd& out) { // Parses one delimited feature row while skipping the leading metadata columns.
    out.resize(nFeat);
    int col = 0;
    int j = 0;

    const char* p = line.c_str();
    const char* end = p + line.size();

    auto read_token = [&](std::string& tok) -> bool {
        tok.clear();
        while (p < end && (*p == '\t' || *p == ',' || *p == ' ')) ++p;
        if (p >= end) return false;
        const char* start = p;
        while (p < end && *p != '\t' && *p != ',') ++p;
        tok.assign(start, p - start);
        return true;
    };

    std::string tok;
    while (read_token(tok)) {
        trim_cr(tok);
        if (tok.empty()) { col++; continue; }

        if (col >= nDROP) { // Begins storing values only after the configured metadata-column offset.
            if (j < nFeat) {
                out[j] = std::stod(tok);
                j++;
            }
        }
        col++;
        if (j == nFeat) break;
    }
    return (j == nFeat); // Accepts the row only when exactly the requested number of features was parsed.
}

static bool read_X_csv(const std::string& path, const int nDROP, int nFeat, Eigen::MatrixXd& X) { // Loads the feature matrix from TI.csv into Eigen storage.
    std::ifstream in(path);
    if (!in) return false;

    std::string line;
    if (!std::getline(in, line)) return false; // Consumes the TI.csv header before counting and parsing data rows.
    trim_cr(line);

    // Count data rows first so the Eigen matrix can be allocated once.
    std::streampos data_pos = in.tellg();
    size_t nRows = 0;
    while (std::getline(in, line)) {
        trim_cr(line);
        if (!line.empty()) nRows++;
    }
    in.clear();
    in.seekg(data_pos);

    X.resize((Eigen::Index)nRows, nFeat); // Allocates the complete feature matrix after the row count is known.

    Eigen::RowVectorXd row;
    size_t i = 0;
    while (std::getline(in, line)) {
        trim_cr(line);
        if (line.empty()) continue;
        if (!parse_doubles_row(line, nDROP, nFeat, row)) {
            std::cerr << "Failed parsing X row " << i << "\n";
            return false;
        }
        X.row((Eigen::Index)i) = row;
        i++;
    }
    return (i == nRows);
}

static bool read_Y_second_col_binary(const std::string& path, std::vector<uint8_t>& Y01) { // Loads the second BEST_POS.csv column and converts positive labels to 1 and all others to 0.
    std::ifstream in(path);
    if (!in) return false;

    std::string line;

    auto try_parse_second = [&](const std::string& ln, double& v2) -> bool {
        const char* p = ln.c_str();
        const char* end = p + ln.size();

        auto read_token = [&](std::string& tok) -> bool {
            tok.clear();
            while (p < end && (*p == '\t' || *p == ',' || *p == ' ')) ++p;
            if (p >= end) return false;
            const char* s = p;
            while (p < end && *p != '\t' && *p != ',') ++p;
            tok.assign(s, p - s);
            return true;
        };

        std::string t1, t2;
        if (!read_token(t1)) return false;
        if (!read_token(t2)) return false;
        trim_cr(t2);
        try {
            v2 = std::stod(t2);
            return true;
        } catch (...) {return false;}
    };

    // Detect whether the first BEST_POS.csv line is a header or a numeric data row.
    std::streampos pos0 = in.tellg();
    if (!std::getline(in, line)) return false;
    trim_cr(line);

    double v2 = 0.0;
    bool ok = try_parse_second(line, v2);
    if (!ok) {
        // Keep the stream after the non-numeric first line because it was a header.
    } else {
        // Rewind when the first line was numeric so it is included as data.
        in.clear();
        in.seekg(pos0);
    }

    Y01.clear();
    while (std::getline(in, line)) {
        trim_cr(line);
        if (line.empty()) continue;
        if (!try_parse_second(line, v2)) continue;
        Y01.push_back((v2 > 0.0) ? 1u : 0u); // Converts the original signed/binary label into uint8 class membership.
    }
    return !Y01.empty();
}

// TXN marking around class transitions (binary labels from BEST_poz_org.csv col2):
// For every transition between (i-1) and i where Y[i] != Y[i-1], we mark a small window:
//
//   TXN[i-1] = 2   (last sample of old class)
//   TXN[i]   = 2   (first sample of new class)
//   TXN[i-2] = 1   (one sample before boundary, if exists)
//   TXN[i+1] = 1   (one sample after boundary, if exists)
//
// Priority: 2 overrides 1, and 1 overrides 0.
// Example:
//   Y:   -1 -1 -1 -1  1  1  1  1
//   TXN:  0  1  2  3  3  2  1  0
static std::vector<uint8_t> build_TXN_from_binary_labels(const std::vector<uint8_t>& Y01) { // Builds transition-proximity weights around binary class changes.
    const size_t n = Y01.size();
    std::vector<uint8_t> TXN(n, 0u);
    if (n < 4) return TXN;

    for (size_t i = 1; i < n; ++i) {TXN[i] = 1u;};
    for (size_t i = 1; i < n; ++i) {
        if (Y01[i] != Y01[i - 1]) { // Detects a class boundary between consecutive samples.
            // boundary (i-1, i)
            TXN[i]     = 5u; // Assigns the maximum transition weight to the first sample of the new class.
            if (i + 1 < n && TXN[i + 1] < 4u){TXN[i + 1] = std::max<uint8_t>(TXN[i + 1], 4u);} // one after
            if (i + 2 < n && TXN[i + 2] < 3u){TXN[i + 2] = std::max<uint8_t>(TXN[i + 2], 3u);} // two after
            if (i + 3 < n && TXN[i + 3] < 2u){TXN[i + 3] = std::max<uint8_t>(TXN[i + 3], 2u);}
//          TXN[i - 1] = 5u;
//          if (i    >= 2 && TXN[i - 2] < 4u){TXN[i - 2] = std::max<uint8_t>(TXN[i - 2], 4u);}// one before
//          if (i    >= 3 && TXN[i - 3] < 3u){TXN[i - 3] = std::max<uint8_t>(TXN[i - 3], 3u);}// two before
//          if (i    >= 4 && TXN[i - 4] < 2u){TXN[i - 4] = std::max<uint8_t>(TXN[i - 4], 2u);}
        }
    }
    return TXN;
}


// Compute the exact median using nth_element with average O(n) complexity.
static double median_copy(std::vector<double> v) { // Returns the exact median of a copied distance vector without fully sorting it.
    const size_t n = v.size();
    if (n == 0) return std::nan("");
    const size_t mid = n / 2;

    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double m2 = v[mid];

    if (n % 2 == 1) {
        return m2;
    } else {
        // need max of lower half
        auto it = std::max_element(v.begin(), v.begin() + mid);
        return 0.5 * (*it + m2);
    }
}

// Compute the exact AUC-like separation score from Mann-Whitney ranks with averaged ties.
static double auc_mann_whitney(const std::vector<double>& same, const std::vector<double>& diff) { // Measures whether same-class distances tend to rank below different-class distances.
    const size_t ns = same.size();
    const size_t nd = diff.size();
    if (ns == 0 || nd == 0) return std::nan("");

    struct Item { double v; uint8_t y; };
    std::vector<Item> z;
    z.reserve(ns + nd);
    for (double v : same) z.push_back({v, 1});
    for (double v : diff) z.push_back({v, 0});

    std::stable_sort(z.begin(), z.end(), [](const Item& a, const Item& b){ return a.v < b.v; }); // Sorts combined distances while preserving deterministic ordering for ties.

    // Accumulate the rank sum for same-class distances using one-based average ranks for ties.
    double R1 = 0.0;
    size_t i = 0;
    while (i < z.size()) {
        size_t j = i + 1;
        while (j < z.size() && z[j].v == z[i].v) j++;

        // Average the one-based ranks occupied by the tied values from i through j-1.
        const double avg_rank = 0.5 * (double(i + 1) + double(j));
        size_t cnt1 = 0;
        for (size_t k = i; k < j; ++k) cnt1 += (z[k].y == 1);

        R1 += avg_rank * double(cnt1);
        i = j;
    }

    const double U1 = R1 - double(ns) * (double(ns) + 1.0) / 2.0;
    return 1.0 - U1 / (double(ns) * double(nd));
}

int main(int argc, char** argv) { // Loads data, computes per-sample class-separation statistics, and writes SIM.csv.
// nFeat is the number of feature columns read from TI.csv after dropping metadata columns.
    if (argc < 5) {
        std::cerr
          << "Usage:\n"
          << "    sim TI.csv BEST_POS.csv nFeat block\n"
          << "  ./sim TI.csv BEST_POS.csv 128   128\n";
        return 1;
    }
    const int nDROP = 6; // Skips timestamp and raw OHLCV metadata columns before similarity calculations.
    const std::string xPath = argv[1];
    const std::string yPath = argv[2];
    const int nFeat = std::stoi(argv[3]);   // Number of retained feature columns after dropping the first 6 metadata columns.
    const int block = std::stoi(argv[4]);   // Number of query rows processed per cosine-similarity matrix block.
    //const std::string outPath = argv[5];

    Eigen::MatrixXd X;
    std::vector<uint8_t> Y;
    std::vector<uint8_t> TXN;

    std::cerr << "Reading X (drop first 6 cols)...\n";
    if (!read_X_csv(xPath, nDROP, nFeat, X)) { // Aborts when the feature matrix cannot be parsed correctly.
        std::cerr << "Failed reading X\n";
        return 1;
    }

    std::cerr << "Reading Y (2nd col, >0 => 1 else 0)...\n";
    if (!read_Y_second_col_binary(yPath, Y)) {
        std::cerr << "Failed reading Y\n";
        return 1;
    }

    TXN = build_TXN_from_binary_labels(Y); // Derives transition-aware sample annotations directly from the label sequence.

    const size_t nDATA = (size_t)X.rows();
    if (Y.size() != nDATA) {
        std::cerr << "Y length (" << Y.size() << ") != X rows (" << nDATA << ")\n";
        return 1;
    }
    std::cerr << "Loaded " << nDATA << " samples with " << nFeat << " features.\n";
    // Allocate the row-major output table containing ten statistics per input sample.
    // 0:m, 1:mean_same, 2:mean_diff, 3:med_same, 4:med_diff,
    // 5:dmean(diff-same), 6:dmed(diff-same), 7:cohend, 8:auc, 9:TXN
    std::vector<double> OUT(nDATA * 10, std::nan("")); // Preallocates ten output statistics for every sample.

    // Normalize each feature row to unit Euclidean length before cosine-similarity calculation.
    Eigen::VectorXd norms((Eigen::Index)nDATA);
    #pragma omp parallel for
    for (long i = 0; i < (long)nDATA; ++i) {
        norms[i] = std::sqrt(X.row(i).squaredNorm()); // Computes each row's Euclidean norm for cosine normalization.
    }
    for (size_t i = 0; i < nDATA; ++i) {
        if (norms[(Eigen::Index)i] == 0.0) {
            std::cerr << "Row " << i << " has zero norm.\n";
//            return 1;
            continue;
        }
        X.row((Eigen::Index)i) /= norms[(Eigen::Index)i]; // Converts each non-zero feature row to unit length.
    }

    /*std::ofstream out(outPath);
    if (!out) {
        std::cerr << "Failed to open output: " << outPath << "\n";
        return 1;
    } */

    //out << "m,mean_same,mean_diff,med_same,med_diff,dmean(diff-same),dmed(diff-same),cohend,auc,TXN\n";

    // Process query samples in blocks so cosine similarities are computed with bounded matrix memory.
    for (size_t i0 = 0; i0 < nDATA; i0 += (size_t)block) {
        const size_t i1 = std::min(i0 + (size_t)block, nDATA);
        const size_t B  = i1 - i0;

        Eigen::MatrixXd XB = X.middleRows((Eigen::Index)i0, (Eigen::Index)B);
        Eigen::MatrixXd S  = XB * X.transpose(); // (B x nDATA), cosine similarity

        #pragma omp parallel for
        for (long bi = 0; bi < (long)B; ++bi) {
            const size_t m = i0 + (size_t)bi;
            const uint8_t ym = Y[m];

            // Partition exact cosine distances into same-class and different-class groups.
            std::vector<double> d_same;
            std::vector<double> d_diff;
            d_same.reserve(nDATA / 2);
            d_diff.reserve(nDATA / 2);

            for (size_t n = 0; n < nDATA; ++n) {
                const double dist = 1.0 - S((Eigen::Index)bi, (Eigen::Index)n); // Converts cosine similarity to cosine distance.
                if (Y[n] == ym) d_same.push_back(dist); // Collects distances to samples sharing the current label.
                else            d_diff.push_back(dist); // Collects distances to samples belonging to the opposite label.
            }

            const size_t ns = d_same.size();
            const size_t nd = d_diff.size();

            auto mean_of = [](const std::vector<double>& v)->double{
                if (v.empty()) return std::nan("");
                double s = 0.0;
                for (double x : v) s += x;
                return s / double(v.size());
            };
            auto std_of = [](const std::vector<double>& v, double mean)->double{
                if (v.size() < 2) return std::nan("");
                double s = 0.0;
                for (double x : v) { double d = x - mean; s += d*d; }
                return std::sqrt(s / double(v.size() - 1));
            };

            const double M1 = mean_of(d_same);
            const double M2 = mean_of(d_diff);

            const double MED1 = median_copy(d_same);
            const double MED2 = median_copy(d_diff);

            const double DMEAN = M2 - M1; // Measures mean separation between different-class and same-class distances.
            const double DMED  = MED2 - MED1; // Measures median separation between different-class and same-class distances.

            double COHEND = 0;//std::nan("");
            if (ns >= 2 && nd >= 2 && std::isfinite(M1) && std::isfinite(M2)) {
                const double s1 = std_of(d_same, M1);
                const double s2 = std_of(d_diff, M2);
                if (std::isfinite(s1) && std::isfinite(s2)) {
                    const double sp = std::sqrt(((double(ns-1)*s1*s1) + (double(nd-1)*s2*s2)) / double(ns+nd-2));
                    if (sp > 0.0) COHEND = (M2 - M1) / sp; // Computes Cohen's d using the pooled within-group standard deviation.
                }
            }

            const double AUC = auc_mann_whitney(d_same, d_diff); // Computes the rank-based class-separation score for the current sample.
           // #pragma omp critical
            /*out << m << ","
                << M1 << "," << M2 << ","
                << MED1 << "," << MED2 << ","
                << DMEAN << "," << DMED << ","
                << COHEND << "," << AUC << "," << (int)TXN[m] << "\n"; */
            
            
            // Store thread-local results in the preallocated output array; file I/O is deferred until after parallel work.
            const size_t base = m * 10;
            OUT[base + 0] = (double)m;
            OUT[base + 1] = M1;
            OUT[base + 2] = M2;
            OUT[base + 3] = MED1;
            OUT[base + 4] = MED2;
            OUT[base + 5] = DMEAN;
            OUT[base + 6] = DMED;
            OUT[base + 7] = COHEND;
            OUT[base + 8] = AUC;
            OUT[base + 9] = (double)TXN[m];
        }
        std::cerr << "Processed " << i1 << " / " << nDATA << "\n";
    }
    

    const std::string outPath1 = "SIM.csv"; // Writes results to the canonical SIM.csv filename consumed by the Python weighting pipeline.
    std::ofstream dosya(outPath1);
    if (!dosya) {
        std::cerr << "Failed to open output: " << outPath1 << "\n";
        return 1;
    }
    dosya << "m,mean_same,mean_diff,med_same,med_diff,dmean(diff-same),dmed(diff-same),cohend,auc,TXN\n";
    for (size_t m = 0; m < nDATA; ++m) {
        const size_t base = m * 10;
        dosya << (long long)m;
        for (int c = 1; c < 10; ++c) {dosya << "," << OUT[base + (size_t)c];} // Writes all nine derived statistics after the sample index.
        dosya << "\n";
    }
    return 0;
}
