// =============================================================================
//  SmogCast -- Phase 1 Serial Baseline  (CC425 PDC, CCP-1 SmogCast)
// =============================================================================
//  Implements the instructor-specified discrete update for the 2D PM2.5
//  advection-diffusion-decay-emission model:
//
//      dC/dt + u dC/dx + v dC/dy = K * grad^2(C) - lambda*C + S(x,y,t)
//
//      C(i,j)^{n+1} = C(i,j)^n + dt * [ K*(C(i+1,j)+C(i-1,j)+C(i,j+1)+C(i,j-1)
//                                        - 4*C(i,j)) / dx^2
//                                        - A(i,j)              (upwind advection)
//                                        - lambda*C(i,j)
//                                        + S(i,j) ]
//
//  This is the REFERENCE SERIAL IMPLEMENTATION required by A1.3. It is the
//  baseline against which the OpenMP / MPI / CUDA versions in Phase 2 are
//  checked for correctness, and it is timed and profiled for A1.4.
//
//  It purposely contains NO OpenMP pragmas, NO MPI calls and NO CUDA code:
//  Phase 1 explicitly requires an unparallelized reference first.
//
//  Build :  g++ -O2 -std=c++17 -Wall -o smogcast_serial smogcast_serial.cpp
//  Run   :  ./smogcast_serial --input SmogCast_Dataset --output output --dx 1000
//
//  See README.md for the full list of assumptions this program depends on
//  (decay rate, boundary condition, grid spacing) -- the instructor's data
//  generator and CCP brief do not fix all of them, so each one is recorded
//  here and in 01_Problem_Analysis.pdf / 02_Decomposition_Design.pdf.
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double seconds_since(const Clock::time_point& t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// -----------------------------------------------------------------------
// 1. Configuration -- every assumed constant lives here, in one place,
//    so a grader (or a teammate) can see and override every assumption.
// -----------------------------------------------------------------------
struct Config {
    // --- Problem size (overridden by metadata.json if present) ---
    int    rows   = 64;
    int    cols   = 64;
    int    hours  = 48;

    // --- Physical constants fixed BY THE CCP BRIEF (not assumed) ---
    double K      = 50.0;   // diffusion coefficient, m^2/s
    double u_bound = 3.0;   // assumed |u| upper bound used for the stability test, m/s
    double v_bound = 3.0;   // assumed |v| upper bound used for the stability test, m/s
    double cfl_safety = 0.9; // safety factor in the given stability formula

    // --- ASSUMPTION (A1): decay rate lambda is not given a numeric value
    //     anywhere in the brief or the dataset guide. We assume a 24-hour
    //     e-folding-ish removal (dry deposition + chemical loss), documented
    //     in 01_Problem_Analysis.pdf as an open assumption pending
    //     instructor confirmation. Override with --lambda.
    double lambda = 1.157e-5;     // s^-1  (ln(2)/24h roughly -> ~24h half-life)

    // --- ASSUMPTION (A2): grid spacing dx is not produced by the dataset
    //     generator (it only fixes ROWS/COLS, not a physical size). The CCP
    //     brief's Tier S uses dx = 1000 m for a 120x120 domain; we default
    //     to that and let the operator pass the true tier spacing.
    double dx = 1000.0;    // metres, override with --dx

    // --- ASSUMPTION (A3): boundary condition. The brief says crop-burning
    //     inflow enters "across the eastern boundary" but does not specify
    //     a mathematical boundary condition for the diffusion/advection
    //     stencil at any edge. We assume zero-gradient (Neumann) edges,
    //     i.e. a missing neighbour is replaced by the edge cell's own
    //     value, and let the eastern inflow enter purely through the
    //     emission/source field S supplied in hourly_forcing.csv (which is
    //     where the instructor's generator encodes spatial emission
    //     structure). This keeps the stencil itself simple and matches
    //     "why in-place updating / which BC" being an explicit open
    //     question for A1.2.
    // (No numeric parameter needed -- behaviour is in applyBoundary().)

    // --- Advisory thresholds used for the hourly exceedance counts (R3) ---
    double threshold_low  = 150.0; // ug/m3
    double threshold_high = 250.0; // ug/m3
    int    top_k_hotspots = 20;

    std::string input_dir  = "SmogCast_Dataset";
    std::string output_dir = "output";

    // Tracks which fields the operator explicitly set on the command line,
    // so metadata.json can fill in defaults WITHOUT clobbering an explicit
    // --rows/--cols/--hours override.
    bool rows_explicit = false, cols_explicit = false, hours_explicit = false;
};

// -----------------------------------------------------------------------
// 2. Flattened row-major grid.  row = north-south (y), col = east-west (x).
//    Column index increases eastward, matching "eastern boundary inflow".
// -----------------------------------------------------------------------
class Grid {
public:
    int rows, cols;
    std::vector<double> v;

    Grid(int r = 0, int c = 0) : rows(r), cols(c), v((size_t)r * c, 0.0) {}

    inline double& at(int i, int j)       { return v[(size_t)i * cols + j]; }
    inline double  at(int i, int j) const { return v[(size_t)i * cols + j]; }
};

// Neumann (zero-gradient) boundary: an out-of-range neighbour is replaced
// by clamping the index back onto the grid (ASSUMPTION A3 above).
static inline int clampIndex(int idx, int lo, int hi) {
    if (idx < lo) return lo;
    if (idx > hi) return hi;
    return idx;
}

// -----------------------------------------------------------------------
// 3. Minimal metadata.json reader (no JSON library dependency).
//    Only pulls the few integer fields the serial program needs.
// -----------------------------------------------------------------------
static bool tryReadMetadata(const std::string& path, Config& cfg) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();

    auto grabInt = [&](const std::string& key, int& dst) {
        std::regex re("\"" + key + "\"\\s*:\\s*(-?[0-9]+)");
        std::smatch m;
        if (std::regex_search(text, m, re)) dst = std::stoi(m[1].str());
    };
    if (!cfg.rows_explicit)  grabInt("rows", cfg.rows);
    if (!cfg.cols_explicit)  grabInt("columns", cfg.cols);
    if (!cfg.hours_explicit) grabInt("simulation_hours", cfg.hours);
    return true;
}

// -----------------------------------------------------------------------
// 4. CSV readers
// -----------------------------------------------------------------------

// initial_conditions.csv : row,col,pm25_ug_m3
static void loadInitialConditions(const std::string& path, Grid& g) {
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open initial conditions file: " + path +
            "\nRun the instructor's generate_smogcast_dataset.py first.");

    std::string line;
    std::getline(f, line); // header
    long filled = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ls(line);
        std::string tok;
        int row, col; double val;
        std::getline(ls, tok, ','); row = std::stoi(tok);
        std::getline(ls, tok, ','); col = std::stoi(tok);
        std::getline(ls, tok, ','); val = std::stod(tok);
        if (row < 0 || row >= g.rows || col < 0 || col >= g.cols)
            throw std::runtime_error("initial_conditions.csv cell (" +
                std::to_string(row) + "," + std::to_string(col) +
                ") is outside the configured grid (" + std::to_string(g.rows) +
                "x" + std::to_string(g.cols) + "). Check --rows/--cols or metadata.json.");
        g.at(row, col) = val;
        ++filled;
    }
    if (filled != (long)g.rows * g.cols)
        throw std::runtime_error("initial_conditions.csv has " + std::to_string(filled) +
            " records but the grid needs " + std::to_string((long)g.rows * g.cols) +
            ". Dataset and configured grid size do not match.");
}

// Streams hourly_forcing.csv one hour-block at a time. The instructor's
// generator writes records in (hour, row, col) nested-loop order, so each
// hour's block is exactly rows*cols consecutive lines in row-major order.
// We rely on that ordering (and defensively verify it) instead of loading
// the whole 48-hour file into memory, so the same code scales to the
// larger CCP tiers without changing a single line.
class ForcingStream {
public:
    ForcingStream(const std::string& path, int rows, int cols)
        : rows_(rows), cols_(cols), f_(path) {
        if (!f_.is_open())
            throw std::runtime_error("Cannot open hourly forcing file: " + path +
                "\nRun the instructor's generate_smogcast_dataset.py first.");
        std::string header;
        std::getline(f_, header); // discard header
    }

    // Reads the next hour's block into emission/windU/windV (row-major,
    // size rows*cols each). Returns false at end of file.
    bool nextHour(int expectedHour,
                  std::vector<double>& emission,
                  std::vector<double>& windU,
                  std::vector<double>& windV) {
        emission.assign((size_t)rows_ * cols_, 0.0);
        windU.assign((size_t)rows_ * cols_, 0.0);
        windV.assign((size_t)rows_ * cols_, 0.0);

        std::string line;
        long count = 0;
        long need = (long)rows_ * cols_;
        while (count < need && std::getline(f_, line)) {
            if (line.empty()) continue;
            std::stringstream ls(line);
            std::string tok;
            int hour, row, col;
            double emis, wu, wv, temp, hum;
            std::getline(ls, tok, ','); hour = std::stoi(tok);
            std::getline(ls, tok, ','); row  = std::stoi(tok);
            std::getline(ls, tok, ','); col  = std::stoi(tok);
            std::getline(ls, tok, ','); emis = std::stod(tok);
            std::getline(ls, tok, ','); wu   = std::stod(tok);
            std::getline(ls, tok, ','); wv   = std::stod(tok);
            std::getline(ls, tok, ','); temp = std::stod(tok);  (void)temp;
            std::getline(ls, tok, ','); hum  = std::stod(tok);  (void)hum;
            // temperature_c / relative_humidity_pct are read but not used by
            // the discrete update equation given in the CCP brief; they are
            // kept available here for a future model extension.

            if (hour != expectedHour)
                throw std::runtime_error("hourly_forcing.csv is not in the expected "
                    "(hour,row,col) order: found hour " + std::to_string(hour) +
                    " while reading hour " + std::to_string(expectedHour) + ".");

            size_t idx = (size_t)row * cols_ + col;
            if (row < 0 || row >= rows_ || col < 0 || col >= cols_)
                throw std::runtime_error("hourly_forcing.csv cell out of grid bounds at hour " +
                    std::to_string(hour));
            emission[idx] = emis;
            windU[idx]    = wu;
            windV[idx]    = wv;
            ++count;
        }
        if (count == 0) return false; // EOF, nothing left
        if (count != need)
            throw std::runtime_error("hourly_forcing.csv hour " + std::to_string(expectedHour) +
                " has " + std::to_string(count) + " records, expected " + std::to_string(need));
        return true;
    }

private:
    int rows_, cols_;
    std::ifstream f_;
};

// -----------------------------------------------------------------------
// 5. Stability-limited time step (given exactly by the CCP brief):
//       dt <= 0.9 / ( (|u|max + |v|max)/dx + 4K/dx^2 )
//    We then pick the largest dt <= dt_max that divides 3600 s into a
//    whole number of sub-steps ("rounded down so an integer number of
//    steps fills each hour").
// -----------------------------------------------------------------------
static void computeTimeStep(const Config& cfg, double& dt, int& stepsPerHour) {
    double denom = (cfg.u_bound + cfg.v_bound) / cfg.dx +
                   4.0 * cfg.K / (cfg.dx * cfg.dx);
    double dt_max = cfg.cfl_safety / denom;
    if (dt_max <= 0.0)
        throw std::runtime_error("Computed non-positive stable time step; check dx/K.");
    stepsPerHour = (int)std::ceil(3600.0 / dt_max); // enough steps to keep dt <= dt_max
    if (stepsPerHour < 1) stepsPerHour = 1;
    dt = 3600.0 / stepsPerHour;
}

// -----------------------------------------------------------------------
// 6. One explicit stencil sub-step. current is read-only, next is
//    write-only (double buffering): this is why an in-place update would
//    be unsafe (A1.2) -- a cell could read a neighbour that this same
//    sweep had already overwritten.
// -----------------------------------------------------------------------
static void stepGrid(const Grid& current, Grid& next, const Config& cfg, double dt,
                      const std::vector<double>& emission_ug_m3_h,
                      const std::vector<double>& windU,
                      const std::vector<double>& windV) {
    const int R = current.rows, Cn = current.cols;
    const double dx = cfg.dx;
    const double inv_dx2 = 1.0 / (dx * dx);

    for (int i = 0; i < R; ++i) {
        int ip = clampIndex(i + 1, 0, R - 1);
        int im = clampIndex(i - 1, 0, R - 1);
        for (int j = 0; j < Cn; ++j) {
            int jp = clampIndex(j + 1, 0, Cn - 1);
            int jm = clampIndex(j - 1, 0, Cn - 1);

            double c   = current.at(i, j);
            double cE  = current.at(i, jp);   // east  neighbour (j+1)
            double cW  = current.at(i, jm);   // west  neighbour (j-1)
            double cS  = current.at(ip, j);   // south neighbour (i+1)
            double cN  = current.at(im, j);   // north neighbour (i-1)

            // --- Diffusion: 5-point Laplacian ---
            double diffusion = cfg.K * (cE + cW + cS + cN - 4.0 * c) * inv_dx2;

            // --- First-order upwind advection ---
            size_t idx = (size_t)i * Cn + j;
            double u = windU[idx];
            double w = windV[idx];
            double dCdx = (u >= 0.0) ? (c - cW) / dx : (cE - c) / dx;
            double dCdy = (w >= 0.0) ? (c - cN) / dx : (cS - c) / dx;
            double advection = u * dCdx + w * dCdy;

            // --- Decay ---
            double decay = cfg.lambda * c;

            // --- Emission source ---
            // emission_ug_m3_h is expressed per HOUR; the model needs a
            // per-second rate S so that multiplying by dt (seconds) gives
            // the correct contribution for this sub-step.
            double S_per_second = emission_ug_m3_h[idx] / 3600.0;

            double value = c + dt * (diffusion - advection - decay + S_per_second);
            if (value < 0.0) value = 0.0; // PM2.5 concentration cannot be negative
            next.at(i, j) = value;
        }
    }
}

// -----------------------------------------------------------------------
// 7. Hourly statistics required for the advisory product (R5) at grid
//    level. District/population aggregation is deferred (ASSUMPTION A4):
//    the instructor's generator in hand does not supply a district mask
//    or population grid, so these functions operate on raw cells and can
//    be fed a district-id array later without touching the stencil code.
// -----------------------------------------------------------------------
struct HourlyStats {
    int hour;
    double mean;
    double max_val;
    long   count_gt_low;
    long   count_gt_high;
};

static HourlyStats computeStats(const Grid& g, int hour, const Config& cfg) {
    HourlyStats s{hour, 0.0, -1e18, 0, 0};
    double sum = 0.0;
    for (double val : g.v) {
        sum += val;
        if (val > s.max_val) s.max_val = val;
        if (val > cfg.threshold_low)  ++s.count_gt_low;
        if (val > cfg.threshold_high) ++s.count_gt_high;
    }
    s.mean = sum / (double)g.v.size();
    return s;
}

static std::vector<std::pair<double, size_t>> topHotspots(const Grid& g, int k) {
    std::vector<std::pair<double, size_t>> all;
    all.reserve(g.v.size());
    for (size_t idx = 0; idx < g.v.size(); ++idx) all.emplace_back(g.v[idx], idx);
    k = std::min<int>(k, (int)all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; });
    all.resize(k);
    return all;
}

// -----------------------------------------------------------------------
// 8. Output writers
// -----------------------------------------------------------------------
static void writeHourlyStats(const std::string& path, const std::vector<HourlyStats>& stats) {
    std::ofstream f(path);
    f << "hour,mean_pm25_ug_m3,max_pm25_ug_m3,count_gt_" << 150 << ",count_gt_" << 250 << "\n";
    f << std::fixed << std::setprecision(6);
    for (const auto& s : stats)
        f << s.hour << "," << s.mean << "," << s.max_val << ","
          << s.count_gt_low << "," << s.count_gt_high << "\n";
}

static void writeFinalGrid(const std::string& path, const Grid& g) {
    std::ofstream f(path);
    f << "row,col,pm25_ug_m3\n";
    f << std::fixed << std::setprecision(6);
    for (int i = 0; i < g.rows; ++i)
        for (int j = 0; j < g.cols; ++j)
            f << i << "," << j << "," << g.at(i, j) << "\n";
}

static void writeHotspots(const std::string& path,
                          const std::vector<std::pair<double, size_t>>& hs, int cols) {
    std::ofstream f(path);
    f << "rank,row,col,pm25_ug_m3\n";
    for (size_t r = 0; r < hs.size(); ++r) {
        size_t idx = hs[r].second;
        int row = (int)(idx / cols), col = (int)(idx % cols);
        f << (r + 1) << "," << row << "," << col << "," << std::fixed
          << std::setprecision(6) << hs[r].first << "\n";
    }
}

// -----------------------------------------------------------------------
// 9. Command-line parsing
// -----------------------------------------------------------------------
static void parseArgs(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if      (a == "--input")  cfg.input_dir  = nextVal("--input");
        else if (a == "--output") cfg.output_dir = nextVal("--output");
        else if (a == "--rows")   { cfg.rows  = std::stoi(nextVal("--rows"));  cfg.rows_explicit  = true; }
        else if (a == "--cols")   { cfg.cols  = std::stoi(nextVal("--cols"));  cfg.cols_explicit  = true; }
        else if (a == "--hours")  { cfg.hours = std::stoi(nextVal("--hours")); cfg.hours_explicit = true; }
        else if (a == "--dx")     cfg.dx     = std::stod(nextVal("--dx"));
        else if (a == "--K")      cfg.K      = std::stod(nextVal("--K"));
        else if (a == "--lambda") cfg.lambda = std::stod(nextVal("--lambda"));
        else if (a == "-h" || a == "--help") {
            std::cout <<
                "Usage: smogcast_serial [--input DIR] [--output DIR] [--dx METRES]\n"
                "                        [--rows N] [--cols N] [--hours N]\n"
                "                        [--K value] [--lambda value]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }
}

// -----------------------------------------------------------------------
// 10. main() -- the serial reference workflow (A1.3):
//     read grid -> for each hour: read forcing -> sub-step stencil ->
//     record stats -> repeat -> write outputs -> report timing (A1.4).
// -----------------------------------------------------------------------
int main(int argc, char** argv) {
    try {
        Config cfg;
        parseArgs(argc, argv, cfg);

        std::string metaPath = cfg.input_dir + "/metadata.json";
        bool hadMeta = tryReadMetadata(metaPath, cfg);

        std::cout << "=== SmogCast Phase 1 Serial Baseline ===\n";
        std::cout << "Grid: " << cfg.rows << " x " << cfg.cols
                   << (hadMeta ? " (from metadata.json)" : " (default; metadata.json not found)")
                   << "\nHours: " << cfg.hours << "   dx: " << cfg.dx << " m   K: " << cfg.K
                   << " m^2/s   lambda: " << cfg.lambda << " s^-1\n";

        double dt; int stepsPerHour;
        computeTimeStep(cfg, dt, stepsPerHour);
        std::cout << "Stable dt = " << dt << " s, " << stepsPerHour << " sub-steps/hour\n\n";

        auto t_total0 = Clock::now();

        // --- I/O: initial conditions ---
        auto t_io0 = Clock::now();
        Grid current(cfg.rows, cfg.cols), next(cfg.rows, cfg.cols);
        loadInitialConditions(cfg.input_dir + "/initial_conditions.csv", current);
        double t_io_init = seconds_since(t_io0);

        ForcingStream forcing(cfg.input_dir + "/hourly_forcing.csv", cfg.rows, cfg.cols);

        std::vector<HourlyStats> stats;
        stats.reserve(cfg.hours);

        double t_io_forcing = 0.0, t_compute = 0.0;
        std::vector<double> emission, windU, windV;

        for (int h = 0; h < cfg.hours; ++h) {
            auto t_f0 = Clock::now();
            bool ok = forcing.nextHour(h, emission, windU, windV);
            t_io_forcing += seconds_since(t_f0);
            if (!ok)
                throw std::runtime_error("hourly_forcing.csv ended before hour " + std::to_string(h));

            auto t_c0 = Clock::now();
            for (int s = 0; s < stepsPerHour; ++s) {
                stepGrid(current, next, cfg, dt, emission, windU, windV);
                std::swap(current, next); // current always holds the latest state
            }
            t_compute += seconds_since(t_c0);

            stats.push_back(computeStats(current, h, cfg));
        }

        double t_total = seconds_since(t_total0);

        // --- Outputs ---
        auto t_out0 = Clock::now();
        std::string outDir = cfg.output_dir;
        std::filesystem::create_directories(outDir);
        writeHourlyStats(outDir + "/hourly_stats.csv", stats);
        writeFinalGrid(outDir + "/final_grid.csv", current);
        auto hs = topHotspots(current, cfg.top_k_hotspots);
        writeHotspots(outDir + "/top_hotspots_final_hour.csv", hs, cfg.cols);
        double t_io_out = seconds_since(t_out0);

        // --- Baseline characterization summary (feeds 04_Baseline_Performance.pdf) ---
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Final hour mean PM2.5: " << stats.back().mean << " ug/m3,"
                   << " max: " << stats.back().max_val << " ug/m3\n";
        std::cout << "\n--- Timing breakdown ---\n";
        std::cout << "Initial conditions I/O : " << t_io_init     << " s\n";
        std::cout << "Hourly forcing I/O     : " << t_io_forcing  << " s\n";
        std::cout << "Stencil computation    : " << t_compute     << " s\n";
        std::cout << "Output writing         : " << t_io_out      << " s\n";
        std::cout << "Total wall-clock       : " << t_total       << " s\n";
        std::cout << "\nOutputs written to " << outDir << "/\n";
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
