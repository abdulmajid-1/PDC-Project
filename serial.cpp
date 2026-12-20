// ============================================================================
//  SmogCast - Phase 1 serial baseline (reference implementation)
// ============================================================================
//  WHAT THIS PROGRAM DOES
//  ----------------------
//  It forecasts PM2.5 pollution over a square grid of cells for 48 hours.
//  Every simulated hour is split into several small time steps. In every time
//  step, each cell gets a new concentration calculated from:
//      - its own old value,
//      - its 4 neighbours (north, south, west, east)   -> "5-point stencil",
//      - the wind at that cell                          -> advection,
//      - the emissions at that cell                     -> source.
//
//  THE FORMULA (given in the CCP statement)
//  ----------------------------------------
//      new = old + dt * (  diffusion  -  advection  -  decay  +  emission )
//
//      diffusion = K * (north + south + west + east - 4*old) / dx^2
//      advection = u * (change of concentration along x)
//                + v * (change of concentration along y)
//                  (first-order "upwind": look at the neighbour the wind
//                   is coming FROM)
//      decay     = lambda * old
//      emission  = S  (the input file gives it per hour, we need per second)
//
//  TWO ARRAYS ("double buffering")
//  -------------------------------
//  We read the old values from one array ("current") and write the new values
//  into a second array ("next"). Only after EVERY cell is finished do we swap
//  them. If we wrote into the same array, a cell could read a neighbour that
//  was already updated in the same step, which gives a wrong answer.
//
//  USAGE
//  -----
//      serial <dataset_dir> [reps=1] [output_dir=out] [dx_m=auto] [lambda=2e-5] [K=50] [--ccp-dt]
//
//      dataset_dir : folder with initial_conditions.csv and hourly_forcing.csv
//      reps        : how many times to run (timed) the whole simulation
//      output_dir  : where result files are written
//      dx_m        : cell size in metres (default: 120 km / number of columns)
//      lambda      : decay rate in 1/s  (ASSUMPTION - not given in the CCP)
//      K           : diffusion coefficient in m^2/s (given: 50)
//      --ccp-dt    : use the CCP's worst-case wind (3 m/s) when choosing dt,
//                    instead of the actual maximum wind in the data
//
//  FILES WRITTEN (in output_dir)
//  -----------------------------
//      hourly_stats.csv   : per hour: mean, max, cells above 150 and 250 ug/m3
//      final_field.csv    : the full concentration grid after hour 48
//      top20_hotspots.csv : the 20 highest cells after hour 48
// ============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#ifdef _WIN32
#include <direct.h>
#define MAKE_DIRECTORY(path) _mkdir(path)
#else
#include <sys/stat.h>
#define MAKE_DIRECTORY(path) mkdir(path, 0755)
#endif

using namespace std;
using Clock = chrono::steady_clock;


// ============================================================================
//  1. CONSTANTS AND SETTINGS
// ============================================================================

static const double DOMAIN_SIZE_METRES = 120000.0;   // the region is 120 km x 120 km (CCP)
static const double THRESHOLD_LOW      = 150.0;      // advisory threshold 1, ug/m3 (CCP)
static const double THRESHOLD_HIGH     = 250.0;      // advisory threshold 2, ug/m3 (CCP)
static const int    SECONDS_PER_HOUR   = 3600;
static const double CCP_WORST_CASE_WIND = 3.0;       // |u|, |v| <= 3 m/s in the CCP statement
static const double STABILITY_FACTOR   = 0.9;        // the 0.9 in the CCP stability formula

// All values that describe the problem and the time stepping.
struct Settings {
    int    rows = 0;                // number of grid rows    (found from the data)
    int    cols = 0;                // number of grid columns (found from the data)
    int    hours = 48;              // simulated hours

    double cell_size = 0;           // dx in metres (same in x and y)
    double diffusion_K = 50.0;      // K in m^2/s (given in the CCP)
    double decay_lambda = 2e-5;     // lambda in 1/s  (ASSUMPTION, not given)

    double dt = 0;                  // length of one time step in seconds
    int    steps_per_hour = 0;      // how many time steps make one hour
};

// Hourly inputs for ALL hours. Value for (hour h, row i, column j) is stored at
// index  h * (rows*cols) + i * cols + j.
struct HourlyForcing {
    vector<double> emission;        // ug/m3 per HOUR
    vector<double> wind_u;          // m/s, along the columns (west -> east when positive)
    vector<double> wind_v;          // m/s, along the rows    (north -> south when positive)
};

// Summary numbers computed once per simulated hour.
struct HourlySummary {
    double sum = 0;                 // sum of all cells (mean = sum / number of cells)
    double max = 0;                 // highest concentration
    long   cells_above_low = 0;     // number of cells above THRESHOLD_LOW
    long   cells_above_high = 0;    // number of cells above THRESHOLD_HIGH
};

// Used only to measure where the time goes (written by simulate()).
static double g_seconds_in_stencil = 0;
static double g_seconds_in_summaries = 0;
// Receives the summary values so the compiler cannot delete that work when
// no output file is written. It has no other purpose.
static volatile double g_keep_work_alive = 0;


// ============================================================================
//  2. READING THE INPUT FILES
// ============================================================================

// Reads up to `max_count` comma-separated numbers from one text line.
// Returns how many numbers were found.
static int parse_numbers_from_line(char* line, double* numbers, int max_count) {
    int found = 0;
    char* position = line;
    while (found < max_count && *position != '\0') {
        char* end_of_number;
        double value = strtod(position, &end_of_number);
        if (end_of_number == position) break;          // no more numbers
        numbers[found++] = value;
        position = end_of_number;
        if (*position == ',') position++;              // skip the comma
    }
    return found;
}

// Reads initial_conditions.csv (columns: row, col, pm25).
// Also discovers the grid size from the largest row and column index.
// Returns false if something is wrong with the file.
static bool read_initial_conditions(const string& folder, Settings& settings,
                                    vector<double>& initial_field) {
    FILE* file = fopen((folder + "/initial_conditions.csv").c_str(), "r");
    if (!file) { fprintf(stderr, "cannot open initial_conditions.csv\n"); return false; }

    char line[256];
    if (!fgets(line, sizeof line, file)) return false;       // skip the header line

    vector<int> row_list, col_list;
    vector<double> value_list;
    int largest_row = -1, largest_col = -1;
    double numbers[3];

    while (fgets(line, sizeof line, file)) {
        if (parse_numbers_from_line(line, numbers, 3) < 3) continue;
        int row = (int)numbers[0];
        int col = (int)numbers[1];
        row_list.push_back(row);
        col_list.push_back(col);
        value_list.push_back(numbers[2]);
        largest_row = max(largest_row, row);
        largest_col = max(largest_col, col);
    }
    fclose(file);

    settings.rows = largest_row + 1;
    settings.cols = largest_col + 1;
    if ((size_t)settings.rows * settings.cols != value_list.size()) {
        fprintf(stderr, "initial file size mismatch\n");
        return false;
    }

    // Put every value at its (row, col) position in one flat array.
    initial_field.assign(value_list.size(), 0.0);
    for (size_t n = 0; n < value_list.size(); n++)
        initial_field[(size_t)row_list[n] * settings.cols + col_list[n]] = value_list[n];
    return true;
}

// Reads hourly_forcing.csv (columns: hour, row, col, emission, wind_u, wind_v,
// temperature, humidity). Temperature and humidity are not used by the model.
static bool read_hourly_forcing(const string& folder, const Settings& settings,
                                HourlyForcing& forcing) {
    FILE* file = fopen((folder + "/hourly_forcing.csv").c_str(), "r");
    if (!file) { fprintf(stderr, "cannot open hourly_forcing.csv\n"); return false; }

    const size_t cells_per_hour = (size_t)settings.rows * settings.cols;
    const size_t total_values   = cells_per_hour * settings.hours;
    forcing.emission.assign(total_values, 0.0);
    forcing.wind_u.assign(total_values, 0.0);
    forcing.wind_v.assign(total_values, 0.0);

    char line[256];
    if (!fgets(line, sizeof line, file)) return false;       // skip the header line

    double numbers[8];
    while (fgets(line, sizeof line, file)) {
        if (parse_numbers_from_line(line, numbers, 8) < 6) continue;
        int hour = (int)numbers[0];
        int row  = (int)numbers[1];
        int col  = (int)numbers[2];
        if (hour < 0 || hour >= settings.hours) continue;

        size_t index = (size_t)hour * cells_per_hour + (size_t)row * settings.cols + col;
        forcing.emission[index] = numbers[3];
        forcing.wind_u[index]   = numbers[4];
        forcing.wind_v[index]   = numbers[5];
    }
    fclose(file);
    return true;
}


// ============================================================================
//  3. CHOOSING THE TIME STEP
// ============================================================================
//  The CCP gives a stability limit for the explicit scheme:
//      dt_max = 0.9 / ( (|u|max + |v|max) / dx  +  4*K / dx^2 )
//  We want a whole number of steps to fill exactly one hour, so we use
//      steps_per_hour = round UP (3600 / dt_max)     and     dt = 3600 / steps_per_hour
//  which makes dt slightly smaller than dt_max (always stable).
//  Returns dt_max so that main() can print it.
static double choose_time_step(Settings& settings, double max_abs_u, double max_abs_v) {
    double wind_term      = (max_abs_u + max_abs_v) / settings.cell_size;
    double diffusion_term = 4.0 * settings.diffusion_K / (settings.cell_size * settings.cell_size);
    double dt_max = STABILITY_FACTOR / (wind_term + diffusion_term);

    settings.steps_per_hour = (int)ceil(SECONDS_PER_HOUR / dt_max);
    settings.dt = (double)SECONDS_PER_HOUR / settings.steps_per_hour;
    return dt_max;
}


// ============================================================================
//  4. THE PHYSICS: ONE TIME STEP
// ============================================================================

// First-order upwind advection along one direction.
//   velocity         : wind speed along this direction (can be negative)
//   centre           : concentration in this cell
//   neighbour_behind : the neighbour the wind comes FROM when velocity > 0
//   neighbour_ahead  : the neighbour the wind comes FROM when velocity <= 0
// Using the neighbour the wind comes from is what "upwind" means.
static inline double upwind_advection(double velocity, double centre,
                                      double neighbour_behind, double neighbour_ahead,
                                      double inverse_cell_size) {
    if (velocity > 0)
        return velocity * (centre - neighbour_behind) * inverse_cell_size;
    else
        return velocity * (neighbour_ahead - centre) * inverse_cell_size;
}

// Computes ONE time step for the whole grid.
//   current : concentrations before the step   (only read)
//   next    : concentrations after the step    (only written)
//   emission, wind_u, wind_v : this hour's inputs (rows*cols values each)
static void advance_one_time_step(const Settings& settings,
                                  const vector<double>& current, vector<double>& next,
                                  const double* emission, const double* wind_u, const double* wind_v) {
    const int rows = settings.rows;
    const int cols = settings.cols;
    const double dt = settings.dt;
    const double lambda = settings.decay_lambda;
    const double inverse_cell_size = 1.0 / settings.cell_size;
    const double diffusion_factor = settings.diffusion_K / (settings.cell_size * settings.cell_size);

    for (int i = 0; i < rows; i++) {
        // Row above (north) and row below (south).
        // At the edge of the grid we use the edge cell itself ("zero-gradient"
        // boundary): a neighbour outside the grid is replaced by the edge cell.
        int north_i = (i > 0) ? i - 1 : 0;
        int south_i = (i < rows - 1) ? i + 1 : rows - 1;

        for (int j = 0; j < cols; j++) {
            // Column to the left (west) and to the right (east), same edge rule.
            int west_j = (j > 0) ? j - 1 : 0;
            int east_j = (j < cols - 1) ? j + 1 : cols - 1;

            size_t here = (size_t)i * cols + j;

            // Old concentration of this cell and its four neighbours.
            double centre = current[here];
            double west   = current[(size_t)i * cols + west_j];
            double east   = current[(size_t)i * cols + east_j];
            double north  = current[(size_t)north_i * cols + j];
            double south  = current[(size_t)south_i * cols + j];

            // The four physical effects.
            double advection_x = upwind_advection(wind_u[here], centre, west,  east,  inverse_cell_size);
            double advection_y = upwind_advection(wind_v[here], centre, north, south, inverse_cell_size);
            double diffusion   = diffusion_factor * (west + east + north + south - 4.0 * centre);
            double emission_per_second = emission[here] / SECONDS_PER_HOUR;   // ug/m3/h -> ug/m3/s

            // Combine them: new = old + dt * (-advection + diffusion - decay + emission)
            double new_value = centre + dt * (-advection_x - advection_y + diffusion
                                              - lambda * centre + emission_per_second);

            // A concentration can never be negative.
            next[here] = (new_value < 0) ? 0 : new_value;
        }
    }
}


// ============================================================================
//  5. HOURLY SUMMARY
// ============================================================================

// Looks at every cell once: sum, maximum, and how many cells exceed each threshold.
static HourlySummary summarise_field(const vector<double>& field) {
    HourlySummary summary;
    for (size_t k = 0; k < field.size(); k++) {
        summary.sum += field[k];
        summary.max  = max(summary.max, field[k]);
        if (field[k] > THRESHOLD_LOW)  summary.cells_above_low++;
        if (field[k] > THRESHOLD_HIGH) summary.cells_above_high++;
    }
    return summary;
}


// ============================================================================
//  6. THE WHOLE SIMULATION
// ============================================================================

// Runs all hours. Returns the final concentration field in `final_field`.
// If `stats_file` is not NULL, one summary line per hour is written to it.
static void simulate(const Settings& settings, const vector<double>& initial_field,
                     const HourlyForcing& forcing, vector<double>& final_field,
                     FILE* stats_file) {
    const size_t cells = (size_t)settings.rows * settings.cols;

    vector<double> current = initial_field;     // concentrations now
    vector<double> next(cells, 0.0);            // concentrations after the step

    for (int hour = 0; hour < settings.hours; hour++) {
        // This hour's inputs are one block of the big input arrays.
        const double* emission = &forcing.emission[(size_t)hour * cells];
        const double* wind_u   = &forcing.wind_u[(size_t)hour * cells];
        const double* wind_v   = &forcing.wind_v[(size_t)hour * cells];

        // --- time steps of this hour -------------------------------------
        auto stencil_start = Clock::now();
        for (int step = 0; step < settings.steps_per_hour; step++) {
            advance_one_time_step(settings, current, next, emission, wind_u, wind_v);
            current.swap(next);      // the new values become the "current" ones
        }
        auto stencil_end = Clock::now();

        // --- summary of this hour (done in EVERY run so all runs do equal work)
        HourlySummary summary = summarise_field(current);
        g_keep_work_alive = summary.sum + summary.max + summary.cells_above_low + summary.cells_above_high;
        if (stats_file) {
            fprintf(stats_file, "%d,%.6f,%.6f,%ld,%ld\n", hour + 1, summary.sum / cells,
                    summary.max, summary.cells_above_low, summary.cells_above_high);
        }
        auto summary_end = Clock::now();

        g_seconds_in_stencil   += chrono::duration<double>(stencil_end - stencil_start).count();
        g_seconds_in_summaries += chrono::duration<double>(summary_end - stencil_end).count();
    }
    final_field = current;
}


// ============================================================================
//  7. WRITING THE RESULT FILES
// ============================================================================

// Writes every cell (row, col, concentration). Returns the sum and the maximum
// of all cells (used for the checksum line).
static void write_final_field(const string& path, const vector<double>& field, int cols,
                              double& total, double& maximum) {
    FILE* file = fopen(path.c_str(), "w");
    fprintf(file, "row,col,pm25_ug_m3\n");
    total = 0;
    maximum = 0;
    for (size_t k = 0; k < field.size(); k++) {
        fprintf(file, "%zu,%zu,%.9f\n", k / cols, k % cols, field[k]);
        total += field[k];
        maximum = max(maximum, field[k]);
    }
    fclose(file);
}

// Finds the 20 highest cells and writes them, highest first.
static void write_top20_hotspots(const string& path, const vector<double>& field, int cols) {
    vector<size_t> cell_order(field.size());
    for (size_t k = 0; k < field.size(); k++) cell_order[k] = k;

    size_t how_many = min<size_t>(20, field.size());
    partial_sort(cell_order.begin(), cell_order.begin() + how_many, cell_order.end(),
                 [&](size_t a, size_t b) { return field[a] > field[b]; });

    FILE* file = fopen(path.c_str(), "w");
    fprintf(file, "rank,row,col,pm25_ug_m3\n");
    for (size_t rank = 0; rank < how_many; rank++) {
        size_t cell = cell_order[rank];
        fprintf(file, "%zu,%zu,%zu,%.6f\n", rank + 1, cell / cols, cell % cols, field[cell]);
    }
    fclose(file);
}


// ============================================================================
//  8. MAIN: READ INPUT -> CHOOSE dt -> RUN (timed, repeated) -> WRITE RESULTS
// ============================================================================

int main(int argc, char** argv) {

    // ---- Step 1: read the command line ------------------------------------
    // The optional flag "--ccp-dt" can appear anywhere; remove it from the
    // argument list so the positional arguments below keep their meaning.
    bool use_ccp_worst_case_wind = false;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--ccp-dt") == 0) {
            use_ccp_worst_case_wind = true;
            for (int b = a; b + 1 < argc; b++) argv[b] = argv[b + 1];
            argc--;
            break;
        }
    }
    if (argc < 2) {
        fprintf(stderr, "usage: %s <dataset_dir> [reps] [out_dir] [dx_m] [lambda] [K]\n", argv[0]);
        return 1;
    }

    string dataset_folder = argv[1];
    int repetitions       = (argc > 2) ? atoi(argv[2]) : 1;
    string output_folder  = (argc > 3) ? argv[3] : "out";

    Settings settings;
    if (argc > 5) settings.decay_lambda = atof(argv[5]);
    if (argc > 6) settings.diffusion_K  = atof(argv[6]);

    // ---- Step 2: read the input files (this time is reported separately) ---
    auto input_start = Clock::now();

    vector<double> initial_field;
    HourlyForcing forcing;
    if (!read_initial_conditions(dataset_folder, settings, initial_field)) return 1;

    // Cell size: given on the command line, otherwise 120 km divided by the number of columns.
    bool dx_given = (argc > 4 && atof(argv[4]) > 0);
    settings.cell_size = dx_given ? atof(argv[4]) : DOMAIN_SIZE_METRES / settings.cols;

    if (!read_hourly_forcing(dataset_folder, settings, forcing)) return 1;

    double input_seconds = chrono::duration<double>(Clock::now() - input_start).count();

    // ---- Step 3: choose the time step ------------------------------------
    // Find the strongest wind anywhere in the data (or use the CCP's 3 m/s).
    double max_abs_u = 0, max_abs_v = 0;
    for (size_t k = 0; k < forcing.wind_u.size(); k++) {
        max_abs_u = max(max_abs_u, fabs(forcing.wind_u[k]));
        max_abs_v = max(max_abs_v, fabs(forcing.wind_v[k]));
    }
    if (use_ccp_worst_case_wind) {
        max_abs_u = CCP_WORST_CASE_WIND;
        max_abs_v = CCP_WORST_CASE_WIND;
    }
    double dt_max = choose_time_step(settings, max_abs_u, max_abs_v);

    printf("Grid %dx%d  dx=%.1f m  hours=%d  |u|max=%.3f |v|max=%.3f\n",
           settings.rows, settings.cols, settings.cell_size, settings.hours, max_abs_u, max_abs_v);
    printf("dt_max=%.3f s -> %d steps/hour, dt=%.3f s, total steps=%d, lambda=%g K=%g\n",
           dt_max, settings.steps_per_hour, settings.dt, settings.steps_per_hour * settings.hours,
           settings.decay_lambda, settings.diffusion_K);
    printf("Input read time (not included in compute timing): %.3f s\n", input_seconds);

    // ---- Step 4: run the simulation `repetitions` times, timing each run ---
    MAKE_DIRECTORY(output_folder.c_str());

    vector<double> final_field;
    vector<double> run_times;
    for (int run = 0; run < repetitions; run++) {
        // Only the last run writes the hourly statistics file.
        bool last_run = (run == repetitions - 1);
        FILE* stats_file = last_run ? fopen((output_folder + "/hourly_stats.csv").c_str(), "w") : NULL;
        if (stats_file) fprintf(stats_file, "hour,mean_pm25,max_pm25,cells_gt150,cells_gt250\n");

        auto run_start = Clock::now();
        g_seconds_in_stencil = 0;
        g_seconds_in_summaries = 0;
        simulate(settings, initial_field, forcing, final_field, stats_file);
        double run_seconds = chrono::duration<double>(Clock::now() - run_start).count();

        if (stats_file) fclose(stats_file);
        run_times.push_back(run_seconds);
        printf("run %d: %.4f s   (stencil %.4f s, hourly reductions %.4f s)\n",
               run + 1, run_seconds, g_seconds_in_stencil, g_seconds_in_summaries);
    }

    double time_sum = 0;
    for (size_t r = 0; r < run_times.size(); r++) time_sum += run_times[r];
    printf("compute time: mean=%.4f s  min=%.4f s\n", time_sum / repetitions,
           *min_element(run_times.begin(), run_times.end()));

    // ---- Step 5: write the result files and the checksum line --------------
    double field_total, field_maximum;
    write_final_field(output_folder + "/final_field.csv", final_field, settings.cols,
                      field_total, field_maximum);
    write_top20_hotspots(output_folder + "/top20_hotspots.csv", final_field, settings.cols);

    printf("CHECKSUM final: sum=%.6f mean=%.6f max=%.6f\n",
           field_total, field_total / final_field.size(), field_maximum);
    printf("Outputs written to %s/\n", output_folder.c_str());
    return 0;
}