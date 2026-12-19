#!/usr/bin/env bash
# =============================================================================
# run_all.sh -- builds, tests, times and profiles the Phase 1 serial baseline.
#
# This single script produces the evidence for:
#   A1.3  Verified Serial C++ Program   (determinism test + mass-conservation
#                                        test + reference-output file)
#   A1.4  Baseline Performance Report   (repeated timing runs at two tiers,
#                                        gprof profile, Amdahl's Law numbers)
#
# Run from the directory containing smogcast_serial.cpp,
# generate_smogcast_dataset_param.py and compare_to_reference.py.
# =============================================================================
set -e

echo "============================================================"
echo "1) BUILD"
echo "============================================================"
g++ -O2 -std=c++17 -Wall -Wextra -o smogcast_serial smogcast_serial.cpp
echo "Build OK."
echo

echo "============================================================"
echo "2) A1.3 TEST 1 -- Mass conservation (pure-diffusion stencil check)"
echo "   zero wind + zero emission + lambda=0 => total mass must be"
echo "   conserved under the 5-point Laplacian with Neumann boundaries."
echo "============================================================"
mkdir -p _test_conservation
python3 - << 'PY'
import csv, json, os, random
random.seed(1)
R, C, H = 20, 20, 5
os.makedirs('_test_conservation', exist_ok=True)
with open('_test_conservation/initial_conditions.csv','w',newline='') as f:
    w = csv.writer(f); w.writerow(['row','col','pm25_ug_m3'])
    for i in range(R):
        for j in range(C):
            val = 50.0 + 30*((i-10)**2+(j-10)**2 < 16) + random.uniform(-3,3)
            w.writerow([i,j,round(val,4)])
with open('_test_conservation/hourly_forcing.csv','w',newline='') as f:
    w = csv.writer(f)
    w.writerow(['hour','row','col','emission_ug_m3_h','wind_u_m_s','wind_v_m_s','temperature_c','relative_humidity_pct'])
    for h in range(H):
        for i in range(R):
            for j in range(C):
                w.writerow([h,i,j,0.0,0.0,0.0,25.0,50.0])
json.dump({'rows':R,'columns':C,'simulation_hours':H}, open('_test_conservation/metadata.json','w'))
PY
INITIAL_MASS=$(awk -F',' 'NR>1{s+=$3} END{printf "%.6f", s}' _test_conservation/initial_conditions.csv)
./smogcast_serial --input _test_conservation --output _test_conservation_out --dx 1000 --lambda 0 > /dev/null
FINAL_MASS=$(awk -F',' 'NR>1{s+=$3} END{printf "%.6f", s}' _test_conservation_out/final_grid.csv)
echo "Initial total mass: $INITIAL_MASS"
echo "Final total mass:   $FINAL_MASS"
python3 -c "
a=$INITIAL_MASS; b=$FINAL_MASS
diff=abs(a-b)
print(f'Absolute difference: {diff:.2e}')
assert diff < 1e-3, 'MASS NOT CONSERVED -- stencil or boundary handling bug'
print('PASS: mass conserved (diffusion stencil + Neumann boundary verified).')
"
echo

echo "============================================================"
echo "3) A1.3 TEST 2 -- Determinism (same input must give identical output)"
echo "============================================================"
if [ ! -d Dataset_TierS ]; then
  python3 generate_smogcast_dataset_param.py --rows 120 --cols 120 --hours 48 --seed 42 --output Dataset_TierS
fi
./smogcast_serial --input Dataset_TierS --output _run1 --dx 1000 > /dev/null
./smogcast_serial --input Dataset_TierS --output _run2 --dx 1000 > /dev/null
if diff -q _run1/final_grid.csv _run2/final_grid.csv > /dev/null; then
  echo "PASS: two runs of the same input produced byte-identical output."
else
  echo "FAIL: non-deterministic output detected."
  exit 1
fi
echo

echo "============================================================"
echo "4) A1.3 -- Reference-output comparison tool check"
echo "============================================================"
mkdir -p reference_output
cp _run1/final_grid.csv reference_output/reference_final_grid.csv
cp _run1/hourly_stats.csv reference_output/reference_hourly_stats.csv
python3 compare_to_reference.py _run2/final_grid.csv --reference reference_output/reference_final_grid.csv
echo

echo "============================================================"
echo "5) A1.4 -- Timing at Tier S (120x120x48h), 3 repeated runs"
echo "============================================================"
for i in 1 2 3; do
  ./smogcast_serial --input Dataset_TierS --output _timing_out --dx 1000 2>&1 | grep -E "Hourly forcing I/O|Stencil computation|Total wall-clock"
  echo "--"
done
echo

echo "============================================================"
echo "6) A1.4 -- Timing at Tier M (480x480x48h), 3 repeated runs"
echo "   (generates ~430MB dataset once if not already present -- can take a minute)"
echo "============================================================"
if [ ! -d Dataset_TierM ]; then
  python3 generate_smogcast_dataset_param.py --rows 480 --cols 480 --hours 48 --seed 42 --output Dataset_TierM
fi
for i in 1 2 3; do
  ./smogcast_serial --input Dataset_TierM --output _timing_out --dx 1000 2>&1 | grep -E "Hourly forcing I/O|Stencil computation|Total wall-clock"
  echo "--"
done
echo

echo "============================================================"
echo "7) A1.4 -- gprof profile (Tier M run)"
echo "============================================================"
g++ -O2 -pg -std=c++17 -o smogcast_serial_prof smogcast_serial.cpp
./smogcast_serial_prof --input Dataset_TierM --output _prof_out --dx 1000 > /dev/null
gprof smogcast_serial_prof gmon.out --flat-profile | head -10
echo

echo "============================================================"
echo "ALL CHECKS PASSED."
echo "See README.md section 'Mapping runs to deliverables' for how to"
echo "turn the numbers above into A1.1-A1.4 report content."
echo "============================================================"
