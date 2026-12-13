# Simulation outputs (executed Python reference)

These are numerical results of ideal synthetic sinc responses, not a Sentinel-1 image,
MATLAB execution, a trained network, or reproduction of the supplied reference picture.
See `docs/lin_sidelobe/README.md` for methods and reproduction instructions.

- `single_point_metrics.csv`, `single_point.mat`: original and SVA complex data/metrics.
- `single_point_images.png`, `single_point_profiles.png`: same input-normalized comparisons.
- `weak_target_cases.csv`, `weak_target_summary.csv`: 72 cases, each original and SVA.
- `weak_target_images.png`, `weak_target_profile.png`: deliberately difficult example.
- `traditional_network_comparison.csv`: Network explicitly NA (not run).
- `run_metadata.json`, `test_log.json`: settings and actual numerical / interface tests.
