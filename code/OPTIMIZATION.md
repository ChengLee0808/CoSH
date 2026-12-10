# Full optimization, 2026-12-02

This isolated deployment resumes the preserved Full model and optimizer at epoch 2,
iteration 300. The original experiment and active GPU0/GPU1 runs are retained.
The new run is `Full_optimized_20261202` on physical GPU2.

## Stored target and normalization

The dataset pairs `images/<sample ID>.tiff` with the phase target by ID, and retains
the original TIFF at 1024x1024. It never uses the 256x256 network input as the
physics target. These files are uint8, not floating unquantized simulations.

Prediction uses the original 1210x1210 optical grid and parameters. With the user's
confirmed same-field-of-view convention, only predicted intensity is resampled to
1024x1024 using antialiased bilinear interpolation, `align_corners=False`.
Both branches then use the same per-sample full-detector normalization:

    (I - min(I)) / max(max(I) - min(I), 1e-8)

This matches the existing SH encoder's intensity input convention, gives a common
[0,1] range, and preserves differentiability. A constant image maps to zero.
It does not establish equality of the two underlying image distributions.
Phase is never min-max normalized; the fixed phase scale remains 25 rad.
No GT optical propagation is called in stored-target mode. The frozen feature
encoder still evaluates the stored target, under no_grad.

This intentionally changes the previous unnormalized propagated-GT objective.
`lambda_phys=0.1` is retained, so the physical loss has a smaller absolute weight
in the combined objective. Retuning that coefficient is a separate experiment.
The stored TIFF and the reconstructed, resampled GT simulation differ noticeably
(sample 9001 relative L2 about 1.56 after normalization). Quantization, original
simulation parameters, and information lost in the 256x256 phase target may
contribute; the exact cause has not been established. FFT equivalence does not
claim equivalence of these two training targets.

## Compact Fresnel propagation

Reference: local `E:/Code/Fig_visualization/fresnel_roi.py`, copied into `reference/`.
The current propagator is Fresnel, whose transfer is separable in x and y.
Each one-dimensional kernel is computed by IFFT of the ORIGINAL 4N transfer.
For N input and N retained output samples, all required lags are -(N-1)..N-1.
These 2N-1 distinct lags are embedded at lag modulo M, with M >= 2N-1.
The product of the two transformed embedded kernels and the global propagation
phase produces the compact transfer. No smaller-grid approximation of H is used.

For N=1210, the minimum M is 2419; this run uses M=2420. The field is padded at
the bottom/right, propagated on that grid, and the first 1210x1210 values are
retained. Translation invariance makes this equivalent to the old centered
4840 padding/cropping. Autograd passes through both FFTs and the complex field.
The separable construction must not be used for a nonseparable square-root
angular-spectrum transfer without deriving the corresponding full spatial kernel.

## Verification

`tools/validate_compact.py` records source hashes, checkpoint hashes, actual split
membership, input file hashes, timestamps, metrics and MAT outputs. It performs
no optimizer update on held-out samples. Started/completed/failed records are
appended to the shared test history, including earlier failed validation attempts.

- Float64 synthetic odd/rectangular/minimum-grid checks: maximum intensity error
  below 1.8e-14 and phase-gradient error below 3.9e-13.
- Actual 1210-grid float32 sample: intensity relative L2 2.28e-7; gradient 5.47e-7.
- Median forward propagation: 4840 = 12.70 ms; 2420 = 3.23 ms; speedup 3.93x.
- A forward hook confirms one optical call for stored-target loss.
- Three full generator forward/backward passes: finite losses and gradients;
  warm passes about 3.62 and 3.67 seconds. This is not a full G+D optimizer step.
- Existing physics regressions: 9 passed, 2 skipped (CUDA-only test on CPU and
  external source test). The real CUDA backward is covered separately above.
- `tools/test_severe_traced.py` evaluated preserved checkpoint IDs 9001..9003:
  piston-removed RMSE 0.143168, 0.117622, 0.115810 lambda, respectively.
  These are baseline checkpoint metrics, not evidence of improved training quality.

Tests and manifests are copied to the workspace `test_results/`, including MAT
phase outputs, four-column overview.png, metrics.csv and test_history.jsonl.
No individual test TIFF outputs are written.

## Deployment

Server code: `/home/welab/eukdb8t/eukdb/cosh-training-20261201/ablations_20261201/optimized_code_20261202`

Run manifest/log: sibling `Full_optimized_20261202/manifest.json` and `train.log`.
Config: `configs/physics_stored_compact.json`. The launch script is
`tools/resume_optimized_full.py`; it refuses to overwrite a prior run or use a
busy GPU. It copies and verifies the preserved checkpoint before launching.
Legacy checkpoint has no RNG state; resume is not claimed bitwise-exact.
