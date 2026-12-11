# Calibrated scene cameras and cafe depth culling

## Inputs and camera behavior

Local scene resources use one directory per scene:

```text
models/flamingo/point_cloud.ply
models/flamingo/trajectory.json
models/cafe/point_cloud.ply
models/cafe/cameras.json
```

PLY and camera JSON files are ignored by Git and must be supplied locally.
The cafe model contains 1,996,180 Gaussians; its camera file contains 5,543 views.
Model SHA256: 2460bdd64c738dcd0e7556204ce14ad3f820fd3f94045e3116eaae060a55a8fa.
Camera SHA256: d9e314bc034646a04ebf9dc5888bc56486fea5f76c5abc43999ac6970f467728.

The viewer and Gaussian batch evaluator accept standard 3DGS camera-to-world
rotation matrices, position arrays, image dimensions and fx/fy. Optional cx/cy
default to the image center. Camera poses are aligned with the model loader's
180-degree world-X rotation. Legacy quaternion trajectories retain their prior
coordinate convention and fallback vertical FOV of 50 degrees.

Camera intrinsics scale to output dimensions. Preserve source aspect ratio
unless deliberate anisotropic scaling is wanted. Cafe's native size is
3840x2160; 1072x603 preserves exact 16:9 with about 646,000 pixels.
An explicit --fov-y-deg overrides source FOV. The independent sorter and
fragment metrics keep their own camera/intrinsic selection rules.

## Depth-culling configuration

Use the full-scene Original RGB+ED reference for each view. Gaussian-linear
mode normalizes each projection-valid center's camera Z by the per-view Z range,
interpolates a multiplier from near to far, and compares Z against sampled
Original ED times that multiplier. Thresholds are capped at projected center
Z max. Strict greater-than removes the whole point; equality and untestable
projected centers are retained. Reference depth remains fixed.

```powershell
python -B -m websocket_viewer.gaussian_depth_metrics --ply models/cafe/point_cloud.ply --trajectory models/cafe/cameras.json --frames 2262,5542 --width 1072 --height 603 --depth-mode gaussian_linear --scale-near 1.1 --scale-far 3 --image-frames 2262,5542 --output results/gaussian-center-depth/cafe-high-psnr.json
```

## Tracked high-PSNR examples

Both figures contain Original, retained rendering and absolute RGB difference
amplified by four. Each panel is 1072x603. The selected views have the highest
PSNR within their respective indoor/outdoor groups among 50 sampled cameras.
Samples were np.linspace(0,5542,50,dtype=np.int64), including 21 indoor views
and 29 outdoor views. PSNR compares full-image float RGB with the same-view
Original, with black background and standard gsplat transmittance termination.

| Selection | Camera index | PSNR dB | Removed/projected |
| --- | ---: | ---: | ---: |
| Indoor highest | 2262 | 32.203929 | 77.1754% |
| Outdoor highest | 5542 | 33.746669 | 68.2798% |

![Indoor high PSNR](../../images/cafe-depth-culling/frame-2262-high-psnr.png)

![Outdoor high PSNR](../../images/cafe-depth-culling/frame-5542-high-psnr.png)

## Evidence and limits

Executed on Windows, RTX 4070, PyTorch 2.7.1+cu126, local gsplat v1.5.3,
using the gs Python environment. All 50 views completed with count partition
checks. Four representative rerenders matched the initial counts and PSNR.
Camera validation covered all 5,543 cafe views, legacy intrinsics and malformed
rotations; browser JavaScript passed node --check. Copied gallery PNGs match
their rendered originals by SHA256 and were decoded and visually inspected.

Across the 50 views, pooled removal/projected was 68.3258%; mean PSNR was
26.6155 dB. These examples are the group maxima, not typical quality guarantees.
Point reduction and Gaussian-tile entry reduction are workload proxies, not
measured acceleration. Acquiring the full-scene depth reference remains required.
The additional viewer comparison-pass CUDA build was unresponsive during the
preview; standard Original and batch subset rendering were verified.

## Max-pooled depth proposal

This is an analysis proposal, not implemented or validated behavior. For a
non-overlapping max-pool block containing the original sample pixel, the pooled
valid ED cannot be smaller than that pixel's valid ED. Keeping the existing
center-Z multiplier and cap therefore cannot lower its threshold or increase
the removal set, provided original-invalid centers remain retained.
This trades removal rate for more retained points. It may mitigate center-sample
errors near foreground/background boundaries, but cannot certify the entire
Gaussian footprint is hidden or guarantee monotonic PSNR improvement. Pooling
must not recompute the center-Z normalization from pooled ED. A future comparison
should hold cameras, reference renders and output dimensions fixed while varying
only the pool size and reporting point/tile reduction and image quality.
