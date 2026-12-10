# Layout A keyboard simulation and CUDA handoff

The simulation uses the real X-AnyLabeling rectangles on the Layout A / TP
test renders. A synthetic EyeNavGS trace alternates between a ray aimed at
the keyboard and a ray aimed outside its rectangles. It also includes a
trial with invalid gaze. The CPU reference uses a synthetic plane through
the estimated keyboard point to supply known depth. The actual analysis
command uses gsplat and the real scene PLY to estimate that depth.

## What is ready on this computer

The following files are versioned in [`metrics/examples/layoutA-keyboard/`](examples/layoutA-keyboard/):

| File | Purpose |
|---|---|
| `layoutA_keyboard_synthetic.csv` | Synthetic EyeNavGS-style trace. It contains one eye, a stationary observer and three trial windows sampled every 25 ms. |
| `trials.csv` | Trial boundaries, simulated responses and a relative path to the synthetic trace. Keep both CSVs in the same folder. |
| `metrics_cpu_reference.json` | Reference metrics produced by the real fixation, projection and voting code with synthetic depth. |

| Trial | Expected CPU result |
|---|---|
| `synthetic_hit` | TTFF 300 ms, dwell 200 ms, one fixation before the target, RT 1,000 ms and verification 700 ms. |
| `synthetic_background` | TTFF `null`, dwell 0 ms and response outcome `miss`. |
| `synthetic_no_gaze` | Gaze status `no_valid_gaze`, TTFF and dwell `null`, and response outcome `timeout`. |

These are checks of the analysis logic. The sight lines and responses were
constructed for the test. The reference does not measure observer behavior
or verify that the actual Gaussian surface produces the same depths.

## What to take to the CUDA computer

1. Clone the repository and switch to the `wp3` branch. It includes both
   synthetic CSV files and the CPU reference JSON.
2. Make the [Layout A scene configuration](layoutA_tp.example.json) inputs
   available. It needs the **Layout A / TP v1 without depth 30,000-iteration
   scene PLY**, its `cameras.json`, and the undistorted COLMAP directory
   containing `cameras.bin` and `images.bin`. It also needs the native
   JSON files in `Annotations Test/annotations` from the Drive.
3. Set `VPSS_DATA_DIR` to the mounted `VPSS Project` folder on the new
   computer. If you copy assets into a different folder structure, use a
   copy of the scene config with the corresponding paths. Preserve
   `render_camera_map` and `target`.

## Set up CUDA on Windows

Open PowerShell at the workspace root and run:

```powershell
nvidia-smi
$wp3 = '.\Search-in-Splat-Worlds\src\WP3'
py -3.11 -m venv "$wp3\.venv\metrics"
$python = (Resolve-Path "$wp3\.venv\metrics\Scripts\python.exe").Path
```

In the [PyTorch installer](https://pytorch.org/get-started/locally/), choose
Windows, Pip, Python and the CUDA build compatible with the machine's
driver and toolchain. Replace `pip` in the suggested install command with
`& $python -m pip` so it installs into this environment. Then run:

```powershell
& $python -m pip install -r "$wp3\metrics\requirements.txt"
& $python -c "import torch; print('PyTorch CUDA:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
```

If a prebuilt gsplat wheel is available, match its Python, PyTorch and CUDA
versions to this environment. If gsplat compiles on first use and cannot
find `nvcc` or `cl.exe`, use a matching CUDA Toolkit and the Visual Studio
C++ build tools in a Developer PowerShell. Follow the
[gsplat Windows installation guide](https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md)
and the [shared lab setup](../LAB.md).

## Run the same CSV with real gsplat depth

```powershell
$env:VPSS_DATA_DIR = Read-Host 'Full path to the VPSS Project folder on Drive'
$annotation = Join-Path $env:VPSS_DATA_DIR 'Annotations Test\annotations'
$config = "$wp3\metrics\layoutA_tp.example.json"
$demo = "$wp3\metrics\examples\layoutA-keyboard"
$result = "$wp3\outputs\layoutA-keyboard-cuda"
& $python "$wp3\metrics\analyze_search.py" `
    --scene-config $config --annotation $annotation `
    --trials "$demo\trials.csv" --output $result

(Get-Content -LiteralPath "$result\metrics.json" -Raw | ConvertFrom-Json).trials |
    Select-Object trial_id, fixation_count, target_fixation_status, ttff_ms, dwell_ms, annotation_coverage_fraction, unclassified_reasons
```

The output is one `metrics.json`. Compare it with the CPU reference. If
the target trial is unclassified or has a different TTFF, check
`unclassified_reasons` and the coverage. With real gsplat depth, occlusion
or incomplete geometry can change where a synthetic ray lands. Confirm
the scene alignment with guided fixations when real EyeNavGS recordings
are available.
