# Digital Image Processing Homework 2

The four exercises cover frequency-domain filtering, Fourier magnitude and phase, image sharpening and restoration, and periodic noise removal.

## Running the exercises

From the repository root, which contains `hw02/` and `plot.mplstyle`, run the following commands in PowerShell with Python 3.14 and `uv`. The `Agg` backend runs Matplotlib in file-output mode.

```powershell
uv sync --locked
$env:MPLBACKEND = 'Agg'
foreach ($q in 1..4) {
    uv run --locked python -m "hw02.q$q"
    if ($LASTEXITCODE -ne 0) { break }
}
```

`hw02/assets/` contains the five input images. Running all four exercises produces 22 PNG figures and four JSON files with numerical results in `hw02/outputs/`. The LaTeX report reads the figures directly from that folder.
