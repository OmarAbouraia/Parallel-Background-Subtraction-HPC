# Parallel Background Subtraction (HPC)

A C++ High-Performance Computing project implementing **background
estimation and foreground detection** on a sequence of grayscale images
using three approaches:

-   **Sequential C++** --- the reference implementation.
-   **OpenMP** --- shared-memory parallel processing with configurable
    threads and runtime scheduling.
-   **MPI** --- distributed-memory processing by dividing image pixels
    among processes.

The project compares the correctness and performance of the three
implementations using common input datasets, formulas, output formats,
and timing rules.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Algorithm](#algorithm)
-   [Implementations](#implementations)
-   [Repository Structure](#repository-structure)
-   [Requirements](#requirements)
-   [Build and Self-Test](#build-and-self-test)
-   [Running the Programs](#running-the-programs)
-   [Input and Output](#input-and-output)
-   [Correctness and Benchmarking](#correctness-and-benchmarking)
-   [Documentation](#documentation)

## Project Overview

The input is a sequence of **M frames** captured by a static camera. All
frames have the same dimensions and are processed as grayscale images.

The program estimates a background image from the sequence, then
generates a binary foreground mask for every input frame. A mask marks
pixels that differ sufficiently from the estimated background. This is
pixel-level background subtraction; it does **not** recognize or
classify objects.

## Algorithm

### 1. Background estimation

For every pixel `p`, calculate its mean intensity across all `M` frames:

\[ B(p) = `\frac{1}{M}`{=tex}`\sum`{=tex}\_{f=0}\^{M-1} I_f(p) \]

### 2. Foreground detection

For each pixel `p` in each frame `f`, calculate:

\[ d(p,f) = \|B(p) - I_f(p)\| \]

Given threshold `TH`:

\[ Mask_f(p) =
```{=tex}
\begin{cases}
255 & \text{if } d(p,f) > TH \\
0 & \text{otherwise}
\end{cases}
```
\]

-   `255` represents foreground.
-   `0` represents background.
-   The comparison is strictly greater than `TH`.

All three implementations follow the same formulas so their outputs can
be compared consistently.

## Implementations

  -----------------------------------------------------------------------
  Version                 Parallel model          Approach
  ----------------------- ----------------------- -----------------------
  Sequential              None                    Processes all pixels
                                                  and frames in one
                                                  execution flow; serves
                                                  as the reference.

  OpenMP                  Shared memory           Distributes independent
                                                  pixel iterations across
                                                  a configurable number
                                                  of threads. Supports
                                                  runtime scheduling
                                                  experiments.

  MPI                     Distributed memory      Splits pixels among
                                                  processes, computes
                                                  local results, and
                                                  gathers the background
                                                  and masks on the root
                                                  process.
  -----------------------------------------------------------------------

### OpenMP

The OpenMP implementation parallelizes the outer pixel loops for
background estimation and mask generation. Each iteration handles a
different pixel, so threads write to distinct output locations. The
implementation uses runtime scheduling, configurable through the
`OMP_SCHEDULE` environment variable.

PowerShell examples:

``` powershell
$env:OMP_SCHEDULE = "static"
# or
$env:OMP_SCHEDULE = "dynamic,256"
```

### MPI

The MPI implementation distributes contiguous pixel blocks among
processes. Since each pixel's values across all frames are stored
together, a process can receive a contiguous block of input data. MPI
collective operations distribute the input and gather the computed
results. The partitioning also handles cases where the number of pixels
is not evenly divisible by the number of processes.

## Repository Structure

``` text
Parallel-Background-Subtraction-HPC/
├── BG_Sequential/             # Sequential reference implementation
├── BG_OpenMP/                 # OpenMP implementation and handoff/results
├── BG_MPI/                    # MPI implementation
├── common/                    # Shared data structures, image I/O, arguments, timer
├── HPC_ProjectTemplate/       # Foundation self-test program
├── Data/
│   ├── Input/                  # Input frame datasets
│   ├── Reference/              # Reference output images
│   └── OutPut/                 # Generated outputs (local; not committed)
├── benchmark/                  # Correctness checks, scripts and benchmark results
├── scripts/                    # Dataset and foundation utility scripts
├── FOUNDATION_README.md        # Detailed shared setup and toolbox guide
└── HPC_ProjectTemplate.sln     # Visual Studio solution
```

Each implementation has its own project and source file. The `common/`
folder provides shared frame structures, image loading/saving,
command-line parsing, and timing utilities.

## Requirements

The project is configured for **Windows and Visual Studio 2022**.

Required components:

-   Visual Studio 2022 with the **Desktop development with C++**
    workload.
-   C++/CLI support for the v143 build tools.
-   .NET Framework 4.8 targeting pack.
-   Microsoft MPI runtime and SDK for the MPI implementation.

For MPI, install both the Microsoft MPI runtime (`msmpisetup.exe`) and
SDK (`msmpisdk.msi`), then restart Visual Studio and open terminals.

## Build and Self-Test

Open `HPC_ProjectTemplate.sln` in Visual Studio 2022 and select the
**x64** platform.

To build the full solution in Release mode, run this from a Developer
PowerShell at the repository root:

``` powershell
msbuild HPC_ProjectTemplate.sln /p:Configuration=Release /p:Platform=x64 /v:minimal
```

Build `HPC_ProjectTemplate`, then run its self-test:

``` powershell
cd HPC_ProjectTemplate
..\x64\Release\HPC_ProjectTemplate.exe --selftest
```

A successful test ends with:

``` text
ALL TESTS PASSED
```

The self-test checks the shared foundation, including image save/load
behavior, pixel layout, output generation, and argument handling.

## Running the Programs

**Important:** Run each executable from its own project directory. The
example paths are relative to that working directory.

### Common command-line format

``` text
program.exe <inputFolder> <TH> <threads> [outputFolder] [repeats]
```

  -----------------------------------------------------------------------
  Argument                            Description
  ----------------------------------- -----------------------------------
  `inputFolder`                       One dataset folder,
                                      e.g. `..\Data\Input\small_10`.

  `TH`                                Foreground threshold from 0 to 255.

  `threads`                           OpenMP thread count. Ignored by
                                      Sequential. MPI process count is
                                      selected with `mpiexec -n`.

  `outputFolder`                      Optional output directory. Use
                                      `none` to skip saving during timing
                                      runs.

  `repeats`                           Optional number of timed
                                      repetitions.
  -----------------------------------------------------------------------

### Sequential

``` powershell
cd BG_Sequential
..\x64\Release\BG_Sequential.exe ..\Data\Input\small_10 30 1
```

### OpenMP

``` powershell
cd BG_OpenMP
..\x64\Release\BG_OpenMP.exe ..\Data\Input\large_50 30 8
```

### MPI

``` powershell
cd BG_MPI
mpiexec -n 4 ..\x64\Release\BG_MPI.exe ..\Data\Input\odd_50 30 4
```

For MPI, the process count is controlled by `mpiexec -n`. The third
program argument is retained for a consistent command-line interface.

For timing-only runs, use `none` as the output folder and at least three
repetitions:

``` powershell
..\x64\Release\BG_OpenMP.exe ..\Data\Input\large_50 30 8 none 5
```

## Input and Output

### Input datasets

The `Data/Input/` directory contains datasets with different image
dimensions and frame counts. Dataset families include:

-   `small_*`, `medium_*`, `large_*`, and `xlarge_*` for different image
    sizes.
-   `odd_*` datasets with dimensions of **1001 × 601**, useful for
    testing uneven MPI partitions.
-   `native_50`, the original-size sequence used for quality evaluation.
-   `native_50_groundtruth`, ground-truth masks for the native sequence.
    This folder contains labels, not input frames.

The datasets are based on the **CDnet 2014, baseline / pedestrians**
sequence. See `FOUNDATION_README.md` and the dataset-specific
documentation for further details.

### Generated output

A successful run produces:

-   `background.png` --- estimated background image.
-   `mask_0001.png`, ..., `mask_M.png` --- one binary foreground mask
    per input frame.

The output images are saved as PNG. The shared output routine converts
the floating-point background values to image intensities and writes
masks as 0/255 images.

Use a **new output folder for each correctness run**. Existing files are
not automatically removed, so reusing a folder may leave stale masks
from an earlier run.

## Correctness and Benchmarking

Correctness and performance are evaluated separately.

### Correctness

The Sequential implementation is the reference. OpenMP and MPI outputs
should match it pixel by pixel for the same dataset and threshold.

A useful test matrix includes:

-   Multiple dataset sizes.
-   OpenMP thread counts such as 1, 2, 4, and 8.
-   MPI process counts such as 1, 2, 3, 4, 5, 6, and 8.
-   Odd-sized datasets to exercise uneven MPI partitions.

The utilities in `benchmark/` support output comparison and automated
tests. See `benchmark/README.md` for the detailed workflow.

### Performance

For fair timing comparisons:

-   Build and run **Release \| x64**. Do not use Debug timings for
    performance claims.
-   Use the same dataset and threshold across implementations.
-   Use at least 3 repetitions; programs report average and best
    execution times.
-   Use `none` as the output folder so image saving is excluded.
-   The timed section measures the algorithm; input loading and output
    saving are outside the timed region.
-   Each implementation performs an untimed warm-up before timed
    repetitions.

Benchmark scripts and consolidated results are stored under
`benchmark/`. OpenMP-specific implementation notes and measurements are
available in `BG_OpenMP/`.

## Documentation

Start with these guides:

-   [`FOUNDATION_README.md`](FOUNDATION_README.md) --- shared
    architecture, setup, data layout, formulas, and execution rules.
-   [`BG_Sequential/README.md`](BG_Sequential/README.md) --- sequential
    implementation guide.
-   [`BG_OpenMP/OpenMP_Implementation_Handoff.md`](BG_OpenMP/OpenMP_Implementation_Handoff.md)
    --- OpenMP implementation details, correctness checks, and handoff
    notes.
-   [`BG_MPI/README.md`](BG_MPI/README.md) --- MPI implementation guide.
-   [`benchmark/README.md`](benchmark/README.md) --- correctness
    testing, benchmark execution, and performance analysis.
