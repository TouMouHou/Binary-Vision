# Binary Vision

Binary Vision is a Python desktop application for experimenting with **Connected Component Labeling (CCL)** on binary images. Load a PNG, JPEG, BMP, TIFF, or other supported image, choose 4- or 8-connectivity, adjust the threshold, and compare three algorithms visually and numerically.

The application uses white pixels as foreground pixels and reports the number of connected components it detects.

## Features

- Interactive Tkinter interface
- Image loading and live grayscale threshold adjustment
- 4-connectivity and 8-connectivity selection
- Iterative DFS, Recursive DFS, and Union-Find implementations
- Side-by-side input and labeled-component preview
- Execution time, peak memory, and theoretical complexity measurements
- Benchmark graphs comparing all algorithms across multiple image sizes
- Automatic handling of recursive depth failures

## Preview

The project includes several sample images in [`assets/`](assets).

![Binary sample](assets/bolhas.png)

## Algorithms

| Algorithm | Time complexity | Space complexity | Notes |
|---|---:|---:|---|
| Iterative DFS | `O(H × W)` | `O(H × W)` | Uses an explicit stack and is robust for large regions |
| Recursive DFS | `O(H × W)` | `O(H × W)` | Simple recursive traversal; may raise `RecursionError` on very large or deep components |
| Union-Find | `O(H × W × α(N))` | `O(H × W)` | Uses disjoint sets with union by size and path compression |

Here, `H` and `W` are the image height and width, `N` is the number of foreground pixels, and `α(N)` is the inverse Ackermann function.

## Requirements

- Python 3.9 or newer
- Python packages:
  - `numpy`
  - `matplotlib`
  - `Pillow`
- Tkinter, which is included with most standard Python installations

## Installation

Clone the repository and enter the project directory:

```powershell
git clone https://github.com/TouMouHou/Binary-Vision.git
cd Binary-Vision
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
python -m pip install numpy matplotlib Pillow
```

## Run the Application

From the project directory, run:

```powershell
python main.py
```

## How to Use

1. Select **Choose Picture** and open an image.
2. Choose **4-Connectivity** or **8-Connectivity**.
3. Adjust the **Threshold** slider.
   - Pixels with grayscale values greater than or equal to the threshold become foreground pixels.
   - Pixels below the threshold become background pixels.
4. Select **Run** to execute all three algorithms.
5. Select an algorithm in the results table to display its labeled component image.
6. Select **GRAPH** to compare execution time and peak memory across five image sizes.
7. Select **BACK** to return to the component view.

## Project Structure

```text
Binary-Vision/
├── main.py                # Application entry point
├── UIalgo.py              # Tkinter interface, rendering, and benchmarks
├── Helper.py              # DFS region extraction and label matrix conversion
├── DFS.py                 # Iterative and recursive DFS implementations
├── union_find.py          # Union-Find connected-component implementation
├── assets/                # Sample images and project artwork
└── README.md
```

## Performance Notes

- **Execution time** is measured with `time.perf_counter()`.
- **Peak memory** is measured with `tracemalloc`.
- Benchmarks run the algorithms on several scaled versions of the selected image.
- Recursive DFS can stop with a clear error when Python's recursion limit is exceeded.
- Benchmark results vary with Python version, operating system, CPU, image content, and image size.

## Troubleshooting

### No module named `tkinter`

Tkinter may not be installed with some minimal Python distributions. Install a Python distribution that includes Tkinter or install the appropriate Tk package for your operating system.

### No module named `numpy`, `matplotlib`, or `PIL`

Activate your virtual environment and install the dependencies:

```powershell
python -m pip install numpy matplotlib Pillow
```

### The Recursive DFS benchmark fails

This is expected for sufficiently deep or large components. The application reports `RecursionError` and continues using the results of the algorithms that complete successfully.
