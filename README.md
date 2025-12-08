# Jacobi Iterative Method Research Implementation

This project implements a comprehensive research study of the Jacobi iterative method for solving systems of linear equations. It includes serial and parallel (OpenMP) implementations, along with various optimization strategies such as weighted Jacobi, adaptive relaxation, and sparse matrix optimizations.

## Project Structure

*   `main.cpp`: The core C++ implementation containing:
    *   `BasicJacobiSolver`: Fundamental Jacobi algorithms.
    *   `AdvancedJacobiSolver`: Optimized implementations (Parallel, Weighted, Adaptive, Sparse).
    *   `MatrixGenerator`: Utilities for generating test matrices (Diagonally Dominant, Poisson 2D, SPD).
    *   `ComprehensivePerformanceAnalyzer`: Benchmarking and analysis framework.
*   `visualise.py`: A Python script that:
    *   Compiles and runs the C++ executable (if not already running).
    *   Parses the output.
    *   Generates performance visualization plots (Speedup, Efficiency, Convergence).

## Prerequisites

### 1. C++ Compiler with OpenMP Support
You need a C++ compiler that supports the OpenMP API for parallel programming.

*   **macOS**:
    *   Install `libomp` via Homebrew:
        ```bash
        brew install libomp
        ```
*   **Windows**:
    *   MinGW-w64 (recommended) or MSVC.
*   **Linux**:
    *   GCC is usually installed by default.

### 2. Python 3 and Libraries
The visualization script requires Python 3 and the following libraries:

```bash
pip install matplotlib seaborn pandas numpy
```

## Build and Run Instructions

### macOS

1.  **Compile the Code**:
    Since the default Apple Clang doesn't support OpenMP directly, use the following command (after installing `libomp`):

    ```bash
    clang++ -Xpreprocessor -fopenmp -std=c++17 -O3 main.cpp -o main -lomp
    ```

    *Alternatively, if you have Homebrew GCC installed (e.g., `gcc-14`):*
    ```bash
    g++-14 -fopenmp -std=c++17 -O3 main.cpp -o main
    ```

2.  **Run the Visualization Script**:
    ```bash
    python3 visualise.py
    ```
    This script will execute the `./main` program, capture the output, and generate the following plots:
    *   `jacobi_speedup_efficiency.png`
    *   `jacobi_strong_scaling.png`
    *   `jacobi_convergence_analysis.png`

### Windows

1.  **Compile the Code**:
    Assuming you are using MinGW (g++):

    ```bash
    g++ -fopenmp -std=c++17 -O3 main.cpp -o main.exe
    ```

2.  **Run the Visualization Script**:
    ```bash
    python visualise.py
    ```
    *Note: The script attempts to run `./main`. If it fails on Windows, you might need to run `main.exe` manually and save the output to `jacobi_research_output.txt`, then run the python script.*

    **Manual Run (if script fails):**
    ```bash
    main.exe > jacobi_research_output.txt
    python visualise.py
    ```

### Linux

1.  **Compile the Code**:
    ```bash
    g++ -fopenmp -std=c++17 -O3 main.cpp -o main
    ```

2.  **Run the Visualization Script**:
    ```bash
    python3 visualise.py
    ```

## Output

The program will output detailed analysis to the console (or `jacobi_research_output.txt`) and generate three PNG images visualizing the performance metrics.

*   **Speedup & Efficiency**: Compares different methods (Serial, Parallel, Weighted, Sparse).
*   **Strong Scaling**: Shows how performance scales with the number of threads.
*   **Convergence Analysis**: Visualizes the convergence rate and iteration count for different methods.
