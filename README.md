# CUDA Matrix Multiplication

Parallel matrix multiplication using CUDA with naive and tiled optimizations.

## Build

```bash
make
```

## Run

```bash
./matrix_mul 1024
```

Pass matrix size as argument (default 1024).

## Profile

```bash
make profile
```

Or with nsys:

```bash
nsys profile ./matrix_mul 1024
```

## Implementation Details

**Naive Kernel:**
- Each thread computes one output element
- Block: 16×16 threads
- Grid: ceil(N/16)×ceil(N/16) blocks
- Memory access: Global memory only

**Tiled Kernel:**
- Uses shared memory for cache optimization
- Tiles: BLOCK_SIZE×BLOCK_SIZE
- Reduces global memory traffic
- Faster for larger matrices

## Output

Displays:
- CPU baseline time
- Naive GPU kernel time and error
- Tiled GPU kernel time and error
- Block/grid configuration
- Total threads launched
