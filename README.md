# CUDA-Accelerated-Sobel-Edge-Detection

## Project Overview

This project implements a GPU-accelerated Sobel Edge Detection
algorithm using NVIDIA CUDA to improve the performance of image
processing tasks.

The Sobel operator identifies edges in digital images by detecting
changes in pixel intensity. By utilizing CUDA-based parallel
processing, multiple pixels can be processed simultaneously,
reducing computational overhead compared to traditional sequential
CPU processing.

This project demonstrates the practical application of GPU
programming, parallel computing, and digital image processing.

## Objectives

- Implement the Sobel Edge Detection algorithm using CUDA.
- Utilize GPU threads for parallel image processing.
- Reduce image processing execution time.
- Understand CUDA memory management and kernel execution.
- Explore the performance benefits of GPU-based computation.
- Demonstrate the application of parallel computing in computer vision.

## Key Features

- GPU-accelerated image processing.
- Parallel pixel-level computation.
- Horizontal and vertical edge detection.
- CUDA kernel-based implementation.
- Grayscale image processing.
- Efficient CPU-to-GPU data transfer.
- Support for computationally intensive image processing tasks.

## Technologies Used

| Technology | Purpose |
|------------|---------|
| CUDA | GPU parallel programming |
| C/C++ | Algorithm implementation |
| NVIDIA GPU | Parallel computation |
| CUDA Toolkit | Compilation and execution |
| GitHub | Version control and project hosting |

## Sobel Edge Detection Algorithm

The Sobel operator uses two 3 × 3 convolution matrices to
calculate horizontal and vertical intensity gradients.

### Horizontal Gradient (Gx)

    -1   0   1
    -2   0   2
    -1   0   1

### Vertical Gradient (Gy)

    -1  -2  -1
     0   0   0
     1   2   1

The gradient magnitude is calculated using:

    G = sqrt(Gx² + Gy²)

Pixels with higher gradient values represent stronger edges
in the image.

## Project Workflow

    Input Image
         |
         v
    Grayscale Conversion
         |
         v
    Transfer Data from CPU to GPU
         |
         v
    CUDA Kernel Execution
         |
         v
    Sobel Gradient Calculation
         |
         v
    Edge Magnitude Calculation
         |
         v
    Transfer Results from GPU to CPU
         |
         v
    Edge Detected Output Image

## CUDA Implementation

The image processing workload is distributed across multiple
GPU threads. Each thread processes an individual pixel and
calculates its gradient using neighboring pixel values.

The major CUDA operations involved are:

- cudaMalloc() - Allocates device memory.
- cudaMemcpy() - Transfers data between host and device.
- CUDA Kernel - Performs parallel Sobel computation.
- cudaDeviceSynchronize() - Synchronizes GPU execution.
- cudaFree() - Releases allocated device memory.

This approach allows thousands of pixels to be processed
concurrently on compatible NVIDIA GPUs.

## System Requirements

- NVIDIA CUDA-compatible GPU
- NVIDIA GPU drivers
- CUDA Toolkit
- C/C++ compiler
- Windows or Linux operating system

Google Colab with a GPU-enabled runtime can also be used
as an alternative development environment.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/RNSOMNATH28/Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks.git
```

### 2. Navigate to the Project Directory

```bash
cd Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks
```

### 3. Verify CUDA Installation

```bash
nvcc --version
```

### 4. Check GPU Availability

```bash
nvidia-smi
```

### 5. Compile the CUDA Program

Replace `source.cu` with the actual CUDA source filename.

```bash
nvcc source.cu -o sobel
```

### 6. Execute the Program

Linux:

```bash
./sobel
```

Windows:

```bash
sobel.exe
```

Supply any required input image arguments according to the
source code implementation.

## Expected Results

The Sobel Edge Detection algorithm produces an output image
highlighting object boundaries, shapes, and significant
intensity variations.

The GPU-based implementation is designed to improve processing
efficiency through parallel computation.

Actual performance improvements depend on image size,
GPU architecture, memory transfer overhead, and implementation.

## Advantages

- Parallel processing of multiple image pixels.
- Potential reduction in computation time.
- Improved scalability for large images.
- Efficient utilization of GPU computing resources.
- Practical implementation of CUDA programming concepts.

## Applications

- Computer Vision
- Medical Image Processing
- Autonomous Vehicles
- Object Detection
- Video Surveillance
- Industrial Quality Inspection
- Satellite Image Analysis
- Real-Time Image Processing

## Future Enhancements

- Real-time video edge detection.
- Integration with OpenCV.
- Shared memory optimization.
- CPU and GPU performance benchmarking.
- Support for high-resolution images.
- Integration with AI-based computer vision applications.
- Multi-GPU processing support.

## Learning Outcomes

Through this project, the following concepts are explored:

- GPU architecture and parallel computing.
- CUDA threads, blocks, and grids.
- Host and device memory management.
- CUDA kernel development.
- Digital image processing techniques.
- Performance optimization using GPU acceleration.

## Conclusion

This project demonstrates how CUDA can be used to accelerate
the Sobel Edge Detection algorithm through parallel processing.
By distributing image processing operations across GPU threads,
the implementation highlights the potential of GPU computing
for computationally intensive computer vision applications.

## Author

**R N Somnath**

Artificial Intelligence and Machine Learning

Saveetha Engineering College, Chennai

GitHub: https://github.com/RNSOMNATH28

## Acknowledgements

- NVIDIA CUDA Documentation
- Coursera GPU Programming Course
- Saveetha Engineering College
- Original project contributors

## References

- https://developer.nvidia.com/cuda-zone
- https://docs.nvidia.com/cuda/
- https://opencv.org/

---

If you find this project useful, consider giving this repository
a star.
