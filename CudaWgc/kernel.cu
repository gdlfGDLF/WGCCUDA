#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cuda_d3d11_interop.h" 
#include <cstring> // For memset

// 辅助函数：将 cudaArray_t 转换为 cudaSurfaceObject_t
// Surface Object 才是 Kernel 内部用于读写的句柄
__host__ cudaSurfaceObject_t ArrayToSurface(cudaArray_t d_array) {
    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = d_array;

    cudaSurfaceObject_t surface;
    cudaCreateSurfaceObject(&surface, &resDesc);
    return surface;
}

// ----------------------------------------------------
// 1. 设备函数 (Kernel)
// ----------------------------------------------------
// Kernel 接收三个 Surface Object：Frame A (输入), Frame B (输入), Diff (输出)
__global__ void DifferentialKernel(cudaSurfaceObject_t surfA, cudaSurfaceObject_t surfB, cudaSurfaceObject_t surfDiff, int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {

        uchar4 pixelA, pixelB;

        // 1. 从 Surface A 和 B 读取像素 (B8G8R8A8 映射到 uchar4 {B, G, R, A})
        // surf2Dread 的 X 坐标必须是字节偏移，所以要乘以 sizeof(uchar4) (即 4)
        surf2Dread(&pixelA, surfA, x * sizeof(uchar4), y);
        surf2Dread(&pixelB, surfB, x * sizeof(uchar4), y);

        // 2. 计算差分 (逐通道绝对差值)
        uchar4 diff_pixel;

        // 计算绝对差值并放大，以便更容易看到变化 (例如乘以 5)
        diff_pixel.x = abs((int)pixelA.x - (int)pixelB.x) * 5; // Blue
        diff_pixel.y = abs((int)pixelA.y - (int)pixelB.y) * 5; // Green
        diff_pixel.z = abs((int)pixelA.z - (int)pixelB.z) * 5; // Red

        // 保持不透明
        diff_pixel.w = 255; // Alpha

        // 3. 写入差分结果到 Surface Diff
        surf2Dwrite(diff_pixel, surfDiff, x * sizeof(uchar4), y);
    }
}


// ----------------------------------------------------
// 2. 主机函数 (封装 Kernel 启动)
// ----------------------------------------------------
extern "C" cudaError_t LaunchDifferentialKernel(cudaArray_t d_arrayA, cudaArray_t d_arrayB, cudaArray_t d_arrayDiff, int width, int height)
{
    // 1. 从 cudaArray_t 创建 Surface Objects
    cudaSurfaceObject_t surfA = ArrayToSurface(d_arrayA);
    cudaSurfaceObject_t surfB = ArrayToSurface(d_arrayB);
    cudaSurfaceObject_t surfDiff = ArrayToSurface(d_arrayDiff);

    // 2. 配置启动
    const int BLOCK_SIZE_X = 16;
    const int BLOCK_SIZE_Y = 16;
    dim3 threads(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 blocks((width + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, (height + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y);

    // 3. 启动 Kernel
    DifferentialKernel << <blocks, threads >> > (surfA, surfB, surfDiff, width, height);

    // 4. 清理 Surface Objects (注意：不能清理 cudaArray_t，因为它仍被 D3D 资源持有)
    cudaDestroySurfaceObject(surfA);
    cudaDestroySurfaceObject(surfB);
    cudaDestroySurfaceObject(surfDiff);

    return cudaGetLastError();
}