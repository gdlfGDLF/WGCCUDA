#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include "cuda_d3d11_interop.h" 
#include <cstring> 

constexpr auto BLOCK_SIZE = 32;

extern "C" void LaunchDiffKernel_Wrapper(
    cudaTextureObject_t currentTex,
    cudaTextureObject_t prevTex,
    int width, int height,
    int* d_dirtyTileList,
    int* d_dirtyCounter,
    cudaStream_t stream
);
__global__ void checkDiffKernel_Texture(
    cudaTextureObject_t currentTex, // 当前帧 (通过纹理读取)
    cudaTextureObject_t prevTex,    // 上一帧 (通过纹理读取)
    int width, int height,          // 图像尺寸
    int* d_dirtyTileList,           // [输出] 变化块的 ID 列表
    int* d_dirtyCounter,            // [输出] 变化块计数器
    int gridWidth                   // 网格宽度 (一行有多少个块)
) {
    // 1. 计算像素坐标
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 2. 共享内存标志位 (整个 Block 共享一个 bool)
    __shared__ int s_isBlockDirty;

    // 线程 0 初始化标志位
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_isBlockDirty = 0;
    }
    __syncthreads();

    // 3. 对比逻辑
    if (x < width && y < height) {
        // 【修改点 1】读取类型改为 uchar4
        uchar4 curr = tex2D<uchar4>(currentTex, x, y);
        uchar4 prev = tex2D<uchar4>(prevTex, x, y);

        // 【修改点 2】计算 RGB 差异之和 (忽略 Alpha)
        int diff = abs((int)curr.x - (int)prev.x) +
            abs((int)curr.y - (int)prev.y) +
            abs((int)curr.z - (int)prev.z);

        // 【修改点 3】阈值稍微调高 (比如 15-30)，因为是 3 个通道累加
        if (diff > 20) {
            s_isBlockDirty = 1;
        }
    }

    // 等待 Block 内所有线程判断完毕
    __syncthreads();

    // 4. 写入结果 (仅由线程 0 执行，减少原子竞争)
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        if (s_isBlockDirty == 1) {
            // 原子加，获取写入位置
            int idx = atomicAdd(d_dirtyCounter, 1);

            // 计算当前 Block 的唯一 ID (例如: y * gridWidth + x)
            // 这样 CPU 拿到 ID 就能算出矩形坐标
            int blockId = blockIdx.y * gridWidth + blockIdx.x;

            d_dirtyTileList[idx] = blockId;
        }
    }
}
void LaunchDiffKernel_Wrapper(
    cudaTextureObject_t currentTex,
    cudaTextureObject_t prevTex,
    int width, int height,
    int* d_dirtyTileList,
    int* d_dirtyCounter,
    cudaStream_t stream
) {
    dim3 blockSize(32, 32);
    dim3 gridSize((width + 31) / 32, (height + 31) / 32);
    int gridWidth = gridSize.x;

    checkDiffKernel_Texture <<<gridSize, blockSize, 0, stream>>> (
        currentTex,
        prevTex,
        width,
        height,
        d_dirtyTileList,
        d_dirtyCounter,
        gridWidth
        );


}