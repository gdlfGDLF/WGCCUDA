#include "CudaProcess.h"

CudaProcess::CudaProcess(SynchronizedResourceQueue& queue, int wight, int height)
    :m_resourceQueue(&queue), m_width(wight), m_height(height) {
    InitCuda();
}
CudaProcess::~CudaProcess()
{
    ////cudafree!!!!
    if (m_prevFrameY) {
        cudaFreeArray(m_prevFrameY);
    }
    if (m_prevFrameUV) {
        cudaFreeArray(m_prevFrameUV);
    }
};

void CudaProcess::InitCuda()
{
    cudaError_t cuErr = cudaStreamCreateWithFlags(&m_cudaStream, cudaStreamNonBlocking);
    if (cuErr != cudaSuccess) {
        std::cerr << "CUDA Stream creation failed: " << cudaGetErrorString(cuErr) << std::endl;
        throw std::exception("CUDA Stream init failed");
    }

    cudaError_t cuStatus = cudaSetDevice(0);
    if (cuStatus != cudaSuccess) {
        std::cerr << "CUDA device initialization failed: " << cudaGetErrorString(cuStatus) << std::endl;
        throw std::exception("CUDA init failed");
    }


    /////....分配显存
    cudaChannelFormatDesc y_desc = cudaCreateChannelDesc(
        8,    // x 通道：8位
        0, 0, 0,
        cudaChannelFormatKindUnsigned // 无符号整数
    );

    // 2. 分配 cudaArray
    cudaError_t cuErr_PrevY = cudaMallocArray(
        &m_prevFrameY,
        &y_desc,
        m_width,
        m_height,
        cudaArraySurfaceLoadStore // 允许作为 Surface Object 或 Texture Object 使用
    );

    // 1. 计算我们需要把屏幕切成多少块
     // 假设块大小是 32x32
    int BLOCK_SIZE = 32;
    int gridW = (m_width + BLOCK_SIZE - 1) / BLOCK_SIZE;  // 横向有多少块
    int gridH = (m_height + BLOCK_SIZE - 1) / BLOCK_SIZE; // 纵向有多少块
    int totalTiles = gridW * gridH; // 总块数

    // 2. 分配“脏块列表”
    // 最坏的情况是全屏都变了，所以大小等于总块数
    cudaError_t err1 = cudaMalloc((void**)&m_dirtyTileList, totalTiles * sizeof(int));
    if (err1 != cudaSuccess) {
        // 记得加错误处理
        std::cerr << "Malloc TileList failed" << std::endl;
        return;
    }

    // 3. 分配“计数器”
    // 只需要存一个整数，告诉 CPU 有多少块变了
    cudaError_t err2 = cudaMalloc((void**)&m_dirtyCounter, sizeof(int));
    if (err2 != cudaSuccess) {
        std::cerr << "Malloc Counter failed" << std::endl;
        return;
    }

    // 4. 初始化显存（清零）
    cudaMemsetAsync(m_dirtyTileList, 0, totalTiles * sizeof(int), m_cudaStream);
    cudaMemsetAsync(m_dirtyCounter, 0, sizeof(int), m_cudaStream);

    std::cout << "CUDA Init Done. Total Tiles: " << totalTiles << std::endl;





   
}
