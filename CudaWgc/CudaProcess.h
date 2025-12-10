#pragma once
#include"include.h"
#include "SynchronizedResourceQueue.h"
#include <cuda.h>
class CudaProcess
{
public:
    CudaProcess(SynchronizedResourceQueue& queue, int wight, int height);
	
	~CudaProcess();

    void InitCuda();



private:
    int m_width = 0;
    int m_height = 0;

    // 输入：上一帧的 NV12 数据
    cudaArray_t m_prevFrameY = nullptr;
    cudaArray_t m_prevFrameUV = nullptr;

    int* m_dirtyTileList = nullptr; // 存变化块 ID 的显存指针
    int* m_dirtyCounter = nullptr;  // 存变化数量的显存指针

    // 队列引用
    SynchronizedResourceQueue* m_resourceQueue;

    // 消费者线程使用的 CUDA Stream
    cudaStream_t m_cudaProcessStream = nullptr;

    // 差分结果的显存指针 (C 缓冲区)
    void* m_diffResultDevPtr = nullptr;

    // CPU 侧指针：用于保存前一帧的引用
    FrameResource* m_lastFrame = nullptr;

    cudaStream_t m_cudaStream = 0;
};

