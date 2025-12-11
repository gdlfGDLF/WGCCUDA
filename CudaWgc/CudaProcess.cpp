#include "CudaProcess.h"


extern "C" void LaunchDiffKernel_Wrapper(
    cudaTextureObject_t currentTex,
    cudaTextureObject_t prevTex,
    int width, int height,
    int* d_dirtyTileList,
    int* d_dirtyCounter,
    cudaStream_t stream
);
CudaProcess::~CudaProcess()
{
    Cleanup();
};

void CudaProcess::InitCuda(int weight,int height)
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
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(
        8, 8, 8, 8, // R, G, B, A 各 8 位
        cudaChannelFormatKindUnsigned
    );
    m_width = weight;
    m_height = height;
    // 2. 分配 cudaArray
    cudaError_t err = cudaMallocArray(
        &m_prevFrameY,
        &channelDesc, // 使用新的描述
        m_width,
        m_height,
        cudaArraySurfaceLoadStore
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
    //cudaHostAlloc
    // 3. 分配“计数器”
    // 只需要存一个整数，告诉 CPU 有多少块变了
    cudaError_t err2 = cudaMalloc((void**)&m_dirtyCounter, sizeof(int));
    if (err2 != cudaSuccess) {
        std::cerr << "Malloc Counter failed" << std::endl;
        return;
    }
    cudaHostAlloc((void**)&m_hostDirtyCounter, sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc((void**)&m_hostDirtyTileList, totalTiles * sizeof(int), cudaHostAllocDefault);
    // 4. 初始化显存（清零）
    cudaMemsetAsync(m_dirtyTileList, 0, totalTiles * sizeof(int), m_cudaStream);
    cudaMemsetAsync(m_dirtyCounter, 0, sizeof(int), m_cudaStream);


    std::cout << "CUDA Init Done. Total Tiles: " << totalTiles << std::endl;

}

void CudaProcess::CudaLoopThread()
{
    cudaSetDevice(0);
    std::cout << "[CUDA Thread] Started processing loop." << std::endl;

    while (m_running)
    {
        // =============================================================
        // 1. 【取货】从队列获取一个包含图像的资源
        // =============================================================
        // 这会阻塞，直到 WGC 采集到新的一帧，或者调用了 Shutdown
        FrameResource* res = m_resourceQueue->popFilledSlot();

        // 如果返回 nullptr，说明程序正在退出 (Queue Shutdown)
        if (!res) {
            break;
        }

        // =============================================================
        // 2. 【映射】将 DirectX 纹理映射到 CUDA 地址空间
        // =============================================================
         cudaError_t err = cudaGraphicsMapResources(1, &res->cudaResource, m_cudaStream);

        if (err != cudaSuccess) {
            std::cerr << "CUDA Map failed: " << cudaGetErrorString(err) << std::endl;
            // 即使失败，也要把资源归还，否则 WGC 那边会因为没有空闲资源而卡死
            
            m_resourceQueue->pushEmptySlot(res);
            continue;
        }

        // 获取映射后的 cudaArray 指针 (这是显存里的实际数据)
        cudaArray_t currentFrameArray;
        cudaGraphicsSubResourceGetMappedArray(&currentFrameArray, res->cudaResource, 0, 0);
        if (res->writeCompleteEvent) {
            cudaStreamWaitEvent(m_cudaStream, res->writeCompleteEvent, 0);
        }
        // =============================================================
        // 3. 【加工】执行核心算法 (Kernel)
        // =============================================================
        // 调用你之前写好的 ProcessDiff
        // 它会：创建纹理对象 -> 启动 Kernel -> 写入 m_dirtyCounter/List -> 更新上一帧
        ProcessDiff(currentFrameArray);

        // =============================================================
        // 4. 【收货】将结果传回 CPU
        // =============================================================

        // A. 先拷贝计数器 (Async 拷贝到 Pinned Memory)
        // m_hostDirtyCounter 是你在 InitCuda 用 cudaHostAlloc 分配的
        cudaMemcpyAsync(m_hostDirtyCounter, m_dirtyCounter, sizeof(int), cudaMemcpyDeviceToHost, m_cudaStream);

        // B. 【必须同步】等待计数器拷贝完成
        // 因为我们需要知道 h_count 的值，才能决定下一步拷多少数据
        cudaStreamSynchronize(m_cudaStream);

        int h_count = *m_hostDirtyCounter;

        if (h_count > 0) {
            // C. 拷贝具体的块 ID 列表
            // 只拷贝有效数据部分 (h_count * sizeof(int))
            cudaMemcpyAsync(
                m_hostDirtyTileList,     // CPU 端 Pinned Memory
                m_dirtyTileList,         // GPU 端显存
                h_count * sizeof(int),   // 字节数
                cudaMemcpyDeviceToHost,
                m_cudaStream
            );

            // D. 【必须同步】等待列表数据到位
            cudaStreamSynchronize(m_cudaStream);

            // =========================================================
            // 5. 【业务逻辑】处理变化数据
            // =========================================================

            if (h_count > 0) {
                // 发生了变化，正常打印
                // C. 拷贝具体的块 ID 列表 ...
                cudaMemcpyAsync(m_hostDirtyTileList, m_dirtyTileList, h_count * sizeof(int), cudaMemcpyDeviceToHost, m_cudaStream);
                cudaStreamSynchronize(m_cudaStream);

                std::cout << "[检测到变化] 变动块数: " << h_count << "      " << std::endl;
            }
            else
            {
                // 【新增】如果没有变化，也偶尔吱一声，证明活着
                static int idleCount = 0;
                if (idleCount++ % 60 == 0) {
                    std::cout << "[运行中] 画面静止 (Diff: 0)" << std::endl;
                }
            }
        }

        // =============================================================
        // 6. 【归还】解除映射并释放资源
        // =============================================================
        // 解除映射，允许 D3D 再次访问该纹理
        cudaGraphicsUnmapResources(1, &res->cudaResource, m_cudaStream);
      
        // 把空闲资源还给 WGC，让它去采下一张图
        m_resourceQueue->pushEmptySlot(res);
    }

    std::cout << "[CUDA Thread] Loop stopped." << std::endl;
}

void CudaProcess::ProcessDiff(cudaArray_t currentFrameArray)
{
    // -------------------------------------------------------
    // 1. 为 当前帧 (WGC) 创建纹理对象
    // -------------------------------------------------------
    cudaResourceDesc resDescCur = {};
    resDescCur.resType = cudaResourceTypeArray;
    resDescCur.res.array.array = currentFrameArray; // 来自 WGC Map

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint; // 点采样，精确对比

    texDesc.readMode = cudaReadModeElementType; // 读原始值

    cudaTextureObject_t texObjCurrent = 0;
    cudaCreateTextureObject(&texObjCurrent, &resDescCur, &texDesc, NULL);

    // -------------------------------------------------------
    // 2. 为 上一帧 (PrevY) 创建纹理对象
    // -------------------------------------------------------
    cudaResourceDesc resDescPrev = {};
    resDescPrev.resType = cudaResourceTypeArray;
    resDescPrev.res.array.array = m_prevFrameY; // 这是你在 InitCuda 里分配的

    cudaTextureObject_t texObjPrev = 0;
    cudaCreateTextureObject(&texObjPrev, &resDescPrev, &texDesc, NULL);

    // -------------------------------------------------------
    // 3. 准备 Kernel 参数
    // -------------------------------------------------------
    // 每次执行前必须清零计数器！
    cudaMemsetAsync(m_dirtyCounter, 0, sizeof(int), m_cudaStream);

    dim3 blockSize(32, 32);
    dim3 gridSize((m_width + 31) / 32, (m_height + 31) / 32);
    int gridWidth = gridSize.x;

    // -------------------------------------------------------
    // 4. 启动 Kernel
    // -------------------------------------------------------
    LaunchDiffKernel_Wrapper(
        texObjCurrent,
        texObjPrev,
        m_width,
        m_height,
        m_dirtyTileList,
        m_dirtyCounter,
        m_cudaStream
    );

    // -------------------------------------------------------
    // 5. 更新上一帧缓存 (重要！)
    // -------------------------------------------------------
    // 把当前帧的内容拷贝到 PrevY，供下一帧对比
    cudaMemcpy3DParms copyParams = { 0 };

    // 设置源和目标数组
    copyParams.srcArray = currentFrameArray;
    copyParams.dstArray = m_prevFrameY;

    // 设置拷贝区域的大小 (宽, 高, 深)
    // 注意：对于 cudaArray，这里的宽度是【元素个数/像素数】，不需要乘 sizeof
    copyParams.extent = make_cudaExtent(m_width, m_height, 1);

    // 设置拷贝类型
    copyParams.kind = cudaMemcpyDeviceToDevice;

    // 执行异步拷贝
    cudaError_t copyErr = cudaMemcpy3DAsync(&copyParams, m_cudaStream);

    if (copyErr != cudaSuccess) {
        std::cerr << "Copy PrevFrame failed: " << cudaGetErrorString(copyErr) << std::endl;
    }

    // -------------------------------------------------------
    // 6. 回收临时的纹理对象
    // -------------------------------------------------------
    cudaDestroyTextureObject(texObjCurrent);
    cudaDestroyTextureObject(texObjPrev);

    // -------------------------------------------------------
    // 7. (可选) 可以在这里把计数器拷回 CPU 看看有没有变动
    // -------------------------------------------------------
    // ... 参考上个回答的拷贝逻辑 ...
    // 【临时调试用】强制同步设备，检查是否有异步错误
// 如果这里报错 "Unknown Error" 或 "Launch Failed"，说明之前的 Kernel 写越界了
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "!!! GPU CRASH DETECTED !!! : " << cudaGetErrorString(err) << std::endl;
    }

}

void CudaProcess::Cleanup()
{
    // ---------------------------------------------------------
    // 1. 【核心】先停止消费者线程
    // ---------------------------------------------------------
    m_running = false;

    // 如果线程还在 wait 状态，可能需要一种机制唤醒它让它退出 
    // (通常 pushEmpty/Filled 会唤醒，或者由 WGC 关闭触发退出)
    // 这里假设线程能检测到 m_running 并退出
    if (m_thread.joinable()) {
        m_thread.join();
    }

    // ---------------------------------------------------------
    // 2. 释放 GPU 显存 (Device Memory)
    // ---------------------------------------------------------
    if (m_dirtyTileList) {
        cudaFree(m_dirtyTileList);
        m_dirtyTileList = nullptr;
    }

    if (m_dirtyCounter) {
        cudaFree(m_dirtyCounter);
        m_dirtyCounter = nullptr;
    }

    // ---------------------------------------------------------
    // 3. 释放 CUDA Array (上一帧缓存)
    // ---------------------------------------------------------
    if (m_prevFrameY) {
        cudaFreeArray(m_prevFrameY); // 专用的释放函数
        m_prevFrameY = nullptr;
    }

    // ---------------------------------------------------------
    // 4. 释放 CPU 锁页内存 (Pinned Memory)
    // ---------------------------------------------------------
    if (m_hostDirtyTileList) {
        cudaFreeHost(m_hostDirtyTileList); // 专用的释放函数
        m_hostDirtyTileList = nullptr;
    }

    if (m_hostDirtyCounter) {
        cudaFreeHost(m_hostDirtyCounter); // 【必须】用 cudaFreeHost
        m_hostDirtyCounter = nullptr;
    }

    // ---------------------------------------------------------
    // 5. 销毁流
    // ---------------------------------------------------------
    if (m_cudaStream) {
        cudaStreamSynchronize(m_cudaStream); // 确保流里没任务了
        cudaStreamDestroy(m_cudaStream);
        m_cudaStream = nullptr;
    }

    std::cout << "CudaProcess Cleanup Done." << std::endl;
}

void CudaProcess::CudaStart()
{
    m_running = true;
    m_thread = std::thread(&CudaProcess::CudaLoopThread, this);
}

void CudaProcess::Cudastop()
{
    m_running = false; // 1. 标记标志位

    // 2. 【关键】通知队列关门，强制唤醒 popFilledSlot 里睡着的线程
    if (m_resourceQueue) {
        m_resourceQueue->Shutdown();
    }

    // 3. 等待线程结束
    if (m_thread.joinable()) {
        m_thread.join();
    }
}
