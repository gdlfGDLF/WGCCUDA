#pragma once
#include"include.h"
#include <mutex>
#include <vector>

class SynchronizedResourceQueue
{
    // 资源状态定义：
    // 0: Empty (空闲，可供 WGC 写入)
    // 1: Filling (WGC 正在写入/GPU 拷贝中)
    // 2: Filled (写入完成，可供 CUDA 读取)
    // 3: In Use (CUDA 正在处理中)
public:
    // 构造函数：接受所有预创建的 FrameResource 实例
    SynchronizedResourceQueue(std::vector<FrameResource> resources);

    // --- 生产者 (WGC 线程) 接口 ---

    // 阻塞式获取一个空闲资源（借空托盘）
    FrameResource* popEmptySlot();

    // 将已填充的资源提交给消费者（还满箱子）
    void pushFilledSlot(FrameResource* res);

    // --- 消费者 (CUDA 线程) 接口（后续实现） ---
    FrameResource* popFilledSlot();
    FrameResource* pushEmptySlot(FrameResource* res);

    void Shutdown();
private:
    bool m_active = true;
    std::vector<FrameResource> resources_; // 存储所有 FrameResource 
    std::mutex mutex_;                   // 互斥锁：保护对 resources_ 的访问
    std::condition_variable empty_cond_;  // 条件变量：WGC 线程等待空闲资源时使用
    std::condition_variable filled_cond_; // 条件变量：CUDA 线程等待已填充资源时使用

};

