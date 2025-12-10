#pragma once
#include"include.h"
#include <mutex>



class SynchronizedResourceQueue
{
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
    void pushEmptySlot(FrameResource* res);

private:
    std::vector<FrameResource> resources_; // 存储所有 FrameResource 
    std::mutex mutex_;                   // 互斥锁：保护对 resources_ 的访问
    std::condition_variable empty_cond_;  // 条件变量：WGC 线程等待空闲资源时使用
    std::condition_variable filled_cond_; // 条件变量：CUDA 线程等待已填充资源时使用

};

