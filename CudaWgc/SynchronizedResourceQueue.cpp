#include "SynchronizedResourceQueue.h"

SynchronizedResourceQueue::SynchronizedResourceQueue(std::vector<FrameResource> resources)
{
    resources_ = std::move(resources);
}

// 获取一个空闲资源 (状态 0 -> 1)
FrameResource* SynchronizedResourceQueue::popEmptySlot()
{
    std::unique_lock<std::mutex> lock(mutex_);

    // 阻塞等待：等待直到有 state == 0 (Empty) 的资源
    empty_cond_.wait(lock, [this] {
        // 确保 m_running 退出机制，防止线程永远等待
        // if (!m_running) return true; // 实际项目中需要添加退出检查
        for (const auto& res : resources_) {
            if (res.state == 0) return true;
        }
        return false;
        });

    // 查找并标记第一个空闲资源
    for (auto& res : resources_) {
        if (res.state == 0) {
            // 状态 0 -> 1 (Filling)：WGC 线程已获取并正在写入
            res.state = 1;
            return &res;
        }
    }
    return nullptr; // 理论上不会执行
}

// 将资源标记为已填充 (状态 1 -> 2)
void SynchronizedResourceQueue::pushFilledSlot(FrameResource* res)
{
    // 注意：WGC 线程调用此函数时，GPU 拷贝和 Event 记录已经完成。
    std::lock_guard<std::mutex> lock(mutex_);

    // 状态 1 -> 2 (Filled)：WGC 写入完毕，资源已准备好供 CUDA 消费
    res->state = 2;

    // 唤醒所有等待 Filled 资源的消费者线程 (CUDA)
    filled_cond_.notify_all();
}







// 获取一个已填充资源 (状态 2 -> 3)
FrameResource* SynchronizedResourceQueue::popFilledSlot()
{
    std::unique_lock<std::mutex> lock(mutex_);

    // 阻塞等待：等待直到有 state == 2 (Filled) 的资源
    filled_cond_.wait(lock, [this] {
        // if (!m_running) return true; // 实际项目中需要添加退出检查
        for (const auto& res : resources_) {
            if (res.state == 2) return true;
        }
        return false;
        });

    // 找到第一个 Filled 资源，并改变其状态
    for (auto& res : resources_) {
        if (res.state == 2) {
            // 状态 2 -> 3 (In Use)：表示 CUDA 正在处理
            res.state = 3;
            return &res;
        }
    }
    return nullptr; // 理论上不会执行
}

// 将资源标记为空闲 (状态 3 -> 0)
void SynchronizedResourceQueue::pushEmptySlot(FrameResource* res)
{
    // 注意：CUDA 线程调用此函数时，CUDA 计算和 Unmap 已经完成。
    std::lock_guard<std::mutex> lock(mutex_);

    // 状态 3 -> 0 (Empty)：资源已归还，可供 WGC 重用
    res->state = 0;

    // 唤醒所有等待 Empty 资源的生产者线程 (WGC)
    empty_cond_.notify_all();
}
