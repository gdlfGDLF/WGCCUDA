#include "SynchronizedResourceQueue.h"

SynchronizedResourceQueue::SynchronizedResourceQueue(std::vector<FrameResource> resources)
{
    resources_ = std::move(resources);
}

// 获取一个空闲资源 (状态 0 -> 1)
FrameResource* SynchronizedResourceQueue::popEmptySlot()
{
    std::unique_lock<std::mutex> lock(mutex_);

    empty_cond_.wait(lock, [this] {
        // 1. 如果系统要求停止，必须返回 true 以便跳出 wait
        if (!m_active) return true;

        // 2. 正常的等待条件
        for (const auto& res : resources_) {
            if (res.state == 0) return true;
        }
        return false;
        });

    // 醒来后，先检查是否是因为停止而唤醒的
    if (!m_active) {
        
        return nullptr;
    }

    // ... 原有的查找逻辑 ...
    for (auto& res : resources_) {
        if (res.state == 0) {
            res.state = 1;
            return &res;
        }
    }
    return nullptr;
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
    filled_cond_.wait(lock, [this] {
        // 如果队列停止了(m_active==false)，也要停止等待，返回 true 让 wait 结束
        return !m_active || std::any_of(resources_.begin(), resources_.end(),
            [](const FrameResource& r) { return r.state == 2; });
        });

    // 醒来后检查：如果是被 Shutdown 叫醒的，且没有资源可用，返回 nullptr
    if (!m_active && std::none_of(resources_.begin(), resources_.end(),
        [](const FrameResource& r) { return r.state == 2; })) {
        return nullptr;
    }

    // ... 原有的取资源逻辑 ...
    for (auto& res : resources_) {
        if (res.state == 2) {
            res.state = 3;
            return &res;
        }
    }
    return nullptr;
}

// 将资源标记为空闲 (状态 3 -> 0)
FrameResource* SynchronizedResourceQueue::pushEmptySlot(FrameResource* res)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);

        res->state = 0; // 重置为 Empty，供生产者使用

        empty_cond_.notify_one();
    }
    return nullptr;
}


void SynchronizedResourceQueue::Shutdown()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        m_active = false;
    }
    // 疯狂摇醒所有睡着的线程
    empty_cond_.notify_all();
    filled_cond_.notify_all();
}
