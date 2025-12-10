#include "SynchronizedResourceQueue.h"

SynchronizedResourceQueue::SynchronizedResourceQueue(std::vector<FrameResource> resources)
{

}

FrameResource* SynchronizedResourceQueue::popEmptySlot()
{
    // 1. 获取锁：保护资源列表
    std::unique_lock<std::mutex> lock(mutex_);

    // 2. 阻塞等待：如果没有 state == 0 的资源，线程将休眠
    empty_cond_.wait(lock, [this] {
        // 查找是否有空闲资源（state == 0）
        for (const auto& res : resources_) {
            if (res.state == 0) return true;
        }
        return false;
        });

    // 3. 找到第一个空闲资源，并改变其状态
    for (auto& res : resources_) {
        if (res.state == 0) {
            // 标记为 1 (Filled)：表示 WGC 正在写入，这个槽位已被占用
            res.state = 1;
            return &res;
        }
    }
    return nullptr;
}

void SynchronizedResourceQueue::pushFilledSlot(FrameResource* res)
{
    std::lock_guard<std::mutex> lock(mutex_);
    filled_cond_.notify_all();
}
