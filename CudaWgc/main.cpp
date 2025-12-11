#include <iostream>
#include <vector>
#include "WgcGetPic.h"
#include "CudaProcess.h"
#include "SynchronizedResourceQueue.h"
#include <windows.graphics.capture.interop.h>
#include <winuser.h>
winrt::Windows::Graphics::Capture::GraphicsCaptureItem CreateCaptureItemForPrimaryMonitor();
int main()
{
    try {
        // ---------------------------------------------------------
        // 1. 初始化 WGC 和 CUDA 对象
        // ---------------------------------------------------------
        std::locale::global(std::locale(""));
        winrt::init_apartment(winrt::apartment_type::multi_threaded);
        WgcGetPic wgc;
        CudaProcess cudaProc;

        // 初始化设备 (WGC 和 CUDA 的上下文初始化)
        // 注意：顺序很重要，通常先初始化 CUDA 拿到 Device 0，
        // WGC 部分的 D3D Device 创建通常在 WgcGetPic 构造或 Init 里完成
        auto item = CreateCaptureItemForPrimaryMonitor();
        std::wcout << L"Capture Target: " << item.DisplayName().c_str() << std::endl;
        cudaProc.InitCuda(item.Size().Width, item.Size().Height);
        wgc.InitDevice();
        // ---------------------------------------------------------
        // 2. 创建并共享 资源池与队列
        // ---------------------------------------------------------
        // WGC 负责创建资源（因为它知道纹理大小和格式）
        // InitFrameRes 返回资源 vector
        auto resources = wgc.InitFrameRes(10, item); // 3帧缓冲

        // 创建线程安全的队列 (使用 shared_ptr 以便在两个类之间共享)
        auto queue = std::make_shared<SynchronizedResourceQueue>(std::move(resources));

        // 【关键步骤】将同一个队列指针传给两个对象
        wgc.SetQuene(queue);      // 生产者持有队列
        cudaProc.SetQuene(queue); // 消费者持有队列

        // ---------------------------------------------------------
        // 3. 启动线程 (Start)
        // ---------------------------------------------------------
        std::cout << "Starting threads..." << std::endl;

        // 这里调用各自类内部的 Start()，它们内部会创建 std::thread
        wgc.StartCaptureThread(); // 内部启动 WGC 线程
        cudaProc.CudaStart();         // 内部启动 CUDA 线程

        // ---------------------------------------------------------
        // 4. 主线程阻塞 (防止程序直接退出)
        // ---------------------------------------------------------
        std::cout << "Running... Press ENTER to stop." << std::endl;
        std::cin.get(); // 卡住主线程，等待用户按回车

        // ---------------------------------------------------------
        // 5. 停止与清理
        // ---------------------------------------------------------
        std::cout << "Stopping..." << std::endl;

        // 优雅退出：先设标志位，再关队列，最后 join 线程
        wgc.StopCapture(); // WGC 停止采集
        cudaProc.Cudastop();   // CUDA 停止计算

        // 资源会自动析构 (RAII)，但显式清理是个好习惯
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
winrt::Windows::Graphics::Capture::GraphicsCaptureItem CreateCaptureItemForPrimaryMonitor()
{
    // 1. 获取主显示器的句柄 (HMONITOR)
    // HWND_DESKTOP (0) 代表桌面窗口
    // MONITOR_DEFAULTTOPRIMARY 保证如果找不到，就返回主显示器
    HMONITOR hMonitor = MonitorFromWindow(GetDesktopWindow(), MONITOR_DEFAULTTOPRIMARY);

    // 2. 获取 GraphicsCaptureItem 的互操作工厂接口
    // 这是一个特殊的 COM 接口，允许我们从 HMONITOR 创建 Item
    auto interop_factory = winrt::get_activation_factory<
        winrt::Windows::Graphics::Capture::GraphicsCaptureItem,
        IGraphicsCaptureItemInterop>();

    winrt::Windows::Graphics::Capture::GraphicsCaptureItem item = nullptr;

    // 3. 调用 CreateForMonitor
    // 这里的 guid_of 是为了告诉 COM 我们想要回传什么类型的接口指针
    winrt::check_hresult(interop_factory->CreateForMonitor(
        hMonitor,
        winrt::guid_of<winrt::Windows::Graphics::Capture::GraphicsCaptureItem>(),
        winrt::put_abi(item) // 将指针放入 item
    ));

    return item;
}