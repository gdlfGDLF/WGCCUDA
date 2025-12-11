#pragma once
#include <iostream>
#include <Windows.h>
#include <dxgi1_2.h>
#include <d3d11.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <dwmapi.h>
#include <thread>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h> // 必须包含


// 链接必要的库
#pragma comment(lib,"Dwmapi.lib")
#pragma comment(lib,"windowsapp.lib")
#pragma comment(lib,"d3d11.lib")
#pragma comment(lib,"dxguid.lib")
#pragma comment(lib,"ole32.lib") 
#pragma comment(lib,"uuid.lib")

//缓冲区结构体的定义
struct FrameResource
{
    // D3D11 纹理指针：WGC 写入的目标，必须是共享纹理。
     // 使用 ComPtr 来自动管理 ID3D11Texture2D 的引用计数。
    winrt::com_ptr<ID3D11Texture2D> d3d11Texture = nullptr;

    // CUDA 注册资源句柄：通过注册 d3d11Texture 获得。
    // 它是 CUDA 访问该显存区域的引用。
    cudaGraphicsResource_t cudaResource = nullptr;

    // CUDA 事件：用于 GPU 侧同步。
    // WGC 写入完成后记录，CUDA Kernel 启动前等待。
    cudaEvent_t writeCompleteEvent = nullptr;

    winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame wgcFrame = nullptr;

    // 资源状态标志 (Host 侧 CPU 使用，确保线程安全)
    // 0: Empty (空闲/可写), 1: Filled (已满/可读), 2: In Use (计算中)
    // 必须通过互斥锁 (Mutex) 访问和修改。
    int state = 0;
};