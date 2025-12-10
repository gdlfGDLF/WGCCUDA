#include "WgcGetPic.h"
#include"include.h"
ID3D11Texture2D* GetD3D11TextureFromSurface(
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DSurface const& surface);

WgcGetPic::WgcGetPic()
{
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
    desc.Usage = D3D11_USAGE_DEFAULT;
	InitDevice();
}


WgcGetPic::~WgcGetPic()
{
    if (m_session) {
        m_session.Close();
    }
    if (m_cudaStream) {
        cudaStreamDestroy(m_cudaStream);
    }
}

int WgcGetPic::InitDevice()
{
    //设置使用的gpu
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

    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) winrt::check_hresult(hr);

    winrt::check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        nullptr, 0, D3D11_SDK_VERSION, d3dDevice.put(), nullptr, nullptr));

    d3dDevice->GetImmediateContext(d3dContext.put());

    const auto dxgiDevice = d3dDevice.as<IDXGIDevice>();
    {
        winrt::com_ptr<::IInspectable> inspectable;
        winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice.get(), inspectable.put()));
        winrtDevice = inspectable.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();
    }
    
    return 0;
}


std::vector<FrameResource> WgcGetPic::InitFrameRes(int N,
    const winrt::Windows::Graphics::Capture::GraphicsCaptureItem& captureItem)
{
    const auto size = captureItem.Size();

    desc.Width = size.Width;
    desc.Height = size.Height;
    desc.Format = DXGI_FORMAT_NV12;

    // 1. 创建 WGC 帧池（依赖尺寸）
    // WGC 内部缓冲区数量为 2
    m_framePool = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::Create(
        winrtDevice,
        winrt::Windows::Graphics::DirectX::DirectXPixelFormat::NV12,
        2,
        size);

    // 2. 创建 WGC 会话（依赖帧池）
    m_session = m_framePool.CreateCaptureSession(captureItem);

    std::vector<FrameResource> resources(N);
    HRESULT hr;

    for (int i = 0; i < N; i++)
    {
        // A. D3D11 纹理创建
        // 将创建的 ID3D11Texture2D 赋值给 FrameResource.d3d11Texture 智能指针
        hr = d3dDevice->CreateTexture2D(&desc, nullptr, resources[i].d3d11Texture.put());
        if (FAILED(hr)) { /* 错误处理 */ }

        // B. CUDA 注册
        // 将 D3D11 纹理注册到 CUDA，获得 cudaResource 句柄
        // cudaGraphicsD3D11RegisterResource 需要 ID3D11Texture2D*，我们使用 .get() 获取原始指针
        cudaError_t cuErr = cudaGraphicsD3D11RegisterResource(
            &resources[i].cudaResource,
            resources[i].d3d11Texture.get(),
            cudaGraphicsRegisterFlagsSurfaceLoadStore
        );
        if (cuErr != cudaSuccess) { /* 错误处理 */ }

        // C. CUDA Event 创建
        // 创建 Event 用于 GPU 读写同步
        cuErr = cudaEventCreate(&resources[i].writeCompleteEvent, cudaEventDisableTiming);
        if (cuErr != cudaSuccess) { /* 错误处理 */ }

        // D. 状态初始化
        resources[i].state = 0; // 初始状态为 0 (Empty)
    }

    // 最终返回这个 vector，用于初始化 SynchronizedResourceQueue
    return resources;
}

void WgcGetPic::StartCaptureThread()
{
    // 启动 WGC 采集会话（只需启动一次）
    m_session.StartCapture();

    // 启动线程，执行 CaptureLoopThread 方法
    m_captureThread = std::thread(&WgcGetPic::CaptureLoopThread, this);
}

void WgcGetPic::CaptureLoopThread()
{
    // 循环条件，直到程序要求停止
    while (m_running) // 实际中应使用一个 bool 标志 m_running
    {
        // 1. 【CPU 阻塞】从队列借一个空闲资源（等待 state == 0）
        FrameResource* currentResource = m_resourceQueue->popEmptySlot();

        // 如果 popEmptySlot 返回空，通常是线程被要求退出
        if (!currentResource) {
            break;
        }

        // 2. WGC 采集：获取最新帧（同步等待新帧）
        winrt::Windows::Graphics::Capture::Direct3D11CaptureFrame frame = m_framePool.TryGetNextFrame();

        if (!frame) {
            // 如果没有帧（可能是屏幕内容未变化或 WGC 速度太快）
            // 立即归还借到的资源，避免死锁
            m_resourceQueue->pushEmptySlot(currentResource);
            continue;
        }

        // 3. 【GPU 内部拷贝】将 WGC 临时纹理复制到共享纹理
        winrt::com_ptr<ID3D11Texture2D> sourceTexture;
        ID3D11Texture2D* rawSource = GetD3D11TextureFromSurface(frame.Surface());
        sourceTexture.attach(rawSource);

        // 使用 D3D11 上下文执行 GPU 复制命令
        d3dContext->CopySubresourceRegion(
            currentResource->d3d11Texture.get(), 0, 0, 0, 0, // 目标：我们创建的共享纹理
            sourceTexture.get(), 0, NULL);                        // 源：WGC 临时纹理

        frame.Close(); // 释放 WGC 临时帧

        // 4. 【GPU 同步】记录 Event，标记数据写入完成
        // 使用 m_cudaStream 确保 Event 记录在 GPU 拷贝命令之后
        cudaEventRecord(currentResource->writeCompleteEvent, m_cudaStream);

        // 5. 【CPU 唤醒】将资源归还给队列，唤醒消费者
        m_resourceQueue->pushFilledSlot(currentResource);
    }
}

ID3D11Texture2D* GetD3D11TextureFromSurface(
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DSurface const& surface)
{
    // 将 WinRT Surface 转换为 IDirect3DDxgiInterfaceAccess 接口
    // 这是获取底层 DXGI/D3D 接口的关键步骤
    winrt::com_ptr<IDirect3DDxgiInterfaceAccess> dxgiInterfaceAccess =
        surface.as<IDirect3DDxgiInterfaceAccess>();

    // 通过 GetInterface 方法获取底层的 ID3D11Texture2D 指针
    winrt::com_ptr<ID3D11Texture2D> d3dTexture = nullptr;

    // 使用 winrt::guid_of<ID3D11Texture2D> 来指定目标接口类型
    winrt::check_hresult(dxgiInterfaceAccess->GetInterface(
        winrt::guid_of<ID3D11Texture2D>(),
        d3dTexture.put_void()));

    // 释放 ComPtr 智能指针对资源的控制，并返回原生指针。
    // 注意：这里的返回的指针是临时的，引用计数不会增加。
    return d3dTexture.detach();
}