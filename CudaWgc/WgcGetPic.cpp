#include "WgcGetPic.h"
#include"include.h"
ID3D11Texture2D* GetD3D11TextureFromSurface(
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DSurface const& surface);

WgcGetPic::WgcGetPic()
{
   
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
    memset(&desc, 0, sizeof(desc));
    desc.Width = size.Width;
    desc.Height = size.Height;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED; // 如果不需要跨进程共享，也可以设为 0
    desc.Usage = D3D11_USAGE_DEFAULT;




    // 1. 创建 WGC 帧池（依赖尺寸）
    // WGC 内部缓冲区数量为 2
    if (!winrtDevice) {
        throw std::runtime_error("winrtDevice is null!");
    }
    std::cout << "Size: " << size.Width << "x" << size.Height << std::endl;
    /*m_framePool = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::Create(
        winrtDevice,
        winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
        2,
        size);*/
    m_framePool = winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::CreateFreeThreaded(
        winrtDevice,
        winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized,
        2,
        size);
    // 2. 创建 WGC 会话（依赖帧池）
    m_session = m_framePool.CreateCaptureSession(captureItem);
    //关闭黄色框
    m_session.IsBorderRequired(false);

    std::vector<FrameResource> resources(N);
    HRESULT hr;

    for (int i = 0; i < N; i++)
    {
        // A. D3D11 纹理创建
        // 将创建的 ID3D11Texture2D 赋值给 FrameResource.d3d11Texture 智能指针
        hr = d3dDevice->CreateTexture2D(&desc, nullptr, resources[i].d3d11Texture.put());
        if (FAILED(hr)) { 
            std::cout << "CreateTexture2D Failed! HRESULT: " << std::hex << hr << std::endl;
        }

        // B. CUDA 注册
        // 将 D3D11 纹理注册到 CUDA，获得 cudaResource 句柄
        // cudaGraphicsD3D11RegisterResource 需要 ID3D11Texture2D*，我们使用 .get() 获取原始指针
        cudaError_t cuErr = cudaGraphicsD3D11RegisterResource(
            &resources[i].cudaResource,
            resources[i].d3d11Texture.get(),
            cudaGraphicsRegisterFlagsNone
        );
        if (cuErr != cudaSuccess) { 
        std::cout << "cudaGraphicsD3D11RegisterResource Error: " << std::hex << hr << std::endl;
        }

        // C. CUDA Event 创建
        // 创建 Event 用于 GPU 读写同步
        cuErr = cudaEventCreate(&resources[i].writeCompleteEvent, cudaEventDisableTiming);
        if (cuErr != cudaSuccess) { 
        std::cout << "cudaEventCreate Error: " << std::hex << hr << std::endl;
        }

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
    Sleep(1);
    // 启动线程，执行 CaptureLoopThread 方法
    m_captureThread = std::thread(&WgcGetPic::CaptureLoopThread, this);
}

void WgcGetPic::StopCapture()
{
    m_running = false;
    std::cout << "[Wgc Thread] Started processing loop." << std::endl;
    // 同样调用 Queue 的 Shutdown 
    if (m_resourceQueue) {
        m_resourceQueue->Shutdown();
    }

    if (m_captureThread.joinable()) {
        m_captureThread.join();
    }
}

void WgcGetPic::CaptureLoopThread()
{
    // =============================================================
    // 1. 【核心修复】初始化线程环境
    // =============================================================

    // A. 必须为当前线程初始化 WinRT/COM，否则 WGC 可能工作不正常
    winrt::init_apartment(winrt::apartment_type::multi_threaded);

    // B. 【至关重要】必须绑定 CUDA 上下文！
    // 确保 cudaEventRecord 和 CudaProcess 使用的是同一个 GPU 上下文
    cudaSetDevice(0);

    std::cout << "[WGC Thread] Loop started." << std::endl;

    while (m_running)
    {
        // 使用 try-catch 包裹，防止线程因为意外错误静默退出
        FrameResource* currentResource = m_resourceQueue->popEmptySlot();
        try
        {
            // 2. 从队列借一个空闲资源
           

            // 如果返回空，说明 Shutdown 被调用，退出循环
            if (!currentResource) {
                break;
            }

            // 3. WGC 采集
            auto frame = m_framePool.TryGetNextFrame();

            // 如果这一帧没拿下来（比如静止），归还资源并重试
            if (!frame)
            {
                // std::cout << "." << std::flush; 

                // 【修复】没采到图，必须把“碗”放回去，给下次用！
                m_resourceQueue->pushEmptySlot(currentResource);

                // 稍微休息一下，避免 CPU 空转
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            // 4. 【显式拷贝】WGC -> Shared Texture
            {
                // 获取源数据
                winrt::com_ptr<ID3D11Texture2D> sourceTexture;
                // 注意：GetD3D11TextureFromSurface 返回的是 detach 的指针，必须 attach 接管
                ID3D11Texture2D* rawSource = GetD3D11TextureFromSurface(frame.Surface());
                sourceTexture.attach(rawSource);

                // 执行拷贝
                d3dContext->CopySubresourceRegion(
                    currentResource->d3d11Texture.get(), 0, 0, 0, 0,
                    sourceTexture.get(), 0, NULL);

                // =========================================================
                // 【核心修复】强制提交命令！
                // =========================================================
                // 告诉 GPU 立即执行拷贝，防止 CUDA 抢跑读取到旧数据
                d3dContext->Flush();
            }

            // 5. 释放 WGC 帧 (这步做完，WGC 就可以去采下一帧了)
            frame.Close();

            // 6. 记录 CUDA 事件
            // 告诉消费者：“我这边的 GPU 拷贝命令已经发出了，你等这个事件亮了再读”
            cudaError_t err = cudaEventRecord(currentResource->writeCompleteEvent, m_cudaStream);
            if (err != cudaSuccess) {
                std::cerr << "[WGC Error] cudaEventRecord failed: " << cudaGetErrorString(err) << std::endl;
            }

            // 7. 发送给消费者
            m_resourceQueue->pushFilledSlot(currentResource);

            // 日志
            // static int frameCount = 0;
            // if (frameCount++ % 60 == 0) std::cout << "[WGC] Frame Pushed" << std::endl;
        }
        catch (const winrt::hresult_error& ex)
        {
            std::cerr << "[WGC Crash] WinRT Error: " << std::hex << ex.code() << " " << winrt::to_string(ex.message()) << std::endl;
            if (currentResource) {
                m_resourceQueue->pushEmptySlot(currentResource);
            }
        }
        catch (const std::exception& ex)
        {
            std::cerr << "[WGC Crash] Std Exception: " << ex.what() << std::endl;
            if (currentResource) {
                m_resourceQueue->pushEmptySlot(currentResource);
            }
        }
        catch (...)
        {
            std::cerr << "[WGC Crash] Unknown Error" << std::endl;
            if (currentResource) {
                m_resourceQueue->pushEmptySlot(currentResource);
            }
        }
    }

    // 线程结束清理
    winrt::uninit_apartment();
    std::cout << "[WGC Thread] Loop stopped." << std::endl;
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