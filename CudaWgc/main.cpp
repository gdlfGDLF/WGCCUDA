#include"include.h"
#include "WgcGetPic.h"
#include "CudaProcess.h"
/*
// [WinRT 帮助结构] 用于访问 D3D 纹理的 COM 接口
struct __declspec(uuid("A9B3D012-3DF2-4EE3-B8D1-8695F457D3C1"))
    IDirect3DDxgiInterfaceAccess : ::IUnknown {
    virtual HRESULT __stdcall GetInterface(GUID const& id, void** object) = 0;
};

// 全局结构体存储初始化后的设备和上下文
struct GraphicsResources
{
    winrt::com_ptr<ID3D11Device> d3dDevice;
    winrt::com_ptr<ID3D11DeviceContext> d3dContext;
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice winrtDevice;
};

// ----------------------------------------------------------------------
// CUDA 封装函数声明 (由 kernel.cu 实现)
// Kernel 使用 cudaArray_t 和 Surface 读写，计算差分矩阵
// ----------------------------------------------------------------------
extern "C" cudaError_t LaunchDifferentialKernel(cudaArray_t d_arrayA, cudaArray_t d_arrayB, cudaArray_t d_arrayDiff, int width, int height);


// ----------------------------------------------------
// 模块 1: D3D/WinRT 初始化
// ----------------------------------------------------
GraphicsResources InitializeD3D11AndWinRT()
{
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) winrt::check_hresult(hr);

    winrt::com_ptr<ID3D11Device> d3dDevice;
    winrt::check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
        nullptr, 0, D3D11_SDK_VERSION, d3dDevice.put(), nullptr, nullptr));

    winrt::com_ptr<ID3D11DeviceContext> d3dContext;
    d3dDevice->GetImmediateContext(d3dContext.put());

    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice winrtDevice = { nullptr };
    const auto dxgiDevice = d3dDevice.as<IDXGIDevice>();
    {
        winrt::com_ptr<::IInspectable> inspectable;
        winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice.get(), inspectable.put()));
        winrtDevice = inspectable.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();
    }

    cudaError_t cuStatus = cudaSetDevice(0);
    if (cuStatus != cudaSuccess) {
        std::cerr << "CUDA device initialization failed: " << cudaGetErrorString(cuStatus) << std::endl;
        throw std::exception("CUDA init failed");
    }

    return { d3dDevice, d3dContext, winrtDevice };
}


// ----------------------------------------------------
// 模块 2: 捕获单帧并获取 D3D 纹理 (重构)
// ----------------------------------------------------
winrt::com_ptr<ID3D11Texture2D> CaptureSingleFrame(GraphicsResources& resources, winrt::Windows::Graphics::Capture::GraphicsCaptureItem& captureItem)
{
    const auto size = captureItem.Size();
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool m_framePool =
        winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool::Create(
            resources.winrtDevice, winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized, 1, size);

    winrt::com_ptr<ID3D11Texture2D> capturedTexture = nullptr;
    bool isFrameArrived = false;

    const auto session = m_framePool.CreateCaptureSession(captureItem);

    m_framePool.FrameArrived([&](auto& framePool, auto&) {
        if (isFrameArrived) return;
        auto frame = framePool.TryGetNextFrame();

        // 将 WinRT Surface 转换为 D3D11 纹理
        auto access = frame.Surface().as<IDirect3DDxgiInterfaceAccess>();
        winrt::check_hresult(access->GetInterface(winrt::guid_of<ID3D11Texture2D>(), capturedTexture.put_void()));
        isFrameArrived = true;
        });

    session.StartCapture();

    // 消息循环等待第一帧 (同步等待异步结果)
    MSG msg;
    clock_t timer = clock();
    while (!isFrameArrived)
    {
        if (PeekMessage(&msg, NULL, 0, 0, PM_REMOVE) > 0)
            DispatchMessage(&msg);

        if (clock() - timer > 5000)
        {
            session.Close();
            throw std::exception("Capture timed out.");
        }
    }
    session.Close();
    return capturedTexture;
}

// ----------------------------------------------------
// 模块 3: 将 D3D 纹理保存为 BMP (与原代码相同)
// ----------------------------------------------------
void SaveTextureToBmp(ID3D11Device* d3dDevice, ID3D11DeviceContext* d3dContext, ID3D11Texture2D* pSrcTexture, const std::wstring& filename)
{
    // ... (保存逻辑与你原代码相同，这里省略以保持简洁) ...
    D3D11_TEXTURE2D_DESC srcDesc;
    pSrcTexture->GetDesc(&srcDesc);

    // 1. 创建 CPU 可读的暂存纹理 (Staging Texture)
    D3D11_TEXTURE2D_DESC stagingDesc = srcDesc;
    stagingDesc.Usage = D3D11_USAGE_STAGING;
    stagingDesc.BindFlags = 0;
    stagingDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    stagingDesc.MiscFlags = 0;

    winrt::com_ptr<ID3D11Texture2D> stagingTexture = nullptr;
    winrt::check_hresult(d3dDevice->CreateTexture2D(&stagingDesc, NULL, stagingTexture.put()));

    // 2. 将处理后的 GPU 纹理复制到暂存纹理
    d3dContext->CopyResource(stagingTexture.get(), pSrcTexture);

    // 3. 映射纹理，获取 CPU 指针
    D3D11_MAPPED_SUBRESOURCE resource;
    winrt::check_hresult(d3dContext->Map(stagingTexture.get(), NULL, D3D11_MAP_READ, 0, &resource));

    // 4. 准备 BMP 结构和缓冲区
    BITMAPINFO lBmpInfo;
    ZeroMemory(&lBmpInfo, sizeof(BITMAPINFO));
    lBmpInfo.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    lBmpInfo.bmiHeader.biBitCount = 32;
    lBmpInfo.bmiHeader.biCompression = BI_RGB;
    lBmpInfo.bmiHeader.biWidth = srcDesc.Width;
    lBmpInfo.bmiHeader.biHeight = srcDesc.Height; // 正值表示底到顶存储
    lBmpInfo.bmiHeader.biPlanes = 1;
    lBmpInfo.bmiHeader.biSizeImage = srcDesc.Width * srcDesc.Height * 4;

    std::unique_ptr<BYTE> pBuf(new BYTE[lBmpInfo.bmiHeader.biSizeImage]);
    UINT lBmpRowPitch = srcDesc.Width * 4;
    auto sptr = static_cast<BYTE*>(resource.pData);
    auto dptr = pBuf.get() + lBmpInfo.bmiHeader.biSizeImage - lBmpRowPitch;

    UINT lRowPitch = std::min<UINT>(lBmpRowPitch, resource.RowPitch);

    // 5. 数据垂直翻转 (从 D3D 上到下 -> BMP 底到顶)
    for (size_t h = 0; h < srcDesc.Height; ++h)
    {
        memcpy(dptr, sptr, lRowPitch);
        sptr += resource.RowPitch;
        dptr -= lBmpRowPitch;
    }

    d3dContext->Unmap(stagingTexture.get(), 0); // 解除映射

    // 6. 写入文件
    FILE* lfile = nullptr;
    if (_wfopen_s(&lfile, filename.c_str(), L"wb") != 0)
    {
        std::cerr << "Failed to open file for writing." << std::endl;
        return;
    }

    if (lfile != nullptr)
    {
        BITMAPFILEHEADER bmpFileHeader;
        bmpFileHeader.bfReserved1 = 0;
        bmpFileHeader.bfReserved2 = 0;
        bmpFileHeader.bfSize = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER) + lBmpInfo.bmiHeader.biSizeImage;
        bmpFileHeader.bfType = 'MB';
        bmpFileHeader.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);

        fwrite(&bmpFileHeader, sizeof(BITMAPFILEHEADER), 1, lfile);
        fwrite(&lBmpInfo.bmiHeader, sizeof(BITMAPINFOHEADER), 1, lfile);
        fwrite(pBuf.get(), lBmpInfo.bmiHeader.biSizeImage, 1, lfile);

        fclose(lfile);
        std::cout << "Image successfully saved as: " << winrt::to_string(filename) << std::endl;
    }
}

// ----------------------------------------------------
// 模块 4: 捕获和处理逻辑 (主流程)
// ----------------------------------------------------
void RunDifferentialProcess(GraphicsResources& resources, winrt::Windows::Graphics::Capture::GraphicsCaptureItem& captureItem)
{
    // --- 1. 捕获第一帧 (Frame A) ---
    std::cout << "Capturing Frame A..." << std::endl;
    winrt::com_ptr<ID3D11Texture2D> capturedA = CaptureSingleFrame(resources, captureItem);
    D3D11_TEXTURE2D_DESC desc;
    capturedA->GetDesc(&desc);

    // --- 2. 创建可共享的 D3D 纹理 A, B, Diff ---

    // 核心：设置 CUDA 互操作所需的 BindFlags 和 MiscFlags
    desc.Usage = D3D11_USAGE_DEFAULT;
    // 必须包含 UAV 才能保证 G/R 通道的读写权限
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET | D3D11_BIND_UNORDERED_ACCESS;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;

    // Frame A 纹理 (将用作 Frame A 输入)
    winrt::com_ptr<ID3D11Texture2D> sharedTextureA = nullptr;
    winrt::check_hresult(resources.d3dDevice->CreateTexture2D(&desc, NULL, sharedTextureA.put()));
    resources.d3dContext->CopyResource(sharedTextureA.get(), capturedA.get());

    // Frame B 纹理 (将用作 Frame B 输入)
    winrt::com_ptr<ID3D11Texture2D> sharedTextureB = nullptr;
    winrt::check_hresult(resources.d3dDevice->CreateTexture2D(&desc, NULL, sharedTextureB.put()));

    // Diff Output 纹理 (将用作 Kernel 输出)
    winrt::com_ptr<ID3D11Texture2D> sharedTextureDiff = nullptr;
    winrt::check_hresult(resources.d3dDevice->CreateTexture2D(&desc, NULL, sharedTextureDiff.put()));

    // --- 3. 注册 CUDA 资源 ---
    cudaGraphicsResource_t cudaResourceA, cudaResourceB, cudaResourceDiff;
    winrt::check_hresult(cudaGraphicsD3D11RegisterResource(&cudaResourceA, sharedTextureA.get(), cudaGraphicsRegisterFlagsNone));
    winrt::check_hresult(cudaGraphicsD3D11RegisterResource(&cudaResourceB, sharedTextureB.get(), cudaGraphicsRegisterFlagsNone));
    winrt::check_hresult(cudaGraphicsD3D11RegisterResource(&cudaResourceDiff, sharedTextureDiff.get(), cudaGraphicsRegisterFlagsNone));

    // --- 4. 捕获第二帧 (Frame B) ---
    std::cout << "Waiting 1s for scene change, then capturing Frame B..." << std::endl;
    Sleep(1000); // 等待 1 秒，确保场景发生变化
    winrt::com_ptr<ID3D11Texture2D> capturedB = CaptureSingleFrame(resources, captureItem);
    resources.d3dContext->CopyResource(sharedTextureB.get(), capturedB.get());

    // --- 5. 映射 CUDA 资源并获取 cudaArray_t ---
    cudaGraphicsResource_t resourcesToMap[] = { cudaResourceA, cudaResourceB, cudaResourceDiff };
    cudaGraphicsMapResources(3, resourcesToMap, 0);
    resources.d3dContext->Flush(); // 确保 D3D CopyResource 完成

    cudaArray_t d_arrayA, d_arrayB, d_arrayDiff;
    winrt::check_hresult(cudaGraphicsSubResourceGetMappedArray(&d_arrayA, cudaResourceA, 0, 0));
    winrt::check_hresult(cudaGraphicsSubResourceGetMappedArray(&d_arrayB, cudaResourceB, 0, 0));
    winrt::check_hresult(cudaGraphicsSubResourceGetMappedArray(&d_arrayDiff, cudaResourceDiff, 0, 0));

    // --- 6. 启动 CUDA Kernel ---
    std::cout << "Launching CUDA Differential Kernel..." << std::endl;
    cudaError_t cuStatus = LaunchDifferentialKernel(d_arrayA, d_arrayB, d_arrayDiff, desc.Width, desc.Height);

    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) {
        std::cerr << "CUDA kernel launch error! Status: " << cudaGetErrorString(cudaGetLastError()) << std::endl;
    }
    else {
        std::cout << "CUDA processing complete. Difference matrix calculated." << std::endl;
    }

    // --- 7. 清理和保存 ---
    cudaGraphicsUnmapResources(3, resourcesToMap, 0);
    resources.d3dContext->Flush(); // 确保 GPU 写入完成

    // 保存差分矩阵 (即 sharedTextureDiff)
    SaveTextureToBmp(resources.d3dDevice.get(), resources.d3dContext.get(), sharedTextureDiff.get(), L"Differential_Output.bmp");

    cudaGraphicsUnregisterResource(cudaResourceA);
    cudaGraphicsUnregisterResource(cudaResourceB);
    cudaGraphicsUnregisterResource(cudaResourceDiff);
}

// ----------------------------------------------------
// 模块 5: 主函数 (与你原代码相同)
// ----------------------------------------------------
*/
//winrt::Windows::Graphics::Capture::GraphicsCaptureItem CreatItem(HMONITOR hMonitor);
//int main()
//{
//    HMONITOR hMonitor = MonitorFromPoint({ 0, 0 }, MONITOR_DEFAULTTOPRIMARY);
//    winrt::Windows::Graphics::Capture::GraphicsCaptureItem captureItem = CreatItem(hMonitor);
//    WgcGetPic start;
//    start.InitDevice();
//    std::vector<FrameResource> initialized_resources = start.InitFrameRes(4, captureItem);
//    SynchronizedResourceQueue resourceQueue(std::move(initialized_resources));
//    WgcGetPic pic(resourceQueue);
//
//    int width = captureItem.Size().Width;
//    int height = captureItem.Size().Height;
//
//    CudaProcess consumer(&resourceQueue, width, height);
//
//    return 0;
//}
//
//winrt::Windows::Graphics::Capture::GraphicsCaptureItem CreatItem(HMONITOR hMonitor)
//{
//    const auto activationFactory = winrt::get_activation_factory<winrt::Windows::Graphics::Capture::GraphicsCaptureItem>();
//    auto interopFactory = activationFactory.as<IGraphicsCaptureItemInterop>();
//    winrt::Windows::Graphics::Capture::GraphicsCaptureItem captureItem = { nullptr };
//    winrt::check_hresult(interopFactory->CreateForMonitor(hMonitor, winrt::guid_of<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
//    reinterpret_cast<void**>(winrt::put_abi(captureItem))));
//    return captureItem;
//}

int main()
{

    return 1;
}