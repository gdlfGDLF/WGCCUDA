#pragma once
#include "SynchronizedResourceQueue.h"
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



class WgcGetPic
{
public:
	WgcGetPic();

	~WgcGetPic();
	//初始化D3D设备
	int InitDevice();
    std::vector<FrameResource> InitFrameRes(int N,
        const winrt::Windows::Graphics::Capture::GraphicsCaptureItem& captureItem);
    void SetQuene(std::shared_ptr<SynchronizedResourceQueue> quene) { std::cout<<"WgcSetQuene:"<< quene.get() << std::endl; m_resourceQueue = quene; };
    void Cleanup();
    void StartCaptureThread();
    void StopCapture();


private:
    winrt::com_ptr<ID3D11Device> d3dDevice;
    winrt::com_ptr<ID3D11DeviceContext> d3dContext;
    winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice winrtDevice = { nullptr };
    D3D11_TEXTURE2D_DESC desc;
    // 帧池：用于管理采集到的帧缓冲区。它需要知道采集格式、数量和尺寸。
    winrt::Windows::Graphics::Capture::Direct3D11CaptureFramePool m_framePool{ nullptr };
    // 捕获会话：控制采集的开始和停止，需要绑定捕获项和帧池。
    winrt::Windows::Graphics::Capture::GraphicsCaptureSession m_session{ nullptr };
    std::thread m_captureThread;
    std::shared_ptr<SynchronizedResourceQueue>m_resourceQueue;
    void CaptureLoopThread();
    // CUDA Stream (用于 GPU 同步)
    cudaStream_t m_cudaStream = 0;


    std::atomic<bool> m_running{ true };
};

