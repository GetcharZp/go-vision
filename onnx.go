package vision

import (
	"fmt"
	ort "github.com/getcharzp/onnxruntime_purego"
	"runtime"
	"sync"
)

type OnnxConfig struct {
	SessionOptions *ort.SessionOptions
	OnnxEngine     *ort.Engine

	// 必填参数
	OnnxRuntimeLibPath string // onnxruntime.dll (或 .so, .dylib) 的路径
	// 可选参数
	UseCuda    bool // (可选) 是否启用 CUDA
	NumThreads int  // (可选) ONNX 线程数, 默认由CPU核心数决定

	// UseTensorRT 是否启用 TensorRT
	// 要求 onnxruntime 为带 TensorRT EP 的构建, 且已安装 TensorRT / CUDA 运行时
	// 启用后优先使用 TensorRT, 不支持的部分回退到紧随其后的 CUDA / CPU EP
	UseTensorRT bool
	// TensorRTOptions 为 TensorRT Provider 的键值配置, 可为 nil, 例如:
	//	{"device_id": "0", "trt_fp16_enable": "1", "trt_engine_cache_enable": "1"}
	TensorRTOptions map[string]string

	// EnableCpuMemArena 控制 ONNX 的内存池策略
	// false (默认): 禁用内存池，推理速度稍慢，但 Close 后立即归还内存给 OS ，解决内存滞留问题
	// true: 启用内存池，推理速度最快，但 Close 后内存会被缓存以供复用
	EnableCpuMemArena bool
}

var (
	initErr    error
	once       sync.Once
	onnxEngine *ort.Engine
)

// New 初始化 ONNX 环境
func (cfg *OnnxConfig) New() error {
	// 初始化 ONNX Runtime
	if cfg.OnnxRuntimeLibPath == "" {
		return fmt.Errorf("OnnxRuntimeLibPath 不能为空")
	}
	once.Do(func() {
		onnxEngine, initErr = ort.NewEngine(cfg.OnnxRuntimeLibPath)
	})
	if initErr != nil {
		return fmt.Errorf("初始化 ONNX Engine 失败: %w", initErr)
	}

	// 创建会话选项 (设置线程)
	options, err := onnxEngine.NewSessionOptions()
	if err != nil {
		return err
	}
	if cfg.NumThreads > 0 {
		if err := options.SetIntraOpNumThreads(cfg.NumThreads); err != nil {
			return err
		}
	}

	// 设置内存策略
	if err := options.SetCPUMemArena(cfg.EnableCpuMemArena); err != nil {
		return fmt.Errorf("设置 CPU 内存池失败: %w", err)
	}

	// 启用 TensorRT (需先于 CUDA 挂载, 未支持的算子会回退到后续 EP)
	if cfg.UseTensorRT {
		if err := options.EnableTensorRT(cfg.TensorRTOptions); err != nil {
			return fmt.Errorf("启用 TensorRT 失败: %w", err)
		}
	}

	// 启用CUDA
	if cfg.UseCuda {
		if err := options.EnableCUDA(nil); err != nil {
			return fmt.Errorf("启用 CUDA 失败: %w", err)
		}
	}
	cfg.SessionOptions = options
	cfg.OnnxEngine = onnxEngine

	return nil
}

// DefaultLibraryPath 根据运行时环境判断加载哪个库文件
func DefaultLibraryPath() string {
	baseDir := "./lib/"
	libName := "onnxruntime"

	// windows onnxruntime.dll
	if runtime.GOOS == "windows" {
		return baseDir + libName + ".dll"
	}

	// linux darwin ext
	var ext string
	switch runtime.GOOS {
	case "darwin":
		ext = "dylib"
	case "linux":
		ext = "so"
	default:
		return baseDir + libName + "_amd64.so" // 默认返回 linux amd64
	}

	// 拼接完整路径: ./lib/onnxruntime + _ + amd64/arm64 + . + so/dylib
	return fmt.Sprintf("%s%s_%s.%s", baseDir, libName, runtime.GOARCH, ext)
}
