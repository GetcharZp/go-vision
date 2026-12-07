package vision

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

func TestDefaultLibraryPath(t *testing.T) {
	want := "./lib/onnxruntime"
	switch runtime.GOOS {
	case "windows":
		want += ".dll"
	case "darwin":
		want += "_" + runtime.GOARCH + ".dylib"
	case "linux":
		want += "_" + runtime.GOARCH + ".so"
	default:
		want += "_amd64.so"
	}

	if got := DefaultLibraryPath(); got != want {
		t.Errorf("DefaultLibraryPath() = %q, want %q", got, want)
	}
}

// findOnnxRuntimeLib 返回当前机器上可用的 ONNX Runtime 动态库路径。
// 找不到时跳过测试, 保证 CI (不带 ONNX Runtime 与模型) 可以正常运行。
func findOnnxRuntimeLib(t *testing.T) string {
	t.Helper()

	if path := os.Getenv("ONNX_RUNTIME_LIB"); path != "" {
		if _, err := os.Stat(path); err != nil {
			t.Skipf("ONNX_RUNTIME_LIB 指向的文件不存在: %s", path)
		}
		return path
	}

	path := DefaultLibraryPath()
	if _, err := os.Stat(path); err != nil {
		t.Skipf("未找到 ONNX Runtime 动态库 (%s), 跳过集成测试; 可通过 ONNX_RUNTIME_LIB 指定路径", path)
	}
	return path
}

// TestOnnxConfigTensorRT 验证 TensorRT Execution Provider 的接入:
//  1. 当前 ONNX Runtime 构建包含 TensorrtExecutionProvider;
//  2. OnnxConfig.UseTensorRT 能成功挂载 TensorRT EP;
//  3. 存在模型时, 能用 TensorRT 会话完成模型加载。
//
// 该用例需要带 TensorRT EP 的 ONNX Runtime 构建、NVIDIA GPU 以及 TensorRT 运行时,
// 不满足条件时自动跳过, GitHub Actions 上即为跳过状态。
func TestOnnxConfigTensorRT(t *testing.T) {
	libPath := findOnnxRuntimeLib(t)

	// 先以默认配置初始化引擎, 探测当前运行时支持哪些 Execution Provider
	base := &OnnxConfig{OnnxRuntimeLibPath: libPath}
	if err := base.New(); err != nil {
		t.Fatalf("初始化 ONNX Engine 失败: %v", err)
	}
	defer base.SessionOptions.Close()

	providers, err := base.OnnxEngine.GetAvailableProviders()
	if err != nil {
		t.Fatalf("获取 Execution Provider 列表失败: %v", err)
	}
	if !slices.Contains(providers, "TensorrtExecutionProvider") {
		t.Skipf("当前 ONNX Runtime 构建未包含 TensorRT EP, 已支持的 EP: %v", providers)
	}

	cfg := &OnnxConfig{
		OnnxRuntimeLibPath: libPath,
		UseTensorRT:        true,
		TensorRTOptions:    map[string]string{"trt_fp16_enable": "1"},
	}
	if err := cfg.New(); err != nil {
		// EP 已注册但 TensorRT / CUDA 运行时缺失时, 挂载会失败, 属于环境问题
		t.Skipf("当前环境无法启用 TensorRT: %v", err)
	}
	defer cfg.SessionOptions.Close()

	// 模型权重不随仓库分发, 缺失时只验证 EP 挂载是否成功
	modelPath := os.Getenv("GO_VISION_TEST_MODEL")
	if modelPath == "" {
		modelPath = filepath.Join("yolo26_weights", "yolo26m.onnx")
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Logf("模型文件不存在 (%s), 仅验证 TensorRT EP 挂载", modelPath)
		return
	}

	session, err := cfg.OnnxEngine.NewSession(modelPath, cfg.SessionOptions)
	if err != nil {
		t.Fatalf("创建 TensorRT 会话失败: %v", err)
	}
	session.Close()
}
