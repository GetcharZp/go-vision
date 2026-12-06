package examples

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// onnxRuntimeLib 返回当前平台的 ONNX Runtime 动态库路径。
//
// 查找优先级:
//  1. 环境变量 ONNX_RUNTIME_LIB
//  2. ../lib 目录下按平台/架构约定的文件名
//
// 若找不到动态库则跳过测试, 这样 CI 在没有模型和运行时的情况下
// 仍可运行不依赖 ONNX 的单元测试。
func onnxRuntimeLib(t *testing.T) string {
	t.Helper()

	if path := os.Getenv("ONNX_RUNTIME_LIB"); path != "" {
		if _, err := os.Stat(path); err != nil {
			t.Skipf("ONNX_RUNTIME_LIB 指向的文件不存在: %s", path)
		}
		return path
	}

	libDir := filepath.Join("..", "lib")
	var candidates []string
	switch runtime.GOOS {
	case "windows":
		candidates = []string{
			filepath.Join(libDir, "onnxruntime.dll"),
		}
	case "darwin":
		candidates = []string{
			filepath.Join(libDir, "onnxruntime_"+runtime.GOARCH+".dylib"),
			filepath.Join(libDir, "libonnxruntime.dylib"),
			filepath.Join(libDir, "onnxruntime.dylib"),
		}
	default:
		candidates = []string{
			filepath.Join(libDir, "onnxruntime_"+runtime.GOARCH+".so"),
			filepath.Join(libDir, "libonnxruntime.so"),
			filepath.Join(libDir, "onnxruntime.so"),
		}
	}

	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}

	t.Skipf("未找到 ONNX Runtime 动态库 (%v), 跳过集成测试; 可通过 ONNX_RUNTIME_LIB 指定路径", candidates)
	return ""
}

// requireModel 确认模型文件存在, 不存在则跳过测试。
// 模型权重不随仓库分发, 需要从 https://huggingface.co/getcharzp/go-vision 获取。
func requireModel(t *testing.T, path string) string {
	t.Helper()

	if _, err := os.Stat(path); err != nil {
		t.Skipf("模型文件不存在: %s, 跳过集成测试", path)
	}
	return path
}
