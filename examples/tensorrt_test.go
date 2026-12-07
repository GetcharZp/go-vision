package examples

import (
	"slices"
	"testing"

	"github.com/getcharzp/go-vision/yolo26"
	ort "github.com/getcharzp/onnxruntime_purego"
	"github.com/up-zero/gotool/imageutil"
)

// TestYOLO26DetTensorRT 验证通过公开配置项启用 TensorRT 后可以完成一次检测推理。
//
// 需要带 TensorRT EP 的 ONNX Runtime 构建、NVIDIA GPU 与 TensorRT 运行时,
// 任一条件不满足都会跳过, 因此不影响 GitHub Actions 上无 GPU 的环境。
func TestYOLO26DetTensorRT(t *testing.T) {
	cfg := yolo26.DefaultDetConfig()
	cfg.ModelPath = requireModel(t, "../yolo26_weights/yolo26m.onnx")
	cfg.OnnxRuntimeLibPath = onnxRuntimeLib(t)

	// 探测当前 ONNX Runtime 构建是否带 TensorRT EP
	ortEngine, err := ort.NewEngine(cfg.OnnxRuntimeLibPath)
	if err != nil {
		t.Fatalf("初始化 ONNX Engine 失败: %v", err)
	}
	providers, err := ortEngine.GetAvailableProviders()
	if err != nil {
		t.Fatalf("获取 Execution Provider 列表失败: %v", err)
	}
	if !slices.Contains(providers, "TensorrtExecutionProvider") {
		t.Skipf("当前 ONNX Runtime 构建未包含 TensorRT EP, 已支持的 EP: %v", providers)
	}

	cfg.UseTensorRT = true
	cfg.TensorRTOptions = map[string]string{"trt_fp16_enable": "1"}

	engine, err := yolo26.NewDetEngine(cfg)
	if err != nil {
		// EP 已注册但 TensorRT / CUDA 运行时缺失时, 挂载会失败, 属于环境问题
		t.Skipf("当前环境无法启用 TensorRT: %v", err)
	}
	defer engine.Destroy()

	img, err := imageutil.Open("./test.png")
	if err != nil {
		t.Fatalf("打开图片失败: %v", err)
	}
	results, err := engine.Predict(img)
	if err != nil {
		t.Fatalf("TensorRT 推理失败: %v", err)
	}
	if len(results) == 0 {
		t.Fatal("TensorRT 推理结果为空")
	}

	t.Logf("TensorRT 检测到目标 %d 个", len(results))
}
