package sam2

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func TestNormalizeAndPad(t *testing.T) {
	// 1x1 黑色像素, 目标尺寸 2x2, 填充区域保持 0
	src := image.NewRGBA(image.Rect(0, 0, 1, 1))
	src.Set(0, 0, color.RGBA{A: 255})

	got := normalizeAndPad(src, 2, 2)
	if len(got) != 3*2*2 {
		t.Fatalf("len(result) = %d, want %d", len(got), 3*2*2)
	}

	wantR := float32((0 - MeanR) / StdR)
	if math.Abs(float64(got[0]-wantR)) > 1e-6 {
		t.Errorf("R channel = %v, want %v", got[0], wantR)
	}
	if got[1] != 0 {
		t.Errorf("padding pixel = %v, want 0", got[1])
	}
}

func TestUpscaleMaskLogits(t *testing.T) {
	// 有效区域 2x1, 放大到 4x2
	logits := []float32{1, -1}
	got := upscaleMaskLogits(logits, 2, 2, 1, 4, 2)

	want := []uint8{
		255, 255, 0, 0,
		255, 255, 0, 0,
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("result[%d] = %d, want %d; full result: %v", i, got[i], want[i], got)
		}
	}
}
