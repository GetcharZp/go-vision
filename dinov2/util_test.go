package dinov2

import (
	"math"
	"testing"
)

func TestSqDist(t *testing.T) {
	if got := sqDist([]float32{1, 2}, []float32{4, 6}, 2); got != 25 {
		t.Errorf("sqDist = %v, want 25", got)
	}
	if got := sqDist([]float32{1, 1}, []float32{1, 1}, 2); got != 0 {
		t.Errorf("sqDist of equal vectors = %v, want 0", got)
	}
}

func TestClampF(t *testing.T) {
	cases := []struct {
		v, lo, hi, want float32
	}{
		{-1, 0, 10, 0},
		{5, 0, 10, 5},
		{11, 0, 10, 10},
	}
	for _, c := range cases {
		if got := clampF(c.v, c.lo, c.hi); got != c.want {
			t.Errorf("clampF(%v, %v, %v) = %v, want %v", c.v, c.lo, c.hi, got, c.want)
		}
	}
}

func TestL2Normalize(t *testing.T) {
	features := []float32{3, 4, 0, 0}
	l2normalize(features, 2)

	want := []float32{0.6, 0.8, 0, 0}
	for i := range want {
		if math.Abs(float64(features[i]-want[i])) > 1e-6 {
			t.Errorf("features[%d] = %v, want %v", i, features[i], want[i])
		}
	}
}

func TestExtractPatchFeatures(t *testing.T) {
	// 5 个 token = 1 个 CLS + 4 个 patch, 每个 token 维度为 4
	hidden := make([]float32, 20)
	for i := range hidden {
		hidden[i] = float32(i)
	}

	features, grid, dim, err := extractPatchFeatures(hidden, []int64{1, 5, 4}, 14, 28)
	if err != nil {
		t.Fatalf("extractPatchFeatures failed: %v", err)
	}
	if grid != 2 || dim != 4 {
		t.Errorf("got grid=%d dim=%d, want grid=2 dim=4", grid, dim)
	}
	if len(features) != 16 {
		t.Fatalf("len(features) = %d, want 16", len(features))
	}
	if features[0] != 4 || features[15] != 19 {
		t.Errorf("features should skip the CLS token: got first=%v last=%v", features[0], features[15])
	}

	// token 数量不匹配时应返回错误
	if _, _, _, err := extractPatchFeatures(hidden, []int64{1, 6, 4}, 14, 28); err == nil {
		t.Error("expected an error for mismatched token count")
	}
}

func TestBilinearUpsample(t *testing.T) {
	// 常量特征图放大后仍然处处相等
	src := []float32{5, 5, 5, 5}
	dst := bilinearUpsample(src, 2, 2, 1, 4, 4)
	for i, v := range dst {
		if math.Abs(float64(v-5)) > 1e-6 {
			t.Errorf("dst[%d] = %v, want 5", i, v)
		}
	}
	if len(dst) != 16 {
		t.Errorf("len(dst) = %d, want 16", len(dst))
	}
}

func TestResizeLabels(t *testing.T) {
	labels := []int{0, 1, 2, 3}
	got := resizeLabels(labels, 2, 2, 4, 4)
	want := []int{
		0, 0, 1, 1,
		0, 0, 1, 1,
		2, 2, 3, 3,
		2, 2, 3, 3,
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("resizeLabels[%d] = %d, want %d; full result: %v", i, got[i], want[i], got)
		}
	}
}

func TestKmeansSeparatesClusters(t *testing.T) {
	features := []float32{
		0, 0,
		0.1, 0,
		10, 10,
		10.1, 10,
	}
	labels := kmeans(features, 4, 2, 2, 30)

	if labels[0] != labels[1] || labels[2] != labels[3] {
		t.Errorf("points in the same cluster should share a label: %v", labels)
	}
	if labels[0] == labels[2] {
		t.Errorf("separated clusters should have different labels: %v", labels)
	}
}

func TestKmeansClampsK(t *testing.T) {
	features := []float32{0, 0, 1, 1}
	labels := kmeans(features, 2, 2, 5, 10)
	if len(labels) != 2 {
		t.Fatalf("len(labels) = %d, want 2", len(labels))
	}
	for _, l := range labels {
		if l < 0 || l > 1 {
			t.Errorf("label %d out of range after clamping k", l)
		}
	}
}
