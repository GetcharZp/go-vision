package yolo26

import (
	"math"
	"testing"
)

func TestSigmoid(t *testing.T) {
	if got := sigmoid(0); math.Abs(float64(got-0.5)) > 1e-6 {
		t.Errorf("sigmoid(0) = %v, want 0.5", got)
	}
	if got := sigmoid(-10); got <= 0 || got >= 0.5 {
		t.Errorf("sigmoid(-10) = %v, want a value in (0, 0.5)", got)
	}
	if got := sigmoid(10); got <= 0.5 || got >= 1 {
		t.Errorf("sigmoid(10) = %v, want a value in (0.5, 1)", got)
	}
	for _, x := range []float32{-5, -1, 0, 1, 5} {
		if got, want := sigmoid(x), 1-sigmoid(-x); math.Abs(float64(got-want)) > 1e-6 {
			t.Errorf("sigmoid(%v) = %v, want 1 - sigmoid(%v) = %v", x, got, -x, want)
		}
	}
}

func TestGetRotatedCorners(t *testing.T) {
	const tol = 1e-4

	// 角度为 0 时不发生旋转
	got := getRotatedCorners(10, 20, 4, 2, 0)
	want := [4][2]float32{{8, 19}, {12, 19}, {12, 21}, {8, 21}}
	for i := range want {
		if math.Abs(float64(got[i][0]-want[i][0])) > tol || math.Abs(float64(got[i][1]-want[i][1])) > tol {
			t.Errorf("corner %d = %v, want %v", i, got[i], want[i])
		}
	}

	// 旋转 90 度后宽高互换
	got = getRotatedCorners(10, 20, 4, 2, math.Pi/2)
	want = [4][2]float32{{11, 18}, {11, 22}, {9, 22}, {9, 18}}
	for i := range want {
		if math.Abs(float64(got[i][0]-want[i][0])) > tol || math.Abs(float64(got[i][1]-want[i][1])) > tol {
			t.Errorf("rotated corner %d = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDefaultConfigs(t *testing.T) {
	base := DefaultConfig()
	if base.InputSize != 640 || base.NumClasses != 80 || base.ConfThreshold != 0.45 {
		t.Errorf("unexpected DefaultConfig: %+v", base)
	}

	cls := DefaultClsConfig()
	if cls.InputSize != 224 {
		t.Errorf("DefaultClsConfig InputSize = %d, want 224", cls.InputSize)
	}

	pose := DefaultPoseConfig()
	if pose.NumClasses != 1 {
		t.Errorf("DefaultPoseConfig NumClasses = %d, want 1", pose.NumClasses)
	}

	obb := DefaultOBBConfig()
	if obb.InputSize != 1024 || obb.NumClasses != 15 {
		t.Errorf("unexpected DefaultOBBConfig: %+v", obb)
	}

	if DefaultDetConfig().ModelPath == "" || DefaultSegConfig().ModelPath == "" {
		t.Error("default model path should not be empty")
	}
}
