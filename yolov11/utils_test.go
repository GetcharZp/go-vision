package yolov11

import (
	"image"
	"math"
	"testing"
)

func TestSigmoid(t *testing.T) {
	if got := sigmoid(0); math.Abs(float64(got-0.5)) > 1e-6 {
		t.Errorf("sigmoid(0) = %v, want 0.5", got)
	}
	if got := sigmoid(10); got <= 0.5 || got >= 1 {
		t.Errorf("sigmoid(10) = %v, want a value in (0.5, 1)", got)
	}
}

func TestComputeIOU(t *testing.T) {
	box := image.Rect(0, 0, 10, 10)

	if got := computeIOU(box, box); math.Abs(float64(got-1)) > 1e-6 {
		t.Errorf("IOU of identical boxes = %v, want 1", got)
	}

	disjoint := image.Rect(20, 20, 30, 30)
	if got := computeIOU(box, disjoint); got != 0 {
		t.Errorf("IOU of disjoint boxes = %v, want 0", got)
	}

	// 一半重叠: 交集 50, 并集 150
	half := image.Rect(5, 0, 15, 10)
	if got := computeIOU(box, half); math.Abs(float64(got)-1.0/3.0) > 1e-6 {
		t.Errorf("IOU of half-overlapping boxes = %v, want 1/3", got)
	}
}

func TestNMS(t *testing.T) {
	cands := []candidate{
		{origBox: image.Rect(0, 0, 10, 10), score: 0.9},
		{origBox: image.Rect(1, 1, 11, 11), score: 0.8}, // 与第一个高度重叠
		{origBox: image.Rect(100, 100, 110, 110), score: 0.7},
	}

	keep := nms(cands, 0.5)
	if len(keep) != 2 {
		t.Fatalf("len(keep) = %d, want 2 (indices: %v)", len(keep), keep)
	}

	// nms 会按分数降序排序，返回的是排序后切片的下标
	if cands[keep[0]].score != 0.9 || cands[keep[1]].score != 0.7 {
		t.Errorf("unexpected kept candidates: %v, %v", cands[keep[0]], cands[keep[1]])
	}
}
