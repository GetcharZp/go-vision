---
license: mit
pipeline_tag: mask-generation
tags:
  - mask-generation
  - image-segmentation
---
<div align="center" style="text-align: center;">
  <img src="./assets/logo.png" alt="logo" width="200" style="display: block; margin: 0 auto;" />
</div>

<p align="center">
   <a href="https://github.com/getcharzp/go-vision/fork" target="blank">
      <img src="https://img.shields.io/github/forks/getcharzp/go-vision?style=for-the-badge" alt="go-vision forks"/>
   </a>
   <a href="https://github.com/getcharzp/go-vision/stargazers" target="blank">
      <img src="https://img.shields.io/github/stars/getcharzp/go-vision?style=for-the-badge" alt="go-vision stars"/>
   </a>
   <a href="https://github.com/getcharzp/go-vision/pulls" target="blank">
      <img src="https://img.shields.io/github/issues-pr/getcharzp/go-vision?style=for-the-badge" alt="go-vision pull-requests"/>
   </a>
</p>

<p align="center">
  <b>English</b> | <a href="./docs/README_zh.md">简体中文</a>
</p>

go-vision is a computer vision library built with Golang and [ONNX](https://github.com/microsoft/onnxruntime/releases/tag/v1.28.3). It supports models such as SAM2, YOLOv11-Det, YOLOv11-Seg, YOLOv11-Cls, YOLOv11-Pose, YOLOv11-OBB, YOLO26-Det,
YOLO26-Seg, YOLO26-Cls, YOLO26-Pose, YOLO26-OBB, and DINOv2-Seg.

## Installation

```shell
# Download the Go package
go get -u github.com/getcharzp/go-vision

# Download models and shared libraries
git clone https://huggingface.co/getcharzp/go-vision
```

## Quick Start

### sam2

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/sam2"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := sam2.NewEngine(sam2.DefaultConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	imgCtx, err := engine.EncodeImage(img)
	if err != nil {
		log.Fatalf("failed to encode image: %v", err)
	}
	defer imgCtx.Destroy()

	points := []sam2.Point{
		{X: 367, Y: 168, Label: sam2.LabelBoxTopLeft},  // top-left of the box
		{X: 441, Y: 349, Label: sam2.LabelBoxBotRight}, // bottom-right of the box
	}
	imgResult, score, err := imgCtx.Decode(points)
	if err != nil {
		log.Fatalf("failed to decode mask: %v", err)
	}

	fmt.Printf("Mask generated, score: %.4f\n", score)
	imageutil.Save("output_mask.png", imgResult, 100)
}

```

| Original                                                  | Mask                                                      |
|-----------------------------------------------------------|-----------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/output_mask.png" alt=""> |

### yolov11-det

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
	"image"
	"image/color"
	"image/draw"
	"log"
)

func main() {
	engine, err := yolov11.NewDetEngine(yolov11.DefaultDetConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	targetImg := image.NewRGBA(img.Bounds())
	draw.Draw(targetImg, img.Bounds(), img, img.Bounds().Min, draw.Src)
	fmt.Printf("detected objects: %d\n", len(results))
	for _, res := range results {
		fmt.Printf("Class: %d, Score: %.2f, Box: %v\n", res.ClassID, res.Score, res.Box)
		imageutil.DrawThickRectOutline(targetImg, res.Box, color.RGBA{R: 255, G: 0, B: 0, A: 255}, 3)
	}
	imageutil.Save("yolov11_det.jpg", targetImg, 50)
}
```

| Original                                                  | Detection Result                                                |
|-----------------------------------------------------------|-----------------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/yolov11_det.jpg" alt="">      |


### yolov11-seg

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolov11.NewSegEngine(yolov11.DefaultSegConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	fmt.Printf("detected objects: %d\n", len(results))
	for idx, res := range results {
		fmt.Printf("Class: %d, Score: %.2f, Box: %v\n", res.ClassID, res.Score, res.Box)
		imageutil.Save(fmt.Sprintf("yolov11_seg_mask_%d.png", idx), res.Mask, 100)
	}
}
```

| Original                                                  | Mask                                                             |
|-----------------------------------------------------------|------------------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/yolov11_seg_mask_0.png" alt=""> |

### yolov11-cls

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolov11.NewClsEngine(yolov11.DefaultClsConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img, 5)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	for _, res := range results {
		fmt.Printf("Class: %d, Score: %.5f\n", res.ClassID, res.Score)
	}
}

// Output:
//  Class: 656, Score: 0.70231
//  Class: 436, Score: 0.22404
//  Class: 511, Score: 0.02263
//  Class: 675, Score: 0.01796
//  Class: 717, Score: 0.00385
```

### yolov11-pose

```go
package main

import (
	"github.com/getcharzp/go-vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolov11.NewPoseEngine(yolov11.DefaultPoseConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./person.jpg")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	dst := yolov11.DrawPoseResult(img, results)
	imageutil.Save("yolov11_pose.jpg", dst, 50)
}
```

| Original                                                  | Pose                                                         |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/person.jpg" alt="">     | <img width="100%" src="./examples/yolov11_pose.jpg" alt="">  |

### yolov11-obb

```go
package main

import (
	"github.com/getcharzp/go-vision/yolov11"
	"github.com/up-zero/gotool/imageutil"
	"image"
	"image/color"
	"image/draw"
	"log"
)

func main() {
	engine, err := yolov11.NewOBBEngine(yolov11.DefaultOBBConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./ship.jpg")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	dst := image.NewRGBA(img.Bounds())
	draw.Draw(dst, img.Bounds(), img, img.Bounds().Min, draw.Src)
	for _, result := range results {
		imageutil.DrawThickPolygonOutline(dst, result.Corners[:], 3, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	}
	imageutil.Save("yolov11_obb.jpg", dst, 50)
}
```

| Original                                                  | OBB                                                          |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/ship.jpg" alt="">       | <img width="100%" src="./examples/yolov11_obb.jpg" alt="">   |


### yolo26-det

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolo26"
	"github.com/up-zero/gotool/imageutil"
	"image"
	"image/color"
	"image/draw"
	"log"
)

func main() {
	engine, err := yolo26.NewDetEngine(yolo26.DefaultDetConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	targetImg := image.NewRGBA(img.Bounds())
	draw.Draw(targetImg, img.Bounds(), img, img.Bounds().Min, draw.Src)
	fmt.Printf("detected objects: %d\n", len(results))
	for _, res := range results {
		fmt.Printf("Class: %d, Score: %.2f, Box: %v\n", res.ClassID, res.Score, res.Box)
		imageutil.DrawThickRectOutline(targetImg, res.Box, color.RGBA{R: 255, G: 0, B: 0, A: 255}, 3)
	}
	imageutil.Save("yolo26_det.jpg", targetImg, 50)
}
```

| Original                                                  | Detection Result                                             |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/yolo26_det.jpg" alt="">    |

### yolo26-seg

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolo26"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolo26.NewSegEngine(yolo26.DefaultSegConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	fmt.Printf("detected objects: %d\n", len(results))
	for idx, res := range results {
		fmt.Printf("Class: %d, Score: %.2f, Box: %v\n", res.ClassID, res.Score, res.Box)
		imageutil.Save(fmt.Sprintf("yolo26_seg_mask_%d.png", idx), res.Mask, 100)
	}
}
```

| Original                                                  | Mask                                                            |
|-----------------------------------------------------------|-----------------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/yolo26_seg_mask_0.png" alt=""> |


### yolo26-cls

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/yolo26"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolo26.NewClsEngine(yolo26.DefaultClsConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	results, err := engine.Predict(img, 5)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	for _, res := range results {
		fmt.Printf("Class: %d, Score: %.5f\n", res.ClassID, res.Score)
	}
}

// Output:
//  Class: 656, Score: 0.99169
//  Class: 436, Score: 0.00258
//  Class: 511, Score: 0.00242
//  Class: 654, Score: 0.00054
//  Class: 675, Score: 0.00053
```

### yolo26-pose

```go
package main

import (
	"github.com/getcharzp/go-vision/yolo26"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	engine, err := yolo26.NewPoseEngine(yolo26.DefaultPoseConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./person.jpg")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	dst := yolo26.DrawPoseResult(img, results)
	imageutil.Save("yolo26_pose.jpg", dst, 50)
}
```

| Original                                                  | Pose                                                         |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/person.jpg" alt="">     | <img width="100%" src="./examples/yolo26_pose.jpg" alt="">   |

### yolo26-obb

```go
package main

import (
	"github.com/getcharzp/go-vision/yolo26"
	"github.com/up-zero/gotool/imageutil"
	"image"
	"image/color"
	"image/draw"
	"log"
)

func main() {
	engine, err := yolo26.NewOBBEngine(yolo26.DefaultOBBConfig())
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./ship.jpg")
	results, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	dst := image.NewRGBA(img.Bounds())
	draw.Draw(dst, img.Bounds(), img, img.Bounds().Min, draw.Src)
	for _, result := range results {
		imageutil.DrawThickPolygonOutline(dst, result.Corners[:], 3, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	}
	imageutil.Save("yolo26_obb.jpg", dst, 50)
}
```

| Original                                                  | OBB                                                          |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/ship.jpg" alt="">       | <img width="100%" src="./examples/yolo26_obb.jpg" alt="">    |


### dinov2-seg

DINOv2 outputs patch features (`last_hidden_state`). Regions with similar features are grouped into the same segment via k-means clustering, making this **unsupervised segmentation**.

```go
package main

import (
	"fmt"
	"github.com/getcharzp/go-vision/dinov2"
	"github.com/up-zero/gotool/imageutil"
	"log"
)

func main() {
	cfg := dinov2.DefaultConfig()
	cfg.NumClusters = 3 // number of segments

	engine, err := dinov2.NewEngine(cfg)
	if err != nil {
		log.Fatalf("failed to initialize engine: %v", err)
	}
	defer engine.Destroy()

	img, _ := imageutil.Open("./test.png")
	result, err := engine.Predict(img)
	if err != nil {
		log.Fatalf("prediction failed: %v", err)
	}

	fmt.Printf("image size: %d x %d, segments: %d\n", result.Width, result.Height, len(result.Masks))
	for idx, mask := range result.Masks {
		imageutil.Save(fmt.Sprintf("dinov2_seg_mask_%d.png", idx), mask, 100)
	}

	dst := dinov2.DrawResult(img, result)
	imageutil.Save("dinov2_seg.jpg", dst, 90)
}
```

| Original                                                  | Segmentation Result                                          |
|-----------------------------------------------------------|--------------------------------------------------------------|
| <img width="100%" src="./examples/test.png" alt="">       | <img width="100%" src="./examples/dinov2_seg.jpg" alt="">    |
