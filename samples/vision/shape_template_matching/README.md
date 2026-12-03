# 形状模板匹配示例

训练和匹配可以在不同进程中运行，通过 JSON 模板文件传递结果。以下命令在仓库根目录执行，裁剪区域按 `x,y,width,height` 指定。Windows 运行示例前，请将 OpenCV 的 DLL 目录加入 `PATH`。

```powershell
cmake --preset cpu-vision
cmake --build --preset cpu-vision-release --target inferrt_sample_shape_template_matching
.\build\bin\inferrt_sample_shape_template_matching.exe --mode train --template assets/pics/dog.jpg --template-roi 120,100,160,180 --angle-begin 0 --angle-end 0 --max-results 1 --save-templates part.json
.\build\bin\inferrt_sample_shape_template_matching.exe --mode match --load-templates part.json --source assets/pics/dog.jpg --threshold 90 --output matches.png
```

`--help` 列出旋转、尺度、掩码和计时参数。调用方使用 [vision 公共接口](../../../src/vision/include/inferrt/vision/IShapeTemplateMatcher.hpp)；算法入口和数据格式见[实现索引](../../../src/vision/ShapeTemplateMatchingFlow.md)，性能对比见[基准](../../../benchmark/shape_template/README.md)。

`--template-stride 1 --scan-step 0` 扫描所有模板变体，并使用训练时保存的空间步长。增大步长或跳过变体会改变命中的位置、分数或最佳变体；比较内核结果时应固定输入、模板和这两个参数。

历史测量保存在提交 `0e9bf82c79a928bd2b67f53b1c775868d4dbb545` 的 `samples/features/shape_template_matching/README.md`，其中的模板文件和耗时属于当时的格式与构建。要验证当前实现，可用以上命令重新训练并匹配。
