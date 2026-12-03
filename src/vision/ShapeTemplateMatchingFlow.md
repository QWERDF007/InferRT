# 形状模板匹配

形状匹配属于 `InferRT::vision`，可在仅启用 OpenCV 的构建中使用。训练产生的 JSON 模板可直接交给另一个进程匹配。

| 要查的内容 | 入口 |
| --- | --- |
| 创建匹配器、生成角度和尺度变体 | [公共工厂](include/inferrt/vision/ShapeTemplateMatcher.hpp) |
| 训练、保存、加载和匹配 | [IShapeTemplateMatcher](include/inferrt/vision/IShapeTemplateMatcher.hpp) |
| 配置、特征点、训练画布和结果框 | [公共类型](include/inferrt/vision/ShapeTemplateMatcherTypes.hpp) |
| CPU 内核选择 | [工厂实现](ShapeTemplateMatcherFactory.cpp) |
| 训练和匹配流程 | [ShapeTemplateMatcherEngine](priv/ShapeTemplateMatcherEngine.cpp) |
| JSON 模板字段及读写 | [ShapeTemplateMatcherIO](priv/ShapeTemplateMatcherIO.cpp) |
| 训练与匹配命令 | [示例](../../samples/vision/shape_template_matching/README.md) |
| 持久化、反色匹配与内核一致性 | [回归测试](../../tests/vision/TestShapeTemplateMatcher.cpp) |
| 性能测量 | [基准](../../benchmark/shape_template/README.md) |
