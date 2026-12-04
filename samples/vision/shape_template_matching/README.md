# 模板匹配示例

参数与默认值见 [示例入口](SampleShapeTemplateMatching.cpp) 或运行 `inferrt_sample_shape_template_matching --help`。

```text
inferrt_sample_shape_template_matching --mode train --method shape --template template.png --model part.model
inferrt_sample_shape_template_matching --mode match --method shape --source frame.png --model part.model --scale-tol 10
```
