#pragma once

#include <inferrt/vision/IShapeTemplateMatcher.hpp>

#include <memory>

namespace irt::vision::priv {

/** Algorithm choices are private to parity tests and benchmark tooling. */
enum class ShapeTemplateMatcherImplementation
{
    Scalar,
    Avx2,
    Avx512,
};

INFERRT_VISION_API std::unique_ptr<IShapeTemplateMatcher>
createShapeTemplateMatcherForImplementation(ShapeTemplateMatcherImplementation implementation,
                                            ShapeTemplateMatcherConfig config = {});

INFERRT_VISION_API const char *
shapeTemplateMatcherImplementationName(ShapeTemplateMatcherImplementation implementation) noexcept;

INFERRT_VISION_API bool
shapeTemplateMatcherImplementationSupported(ShapeTemplateMatcherImplementation implementation) noexcept;

} // namespace irt::vision::priv
