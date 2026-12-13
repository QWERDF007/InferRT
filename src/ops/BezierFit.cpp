#include "priv/CurveStorage.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/ops/BezierFit.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace irt::ops {
namespace {

void validatePointMatrix(const float *points, int64_t num_points, int64_t num_dims)
{
    const auto count = detail::curveElements(num_points, num_dims);
    if (num_points > 0 && points == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "points must not be null");
    }
    for (size_t i = 0; i < count; ++i)
    {
        if (!std::isfinite(points[i]))
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "points contains non-finite value at flat index %lld",
                            static_cast<long long>(i));
        }
    }
}

void validateParameters(const float *parameters, int64_t num_parameters)
{
    if (num_parameters < 0)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "num_parameters must be non-negative, got %lld",
                        static_cast<long long>(num_parameters));
    }
    if (num_parameters > 0 && parameters == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "parameters must not be null");
    }
    for (int64_t i = 0; i < num_parameters; ++i)
    {
        const float value = parameters[i];
        if (!std::isfinite(value) || value < 0.0f || value > 1.0f)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "parameters[%lld] must be finite and in [0, 1]",
                            static_cast<long long>(i));
        }
    }
}

void fillBernsteinBasis(int degree, double u, double *basis)
{
    u = std::clamp(u, 0.0, 1.0);
    std::fill(basis, basis + degree + 1, 0.0);
    if (u == 0.0)
    {
        basis[0] = 1.0;
        return;
    }
    if (u == 1.0)
    {
        basis[degree] = 1.0;
        return;
    }

    const double one_minus_u = 1.0 - u;
    if (degree == 3)
    {
        const double v = one_minus_u;
        basis[0] = v * v * v;
        basis[1] = 3 * v * v * u;
        basis[2] = 3 * v * u * u;
        basis[3] = u * u * u;
        return;
    }
    basis[0]                 = 1.0;
    for (int j = 1; j <= degree; ++j)
    {
        double saved = 0.0;
        for (int k = 0; k < j; ++k)
        {
            const double current = basis[k];
            basis[k]             = saved + one_minus_u * current;
            saved                = u * current;
        }
        basis[j] = saved;
    }
}

// Reduce [previous R | Q^T y] stacked above a block of fresh observations.
// Columns are contiguous. Each reflector acts on every remaining coordinate.
void reduceBlock(double *matrix, size_t stride, size_t rows, size_t controls, size_t width)
{
    for (size_t i = 0; i < controls; ++i)
    {
        auto *v = matrix + i * stride;
        double squared = 0;
        for (size_t r = i; r < rows; ++r)
            squared += v[r] * v[r];
        if (squared == 0)
            continue;
        const double diagonal = -std::copysign(std::sqrt(squared), v[i]);
        v[i] -= diagonal;
        const double divisor = -diagonal * v[i];
        for (size_t j = i + 1; j < width; ++j)
        {
            auto *column = matrix + j * stride;
            double dot = 0;
            for (size_t r = i; r < rows; ++r)
                dot += v[r] * column[r];
            const double scale = dot / divisor;
            for (size_t r = i; r < rows; ++r)
                column[r] -= scale * v[r];
        }
        v[i] = diagonal;
        std::fill(v + i + 1, v + controls, 0.0);
    }
}

} // namespace

std::vector<float> chordLengthParameters(const float *points, int64_t num_points, int64_t num_dims)
{
    validatePointMatrix(points, num_points, num_dims);
    std::vector<float> parameters(static_cast<size_t>(num_points), 0.0f);
    if (num_points <= 1)
    {
        return parameters;
    }

    const auto length = [&](int64_t i)
    {
        double squared = 0.0;
        for (int64_t dim = 0; dim < num_dims; ++dim)
        {
            const double diff = static_cast<double>(points[i * num_dims + dim])
                              - static_cast<double>(points[(i - 1) * num_dims + dim]);
            squared += diff * diff;
        }
        return std::sqrt(squared);
    };

    double total = 0;
    for (int64_t i = 1; i < num_points; ++i)
        total += length(i);

    // Normalize before narrowing. Even a single chord can exceed the float range.
    double prefix = 0;
    for (int64_t i = 1; i < num_points - 1; ++i)
    {
        prefix += length(i);
        parameters[i] = static_cast<float>(total == 0 ? static_cast<double>(i) / (num_points - 1) : prefix / total);
    }
    parameters.front() = 0.0f;
    parameters.back()  = 1.0f;
    return parameters;
}

BezierFitResult fitBezierCurve(const float *points, int64_t num_points, int64_t num_dims, int degree,
                               const float *parameters)
{
    validatePointMatrix(points, num_points, num_dims);
    if (degree < 1)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Bezier degree must be at least 1, got %d", degree);
    }
    if (num_points < static_cast<int64_t>(degree) + 1)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "Bezier fit requires at least degree + 1 samples, got samples=%lld degree=%d",
                        static_cast<long long>(num_points), degree);
    }

    BezierFitResult result;
    result.degree     = degree;
    result.dimensions = num_dims;
    if (parameters)
    {
        validateParameters(parameters, num_points);
        result.parameters.assign(parameters, parameters + num_points);
    }
    else
    {
        result.parameters = chordLengthParameters(points, num_points, num_dims);
    }

    const int control_count = checkedSizeToInt(static_cast<size_t>(degree) + 1, "Bezier controls");
    const size_t width = static_cast<size_t>(control_count) + num_dims;
    constexpr int64_t block_size = 256;
    const size_t stride = static_cast<size_t>(control_count) + std::min(num_points, block_size);
    std::vector<double> matrix(checkedSizeMul(width, stride, "Bezier QR workspace"));
    std::vector<double> row(control_count);
    for (int64_t first = 0; first < num_points; first += block_size)
    {
        const int64_t count = std::min(block_size, num_points - first);
        for (int64_t r = 0; r < count; ++r)
        {
            fillBernsteinBasis(degree, result.parameters[first + r], row.data());
            auto *dest = matrix.data() + control_count + r;
            for (int i = 0; i < control_count; ++i)
                dest[i * stride] = row[i];
            for (int64_t dim = 0; dim < num_dims; ++dim)
                dest[(control_count + dim) * stride] = points[(first + r) * num_dims + dim];
        }
        reduceBlock(matrix.data(), stride, control_count + count, control_count, width);
    }

    result.control_points.resize(static_cast<size_t>(control_count) * num_dims);
    const double tolerance = std::numeric_limits<double>::epsilon() * control_count * std::sqrt(double(num_points));
    for (int i = control_count - 1; i >= 0; --i)
    {
        const double diagonal = matrix[i * stride + i];
        if (std::abs(diagonal) <= tolerance)
            throw Exception(Status::ERROR_INVALID_ARGUMENT,
                            "Bezier least-squares system is singular; provide more distinct samples or lower degree");
        for (size_t j = control_count; j < width; ++j)
        {
            double value = matrix[j * stride + i];
            for (int k = i + 1; k < control_count; ++k)
                value -= matrix[k * stride + i] * matrix[j * stride + k];
            value /= diagonal;
            matrix[j * stride + i] = value;
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Bezier control point exceeds float range");
            result.control_points[i * num_dims + (j - control_count)] = static_cast<float>(value);
        }
    }

    // Report the residual of the returned float controls, not of the double precision solve.
    for (int64_t sample = 0; sample < num_points; ++sample)
    {
        fillBernsteinBasis(degree, result.parameters[sample], row.data());
        const auto *sample_basis = row.data();
        for (int64_t dim = 0; dim < num_dims; ++dim)
        {
            double fitted = 0.0;
            for (int control = 0; control < control_count; ++control)
            {
                fitted += sample_basis[control]
                        * result.control_points[static_cast<size_t>(control) * num_dims + dim];
            }
            const double diff = fitted - static_cast<double>(points[static_cast<size_t>(sample) * num_dims + dim]);
            result.residual_sum_squares += diff * diff;
        }
    }
    return result;
}

void evaluateBezierCurve(const float *control_points, int64_t num_control_points, int64_t num_dims,
                         const float *parameters, int64_t num_parameters, float *output)
{
    detail::curveElements(num_parameters, num_dims);
    const int count = checkedSizeToInt(checkedInt64ToSize(num_control_points, "Bezier controls"), "Bezier controls");
    validatePointMatrix(control_points, num_control_points, num_dims);
    validateParameters(parameters, num_parameters);
    if (num_control_points < 2)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "num_control_points must be at least 2");
    }
    if (num_parameters > 0 && output == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "output must not be null");
    }

    const int degree = count - 1;
    std::vector<double> basis(static_cast<size_t>(num_control_points));
    for (int64_t sample = 0; sample < num_parameters; ++sample)
    {
        fillBernsteinBasis(degree, static_cast<double>(parameters[sample]), basis.data());
        for (int64_t dim = 0; dim < num_dims; ++dim)
        {
            double value = 0.0;
            for (int64_t control = 0; control < num_control_points; ++control)
            {
                value += basis[static_cast<size_t>(control)] * control_points[control * num_dims + dim];
            }
            output[sample * num_dims + dim] = static_cast<float>(value);
        }
    }
}

std::vector<float> evaluateBezierCurve(const float *control_points, int64_t num_control_points, int64_t num_dims,
                                       const float *parameters, int64_t num_parameters)
{
    std::vector<float> output(detail::curveElements(num_parameters, num_dims));
    evaluateBezierCurve(control_points, num_control_points, num_dims, parameters, num_parameters, output.data());
    return output;
}

} // namespace irt::ops
