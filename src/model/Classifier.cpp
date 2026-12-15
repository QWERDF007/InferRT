#include "priv/ImageSession.hpp"

#include <inferrt/model/Classifier.hpp>

#include <climits>

namespace irt {
struct Classifier::Impl
{
    std::vector<std::string>  labels;
    model::priv::ImageSession session;

    Impl(const std::string &path, ClassifierConfig config)
        : labels(std::move(config.labels))
        , session(path, {config.runtime, config.model, config.max_batch, config.input_size, config.classes,
                         config.precision, config.strict_precision},
                  [classes = config.classes](cv::Size size, std::span<const TensorInfo> ports)
                  {
                      if (ports.size() != 1 || ports[0].desc.shape.rank() != 2 || ports[0].desc.shape[1] != classes)
                          throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected one classification output [B,%d]",
                                          classes);
                      PreprocessSpec spec;
                      spec.input_width  = size.width;
                      spec.input_height = size.height;
                      return spec;
                  })
    {
    }
};

model::internal::ImageTaskSource model::internal::ImageTaskSource::from(const Classifier         &task,
                                                                        std::vector<std::string> &labels)
{
    labels = task.impl_->labels;
    return task.impl_->session.source();
}

Classifier Classifier::load(const std::string &path, ClassifierConfig config)
{
    if (config.labels.size() >= INT_MAX)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Too many classification labels");
    if (!config.classes)
        config.classes = config.labels.empty() ? 1000 : int(config.labels.size());
    if (config.classes < 2 || (!config.labels.empty() && config.labels.size() != size_t(config.classes)))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected at least two classes and matching labels");
    return Classifier(std::make_unique<Impl>(path, std::move(config)));
}

Classifier::Classifier(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl))
{
}

Classifier::~Classifier()                                 = default;
Classifier::Classifier(Classifier &&) noexcept            = default;
Classifier &Classifier::operator=(Classifier &&) noexcept = default;

cv::Size Classifier::inputSize() const
{
    return impl_->session.inputSize();
}

ExecutionSummary Classifier::executionSummary() const
{
    return impl_->session.executionSummary();
}

std::string Classifier::explain() const
{
    return impl_->session.explain();
}

std::vector<Classifications> Classifier::classifyBatch(std::span<const cv::Mat> images, int top_k)
{
    if (top_k <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");
    const auto  batch  = impl_->session.run(images);
    const auto &output = batch.outputs.front();
    return decodeClassifications(output.values, output.info.desc.shape, top_k, impl_->labels);
}

Classifications Classifier::classify(const cv::Mat &image, int top_k)
{
    auto result = classifyBatch({&image, 1}, top_k);
    return std::move(result.front());
}
} // namespace irt
