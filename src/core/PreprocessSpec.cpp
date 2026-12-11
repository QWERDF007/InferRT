#include <inferrt/core/PreprocessSpec.hpp>

#include <iomanip>
#include <locale>
#include <sstream>

namespace irt {
bool PreprocessSpec::operator==(const PreprocessSpec &) const = default;

std::string preprocessSemanticFingerprint(const PreprocessSpec &s)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    out << s.input_width << ',' << s.input_height << ',' << s.input_channels << ',' << int(s.src_color) << ','
        << int(s.dst_color) << ',' << int(s.interpolation) << ',' << int(s.padding_mode);
    if (s.padding_mode == PaddingMode::Letterbox)
    {
        out << ',' << int(s.padding_alignment) << ',' << s.pad_after_normalize;
        if (!s.pad_after_normalize)
            out << ',' << s.pad_value;
    }
    out << ',' << int(s.output_layout) << ',' << int(s.output_dtype) << ',' << s.scale;
    for (auto value : s.mean) out << ',' << value;
    out << ';';
    for (auto value : s.stddev) out << ',' << value;
    return out.str();
}
} // namespace irt
