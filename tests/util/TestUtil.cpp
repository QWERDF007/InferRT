#include <cstdint>
#include <vector>
#include <inferrt/util/Device.hpp>
#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/util/CheckError.hpp>
#ifdef INFERRT_UTIL_TEST_HAS_CUDA
#include <inferrt/util/CudaCheckError.hpp>
#endif
#include <inferrt/util/FileManifest.hpp>
#include <inferrt/util/Path.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>

namespace fs = std::filesystem;

namespace {

struct TrackedStatus
{
    bool ok{true};
    inline static int preprocess_calls{0};
};

} // namespace

namespace irt::util {

template<> inline bool CheckSucceeded(TrackedStatus status) { return status.ok; }
template<> inline IRTStatus TranslateError(TrackedStatus status)
{
    return status.ok ? IRT_SUCCESS : IRT_ERROR_INVALID_ARGUMENT;
}
template<> inline void PreprocessError(TrackedStatus) { ++TrackedStatus::preprocess_calls; }
template<> inline const char *ToString(TrackedStatus status, const char **)
{
    return status.ok ? "OK" : "FAILED";
}

} // namespace irt::util

namespace {

/**
 * @brief 自动清理的临时目录，避免路径类测试污染系统临时目录。
 */
class TempDir
{
public:
    /**
     * @brief 创建唯一临时目录。
     */
    TempDir()
    {
        std::random_device random;
        do
        {
            path_ = fs::temp_directory_path() / ("inferrt_util_test_" + std::to_string(random()));
        }
        while (!fs::create_directory(path_));
    }

    /**
     * @brief 析构时递归删除临时目录。
     */
    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    /**
     * @brief 获取临时目录路径。
     * @return 临时目录路径。
     */
    const fs::path &path() const
    {
        return path_;
    }

    TempDir(const TempDir &)            = delete;
    TempDir &operator=(const TempDir &) = delete;

private:
    fs::path path_;
};

/**
 * @brief 在作用域内切换当前工作目录，并在析构时恢复。
 */
class ScopedCurrentPath
{
public:
    /**
     * @brief 保存当前目录并切换到目标目录。
     * @param target 目标工作目录。
     */
    explicit ScopedCurrentPath(const fs::path &target)
        : old_(fs::current_path())
    {
        fs::current_path(target);
    }

    /**
     * @brief 恢复构造前的工作目录。
     */
    ~ScopedCurrentPath()
    {
        std::error_code ec;
        fs::current_path(old_, ec);
    }

    ScopedCurrentPath(const ScopedCurrentPath &)            = delete;
    ScopedCurrentPath &operator=(const ScopedCurrentPath &) = delete;

private:
    fs::path old_;
};

} // namespace

/**
 * @brief findProjectRoot 应能从 source_file 所在目录向上找到项目根目录。
 */
TEST(PathUtilTest, FindsProjectRootFromSourceFileAncestor)
{
    TempDir temp;
    const fs::path root = temp.path() / "repo";
    const fs::path source_dir = root / "src" / "module";
    const fs::path bin_dir = root / "build" / "bin";

    fs::create_directories(source_dir);
    fs::create_directories(bin_dir);
    std::ofstream(root / "marker.txt") << "marker";

    const ScopedCurrentPath cwd_guard(temp.path());
    const fs::path found = irt::util::findProjectRoot((bin_dir / "app.exe").string().c_str(), {"marker.txt"},
                                                      (source_dir / "File.cpp").string().c_str());

    EXPECT_EQ(fs::weakly_canonical(found), fs::weakly_canonical(root));
}

/**
 * @brief findProjectRoot 应能从可执行文件路径向上找到包含全部 marker 的项目根目录。
 */
TEST(PathUtilTest, FindsProjectRootFromProgramNameAncestor)
{
    TempDir temp;
    const fs::path root = temp.path() / "repo";
    const fs::path bin_dir = root / "build" / "bin";

    fs::create_directories(bin_dir);
    fs::create_directories(root / "assets");
    std::ofstream(root / "CMakeLists.txt") << "cmake";
    std::ofstream(root / "assets" / "marker.txt") << "asset";

    const ScopedCurrentPath cwd_guard(temp.path());
    const fs::path found = irt::util::findProjectRoot((bin_dir / "app.exe").string().c_str(),
                                                      {"CMakeLists.txt", "assets/marker.txt"}, nullptr);

    EXPECT_EQ(fs::weakly_canonical(found), fs::weakly_canonical(root));
}

/**
 * @brief findProjectRoot 在找不到匹配根目录时应回退到当前工作目录。
 */
TEST(PathUtilTest, FallsBackToCurrentWorkingDirectoryWhenNoMarkerExists)
{
    TempDir temp;
    const fs::path cwd = temp.path() / "cwd";
    fs::create_directories(cwd);

    const ScopedCurrentPath cwd_guard(cwd);
    const fs::path found = irt::util::findProjectRoot(nullptr, {"missing.marker"}, nullptr);

    EXPECT_EQ(fs::weakly_canonical(found), fs::weakly_canonical(cwd));
}

/**
 * @brief FileManifest 应以 JSON 对象写入，并能通过统一 API 读回和匹配字段。
 */
TEST(FileManifestUtilTest, WritesLoadsAndMatchesJsonManifest)
{
    TempDir temp;
    const fs::path data_path     = temp.path() / "index.faiss";
    const fs::path manifest_path = irt::util::manifestPathForDataFile(data_path);
    EXPECT_EQ(manifest_path.filename().generic_string(), "index.manifest.json");

    irt::util::writeJsonManifest(manifest_path,
                                 {{"version", "1"},
                                  {"kind", "image_search"},
                                  {"index_file", "F:/data/index.faiss"},
                                  {"feature", "x_norm_patchtokens"},
                                  {"gallery_dir", "<explicit_path_list>"},
                                  {"image.0", "F:/data/images/cat:01.png"}});

    std::ifstream input(manifest_path);
    ASSERT_TRUE(input);
    const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    EXPECT_NE(text.find("\"version\""), std::string::npos);
    EXPECT_EQ(text.find("version=1"), std::string::npos);

    const auto manifest = irt::util::loadJsonManifest(manifest_path);
    EXPECT_EQ(irt::util::manifestValue(manifest, "kind"), "image_search");
    EXPECT_TRUE(irt::util::manifestHasValue(manifest, "image.0"));
    EXPECT_TRUE(irt::util::manifestValueEquals(manifest, "feature", "x_norm_patchtokens"));
    EXPECT_TRUE(irt::util::manifestMatches(manifest, {{"version", "1"}, {"index_file", "F:/data/index.faiss"}}));
    EXPECT_FALSE(irt::util::manifestMatches(manifest, {{"kind", "roi_search"}}));
}

/**
 * @brief 缺失的 manifest 文件应返回空 map，便于调用方按“无可用缓存”处理。
 */
TEST(FileManifestUtilTest, MissingJsonManifestReturnsEmptyMap)
{
    TempDir temp;
    const auto manifest = irt::util::loadJsonManifest(temp.path() / "missing.manifest.json");

    EXPECT_TRUE(manifest.empty());
    EXPECT_FALSE(irt::util::manifestHasValue(manifest, "kind"));
}

/**
 * @brief GetCheckMessage 的无格式版本应返回空字符串。
 */
TEST(CheckErrorUtilTest, EmptyCheckMessageOverloadReturnsEmptyString)
{
    char buf[32] = {};
    EXPECT_STREQ(irt::util::detail::GetCheckMessage(buf, sizeof(buf)), "");
}

/**
 * @brief GetCheckMessage 的格式化版本应正确写入消息。
 */
TEST(CheckErrorUtilTest, FormattedCheckMessageOverloadFormatsText)
{
    char buf[64] = {};
    EXPECT_STREQ(irt::util::detail::GetCheckMessage(buf, sizeof(buf), "value=%d", 42), "value=42");
}

/**
 * @brief FormatErrorMessage 在没有调用语句和附加消息时也应输出错误名。
 */
TEST(CheckErrorUtilTest, FormatErrorMessageHandlesMinimalInput)
{
    const std::string text = irt::util::detail::FormatErrorMessage("cudaSuccess", "", "");

    EXPECT_NE(text.find("cudaSuccess"), std::string::npos);
    EXPECT_EQ(text.find("allocation failed"), std::string::npos);
}

/**
 * @brief FormatErrorMessage 应组合调用语句、错误名和附加消息。
 */
TEST(CheckErrorUtilTest, FormatErrorMessageCombinesParts)
{
    const std::string text = irt::util::detail::FormatErrorMessage("cudaErrorInvalidValue", "cudaMalloc(ptr, 4)",
                                                                   "allocation failed");
    EXPECT_NE(text.find("cudaMalloc(ptr, 4)"), std::string::npos);
    EXPECT_NE(text.find("cudaErrorInvalidValue"), std::string::npos);
    EXPECT_NE(text.find("allocation failed"), std::string::npos);
}

#ifdef INFERRT_UTIL_TEST_HAS_CUDA
/**
 * @brief CUDA 错误码应映射为预期的 InferRT 状态码。
 */
TEST(CheckErrorUtilTest, TranslateCudaErrorMapsExpectedStatuses)
{
    EXPECT_EQ(irt::util::TranslateError(cudaErrorMemoryAllocation), IRT_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(irt::util::TranslateError(cudaErrorNotReady), IRT_ERROR_NOT_READY);
    EXPECT_EQ(irt::util::TranslateError(cudaErrorInvalidValue), IRT_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(irt::util::TranslateError(cudaErrorUnknown), IRT_ERROR_INTERNAL);
}

/**
 * @brief ToString 应返回 CUDA 错误名称，并在请求时提供描述。
 */
TEST(CheckErrorUtilTest, ToStringReturnsCudaErrorNameAndDescription)
{
    const char *description = nullptr;
    const char *name = irt::util::ToString(cudaErrorInvalidValue, &description);

    EXPECT_STRNE(name, "");
    ASSERT_NE(description, nullptr);
    EXPECT_STRNE(description, "");
}

/**
 * @brief IRT_CHECK_THROW 对成功状态不应抛异常。
 */
TEST(CheckErrorUtilTest, CheckThrowPassesOnSuccessStatus)
{
    EXPECT_NO_THROW({ IRT_CHECK_THROW(cudaSuccess); });
}

/**
 * @brief IRT_CHECK_THROW 对失败状态应抛出带格式化消息的异常。
 */
TEST(CheckErrorUtilTest, CheckThrowRaisesExceptionOnFailureStatus)
{
    try
    {
        IRT_CHECK_THROW(cudaErrorInvalidValue, "bad value=%d", 9);
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::ERROR_INVALID_ARGUMENT);
        EXPECT_NE(std::string(e.what()).find("bad value=9"), std::string::npos);
    }
}

/**
 * @brief IRT_CHECK_LOG 对失败状态应返回 false 并输出错误日志。
 */
TEST(CheckErrorUtilTest, CheckLogReturnsFalseAndPrintsMessageOnFailureStatus)
{
    testing::internal::CaptureStderr();
    const bool ok = IRT_CHECK_LOG(cudaErrorInvalidValue, "log value=%d", 5);
    const std::string stderr_text = testing::internal::GetCapturedStderr();

    EXPECT_FALSE(ok);
    EXPECT_NE(stderr_text.find("log value=5"), std::string::npos);
}

/**
 * @brief IRT_CHECK_LOG 对成功状态应返回 true。
 */
TEST(CheckErrorUtilTest, CheckLogReturnsTrueOnSuccessStatus)
{
    testing::internal::CaptureStderr();
    EXPECT_TRUE((IRT_CHECK_LOG(cudaSuccess, "unused")));
    const std::string stderr_text = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(stderr_text.empty());
}

TEST(CheckErrorUtilTest, SuccessPathSkipsPreprocessErrorAndEmptyFileOmitsColonZero)
{
    TrackedStatus::preprocess_calls = 0;
    EXPECT_NO_THROW({ IRT_CHECK_THROW(TrackedStatus{true}); });
    EXPECT_TRUE((IRT_CHECK_LOG(TrackedStatus{true}, "ignored")));
    EXPECT_EQ(TrackedStatus::preprocess_calls, 0);

    testing::internal::CaptureStderr();
    EXPECT_FALSE((IRT_CHECK_LOG(TrackedStatus{false}, "expected failure")));
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(TrackedStatus::preprocess_calls, 1);

    try
    {
        irt::util::detail::DoThrow(TrackedStatus{false}, "", 0, "stmt()", "details");
        FAIL() << "Expected irt::Exception";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(std::string(e.what()).find(":0 "), std::string::npos);
    }
}

TEST(CheckErrorUtilTest, SuccessCheckPreservesUnrelatedCudaLastError)
{
    cudaGetLastError();
    const cudaError_t invalid_dev = cudaSetDevice(999999);
    ASSERT_NE(invalid_dev, cudaSuccess);
    ASSERT_EQ(cudaPeekAtLastError(), invalid_dev);

    EXPECT_NO_THROW({ IRT_CHECK_THROW(cudaSuccess); });
    EXPECT_EQ(cudaPeekAtLastError(), invalid_dev);

    testing::internal::CaptureStderr();
    EXPECT_TRUE((IRT_CHECK_LOG(cudaSuccess, "unused")));
    (void)testing::internal::GetCapturedStderr();
    EXPECT_EQ(cudaPeekAtLastError(), invalid_dev);

    cudaGetLastError();
}
#endif


/**
 * @brief cpuinfo 应能返回非空的 CPU 设备名称。
 */
TEST(DeviceUtilTest, GetsCpuDeviceName)
{
    const std::string name = irt::util::getCPUDeviceName();
    if (name.empty())
    {
        GTEST_SKIP() << "cpuinfo could not identify the CPU on this platform";
    }

    EXPECT_FALSE(name.empty());
}

/**
 * @brief NVML 应返回每块 GPU 的名称和总显存。
 */
TEST(DeviceUtilTest, GetsGpuNamesAndMemory)
{
    const std::vector<std::string> names = irt::util::getGPUDeviceNames();
    if (names.empty())
    {
        GTEST_SKIP() << "No NVIDIA GPU is available through NVML";
    }

    for (uint32_t index = 0; index < names.size(); ++index)
    {
        ASSERT_FALSE(names[index].empty()) << "Failed to query GPU name at index " << index;
        EXPECT_GT(irt::util::getGPUDeviceMemory(index), 0u) << "Failed to query GPU memory at index " << index;
    }
}
