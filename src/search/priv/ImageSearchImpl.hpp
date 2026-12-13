#pragma once

#include "IndexGeneration.hpp"

/**
 * @file ImageSearchImpl.hpp
 * @brief ``ImageSearch::Impl`` PIMPL 声明。
 */

#include <inferrt/search/ImageSearch.hpp>
#include <inferrt/util/FileManifest.hpp>

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace irt::search {

/**
 * @brief ``ImageSearch`` 的 PIMPL 实现。
 *
 * 持有 Faiss 内积索引、图库 ID 映射及可选的特征提取器；负责索引的构建、
 * 加载与 Top-K 检索。具体逻辑见 ``ImageSearchImpl.cpp``。
 *
 * 该类型只服务于 ``ImageSearch`` 的 PIMPL 边界，不作为稳定公共 ABI 暴露给调用方。
 */
class ImageSearch::Impl
{
public:
    /**
     * @brief 构造实现对象。
     * @param config 检索流程配置。
     */
    explicit Impl(ImageSearchConfig config);

    /** @brief 析构实现对象。 */
    ~Impl();

    /** @brief 禁止拷贝构造。 */
    Impl(const Impl &) = delete;

    /** @brief 禁止拷贝赋值。 */
    Impl &operator=(const Impl &) = delete;

    /**
     * @brief 构建或加载图库索引。
     *
     * 当 ``rebuild_index`` 为 false 且索引文件及 ``.manifest.json`` 均存在且匹配时，
     * 直接加载 Faiss 索引；否则扫描图库、提取特征并按配置归一化后重建索引。
     *
     * @param weights_file 模型 ``.wts`` 权重文件路径。
     * @param gallery_dir 图库根目录。
     * @param index_file Faiss 索引文件路径；为空时使用 ``ImageSearch::defaultIndexPath``。
     * @param rebuild_index 是否强制重建索引。
     */
    void buildOrLoad(const std::filesystem::path &weights_file, const std::filesystem::path &gallery_dir,
                     const std::filesystem::path &index_file, bool rebuild_index,
                     ImageSearchBuildProgressCallback progress_callback);

    /**
     * @brief 从图库目录构建图像检索索引。
     *
     * @param weights_file 模型 ``.wts`` 权重文件路径。
     * @param gallery_dir 图库目录。
     * @param index_file Faiss 索引文件路径；为空时使用 ``ImageSearch::defaultIndexPath``。
     */
    void build(const std::filesystem::path &weights_file, const std::filesystem::path &gallery_dir,
               const std::filesystem::path &index_file, ImageSearchBuildProgressCallback progress_callback);

    /**
     * @brief 从显式图片条目列表构建图像检索索引。
     *
     * 向量顺序决定 Faiss id 与图像 ID 的映射关系；当 ``index_file`` 为空时生成时间戳路径。
     *
     * @param weights_file 模型 ``.wts`` 权重文件路径。
     * @param gallery_items 待加入索引的图片路径和外部图像 ID 列表。
     * @param index_file Faiss 索引文件路径；为空时使用时间戳默认路径。
     */
    void build(const std::filesystem::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
               const std::filesystem::path &index_file, ImageSearchBuildProgressCallback progress_callback);

    void buildOrLoad(const std::filesystem::path &weights_file, const std::vector<ImageSearchItem> &gallery_items,
                     const std::filesystem::path &index_file, bool rebuild_index,
                     ImageSearchBuildProgressCallback progress_callback);

    /**
     * @brief 为图库目录加载已有图像检索索引。
     *
     * @param weights_file 模型 ``.wts`` 权重文件路径。
     * @param index_file Faiss 索引文件路径。
     */
    void load(const std::filesystem::path &weights_file, const std::filesystem::path &index_file);

    /**
     * @brief 对查询图片执行 Top-K 相似检索。
     * @param query_image 查询图片路径。
     * @param top_k 返回数量。
     * @return 按相似度从高到低排列的结果列表。
     */
    std::vector<ImageSearchResult> search(const std::filesystem::path &query_image, int top_k) const;
    std::vector<ImageSearchResult> search(const cv::Mat &image, int top_k) const;
    std::vector<ImageSearchResult> search(const Query &query, int top_k) const;
    Query                          encode(const cv::Mat &image) const;
    Query                          encode(const std::filesystem::path &image) const;

    /**
     * @brief 判断索引是否已加载或构建完成。
     * @return 可执行 ``search`` 时返回 true。
     */
    bool isReady() const noexcept;

    /**
     * @brief 获取当前检索流程配置。
     * @return 构造时传入的配置副本。
     */
    const ImageSearchConfig &config() const noexcept;

    /**
     * @brief 获取当前索引文件路径。
     * @return 最近一次 ``buildOrLoad`` 使用的索引路径；尚未构建时可能为空。
     */
    std::filesystem::path indexPath() const;

    /**
     * @brief 获取当前图库图像 ID 列表。
     * @return 与 Faiss 索引向量一一对应的图像 ID。
     */
    std::vector<int64_t> galleryIds() const;

    /**
     * @brief 获取特征向量维度。
     * @return 特征维度；索引未就绪时返回 0。
     */
    int featureDim() const noexcept;

private:
    struct Snapshot;
    std::shared_ptr<Snapshot> snapshot() const;
    std::shared_ptr<Snapshot> loadIndex(const std::filesystem::path &weights, const std::filesystem::path &index,
                                        const irt::util::ManifestMap               &manifest,
                                        std::shared_ptr<internal::IndexGeneration> generation);
    void buildOrLoadItems(const std::filesystem::path &weights_file, const std::filesystem::path &gallery_dir,
                          std::vector<ImageSearchItem> gallery_items, const std::filesystem::path &index_path,
                          bool rebuild_index, ImageSearchBuildProgressCallback progress_callback);

    ImageSearchConfig                      config_;
    std::atomic<std::shared_ptr<Snapshot>> active_;
};

} // namespace irt::search
