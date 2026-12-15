#include "RgbGraph.hpp"

#include <inferrt/features/ImageCluster.hpp>
#include <inferrt/features/ImageFeatureEncoder.hpp>
#include <inferrt/features/RoiCluster.hpp>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <opencv2/imgcodecs.hpp>
#ifdef INFERRT_COMPONENT_search
#    include <inferrt/search/RoiGallery.hpp>
#    include <inferrt/search/RoiSearch.hpp>
#    include <inferrt/util/FileManifest.hpp>
#    include <fstream>
#endif

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace fs = std::filesystem;
using namespace irt;

namespace {
void require(bool ok, const char *what)
{
    if (!ok)
        throw std::runtime_error(what);
}

#ifdef INFERRT_COMPONENT_search
void recovery(bool interrupt)
{
    using namespace irt::search;
    ImageSearchConfig cfg;
    cfg.model_name      = "dinov3_vits16";
    cfg.feature_name    = "x_norm_clstoken";
    cfg.model_precision = model::ModelPrecision::FP32;
    cfg.index_storage   = IndexStorage::Disk;
    const cv::Mat image(44, 48, CV_8UC3, cv::Scalar(0, 0, 255));
    const auto    rows = [](int id)
    {
        return std::vector<ImageSearchItem>{
            {id, "part.png"}
        };
    };
    const fs::path root = "parts.faiss";
    ImageSearch    reader(cfg);
    if (interrupt && !fs::exists(root))
    {
        writeRgbGraph("rgb.onnx");
        require(cv::imwrite("part.png", image), "write part");
        reader.build("rgb.onnx", rows(11), root);
    }
    else
        reader.load("rgb.onnx", root);
    auto query = reader.encode(image);
    require(reader.search(query, 1).at(0).image_id == 11, "Lost committed gallery");
    ImageSearch writer(cfg);
    if (interrupt)
    {
        writer.build("rgb.onnx", rows(22), root,
                     [](const auto &event)
                     {
                         if (event.stage == ImageSearchBuildStage::BuildingIndex && !event.batch_count
                             && event.processed_count == event.total_count)
                             std::_Exit(73); // Leave all candidate files behind without running destructors.
                     });
        throw std::runtime_error("Missed pre-publication callback");
    }

    // A second writer may try to reclaim space while this candidate is live.
    struct Cancel
    {
    };

    bool cancelled = false;
    writer.build("rgb.onnx", rows(33), root,
                 [&](const auto &event)
                 {
                     if (event.stage != ImageSearchBuildStage::LoadingModel || event.processed_count != 0)
                         return;
                     try
                     {
                         ImageSearch(cfg).build("rgb.onnx", rows(55), root, [](const auto &) { throw Cancel{}; });
                     }
                     catch (const Cancel &)
                     {
                         cancelled = true;
                     }
                 });
    require(cancelled && writer.search(query, 1).at(0).image_id == 33, "Active candidate lost");
    writer.build("rgb.onnx", rows(44), root);
    require(reader.search(query, 1).at(0).image_id == 11, "Pinned reader changed");
    reader.load("rgb.onnx", root);
    require(reader.search(query, 1).at(0).image_id == 44, "Reopened reader missed replacement");
}
#endif

void check(const char *target, const fs::path &graph, bool dynamic)
{
    const auto    runtime = model::ModelRuntime::parse(target);
    const cv::Mat red(44, 48, CV_8UC3, cv::Scalar(0, 0, 255)), blue(44, 48, CV_8UC3, cv::Scalar(255, 0, 0));
    features::FeatureExtractionConfig config;
    require(config.model_runtime.isCpu(), "Default runtime unavailable on CPU");
    config.model_runtime    = runtime;
    config.model_name       = "dinov3_vits16";
    config.feature_name     = "x_norm_clstoken";
    config.model_precision  = model::ModelPrecision::FP32;
    config.model_batch_size = dynamic ? 2 : 1;
    features::ImageFeatureEncoder encoder(config, graph);
    const std::vector<cv::Mat>    images{red, blue, red};
    const auto                    rows = encoder.extractBatch(images);
    require(rows.size() == 3 * encoder.featureDim() && !rows.empty(), "Batch size");
    for (size_t i = 0; i < encoder.featureDim(); ++i)
        require(std::abs(rows[i] - rows[2 * encoder.featureDim() + i]) < 1e-5f, "Tail batch");
    if (dynamic)
        require(encoder.featureDim() == 3 && rows[0] > 0 && rows[2] < 0 && rows[3] < 0 && rows[5] > 0, "RGB order");

    require(cv::imwrite("red.png", red) && cv::imwrite("blue.png", blue), "write gallery");
    if (dynamic)
    {
        features::ImageClusterConfig whole;
        static_cast<features::FeatureExtractionConfig &>(whole) = config;
        whole.hdbscan.min_cluster_size                          = 2;
        const auto                 grouped                      = features::ImageCluster(whole).cluster(graph, {
                                                                              {1,  "red.png"},
                                                                              {2, "blue.png"},
                                                                              {3,  "red.png"},
                                                                              {4, "blue.png"}
        });
        features::RoiClusterConfig region;
        region.model_runtime            = runtime;
        region.model_precision          = config.model_precision;
        region.model_batch_size         = config.model_batch_size;
        region.hdbscan.min_cluster_size = 2;
        const features::RoiRegion box{{4, 4, 36, 36}};
        const std::vector<features::RoiFrame> frames{{red, {box}}, {blue, {box, box}}};
        const auto trace = features::RoiFeatureEncoder(region, graph).trace(frames);
        require(trace.plan.find("input=32x32") != std::string::npos && trace.uploaded_frames.empty()
                    && trace.batches.size() == 2 && trace.batches.at(0).at(1).frame == 1
                    && trace.batches.at(1).at(0).region == 1 && trace.frames.at(1).features.size() == 6,
                "CPU ROI trace lost graph geometry or batch mapping");
        const auto cropped              = features::RoiCluster(region).cluster(graph, {
                                                                             {1,  "red.png", {4, 4, 36, 36}},
                                                                             {2, "blue.png", {4, 4, 36, 36}},
                                                                             {3,  "red.png", {4, 4, 36, 36}},
                                                                             {4, "blue.png", {4, 4, 36, 36}}
        });
        auto       checkGroups          = [](const auto &result)
        {
            const auto &a = result.assignments;
            require(result.feature_dim == 3 && a.size() == 4, "Cluster shape");
            require(a[0].cluster_id >= 0 && a[1].cluster_id >= 0 && a[0].cluster_id != a[1].cluster_id
                        && a[0].cluster_id == a[2].cluster_id && a[1].cluster_id == a[3].cluster_id,
                    "Cluster groups");
        };
        checkGroups(grouped);
        checkGroups(cropped);
    }

#ifdef INFERRT_COMPONENT_search
    using namespace irt::search;
    if (dynamic)
    {
        auto shared = std::make_shared<features::ImageFeatureEncoder>(config, graph);
        RoiGallery gallery(shared);
        const std::vector<cv::Rect> boxes{{0, 0, red.cols, red.rows}};
        gallery.add(red, boxes, std::vector<int64_t>{11});
        gallery.add(blue, boxes, std::vector<int64_t>{22});
        const auto query = gallery.encode(red);
        gallery.save("crops.index");
        RoiGallery restored(shared);
        restored.load("crops.index");
        require(restored.search(query, 1).at(0).roi_id == 11, "Reused gallery query");
        require(restored.searchBatch(images, 1).at(1).at(0).roi_id == 22, "Batch gallery query");
    }
    ImageSearchConfig whole;
    static_cast<features::FeatureExtractionConfig &>(whole) = config;
    require(whole.faiss_backend == FaissBackend::CPU, "Default Faiss device");
    const std::vector<ImageSearchItem> items{
        {41,  "red.png"},
        {82, "blue.png"}
    };
    ImageSearch index(whole);
    index.buildOrLoad(graph, items, "rgb-images.faiss", true);
    auto        query = index.encode(blue);
    ImageSearch reader(whole);
    reader.load(graph, "rgb-images.faiss");
    const auto hits = reader.search(query, 2);
    require(hits.size() == 2 && hits[0].image_id == 82 && hits[0].score > .999f, "Image search");

    // A transient replacement between the two manifest reads must never be indexed.
    bool rejected = false;
    try
    {
        index.build(graph, items, "rgb-images.faiss", [&](const auto &event)
        {
            if (event.stage == ImageSearchBuildStage::ExtractingFeatures)
                require(cv::imwrite("red.png", event.processed_count ? red : blue), "replace gallery image");
        });
    }
    catch (const Exception &error)
    {
        rejected = error.code() == Status::ERROR_INVALID_ARGUMENT;
    }
    require(cv::imwrite("red.png", red), "restore gallery image");
    require(rejected, "Transient image replacement accepted");
    require(index.search(query, 1).at(0).image_id == 82, "Lost original image snapshot");

    std::string generation;
    std::getline(std::ifstream("rgb-images.faiss/CURRENT", std::ios::binary), generation);
    const auto sidecar = fs::path("rgb-images.faiss") / generation / "index.manifest.json";
    const auto original = util::loadJsonManifest(sidecar);
    for (bool swap_ids : {false, true})
    {
        auto changed = original;
        if (swap_ids)
            std::swap(changed.at("image.0.id"), changed.at("image.1.id"));
        else
            changed.at("image.1.id") = "83";
        util::writeJsonManifest(sidecar, {changed.begin(), changed.end()});
        try
        {
            reader.load(graph, "rgb-images.faiss");
            throw std::runtime_error("Changed image row mapping accepted");
        }
        catch (const Exception &error)
        {
            if (error.code() != Status::ERROR_INVALID_ARGUMENT)
                throw;
        }
        util::writeJsonManifest(sidecar, {original.begin(), original.end()});
        require(reader.search(query, 1).at(0).image_id == 82, "Failed load replaced active gallery");
    }

    RoiSearchConfig region;
    region.model_runtime    = runtime;
    region.model_precision  = model::ModelPrecision::FP32;
    region.model_batch_size = config.model_batch_size;
    const std::vector<RoiSearchItem> rois{
        {11,  "red.png", {4, 4, 36, 36}},
        {22, "blue.png", {4, 4, 36, 36}}
    };
    RoiSearch regions(region);
    regions.buildOrLoad(graph, rois, "rgb-regions.faiss", true);
    auto      token = regions.encode(rois.front());
    RoiSearch reopened(region);
    reopened.load(graph, "rgb-regions.faiss");
    auto matches = reopened.search(token, 2);
    require(matches.size() == 2 && matches[0].roi_id == 11 && matches[0].score > .999f, "ROI search");
    require(reopened.searchByRoiId(22, 1).at(0).roi_id == 22, "Offline ROI search");
    if (dynamic)
    {
        // Change only the ONNX graph name during encoder construction, then restore
        // it before extraction. Both graphs have identical ports and dimensions.
        const fs::path transient = "transient.onnx";
        writeRgbGraph(transient);
        try
        {
            reopened.build(transient, rois, "rgb-regions.faiss", [&](const auto &event)
            {
                if (event.stage != ImageSearchBuildStage::LoadingModel)
                    return;
                if (event.processed_count)
                    return writeRgbGraph(transient);
                std::ifstream in(transient, std::ios::binary);
                std::string bytes((std::istreambuf_iterator<char>(in)), {});
                in.close();
                bytes.at(bytes.find("rgb")) = 'x';
                std::ofstream(transient, std::ios::binary) << bytes;
            });
            throw std::runtime_error("Transient model replacement accepted");
        }
        catch (const Exception &error)
        {
            if (error.code() != Status::ERROR_INVALID_ARGUMENT)
                throw;
        }
        require(reopened.search(token, 1).at(0).roi_id == 11, "Failed rebuild invalidated query");
    }
    rejected = false;
    try
    {
        reopened.build(graph, rois, "rgb-regions.faiss", [&](const auto &event)
        {
            if (event.stage == ImageSearchBuildStage::ExtractingFeatures && !event.processed_count)
                require(cv::imwrite("red.png", blue), "replace ROI image");
            if (event.stage == ImageSearchBuildStage::BuildingIndex)
                require(cv::imwrite("red.png", red), "restore ROI image");
        });
    }
    catch (const Exception &error)
    {
        rejected = error.code() == Status::ERROR_INVALID_ARGUMENT;
    }
    require(cv::imwrite("red.png", red), "restore ROI input");
    require(rejected, "Transient ROI replacement accepted");
    const auto matrix = reopened.copyExactFeatures();
    require(matrix.ids == std::vector<int64_t>{11, 22} && matrix.dimension == encoder.featureDim(),
            "Exact feature rows");
    whole.faiss_backend = FaissBackend::GPU;
    try
    {
        ImageSearch unsupported(whole);
        throw std::runtime_error("Unavailable GPU Faiss accepted");
    }
    catch (const Exception &error)
    {
        if (error.code() != Status::ERROR_NOT_IMPLEMENTED)
            throw;
    }
#endif
    std::cout << target << " feature dimension " << encoder.featureDim() << " passed\n";
}
} // namespace

int main(int argc, char **argv)
try
{
#ifdef INFERRT_COMPONENT_search
    if (argc == 2 && (std::string_view(argv[1]) == "--interrupt" || std::string_view(argv[1]) == "--resume"))
    {
        recovery(std::string_view(argv[1]) == "--interrupt");
        return 0;
    }
#endif
    if (argc == 1)
        writeRgbGraph("rgb.onnx");
    const fs::path graph = argc == 1 ? "rgb.onnx" : argv[1];
#if INFERRT_BUILD_ONNX
    check("onnxruntime:cpu", graph, argc == 1);
#endif
#if INFERRT_BUILD_OPENVINO
    check("openvino:cpu", graph, argc == 1);
#endif
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
