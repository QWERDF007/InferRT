#include "../../src/engine/priv/EngineCompletionOrder.hpp"
#include "../../src/engine/priv/EngineMetricsFault.hpp"
#include "../../src/engine/priv/EngineScheduler.hpp"
#include "../../src/engine/priv/EngineStageQueue.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <memory>

namespace {

irt::engine::EngineConfig makeSchedulerConfig()
{
    irt::engine::EngineConfig config;
    config.min_batch_size = 1;
    config.opt_batch_size = 1;
    config.max_batch_size = 1;
    config.queue_capacity = 1;
    config.queue_policy   = irt::engine::QueuePolicy::DropNewest;
    return config;
}

TEST(EngineSchedulerTest, CancellationReturnsQueueCapacityBeforeWorkerRuns)
{
    auto config = makeSchedulerConfig();
    config.queue_policy = irt::engine::QueuePolicy::Reject;
    irt::engine::priv::StageQueue prepare;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    irt::engine::priv::EngineScheduler scheduler(
        config, [] { return irt::engine::EngineState::Running; }, prepare, completions, metrics, 1);

    // No worker: a delayed scheduler wakeup must not decide whether the next frame is admitted.
    const cv::Mat image(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    auto first = scheduler.submit(image, {}, {});
    ASSERT_TRUE(scheduler.cancel(first.id));
    EXPECT_THROW(first.future.get(), irt::Exception);
    EXPECT_EQ(scheduler.pendingRequests(), 0U);
    irt::engine::ExternalInputs inputs;
    inputs["input"].owner = std::make_shared<int>(42);
    std::weak_ptr<const void> owner = inputs.at("input").owner;
    auto replacement = scheduler.submit(std::move(inputs), {});
    EXPECT_FALSE(scheduler.cancel(first.id));
    EXPECT_FALSE(owner.expired());
    EXPECT_TRUE(scheduler.cancel(replacement.id));
    EXPECT_TRUE(owner.expired());
    EXPECT_EQ(metrics.snapshot().queued_requests, 0U);
    EXPECT_EQ(metrics.snapshot().cancelled_requests, 2U);
    EXPECT_EQ(metrics.snapshot().rejected_requests, 0U);
}

TEST(EngineSchedulerTest, DropNewestCompletesTheRejectedFuture)
{
    auto config = makeSchedulerConfig();
    irt::engine::priv::StageQueue prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    auto state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 1);

    const cv::Mat image(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    auto first  = scheduler.submit(image, {}, {});
    auto second = scheduler.submit(image, {}, {});
    auto second_future = std::move(second.future);

    ASSERT_EQ(second_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(second_future.get(), irt::Exception);
    EXPECT_EQ(metrics.snapshot().accepted_requests, 1U);
    EXPECT_EQ(metrics.snapshot().dropped_requests, 1U);

    std::vector<std::future<void>> producers;
    for (size_t i = 0; i < 8; ++i)
        producers.push_back(std::async(std::launch::async, [&] {
            auto rejected = scheduler.submit(image, {}, {});
            EXPECT_EQ(rejected.future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
            EXPECT_THROW(rejected.future.get(), irt::Exception);
        }));
    for (auto &producer : producers) producer.get();
    EXPECT_EQ(metrics.snapshot().dropped_requests, 9U);
    completions.shutdown();
    auto first_future = std::move(first.future);
    ASSERT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(first_future.get(), irt::Exception);
}

TEST(EngineSchedulerTest, LargeRelativeDeadlineDoesNotWrapIntoThePast)
{
    using namespace irt::engine;
    auto config = makeSchedulerConfig();
    priv::StageQueue queue;
    priv::EngineMetricsFault metrics(4);
    priv::CompletionOrder completions(metrics);
    priv::EngineScheduler scheduler(config, [] { return EngineState::Running; }, queue, completions, metrics, 1);
    RequestOptions options;
    options.deadline = std::chrono::microseconds::max();
    auto pending = scheduler.submit(cv::Mat::ones(2, 2, CV_8UC3), {}, options);
    EXPECT_EQ(metrics.snapshot().accepted_requests, 1U);
    completions.shutdown();
    EXPECT_THROW(pending.future.get(), irt::Exception);
}

TEST(EngineSchedulerTest, DeadlineBoundsBlockedAdmissionWithoutTakingImage)
{
    using namespace std::chrono_literals;
    auto config = makeSchedulerConfig();
    config.queue_policy = irt::engine::QueuePolicy::Block;
    irt::engine::priv::StageQueue queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    std::atomic state{irt::engine::EngineState::Running};
    irt::engine::priv::EngineScheduler scheduler(config, [&] { return state.load(); }, queue, completions, metrics, 1);
    cv::Mat image(2, 2, CV_8UC3);
    auto first = scheduler.submit(image, {}, {});
    auto producer = std::async(std::launch::async, [&] {
        irt::engine::RequestOptions options;
        options.deadline = 30ms;
        return scheduler.submit(std::move(image), {}, options);
    });
    EXPECT_EQ(producer.wait_for(1s), std::future_status::ready);
    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    EXPECT_THROW((void)producer.get(), irt::Exception);
    EXPECT_FALSE(image.empty());
    EXPECT_EQ(metrics.snapshot().timed_out_requests, 1U);
    EXPECT_EQ(scheduler.pendingRequests(), 1U);
    completions.shutdown();
}

TEST(EngineSchedulerTest, FullInflightBudgetDoesNotBlockExpiryOrCancellation)
{
    using namespace std::chrono_literals;
    auto config = makeSchedulerConfig();
    config.queue_capacity = 2;
    irt::engine::priv::StageQueue queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    irt::engine::priv::EngineScheduler scheduler(
        config, [] { return irt::engine::EngineState::Running; }, queue, completions, metrics, 1);
    ASSERT_TRUE(metrics.tryStartBatch(1));
    scheduler.start();
    cv::Mat image(2, 2, CV_8UC3);
    auto waiting = scheduler.submit(image, {}, {});
    irt::engine::RequestOptions options;
    options.deadline = 30ms;
    options.source_id = "independent";
    auto expiring = scheduler.submit(image, {}, options);
    EXPECT_EQ(expiring.future.wait_for(1s), std::future_status::ready);
    EXPECT_TRUE(scheduler.cancel(waiting.id));
    EXPECT_EQ(waiting.future.wait_for(1s), std::future_status::ready);
    const auto limit = std::chrono::steady_clock::now() + 1s;
    while (scheduler.pendingRequests() && std::chrono::steady_clock::now() < limit)
        std::this_thread::sleep_for(1ms);
    EXPECT_EQ(scheduler.pendingRequests(), 0U);
    EXPECT_TRUE(metrics.finishBatch(std::make_shared<irt::engine::priv::BatchState>()));
    scheduler.notifyBatchFinished();
    scheduler.stop();
    EXPECT_THROW(expiring.future.get(), irt::Exception);
    EXPECT_THROW(waiting.future.get(), irt::Exception);
    EXPECT_EQ(metrics.snapshot().timed_out_requests, 1U);
    EXPECT_EQ(metrics.snapshot().cancelled_requests, 1U);
}

TEST(EngineSchedulerTest, BlockedSubmissionKeepsItsImageWhenDraining)
{
    auto config = makeSchedulerConfig();
    config.queue_policy = irt::engine::QueuePolicy::Block;
    irt::engine::priv::StageQueue queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    std::atomic state{irt::engine::EngineState::Running};
    std::atomic_bool observe{false};
    std::promise<void> entering;
    irt::engine::priv::EngineScheduler scheduler(config, [&] {
        if (observe.exchange(false)) entering.set_value();
        return state.load();
    }, queue, completions, metrics, 1);
    cv::Mat image(4, 4, CV_8UC3);
    auto first = scheduler.submit(image, {}, {});
    auto *original = image.data;
    observe = true;
    auto producer = std::async(std::launch::async, [&] { return scheduler.submit(std::move(image), {}, {}); });
    entering.get_future().wait();
    EXPECT_EQ(producer.wait_for(std::chrono::milliseconds(30)), std::future_status::timeout);
    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    EXPECT_THROW(producer.get(), irt::Exception);
    EXPECT_EQ(image.data, original);
    completions.shutdown();
}

TEST(EngineSchedulerTest, SchedulerPublishesACompatibleBatchToThePrepareQueue)
{
    auto config = makeSchedulerConfig();
    config.queue_capacity = 4;
    irt::engine::priv::StageQueue prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    auto state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 1);
    scheduler.start();

    const cv::Mat image(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    auto submitted = scheduler.submit(image, {}, {});
    const auto batch = prepare_queue.waitPop();
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->requests.size(), 1U);
    EXPECT_EQ(batch->requests.front()->id, submitted.id);

    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    scheduler.stop();
    completions.shutdown();
    auto future = std::move(submitted.future);
    ASSERT_EQ(future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(future.get(), irt::Exception);
}

TEST(EngineSchedulerTest, SnapshotIsAvailableWhileSchedulerIsIdle)
{
    auto config = makeSchedulerConfig();
    irt::engine::priv::StageQueue prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    auto state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 1);
    scheduler.start();

    const auto snapshot = scheduler.snapshot();
    EXPECT_TRUE(snapshot.joinable);
    EXPECT_EQ(snapshot.queued, 0U);

    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    scheduler.stop();
    completions.shutdown();
}

TEST(EngineSchedulerTest, ReadyCompatibilityGroupBypassesHeadOfLineWaitingGroup)
{
    auto config           = makeSchedulerConfig();
    config.max_batch_size = 2;
    config.opt_batch_size = 2;
    config.queue_capacity = 8;
    config.queue_policy   = irt::engine::QueuePolicy::Reject;
    config.max_wait       = std::chrono::milliseconds(500);

    irt::engine::priv::StageQueue         prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder    completions(metrics);
    auto                                  state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler    scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 2);
    scheduler.start();

    const cv::Mat               image(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    irt::engine::RequestOptions slow_options;
    slow_options.compatibility_key = "slow";
    auto slow                      = scheduler.submit(image, {}, slow_options);

    irt::engine::RequestOptions fast_options;
    fast_options.compatibility_key = "fast";
    const auto started             = std::chrono::steady_clock::now();
    auto       fast_first          = scheduler.submit(image, {}, fast_options);
    auto       fast_second         = scheduler.submit(image, {}, fast_options);

    const auto batch   = prepare_queue.waitPop();
    const auto elapsed = std::chrono::steady_clock::now() - started;
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->requests.size(), 2U);
    EXPECT_EQ(batch->requests[0]->id, fast_first.id);
    EXPECT_EQ(batch->requests[1]->id, fast_second.id);
    EXPECT_LT(elapsed, std::chrono::milliseconds(250));
    EXPECT_EQ(scheduler.pendingRequests(), 1U);

    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    const auto drained_batch = prepare_queue.waitPop();
    ASSERT_NE(drained_batch, nullptr);
    ASSERT_EQ(drained_batch->requests.size(), 1U);
    EXPECT_EQ(drained_batch->requests.front()->id, slow.id);

    scheduler.stop();
    completions.shutdown();
}

TEST(EngineSchedulerTest, RejectPolicyThrowsWhenQueueIsFullWithoutAdmittingRequest)
{
    auto config           = makeSchedulerConfig();
    config.queue_capacity = 1;
    config.queue_policy   = irt::engine::QueuePolicy::Reject;

    irt::engine::priv::StageQueue         prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder    completions(metrics);
    auto                                  state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler    scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 1);

    const cv::Mat image(2, 2, CV_8UC3, cv::Scalar(4, 5, 6));
    auto          first = scheduler.submit(image, {}, {});
    EXPECT_THROW((void)scheduler.submit(image, {}, {}), irt::Exception);

    const auto snapshot = metrics.snapshot();
    EXPECT_EQ(snapshot.accepted_requests, 1U);
    EXPECT_EQ(snapshot.rejected_requests, 1U);
    EXPECT_EQ(scheduler.pendingRequests(), 1U);

    completions.shutdown();
    auto first_future = std::move(first.future);
    ASSERT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(first_future.get(), irt::Exception);
}

TEST(EngineSchedulerTest, RvalueSubmitStealsUniqueOwnedImageAndClonesSharedOrSubmatrix)
{
    auto config           = makeSchedulerConfig();
    config.queue_capacity = 4;
    config.queue_policy   = irt::engine::QueuePolicy::Reject;

    irt::engine::priv::StageQueue         prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder    completions(metrics);
    auto                                  state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler    scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 4);
    scheduler.start();

    // 1. Unique-owner cv::Mat moved in -> zero-copy steal (same buffer address, source becomes empty).
    {
        cv::Mat        unique_image(4, 4, CV_8UC3, cv::Scalar(11, 22, 33));
        const uint8_t *original_ptr = unique_image.data;
        auto           submitted    = scheduler.submit(std::move(unique_image), {}, {});
        EXPECT_TRUE(unique_image.empty());

        const auto batch = prepare_queue.waitPop();
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->requests.size(), 1U);
        EXPECT_EQ(batch->requests.front()->image.data, original_ptr);
        (void)metrics.finishBatch(batch);
        scheduler.notifyBatchFinished();
        (void)submitted;
    }

    // 2. Shared refcount cv::Mat moved in -> safe fallback clone (caller's alias stays isolated).
    {
        cv::Mat        owner(4, 4, CV_8UC3, cv::Scalar(44, 55, 66));
        cv::Mat        alias        = owner;
        const uint8_t *original_ptr = owner.data;
        auto           submitted    = scheduler.submit(std::move(alias), {}, {});
        owner.setTo(cv::Scalar(0, 0, 0));

        const auto batch = prepare_queue.waitPop();
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->requests.size(), 1U);
        EXPECT_NE(batch->requests.front()->image.data, original_ptr);
        EXPECT_EQ(batch->requests.front()->image.at<cv::Vec3b>(0, 0), cv::Vec3b(44, 55, 66));
        (void)metrics.finishBatch(batch);
        scheduler.notifyBatchFinished();
        (void)submitted;
    }

    // 3. ROI submatrix moved in -> safe fallback clone (detached from parent matrix).
    {
        cv::Mat        parent(8, 8, CV_8UC3, cv::Scalar(77, 88, 99));
        cv::Mat        roi          = parent(cv::Rect(1, 1, 4, 4));
        const uint8_t *original_ptr = roi.data;
        auto           submitted    = scheduler.submit(std::move(roi), {}, {});

        const auto batch = prepare_queue.waitPop();
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->requests.size(), 1U);
        EXPECT_NE(batch->requests.front()->image.data, original_ptr);
        EXPECT_FALSE(batch->requests.front()->image.isSubmatrix());
        EXPECT_EQ(batch->requests.front()->image.at<cv::Vec3b>(0, 0), cv::Vec3b(77, 88, 99));
        (void)metrics.finishBatch(batch);
        scheduler.notifyBatchFinished();
        (void)submitted;
    }

    state = irt::engine::EngineState::Draining;
    scheduler.notifyStateChanged();
    scheduler.stop();
    completions.shutdown();
}

TEST(EngineSchedulerTest, RejectedRvalueSubmitLeavesCallerImageIntact)
{
    auto config           = makeSchedulerConfig();
    config.queue_capacity = 1;
    config.queue_policy   = irt::engine::QueuePolicy::Reject;

    irt::engine::priv::StageQueue         prepare_queue;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder    completions(metrics);
    auto                                  state = irt::engine::EngineState::Running;
    irt::engine::priv::EngineScheduler    scheduler(
        config, [&state] { return state; }, prepare_queue, completions, metrics, 1);

    cv::Mat first_image(2, 2, CV_8UC3, cv::Scalar(1, 2, 3));
    auto    first = scheduler.submit(std::move(first_image), {}, {});

    cv::Mat        second_image(2, 2, CV_8UC3, cv::Scalar(9, 8, 7));
    const uint8_t *second_ptr = second_image.data;
    EXPECT_THROW((void)scheduler.submit(std::move(second_image), {}, {}), irt::Exception);
    EXPECT_FALSE(second_image.empty());
    EXPECT_EQ(second_image.data, second_ptr);

    completions.shutdown();
    auto first_future = std::move(first.future);
    ASSERT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(first_future.get(), irt::Exception);
}

} // namespace
