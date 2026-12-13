#include "../../src/engine/priv/EngineCompletionOrder.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>

namespace {

irt::engine::priv::RequestPtr makeRequest(const char *source, const uint64_t id)
{
    auto request                  = std::make_shared<irt::engine::priv::Request>();
    request->id                   = id;
    request->source_id            = source;
    request->preserve_source_order = true;
    return request;
}

TEST(EngineCompletionOrderTest, BlockedSourceRetainsOnlyUndeliveredPromises)
{
    using namespace irt::engine::priv;
    EngineMetricsFault metrics(4);
    CompletionOrder completions(metrics);
    auto first = makeRequest("camera", 1);
    completions.registerRequest(first);
    for (uint64_t id = 2; id < 4098; ++id)
    {
        auto dropped = makeRequest("camera", id);
        dropped->preserve_source_order = false;
        auto future = dropped->promise.get_future();
        completions.registerRequest(dropped);
        completions.completeFailure(dropped, nullptr, FailureKind::Dropped);
        ASSERT_EQ(future.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    }
    auto ordered = makeRequest("camera", 4098);
    auto result = ordered->promise.get_future();
    std::weak_ptr<Request> retained = ordered;
    completions.registerRequest(ordered);
    completions.completeFailure(ordered, nullptr, FailureKind::Dropped);
    ordered.reset();
    EXPECT_TRUE(retained.expired());
    EXPECT_EQ(result.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    auto tail = makeRequest("camera", 4099);
    auto last = tail->promise.get_future();
    completions.registerRequest(tail);
    completions.completeSuccess(tail, {});
    completions.completeSuccess(first, {});
    EXPECT_THROW(result.get(), irt::Exception);
    EXPECT_EQ(last.get().source_sequence, 4098U);
    EXPECT_EQ(metrics.snapshot().dropped_requests, 4097U);
}

TEST(EngineCompletionOrderTest, OrderedSuccessExpiresBeforeDelivery)
{
    using namespace std::chrono_literals;
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder completions(metrics);
    auto first = makeRequest("camera", 1);
    auto second = makeRequest("camera", 2);
    auto result = second->promise.get_future();
    completions.registerRequest(first);
    completions.registerRequest(second);
    second->deadline = std::chrono::steady_clock::now() + 20ms;
    completions.completeSuccess(second, {});
    EXPECT_EQ(result.wait_until(second->deadline), std::future_status::timeout);
    completions.completeSuccess(first, {});
    EXPECT_THROW(result.get(), irt::Exception);
    EXPECT_EQ(metrics.snapshot().completed_requests, 1U);
    EXPECT_EQ(metrics.snapshot().timed_out_requests, 1U);
}

TEST(EngineCompletionOrderTest, DeliversSameSourceRequestsInSubmissionOrder)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto first  = makeRequest("camera", 1);
    auto second = makeRequest("camera", 2);
    auto first_future  = first->promise.get_future();
    auto second_future = second->promise.get_future();

    completions.registerRequest(first);
    completions.registerRequest(second);
    ASSERT_EQ(first->source_sequence, 0U);
    ASSERT_EQ(second->source_sequence, 1U);

    irt::engine::InferenceResult second_result;
    second_result.outputs["value"] = {2.0F};
    completions.completeSuccess(second, std::move(second_result));
    EXPECT_EQ(second_future.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);

    irt::engine::InferenceResult first_result;
    first_result.outputs["value"] = {1.0F};
    completions.completeSuccess(first, std::move(first_result));

    ASSERT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    ASSERT_EQ(second_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(first_future.get().outputs.at("value").front(), 1.0F);
    EXPECT_EQ(second_future.get().outputs.at("value").front(), 2.0F);
}

TEST(EngineCompletionOrderTest, DuplicateCompletionIsIgnoredAndCancellationIsTerminal)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto request = makeRequest("default", 3);
    auto future  = request->promise.get_future();
    completions.registerRequest(request);

    EXPECT_TRUE(completions.cancel(request->id));
    EXPECT_FALSE(completions.cancel(request->id));
    completions.completeSuccess(request, {});
    ASSERT_EQ(future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(future.get(), irt::Exception);
    EXPECT_EQ(metrics.snapshot().cancelled_requests, 1U);
}

TEST(EngineCompletionOrderTest, CancellationOwnsRequestWhileRemovingItFromActiveSet)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto request = makeRequest("default", 4);
    auto future  = request->promise.get_future();
    completions.registerRequest(request);

    const auto request_id = request->id;
    request.reset();

    EXPECT_TRUE(completions.cancel(request_id));
    ASSERT_EQ(future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(future.get(), irt::Exception);
    EXPECT_EQ(completions.activeCount(), 0U);
    EXPECT_EQ(metrics.snapshot().cancelled_requests, 1U);
}

TEST(EngineCompletionOrderTest, NullFailureStillCompletesWithKindSpecificError)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto request = makeRequest("default", 5);
    auto future  = request->promise.get_future();
    completions.registerRequest(request);

    completions.completeFailure(request, nullptr, irt::engine::priv::FailureKind::Failed);

    ASSERT_EQ(future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    try
    {
        (void)future.get();
        FAIL() << "A failed request must complete with an exception";
    }
    catch (const irt::Exception &error)
    {
        EXPECT_EQ(error.code(), irt::Status::INVALID_OPERATION);
        EXPECT_NE(std::string(error.msg()).find("engine failed"), std::string::npos);
    }
}

TEST(EngineCompletionOrderTest, DuplicateRequestIdDoesNotConsumeSourceSequence)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto first     = makeRequest("camera", 6);
    auto duplicate = makeRequest("camera", 6);
    auto next      = makeRequest("camera", 7);
    auto first_future = first->promise.get_future();
    auto next_future  = next->promise.get_future();

    completions.registerRequest(first);
    EXPECT_THROW(completions.registerRequest(duplicate), irt::Exception);
    completions.registerRequest(next);

    EXPECT_EQ(first->source_sequence, 0U);
    EXPECT_EQ(next->source_sequence, 1U);

    completions.shutdown();
    EXPECT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(next_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
}

TEST(EngineCompletionOrderTest, ShutdownFulfillsPendingAndActiveSourceCompletions)
{
    irt::engine::priv::EngineMetricsFault metrics(4);
    irt::engine::priv::CompletionOrder  completions(metrics);
    auto first  = makeRequest("camera", 8);
    auto second = makeRequest("camera", 9);
    auto first_future  = first->promise.get_future();
    auto second_future = second->promise.get_future();

    completions.registerRequest(first);
    completions.registerRequest(second);

    irt::engine::InferenceResult second_result;
    second_result.outputs["value"] = {2.0F};
    completions.completeSuccess(second, std::move(second_result));
    EXPECT_EQ(second_future.wait_for(std::chrono::milliseconds(0)), std::future_status::timeout);

    completions.shutdown();

    ASSERT_EQ(first_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    ASSERT_EQ(second_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW(first_future.get(), irt::Exception);
    EXPECT_EQ(second_future.get().outputs.at("value").front(), 2.0F);
    EXPECT_EQ(completions.trackedSourceCount(), 0U);
}

TEST(EngineCompletionOrderTest, BoundsIdleSourceStateWithLruEviction)
{
    irt::engine::priv::EngineMetricsFault metrics(8);
    irt::engine::priv::CompletionOrder    completions(metrics, /*max_idle_sources=*/2);

    auto complete_one = [&](const char *source, const uint64_t id)
    {
        auto req    = makeRequest(source, id);
        auto future = req->promise.get_future();
        completions.registerRequest(req);
        const uint64_t seq = req->source_sequence;
        completions.completeSuccess(req, {});
        EXPECT_EQ(future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
        (void)future.get();
        return seq;
    };

    // Keep one active source in-flight to verify active sources are never evicted.
    auto active_req    = makeRequest("active-camera", 1);
    auto active_future = active_req->promise.get_future();
    completions.registerRequest(active_req);

    EXPECT_EQ(complete_one("src-a", 2), 0U);
    EXPECT_EQ(complete_one("src-b", 3), 0U);
    EXPECT_EQ(complete_one("src-c", 4), 0U);
    EXPECT_EQ(complete_one("src-d", 5), 0U);

    // 1 active source + at most 2 idle sources ("src-c", "src-d").
    EXPECT_EQ(completions.trackedSourceCount(), 3U);

    // Recent idle source retains its sequence continuity.
    EXPECT_EQ(complete_one("src-d", 6), 1U);
    // Evicted source starts cleanly at 0 when reused.
    EXPECT_EQ(complete_one("src-a", 7), 0U);
    EXPECT_EQ(completions.trackedSourceCount(), 3U);

    completions.completeSuccess(active_req, {});
    ASSERT_EQ(active_future.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_EQ(active_future.get().source_sequence, 0U);
    // Now all sources are idle, so total tracked sources is capped at max_idle_sources (2).
    EXPECT_EQ(completions.trackedSourceCount(), 2U);
}

} // namespace
