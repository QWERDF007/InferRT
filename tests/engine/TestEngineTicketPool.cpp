#include "../../src/engine/priv/EngineTicketPool.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <thread>

namespace {

std::shared_ptr<const irt::engine::PipelinePlan> makeDeviceOnlyPlan()
{
    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::PipelineBuilder builder;
    builder.addTensor("input", {irt::engine::TensorDataType::F32,
                                 irt::engine::TensorLayout::NCHW,
                                 irt::engine::MemoryKind::DEVICE,
                                 2,
                                 2,
                                 3})
        .setModelInput("input");
    return builder.build(std::move(registry));
}

irt::engine::EngineConfig makePoolConfig()
{
    irt::engine::EngineConfig config;
    config.max_batch_size         = 1;
    config.execution_slots        = 1;
    config.cpu_preprocess_workers = 0;
    config.cpu_postprocess_workers = 0;
    config.pinned_input_tickets   = 1;
    config.pinned_output_tickets  = 1;
    return config;
}

TEST(EngineTicketPoolTest, AbortUnblocksWaitersAndTracksBorrowedTickets)
{
    irt::engine::priv::TicketPool pool(makePoolConfig(), makeDeviceOnlyPlan(), {});

    const auto initial = pool.snapshot();
    EXPECT_EQ(initial.input_count, 1U);
    EXPECT_EQ(initial.output_count, 1U);
    EXPECT_EQ(initial.input_in_use, 0U);
    EXPECT_EQ(initial.output_in_use, 0U);

    auto *input = pool.acquireInput();
    ASSERT_NE(input, nullptr);
    EXPECT_EQ(pool.snapshot().input_in_use, 1U);

    irt::engine::priv::InputTicket *aborted = nullptr;
    std::thread waiter([&] { aborted = pool.acquireInput(); });
    pool.abort();
    waiter.join();

    EXPECT_EQ(aborted, nullptr);
    pool.releaseInput(input);
    EXPECT_EQ(pool.snapshot().input_in_use, 0U);
    EXPECT_TRUE(pool.snapshot().aborting);
}

TEST(EngineTicketPoolTest, AbortWakesBothExhaustedQueuesAndRefusesReturnedTickets)
{
    auto plan = makeDeviceOnlyPlan();
    for (int attempt = 0; attempt < 100; ++attempt)
    {
        irt::engine::priv::TicketPool pool(makePoolConfig(), plan, {48U}, false);
        auto *input = pool.acquireInput();
        auto *output = pool.acquireOutput();
        ASSERT_NE(input, nullptr);
        ASSERT_NE(output, nullptr);
        std::thread input_waiter([&] { EXPECT_EQ(pool.acquireInput(), nullptr); });
        std::thread output_waiter([&] { EXPECT_EQ(pool.acquireOutput(), nullptr); });
        pool.abort();
        input_waiter.join();
        output_waiter.join();
        pool.releaseInput(input);
        pool.releaseOutput(output);
        EXPECT_EQ(pool.acquireInput(), nullptr);
        EXPECT_EQ(pool.acquireOutput(), nullptr);
    }
}

TEST(EngineTicketPoolTest, SkipsPinnedAllocationForZeroHostCapacityModelOutputs)
{
    auto config                   = makePoolConfig();
    config.pinned_input_tickets   = 1;
    config.pinned_output_tickets  = 2;

    irt::engine::priv::TicketPool pool(config, makeDeviceOnlyPlan(), {0U, 48U});
    EXPECT_EQ(pool.capacityBytes(), 96U);

    auto *output = pool.acquireOutput();
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->model_outputs.size(), 2U);
    EXPECT_EQ(output->model_outputs[0].capacity(), 0U);
    EXPECT_GE(output->model_outputs[1].capacity(), 48U);
    pool.releaseOutput(output);
}

TEST(EngineTicketPoolTest, SupportsNonPinnedHostMemoryAndCustomInputBatchCapacity)
{
    auto registry = std::make_shared<irt::engine::OperatorRegistry>();
    irt::engine::PipelineBuilder builder;
    builder.addTensor("input", {irt::engine::TensorDataType::F32,
                                irt::engine::TensorLayout::NCHW,
                                irt::engine::MemoryKind::HOST,
                                2,
                                2,
                                3})
        .setModelInput("input");
    const auto plan = builder.build(std::move(registry));

    auto config                   = makePoolConfig();
    config.max_batch_size         = 1;
    config.pinned_input_tickets   = 1;
    config.pinned_output_tickets  = 1;

    // Input capacity expanded to 3 (e.g., static batch padding), ordinary heap memory (no CUDA pinned alloc).
    irt::engine::priv::TicketPool pool(config, plan, {144U}, /*use_pinned_memory=*/false, /*input_batch_capacity=*/3);
    EXPECT_EQ(pool.capacityBytes(), 3U * 48U + 144U);

    auto *input = pool.acquireInput();
    ASSERT_NE(input, nullptr);
    EXPECT_FALSE(input->buffers.at("input").isPinned());
    EXPECT_EQ(input->tensors.at("input").capacity_batch, 3);
    EXPECT_NE(input->tensors.at("input").dataForRequest(2), nullptr);
    pool.releaseInput(input);

    auto *output = pool.acquireOutput();
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->model_outputs.size(), 1U);
    EXPECT_FALSE(output->model_outputs[0].isPinned());
    EXPECT_GE(output->model_outputs[0].capacity(), 144U);
    pool.releaseOutput(output);
}

} // namespace
