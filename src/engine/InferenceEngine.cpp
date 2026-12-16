#include "priv/EngineCompletionOrder.hpp"
#include "priv/EngineMetricsFault.hpp"
#include "priv/EngineScheduler.hpp"
#include "priv/EngineSlot.hpp"
#include "priv/EngineSlotExecutor.hpp"
#include "priv/EngineStageWorkers.hpp"
#include "priv/EngineTicketPool.hpp"
#include "priv/EngineTestHooks.hpp"
#include "priv/EngineTypes.hpp"
#include "priv/EngineRuntimePlan.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/engine/InferenceEngine.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace irt::engine {
using namespace priv;

namespace {

const char *startFaultPointName(const priv::StartFaultPoint point) noexcept
{
    switch (point)
    {
    case priv::StartFaultPoint::RuntimePlan:
        return "runtime plan";
    case priv::StartFaultPoint::Slot:
        return "slot";
    case priv::StartFaultPoint::TicketPool:
        return "ticket pool";
    case priv::StartFaultPoint::PrepareWorker:
        return "prepare worker";
    case priv::StartFaultPoint::PostprocessWorker:
        return "postprocess worker";
    case priv::StartFaultPoint::GpuDispatcher:
        return "GPU dispatcher";
    case priv::StartFaultPoint::CompletionWorkers:
        return "completion worker";
    case priv::StartFaultPoint::Scheduler:
        return "scheduler";
    case priv::StartFaultPoint::None:
        break;
    }
    return "unknown";
}

void maybeInjectStartResourceFault(const priv::EngineTestOptions &options,
                                   const priv::StartFaultPoint point, const size_t index)
{
    if (options.start_fault_point == point && options.start_fault_index == index)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL,
                             "Injected start resource creation failure at %s index %zu",
                             startFaultPointName(point), index);
    }
}

// A batch can be sent to any slot. Ticket indices follow the first plan's
// names, while executeSession binds named buffers in the backend's own order.
void validatePeerPorts(const std::vector<TensorInfo> &expected, const std::vector<TensorInfo> &actual,
                       const TensorIOMode mode)
{
    const char *kind = mode == TensorIOMode::Input ? "input" : "output";
    std::unordered_map<std::string, const TensorInfo *> ports;
    for (const auto &port : actual)
    {
        if (port.name.empty() || port.mode != mode || !ports.emplace(port.name, &port).second)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid or duplicate %s port: %s", kind, port.name.c_str());
    }
    if (ports.size() != expected.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Execution plans disagree on %s count", kind);
    for (const auto &port : expected)
    {
        const auto it = ports.find(port.name);
        if (it == ports.end())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing %s port: %s", kind, port.name.c_str());
        const auto &desc = it->second->desc;
        if (desc.data_type != port.desc.data_type || desc.layout != port.desc.layout
            || desc.memory_kind != port.desc.memory_kind || desc.shape != port.desc.shape)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Incompatible %s port: %s", kind, port.name.c_str());
    }
}

} // namespace

class InferenceEngine::Impl
{
public:
    struct SubmittedRequest
    {
        uint64_t                     id{0};
        std::future<InferenceResult> future;
    };

    Impl(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline)
        : config_(std::move(config))
        , pipeline_(std::move(pipeline))
        , metrics_fault_(config_.fault_history_capacity)
        , completion_order_(metrics_fault_)
        , test_options_(priv::GetEngineTestOptions())
    {
        if (!pipeline_)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "InferenceEngine requires a PipelinePlan");
        }
    }

    Impl(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
         std::shared_ptr<irt::IExecutionPlan> execution_plan)
        : Impl(std::move(config), std::move(pipeline))
    {
        if (!execution_plan)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "InferenceEngine requires a non-null IExecutionPlan");
        }
        injected_single_plan_ = std::move(execution_plan);
    }

    Impl(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
         std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> execution_plans)
        : Impl(std::move(config), std::move(pipeline))
    {
        if (execution_plans.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "InferenceEngine requires a non-empty map of IExecutionPlan");
        }
        for (const auto &[device_id, plan] : execution_plans)
        {
            if (device_id < 0 || !plan)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Injected execution plans must use non-negative device ids and non-null plans");
            }
        }
        injected_plans_ = std::move(execution_plans);
    }

    ~Impl()
    {
        shutdown();
    }

    void             start();
    SubmittedRequest submit(ExternalInputs inputs, RequestOptions options);
    EngineScheduler &runningScheduler(std::optional<int> *single_device = nullptr) const;
    SubmittedRequest submit(const cv::Mat &image, TensorInputMap inputs, RequestOptions options);
    SubmittedRequest submit(cv::Mat &&image, TensorInputMap inputs, RequestOptions options);
    InferenceResult  infer(const cv::Mat &image, std::chrono::milliseconds timeout);
    bool             cancel(uint64_t request_id);
    void             shutdown();

    [[nodiscard]] size_t                   pendingRequests() const;
    [[nodiscard]] EngineMetricsSnapshot    metrics() const;
    [[nodiscard]] EngineState              state() const noexcept;
    [[nodiscard]] const EngineConfig      &config() const noexcept;
    [[nodiscard]] std::vector<FaultRecord> faults() const;

private:
    struct StartResources;
    struct WorkerResources
    {
        EngineStageWorkers *stage_workers{nullptr};
        EngineScheduler    *scheduler{nullptr};
        TicketPool         *ticket_pool{nullptr};
        SlotExecutor       *slot_executor{nullptr};
    };

    void stopWorkersAndJoin(WorkerResources resources, bool abort_pools);
    void               transitionFailed();
    [[nodiscard]] bool isFailed() const;
    void               recordFault(FaultStage stage, int device_id, const RequestPtr &request, std::exception_ptr error,
                                   bool fatal = false);

    EngineConfig                                                        config_;
    std::shared_ptr<const PipelinePlan>                                 pipeline_;
    std::shared_ptr<irt::IExecutionPlan>                                injected_single_plan_;
    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>>       injected_plans_;
    EngineMetricsFault                                                  metrics_fault_;
    CompletionOrder                                                       completion_order_;
    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> runtime_plans_;
    int                                                                 fixed_batch_size_{0};
    size_t                                                              max_inflight_batches_{0};

    mutable std::mutex                                                     shutdown_mutex_;
    mutable std::mutex                                                     mutex_;
    std::unique_ptr<EngineScheduler>                                      scheduler_;
    std::unique_ptr<SlotExecutor>                                        slot_executor_;
    std::unique_ptr<EngineStageWorkers>                                  stage_workers_;
    size_t                                                                 session_device_memory_bytes_{0};
    size_t                                                                 device_arena_bytes_{0};
    std::unordered_map<int, size_t>                                        device_arena_bytes_by_device_;
    size_t                                                                 pinned_memory_capacity_bytes_{0};
    EngineState                                                            state_{EngineState::Created};

    StageQueue              prepare_queue_;
    StageQueue              gpu_queue_;
    StageQueue              postprocess_queue_;

    std::unique_ptr<TicketPool>                ticket_pool_;
    priv::EngineTestOptions                    test_options_{};
};

struct InferenceEngine::Impl::StartResources
{
    Impl                                                                &impl;
    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> runtime_plans;
    std::vector<std::unique_ptr<Slot>>                                  slots;
    std::unique_ptr<TicketPool>                                         ticket_pool;
    std::unique_ptr<EngineStageWorkers>                                 stage_workers;
    std::unique_ptr<SlotExecutor>                                      slot_executor;
    std::unique_ptr<EngineScheduler>                                    scheduler;
    size_t                                                              session_device_memory_bytes{0};
    size_t                                                              device_arena_bytes{0};
    std::unordered_map<int, size_t>                                     device_arena_bytes_by_device;
    size_t                                                              pinned_memory_capacity_bytes{0};
    int                                                                 fixed_batch_size{0};
    size_t                                                              max_inflight_batches{0};
    bool                                                                committed{false};

    explicit StartResources(Impl &engine_impl) : impl(engine_impl) {}

    ~StartResources()
    {
        if (!committed)
        {
            impl.stopWorkersAndJoin(
                {stage_workers.get(), scheduler.get(), ticket_pool.get(), slot_executor.get()},
                true);

            stage_workers.reset();
            slot_executor.reset();
            ticket_pool.reset();
            runtime_plans.clear();
            device_arena_bytes_by_device.clear();
        }
    }

    void commit()
    {
        committed                          = true;
        impl.runtime_plans_                = std::move(runtime_plans);
        impl.ticket_pool_                  = std::move(ticket_pool);
        impl.stage_workers_                = std::move(stage_workers);
        impl.scheduler_                    = std::move(scheduler);
        impl.slot_executor_                = std::move(slot_executor);
        impl.session_device_memory_bytes_  = session_device_memory_bytes;
        impl.device_arena_bytes_           = device_arena_bytes;
        impl.device_arena_bytes_by_device_ = std::move(device_arena_bytes_by_device);
        impl.pinned_memory_capacity_bytes_ = pinned_memory_capacity_bytes;
        impl.fixed_batch_size_             = fixed_batch_size;
        impl.max_inflight_batches_         = max_inflight_batches;
    }
};

void InferenceEngine::Impl::start()
{
    std::unique_lock shutdown_lock(shutdown_mutex_);
    {
        std::lock_guard lock(mutex_);
        if (state_ == EngineState::Running || state_ == EngineState::Starting || state_ == EngineState::Draining)
        {
            return;
        }
        if (state_ == EngineState::Failed || state_ == EngineState::Stopped)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION,
                                 "A stopped or failed InferenceEngine must be recreated");
        }
        state_ = EngineState::Starting;

        session_device_memory_bytes_ = 0;
        device_arena_bytes_ = 0;
        device_arena_bytes_by_device_.clear();
        pinned_memory_capacity_bytes_ = 0;
    }

    StartResources resources{*this};

    try
    {
        const bool has_injected = (injected_single_plan_ != nullptr) || !injected_plans_.empty();
        config_.validate(!has_injected);

        if (injected_plans_.empty() && config_.runtime.isCpu() &&
            std::any_of(config_.device_ids.begin(), config_.device_ids.end(), [](int id) { return id != 0; }))
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "CPU runtime uses device 0");
        std::vector<int> device_ids;
        if (injected_single_plan_)
        {
            if (config_.device_ids.size() > 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Multiple device_ids require per-device execution plans map");
            }
            const int target_id = !config_.device_ids.empty()
                                    ? config_.device_ids.front()
                                    : config_.resolvedDeviceId();
            device_ids.push_back(target_id);
            maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::RuntimePlan, 0);
            resources.runtime_plans.emplace(target_id, injected_single_plan_);
        }
        else if (!injected_plans_.empty())
        {
            if (config_.device_ids.empty())
            {
                device_ids.reserve(injected_plans_.size());
                for (const auto &[device_id, _] : injected_plans_)
                {
                    device_ids.push_back(device_id);
                }
                std::sort(device_ids.begin(), device_ids.end());
            }
            else
            {
                device_ids = config_.device_ids;
            }
            for (const int device_id : device_ids)
            {
                const auto found = injected_plans_.find(device_id);
                if (found == injected_plans_.end())
                {
                    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                         "Injected execution plans missing configured device_id: %d", device_id);
                }
                if (!resources.runtime_plans.contains(device_id))
                {
                    maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::RuntimePlan,
                                                  resources.runtime_plans.size());
                    resources.runtime_plans.emplace(device_id, found->second);
                }
            }
        }
        else
        {
            device_ids = config_.device_ids;
            if (device_ids.empty())
            {
                device_ids.push_back(config_.resolvedDeviceId());
            }

            for (const int device_id : device_ids)
            {
                if (!resources.runtime_plans.contains(device_id))
                {
                    maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::RuntimePlan,
                                                  resources.runtime_plans.size());
                    resources.runtime_plans.emplace(
                        device_id, priv::CreateEngineRuntimePlan(config_, device_id, pipeline_.get()));
                }
            }
        }
        if (test_options_.start_fault_stage == 1)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 1 (runtime plans)");
        }

        const auto &reference = *resources.runtime_plans.at(device_ids.front());
        const auto reference_inputs = reference.inputs();
        const auto outputs    = reference.outputs();
        resources.fixed_batch_size = reference.capabilities().fixed_batch_size;
        for (const int device_id : device_ids)
        {
            const auto &plan = *resources.runtime_plans.at(device_id);
            if (has_injected) validateRuntimePlanContract(plan, config_, PlanSource::Injected);
            validatePeerPorts(reference_inputs, plan.inputs(), TensorIOMode::Input);
            validatePeerPorts(outputs, plan.outputs(), TensorIOMode::Output);
            if (plan.capabilities().fixed_batch_size != resources.fixed_batch_size)
            {
                throw irt::Exception(irt::Status::ERROR_INTERNAL,
                                     "Execution runtime plans disagree on fixed batch size");
            }
        }
        if (resources.fixed_batch_size > 0 && config_.max_batch_size > resources.fixed_batch_size)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Configured max batch %d exceeds fixed runtime batch %d", config_.max_batch_size,
                                 resources.fixed_batch_size);
        }

        std::unordered_map<int, size_t> activation_by_device;
        for (size_t i = 0; i < config_.execution_slots; ++i)
        {
            const int id = device_ids[i % device_ids.size()];
            const auto &plan = resources.runtime_plans.at(id);
            const auto bytes = plan->capabilities().session_device_memory_bytes;
            if (!bytes && config_.device_memory_limit_bytes != 0)
            {
                const auto inputs = plan->inputs();
                if (!inputs.empty() && inputs.front().desc.memory_kind == MemoryKind::DEVICE)
                    throw irt::Exception(irt::Status::INVALID_OPERATION, "Device memory budget requires a session workspace estimate on device %d", id);
            }
            auto &reserved = activation_by_device[id];
            reserved = irt::checkedSizeAdd(reserved, bytes.value_or(0), "Session activation memory");
            validateDeviceMemoryBudget(config_.device_memory_limit_bytes, reserved, 0);
        }
        for (const auto &[id, reserved] : activation_by_device)
            resources.session_device_memory_bytes = irt::checkedSizeAdd(resources.session_device_memory_bytes, reserved, "Aggregate session memory");
        resources.slots.reserve(config_.execution_slots);
        for (size_t index = 0; index < config_.execution_slots; ++index)
        {
            const int device_id = device_ids[index % device_ids.size()];
            auto      slot      = std::make_unique<Slot>(device_id);
            slot->runtime_plan  = resources.runtime_plans.at(device_id);
            slot->output_infos  = outputs;
            priv::initializeEngineSlot(*slot, config_, pipeline_, resources.fixed_batch_size,
                                       resources.device_arena_bytes, resources.device_arena_bytes_by_device, activation_by_device.at(device_id));
            maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::Slot, index);
            resources.slots.push_back(std::move(slot));
        }
        const auto domain = resources.slots.front()->execution_domain;
        for (const auto &slot : resources.slots)
        {
            if (slot->output_capacity_bytes != resources.slots.front()->output_capacity_bytes)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Execution slots disagree on resolved output capacities");
            if (slot->execution_domain != domain)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Execution slots cannot mix Host and Device execution plans");
            }
        }
        if (test_options_.start_fault_stage == 2)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 2 (slots)");
        }

        maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::TicketPool, 0);
        const bool use_pinned_memory    = resources.slots.front()->uses_cuda;
        const int  input_batch_capacity = (domain == ExecutionDomain::Host)
                                            ? resources.slots.front()->capacity_batch
                                            : config_.max_batch_size;
        resources.ticket_pool = std::make_unique<TicketPool>(
            config_, pipeline_, resources.slots.front()->output_host_capacity_bytes, use_pinned_memory,
            input_batch_capacity);
        resources.pinned_memory_capacity_bytes = use_pinned_memory ? resources.ticket_pool->capacityBytes() : 0U;
        resources.max_inflight_batches
            = config_.execution_slots + config_.cpu_preprocess_workers + config_.cpu_postprocess_workers;
        resources.stage_workers = std::make_unique<EngineStageWorkers>(
            config_, pipeline_, prepare_queue_, gpu_queue_, postprocess_queue_, *resources.ticket_pool,
            completion_order_, metrics_fault_, resources.fixed_batch_size, test_options_,
            [this] { return isFailed(); },
            [this](const FaultStage stage, const int device_id, const RequestPtr &request,
                   const std::exception_ptr error, const bool fatal) {
                recordFault(stage, device_id, request, error, fatal);
            },
            [this] {
                if (scheduler_)
                {
                    scheduler_->notifyBatchFinished();
                }
            });
        auto *stage_workers = resources.stage_workers.get();
        resources.slot_executor = std::make_unique<SlotExecutor>(
            *pipeline_, gpu_queue_, postprocess_queue_, *resources.ticket_pool, std::move(resources.slots), test_options_,
            [this] { return isFailed(); },
            [stage_workers](const BatchPtr &batch, const std::exception_ptr error)
            { stage_workers->failBatch(batch, error); },
            [this](const FaultStage stage, const int device_id, const RequestPtr &request,
                   const std::exception_ptr error, const bool fatal) {
                recordFault(stage, device_id, request, error, fatal);
            },
            [this] { transitionFailed(); },
            [stage_workers](const BatchPtr &batch) { stage_workers->finishBatch(batch); });
        if (test_options_.start_fault_stage == 3)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 3 (tickets)");
        }

        resources.stage_workers->startPrepare(
            config_.cpu_preprocess_workers,
            [this](const size_t index)
            { maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::PrepareWorker, index); });
        if (test_options_.start_fault_stage == 4)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 4 (prepare workers)");
        }

        resources.stage_workers->startPostprocess(
            config_.cpu_postprocess_workers,
            [this](const size_t index)
            { maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::PostprocessWorker, index); });
        if (test_options_.start_fault_stage == 5)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 5 (postprocess workers)");
        }

        maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::GpuDispatcher, 0);
        resources.slot_executor->startDispatcher();
        if (test_options_.start_fault_stage == 6)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 6 (gpu dispatcher)");
        }

        resources.slot_executor->startCompletionWorkers([this](size_t index)
            { maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::CompletionWorkers, index); });
        if (test_options_.start_fault_stage == 7)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 7 (completion worker)");
        }

        maybeInjectStartResourceFault(test_options_, priv::StartFaultPoint::Scheduler, 0);
        resources.scheduler = std::make_unique<EngineScheduler>(
            config_, [this] { return state(); }, prepare_queue_, completion_order_, metrics_fault_,
            resources.max_inflight_batches);
        resources.scheduler->start();
        if (test_options_.start_fault_stage == 8)
        {
            throw irt::Exception(irt::Status::ERROR_INTERNAL, "Injected start failure at step 8 (scheduler)");
        }

        resources.commit();

        {
            std::lock_guard lock(mutex_);
            state_ = EngineState::Running;
        }
        scheduler_->notifyStateChanged();
    }
    catch (...)
    {
        const auto error = std::current_exception();
        recordFault(FaultStage::Start, -1, nullptr, error, true);
        {
            std::lock_guard lock(mutex_);
            state_ = EngineState::Failed;
        }
        if (resources.scheduler)
        {
            resources.scheduler->notifyStateChanged();
        }
        throw;
    }
}

EngineScheduler &InferenceEngine::Impl::runningScheduler(std::optional<int> *single_device) const
{
    std::lock_guard lifecycle_lock(shutdown_mutex_);
    std::lock_guard state_lock(mutex_);
    if (state_ != EngineState::Running || !scheduler_)
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Inference engine is not accepting requests");
    if (single_device && runtime_plans_.size() == 1) *single_device = runtime_plans_.begin()->first;
    return *scheduler_;  // Scheduler stays owned by Impl after shutdown.
}

InferenceEngine::Impl::SubmittedRequest InferenceEngine::Impl::submit(ExternalInputs inputs, RequestOptions options)
{
    std::optional<int> single_device;
    auto &scheduler = runningScheduler(&single_device);
    if (inputs.empty() || inputs.size() != pipeline_->modelInputs().size())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Supply every bound model input");
    for (const auto &binding : pipeline_->modelInputs())
    {
        const auto it = inputs.find(binding.tensor_name);
        if (it == inputs.end())
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Missing external input: %s", binding.tensor_name.c_str());
        const auto &input = it->second;
        const auto &view = input.view;
        const auto &expected = pipeline_->tensors().at(binding.tensor_name);
        const bool device = view.desc.memory_kind == MemoryKind::DEVICE;
        if (!input.owner || !view.data || expected.memory_kind != MemoryKind::DEVICE ||
            (!device && view.desc.memory_kind != MemoryKind::PINNED_HOST) || (device && single_device != input.device_id) ||
            view.desc.data_type != expected.data_type || view.desc.shape != expected.shape ||
            view.desc.layout != expected.layout || view.capacity_batch != 1 ||
            view.bytes_per_request != expected.byteSize() || (view.capacity_bytes != 0 && view.capacity_bytes < view.bytes_per_request))
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid external input: %s", binding.tensor_name.c_str());
    }
    if (!pipeline_->acceptsPreparedInputs())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Postprocessing depends on a preprocessing tensor");
    auto submitted = scheduler.submit(std::move(inputs), std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

InferenceEngine::Impl::SubmittedRequest InferenceEngine::Impl::submit(const cv::Mat &image, TensorInputMap inputs,
                                                                      RequestOptions options)
{
    auto submitted = runningScheduler().submit(image, std::move(inputs), std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

InferenceEngine::Impl::SubmittedRequest InferenceEngine::Impl::submit(cv::Mat &&image, TensorInputMap inputs,
                                                                      RequestOptions options)
{
    auto submitted = runningScheduler().submit(std::move(image), std::move(inputs), std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

InferenceResult InferenceEngine::Impl::infer(const cv::Mat &image, const std::chrono::milliseconds timeout)
{
    if (timeout < std::chrono::milliseconds::zero())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Request timeout must not be negative");
    }
    RequestOptions options;
    options.deadline = timeout > std::chrono::milliseconds::zero()
                         ? std::chrono::duration_cast<std::chrono::microseconds>(timeout)
                         : std::chrono::microseconds{1};
    auto submitted = submit(image, {}, std::move(options));
    auto future    = std::move(submitted.future);
    if (future.wait_for(timeout) != std::future_status::ready)
    {
        cancel(submitted.id);
        throw irt::Exception(irt::Status::NOT_READY, "Inference request timed out");
    }
    return future.get();
}

bool InferenceEngine::Impl::cancel(const uint64_t request_id)
{
    EngineScheduler *scheduler;
    {
        std::lock_guard lifecycle_lock(shutdown_mutex_);
        scheduler = scheduler_.get();
    }
    // Like submit(), let external input owners destruct outside lifecycle locks.
    return scheduler && scheduler->cancel(request_id);
}

void InferenceEngine::Impl::transitionFailed()
{
    {
        std::lock_guard lock(mutex_);
        if (state_ == EngineState::Running || state_ == EngineState::Draining)
        {
            state_ = EngineState::Failed;
        }
    }
    if (ticket_pool_)
    {
        ticket_pool_->abort();
    }
    if (scheduler_)
    {
        scheduler_->notifyStateChanged();
    }
    if (slot_executor_)
    {
        slot_executor_->notifyFailure();
    }
}

void InferenceEngine::Impl::recordFault(const FaultStage stage, const int device_id, const RequestPtr &request,
                                        const std::exception_ptr error, const bool fatal)
{
    metrics_fault_.recordFault(stage, device_id, request, error, fatal);
}

bool InferenceEngine::Impl::isFailed() const
{
    std::lock_guard lock(mutex_);
    return state_ == EngineState::Failed;
}

void InferenceEngine::Impl::stopWorkersAndJoin(const WorkerResources resources, const bool abort_pools)
{
    // First stop the scheduler.  It owns the request -> prepare queue handoff;
    // closing downstream queues before it exits can strand a newly formed batch.
    if (resources.scheduler)
    {
        resources.scheduler->stop();
    }

    // Once no more batches can be produced, drain each stage in pipeline order.
    if (resources.stage_workers)
    {
        resources.stage_workers->stopPrepare(abort_pools);
    }
    else if (abort_pools && resources.ticket_pool)
    {
        resources.ticket_pool->abort();
    }

    if (resources.slot_executor)
    {
        resources.slot_executor->stop();
    }

    if (resources.stage_workers)
    {
        resources.stage_workers->stopPostprocess();
    }
}

void InferenceEngine::Impl::shutdown()
{
    std::unique_lock shutdown_lock(shutdown_mutex_);
    {
        std::lock_guard lock(mutex_);
        if (state_ == EngineState::Stopped)
        {
            return;
        }
        if (state_ == EngineState::Created)
        {
            state_ = EngineState::Stopped;
            return;
        }
        if (state_ == EngineState::Running)
        {
            state_ = EngineState::Draining;
        }
    }

    bool abort_pools = false;
    {
        std::lock_guard lock(mutex_);
        abort_pools = state_ == EngineState::Failed;
    }
    stopWorkersAndJoin({stage_workers_.get(), scheduler_.get(), ticket_pool_.get(), slot_executor_.get()},
                       abort_pools);

    {
        std::lock_guard lock(mutex_);
        if (state_ != EngineState::Failed)
        {
            state_ = EngineState::Stopped;
        }

        metrics_fault_.clearInflightBatches();

        slot_executor_.reset();
        stage_workers_.reset();
        ticket_pool_.reset();
        runtime_plans_.clear();
        device_arena_bytes_by_device_.clear();
        session_device_memory_bytes_ = 0;
        device_arena_bytes_ = 0;
        pinned_memory_capacity_bytes_ = 0;

    }
    completion_order_.shutdown();
}

size_t InferenceEngine::Impl::pendingRequests() const
{
    std::lock_guard lifecycle_lock(shutdown_mutex_);
    return scheduler_ ? scheduler_->pendingRequests() : 0;
}

EngineMetricsSnapshot InferenceEngine::Impl::metrics() const
{
    // Executor and stage-worker ownership are published/cleared by start and
    // shutdown. Serialize the snapshot with those lifecycle transitions before
    // reading them, otherwise a concurrent metrics call could race with
    // destruction.
    std::unique_lock lifecycle_lock(shutdown_mutex_);
    const auto scheduler_snapshot = scheduler_ ? scheduler_->snapshot() : EngineScheduler::Snapshot{};
    const auto slot_snapshot      = slot_executor_ ? slot_executor_->snapshot() : SlotExecutor::Snapshot{};
    const auto stage_snapshot = stage_workers_ ? stage_workers_->snapshot() : EngineStageWorkers::Snapshot{};
    std::lock_guard state_lock(mutex_);
    const auto ticket_snapshot = ticket_pool_ ? ticket_pool_->snapshot() : TicketPool::Snapshot{};

    const auto prepare_queue_snapshot     = prepare_queue_.snapshot();
    const auto gpu_queue_snapshot         = gpu_queue_.snapshot();
    const auto postprocess_queue_snapshot = postprocess_queue_.snapshot();

    const size_t thread_count = stage_snapshot.prepare_worker_count + stage_snapshot.postprocess_worker_count
        + (slot_snapshot.dispatcher_joinable ? size_t{1} : size_t{0})
        + slot_snapshot.completion_workers
        + slot_snapshot.host_worker_count
        + (scheduler_snapshot.joinable ? size_t{1} : size_t{0});
    const size_t joinable_thread_count = stage_snapshot.joinable_prepare_workers
        + stage_snapshot.joinable_postprocess_workers
        + (slot_snapshot.dispatcher_joinable ? size_t{1} : size_t{0})
        + slot_snapshot.joinable_completion_workers
        + slot_snapshot.joinable_host_workers
        + (scheduler_snapshot.joinable ? size_t{1} : size_t{0});

    auto snapshot = metrics_fault_.snapshot();
    snapshot.queued_requests                = scheduler_snapshot.queued;
    snapshot.prepare_queue_high_watermark    = prepare_queue_snapshot.high_watermark;
    snapshot.gpu_queue_high_watermark        = gpu_queue_snapshot.high_watermark;
    snapshot.postprocess_queue_high_watermark = postprocess_queue_snapshot.high_watermark;
    snapshot.pinned_input_in_use             = ticket_snapshot.input_in_use;
    snapshot.pinned_input_high_watermark     = ticket_snapshot.input_high_watermark;
    snapshot.pinned_output_in_use            = ticket_snapshot.output_in_use;
    snapshot.pinned_output_high_watermark    = ticket_snapshot.output_high_watermark;
    snapshot.pinned_memory_capacity_bytes    = pinned_memory_capacity_bytes_;
    snapshot.device_arena_bytes              = device_arena_bytes_;
    snapshot.session_device_memory_bytes     = session_device_memory_bytes_;
    snapshot.active_requests       = completion_order_.activeCount();
    snapshot.slot_count             = slot_snapshot.slot_count;
    snapshot.idle_slot_count        = slot_snapshot.idle_slot_count;
    snapshot.active_slot_count      = slot_snapshot.active_slot_count;
    snapshot.prepare_queue_size     = prepare_queue_snapshot.size;
    snapshot.gpu_queue_size         = gpu_queue_snapshot.size;
    snapshot.postprocess_queue_size = postprocess_queue_snapshot.size;
    snapshot.input_ticket_count     = ticket_snapshot.input_count;
    snapshot.output_ticket_count    = ticket_snapshot.output_count;
    snapshot.thread_count          = thread_count;
    snapshot.joinable_thread_count = joinable_thread_count;
    return snapshot;
}

std::vector<FaultRecord> InferenceEngine::Impl::faults() const
{
    return metrics_fault_.faults();
}

EngineState InferenceEngine::Impl::state() const noexcept
{
    std::lock_guard lock(mutex_);
    return state_;
}

const EngineConfig &InferenceEngine::Impl::config() const noexcept
{
    return config_;
}

std::optional<irt::TensorView> InferenceResult::findTensorView(const std::string &name) const
{
    if (const auto typed_it = tensors.find(name); typed_it != tensors.end())
    {
        return typed_it->second.asBufferView(name);
    }
    if (const auto float_it = outputs.find(name); float_it != outputs.end())
    {
        const auto  &vec   = float_it->second;
        const size_t bytes = vec.size() * sizeof(float);
        auto desc = irt::TensorDesc{irt::TensorDataType::F32, irt::TensorLayout::Opaque, irt::MemoryKind::HOST,
                                    vec.empty() ? irt::Shape{} : irt::Shape{static_cast<int64_t>(vec.size())}};
        if (const auto found = float_descriptors.find(name); !vec.empty() && found != float_descriptors.end())
        {
            const auto &candidate = found->second;
            if (candidate.data_type == irt::TensorDataType::F32 && candidate.memory_kind == irt::MemoryKind::HOST &&
                !candidate.shape.empty() && (candidate.layout == irt::TensorLayout::Opaque || candidate.hasGeometry()))
            {
                size_t elements = 1;
                for (const auto dim : candidate.shape.dims)
                {
                    if (dim <= 0 || static_cast<uint64_t>(dim) > vec.size() / elements)
                    {
                        elements = 0;
                        break;
                    }
                    elements *= static_cast<size_t>(dim);
                }
                if (elements == vec.size()) desc = candidate;
            }
        }
        return irt::TensorView{
            vec.empty() ? nullptr : const_cast<float *>(vec.data()),
            std::move(desc),
            bytes,
            vec.empty() ? 0 : 1,
            bytes,
            name};
    }
    return std::nullopt;
}

RequestHandle::RequestHandle(const uint64_t request_id, std::future<InferenceResult> future)
    : request_id_(request_id)
    , future_(std::move(future))
{
}

uint64_t RequestHandle::id() const noexcept
{
    return request_id_;
}

bool RequestHandle::valid() const noexcept
{
    return request_id_ != 0 && future_.valid();
}

std::future<InferenceResult> RequestHandle::takeFuture() &&
{
    return std::move(future_);
}

InferenceEngine::InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(pipeline)))
{
}

InferenceEngine::InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
                                 std::shared_ptr<irt::IExecutionPlan> execution_plan)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(pipeline), std::move(execution_plan)))
{
}

InferenceEngine::InferenceEngine(EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
                                 std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> execution_plans)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(pipeline), std::move(execution_plans)))
{
}

InferenceEngine::~InferenceEngine() = default;

std::unique_ptr<InferenceEngine> InferenceEngine::create(EngineConfig                        config,
                                                         std::shared_ptr<const PipelinePlan> pipeline)
{
    return std::make_unique<InferenceEngine>(std::move(config), std::move(pipeline));
}

std::unique_ptr<InferenceEngine> InferenceEngine::create(EngineConfig                         config,
                                                         std::shared_ptr<const PipelinePlan>  pipeline,
                                                         std::shared_ptr<irt::IExecutionPlan> execution_plan)
{
    return std::make_unique<InferenceEngine>(std::move(config), std::move(pipeline), std::move(execution_plan));
}

std::unique_ptr<InferenceEngine> InferenceEngine::create(
    EngineConfig config, std::shared_ptr<const PipelinePlan> pipeline,
    std::unordered_map<int, std::shared_ptr<irt::IExecutionPlan>> execution_plans)
{
    return std::make_unique<InferenceEngine>(std::move(config), std::move(pipeline), std::move(execution_plans));
}

void InferenceEngine::start()
{
    impl_->start();
}

RequestHandle InferenceEngine::submit(ExternalInputs inputs, RequestOptions options)
{
    auto submitted = impl_->submit(std::move(inputs), std::move(options));
    return RequestHandle(submitted.id, std::move(submitted.future));
}

std::future<InferenceResult> InferenceEngine::submit(const cv::Mat &image)
{
    return std::move(impl_->submit(image, {}, {}).future);
}

std::future<InferenceResult> InferenceEngine::submit(const cv::Mat &image, TensorInputMap inputs)
{
    return std::move(impl_->submit(image, std::move(inputs), {}).future);
}

std::future<InferenceResult> InferenceEngine::submit(cv::Mat &&image)
{
    return std::move(impl_->submit(std::move(image), {}, {}).future);
}

std::future<InferenceResult> InferenceEngine::submit(cv::Mat &&image, TensorInputMap inputs)
{
    return std::move(impl_->submit(std::move(image), std::move(inputs), {}).future);
}

RequestHandle InferenceEngine::submit(const cv::Mat &image, RequestOptions options)
{
    auto submitted = impl_->submit(image, {}, std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

RequestHandle InferenceEngine::submit(const cv::Mat &image, TensorInputMap inputs, RequestOptions options)
{
    auto submitted = impl_->submit(image, std::move(inputs), std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

RequestHandle InferenceEngine::submit(cv::Mat &&image, RequestOptions options)
{
    auto submitted = impl_->submit(std::move(image), {}, std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

RequestHandle InferenceEngine::submit(cv::Mat &&image, TensorInputMap inputs, RequestOptions options)
{
    auto submitted = impl_->submit(std::move(image), std::move(inputs), std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

RequestHandle InferenceEngine::submitTyped(const cv::Mat &image, TypedTensorInputMap inputs, RequestOptions options)
{
    for (auto &[name, tensor] : inputs)
    {
        if (!options.typed_inputs.emplace(name, std::move(tensor)).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Duplicate typed input tensor name: %s", name.c_str());
        }
    }
    auto submitted = impl_->submit(image, {}, std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

RequestHandle InferenceEngine::submitTyped(cv::Mat &&image, TypedTensorInputMap inputs, RequestOptions options)
{
    for (auto &[name, tensor] : inputs)
    {
        if (!options.typed_inputs.emplace(name, std::move(tensor)).second)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Duplicate typed input tensor name: %s", name.c_str());
        }
    }
    auto submitted = impl_->submit(std::move(image), {}, std::move(options));
    return {submitted.id, std::move(submitted.future)};
}

InferenceResult InferenceEngine::infer(const cv::Mat &image, const std::chrono::milliseconds timeout)
{
    return impl_->infer(image, timeout);
}

bool InferenceEngine::cancel(const uint64_t request_id)
{
    return impl_->cancel(request_id);
}

void InferenceEngine::shutdown()
{
    impl_->shutdown();
}

size_t InferenceEngine::pendingRequests() const
{
    return impl_->pendingRequests();
}

EngineMetricsSnapshot InferenceEngine::metrics() const
{
    return impl_->metrics();
}

std::vector<FaultRecord> InferenceEngine::faults() const
{
    return impl_->faults();
}

EngineState InferenceEngine::state() const noexcept
{
    return impl_->state();
}

const EngineConfig &InferenceEngine::config() const noexcept
{
    return impl_->config();
}

} // namespace irt::engine
