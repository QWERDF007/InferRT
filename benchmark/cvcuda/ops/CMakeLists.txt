add_inferrt_benchmark(cuda_ops
    PRIVATE_LIBS
        benchmark::benchmark
        inferrt_cvcuda
        opencv_core
        opencv_imgproc
)

if(INFERRT_BUILD_TENSORRT)
    target_sources(inferrt_benchmark_cuda_ops PRIVATE ../preprocess/BenchmarkPreprocess.cpp)
    target_link_libraries(inferrt_benchmark_cuda_ops PRIVATE inferrt_model)
endif()
