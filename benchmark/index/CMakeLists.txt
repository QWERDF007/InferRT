add_inferrt_benchmark(index
    PRIVATE_LIBS
        cxxopts::cxxopts
        inferrt_faiss_internal
        $<$<BOOL:${INFERRT_BUILD_TENSORRT}>:CUDA::cudart>
)
target_compile_definitions(${PROJECT_NAME_LOWER}_benchmark_index PRIVATE
    INFERRT_BUILD_TENSORRT=$<BOOL:${INFERRT_BUILD_TENSORRT}>
)
