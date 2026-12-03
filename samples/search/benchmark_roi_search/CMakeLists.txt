add_inferrt_sample(benchmark_roi_search
    PRIVATE_LIBS
        inferrt_search
        inferrt_model
        $<BUILD_INTERFACE:inferrt_faiss_internal>
        CUDA::cudart
        $<BUILD_INTERFACE:inferrt_json_internal>
)
