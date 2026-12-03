add_inferrt_sample(roi_search
    PRIVATE_LIBS
        inferrt_search
        inferrt_model
        $<BUILD_INTERFACE:inferrt_json_internal>
)
