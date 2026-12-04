add_inferrt_sample(roi_patch_eval PRIVATE_LIBS inferrt_features $<BUILD_INTERFACE:inferrt_faiss_internal> $<BUILD_INTERFACE:inferrt_json_internal>)
