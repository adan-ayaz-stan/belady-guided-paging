#include "predictor/predictor.h"
#include "predictor/predictor_tree.h"

PredictorLabel predictor_predict_tree(const FeatureInput* f) {
    return predictor_tree_eval(f) ? PRED_CACHE_FRIENDLY : PRED_CACHE_AVERSE;
}

const char* predictor_model_version(void) {
    return PREDICTOR_MODEL_VERSION_STR;
}

PredictorBackend predictor_default_backend(void) {
    return (PREDICTOR_DEFAULT_BACKEND_ID == 1u)
               ? PREDICTOR_BACKEND_TREE
               : PREDICTOR_BACKEND_LINEAR;
}

uint32_t predictor_model_footprint_bytes(PredictorBackend backend) {
    if (backend == PREDICTOR_BACKEND_TREE) {
        return 512u; /* Compact compiled if-else machine code estimate */
    }
    return (uint32_t)(sizeof(PREDICTOR_WEIGHTS_Q16) + sizeof(PREDICTOR_BIAS_Q16) + sizeof(PREDICTOR_THRESH_Q16));
}
