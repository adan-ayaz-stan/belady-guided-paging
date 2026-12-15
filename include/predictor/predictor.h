#pragma once

#include <stdint.h>
#include "predictor/features.h"
#include "predictor/predictor_weights.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PRED_CACHE_AVERSE   = 0,
    PRED_CACHE_FRIENDLY = 1
} PredictorLabel;

typedef enum {
    PREDICTOR_BACKEND_LINEAR = 0, /* Q16.16 quantized logistic/perceptron */
    PREDICTOR_BACKEND_TREE   = 1  /* Deterministic C if-else decision tree */
} PredictorBackend;

/* Returns raw Q16.16 fixed-point linear score (for parity tests and inference) */
static inline int32_t predictor_score_linear_q16(const FeatureInput* f) {
    int32_t acc = PREDICTOR_BIAS_Q16;
    acc += PREDICTOR_WEIGHTS_Q16[0u   + f->pc_bucket];
    acc += PREDICTOR_WEIGHTS_Q16[256u + f->region_bucket];
    acc += PREDICTOR_WEIGHTS_Q16[384u + f->stride_class];
    acc += PREDICTOR_WEIGHTS_Q16[393u + f->stride_streak_bucket];
    acc += PREDICTOR_WEIGHTS_Q16[397u + f->recency_bucket];
    acc += PREDICTOR_WEIGHTS_Q16[405u + f->page_hit_bucket];
    acc += PREDICTOR_WEIGHTS_Q16[413u + f->pc_hit_octile];
    acc += PREDICTOR_WEIGHTS_Q16[421u + f->pc_stride_cross];
    if (f->op_is_write) acc += PREDICTOR_WEIGHTS_Q16[485u];
    if (f->is_hit)      acc += PREDICTOR_WEIGHTS_Q16[486u];
    return acc;
}

/* Primary quantized linear predictor: O(1), 10 integer additions, zero floating-point */
static inline PredictorLabel predictor_predict_linear(const FeatureInput* f) {
    return (predictor_score_linear_q16(f) >= PREDICTOR_THRESH_Q16)
               ? PRED_CACHE_FRIENDLY
               : PRED_CACHE_AVERSE;
}

/* Fallback shallow decision tree predictor: O(max_depth <= 6), pure integer if-else */
PredictorLabel predictor_predict_tree(const FeatureInput* f);

static inline PredictorLabel predictor_predict(PredictorBackend backend, const FeatureInput* f) {
    return (backend == PREDICTOR_BACKEND_TREE)
               ? predictor_predict_tree(f)
               : predictor_predict_linear(f);
}

const char* predictor_model_version(void);
PredictorBackend predictor_default_backend(void);
uint32_t predictor_model_footprint_bytes(PredictorBackend backend);

#ifdef __cplusplus
}
#endif
