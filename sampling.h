#ifndef SAMPLING_H
#define SAMPLING_H

#include "zinc.h"
#include <torch/torch.h>
#include <limits>

inline int sample_token(torch::Tensor logits,
                        float temp,
                        int top_k,
                        float top_p,
                        float rep_pen,
                        const Vec<int>& recent) {
    logits = logits.clone().to(torch::kCPU);

    if (rep_pen > 1.0f) {
        for (int id : recent) {
            if (id < 0 || id >= (int)logits.size(0)) continue;
            float v = logits[id].item<float>();
            logits[id] = v > 0 ? v / rep_pen : v * rep_pen;
        }
    }

    if (temp <= 1e-5f) {
        return (int)torch::argmax(logits, 0).item<int64_t>();
    }

    logits = logits / temp;

    if (top_k > 0 && top_k < (int)logits.size(0)) {
        auto topv = std::get<0>(torch::topk(logits, top_k));
        logits = logits.masked_fill(logits < topv.min(),
                                    -std::numeric_limits<float>::infinity());
    }

    auto probs = torch::softmax(logits, 0);

    if (top_p > 0.0f && top_p < 1.0f) {
        auto sorted = torch::sort(probs, 0, true);
        auto sp = std::get<0>(sorted);
        auto si = std::get<1>(sorted);

        auto cum = torch::cumsum(sp, 0);
        auto prev = cum - sp;
        auto keep = prev < top_p;

        sp = sp * keep.to(sp.dtype());
        sp = sp / sp.sum();

        int chosen = (int)torch::multinomial(sp, 1).item<int64_t>();
        return (int)si[chosen].item<int64_t>();
    }

    return (int)torch::multinomial(probs, 1).item<int64_t>();
}

#endif // SAMPLING_H