#include "Regularizer.h"
#include <stdexcept>

Regularizer::Regularizer(double lambda) : lambda_(lambda) {
    if (lambda < 0.0) {
        throw std::invalid_argument("Regularization lambda cannot be negative");
    }
}

L1Regularizer::L1Regularizer(double lambda) : Regularizer(lambda) {}

void L1Regularizer::applyGradient(const Vector& weights, Vector& dw) const {
    for (size_t i = 0; i < weights.size(); ++i) {
        if (weights[i] > 0.0) {
            dw[i] += lambda_;
        } else if (weights[i] < 0.0) {
            dw[i] -= lambda_;
        }
    }
}

L2Regularizer::L2Regularizer(double lambda) : Regularizer(lambda) {}

void L2Regularizer::applyGradient(const Vector& weights, Vector& dw) const {
    for (size_t i = 0; i < weights.size(); ++i) {
        dw[i] += lambda_ * weights[i];
    }
}