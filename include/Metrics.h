#pragma once
#include "Types.h"

// Утилитарный класс для оценки качества моделей
class Metrics {
private:
    static void validateSizes(const Vector& y_true, const Vector& y_pred);

public:
    // Метрики для линейной регрессии
    static double mse(const Vector& y_true, const Vector& y_pred);
    static double r2(const Vector& y_true, const Vector& y_pred);

    // Метрики для логистической регрессии (принимают предсказанные вероятности)
    static double accuracy(const Vector& y_true, const Vector& y_prob, double threshold = 0.5);
    static double logLoss(const Vector& y_true, const Vector& y_prob);
};