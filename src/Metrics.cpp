#include "Metrics.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

void Metrics::validateSizes(const Vector& y_true, const Vector& y_pred) {
    if (y_true.empty() || y_true.size() != y_pred.size()) {
        throw std::invalid_argument("Metric vectors must be non-empty and of equal size");
    }
}

double Metrics::mse(const Vector& y_true, const Vector& y_pred) {
    validateSizes(y_true, y_pred);

    double sum = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        double diff = y_true[i] - y_pred[i];
        sum += diff * diff;
    }
    return sum / static_cast<double>(y_true.size());
}

double Metrics::r2(const Vector& y_true, const Vector& y_pred) {
    validateSizes(y_true, y_pred);

    double mean = 0.0;
    for (double val : y_true) {
        mean += val;
    }
    mean /= static_cast<double>(y_true.size());

    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        double diff_res = y_true[i] - y_pred[i];
        double diff_tot = y_true[i] - mean;
        ss_res += diff_res * diff_res;
        ss_tot += diff_tot * diff_tot;
    }

    if (ss_tot == 0.0) {
        return 0.0;
    }
    return 1.0 - (ss_res / ss_tot);
}

double Metrics::accuracy(const Vector& y_true, const Vector& y_prob, double threshold) {
    validateSizes(y_true, y_prob);

    size_t correct = 0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        int pred_class = y_prob[i] >= threshold ? 1 : 0;
        int true_class = y_true[i] >= 0.5 ? 1 : 0;
        if (pred_class == true_class) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

double Metrics::logLoss(const Vector& y_true, const Vector& y_prob) {
    validateSizes(y_true, y_prob);

    const double eps = 1e-15;
    double sum = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        // Ограничиваем вероятность, чтобы избежать log(0)
        double p = std::clamp(y_prob[i], eps, 1.0 - eps);
        sum += -(y_true[i] * std::log(p) + (1.0 - y_true[i]) * std::log(1.0 - p));
    }
    return sum / static_cast<double>(y_true.size());
}