#include "Models.h"
#include <cmath>
#include <stdexcept>
#include <utility>

RegressionModel::RegressionModel(std::shared_ptr<Optimizer> opt,
                                 std::shared_ptr<Regularizer> reg)
    : optimizer_(std::move(opt)), regularizer_(std::move(reg)) {
    if (!optimizer_) {
        throw std::invalid_argument("Optimizer cannot be null");
    }
}

double RegressionModel::linearCombination(const Vector& x) const {
    if (weights_.empty()) {
        throw std::runtime_error("Model is not fitted yet");
    }
    if (x.size() != weights_.size()) {
        throw std::invalid_argument("Input feature size does not match model weights");
    }

    double result = bias_;
    for (size_t i = 0; i < weights_.size(); ++i) {
        result += weights_[i] * x[i];
    }
    return result;
}

Vector RegressionModel::predict(const Matrix& X) const {
    Vector predictions;
    predictions.reserve(X.size());
    for (const auto& row : X) {
        predictions.push_back(predictOne(row));
    }
    return predictions;
}

void RegressionModel::fit(const Matrix& X, const Vector& y, int epochs) {
    if (X.empty() || y.empty()) {
        throw std::invalid_argument("Training data cannot be empty");
    }
    if (X.size() != y.size()) {
        throw std::invalid_argument("Number of samples in X and y must match");
    }
    if (epochs <= 0) {
        throw std::invalid_argument("Number of epochs must be positive");
    }

    size_t n_samples = X.size();
    size_t n_features = X[0].size();
    if (n_features == 0) {
        throw std::invalid_argument("Samples must have at least one feature");
    }

    for (size_t i = 1; i < n_samples; ++i) {
        if (X[i].size() != n_features) {
            throw std::invalid_argument("All rows in X must have the same number of features");
        }
    }

    weights_.assign(n_features, 0.0);
    bias_ = 0.0;
    optimizer_->reset();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        Vector dw(n_features, 0.0);
        double db = 0.0;

        for (size_t i = 0; i < n_samples; ++i) {
            double pred = predictOne(X[i]);
            double error = pred - y[i];

            for (size_t j = 0; j < n_features; ++j) {
                dw[j] += error * X[i][j];
            }
            db += error;
        }

        for (size_t j = 0; j < n_features; ++j) {
            dw[j] /= static_cast<double>(n_samples);
        }
        db /= static_cast<double>(n_samples);

        if (regularizer_) {
            regularizer_->applyGradient(weights_, dw);
        }

        optimizer_->step(weights_, bias_, dw, db);
    }
}

const Vector& RegressionModel::getWeights() const { return weights_; }
double RegressionModel::getBias() const { return bias_; }


double LinearRegression::predictOne(const Vector& x) const {
    return linearCombination(x);
}


double LogisticRegression::sigmoid(double z) {
    // Защита от переполнения exp() при больших отрицательных z
    if (z >= 0.0) {
        return 1.0 / (1.0 + std::exp(-z));
    }
    double exp_z = std::exp(z);
    return exp_z / (1.0 + exp_z);
}

double LogisticRegression::predictOne(const Vector& x) const {
    return sigmoid(linearCombination(x));
}

int LogisticRegression::predictClass(const Vector& x, double threshold) const {
    return predictOne(x) >= threshold ? 1 : 0;
}