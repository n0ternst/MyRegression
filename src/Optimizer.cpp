#include "Optimizer.h"
#include <cmath>
#include <stdexcept>

Optimizer::Optimizer(double lr) : lr_(lr) {
    if (lr <= 0.0) {
        throw std::invalid_argument("Learning rate must be positive");
    }
}

SGD::SGD(double lr) : Optimizer(lr) {}

void SGD::step(Vector& weights, double& bias, const Vector& dw, double db) {
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] -= lr_ * dw[i];
    }
    bias -= lr_ * db;
}

Momentum::Momentum(double lr, double beta) : Optimizer(lr), beta_(beta) {
    if (beta < 0.0 || beta >= 1.0) {
        throw std::invalid_argument("Momentum beta must be in [0, 1)");
    }
}

void Momentum::step(Vector& weights, double& bias, const Vector& dw, double db) {
    if (v_w_.size() != weights.size()) {
        v_w_.assign(weights.size(), 0.0);
        v_b_ = 0.0;
    }

    for (size_t i = 0; i < weights.size(); ++i) {
        v_w_[i] = beta_ * v_w_[i] + (1.0 - beta_) * dw[i];
        weights[i] -= lr_ * v_w_[i];
    }

    v_b_ = beta_ * v_b_ + (1.0 - beta_) * db;
    bias -= lr_ * v_b_;
}

void Momentum::reset() {
    v_w_.clear();
    v_b_ = 0.0;
}

Adam::Adam(double lr, double beta1, double beta2, double eps)
    : Optimizer(lr), beta1_(beta1), beta2_(beta2), eps_(eps) {
    if (beta1 < 0.0 || beta1 >= 1.0 || beta2 < 0.0 || beta2 >= 1.0) {
        throw std::invalid_argument("Adam betas must be in [0, 1)");
    }
}

void Adam::step(Vector& weights, double& bias, const Vector& dw, double db) {
    if (m_w_.size() != weights.size()) {
        m_w_.assign(weights.size(), 0.0);
        v_w_.assign(weights.size(), 0.0);
        m_b_ = 0.0;
        v_b_ = 0.0;
        t_ = 0;
    }

    ++t_;
    double bias_corr1 = 1.0 - std::pow(beta1_, t_);
    double bias_corr2 = 1.0 - std::pow(beta2_, t_);

    for (size_t i = 0; i < weights.size(); ++i) {
        m_w_[i] = beta1_ * m_w_[i] + (1.0 - beta1_) * dw[i];
        v_w_[i] = beta2_ * v_w_[i] + (1.0 - beta2_) * dw[i] * dw[i];

        double m_hat = m_w_[i] / bias_corr1;
        double v_hat = v_w_[i] / bias_corr2;

        weights[i] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
    }

    m_b_ = beta1_ * m_b_ + (1.0 - beta1_) * db;
    v_b_ = beta2_ * v_b_ + (1.0 - beta2_) * db * db;

    double mb_hat = m_b_ / bias_corr1;
    double vb_hat = v_b_ / bias_corr2;

    bias -= lr_ * mb_hat / (std::sqrt(vb_hat) + eps_);
}

void Adam::reset() {
    m_w_.clear();
    v_w_.clear();
    m_b_ = 0.0;
    v_b_ = 0.0;
    t_ = 0;
}


std::shared_ptr<Optimizer> OptimizerFactory::create(const std::string& type, double lr) {
    if (type == "sgd") {
        return std::make_shared<SGD>(lr);
    }
    if (type == "momentum") {
        return std::make_shared<Momentum>(lr);
    }
    if (type == "adam") {
        return std::make_shared<Adam>(lr);
    }
    throw std::invalid_argument("Unknown optimizer type: " + type);
}