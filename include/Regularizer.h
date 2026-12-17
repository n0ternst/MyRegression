#pragma once
#include "Types.h"

// Базовый интерфейс регуляризации (еще одна «Стратегия» для штрафа за большие веса)
class Regularizer {
protected:
    double lambda_; // Сила регуляризации

public:
    explicit Regularizer(double lambda = 0.01);
    virtual ~Regularizer() = default;

    // Добавляет градиент штрафа к вектору градиентов dw (bias обычно не штрафуют)
    virtual void applyGradient(const Vector& weights, Vector& dw) const = 0;
};

// L1-регуляризация (Lasso): способствует занулению лишних весов
class L1Regularizer : public Regularizer {
public:
    explicit L1Regularizer(double lambda = 0.01);
    void applyGradient(const Vector& weights, Vector& dw) const override;
};

// L2-регуляризация (Ridge): плавно уменьшает слишком большие веса
class L2Regularizer : public Regularizer {
public:
    explicit L2Regularizer(double lambda = 0.01);
    void applyGradient(const Vector& weights, Vector& dw) const override;
};