#pragma once
#include <memory>
#include <string>
#include "Types.h"

// Базовый интерфейс алгоритмов оптимизации
class Optimizer {
protected:
    double lr_;

public:
    explicit Optimizer(double lr = 0.01);
    virtual ~Optimizer() = default;

    // Обновление весов и смещения на одном шаге
    virtual void step(Vector& weights, double& bias, const Vector& dw, double db) = 0;

    // Сброс внутреннего состояния (нужен для Momentum/Adam при повторном обучении)
    virtual void reset() {}
};

class SGD : public Optimizer {
public:
    explicit SGD(double lr = 0.01);
    void step(Vector& weights, double& bias, const Vector& dw, double db) override;
};

class Momentum : public Optimizer {
private:
    double beta_;
    Vector v_w_;
    double v_b_ = 0.0;

public:
    explicit Momentum(double lr = 0.01, double beta = 0.9);
    void step(Vector& weights, double& bias, const Vector& dw, double db) override;
    void reset() override;
};

class Adam : public Optimizer {
private:
    double beta1_;
    double beta2_;
    double eps_;
    Vector m_w_;
    Vector v_w_;
    double m_b_ = 0.0;
    double v_b_ = 0.0;
    int t_ = 0; // Счетчик шагов

public:
    explicit Adam(double lr = 0.01, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8);
    void step(Vector& weights, double& bias, const Vector& dw, double db) override;
    void reset() override;
};

// Простая фабрика для создания оптимизаторов по имени
class OptimizerFactory {
public:
    static std::shared_ptr<Optimizer> create(const std::string& type, double lr = 0.01);
};