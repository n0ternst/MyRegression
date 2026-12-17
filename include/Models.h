#pragma once
#include <memory>
#include "Types.h"
#include "Optimizer.h"
#include "Regularizer.h"

// Базовый класс моделей регрессии (паттерн «Шаблонный метод»)
class RegressionModel {
protected:
    Vector weights_;
    double bias_ = 0.0;
    std::shared_ptr<Optimizer> optimizer_;
    std::shared_ptr<Regularizer> regularizer_;

    double linearCombination(const Vector& x) const;

public:
    explicit RegressionModel(std::shared_ptr<Optimizer> opt,
                             std::shared_ptr<Regularizer> reg = nullptr);
    virtual ~RegressionModel() = default;

    // Предсказание для одного объекта (полиморфный метод)
    virtual double predictOne(const Vector& x) const = 0;

    // Предсказание сразу для всей матрицы объектов
    Vector predict(const Matrix& X) const;

    // Общий цикл обучения градиентным спуском
    void fit(const Matrix& X, const Vector& y, int epochs);

    const Vector& getWeights() const;
    double getBias() const;
};

// Линейная регрессия
class LinearRegression : public RegressionModel {
public:
    using RegressionModel::RegressionModel;
    double predictOne(const Vector& x) const override;
};

// Логистическая регрессия (бинарная классификация)
class LogisticRegression : public RegressionModel {
private:
    static double sigmoid(double z);

public:
    using RegressionModel::RegressionModel;
    double predictOne(const Vector& x) const override;
    int predictClass(const Vector& x, double threshold = 0.5) const;
};