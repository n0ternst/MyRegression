#pragma once
#include <string>
#include "Types.h"

struct Dataset {
    Matrix X;
    Vector y;
};

// Простой парсер CSV (считает последний столбец целевой переменной y)
class CSVReader {
public:
    static Dataset load(const std::string& filepath, bool has_header = true, char delimiter = ',');
};

// Нормализация признаков: приведение к среднему 0 и стандартному отклонению 1
class StandardScaler {
private:
    Vector mean_;
    Vector std_;
    bool fitted_ = false;

public:
    void fit(const Matrix& X);
    Matrix transform(const Matrix& X) const;
    Matrix fitTransform(const Matrix& X);
    Vector transformOne(const Vector& x) const;
};

struct SplitDataset {
    Matrix X_train;
    Vector y_train;
    Matrix X_test;
    Vector y_test;
};

SplitDataset trainTestSplit(const Dataset& data,
                            double test_ratio = 0.2,
                            unsigned int seed = 42);