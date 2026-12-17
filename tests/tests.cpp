#include <gtest/gtest.h>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "DataUtils.h"
#include "Metrics.h"
#include "Models.h"
#include "Optimizer.h"
#include "Regularizer.h"

// 1. Тест линейной регрессии со всеми оптимизаторами через фабрику (y = 2*x + 1)
TEST(LinearRegressionTest, ConvergesWithAllOptimizers) {
    Matrix X = {{1.0}, {2.0}, {3.0}, {4.0}};
    Vector y = {3.0, 5.0, 7.0, 9.0};

    for (const std::string& opt_name : {"sgd", "momentum", "adam"}) {
        auto opt = OptimizerFactory::create(opt_name, 0.1);
        LinearRegression model(opt);
        model.fit(X, y, 500);

        EXPECT_NEAR(model.predictOne({5.0}), 11.0, 0.1) << "Failed with optimizer: " << opt_name;
        EXPECT_GT(Metrics::r2(y, model.predict(X)), 0.99) << "Low R2 with optimizer: " << opt_name;
    }
}

// 2. Тест логистической регрессии (бинарная классификация)
TEST(LogisticRegressionTest, SeparatesTwoClasses) {
    Matrix X = {
        {1.0, 1.0}, {1.5, 2.0}, {2.0, 1.0},
        {5.0, 5.0}, {6.0, 4.5}, {5.5, 6.0}
    };
    Vector y = {0.0, 0.0, 0.0, 1.0, 1.0, 1.0};

    auto adam = OptimizerFactory::create("adam", 0.1);
    LogisticRegression clf(adam);
    clf.fit(X, y, 400);

    EXPECT_EQ(clf.predictClass({1.2, 1.5}), 0);
    EXPECT_EQ(clf.predictClass({5.5, 5.5}), 1);
    EXPECT_DOUBLE_EQ(Metrics::accuracy(y, clf.predict(X)), 1.0);
    EXPECT_LT(Metrics::logLoss(y, clf.predict(X)), 0.1);
}

// 3. Тест регуляризаторов L1 и L2
TEST(RegularizerTest, ModifiesGradientsCorrectly) {
    Vector weights = {2.0, -3.0, 0.0};

    Vector dw_l1 = {0.0, 0.0, 0.0};
    L1Regularizer l1(0.1);
    l1.applyGradient(weights, dw_l1);
    EXPECT_NEAR(dw_l1[0], 0.1, 1e-9);
    EXPECT_NEAR(dw_l1[1], -0.1, 1e-9);
    EXPECT_NEAR(dw_l1[2], 0.0, 1e-9);

    Vector dw_l2 = {0.0, 0.0, 0.0};
    L2Regularizer l2(0.1);
    l2.applyGradient(weights, dw_l2);
    EXPECT_NEAR(dw_l2[0], 0.2, 1e-9);
    EXPECT_NEAR(dw_l2[1], -0.3, 1e-9);
    EXPECT_NEAR(dw_l2[2], 0.0, 1e-9);
}

// 4. Тест метрик
TEST(MetricsTest, ComputesExpectedValues) {
    Vector y_true = {1.0, 2.0, 3.0};
    Vector y_pred = {1.0, 2.0, 3.0};
    EXPECT_DOUBLE_EQ(Metrics::mse(y_true, y_pred), 0.0);
    EXPECT_DOUBLE_EQ(Metrics::r2(y_true, y_pred), 1.0);

    Vector y_err = {2.0, 3.0, 4.0}; // ошибка на 1 в каждой точке
    EXPECT_DOUBLE_EQ(Metrics::mse(y_true, y_err), 1.0);
}

// 5. Тест нормализации StandardScaler
TEST(DataUtilsTest, StandardScalerNormalizesFeatures) {
    Matrix X = {{10.0, 1.0}, {20.0, 1.0}, {30.0, 1.0}};
    StandardScaler scaler;
    Matrix X_scaled = scaler.fitTransform(X);

    // Первый столбец: среднее = 20, точка 20 должна перейти в 0
    EXPECT_NEAR(X_scaled[1][0], 0.0, 1e-9);
    EXPECT_LT(X_scaled[0][0], 0.0);
    EXPECT_GT(X_scaled[2][0], 0.0);

    // Второй столбец константный -> защита от деления на 0 дает 0.0
    EXPECT_NEAR(X_scaled[0][1], 0.0, 1e-9);
}

// 6. Тест чтения CSV
TEST(DataUtilsTest, CSVReaderLoadsFile) {
    const std::string temp_file = "test_temp_data.csv";
    {
        std::ofstream out(temp_file);
        out << "x1,x2,y\n";
        out << "1.5,2.5,10.0\n";
        out << "3.0,4.0,20.0\n";
    }

    Dataset ds = CSVReader::load(temp_file, true);
    std::remove(temp_file.c_str());

    ASSERT_EQ(ds.X.size(), 2);
    ASSERT_EQ(ds.X[0].size(), 2);
    EXPECT_DOUBLE_EQ(ds.X[0][0], 1.5);
    EXPECT_DOUBLE_EQ(ds.X[1][1], 4.0);
    EXPECT_DOUBLE_EQ(ds.y[0], 10.0);
    EXPECT_DOUBLE_EQ(ds.y[1], 20.0);
}

// 7. Тест валидации и исключений
TEST(ValidationTest, ThrowsOnInvalidInputs) {
    EXPECT_THROW(OptimizerFactory::create("unknown_opt", 0.01), std::invalid_argument);
    EXPECT_THROW(SGD(-0.01), std::invalid_argument);
    EXPECT_THROW(L2Regularizer(-1.0), std::invalid_argument);
    EXPECT_THROW(LinearRegression(nullptr), std::invalid_argument);

    auto sgd = OptimizerFactory::create("sgd", 0.01);
    LinearRegression model(sgd);

    // Предсказание до обучения
    EXPECT_THROW(model.predictOne({1.0}), std::runtime_error);

    // Разное число строк в X и y
    EXPECT_THROW(model.fit({{1.0}, {2.0}}, {1.0}, 10), std::invalid_argument);

    // Неверное число признаков при предсказании
    model.fit({{1.0, 2.0}, {3.0, 4.0}}, {1.0, 2.0}, 10);
    EXPECT_THROW(model.predictOne({1.0}), std::invalid_argument);
}