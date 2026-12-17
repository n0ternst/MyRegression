#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>

#include "DataUtils.h"
#include "Metrics.h"
#include "Models.h"
#include "Optimizer.h"
#include "Regularizer.h"

void printUsage(const std::string& prog_name) {
    std::cout << "Usage:\n  " << prog_name
              << " <csv_path> [model] [optimizer] [regularizer] [lr] [epochs] [lambda]\n\n"
              << "Arguments:\n"
              << "  csv_path    : path to CSV file (last column = target y)\n"
              << "  model       : linear | logistic   (default: linear)\n"
              << "  optimizer   : sgd | momentum | adam (default: adam)\n"
              << "  regularizer : none | l1 | l2      (default: none)\n"
              << "  lr          : learning rate       (default: 0.05)\n"
              << "  epochs      : number of epochs    (default: 500)\n"
              << "  lambda      : reg strength        (default: 0.001)\n";
}

std::shared_ptr<Regularizer> createRegularizer(const std::string& type, double lambda) {
    if (type == "none") return nullptr;
    if (type == "l1")   return std::make_shared<L1Regularizer>(lambda);
    if (type == "l2")   return std::make_shared<L2Regularizer>(lambda);
    throw std::invalid_argument("Unknown regularizer: " + type);
}

void createDemoCSV(const std::string& filename) {
    std::ofstream out(filename);
    out << "area,rooms,price\n";
    out << "35,1,4.2\n45,1,5.1\n55,2,6.4\n65,2,7.3\n75,3,8.6\n85,3,9.5\n100,4,11.2\n";
}

int main(int argc, char* argv[]) {
    std::cout << std::fixed << std::setprecision(4);

    if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        printUsage(argv[0]);
        return 0;
    }

    try {
        // Параметры по умолчанию
        std::string csv_path = "housing_demo.csv";
        std::string model_type = "linear";
        std::string opt_type = "adam";
        std::string reg_type = "none";
        double lr = 0.05;
        int epochs = 500;
        double lambda = 0.001;

        if (argc == 1) {
            std::cout << "No arguments provided. Running demo mode...\n";
            createDemoCSV(csv_path);
        } else {
            csv_path = argv[1];
            if (argc > 2) model_type = argv[2];
            if (argc > 3) opt_type   = argv[3];
            if (argc > 4) reg_type   = argv[4];
            if (argc > 5) lr         = std::stod(argv[5]);
            if (argc > 6) epochs     = std::stoi(argv[6]);
            if (argc > 7) lambda     = std::stod(argv[7]);
        }

        Dataset data = CSVReader::load(csv_path, true);
        StandardScaler scaler;
        Matrix X_scaled = scaler.fitTransform(data.X);

        auto optimizer = OptimizerFactory::create(opt_type, lr);
        auto regularizer = createRegularizer(reg_type, lambda);

        std::cout << "Dataset: " << csv_path
                  << " (" << data.X.size() << " rows, " << data.X[0].size() << " features)\n"
                  << "Config : model=" << model_type
                  << ", opt=" << opt_type
                  << ", reg=" << reg_type
                  << ", lr=" << lr
                  << ", epochs=" << epochs << "\n";

        if (model_type == "linear") {
            LinearRegression model(optimizer, regularizer);
            model.fit(X_scaled, data.y, epochs);
            Vector preds = model.predict(X_scaled);

            std::cout << "Result : MSE = " << Metrics::mse(data.y, preds)
                      << " | R2 = " << Metrics::r2(data.y, preds) << "\n";
        } else if (model_type == "logistic") {
            LogisticRegression model(optimizer, regularizer);
            model.fit(X_scaled, data.y, epochs);
            Vector probs = model.predict(X_scaled);

            std::cout << "Result : Accuracy = " << Metrics::accuracy(data.y, probs)
                      << " | Log-Loss = " << Metrics::logLoss(data.y, probs) << "\n";
        } else {
            throw std::invalid_argument("Unknown model type: " + model_type);
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        printUsage(argv[0]);
        return 1;
    }

    return 0;
}
