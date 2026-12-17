#include "DataUtils.h"
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

// --- CSVReader ---

Dataset CSVReader::load(const std::string& filepath, bool has_header, char delimiter) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open CSV file: " + filepath);
    }

    Dataset data;
    std::string line;

    if (has_header) {
        std::getline(file, line);
    }

    size_t expected_cols = 0;
    while (std::getline(file, line)) {
        if (line.empty() || line == "\r") {
            continue;
        }

        std::stringstream ss(line);
        std::string cell;
        Vector row;

        while (std::getline(ss, cell, delimiter)) {
            row.push_back(std::stod(cell));
        }

        if (row.size() < 2) {
            throw std::runtime_error("CSV row must contain at least one feature and a target");
        }

        if (expected_cols == 0) {
            expected_cols = row.size();
        } else if (row.size() != expected_cols) {
            throw std::runtime_error("Inconsistent number of columns in CSV file");
        }

        data.y.push_back(row.back());
        row.pop_back();
        data.X.push_back(std::move(row));
    }

    if (data.X.empty()) {
        throw std::runtime_error("CSV file contains no data rows");
    }

    return data;
}

// --- StandardScaler ---

void StandardScaler::fit(const Matrix& X) {
    if (X.empty() || X[0].empty()) {
        throw std::invalid_argument("Cannot fit StandardScaler on empty matrix");
    }

    size_t n_samples = X.size();
    size_t n_features = X[0].size();

    mean_.assign(n_features, 0.0);
    std_.assign(n_features, 0.0);

    for (const auto& row : X) {
        for (size_t j = 0; j < n_features; ++j) {
            mean_[j] += row[j];
        }
    }
    for (size_t j = 0; j < n_features; ++j) {
        mean_[j] /= static_cast<double>(n_samples);
    }

    for (const auto& row : X) {
        for (size_t j = 0; j < n_features; ++j) {
            double diff = row[j] - mean_[j];
            std_[j] += diff * diff;
        }
    }
    for (size_t j = 0; j < n_features; ++j) {
        std_[j] = std::sqrt(std_[j] / static_cast<double>(n_samples));
        if (std_[j] == 0.0) {
            std_[j] = 1.0; // Защита от деления на ноль, если признак константный
        }
    }

    fitted_ = true;
}

Matrix StandardScaler::transform(const Matrix& X) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler is not fitted yet");
    }

    Matrix result;
    result.reserve(X.size());
    for (const auto& row : X) {
        result.push_back(transformOne(row));
    }
    return result;
}

Matrix StandardScaler::fitTransform(const Matrix& X) {
    fit(X);
    return transform(X);
}

Vector StandardScaler::transformOne(const Vector& x) const {
    if (!fitted_) {
        throw std::runtime_error("StandardScaler is not fitted yet");
    }
    if (x.size() != mean_.size()) {
        throw std::invalid_argument("Feature size mismatch in StandardScaler");
    }

    Vector result(x.size());
    for (size_t j = 0; j < x.size(); ++j) {
        result[j] = (x[j] - mean_[j]) / std_[j];
    }
    return result;
}