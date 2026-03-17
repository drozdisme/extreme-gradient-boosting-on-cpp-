// =============================================================================
//  main_simple.cpp  —  Всё через один импорт
//
//  #include "xgboost_enhanced.h"  — и больше ничего не нужно
//
//  Compile:  cmake .. && make xgb_simple
//  Run:      ./xgb_simple
// =============================================================================
#include "include/xgboost_enhanced.h"
#include <vector>
#include <iostream>
#include <random>

// ── Генераторы данных ─────────────────────────────────────────────────────
static auto gen_regression(int n, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-3.f, 3.f);
    std::normal_distribution<float>       noise(0.f, 0.3f);
    std::vector<std::vector<float>> X(n, std::vector<float>(5));
    std::vector<float> y(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 5; ++j) X[i][j] = u(rng);
        y[i] = 2.f*X[i][0] + X[i][1] - 3.f*X[i][2] + std::sin(X[i][3]) + noise(rng);
    }
    return std::make_pair(X, y);
}

static auto gen_binary(int n, unsigned seed = 7)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    std::vector<std::vector<float>> X(n, std::vector<float>(4));
    std::vector<float> y(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) X[i][j] = u(rng);
        y[i] = (1.5f*X[i][0] - X[i][1] + 0.5f*X[i][2] > 0.f) ? 1.f : 0.f;
    }
    return std::make_pair(X, y);
}

int main()
{
    std::cout << "\n══════════════════════════════════════════\n"
              << "  xgboost_enhanced — single-import demo\n"
              << "══════════════════════════════════════════\n\n";

    // =========================================================================
    //  1. Регрессия — полный пайплайн в 10 строк
    // =========================================================================
    std::cout << "── Задача 1: Регрессия ──────────────────────\n";
    {
        auto [X, y] = gen_regression(2000);

        // Сплит вручную (первые 1600 = train, остальные = val)
        std::vector<std::vector<float>> Xtr(X.begin(), X.begin() + 1600);
        std::vector<float>              ytr(y.begin(), y.begin() + 1600);
        std::vector<std::vector<float>> Xval(X.begin() + 1600, X.end());
        std::vector<float>              yval(y.begin() + 1600, y.end());

        xgb::XGBRegressor model;
        model.n_estimators(300)
             .learning_rate(0.1f)
             .max_depth(5)
             .subsample(0.8f)
             .lambda(1.f)
             .gamma(0.1f)
             .feature_names({"x0", "x1", "x2", "x3", "x4"})
             .early_stopping(20)
             .lr_cosine(0.1f, 0.01f, 100)
             .verbose(10);

        model.fit(Xtr, ytr, Xval, yval);

        // Метрики
        auto m = model.score(Xval, yval);
        std::cout << "  RMSE=" << m.rmse << "  R²=" << m.r2 << "\n";

        // Feature importance
        std::cout << "  Feature importance (gain):\n";
        for (auto& [name, val] : model.feature_importances("gain"))
            std::cout << "    " << name << ": " << val * 100 << "%\n";

        // SHAP для первых 5 сэмплов
        auto shap = model.explain(Xval, /*max_rows=*/5);
        std::cout << "  SHAP для sample[0]: ";
        for (auto& [name, sv] : shap.top_features(0))
            std::cout << name << "=" << sv << " ";
        std::cout << "\n";

        // Сохранить / загрузить
        model.save("regression_model.json");
        std::cout << "  Модель сохранена → regression_model.json\n";

        // Dashboard
        model.export_dashboard("dashboard_output");
        model.print_summary();
    }

    // =========================================================================
    //  2. Бинарная классификация
    // =========================================================================
    std::cout << "\n── Задача 2: Бинарная классификация ────────\n";
    {
        auto [X, y] = gen_binary(1000);
        std::vector<std::vector<float>> Xtr(X.begin(), X.begin() + 800);
        std::vector<float>              ytr(y.begin(), y.begin() + 800);
        std::vector<std::vector<float>> Xval(X.begin() + 800, X.end());
        std::vector<float>              yval(y.begin() + 800, y.end());

        xgb::XGBClassifier model;   // binary по умолчанию
        model.n_estimators(100)
             .learning_rate(0.15f)
             .max_depth(4)
             .early_stopping(15, /*higher_is_better=*/true)  // AUC ↑
             .verbose(0);           // тихий режим

        model.fit(Xtr, ytr, Xval, yval);

        auto m = model.score(Xval, yval);
        std::cout << "  AUC=" << m.auc
                  << "  Accuracy=" << m.accuracy
                  << "  LogLoss=" << m.logloss << "\n";
    }

    // =========================================================================
    //  3. Загрузка CSV (если файл есть)
    // =========================================================================
    std::cout << "\n── Задача 3: Загрузка CSV (demo) ───────────\n";
    {
        // Если есть csv-файл — просто:
        //   model.fit_csv("train.csv", "val.csv");
        //   auto preds = model.predict_csv("test.csv");
        std::cout << "  Для CSV: model.fit_csv(\"train.csv\", \"val.csv\")\n"
                  << "  Предикт: model.predict_csv(\"test.csv\")\n";
    }

    // =========================================================================
    //  4. Загрузка сохранённой модели
    // =========================================================================
    std::cout << "\n── Задача 4: Загрузка модели ───────────────\n";
    {
        xgb::XGBRegressor loaded;
        loaded.load("regression_model.json");
        auto [X, y] = gen_regression(100, 99);
        auto preds = loaded.predict(X);
        std::cout << "  Первые 3 предсказания: ";
        for (int i = 0; i < 3; ++i) std::cout << preds[i] << " ";
        std::cout << "\n";
    }

    std::cout << "\n══════════════════════════════════════════\n"
              << "  Готово. Dashboard → ./dashboard_output/\n"
              << "══════════════════════════════════════════\n\n";
    return 0;
}